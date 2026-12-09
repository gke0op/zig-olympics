//! TOPIC: [ml and neural nets] GLA Yang Gated-Linear-Attention Hardware-Chunked Cumsum Decay Kernel
const std = @import("std");

pub const Result = struct {
    out: []f64,
    state: []f64,
    pub fn deinit(self: *Result, gpa: std.mem.Allocator) void {
        gpa.free(self.out);
        gpa.free(self.state);
    }
};

pub const Grad = struct {
    dq: []f64,
    dk: []f64,
    dv: []f64,
    dlog_alpha: []f64,
    dstate0: []f64,
    pub fn deinit(self: *Grad, gpa: std.mem.Allocator) void {
        gpa.free(self.dq);
        gpa.free(self.dk);
        gpa.free(self.dv);
        gpa.free(self.dlog_alpha);
        gpa.free(self.dstate0);
    }
};

pub fn sigmoid(x: f64) f64 {
    if (x >= 0) {
        const e: f64 = @exp(-x);
        return 1.0 / (1.0 + e);
    }
    const e: f64 = @exp(x);
    return e / (1.0 + e);
}

/// log(alpha) for alpha = sigmoid(raw), numerically stable.
/// GLA gates: alpha_t = sigmoid(q_t W_g) in (0,1]^dk, log_alpha <= 0.
pub fn gateLogAlpha(raw: f64) f64 {
    if (raw >= 0) {
        return -@log(1.0 + @exp(-raw));
    }
    return raw - @log(1.0 + @exp(raw));
}

/// Hillis-Steele doubling prefix-sum (inclusive scan) per key dimension.
/// Input/output are row-major [len][dk]; cum[t][d] = sum_{j<=t} log_alpha[j][d].
/// This is the hardware-efficient cumsum at the heart of chunkwise GLA:
/// O(log chunk) parallel steps instead of a serial recurrence, and every
/// intra-chunk decay factor exp(cum[i]-cum[j]) is then a table lookup.
pub fn chunkCumsum(log_alpha: []const f64, cum: []f64, len: usize, dk: usize) void {
    std.debug.assert(len <= 128);
    for (0..len * dk) |i| cum[i] = log_alpha[i];
    var offset: usize = 1;
    while (offset < len) : (offset *= 2) {
        var d: usize = 0;
        while (d < dk) : (d += 1) {
            var tmp: [128]f64 = @splat(0.0);
            for (0..len) |t| tmp[t] = cum[t * dk + d];
            var t: usize = offset;
            while (t < len) : (t += 1) {
                cum[t * dk + d] = tmp[t] + tmp[t - offset];
            }
        }
    }
}

/// Sequential reference recurrence (definition of GLA):
///   S_t = diag(alpha_t) S_{t-1} + k_t (x) v_t ,  o_t^T = q_t^T S_t
/// S is [dk][dv], alpha_t = exp(log_alpha_t) per key dim. No q scaling here;
/// callers fold 1/sqrt(dk) into q if desired, keeping algebra exact.
pub fn sequentialForward(gpa: std.mem.Allocator, q: []const f64, k: []const f64, v: []const f64, log_alpha: []const f64, dk: usize, dv: usize, T: usize, state0: []const f64) !Result {
    const out = try gpa.alloc(f64, T * dv);
    errdefer gpa.free(out);
    const state = try gpa.alloc(f64, dk * dv);
    errdefer gpa.free(state);
    for (0..dk * dv) |i| state[i] = state0[i];
    var t: usize = 0;
    while (t < T) : (t += 1) {
        var d: usize = 0;
        while (d < dk) : (d += 1) {
            const a: f64 = @exp(log_alpha[t * dk + d]);
            var e: usize = 0;
            while (e < dv) : (e += 1) {
                state[d * dv + e] = a * state[d * dv + e] + k[t * dk + d] * v[t * dv + e];
            }
        }
        var e: usize = 0;
        while (e < dv) : (e += 1) {
            var acc: f64 = 0.0;
            var dd: usize = 0;
            while (dd < dk) : (dd += 1) acc += q[t * dk + dd] * state[dd * dv + e];
            out[t * dv + e] = acc;
        }
    }
    return .{ .out = out, .state = state };
}

/// Chunkwise-parallel forward, mathematically identical to sequentialForward.
/// For a chunk with cumulative log-decays L_i (within chunk):
///   o_i = (q_i .* exp(L_i))^T S0 + sum_{j<=i} A_ij v_j,
///   A_ij = sum_d q_i[d] k_j[d] exp(L_i[d]-L_j[d])          (decayed intra attn)
///   S_end[d] = exp(L_last[d]) S0[d]
///              + sum_j exp(L_last[d]-L_j[d]) k_j[d] v_j
/// Inter-chunk term is a single dk x dv matvec per token; intra-chunk term is
/// a causal [C x C] attention with data-dependent decay bias. Chunk size is a
/// hardware knob (SRAM tile): C=1 recovers the recurrence, C>=T is one block.
pub fn chunkedForward(gpa: std.mem.Allocator, q: []const f64, k: []const f64, v: []const f64, log_alpha: []const f64, dk: usize, dv: usize, T: usize, chunk: usize, state0: []const f64) !Result {
    const C: usize = if (chunk == 0) 1 else chunk;
    const out = try gpa.alloc(f64, T * dv);
    errdefer gpa.free(out);
    const state = try gpa.alloc(f64, dk * dv);
    errdefer gpa.free(state);
    for (0..dk * dv) |i| state[i] = state0[i];
    const cum = try gpa.alloc(f64, C * dk);
    defer gpa.free(cum);
    const attn = try gpa.alloc(f64, C * C);
    defer gpa.free(attn);
    var base: usize = 0;
    while (base < T) : (base += C) {
        const len: usize = if (base + C <= T) C else T - base;
        chunkCumsum(log_alpha[base * dk .. (base + len) * dk], cum[0 .. len * dk], len, dk);
        // Intra-chunk decayed attention matrix A[i][j], j<=i.
        for (0..C * C) |i| attn[i] = 0.0;
        var i: usize = 0;
        while (i < len) : (i += 1) {
            var j: usize = 0;
            while (j <= i) : (j += 1) {
                var acc: f64 = 0.0;
                var d: usize = 0;
                while (d < dk) : (d += 1) {
                    const diff: f64 = cum[i * dk + d] - cum[j * dk + d];
                    acc += q[(base + i) * dk + d] * k[(base + j) * dk + d] * @exp(diff);
                }
                attn[i * C + j] = acc;
            }
        }
        // Outputs: inter-chunk (decayed S0) + intra-chunk.
        i = 0;
        while (i < len) : (i += 1) {
            var e: usize = 0;
            while (e < dv) : (e += 1) {
                var acc: f64 = 0.0;
                var d: usize = 0;
                while (d < dk) : (d += 1) {
                    acc += q[(base + i) * dk + d] * @exp(cum[i * dk + d]) * state[d * dv + e];
                }
                var j: usize = 0;
                while (j <= i) : (j += 1) acc += attn[i * C + j] * v[(base + j) * dv + e];
                out[(base + i) * dv + e] = acc;
            }
        }
        // State transition across the chunk.
        const new_state = try gpa.alloc(f64, dk * dv);
        defer gpa.free(new_state);
        var d: usize = 0;
        while (d < dk) : (d += 1) {
            const decay_last: f64 = @exp(cum[(len - 1) * dk + d]);
            var e: usize = 0;
            while (e < dv) : (e += 1) {
                var acc: f64 = decay_last * state[d * dv + e];
                var j: usize = 0;
                while (j < len) : (j += 1) {
                    const w: f64 = @exp(cum[(len - 1) * dk + d] - cum[j * dk + d]);
                    acc += w * k[(base + j) * dk + d] * v[(base + j) * dv + e];
                }
                new_state[d * dv + e] = acc;
            }
        }
        for (0..dk * dv) |idx| state[idx] = new_state[idx];
    }
    return .{ .out = out, .state = state };
}

/// Reverse-mode gradient of L = sum_t <do_t, o_t> through the recurrence.
/// Adjoint G_t = dL/dS_t obeys G_t = G_{t+1} .* alpha_{t+1} + q_t (x) do_t,
/// dlog_alpha_t[d] = sum_e G_t[d][e] * alpha_t[d] * S_{t-1}[d][e].
pub fn backwardSequential(gpa: std.mem.Allocator, q: []const f64, k: []const f64, v: []const f64, log_alpha: []const f64, dout: []const f64, dk: usize, dv: usize, T: usize, state0: []const f64) !Grad {
    const hist = try gpa.alloc(f64, (T + 1) * dk * dv);
    defer gpa.free(hist);
    for (0..dk * dv) |i| hist[i] = state0[i];
    var t: usize = 0;
    while (t < T) : (t += 1) {
        var d: usize = 0;
        while (d < dk) : (d += 1) {
            const a: f64 = @exp(log_alpha[t * dk + d]);
            var e: usize = 0;
            while (e < dv) : (e += 1) {
                const idx: usize = d * dv + e;
                hist[(t + 1) * dk * dv + idx] = a * hist[t * dk * dv + idx] + k[t * dk + d] * v[t * dv + e];
            }
        }
    }
    const dq = try gpa.alloc(f64, T * dk);
    errdefer gpa.free(dq);
    const dkk = try gpa.alloc(f64, T * dk);
    errdefer gpa.free(dkk);
    const dvv = try gpa.alloc(f64, T * dv);
    errdefer gpa.free(dvv);
    const dla = try gpa.alloc(f64, T * dk);
    errdefer gpa.free(dla);
    const ds0 = try gpa.alloc(f64, dk * dv);
    errdefer gpa.free(ds0);
    for (0..T * dk) |i| {
        dq[i] = 0.0;
        dkk[i] = 0.0;
        dla[i] = 0.0;
    }
    for (0..T * dv) |i| dvv[i] = 0.0;
    for (0..dk * dv) |i| ds0[i] = 0.0;
    var G: [256]f64 = @splat(0.0);
    std.debug.assert(dk * dv <= 256);
    var ti: usize = T;
    while (ti > 0) {
        ti -= 1;
        const tt: usize = ti;
        // G_t = propagated adjoint + q_t outer do_t
        var d: usize = 0;
        while (d < dk) : (d += 1) {
            var e: usize = 0;
            while (e < dv) : (e += 1) G[d * dv + e] += q[tt * dk + d] * dout[tt * dv + e];
        }
        // dq_t = S_t^T do_t ; dk_t = G_t v_t ; dv_t = G_t^T k_t
        d = 0;
        while (d < dk) : (d += 1) {
            var acc_q: f64 = 0.0;
            var acc_k: f64 = 0.0;
            var e: usize = 0;
            while (e < dv) : (e += 1) {
                acc_q += hist[(tt + 1) * dk * dv + d * dv + e] * dout[tt * dv + e];
                acc_k += G[d * dv + e] * v[tt * dv + e];
            }
            dq[tt * dk + d] = acc_q;
            dkk[tt * dk + d] = acc_k;
        }
        var e: usize = 0;
        while (e < dv) : (e += 1) {
            var acc_v: f64 = 0.0;
            var dd: usize = 0;
            while (dd < dk) : (dd += 1) acc_v += G[dd * dv + e] * k[tt * dk + dd];
            dvv[tt * dv + e] = acc_v;
        }
        // dlog_alpha and propagate G to S_{t-1}
        d = 0;
        while (d < dk) : (d += 1) {
            const a: f64 = @exp(log_alpha[tt * dk + d]);
            var acc: f64 = 0.0;
            var ee: usize = 0;
            while (ee < dv) : (ee += 1) acc += G[d * dv + ee] * a * hist[tt * dk * dv + d * dv + ee];
            dla[tt * dk + d] = acc;
            var e2: usize = 0;
            while (e2 < dv) : (e2 += 1) G[d * dv + e2] *= a;
        }
    }
    for (0..dk * dv) |i| ds0[i] = G[i];
    return .{ .dq = dq, .dk = dkk, .dv = dvv, .dlog_alpha = dla, .dstate0 = ds0 };
}

fn detVal(seed: usize, i: usize) f64 {
    const x: f64 = @floatFromInt((i * 37 + seed * 101) % 89);
    return @sin(x * 0.37) * 0.7 + @cos(x * 0.11) * 0.3;
}

fn fillDet(buf: []f64, seed: usize, scale: f64) void {
    for (buf, 0..) |*x, i| x.* = detVal(seed, i) * scale;
}

test "gateLogAlpha and sigmoid identities" {
    const gpa = std.testing.allocator;
    _ = gpa;
    try std.testing.expectApproxEqAbs(0.5, sigmoid(0.0), 1e-15);
    try std.testing.expectApproxEqAbs(-0.6931471805599453, gateLogAlpha(0.0), 1e-12);
    try std.testing.expectApproxEqAbs(@log(sigmoid(2.0)), gateLogAlpha(2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@log(sigmoid(-3.0)), gateLogAlpha(-3.0), 1e-12);
    try std.testing.expect(gateLogAlpha(5.0) < 0.0 and gateLogAlpha(5.0) > -0.01);
    try std.testing.expect(gateLogAlpha(-5.0) < -4.9);
    try std.testing.expect(sigmoid(20.0) > 0.999999);
    try std.testing.expect(sigmoid(-20.0) < 1e-8);
}

test "chunkCumsum matches serial scan" {
    const gpa = std.testing.allocator;
    const dk: usize = 3;
    const len: usize = 13;
    const inp = try gpa.alloc(f64, len * dk);
    defer gpa.free(inp);
    const cum = try gpa.alloc(f64, len * dk);
    defer gpa.free(cum);
    fillDet(inp, 1, 0.2);
    for (inp) |*x| x.* = -@abs(x.*);
    chunkCumsum(inp, cum, len, dk);
    var d: usize = 0;
    while (d < dk) : (d += 1) {
        var run: f64 = 0.0;
        var t: usize = 0;
        while (t < len) : (t += 1) {
            run += inp[t * dk + d];
            try std.testing.expectApproxEqAbs(run, cum[t * dk + d], 1e-12);
        }
    }
    try std.testing.expect(cum[(len - 1) * dk] < 0.0);
    try std.testing.expect(cum[0] == inp[0]);
}

test "chunked equals sequential for many chunk sizes" {
    const gpa = std.testing.allocator;
    const dk: usize = 4;
    const dv: usize = 3;
    const T: usize = 17;
    const q = try gpa.alloc(f64, T * dk);
    defer gpa.free(q);
    const k = try gpa.alloc(f64, T * dk);
    defer gpa.free(k);
    const v = try gpa.alloc(f64, T * dv);
    defer gpa.free(v);
    const la = try gpa.alloc(f64, T * dk);
    defer gpa.free(la);
    const s0 = try gpa.alloc(f64, dk * dv);
    defer gpa.free(s0);
    fillDet(q, 2, 0.8);
    fillDet(k, 3, 0.8);
    fillDet(v, 4, 1.0);
    fillDet(s0, 5, 0.5);
    for (la, 0..) |*x, i| x.* = gateLogAlpha(detVal(6, i) * 2.0);
    var seq = try sequentialForward(gpa, q, k, v, la, dk, dv, T, s0);
    defer seq.deinit(gpa);
    const sizes = [_]usize{ 1, 2, 3, 5, 16, 17, 64 };
    for (sizes) |C| {
        var ch = try chunkedForward(gpa, q, k, v, la, dk, dv, T, C, s0);
        defer ch.deinit(gpa);
        for (0..T * dv) |i| try std.testing.expectApproxEqAbs(seq.out[i], ch.out[i], 1e-10);
        for (0..dk * dv) |i| try std.testing.expectApproxEqAbs(seq.state[i], ch.state[i], 1e-10);
    }
}

test "alpha=1 reduces to plain linear attention" {
    const gpa = std.testing.allocator;
    const dk: usize = 2;
    const dv: usize = 2;
    const T: usize = 3;
    const q = [_]f64{ 1, 0, 0, 1, 1, 1 };
    const k = [_]f64{ 1, 0, 0, 1, 1, 0 };
    const v = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const la = [_]f64{ 0, 0, 0, 0, 0, 0 };
    const s0 = [_]f64{ 0, 0, 0, 0 };
    var r = try chunkedForward(gpa, &q, &k, &v, &la, dk, dv, T, 2, &s0);
    defer r.deinit(gpa);
    // S1=[[1,2],[0,0]] o1=[1,2]; S2=[[1,2],[3,4]] o2=[3,4];
    // S3=[[6,8],[3,4]] o3=[9,12]
    try std.testing.expectApproxEqAbs(1.0, r.out[0], 1e-12);
    try std.testing.expectApproxEqAbs(2.0, r.out[1], 1e-12);
    try std.testing.expectApproxEqAbs(3.0, r.out[2], 1e-12);
    try std.testing.expectApproxEqAbs(4.0, r.out[3], 1e-12);
    try std.testing.expectApproxEqAbs(9.0, r.out[4], 1e-12);
    try std.testing.expectApproxEqAbs(12.0, r.out[5], 1e-12);
    try std.testing.expectApproxEqAbs(6.0, r.state[0], 1e-12);
    try std.testing.expectApproxEqAbs(3.0, r.state[2], 1e-12);
}

test "strong decay erases history and initial state" {
    const gpa = std.testing.allocator;
    const dk: usize = 2;
    const dv: usize = 2;
    const T: usize = 4;
    const q = [_]f64{ 1, 1, 1, 1, 1, 1, 1, 1 };
    const k = [_]f64{ 1, 0, 0, 1, 1, 0, 0, 1 };
    const v = [_]f64{ 1, 0, 0, 1, 2, 0, 0, 2 };
    const la = [_]f64{ -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0, -30.0 };
    const s0 = [_]f64{ 10, 10, 10, 10 };
    var r = try chunkedForward(gpa, q[0..], k[0..], v[0..], la[0..], dk, dv, T, 4, &s0);
    defer r.deinit(gpa);
    // Each step alpha~0 so o_t ~ q_t^T (k_t outer v_t)
    try std.testing.expectApproxEqAbs(1.0, r.out[0], 1e-6);
    try std.testing.expectApproxEqAbs(0.0, r.out[1], 1e-6);
    try std.testing.expectApproxEqAbs(1.0, r.out[3], 1e-6);
    try std.testing.expectApproxEqAbs(2.0, r.out[4], 1e-6);
    try std.testing.expectApproxEqAbs(0.0, r.out[5], 1e-6);
    try std.testing.expectApproxEqAbs(0.0, r.out[6], 1e-6);
    try std.testing.expectApproxEqAbs(2.0, r.out[7], 1e-6);
    try std.testing.expect(@abs(r.state[0] - 0.0) < 1e-6);
    try std.testing.expect(@abs(r.state[3] - 2.0) < 1e-6);
}

test "zero query or zero key gives zero output" {
    const gpa = std.testing.allocator;
    const dk: usize = 3;
    const dv: usize = 2;
    const T: usize = 5;
    const q = try gpa.alloc(f64, T * dk);
    defer gpa.free(q);
    const k = try gpa.alloc(f64, T * dk);
    defer gpa.free(k);
    const v = try gpa.alloc(f64, T * dv);
    defer gpa.free(v);
    const la = try gpa.alloc(f64, T * dk);
    defer gpa.free(la);
    const s0 = try gpa.alloc(f64, dk * dv);
    defer gpa.free(s0);
    fillDet(k, 7, 1.0);
    fillDet(v, 8, 1.0);
    fillDet(s0, 9, 1.0);
    for (la) |*x| x.* = -0.3;
    for (q) |*x| x.* = 0.0;
    var r1 = try chunkedForward(gpa, q, k, v, la, dk, dv, T, 2, s0);
    defer r1.deinit(gpa);
    for (r1.out) |x| try std.testing.expectApproxEqAbs(0.0, x, 1e-15);
    fillDet(q, 10, 1.0);
    for (k) |*x| x.* = 0.0;
    for (s0) |*x| x.* = 0.0;
    var r2 = try sequentialForward(gpa, q, k, v, la, dk, dv, T, s0);
    defer r2.deinit(gpa);
    for (r2.out) |x| try std.testing.expectApproxEqAbs(0.0, x, 1e-15);
    for (r2.state) |x| try std.testing.expectApproxEqAbs(0.0, x, 1e-15);
}

test "backward matches finite differences" {
    const gpa = std.testing.allocator;
    const dk: usize = 2;
    const dv: usize = 2;
    const T: usize = 3;
    const q0 = try gpa.alloc(f64, T * dk);
    defer gpa.free(q0);
    const k0 = try gpa.alloc(f64, T * dk);
    defer gpa.free(k0);
    const v0 = try gpa.alloc(f64, T * dv);
    defer gpa.free(v0);
    const la0 = try gpa.alloc(f64, T * dk);
    defer gpa.free(la0);
    const s0 = try gpa.alloc(f64, dk * dv);
    defer gpa.free(s0);
    const dout = try gpa.alloc(f64, T * dv);
    defer gpa.free(dout);
    fillDet(q0, 11, 0.7);
    fillDet(k0, 12, 0.7);
    fillDet(v0, 13, 0.9);
    fillDet(s0, 14, 0.4);
    fillDet(dout, 15, 0.8);
    for (la0, 0..) |*x, i| x.* = gateLogAlpha(detVal(16, i));
    var grad = try backwardSequential(gpa, q0, k0, v0, la0, dout, dk, dv, T, s0);
    defer grad.deinit(gpa);
    const eps: f64 = 1e-6;
    const loss = struct {
        fn eval(g: std.mem.Allocator, q: []const f64, k: []const f64, v: []const f64, la: []const f64, s: []const f64, d: []const f64) !f64 {
            var r = try sequentialForward(g, q, k, v, la, 2, 2, 3, s);
            defer r.deinit(g);
            var acc: f64 = 0.0;
            for (0..r.out.len) |i| acc += d[i] * r.out[i];
            return acc;
        }
    }.eval;
    // Perturb one coordinate in each tensor family.
    {
        const qc = try gpa.alloc(f64, q0.len);
        defer gpa.free(qc);
        @memcpy(qc, q0);
        qc[1] += eps;
        const lp = try loss(gpa, qc, k0, v0, la0, s0, dout);
        qc[1] -= 2 * eps;
        const lm = try loss(gpa, qc, k0, v0, la0, s0, dout);
        try std.testing.expectApproxEqAbs(grad.dq[1], (lp - lm) / (2 * eps), 1e-5);
    }
    {
        const kc = try gpa.alloc(f64, k0.len);
        defer gpa.free(kc);
        @memcpy(kc, k0);
        kc[3] += eps;
        const lp = try loss(gpa, q0, kc, v0, la0, s0, dout);
        kc[3] -= 2 * eps;
        const lm = try loss(gpa, q0, kc, v0, la0, s0, dout);
        try std.testing.expectApproxEqAbs(grad.dk[3], (lp - lm) / (2 * eps), 1e-5);
    }
    {
        const vc = try gpa.alloc(f64, v0.len);
        defer gpa.free(vc);
        @memcpy(vc, v0);
        vc[2] += eps;
        const lp = try loss(gpa, q0, k0, vc, la0, s0, dout);
        vc[2] -= 2 * eps;
        const lm = try loss(gpa, q0, k0, vc, la0, s0, dout);
        try std.testing.expectApproxEqAbs(grad.dv[2], (lp - lm) / (2 * eps), 1e-5);
    }
    {
        const lc = try gpa.alloc(f64, la0.len);
        defer gpa.free(lc);
        @memcpy(lc, la0);
        lc[0] += eps;
        const lp = try loss(gpa, q0, k0, v0, lc, s0, dout);
        lc[0] -= 2 * eps;
        const lm = try loss(gpa, q0, k0, v0, lc, s0, dout);
        try std.testing.expectApproxEqAbs(grad.dlog_alpha[0], (lp - lm) / (2 * eps), 1e-5);
        try std.testing.expect(@abs(grad.dstate0[0]) > 0.0 or @abs(grad.dstate0[1]) > 0.0);
    }
}

test "chunk boundary state carryover and T=1 edge" {
    const gpa = std.testing.allocator;
    const dk: usize = 2;
    const dv: usize = 3;
    const T: usize = 1;
    const q = [_]f64{ 0.5, -1.0 };
    const k = [_]f64{ 2.0, 0.25 };
    const v = [_]f64{ 1.0, 2.0, 3.0 };
    const la = [_]f64{ gateLogAlpha(0.0), gateLogAlpha(1.0) };
    const s0 = [_]f64{ 1, 0, 0, 0, 1, 0 };
    var a = try sequentialForward(gpa, &q, &k, &v, &la, dk, dv, T, &s0);
    defer a.deinit(gpa);
    var b = try chunkedForward(gpa, &q, &k, &v, &la, dk, dv, T, 16, &s0);
    defer b.deinit(gpa);
    for (0..dv) |i| try std.testing.expectApproxEqAbs(a.out[i], b.out[i], 1e-12);
    for (0..dk * dv) |i| try std.testing.expectApproxEqAbs(a.state[i], b.state[i], 1e-12);
    // Hand check state[0][0] = 0.5*1 + 2*1 = 2.5
    try std.testing.expectApproxEqAbs(2.5, a.state[0], 1e-12);
    try std.testing.expectApproxEqAbs(4.0, a.state[1], 1e-12);
    try std.testing.expectApproxEqAbs(6.0, a.state[2], 1e-12);
}

test "per-dimension decay rates stay independent" {
    const gpa = std.testing.allocator;
    const dk: usize = 2;
    const dv: usize = 1;
    const T: usize = 3;
    // dim0: alpha=1 (never forgets), dim1: alpha~0 (forgets instantly)
    const q = [_]f64{ 1, 1, 1, 1, 1, 1 };
    const k = [_]f64{ 1, 1, 1, 1, 1, 1 };
    const v = [_]f64{ 1, 10, 100 };
    const la = [_]f64{ 0, -30, 0, -30, 0, -30 };
    const s0 = [_]f64{ 0, 0 };
    var r = try chunkedForward(gpa, &q, &k, &v, &la, dk, dv, T, 2, &s0);
    defer r.deinit(gpa);
    try std.testing.expectApproxEqAbs(2.0, r.out[0], 1e-6);
    try std.testing.expectApproxEqAbs(21.0, r.out[1], 1e-6);
    try std.testing.expectApproxEqAbs(211.0, r.out[2], 1e-6);
    try std.testing.expectApproxEqAbs(111.0, r.state[0], 1e-6);
    try std.testing.expectApproxEqAbs(100.0, r.state[1], 1e-6);
}
