//! TOPIC: [ml and neural nets] Multi-Head Latent Attention (MLA) with low-rank KV compression and decoupled RoPE

const std = @import("std");

pub const Mat = struct {
    rows: usize,
    cols: usize,
    data: []const f64,

    pub fn get(self: Mat, r: usize, c: usize) f64 {
        return self.data[r * self.cols + c];
    }
};

fn dot(a: []const f64, b: []const f64) f64 {
    var s: f64 = 0.0;
    for (a, b) |x, y| s += x * y;
    return s;
}

fn matvecRow(w: Mat, r: usize, x: []const f64) f64 {
    var s: f64 = 0.0;
    const base = r * w.cols;
    var j: usize = 0;
    while (j < w.cols) : (j += 1) s += w.data[base + j] * x[j];
    return s;
}

fn ropeTheta(dim: usize, i: usize, base: f64) f64 {
    const e = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(dim));
    return std.math.pow(f64, base, e);
}

pub fn ropeApply(x: []f64, pos: usize, base: f64) void {
    const d = x.len;
    var i: usize = 0;
    while (i + 1 < d) : (i += 2) {
        const theta = ropeTheta(d, i, base);
        const ang = @as(f64, @floatFromInt(pos)) * theta;
        const c = @cos(ang);
        const s = @sin(ang);
        const x0 = x[i];
        const x1 = x[i + 1];
        x[i] = x0 * c - x1 * s;
        x[i + 1] = x0 * s + x1 * c;
    }
}

pub fn softmaxInPlace(row: []f64) void {
    var mx: f64 = row[0];
    for (row) |v| mx = @max(mx, v);
    var sum: f64 = 0.0;
    for (row) |*v| {
        v.* = @exp(v.* - mx);
        sum += v.*;
    }
    const inv = 1.0 / sum;
    for (row) |*v| v.* *= inv;
}

pub const MlaConfig = struct {
    d_model: usize,
    d_c: usize,
    n_h: usize,
    d_h: usize,
    d_r: usize,

    pub fn kvDim(self: MlaConfig) usize {
        return self.n_h * self.d_h;
    }
    pub fn latentSize(self: MlaConfig) usize {
        return self.d_c + self.d_r;
    }
    pub fn fullKvSize(self: MlaConfig) usize {
        return 2 * self.n_h * self.d_h;
    }
};

pub const MlaWeights = struct {
    w_dkv: Mat,
    w_uk: Mat,
    w_uv: Mat,
    w_kr: Mat,
    w_dq: Mat,
    w_uq: Mat,
    w_qr: Mat,
    w_o: Mat,
};

pub const KvCache = struct {
    c_kv: []f64,
    k_r: []f64,
    n: usize,
    pub fn deinit(self: *KvCache, gpa: std.mem.Allocator) void {
        gpa.free(self.c_kv);
        gpa.free(self.k_r);
        self.* = undefined;
    }
};

pub fn buildKvCache(gpa: std.mem.Allocator, cfg: MlaConfig, w: MlaWeights, x_seq: []const f64, n: usize, rope_base: f64) !KvCache {
    const c_kv = try gpa.alloc(f64, n * cfg.d_c);
    errdefer gpa.free(c_kv);
    const k_r = try gpa.alloc(f64, n * cfg.d_r);
    errdefer gpa.free(k_r);
    var t: usize = 0;
    while (t < n) : (t += 1) {
        const x = x_seq[t * cfg.d_model ..][0..cfg.d_model];
        var j: usize = 0;
        while (j < cfg.d_c) : (j += 1) c_kv[t * cfg.d_c + j] = matvecRow(w.w_dkv, j, x);
        var r: usize = 0;
        while (r < cfg.d_r) : (r += 1) k_r[t * cfg.d_r + r] = matvecRow(w.w_kr, r, x);
        ropeApply(k_r[t * cfg.d_r ..][0..cfg.d_r], t, rope_base);
    }
    return .{ .c_kv = c_kv, .k_r = k_r, .n = n };
}

pub fn mlaForward(gpa: std.mem.Allocator, cfg: MlaConfig, w: MlaWeights, x_q: []const f64, q_pos: usize, cache: KvCache, rope_base: f64) ![]f64 {
    const kv_dim = cfg.kvDim();
    const dv = cfg.d_r;

    const q_c = try gpa.alloc(f64, cfg.d_c);
    defer gpa.free(q_c);
    var j: usize = 0;
    while (j < cfg.d_c) : (j += 1) q_c[j] = matvecRow(w.w_dq, j, x_q);

    const q_h = try gpa.alloc(f64, kv_dim);
    defer gpa.free(q_h);
    var h: usize = 0;
    while (h < cfg.n_h) : (h += 1) {
        var k: usize = 0;
        while (k < cfg.d_h) : (k += 1) q_h[h * cfg.d_h + k] = matvecRow(w.w_uq, h * cfg.d_h + k, q_c);
    }

    const q_r = try gpa.alloc(f64, cfg.n_h * dv);
    defer gpa.free(q_r);
    h = 0;
    while (h < cfg.n_h) : (h += 1) {
        var k: usize = 0;
        while (k < dv) : (k += 1) q_r[h * dv + k] = matvecRow(w.w_qr, h * dv + k, x_q);
        ropeApply(q_r[h * dv ..][0..dv], q_pos, rope_base);
    }

    const n = cache.n;
    const scores = try gpa.alloc(f64, cfg.n_h * n);
    defer gpa.free(scores);
    const kc = try gpa.alloc(f64, cfg.d_h);
    defer gpa.free(kc);
    h = 0;
    while (h < cfg.n_h) : (h += 1) {
        var t: usize = 0;
        while (t < n) : (t += 1) {
            const c = cache.c_kv[t * cfg.d_c ..][0..cfg.d_c];
            var k: usize = 0;
            while (k < cfg.d_h) : (k += 1) kc[k] = matvecRow(w.w_uk, h * cfg.d_h + k, c);
            const s_content = dot(q_h[h * cfg.d_h ..][0..cfg.d_h], kc);
            const s_rope = dot(q_r[h * dv ..][0..dv], cache.k_r[t * cfg.d_r ..][0..cfg.d_r]);
            scores[h * n + t] = s_content + s_rope;
        }
    }

    h = 0;
    while (h < cfg.n_h) : (h += 1) softmaxInPlace(scores[h * n ..][0..n]);

    const out_h = try gpa.alloc(f64, kv_dim);
    defer gpa.free(out_h);
    const vc = try gpa.alloc(f64, cfg.d_h);
    defer gpa.free(vc);
    h = 0;
    while (h < cfg.n_h) : (h += 1) {
        var k: usize = 0;
        while (k < cfg.d_h) : (k += 1) out_h[h * cfg.d_h + k] = 0.0;
        var t: usize = 0;
        while (t < n) : (t += 1) {
            const c = cache.c_kv[t * cfg.d_c ..][0..cfg.d_c];
            var kk: usize = 0;
            while (kk < cfg.d_h) : (kk += 1) vc[kk] = matvecRow(w.w_uv, h * cfg.d_h + kk, c);
            const p = scores[h * n + t];
            kk = 0;
            while (kk < cfg.d_h) : (kk += 1) out_h[h * cfg.d_h + kk] += p * vc[kk];
        }
    }

    const out = try gpa.alloc(f64, cfg.d_model);
    j = 0;
    while (j < cfg.d_model) : (j += 1) out[j] = matvecRow(w.w_o, j, out_h);
    return out;
}

fn fillPattern(buf: []f64, seed: f64, scale: f64) void {
    for (buf, 0..) |*v, i| {
        const x = @as(f64, @floatFromInt(i)) + seed;
        v.* = scale * @sin(x * 0.7);
    }
}

const TestSetup = struct {
    cfg: MlaConfig,
    bufs: [8][]f64,
    w: MlaWeights,
    fn deinit(self: TestSetup, gpa: std.mem.Allocator) void {
        for (self.bufs) |b| gpa.free(b);
    }
};

fn makeSetup(gpa: std.mem.Allocator, scale: f64) !TestSetup {
    const cfg = MlaConfig{ .d_model = 8, .d_c = 4, .n_h = 2, .d_h = 3, .d_r = 2 };
    var bufs: [8][]f64 = undefined;
    const sizes = [_]usize{
        cfg.d_c * cfg.d_model,
        cfg.kvDim() * cfg.d_c,
        cfg.kvDim() * cfg.d_c,
        cfg.d_r * cfg.d_model,
        cfg.d_c * cfg.d_model,
        cfg.kvDim() * cfg.d_c,
        cfg.n_h * cfg.d_r * cfg.d_model,
        cfg.d_model * cfg.kvDim(),
    };
    for (sizes, 0..) |s, i| {
        bufs[i] = try gpa.alloc(f64, s);
        fillPattern(bufs[i], @as(f64, @floatFromInt(i)) * 13.0, scale);
    }
    const w = MlaWeights{
        .w_dkv = .{ .rows = cfg.d_c, .cols = cfg.d_model, .data = bufs[0] },
        .w_uk = .{ .rows = cfg.kvDim(), .cols = cfg.d_c, .data = bufs[1] },
        .w_uv = .{ .rows = cfg.kvDim(), .cols = cfg.d_c, .data = bufs[2] },
        .w_kr = .{ .rows = cfg.d_r, .cols = cfg.d_model, .data = bufs[3] },
        .w_dq = .{ .rows = cfg.d_c, .cols = cfg.d_model, .data = bufs[4] },
        .w_uq = .{ .rows = cfg.kvDim(), .cols = cfg.d_c, .data = bufs[5] },
        .w_qr = .{ .rows = cfg.n_h * cfg.d_r, .cols = cfg.d_model, .data = bufs[6] },
        .w_o = .{ .rows = cfg.d_model, .cols = cfg.kvDim(), .data = bufs[7] },
    };
    return .{ .cfg = cfg, .bufs = bufs, .w = w };
}

test "rope identity at pos zero and rotation at pos one" {
    var x = [_]f64{ 1.0, 0.0 };
    ropeApply(&x, 0, 10000.0);
    try std.testing.expectApproxEqAbs(1.0, x[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, x[1], 1e-12);
    var y = [_]f64{ 1.0, 0.0 };
    ropeApply(&y, 1, 10000.0);
    try std.testing.expectApproxEqAbs(@cos(1.0), y[0], 1e-12);
    try std.testing.expectApproxEqAbs(@sin(1.0), y[1], 1e-12);
}

test "rope preserves norm" {
    var x = [_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    var n0: f64 = 0.0;
    for (x) |v| n0 += v * v;
    ropeApply(&x, 7, 10000.0);
    var n1: f64 = 0.0;
    for (x) |v| n1 += v * v;
    try std.testing.expectApproxEqAbs(n0, n1, 1e-9);
    try std.testing.expect(n1 > 0.0);
}

test "rope theta exact values" {
    try std.testing.expectApproxEqAbs(1.0, ropeTheta(4, 0, 10000.0), 1e-15);
    try std.testing.expectApproxEqAbs(0.01, ropeTheta(4, 1, 10000.0), 1e-15);
    try std.testing.expectApproxEqAbs(1e-4, ropeTheta(4, 2, 10000.0), 1e-18);
}

test "matvec row dot" {
    const data = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const w = Mat{ .rows = 2, .cols = 3, .data = &data };
    try std.testing.expectApproxEqAbs(14.0, matvecRow(w, 0, &[_]f64{ 1, 2, 3 }), 1e-12);
    try std.testing.expectApproxEqAbs(32.0, matvecRow(w, 1, &[_]f64{ 1, 2, 3 }), 1e-12);
    try std.testing.expectApproxEqAbs(6.0, w.get(1, 2), 1e-12);
}

test "compression ratio" {
    const cfg = MlaConfig{ .d_model = 8, .d_c = 4, .n_h = 2, .d_h = 3, .d_r = 2 };
    try std.testing.expectEqual(@as(usize, 6), cfg.latentSize());
    try std.testing.expectEqual(@as(usize, 12), cfg.fullKvSize());
    try std.testing.expect(cfg.latentSize() < cfg.fullKvSize());
    try std.testing.expectEqual(@as(usize, 6), cfg.kvDim());
}

test "softmax sums to one and is monotone" {
    var row = [_]f64{ 1.0, 2.0, 3.0, 0.5 };
    softmaxInPlace(&row);
    var s: f64 = 0.0;
    for (row) |v| s += v;
    try std.testing.expectApproxEqAbs(1.0, s, 1e-12);
    try std.testing.expect(row[2] > row[1]);
    try std.testing.expect(row[1] > row[0]);
    try std.testing.expect(row[0] > row[3]);
    try std.testing.expectApproxEqAbs(@exp(1.0), row[2] / row[1], 1e-10);
    try std.testing.expectApproxEqAbs(@exp(-1.0), row[1] / row[2], 1e-10);
    var big = [_]f64{ 1000.0, 1001.0, 1002.0 };
    softmaxInPlace(&big);
    try std.testing.expect(std.math.isFinite(big[0]));
    try std.testing.expectApproxEqAbs(@exp(1.0), big[2] / big[1], 1e-10);
    try std.testing.expectApproxEqAbs(@exp(-1.0), big[0] / big[1], 1e-10);
}

test "kv cache shapes and rope applied at pos zero" {
    const gpa = std.testing.allocator;
    const setup = try makeSetup(gpa, 0.1);
    defer setup.deinit(gpa);
    const n = 5;
    const x_seq = try gpa.alloc(f64, n * setup.cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 3.0, 0.5);
    var cache = try buildKvCache(gpa, setup.cfg, setup.w, x_seq, n, 10000.0);
    defer cache.deinit(gpa);
    try std.testing.expectEqual(n * setup.cfg.d_c, cache.c_kv.len);
    try std.testing.expectEqual(n * setup.cfg.d_r, cache.k_r.len);
    const x0 = x_seq[0..setup.cfg.d_model];
    var raw: [2]f64 = .{ 0.0, 0.0 };
    for (0..2) |r| raw[r] = matvecRow(setup.w.w_kr, r, x0);
    try std.testing.expectApproxEqAbs(raw[0], cache.k_r[0], 1e-12);
    try std.testing.expectApproxEqAbs(raw[1], cache.k_r[1], 1e-12);
}

test "kv cache rope applied at correct position" {
    const gpa = std.testing.allocator;
    const setup = try makeSetup(gpa, 0.1);
    defer setup.deinit(gpa);
    const n = 3;
    const x_seq = try gpa.alloc(f64, n * setup.cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 3.0, 0.5);
    var cache = try buildKvCache(gpa, setup.cfg, setup.w, x_seq, n, 10000.0);
    defer cache.deinit(gpa);
    const x1 = x_seq[setup.cfg.d_model..][0..setup.cfg.d_model];
    var raw: [2]f64 = .{ 0.0, 0.0 };
    for (0..2) |r| raw[r] = matvecRow(setup.w.w_kr, r, x1);
    ropeApply(&raw, 1, 10000.0);
    try std.testing.expectApproxEqAbs(raw[0], cache.k_r[2], 1e-12);
    try std.testing.expectApproxEqAbs(raw[1], cache.k_r[3], 1e-12);
}

test "forward single position equals output projection of value" {
    const gpa = std.testing.allocator;
    const setup = try makeSetup(gpa, 0.1);
    defer setup.deinit(gpa);
    const x_seq = try gpa.alloc(f64, setup.cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 1.0, 0.5);
    var cache = try buildKvCache(gpa, setup.cfg, setup.w, x_seq, 1, 10000.0);
    defer cache.deinit(gpa);
    const out = try mlaForward(gpa, setup.cfg, setup.w, x_seq, 0, cache, 10000.0);
    defer gpa.free(out);
    const c = cache.c_kv[0..setup.cfg.d_c];
    var v: [6]f64 = @splat(0.0);
    for (0..6) |k| v[k] = matvecRow(setup.w.w_uv, k, c);
    for (0..setup.cfg.d_model) |j| {
        var s: f64 = 0.0;
        for (0..6) |k| s += setup.w.w_o.get(j, k) * v[k];
        try std.testing.expectApproxEqAbs(s, out[j], 1e-10);
    }
}

test "forward deterministic across runs" {
    const gpa = std.testing.allocator;
    const setup = try makeSetup(gpa, 0.2);
    defer setup.deinit(gpa);
    const n = 4;
    const x_seq = try gpa.alloc(f64, n * setup.cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 5.0, 0.4);
    var cache = try buildKvCache(gpa, setup.cfg, setup.w, x_seq, n, 10000.0);
    defer cache.deinit(gpa);
    const q = x_seq[0..setup.cfg.d_model];
    const a = try mlaForward(gpa, setup.cfg, setup.w, q, 0, cache, 10000.0);
    defer gpa.free(a);
    const b = try mlaForward(gpa, setup.cfg, setup.w, q, 0, cache, 10000.0);
    defer gpa.free(b);
    for (a, b) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-14);
}

test "zero weights produce zero output" {
    const gpa = std.testing.allocator;
    const setup = try makeSetup(gpa, 0.0);
    defer setup.deinit(gpa);
    const n = 3;
    const x_seq = try gpa.alloc(f64, n * setup.cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 2.0, 1.0);
    var cache = try buildKvCache(gpa, setup.cfg, setup.w, x_seq, n, 10000.0);
    defer cache.deinit(gpa);
    const out = try mlaForward(gpa, setup.cfg, setup.w, x_seq[0..setup.cfg.d_model], 0, cache, 10000.0);
    defer gpa.free(out);
    for (out) |v| try std.testing.expectApproxEqAbs(0.0, v, 1e-14);
}

test "decoupled rope: k_r independent of latent down-projection" {
    const gpa = std.testing.allocator;
    const s1 = try makeSetup(gpa, 0.1);
    defer s1.deinit(gpa);
    const s2 = try makeSetup(gpa, 0.1);
    defer s2.deinit(gpa);
    for (s2.bufs[0]) |*v| v.* += 1.0;
    const n = 3;
    const x_seq = try gpa.alloc(f64, n * s1.cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 2.0, 0.3);
    var c1 = try buildKvCache(gpa, s1.cfg, s1.w, x_seq, n, 10000.0);
    defer c1.deinit(gpa);
    var c2 = try buildKvCache(gpa, s2.cfg, s2.w, x_seq, n, 10000.0);
    defer c2.deinit(gpa);
    for (c1.k_r, c2.k_r) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-12);
    var diff: f64 = 0.0;
    for (c1.c_kv, c2.c_kv) |a, b| diff += @abs(a - b);
    try std.testing.expect(diff > 1e-6);
}

test "forward output shape and finiteness" {
    const gpa = std.testing.allocator;
    const setup = try makeSetup(gpa, 0.15);
    defer setup.deinit(gpa);
    const n = 6;
    const x_seq = try gpa.alloc(f64, n * setup.cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 4.0, 0.6);
    var cache = try buildKvCache(gpa, setup.cfg, setup.w, x_seq, n, 10000.0);
    defer cache.deinit(gpa);
    const out = try mlaForward(gpa, setup.cfg, setup.w, x_seq[0..setup.cfg.d_model], 0, cache, 10000.0);
    defer gpa.free(out);
    try std.testing.expectEqual(setup.cfg.d_model, out.len);
    for (out) |v| try std.testing.expect(std.math.isFinite(v));
}

test "forward multi-position matches manual attention" {
    const gpa = std.testing.allocator;
    const setup = try makeSetup(gpa, 0.5);
    defer setup.deinit(gpa);
    const cfg = setup.cfg;
    const n = 3;
    const x_seq = try gpa.alloc(f64, n * cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 2.0, 0.4);
    var cache = try buildKvCache(gpa, cfg, setup.w, x_seq, n, 10000.0);
    defer cache.deinit(gpa);
    const q = x_seq[0..cfg.d_model];
    const q_pos: usize = 1;
    const out = try mlaForward(gpa, cfg, setup.w, q, q_pos, cache, 10000.0);
    defer gpa.free(out);
    var q_c: [4]f64 = @splat(0.0);
    for (0..cfg.d_c) |j| q_c[j] = matvecRow(setup.w.w_dq, j, q);
    var q_h: [6]f64 = @splat(0.0);
    for (0..cfg.kvDim()) |k| q_h[k] = matvecRow(setup.w.w_uq, k, &q_c);
    var q_r: [4]f64 = @splat(0.0);
    for (0..cfg.n_h) |h| {
        for (0..cfg.d_r) |k| q_r[h * cfg.d_r + k] = matvecRow(setup.w.w_qr, h * cfg.d_r + k, q);
        ropeApply(q_r[h * cfg.d_r ..][0..cfg.d_r], q_pos, 10000.0);
    }
    var out_h: [6]f64 = @splat(0.0);
    for (0..cfg.n_h) |h| {
        var scores: [3]f64 = @splat(0.0);
        for (0..n) |t| {
            const c = cache.c_kv[t * cfg.d_c ..][0..cfg.d_c];
            var kc: [3]f64 = @splat(0.0);
            for (0..cfg.d_h) |k| kc[k] = matvecRow(setup.w.w_uk, h * cfg.d_h + k, c);
            var sc: f64 = 0.0;
            for (0..cfg.d_h) |k| sc += q_h[h * cfg.d_h + k] * kc[k];
            var sr: f64 = 0.0;
            for (0..cfg.d_r) |k| sr += q_r[h * cfg.d_r + k] * cache.k_r[t * cfg.d_r + k];
            scores[t] = sc + sr;
        }
        softmaxInPlace(&scores);
        for (0..n) |t| {
            const c = cache.c_kv[t * cfg.d_c ..][0..cfg.d_c];
            var vc: [3]f64 = @splat(0.0);
            for (0..cfg.d_h) |k| vc[k] = matvecRow(setup.w.w_uv, h * cfg.d_h + k, c);
            for (0..cfg.d_h) |k| out_h[h * cfg.d_h + k] += scores[t] * vc[k];
        }
    }
    for (0..cfg.d_model) |j| {
        var s: f64 = 0.0;
        for (0..cfg.kvDim()) |k| s += setup.w.w_o.get(j, k) * out_h[k];
        try std.testing.expectApproxEqAbs(s, out[j], 1e-10);
    }
}

test "rope key contribution changes output" {
    const gpa = std.testing.allocator;
    const setup = try makeSetup(gpa, 0.5);
    defer setup.deinit(gpa);
    const n = 2;
    const x_seq = try gpa.alloc(f64, n * setup.cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 2.0, 0.4);
    var cache = try buildKvCache(gpa, setup.cfg, setup.w, x_seq, n, 10000.0);
    defer cache.deinit(gpa);
    const q = x_seq[0..setup.cfg.d_model];
    const a = try mlaForward(gpa, setup.cfg, setup.w, q, 0, cache, 10000.0);
    defer gpa.free(a);
    for (cache.k_r) |*v| v.* = 0.0;
    const b = try mlaForward(gpa, setup.cfg, setup.w, q, 0, cache, 10000.0);
    defer gpa.free(b);
    var diff: f64 = 0.0;
    for (a, b) |x, y| diff += @abs(x - y);
    try std.testing.expect(diff > 1e-6);
}

test "query rope position changes output" {
    const gpa = std.testing.allocator;
    const setup = try makeSetup(gpa, 0.5);
    defer setup.deinit(gpa);
    const n = 3;
    const x_seq = try gpa.alloc(f64, n * setup.cfg.d_model);
    defer gpa.free(x_seq);
    fillPattern(x_seq, 2.0, 0.4);
    var cache = try buildKvCache(gpa, setup.cfg, setup.w, x_seq, n, 10000.0);
    defer cache.deinit(gpa);
    const q = x_seq[0..setup.cfg.d_model];
    const a = try mlaForward(gpa, setup.cfg, setup.w, q, 0, cache, 10000.0);
    defer gpa.free(a);
    const b = try mlaForward(gpa, setup.cfg, setup.w, q, 1, cache, 10000.0);
    defer gpa.free(b);
    var diff: f64 = 0.0;
    for (a, b) |x, y| diff += @abs(x - y);
    try std.testing.expect(diff > 1e-6);
}
