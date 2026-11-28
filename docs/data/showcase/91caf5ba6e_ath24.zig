const std = @import("std");
const testing = std.testing;
const math = std.math;

/// Configuration for an mLSTM (matrix-memory) cell with exponential gating.
///
/// The cell keeps a matrix memory `C` in R^(d x d), a normalizer `n` in R^d,
/// and a scalar stabilizer `m` to make the exponential gate numerically stable.
/// Reference intuition: xLSTM / mLSTM exponential gating with covariance-like
/// outer-product memory updates (Beck et al., 2024).
pub const Config = struct {
    /// Feature dimension.
    d: usize,
    /// Small constant for numerical stability in divisions.
    eps: f32 = 1e-6,
};

/// Errors produced by the xLSTM cell operations.
pub const Error = error{
    DimensionMismatch,
    ZeroDimension,
};

/// Matrix-memory LSTM state.
///
/// `C` stores d*d values in row-major order: C[i*d + j].
/// `n` stores d values. `m` is the log-gating stabilizer.
pub const State = struct {
    allocator: std.mem.Allocator,
    d: usize,
    c: []f32,
    n: []f32,
    m: f32,

    /// Allocate and zero-initialize a state for dimension `d`.
    pub fn init(allocator: std.mem.Allocator, d: usize) (Error || error{OutOfMemory})!State {
        if (d == 0) return error.ZeroDimension;
        const c = try allocator.alloc(f32, d * d);
        errdefer allocator.free(c);
        const n = try allocator.alloc(f32, d);
        @memset(c, 0.0);
        @memset(n, 0.0);
        return .{ .allocator = allocator, .d = d, .c = c, .n = n, .m = 0.0 };
    }

    /// Release all owned buffers.
    pub fn deinit(self: *State) void {
        self.allocator.free(self.c);
        self.allocator.free(self.n);
        self.c = &.{};
        self.n = &.{};
    }

    /// Reset state to all-zeros (and stabilizer to 0).
    pub fn reset(self: *State) void {
        @memset(self.c, 0.0);
        @memset(self.n, 0.0);
        self.m = 0.0;
    }

    /// Deep-copy this state into a newly allocated state.
    pub fn clone(self: State) (Error || error{OutOfMemory})!State {
        var out = try State.init(self.allocator, self.d);
        @memcpy(out.c, self.c);
        @memcpy(out.n, self.n);
        out.m = self.m;
        return out;
    }
};

/// A stateless xLSTM matrix-memory cell.
///
/// Forward pass (exponential gating, stabilized):
///   m_t = max(log(f_t) + m_{t-1}, i_t)
///   f'_t = exp(log(f_t) + m_{t-1} - m_t)
///   i'_t = exp(i_t - m_t)
///   C_t = f'_t * C_{t-1} + i'_t * (v_t ⊗ k_t)
///   n_t = f'_t * n_{t-1} + i'_t * k_t
///   h_t = (C_t * q_t) / (max(|n_t · q_t|, eps))
pub const XLSTMCell = struct {
    config: Config,

    /// Create a cell for dimension `d`.
    pub fn init(d: usize) Error!XLSTMCell {
        if (d == 0) return error.ZeroDimension;
        return .{ .config = .{ .d = d } };
    }

    /// Compute the softplus: log(1 + exp(x)) in a numerically stable way.
    pub fn softplus(x: f32) f32 {
        if (x > 20.0) return x;
        if (x < -20.0) return @exp(x);
        return @log(1.0 + @exp(x));
    }

    /// Numerically-stable sigmoid.
    pub fn sigmoid(x: f32) f32 {
        if (x >= 0.0) {
            const z = @exp(-x);
            return 1.0 / (1.0 + z);
        } else {
            const z = @exp(x);
            return z / (1.0 + z);
        }
    }

    /// Dot product of two vectors of length d.
    pub fn dot(a: []const f32, b: []const f32) f32 {
        var sum: f32 = 0.0;
        for (a, b) |x, y| sum += x * y;
        return sum;
    }

    /// Readout: h = (C * q) normalized by |n · q|.
    /// `h` must have length d. Returns the raw normalizer dot (before abs/max).
    pub fn readout(self: XLSTMCell, state: State, q: []const f32, h: []f32) Error!f32 {
        const d = self.config.d;
        if (state.d != d) return error.DimensionMismatch;
        if (q.len != d or h.len != d) return error.DimensionMismatch;

        const n_dot_q = dot(state.n, q);
        const denom = @max(@abs(n_dot_q), self.config.eps);

        var i: usize = 0;
        while (i < d) : (i += 1) {
            var acc: f32 = 0.0;
            var j: usize = 0;
            const row = state.c[i * d ..][0..d];
            while (j < d) : (j += 1) {
                acc += row[j] * q[j];
            }
            h[i] = acc / denom;
        }
        return n_dot_q;
    }

    /// Perform one mLSTM forward step.
    ///
    /// Inputs: query `q`, key `k`, value `v` (all length d),
    /// pre-activation forget `f_pre` and input `i_pre` scalars.
    /// The effective gates are f = sigmoid(f_pre) (used in log domain)
    /// and i = i_pre (exponential input gate, in log domain).
    /// Output hidden state is written to `h` (length d).
    pub fn forward(
        self: XLSTMCell,
        state: *State,
        q: []const f32,
        k: []const f32,
        v: []const f32,
        f_pre: f32,
        i_pre: f32,
        h: []f32,
    ) Error!void {
        const d = self.config.d;
        if (state.d != d) return error.DimensionMismatch;
        if (q.len != d or k.len != d or v.len != d or h.len != d) return error.DimensionMismatch;

        const f_log = @log(sigmoid(f_pre) + 1e-12);
        const m_t = @max(f_log + state.m, i_pre);
        const f_prime = @exp(f_log + state.m - m_t);
        const i_prime = @exp(i_pre - m_t);

        // C_t = f' * C_{t-1} + i' * (v ⊗ k)
        var i: usize = 0;
        while (i < d) : (i += 1) {
            const vi = v[i] * i_prime;
            var j: usize = 0;
            const row = state.c[i * d ..][0..d];
            while (j < d) : (j += 1) {
                row[j] = f_prime * row[j] + vi * k[j];
            }
        }

        // n_t = f' * n_{t-1} + i' * k
        var j: usize = 0;
        while (j < d) : (j += 1) {
            state.n[j] = f_prime * state.n[j] + i_prime * k[j];
        }

        state.m = m_t;
        _ = try self.readout(state.*, q, h);
    }

    /// Frobenius norm of the memory matrix C.
    pub fn memoryFrobenius(state: State) f32 {
        var sum: f32 = 0.0;
        for (state.c) |x| sum += x * x;
        return @sqrt(sum);
    }

    /// L2 norm of a vector.
    pub fn l2(v: []const f32) f32 {
        var sum: f32 = 0.0;
        for (v) |x| sum += x * x;
        return @sqrt(sum);
    }
};

fn expectVecApprox(expected: []const f32, actual: []const f32, tol: f32) !void {
    try testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, a| {
        try testing.expectApproxEqAbs(e, a, tol);
    }
}

test "state init reset clone basics" {
    var s = try State.init(testing.allocator, 3);
    defer s.deinit();
    try testing.expectEqual(@as(usize, 3), s.d);
    try testing.expectEqual(@as(usize, 9), s.c.len);
    try testing.expectEqual(@as(usize, 3), s.n.len);
    try testing.expectEqual(@as(f32, 0.0), s.m);
    for (s.c) |x| try testing.expectEqual(@as(f32, 0.0), x);
    for (s.n) |x| try testing.expectEqual(@as(f32, 0.0), x);

    s.c[0] = 1.5;
    s.n[1] = -2.0;
    s.m = 3.0;
    var c = try s.clone();
    defer c.deinit();
    try testing.expectEqual(@as(f32, 1.5), c.c[0]);
    try testing.expectEqual(@as(f32, -2.0), c.n[1]);
    try testing.expectEqual(@as(f32, 3.0), c.m);
    c.c[0] = 9.0;
    try testing.expectEqual(@as(f32, 1.5), s.c[0]);

    s.reset();
    try testing.expectEqual(@as(f32, 0.0), s.m);
    for (s.c) |x| try testing.expectEqual(@as(f32, 0.0), x);
    for (s.n) |x| try testing.expectEqual(@as(f32, 0.0), x);
}

test "state zero dimension error" {
    try testing.expectError(error.ZeroDimension, State.init(testing.allocator, 0));
    try testing.expectError(error.ZeroDimension, XLSTMCell.init(0));
}

test "sigmoid and softplus known values and ranges" {
    try testing.expectApproxEqAbs(@as(f32, 0.5), XLSTMCell.sigmoid(0.0), 1e-6);
    const sp = XLSTMCell.sigmoid(2.0);
    try testing.expect(sp > 0.88 and sp < 0.89);
    const sn = XLSTMCell.sigmoid(-2.0);
    try testing.expect(sn > 0.11 and sn < 0.12);
    try testing.expectApproxEqAbs(sp + sn, 1.0, 1e-6);

    try testing.expectApproxEqAbs(@log(@as(f32, 2.0)), XLSTMCell.softplus(0.0), 1e-6);
    try testing.expect(XLSTMCell.softplus(30.0) >= 29.9);
    try testing.expect(XLSTMCell.softplus(-30.0) >= 0.0);
    try testing.expect(XLSTMCell.softplus(-30.0) < 1e-6);
}

test "dot and norms" {
    const a = [_]f32{ 1, 2, 3 };
    const b = [_]f32{ 4, 5, 6 };
    try testing.expectApproxEqAbs(@as(f32, 32.0), XLSTMCell.dot(&a, &b), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.0), XLSTMCell.dot(&.{ 1, -1 }, &.{ 1, 1 }), 1e-6);
    try testing.expectApproxEqAbs(@sqrt(@as(f32, 14.0)), XLSTMCell.l2(&a), 1e-6);
}

test "forward with pure input gate stores outer product memory" {
    const cell = try XLSTMCell.init(2);
    var state = try State.init(testing.allocator, 2);
    defer state.deinit();

    const q = [_]f32{ 1.0, 0.0 };
    const k = [_]f32{ 1.0, 0.0 };
    const v = [_]f32{ 1.0, 0.0 };
    var h = [_]f32{ 0, 0 };
    // very negative forget => f' ~ 0, positive input => i' dominates
    try cell.forward(&state, &q, &k, &v, -50.0, 5.0, &h);

    // C should be ~ v ⊗ k = [[1,0],[0,0]], n ~ k
    try testing.expectApproxEqAbs(@as(f32, 1.0), state.c[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.0), state.c[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.0), state.c[2], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.0), state.c[3], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 1.0), state.n[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.0), state.n[1], 1e-4);
    // readout with q=[1,0]: (C*q)=[1,0], n.q=1 => h=[1,0]
    try expectVecApprox(&[_]f32{ 1.0, 0.0 }, &h, 1e-4);
    try testing.expect(state.m > 4.9);
}

test "forward accumulates with repeated strong input" {
    const cell = try XLSTMCell.init(2);
    var state = try State.init(testing.allocator, 2);
    defer state.deinit();

    const q = [_]f32{ 1.0, 1.0 };
    const k = [_]f32{ 1.0, 1.0 };
    const v = [_]f32{ 2.0, 2.0 };
    var h = [_]f32{ 0, 0 };
    // equal gates so both contribute (log(sigmoid(0)) ~ -0.693, i_pre 0)
    try cell.forward(&state, &q, &k, &v, 0.0, 0.0, &h);
    const f1 = XLSTMCell.memoryFrobenius(state);
    try cell.forward(&state, &q, &k, &v, 0.0, 0.0, &h);
    const f2 = XLSTMCell.memoryFrobenius(state);
    try testing.expect(f2 > f1);
    try testing.expect(state.n[0] > 0.5);
    try testing.expect(state.n[1] > 0.5);
    // readout direction should align with v for symmetric k=q
    try testing.expect(h[0] > 0.5);
    try testing.expect(h[1] > 0.5);
    try testing.expectApproxEqAbs(h[0], h[1], 1e-5);
}

test "strong forget decays previous memory" {
    const cell = try XLSTMCell.init(2);
    var state = try State.init(testing.allocator, 2);
    defer state.deinit();

    const q = [_]f32{ 1.0, 0.0 };
    const k = [_]f32{ 1.0, 0.0 };
    const v = [_]f32{ 1.0, 0.0 };
    var h = [_]f32{ 0, 0 };
    try cell.forward(&state, &q, &k, &v, -50.0, 5.0, &h);
    const norm_before = XLSTMCell.memoryFrobenius(state);
    // forget gate open, input gate negligible => memory retained
    try cell.forward(&state, &q, &k, &v, 50.0, -50.0, &h);
    const norm_after = XLSTMCell.memoryFrobenius(state);
    try testing.expect(norm_after > norm_before * 0.9);

    // input-dominated update with smaller value replaces prior memory (effective decay)
    var s2 = try State.init(testing.allocator, 2);
    defer s2.deinit();
    try cell.forward(&s2, &q, &k, &v, -50.0, 0.0, &h);
    const nb = XLSTMCell.memoryFrobenius(s2);
    try testing.expect(nb > 0.5);
    const v_small = [_]f32{ 0.1, 0.0 };
    try cell.forward(&s2, &q, &k, &v_small, -50.0, 5.0, &h);
    const na = XLSTMCell.memoryFrobenius(s2);
    try testing.expect(na < nb);
    try testing.expect(na > 0.05);
}

test "readout normalization and dimension checks" {
    const cell = try XLSTMCell.init(2);
    var state = try State.init(testing.allocator, 2);
    defer state.deinit();
    // set C = I*2, n=[2,0]
    state.c[0] = 2.0;
    state.c[3] = 2.0;
    state.n[0] = 2.0;
    state.n[1] = 0.0;
    const q = [_]f32{ 1.0, 0.0 };
    var h = [_]f32{ 0, 0 };
    const ndq = try cell.readout(state, &q, &h);
    try testing.expectApproxEqAbs(@as(f32, 2.0), ndq, 1e-6);
    try expectVecApprox(&[_]f32{ 1.0, 0.0 }, &h, 1e-6);

    // wrong dims
    var h3 = [_]f32{ 0, 0, 0 };
    try testing.expectError(error.DimensionMismatch, cell.readout(state, &q, &h3));
    try testing.expectError(error.DimensionMismatch, cell.readout(state, &[_]f32{1}, &h));

    var state3 = try State.init(testing.allocator, 3);
    defer state3.deinit();
    try testing.expectError(error.DimensionMismatch, cell.readout(state3, &[_]f32{ 1, 0, 0 }, &h3));
}

test "forward dimension mismatch errors" {
    const cell = try XLSTMCell.init(2);
    var state = try State.init(testing.allocator, 2);
    defer state.deinit();
    var h = [_]f32{ 0, 0 };
    try testing.expectError(error.DimensionMismatch, cell.forward(&state, &[_]f32{1}, &[_]f32{ 1, 0 }, &[_]f32{ 1, 0 }, 0, 0, &h));
    try testing.expectError(error.DimensionMismatch, cell.forward(&state, &[_]f32{ 1, 0 }, &[_]f32{1}, &[_]f32{ 1, 0 }, 0, 0, &h));
    try testing.expectError(error.DimensionMismatch, cell.forward(&state, &[_]f32{ 1, 0 }, &[_]f32{ 1, 0 }, &[_]f32{1}, 0, 0, &h));
    var h1 = [_]f32{0};
    try testing.expectError(error.DimensionMismatch, cell.forward(&state, &[_]f32{ 1, 0 }, &[_]f32{ 1, 0 }, &[_]f32{ 1, 0 }, 0, 0, &h1));

    var state3 = try State.init(testing.allocator, 3);
    defer state3.deinit();
    var h3 = [_]f32{ 0, 0, 0 };
    try testing.expectError(error.DimensionMismatch, cell.forward(&state3, &[_]f32{ 1, 0, 0 }, &[_]f32{ 1, 0, 0 }, &[_]f32{ 1, 0, 0 }, 0, 0, &h3));
}

test "stabilizer prevents overflow and stays finite" {
    const cell = try XLSTMCell.init(2);
    var state = try State.init(testing.allocator, 2);
    defer state.deinit();
    const q = [_]f32{ 1.0, 0.5 };
    const k = [_]f32{ 0.5, 1.0 };
    const v = [_]f32{ 1.0, 1.0 };
    var h = [_]f32{ 0, 0 };
    var step: usize = 0;
    while (step < 50) : (step += 1) {
        const i_pre: f32 = @as(f32, @floatFromInt(step)) + 1.0;
        try cell.forward(&state, &q, &k, &v, 0.0, i_pre, &h);
    }
    try testing.expect(math.isFinite(state.m));
    try testing.expect(state.m > 40.0);
    for (state.c) |x| try testing.expect(math.isFinite(x));
    for (state.n) |x| try testing.expect(math.isFinite(x));
    for (h) |x| try testing.expect(math.isFinite(x));
}

test "memory frobenius and readout reflect stored pattern" {
    const cell = try XLSTMCell.init(3);
    var state = try State.init(testing.allocator, 3);
    defer state.deinit();
    const q = [_]f32{ 1.0, 0.0, 0.0 };
    const k = [_]f32{ 1.0, 0.0, 0.0 };
    const v = [_]f32{ 3.0, 0.0, 0.0 };
    var h = [_]f32{ 0, 0, 0 };
    try cell.forward(&state, &q, &k, &v, -40.0, 5.0, &h);
    try testing.expect(XLSTMCell.memoryFrobenius(state) > 2.5);
    try testing.expect(XLSTMCell.memoryFrobenius(state) < 3.5);
    try testing.expect(h[0] > 2.5 and h[0] < 3.5);
    try testing.expectApproxEqAbs(@as(f32, 0.0), h[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.0), h[2], 1e-4);
}

test "different keys store separable associations" {
    const cell = try XLSTMCell.init(2);
    var state = try State.init(testing.allocator, 2);
    defer state.deinit();
    var h = [_]f32{ 0, 0 };
    // store (k1->v1)
    try cell.forward(&state, &[_]f32{ 1, 0 }, &[_]f32{ 1, 0 }, &[_]f32{ 1, 0 }, -40.0, 0.0, &h);
    // store (k2->v2) without forgetting (f~1)
    try cell.forward(&state, &[_]f32{ 0, 1 }, &[_]f32{ 0, 1 }, &[_]f32{ 0, 2 }, 40.0, 0.0, &h);

    var h1 = [_]f32{ 0, 0 };
    var h2 = [_]f32{ 0, 0 };
    _ = try cell.readout(state, &[_]f32{ 1, 0 }, &h1);
    _ = try cell.readout(state, &[_]f32{ 0, 1 }, &h2);
    try testing.expect(h1[0] > 0.5);
    try testing.expect(@abs(h1[1]) < 0.3);
    try testing.expect(h2[1] > 1.0);
    try testing.expect(@abs(h2[0]) < 0.3);
}

test "clone independence across forward steps" {
    const cell = try XLSTMCell.init(2);
    var state = try State.init(testing.allocator, 2);
    defer state.deinit();
    var h = [_]f32{ 0, 0 };
    try cell.forward(&state, &[_]f32{ 1, 0 }, &[_]f32{ 1, 0 }, &[_]f32{ 1, 0 }, -20.0, 1.0, &h);
    var snap = try state.clone();
    defer snap.deinit();
    try cell.forward(&state, &[_]f32{ 1, 0 }, &[_]f32{ 1, 0 }, &[_]f32{ 5, 0 }, -20.0, 5.0, &h);
    try testing.expect(XLSTMCell.memoryFrobenius(state) != XLSTMCell.memoryFrobenius(snap));
    try testing.expectApproxEqAbs(snap.n[0], snap.n[0], 0.0);
    // snap unchanged by further forwards
    var h_snap = [_]f32{ 0, 0 };
    _ = try cell.readout(snap, &[_]f32{ 1, 0 }, &h_snap);
    try testing.expect(h_snap[0] > 0.5);
    try testing.expect(h_snap[0] < 2.5);
}

test "zero input gate preserves memory when forget closed in log-domain balance" {
    const cell = try XLSTMCell.init(2);
    var state = try State.init(testing.allocator, 2);
    defer state.deinit();
    state.c[0] = 2.0;
    state.c[3] = 3.0;
    state.n[0] = 1.0;
    state.n[1] = 1.0;
    state.m = 0.0;
    const before_c0 = state.c[0];
    const before_c3 = state.c[3];
    var h = [_]f32{ 0, 0 };
    // i_pre very negative so i' ~ 0, f_pre large so sigmoid~1, f_log~0 => m_t = m, f'~1
    try cell.forward(&state, &[_]f32{ 1, 1 }, &[_]f32{ 1, 0 }, &[_]f32{ 9, 9 }, 50.0, -50.0, &h);
    try testing.expectApproxEqAbs(before_c0, state.c[0], 1e-4);
    try testing.expectApproxEqAbs(before_c3, state.c[3], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 1.0), state.n[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 1.0), state.n[1], 1e-4);
}
