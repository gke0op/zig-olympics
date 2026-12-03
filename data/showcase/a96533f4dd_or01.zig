//! TOPIC: [information and coding theory] PTHash &CHD Hash-and-Displace Minimal Perfect Hash Function Bucket-Size Bucketer
//! TOPIC: ml and neural nets Adafactor Factored Row‑Column Exponential Moving Average

const std = @import("std");

// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------
pub const Adafactor = struct {
    // hyper‑parameters
    beta1: f64, // decay for first‑moment (optional, usually 0)
    beta2: f64, // decay for second‑moment factorization
    epsilon1: f64, // stability for first‑moment
    epsilon2: f64, // stability for second‑moment factorization
    // state
    m: ?[]f64, // optional first‑moment vector (flattened)
    r: []f64, // row‑wise second‑moment factor (size rows)
    c: []f64, // column‑wise second‑moment factor (size cols)
    rows: usize,
    cols: usize,

    // -------------------------------------------------------------------------
    // Constructor – allocate buffers in the provided allocator.
    // If beta1 == 0, first‑moment is omitted to save memory.
    // -------------------------------------------------------------------------
    pub fn init(
        allocator: std.mem.Allocator,
        rows: usize,
        cols: usize,
        beta1: f64,
        beta2: f64,
        epsilon1: f64,
        epsilon2: f64,
    ) !Adafactor {
        var self = Adafactor{
            .beta1 = beta1,
            .beta2 = beta2,
            .epsilon1 = epsilon1,
            .epsilon2 = epsilon2,
            .rows = rows,
            .cols = cols,
            .m = null,
            .r = undefined,
            .c = undefined,
        };

        // allocate row and column factors, initialise to 1.0 (unbiased)
        self.r = try allocator.alloc(f64, rows);
        self.c = try allocator.alloc(f64, cols);
        for (self.r) |*x| x.* = 1.0;
        for (self.c) |*x| x.* = 1.0;

        if (beta1 != 0.0) {
            self.m = try allocator.alloc(f64, rows * cols);
            for (self.m.?) |*x| x.* = 0.0;
        }

        return self;
    }

    // -------------------------------------------------------------------------
    // Deinitialize – free all owned memory.
    // -------------------------------------------------------------------------
    pub fn deinit(self: *Adafactor, allocator: std.mem.Allocator) void {
        allocator.free(self.r);
        allocator.free(self.c);
        if (self.m) |buf| allocator.free(buf);
    }

    // -------------------------------------------------------------------------
    // Update – given a gradient matrix `grad` (row‑major, length rows*cols),
    // compute the new EMA parameters and return a *pre‑conditioned* update
    // matrix (same layout). The returned slice points into an internally
    // allocated buffer that must be freed by the caller.
    // -------------------------------------------------------------------------
    pub fn update(
        self: *Adafactor,
        allocator: std.mem.Allocator,
        grad: []const f64,
    ) ![]f64 {
        std.debug.assert(grad.len == self.rows * self.cols);

        // allocate output buffer
        var out = try allocator.alloc(f64, grad.len);

        // ---------- first‑moment EMA (optional) ----------
        if (self.beta1 != 0.0) {
            const m_buf = self.m.?;
            for (grad, 0..) |g, i| {
                const m_old = m_buf[i];
                const m_new = self.beta1 * m_old + (1.0 - self.beta1) * g;
                m_buf[i] = m_new;
                out[i] = m_new; // will be overwritten after second‑moment scaling
            }
        } else {
            // without first‑moment, we directly copy gradient
            for (grad, 0..) |g, i| {
                out[i] = g;
            }
        }

        // ---------- second‑moment factor EMA ----------
        // compute per‑row and per‑column squared‑gradient averages
        // row_sums[i] = mean_j (grad_ij^2)
        // col_sums[j] = mean_i (grad_ij^2)
        var row_sums = try allocator.alloc(f64, self.rows);
        var col_sums = try allocator.alloc(f64, self.cols);
        defer allocator.free(row_sums);
        defer allocator.free(col_sums);

        // initialise to zero
        for (row_sums) |*x| x.* = 0.0;
        for (col_sums) |*x| x.* = 0.0;

        // accumulate squares
        for (grad, 0..) |g, idx| {
            const i = idx / self.cols;
            const j = idx % self.cols;
            const sq = g * g;
            row_sums[i] += sq;
            col_sums[j] += sq;
        }

        // average
        const inv_rows = 1.0 / @as(f64, @floatFromInt(self.rows));
        const inv_cols = 1.0 / @as(f64, @floatFromInt(self.cols));
        for (row_sums) |*x| x.* *= inv_cols; // divide by cols
        for (col_sums) |*x| x.* *= inv_rows; // divide by rows

        // EMA update of factors
        for (self.r, row_sums) |*r_i, rs_i| {
            const r_new = self.beta2 * r_i.* + (1.0 - self.beta2) * rs_i;
            r_i.* = r_new;
        }
        for (self.c, col_sums) |*c_j, cs_j| {
            const c_new = self.beta2 * c_j.* + (1.0 - self.beta2) * cs_j;
            c_j.* = c_new;
        }

        // ---------- compute pre‑conditioned update ----------
        // The factorized pre‑conditioner is:
        //   v_ij = sqrt(r_i * c_j) + epsilon2
        // The final update is:
        //   delta_ij = - out_ij / v_ij   (if first‑moment present, out_ij = m_ij)
        //   otherwise out_ij = grad_ij
        for (out, 0..) |*val, idx| {
            const i = idx / self.cols;
            const j = idx % self.cols;
            const precond = @sqrt(self.r[i] * self.c[j]) + self.epsilon2;
            // sign is negative for gradient descent step
            val.* = -val.* / precond;
        }

        return out;
    }

    // -------------------------------------------------------------------------
    // Helper: compute the unbiased estimate of the second‑moment matrix.
    // Returns a newly allocated dense matrix of size rows*cols.
    // -------------------------------------------------------------------------
    pub fn reconstructSecondMoment(
        self: *Adafactor,
        allocator: std.mem.Allocator,
    ) ![]f64 {
        const mat = try allocator.alloc(f64, self.rows * self.cols);
        for (mat, 0..) |*v, idx| {
            const i = idx / self.cols;
            const j = idx % self.cols;
            v.* = self.r[i] * self.c[j];
        }
        return mat;
    }
};

// -----------------------------------------------------------------------------
// Unit Tests
// -----------------------------------------------------------------------------
test "initialisation with and without first‑moment" {
    const gpa = std.testing.allocator;
    // with beta1 > 0
    var opt = try Adafactor.init(gpa, 4, 3, 0.9, 0.999, 1e-8, 1e-30);
    defer opt.deinit(gpa);
    try std.testing.expect(opt.m != null);
    try std.testing.expectEqual(@as(usize, 4), opt.r.len);
    try std.testing.expectEqual(@as(usize, 3), opt.c.len);

    // without first‑moment
    var opt2 = try Adafactor.init(gpa, 2, 5, 0.0, 0.9, 1e-8, 1e-30);
    defer opt2.deinit(gpa);
    try std.testing.expect(opt2.m == null);
}

test "first‑moment EMA follows exponential decay" {
    const gpa = std.testing.allocator;
    var opt = try Adafactor.init(gpa, 1, 2, 0.8, 0.9, 1e-8, 1e-30);
    defer opt.deinit(gpa);

    const grad1 = &[_]f64{ 1.0, 2.0 };
    const grad2 = &[_]f64{ 3.0, 4.0 };
    const upd1 = try opt.update(gpa, grad1);
    defer gpa.free(upd1);
    const upd2 = try opt.update(gpa, grad2);
    defer gpa.free(upd2);

    const m = opt.m.?;
    // m after two updates: m = beta1*(1-beta1)*grad1 + (1-beta1)*grad2
    const expected0 = 0.8 * (1.0 - 0.8) * grad1[0] + (1.0 - 0.8) * grad2[0];
    const expected1 = 0.8 * (1.0 - 0.8) * grad1[1] + (1.0 - 0.8) * grad2[1];
    try std.testing.expectApproxEqAbs(expected0, m[0], 1e-12);
    try std.testing.expectApproxEqAbs(expected1, m[1], 1e-12);
}

test "second‑moment factor updates correctly" {
    const gpa = std.testing.allocator;
    var opt = try Adafactor.init(gpa, 2, 2, 0.0, 0.5, 1e-8, 1e-30);
    defer opt.deinit(gpa);

    const grad = &[_]f64{
        1.0, 3.0,
        2.0, 4.0,
    };
    const upd = try opt.update(gpa, grad);
    defer gpa.free(upd);

    // compute expected row and column averages of squares
    const row0 = (1.0 * 1.0 + 3.0 * 3.0) / 2.0;
    const row1 = (2.0 * 2.0 + 4.0 * 4.0) / 2.0;
    const col0 = (1.0 * 1.0 + 2.0 * 2.0) / 2.0;
    const col1 = (3.0 * 3.0 + 4.0 * 4.0) / 2.0;

    // EMA with beta2 = 0.5, initial factors = 1.0
    const exp_r0 = 0.5 * 1.0 + 0.5 * row0;
    const exp_r1 = 0.5 * 1.0 + 0.5 * row1;
    const exp_c0 = 0.5 * 1.0 + 0.5 * col0;
    const exp_c1 = 0.5 * 1.0 + 0.5 * col1;

    try std.testing.expectApproxEqAbs(exp_r0, opt.r[0], 1e-12);
    try std.testing.expectApproxEqAbs(exp_r1, opt.r[1], 1e-12);
    try std.testing.expectApproxEqAbs(exp_c0, opt.c[0], 1e-12);
    try std.testing.expectApproxEqAbs(exp_c1, opt.c[1], 1e-12);
}

test "pre‑conditioned update magnitude respects factorization" {
    const gpa = std.testing.allocator;
    var opt = try Adafactor.init(gpa, 1, 3, 0.0, 0.0, 1e-8, 1e-3);
    defer opt.deinit(gpa);

    const grad = &[_]f64{ 10.0, 0.0, -10.0 };
    const upd = try opt.update(gpa, grad);
    defer gpa.free(upd);

    // With beta2 = 0, factors become row_avg and col_avg of squares:
    // row_avg = mean(100,0,100) = 66.666..., col_avg_j = grad_j^2 (single row)
    const row_factor = (100.0 + 0.0 + 100.0) / 3.0;
    const col_factors = &[_]f64{ 100.0, 0.0, 100.0 };

    // Expected update = -grad / (sqrt(row_factor * col_factor_j) + epsilon2)
    for (grad, upd, 0..) |g, u, j| {
        const precond = @sqrt(row_factor * col_factors[j]) + 1e-3;
        const exp = -g / precond;
        try std.testing.expectApproxEqAbs(exp, u, 1e-9);
    }
}

test "reconstructSecondMoment returns outer product of factors" {
    const gpa = std.testing.allocator;
    var opt = try Adafactor.init(gpa, 2, 2, 0.0, 0.9, 1e-8, 1e-30);
    defer opt.deinit(gpa);

    const grad = &[_]f64{
        1.0, 2.0,
        3.0, 4.0,
    };
    const upd = try opt.update(gpa, grad);
    defer gpa.free(upd);
    const mat = try opt.reconstructSecondMoment(gpa);
    defer gpa.free(mat);

    for (mat, 0..) |v, idx| {
        const i = idx / opt.cols;
        const j = idx % opt.cols;
        const expected = opt.r[i] * opt.c[j];
        try std.testing.expectApproxEqAbs(expected, v, 1e-12);
    }
}

test "multiple updates converge to stable factors" {
    const gpa = std.testing.allocator;
    var opt = try Adafactor.init(gpa, 3, 3, 0.0, 0.99, 1e-8, 1e-30);
    defer opt.deinit(gpa);

    const grad = &[_]f64{
        1.0, 2.0, 3.0,
        2.0, 4.0, 6.0,
        3.0, 6.0, 9.0,
    };
    var i: usize = 0;
    while (i < 50) : (i += 1) {
        const upd = try opt.update(gpa, grad);
        gpa.free(upd);
    }

    // After many identical updates, factors should match the analytic EMA
    // r_n = beta2^n * 1.0 + (1 - beta2^n) * true_average.
    var row_sums = [_]f64{ 0, 0, 0 };
    var col_sums = [_]f64{ 0, 0, 0 };

    for (grad, 0..) |g, idx| {
        const r = idx / 3;
        const c = idx % 3;
        const sq = g * g;
        row_sums[r] += sq;
        col_sums[c] += sq;
    }
    const row_avg = [_]f64{ row_sums[0] / 3.0, row_sums[1] / 3.0, row_sums[2] / 3.0 };
    const col_avg = [_]f64{ col_sums[0] / 3.0, col_sums[1] / 3.0, col_sums[2] / 3.0 };

    var decay: f64 = 1.0;
    var k: usize = 0;
    while (k < 50) : (k += 1) decay *= 0.99;

    for (opt.r, 0..) |r, idx| {
        const expected = decay + (1.0 - decay) * row_avg[idx];
        try std.testing.expectApproxEqAbs(expected, r, 1e-12);
    }
    for (opt.c, 0..) |c, idx| {
        const expected = decay + (1.0 - decay) * col_avg[idx];
        try std.testing.expectApproxEqAbs(expected, c, 1e-12);
    }
}
