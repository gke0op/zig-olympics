//! TOPIC: [ml and neural nets] Linear Recurrent Unit (LRU) and Mamba-style selective scan step

const std = @import("std");

/// Linear Recurrent Unit (LRU) state and parameters.
/// LRU uses complex-valued diagonal transitions for stable long-range dependencies.
/// Here we implement the discretized step: h_t = A h_{t-1} + B x_t
pub const LRU = struct {
    /// State dimension
    d_state: usize,
    /// Diagonal transition (complex represented as two f64s: real, imag)
    A_re: []f64,
    A_im: []f64,
    /// Input projection (complex)
    B_re: []f64,
    B_im: []f64,
    /// Output projection (complex)
    C_re: []f64,
    C_im: []f64,

    pub fn init(gpa: std.mem.Allocator, d_state: usize) !LRU {
        const a_re = try gpa.alloc(f64, d_state);
        const a_im = try gpa.alloc(f64, d_state);
        const b_re = try gpa.alloc(f64, d_state);
        const b_im = try gpa.alloc(f64, d_state);
        const c_re = try gpa.alloc(f64, d_state);
        const c_im = try gpa.alloc(f64, d_state);

        return LRU{
            .d_state = d_state,
            .A_re = a_re,
            .A_im = a_im,
            .B_re = b_re,
            .B_im = b_im,
            .C_re = c_re,
            .C_im = c_im,
        };
    }

    pub fn deinit(self: *LRU, gpa: std.mem.Allocator) void {
        gpa.free(self.A_re);
        gpa.free(self.A_im);
        gpa.free(self.B_re);
        gpa.free(self.B_im);
        gpa.free(self.C_re);
        gpa.free(self.C_im);
    }

    /// Single step of the LRU.
    /// h_new = A * h_prev + B * x
    /// y = Re(C * h_new)
    pub fn step(
        self: LRU,
        h_re: []f64,
        h_im: []f64,
        x: f64,
    ) f64 {
        var output: f64 = 0.0;
        for (0..self.d_state) |i| {
            // Complex multiplication: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
            const prev_re = h_re[i];
            const prev_im = h_im[i];

            const next_re = (self.A_re[i] * prev_re - self.A_im[i] * prev_im) + (self.B_re[i] * x);
            const next_im = (self.A_re[i] * prev_im + self.A_im[i] * prev_re) + (self.B_im[i] * x);

            h_re[i] = next_re;
            h_im[i] = next_im;

            // y = Re(C * h) = C_re * h_re - C_im * h_im
            output += (self.C_re[i] * next_re - self.C_im[i] * next_im);
        }
        return output;
    }
};

/// Mamba-style Selective Scan (S6).
/// Computes y_t = C_t (A_t h_{t-1} + B_t x_t) where A, B, C are input-dependent.
pub const SelectiveScan = struct {
    pub const Params = struct {
        d_model: usize,
        d_state: usize,
        seq_len: usize,
    };

    /// Parallel scan implementation (associative property).
    /// For simplicity in this forge, we implement the sequential selective step
    /// which is the core of the Mamba block.
    pub fn scan(
        gpa: std.mem.Allocator,
        params: Params,
        delta: []const f64, // [seq_len, d_model]
        A: []const f64, // [d_model, d_state]
        B: []const f64, // [seq_len, d_state]
        C: []const f64, // [seq_len, d_state]
        x: []const f64, // [seq_len, d_model]
    ) ![]f64 {
        const y = try gpa.alloc(f64, params.seq_len * params.d_model);
        // Hidden state: [d_model, d_state]
        const h = try gpa.alloc(f64, params.d_model * params.d_state);
        defer gpa.free(h);
        @memset(h, 0.0);

        for (0..params.seq_len) |t| {
            for (0..params.d_model) |i| {
                const dt = delta[t * params.d_model + i];
                var current_y: f64 = 0.0;

                for (0..params.d_state) |j| {
                    const state_idx = i * params.d_state + j;
                    // Discretization: A_bar = exp(delta * A)
                    // Simplified for the forge: A_bar = exp(dt * A[i,j])
                    const a_bar = @exp(dt * A[state_idx]);
                    // B_bar = (delta * B)
                    const b_bar = dt * B[t * params.d_state + j];

                    const h_prev = h[state_idx];
                    const h_new = a_bar * h_prev + b_bar * x[t * params.d_model + i];
                    h[state_idx] = h_new;

                    current_y += h_new * C[t * params.d_state + j];
                }
                y[t * params.d_model + i] = current_y;
            }
        }
        return y;
    }
};

test "LRU basic identity" {
    const gpa = std.testing.allocator;
    var lru = try LRU.init(gpa, 2);
    defer lru.deinit(gpa);

    // Set A to 0.5 (real), B to 1.0, C to 1.0
    for (0..2) |i| {
        lru.A_re[i] = 0.5;
        lru.A_im[i] = 0.0;
        lru.B_re[i] = 1.0;
        lru.B_im[i] = 0.0;
        lru.C_re[i] = 0.5; // 0.5 * 2 units = 1.0 total scale
        lru.C_im[i] = 0.0;
    }

    var h_re = [_]f64{ 0.0, 0.0 };
    var h_im = [_]f64{ 0.0, 0.0 };

    const y1 = lru.step(&h_re, &h_im, 1.0);
    // h = 0.5*0 + 1*1 = 1.0. y = 0.5*1.0 + 0.5*1.0 = 1.0
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), y1, 1e-9);

    const y2 = lru.step(&h_re, &h_im, 0.0);
    // h = 0.5*1 + 1*0 = 0.5. y = 0.5*0.5 + 0.5*0.5 = 0.5
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), y2, 1e-9);
    try std.testing.expect(h_re[0] == 0.5);
}

test "LRU complex rotation" {
    const gpa = std.testing.allocator;
    var lru = try LRU.init(gpa, 1);
    defer lru.deinit(gpa);

    // 90 degree rotation: A = 0 + 1i
    lru.A_re[0] = 0.0;
    lru.A_im[0] = 1.0;
    lru.B_re[0] = 1.0;
    lru.B_im[0] = 0.0;
    lru.C_re[0] = 1.0;
    lru.C_im[0] = 0.0;

    var h_re = [_]f64{0.0};
    var h_im = [_]f64{0.0};

    _ = lru.step(&h_re, &h_im, 1.0); // h = 1 + 0i
    try std.testing.expectEqual(@as(f64, 1.0), h_re[0]);
    try std.testing.expectEqual(@as(f64, 0.0), h_im[0]);

    _ = lru.step(&h_re, &h_im, 0.0); // h = (0+1i)(1+0i) = 0 + 1i
    try std.testing.expectEqual(@as(f64, 0.0), h_re[0]);
    try std.testing.expectEqual(@as(f64, 1.0), h_im[0]);

    const y3 = lru.step(&h_re, &h_im, 0.0); // h = (0+1i)(0+1i) = -1 + 0i
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), y3, 1e-9);
}

test "LRU full complex arithmetic" {
    const gpa = std.testing.allocator;
    var lru = try LRU.init(gpa, 1);
    defer lru.deinit(gpa);

    // A = 0.6 + 0.8i, B = 0.5 - 0.2i, C = 2.0 + 1.0i
    lru.A_re[0] = 0.6;
    lru.A_im[0] = 0.8;
    lru.B_re[0] = 0.5;
    lru.B_im[0] = -0.2;
    lru.C_re[0] = 2.0;
    lru.C_im[0] = 1.0;

    var h_re = [_]f64{1.0};
    var h_im = [_]f64{2.0};

    // h_new = (0.6+0.8i)(1+2i) + (0.5-0.2i)*3.0
    //       = (-1.0+2.0i) + (1.5-0.6i) = 0.5 + 1.4i
    // Re(C * h_new) = Re((2+1i)(0.5+1.4i)) = Re(-0.4 + 3.3i) = -0.4
    const y = lru.step(&h_re, &h_im, 3.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), h_re[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.4), h_im[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, -0.4), y, 1e-9);
}

test "Selective Scan basic" {
    const gpa = std.testing.allocator;
    const params = SelectiveScan.Params{
        .d_model = 1,
        .d_state = 1,
        .seq_len = 2,
    };

    const delta = &[_]f64{ 0.1, 0.2 };
    const A = &[_]f64{-1.0};
    const B = &[_]f64{ 1.0, 1.0 };
    const C = &[_]f64{ 1.0, 1.0 };
    const x = &[_]f64{ 10.0, 5.0 };

    const y = try SelectiveScan.scan(gpa, params, delta, A, B, C, x);
    defer gpa.free(y);

    try std.testing.expectEqual(@as(usize, 2), y.len);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), y[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f64, 1.81873), y[1], 1e-4);
}

test "Selective Scan multi-dim step sequence" {
    const gpa = std.testing.allocator;
    const params = SelectiveScan.Params{
        .d_model = 2,
        .d_state = 2,
        .seq_len = 2,
    };

    // delta: seq 2 x d_model 2
    const delta = &[_]f64{ 0.1, 0.2, 0.1, 0.2 };
    // A: d_model 2 x d_state 2
    const A = &[_]f64{ -1.0, -2.0, -0.5, -1.5 };
    // B: seq 2 x d_state 2
    const B = &[_]f64{ 1.0, 2.0, 1.0, 2.0 };
    // C: seq 2 x d_state 2
    const C = &[_]f64{ 0.5, 0.5, 0.5, 0.5 };
    // x: seq 2 x d_model 2
    const x = &[_]f64{ 2.0, 4.0, 1.0, 2.0 };

    const y = try SelectiveScan.scan(gpa, params, delta, A, B, C, x);
    defer gpa.free(y);

    try std.testing.expectEqual(@as(usize, 4), y.len);
    // t=0, model=0: dt=0.1, B=[1,2], x=2.0 -> h_0 = 0.1*1*2 = 0.2, h_1 = 0.1*2*2 = 0.4. y = 0.5*0.2 + 0.5*0.4 = 0.3
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), y[0], 1e-6);
    // t=0, model=1: dt=0.2, B=[1,2], x=4.0 -> h_0 = 0.2*1*4 = 0.8, h_1 = 0.2*2*4 = 1.6. y = 0.5*0.8 + 0.5*1.6 = 1.2
    try std.testing.expectApproxEqAbs(@as(f64, 1.2), y[1], 1e-6);
    // Check non-zero output for second sequence step
    try std.testing.expect(y[2] > 0.0);
}

test "LRU state persistence" {
    const gpa = std.testing.allocator;
    var lru = try LRU.init(gpa, 4);
    defer lru.deinit(gpa);

    @memset(lru.A_re, 0.9);
    @memset(lru.A_im, 0.0);
    @memset(lru.B_re, 1.0);
    @memset(lru.B_im, 0.0);
    @memset(lru.C_re, 0.25);
    @memset(lru.C_im, 0.0);

    const h_re = try gpa.alloc(f64, 4);
    defer gpa.free(h_re);
    const h_im = try gpa.alloc(f64, 4);
    defer gpa.free(h_im);
    @memset(h_re, 0.0);
    @memset(h_im, 0.0);

    var last_y: f64 = 0.0;
    for (0..10) |_| {
        last_y = lru.step(h_re, h_im, 1.0);
    }

    const expected_h = (1.0 - std.math.pow(f64, 0.9, 10)) / (1.0 - 0.9);
    try std.testing.expectApproxEqAbs(expected_h, h_re[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), h_im[0], 1e-6);
    try std.testing.expectApproxEqAbs(expected_h, last_y, 1e-6);
}

test "Selective Scan zero delta" {
    const gpa = std.testing.allocator;
    const params = SelectiveScan.Params{
        .d_model = 1,
        .d_state = 1,
        .seq_len = 5,
    };

    const delta = &[_]f64{ 0.0, 0.0, 0.0, 0.0, 0.0 };
    const A = &[_]f64{-1.0};
    const B = &[_]f64{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    const C = &[_]f64{ 1.0, 1.0, 1.0, 1.0, 1.0 };
    const x = &[_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0 };

    const y = try SelectiveScan.scan(gpa, params, delta, A, B, C, x);
    defer gpa.free(y);

    try std.testing.expectEqual(@as(usize, 5), y.len);
    try std.testing.expectEqual(@as(f64, 0.0), y[0]);
    try std.testing.expectEqual(@as(f64, 0.0), y[4]);
}

test "LRU allocation and deinit structural verification" {
    const gpa = std.testing.allocator;
    var lru = try LRU.init(gpa, 1024);
    defer lru.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1024), lru.d_state);
    try std.testing.expectEqual(@as(usize, 1024), lru.A_re.len);
    try std.testing.expectEqual(@as(usize, 1024), lru.C_im.len);
}

test "Selective Scan large sequence accumulation" {
    const gpa = std.testing.allocator;
    const seq_len = 100;
    const params = SelectiveScan.Params{
        .d_model = 1,
        .d_state = 1,
        .seq_len = seq_len,
    };

    const delta = try gpa.alloc(f64, seq_len);
    defer gpa.free(delta);
    const B = try gpa.alloc(f64, seq_len);
    defer gpa.free(B);
    const C = try gpa.alloc(f64, seq_len);
    defer gpa.free(C);
    const x = try gpa.alloc(f64, seq_len);
    defer gpa.free(x);

    @memset(delta, 0.01);
    @memset(B, 1.0);
    @memset(C, 1.0);
    @memset(x, 1.0);
    const A = &[_]f64{0.0}; // No decay

    const y = try SelectiveScan.scan(gpa, params, delta, A, B, C, x);
    defer gpa.free(y);

    try std.testing.expectEqual(@as(usize, 100), y.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), y[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.50), y[49], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.00), y[99], 1e-9);
}
