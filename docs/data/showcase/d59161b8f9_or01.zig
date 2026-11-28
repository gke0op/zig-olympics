//! TOPIC: [information and coding theory] Decision-Feedback Equalizer (DFE) and LMS adaptive tapped-delay ISI channel equalizer

const std = @import("std");

pub const DfeEqualizer = struct {
    feedforward_taps: []f64,
    feedback_taps: []f64,
    ff_weights: []f64,
    fb_weights: []f64,
    mu_ff: f64,
    mu_fb: f64,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, ff_len: usize, fb_len: usize, mu_ff: f64, mu_fb: f64) !DfeEqualizer {
        const ff_w = try allocator.alloc(f64, ff_len);
        @memset(ff_w, 0.0);
        const fb_w = try allocator.alloc(f64, fb_len);
        @memset(fb_w, 0.0);
        const ff_t = try allocator.alloc(f64, ff_len);
        @memset(ff_t, 0.0);
        const fb_t = try allocator.alloc(f64, fb_len);
        @memset(fb_t, 0.0);

        return DfeEqualizer{
            .feedforward_taps = ff_t,
            .feedback_taps = fb_t,
            .ff_weights = ff_w,
            .fb_weights = fb_w,
            .mu_ff = mu_ff,
            .mu_fb = mu_fb,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *DfeEqualizer) void {
        self.allocator.free(self.feedforward_taps);
        self.allocator.free(self.feedback_taps);
        self.allocator.free(self.ff_weights);
        self.allocator.free(self.fb_weights);
    }

    pub fn reset(self: *DfeEqualizer) void {
        @memset(self.feedforward_taps, 0.0);
        @memset(self.feedback_taps, 0.0);
        @memset(self.ff_weights, 0.0);
        @memset(self.fb_weights, 0.0);
    }

    pub const ProcessResult = struct {
        estimate: f64,
        symbol: f64,
        err: f64,
    };

    pub fn processSample(self: *DfeEqualizer, x: f64, d_desired: ?f64) ProcessResult {
        // Shift feedforward delay line
        var i: usize = self.feedforward_taps.len - 1;
        while (i > 0) : (i -= 1) {
            self.feedforward_taps[i] = self.feedforward_taps[i - 1];
        }
        self.feedforward_taps[0] = x;

        // Compute feedforward output
        var y_ff: f64 = 0.0;
        for (self.feedforward_taps, 0..) |tap, idx| {
            y_ff += tap * self.ff_weights[idx];
        }

        // Compute feedback output
        var y_fb: f64 = 0.0;
        for (self.feedback_taps, 0..) |tap, idx| {
            y_fb += tap * self.fb_weights[idx];
        }

        const estimate = y_ff + y_fb;
        const symbol = slicerBpsk(estimate);

        // Determine error: use desired training symbol if available, else use hard decision
        const target = if (d_desired) |d| d else symbol;
        const err = target - estimate;

        // LMS weight updates for feedforward section
        for (self.ff_weights, 0..) |*w, idx| {
            w.* += 2.0 * self.mu_ff * err * self.feedforward_taps[idx];
        }

        // LMS weight updates for feedback section
        for (self.fb_weights, 0..) |*w, idx| {
            w.* += 2.0 * self.mu_fb * err * self.feedback_taps[idx];
        }

        // Shift feedback delay line using the decided/training symbol
        i = self.feedback_taps.len - 1;
        while (i > 0) : (i -= 1) {
            self.feedback_taps[i] = self.feedback_taps[i - 1];
        }
        if (self.feedback_taps.len > 0) {
            self.feedback_taps[0] = symbol;
        }

        return .{
            .estimate = estimate,
            .symbol = symbol,
            .err = err,
        };
    }
};

pub fn slicerBpsk(val: f64) f64 {
    return if (val >= 0.0) 1.0 else -1.0;
}

pub const ChannelSimulator = struct {
    impulse_response: []const f64,
    history: []f64,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, ir: []const f64) !ChannelSimulator {
        const h_copy = try allocator.dupe(f64, ir);
        const hist = try allocator.alloc(f64, ir.len);
        @memset(hist, 0.0);
        return ChannelSimulator{
            .impulse_response = h_copy,
            .history = hist,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *ChannelSimulator) void {
        self.allocator.free(self.impulse_response);
        self.allocator.free(self.history);
    }

    pub fn step(self: *ChannelSimulator, x: f64) f64 {
        var i: usize = self.history.len - 1;
        while (i > 0) : (i -= 1) {
            self.history[i] = self.history[i - 1];
        }
        self.history[0] = x;

        var y: f64 = 0.0;
        for (self.history, 0..) |h_val, idx| {
            y += h_val * self.impulse_response[idx];
        }
        return y;
    }
};

test "DfeEqualizer basic initialization and reset" {
    const gpa = std.testing.allocator;
    var dfe = try DfeEqualizer.init(gpa, 4, 2, 0.01, 0.01);
    defer dfe.deinit();

    try std.testing.expectEqual(@as(usize, 4), dfe.feedforward_taps.len);
    try std.testing.expectEqual(@as(usize, 2), dfe.feedback_taps.len);
    try std.testing.expectApproxEqAbs(0.0, dfe.ff_weights[0], 1e-9);

    dfe.ff_weights[0] = 1.5;
    dfe.reset();
    try std.testing.expectApproxEqAbs(0.0, dfe.ff_weights[0], 1e-9);
}

test "slicerBpsk threshold behavior" {
    try std.testing.expectEqual(1.0, slicerBpsk(0.1));
    try std.testing.expectEqual(1.0, slicerBpsk(0.0));
    try std.testing.expectEqual(-1.0, slicerBpsk(-0.001));
}

test "ChannelSimulator clean pass-through" {
    const gpa = std.testing.allocator;
    const ir = [_]f64{1.0};
    var chan = try ChannelSimulator.init(gpa, &ir);
    defer chan.deinit();

    const y1 = chan.step(1.0);
    const y2 = chan.step(-1.0);
    try std.testing.expectApproxEqAbs(1.0, y1, 1e-9);
    try std.testing.expectApproxEqAbs(-1.0, y2, 1e-9);
}

test "ChannelSimulator dispersion and ISI" {
    const gpa = std.testing.allocator;
    const ir = [_]f64{ 1.0, 0.5 };
    var chan = try ChannelSimulator.init(gpa, &ir);
    defer chan.deinit();

    const y1 = chan.step(1.0); // 1*1 + 0.5*0 = 1.0
    const y2 = chan.step(-1.0); // 1*(-1) + 0.5*1 = -0.5
    try std.testing.expectApproxEqAbs(1.0, y1, 1e-9);
    try std.testing.expectApproxEqAbs(-0.5, y2, 1e-9);
}

test "DfeEqualizer converges on simple channel" {
    const gpa = std.testing.allocator;
    const ir = [_]f64{ 1.0, 0.3 };
    var chan = try ChannelSimulator.init(gpa, &ir);
    defer chan.deinit();

    var dfe = try DfeEqualizer.init(gpa, 3, 2, 0.05, 0.05);
    defer dfe.deinit();

    // Prime feedforward weight to handle main tap
    dfe.ff_weights[0] = 1.0;

    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    var total_error: f64 = 0.0;
    var step_idx: usize = 0;
    while (step_idx < 100) : (step_idx += 1) {
        const bit: f64 = if (rand.boolean()) 1.0 else -1.0;
        const rx = chan.step(bit);
        const res = dfe.processSample(rx, bit);
        total_error += @abs(res.err);
    }

    try std.testing.expect(total_error < 50.0);
}

test "DfeEqualizer handles blind decision-directed mode" {
    const gpa = std.testing.allocator;
    var dfe = try DfeEqualizer.init(gpa, 2, 1, 0.01, 0.01);
    defer dfe.deinit();

    dfe.ff_weights[0] = 1.0;
    const res = dfe.processSample(0.8, null);
    try std.testing.expectEqual(1.0, res.symbol);
    try std.testing.expectApproxEqAbs(0.2, res.err, 1e-9);
}

test "DfeEqualizer multi-tap weight adaptation invariant" {
    const gpa = std.testing.allocator;
    var dfe = try DfeEqualizer.init(gpa, 3, 2, 0.1, 0.05);
    defer dfe.deinit();

    _ = dfe.processSample(1.2, 1.0);
    _ = dfe.processSample(-0.5, -1.0);
    _ = dfe.processSample(0.3, 1.0);

    // Verify weights changed from zero and remain finite
    var has_nonzero = false;
    for (dfe.ff_weights) |w| {
        if (w != 0.0) has_nonzero = true;
        try std.testing.expect(std.math.isFinite(w));
    }
    try std.testing.expect(has_nonzero);
}
