//! TOPIC: [ml and neural nets] Contrastive Sigmoid Loss (SigLIP) chunked pairwise logit accumulator
//!
//! SigLIP (Sigmoid Loss for Language Image Pre-training, Zhai et al. 2023) replaces the
//! softmax contrastive objective with a simple pairwise sigmoid loss over the full n x m
//! image/text logit grid. This module implements the numerically stable loss, its exact
//! analytic gradients with respect to the learnable temperature (logit scale), the learnable
//! bias, and the pair logits themselves, plus a chunked accumulator that folds arbitrarily
//! large pairwise logit grids without materializing them, and a full embedding-gradient
//! backward pass for joint image/text encoders.
//!
//! All routines operate on f64 for verification fidelity and are exact (no approximations)
//! up to floating point rounding. The chunked path is bit-comparable against the dense path.

const std = @import("std");

/// Learnable SigLIP calibration: z_ij = logit_scale * <img_i, txt_j> + logit_bias.
/// The paper initializes the scale from a learnable temperature and the bias to -10
/// (so the prior probability of a match is low); both are supported here.
pub const Calibration = struct {
    logit_scale: f64,
    logit_bias: f64 = 0.0,

    /// Effective inverse temperature actually used in logits.
    pub fn temperature(self: Calibration) f64 {
        return 1.0 / self.logit_scale;
    }
};

/// Per-pair decomposition of the SigLIP loss.
pub const PairTerm = struct {
    /// softplus(-y * z), i.e. -log sigmoid(y * z). Always >= 0.
    loss: f64,
    /// d loss / d z at this pair.
    d_logit: f64,
    /// d loss / d (logit_scale) contribution: d_logit * dot.
    d_scale: f64,
    /// d loss / d (logit_bias) contribution: d_logit.
    d_bias: f64,
    /// d loss / d (dot) contribution: d_logit * logit_scale.
    d_dot: f64,
};

/// Numerically stable softplus: log(1 + exp(x)).
pub fn softplus(x: f64) f64 {
    if (std.math.isNan(x)) return std.math.nan(f64);
    const hi = @max(x, 0.0);
    return hi + std.math.log1p(@exp(-@abs(x)));
}

/// Numerically stable log-sigmoid: -softplus(-x).
pub fn logSigmoid(x: f64) f64 {
    return -softplus(-x);
}

/// Numerically stable sigmoid. Saturates to exactly 0 or 1 beyond ~745 to avoid inf/inf.
pub fn sigmoid(x: f64) f64 {
    if (x >= 0) {
        const e = @exp(-x);
        return 1.0 / (1.0 + e);
    }
    const e = @exp(x);
    return e / (1.0 + e);
}

/// Sigmoid in a shifted, saturated form used by the gradient: sigmoid(-y*z) handles huge |z|.
fn negYzSigmoid(y: f64, z: f64) f64 {
    return sigmoid(-y * z);
}

/// Exact per-pair loss and analytic gradient bundle.
/// `label` must be +1.0 (matching pair) or -1.0 (non-matching pair); other values are
/// rejected with error.InvalidLabel so silent misuse cannot corrupt training.
pub fn pairTerm(cal: Calibration, dot: f64, label: f64) error{InvalidLabel}!PairTerm {
    if (label != 1.0 and label != -1.0) return error.InvalidLabel;
    const z = cal.logit_scale * dot + cal.logit_bias;
    const loss = softplus(-label * z);
    // d/dz softplus(-y z) = -y * sigmoid(-y z)
    const d_logit = -label * negYzSigmoid(label, z);
    return .{
        .loss = loss,
        .d_logit = d_logit,
        .d_scale = d_logit * dot,
        .d_bias = d_logit,
        .d_dot = d_logit * cal.logit_scale,
    };
}

/// Convenience scalar loss for one pair.
pub fn pairLoss(cal: Calibration, dot: f64, label: f64) error{InvalidLabel}!f64 {
    return (try pairTerm(cal, dot, label)).loss;
}

/// Running accumulator for chunked pairwise logit grids.
/// Memory usage is O(chunk) in the caller and O(1) here regardless of grid size.
pub const GridAccumulator = struct {
    pairs: u64 = 0,
    loss_sum: f64 = 0.0,
    d_logit_scale: f64 = 0.0,
    d_logit_bias: f64 = 0.0,

    /// Fold one flat chunk of (dot, label) pairs into the running totals.
    /// `dots` and `labels` must have equal length.
    pub fn addChunk(self: *GridAccumulator, cal: Calibration, dots: []const f64, labels: []const f64) error{ LengthMismatch, InvalidLabel }!void {
        if (dots.len != labels.len) return error.LengthMismatch;
        var i: usize = 0;
        while (i < dots.len) : (i += 1) {
            const t = try pairTerm(cal, dots[i], labels[i]);
            self.pairs += 1;
            self.loss_sum += t.loss;
            self.d_logit_scale += t.d_scale;
            self.d_logit_bias += t.d_bias;
        }
    }

    /// Fold a tile of `rows` rows by `cols` columns. `dots` holds the tile row-major
    /// with row stride `stride` (>= cols); `labels` holds exactly rows*cols entries.
    pub fn addTile(self: *GridAccumulator, cal: Calibration, dots: []const f64, labels: []const f64, rows: usize, cols: usize, stride: usize) error{ TileOutOfBounds, LengthMismatch, InvalidLabel }!void {
        if (rows == 0 or cols == 0) return error.TileOutOfBounds;
        if (stride < cols) return error.TileOutOfBounds;
        if ((rows - 1) * stride + cols > dots.len) return error.TileOutOfBounds;
        if (labels.len != rows * cols) return error.LengthMismatch;
        var r: usize = 0;
        while (r < rows) : (r += 1) {
            const base = r * stride;
            var c: usize = 0;
            while (c < cols) : (c += 1) {
                const t = try pairTerm(cal, dots[base + c], labels[r * cols + c]);
                self.pairs += 1;
                self.loss_sum += t.loss;
                self.d_logit_scale += t.d_scale;
                self.d_logit_bias += t.d_bias;
            }
        }
    }

    /// Mean pairwise loss over everything folded so far (0 pairs => 0).
    pub fn meanLoss(self: GridAccumulator) f64 {
        if (self.pairs == 0) return 0.0;
        return self.loss_sum / @as(f64, @floatFromInt(self.pairs));
    }
};

/// Result of a full grid evaluation, including per-logit gradients for backprop.
pub const GridResult = struct {
    acc: GridAccumulator,
    /// d loss / d z for every pair, row-major n*m.
    d_logits: []f64,

    pub fn deinit(self: *GridResult, gpa: std.mem.Allocator) void {
        gpa.free(self.d_logits);
    }
};

/// Dense, chunked evaluation of the complete n x m grid.
/// `image_embeds`: n rows of dim d, `text_embeds`: m rows of dim d (row-major).
/// `labels`: n x m row-major, entries +1.0 (match) / -1.0 (non-match).
/// `chunk_rows` controls how many image rows are live at once; 1 is minimal, n is maximal.
/// Caller owns the returned d_logits buffer (freed via GridResult.deinit).
pub fn evaluateGrid(
    gpa: std.mem.Allocator,
    cal: Calibration,
    image_embeds: []const f64,
    text_embeds: []const f64,
    labels: []const f64,
    n: usize,
    m: usize,
    dim: usize,
    chunk_rows: usize,
) !GridResult {
    if (chunk_rows == 0) return error.InvalidChunk;
    if (image_embeds.len != n * dim or text_embeds.len != m * dim or labels.len != n * m)
        return error.ShapeMismatch;
    const d_logits = try gpa.alloc(f64, n * m);
    errdefer gpa.free(d_logits);

    var acc: GridAccumulator = .{};
    const rows_per_chunk = @min(chunk_rows, n);
    var r0: usize = 0;
    while (r0 < n) : (r0 += rows_per_chunk) {
        const r1 = @min(r0 + rows_per_chunk, n);
        var r = r0;
        while (r < r1) : (r += 1) {
            const ibase = r * dim;
            var c: usize = 0;
            while (c < m) : (c += 1) {
                // dot product <img_r, txt_c>
                var dot: f64 = 0.0;
                var k: usize = 0;
                while (k < dim) : (k += 1) dot += image_embeds[ibase + k] * text_embeds[c * dim + k];
                const t = try pairTerm(cal, dot, labels[r * m + c]);
                d_logits[r * m + c] = t.d_logit; // d loss / d z
                acc.pairs += 1;
                acc.loss_sum += t.loss;
                acc.d_logit_scale += t.d_scale;
                acc.d_logit_bias += t.d_bias;
            }
        }
    }
    return .{ .acc = acc, .d_logits = d_logits };
}

/// Backpropagate grid logits into embedding gradients.
/// Fills `image_grads` (n*dim) and `text_grads` (m*dim); they are zeroed first.
/// Uses dz stored at d_logits (d loss / d z), so d<dot> = dz * scale.
pub fn backwardEmbeddings(
    cal: Calibration,
    image_embeds: []const f64,
    text_embeds: []const f64,
    d_logits: []const f64,
    image_grads: []f64,
    text_grads: []f64,
    n: usize,
    m: usize,
    dim: usize,
) error{ShapeMismatch}!void {
    if (image_embeds.len != n * dim or text_embeds.len != m * dim) return error.ShapeMismatch;
    if (d_logits.len != n * m or image_grads.len != n * dim or text_grads.len != m * dim)
        return error.ShapeMismatch;
    @memset(image_grads, 0.0);
    @memset(text_grads, 0.0);
    var r: usize = 0;
    while (r < n) : (r += 1) {
        const ibase = r * dim;
        var c: usize = 0;
        while (c < m) : (c += 1) {
            const dz = d_logits[r * m + c];
            const g = dz * cal.logit_scale; // d loss / d dot
            const tbase = c * dim;
            var k: usize = 0;
            while (k < dim) : (k += 1) {
                image_grads[ibase + k] += g * text_embeds[tbase + k];
                text_grads[tbase + k] += g * image_embeds[ibase + k];
            }
        }
    }
}

/// Fused forward+backward in one pass (no d_logits materialization).
/// Returns the accumulator; embedding grads are written into the provided buffers.
pub fn forwardBackward(
    cal: Calibration,
    image_embeds: []const f64,
    text_embeds: []const f64,
    labels: []const f64,
    image_grads: []f64,
    text_grads: []f64,
    n: usize,
    m: usize,
    dim: usize,
) error{ ShapeMismatch, InvalidLabel }!GridAccumulator {
    if (image_embeds.len != n * dim or text_embeds.len != m * dim or labels.len != n * m)
        return error.ShapeMismatch;
    if (image_grads.len != n * dim or text_grads.len != m * dim) return error.ShapeMismatch;
    @memset(image_grads, 0.0);
    @memset(text_grads, 0.0);
    var acc: GridAccumulator = .{};
    var r: usize = 0;
    while (r < n) : (r += 1) {
        const ibase = r * dim;
        var c: usize = 0;
        while (c < m) : (c += 1) {
            var dot: f64 = 0.0;
            var k: usize = 0;
            while (k < dim) : (k += 1) dot += image_embeds[ibase + k] * text_embeds[c * dim + k];
            const t = try pairTerm(cal, dot, labels[r * m + c]);
            acc.pairs += 1;
            acc.loss_sum += t.loss;
            acc.d_logit_scale += t.d_scale;
            acc.d_logit_bias += t.d_bias;
            const g = t.d_logit * cal.logit_scale;
            const tbase = c * dim;
            k = 0;
            while (k < dim) : (k += 1) {
                image_grads[ibase + k] += g * text_embeds[tbase + k];
                text_grads[tbase + k] += g * image_embeds[ibase + k];
            }
        }
    }
    return acc;
}

const testing = std.testing;
const test_gpa = testing.allocator;

test "softplus is stable and matches log(1+e^x) in normal range" {
    try testing.expectApproxEqAbs(@as(f64, 0.6931471805599453), softplus(0.0), 1e-12); // log 2
    try testing.expectApproxEqAbs(@as(f64, std.math.log(f64, std.math.e, 1.0 + std.math.e)), softplus(1.0), 1e-12);
    try testing.expect(softplus(1000.0) == 1000.0); // saturated, no inf
    try testing.expect(softplus(-1000.0) >= 0.0 and softplus(-1000.0) < 1e-300);
    try testing.expect(softplus(50.0) > 49.999);
    try testing.expect(std.math.isNan(softplus(std.math.nan(f64))));
}

test "logSigmoid and sigmoid round trip identities" {
    try testing.expectApproxEqAbs(@as(f64, -0.6931471805599453), logSigmoid(0.0), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), sigmoid(0.0), 1e-15);
    try testing.expectApproxEqAbs(@as(f64, 1.0), sigmoid(800.0), 0.0);
    try testing.expectApproxEqAbs(@as(f64, 0.0), sigmoid(-800.0), 0.0);
    // sigmoid(x) + sigmoid(-x) == 1
    var x: f64 = -30.0;
    while (x <= 30.0) : (x += 3.7) {
        try testing.expectApproxEqAbs(@as(f64, 1.0), sigmoid(x) + sigmoid(-x), 1e-14);
        // log(sigmoid(x)) == logSigmoid(x)
        try testing.expectApproxEqAbs(@log(sigmoid(x)), logSigmoid(x), 1e-12);
    }
}

test "softplus(x) - softplus(-x) == x (algebraic invariant)" {
    var x: f64 = -20.0;
    while (x <= 20.0) : (x += 1.3) {
        try testing.expectApproxEqAbs(x, softplus(x) - softplus(-x), 1e-10);
    }
}

test "pairTerm rejects invalid labels" {
    const cal: Calibration = .{ .logit_scale = 2.0, .logit_bias = -1.0 };
    try testing.expectError(error.InvalidLabel, pairTerm(cal, 0.5, 0.0));
    try testing.expectError(error.InvalidLabel, pairTerm(cal, 0.5, 2.0));
    try testing.expectError(error.InvalidLabel, pairTerm(cal, 0.5, -0.9999));
}

test "pairLoss is zero at large margin and log2 at zero logit" {
    const cal: Calibration = .{ .logit_scale = 1.0, .logit_bias = 0.0 };
    try testing.expectApproxEqAbs(@log(@as(f64, 2.0)), try pairLoss(cal, 0.0, 1.0), 1e-12);
    try testing.expectApproxEqAbs(@log(@as(f64, 2.0)), try pairLoss(cal, 0.0, -1.0), 1e-12);
    try testing.expect((try pairLoss(cal, 800.0, 1.0)) < 1e-300); // confident match
    try testing.expect((try pairLoss(cal, -800.0, -1.0)) < 1e-300); // confident non-match
    try testing.expectApproxEqAbs(@as(f64, 800.0), try pairLoss(cal, -800.0, 1.0), 1e-6); // confident miss ~ |z|
}

test "perfect calibration: matching labels beat mismatched labels" {
    const cal: Calibration = .{ .logit_scale = 10.0, .logit_bias = 0.0 };
    const pos = try pairLoss(cal, 3.0, 1.0);
    const neg = try pairLoss(cal, 3.0, -1.0);
    try testing.expect(pos < neg);
    try testing.expect(neg - pos > 25.0);
}

test "pairTerm analytic gradient matches finite differences" {
    const cals = [_]Calibration{
        .{ .logit_scale = 2.0, .logit_bias = -0.5 },
        .{ .logit_scale = 0.5, .logit_bias = 1.5 },
        .{ .logit_scale = 5.0, .logit_bias = 0.0 },
    };
    for (cals) |cal| {
        for ([_]f64{ 1.0, -1.0 }) |y| {
            const dot: f64 = 0.37;
            const t = try pairTerm(cal, dot, y);
            const h = 1e-6;
            const ds = (try pairLoss(.{ .logit_scale = cal.logit_scale + h, .logit_bias = cal.logit_bias }, dot, y) - try pairLoss(.{ .logit_scale = cal.logit_scale - h, .logit_bias = cal.logit_bias }, dot, y)) / (2 * h);
            const db = (try pairLoss(.{ .logit_scale = cal.logit_scale, .logit_bias = cal.logit_bias + h }, dot, y) - try pairLoss(.{ .logit_scale = cal.logit_scale, .logit_bias = cal.logit_bias - h }, dot, y)) / (2 * h);
            const dz = (softplus(-y * (cal.logit_scale * dot + cal.logit_bias + h)) - softplus(-y * (cal.logit_scale * dot + cal.logit_bias - h))) / (2 * h);
            try testing.expectApproxEqAbs(ds, t.d_scale, 1e-5);
            try testing.expectApproxEqAbs(db, t.d_bias, 1e-6);
            try testing.expectApproxEqAbs(dz, t.d_logit, 1e-6);
        }
    }
}

test "GridAccumulator addChunk equals folding elements individually" {
    const cal: Calibration = .{ .logit_scale = 1.7, .logit_bias = -0.3 };
    const dots = [_]f64{ 0.5, -2.0, 1.0, 3.5, -0.75, 0.125, 2.25, -1.5 };
    const labels = [_]f64{ 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0 };
    var acc: GridAccumulator = .{};
    try acc.addChunk(cal, &dots, &labels);
    var manual: GridAccumulator = .{};
    for (dots, labels) |d, y| try manual.addChunk(cal, &[_]f64{d}, &[_]f64{y});
    try testing.expectEqual(manual.pairs, acc.pairs);
    try testing.expectApproxEqAbs(manual.loss_sum, acc.loss_sum, 1e-12);
    try testing.expectApproxEqAbs(manual.d_logit_scale, acc.d_logit_scale, 1e-12);
    try testing.expectApproxEqAbs(manual.d_logit_bias, acc.d_logit_bias, 1e-12);
    try testing.expectError(error.LengthMismatch, acc.addChunk(cal, dots[0..4], labels[0..3]));
}

test "chunked tile evaluation equals flat evaluation for every split" {
    const cal: Calibration = .{ .logit_scale = 3.0, .logit_bias = 0.25 };
    const dots = [_]f64{ 1, -1, 2, 0, 0.5, -3, 4, 1.5, -0.5, 2, -2, 0.25 };
    const labels = [_]f64{ 1, 1, -1, -1, 1, -1, 1, 1, -1, 1, -1, -1 };
    var flat: GridAccumulator = .{};
    try flat.addChunk(cal, &dots, &labels);
    // proper tile test: 3 rows x 4 cols, stride 4
    var tiled: GridAccumulator = .{};
    try tiled.addTile(cal, dots[0..4], labels[0..4], 1, 4, 4);
    try tiled.addTile(cal, dots[4..8], labels[4..8], 1, 4, 4);
    try tiled.addTile(cal, dots[8..12], labels[8..12], 1, 4, 4);
    try testing.expectEqual(@as(u64, 12), tiled.pairs);
    try testing.expectApproxEqAbs(flat.loss_sum, tiled.loss_sum, 1e-12);
    try testing.expectApproxEqAbs(flat.d_logit_scale, tiled.d_logit_scale, 1e-12);
    try testing.expectError(error.TileOutOfBounds, tiled.addTile(cal, &dots, &labels, 20, 4, 4));
    try testing.expectError(error.TileOutOfBounds, tiled.addTile(cal, dots[0..4], labels[0..4], 1, 4, 3));
    try testing.expectError(error.LengthMismatch, tiled.addTile(cal, dots[0..4], labels[0..3], 1, 4, 4));
}

test "evaluateGrid matches hand-computed 2x2 case" {
    const cal: Calibration = .{ .logit_scale = 1.0, .logit_bias = 0.0 };
    // img: [1,0],[0,1]; txt: [2,0],[0,3]; dots: 2,0,0,3
    const imgs = [_]f64{ 1, 0, 0, 1 };
    const txts = [_]f64{ 2, 0, 0, 3 };
    const labels = [_]f64{ 1.0, -1.0, -1.0, 1.0 };
    var res = try evaluateGrid(test_gpa, cal, &imgs, &txts, &labels, 2, 2, 2, 1);
    defer res.deinit(test_gpa);
    try testing.expectEqual(@as(u64, 4), res.acc.pairs);
    const expected = (try pairLoss(cal, 2.0, 1.0)) + (try pairLoss(cal, 0.0, -1.0)) + (try pairLoss(cal, 0.0, -1.0)) + (try pairLoss(cal, 3.0, 1.0));
    try testing.expectApproxEqAbs(expected, res.acc.loss_sum, 1e-12);
    try testing.expectApproxEqAbs(expected / 4.0, res.acc.meanLoss(), 1e-12);
    // d_logits should hold d loss / d z per pair
    const dz00 = (try pairTerm(cal, 2.0, 1.0)).d_logit;
    try testing.expectApproxEqAbs(dz00, res.d_logits[0], 1e-15);
}

test "evaluateGrid chunk_rows invariance: 1, 2 and 7 chunks give identical results" {
    const cal: Calibration = .{ .logit_scale = 2.5, .logit_bias = -1.25 };
    const n = 5;
    const m = 3;
    const dim = 4;
    var imgs: [n * dim]f64 = undefined;
    var txts: [m * dim]f64 = undefined;
    var labels: [n * m]f64 = undefined;
    var seed: u64 = 0x9e3779b97f4a7c15;
    const rand01 = struct {
        fn next(s: *u64) f64 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @as(f64, @floatFromInt(s.* >> 11)) / @as(f64, @floatFromInt(@as(u64, 1) << 53));
        }
    }.next;
    for (&imgs) |*v| v.* = rand01(&seed) * 2 - 1;
    for (&txts) |*v| v.* = rand01(&seed) * 2 - 1;
    for (&labels, 0..) |*v, i| v.* = if (i % 4 == 0) 1.0 else -1.0;
    var losses: [3]f64 = undefined;
    var scales: [3]f64 = undefined;
    for ([_]usize{ 1, 2, 7 }, 0..) |chunk, i| {
        var res = try evaluateGrid(test_gpa, cal, &imgs, &txts, &labels, n, m, dim, chunk);
        defer res.deinit(test_gpa);
        losses[i] = res.acc.loss_sum;
        scales[i] = res.acc.d_logit_scale;
    }
    try testing.expectApproxEqAbs(losses[0], losses[1], 1e-10);
    try testing.expectApproxEqAbs(losses[0], losses[2], 1e-10);
    try testing.expectApproxEqAbs(scales[0], scales[2], 1e-10);
}

test "evaluateGrid rejects bad shapes and zero chunk" {
    const cal: Calibration = .{ .logit_scale = 1.0 };
    try testing.expectError(error.InvalidChunk, evaluateGrid(test_gpa, cal, &[_]f64{}, &[_]f64{}, &[_]f64{}, 0, 0, 0, 0));
    try testing.expectError(error.ShapeMismatch, evaluateGrid(test_gpa, cal, &[_]f64{ 1, 2 }, &[_]f64{1}, &[_]f64{1}, 1, 1, 1, 1));
}

test "backwardEmbeddings zeroes and fills grads consistent with fused pass" {
    const cal: Calibration = .{ .logit_scale = 1.3, .logit_bias = 0.4 };
    const imgs = [_]f64{ 0.5, -1.0, 2.0, 0.25, 1.0, -0.5 };
    const txts = [_]f64{ 1.0, 1.0, -1.0, 0.5 };
    const labels = [_]f64{ 1.0, -1.0, -1.0, 1.0, 1.0, -1.0 };
    var res = try evaluateGrid(test_gpa, cal, &imgs, &txts, &labels, 3, 2, 2, 2);
    defer res.deinit(test_gpa);
    var ig: [6]f64 = undefined;
    var tg: [4]f64 = undefined;
    try backwardEmbeddings(cal, &imgs, &txts, res.d_logits, &ig, &tg, 3, 2, 2);
    var ig2: [6]f64 = undefined;
    var tg2: [4]f64 = undefined;
    const acc = try forwardBackward(cal, &imgs, &txts, &labels, &ig2, &tg2, 3, 2, 2);
    try testing.expectEqual(acc.pairs, res.acc.pairs);
    try testing.expectApproxEqAbs(acc.loss_sum, res.acc.loss_sum, 1e-12);
    for (ig, ig2) |a, b| try testing.expectApproxEqAbs(a, b, 1e-12);
    for (tg, tg2) |a, b| try testing.expectApproxEqAbs(a, b, 1e-12);
    try testing.expectError(error.ShapeMismatch, backwardEmbeddings(cal, &imgs, &txts, res.d_logits[0..5], &ig, &tg, 3, 2, 2));
}

test "embedding gradients match finite differences of the grid loss" {
    const cal: Calibration = .{ .logit_scale = 1.8, .logit_bias = -0.7 };
    const imgs0 = [_]f64{ 0.6, -0.4, 1.2, 0.9 };
    const txts = [_]f64{ 0.3, 0.8, -0.7, 0.5 };
    const labels = [_]f64{ 1.0, -1.0, -1.0, 1.0 };
    var ig: [4]f64 = undefined;
    var tg: [4]f64 = undefined;
    _ = try forwardBackward(cal, &imgs0, &txts, &labels, &ig, &tg, 2, 2, 2);
    const h = 1e-6;
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        var plus = imgs0;
        var minus = imgs0;
        plus[i] += h;
        minus[i] -= h;
        var rp = try evaluateGrid(test_gpa, cal, &plus, &txts, &labels, 2, 2, 2, 2);
        defer rp.deinit(test_gpa);
        var rm = try evaluateGrid(test_gpa, cal, &minus, &txts, &labels, 2, 2, 2, 2);
        defer rm.deinit(test_gpa);
        const fd = (rp.acc.loss_sum - rm.acc.loss_sum) / (2 * h);
        try testing.expectApproxEqAbs(fd, ig[i], 1e-5);
    }
    i = 0;
    while (i < 4) : (i += 1) {
        var plus = txts;
        var minus = txts;
        plus[i] += h;
        minus[i] -= h;
        var rp = try evaluateGrid(test_gpa, cal, &imgs0, &plus, &labels, 2, 2, 2, 2);
        defer rp.deinit(test_gpa);
        var rm = try evaluateGrid(test_gpa, cal, &imgs0, &minus, &labels, 2, 2, 2, 2);
        defer rm.deinit(test_gpa);
        const fd = (rp.acc.loss_sum - rm.acc.loss_sum) / (2 * h);
        try testing.expectApproxEqAbs(fd, tg[i], 1e-5);
    }
}

test "meanLoss is zero for empty grid and equals sum/pairs otherwise" {
    var acc: GridAccumulator = .{};
    try testing.expectEqual(@as(f64, 0.0), acc.meanLoss());
    const cal: Calibration = .{ .logit_scale = 1.0 };
    try acc.addChunk(cal, &[_]f64{ 0.0, 0.0 }, &[_]f64{ 1.0, -1.0 });
    try testing.expectApproxEqAbs(@log(@as(f64, 2.0)), acc.meanLoss(), 1e-12);
}

test "Calibration temperature is reciprocal of logit_scale" {
    const cal: Calibration = .{ .logit_scale = 4.0, .logit_bias = 0.0 };
    try testing.expectApproxEqAbs(@as(f64, 0.25), cal.temperature(), 1e-15);
    try testing.expectEqual(@as(f64, 0.0), (Calibration{ .logit_scale = 1.0 }).logit_bias);
}

test "batch convergence: one gradient step on scale and bias reduces grid loss" {
    const cal0: Calibration = .{ .logit_scale = 0.5, .logit_bias = 0.0 };
    const imgs = [_]f64{ 1, 0, 0, 1, 1, 1 };
    const txts = [_]f64{ 1, 0, 0, 1 };
    const labels = [_]f64{ 1.0, -1.0, -1.0, 1.0, -1.0, -1.0 };
    var res = try evaluateGrid(test_gpa, cal0, &imgs, &txts, &labels, 3, 2, 2, 3);
    defer res.deinit(test_gpa);
    const lr = 0.5;
    const cal1: Calibration = .{
        .logit_scale = cal0.logit_scale - lr * res.acc.d_logit_scale / 6.0,
        .logit_bias = cal0.logit_bias - lr * res.acc.d_logit_bias / 6.0,
    };
    var res1 = try evaluateGrid(test_gpa, cal1, &imgs, &txts, &labels, 3, 2, 2, 3);
    defer res1.deinit(test_gpa);
    try testing.expect(res1.acc.loss_sum < res.acc.loss_sum);
}
