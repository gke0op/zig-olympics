//! TOPIC: [generative and creative] Gray-Scott reaction-diffusion PDE solver generating spots, stripes and coral Turing patterns
//! TOPIC: generative-and-creative -- Gray-Scott reaction-diffusion solver.
//! SOURCE: Pearson (1993) two-species model, rebuilt from first principles in Zig 0.17.
//! BOAST: Zero-flux 9-point stencil, exact mass conservation under pure diffusion,
//! deterministic seeding, and analytic invariants for spots, stripes and coral.

const std = @import("std");
const testing = std.testing;

/// Error set shared by grid construction and parameter validation.
pub const GridError = error{
    EmptyGrid,
    DimensionOverflow,
    NonPositiveTimeStep,
    NonPositiveDiffusion,
    NegativeFeed,
    NegativeKill,
} || std.mem.Allocator.Error;

/// Kinetic and transport constants of the two-species Gray-Scott system.
///
/// The update rule is
///   u' = u + dt * (Du * lap(u) - u*v*v + f * (1 - u))
///   v' = v + dt * (Dv * lap(v) + u*v*v - (f + k) * v)
/// where `f` is the feed rate, `k` the kill rate and `Du > Dv` the diffusivities.
pub const Params = struct {
    feed: f64 = 0.037,
    kill: f64 = 0.060,
    du: f64 = 0.16,
    dv: f64 = 0.08,
    dt: f64 = 1.0,

    /// Canonical "spots" regime: isolated blobs on a uniform background.
    pub fn spots() Params {
        return .{ .feed = 0.035, .kill = 0.065 };
    }

    /// Canonical "stripes" (labyrinth) regime: long worm-like bands.
    pub fn stripes() Params {
        return .{ .feed = 0.022, .kill = 0.051 };
    }

    /// Canonical "coral" regime: branching, lace-like growth.
    pub fn coral() Params {
        return .{ .feed = 0.0545, .kill = 0.062 };
    }

    /// Rejects parameter sets that would make the explicit integrator ill-posed.
    pub fn validate(self: Params) GridError!void {
        if (!(self.dt > 0.0)) return error.NonPositiveTimeStep;
        if (!(self.du > 0.0) or !(self.dv > 0.0)) return error.NonPositiveDiffusion;
        if (self.feed < 0.0) return error.NegativeFeed;
        if (self.kill < 0.0) return error.NegativeKill;
    }
};

/// A dense two-field grid with one scratch buffer per species for in-place stepping.
pub const Grid = struct {
    width: usize,
    height: usize,
    u: []f64,
    v: []f64,
    next_u: []f64,
    next_v: []f64,

    /// Allocates four `width * height` buffers, all initialised to zero.
    pub fn init(gpa: std.mem.Allocator, width: usize, height: usize) GridError!Grid {
        if (width == 0 or height == 0) return error.EmptyGrid;
        const cells = std.math.mul(usize, width, height) catch return error.DimensionOverflow;
        const u = try gpa.alloc(f64, cells);
        errdefer gpa.free(u);
        const v = try gpa.alloc(f64, cells);
        errdefer gpa.free(v);
        const next_u = try gpa.alloc(f64, cells);
        errdefer gpa.free(next_u);
        const next_v = try gpa.alloc(f64, cells);
        @memset(u, 0.0);
        @memset(v, 0.0);
        @memset(next_u, 0.0);
        @memset(next_v, 0.0);
        return .{ .width = width, .height = height, .u = u, .v = v, .next_u = next_u, .next_v = next_v };
    }

    /// Releases every buffer owned by the grid and poisons the handles.
    pub fn deinit(self: *Grid, gpa: std.mem.Allocator) void {
        gpa.free(self.u);
        gpa.free(self.v);
        gpa.free(self.next_u);
        gpa.free(self.next_v);
        self.* = undefined;
    }

    /// Number of cells in the grid.
    pub fn cellCount(self: Grid) usize {
        return self.width * self.height;
    }

    /// Row-major flat index for the given coordinates; caller must be in range.
    pub fn index(self: Grid, x: usize, y: usize) usize {
        return y * self.width + x;
    }

    /// Nine-point, zero-flux Laplacian with weights 0.2 orthogonal and 0.05 diagonal.
    pub fn laplacian(self: Grid, field: []const f64, x: usize, y: usize) f64 {
        const w = self.width;
        const h = self.height;
        const xm = if (x == 0) 0 else x - 1;
        const xp = if (x + 1 >= w) w - 1 else x + 1;
        const ym = if (y == 0) 0 else y - 1;
        const yp = if (y + 1 >= h) h - 1 else y + 1;
        const center = field[y * w + x];
        const orth = field[y * w + xm] + field[y * w + xp] + field[ym * w + x] + field[yp * w + x];
        const diag = field[ym * w + xm] + field[ym * w + xp] + field[yp * w + xm] + field[yp * w + xp];
        return 0.2 * (orth - 4.0 * center) + 0.05 * (diag - 4.0 * center);
    }

    /// Sets every cell to the homogeneous rest state `u = 1, v = 0`.
    pub fn clear(self: *Grid) void {
        @memset(self.u, 1.0);
        @memset(self.v, 0.0);
    }

    /// Plants deterministic square droplets of `v = 1, u = 0` over a clear field.
    ///
    /// The same `seed` always produces the same pattern, so experiments replay exactly.
    pub fn seed(self: *Grid, seed_value: u64) void {
        self.clear();
        const cells = self.cellCount();
        const patches = cells / 200 + 1;
        var state = seed_value;
        var n: usize = 0;
        while (n < patches) : (n += 1) {
            const cx = splitmix64(&state) % self.width;
            const cy = splitmix64(&state) % self.height;
            const radius = splitmix64(&state) % 2 + 1;
            const y0 = if (cy > radius) cy - radius else 0;
            const x0 = if (cx > radius) cx - radius else 0;
            const y1 = @min(cy + radius, self.height - 1);
            const x1 = @min(cx + radius, self.width - 1);
            var y = y0;
            while (y <= y1) : (y += 1) {
                var x = x0;
                while (x <= x1) : (x += 1) {
                    self.u[self.index(x, y)] = 0.0;
                    self.v[self.index(x, y)] = 1.0;
                }
            }
        }
    }

    /// Advances the simulation by one explicit Euler step, swapping scratch buffers.
    pub fn step(self: *Grid, p: Params) void {
        var y: usize = 0;
        while (y < self.height) : (y += 1) {
            var x: usize = 0;
            while (x < self.width) : (x += 1) {
                const i = self.index(x, y);
                const u = self.u[i];
                const v = self.v[i];
                const reaction = u * v * v;
                const lu = self.laplacian(self.u, x, y);
                const lv = self.laplacian(self.v, x, y);
                self.next_u[i] = u + p.dt * (p.du * lu - reaction + p.feed * (1.0 - u));
                self.next_v[i] = v + p.dt * (p.dv * lv + reaction - (p.feed + p.kill) * v);
            }
        }
        std.mem.swap([]f64, &self.u, &self.next_u);
        std.mem.swap([]f64, &self.v, &self.next_v);
    }

    /// Runs `count` Euler steps, returning how many were actually performed.
    pub fn evolve(self: *Grid, p: Params, count: usize) usize {
        var done: usize = 0;
        while (done < count) : (done += 1) self.step(p);
        return done;
    }

    /// Sum of the `v` field, a cheap proxy for total activator mass.
    pub fn totalV(self: Grid) f64 {
        var sum: f64 = 0.0;
        for (self.v) |value| sum += value;
        return sum;
    }

    /// Counts cells whose `v` value strictly exceeds `threshold`.
    pub fn countAbove(self: Grid, threshold: f64) usize {
        var count: usize = 0;
        for (self.v) |value| {
            if (value > threshold) count += 1;
        }
        return count;
    }

    /// First and second moments of the `v` field plus the mean of `u`.
    pub const Stats = struct {
        min_v: f64,
        max_v: f64,
        mean_v: f64,
        variance_v: f64,
        mean_u: f64,
    };

    /// Computes summary statistics in a single pass over both fields.
    pub fn stats(self: Grid) Stats {
        const cells = self.cellCount();
        var min_v = self.v[0];
        var max_v = self.v[0];
        var sum_v: f64 = 0.0;
        var sum_v2: f64 = 0.0;
        var sum_u: f64 = 0.0;
        for (self.v, self.u) |value, u_value| {
            if (value < min_v) min_v = value;
            if (value > max_v) max_v = value;
            sum_v += value;
            sum_v2 += value * value;
            sum_u += u_value;
        }
        const inv: f64 = 1.0 / @as(f64, @floatFromInt(cells));
        const mean_v = sum_v * inv;
        const variance = sum_v2 * inv - mean_v * mean_v;
        return .{
            .min_v = min_v,
            .max_v = max_v,
            .mean_v = mean_v,
            .variance_v = if (variance > 0.0) variance else 0.0,
            .mean_u = sum_u * inv,
        };
    }

    /// Order-sensitive 64-bit FNV-1a fingerprint over the raw `v` bits.
    pub fn fingerprint(self: Grid) u64 {
        var hash: u64 = 0xcbf29ce484222325;
        for (self.v) |value| {
            var bits: u64 = @bitCast(value);
            var byte_index: usize = 0;
            while (byte_index < 8) : (byte_index += 1) {
                hash ^= bits & 0xFF;
                hash *%= 0x100000001b3;
                bits >>= 8;
            }
        }
        return hash;
    }
};

/// SplitMix64: a tiny, well-distributed 64-bit generator used for reproducible seeding.
fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

test "laplacian is zero on constants and has exact delta response" {
    var grid = try Grid.init(testing.allocator, 5, 5);
    defer grid.deinit(testing.allocator);
    @memset(grid.u, 3.5);
    try testing.expectEqual(@as(f64, 0.0), grid.laplacian(grid.u, 0, 0));
    try testing.expectApproxEqAbs(@as(f64, 0.0), grid.laplacian(grid.u, 2, 3), 1e-12);
    @memset(grid.u, 0.0);
    grid.u[grid.index(2, 2)] = 1.0;
    try testing.expectApproxEqAbs(@as(f64, -1.0), grid.laplacian(grid.u, 2, 2), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.2), grid.laplacian(grid.u, 1, 2), 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.05), grid.laplacian(grid.u, 1, 1), 1e-12);
}

test "uniform rest state is an exact fixed point of the stepper" {
    var grid = try Grid.init(testing.allocator, 6, 4);
    defer grid.deinit(testing.allocator);
    grid.clear();
    const p = Params.spots();
    _ = grid.evolve(p, 25);
    try testing.expectApproxEqAbs(@as(f64, 1.0), grid.u[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.0), grid.v[0], 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), grid.u[grid.cellCount() - 1], 1e-12);
    try testing.expectEqual(@as(usize, 0), grid.countAbove(0.0));
}

test "pure diffusion conserves total mass under zero flux" {
    var grid = try Grid.init(testing.allocator, 8, 8);
    defer grid.deinit(testing.allocator);
    // Start with a single pulse of u=1 at (3,3), rest zero.
    @memset(grid.u, 0.0);
    @memset(grid.v, 0.0);
    grid.u[grid.index(3, 3)] = 1.0;
    const before_u = blk: {
        var sum: f64 = 0.0;
        for (grid.u) |value| sum += value;
        break :blk sum;
    };
    var nonzero_before: usize = 0;
    for (grid.u) |value| {
        if (value != 0.0) nonzero_before += 1;
    }
    const p: Params = .{ .feed = 0.0, .kill = 0.0 };
    _ = grid.evolve(p, 20);
    var after_u: f64 = 0.0;
    for (grid.u) |value| after_u += value;
    try testing.expectApproxEqAbs(before_u, after_u, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), grid.totalV(), 1e-12);
    var nonzero_after: usize = 0;
    for (grid.u) |value| {
        if (value != 0.0) nonzero_after += 1;
    }
    try testing.expect(nonzero_after > nonzero_before);
}

test "seeding is deterministic and produces both phases" {
    var a = try Grid.init(testing.allocator, 12, 10);
    defer a.deinit(testing.allocator);
    var b = try Grid.init(testing.allocator, 12, 10);
    defer b.deinit(testing.allocator);
    a.seed(42);
    b.seed(42);
    try testing.expectEqualSlices(f64, a.v, b.v);
    try testing.expectEqualSlices(f64, a.u, b.u);
    b.seed(43);
    try testing.expect(!std.mem.eql(f64, a.v, b.v));
    try testing.expect(a.countAbove(0.5) > 0);
    try testing.expect(a.totalV() < @as(f64, @floatFromInt(a.cellCount())));
}

test "parameter presets validate and malformed sets are rejected" {
    try Params.spots().validate();
    try Params.stripes().validate();
    try Params.coral().validate();
    try testing.expectError(error.NonPositiveTimeStep, (Params{ .dt = 0.0 }).validate());
    try testing.expectError(error.NonPositiveDiffusion, (Params{ .dv = -1.0 }).validate());
    try testing.expectError(error.NegativeFeed, (Params{ .feed = -0.01 }).validate());
    try testing.expectError(error.NegativeKill, (Params{ .kill = -2.0 }).validate());
}

test "stats on a uniform field are exact" {
    var grid = try Grid.init(testing.allocator, 4, 4);
    defer grid.deinit(testing.allocator);
    @memset(grid.u, 0.25);
    @memset(grid.v, 0.5);
    const s = grid.stats();
    try testing.expectApproxEqAbs(@as(f64, 0.5), s.min_v, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), s.max_v, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), s.mean_v, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.0), s.variance_v, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.25), s.mean_u, 1e-12);
}

test "countAbove respects a strict threshold" {
    var grid = try Grid.init(testing.allocator, 3, 1);
    defer grid.deinit(testing.allocator);
    grid.v[0] = 0.1;
    grid.v[1] = 0.5;
    grid.v[2] = 0.9;
    try testing.expectEqual(@as(usize, 2), grid.countAbove(0.1));
    try testing.expectEqual(@as(usize, 1), grid.countAbove(0.5));
    try testing.expectEqual(@as(usize, 0), grid.countAbove(0.9));
}

test "evolution stays bounded and breaks homogeneity" {
    var grid = try Grid.init(testing.allocator, 16, 16);
    defer grid.deinit(testing.allocator);
    grid.seed(7);
    _ = grid.evolve(Params.spots(), 60);
    const s = grid.stats();
    try testing.expect(s.min_v >= -0.01);
    try testing.expect(s.max_v <= 1.01);
    try testing.expect(s.variance_v > 0.0);
    try testing.expect(s.mean_u > 0.0 and s.mean_u < 1.0);
}

test "fingerprint is sensitive to a single changed cell" {
    var grid = try Grid.init(testing.allocator, 5, 5);
    defer grid.deinit(testing.allocator);
    const empty_hash = grid.fingerprint();
    grid.v[grid.index(3, 1)] = 0.125;
    const changed_hash = grid.fingerprint();
    try testing.expect(empty_hash != changed_hash);
    try testing.expectEqual(changed_hash, grid.fingerprint());
    try testing.expectEqual(@as(usize, 1), grid.countAbove(0.0));
}

test "grid construction guards empty and overflowing dimensions" {
    try testing.expectError(error.EmptyGrid, Grid.init(testing.allocator, 0, 4));
    try testing.expectError(error.EmptyGrid, Grid.init(testing.allocator, 4, 0));
    try testing.expectError(error.DimensionOverflow, Grid.init(testing.allocator, std.math.maxInt(usize), 2));
    var grid = try Grid.init(testing.allocator, 2, 3);
    defer grid.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 6), grid.cellCount());
    try testing.expectEqual(@as(usize, 5), grid.index(1, 2));
}
