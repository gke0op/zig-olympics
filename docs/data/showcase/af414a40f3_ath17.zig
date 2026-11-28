//! TOPIC: [tensors and linear algebra] strided N-dimensional tensor view with reshape, transpose and slice
//! tensors and linear algebra: strided N-dimensional tensor view with reshape, transpose and slice
//! SOURCE: NumPy stride/shape model; contiguous row-major (C) order; reshape validity via numel equality and contiguity.
//! BOAST: Owned+view tensor with OOM-safe allocation, exact strided indexing, and algebraic invariant tests.

const std = @import("std");
const testing = std.testing;

pub fn Tensor(comptime T: type) type {
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        data: []T,
        owns_data: bool,
        shape: []usize,
        strides: []usize,
        offset: usize,

        pub const Error = error{
            ShapeMismatch,
            NotContiguous,
            InvalidPermutation,
            OutOfBounds,
            OutOfMemory,
        };

        pub fn init(allocator: std.mem.Allocator, shape: []const usize) Error!Self {
            const shape_copy = allocator.dupe(usize, shape) catch return error.OutOfMemory;
            errdefer allocator.free(shape_copy);
            const strides = computeStrides(allocator, shape) catch return error.OutOfMemory;
            errdefer allocator.free(strides);
            const n = numelOf(shape);
            const data = allocator.alloc(T, n) catch return error.OutOfMemory;
            @memset(data, @as(T, 0));
            return .{
                .allocator = allocator,
                .data = data,
                .owns_data = true,
                .shape = shape_copy,
                .strides = strides,
                .offset = 0,
            };
        }

        pub fn initWithValue(allocator: std.mem.Allocator, shape: []const usize, value: T) Error!Self {
            const shape_copy = allocator.dupe(usize, shape) catch return error.OutOfMemory;
            errdefer allocator.free(shape_copy);
            const strides = computeStrides(allocator, shape) catch return error.OutOfMemory;
            errdefer allocator.free(strides);
            const n = numelOf(shape);
            const data = allocator.alloc(T, n) catch return error.OutOfMemory;
            @memset(data, value);
            return .{
                .allocator = allocator,
                .data = data,
                .owns_data = true,
                .shape = shape_copy,
                .strides = strides,
                .offset = 0,
            };
        }

        pub fn fromSlice(allocator: std.mem.Allocator, shape: []const usize, data: []const T) Error!Self {
            if (numelOf(shape) != data.len) return error.ShapeMismatch;
            const shape_copy = allocator.dupe(usize, shape) catch return error.OutOfMemory;
            errdefer allocator.free(shape_copy);
            const strides = computeStrides(allocator, shape) catch return error.OutOfMemory;
            errdefer allocator.free(strides);
            const mutable: []T = @constCast(data);
            return .{
                .allocator = allocator,
                .data = mutable,
                .owns_data = false,
                .shape = shape_copy,
                .strides = strides,
                .offset = 0,
            };
        }

        pub fn deinit(self: *Self) void {
            if (self.owns_data) self.allocator.free(self.data);
            self.allocator.free(self.shape);
            self.allocator.free(self.strides);
            self.* = undefined;
        }

        pub fn numel(self: *const Self) usize {
            return numelOf(self.shape);
        }

        pub fn rank(self: *const Self) usize {
            return self.shape.len;
        }

        pub fn isContiguous(self: *const Self) bool {
            if (self.shape.len == 0) return true;
            var expected: usize = 1;
            var i: usize = self.shape.len;
            while (i > 0) {
                i -= 1;
                if (self.strides[i] != expected) return false;
                expected *= self.shape[i];
            }
            return true;
        }

        pub fn at(self: *const Self, indices: []const usize) T {
            const linear = self.linearIndex(indices);
            return self.data[self.offset + linear];
        }

        pub fn set(self: *Self, indices: []const usize, value: T) void {
            const linear = self.linearIndex(indices);
            self.data[self.offset + linear] = value;
        }

        fn linearIndex(self: *const Self, indices: []const usize) usize {
            std.debug.assert(indices.len == self.shape.len);
            var idx: usize = 0;
            for (indices, 0..) |v, i| {
                std.debug.assert(v < self.shape[i]);
                idx += v * self.strides[i];
            }
            return idx;
        }

        pub fn reshape(self: *const Self, new_shape: []const usize) Error!Self {
            if (numelOf(new_shape) != self.numel()) return error.ShapeMismatch;
            if (!self.isContiguous()) return error.NotContiguous;
            const shape_copy = self.allocator.dupe(usize, new_shape) catch return error.OutOfMemory;
            errdefer self.allocator.free(shape_copy);
            const strides = try computeStrides(self.allocator, new_shape);
            return .{
                .allocator = self.allocator,
                .data = self.data,
                .owns_data = false,
                .shape = shape_copy,
                .strides = strides,
                .offset = self.offset,
            };
        }

        pub fn transpose(self: *const Self, perm: []const usize) Error!Self {
            if (perm.len != self.shape.len) return error.InvalidPermutation;
            // validate permutation
            var seen = self.allocator.alloc(bool, perm.len) catch return error.OutOfMemory;
            defer self.allocator.free(seen);
            @memset(seen, false);
            for (perm) |p| {
                if (p >= perm.len) return error.InvalidPermutation;
                if (seen[p]) return error.InvalidPermutation;
                seen[p] = true;
            }
            const new_shape = self.allocator.alloc(usize, perm.len) catch return error.OutOfMemory;
            const new_strides = self.allocator.alloc(usize, perm.len) catch {
                self.allocator.free(new_shape);
                return error.OutOfMemory;
            };
            for (perm, 0..) |p, i| {
                new_shape[i] = self.shape[p];
                new_strides[i] = self.strides[p];
            }
            return .{
                .allocator = self.allocator,
                .data = self.data,
                .owns_data = false,
                .shape = new_shape,
                .strides = new_strides,
                .offset = self.offset,
            };
        }

        pub fn slice(self: *const Self, ranges: []const Range) Error!Self {
            if (ranges.len != self.shape.len) return error.ShapeMismatch;
            const new_shape = self.allocator.alloc(usize, ranges.len) catch return error.OutOfMemory;
            errdefer self.allocator.free(new_shape);
            const new_strides = self.allocator.alloc(usize, ranges.len) catch return error.OutOfMemory;
            errdefer self.allocator.free(new_strides);

            var new_offset = self.offset;
            for (ranges, 0..) |r, i| {
                if (r.start > r.end or r.end > self.shape[i]) return error.OutOfBounds;
                const len = r.end - r.start;
                new_shape[i] = len;
                new_strides[i] = self.strides[i];
                new_offset += r.start * self.strides[i];
            }
            return .{
                .allocator = self.allocator,
                .data = self.data,
                .owns_data = false,
                .shape = new_shape,
                .strides = new_strides,
                .offset = new_offset,
            };
        }

        pub const Range = struct {
            start: usize,
            end: usize,
        };

        pub fn fill(self: *Self, value: T) void {
            const total = self.numel();
            var flat: usize = 0;
            while (flat < total) : (flat += 1) {
                var indices: [16]usize = @splat(0);
                const remaining = flat;
                // compute mixed-radix digits from last axis upward
                var i: usize = self.shape.len;
                while (i > 0) {
                    i -= 1;
                    // divisor = product of shape[i+1..]
                    var div: usize = 1;
                    var j: usize = i + 1;
                    while (j < self.shape.len) : (j += 1) div *= self.shape[j];
                    indices[i] = (remaining / div) % self.shape[i];
                }
                const linear = self.linearIndex(indices[0..self.shape.len]);
                self.data[self.offset + linear] = value;
            }
        }
    };
}

fn numelOf(shape: []const usize) usize {
    var n: usize = 1;
    for (shape) |d| n *= d;
    // empty shape => 1 (scalar)
    if (shape.len == 0) n = 1;
    return n;
}

fn computeStrides(allocator: std.mem.Allocator, shape: []const usize) ![]usize {
    const strides = try allocator.alloc(usize, shape.len);
    if (shape.len == 0) return strides;
    var s: usize = 1;
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        strides[i] = s;
        s *= shape[i];
    }
    return strides;
}

// ---------- tests ----------

test "Tensor init zeros and numel" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 3 });
    defer t.deinit();
    try testing.expectEqual(@as(usize, 6), t.numel());
    try testing.expectEqual(@as(usize, 2), t.rank());
    try testing.expect(t.isContiguous());
    for (0..2) |i| for (0..3) |j| {
        try testing.expectEqual(@as(f64, 0.0), t.at(&.{ i, j }));
    };
}

test "Tensor set and at round trip" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 2 });
    defer t.deinit();
    t.set(&.{ 0, 0 }, 1.0);
    t.set(&.{ 0, 1 }, 2.0);
    t.set(&.{ 1, 0 }, 3.0);
    t.set(&.{ 1, 1 }, 4.0);
    try testing.expectEqual(@as(f64, 1.0), t.at(&.{ 0, 0 }));
    try testing.expectEqual(@as(f64, 2.0), t.at(&.{ 0, 1 }));
    try testing.expectEqual(@as(f64, 3.0), t.at(&.{ 1, 0 }));
    try testing.expectEqual(@as(f64, 4.0), t.at(&.{ 1, 1 }));
}

test "Tensor initWithValue" {
    var t = try Tensor(f64).initWithValue(testing.allocator, &.{3}, 7.0);
    defer t.deinit();
    for (0..3) |i| try testing.expectEqual(@as(f64, 7.0), t.at(&.{i}));
}

test "Tensor reshape preserves data and contiguity" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 3 });
    defer t.deinit();
    var k: f64 = 0;
    for (0..2) |i| for (0..3) |j| {
        t.set(&.{ i, j }, k);
        k += 1;
    };
    var r = try t.reshape(&.{ 3, 2 });
    defer r.deinit();
    try testing.expectEqual(@as(usize, 6), r.numel());
    try testing.expect(r.isContiguous());
    // row-major flatten preserved
    var flat: usize = 0;
    for (0..3) |i| for (0..2) |j| {
        try testing.expectEqual(@as(f64, @floatFromInt(flat)), r.at(&.{ i, j }));
        flat += 1;
    };
}

test "Tensor reshape rejects mismatch and non-contiguous" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 3 });
    defer t.deinit();
    try testing.expectError(error.ShapeMismatch, t.reshape(&.{ 2, 2 }));
    // make non-contiguous via transpose
    var tr = try t.transpose(&.{ 1, 0 });
    defer tr.deinit();
    try testing.expect(!tr.isContiguous());
    try testing.expectError(error.NotContiguous, tr.reshape(&.{ 3, 2 }));
}

test "Tensor transpose swaps axes values" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 3 });
    defer t.deinit();
    var k: f64 = 0;
    for (0..2) |i| for (0..3) |j| {
        t.set(&.{ i, j }, k);
        k += 1;
    };
    var tr = try t.transpose(&.{ 1, 0 });
    defer tr.deinit();
    try testing.expectEqual(@as(usize, 3), tr.shape[0]);
    try testing.expectEqual(@as(usize, 2), tr.shape[1]);
    // tr[a,b] == t[b,a]
    for (0..3) |a| for (0..2) |b| {
        try testing.expectEqual(t.at(&.{ b, a }), tr.at(&.{ a, b }));
    };
}

test "Tensor transpose invalid permutation" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 3 });
    defer t.deinit();
    try testing.expectError(error.InvalidPermutation, t.transpose(&.{ 0, 0 }));
    try testing.expectError(error.InvalidPermutation, t.transpose(&.{0}));
    try testing.expectError(error.InvalidPermutation, t.transpose(&.{ 2, 0 }));
}

test "Tensor slice basic" {
    var t = try Tensor(f64).init(testing.allocator, &.{4});
    defer t.deinit();
    for (0..4) |i| t.set(&.{i}, @floatFromInt(i + 10));
    var s = try t.slice(&.{Tensor(f64).Range{ .start = 1, .end = 3 }});
    defer s.deinit();
    try testing.expectEqual(@as(usize, 2), s.numel());
    try testing.expectEqual(@as(f64, 11.0), s.at(&.{0}));
    try testing.expectEqual(@as(f64, 12.0), s.at(&.{1}));
}

test "Tensor slice 2D rows" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 3, 4 });
    defer t.deinit();
    var k: f64 = 0;
    for (0..3) |i| for (0..4) |j| {
        t.set(&.{ i, j }, k);
        k += 1;
    };
    var s = try t.slice(&.{
        Tensor(f64).Range{ .start = 1, .end = 3 },
        Tensor(f64).Range{ .start = 2, .end = 4 },
    });
    defer s.deinit();
    try testing.expectEqual(@as(usize, 2), s.shape[0]);
    try testing.expectEqual(@as(usize, 2), s.shape[1]);
    try testing.expectEqual(t.at(&.{ 1, 2 }), s.at(&.{ 0, 0 }));
    try testing.expectEqual(t.at(&.{ 2, 3 }), s.at(&.{ 1, 1 }));
}

test "Tensor slice out of bounds" {
    var t = try Tensor(f64).init(testing.allocator, &.{4});
    defer t.deinit();
    try testing.expectError(error.OutOfBounds, t.slice(&.{Tensor(f64).Range{ .start = 2, .end = 5 }}));
    try testing.expectError(error.OutOfBounds, t.slice(&.{Tensor(f64).Range{ .start = 3, .end = 2 }}));
}

test "Tensor fill" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 2 });
    defer t.deinit();
    t.fill(9.0);
    for (0..2) |i| for (0..2) |j| try testing.expectEqual(@as(f64, 9.0), t.at(&.{ i, j }));
}

test "Tensor scalar shape" {
    var t = try Tensor(f64).init(testing.allocator, &.{});
    defer t.deinit();
    try testing.expectEqual(@as(usize, 1), t.numel());
    t.set(&.{}, 5.0);
    try testing.expectEqual(@as(f64, 5.0), t.at(&.{}));
}

test "Tensor fromSlice borrows data" {
    var buf = [_]f64{ 1, 2, 3, 4 };
    var t = try Tensor(f64).fromSlice(testing.allocator, &.{ 2, 2 }, &buf);
    defer t.deinit();
    try testing.expectEqual(@as(f64, 3.0), t.at(&.{ 1, 0 }));
    try testing.expect(!t.owns_data);
}

test "Tensor OOM handling init" {
    const run = struct {
        fn f(gpa: std.mem.Allocator) !void {
            var t = try Tensor(f64).init(gpa, &.{ 4, 4 });
            defer t.deinit();
            try testing.expectEqual(@as(usize, 16), t.numel());
        }
    }.f;
    try testing.checkAllAllocationFailures(testing.allocator, run, .{});
}

test "Tensor reshape mapping preserves values" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 3 });
    defer t.deinit();
    var k: f64 = 0;
    for (0..2) |i| for (0..3) |j| {
        t.set(&.{ i, j }, k);
        k += 1;
    };
    var r = try t.reshape(&.{6});
    defer r.deinit();
    for (0..6) |i| try testing.expectEqual(@as(f64, @floatFromInt(i)), r.at(&.{i}));
}

test "Tensor transpose 3D axes" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 2, 2 });
    defer t.deinit();
    var k: f64 = 0;
    for (0..2) |i| for (0..2) |j| for (0..2) |l| {
        t.set(&.{ i, j, l }, k);
        k += 1;
    };
    var tr = try t.transpose(&.{ 2, 0, 1 });
    defer tr.deinit();
    for (0..2) |a| for (0..2) |b| for (0..2) |c| {
        try testing.expectEqual(t.at(&.{ b, c, a }), tr.at(&.{ a, b, c }));
    };
}

test "Tensor slice reflects underlying mutation" {
    var t = try Tensor(f64).init(testing.allocator, &.{4});
    defer t.deinit();
    for (0..4) |i| t.set(&.{i}, @floatFromInt(i));
    var s = try t.slice(&.{Tensor(f64).Range{ .start = 1, .end = 3 }});
    defer s.deinit();
    s.set(&.{0}, 99.0);
    try testing.expectEqual(@as(f64, 99.0), t.at(&.{1}));
}

test "Tensor slice rank mismatch" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 2 });
    defer t.deinit();
    try testing.expectError(error.ShapeMismatch, t.slice(&.{Tensor(f64).Range{ .start = 0, .end = 1 }}));
}

test "Tensor OOM reshape" {
    var t = try Tensor(f64).init(testing.allocator, &.{4});
    defer t.deinit();
    const run = struct {
        fn f(gpa: std.mem.Allocator) !void {
            var base = try Tensor(f64).init(gpa, &.{4});
            defer base.deinit();
            var r = try base.reshape(&.{ 2, 2 });
            defer r.deinit();
            try testing.expectEqual(@as(usize, 4), r.numel());
        }
    }.f;
    try testing.checkAllAllocationFailures(testing.allocator, run, .{});
}

test "Tensor OOM transpose" {
    const run = struct {
        fn f(gpa: std.mem.Allocator) !void {
            var base = try Tensor(f64).init(gpa, &.{ 2, 2 });
            defer base.deinit();
            var tr = try base.transpose(&.{ 1, 0 });
            defer tr.deinit();
            try testing.expectEqual(@as(usize, 2), tr.shape[0]);
        }
    }.f;
    try testing.checkAllAllocationFailures(testing.allocator, run, .{});
}

test "Tensor OOM slice" {
    const run = struct {
        fn f(gpa: std.mem.Allocator) !void {
            var base = try Tensor(f64).init(gpa, &.{4});
            defer base.deinit();
            var s = try base.slice(&.{Tensor(f64).Range{ .start = 0, .end = 2 }});
            defer s.deinit();
            try testing.expectEqual(@as(usize, 2), s.numel());
        }
    }.f;
    try testing.checkAllAllocationFailures(testing.allocator, run, .{});
}

test "Tensor isContiguous false after transpose" {
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 3 });
    defer t.deinit();
    var tr = try t.transpose(&.{ 1, 0 });
    defer tr.deinit();
    try testing.expect(!tr.isContiguous());
    try testing.expect(t.isContiguous());
}
test "Tensor mutation invariants transpose then reshape contiguous after transpose? no" {
    // algebraic: numel invariant under reshape/transpose/slice
    var t = try Tensor(f64).init(testing.allocator, &.{ 2, 3, 4 });
    defer t.deinit();
    try testing.expectEqual(@as(usize, 24), t.numel());
    var tr = try t.transpose(&.{ 2, 0, 1 });
    defer tr.deinit();
    try testing.expectEqual(@as(usize, 24), tr.numel());
    // slice reduces
    var s = try tr.slice(&.{
        Tensor(f64).Range{ .start = 0, .end = 2 },
        Tensor(f64).Range{ .start = 0, .end = 2 },
        Tensor(f64).Range{ .start = 0, .end = 2 },
    });
    defer s.deinit();
    try testing.expectEqual(@as(usize, 8), s.numel());
}
