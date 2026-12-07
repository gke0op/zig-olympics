//! TOPIC: systems and comptime Disjoint Sparse Table plus affine and beats segment trees

const std = @import("std");

/// Disjoint sparse table: answers idempotent, commutative range queries in O(1)
/// after O(n log n) preprocessing. `op` must be associative, commutative and
/// idempotent (for example `@min`, `@max` or `gcd`).
pub fn DisjointSparseTable(comptime T: type) type {
    return struct {
        const Self = @This();

        values: []T,
        table: []T,
        n: usize,
        levels: usize,
        op: *const fn (T, T) T,
        allocator: std.mem.Allocator,

        /// Builds the table from `input`, copying it. `levels` is the number of
        /// disjoint layers, each holding `n` aggregates.
        pub fn init(
            allocator: std.mem.Allocator,
            input: []const T,
            op: *const fn (T, T) T,
        ) !Self {
            const n = input.len;
            var levels: usize = 0;
            while ((@as(usize, 1) << @intCast(levels)) < n) : (levels += 1) {}

            const values = try allocator.dupe(T, input);
            errdefer allocator.free(values);
            const table = try allocator.alloc(T, levels * n);
            errdefer allocator.free(table);

            var self = Self{
                .values = values,
                .table = table,
                .n = n,
                .levels = levels,
                .op = op,
                .allocator = allocator,
            };
            self.build();
            return self;
        }

        /// Releases every allocation owned by the table.
        pub fn deinit(self: *Self) void {
            self.allocator.free(self.values);
            self.allocator.free(self.table);
            self.* = undefined;
        }

        fn build(self: *Self) void {
            const n = self.n;
            const op = self.op;
            const input = self.values;
            const table = self.table;
            for (0..self.levels) |k| {
                const half = @as(usize, 1) << @intCast(k);
                const block = half << 1;
                var start: usize = 0;
                while (start < n) : (start += block) {
                    const mid = @min(start + half, n);
                    const end = @min(start + block, n);
                    if (mid > start) {
                        table[k * n + mid - 1] = input[mid - 1];
                        var i = mid - 1;
                        while (i > start) {
                            i -= 1;
                            table[k * n + i] = op(input[i], table[k * n + i + 1]);
                        }
                    }
                    if (mid < end) {
                        table[k * n + mid] = input[mid];
                        var i = mid + 1;
                        while (i < end) : (i += 1) {
                            table[k * n + i] = op(table[k * n + i - 1], input[i]);
                        }
                    }
                }
            }
        }

        /// Returns the aggregate over the inclusive range `[l, r]`.
        pub fn query(self: *const Self, l: usize, r: usize) T {
            std.debug.assert(l <= r);
            std.debug.assert(r < self.n);
            if (l == r) return self.values[l];
            const x = l ^ r;
            const leading: usize = @intCast(@clz(x));
            const k: usize = @as(usize, @bitSizeOf(usize) - 1) - leading;
            return self.op(self.table[k * self.n + l], self.table[k * self.n + r]);
        }
    };
}

fn minI64(a: i64, b: i64) i64 {
    return @min(a, b);
}

fn maxI64(a: i64, b: i64) i64 {
    return @max(a, b);
}

fn gcdI64(a: i64, b: i64) i64 {
    var x = @abs(a);
    var y = @abs(b);
    while (y != 0) {
        const t = @mod(x, y);
        x = y;
        y = t;
    }
    return @intCast(x);
}

/// Lazy segment tree over `i64` supporting range affine updates `x -> a*x + b`
/// and range sum queries. Composition is `(a, b) after (c, d) = (a*c, a*d + b)`.
pub const AffineSegTree = struct {
    const Self = @This();

    n: usize,
    sum: []i64,
    lazy_a: []i64,
    lazy_b: []i64,
    allocator: std.mem.Allocator,

    /// Builds the tree over `values`, which is copied into the leaves.
    pub fn init(allocator: std.mem.Allocator, values: []const i64) !Self {
        const n = values.len;
        const cap = if (n == 0) 1 else 4 * n;
        const sum = try allocator.alloc(i64, cap);
        errdefer allocator.free(sum);
        const lazy_a = try allocator.alloc(i64, cap);
        errdefer allocator.free(lazy_a);
        const lazy_b = try allocator.alloc(i64, cap);

        var self = Self{
            .n = n,
            .sum = sum,
            .lazy_a = lazy_a,
            .lazy_b = lazy_b,
            .allocator = allocator,
        };
        for (0..cap) |i| {
            self.sum[i] = 0;
            self.lazy_a[i] = 1;
            self.lazy_b[i] = 0;
        }
        if (n > 0) self.build(1, 0, n - 1, values);
        return self;
    }

    /// Releases the backing storage.
    pub fn deinit(self: *Self) void {
        self.allocator.free(self.sum);
        self.allocator.free(self.lazy_a);
        self.allocator.free(self.lazy_b);
        self.* = undefined;
    }

    fn build(self: *Self, k: usize, l: usize, r: usize, values: []const i64) void {
        if (l == r) {
            self.sum[k] = values[l];
            return;
        }
        const m = l + (r - l) / 2;
        self.build(2 * k, l, m, values);
        self.build(2 * k + 1, m + 1, r, values);
        self.sum[k] = self.sum[2 * k] + self.sum[2 * k + 1];
    }

    fn apply(self: *Self, k: usize, l: usize, r: usize, a: i64, b: i64) void {
        const len: i64 = @intCast(r - l + 1);
        self.sum[k] = a * self.sum[k] + b * len;
        self.lazy_a[k] = a * self.lazy_a[k];
        self.lazy_b[k] = a * self.lazy_b[k] + b;
    }

    fn push(self: *Self, k: usize, l: usize, r: usize) void {
        const a = self.lazy_a[k];
        const b = self.lazy_b[k];
        if (a == 1 and b == 0) return;
        const m = l + (r - l) / 2;
        self.apply(2 * k, l, m, a, b);
        self.apply(2 * k + 1, m + 1, r, a, b);
        self.lazy_a[k] = 1;
        self.lazy_b[k] = 0;
    }

    /// Applies `x -> a*x + b` to every element in the inclusive range `[ql, qr]`.
    pub fn update(self: *Self, ql: usize, qr: usize, a: i64, b: i64) void {
        std.debug.assert(self.n > 0);
        std.debug.assert(ql <= qr and qr < self.n);
        self.updateRange(1, 0, self.n - 1, ql, qr, a, b);
    }

    fn updateRange(
        self: *Self,
        k: usize,
        l: usize,
        r: usize,
        ql: usize,
        qr: usize,
        a: i64,
        b: i64,
    ) void {
        if (qr < l or r < ql) return;
        if (ql <= l and r <= qr) {
            self.apply(k, l, r, a, b);
            return;
        }
        self.push(k, l, r);
        const m = l + (r - l) / 2;
        self.updateRange(2 * k, l, m, ql, qr, a, b);
        self.updateRange(2 * k + 1, m + 1, r, ql, qr, a, b);
        self.sum[k] = self.sum[2 * k] + self.sum[2 * k + 1];
    }

    /// Returns the sum over the inclusive range `[ql, qr]`.
    pub fn query(self: *Self, ql: usize, qr: usize) i64 {
        std.debug.assert(self.n > 0);
        std.debug.assert(ql <= qr and qr < self.n);
        return self.queryRange(1, 0, self.n - 1, ql, qr);
    }

    fn queryRange(self: *Self, k: usize, l: usize, r: usize, ql: usize, qr: usize) i64 {
        if (qr < l or r < ql) return 0;
        if (ql <= l and r <= qr) return self.sum[k];
        self.push(k, l, r);
        const m = l + (r - l) / 2;
        return self.queryRange(2 * k, l, m, ql, qr) +
            self.queryRange(2 * k + 1, m + 1, r, ql, qr);
    }
};

/// Segment tree beats for range `chmin`, range add and range sum. Each node
/// tracks the largest value, the strictly second largest value and how many
/// entries equal the largest, which lets `chmin` stop as soon as it cannot
/// disturb the second-largest group.
pub const ChminTree = struct {
    const Self = @This();

    const Node = struct {
        sum: i64 = 0,
        max1: i64 = std.math.minInt(i64),
        max2: i64 = std.math.minInt(i64),
        maxc: usize = 0,
        add: i64 = 0,
    };

    nodes: []Node,
    n: usize,
    allocator: std.mem.Allocator,

    /// Builds the beats tree over `values`.
    pub fn init(allocator: std.mem.Allocator, values: []const i64) !Self {
        const n = values.len;
        const cap = if (n == 0) 1 else 4 * n;
        const nodes = try allocator.alloc(Node, cap);
        var self = Self{ .nodes = nodes, .n = n, .allocator = allocator };
        if (n > 0) self.build(1, 0, n - 1, values);
        return self;
    }

    /// Releases the backing storage.
    pub fn deinit(self: *Self) void {
        self.allocator.free(self.nodes);
        self.* = undefined;
    }

    fn build(self: *Self, k: usize, l: usize, r: usize, values: []const i64) void {
        if (l == r) {
            self.nodes[k] = .{
                .sum = values[l],
                .max1 = values[l],
                .max2 = std.math.minInt(i64),
                .maxc = 1,
            };
            return;
        }
        const m = l + (r - l) / 2;
        self.build(2 * k, l, m, values);
        self.build(2 * k + 1, m + 1, r, values);
        self.pull(k);
    }

    fn pull(self: *Self, k: usize) void {
        const left = self.nodes[2 * k];
        const right = self.nodes[2 * k + 1];
        const node = &self.nodes[k];
        node.sum = left.sum + right.sum;
        node.add = 0;
        if (left.max1 > right.max1) {
            node.max1 = left.max1;
            node.maxc = left.maxc;
            node.max2 = @max(left.max2, right.max1);
        } else if (left.max1 < right.max1) {
            node.max1 = right.max1;
            node.maxc = right.maxc;
            node.max2 = @max(right.max2, left.max1);
        } else {
            node.max1 = left.max1;
            node.maxc = left.maxc + right.maxc;
            node.max2 = @max(left.max2, right.max2);
        }
    }

    fn applyAdd(self: *Self, k: usize, len: usize, x: i64) void {
        const node = &self.nodes[k];
        node.sum += x * @as(i64, @intCast(len));
        if (node.max1 != std.math.minInt(i64)) node.max1 += x;
        if (node.max2 != std.math.minInt(i64)) node.max2 += x;
        node.add += x;
    }

    fn applyChmin(self: *Self, k: usize, x: i64) void {
        const node = &self.nodes[k];
        if (node.max1 <= x) return;
        node.sum -= (node.max1 - x) * @as(i64, @intCast(node.maxc));
        node.max1 = x;
    }

    fn push(self: *Self, k: usize, l: usize, r: usize) void {
        if (l == r) return;
        const add = self.nodes[k].add;
        const cap = self.nodes[k].max1;
        const m = l + (r - l) / 2;
        if (add != 0) {
            self.applyAdd(2 * k, m - l + 1, add);
            self.applyAdd(2 * k + 1, r - m, add);
            self.nodes[k].add = 0;
        }
        if (cap < self.nodes[2 * k].max1) self.applyChmin(2 * k, cap);
        if (cap < self.nodes[2 * k + 1].max1) self.applyChmin(2 * k + 1, cap);
    }

    /// Adds `x` to every element in the inclusive range `[ql, qr]`.
    pub fn rangeAdd(self: *Self, ql: usize, qr: usize, x: i64) void {
        std.debug.assert(self.n > 0);
        std.debug.assert(ql <= qr and qr < self.n);
        self.addRange(1, 0, self.n - 1, ql, qr, x);
    }

    fn addRange(self: *Self, k: usize, l: usize, r: usize, ql: usize, qr: usize, x: i64) void {
        if (qr < l or r < ql) return;
        if (ql <= l and r <= qr) {
            self.applyAdd(k, r - l + 1, x);
            return;
        }
        self.push(k, l, r);
        const m = l + (r - l) / 2;
        self.addRange(2 * k, l, m, ql, qr, x);
        self.addRange(2 * k + 1, m + 1, r, ql, qr, x);
        self.pull(k);
    }

    /// Replaces every element greater than `x` in `[ql, qr]` by `x`.
    pub fn rangeChmin(self: *Self, ql: usize, qr: usize, x: i64) void {
        std.debug.assert(self.n > 0);
        std.debug.assert(ql <= qr and qr < self.n);
        self.chminRange(1, 0, self.n - 1, ql, qr, x);
    }

    fn chminRange(self: *Self, k: usize, l: usize, r: usize, ql: usize, qr: usize, x: i64) void {
        if (qr < l or r < ql or self.nodes[k].max1 <= x) return;
        if (ql <= l and r <= qr and self.nodes[k].max2 < x) {
            self.applyChmin(k, x);
            return;
        }
        self.push(k, l, r);
        const m = l + (r - l) / 2;
        self.chminRange(2 * k, l, m, ql, qr, x);
        self.chminRange(2 * k + 1, m + 1, r, ql, qr, x);
        self.pull(k);
    }

    /// Returns the sum over the inclusive range `[ql, qr]`.
    pub fn query(self: *Self, ql: usize, qr: usize) i64 {
        std.debug.assert(self.n > 0);
        std.debug.assert(ql <= qr and qr < self.n);
        return self.queryRange(1, 0, self.n - 1, ql, qr);
    }

    fn queryRange(self: *Self, k: usize, l: usize, r: usize, ql: usize, qr: usize) i64 {
        if (qr < l or r < ql) return 0;
        if (ql <= l and r <= qr) return self.nodes[k].sum;
        self.push(k, l, r);
        const m = l + (r - l) / 2;
        return self.queryRange(2 * k, l, m, ql, qr) +
            self.queryRange(2 * k + 1, m + 1, r, ql, qr);
    }
};

test "disjoint sparse table matches brute force for min, max and gcd" {
    const values = [_]i64{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5 };
    var min_table = try DisjointSparseTable(i64).init(std.testing.allocator, &values, minI64);
    defer min_table.deinit();
    var max_table = try DisjointSparseTable(i64).init(std.testing.allocator, &values, maxI64);
    defer max_table.deinit();
    var gcd_table = try DisjointSparseTable(i64).init(std.testing.allocator, &values, gcdI64);
    defer gcd_table.deinit();

    for (0..values.len) |l| {
        for (l..values.len) |r| {
            var expect_min = values[l];
            var expect_max = values[l];
            var expect_gcd = values[l];
            for (values[l .. r + 1]) |v| {
                expect_min = @min(expect_min, v);
                expect_max = @max(expect_max, v);
                expect_gcd = gcdI64(expect_gcd, v);
            }
            try std.testing.expectEqual(expect_min, min_table.query(l, r));
            try std.testing.expectEqual(expect_max, max_table.query(l, r));
            try std.testing.expectEqual(expect_gcd, gcd_table.query(l, r));
        }
    }
}

test "disjoint sparse table handles single element and empty input" {
    const one = [_]i64{42};
    var table = try DisjointSparseTable(i64).init(std.testing.allocator, &one, minI64);
    defer table.deinit();
    try std.testing.expectEqual(@as(i64, 42), table.query(0, 0));

    const empty = [_]i64{};
    var empty_table = try DisjointSparseTable(i64).init(std.testing.allocator, &empty, minI64);
    defer empty_table.deinit();
    try std.testing.expectEqual(@as(usize, 0), empty_table.n);
    try std.testing.expectEqual(@as(usize, 0), empty_table.levels);
}

test "affine segment tree applies affine maps and reports sums" {
    const values = [_]i64{ 1, 2, 3, 4, 5 };
    var tree = try AffineSegTree.init(std.testing.allocator, &values);
    defer tree.deinit();

    try std.testing.expectEqual(@as(i64, 15), tree.query(0, 4));
    tree.update(1, 3, 2, 1);
    try std.testing.expectEqual(@as(i64, 1), tree.query(0, 0));
    try std.testing.expectEqual(@as(i64, 5), tree.query(1, 1));
    try std.testing.expectEqual(@as(i64, 7), tree.query(2, 2));
    try std.testing.expectEqual(@as(i64, 9), tree.query(3, 3));
    try std.testing.expectEqual(@as(i64, 27), tree.query(0, 4));

    tree.update(0, 4, 0, 3);
    try std.testing.expectEqual(@as(i64, 15), tree.query(0, 4));
    try std.testing.expectEqual(@as(i64, 6), tree.query(2, 3));
}

test "affine segment tree matches brute force under random operations" {
    const n = 12;
    var brute: [n]i64 = undefined;
    for (0..n) |i| brute[i] = @as(i64, @intCast(i)) - 5;

    var tree = try AffineSegTree.init(std.testing.allocator, &brute);
    defer tree.deinit();

    var state: u64 = 0x9e3779b97f4a7c15;
    for (0..300) |_| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const r = @as(u32, @truncate(state >> 33));
        const l = r % n;
        const span = (r >> 8) % (n - l);
        const ql = l;
        const qr = l + span;
        if ((r >> 16) & 1 == 0) {
            const a: i64 = @as(i64, @intCast((r >> 20) % 5)) - 2;
            const b: i64 = @as(i64, @intCast((r >> 24) % 11)) - 5;
            tree.update(ql, qr, a, b);
            for (ql..qr + 1) |i| brute[i] = a * brute[i] + b;
        } else {
            var expected: i64 = 0;
            for (ql..qr + 1) |i| expected += brute[i];
            try std.testing.expectEqual(expected, tree.query(ql, qr));
        }
    }
}

test "affine segment tree single element and identity update" {
    const values = [_]i64{-7};
    var tree = try AffineSegTree.init(std.testing.allocator, &values);
    defer tree.deinit();
    tree.update(0, 0, 1, 0);
    try std.testing.expectEqual(@as(i64, -7), tree.query(0, 0));
    tree.update(0, 0, 3, 2);
    try std.testing.expectEqual(@as(i64, -19), tree.query(0, 0));
}

test "chmin beats tree handles add, chmin and sum" {
    const values = [_]i64{ 5, 1, 5, 5, 2, 5 };
    var tree = try ChminTree.init(std.testing.allocator, &values);
    defer tree.deinit();

    try std.testing.expectEqual(@as(i64, 23), tree.query(0, 5));
    tree.rangeChmin(0, 5, 4);
    try std.testing.expectEqual(@as(i64, 19), tree.query(0, 5));
    tree.rangeAdd(0, 5, 2);
    try std.testing.expectEqual(@as(i64, 31), tree.query(0, 5));
    tree.rangeChmin(1, 3, 3);
    try std.testing.expectEqual(@as(i64, 25), tree.query(0, 5));
    try std.testing.expectEqual(@as(i64, 3), tree.query(1, 1));
    try std.testing.expectEqual(@as(i64, 13), tree.query(3, 5));
}

test "chmin beats tree matches brute force under random operations" {
    const n = 16;
    var brute: [n]i64 = undefined;
    for (0..n) |i| brute[i] = @as(i64, @intCast((i * 7) % 11)) - 3;

    var tree = try ChminTree.init(std.testing.allocator, &brute);
    defer tree.deinit();

    var state: u64 = 0xdeadbeefcafef00d;
    for (0..400) |_| {
        state = state *% 2862933555777941757 +% 3037000493;
        const r = @as(u32, @truncate(state >> 33));
        const ql = r % n;
        const qr = ql + (r >> 8) % (n - ql);
        switch ((r >> 16) % 3) {
            0 => {
                const x: i64 = @as(i64, @intCast((r >> 20) % 9)) - 4;
                tree.rangeAdd(ql, qr, x);
                for (ql..qr + 1) |i| brute[i] += x;
            },
            1 => {
                const x: i64 = @as(i64, @intCast((r >> 20) % 13)) - 6;
                tree.rangeChmin(ql, qr, x);
                for (ql..qr + 1) |i| brute[i] = @min(brute[i], x);
            },
            else => {
                var expected: i64 = 0;
                for (ql..qr + 1) |i| expected += brute[i];
                try std.testing.expectEqual(expected, tree.query(ql, qr));
            },
        }
        var total: i64 = 0;
        for (brute) |v| total += v;
        try std.testing.expectEqual(total, tree.query(0, n - 1));
    }
}

test "chmin beats tree with all equal values collapses to one group" {
    const values = [_]i64{ 7, 7, 7, 7, 7, 7, 7 };
    var tree = try ChminTree.init(std.testing.allocator, &values);
    defer tree.deinit();
    tree.rangeChmin(0, 6, 3);
    try std.testing.expectEqual(@as(i64, 21), tree.query(0, 6));
    try std.testing.expectEqual(@as(usize, 7), tree.nodes[1].maxc);
    try std.testing.expectEqual(@as(i64, 3), tree.nodes[1].max1);
    tree.rangeChmin(2, 4, 10);
    try std.testing.expectEqual(@as(i64, 21), tree.query(0, 6));
}

test "disjoint sparse table query agrees with a second copy on shared ranges" {
    var values: [37]i64 = undefined;
    for (0..values.len) |i| values[i] = @intCast((i * i * 5 + 3) % 29);
    var table = try DisjointSparseTable(i64).init(std.testing.allocator, &values, maxI64);
    defer table.deinit();
    for (0..values.len) |l| {
        for (l..values.len) |r| {
            var best = values[l];
            for (values[l .. r + 1]) |v| best = @max(best, v);
            try std.testing.expectEqual(best, table.query(l, r));
            if (r > l) {
                try std.testing.expect(table.query(l, r) >= table.query(l, r - 1));
            }
        }
    }
}

test "chmin beats tree single element follows add and chmin" {
    const values = [_]i64{5};
    var tree = try ChminTree.init(std.testing.allocator, &values);
    defer tree.deinit();
    tree.rangeAdd(0, 0, -7);
    try std.testing.expectEqual(@as(i64, -2), tree.query(0, 0));
    tree.rangeChmin(0, 0, -10);
    try std.testing.expectEqual(@as(i64, -10), tree.query(0, 0));
    tree.rangeChmin(0, 0, 100);
    try std.testing.expectEqual(@as(i64, -10), tree.query(0, 0));
}
