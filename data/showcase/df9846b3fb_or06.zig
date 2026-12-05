//! TOPIC: [systems and comptime] Vector Clock Causal Matrix & Dotted Version Sibling Conflict Resolver
const std = @import("std");
pub const MAX_NODES: usize = 8;
pub const MAX_SIBLINGS: usize = 32;
pub const Relation = enum { equal, before, after, concurrent };
pub const VectorClock = struct {
    n: usize,
    v: [MAX_NODES]u64,
    pub fn init(n: usize) VectorClock {
        var c: VectorClock = undefined;
        c.n = if (n > MAX_NODES) MAX_NODES else n;
        c.v = @splat(@as(u64, 0));
        return c;
    }
    pub fn fromSlice(n: usize, entries: []const u64) VectorClock {
        var c: VectorClock = VectorClock.init(n);
        for (entries, 0..) |val, i| {
            if (i < MAX_NODES and i < n) c.v[i] = val;
        }
        return c;
    }
    pub fn tick(self: *VectorClock, node: usize) void {
        if (node < MAX_NODES) self.v[node] += 1;
    }
    pub fn merge(self: *VectorClock, other: VectorClock) void {
        for (0..MAX_NODES) |i| {
            if (other.v[i] > self.v[i]) self.v[i] = other.v[i];
        }
        if (other.n > self.n) self.n = other.n;
    }
    pub fn eql(self: VectorClock, other: VectorClock) bool {
        for (0..MAX_NODES) |i| {
            if (self.v[i] != other.v[i]) return false;
        }
        return true;
    }
    pub fn le(self: VectorClock, other: VectorClock) bool {
        for (0..MAX_NODES) |i| {
            if (self.v[i] > other.v[i]) return false;
        }
        return true;
    }
    pub fn compare(self: VectorClock, other: VectorClock) Relation {
        if (self.eql(other)) return .equal;
        if (self.le(other)) return .before;
        if (other.le(self)) return .after;
        return .concurrent;
    }
    pub fn sum(self: VectorClock) u64 {
        var s: u64 = 0;
        for (0..MAX_NODES) |i| s += self.v[i];
        return s;
    }
    pub fn commonPast(self: VectorClock, other: VectorClock) u64 {
        var s: u64 = 0;
        for (0..MAX_NODES) |i| s += @min(self.v[i], other.v[i]);
        return s;
    }
    pub fn divergence(self: VectorClock, other: VectorClock) u64 {
        var s: u64 = 0;
        for (0..MAX_NODES) |i| {
            if (self.v[i] > other.v[i]) s += self.v[i] - other.v[i];
        }
        return s;
    }
    pub fn activeCount(self: VectorClock) u64 {
        var s: u64 = 0;
        for (0..MAX_NODES) |i| {
            if (self.v[i] > 0) s += 1;
        }
        return s;
    }
};
pub const DottedClock = struct {
    node: usize,
    counter: u64,
    vc: VectorClock,
    pub fn init(n: usize, node: usize, counter: u64, ctx: VectorClock) DottedClock {
        var d: DottedClock = undefined;
        d.node = node;
        d.counter = counter;
        d.vc = ctx;
        d.vc.n = n;
        if (node < MAX_NODES) {
            if (counter == 0) {
                d.vc.v[node] = 0;
            } else if (d.vc.v[node] >= counter) {
                d.vc.v[node] = counter - 1;
            }
        }
        return d;
    }
    pub fn tickFrom(ctx: VectorClock, node: usize) DottedClock {
        var d: DottedClock = undefined;
        d.node = node;
        d.vc = ctx;
        d.counter = if (node < MAX_NODES) ctx.v[node] + 1 else 1;
        return d;
    }
    pub fn toVector(self: DottedClock) VectorClock {
        var c: VectorClock = self.vc;
        if (self.node < MAX_NODES) c.v[self.node] = self.counter;
        return c;
    }
    pub fn fullSum(self: DottedClock) u64 {
        return self.toVector().sum();
    }
    pub fn eql(self: DottedClock, other: DottedClock) bool {
        return self.node == other.node and self.counter == other.counter and self.vc.eql(other.vc);
    }
    pub fn happensBefore(self: DottedClock, other: DottedClock) bool {
        if (self.eql(other)) return false;
        const f: VectorClock = self.toVector();
        for (0..MAX_NODES) |i| {
            if (f.v[i] > other.vc.v[i]) return false;
        }
        return true;
    }
    pub fn dominates(self: DottedClock, other: DottedClock) bool {
        return other.happensBefore(self);
    }
    pub fn concurrent(self: DottedClock, other: DottedClock) bool {
        if (self.eql(other)) return false;
        return !self.happensBefore(other) and !other.happensBefore(self);
    }
    pub fn relation(self: DottedClock, other: DottedClock) Relation {
        if (self.eql(other)) return .equal;
        if (self.happensBefore(other)) return .before;
        if (other.happensBefore(self)) return .after;
        return .concurrent;
    }
};
pub const CausalMatrix = struct {
    n: usize,
    m: [MAX_NODES][MAX_NODES]u64,
    pub fn init(n: usize) CausalMatrix {
        var c: CausalMatrix = undefined;
        c.n = if (n > MAX_NODES) MAX_NODES else n;
        c.m = @splat(@splat(@as(u64, 0)));
        return c;
    }
    pub fn row(self: CausalMatrix, idx: usize) VectorClock {
        var c: VectorClock = VectorClock.init(self.n);
        if (idx < MAX_NODES) {
            for (0..MAX_NODES) |j| c.v[j] = self.m[idx][j];
        }
        return c;
    }
    pub fn tick(self: *CausalMatrix, node: usize) VectorClock {
        if (node < MAX_NODES) self.m[node][node] += 1;
        return self.row(node);
    }
    pub fn receive(self: *CausalMatrix, dst: usize, msg: VectorClock) void {
        if (dst >= MAX_NODES) return;
        for (0..MAX_NODES) |j| {
            if (msg.v[j] > self.m[dst][j]) self.m[dst][j] = msg.v[j];
        }
    }
    pub fn receiveAndTick(self: *CausalMatrix, dst: usize, msg: VectorClock) VectorClock {
        self.receive(dst, msg);
        return self.tick(dst);
    }
    pub fn gossip(self: *CausalMatrix, a: usize, b: usize) void {
        if (a >= MAX_NODES or b >= MAX_NODES or a == b) return;
        var tmp: [MAX_NODES]u64 = @splat(@as(u64, 0));
        for (0..MAX_NODES) |j| tmp[j] = @max(self.m[a][j], self.m[b][j]);
        for (0..MAX_NODES) |j| {
            self.m[a][j] = tmp[j];
            self.m[b][j] = tmp[j];
        }
    }
    pub fn syncAll(self: *CausalMatrix) void {
        var col: [MAX_NODES]u64 = @splat(@as(u64, 0));
        for (0..MAX_NODES) |j| {
            var mx: u64 = 0;
            for (0..MAX_NODES) |i| mx = @max(mx, self.m[i][j]);
            col[j] = mx;
        }
        for (0..MAX_NODES) |i| {
            for (0..MAX_NODES) |j| self.m[i][j] = col[j];
        }
    }
    pub fn isConsistent(self: CausalMatrix) bool {
        for (0..self.n) |i| {
            for (0..self.n) |j| {
                if (self.m[j][i] > self.m[i][i]) return false;
            }
        }
        return true;
    }
    pub fn totalKnowledge(self: CausalMatrix) u64 {
        var s: u64 = 0;
        for (0..self.n) |i| {
            for (0..self.n) |j| s += self.m[i][j];
        }
        return s;
    }
    pub fn missingCount(self: CausalMatrix, dst: usize, src: usize) u64 {
        var s: u64 = 0;
        if (dst >= MAX_NODES or src >= MAX_NODES) return 0;
        for (0..MAX_NODES) |j| {
            if (self.m[src][j] > self.m[dst][j]) s += 1;
        }
        return s;
    }
};
pub fn pruneSiblings(input: []const DottedClock, out: []DottedClock) usize {
    var cnt: usize = 0;
    for (input, 0..) |item, i| {
        var dominated: bool = false;
        for (input, 0..) |other, j| {
            if (i == j) continue;
            if (other.dominates(item)) {
                dominated = true;
                break;
            }
            if (other.eql(item) and j < i) {
                dominated = true;
                break;
            }
        }
        if (!dominated and cnt < out.len) {
            out[cnt] = item;
            cnt += 1;
        }
    }
    return cnt;
}
pub fn pruneSiblingsAlloc(gpa: std.mem.Allocator, input: []const DottedClock) ![]DottedClock {
    var tmp: [MAX_SIBLINGS]DottedClock = undefined;
    const cnt: usize = pruneSiblings(input, tmp[0..]);
    const out: []DottedClock = try gpa.alloc(DottedClock, cnt);
    for (tmp[0..cnt], 0..) |item, i| out[i] = item;
    return out;
}
pub fn isBetter(a: DottedClock, b: DottedClock) bool {
    const sa: u64 = a.fullSum();
    const sb: u64 = b.fullSum();
    if (sa != sb) return sa > sb;
    if (a.counter != b.counter) return a.counter > b.counter;
    if (a.node != b.node) return a.node < b.node;
    const va: u64 = a.vc.sum();
    const vb: u64 = b.vc.sum();
    if (va != vb) return va > vb;
    for (0..MAX_NODES) |i| {
        if (a.vc.v[i] != b.vc.v[i]) return a.vc.v[i] > b.vc.v[i];
    }
    return false;
}
pub fn deterministicWinner(input: []const DottedClock, out: *DottedClock) bool {
    if (input.len == 0) return false;
    var buf: [MAX_SIBLINGS]DottedClock = undefined;
    const cnt: usize = pruneSiblings(input, buf[0..]);
    if (cnt == 0) return false;
    var best: DottedClock = buf[0];
    for (buf[0..cnt]) |item| {
        if (isBetter(item, best)) best = item;
    }
    out.* = best;
    return true;
}
pub fn sortSiblings(items: []DottedClock) void {
    if (items.len < 2) return;
    for (1..items.len) |i| {
        const key: DottedClock = items[i];
        var j: usize = i;
        while (j > 0 and isBetter(key, items[j - 1])) {
            items[j] = items[j - 1];
            j -= 1;
        }
        items[j] = key;
    }
}
pub fn ComptimeClock(comptime N: usize) type {
    return struct {
        v: [N]u64,
        pub fn zero() @This() {
            var c: @This() = undefined;
            c.v = @splat(@as(u64, 0));
            return c;
        }
        pub fn tick(self: *@This(), node: usize) void {
            if (node < N) self.v[node] += 1;
        }
        pub fn le(self: @This(), other: @This()) bool {
            for (0..N) |i| {
                if (self.v[i] > other.v[i]) return false;
            }
            return true;
        }
        pub fn sum(self: @This()) u64 {
            var s: u64 = 0;
            for (0..N) |i| s += self.v[i];
            return s;
        }
        pub fn merge(self: *@This(), other: @This()) void {
            for (0..N) |i| self.v[i] = @max(self.v[i], other.v[i]);
        }
    };
}
test "vector tick merge" {
    const gpa = std.testing.allocator;
    const clocks: []VectorClock = try gpa.alloc(VectorClock, 2);
    defer gpa.free(clocks);
    clocks[0] = VectorClock.fromSlice(3, &[_]u64{ 2, 0, 1 });
    clocks[0].tick(1);
    clocks[0].tick(1);
    clocks[1] = VectorClock.fromSlice(3, &[_]u64{ 1, 5, 1 });
    clocks[0].merge(clocks[1]);
    try std.testing.expectEqual(@as(u64, 2), clocks[0].v[0]);
    try std.testing.expectEqual(@as(u64, 5), clocks[0].v[1]);
    try std.testing.expectEqual(@as(u64, 8), clocks[0].sum());
    try std.testing.expectEqual(@as(u64, 3), clocks[0].activeCount());
    try std.testing.expectEqual(@as(u64, 7), clocks[0].commonPast(clocks[1]));
}
test "relations" {
    const gpa = std.testing.allocator;
    const rels: []Relation = try gpa.alloc(Relation, 4);
    defer gpa.free(rels);
    const a: VectorClock = VectorClock.fromSlice(3, &[_]u64{ 1, 0, 0 });
    const b: VectorClock = VectorClock.fromSlice(3, &[_]u64{ 2, 1, 0 });
    const c: VectorClock = VectorClock.fromSlice(3, &[_]u64{ 0, 1, 0 });
    rels[0] = a.compare(b);
    rels[1] = b.compare(a);
    rels[2] = a.compare(c);
    rels[3] = a.compare(a);
    try std.testing.expectEqual(Relation.before, rels[0]);
    try std.testing.expectEqual(Relation.after, rels[1]);
    try std.testing.expectEqual(Relation.concurrent, rels[2]);
    try std.testing.expectEqual(Relation.equal, rels[3]);
    try std.testing.expectEqual(@as(u64, 2), b.divergence(a));
    try std.testing.expect(a.le(b) and !a.le(c));
}
test "matrix gossip" {
    const gpa = std.testing.allocator;
    const rows: []VectorClock = try gpa.alloc(VectorClock, 3);
    defer gpa.free(rows);
    var mat: CausalMatrix = CausalMatrix.init(3);
    _ = mat.tick(0);
    _ = mat.tick(0);
    _ = mat.tick(1);
    try std.testing.expectEqual(@as(u64, 2), mat.m[0][0]);
    try std.testing.expectEqual(@as(u64, 1), mat.m[1][1]);
    try std.testing.expect(mat.isConsistent());
    mat.gossip(0, 1);
    rows[0] = mat.row(0);
    rows[1] = mat.row(1);
    rows[2] = mat.row(2);
    try std.testing.expectEqual(@as(u64, 2), rows[1].v[0]);
    try std.testing.expectEqual(@as(u64, 1), rows[0].v[1]);
    try std.testing.expectEqual(@as(u64, 6), mat.totalKnowledge());
}
test "matrix receive sync" {
    const gpa = std.testing.allocator;
    const snap: []u64 = try gpa.alloc(u64, 3);
    defer gpa.free(snap);
    var mat: CausalMatrix = CausalMatrix.init(3);
    _ = mat.receiveAndTick(2, VectorClock.fromSlice(3, &[_]u64{ 3, 0, 0 }));
    try std.testing.expectEqual(@as(u64, 3), mat.m[2][0]);
    try std.testing.expectEqual(@as(u64, 1), mat.m[2][2]);
    try std.testing.expect(!mat.isConsistent());
    try std.testing.expectEqual(@as(u64, 2), mat.missingCount(0, 2));
    mat.syncAll();
    snap[0] = mat.m[0][0];
    snap[1] = mat.m[1][1];
    snap[2] = mat.m[2][2];
    try std.testing.expectEqual(@as(u64, 3), snap[0]);
    try std.testing.expectEqual(@as(u64, 1), snap[2]);
    try std.testing.expect(mat.isConsistent());
    try std.testing.expectEqual(@as(u64, 12), mat.totalKnowledge());
}
test "dotted context" {
    const gpa = std.testing.allocator;
    const dots: []DottedClock = try gpa.alloc(DottedClock, 4);
    defer gpa.free(dots);
    const zero: VectorClock = VectorClock.fromSlice(2, &[_]u64{ 0, 0 });
    dots[0] = DottedClock.tickFrom(zero, 0);
    dots[1] = DottedClock.tickFrom(dots[0].toVector(), 0);
    dots[2] = DottedClock.tickFrom(zero, 1);
    dots[3] = DottedClock.init(2, 1, 2, VectorClock.fromSlice(2, &[_]u64{ 2, 0 }));
    try std.testing.expectEqual(@as(u64, 1), dots[0].counter);
    try std.testing.expectEqual(@as(u64, 2), dots[1].counter);
    try std.testing.expect(dots[0].happensBefore(dots[1]) and !dots[1].happensBefore(dots[0]));
    try std.testing.expect(dots[0].concurrent(dots[2]));
    try std.testing.expectEqual(Relation.before, dots[0].relation(dots[1]));
    try std.testing.expectEqual(@as(u64, 2), dots[3].counter);
    const a2: DottedClock = DottedClock.init(2, 0, 2, VectorClock.fromSlice(2, &[_]u64{ 1, 1 }));
    const b2: DottedClock = DottedClock.init(2, 1, 2, VectorClock.fromSlice(2, &[_]u64{ 2, 0 }));
    try std.testing.expect(a2.toVector().le(b2.toVector()));
    try std.testing.expect(a2.concurrent(b2));
    try std.testing.expectEqual(@as(u64, 4), b2.fullSum());
}
test "sibling prune" {
    const gpa = std.testing.allocator;
    const zero: VectorClock = VectorClock.init(2);
    const a: DottedClock = DottedClock.tickFrom(zero, 0);
    const b: DottedClock = DottedClock.tickFrom(a.toVector(), 0);
    const c: DottedClock = DottedClock.tickFrom(zero, 1);
    const input = [_]DottedClock{ a, b, c, c };
    const kept: []DottedClock = try pruneSiblingsAlloc(gpa, input[0..]);
    defer gpa.free(kept);
    try std.testing.expectEqual(@as(usize, 2), kept.len);
    try std.testing.expectEqual(@as(u64, 2), kept[0].counter);
    try std.testing.expectEqual(@as(usize, 1), kept[1].node);
    try std.testing.expectEqual(@as(u64, 1), kept[1].counter);
    var buf: [4]DottedClock = undefined;
    const cnt: usize = pruneSiblings(input[0..], buf[0..]);
    try std.testing.expectEqual(@as(usize, 2), cnt);
    try std.testing.expect(buf[0].dominates(a) and !buf[1].dominates(buf[0]));
}
test "winner sort" {
    const gpa = std.testing.allocator;
    const x: DottedClock = DottedClock.init(2, 0, 2, VectorClock.fromSlice(2, &[_]u64{ 1, 0 }));
    const y: DottedClock = DottedClock.init(2, 1, 3, VectorClock.fromSlice(2, &[_]u64{ 0, 2 }));
    const z: DottedClock = DottedClock.init(2, 0, 3, VectorClock.fromSlice(2, &[_]u64{ 2, 0 }));
    const input = [_]DottedClock{ x, y, z };
    const copy: []DottedClock = try gpa.alloc(DottedClock, input.len);
    defer gpa.free(copy);
    for (input[0..], 0..) |item, i| copy[i] = item;
    sortSiblings(copy);
    try std.testing.expectEqual(@as(usize, 0), copy[0].node);
    try std.testing.expectEqual(@as(usize, 1), copy[1].node);
    var w: DottedClock = x;
    try std.testing.expect(deterministicWinner(input[0..], &w));
    try std.testing.expectEqual(@as(u64, 3), w.counter);
    try std.testing.expectEqual(@as(u64, 3), w.fullSum());
    try std.testing.expect(isBetter(z, y) and !isBetter(y, z) and isBetter(y, x));
}
test "comptime boundary" {
    const gpa = std.testing.allocator;
    const store: []u64 = try gpa.alloc(u64, 4);
    defer gpa.free(store);
    var cc: ComptimeClock(4) = ComptimeClock(4).zero();
    cc.tick(1);
    cc.tick(1);
    cc.tick(3);
    store[0] = cc.sum();
    store[1] = cc.v[1];
    store[2] = cc.v[3];
    var other: ComptimeClock(4) = ComptimeClock(4).zero();
    other.tick(0);
    try std.testing.expect(!other.le(cc) and cc.le(cc));
    other.merge(cc);
    store[3] = other.sum();
    try std.testing.expectEqual(@as(u64, 3), store[0]);
    try std.testing.expectEqual(@as(u64, 2), store[1]);
    try std.testing.expectEqual(@as(u64, 4), store[3]);
    var mat: CausalMatrix = CausalMatrix.init(2);
    _ = mat.tick(0);
    const d: DottedClock = DottedClock.tickFrom(mat.row(0), 0);
    try std.testing.expectEqual(@as(u64, 2), d.counter);
    try std.testing.expect(d.toVector().eql(VectorClock.fromSlice(2, &[_]u64{ 2, 0 })));
    const empty: []const DottedClock = &[_]DottedClock{};
    const kept: []DottedClock = try pruneSiblingsAlloc(gpa, empty);
    defer gpa.free(kept);
    try std.testing.expectEqual(@as(usize, 0), kept.len);
    const clamped: DottedClock = DottedClock.init(2, 0, 1, VectorClock.fromSlice(2, &[_]u64{ 5, 5 }));
    try std.testing.expectEqual(@as(u64, 0), clamped.vc.v[0]);
    try std.testing.expectEqual(@as(u64, 6), clamped.fullSum());
}
test "extra boundaries" {
    const big: VectorClock = VectorClock.init(99);
    try std.testing.expectEqual(@as(usize, MAX_NODES), big.n);
    try std.testing.expectEqual(@as(u64, 0), big.sum());
    const f: VectorClock = VectorClock.fromSlice(2, &[_]u64{ 5, 6, 7, 8 });
    try std.testing.expect(f.eql(VectorClock.fromSlice(8, &[_]u64{ 5, 6, 0, 0 })));
    try std.testing.expectEqual(@as(u64, 11), f.sum());
    const fbig: VectorClock = VectorClock.fromSlice(99, &[_]u64{ 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    try std.testing.expectEqual(@as(u64, 8), fbig.v[7]);
    try std.testing.expectEqual(@as(u64, 36), fbig.sum());
    var t: VectorClock = VectorClock.init(0);
    t.tick(8);
    t.tick(99);
    try std.testing.expectEqual(@as(u64, 0), t.sum());
    t.tick(0);
    t.tick(5);
    try std.testing.expectEqual(@as(u64, 1), t.v[0]);
    try std.testing.expectEqual(@as(u64, 1), t.v[5]);
    try std.testing.expectEqual(@as(u64, 2), t.sum());
    try std.testing.expectEqual(@as(u64, 2), t.activeCount());
    var ma: VectorClock = VectorClock.init(2);
    ma.v[5] = 7;
    var mb: VectorClock = VectorClock.init(3);
    mb.v[5] = 9;
    mb.v[1] = 4;
    ma.merge(mb);
    try std.testing.expectEqual(@as(usize, 3), ma.n);
    try std.testing.expectEqual(@as(u64, 13), ma.sum());
    ma.merge(mb);
    try std.testing.expectEqual(@as(u64, 13), ma.sum());
    var mc: VectorClock = VectorClock.init(5);
    mc.merge(VectorClock.init(1));
    try std.testing.expectEqual(@as(usize, 5), mc.n);
    var e1: VectorClock = VectorClock.init(2);
    e1.v[6] = 1;
    const e2: VectorClock = VectorClock.init(2);
    try std.testing.expect(!e1.eql(e2) and !e1.le(e2) and e2.le(e1));
    try std.testing.expect(e1.le(e1) and e1.eql(e1));
    const va: VectorClock = VectorClock.fromSlice(3, &[_]u64{ 1, 2, 0 });
    const va2: VectorClock = VectorClock.fromSlice(2, &[_]u64{ 1, 2, 0 });
    const vd: VectorClock = VectorClock.fromSlice(3, &[_]u64{ 0, 2, 0 });
    try std.testing.expectEqual(Relation.equal, va.compare(va2));
    try std.testing.expectEqual(Relation.after, va.compare(vd));
    try std.testing.expectEqual(Relation.before, vd.compare(va));
    const vx: VectorClock = VectorClock.fromSlice(3, &[_]u64{ 3, 0, 5 });
    const vy: VectorClock = VectorClock.fromSlice(3, &[_]u64{ 1, 4, 5 });
    try std.testing.expectEqual(@as(u64, 2), vx.divergence(vy));
    try std.testing.expectEqual(@as(u64, 4), vy.divergence(vx));
    try std.testing.expectEqual(@as(u64, 6), vy.commonPast(vx));
    try std.testing.expectEqual(@as(u64, 0), VectorClock.init(3).divergence(vx));
    const c0: DottedClock = DottedClock.init(2, 0, 0, VectorClock.fromSlice(2, &[_]u64{ 5, 5 }));
    try std.testing.expectEqual(@as(u64, 0), c0.vc.v[0]);
    try std.testing.expectEqual(@as(u64, 5), c0.fullSum());
    const ceq: DottedClock = DottedClock.init(2, 0, 3, VectorClock.fromSlice(2, &[_]u64{ 3, 7 }));
    try std.testing.expectEqual(@as(u64, 2), ceq.vc.v[0]);
    try std.testing.expectEqual(@as(u64, 10), ceq.fullSum());
    const clt: DottedClock = DottedClock.init(2, 1, 2, VectorClock.fromSlice(2, &[_]u64{ 7, 9 }));
    try std.testing.expectEqual(@as(u64, 1), clt.vc.v[1]);
    try std.testing.expectEqual(@as(u64, 9), clt.fullSum());
    const cgt: DottedClock = DottedClock.init(2, 1, 5, VectorClock.fromSlice(2, &[_]u64{ 7, 3 }));
    try std.testing.expectEqual(@as(u64, 3), cgt.vc.v[1]);
    try std.testing.expectEqual(@as(u64, 12), cgt.fullSum());
    const cnx: DottedClock = DottedClock.init(2, 1, 4, VectorClock.fromSlice(2, &[_]u64{ 7, 3 }));
    try std.testing.expectEqual(@as(u64, 11), cnx.fullSum());
    const coob: DottedClock = DottedClock.init(2, 99, 5, VectorClock.fromSlice(2, &[_]u64{ 7, 3 }));
    try std.testing.expectEqual(@as(u64, 10), coob.fullSum());
    try std.testing.expectEqual(@as(usize, 4), DottedClock.init(4, 0, 1, VectorClock.fromSlice(2, &[_]u64{ 5, 5 })).vc.n);
    const ctx: VectorClock = VectorClock.fromSlice(2, &[_]u64{ 2, 3 });
    const doob: DottedClock = DottedClock.tickFrom(ctx, 99);
    try std.testing.expectEqual(@as(u64, 1), doob.counter);
    try std.testing.expectEqual(@as(u64, 5), doob.fullSum());
    const ea: DottedClock = .{ .node = 0, .counter = 2, .vc = VectorClock.fromSlice(2, &[_]u64{ 1, 0 }) };
    const eb: DottedClock = .{ .node = 0, .counter = 2, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 0 }) };
    try std.testing.expect(ea.toVector().eql(eb.toVector()));
    try std.testing.expect(!ea.eql(eb));
    try std.testing.expect(ea.concurrent(eb));
    const zero: VectorClock = VectorClock.init(2);
    const d0: DottedClock = DottedClock.tickFrom(zero, 0);
    const y: DottedClock = .{ .node = 1, .counter = 5, .vc = VectorClock.fromSlice(2, &[_]u64{ 1, 0 }) };
    const w: DottedClock = .{ .node = 0, .counter = 1, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 3 }) };
    try std.testing.expect(d0.happensBefore(y) and y.dominates(d0));
    try std.testing.expect(!w.happensBefore(y));
    try std.testing.expect(!d0.happensBefore(d0) and !d0.dominates(d0) and !d0.concurrent(d0));
    try std.testing.expectEqual(Relation.after, y.relation(d0));
    try std.testing.expectEqual(Relation.equal, d0.relation(d0));
    try std.testing.expectEqual(Relation.concurrent, d0.relation(w));
    var mat: CausalMatrix = CausalMatrix.init(3);
    _ = mat.tick(0);
    _ = mat.tick(0);
    _ = mat.tick(1);
    mat.receive(1, VectorClock.fromSlice(3, &[_]u64{ 5, 0, 2 }));
    try std.testing.expect(mat.row(1).eql(VectorClock.fromSlice(3, &[_]u64{ 5, 1, 2 })));
    try std.testing.expect(mat.row(0).eql(VectorClock.fromSlice(3, &[_]u64{ 2, 0, 0 })));
    mat.receive(1, VectorClock.fromSlice(3, &[_]u64{ 1, 9, 1 }));
    try std.testing.expect(mat.row(1).eql(VectorClock.fromSlice(3, &[_]u64{ 5, 9, 2 })));
    try std.testing.expectEqual(@as(u64, 0), mat.row(99).sum());
    try std.testing.expectEqual(@as(u64, 0), mat.tick(99).sum());
    try std.testing.expectEqual(@as(u64, 18), mat.totalKnowledge());
    const rt: VectorClock = mat.receiveAndTick(2, VectorClock.fromSlice(3, &[_]u64{ 1, 1, 1 }));
    try std.testing.expect(rt.eql(VectorClock.fromSlice(3, &[_]u64{ 1, 1, 2 })));
    try std.testing.expectEqual(@as(u64, 22), mat.totalKnowledge());
    mat.receive(99, VectorClock.fromSlice(3, &[_]u64{ 7, 7, 7 }));
    try std.testing.expectEqual(@as(u64, 22), mat.totalKnowledge());
    var g: CausalMatrix = CausalMatrix.init(3);
    _ = g.tick(0);
    _ = g.tick(0);
    _ = g.tick(1);
    _ = g.tick(2);
    _ = g.tick(2);
    _ = g.tick(2);
    _ = g.tick(2);
    g.gossip(0, 1);
    try std.testing.expect(g.row(0).eql(VectorClock.fromSlice(3, &[_]u64{ 2, 1, 0 })));
    try std.testing.expect(g.row(1).eql(VectorClock.fromSlice(3, &[_]u64{ 2, 1, 0 })));
    try std.testing.expect(g.row(2).eql(VectorClock.fromSlice(3, &[_]u64{ 0, 0, 4 })));
    g.gossip(0, 0);
    g.gossip(0, 99);
    g.gossip(99, 1);
    try std.testing.expectEqual(@as(u64, 10), g.totalKnowledge());
    g.gossip(1, 2);
    try std.testing.expect(g.row(1).eql(VectorClock.fromSlice(3, &[_]u64{ 2, 1, 4 })));
    try std.testing.expect(g.row(2).eql(VectorClock.fromSlice(3, &[_]u64{ 2, 1, 4 })));
    try std.testing.expect(g.row(0).eql(VectorClock.fromSlice(3, &[_]u64{ 2, 1, 0 })));
    var am: CausalMatrix = CausalMatrix.init(3);
    am.m[0][0] = 5;
    am.m[0][1] = 5;
    am.m[1][0] = 1;
    try std.testing.expectEqual(@as(u64, 0), am.missingCount(0, 1));
    try std.testing.expectEqual(@as(u64, 2), am.missingCount(1, 0));
    try std.testing.expectEqual(@as(u64, 0), am.missingCount(99, 0));
    try std.testing.expectEqual(@as(u64, 0), am.missingCount(0, 99));
    var sm: CausalMatrix = CausalMatrix.init(3);
    sm.m[0][0] = 10;
    sm.m[1][1] = 1;
    sm.m[2][2] = 5;
    sm.syncAll();
    try std.testing.expect(sm.row(2).eql(VectorClock.fromSlice(3, &[_]u64{ 10, 1, 5 })));
    try std.testing.expect(sm.row(0).eql(VectorClock.fromSlice(3, &[_]u64{ 10, 1, 5 })));
    try std.testing.expectEqual(@as(u64, 48), sm.totalKnowledge());
    var cm: CausalMatrix = CausalMatrix.init(2);
    _ = cm.tick(0);
    _ = cm.tick(1);
    cm.m[0][1] = 1;
    try std.testing.expect(cm.isConsistent());
    cm.m[0][1] = 2;
    try std.testing.expect(!cm.isConsistent());
    var nm: CausalMatrix = CausalMatrix.init(2);
    _ = nm.tick(0);
    nm.m[5][5] = 100;
    nm.m[0][5] = 50;
    try std.testing.expectEqual(@as(u64, 1), nm.totalKnowledge());
    try std.testing.expect(nm.isConsistent());
    try std.testing.expectEqual(@as(u64, 100), nm.row(5).v[5]);
    try std.testing.expectEqual(@as(u64, 1), nm.missingCount(0, 5));
    try std.testing.expectEqual(@as(u64, 1), nm.missingCount(5, 0));
    var cc: ComptimeClock(4) = ComptimeClock(4).zero();
    cc.tick(0);
    cc.tick(0);
    cc.tick(2);
    cc.tick(4);
    cc.tick(99);
    try std.testing.expectEqual(@as(u64, 3), cc.sum());
    try std.testing.expect(cc.le(cc));
    var other: ComptimeClock(4) = ComptimeClock(4).zero();
    other.tick(0);
    other.tick(1);
    other.tick(2);
    try std.testing.expect(!cc.le(other) and !other.le(cc));
    cc.merge(other);
    try std.testing.expectEqual(@as(u64, 2), cc.v[0]);
    try std.testing.expectEqual(@as(u64, 1), cc.v[1]);
    try std.testing.expectEqual(@as(u64, 4), cc.sum());
    cc.merge(other);
    try std.testing.expectEqual(@as(u64, 4), cc.sum());
    try std.testing.expect(other.le(cc));
}
test "extra tiebreak prune sort" {
    const gpa = std.testing.allocator;
    const a1: DottedClock = .{ .node = 0, .counter = 1, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 9 }) };
    const b1: DottedClock = .{ .node = 1, .counter = 9, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 0 }) };
    try std.testing.expect(isBetter(a1, b1) and !isBetter(b1, a1));
    const a2: DottedClock = .{ .node = 0, .counter = 5, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 0 }) };
    const b2: DottedClock = .{ .node = 1, .counter = 3, .vc = VectorClock.fromSlice(2, &[_]u64{ 2, 0 }) };
    try std.testing.expectEqual(@as(u64, 5), a2.fullSum());
    try std.testing.expectEqual(@as(u64, 5), b2.fullSum());
    try std.testing.expect(isBetter(a2, b2) and !isBetter(b2, a2));
    const a3: DottedClock = .{ .node = 0, .counter = 2, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 3 }) };
    const b3: DottedClock = .{ .node = 1, .counter = 2, .vc = VectorClock.fromSlice(2, &[_]u64{ 3, 0 }) };
    try std.testing.expect(isBetter(a3, b3) and !isBetter(b3, a3));
    const a4: DottedClock = .{ .node = 2, .counter = 2, .vc = VectorClock.fromSlice(4, &[_]u64{ 0, 0, 5, 10 }) };
    const b4: DottedClock = .{ .node = 2, .counter = 2, .vc = VectorClock.fromSlice(4, &[_]u64{ 9, 0, 0, 1 }) };
    try std.testing.expectEqual(@as(u64, 15), a4.vc.sum());
    try std.testing.expectEqual(@as(u64, 10), b4.vc.sum());
    try std.testing.expectEqual(@as(u64, 12), a4.fullSum());
    try std.testing.expectEqual(@as(u64, 12), b4.fullSum());
    try std.testing.expect(isBetter(a4, b4) and !isBetter(b4, a4));
    const a5: DottedClock = .{ .node = 0, .counter = 2, .vc = VectorClock.fromSlice(3, &[_]u64{ 2, 5, 0 }) };
    const b5: DottedClock = .{ .node = 0, .counter = 2, .vc = VectorClock.fromSlice(3, &[_]u64{ 2, 3, 2 }) };
    try std.testing.expect(isBetter(a5, b5) and !isBetter(b5, a5));
    const a8: DottedClock = .{ .node = 2, .counter = 2, .vc = VectorClock.fromSlice(4, &[_]u64{ 5, 0, 0, 0 }) };
    const b8: DottedClock = .{ .node = 2, .counter = 2, .vc = VectorClock.fromSlice(4, &[_]u64{ 3, 2, 0, 0 }) };
    try std.testing.expect(isBetter(a8, b8) and !isBetter(b8, a8));
    try std.testing.expect(!isBetter(a4, a4) and !isBetter(a5, a5));
    const in3 = [_]DottedClock{ b3, a3 };
    var w: DottedClock = b3;
    try std.testing.expect(deterministicWinner(in3[0..], &w));
    try std.testing.expectEqual(@as(usize, 0), w.node);
    try std.testing.expectEqual(@as(u64, 5), w.fullSum());
    const in4 = [_]DottedClock{ b4, a4 };
    var w4: DottedClock = b4;
    try std.testing.expect(deterministicWinner(in4[0..], &w4));
    try std.testing.expectEqual(@as(u64, 10), w4.vc.v[3]);
    const empty: []const DottedClock = &[_]DottedClock{};
    var we: DottedClock = a3;
    try std.testing.expect(!deterministicWinner(empty, &we));
    try std.testing.expect(we.eql(a3));
    const zero: VectorClock = VectorClock.init(2);
    const s0: DottedClock = DottedClock.tickFrom(zero, 0);
    const s1: DottedClock = DottedClock.tickFrom(s0.toVector(), 0);
    const s2: DottedClock = DottedClock.tickFrom(s1.toVector(), 0);
    const s3: DottedClock = DottedClock.tickFrom(s2.toVector(), 0);
    const chain = [_]DottedClock{ s1, s3, s0, s2 };
    var buf: [4]DottedClock = undefined;
    try std.testing.expectEqual(@as(usize, 1), pruneSiblings(chain[0..], buf[0..]));
    try std.testing.expect(buf[0].eql(s3));
    const kept: []DottedClock = try pruneSiblingsAlloc(gpa, chain[0..]);
    defer gpa.free(kept);
    try std.testing.expectEqual(@as(usize, 1), kept.len);
    try std.testing.expectEqual(@as(u64, 4), kept[0].counter);
    var wc: DottedClock = s0;
    try std.testing.expect(deterministicWinner(chain[0..], &wc));
    try std.testing.expectEqual(@as(u64, 4), wc.counter);
    const p: DottedClock = DottedClock.tickFrom(zero, 0);
    const q: DottedClock = DottedClock.tickFrom(zero, 1);
    const r: DottedClock = .{ .node = 2, .counter = 1, .vc = VectorClock.fromSlice(3, &[_]u64{ 0, 0, 0 }) };
    const conc = [_]DottedClock{ q, p, r };
    var buf2: [3]DottedClock = undefined;
    try std.testing.expectEqual(@as(usize, 3), pruneSiblings(conc[0..], buf2[0..]));
    try std.testing.expectEqual(@as(usize, 1), buf2[0].node);
    try std.testing.expectEqual(@as(usize, 0), buf2[1].node);
    try std.testing.expectEqual(@as(usize, 2), buf2[2].node);
    const dup = [_]DottedClock{ p, p, p };
    var buf3: [3]DottedClock = undefined;
    try std.testing.expectEqual(@as(usize, 1), pruneSiblings(dup[0..], buf3[0..]));
    var buf1: [1]DottedClock = undefined;
    try std.testing.expectEqual(@as(usize, 1), pruneSiblings(conc[0..], buf1[0..]));
    try std.testing.expectEqual(@as(usize, 1), buf1[0].node);
    const e1: DottedClock = .{ .node = 0, .counter = 1, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 0 }) };
    const e2: DottedClock = .{ .node = 1, .counter = 2, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 0 }) };
    const e3: DottedClock = .{ .node = 0, .counter = 3, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 0 }) };
    const e4: DottedClock = .{ .node = 1, .counter = 4, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 0 }) };
    const e5: DottedClock = .{ .node = 0, .counter = 5, .vc = VectorClock.fromSlice(2, &[_]u64{ 0, 0 }) };
    var arr = [_]DottedClock{ e1, e2, e3, e4, e5 };
    sortSiblings(arr[0..]);
    try std.testing.expectEqual(@as(u64, 5), arr[0].counter);
    try std.testing.expectEqual(@as(u64, 4), arr[1].counter);
    try std.testing.expectEqual(@as(u64, 3), arr[2].counter);
    try std.testing.expectEqual(@as(u64, 2), arr[3].counter);
    try std.testing.expectEqual(@as(u64, 1), arr[4].counter);
    try std.testing.expectEqual(@as(usize, 1), arr[1].node);
    var arr2 = [_]DottedClock{ e3, e5, e1, e4, e2 };
    sortSiblings(arr2[0..]);
    try std.testing.expectEqual(@as(u64, 5), arr2[0].counter);
    try std.testing.expectEqual(@as(u64, 3), arr2[2].counter);
    try std.testing.expectEqual(@as(u64, 1), arr2[4].counter);
    var arr1 = [_]DottedClock{e3};
    sortSiblings(arr1[0..]);
    try std.testing.expectEqual(@as(u64, 3), arr1[0].counter);
    const es: []DottedClock = try gpa.alloc(DottedClock, 0);
    defer gpa.free(es);
    sortSiblings(es);
    try std.testing.expectEqual(@as(usize, 0), es.len);
    var arr4 = [_]DottedClock{ b3, a3 };
    sortSiblings(arr4[0..]);
    try std.testing.expectEqual(@as(usize, 0), arr4[0].node);
    try std.testing.expectEqual(@as(usize, 1), arr4[1].node);
}
test "vector invariants extra" {
    const a: VectorClock = VectorClock.fromSlice(3, &[_]u64{ 1, 2, 3 });
    const b: VectorClock = VectorClock.fromSlice(3, &[_]u64{ 1, 2, 4 });
    try std.testing.expectEqual(Relation.before, a.compare(b));
    try std.testing.expectEqual(Relation.after, b.compare(a));
    try std.testing.expectEqual(@as(u64, 6), a.sum());
    try std.testing.expectEqual(@as(u64, 7), b.sum());
    try std.testing.expectEqual(@as(u64, 1), b.divergence(a));
    try std.testing.expectEqual(@as(u64, 0), a.divergence(b));
    try std.testing.expectEqual(@as(u64, 6), a.commonPast(b));
    try std.testing.expectEqual(@as(u64, 3), a.activeCount());
}
test "dotted relations extra" {
    const zero: VectorClock = VectorClock.init(2);
    const d0: DottedClock = DottedClock.tickFrom(zero, 0);
    const d1: DottedClock = DottedClock.tickFrom(d0.toVector(), 1);
    try std.testing.expectEqual(@as(u64, 1), d0.counter);
    try std.testing.expectEqual(@as(u64, 1), d1.counter);
    try std.testing.expectEqual(@as(u64, 2), d1.fullSum());
    try std.testing.expect(d0.happensBefore(d1) and d1.dominates(d0));
    try std.testing.expect(!d1.happensBefore(d0) and !d0.concurrent(d1));
    try std.testing.expectEqual(Relation.before, d0.relation(d1));
    try std.testing.expectEqual(Relation.after, d1.relation(d0));
    try std.testing.expect(!d0.eql(d1));
}
test "matrix extra invariants" {
    var mat: CausalMatrix = CausalMatrix.init(3);
    _ = mat.tick(0);
    _ = mat.tick(1);
    _ = mat.tick(1);
    try std.testing.expectEqual(@as(u64, 3), mat.totalKnowledge());
    try std.testing.expectEqual(@as(u64, 1), mat.missingCount(0, 1));
    try std.testing.expectEqual(@as(u64, 1), mat.missingCount(1, 0));
    mat.gossip(0, 1);
    try std.testing.expectEqual(@as(u64, 6), mat.totalKnowledge());
    try std.testing.expect(mat.row(0).eql(mat.row(1)));
    try std.testing.expect(mat.isConsistent());
    mat.syncAll();
    try std.testing.expectEqual(@as(u64, 9), mat.totalKnowledge());
    try std.testing.expectEqual(@as(u64, 0), mat.missingCount(0, 2));
}
test "prune winner extra" {
    const zero: VectorClock = VectorClock.init(2);
    const a: DottedClock = DottedClock.tickFrom(zero, 0);
    const b: DottedClock = DottedClock.tickFrom(a.toVector(), 0);
    const c: DottedClock = DottedClock.tickFrom(zero, 1);
    const input = [_]DottedClock{ a, c, b };
    var buf: [3]DottedClock = undefined;
    try std.testing.expectEqual(@as(usize, 2), pruneSiblings(input[0..], buf[0..]));
    try std.testing.expectEqual(@as(usize, 1), buf[0].node);
    try std.testing.expectEqual(@as(u64, 2), buf[1].counter);
    var w: DottedClock = a;
    try std.testing.expect(deterministicWinner(input[0..], &w));
    try std.testing.expect(w.eql(b));
    try std.testing.expect(isBetter(b, c) and !isBetter(c, b));
    const empty: []const DottedClock = &[_]DottedClock{};
    try std.testing.expect(!deterministicWinner(empty, &w));
}
test "comptime clock extra" {
    var cc: ComptimeClock(3) = ComptimeClock(3).zero();
    cc.tick(0);
    cc.tick(2);
    cc.tick(2);
    try std.testing.expectEqual(@as(u64, 3), cc.sum());
    try std.testing.expectEqual(@as(u64, 2), cc.v[2]);
    var other: ComptimeClock(3) = ComptimeClock(3).zero();
    other.tick(1);
    try std.testing.expect(!cc.le(other) and !other.le(cc));
    cc.merge(other);
    try std.testing.expectEqual(@as(u64, 4), cc.sum());
    try std.testing.expect(other.le(cc));
}
