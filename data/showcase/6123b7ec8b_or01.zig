//! TOPIC: [data structures] Red-Black Tree Map with CLRS insert/delete fixups

const std = @import("std");

pub fn RbMap(comptime K: type, comptime V: type) type {
    return struct {
        const Self = @This();

        pub const Color = enum { red, black };

        pub const Node = struct {
            key: K,
            val: V,
            color: Color = .red,
            left: ?*Node = null,
            right: ?*Node = null,
            parent: ?*Node = null,
        };

        root: ?*Node = null,
        count: usize = 0,
        gpa: std.mem.Allocator,

        pub fn init(gpa: std.mem.Allocator) Self {
            return .{ .gpa = gpa };
        }

        pub fn deinit(self: *Self) void {
            self.freeSubtree(self.root);
            self.root = null;
            self.count = 0;
        }

        fn freeSubtree(self: *Self, n: ?*Node) void {
            if (n) |node| {
                self.freeSubtree(node.left);
                self.freeSubtree(node.right);
                self.gpa.destroy(node);
            }
        }

        pub fn len(self: *const Self) usize {
            return self.count;
        }

        fn rotateLeft(self: *Self, x: *Node) void {
            const y = x.right.?;
            x.right = y.left;
            if (y.left) |yl| yl.parent = x;
            y.parent = x.parent;
            if (x.parent) |p| {
                if (p.left == x) p.left = y else p.right = y;
            } else {
                self.root = y;
            }
            y.left = x;
            x.parent = y;
        }

        fn rotateRight(self: *Self, x: *Node) void {
            const y = x.left.?;
            x.left = y.right;
            if (y.right) |yr| yr.parent = x;
            y.parent = x.parent;
            if (x.parent) |p| {
                if (p.right == x) p.right = y else p.left = y;
            } else {
                self.root = y;
            }
            y.right = x;
            x.parent = y;
        }

        pub fn insert(self: *Self, key: K, val: V) !void {
            var parent: ?*Node = null;
            var cur = self.root;
            while (cur) |c| {
                parent = c;
                if (key < c.key) {
                    cur = c.left;
                } else if (c.key < key) {
                    cur = c.right;
                } else {
                    c.val = val;
                    return;
                }
            }
            const z = try self.gpa.create(Node);
            z.* = .{ .key = key, .val = val };
            z.parent = parent;
            if (parent) |p| {
                if (key < p.key) p.left = z else p.right = z;
            } else {
                self.root = z;
            }
            self.count += 1;
            self.insertFixup(z);
        }

        fn insertFixup(self: *Self, z0: *Node) void {
            var z = z0;
            while (z.parent) |p| {
                if (p.color == .black) break;
                const g = p.parent.?;
                if (p == g.left) {
                    const u = g.right;
                    if (u != null and u.?.color == .red) {
                        p.color = .black;
                        u.?.color = .black;
                        g.color = .red;
                        z = g;
                    } else {
                        if (z == p.right) {
                            z = p;
                            self.rotateLeft(z);
                        }
                        const zp = z.parent.?;
                        zp.color = .black;
                        const zg = zp.parent.?;
                        zg.color = .red;
                        self.rotateRight(zg);
                    }
                } else {
                    const u = g.left;
                    if (u != null and u.?.color == .red) {
                        p.color = .black;
                        u.?.color = .black;
                        g.color = .red;
                        z = g;
                    } else {
                        if (z == p.left) {
                            z = p;
                            self.rotateRight(z);
                        }
                        const zp = z.parent.?;
                        zp.color = .black;
                        const zg = zp.parent.?;
                        zg.color = .red;
                        self.rotateLeft(zg);
                    }
                }
            }
            self.root.?.color = .black;
        }

        pub fn get(self: *const Self, key: K) ?V {
            var cur = self.root;
            while (cur) |c| {
                if (key < c.key) {
                    cur = c.left;
                } else if (c.key < key) {
                    cur = c.right;
                } else {
                    return c.val;
                }
            }
            return null;
        }

        fn transplant(self: *Self, u: *Node, v: ?*Node) void {
            if (u.parent) |p| {
                if (p.left == u) p.left = v else p.right = v;
            } else {
                self.root = v;
            }
            if (v) |vv| vv.parent = u.parent;
        }

        fn minimum(_: *const Self, n0: *Node) *Node {
            var n = n0;
            while (n.left) |l| n = l;
            return n;
        }

        pub fn remove(self: *Self, key: K) bool {
            var cur = self.root;
            var z: ?*Node = null;
            while (cur) |c| {
                if (key < c.key) {
                    cur = c.left;
                } else if (c.key < key) {
                    cur = c.right;
                } else {
                    z = c;
                    break;
                }
            }
            const node = z orelse return false;
            self.deleteNode(node);
            self.count -= 1;
            return true;
        }

        fn deleteNode(self: *Self, z: *Node) void {
            var y = z;
            var y_red = y.color == .red;
            var x: ?*Node = null;
            var xp: ?*Node = null;
            if (z.left == null) {
                x = z.right;
                xp = z.parent;
                self.transplant(z, z.right);
            } else if (z.right == null) {
                x = z.left;
                xp = z.parent;
                self.transplant(z, z.left);
            } else {
                y = self.minimum(z.right.?);
                y_red = y.color == .red;
                x = y.right;
                if (y.parent == z) {
                    xp = y;
                    if (x) |xx| xx.parent = y;
                } else {
                    xp = y.parent;
                    self.transplant(y, y.right);
                    y.right = z.right;
                    y.right.?.parent = y;
                }
                self.transplant(z, y);
                y.left = z.left;
                y.left.?.parent = y;
                y.color = z.color;
            }
            self.gpa.destroy(z);
            if (!y_red) self.deleteFixup(x, xp);
        }

        fn deleteFixup(self: *Self, x0: ?*Node, p0: ?*Node) void {
            var x = x0;
            var p = p0;
            while (x != self.root and (x == null or x.?.color == .black)) {
                if (p == null) break;
                if (x == p.?.left) {
                    var w = p.?.right;
                    if (w == null) {
                        x = p;
                        p = p.?.parent;
                        continue;
                    }
                    if (w.?.color == .red) {
                        w.?.color = .black;
                        p.?.color = .red;
                        self.rotateLeft(p.?);
                        w = p.?.right;
                    }
                    if (w == null) {
                        x = p;
                        p = p.?.parent;
                        continue;
                    }
                    const wl = w.?.left;
                    const wr = w.?.right;
                    const wl_black = (wl == null or wl.?.color == .black);
                    const wr_black = (wr == null or wr.?.color == .black);
                    if (wl_black and wr_black) {
                        w.?.color = .red;
                        x = p;
                        p = p.?.parent;
                    } else {
                        if (wr == null or wr.?.color == .black) {
                            if (wl) |l| l.color = .black;
                            w.?.color = .red;
                            self.rotateRight(w.?);
                            w = p.?.right;
                        }
                        if (w) |ww| {
                            ww.color = p.?.color;
                            if (ww.right) |r| r.color = .black;
                        }
                        p.?.color = .black;
                        self.rotateLeft(p.?);
                        x = self.root;
                        p = null;
                    }
                } else {
                    var w = p.?.left;
                    if (w == null) {
                        x = p;
                        p = p.?.parent;
                        continue;
                    }
                    if (w.?.color == .red) {
                        w.?.color = .black;
                        p.?.color = .red;
                        self.rotateRight(p.?);
                        w = p.?.left;
                    }
                    if (w == null) {
                        x = p;
                        p = p.?.parent;
                        continue;
                    }
                    const wl = w.?.left;
                    const wr = w.?.right;
                    const wl_black = (wl == null or wl.?.color == .black);
                    const wr_black = (wr == null or wr.?.color == .black);
                    if (wl_black and wr_black) {
                        w.?.color = .red;
                        x = p;
                        p = p.?.parent;
                    } else {
                        if (wl == null or wl.?.color == .black) {
                            if (wr) |r| r.color = .black;
                            w.?.color = .red;
                            self.rotateLeft(w.?);
                            w = p.?.left;
                        }
                        if (w) |ww| {
                            ww.color = p.?.color;
                            if (ww.left) |l| l.color = .black;
                        }
                        p.?.color = .black;
                        self.rotateRight(p.?);
                        x = self.root;
                        p = null;
                    }
                }
            }
            if (x) |xx| xx.color = .black;
        }

        pub const Iterator = struct {
            node: ?*Node,

            pub fn next(self: *Iterator) ?*Node {
                const n = self.node orelse return null;
                var cur = n;
                if (cur.right) |r| {
                    var m = r;
                    while (m.left) |l| m = l;
                    self.node = m;
                    return n;
                }
                var p = cur.parent;
                while (p) |pp| {
                    if (pp.left == cur) {
                        self.node = pp;
                        return n;
                    }
                    cur = pp;
                    p = pp.parent;
                }
                self.node = null;
                return n;
            }
        };

        pub fn iterator(self: *const Self) Iterator {
            var n = self.root;
            if (n) |r| {
                var m = r;
                while (m.left) |l| m = l;
                n = m;
            }
            return .{ .node = n };
        }

        pub fn validate(self: *const Self) bool {
            if (self.root) |r| {
                if (r.color != .black) return false;
                if (r.parent != null) return false;
                if (self.blackHeight(r) == null) return false;
            }
            return true;
        }

        fn blackHeight(self: *const Self, n: ?*Node) ?usize {
            const node = n orelse return 1;
            if (node.color == .red) {
                if (node.left) |l| {
                    if (l.color == .red) return null;
                }
                if (node.right) |r| {
                    if (r.color == .red) return null;
                }
            }
            const lh = self.blackHeight(node.left) orelse return null;
            const rh = self.blackHeight(node.right) orelse return null;
            if (lh != rh) return null;
            return lh + (if (node.color == .black) @as(usize, 1) else 0);
        }
    };
}

test "empty map basics" {
    const gpa = std.testing.allocator;
    var m = RbMap(i32, i32).init(gpa);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 0), m.len());
    try std.testing.expect(m.get(5) == null);
    try std.testing.expect(m.validate());
    try std.testing.expect(m.remove(5) == false);
    try std.testing.expectEqual(@as(usize, 0), m.len());
}

test "insert and lookup" {
    const gpa = std.testing.allocator;
    var m = RbMap(i32, i32).init(gpa);
    defer m.deinit();
    try m.insert(10, 100);
    try m.insert(20, 200);
    try m.insert(5, 50);
    try std.testing.expectEqual(@as(usize, 3), m.len());
    try std.testing.expectEqual(@as(?i32, 100), m.get(10));
    try std.testing.expectEqual(@as(?i32, 200), m.get(20));
    try std.testing.expectEqual(@as(?i32, 50), m.get(5));
    try std.testing.expect(m.get(7) == null);
    try std.testing.expect(m.validate());
}

test "overwrite keeps count stable" {
    const gpa = std.testing.allocator;
    var m = RbMap(i32, i32).init(gpa);
    defer m.deinit();
    try m.insert(1, 10);
    try m.insert(1, 11);
    try m.insert(1, 12);
    try std.testing.expectEqual(@as(usize, 1), m.len());
    try std.testing.expectEqual(@as(?i32, 12), m.get(1));
    try std.testing.expect(m.validate());
}

test "in-order iteration is sorted" {
    const gpa = std.testing.allocator;
    var m = RbMap(i32, i32).init(gpa);
    defer m.deinit();
    const keys = [_]i32{ 42, 7, 99, 13, 1, 64, 28, 55, 3, 71 };
    for (keys) |k| try m.insert(k, k * 2);
    var it = m.iterator();
    var prev: i32 = -1;
    var seen: usize = 0;
    while (it.next()) |n| {
        try std.testing.expect(n.key > prev);
        try std.testing.expectEqual(n.key * 2, n.val);
        prev = n.key;
        seen += 1;
    }
    try std.testing.expectEqual(@as(usize, 10), seen);
    try std.testing.expectEqual(@as(i32, 99), prev);
}

test "delete leaf, one-child, two-child" {
    const gpa = std.testing.allocator;
    var m = RbMap(i32, i32).init(gpa);
    defer m.deinit();
    for ([_]i32{ 50, 30, 70, 20, 40, 60, 80 }) |k| try m.insert(k, k);
    try std.testing.expect(m.validate());
    try std.testing.expect(m.remove(20));
    try std.testing.expect(m.validate());
    try std.testing.expect(m.get(20) == null);
    try std.testing.expect(m.remove(70));
    try std.testing.expect(m.validate());
    try std.testing.expect(m.get(70) == null);
    try std.testing.expect(m.remove(50));
    try std.testing.expect(m.validate());
    try std.testing.expectEqual(@as(usize, 4), m.len());
    try std.testing.expect(m.get(50) == null);
}

test "bulk sequential insert then full drain" {
    const gpa = std.testing.allocator;
    var m = RbMap(u32, u32).init(gpa);
    defer m.deinit();
    var i: u32 = 0;
    while (i < 128) : (i += 1) try m.insert(i, i * 3);
    try std.testing.expectEqual(@as(usize, 128), m.len());
    try std.testing.expect(m.validate());
    i = 0;
    while (i < 128) : (i += 1) {
        try std.testing.expectEqual(@as(?u32, i * 3), m.get(i));
    }
    i = 0;
    while (i < 128) : (i += 1) {
        try std.testing.expect(m.remove(i));
        try std.testing.expect(m.validate());
    }
    try std.testing.expectEqual(@as(usize, 0), m.len());
    try std.testing.expect(m.root == null);
}

test "reverse-order insert stays balanced" {
    const gpa = std.testing.allocator;
    var m = RbMap(i32, i32).init(gpa);
    defer m.deinit();
    var k: i32 = 200;
    while (k > 0) : (k -= 1) try m.insert(k, k);
    try std.testing.expectEqual(@as(usize, 200), m.len());
    try std.testing.expect(m.validate());
    const bh = m.blackHeight(m.root);
    try std.testing.expect(bh != null);
    try std.testing.expect(bh.? <= 9);
}

test "interleaved insert/delete preserves invariants" {
    const gpa = std.testing.allocator;
    var m = RbMap(i32, i32).init(gpa);
    defer m.deinit();
    var step: i32 = 0;
    while (step < 60) : (step += 1) {
        try m.insert(step, step);
        if (@mod(step, 3) == 0) {
            _ = m.remove(@divTrunc(step, 2));
        }
        try std.testing.expect(m.validate());
    }
    try std.testing.expect(m.len() > 0);
    var it = m.iterator();
    var prev: i32 = -1;
    var seen: usize = 0;
    while (it.next()) |n| {
        try std.testing.expect(n.key > prev);
        prev = n.key;
        seen += 1;
    }
    try std.testing.expectEqual(m.len(), seen);
}

test "single element lifecycle and root deletion" {
    const gpa = std.testing.allocator;
    var m = RbMap(i32, i32).init(gpa);
    defer m.deinit();
    try m.insert(7, 70);
    try std.testing.expectEqual(@as(usize, 1), m.len());
    try std.testing.expectEqual(@as(?i32, 70), m.get(7));
    try std.testing.expect(m.validate());
    try std.testing.expect(m.root != null);
    try std.testing.expect(m.root.?.color == .black);
    try std.testing.expect(m.remove(7));
    try std.testing.expectEqual(@as(usize, 0), m.len());
    try std.testing.expect(m.root == null);
    try std.testing.expect(m.get(7) == null);
    try std.testing.expect(m.validate());
    try std.testing.expect(m.remove(7) == false);
}

test "delete root with two children keeps order" {
    const gpa = std.testing.allocator;
    var m = RbMap(i32, i32).init(gpa);
    defer m.deinit();
    for ([_]i32{ 50, 25, 75, 10, 40, 60, 90 }) |k| try m.insert(k, k * 10);
    try std.testing.expectEqual(@as(?i32, 500), m.get(50));
    try std.testing.expect(m.remove(50));
    try std.testing.expect(m.validate());
    try std.testing.expect(m.get(50) == null);
    try std.testing.expectEqual(@as(usize, 6), m.len());
    var it = m.iterator();
    var prev: i32 = -1;
    var seen: usize = 0;
    while (it.next()) |n| {
        try std.testing.expect(n.key > prev);
        try std.testing.expectEqual(n.key * 10, n.val);
        prev = n.key;
        seen += 1;
    }
    try std.testing.expectEqual(@as(usize, 6), seen);
    try std.testing.expectEqual(@as(i32, 90), prev);
}
