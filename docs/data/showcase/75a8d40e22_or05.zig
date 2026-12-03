//! TOPIC: [information and coding theory] Bidirectional FM-Index BWT Forward-Backward Search for Error-Tolerant Pattern Matching
const std = @import("std");

pub const Atom = u32;
pub const TermId = u32;

pub const AppNode = struct { head: []const u8, start: u32, len: u32 };
pub const AbsNode = struct { binder: Atom, body: TermId };
pub const Node = union(enum) { atom: Atom, app: AppNode, abs: AbsNode };

pub const TermStore = struct {
    nodes: std.ArrayList(Node) = .empty,
    kids: std.ArrayList(TermId) = .empty,

    pub fn deinit(self: *TermStore, gpa: std.mem.Allocator) void {
        self.nodes.deinit(gpa);
        self.kids.deinit(gpa);
    }
    pub fn addAtom(self: *TermStore, gpa: std.mem.Allocator, a: Atom) !TermId {
        try self.nodes.append(gpa, .{ .atom = a });
        return @intCast(self.nodes.items.len - 1);
    }
    pub fn addApp(self: *TermStore, gpa: std.mem.Allocator, head: []const u8, arg_ids: []const TermId) !TermId {
        const start: u32 = @intCast(self.kids.items.len);
        try self.kids.appendSlice(gpa, arg_ids);
        try self.nodes.append(gpa, .{ .app = .{ .head = head, .start = start, .len = @intCast(arg_ids.len) } });
        return @intCast(self.nodes.items.len - 1);
    }
    pub fn addAbs(self: *TermStore, gpa: std.mem.Allocator, binder: Atom, body: TermId) !TermId {
        try self.nodes.append(gpa, .{ .abs = .{ .binder = binder, .body = body } });
        return @intCast(self.nodes.items.len - 1);
    }
    pub fn args(self: *const TermStore, app: AppNode) []const TermId {
        const s: usize = app.start;
        return self.kids.items[s .. s + app.len];
    }
    pub fn node(self: *const TermStore, id: TermId) Node {
        return self.nodes.items[id];
    }
};

fn containsAtom(xs: []const Atom, a: Atom) bool {
    for (xs) |x| {
        if (x == a) return true;
    }
    return false;
}

fn freeInto(store: *const TermStore, gpa: std.mem.Allocator, id: TermId, bound: *std.ArrayList(Atom), set: *std.AutoHashMapUnmanaged(Atom, void)) !void {
    switch (store.node(id)) {
        .atom => |a| {
            if (!containsAtom(bound.items, a)) try set.put(gpa, a, {});
        },
        .abs => |ab| {
            try bound.append(gpa, ab.binder);
            try freeInto(store, gpa, ab.body, bound, set);
            _ = bound.pop();
        },
        .app => |ap| {
            for (store.args(ap)) |arg| try freeInto(store, gpa, arg, bound, set);
        },
    }
}

pub fn freeVars(store: *const TermStore, gpa: std.mem.Allocator, id: TermId, set: *std.AutoHashMapUnmanaged(Atom, void)) !void {
    var bound: std.ArrayList(Atom) = .empty;
    defer bound.deinit(gpa);
    try freeInto(store, gpa, id, &bound, set);
}

pub fn isFresh(store: *const TermStore, gpa: std.mem.Allocator, a: Atom, id: TermId) !bool {
    var set: std.AutoHashMapUnmanaged(Atom, void) = .empty;
    defer set.deinit(gpa);
    try freeVars(store, gpa, id, &set);
    return set.get(a) == null;
}

const Env = struct {
    lr: std.AutoHashMapUnmanaged(Atom, Atom) = .empty,
    rl: std.AutoHashMapUnmanaged(Atom, Atom) = .empty,

    fn deinit(self: *Env, gpa: std.mem.Allocator) void {
        self.lr.deinit(gpa);
        self.rl.deinit(gpa);
    }
    fn restore(gpa: std.mem.Allocator, map: *std.AutoHashMapUnmanaged(Atom, Atom), key: Atom, old: ?Atom) !void {
        if (old) |v| try map.put(gpa, key, v) else _ = map.remove(key);
    }
};

fn alphaRec(store: *const TermStore, gpa: std.mem.Allocator, l: TermId, r: TermId, env: *Env) !bool {
    const ln = store.node(l);
    const rn = store.node(r);
    switch (ln) {
        .atom => |la| switch (rn) {
            .atom => |ra| {
                const lm = env.lr.get(la);
                const rm = env.rl.get(ra);
                if (lm) |x| {
                    if (x != ra) return false;
                    if (rm == null) return false;
                    return rm.? == la;
                }
                if (rm != null) return false;
                return la == ra;
            },
            else => return false,
        },
        .abs => |lab| switch (rn) {
            .abs => |rab| {
                const old_lr = env.lr.get(lab.binder);
                const old_rl = env.rl.get(rab.binder);
                try env.lr.put(gpa, lab.binder, rab.binder);
                try env.rl.put(gpa, rab.binder, lab.binder);
                const ok = try alphaRec(store, gpa, lab.body, rab.body, env);
                try Env.restore(gpa, &env.lr, lab.binder, old_lr);
                try Env.restore(gpa, &env.rl, rab.binder, old_rl);
                return ok;
            },
            else => return false,
        },
        .app => |lap| switch (rn) {
            .app => |rap| {
                if (!std.mem.eql(u8, lap.head, rap.head)) return false;
                const la = store.args(lap);
                const ra = store.args(rap);
                if (la.len != ra.len) return false;
                for (la, ra) |x, y| {
                    if (!try alphaRec(store, gpa, x, y, env)) return false;
                }
                return true;
            },
            else => return false,
        },
    }
}

pub fn alphaEq(store: *const TermStore, gpa: std.mem.Allocator, l: TermId, r: TermId) !bool {
    var env: Env = .{ .lr = .empty, .rl = .empty };
    defer env.deinit(gpa);
    return alphaRec(store, gpa, l, r, &env);
}

pub fn structuralEq(store: *const TermStore, l: TermId, r: TermId) bool {
    switch (store.node(l)) {
        .atom => |a| switch (store.node(r)) {
            .atom => |b| return a == b,
            else => return false,
        },
        .abs => |ab| switch (store.node(r)) {
            .abs => |rb| return ab.binder == rb.binder and structuralEq(store, ab.body, rb.body),
            else => return false,
        },
        .app => |ap| switch (store.node(r)) {
            .app => |rp| {
                if (!std.mem.eql(u8, ap.head, rp.head)) return false;
                const la = store.args(ap);
                const ra = store.args(rp);
                if (la.len != ra.len) return false;
                for (la, ra) |x, y| {
                    if (!structuralEq(store, x, y)) return false;
                }
                return true;
            },
            else => return false,
        },
    }
}

pub fn swapAtom(a: Atom, x: Atom, y: Atom) Atom {
    if (a == x) return y;
    if (a == y) return x;
    return a;
}

pub fn swap(store: *TermStore, gpa: std.mem.Allocator, id: TermId, x: Atom, y: Atom) !TermId {
    switch (store.node(id)) {
        .atom => |a| return store.addAtom(gpa, swapAtom(a, x, y)),
        .abs => |ab| {
            const body = try swap(store, gpa, ab.body, x, y);
            return store.addAbs(gpa, swapAtom(ab.binder, x, y), body);
        },
        .app => |ap| {
            var tmp: std.ArrayList(TermId) = .empty;
            defer tmp.deinit(gpa);
            var i: u32 = 0;
            while (i < ap.len) : (i += 1) {
                const arg = store.kids.items[@as(usize, ap.start) + i];
                try tmp.append(gpa, try swap(store, gpa, arg, x, y));
            }
            return store.addApp(gpa, ap.head, tmp.items);
        },
    }
}

pub const FreshSolver = struct {
    next_atom: Atom,

    pub fn init(first: Atom) FreshSolver {
        return .{ .next_atom = first };
    }
    pub fn freshFor(self: *FreshSolver, store: *const TermStore, gpa: std.mem.Allocator, term: TermId) !Atom {
        var set: std.AutoHashMapUnmanaged(Atom, void) = .empty;
        defer set.deinit(gpa);
        try freeVars(store, gpa, term, &set);
        while (true) {
            const c = self.next_atom;
            self.next_atom += 1;
            if (set.get(c) == null) return c;
        }
    }
    pub fn freshForMany(self: *FreshSolver, store: *const TermStore, gpa: std.mem.Allocator, terms: []const TermId) !Atom {
        var set: std.AutoHashMapUnmanaged(Atom, void) = .empty;
        defer set.deinit(gpa);
        for (terms) |t| try freeVars(store, gpa, t, &set);
        while (true) {
            const c = self.next_atom;
            self.next_atom += 1;
            if (set.get(c) == null) return c;
        }
    }
    pub fn solveFresh(store: *const TermStore, gpa: std.mem.Allocator, a: Atom, term: TermId) !bool {
        return isFresh(store, gpa, a, term);
    }
};

test "alpha equivalence renames bound binders" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const x = try s.addAtom(gpa, 1);
    const y = try s.addAtom(gpa, 2);
    const id1 = try s.addAbs(gpa, 1, x);
    const id2 = try s.addAbs(gpa, 2, y);
    try std.testing.expect(try alphaEq(&s, gpa, id1, id2));
    try std.testing.expect(structuralEq(&s, id1, id1));
    try std.testing.expect(!structuralEq(&s, id1, id2));
}

test "nested binders and non-capture" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a = try s.addAtom(gpa, 10);
    const b = try s.addAtom(gpa, 11);
    const c = try s.addAtom(gpa, 12);
    const t1 = try s.addAbs(gpa, 10, try s.addAbs(gpa, 11, a));
    const t2 = try s.addAbs(gpa, 11, try s.addAbs(gpa, 12, b));
    const t3 = try s.addAbs(gpa, 11, try s.addAbs(gpa, 12, c));
    try std.testing.expect(try alphaEq(&s, gpa, t1, t2));
    try std.testing.expect(!try alphaEq(&s, gpa, t1, t3));
    try std.testing.expect(structuralEq(&s, t2, t2));
}

test "free atoms must match exactly" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const x = try s.addAtom(gpa, 1);
    const z = try s.addAtom(gpa, 2);
    const y = try s.addAtom(gpa, 7);
    const w = try s.addAtom(gpa, 8);
    const t1 = try s.addAbs(gpa, 1, y);
    const t2 = try s.addAbs(gpa, 2, y);
    const t3 = try s.addAbs(gpa, 2, w);
    try std.testing.expect(try alphaEq(&s, gpa, t1, t2));
    try std.testing.expect(!try alphaEq(&s, gpa, t1, t3));
    try std.testing.expect(!try isFresh(&s, gpa, 7, t1));
    try std.testing.expect(try isFresh(&s, gpa, 9, t1));
    _ = x;
    _ = z;
}

test "application heads and arity are invariant" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const x = try s.addAtom(gpa, 1);
    const y = try s.addAtom(gpa, 2);
    const fxy = try s.addApp(gpa, "f", &[_]TermId{ x, y });
    const fxy2 = try s.addApp(gpa, "f", &[_]TermId{ x, y });
    const gxy = try s.addApp(gpa, "g", &[_]TermId{ x, y });
    const fx = try s.addApp(gpa, "f", &[_]TermId{x});
    try std.testing.expect(try alphaEq(&s, gpa, fxy, fxy2));
    try std.testing.expect(!try alphaEq(&s, gpa, fxy, gxy));
    try std.testing.expect(!try alphaEq(&s, gpa, fxy, fx));
}

test "swap is an involution" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const a3 = try s.addAtom(gpa, 3);
    const inner = try s.addApp(gpa, "f", &[_]TermId{ a2, a3 });
    const body = try s.addAbs(gpa, 2, inner);
    const t = try s.addApp(gpa, "pair", &[_]TermId{ a1, body });
    const u = try swap(&s, gpa, t, 1, 3);
    const v = try swap(&s, gpa, u, 1, 3);
    try std.testing.expect(structuralEq(&s, t, v));
    try std.testing.expect(!structuralEq(&s, t, u));
    try std.testing.expect(structuralEq(&s, u, u));
}

test "swap permutes bound binders too" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const t = try s.addAbs(gpa, 1, a1);
    const u = try swap(&s, gpa, t, 1, 2);
    const expected = try s.addAbs(gpa, 2, a2);
    try std.testing.expect(structuralEq(&s, u, expected));
    try std.testing.expect(try alphaEq(&s, gpa, t, u));
    try std.testing.expect(swapAtom(9, 1, 2) == 9);
}

test "freeVars respects binding scope" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const a3 = try s.addAtom(gpa, 3);
    const inner = try s.addApp(gpa, "f", &[_]TermId{ a1, a2 });
    const abs1 = try s.addAbs(gpa, 1, inner);
    const t = try s.addApp(gpa, "let", &[_]TermId{ abs1, a3 });
    var set: std.AutoHashMapUnmanaged(Atom, void) = .empty;
    defer set.deinit(gpa);
    try freeVars(&s, gpa, t, &set);
    try std.testing.expect(set.get(2) != null);
    try std.testing.expect(set.get(3) != null);
    try std.testing.expect(set.get(1) == null);
}

test "fresh solver chooses least avoiding atom" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a3 = try s.addAtom(gpa, 3);
    const a4 = try s.addAtom(gpa, 4);
    const t1 = try s.addApp(gpa, "f", &[_]TermId{ a1, a3 });
    var one = FreshSolver.init(1);
    var two = FreshSolver.init(1);
    var many = FreshSolver.init(1);
    try std.testing.expectEqual(@as(Atom, 2), try one.freshFor(&s, gpa, t1));
    try std.testing.expectEqual(@as(Atom, 2), try many.freshForMany(&s, gpa, &[_]TermId{ t1, a4 }));
    try std.testing.expect(try FreshSolver.solveFresh(&s, gpa, 2, t1));
    try std.testing.expect(!try FreshSolver.solveFresh(&s, gpa, 1, t1));
    try std.testing.expect(try FreshSolver.solveFresh(&s, gpa, 5, t1));
    try std.testing.expectEqual(@as(Atom, 2), try two.freshFor(&s, gpa, t1));
}

test "shadowing restores outer binder mapping" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const a3 = try s.addAtom(gpa, 3);
    const left_inner = try s.addAbs(gpa, 1, a1);
    const left = try s.addAbs(gpa, 1, try s.addApp(gpa, "f", &[_]TermId{ left_inner, a1 }));
    const right_inner = try s.addAbs(gpa, 3, a3);
    const right_ok = try s.addAbs(gpa, 2, try s.addApp(gpa, "f", &[_]TermId{ right_inner, a2 }));
    const right_bad = try s.addAbs(gpa, 2, try s.addApp(gpa, "f", &[_]TermId{ right_inner, a3 }));
    try std.testing.expect(try alphaEq(&s, gpa, left, right_ok));
    try std.testing.expect(!try alphaEq(&s, gpa, left, right_bad));
    try std.testing.expect(structuralEq(&s, left, left));
}

test "swap preserves free variables up to permutation" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const a3 = try s.addAtom(gpa, 3);
    const inner = try s.addApp(gpa, "h", &[_]TermId{ a2, a3 });
    const abs2 = try s.addAbs(gpa, 2, inner);
    const t = try s.addApp(gpa, "g", &[_]TermId{ a1, abs2 });
    const u = try swap(&s, gpa, t, 1, 3);
    var set_t: std.AutoHashMapUnmanaged(Atom, void) = .empty;
    defer set_t.deinit(gpa);
    var set_u: std.AutoHashMapUnmanaged(Atom, void) = .empty;
    defer set_u.deinit(gpa);
    try freeVars(&s, gpa, t, &set_t);
    try freeVars(&s, gpa, u, &set_u);
    try std.testing.expect(set_t.get(1) != null);
    try std.testing.expect(set_t.get(3) != null);
    try std.testing.expect(set_t.get(2) == null);
    try std.testing.expect(set_u.get(1) != null);
    try std.testing.expect(set_u.get(3) != null);
    try std.testing.expect(set_u.get(2) == null);
    try std.testing.expect(structuralEq(&s, t, try swap(&s, gpa, u, 1, 3)));
}

test "alphaEq rejects kind mismatches in both directions" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a = try s.addAtom(gpa, 1);
    const abs = try s.addAbs(gpa, 1, a);
    const app = try s.addApp(gpa, "f", &[_]TermId{a});
    try std.testing.expect(!try alphaEq(&s, gpa, a, abs));
    try std.testing.expect(!try alphaEq(&s, gpa, abs, a));
    try std.testing.expect(!try alphaEq(&s, gpa, app, abs));
    try std.testing.expect(!try alphaEq(&s, gpa, abs, app));
    try std.testing.expect(!try alphaEq(&s, gpa, a, app));
    try std.testing.expect(!try alphaEq(&s, gpa, app, a));
}

test "alphaEq rejects capture by the other binder" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a2 = try s.addAtom(gpa, 2);
    const left = try s.addAbs(gpa, 1, a2);
    const right = try s.addAbs(gpa, 2, a2);
    try std.testing.expect(!try alphaEq(&s, gpa, left, right));
    try std.testing.expect(!try alphaEq(&s, gpa, right, left));
}

test "alphaEq shadowing overwrites then restores binder mapping" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const a3 = try s.addAtom(gpa, 3);
    const left = try s.addAbs(gpa, 1, try s.addAbs(gpa, 1, a1));
    const right_ok = try s.addAbs(gpa, 2, try s.addAbs(gpa, 3, a3));
    const right_bad = try s.addAbs(gpa, 2, try s.addAbs(gpa, 3, a2));
    try std.testing.expect(try alphaEq(&s, gpa, left, right_ok));
    try std.testing.expect(!try alphaEq(&s, gpa, left, right_bad));
}

test "alphaEq argument order matters" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const f12 = try s.addApp(gpa, "f", &[_]TermId{ a1, a2 });
    const f21 = try s.addApp(gpa, "f", &[_]TermId{ a2, a1 });
    try std.testing.expect(!try alphaEq(&s, gpa, f12, f21));
    try std.testing.expect(try alphaEq(&s, gpa, f12, f12));
    try std.testing.expect(!structuralEq(&s, f12, f21));
}

test "freeVars reports exact cardinality and membership" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const a2b = try s.addAtom(gpa, 2);
    const inner = try s.addApp(gpa, "f", &[_]TermId{ a1, a2, a2b });
    const abs = try s.addAbs(gpa, 1, inner);
    var set: std.AutoHashMapUnmanaged(Atom, void) = .empty;
    defer set.deinit(gpa);
    try freeVars(&s, gpa, abs, &set);
    try std.testing.expect(set.count() == 1);
    try std.testing.expect(set.get(2) != null);
    try std.testing.expect(set.get(1) == null);
}

test "swapAtom covers identity and both swap branches" {
    try std.testing.expectEqual(@as(Atom, 7), swapAtom(7, 1, 2));
    try std.testing.expectEqual(@as(Atom, 2), swapAtom(1, 1, 2));
    try std.testing.expectEqual(@as(Atom, 1), swapAtom(2, 1, 2));
    try std.testing.expectEqual(@as(Atom, 5), swapAtom(5, 5, 5));
}

test "swap renames binder and free atoms consistently" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const inner = try s.addAbs(gpa, 1, a2);
    const t = try s.addApp(gpa, "g", &[_]TermId{ inner, a1 });
    const u = try swap(&s, gpa, t, 1, 2);
    const expected_inner = try s.addAbs(gpa, 2, a1);
    const expected = try s.addApp(gpa, "g", &[_]TermId{ expected_inner, a2 });
    try std.testing.expect(structuralEq(&s, u, expected));
    try std.testing.expect(!structuralEq(&s, u, t));
    try std.testing.expect(try alphaEq(&s, gpa, u, expected));
}

test "freshForMany skips atoms blocked across all terms" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const t1 = try s.addApp(gpa, "f", &[_]TermId{a1});
    const t2 = try s.addApp(gpa, "g", &[_]TermId{a2});
    var solver = FreshSolver.init(1);
    const f = try solver.freshForMany(&s, gpa, &[_]TermId{ t1, t2 });
    try std.testing.expectEqual(@as(Atom, 3), f);
    try std.testing.expectEqual(@as(Atom, 4), solver.next_atom);
    try std.testing.expect(try FreshSolver.solveFresh(&s, gpa, 3, t1));
}

test "isFresh treats bound binder as not free" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const t = try s.addAbs(gpa, 1, a1);
    try std.testing.expect(try isFresh(&s, gpa, 1, t));
    try std.testing.expect(try isFresh(&s, gpa, 2, t));
    try std.testing.expect(!try isFresh(&s, gpa, 1, a1));
}

test "structuralEq rejects cross-kind and binder-name differences" {
    const gpa = std.testing.allocator;
    var s: TermStore = .{};
    defer s.deinit(gpa);
    const a1 = try s.addAtom(gpa, 1);
    const a2 = try s.addAtom(gpa, 2);
    const abs1 = try s.addAbs(gpa, 1, a1);
    const abs2 = try s.addAbs(gpa, 2, a2);
    const app = try s.addApp(gpa, "f", &[_]TermId{a1});
    try std.testing.expect(!structuralEq(&s, abs1, abs2));
    try std.testing.expect(!structuralEq(&s, abs1, app));
    try std.testing.expect(!structuralEq(&s, app, abs1));
    try std.testing.expect(!structuralEq(&s, a1, app));
    try std.testing.expect(structuralEq(&s, a1, a1));
}
