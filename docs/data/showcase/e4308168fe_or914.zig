//! TOPIC: [compilers and languages] Moggi-Computational-Lambda-Calculus-Monadic-Translation
const std = @import("std");

pub const Term = union(enum) {
    var_: u32,
    lam: Lam,
    app: App,
    let_: Let,
    pair: Pair,
    add: Pair,
    fst: *Term,
    snd: *Term,
    int_: i64,
    bool_: bool,
    if_: If,
    raise: *Term,
    choice: *Choice,
    get_state: void,
    put_state: *Term,
    ret: *Term,
    bind: Bind,
    raise_m: void,
    choice_m: *Choice,
    get_m: void,
    put_m: *Term,
};
pub const Lam = struct { param: u32, body: *Term };
pub const App = struct { f: *Term, a: *Term };
pub const Let = struct { id: u32, val: *Term, body: *Term };
pub const Pair = struct { a: *Term, b: *Term };
pub const If = struct { cond: *Term, then_: *Term, else_: *Term };
pub const Choice = struct { a: *Term, b: *Term };
pub const Bind = struct { m: *Term, k: *Term };

pub const PairVal = struct { a: Value, b: Value };
pub const Closure = struct { param: u32, body: *Term, env: ?*EnvNode, target: bool };
pub const Value = union(enum) { int_: i64, bool_: bool, pair: *PairVal, closure: *Closure };
pub const EnvNode = struct { id: u32, val: Value, next: ?*EnvNode };
pub const Outcome = struct { val: Value, state: i64, failed: bool };
pub const EvalError = error{OutOfMemory};

fn mk(alloc: std.mem.Allocator, t: Term) !*Term {
    const p: *Term = try alloc.create(Term);
    p.* = t;
    return p;
}
fn intT(alloc: std.mem.Allocator, n: i64) !*Term {
    return mk(alloc, .{ .int_ = n });
}
fn boolT(alloc: std.mem.Allocator, b: bool) !*Term {
    return mk(alloc, .{ .bool_ = b });
}
fn varT(alloc: std.mem.Allocator, id: u32) !*Term {
    return mk(alloc, .{ .var_ = id });
}
fn lamT(alloc: std.mem.Allocator, p: u32, body: *Term) !*Term {
    return mk(alloc, .{ .lam = .{ .param = p, .body = body } });
}
fn appT(alloc: std.mem.Allocator, f: *Term, a: *Term) !*Term {
    return mk(alloc, .{ .app = .{ .f = f, .a = a } });
}
fn letT(alloc: std.mem.Allocator, id: u32, v: *Term, body: *Term) !*Term {
    return mk(alloc, .{ .let_ = .{ .id = id, .val = v, .body = body } });
}
fn pairT(alloc: std.mem.Allocator, a: *Term, b: *Term) !*Term {
    return mk(alloc, .{ .pair = .{ .a = a, .b = b } });
}
fn addT(alloc: std.mem.Allocator, a: *Term, b: *Term) !*Term {
    return mk(alloc, .{ .add = .{ .a = a, .b = b } });
}
fn ifT(alloc: std.mem.Allocator, c: *Term, t: *Term, e: *Term) !*Term {
    return mk(alloc, .{ .if_ = .{ .cond = c, .then_ = t, .else_ = e } });
}
fn choiceT(alloc: std.mem.Allocator, a: *Term, b: *Term) !*Term {
    const ch: *Choice = try alloc.create(Choice);
    ch.* = .{ .a = a, .b = b };
    return mk(alloc, .{ .choice = ch });
}
fn raiseT(alloc: std.mem.Allocator, a: *Term) !*Term {
    return mk(alloc, .{ .raise = a });
}
fn putT(alloc: std.mem.Allocator, a: *Term) !*Term {
    return mk(alloc, .{ .put_state = a });
}
fn getT(alloc: std.mem.Allocator) !*Term {
    return mk(alloc, .{ .get_state = {} });
}
fn fstT(alloc: std.mem.Allocator, a: *Term) !*Term {
    return mk(alloc, .{ .fst = a });
}
fn sndT(alloc: std.mem.Allocator, a: *Term) !*Term {
    return mk(alloc, .{ .snd = a });
}

fn pushEnv(alloc: std.mem.Allocator, id: u32, val: Value, next: ?*EnvNode) !*EnvNode {
    const n: *EnvNode = try alloc.create(EnvNode);
    n.* = .{ .id = id, .val = val, .next = next };
    return n;
}
fn lookup(env: ?*EnvNode, id: u32) ?Value {
    var cur: ?*EnvNode = env;
    while (cur) |node| {
        if (node.id == id) return node.val;
        cur = node.next;
    }
    return null;
}
fn dummy() Value {
    return .{ .int_ = 0 };
}
fn mkClosure(alloc: std.mem.Allocator, param: u32, body: *Term, env: ?*EnvNode, target: bool) !Value {
    const c: *Closure = try alloc.create(Closure);
    c.* = .{ .param = param, .body = body, .env = env, .target = target };
    return .{ .closure = c };
}
fn mkPairVal(alloc: std.mem.Allocator, a: Value, b: Value) !Value {
    const p: *PairVal = try alloc.create(PairVal);
    p.* = .{ .a = a, .b = b };
    return .{ .pair = p };
}
fn applyM(alloc: std.mem.Allocator, clo: *Closure, arg: Value, state: i64, out: *std.ArrayList(Outcome)) EvalError!void {
    const env2: ?*EnvNode = try pushEnv(alloc, clo.param, arg, clo.env);
    if (clo.target) {
        try evalM(alloc, clo.body, env2, state, out);
    } else {
        try evalS(alloc, clo.body, env2, state, out);
    }
}

// Pure evaluation: single value, no effects (except fallback closure application).
fn evalP(alloc: std.mem.Allocator, term: *Term, env: ?*EnvNode, out: *Value) EvalError!bool {
    switch (term.*) {
        .var_ => |id| {
            const v: ?Value = lookup(env, id);
            if (v) |val| {
                out.* = val;
                return true;
            }
            return false;
        },
        .int_ => |n| {
            out.* = .{ .int_ = n };
            return true;
        },
        .bool_ => |b| {
            out.* = .{ .bool_ = b };
            return true;
        },
        .lam => |l| {
            out.* = try mkClosure(alloc, l.param, l.body, env, true);
            return true;
        },
        .pair => |p| {
            var av: Value = dummy();
            var bv: Value = dummy();
            if (!try evalP(alloc, p.a, env, &av)) return false;
            if (!try evalP(alloc, p.b, env, &bv)) return false;
            out.* = try mkPairVal(alloc, av, bv);
            return true;
        },
        .add => |p| {
            var av: Value = dummy();
            var bv: Value = dummy();
            if (!try evalP(alloc, p.a, env, &av)) return false;
            if (!try evalP(alloc, p.b, env, &bv)) return false;
            if (av == .int_ and bv == .int_) {
                out.* = .{ .int_ = av.int_ + bv.int_ };
                return true;
            }
            return false;
        },
        .fst => |a| {
            var av: Value = dummy();
            if (!try evalP(alloc, a, env, &av)) return false;
            if (av == .pair) {
                out.* = av.pair.a;
                return true;
            }
            return false;
        },
        .snd => |a| {
            var av: Value = dummy();
            if (!try evalP(alloc, a, env, &av)) return false;
            if (av == .pair) {
                out.* = av.pair.b;
                return true;
            }
            return false;
        },
        .if_ => |c| {
            var cv: Value = dummy();
            if (!try evalP(alloc, c.cond, env, &cv)) return false;
            if (cv == .bool_) {
                if (cv.bool_) return evalP(alloc, c.then_, env, out);
                return evalP(alloc, c.else_, env, out);
            }
            return false;
        },
        .let_ => |l| {
            var vv: Value = dummy();
            if (!try evalP(alloc, l.val, env, &vv)) return false;
            const env2: ?*EnvNode = try pushEnv(alloc, l.id, vv, env);
            return evalP(alloc, l.body, env2, out);
        },
        .app => |ap| {
            var fv: Value = dummy();
            var av: Value = dummy();
            if (!try evalP(alloc, ap.f, env, &fv)) return false;
            if (!try evalP(alloc, ap.a, env, &av)) return false;
            if (fv == .closure) {
                var tmp: std.ArrayList(Outcome) = .empty;
                defer tmp.deinit(alloc);
                try applyM(alloc, fv.closure, av, 0, &tmp);
                if (tmp.items.len == 1 and !tmp.items[0].failed) {
                    out.* = tmp.items[0].val;
                    return true;
                }
            }
            return false;
        },
        else => return false,
    }
}

// Source (direct) call-by-value monadic semantics: state + nondeterminism + failure.
fn evalS(alloc: std.mem.Allocator, term: *Term, env: ?*EnvNode, state: i64, out: *std.ArrayList(Outcome)) EvalError!void {
    switch (term.*) {
        .var_ => |id| {
            const v: ?Value = lookup(env, id);
            if (v) |val| {
                try out.append(alloc, .{ .val = val, .state = state, .failed = false });
            } else {
                try out.append(alloc, .{ .val = dummy(), .state = state, .failed = true });
            }
        },
        .int_ => |n| try out.append(alloc, .{ .val = .{ .int_ = n }, .state = state, .failed = false }),
        .bool_ => |b| try out.append(alloc, .{ .val = .{ .bool_ = b }, .state = state, .failed = false }),
        .lam => |l| {
            const v: Value = try mkClosure(alloc, l.param, l.body, env, false);
            try out.append(alloc, .{ .val = v, .state = state, .failed = false });
        },
        .app => |ap| {
            var tf: std.ArrayList(Outcome) = .empty;
            defer tf.deinit(alloc);
            try evalS(alloc, ap.f, env, state, &tf);
            for (tf.items) |fo| {
                if (fo.failed) {
                    try out.append(alloc, fo);
                    continue;
                }
                if (fo.val != .closure) {
                    try out.append(alloc, .{ .val = dummy(), .state = fo.state, .failed = true });
                    continue;
                }
                var ta: std.ArrayList(Outcome) = .empty;
                defer ta.deinit(alloc);
                try evalS(alloc, ap.a, env, fo.state, &ta);
                for (ta.items) |ao| {
                    if (ao.failed) {
                        try out.append(alloc, ao);
                        continue;
                    }
                    try applyM(alloc, fo.val.closure, ao.val, ao.state, out);
                }
            }
        },
        .let_ => |l| {
            var tv: std.ArrayList(Outcome) = .empty;
            defer tv.deinit(alloc);
            try evalS(alloc, l.val, env, state, &tv);
            for (tv.items) |vo| {
                if (vo.failed) {
                    try out.append(alloc, vo);
                    continue;
                }
                const env2: ?*EnvNode = try pushEnv(alloc, l.id, vo.val, env);
                try evalS(alloc, l.body, env2, vo.state, out);
            }
        },
        .pair => |p| {
            var ta: std.ArrayList(Outcome) = .empty;
            defer ta.deinit(alloc);
            try evalS(alloc, p.a, env, state, &ta);
            for (ta.items) |ao| {
                if (ao.failed) {
                    try out.append(alloc, ao);
                    continue;
                }
                var tb: std.ArrayList(Outcome) = .empty;
                defer tb.deinit(alloc);
                try evalS(alloc, p.b, env, ao.state, &tb);
                for (tb.items) |bo| {
                    if (bo.failed) {
                        try out.append(alloc, bo);
                        continue;
                    }
                    const pv: Value = try mkPairVal(alloc, ao.val, bo.val);
                    try out.append(alloc, .{ .val = pv, .state = bo.state, .failed = false });
                }
            }
        },
        .add => |p| {
            var ta: std.ArrayList(Outcome) = .empty;
            defer ta.deinit(alloc);
            try evalS(alloc, p.a, env, state, &ta);
            for (ta.items) |ao| {
                if (ao.failed) {
                    try out.append(alloc, ao);
                    continue;
                }
                var tb: std.ArrayList(Outcome) = .empty;
                defer tb.deinit(alloc);
                try evalS(alloc, p.b, env, ao.state, &tb);
                for (tb.items) |bo| {
                    if (bo.failed or ao.val != .int_ or bo.val != .int_) {
                        try out.append(alloc, .{ .val = dummy(), .state = bo.state, .failed = true });
                        continue;
                    }
                    try out.append(alloc, .{ .val = .{ .int_ = ao.val.int_ + bo.val.int_ }, .state = bo.state, .failed = false });
                }
            }
        },
        .fst => |a| {
            var t1: std.ArrayList(Outcome) = .empty;
            defer t1.deinit(alloc);
            try evalS(alloc, a, env, state, &t1);
            for (t1.items) |o| {
                if (!o.failed and o.val == .pair) try out.append(alloc, .{ .val = o.val.pair.a, .state = o.state, .failed = false }) else try out.append(alloc, .{ .val = dummy(), .state = o.state, .failed = true });
            }
        },
        .snd => |a| {
            var t1: std.ArrayList(Outcome) = .empty;
            defer t1.deinit(alloc);
            try evalS(alloc, a, env, state, &t1);
            for (t1.items) |o| {
                if (!o.failed and o.val == .pair) try out.append(alloc, .{ .val = o.val.pair.b, .state = o.state, .failed = false }) else try out.append(alloc, .{ .val = dummy(), .state = o.state, .failed = true });
            }
        },
        .if_ => |c| {
            var tc: std.ArrayList(Outcome) = .empty;
            defer tc.deinit(alloc);
            try evalS(alloc, c.cond, env, state, &tc);
            for (tc.items) |co| {
                if (co.failed or co.val != .bool_) {
                    try out.append(alloc, .{ .val = dummy(), .state = co.state, .failed = true });
                    continue;
                }
                if (co.val.bool_) try evalS(alloc, c.then_, env, co.state, out) else try evalS(alloc, c.else_, env, co.state, out);
            }
        },
        .raise => |a| {
            var t1: std.ArrayList(Outcome) = .empty;
            defer t1.deinit(alloc);
            try evalS(alloc, a, env, state, &t1);
            for (t1.items) |o| try out.append(alloc, .{ .val = dummy(), .state = o.state, .failed = true });
            if (t1.items.len == 0) try out.append(alloc, .{ .val = dummy(), .state = state, .failed = true });
        },
        .choice => |ch| {
            try evalS(alloc, ch.a, env, state, out);
            try evalS(alloc, ch.b, env, state, out);
        },
        .get_state => try out.append(alloc, .{ .val = .{ .int_ = state }, .state = state, .failed = false }),
        .put_state => |a| {
            var t1: std.ArrayList(Outcome) = .empty;
            defer t1.deinit(alloc);
            try evalS(alloc, a, env, state, &t1);
            for (t1.items) |o| {
                if (!o.failed and o.val == .int_) try out.append(alloc, .{ .val = .{ .int_ = 0 }, .state = o.val.int_, .failed = false }) else try out.append(alloc, .{ .val = dummy(), .state = o.state, .failed = true });
            }
        },
        else => try out.append(alloc, .{ .val = dummy(), .state = state, .failed = true }),
    }
}

// Target (metalanguage) monadic semantics: ret / bind / primitive monadic ops.
fn evalM(alloc: std.mem.Allocator, term: *Term, env: ?*EnvNode, state: i64, out: *std.ArrayList(Outcome)) EvalError!void {
    switch (term.*) {
        .ret => |a| {
            var v: Value = dummy();
            const ok: bool = try evalP(alloc, a, env, &v);
            try out.append(alloc, .{ .val = v, .state = state, .failed = !ok });
        },
        .bind => |bd| {
            var tm: std.ArrayList(Outcome) = .empty;
            defer tm.deinit(alloc);
            try evalM(alloc, bd.m, env, state, &tm);
            var kv: Value = dummy();
            const kok: bool = try evalP(alloc, bd.k, env, &kv);
            for (tm.items) |mo| {
                if (mo.failed or !kok or kv != .closure) {
                    try out.append(alloc, .{ .val = dummy(), .state = mo.state, .failed = true });
                    continue;
                }
                try applyM(alloc, kv.closure, mo.val, mo.state, out);
            }
        },
        .raise_m => try out.append(alloc, .{ .val = dummy(), .state = state, .failed = true }),
        .choice_m => |ch| {
            try evalM(alloc, ch.a, env, state, out);
            try evalM(alloc, ch.b, env, state, out);
        },
        .get_m => try out.append(alloc, .{ .val = .{ .int_ = state }, .state = state, .failed = false }),
        .put_m => |a| {
            var v: Value = dummy();
            const ok: bool = try evalP(alloc, a, env, &v);
            if (ok and v == .int_) try out.append(alloc, .{ .val = .{ .int_ = 0 }, .state = v.int_, .failed = false }) else try out.append(alloc, .{ .val = dummy(), .state = state, .failed = true });
        },
        .lam => |l| {
            const v: Value = try mkClosure(alloc, l.param, l.body, env, true);
            try out.append(alloc, .{ .val = v, .state = state, .failed = false });
        },
        .if_ => |c| {
            var cv: Value = dummy();
            const ok: bool = try evalP(alloc, c.cond, env, &cv);
            if (ok and cv == .bool_) {
                if (cv.bool_) try evalM(alloc, c.then_, env, state, out) else try evalM(alloc, c.else_, env, state, out);
            } else try out.append(alloc, .{ .val = dummy(), .state = state, .failed = true });
        },
        .app => |ap| {
            var fv: Value = dummy();
            var av: Value = dummy();
            const okf: bool = try evalP(alloc, ap.f, env, &fv);
            const oka: bool = try evalP(alloc, ap.a, env, &av);
            if (okf and oka and fv == .closure) try applyM(alloc, fv.closure, av, state, out) else try out.append(alloc, .{ .val = dummy(), .state = state, .failed = true });
        },
        .fst, .snd, .pair, .add, .var_, .int_, .bool_ => {
            var v: Value = dummy();
            const ok: bool = try evalP(alloc, term, env, &v);
            try out.append(alloc, .{ .val = v, .state = state, .failed = !ok });
        },
        else => try out.append(alloc, .{ .val = dummy(), .state = state, .failed = true }),
    }
}

const Translator = struct {
    alloc: std.mem.Allocator,
    next: u32,
    fn fresh(self: *Translator) u32 {
        const id: u32 = self.next;
        self.next += 1;
        return id;
    }
    fn retOf(self: *Translator, a: *Term) EvalError!*Term {
        return mk(self.alloc, .{ .ret = a });
    }
    fn bindOf(self: *Translator, m: *Term, param: u32, body: *Term) EvalError!*Term {
        const k: *Term = try lamT(self.alloc, param, body);
        return mk(self.alloc, .{ .bind = .{ .m = m, .k = k } });
    }
    fn translate(self: *Translator, term: *Term) EvalError!*Term {
        switch (term.*) {
            .var_ => |id| return self.retOf(try varT(self.alloc, id)),
            .int_ => |n| return self.retOf(try intT(self.alloc, n)),
            .bool_ => |b| return self.retOf(try boolT(self.alloc, b)),
            .lam => |l| {
                const tb: *Term = try self.translate(l.body);
                const inner: *Term = try lamT(self.alloc, l.param, tb);
                return self.retOf(inner);
            },
            .app => |ap| {
                const tf: *Term = try self.translate(ap.f);
                const ta: *Term = try self.translate(ap.a);
                const ff: u32 = self.fresh();
                const aa: u32 = self.fresh();
                const appv: *Term = try appT(self.alloc, try varT(self.alloc, ff), try varT(self.alloc, aa));
                const inner: *Term = try self.bindOf(ta, aa, appv);
                return self.bindOf(tf, ff, inner);
            },
            .let_ => |l| {
                const tv: *Term = try self.translate(l.val);
                const tb: *Term = try self.translate(l.body);
                return self.bindOf(tv, l.id, tb);
            },
            .pair => |p| {
                const ta: *Term = try self.translate(p.a);
                const tb: *Term = try self.translate(p.b);
                const fa: u32 = self.fresh();
                const fb: u32 = self.fresh();
                const pure: *Term = try pairT(self.alloc, try varT(self.alloc, fa), try varT(self.alloc, fb));
                const r: *Term = try self.retOf(pure);
                const inner: *Term = try self.bindOf(tb, fb, r);
                return self.bindOf(ta, fa, inner);
            },
            .add => |p| {
                const ta: *Term = try self.translate(p.a);
                const tb: *Term = try self.translate(p.b);
                const fa: u32 = self.fresh();
                const fb: u32 = self.fresh();
                const pure: *Term = try addT(self.alloc, try varT(self.alloc, fa), try varT(self.alloc, fb));
                const r: *Term = try self.retOf(pure);
                const inner: *Term = try self.bindOf(tb, fb, r);
                return self.bindOf(ta, fa, inner);
            },
            .fst => |a| {
                const ta: *Term = try self.translate(a);
                const fp: u32 = self.fresh();
                const pure: *Term = try fstT(self.alloc, try varT(self.alloc, fp));
                return self.bindOf(ta, fp, try self.retOf(pure));
            },
            .snd => |a| {
                const ta: *Term = try self.translate(a);
                const fp: u32 = self.fresh();
                const pure: *Term = try sndT(self.alloc, try varT(self.alloc, fp));
                return self.bindOf(ta, fp, try self.retOf(pure));
            },
            .if_ => |c| {
                const tc: *Term = try self.translate(c.cond);
                const tt: *Term = try self.translate(c.then_);
                const te: *Term = try self.translate(c.else_);
                const fb: u32 = self.fresh();
                const pureIf: *Term = try ifT(self.alloc, try varT(self.alloc, fb), tt, te);
                return self.bindOf(tc, fb, pureIf);
            },
            .raise => |a| {
                const ta: *Term = try self.translate(a);
                const fr: u32 = self.fresh();
                const rm: *Term = try mk(self.alloc, .{ .raise_m = {} });
                return self.bindOf(ta, fr, rm);
            },
            .choice => |ch| {
                const ta: *Term = try self.translate(ch.a);
                const tb: *Term = try self.translate(ch.b);
                const cm: *Choice = try self.alloc.create(Choice);
                cm.* = .{ .a = ta, .b = tb };
                return mk(self.alloc, .{ .choice_m = cm });
            },
            .get_state => return mk(self.alloc, .{ .get_m = {} }),
            .put_state => |a| {
                const ta: *Term = try self.translate(a);
                const fp: u32 = self.fresh();
                const pm: *Term = try mk(self.alloc, .{ .put_m = try varT(self.alloc, fp) });
                return self.bindOf(ta, fp, pm);
            },
            else => return self.retOf(try intT(self.alloc, 0)),
        }
    }
};

fn translate(alloc: std.mem.Allocator, term: *Term) EvalError!*Term {
    var tr: Translator = .{ .alloc = alloc, .next = 1000 };
    return tr.translate(term);
}
fn valEq(a: Value, b: Value) bool {
    if (a == .int_ and b == .int_) return a.int_ == b.int_;
    if (a == .bool_ and b == .bool_) return a.bool_ == b.bool_;
    if (a == .pair and b == .pair) return valEq(a.pair.a, b.pair.a) and valEq(a.pair.b, b.pair.b);
    if (a == .closure and b == .closure) return true;
    return false;
}
fn expectEquivalent(alloc: std.mem.Allocator, prog: *Term, initState: i64) !void {
    var src: std.ArrayList(Outcome) = .empty;
    defer src.deinit(alloc);
    try evalS(alloc, prog, null, initState, &src);
    const tgt: *Term = try translate(alloc, prog);
    var dst: std.ArrayList(Outcome) = .empty;
    defer dst.deinit(alloc);
    try evalM(alloc, tgt, null, initState, &dst);
    try std.testing.expectEqual(src.items.len, dst.items.len);
    try std.testing.expect(src.items.len > 0);
    for (src.items, dst.items) |s, d| {
        try std.testing.expectEqual(s.failed, d.failed);
        try std.testing.expectEqual(s.state, d.state);
        try std.testing.expect(valEq(s.val, d.val));
    }
}
fn runSrc(alloc: std.mem.Allocator, prog: *Term, initState: i64, out: *std.ArrayList(Outcome)) !void {
    try evalS(alloc, prog, null, initState, out);
}

test "identity application pure" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const prog: *Term = try appT(a, try lamT(a, 1, try varT(a, 1)), try intT(a, 42));
    try expectEquivalent(a, prog, 0);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 0, &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqual(@as(i64, 42), out.items[0].val.int_);
    try std.testing.expect(!out.items[0].failed);
}
test "let pair fst snd" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const p: *Term = try pairT(a, try intT(a, 3), try intT(a, 4));
    const prog: *Term = try letT(a, 1, p, try addT(a, try fstT(a, try varT(a, 1)), try sndT(a, try varT(a, 1))));
    try expectEquivalent(a, prog, 7);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 7, &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqual(@as(i64, 7), out.items[0].val.int_);
    try std.testing.expectEqual(@as(i64, 7), out.items[0].state);
}
test "closure capture curried add" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const innerLam: *Term = try lamT(a, 2, try addT(a, try varT(a, 1), try varT(a, 2)));
    const outer: *Term = try lamT(a, 1, innerLam);
    const prog: *Term = try appT(a, try appT(a, outer, try intT(a, 30)), try intT(a, 12));
    try expectEquivalent(a, prog, 0);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 0, &out);
    try std.testing.expectEqual(@as(i64, 42), out.items[0].val.int_);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expect(!out.items[0].failed);
}
test "nondeterministic choice branches" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const prog: *Term = try addT(a, try choiceT(a, try intT(a, 1), try intT(a, 2)), try intT(a, 10));
    try expectEquivalent(a, prog, 0);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 0, &out);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqual(@as(i64, 11), out.items[0].val.int_);
    try std.testing.expectEqual(@as(i64, 12), out.items[1].val.int_);
}
test "raise failure propagation in choice" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const prog: *Term = try choiceT(a, try raiseT(a, try intT(a, 0)), try intT(a, 7));
    try expectEquivalent(a, prog, 5);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 5, &out);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expect(out.items[0].failed);
    try std.testing.expect(!out.items[1].failed);
    try std.testing.expectEqual(@as(i64, 7), out.items[1].val.int_);
}
test "state put then get" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const body: *Term = try addT(a, try getT(a), try intT(a, 1));
    const prog: *Term = try letT(a, 9, try putT(a, try intT(a, 41)), body);
    try expectEquivalent(a, prog, 0);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 0, &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqual(@as(i64, 42), out.items[0].val.int_);
    try std.testing.expectEqual(@as(i64, 41), out.items[0].state);
}
test "if branches flip on bool" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const progT: *Term = try ifT(a, try boolT(a, true), try intT(a, 1), try intT(a, 2));
    const progF: *Term = try ifT(a, try boolT(a, false), try intT(a, 1), try intT(a, 2));
    try expectEquivalent(a, progT, 3);
    try expectEquivalent(a, progF, 3);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, progT, 3, &out);
    try std.testing.expectEqual(@as(i64, 1), out.items[0].val.int_);
    var out2: std.ArrayList(Outcome) = .empty;
    defer out2.deinit(a);
    try runSrc(a, progF, 3, &out2);
    try std.testing.expectEqual(@as(i64, 2), out2.items[0].val.int_);
    try std.testing.expect(out.items[0].val.int_ != out2.items[0].val.int_);
}
test "choice with stateful branches order" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const b1: *Term = try letT(a, 9, try putT(a, try intT(a, 1)), try getT(a));
    const b2: *Term = try letT(a, 9, try putT(a, try intT(a, 2)), try getT(a));
    const prog: *Term = try choiceT(a, b1, b2);
    try expectEquivalent(a, prog, 99);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 99, &out);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqual(@as(i64, 1), out.items[0].val.int_);
    try std.testing.expectEqual(@as(i64, 2), out.items[1].state);
    try std.testing.expectEqual(@as(i64, 2), out.items[1].val.int_);
}
test "pair value roundtrip via fst snd" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const prog: *Term = try pairT(a, try boolT(a, true), try intT(a, 5));
    try expectEquivalent(a, prog, 0);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 0, &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expect(out.items[0].val == .pair);
    try std.testing.expect(out.items[0].val.pair.a.bool_);
    try std.testing.expectEqual(@as(i64, 5), out.items[0].val.pair.b.int_);
}
test "raise inside let discards continuation" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const prog: *Term = try letT(a, 1, try raiseT(a, try intT(a, 0)), try intT(a, 42));
    try expectEquivalent(a, prog, 8);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 8, &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expect(out.items[0].failed);
    try std.testing.expectEqual(@as(i64, 8), out.items[0].state);
}
test "get_state returns initial state" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const prog: *Term = try getT(a);
    try expectEquivalent(a, prog, 123);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 123, &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqual(@as(i64, 123), out.items[0].val.int_);
    try std.testing.expectEqual(@as(i64, 123), out.items[0].state);
}
test "put_state returns zero and updates state" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const prog: *Term = try putT(a, try intT(a, 77));
    try expectEquivalent(a, prog, 5);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 5, &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqual(@as(i64, 0), out.items[0].val.int_);
    try std.testing.expectEqual(@as(i64, 77), out.items[0].state);
    try std.testing.expect(!out.items[0].failed);
}
test "nested choice yields three outcomes in order" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const inner: *Term = try choiceT(a, try intT(a, 1), try intT(a, 2));
    const prog: *Term = try choiceT(a, inner, try intT(a, 3));
    try expectEquivalent(a, prog, 9);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 9, &out);
    try std.testing.expectEqual(@as(usize, 3), out.items.len);
    try std.testing.expectEqual(@as(i64, 1), out.items[0].val.int_);
    try std.testing.expectEqual(@as(i64, 2), out.items[1].val.int_);
    try std.testing.expectEqual(@as(i64, 3), out.items[2].val.int_);
}
test "raise in add second argument fails" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const prog: *Term = try addT(a, try intT(a, 10), try raiseT(a, try intT(a, 0)));
    try expectEquivalent(a, prog, 4);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 4, &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expect(out.items[0].failed);
    try std.testing.expectEqual(@as(i64, 4), out.items[0].state);
}
test "let shadowing picks innermost binding" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const inner: *Term = try letT(a, 1, try intT(a, 2), try varT(a, 1));
    const prog: *Term = try letT(a, 1, try intT(a, 1), inner);
    try expectEquivalent(a, prog, 0);
    var out: std.ArrayList(Outcome) = .empty;
    defer out.deinit(a);
    try runSrc(a, prog, 0, &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
    try std.testing.expectEqual(@as(i64, 2), out.items[0].val.int_);
    try std.testing.expect(!out.items[0].failed);
}
test "valEq bool discriminates true false" {
    const t: Value = .{ .bool_ = true };
    const f: Value = .{ .bool_ = false };
    const t2: Value = .{ .bool_ = true };
    const f2: Value = .{ .bool_ = false };
    try std.testing.expect(valEq(t, t2));
    try std.testing.expect(valEq(f, f2));
    try std.testing.expect(!valEq(t, f));
    try std.testing.expect(!valEq(f, t));
    try std.testing.expect(!valEq(t, Value{ .int_ = 1 }));
    try std.testing.expect(!valEq(Value{ .int_ = 0 }, f));
}
test "valEq pair compares both components recursively" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const p12: Value = try mkPairVal(a, .{ .int_ = 1 }, .{ .int_ = 2 });
    const p12b: Value = try mkPairVal(a, .{ .int_ = 1 }, .{ .int_ = 2 });
    const p13: Value = try mkPairVal(a, .{ .int_ = 1 }, .{ .int_ = 3 });
    const p92: Value = try mkPairVal(a, .{ .int_ = 9 }, .{ .int_ = 2 });
    const pBoolT: Value = try mkPairVal(a, .{ .bool_ = true }, .{ .int_ = 2 });
    const pBoolF: Value = try mkPairVal(a, .{ .bool_ = false }, .{ .int_ = 2 });
    const nested1: Value = try mkPairVal(a, p12, .{ .bool_ = true });
    const nested2: Value = try mkPairVal(a, p13, .{ .bool_ = true });
    const nested3: Value = try mkPairVal(a, p12b, .{ .bool_ = false });
    try std.testing.expect(valEq(p12, p12b));
    try std.testing.expect(!valEq(p12, p13));
    try std.testing.expect(!valEq(p12, p92));
    try std.testing.expect(!valEq(pBoolT, pBoolF));
    try std.testing.expect(valEq(pBoolT, pBoolT));
    try std.testing.expect(!valEq(nested1, nested2));
    try std.testing.expect(!valEq(nested1, nested3));
    try std.testing.expect(!valEq(p12, Value{ .int_ = 1 }));
    try std.testing.expect(!valEq(Value{ .bool_ = true }, p12));
}
test "valEq closure equals closure only" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a: std.mem.Allocator = arena.allocator();
    const body: *Term = try varT(a, 1);
    const c1: Value = try mkClosure(a, 1, body, null, false);
    const c2: Value = try mkClosure(a, 1, body, null, true);
    const c3: Value = try mkClosure(a, 7, body, null, false);
    try std.testing.expect(valEq(c1, c2));
    try std.testing.expect(valEq(c1, c3));
    try std.testing.expect(valEq(c2, c2));
    try std.testing.expect(!valEq(c1, Value{ .int_ = 0 }));
    try std.testing.expect(!valEq(Value{ .int_ = 0 }, c1));
    try std.testing.expect(!valEq(c1, Value{ .bool_ = true }));
    const p: Value = try mkPairVal(a, .{ .int_ = 1 }, .{ .int_ = 2 });
    try std.testing.expect(!valEq(c1, p));
    try std.testing.expect(!valEq(p, c1));
}
test "valEq int and cross-type mismatches" {
    try std.testing.expect(valEq(Value{ .int_ = 42 }, Value{ .int_ = 42 }));
    try std.testing.expect(!valEq(Value{ .int_ = 42 }, Value{ .int_ = -42 }));
    try std.testing.expect(!valEq(Value{ .int_ = 1 }, Value{ .bool_ = true }));
    try std.testing.expect(!valEq(Value{ .bool_ = false }, Value{ .int_ = 0 }));
}
