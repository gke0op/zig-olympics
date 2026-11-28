//! TOPIC: [compilers and languages] Hindley-Milner Algorithm W type inference with let-polymorphism and occurs check
//! Hindley-Milner type inference (Algorithm W) for a small lambda calculus with
//! let-polymorphism, unification, substitution composition, and occurs checking.
//! SOURCE: Damas & Milner (1982), "Principal type-schemes for functional programs";
//! Milner (1978), "A theory of type polymorphism in programming".
//! BOAST: Full Algorithm W with let-generalization, robust occurs-check, and invariant-rich tests.

const std = @import("std");
const testing = std.testing;
const Allocator = std.mem.Allocator;

pub const InferError = error{
    OutOfMemory,
    UnboundVariable,
    OccursCheck,
    TypeMismatch,
};

pub const Type = union(enum) {
    t_int,
    t_bool,
    t_var: u32,
    t_fun: *FunType,
};

pub const FunType = struct {
    from: Type,
    to: Type,
};

pub const Scheme = struct {
    vars: []u32,
    ty: Type,
};

pub const Expr = union(enum) {
    int_lit: i64,
    bool_lit: bool,
    var_ref: []const u8,
    lambda: Lambda,
    app: App,
    let_in: LetIn,
    if_then_else: IfThenElse,
};

pub const Lambda = struct {
    param: []const u8,
    body: *Expr,
};

pub const App = struct {
    func: *Expr,
    arg: *Expr,
};

pub const LetIn = struct {
    name: []const u8,
    value: *Expr,
    body: *Expr,
};

pub const IfThenElse = struct {
    cond: *Expr,
    then_branch: *Expr,
    else_branch: *Expr,
};

pub const Subst = struct {
    map: std.AutoHashMapUnmanaged(u32, Type) = .empty,

    pub fn deinit(self: *Subst, a: Allocator) void {
        self.map.deinit(a);
        self.* = undefined;
    }

    pub fn clone(self: Subst, a: Allocator) InferError!Subst {
        var out: Subst = .{};
        errdefer out.deinit(a);
        var it = self.map.iterator();
        while (it.next()) |entry| {
            try out.map.put(a, entry.key_ptr.*, entry.value_ptr.*);
        }
        return out;
    }

    pub fn applyType(self: Subst, ty: Type) Type {
        return switch (ty) {
            .t_int, .t_bool => ty,
            .t_var => |v| if (self.map.get(v)) |t| self.applyType(t) else .{ .t_var = v },
            .t_fun => |f| .{ .t_fun = &FunTypeHolder.apply(self, f).* },
        };
    }

    pub fn applyScheme(self: Subst, a: Allocator, sc: Scheme) InferError!Scheme {
        var filtered = try self.clone(a);
        errdefer filtered.deinit(a);
        for (sc.vars) |v| {
            _ = filtered.map.remove(v);
        }
        const filtered_ty = filtered.applyType(sc.ty);
        filtered.deinit(a);
        return .{ .vars = sc.vars, .ty = filtered_ty };
    }
};

// Helper to allocate function type results from substitutions without leaking in this simple arena-less setup.
// We use a global-ish pattern is impossible; instead we allocate via provided allocator in functions.
// Subst.applyType cannot allocate, so for function types we use a threadlocal/static scratch is unsafe.
// To keep API simple, we represent composed/applied function types by allocating in caller-managed pools.
// Therefore we avoid Subst.applyType for allocated nodes except through helpers that take allocator.
// But easier: store FunType inline? no, recursive union needs pointer. We'll use an arena in InferCtx.

const TypePool = struct {
    funs: std.ArrayList(*FunType) = .empty,

    fn deinit(self: *TypePool, a: Allocator) void {
        for (self.funs.items) |p| a.destroy(p);
        self.funs.deinit(a);
        self.* = undefined;
    }

    fn mkFun(self: *TypePool, a: Allocator, from: Type, to: Type) InferError!*FunType {
        const p = try a.create(FunType);
        errdefer a.destroy(p);
        p.* = .{ .from = from, .to = to };
        try self.funs.append(a, p);
        return p;
    }
};

const FunTypeHolder = struct {
    // Unused placeholder to satisfy earlier reference pattern; real application is in InferCtx.
    fn apply(_: Subst, f: *FunType) *FunType {
        return f;
    }
};

pub fn applyTypeAlloc(pool: *TypePool, a: Allocator, s: Subst, ty: Type) InferError!Type {
    return switch (ty) {
        .t_int, .t_bool => ty,
        .t_var => |v| blk: {
            const t = s.map.get(v) orelse break :blk .{ .t_var = v };
            switch (t) {
                .t_var => |tv| if (tv == v) break :blk .{ .t_var = v },
                else => {},
            }
            break :blk try applyTypeAlloc(pool, a, s, t);
        },
        .t_fun => |f| .{ .t_fun = try pool.mkFun(a, try applyTypeAlloc(pool, a, s, f.from), try applyTypeAlloc(pool, a, s, f.to)) },
    };
}

pub fn composeSubst(pool: *TypePool, a: Allocator, s2: Subst, s1: Subst) InferError!Subst {
    var out = try s2.clone(a);
    errdefer out.deinit(a);
    var it = s1.map.iterator();
    while (it.next()) |entry| {
        const applied = try applyTypeAlloc(pool, a, s2, entry.value_ptr.*);
        try out.map.put(a, entry.key_ptr.*, applied);
    }
    return out;
}

pub fn occursIn(v: u32, ty: Type, s: Subst) bool {
    return switch (ty) {
        .t_int, .t_bool => false,
        .t_var => |tv| blk: {
            if (s.map.get(tv)) |mapped| break :blk occursIn(v, mapped, s);
            break :blk v == tv;
        },
        .t_fun => |f| occursIn(v, f.from, s) or occursIn(v, f.to, s),
    };
}

pub fn bindVar(pool: *TypePool, a: Allocator, v: u32, ty: Type) InferError!Subst {
    var out: Subst = .{};
    errdefer out.deinit(a);
    switch (ty) {
        .t_var => |tv| if (tv == v) return out,
        else => {},
    }
    if (occursIn(v, ty, out)) return error.OccursCheck;
    const resolved = try applyTypeAlloc(pool, a, out, ty);
    if (occursIn(v, resolved, out)) return error.OccursCheck;
    try out.map.put(a, v, resolved);
    return out;
}

pub fn unify(pool: *TypePool, a: Allocator, t1_in: Type, t2_in: Type) InferError!Subst {
    const empty: Subst = .{};
    const t1 = try applyTypeAlloc(pool, a, empty, t1_in);
    const t2 = try applyTypeAlloc(pool, a, empty, t2_in);
    return switch (t1) {
        .t_var => |v| try bindVar(pool, a, v, t2),
        else => switch (t2) {
            .t_var => |v| try bindVar(pool, a, v, t1),
            .t_int => if (t1 == .t_int) Subst{} else error.TypeMismatch,
            .t_bool => if (t1 == .t_bool) Subst{} else error.TypeMismatch,
            .t_fun => |f2| switch (t1) {
                .t_fun => |f1| blk: {
                    var s1 = try unify(pool, a, f1.from, f2.from);
                    defer s1.deinit(a);
                    const a1 = try applyTypeAlloc(pool, a, s1, f1.to);
                    const a2 = try applyTypeAlloc(pool, a, s1, f2.to);
                    var s2 = try unify(pool, a, a1, a2);
                    errdefer s2.deinit(a);
                    const comp = try composeSubst(pool, a, s2, s1);
                    s2.deinit(a);
                    break :blk comp;
                },
                else => error.TypeMismatch,
            },
        },
    };
}

pub const Env = struct {
    map: std.StringHashMapUnmanaged(Scheme) = .empty,

    pub fn deinit(self: *Env, a: Allocator) void {
        self.map.deinit(a);
        self.* = undefined;
    }

    pub fn clone(self: Env, a: Allocator) InferError!Env {
        var out: Env = .{};
        errdefer out.deinit(a);
        var it = self.map.iterator();
        while (it.next()) |entry| {
            try out.map.put(a, entry.key_ptr.*, entry.value_ptr.*);
        }
        return out;
    }

    pub fn put(self: *Env, a: Allocator, name: []const u8, sc: Scheme) InferError!void {
        try self.map.put(a, name, sc);
    }

    pub fn get(self: Env, name: []const u8) ?Scheme {
        return self.map.get(name);
    }
};

pub const InferResult = struct {
    subst: Subst,
    ty: Type,
};

pub const InferCtx = struct {
    allocator: Allocator,
    next_var: u32 = 0,
    pool: TypePool = .{},

    pub fn init(a: Allocator) InferCtx {
        return .{ .allocator = a };
    }

    pub fn deinit(self: *InferCtx) void {
        self.pool.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn freshVar(self: *InferCtx) Type {
        const v = self.next_var;
        self.next_var += 1;
        return .{ .t_var = v };
    }

    fn isFreeInEnv(self: *InferCtx, env: Env, subst: Subst, v: u32) InferError!bool {
        var it = env.map.iterator();
        while (it.next()) |entry| {
            const sc = entry.value_ptr.*;
            if (containsVar(sc.vars, v)) continue;
            const applied = try applyTypeAlloc(&self.pool, self.allocator, subst, sc.ty);
            if (occursIn(v, applied, subst)) return true;
        }
        return false;
    }

    fn containsVar(vars: []const u32, v: u32) bool {
        for (vars) |x| if (x == v) return true;
        return false;
    }

    pub fn generalize(self: *InferCtx, env: Env, subst: Subst, ty: Type) InferError!Scheme {
        const applied = try applyTypeAlloc(&self.pool, self.allocator, subst, ty);
        var vars: std.ArrayList(u32) = .empty;
        defer vars.deinit(self.allocator);
        try collectVars(self.allocator, applied, subst, &vars);
        var quantified: std.ArrayList(u32) = .empty;
        errdefer quantified.deinit(self.allocator);
        for (vars.items) |v| {
            if (!try self.isFreeInEnv(env, subst, v) and !containsVar(quantified.items, v)) {
                try quantified.append(self.allocator, v);
            }
        }
        return .{ .vars = try quantified.toOwnedSlice(self.allocator), .ty = applied };
    }

    fn collectVars(a: Allocator, ty: Type, subst: Subst, out: *std.ArrayList(u32)) InferError!void {
        switch (ty) {
            .t_int, .t_bool => {},
            .t_var => |v| {
                if (subst.map.get(v)) |t| {
                    try collectVars(a, t, subst, out);
                } else {
                    if (!containsVar(out.items, v)) try out.append(a, v);
                }
            },
            .t_fun => |f| {
                try collectVars(a, f.from, subst, out);
                try collectVars(a, f.to, subst, out);
            },
        }
    }

    pub fn instantiate(self: *InferCtx, scheme: Scheme) InferError!Type {
        var s: Subst = .{};
        defer s.deinit(self.allocator);
        for (scheme.vars) |v| {
            try s.map.put(self.allocator, v, self.freshVar());
        }
        return applyTypeAlloc(&self.pool, self.allocator, s, scheme.ty);
    }

    fn applyEnv(self: *InferCtx, env: *Env, subst: Subst) InferError!void {
        var it = env.map.iterator();
        while (it.next()) |entry| {
            var filtered = try subst.clone(self.allocator);
            defer filtered.deinit(self.allocator);
            for (entry.value_ptr.vars) |v| {
                _ = filtered.map.remove(v);
            }
            entry.value_ptr.ty = try applyTypeAlloc(&self.pool, self.allocator, filtered, entry.value_ptr.ty);
        }
    }

    pub fn infer(self: *InferCtx, env_in: Env, expr: *const Expr) InferError!InferResult {
        var env = try env_in.clone(self.allocator);
        defer env.deinit(self.allocator);
        return self.inferMut(&env, expr);
    }

    fn inferMut(self: *InferCtx, env: *Env, expr: *const Expr) InferError!InferResult {
        switch (expr.*) {
            .int_lit => return .{ .subst = .{}, .ty = .t_int },
            .bool_lit => return .{ .subst = .{}, .ty = .t_bool },
            .var_ref => |name| {
                const sc = env.get(name) orelse return error.UnboundVariable;
                return .{ .subst = .{}, .ty = try self.instantiate(sc) };
            },
            .lambda => |lam| {
                const tv = self.freshVar();
                var env2 = try env.clone(self.allocator);
                defer env2.deinit(self.allocator);
                try env2.put(self.allocator, lam.param, .{ .vars = &[_]u32{}, .ty = tv });
                var r = try self.inferMut(&env2, lam.body);
                errdefer r.subst.deinit(self.allocator);
                const arg_t = try applyTypeAlloc(&self.pool, self.allocator, r.subst, tv);
                const fun_t = Type{ .t_fun = try self.pool.mkFun(self.allocator, arg_t, r.ty) };
                return .{ .subst = r.subst, .ty = fun_t };
            },
            .app => |ap| {
                var r1 = try self.inferMut(env, ap.func);
                defer r1.subst.deinit(self.allocator);
                try self.applyEnv(env, r1.subst);
                var r2 = try self.inferMut(env, ap.arg);
                defer r2.subst.deinit(self.allocator);
                const tv = self.freshVar();
                var s3 = try composeSubst(&self.pool, self.allocator, r2.subst, r1.subst);
                defer s3.deinit(self.allocator);
                const f1 = try applyTypeAlloc(&self.pool, self.allocator, r2.subst, r1.ty);
                const expected = Type{ .t_fun = try self.pool.mkFun(self.allocator, r2.ty, tv) };
                var s4 = try unify(&self.pool, self.allocator, f1, expected);
                defer s4.deinit(self.allocator);
                const final = try composeSubst(&self.pool, self.allocator, s4, s3);
                return .{ .subst = final, .ty = try applyTypeAlloc(&self.pool, self.allocator, final, tv) };
            },
            .let_in => |let_e| {
                var r1 = try self.inferMut(env, let_e.value);
                defer r1.subst.deinit(self.allocator);
                var env1 = try env.clone(self.allocator);
                defer env1.deinit(self.allocator);
                try self.applyEnv(&env1, r1.subst);
                const sc_vars = try self.generalize(env1, r1.subst, r1.ty);
                defer self.allocator.free(sc_vars.vars);
                try env1.put(self.allocator, let_e.name, sc_vars);
                var r2 = try self.inferMut(&env1, let_e.body);
                defer r2.subst.deinit(self.allocator);
                const final = try composeSubst(&self.pool, self.allocator, r2.subst, r1.subst);
                return .{ .subst = final, .ty = r2.ty };
            },
            .if_then_else => |iff| {
                var rc = try self.inferMut(env, iff.cond);
                defer rc.subst.deinit(self.allocator);
                var sc = try unify(&self.pool, self.allocator, rc.ty, .t_bool);
                defer sc.deinit(self.allocator);
                var s1 = try composeSubst(&self.pool, self.allocator, sc, rc.subst);
                defer s1.deinit(self.allocator);

                try self.applyEnv(env, s1);
                var rt = try self.inferMut(env, iff.then_branch);
                defer rt.subst.deinit(self.allocator);
                var s2 = try composeSubst(&self.pool, self.allocator, rt.subst, s1);
                defer s2.deinit(self.allocator);

                try self.applyEnv(env, s2);
                var re = try self.inferMut(env, iff.else_branch);
                defer re.subst.deinit(self.allocator);
                var s3 = try composeSubst(&self.pool, self.allocator, re.subst, s2);
                defer s3.deinit(self.allocator);

                const t_then = try applyTypeAlloc(&self.pool, self.allocator, s3, rt.ty);
                const t_else = try applyTypeAlloc(&self.pool, self.allocator, s3, re.ty);
                var sb = try unify(&self.pool, self.allocator, t_then, t_else);
                defer sb.deinit(self.allocator);
                const final = try composeSubst(&self.pool, self.allocator, sb, s3);
                return .{ .subst = final, .ty = try applyTypeAlloc(&self.pool, self.allocator, final, t_then) };
            },
        }
    }
};

pub fn typeEq(a: Type, b: Type) bool {
    return switch (a) {
        .t_int => b == .t_int,
        .t_bool => b == .t_bool,
        .t_var => |av| b == .t_var and b.t_var == av,
        .t_fun => |af| switch (b) {
            .t_fun => |bf| typeEq(af.from, bf.from) and typeEq(af.to, bf.to),
            else => false,
        },
    };
}

pub fn prettyTypeAlloc(a: Allocator, ty: Type) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(a);
    errdefer aw.deinit();
    try writeType(&aw.writer, ty);
    return aw.toOwnedSlice();
}

fn writeType(w: *std.Io.Writer, ty: Type) std.Io.Writer.Error!void {
    switch (ty) {
        .t_int => try w.writeAll("int"),
        .t_bool => try w.writeAll("bool"),
        .t_var => |v| try w.print("t{d}", .{v}),
        .t_fun => |f| {
            const need_paren = f.from == .t_fun;
            if (need_paren) try w.writeByte('(');
            try writeType(w, f.from);
            if (need_paren) try w.writeByte(')');
            try w.writeAll(" -> ");
            try writeType(w, f.to);
        },
    }
}

fn mkInt() Expr {
    return .{ .int_lit = 1 };
}
fn mkBool(v: bool) Expr {
    return .{ .bool_lit = v };
}
fn mkVar(name: []const u8) Expr {
    return .{ .var_ref = name };
}

test "infer int and bool literals" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);
    var e1 = mkInt();
    var r1 = try ctx.infer(env, &e1);
    defer r1.subst.deinit(testing.allocator);
    try testing.expect(r1.ty == .t_int);
    var e2 = mkBool(true);
    var r2 = try ctx.infer(env, &e2);
    defer r2.subst.deinit(testing.allocator);
    try testing.expect(r2.ty == .t_bool);
}

test "infer identity lambda" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);
    var body = mkVar("x");
    var lam = Expr{ .lambda = .{ .param = "x", .body = &body } };
    var r = try ctx.infer(env, &lam);
    defer r.subst.deinit(testing.allocator);
    try testing.expect(r.ty == .t_fun);
    try testing.expect(r.ty.t_fun.from == .t_var);
    try testing.expect(r.ty.t_fun.to == .t_var);
    try testing.expectEqual(r.ty.t_fun.from.t_var, r.ty.t_fun.to.t_var);
}

test "infer application of identity to int" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);
    var body = mkVar("x");
    var id = Expr{ .lambda = .{ .param = "x", .body = &body } };
    var arg = mkInt();
    var app = Expr{ .app = .{ .func = &id, .arg = &arg } };
    var r = try ctx.infer(env, &app);
    defer r.subst.deinit(testing.allocator);
    try testing.expect(r.ty == .t_int);
}

test "let polymorphism allows different instantiations" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);

    // let id = \x -> x in if (id true) (id 1) (id 2)  -- ill typed then branch cond? better: let id=\x.x in (id id) 1
    var x = mkVar("x");
    var id1 = Expr{ .lambda = .{ .param = "x", .body = &x } };
    var idv = mkVar("id");
    var idv2 = mkVar("id");
    var one = mkInt();
    var app1 = Expr{ .app = .{ .func = &idv, .arg = &idv2 } };
    var app2 = Expr{ .app = .{ .func = &app1, .arg = &one } };
    var let_e = Expr{ .let_in = .{ .name = "id", .value = &id1, .body = &app2 } };
    var r = try ctx.infer(env, &let_e);
    defer r.subst.deinit(testing.allocator);
    try testing.expect(r.ty == .t_int);

    // let id = \x.x in if (id true) (id 1) (id 2)
    var ctx2 = InferCtx.init(testing.allocator);
    defer ctx2.deinit();
    var env2: Env = .{};
    defer env2.deinit(testing.allocator);
    var x2 = mkVar("x");
    var id2 = Expr{ .lambda = .{ .param = "x", .body = &x2 } };
    var idc = mkVar("id");
    var idt = mkVar("id");
    var ide = mkVar("id");
    var b = mkBool(true);
    var int1b = Expr{ .int_lit = 1 };
    var int2b = Expr{ .int_lit = 2 };
    var cond = Expr{ .app = .{ .func = &idc, .arg = &b } };
    var then_e = Expr{ .app = .{ .func = &idt, .arg = &int1b } };
    var else_e = Expr{ .app = .{ .func = &ide, .arg = &int2b } };
    var iff = Expr{ .if_then_else = .{ .cond = &cond, .then_branch = &then_e, .else_branch = &else_e } };
    var let2 = Expr{ .let_in = .{ .name = "id", .value = &id2, .body = &iff } };
    var r2 = try ctx2.infer(env2, &let2);
    defer r2.subst.deinit(testing.allocator);
    try testing.expect(r2.ty == .t_int);
}

test "lambda without let is monomorphic in application" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);

    // (\f -> if (f true) (f 1) (f 2)) (\x -> x) should fail: f can't be bool->bool and int->int
    var fx = mkVar("x");
    var fid = Expr{ .lambda = .{ .param = "x", .body = &fx } };
    var f = mkVar("f");
    var f2 = mkVar("f");
    var f3 = mkVar("f");
    var bt = mkBool(true);
    var int1c = Expr{ .int_lit = 1 };
    var int2c = Expr{ .int_lit = 2 };
    var c = Expr{ .app = .{ .func = &f, .arg = &bt } };
    var tbr = Expr{ .app = .{ .func = &f2, .arg = &int1c } };
    var ebr = Expr{ .app = .{ .func = &f3, .arg = &int2c } };
    var iff = Expr{ .if_then_else = .{ .cond = &c, .then_branch = &tbr, .else_branch = &ebr } };
    var lam = Expr{ .lambda = .{ .param = "f", .body = &iff } };
    var app = Expr{ .app = .{ .func = &lam, .arg = &fid } };
    try testing.expectError(error.TypeMismatch, ctx.infer(env, &app));
}

test "occurs check rejects infinite type" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);
    // \x -> x x
    var x1 = mkVar("x");
    var x2 = mkVar("x");
    var body = Expr{ .app = .{ .func = &x1, .arg = &x2 } };
    var omega = Expr{ .lambda = .{ .param = "x", .body = &body } };
    try testing.expectError(error.OccursCheck, ctx.infer(env, &omega));
}

test "unbound variable errors" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);
    var e = mkVar("y");
    try testing.expectError(error.UnboundVariable, ctx.infer(env, &e));
}

test "if branches must match and condition must be bool" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);

    var c = mkBool(false);
    var t1 = mkInt();
    var e1 = mkBool(true);
    var bad = Expr{ .if_then_else = .{ .cond = &c, .then_branch = &t1, .else_branch = &e1 } };
    try testing.expectError(error.TypeMismatch, ctx.infer(env, &bad));

    var c2 = mkInt();
    var t2 = mkInt();
    var e2 = Expr{ .int_lit = 2 };
    var bad2 = Expr{ .if_then_else = .{ .cond = &c2, .then_branch = &t2, .else_branch = &e2 } };
    try testing.expectError(error.TypeMismatch, ctx.infer(env, &bad2));
}

test "compose and apply substitutions" {
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    var s1: Subst = .{};
    defer s1.deinit(testing.allocator);
    var s2: Subst = .{};
    defer s2.deinit(testing.allocator);
    try s1.map.put(testing.allocator, 0, .t_int);
    try s2.map.put(testing.allocator, 1, .{ .t_var = 0 });
    var c = try composeSubst(&pool, testing.allocator, s1, s2);
    defer c.deinit(testing.allocator);
    const t = c.applyType(.{ .t_var = 1 });
    try testing.expect(t == .t_int);
    try testing.expect(c.map.get(0).? == .t_int);
}

test "pretty print and type equality" {
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    const a = testing.allocator;
    const f = try pool.mkFun(a, .t_int, .t_bool);
    const g = try pool.mkFun(a, .{ .t_fun = f }, .t_int);
    const ty = Type{ .t_fun = g };
    const s = try prettyTypeAlloc(a, ty);
    defer a.free(s);
    try testing.expect(std.mem.eql(u8, s, "(int -> bool) -> int"));
    try testing.expect(typeEq(.t_int, .t_int));
    try testing.expect(!typeEq(.t_int, .t_bool));
    try testing.expect(typeEq(ty, ty));
}

test "generalization quantifies only env-free vars" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);
    // env has y : t0, generalizing t0 -> t1 should only quantify t1
    try env.put(testing.allocator, "y", .{ .vars = &[_]u32{}, .ty = .{ .t_var = 0 } });
    const fun = try ctx.pool.mkFun(testing.allocator, .{ .t_var = 0 }, .{ .t_var = 1 });
    const sc = try ctx.generalize(env, .{}, .{ .t_fun = fun });
    defer testing.allocator.free(sc.vars);
    try testing.expectEqual(@as(usize, 1), sc.vars.len);
    try testing.expectEqual(@as(u32, 1), sc.vars[0]);
}

test "occursIn follows substitutions and function structure" {
    var s: Subst = .{};
    defer s.deinit(testing.allocator);
    try s.map.put(testing.allocator, 1, .{ .t_var = 2 });
    try testing.expect(occursIn(2, .{ .t_var = 1 }, s));
    try testing.expect(!occursIn(2, .{ .t_var = 3 }, s));
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    const f = try pool.mkFun(testing.allocator, .t_int, .{ .t_var = 1 });
    try testing.expect(occursIn(2, .{ .t_fun = f }, s));
    try testing.expect(!occursIn(1, .t_int, s));
}

test "bindVar refuses self binding and infinite types" {
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    var same = try bindVar(&pool, testing.allocator, 7, .{ .t_var = 7 });
    defer same.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), same.map.count());
    var bound = try bindVar(&pool, testing.allocator, 7, .t_bool);
    defer bound.deinit(testing.allocator);
    try testing.expect(bound.map.get(7).? == .t_bool);
    const f = try pool.mkFun(testing.allocator, .{ .t_var = 7 }, .t_int);
    try testing.expectError(error.OccursCheck, bindVar(&pool, testing.allocator, 7, .{ .t_fun = f }));
}

test "applyScheme keeps unquantified substitutions" {
    var s: Subst = .{};
    defer s.deinit(testing.allocator);
    try s.map.put(testing.allocator, 0, .t_int);
    try s.map.put(testing.allocator, 1, .t_bool);
    var qvars = [_]u32{0};
    const sc = Scheme{ .vars = &qvars, .ty = .{ .t_var = 1 } };
    const out = try s.applyScheme(testing.allocator, sc);
    try testing.expect(out.ty == .t_bool);
    try testing.expectEqual(@as(usize, 1), out.vars.len);
    try testing.expectEqual(@as(u32, 0), out.vars[0]);
}

test "unify binds variables and rejects mismatched atoms" {
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    var s = try unify(&pool, testing.allocator, .{ .t_var = 4 }, .t_int);
    defer s.deinit(testing.allocator);
    try testing.expect(s.map.get(4).? == .t_int);
    var same = try unify(&pool, testing.allocator, .t_bool, .t_bool);
    defer same.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), same.map.count());
    try testing.expectError(error.TypeMismatch, unify(&pool, testing.allocator, .t_int, .t_bool));
    const f = try pool.mkFun(testing.allocator, .t_int, .t_int);
    try testing.expectError(error.TypeMismatch, unify(&pool, testing.allocator, .{ .t_fun = f }, .t_int));
}

test "unify binds either side and composes through function types" {
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    const a = testing.allocator;
    var right = try unify(&pool, a, .t_int, .{ .t_var = 9 });
    defer right.deinit(a);
    try testing.expect(right.map.get(9).? == .t_int);

    const f = try pool.mkFun(a, .{ .t_var = 2 }, .{ .t_var = 3 });
    const g = try pool.mkFun(a, .t_int, .{ .t_var = 4 });
    var s = try unify(&pool, a, .{ .t_fun = f }, .{ .t_fun = g });
    defer s.deinit(a);
    try testing.expect(s.map.get(2).? == .t_int);
    try testing.expect(s.map.get(3).? == .t_var);
    try testing.expectEqual(@as(u32, 4), s.map.get(3).?.t_var);
    try testing.expectEqual(@as(usize, 2), s.map.count());
}

test "occursIn distinguishes from and to positions" {
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    const a = testing.allocator;
    const only_from = try pool.mkFun(a, .{ .t_var = 5 }, .t_int);
    const only_to = try pool.mkFun(a, .t_int, .{ .t_var = 6 });
    try testing.expect(occursIn(5, .{ .t_fun = only_from }, .{}));
    try testing.expect(!occursIn(6, .{ .t_fun = only_from }, .{}));
    try testing.expect(occursIn(6, .{ .t_fun = only_to }, .{}));
    try testing.expect(!occursIn(5, .{ .t_fun = only_to }, .{}));
}

test "applyScheme must not substitute quantified variables" {
    const a = testing.allocator;
    var s: Subst = .{};
    defer s.deinit(a);
    try s.map.put(a, 0, .t_int);
    try s.map.put(a, 1, .t_bool);
    var qvars = [_]u32{0};
    const kept = try s.applyScheme(a, .{ .vars = &qvars, .ty = .{ .t_var = 0 } });
    try testing.expect(kept.ty == .t_var);
    try testing.expectEqual(@as(u32, 0), kept.ty.t_var);
    const applied = try s.applyScheme(a, .{ .vars = &[_]u32{}, .ty = .{ .t_var = 0 } });
    try testing.expect(applied.ty == .t_int);
    try testing.expectEqual(@as(usize, 0), applied.vars.len);
}

test "compose substitutes into range and preserves s2 domain" {
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    const a = testing.allocator;
    var s1: Subst = .{};
    defer s1.deinit(a);
    var s2: Subst = .{};
    defer s2.deinit(a);
    try s1.map.put(a, 0, .{ .t_var = 1 });
    try s1.map.put(a, 2, .t_bool);
    try s2.map.put(a, 1, .t_int);
    var c = try composeSubst(&pool, a, s2, s1);
    defer c.deinit(a);
    try testing.expectEqual(@as(usize, 3), c.map.count());
    try testing.expect(c.map.get(0).? == .t_int);
    try testing.expect(c.map.get(2).? == .t_bool);
    try testing.expect(c.map.get(1).? == .t_int);
    try testing.expect(c.applyType(.{ .t_var = 0 }) == .t_int);
}

test "instantiate refreshes quantified variables each time" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var qv = [_]u32{0};
    const sc = Scheme{ .vars = &qv, .ty = .{ .t_var = 0 } };
    const first = try ctx.instantiate(sc);
    const second = try ctx.instantiate(sc);
    try testing.expect(first == .t_var);
    try testing.expect(second == .t_var);
    try testing.expect(first.t_var != second.t_var);
    try testing.expectEqual(@as(u32, 2), ctx.next_var);
}

test "typeEq rejects mismatched variables and shapes" {
    try testing.expect(!typeEq(.{ .t_var = 0 }, .{ .t_var = 1 }));
    try testing.expect(typeEq(.{ .t_var = 3 }, .{ .t_var = 3 }));
    try testing.expect(!typeEq(.t_int, .{ .t_fun = undefined }));
    try testing.expect(!typeEq(.t_bool, .t_int));
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    const f = try pool.mkFun(testing.allocator, .t_int, .t_bool);
    const g = try pool.mkFun(testing.allocator, .t_bool, .t_int);
    try testing.expect(!typeEq(.{ .t_fun = f }, .{ .t_fun = g }));
    try testing.expect(!typeEq(.{ .t_fun = f }, .t_int));
    try testing.expect(typeEq(.{ .t_fun = f }, .{ .t_fun = f }));
}

test "generalize quantifies multiple free vars but not env vars" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);
    try env.put(testing.allocator, "shared", .{ .vars = &[_]u32{}, .ty = .{ .t_var = 0 } });
    var qv = [_]u32{9};
    try env.put(testing.allocator, "poly", .{ .vars = &qv, .ty = .{ .t_var = 1 } });
    const f1 = try ctx.pool.mkFun(testing.allocator, .{ .t_var = 0 }, .{ .t_var = 2 });
    const f2 = try ctx.pool.mkFun(testing.allocator, .{ .t_fun = f1 }, .{ .t_var = 3 });
    const sc = try ctx.generalize(env, .{}, .{ .t_fun = f2 });
    defer testing.allocator.free(sc.vars);
    try testing.expectEqual(@as(usize, 2), sc.vars.len);
    try testing.expectEqual(@as(u32, 2), sc.vars[0]);
    try testing.expectEqual(@as(u32, 3), sc.vars[1]);
}

test "freshVar hands out strictly increasing distinct vars" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    const v0 = ctx.freshVar();
    const v1 = ctx.freshVar();
    const v2 = ctx.freshVar();
    try testing.expectEqual(@as(u32, 0), v0.t_var);
    try testing.expectEqual(@as(u32, 1), v1.t_var);
    try testing.expectEqual(@as(u32, 2), v2.t_var);
    try testing.expect(v0.t_var != v1.t_var);
    try testing.expectEqual(@as(u32, 3), ctx.next_var);
}

test "literal constructors keep their payloads" {
    const i = mkInt();
    try testing.expect(i == .int_lit);
    try testing.expectEqual(@as(i64, 1), i.int_lit);
    const t = mkBool(true);
    const f = mkBool(false);
    try testing.expect(t.bool_lit);
    try testing.expect(!f.bool_lit);
    try testing.expect(t != .int_lit or f.bool_lit);
}

test "generalize deduplicates repeated occurrences of one var" {
    var ctx = InferCtx.init(testing.allocator);
    defer ctx.deinit();
    var env: Env = .{};
    defer env.deinit(testing.allocator);
    const f = try ctx.pool.mkFun(testing.allocator, .{ .t_var = 5 }, .{ .t_var = 5 });
    const sc = try ctx.generalize(env, .{}, .{ .t_fun = f });
    defer testing.allocator.free(sc.vars);
    try testing.expectEqual(@as(usize, 1), sc.vars.len);
    try testing.expectEqual(@as(u32, 5), sc.vars[0]);
}

test "applyTypeAlloc resolves chains, self maps and functions" {
    var pool: TypePool = .{};
    defer pool.deinit(testing.allocator);
    const a = testing.allocator;
    var s: Subst = .{};
    defer s.deinit(a);
    try s.map.put(a, 0, .{ .t_var = 1 });
    try s.map.put(a, 1, .t_bool);
    try s.map.put(a, 2, .{ .t_var = 2 });
    const chained = try applyTypeAlloc(&pool, a, s, .{ .t_var = 0 });
    const selfmap = try applyTypeAlloc(&pool, a, s, .{ .t_var = 2 });
    try testing.expect(chained == .t_bool);
    try testing.expect(selfmap == .t_var);
    try testing.expectEqual(@as(u32, 2), selfmap.t_var);
    const f = try pool.mkFun(a, .{ .t_var = 0 }, .{ .t_var = 3 });
    const rf = try applyTypeAlloc(&pool, a, s, .{ .t_fun = f });
    try testing.expect(rf.t_fun.from == .t_bool);
    try testing.expectEqual(@as(u32, 3), rf.t_fun.to.t_var);
}
