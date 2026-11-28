//! TOPIC: symbolic and abstract math - Symbolic differentiation + CSE straight-line codegen
//! SOURCE: standard calculus rules; Aho-Ullman code generation / CSE.
//! BOAST: Closed-form symbolic derivatives with constant folding and structural CSE over straight-line IR.
const std = @import("std");
const testing = std.testing;

pub const Expr = union(enum) {
    const_: f64,
    var_: usize,
    add: struct { a: *Expr, b: *Expr },
    sub: struct { a: *Expr, b: *Expr },
    mul: struct { a: *Expr, b: *Expr },
    div: struct { a: *Expr, b: *Expr },
    neg: *Expr,
    pow: struct { base: *Expr, exp: *Expr },
    sin: *Expr,
    cos: *Expr,
    exp_: *Expr,
    log_: *Expr,

    pub fn deinit(self: *Expr, alloc: std.mem.Allocator) void {
        switch (self.*) {
            .const_, .var_ => {},
            .add => |p| {
                p.a.deinit(alloc);
                p.b.deinit(alloc);
            },
            .sub => |p| {
                p.a.deinit(alloc);
                p.b.deinit(alloc);
            },
            .mul => |p| {
                p.a.deinit(alloc);
                p.b.deinit(alloc);
            },
            .div => |p| {
                p.a.deinit(alloc);
                p.b.deinit(alloc);
            },
            .neg, .sin, .cos, .exp_, .log_ => |p| p.deinit(alloc),
            .pow => |p| {
                p.base.deinit(alloc);
                p.exp.deinit(alloc);
            },
        }
        alloc.destroy(self);
    }

    pub fn clone(self: *const Expr, alloc: std.mem.Allocator) std.mem.Allocator.Error!*Expr {
        const e = try alloc.create(Expr);
        switch (self.*) {
            .const_ => |v| e.* = .{ .const_ = v },
            .var_ => |i| e.* = .{ .var_ = i },
            .add => |p| e.* = .{ .add = .{ .a = try p.a.clone(alloc), .b = try p.b.clone(alloc) } },
            .sub => |p| e.* = .{ .sub = .{ .a = try p.a.clone(alloc), .b = try p.b.clone(alloc) } },
            .mul => |p| e.* = .{ .mul = .{ .a = try p.a.clone(alloc), .b = try p.b.clone(alloc) } },
            .div => |p| e.* = .{ .div = .{ .a = try p.a.clone(alloc), .b = try p.b.clone(alloc) } },
            .neg => |p| e.* = .{ .neg = try p.clone(alloc) },
            .pow => |p| e.* = .{ .pow = .{ .base = try p.base.clone(alloc), .exp = try p.exp.clone(alloc) } },
            .sin => |p| e.* = .{ .sin = try p.clone(alloc) },
            .cos => |p| e.* = .{ .cos = try p.clone(alloc) },
            .exp_ => |p| e.* = .{ .exp_ = try p.clone(alloc) },
            .log_ => |p| e.* = .{ .log_ = try p.clone(alloc) },
        }
        return e;
    }

    pub fn eval(self: *const Expr, vars: []const f64) f64 {
        return switch (self.*) {
            .const_ => |v| v,
            .var_ => |i| if (i < vars.len) vars[i] else 0.0,
            .add => |p| p.a.eval(vars) + p.b.eval(vars),
            .sub => |p| p.a.eval(vars) - p.b.eval(vars),
            .mul => |p| p.a.eval(vars) * p.b.eval(vars),
            .div => |p| p.a.eval(vars) / p.b.eval(vars),
            .neg => |p| -p.eval(vars),
            .pow => |p| std.math.pow(f64, p.base.eval(vars), p.exp.eval(vars)),
            .sin => |p| std.math.sin(p.eval(vars)),
            .cos => |p| std.math.cos(p.eval(vars)),
            .exp_ => |p| std.math.exp(p.eval(vars)),
            .log_ => |p| std.math.log(f64, std.math.e, p.eval(vars)),
        };
    }

    pub fn diff(self: *const Expr, alloc: std.mem.Allocator, v: usize) std.mem.Allocator.Error!*Expr {
        switch (self.*) {
            .const_ => {
                const z = try alloc.create(Expr);
                z.* = .{ .const_ = 0.0 };
                return z;
            },
            .var_ => |i| {
                const z = try alloc.create(Expr);
                z.* = .{ .const_ = if (i == v) 1.0 else 0.0 };
                return z;
            },
            .add => |p| {
                const da = try p.a.diff(alloc, v);
                const db = try p.b.diff(alloc, v);
                const r = try alloc.create(Expr);
                r.* = .{ .add = .{ .a = da, .b = db } };
                return r;
            },
            .sub => |p| {
                const da = try p.a.diff(alloc, v);
                const db = try p.b.diff(alloc, v);
                const r = try alloc.create(Expr);
                r.* = .{ .sub = .{ .a = da, .b = db } };
                return r;
            },
            .mul => |p| {
                // f*g' + f'*g
                const fa = try p.a.clone(alloc);
                const gb = try p.b.diff(alloc, v);
                const t1 = try alloc.create(Expr);
                t1.* = .{ .mul = .{ .a = fa, .b = gb } };
                const fb = try p.b.clone(alloc);
                const ga = try p.a.diff(alloc, v);
                const t2 = try alloc.create(Expr);
                t2.* = .{ .mul = .{ .a = ga, .b = fb } };
                const r = try alloc.create(Expr);
                r.* = .{ .add = .{ .a = t1, .b = t2 } };
                return r;
            },
            .div => |p| {
                // (f'g - fg')/g^2
                const ga = try p.a.diff(alloc, v);
                const gb = try p.b.clone(alloc);
                const t1 = try alloc.create(Expr);
                t1.* = .{ .mul = .{ .a = ga, .b = gb } };
                const fa = try p.a.clone(alloc);
                const gb2 = try p.b.diff(alloc, v);
                const t2 = try alloc.create(Expr);
                t2.* = .{ .mul = .{ .a = fa, .b = gb2 } };
                const num = try alloc.create(Expr);
                num.* = .{ .sub = .{ .a = t1, .b = t2 } };
                const g2 = try alloc.create(Expr);
                g2.* = .{ .pow = .{ .base = try p.b.clone(alloc), .exp = blk: {
                    const two = try alloc.create(Expr);
                    two.* = .{ .const_ = 2.0 };
                    break :blk two;
                } } };
                const r = try alloc.create(Expr);
                r.* = .{ .div = .{ .a = num, .b = g2 } };
                return r;
            },
            .neg => |p| {
                const d = try p.diff(alloc, v);
                const r = try alloc.create(Expr);
                r.* = .{ .neg = d };
                return r;
            },
            .pow => |pp| {
                // u^v * (v' ln u + v u'/u)
                const u = pp.base;
                const vv = pp.exp;
                const du = try u.diff(alloc, v);
                const dv = try vv.diff(alloc, v);
                const ln_u = try alloc.create(Expr);
                ln_u.* = .{ .log_ = try u.clone(alloc) };
                const term1 = try alloc.create(Expr);
                term1.* = .{ .mul = .{ .a = dv, .b = ln_u } };
                const du_clone = try du.clone(alloc);
                const u_clone = try u.clone(alloc);
                const ratio = try alloc.create(Expr);
                ratio.* = .{ .div = .{ .a = du_clone, .b = u_clone } };
                const term2 = try alloc.create(Expr);
                term2.* = .{ .mul = .{ .a = try vv.clone(alloc), .b = ratio } };
                const bracket = try alloc.create(Expr);
                bracket.* = .{ .add = .{ .a = term1, .b = term2 } };
                const powu = try alloc.create(Expr);
                powu.* = .{ .pow = .{ .base = try u.clone(alloc), .exp = try vv.clone(alloc) } };
                const r = try alloc.create(Expr);
                r.* = .{ .mul = .{ .a = powu, .b = bracket } };
                return r;
            },
            .sin => |p| {
                const d = try p.diff(alloc, v);
                const c = try alloc.create(Expr);
                c.* = .{ .cos = try p.clone(alloc) };
                const r = try alloc.create(Expr);
                r.* = .{ .mul = .{ .a = c, .b = d } };
                return r;
            },
            .cos => |p| {
                const d = try p.diff(alloc, v);
                const s = try alloc.create(Expr);
                s.* = .{ .sin = try p.clone(alloc) };
                const negs = try alloc.create(Expr);
                negs.* = .{ .neg = s };
                const r = try alloc.create(Expr);
                r.* = .{ .mul = .{ .a = negs, .b = d } };
                return r;
            },
            .exp_ => |p| {
                const d = try p.diff(alloc, v);
                const e = try alloc.create(Expr);
                e.* = .{ .exp_ = try p.clone(alloc) };
                const r = try alloc.create(Expr);
                r.* = .{ .mul = .{ .a = e, .b = d } };
                return r;
            },
            .log_ => |p| {
                const d = try p.diff(alloc, v);
                const r = try alloc.create(Expr);
                r.* = .{ .div = .{ .a = d, .b = try p.clone(alloc) } };
                return r;
            },
        }
    }

    pub fn simplify(self: *const Expr, alloc: std.mem.Allocator) std.mem.Allocator.Error!*Expr {
        switch (self.*) {
            .const_ => |v| {
                const e = try alloc.create(Expr);
                e.* = .{ .const_ = v };
                return e;
            },
            .var_ => |i| {
                const e = try alloc.create(Expr);
                e.* = .{ .var_ = i };
                return e;
            },
            .add => |p| {
                const a = try p.a.simplify(alloc);
                const b = try p.b.simplify(alloc);
                if (a.* == .const_ and b.* == .const_) {
                    const v = a.const_ + b.const_;
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                if (a.* == .const_ and a.const_ == 0.0) {
                    return b;
                }
                if (b.* == .const_ and b.const_ == 0.0) {
                    return a;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .add = .{ .a = a, .b = b } };
                return e;
            },
            .sub => |p| {
                const a = try p.a.simplify(alloc);
                const b = try p.b.simplify(alloc);
                if (a.* == .const_ and b.* == .const_) {
                    const v = a.const_ - b.const_;
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                if (b.* == .const_ and b.const_ == 0.0) {
                    return a;
                }
                // a - a => 0
                if (exprEql(a, b)) {
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = 0.0 };
                    return e;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .sub = .{ .a = a, .b = b } };
                return e;
            },
            .mul => |p| {
                const a = try p.a.simplify(alloc);
                const b = try p.b.simplify(alloc);
                if (a.* == .const_ and b.* == .const_) {
                    const v = a.const_ * b.const_;
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                if ((a.* == .const_ and a.const_ == 0.0) or (b.* == .const_ and b.const_ == 0.0)) {
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = 0.0 };
                    return e;
                }
                if (a.* == .const_ and a.const_ == 1.0) {
                    return b;
                }
                if (b.* == .const_ and b.const_ == 1.0) {
                    return a;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .mul = .{ .a = a, .b = b } };
                return e;
            },
            .div => |p| {
                const a = try p.a.simplify(alloc);
                const b = try p.b.simplify(alloc);
                if (a.* == .const_ and b.* == .const_) {
                    const v = a.const_ / b.const_;
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                if (b.* == .const_ and b.const_ == 1.0) {
                    return a;
                }
                if (a.* == .const_ and a.const_ == 0.0) {
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = 0.0 };
                    return e;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .div = .{ .a = a, .b = b } };
                return e;
            },
            .neg => |p| {
                const a = try p.simplify(alloc);
                if (a.* == .const_) {
                    const v = -a.const_;
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                if (a.* == .neg) {
                    const inner = a.neg;
                    const r = try inner.clone(alloc);
                    return r;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .neg = a };
                return e;
            },
            .pow => |pp| {
                const base = try pp.base.simplify(alloc);
                const expo = try pp.exp.simplify(alloc);
                if (base.* == .const_ and expo.* == .const_) {
                    const v = std.math.pow(f64, base.const_, expo.const_);
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                if (expo.* == .const_ and expo.const_ == 0.0) {
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = 1.0 };
                    return e;
                }
                if (expo.* == .const_ and expo.const_ == 1.0) {
                    return base;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .pow = .{ .base = base, .exp = expo } };
                return e;
            },
            .sin => |p| {
                const a = try p.simplify(alloc);
                if (a.* == .const_) {
                    const v = std.math.sin(a.const_);
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .sin = a };
                return e;
            },
            .cos => |p| {
                const a = try p.simplify(alloc);
                if (a.* == .const_) {
                    const v = std.math.cos(a.const_);
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .cos = a };
                return e;
            },
            .exp_ => |p| {
                const a = try p.simplify(alloc);
                if (a.* == .const_) {
                    const v = std.math.exp(a.const_);
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .exp_ = a };
                return e;
            },
            .log_ => |p| {
                const a = try p.simplify(alloc);
                if (a.* == .const_) {
                    const v = std.math.log(f64, std.math.e, a.const_);
                    const e = try alloc.create(Expr);
                    e.* = .{ .const_ = v };
                    return e;
                }
                const e = try alloc.create(Expr);
                e.* = .{ .log_ = a };
                return e;
            },
        }
    }
};

pub fn exprEql(a: *const Expr, b: *const Expr) bool {
    return switch (a.*) {
        .const_ => |va| b.* == .const_ and b.const_ == va,
        .var_ => |ia| b.* == .var_ and b.var_ == ia,
        .add => |pa| b.* == .add and exprEql(pa.a, b.add.a) and exprEql(pa.b, b.add.b),
        .sub => |pa| b.* == .sub and exprEql(pa.a, b.sub.a) and exprEql(pa.b, b.sub.b),
        .mul => |pa| b.* == .mul and exprEql(pa.a, b.mul.a) and exprEql(pa.b, b.mul.b),
        .div => |pa| b.* == .div and exprEql(pa.a, b.div.a) and exprEql(pa.b, b.div.b),
        .neg => |pa| b.* == .neg and exprEql(pa, b.neg),
        .pow => |pa| b.* == .pow and exprEql(pa.base, b.pow.base) and exprEql(pa.exp, b.pow.exp),
        .sin => |pa| b.* == .sin and exprEql(pa, b.sin),
        .cos => |pa| b.* == .cos and exprEql(pa, b.cos),
        .exp_ => |pa| b.* == .exp_ and exprEql(pa, b.exp_),
        .log_ => |pa| b.* == .log_ and exprEql(pa, b.log_),
    };
}

// ---------- straight-line codegen ----------
pub const Op = enum { const_, var_, add, sub, mul, div, neg, pow, sin, cos, exp_, log_ };

pub const Instr = struct {
    result: usize,
    op: Op,
    value: f64 = 0.0,
    var_index: usize = 0,
    a: ?usize = null,
    b: ?usize = null,

    pub fn eql(self: Instr, other: Instr) bool {
        if (self.op != other.op) return false;
        if (self.value != other.value) return false;
        if (self.var_index != other.var_index) return false;
        if (self.a != other.a) return false;
        if (self.b != other.b) return false;
        return true;
    }
};

pub const Codegen = struct {
    alloc: std.mem.Allocator,
    instrs: std.ArrayList(Instr),

    pub fn init(alloc: std.mem.Allocator) Codegen {
        return .{ .alloc = alloc, .instrs = .empty };
    }
    pub fn deinit(self: *Codegen) void {
        self.instrs.deinit(self.alloc);
    }

    fn findInstr(self: *const Codegen, cand: Instr) ?usize {
        for (self.instrs.items, 0..) |it, i| {
            if (it.eql(cand)) return i;
        }
        return null;
    }

    pub fn gen(self: *Codegen, e: *const Expr) std.mem.Allocator.Error!usize {
        switch (e.*) {
            .const_ => |v| {
                const cand = Instr{ .result = 0, .op = .const_, .value = v };
                if (self.findInstr(cand)) |i| return i;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .var_ => |i| {
                const cand = Instr{ .result = 0, .op = .var_, .var_index = i };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .add => |p| {
                const la = try self.gen(p.a);
                const lb = try self.gen(p.b);
                const cand = Instr{ .result = 0, .op = .add, .a = la, .b = lb };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .sub => |p| {
                const la = try self.gen(p.a);
                const lb = try self.gen(p.b);
                const cand = Instr{ .result = 0, .op = .sub, .a = la, .b = lb };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .mul => |p| {
                const la = try self.gen(p.a);
                const lb = try self.gen(p.b);
                const cand = Instr{ .result = 0, .op = .mul, .a = la, .b = lb };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .div => |p| {
                const la = try self.gen(p.a);
                const lb = try self.gen(p.b);
                const cand = Instr{ .result = 0, .op = .div, .a = la, .b = lb };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .neg => |p| {
                const la = try self.gen(p);
                const cand = Instr{ .result = 0, .op = .neg, .a = la };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .pow => |pp| {
                const lb = try self.gen(pp.base);
                const le = try self.gen(pp.exp);
                const cand = Instr{ .result = 0, .op = .pow, .a = lb, .b = le };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .sin => |p| {
                const la = try self.gen(p);
                const cand = Instr{ .result = 0, .op = .sin, .a = la };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .cos => |p| {
                const la = try self.gen(p);
                const cand = Instr{ .result = 0, .op = .cos, .a = la };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .exp_ => |p| {
                const la = try self.gen(p);
                const cand = Instr{ .result = 0, .op = .exp_, .a = la };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
            .log_ => |p| {
                const la = try self.gen(p);
                const cand = Instr{ .result = 0, .op = .log_, .a = la };
                if (self.findInstr(cand)) |j| return j;
                const idx = self.instrs.items.len;
                var instr = cand;
                instr.result = idx;
                try self.instrs.append(self.alloc, instr);
                return idx;
            },
        }
    }

    pub fn eval(self: *const Codegen, final_idx: usize, vars: []const f64) f64 {
        var vals = self.alloc.alloc(f64, self.instrs.items.len) catch return 0.0;
        defer self.alloc.free(vals);
        for (self.instrs.items, 0..) |ins, i| {
            vals[i] = switch (ins.op) {
                .const_ => ins.value,
                .var_ => if (ins.var_index < vars.len) vars[ins.var_index] else 0.0,
                .add => vals[ins.a.?] + vals[ins.b.?],
                .sub => vals[ins.a.?] - vals[ins.b.?],
                .mul => vals[ins.a.?] * vals[ins.b.?],
                .div => vals[ins.a.?] / vals[ins.b.?],
                .neg => -vals[ins.a.?],
                .pow => std.math.pow(f64, vals[ins.a.?], vals[ins.b.?]),
                .sin => std.math.sin(vals[ins.a.?]),
                .cos => std.math.cos(vals[ins.a.?]),
                .exp_ => std.math.exp(vals[ins.a.?]),
                .log_ => std.math.log(f64, std.math.e, vals[ins.a.?]),
            };
        }
        if (final_idx < vals.len) return vals[final_idx];
        return 0.0;
    }
};

// ---------- tests ----------
test "diff polynomial known value" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // f = x^2 + 3x + 2, x=var0
    const x = try alloc.create(Expr);
    x.* = .{ .var_ = 0 };
    const x2 = try alloc.create(Expr);
    x2.* = .{ .pow = .{ .base = try x.clone(alloc), .exp = blk: {
        const two = try alloc.create(Expr);
        two.* = .{ .const_ = 2.0 };
        break :blk two;
    } } };
    const three = try alloc.create(Expr);
    three.* = .{ .const_ = 3.0 };
    const term = try alloc.create(Expr);
    term.* = .{ .mul = .{ .a = try three.clone(alloc), .b = try x.clone(alloc) } };
    const two = try alloc.create(Expr);
    two.* = .{ .const_ = 2.0 };
    const sum1 = try alloc.create(Expr);
    sum1.* = .{ .add = .{ .a = try x2.clone(alloc), .b = try term.clone(alloc) } };
    const f = try alloc.create(Expr);
    f.* = .{ .add = .{ .a = sum1, .b = two } };

    const df = try f.diff(alloc, 0);
    const s = try df.simplify(alloc);
    // derivative at x=5 should be 2*5+3=13
    const vars = [_]f64{5.0};
    try testing.expectApproxEqAbs(@as(f64, 13.0), s.eval(&vars), 1e-9);
    // second derivative approx: d/df? check derivative of derivative numeric
    const ddf = try df.diff(alloc, 0);
    const ss = try ddf.simplify(alloc);
    try testing.expectApproxEqAbs(@as(f64, 2.0), ss.eval(&vars), 1e-9);
}

test "diff trig exp log" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // f = sin(x)*exp(x) ; derivative = cos*x? actually cos(x)exp(x)+sin(x)exp(x)
    const x = try alloc.create(Expr);
    x.* = .{ .var_ = 0 };
    const sx = try alloc.create(Expr);
    sx.* = .{ .sin = try x.clone(alloc) };
    const ex = try alloc.create(Expr);
    ex.* = .{ .exp_ = try x.clone(alloc) };
    const f = try alloc.create(Expr);
    f.* = .{ .mul = .{ .a = sx, .b = ex } };

    const df = try f.diff(alloc, 0);
    const s = try df.simplify(alloc);
    const vars = [_]f64{0.5};
    const expected = std.math.cos(0.5) * std.math.exp(0.5) + std.math.sin(0.5) * std.math.exp(0.5);
    try testing.expectApproxEqAbs(expected, s.eval(&vars), 1e-9);
    // log derivative
    const lx = try alloc.create(Expr);
    lx.* = .{ .log_ = try x.clone(alloc) };
    const dl = try lx.diff(alloc, 0);
    const sl = try dl.simplify(alloc);
    try testing.expectApproxEqAbs(@as(f64, 1.0 / 0.5), sl.eval(&vars), 1e-9);
}

test "simplify constants and identities" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // (x+0)*(1) + 0 = x
    const x = try alloc.create(Expr);
    x.* = .{ .var_ = 0 };
    const zero = try alloc.create(Expr);
    zero.* = .{ .const_ = 0.0 };
    const one = try alloc.create(Expr);
    one.* = .{ .const_ = 1.0 };
    const add0 = try alloc.create(Expr);
    add0.* = .{ .add = .{ .a = try x.clone(alloc), .b = try zero.clone(alloc) } };
    const mul1 = try alloc.create(Expr);
    mul1.* = .{ .mul = .{ .a = add0, .b = try one.clone(alloc) } };
    const plus0 = try alloc.create(Expr);
    plus0.* = .{ .add = .{ .a = mul1, .b = try zero.clone(alloc) } };

    const s = try plus0.simplify(alloc);
    try testing.expect(s.* == .var_);
    try testing.expectEqual(@as(usize, 0), s.var_);

    // neg(neg x) = x
    const nx = try alloc.create(Expr);
    nx.* = .{ .neg = try x.clone(alloc) };
    const nnx = try alloc.create(Expr);
    nnx.* = .{ .neg = nx };
    const s2 = try nnx.simplify(alloc);
    try testing.expect(s2.* == .var_);

    // x - x = 0
    const subself = try alloc.create(Expr);
    subself.* = .{ .sub = .{ .a = try x.clone(alloc), .b = try x.clone(alloc) } };
    const s3 = try subself.simplify(alloc);
    try testing.expect(s3.* == .const_);
    try testing.expectEqual(@as(f64, 0.0), s3.const_);

    plus0.deinit(alloc);
    s2.deinit(alloc);
    s3.deinit(alloc);
}

test "codegen round trip and CSE count" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // f = (x+1)*(x+1) + (x+1)  -> CSE should reuse (x+1)
    const x = try alloc.create(Expr);
    x.* = .{ .var_ = 0 };
    const one = try alloc.create(Expr);
    one.* = .{ .const_ = 1.0 };
    const xp1a = try alloc.create(Expr);
    xp1a.* = .{ .add = .{ .a = try x.clone(alloc), .b = try one.clone(alloc) } };
    const xp1b = try alloc.create(Expr);
    xp1b.* = .{ .add = .{ .a = try x.clone(alloc), .b = try one.clone(alloc) } };
    const prod = try alloc.create(Expr);
    prod.* = .{ .mul = .{ .a = xp1a, .b = xp1b } };
    const f = try alloc.create(Expr);
    f.* = .{ .add = .{ .a = prod, .b = try xp1b.clone(alloc) } };

    var cg = Codegen.init(alloc);
    defer cg.deinit();
    const final = try cg.gen(f);
    // CSE: x, 1, x+1, (x+1)*(x+1), + (x+1) => 5 distinct? x+1 reused, so 5 instrs
    try testing.expect(cg.instrs.items.len <= 6);
    try testing.expect(cg.instrs.items.len >= 4);

    const vars = [_]f64{2.0};
    const orig = f.eval(&vars);
    const cgval = cg.eval(final, &vars);
    try testing.expectApproxEqAbs(orig, cgval, 1e-9);
    // known: (3)*(3)+3 = 12
    try testing.expectApproxEqAbs(@as(f64, 12.0), cgval, 1e-9);
}

test "codegen trig known values" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    // f = sin(0) + cos(0) + exp(0) + (2^3)
    const zero = try alloc.create(Expr);
    zero.* = .{ .const_ = 0.0 };
    const s = try alloc.create(Expr);
    s.* = .{ .sin = try zero.clone(alloc) };
    const c = try alloc.create(Expr);
    c.* = .{ .cos = try zero.clone(alloc) };
    const e = try alloc.create(Expr);
    e.* = .{ .exp_ = try zero.clone(alloc) };
    const two = try alloc.create(Expr);
    two.* = .{ .const_ = 2.0 };
    const three = try alloc.create(Expr);
    three.* = .{ .const_ = 3.0 };
    const p = try alloc.create(Expr);
    p.* = .{ .pow = .{ .base = two, .exp = three } };
    const a = try alloc.create(Expr);
    a.* = .{ .add = .{ .a = s, .b = c } };
    const b = try alloc.create(Expr);
    b.* = .{ .add = .{ .a = a, .b = e } };
    const f = try alloc.create(Expr);
    f.* = .{ .add = .{ .a = b, .b = p } };

    var cg = Codegen.init(alloc);
    defer cg.deinit();
    const final = try cg.gen(f);
    const vars = [_]f64{};
    const v = cg.eval(final, &vars);
    // sin0=0 cos0=1 exp0=1 2^3=8 => 10
    try testing.expectApproxEqAbs(@as(f64, 10.0), v, 1e-9);
    try testing.expectApproxEqAbs(f.eval(&vars), v, 1e-9);
}

test "exprEql and clone independence" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const x = try alloc.create(Expr);
    x.* = .{ .var_ = 1 };
    const y = try x.clone(alloc);
    try testing.expect(exprEql(x, y));
    // mutate clone? const_ not; change var index via new
    const z = try alloc.create(Expr);
    z.* = .{ .var_ = 2 };
    try testing.expect(!exprEql(x, z));
}

test "diff constant and var other" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const c = try alloc.create(Expr);
    c.* = .{ .const_ = 7.0 };
    const dc = try c.diff(alloc, 0);
    const sc = try dc.simplify(alloc);
    try testing.expect(sc.* == .const_);
    try testing.expectEqual(@as(f64, 0.0), sc.const_);

    const v = try alloc.create(Expr);
    v.* = .{ .var_ = 1 }; // different var
    const dv = try v.diff(alloc, 0);
    const sv = try dv.simplify(alloc);
    try testing.expect(sv.* == .const_);
    try testing.expectEqual(@as(f64, 0.0), sv.const_);
}

test "simplify pow and div identities" {
    const alloc = undefined;
    _ = alloc;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    // x^0 = 1
    const zero = try a.create(Expr);
    zero.* = .{ .const_ = 0.0 };
    const p0 = try a.create(Expr);
    p0.* = .{ .pow = .{ .base = try x.clone(a), .exp = try zero.clone(a) } };
    const s0 = try p0.simplify(a);
    try testing.expect(s0.* == .const_);
    try testing.expectEqual(@as(f64, 1.0), s0.const_);
    // x^1 = x
    const one = try a.create(Expr);
    one.* = .{ .const_ = 1.0 };
    const p1 = try a.create(Expr);
    p1.* = .{ .pow = .{ .base = try x.clone(a), .exp = try one.clone(a) } };
    const s1 = try p1.simplify(a);
    try testing.expect(s1.* == .var_);
    // div by 1
    const div1 = try a.create(Expr);
    div1.* = .{ .div = .{ .a = try x.clone(a), .b = try one.clone(a) } };
    const sd = try div1.simplify(a);
    try testing.expect(sd.* == .var_);
    // 0 / x = 0
    const zerox = try a.create(Expr);
    zerox.* = .{ .div = .{ .a = try zero.clone(a), .b = try x.clone(a) } };
    const sz = try zerox.simplify(a);
    try testing.expect(sz.* == .const_);
    try testing.expectEqual(@as(f64, 0.0), sz.const_);
}

test "simplify neg const" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const neg5 = try a.create(Expr);
    const five = try a.create(Expr);
    five.* = .{ .const_ = 5.0 };
    neg5.* = .{ .neg = five };
    const s = try neg5.simplify(a);
    try testing.expect(s.* == .const_);
    try testing.expectEqual(@as(f64, -5.0), s.const_);
}

test "codegen CSE exact count" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const one = try a.create(Expr);
    one.* = .{ .const_ = 1.0 };
    const xp1 = try a.create(Expr);
    xp1.* = .{ .add = .{ .a = try x.clone(a), .b = try one.clone(a) } };
    const f = try a.create(Expr);
    f.* = .{ .add = .{ .a = try xp1.clone(a), .b = try xp1.clone(a) } };
    var cg = Codegen.init(a);
    defer cg.deinit();
    const final = try cg.gen(f);
    _ = final;
    // x, 1, x+1, (x+1)+(x+1) => 4 distinct
    try testing.expectEqual(@as(usize, 4), cg.instrs.items.len);
}

test "diff product rule numeric" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const f = try a.create(Expr);
    const xx = try a.create(Expr);
    xx.* = .{ .mul = .{ .a = try x.clone(a), .b = try x.clone(a) } };
    f.* = .{ .mul = .{ .a = xx, .b = try x.clone(a) } }; // x^3
    const df = try f.diff(a, 0);
    const s = try df.simplify(a);
    const vars = [_]f64{2.0};
    try testing.expectApproxEqAbs(@as(f64, 12.0), s.eval(&vars), 1e-9);
}

test "eval out of range var" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 5 };
    const vars = [_]f64{1.0};
    try testing.expectEqual(@as(f64, 0.0), x.eval(&vars));
}

test "exprEql false cases" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const y = try a.create(Expr);
    y.* = .{ .var_ = 1 };
    try testing.expect(!exprEql(x, y));
    const c = try a.create(Expr);
    c.* = .{ .const_ = 1.0 };
    try testing.expect(!exprEql(x, c));
}

test "codegen eval division" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const two = try a.create(Expr);
    two.* = .{ .const_ = 2.0 };
    const f = try a.create(Expr);
    f.* = .{ .div = .{ .a = try x.clone(a), .b = two } };
    var cg = Codegen.init(a);
    defer cg.deinit();
    const final = try cg.gen(f);
    const vars = [_]f64{10.0};
    try testing.expectApproxEqAbs(@as(f64, 5.0), cg.eval(final, &vars), 1e-9);
}

test "simplify sub self zero" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const subself = try a.create(Expr);
    subself.* = .{ .sub = .{ .a = try x.clone(a), .b = try x.clone(a) } };
    const s = try subself.simplify(a);
    try testing.expect(s.* == .const_);
    try testing.expectEqual(@as(f64, 0.0), s.const_);
}

test "codegen sin cos exp log roundtrip" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const f = try a.create(Expr);
    const sx = try a.create(Expr);
    sx.* = .{ .sin = try x.clone(a) };
    const cx = try a.create(Expr);
    cx.* = .{ .cos = try x.clone(a) };
    const ex = try a.create(Expr);
    ex.* = .{ .exp_ = try x.clone(a) };
    const lx = try a.create(Expr);
    lx.* = .{ .log_ = try a.create(Expr) };
    lx.log_.* = .{ .const_ = 2.718281828459045 };
    const sum = try a.create(Expr);
    sum.* = .{ .add = .{ .a = sx, .b = cx } };
    const sum2 = try a.create(Expr);
    sum2.* = .{ .add = .{ .a = sum, .b = ex } };
    f.* = .{ .add = .{ .a = sum2, .b = lx } };
    var cg = Codegen.init(a);
    defer cg.deinit();
    const final = try cg.gen(f);
    const vars = [_]f64{0.5};
    try testing.expectApproxEqAbs(f.eval(&vars), cg.eval(final, &vars), 1e-9);
}

test "codegen shared subexpression and pow neg eval" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const one = try a.create(Expr);
    one.* = .{ .const_ = 1.0 };
    const base = try a.create(Expr);
    base.* = .{ .add = .{ .a = try x.clone(a), .b = one } };
    const sq = try a.create(Expr);
    sq.* = .{ .mul = .{ .a = try base.clone(a), .b = try base.clone(a) } };
    const two = try a.create(Expr);
    two.* = .{ .const_ = 2.0 };
    const pw = try a.create(Expr);
    pw.* = .{ .pow = .{ .base = try base.clone(a), .exp = two } };
    const sum = try a.create(Expr);
    sum.* = .{ .add = .{ .a = sq, .b = pw } };
    const f = try a.create(Expr);
    f.* = .{ .neg = sum };
    var cg = Codegen.init(a);
    defer cg.deinit();
    const final = try cg.gen(f);
    try testing.expectEqual(@as(usize, 8), cg.instrs.items.len);
    const vars = [_]f64{2.0};
    try testing.expectApproxEqAbs(@as(f64, -18.0), cg.eval(final, &vars), 1e-9);
}

test "exprEql distinguishes nested unary and div operands" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const one = try a.create(Expr);
    one.* = .{ .const_ = 1.0 };
    const two = try a.create(Expr);
    two.* = .{ .const_ = 2.0 };
    const three = try a.create(Expr);
    three.* = .{ .const_ = 3.0 };
    const d1 = try a.create(Expr);
    d1.* = .{ .div = .{ .a = one, .b = two } };
    const d2 = try a.create(Expr);
    d2.* = .{ .div = .{ .a = try one.clone(a), .b = three } };
    try testing.expect(!exprEql(d1, d2));
    const l1 = try a.create(Expr);
    l1.* = .{ .log_ = try two.clone(a) };
    const l2 = try a.create(Expr);
    l2.* = .{ .log_ = try three.clone(a) };
    try testing.expect(!exprEql(l1, l2));
    const s1 = try a.create(Expr);
    s1.* = .{ .sin = try two.clone(a) };
    const s2 = try a.create(Expr);
    s2.* = .{ .sin = try one.clone(a) };
    try testing.expect(!exprEql(s1, s2));
    const c1 = try a.create(Expr);
    c1.* = .{ .cos = try two.clone(a) };
    const c2 = try a.create(Expr);
    c2.* = .{ .cos = try three.clone(a) };
    try testing.expect(!exprEql(c1, c2));
}

test "codegen eval out of range result index" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const one = try a.create(Expr);
    one.* = .{ .const_ = 1.0 };
    const sum = try a.create(Expr);
    sum.* = .{ .add = .{ .a = x, .b = one } };
    var cg = Codegen.init(a);
    defer cg.deinit();
    const final = try cg.gen(sum);
    const vars = [_]f64{4.0};
    try testing.expectApproxEqAbs(@as(f64, 5.0), cg.eval(final, &vars), 1e-9);
    try testing.expectEqual(@as(f64, 0.0), cg.eval(cg.instrs.items.len, &vars));
}

test "simplify folds constant binary and unary ops" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const cases = [_]struct { op: Op, x: f64, y: f64, want: f64 }{
        .{ .op = .add, .x = 2.0, .y = 3.0, .want = 5.0 },
        .{ .op = .sub, .x = 2.0, .y = 3.0, .want = -1.0 },
        .{ .op = .mul, .x = 2.0, .y = 3.0, .want = 6.0 },
        .{ .op = .div, .x = 3.0, .y = 2.0, .want = 1.5 },
        .{ .op = .pow, .x = 2.0, .y = 3.0, .want = 8.0 },
    };
    for (cases) |c| {
        const l = try a.create(Expr);
        l.* = .{ .const_ = c.x };
        const r = try a.create(Expr);
        r.* = .{ .const_ = c.y };
        const e = try a.create(Expr);
        e.* = switch (c.op) {
            .add => .{ .add = .{ .a = l, .b = r } },
            .sub => .{ .sub = .{ .a = l, .b = r } },
            .mul => .{ .mul = .{ .a = l, .b = r } },
            .div => .{ .div = .{ .a = l, .b = r } },
            .pow => .{ .pow = .{ .base = l, .exp = r } },
            else => unreachable,
        };
        const s = try e.simplify(a);
        try testing.expect(s.* == .const_);
        try testing.expectApproxEqAbs(c.want, s.const_, 1e-12);
    }

    const zero = try a.create(Expr);
    zero.* = .{ .const_ = 0.0 };
    const e_val = try a.create(Expr);
    e_val.* = .{ .const_ = std.math.e };
    const sin0 = try a.create(Expr);
    sin0.* = .{ .sin = try zero.clone(a) };
    const cos0 = try a.create(Expr);
    cos0.* = .{ .cos = try zero.clone(a) };
    const exp0 = try a.create(Expr);
    exp0.* = .{ .exp_ = try zero.clone(a) };
    const log_e = try a.create(Expr);
    log_e.* = .{ .log_ = e_val };
    const ss = try sin0.simplify(a);
    const sc = try cos0.simplify(a);
    const se = try exp0.simplify(a);
    const sl = try log_e.simplify(a);
    try testing.expectApproxEqAbs(@as(f64, 0.0), ss.const_, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), sc.const_, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), se.const_, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 1.0), sl.const_, 1e-12);
}

test "diff subtraction division negation cosine rules" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };

    const five = try a.create(Expr);
    five.* = .{ .const_ = 5.0 };
    const sub = try a.create(Expr);
    sub.* = .{ .sub = .{ .a = five, .b = try x.clone(a) } };
    const dsub = try (try sub.diff(a, 0)).simplify(a);
    const vars = [_]f64{2.0};
    try testing.expectApproxEqAbs(@as(f64, -1.0), dsub.eval(&vars), 1e-9);

    const two = try a.create(Expr);
    two.* = .{ .const_ = 2.0 };
    const div = try a.create(Expr);
    div.* = .{ .div = .{ .a = try x.clone(a), .b = two } };
    const ddiv = try (try div.diff(a, 0)).simplify(a);
    try testing.expectApproxEqAbs(@as(f64, 0.5), ddiv.eval(&vars), 1e-9);

    const neg = try a.create(Expr);
    neg.* = .{ .neg = try x.clone(a) };
    const dneg = try (try neg.diff(a, 0)).simplify(a);
    try testing.expectApproxEqAbs(@as(f64, -1.0), dneg.eval(&vars), 1e-9);

    const cos = try a.create(Expr);
    cos.* = .{ .cos = try x.clone(a) };
    const dcos = try (try cos.diff(a, 0)).simplify(a);
    const half_pi = [_]f64{std.math.pi / 2.0};
    try testing.expectApproxEqAbs(@as(f64, -1.0), dcos.eval(&half_pi), 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.0), dcos.eval(&[_]f64{0.0}), 1e-9);
}

test "exprEql structural branches reject differing operands" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const y = try a.create(Expr);
    y.* = .{ .var_ = 1 };

    const add_xy = try a.create(Expr);
    add_xy.* = .{ .add = .{ .a = try x.clone(a), .b = try y.clone(a) } };
    const add_xx = try a.create(Expr);
    add_xx.* = .{ .add = .{ .a = try x.clone(a), .b = try x.clone(a) } };
    try testing.expect(!exprEql(add_xy, add_xx));
    try testing.expect(exprEql(add_xy, try add_xy.clone(a)));

    const sub_xy = try a.create(Expr);
    sub_xy.* = .{ .sub = .{ .a = try x.clone(a), .b = try y.clone(a) } };
    const sub_yx = try a.create(Expr);
    sub_yx.* = .{ .sub = .{ .a = try y.clone(a), .b = try x.clone(a) } };
    try testing.expect(!exprEql(sub_xy, sub_yx));
    try testing.expect(exprEql(sub_xy, try sub_xy.clone(a)));

    const mul_xy = try a.create(Expr);
    mul_xy.* = .{ .mul = .{ .a = try x.clone(a), .b = try y.clone(a) } };
    const mul_xx = try a.create(Expr);
    mul_xx.* = .{ .mul = .{ .a = try x.clone(a), .b = try x.clone(a) } };
    try testing.expect(!exprEql(mul_xy, mul_xx));
    try testing.expect(exprEql(mul_xy, try mul_xy.clone(a)));

    const neg_x = try a.create(Expr);
    neg_x.* = .{ .neg = try x.clone(a) };
    const neg_y = try a.create(Expr);
    neg_y.* = .{ .neg = try y.clone(a) };
    try testing.expect(!exprEql(neg_x, neg_y));
    try testing.expect(exprEql(neg_x, try neg_x.clone(a)));

    const two = try a.create(Expr);
    two.* = .{ .const_ = 2.0 };
    const three = try a.create(Expr);
    three.* = .{ .const_ = 3.0 };
    const pow2 = try a.create(Expr);
    pow2.* = .{ .pow = .{ .base = try x.clone(a), .exp = try two.clone(a) } };
    const pow3 = try a.create(Expr);
    pow3.* = .{ .pow = .{ .base = try x.clone(a), .exp = three } };
    try testing.expect(!exprEql(pow2, pow3));
    try testing.expect(exprEql(pow2, try pow2.clone(a)));

    const exp_x = try a.create(Expr);
    exp_x.* = .{ .exp_ = try x.clone(a) };
    const exp_y = try a.create(Expr);
    exp_y.* = .{ .exp_ = try y.clone(a) };
    try testing.expect(!exprEql(exp_x, exp_y));
    try testing.expect(exprEql(exp_x, try exp_x.clone(a)));
}

test "instr eql compares every field" {
    const base = Instr{ .result = 0, .op = .add, .a = 0, .b = 1 };
    try testing.expect(base.eql(base));
    try testing.expect(!base.eql(Instr{ .result = 0, .op = .sub, .a = 0, .b = 1 }));
    try testing.expect(!base.eql(Instr{ .result = 0, .op = .add, .a = 1, .b = 1 }));
    try testing.expect(!base.eql(Instr{ .result = 0, .op = .add, .a = 0, .b = 2 }));

    const c1 = Instr{ .result = 0, .op = .const_, .value = 1.0 };
    const c2 = Instr{ .result = 0, .op = .const_, .value = 2.0 };
    try testing.expect(!c1.eql(c2));
    try testing.expect(c1.eql(Instr{ .result = 5, .op = .const_, .value = 1.0 }));

    const v1 = Instr{ .result = 0, .op = .var_, .var_index = 0 };
    const v2 = Instr{ .result = 0, .op = .var_, .var_index = 1 };
    try testing.expect(!v1.eql(v2));
    try testing.expect(v1.eql(Instr{ .result = 9, .op = .var_, .var_index = 0 }));
}

test "codegen keeps distinct constants and variables apart" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const two = try a.create(Expr);
    two.* = .{ .const_ = 2.0 };
    const three = try a.create(Expr);
    three.* = .{ .const_ = 3.0 };
    const xp2 = try a.create(Expr);
    xp2.* = .{ .add = .{ .a = try x.clone(a), .b = two } };
    const xp3 = try a.create(Expr);
    xp3.* = .{ .add = .{ .a = try x.clone(a), .b = three } };
    const f = try a.create(Expr);
    f.* = .{ .mul = .{ .a = xp2, .b = xp3 } };
    var cg = Codegen.init(a);
    defer cg.deinit();
    const final = try cg.gen(f);
    try testing.expectEqual(@as(usize, 6), cg.instrs.items.len);
    const vars = [_]f64{1.0};
    try testing.expectApproxEqAbs(@as(f64, 12.0), cg.eval(final, &vars), 1e-9);

    const y = try a.create(Expr);
    y.* = .{ .var_ = 1 };
    const xy = try a.create(Expr);
    xy.* = .{ .mul = .{ .a = try x.clone(a), .b = y } };
    var cg2 = Codegen.init(a);
    defer cg2.deinit();
    const final2 = try cg2.gen(xy);
    try testing.expectEqual(@as(usize, 3), cg2.instrs.items.len);
    const pair = [_]f64{ 4.0, 5.0 };
    try testing.expectApproxEqAbs(@as(f64, 20.0), cg2.eval(final2, &pair), 1e-9);
}

test "codegen keeps operand order distinct" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const y = try a.create(Expr);
    y.* = .{ .var_ = 1 };
    const xmy = try a.create(Expr);
    xmy.* = .{ .sub = .{ .a = try x.clone(a), .b = try y.clone(a) } };
    const ymx = try a.create(Expr);
    ymx.* = .{ .sub = .{ .a = try y.clone(a), .b = try x.clone(a) } };
    const f = try a.create(Expr);
    f.* = .{ .add = .{ .a = xmy, .b = ymx } };
    var cg = Codegen.init(a);
    defer cg.deinit();
    const final = try cg.gen(f);
    try testing.expectEqual(@as(usize, 5), cg.instrs.items.len);
    const vars = [_]f64{ 7.0, 2.0 };
    try testing.expectApproxEqAbs(@as(f64, 0.0), cg.eval(final, &vars), 1e-9);
}

test "codegen eval var index bounds" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const inside = try a.create(Expr);
    inside.* = .{ .var_ = 0 };
    const outside = try a.create(Expr);
    outside.* = .{ .var_ = 3 };
    var cg = Codegen.init(a);
    defer cg.deinit();
    const fi = try cg.gen(inside);
    const fo = try cg.gen(outside);
    const vars = [_]f64{9.0};
    try testing.expectApproxEqAbs(@as(f64, 9.0), cg.eval(fi, &vars), 1e-9);
    try testing.expectEqual(@as(f64, 0.0), cg.eval(fo, &vars));
}

test "diff power with variable exponent" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x = try a.create(Expr);
    x.* = .{ .var_ = 0 };
    const f = try a.create(Expr);
    f.* = .{ .pow = .{ .base = try x.clone(a), .exp = try x.clone(a) } };
    const df = try (try f.diff(a, 0)).simplify(a);
    const vars = [_]f64{2.0};
    const want = 4.0 * (std.math.log(f64, std.math.e, 2.0) + 1.0);
    try testing.expectApproxEqAbs(want, df.eval(&vars), 1e-9);
    try testing.expectApproxEqAbs(f.eval(&vars), 4.0, 1e-9);
}
