//! TOPIC: [symbolic and abstract math] Buchberger Gröbner basis reducer for bivariate/trivariate rational polynomial ideals
//! TOPIC: symbolic and abstract math Buchberger Groebner Basis over Q[x,y,z]

const std = @import("std");

const Rat = struct {
    num: i64,
    den: i64,

    fn make(n: i64, d: i64) Rat {
        if (n == 0) return .{ .num = 0, .den = 1 };
        var nn = n;
        var dd = d;
        if (dd < 0) {
            nn = -nn;
            dd = -dd;
        }
        const g = gcd(nn, dd);
        return .{ .num = @divTrunc(nn, g), .den = @divTrunc(dd, g) };
    }
    fn one() Rat {
        return .{ .num = 1, .den = 1 };
    }
    fn isZero(self: Rat) bool {
        return self.num == 0;
    }
    fn add(self: Rat, o: Rat) Rat {
        return Rat.make(self.num * o.den + o.num * self.den, self.den * o.den);
    }
    fn sub(self: Rat, o: Rat) Rat {
        return Rat.make(self.num * o.den - o.num * self.den, self.den * o.den);
    }
    fn mul(self: Rat, o: Rat) Rat {
        return Rat.make(self.num * o.num, self.den * o.den);
    }
    fn div(self: Rat, o: Rat) Rat {
        return Rat.make(self.num * o.den, self.den * o.num);
    }
    fn neg(self: Rat) Rat {
        return .{ .num = -self.num, .den = self.den };
    }
};

fn gcd(a: i64, b: i64) i64 {
    var x = if (a < 0) -a else a;
    var y = if (b < 0) -b else b;
    while (y != 0) {
        const rem = @mod(x, y);
        x = y;
        y = rem;
    }
    return x;
}

const Mono = [3]u32;
const Term = struct { c: Rat, m: Mono };

fn m3(a: u32, b: u32, c: u32) Mono {
    return .{ a, b, c };
}
fn t(n: i64, d: i64, m: Mono) Term {
    return .{ .c = Rat.make(n, d), .m = m };
}
fn monoDeg(m: Mono) u32 {
    return m[0] + m[1] + m[2];
}

fn monoCmp(a: Mono, b: Mono) std.math.Order {
    const da = monoDeg(a);
    const db = monoDeg(b);
    if (da != db) return if (da > db) .gt else .lt;
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        if (a[i] != b[i]) return if (a[i] > b[i]) .gt else .lt;
    }
    return .eq;
}

fn monoMul(a: Mono, b: Mono) Mono {
    return .{ a[0] + b[0], a[1] + b[1], a[2] + b[2] };
}
fn monoLcm(a: Mono, b: Mono) Mono {
    return .{ @max(a[0], b[0]), @max(a[1], b[1]), @max(a[2], b[2]) };
}
fn monoDiv(a: Mono, b: Mono) ?Mono {
    var r: Mono = undefined;
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        if (a[i] < b[i]) return null;
        r[i] = a[i] - b[i];
    }
    return r;
}

const Poly = struct {
    terms: std.ArrayList(Term) = .empty,

    fn deinit(self: *Poly, gpa: std.mem.Allocator) void {
        self.terms.deinit(gpa);
    }
    fn clone(self: *const Poly, gpa: std.mem.Allocator) !Poly {
        var p: Poly = .{};
        try p.terms.appendSlice(gpa, self.terms.items);
        return p;
    }
};

fn sortDesc(items: []Term) void {
    var i: usize = 1;
    while (i < items.len) : (i += 1) {
        const key = items[i];
        var j = i;
        while (j > 0 and monoCmp(items[j - 1].m, key.m) == .lt) : (j -= 1) {
            items[j] = items[j - 1];
        }
        items[j] = key;
    }
}

fn polyNormalize(p: *Poly, gpa: std.mem.Allocator) !void {
    sortDesc(p.terms.items);
    var out: std.ArrayList(Term) = .empty;
    errdefer out.deinit(gpa);
    for (p.terms.items) |term| {
        if (out.items.len > 0 and monoCmp(out.items[out.items.len - 1].m, term.m) == .eq) {
            out.items[out.items.len - 1].c = out.items[out.items.len - 1].c.add(term.c);
        } else {
            try out.append(gpa, term);
        }
    }
    var i: usize = 0;
    while (i < out.items.len) {
        if (out.items[i].c.isZero()) {
            _ = out.orderedRemove(i);
        } else {
            i += 1;
        }
    }
    p.terms.deinit(gpa);
    p.terms = out;
}

fn polyFromTerms(gpa: std.mem.Allocator, terms: []const Term) !Poly {
    var p: Poly = .{};
    try p.terms.appendSlice(gpa, terms);
    try polyNormalize(&p, gpa);
    return p;
}

fn normalForm(f: *const Poly, G: []const Poly, gpa: std.mem.Allocator) !Poly {
    var rem: Poly = .{};
    errdefer rem.deinit(gpa);
    var work = try f.clone(gpa);
    defer work.deinit(gpa);
    while (work.terms.items.len > 0) {
        const lt = work.terms.items[0];
        var reduced = false;
        for (G) |g| {
            if (g.terms.items.len == 0) continue;
            const glt = g.terms.items[0];
            if (monoDiv(lt.m, glt.m)) |q| {
                const factor = lt.c.div(glt.c);
                for (g.terms.items) |gt| {
                    try work.terms.append(gpa, .{ .c = factor.mul(gt.c).neg(), .m = monoMul(q, gt.m) });
                }
                try polyNormalize(&work, gpa);
                reduced = true;
                break;
            }
        }
        if (!reduced) {
            try rem.terms.append(gpa, lt);
            _ = work.terms.orderedRemove(0);
        }
    }
    try polyNormalize(&rem, gpa);
    return rem;
}

fn sPoly(f: *const Poly, g: *const Poly, gpa: std.mem.Allocator) !Poly {
    const lf = f.terms.items[0];
    const lg = g.terms.items[0];
    const l = monoLcm(lf.m, lg.m);
    const qf = monoDiv(l, lf.m).?;
    const qg = monoDiv(l, lg.m).?;
    var result: Poly = .{};
    errdefer result.deinit(gpa);
    const cf = Rat.one().div(lf.c);
    const cg = Rat.one().div(lg.c);
    for (f.terms.items) |ft| {
        try result.terms.append(gpa, .{ .c = cf.mul(ft.c), .m = monoMul(qf, ft.m) });
    }
    for (g.terms.items) |gt| {
        try result.terms.append(gpa, .{ .c = cg.mul(gt.c).neg(), .m = monoMul(qg, gt.m) });
    }
    try polyNormalize(&result, gpa);
    return result;
}

fn buchberger(gens: []const Poly, gpa: std.mem.Allocator) !std.ArrayList(Poly) {
    var basis: std.ArrayList(Poly) = .empty;
    errdefer {
        for (basis.items) |*p| p.deinit(gpa);
        basis.deinit(gpa);
    }
    for (gens) |g| {
        var nf = try normalForm(&g, basis.items, gpa);
        if (nf.terms.items.len > 0) {
            try basis.append(gpa, nf);
        } else {
            nf.deinit(gpa);
        }
    }
    var i: usize = 0;
    while (i < basis.items.len) : (i += 1) {
        var j: usize = 0;
        while (j < i) : (j += 1) {
            var s = try sPoly(&basis.items[i], &basis.items[j], gpa);
            defer s.deinit(gpa);
            var nf = try normalForm(&s, basis.items, gpa);
            if (nf.terms.items.len > 0) {
                try basis.append(gpa, nf);
            } else {
                nf.deinit(gpa);
            }
        }
    }
    return basis;
}

test "rational arithmetic" {
    const a = Rat.make(1, 2);
    const b = Rat.make(1, 3);
    const s = a.add(b);
    try std.testing.expectEqual(@as(i64, 5), s.num);
    try std.testing.expectEqual(@as(i64, 6), s.den);
    const p = a.mul(b);
    try std.testing.expectEqual(@as(i64, 1), p.num);
    try std.testing.expectEqual(@as(i64, 6), p.den);
    try std.testing.expect(a.sub(a).isZero());
    try std.testing.expectEqual(@as(i64, -1), a.neg().num);
}

test "monomial grlex order and division" {
    const x = m3(1, 0, 0);
    const y = m3(0, 1, 0);
    const x2 = m3(2, 0, 0);
    try std.testing.expect(monoCmp(x2, x) == .gt);
    try std.testing.expect(monoCmp(x, y) == .gt);
    try std.testing.expect(monoCmp(x, x) == .eq);
    const q = monoDiv(m3(3, 2, 1), m3(1, 1, 1)).?;
    try std.testing.expectEqual(@as(u32, 2), q[0]);
    try std.testing.expectEqual(@as(u32, 1), q[1]);
    try std.testing.expectEqual(@as(u32, 0), q[2]);
    try std.testing.expect(monoDiv(m3(1, 0, 0), m3(0, 1, 0)) == null);
}

test "polynomial normalize combines like terms" {
    const gpa = std.testing.allocator;
    const x = m3(1, 0, 0);
    var p = try polyFromTerms(gpa, &[_]Term{ t(1, 1, x), t(2, 1, x), t(1, 1, m3(0, 1, 0)) });
    defer p.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), p.terms.items.len);
    try std.testing.expectEqual(@as(i64, 3), p.terms.items[0].c.num);
    try std.testing.expectEqual(@as(i64, 1), p.terms.items[1].c.num);
}

test "normal form reduces to zero" {
    const gpa = std.testing.allocator;
    const x = m3(1, 0, 0);
    var g = try polyFromTerms(gpa, &[_]Term{ t(1, 1, x), t(-1, 1, m3(0, 0, 0)) });
    defer g.deinit(gpa);
    var f = try polyFromTerms(gpa, &[_]Term{ t(1, 1, m3(2, 0, 0)), t(-1, 1, m3(0, 0, 0)) });
    defer f.deinit(gpa);
    var nf = try normalForm(&f, &[_]Poly{g}, gpa);
    defer nf.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), nf.terms.items.len);
    var f2 = try polyFromTerms(gpa, &[_]Term{ t(1, 1, m3(2, 0, 0)), t(1, 1, m3(0, 0, 0)) });
    defer f2.deinit(gpa);
    var nf2 = try normalForm(&f2, &[_]Poly{g}, gpa);
    defer nf2.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), nf2.terms.items.len);
    try std.testing.expectEqual(@as(i64, 2), nf2.terms.items[0].c.num);
}

test "buchberger simplifies redundant generators" {
    const gpa = std.testing.allocator;
    var g1 = try polyFromTerms(gpa, &[_]Term{ t(1, 1, m3(1, 0, 0)), t(-1, 1, m3(0, 0, 0)) });
    defer g1.deinit(gpa);
    var g2 = try polyFromTerms(gpa, &[_]Term{ t(1, 1, m3(2, 0, 0)), t(-1, 1, m3(0, 0, 0)) });
    defer g2.deinit(gpa);
    var basis = try buchberger(&[_]Poly{ g1, g2 }, gpa);
    defer {
        for (basis.items) |*p| p.deinit(gpa);
        basis.deinit(gpa);
    }
    try std.testing.expectEqual(@as(usize, 1), basis.items.len);
    try std.testing.expectEqual(@as(usize, 2), basis.items[0].terms.items.len);
    try std.testing.expectEqual(@as(i64, 1), basis.items[0].terms.items[0].c.num);
}

test "ideal membership via groebner basis" {
    const gpa = std.testing.allocator;
    const x = m3(1, 0, 0);
    const y = m3(0, 1, 0);
    var g1 = try polyFromTerms(gpa, &[_]Term{ t(1, 1, x), t(1, 1, y) });
    defer g1.deinit(gpa);
    var g2 = try polyFromTerms(gpa, &[_]Term{ t(1, 1, x), t(-1, 1, y) });
    defer g2.deinit(gpa);
    var basis = try buchberger(&[_]Poly{ g1, g2 }, gpa);
    defer {
        for (basis.items) |*p| p.deinit(gpa);
        basis.deinit(gpa);
    }
    var px = try polyFromTerms(gpa, &[_]Term{t(1, 1, x)});
    defer px.deinit(gpa);
    var nfx = try normalForm(&px, basis.items, gpa);
    defer nfx.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), nfx.terms.items.len);
    var p1 = try polyFromTerms(gpa, &[_]Term{t(1, 1, m3(0, 0, 0))});
    defer p1.deinit(gpa);
    var nf1 = try normalForm(&p1, basis.items, gpa);
    defer nf1.deinit(gpa);
    try std.testing.expect(nf1.terms.items.len > 0);
    try std.testing.expectEqual(@as(i64, 1), nf1.terms.items[0].c.num);
}

test "s-polynomial of coprime leading terms" {
    const gpa = std.testing.allocator;
    const x = m3(1, 0, 0);
    const y = m3(0, 1, 0);
    var f = try polyFromTerms(gpa, &[_]Term{ t(1, 1, x), t(-1, 1, m3(0, 0, 0)) });
    defer f.deinit(gpa);
    var g = try polyFromTerms(gpa, &[_]Term{ t(1, 1, y), t(-1, 1, m3(0, 0, 0)) });
    defer g.deinit(gpa);
    var s = try sPoly(&f, &g, gpa);
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), s.terms.items.len);
    try std.testing.expectEqual(@as(i64, 1), s.terms.items[0].c.num);
    try std.testing.expectEqual(@as(i64, -1), s.terms.items[1].c.num);
}

test "groebner basis in three variables" {
    const gpa = std.testing.allocator;
    const x = m3(1, 0, 0);
    const y = m3(0, 1, 0);
    const z = m3(0, 0, 1);
    var g1 = try polyFromTerms(gpa, &[_]Term{ t(1, 1, x), t(-1, 1, z) });
    defer g1.deinit(gpa);
    var g2 = try polyFromTerms(gpa, &[_]Term{ t(1, 1, y), t(-1, 1, z) });
    defer g2.deinit(gpa);
    var basis = try buchberger(&[_]Poly{ g1, g2 }, gpa);
    defer {
        for (basis.items) |*p| p.deinit(gpa);
        basis.deinit(gpa);
    }
    var pxy = try polyFromTerms(gpa, &[_]Term{ t(1, 1, x), t(-1, 1, y) });
    defer pxy.deinit(gpa);
    var nf = try normalForm(&pxy, basis.items, gpa);
    defer nf.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), nf.terms.items.len);
    var pq = try polyFromTerms(gpa, &[_]Term{ t(1, 1, m3(1, 1, 0)), t(-1, 1, m3(0, 0, 2)) });
    defer pq.deinit(gpa);
    var nfq = try normalForm(&pq, basis.items, gpa);
    defer nfq.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), nfq.terms.items.len);
    try std.testing.expect(basis.items.len >= 2);
}
