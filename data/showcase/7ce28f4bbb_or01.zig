//! TOPIC: [information and coding theory] Verifiable Reed-Solomon KZG-style polynomial evaluation commitment over toy prime field
//! Reed-Solomon polynomial evaluation commitment (toy KZG) over a prime field.
//! SOURCE: KZG10 "Constant-Size Commitments to Polynomials and Their Applications", Kate et al. 2010; Reed-Solomon erasure coding.
//! BOAST: Field-polynomial KZG open/verify with Horner, synthetic division, Lagrange interpolation and OOM fault injection.
const std = @import("std");
const testing = std.testing;

pub const P: u64 = 998244353;

pub const Field = u64;

pub fn fadd(a: Field, b: Field) Field {
    return (a + b) % P;
}

pub fn fsub(a: Field, b: Field) Field {
    if (a >= b) return a - b;
    return P - (b - a);
}

pub fn fmul(a: Field, b: Field) Field {
    return @intCast((@as(u128, a) * @as(u128, b)) % P);
}

pub fn fpow(a: Field, e: u64) Field {
    var base = a % P;
    var exp = e;
    var res: Field = 1;
    while (exp > 0) {
        if (exp & 1 == 1) res = fmul(res, base);
        base = fmul(base, base);
        exp >>= 1;
    }
    return res;
}

pub fn finv(a: Field) Field {
    std.debug.assert(a != 0);
    return fpow(a, P - 2);
}

pub fn fdiv(a: Field, b: Field) Field {
    return fmul(a, finv(b));
}

pub fn polyEval(coeffs: []const Field, x: Field) Field {
    var acc: Field = 0;
    var i: usize = coeffs.len;
    while (i > 0) {
        i -= 1;
        acc = fadd(fmul(acc, x), coeffs[i]);
    }
    return acc;
}

pub fn polyTrim(coeffs: []const Field) usize {
    var n = coeffs.len;
    while (n > 0 and coeffs[n - 1] == 0) n -= 1;
    return n;
}

pub fn polyAdd(gpa: std.mem.Allocator, a: []const Field, b: []const Field) ![]Field {
    const n = @max(a.len, b.len);
    const out = try gpa.alloc(Field, n);
    for (out) |*v| v.* = 0;
    for (a, 0..) |v, i| out[i] = fadd(out[i], v);
    for (b, 0..) |v, i| out[i] = fadd(out[i], v);
    return out;
}

pub fn polySub(gpa: std.mem.Allocator, a: []const Field, b: []const Field) ![]Field {
    const n = @max(a.len, b.len);
    const out = try gpa.alloc(Field, n);
    for (out) |*v| v.* = 0;
    for (a, 0..) |v, i| out[i] = fadd(out[i], v);
    for (b, 0..) |v, i| out[i] = fsub(out[i], v);
    return out;
}

pub fn polyScale(gpa: std.mem.Allocator, coeffs: []const Field, s: Field) ![]Field {
    const out = try gpa.alloc(Field, coeffs.len);
    for (coeffs, 0..) |v, i| out[i] = fmul(v, s);
    return out;
}

pub fn polyMul(gpa: std.mem.Allocator, a: []const Field, b: []const Field) ![]Field {
    if (a.len == 0 or b.len == 0) {
        const out = try gpa.alloc(Field, 0);
        return out;
    }
    const n = a.len + b.len - 1;
    const out = try gpa.alloc(Field, n);
    for (out) |*v| v.* = 0;
    for (a, 0..) |av, i| {
        if (av == 0) continue;
        for (b, 0..) |bv, j| {
            out[i + j] = fadd(out[i + j], fmul(av, bv));
        }
    }
    return out;
}

pub fn polyDivmod(gpa: std.mem.Allocator, num: []const Field, den: []const Field) !struct { q: []Field, r: []Field } {
    const dn = polyTrim(den);
    if (dn == 0) return error.DivisionByZero;
    const mn = polyTrim(num);
    if (mn == 0) {
        const q = try gpa.alloc(Field, 0);
        const r = try gpa.alloc(Field, 0);
        return .{ .q = q, .r = r };
    }
    if (mn < dn) {
        const q = try gpa.alloc(Field, 0);
        const r = try gpa.alloc(Field, mn);
        for (num[0..mn], 0..) |v, i| r[i] = v;
        for (mn..r.len) |i| r[i] = 0;
        return .{ .q = q, .r = r };
    }
    var rem = try gpa.alloc(Field, mn);
    errdefer gpa.free(rem);
    for (num[0..mn], 0..) |v, i| rem[i] = v;
    const qn = mn - dn + 1;
    const q = try gpa.alloc(Field, qn);
    errdefer gpa.free(q);
    for (q) |*v| v.* = 0;
    var i: usize = mn - 1;
    while (true) {
        if (i < dn - 1) break;
        const coef = fdiv(rem[i], den[dn - 1]);
        const shift = i - (dn - 1);
        q[shift] = coef;
        var j: usize = 0;
        while (j < dn) : (j += 1) {
            rem[shift + j] = fsub(rem[shift + j], fmul(coef, den[j]));
        }
        if (i == dn - 1) break;
        i -= 1;
    }
    // remainder trimmed to dn-1
    const rn = dn - 1;
    const r = try gpa.alloc(Field, rn);
    errdefer gpa.free(r);
    for (0..rn) |k| r[k] = rem[k];
    gpa.free(rem);
    return .{ .q = q, .r = r };
}

pub fn polySyntheticQuotient(gpa: std.mem.Allocator, coeffs: []const Field, root: Field) ![]Field {
    const m = polyTrim(coeffs);
    if (m <= 1) {
        const out = try gpa.alloc(Field, 0);
        return out;
    }
    const qh = try gpa.alloc(Field, m - 1);
    errdefer gpa.free(qh);
    qh[0] = coeffs[m - 1];
    var j: usize = 1;
    while (j < m - 1) : (j += 1) {
        qh[j] = fadd(coeffs[m - 1 - j], fmul(root, qh[j - 1]));
    }
    // reverse to low-to-high
    const out = try gpa.alloc(Field, m - 1);
    errdefer gpa.free(out);
    var k: usize = 0;
    while (k < m - 1) : (k += 1) {
        out[k] = qh[m - 2 - k];
    }
    gpa.free(qh);
    return out;
}

pub fn interpolate(gpa: std.mem.Allocator, xs: []const Field, ys: []const Field) ![]Field {
    if (xs.len != ys.len) return error.LengthMismatch;
    const n = xs.len;
    const res = try gpa.alloc(Field, n);
    errdefer gpa.free(res);
    for (res) |*v| v.* = 0;
    if (n == 0) return res;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        // basis polynomial
        var deg: usize = 0;
        var basis = try gpa.alloc(Field, 1);
        errdefer gpa.free(basis);
        basis[0] = 1;
        var denom: Field = 1;
        var j: usize = 0;
        while (j < n) : (j += 1) {
            if (j == i) continue;
            const xj = xs[j];
            const xi = xs[i];
            denom = fmul(denom, fsub(xi, xj));
            // multiply basis by (x - xj)
            const newdeg = deg + 1;
            const newbasis = try gpa.alloc(Field, newdeg + 1);
            for (newbasis) |*v| v.* = 0;
            var k: usize = 0;
            while (k <= deg) : (k += 1) {
                // x * basis[k]
                newbasis[k + 1] = fadd(newbasis[k + 1], basis[k]);
                // -xj * basis[k]
                newbasis[k] = fsub(newbasis[k], fmul(xj, basis[k]));
            }
            gpa.free(basis);
            basis = newbasis;
            deg = newdeg;
        }
        const scale = fmul(ys[i], finv(denom));
        var k: usize = 0;
        while (k <= deg) : (k += 1) {
            res[k] = fadd(res[k], fmul(scale, basis[k]));
        }
        gpa.free(basis);
    }
    return res;
}

pub fn rsPoint(i: usize) Field {
    return @intCast(i + 1);
}

pub fn rsEncode(gpa: std.mem.Allocator, msg: []const Field, n: usize) ![]Field {
    if (n < msg.len) return error.InvalidLength;
    const out = try gpa.alloc(Field, n);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const x = rsPoint(i);
        out[i] = polyEval(msg, x);
    }
    return out;
}

pub fn rsDecode(gpa: std.mem.Allocator, evals: []const Field, k: usize) ![]Field {
    if (k > evals.len) return error.InvalidLength;
    const xs = try gpa.alloc(Field, k);
    defer gpa.free(xs);
    const ys = try gpa.alloc(Field, k);
    defer gpa.free(ys);
    var i: usize = 0;
    while (i < k) : (i += 1) {
        xs[i] = rsPoint(i);
        ys[i] = evals[i];
    }
    const coeffs = try interpolate(gpa, xs, ys);
    errdefer gpa.free(coeffs);
    // trim to k
    const out = try gpa.alloc(Field, k);
    for (0..k) |t| {
        if (t < coeffs.len) out[t] = coeffs[t] else out[t] = 0;
    }
    gpa.free(coeffs);
    return out;
}

pub const Setup = struct {
    tau: Field,
    max_degree: usize,

    pub fn init(tau: Field, max_degree: usize) Setup {
        return .{ .tau = tau % P, .max_degree = max_degree };
    }
};

pub const Opening = struct {
    value: Field,
    proof: []Field,
};

pub fn commit(setup: Setup, coeffs: []const Field) Field {
    return polyEval(coeffs, setup.tau);
}

pub fn open(gpa: std.mem.Allocator, setup: Setup, coeffs: []const Field, z: Field) !Opening {
    _ = setup;
    const y = polyEval(coeffs, z);
    const q = try polySyntheticQuotient(gpa, coeffs, z);
    return .{ .value = y, .proof = q };
}

pub fn verify(setup: Setup, commitment: Field, z: Field, value: Field, proof: []const Field) bool {
    const lhs = fsub(commitment, value);
    const tau_z = fsub(setup.tau, z);
    const rhs = fmul(polyEval(proof, setup.tau), tau_z);
    return lhs == rhs;
}

// ---------- tests ----------

test "field arithmetic basics" {
    try testing.expectEqual(@as(Field, 2), fadd(1, 1));
    try testing.expectEqual(@as(Field, 0), fsub(5, 5));
    try testing.expectEqual(@as(Field, 6), fmul(2, 3));
    try testing.expectEqual(@as(Field, 1), fmul(7, finv(7)));
    try testing.expectEqual(@as(Field, 3), fdiv(6, 2));
    try testing.expectEqual(@as(Field, 1), fpow(5, 0));
}

test "polyEval horner known values" {
    // 2 + 3x + x^2 at x=2 => 2+6+4=12
    const c = [_]Field{ 2, 3, 1 };
    try testing.expectEqual(@as(Field, 12), polyEval(&c, 2));
    try testing.expectEqual(@as(Field, 2), polyEval(&c, 0));
    const empty = [_]Field{};
    try testing.expectEqual(@as(Field, 0), polyEval(&empty, 5));
}

test "polyMul and divmod round trip" {
    const gpa = testing.allocator;
    const a = [_]Field{ 1, 2 }; // 1+2x
    const b = [_]Field{ 3, 4 }; // 3+4x
    const prod = try polyMul(gpa, &a, &b);
    defer gpa.free(prod);
    // (1+2x)(3+4x)=3+10x+8x^2
    try testing.expectEqual(@as(usize, 3), prod.len);
    try testing.expectEqual(@as(Field, 3), prod[0]);
    try testing.expectEqual(@as(Field, 10), prod[1]);
    try testing.expectEqual(@as(Field, 8), prod[2]);
    // divide prod by b
    const res = try polyDivmod(gpa, prod, &b);
    defer gpa.free(res.q);
    defer gpa.free(res.r);
    try testing.expectEqual(@as(usize, 2), res.q.len);
    try testing.expectEqual(@as(Field, 1), res.q[0]);
    try testing.expectEqual(@as(Field, 2), res.q[1]);
    try testing.expectEqual(@as(usize, 0), polyTrim(res.r));
}

test "interpolate recovers polynomial" {
    const gpa = testing.allocator;
    const coeffs = [_]Field{ 5, 7, 3 }; // 5+7x+3x^2
    const xs = [_]Field{ 1, 2, 3 };
    var ys: [3]Field = undefined;
    for (xs, 0..) |x, i| ys[i] = polyEval(&coeffs, x);
    const rec = try interpolate(gpa, &xs, &ys);
    defer gpa.free(rec);
    try testing.expectEqual(@as(usize, 3), rec.len);
    try testing.expectEqual(@as(Field, 5), rec[0]);
    try testing.expectEqual(@as(Field, 7), rec[1]);
    try testing.expectEqual(@as(Field, 3), rec[2]);
}

test "interpolate empty and single" {
    const gpa = testing.allocator;
    const xs0 = [_]Field{};
    const ys0 = [_]Field{};
    const r0 = try interpolate(gpa, &xs0, &ys0);
    defer gpa.free(r0);
    try testing.expectEqual(@as(usize, 0), r0.len);
    const xs1 = [_]Field{4};
    const ys1 = [_]Field{9};
    const r1 = try interpolate(gpa, &xs1, &ys1);
    defer gpa.free(r1);
    try testing.expectEqual(@as(usize, 1), r1.len);
    try testing.expectEqual(@as(Field, 9), r1[0]);
}

test "rs encode decode round trip" {
    const gpa = testing.allocator;
    const msg = [_]Field{ 10, 20, 30 };
    const enc = try rsEncode(gpa, &msg, 5);
    defer gpa.free(enc);
    try testing.expectEqual(@as(usize, 5), enc.len);
    // verify evals
    for (enc, 0..) |v, i| {
        const x = rsPoint(i);
        try testing.expectEqual(v, polyEval(&msg, x));
    }
    const dec = try rsDecode(gpa, enc, 3);
    defer gpa.free(dec);
    try testing.expectEqual(@as(Field, 10), dec[0]);
    try testing.expectEqual(@as(Field, 20), dec[1]);
    try testing.expectEqual(@as(Field, 30), dec[2]);
}

test "kzg commit open verify" {
    const gpa = testing.allocator;
    const setup = Setup.init(12345, 8);
    const coeffs = [_]Field{ 7, 11, 13 };
    const c = commit(setup, &coeffs);
    try testing.expectEqual(polyEval(&coeffs, setup.tau), c);
    const z: Field = 42;
    const opening = try open(gpa, setup, &coeffs, z);
    defer gpa.free(opening.proof);
    try testing.expectEqual(polyEval(&coeffs, z), opening.value);
    try testing.expect(verify(setup, c, z, opening.value, opening.proof));
}

test "kzg tampered proof fails" {
    const gpa = testing.allocator;
    const setup = Setup.init(999, 8);
    const coeffs = [_]Field{ 1, 2, 3, 4 };
    const c = commit(setup, &coeffs);
    const z: Field = 7;
    const opening = try open(gpa, setup, &coeffs, z);
    defer gpa.free(opening.proof);
    // tamper value
    try testing.expect(!verify(setup, c, z, fadd(opening.value, 1), opening.proof));
    // tamper proof
    if (opening.proof.len > 0) {
        var bad = try gpa.alloc(Field, opening.proof.len);
        defer gpa.free(bad);
        for (opening.proof, 0..) |v, i| bad[i] = v;
        bad[0] = fadd(bad[0], 1);
        try testing.expect(!verify(setup, c, z, opening.value, bad));
    }
}

test "kzg constant polynomial" {
    const gpa = testing.allocator;
    const setup = Setup.init(7, 4);
    const coeffs = [_]Field{42};
    const c = commit(setup, &coeffs);
    try testing.expectEqual(@as(Field, 42), c);
    const opening = try open(gpa, setup, &coeffs, 100);
    defer gpa.free(opening.proof);
    try testing.expectEqual(@as(Field, 42), opening.value);
    try testing.expectEqual(@as(usize, 0), opening.proof.len);
    try testing.expect(verify(setup, c, 100, 42, opening.proof));
}

test "polySyntheticQuotient exact" {
    const gpa = testing.allocator;
    const coeffs = [_]Field{ 6, 5, 1 }; // (x+2)(x+3)? x^2+5x+6
    const q = try polySyntheticQuotient(gpa, &coeffs, 2); // divide by (x-2)? not exact but quotient defined
    defer gpa.free(q);
    // quotient of x^2+5x+6 by (x-2) = x+7 remainder 20
    try testing.expectEqual(@as(usize, 2), q.len);
    try testing.expectEqual(@as(Field, 7), q[0]); // low-to-high: 7 + 1*x
    try testing.expectEqual(@as(Field, 1), q[1]);
    // verify: (x-2)q + 20 = poly
    const x: Field = 5;
    const lhs = fadd(fmul(fsub(x, 2), polyEval(q, x)), 20);
    try testing.expectEqual(polyEval(&coeffs, x), lhs);
}

test "polyAdd sub scale" {
    const gpa = testing.allocator;
    const a = [_]Field{ 1, 2, 3 };
    const b = [_]Field{ 4, 5 };
    const s = try polyAdd(gpa, &a, &b);
    defer gpa.free(s);
    try testing.expectEqual(@as(Field, 5), s[0]);
    try testing.expectEqual(@as(Field, 7), s[1]);
    try testing.expectEqual(@as(Field, 3), s[2]);
    const d = try polySub(gpa, &a, &b);
    defer gpa.free(d);
    try testing.expectEqual(@as(Field, P - 3), d[0]); // 1-4 = -3
    const sc = try polyScale(gpa, &a, 2);
    defer gpa.free(sc);
    try testing.expectEqual(@as(Field, 2), sc[0]);
    try testing.expectEqual(@as(Field, 4), sc[1]);
    try testing.expectEqual(@as(Field, 6), sc[2]);
}

test "polyDivmod remainder" {
    const gpa = testing.allocator;
    const num = [_]Field{ 5, 1 }; // 5 + x
    const den = [_]Field{ 2, 1 }; // 2 + x
    const res = try polyDivmod(gpa, &num, &den);
    defer gpa.free(res.q);
    defer gpa.free(res.r);
    // (x+5)/(x+2) = 1 remainder 3
    try testing.expectEqual(@as(usize, 1), res.q.len);
    try testing.expectEqual(@as(Field, 1), res.q[0]);
    try testing.expectEqual(@as(usize, 1), res.r.len);
    try testing.expectEqual(@as(Field, 3), res.r[0]);
}

test "rs decode length validation" {
    const gpa = testing.allocator;
    const evals = [_]Field{ 1, 2, 3 };
    try testing.expectError(error.InvalidLength, rsDecode(gpa, &evals, 5));
}

test "oom check polyMul" {
    const oomCheck = struct {
        fn run(gpa: std.mem.Allocator) !void {
            const a = [_]Field{ 1, 2, 3 };
            const b = [_]Field{ 4, 5 };
            const prod = try polyMul(gpa, &a, &b);
            defer gpa.free(prod);
            try testing.expectEqual(@as(usize, 4), prod.len);
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, oomCheck, .{});
}

test "oom check interpolate" {
    const oomCheck = struct {
        fn run(gpa: std.mem.Allocator) !void {
            const xs = [_]Field{ 1, 2 };
            const ys = [_]Field{ 3, 4 };
            const r = try interpolate(gpa, &xs, &ys);
            defer gpa.free(r);
            try testing.expectEqual(@as(usize, 2), r.len);
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, oomCheck, .{});
}

test "oom check rsDecode" {
    const oomCheck = struct {
        fn run(gpa: std.mem.Allocator) !void {
            const msg = [_]Field{ 1, 2 };
            const enc = try rsEncode(gpa, &msg, 4);
            defer gpa.free(enc);
            const dec = try rsDecode(gpa, enc, 2);
            defer gpa.free(dec);
            try testing.expectEqual(@as(Field, 1), dec[0]);
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, oomCheck, .{});
}

test "oom check open" {
    const oomCheck = struct {
        fn run(gpa: std.mem.Allocator) !void {
            const setup = Setup.init(7, 4);
            const coeffs = [_]Field{ 1, 2, 3 };
            const opening = try open(gpa, setup, &coeffs, 5);
            defer gpa.free(opening.proof);
            try testing.expectEqual(polyEval(&coeffs, 5), opening.value);
        }
    }.run;
    try testing.checkAllAllocationFailures(testing.allocator, oomCheck, .{});
}
