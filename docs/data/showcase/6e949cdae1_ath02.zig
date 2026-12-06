//! TOPIC: [information and coding theory] Verifiable Reed-Solomon KZG-style polynomial evaluation commitment over toy prime field

const std = @import("std");

/// Prime modulus of the toy field F_p. 1000000007 = 2^30 - 17 is prime,
/// and products of two residues fit comfortably in u64 (< 10^18 < 2^63).
pub const FIELD_MODULUS: u64 = 1_000_000_007;

/// Errors raised by field and polynomial operations.
pub const Error = error{
    ZeroInverse,
    EmptyPolynomial,
    LengthMismatch,
    DuplicatePoint,
    InvalidParameters,
};

/// Reduce a value into the canonical residue range [0, p).
fn norm(a: u64) u64 {
    return a % FIELD_MODULUS;
}

/// Field addition: (a + b) mod p.
pub fn addMod(a: u64, b: u64) u64 {
    return (norm(a) + norm(b)) % FIELD_MODULUS;
}

/// Field subtraction: (a - b) mod p, always returning a canonical residue.
pub fn subMod(a: u64, b: u64) u64 {
    const x = norm(a);
    const y = norm(b);
    if (x >= y) return x - y;
    return x + FIELD_MODULUS - y;
}

/// Field multiplication: (a * b) mod p.
pub fn mulMod(a: u64, b: u64) u64 {
    return (norm(a) * norm(b)) % FIELD_MODULUS;
}

/// Additive inverse: (-a) mod p. negMod(0) = 0.
pub fn negMod(a: u64) u64 {
    const x = norm(a);
    if (x == 0) return 0;
    return FIELD_MODULUS - x;
}

/// Field exponentiation by squaring: base^exp mod p.
pub fn powMod(base: u64, exp: u64) u64 {
    var b = norm(base);
    var e = exp;
    var result: u64 = 1;
    while (e > 0) : (e >>= 1) {
        if (e & 1 == 1) result = mulMod(result, b);
        if (e > 1) b = mulMod(b, b);
    }
    return result;
}

/// Multiplicative inverse via Fermat's little theorem: a^(p-2) mod p.
/// Returns error.ZeroInverse for a == 0 (mod p).
pub fn invMod(a: u64) Error!u64 {
    const x = norm(a);
    if (x == 0) return error.ZeroInverse;
    return powMod(x, FIELD_MODULUS - 2);
}

/// Number of significant coefficients after trimming leading (highest)
/// zero coefficients. The zero polynomial has trimmed degree-length 0;
/// an empty slice also trims to 0.
pub fn trimDegree(coeffs: []const u64) usize {
    var n = coeffs.len;
    while (n > 0 and norm(coeffs[n - 1]) == 0) n -= 1;
    return n;
}

/// Copy a coefficient buffer into a fresh trimmed slice (length >= 1,
/// so the zero polynomial is represented as exactly `.{0}`).
fn trimmedCopy(alloc: std.mem.Allocator, buf: []const u64) ![]u64 {
    var end = trimDegree(buf);
    if (end == 0) end = 1;
    const out = try alloc.alloc(u64, end);
    for (0..end) |i| {
        out[i] = if (i < buf.len) norm(buf[i]) else 0;
    }
    if (end == 1 and buf.len == 0) out[0] = 0;
    return out;
}

/// Evaluate a polynomial given coefficients in ascending order
/// (coeffs[0] is the constant term) at point x, using Horner's rule.
/// The empty polynomial evaluates to 0.
pub fn evalPoly(coeffs: []const u64, x: u64) u64 {
    var result: u64 = 0;
    var i = coeffs.len;
    while (i > 0) {
        i -= 1;
        result = addMod(mulMod(result, x), coeffs[i]);
    }
    return result;
}

/// Polynomial addition over F_p, returned in trimmed canonical form.
pub fn polyAdd(alloc: std.mem.Allocator, a: []const u64, b: []const u64) ![]u64 {
    const n = @max(a.len, b.len);
    if (n == 0) return alloc.dupe(u64, &.{0});
    const buf = try alloc.alloc(u64, n);
    defer alloc.free(buf);
    for (0..n) |i| {
        const av: u64 = if (i < a.len) a[i] else 0;
        const bv: u64 = if (i < b.len) b[i] else 0;
        buf[i] = addMod(av, bv);
    }
    return trimmedCopy(alloc, buf);
}

/// Polynomial subtraction over F_p, returned in trimmed canonical form.
pub fn polySub(alloc: std.mem.Allocator, a: []const u64, b: []const u64) ![]u64 {
    const n = @max(a.len, b.len);
    if (n == 0) return alloc.dupe(u64, &.{0});
    const buf = try alloc.alloc(u64, n);
    defer alloc.free(buf);
    for (0..n) |i| {
        const av: u64 = if (i < a.len) a[i] else 0;
        const bv: u64 = if (i < b.len) b[i] else 0;
        buf[i] = subMod(av, bv);
    }
    return trimmedCopy(alloc, buf);
}

/// Polynomial multiplication (convolution) over F_p, trimmed canonical form.
pub fn polyMul(alloc: std.mem.Allocator, a: []const u64, b: []const u64) ![]u64 {
    const na = trimDegree(a);
    const nb = trimDegree(b);
    if (na == 0 or nb == 0) return alloc.dupe(u64, &.{0});
    const buf = try alloc.alloc(u64, na + nb - 1);
    defer alloc.free(buf);
    for (buf) |*v| v.* = 0;
    for (0..na) |i| {
        for (0..nb) |j| {
            buf[i + j] = addMod(buf[i + j], mulMod(a[i], b[j]));
        }
    }
    return trimmedCopy(alloc, buf);
}

/// Scale every coefficient by a field constant.
pub fn polyScale(alloc: std.mem.Allocator, a: []const u64, c: u64) ![]u64 {
    if (a.len == 0) return alloc.dupe(u64, &.{0});
    const buf = try alloc.alloc(u64, a.len);
    defer alloc.free(buf);
    for (0..a.len) |i| buf[i] = mulMod(a[i], c);
    return trimmedCopy(alloc, buf);
}

/// Formal derivative: d/dx sum a_i x^i = sum_{i>=1} i*a_i x^(i-1).
pub fn polyDerivative(alloc: std.mem.Allocator, a: []const u64) ![]u64 {
    const n = trimDegree(a);
    if (n <= 1) return alloc.dupe(u64, &.{0});
    const buf = try alloc.alloc(u64, n - 1);
    defer alloc.free(buf);
    for (1..n) |i| {
        buf[i - 1] = mulMod(@intCast(i), a[i]);
    }
    return trimmedCopy(alloc, buf);
}

/// Quotient polynomial q such that f(x) - f(z) = (x - z) * q(x).
/// Computed by synthetic division. For a constant (or zero) f, q = 0.
/// Identity: f(x) = (x - z) * q(x) + f(z) for every x.
pub fn quotientByLinear(alloc: std.mem.Allocator, f: []const u64, z: u64) ![]u64 {
    const d = trimDegree(f);
    if (d <= 1) return alloc.dupe(u64, &.{0});
    const q = try alloc.alloc(u64, d - 1);
    defer alloc.free(q);
    var acc = norm(f[d - 1]);
    q[d - 2] = acc;
    var k: usize = d - 2;
    while (k >= 1) {
        acc = addMod(norm(f[k]), mulMod(z, acc));
        q[k - 1] = acc;
        if (k == 1) break;
        k -= 1;
    }
    return trimmedCopy(alloc, q);
}

/// Commitment to a polynomial: the evaluation C = f(tau) at the secret
/// trapdoor point tau. `degree_bound` records the true degree for
/// auditing; binding is tested through the opening verification equation.
pub const Commitment = struct {
    value: u64,
    degree: usize,
};

/// Opening proof for the claim f(z) = value: the quotient commitment
/// pi = q(tau) where q = (f(X) - f(z)) / (X - z).
pub const OpeningProof = struct {
    point: u64,
    value: u64,
    quotient_commitment: u64,
};

/// Commit to polynomial f at trapdoor tau: C = f(tau).
pub fn commitPoly(f: []const u64, tau: u64) Commitment {
    const d = trimDegree(f);
    return .{
        .value = evalPoly(f, tau),
        .degree = if (d == 0) 0 else d - 1,
    };
}

/// Open f at point z under trapdoor tau, producing value f(z) and the
/// quotient commitment pi = q(tau) used by the verifier.
pub fn openPoly(alloc: std.mem.Allocator, f: []const u64, z: u64, tau: u64) !OpeningProof {
    const q = try quotientByLinear(alloc, f, z);
    defer alloc.free(q);
    return .{
        .point = norm(z),
        .value = evalPoly(f, z),
        .quotient_commitment = evalPoly(q, tau),
    };
}

/// Verify an opening against a commitment and trapdoor tau via the
/// KZG-style equation pi * (tau - z) + value == C (all mod p). This is
/// the pairing-free toy analogue: in a real KZG scheme a pairing checks
/// [pi] * [tau - z] + [value] == [C] in the target group.
pub fn verifyOpening(commitment: Commitment, proof: OpeningProof, tau: u64) bool {
    const lhs = addMod(mulMod(proof.quotient_commitment, subMod(tau, proof.point)), proof.value);
    return lhs == norm(commitment.value);
}

/// Lagrange interpolation: the unique polynomial of degree < n passing
/// through (xs[i], ys[i]). Requires distinct xs and matching lengths.
/// Returns trimmed canonical coefficients.
pub fn interpolate(alloc: std.mem.Allocator, xs: []const u64, ys: []const u64) ![]u64 {
    if (xs.len == 0) return error.EmptyPolynomial;
    if (xs.len != ys.len) return error.LengthMismatch;
    const n = xs.len;
    for (0..n) |i| {
        for (i + 1..n) |j| {
            if (norm(xs[i]) == norm(xs[j])) return error.DuplicatePoint;
        }
    }
    const result = try alloc.alloc(u64, n);
    defer alloc.free(result);
    for (result) |*v| v.* = 0;
    for (0..n) |i| {
        var basis = try alloc.alloc(u64, 1);
        basis[0] = 1;
        var denom: u64 = 1;
        for (0..n) |j| {
            if (j == i) continue;
            denom = mulMod(denom, subMod(xs[i], xs[j]));
            const factor = [_]u64{ negMod(xs[j]), 1 };
            const nb = try polyMul(alloc, basis, &factor);
            alloc.free(basis);
            basis = nb;
        }
        const scale = mulMod(norm(ys[i]), try invMod(denom));
        const scaled = try polyScale(alloc, basis, scale);
        defer alloc.free(scaled);
        alloc.free(basis);
        for (0..scaled.len) |t| {
            result[t] = addMod(result[t], scaled[t]);
        }
    }
    return trimmedCopy(alloc, result);
}

/// Reed-Solomon encode: evaluate f at the n distinct points 1, 2, ..., n.
/// Any two distinct degree-<k messages yield codewords agreeing in fewer
/// than k positions (minimum distance n - k + 1).
pub fn rsEncode(alloc: std.mem.Allocator, f: []const u64, n: usize) ![]u64 {
    if (n == 0) return error.InvalidParameters;
    const out = try alloc.alloc(u64, n);
    for (0..n) |i| {
        const point: u64 = @intCast(i + 1);
        out[i] = evalPoly(f, point);
    }
    return out;
}

/// Verify a Reed-Solomon codeword plausibly came from *some* polynomial
/// of degree < k: interpolate the first k symbols, re-encode, compare all.
/// Returns false (not an error) for a tampered or inconsistent codeword.
pub fn rsVerify(alloc: std.mem.Allocator, codeword: []const u64, k: usize) !bool {
    if (k == 0 or codeword.len < k) return error.InvalidParameters;
    const xs = try alloc.alloc(u64, k);
    defer alloc.free(xs);
    for (0..k) |i| xs[i] = @intCast(i + 1);
    const poly = try interpolate(alloc, xs, codeword[0..k]);
    defer alloc.free(poly);
    const re = try rsEncode(alloc, poly, codeword.len);
    defer alloc.free(re);
    for (0..codeword.len) |i| {
        if (norm(codeword[i]) != re[i]) return false;
    }
    return true;
}

/// Count positions where two equal-length words differ.
pub fn countDisagreements(a: []const u64, b: []const u64) usize {
    const n = @min(a.len, b.len);
    var count: usize = if (a.len != b.len) 1 else 0;
    for (0..n) |i| {
        if (norm(a[i]) != norm(b[i])) count += 1;
    }
    return count;
}

/// Deterministic pseudo-random residues for tests (splitmix64-style LCG
/// reduced mod p). Fixed seed keeps every run reproducible.
fn testResidues(seed_in: u64, count: usize, buf: []u64) void {
    var s = seed_in;
    for (0..count) |i| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        buf[i] = (s >> 33) % FIELD_MODULUS;
    }
}

test "field arithmetic known values" {
    try std.testing.expectEqual(@as(u64, 0), subMod(5, 5));
    try std.testing.expectEqual(@as(u64, FIELD_MODULUS - 3), subMod(2, 5));
    try std.testing.expectEqual(@as(u64, 2), addMod(FIELD_MODULUS - 1, 3));
    try std.testing.expectEqual(@as(u64, FIELD_MODULUS - 1), negMod(1));
    try std.testing.expectEqual(@as(u64, 0), negMod(0));
    try std.testing.expectEqual(@as(u64, 12), mulMod(3, 4));
    try std.testing.expectEqual(@as(u64, 1), mulMod(FIELD_MODULUS - 1, FIELD_MODULUS - 1));
    try std.testing.expectEqual(@as(u64, 1024), powMod(2, 10));
    try std.testing.expectEqual(@as(u64, 1), powMod(123456, 0));
    try std.testing.expectEqual(@as(u64, 0), powMod(0, 5));
}

test "field inverse and Fermat little theorem" {
    try std.testing.expectEqual(@as(u64, 500000004), try invMod(2));
    try std.testing.expectEqual(@as(u64, 333333336), try invMod(3));
    try std.testing.expectEqual(@as(u64, 1), mulMod(777, try invMod(777)));
    try std.testing.expectEqual(@as(u64, 1), mulMod(FIELD_MODULUS - 1, try invMod(FIELD_MODULUS - 1)));
    try std.testing.expectEqual(@as(u64, 1), powMod(999999937, FIELD_MODULUS - 1));
    try std.testing.expectError(error.ZeroInverse, invMod(0));
    try std.testing.expectError(error.ZeroInverse, invMod(FIELD_MODULUS));
}

test "evalPoly known values and edges" {
    // f = 3 + 2x + 5x^2 ; f(4) = 3 + 8 + 80 = 91 ; f(0)=3 ; f(1)=10
    const f = [_]u64{ 3, 2, 5 };
    try std.testing.expectEqual(@as(u64, 91), evalPoly(&f, 4));
    try std.testing.expectEqual(@as(u64, 3), evalPoly(&f, 0));
    try std.testing.expectEqual(@as(u64, 10), evalPoly(&f, 1));
    try std.testing.expectEqual(@as(u64, 0), evalPoly(&.{}, 7));
    try std.testing.expectEqual(@as(u64, 42), evalPoly(&.{42}, 999));
    try std.testing.expectEqual(@as(u64, 0), evalPoly(&.{0}, 5));
    // x^2 at x = p-1 is 1
    try std.testing.expectEqual(@as(u64, 1), evalPoly(&.{ 0, 0, 1 }, FIELD_MODULUS - 1));
}

test "poly add sub mul scale derivative exact coefficients" {
    const alloc = std.testing.allocator;
    const a = [_]u64{ 1, 2, 3 };
    const b = [_]u64{ 4, 5 };
    const sum = try polyAdd(alloc, &a, &b);
    defer alloc.free(sum);
    try std.testing.expectEqualSlices(u64, &.{ 5, 7, 3 }, sum);
    const diff = try polySub(alloc, &a, &b);
    defer alloc.free(diff);
    try std.testing.expectEqualSlices(u64, &.{ FIELD_MODULUS - 3, FIELD_MODULUS - 3, 3 }, diff);
    const prod = try polyMul(alloc, &a, &b);
    defer alloc.free(prod);
    // (1+2x+3x^2)(4+5x) = 4 +13x +22x^2 +15x^3
    try std.testing.expectEqualSlices(u64, &.{ 4, 13, 22, 15 }, prod);
    const scaled = try polyScale(alloc, &a, 10);
    defer alloc.free(scaled);
    try std.testing.expectEqualSlices(u64, &.{ 10, 20, 30 }, scaled);
    const zeroed = try polyScale(alloc, &a, 0);
    defer alloc.free(zeroed);
    try std.testing.expectEqualSlices(u64, &.{0}, zeroed);
    const der = try polyDerivative(alloc, &a);
    defer alloc.free(der);
    try std.testing.expectEqualSlices(u64, &.{ 2, 6 }, der);
}

test "quotientByLinear exact coefficients" {
    const alloc = std.testing.allocator;
    // f = 3+2x+5x^2, z=4, f(z)=91. q: b2=5, b1=2+4*5=22 -> q=22+5x
    const f = [_]u64{ 3, 2, 5 };
    const q = try quotientByLinear(alloc, &f, 4);
    defer alloc.free(q);
    try std.testing.expectEqualSlices(u64, &.{ 22, 5 }, q);
    const qc = try quotientByLinear(alloc, &.{7}, 3);
    defer alloc.free(qc);
    try std.testing.expectEqualSlices(u64, &.{0}, qc);
    const qz = try quotientByLinear(alloc, &.{0}, 3);
    defer alloc.free(qz);
    try std.testing.expectEqualSlices(u64, &.{0}, qz);
}

test "quotient identity holds for many points" {
    const alloc = std.testing.allocator;
    var buf: [6]u64 = undefined;
    testResidues(12345, 6, &buf);
    const z: u64 = 98765;
    const q = try quotientByLinear(alloc, &buf, z);
    defer alloc.free(q);
    const fz = evalPoly(&buf, z);
    for ([_]u64{ 0, 1, 2, 17, 123456, FIELD_MODULUS - 1 }) |x| {
        const lhs = addMod(mulMod(subMod(x, z), evalPoly(q, x)), fz);
        try std.testing.expectEqual(evalPoly(&buf, x), lhs);
    }
}

test "KZG open and verify round trip" {
    const alloc = std.testing.allocator;
    const f = [_]u64{ 11, 22, 33, 44 };
    const tau: u64 = 424242;
    const commit = commitPoly(&f, tau);
    try std.testing.expectEqual(@as(usize, 3), commit.degree);
    try std.testing.expectEqual(evalPoly(&f, tau), commit.value);
    for ([_]u64{ 0, 1, 7, 999999 }) |z| {
        const proof = try openPoly(alloc, &f, z, tau);
        try std.testing.expectEqual(evalPoly(&f, z), proof.value);
        try std.testing.expect(verifyOpening(commit, proof, tau));
    }
}

test "KZG verification rejects tampering" {
    const alloc = std.testing.allocator;
    const f = [_]u64{ 5, 6, 7, 8, 9 };
    const tau: u64 = 31337;
    const commit = commitPoly(&f, tau);
    var proof = try openPoly(alloc, &f, 123, tau);
    try std.testing.expect(verifyOpening(commit, proof, tau));
    proof.value = addMod(proof.value, 1);
    try std.testing.expect(!verifyOpening(commit, proof, tau));
    proof.value = subMod(proof.value, 1);
    proof.quotient_commitment = addMod(proof.quotient_commitment, 1);
    try std.testing.expect(!verifyOpening(commit, proof, tau));
    proof.quotient_commitment = subMod(proof.quotient_commitment, 1);
    proof.point = addMod(proof.point, 1);
    try std.testing.expect(!verifyOpening(commit, proof, tau));
    // wrong trapdoor / wrong commitment also fail
    const bad_commit = commitPoly(&f, tau + 1);
    proof.point = 123;
    try std.testing.expect(!verifyOpening(commit, proof, tau + 1));
    try std.testing.expect(!verifyOpening(bad_commit, proof, tau));
}

test "commitment homomorphism add scale product" {
    const alloc = std.testing.allocator;
    const f = [_]u64{ 3, 1, 4 };
    const g = [_]u64{ 1, 5, 9, 2 };
    const tau: u64 = 777;
    const sum = try polyAdd(alloc, &f, &g);
    defer alloc.free(sum);
    try std.testing.expectEqual(addMod(commitPoly(&f, tau).value, commitPoly(&g, tau).value), commitPoly(sum, tau).value);
    const scaled = try polyScale(alloc, &f, 12);
    defer alloc.free(scaled);
    try std.testing.expectEqual(mulMod(12, commitPoly(&f, tau).value), commitPoly(scaled, tau).value);
    const prod = try polyMul(alloc, &f, &g);
    defer alloc.free(prod);
    try std.testing.expectEqual(mulMod(commitPoly(&f, tau).value, commitPoly(&g, tau).value), commitPoly(prod, tau).value);
}

test "zero and constant polynomial commitments" {
    const alloc = std.testing.allocator;
    const tau: u64 = 555;
    const zc = commitPoly(&.{0}, tau);
    try std.testing.expectEqual(@as(u64, 0), zc.value);
    try std.testing.expectEqual(@as(usize, 0), zc.degree);
    const zp = try openPoly(alloc, &.{0}, 42, tau);
    try std.testing.expectEqual(@as(u64, 0), zp.value);
    try std.testing.expectEqual(@as(u64, 0), zp.quotient_commitment);
    try std.testing.expect(verifyOpening(zc, zp, tau));
    const cc = commitPoly(&.{7}, tau);
    try std.testing.expectEqual(@as(u64, 7), cc.value);
    const cp = try openPoly(alloc, &.{7}, 42, tau);
    try std.testing.expectEqual(@as(u64, 7), cp.value);
    try std.testing.expectEqual(@as(u64, 0), cp.quotient_commitment);
    try std.testing.expect(verifyOpening(cc, cp, tau));
}

test "Lagrange interpolation recovers known polynomial" {
    const alloc = std.testing.allocator;
    const f = [_]u64{ 9, 8, 7, 6 };
    const xs = [_]u64{ 1, 2, 4, 9 };
    var ys: [4]u64 = undefined;
    for (0..4) |i| ys[i] = evalPoly(&f, xs[i]);
    const rec = try interpolate(alloc, &xs, &ys);
    defer alloc.free(rec);
    try std.testing.expectEqualSlices(u64, &f, rec);
    for ([_]u64{ 0, 3, 100, FIELD_MODULUS - 2 }) |x| {
        try std.testing.expectEqual(evalPoly(&f, x), evalPoly(rec, x));
    }
}

test "Lagrange interpolation edges and errors" {
    const alloc = std.testing.allocator;
    const single = try interpolate(alloc, &.{5}, &.{77});
    defer alloc.free(single);
    try std.testing.expectEqualSlices(u64, &.{77}, single);
    const line = try interpolate(alloc, &.{ 0, 1 }, &.{ 3, 10 });
    defer alloc.free(line);
    try std.testing.expectEqualSlices(u64, &.{ 3, 7 }, line);
    try std.testing.expectError(error.DuplicatePoint, interpolate(alloc, &.{ 2, 2 }, &.{ 1, 2 }));
    try std.testing.expectError(error.LengthMismatch, interpolate(alloc, &.{ 1, 2 }, &.{1}));
    try std.testing.expectError(error.EmptyPolynomial, interpolate(alloc, &.{}, &.{}));
}

test "Reed-Solomon encode known values and verify" {
    const alloc = std.testing.allocator;
    // f=3+2x+5x^2 at 1,2,3,4 -> 10, 27, 54, 91
    const f = [_]u64{ 3, 2, 5 };
    const cw = try rsEncode(alloc, &f, 4);
    defer alloc.free(cw);
    try std.testing.expectEqualSlices(u64, &.{ 10, 27, 54, 91 }, cw);
    try std.testing.expect(try rsVerify(alloc, cw, 3));
    try std.testing.expect(try rsVerify(alloc, cw, 4));
    try std.testing.expect(!(try rsVerify(alloc, cw, 2)));
}

test "Reed-Solomon tamper detection" {
    const alloc = std.testing.allocator;
    const f = [_]u64{ 3, 2, 5 };
    const cw = try rsEncode(alloc, &f, 8);
    defer alloc.free(cw);
    try std.testing.expect(try rsVerify(alloc, cw, 3));
    cw[5] = addMod(cw[5], 1);
    try std.testing.expect(!(try rsVerify(alloc, cw, 3)));
    cw[5] = subMod(cw[5], 1);
    cw[0] = addMod(cw[0], 7);
    // first-k symbols define the interpolant, so tampering symbol 0 with
    // k=3 creates a different degree<3 poly whose later symbols mismatch.
    try std.testing.expect(!(try rsVerify(alloc, cw, 3)));
}

test "Reed-Solomon minimum distance" {
    const alloc = std.testing.allocator;
    var buf: [3]u64 = undefined;
    testResidues(999, 3, &buf);
    const other = [_]u64{ buf[0], buf[1], addMod(buf[2], 1) };
    const cw1 = try rsEncode(alloc, &buf, 10);
    defer alloc.free(cw1);
    const cw2 = try rsEncode(alloc, &other, 10);
    defer alloc.free(cw2);
    // distinct degree <3 polys agree on <3 points => >= 8 disagreements
    try std.testing.expect(countDisagreements(cw1, cw2) >= 8);
    try std.testing.expectEqual(@as(usize, 0), countDisagreements(cw1, cw1));
}

test "Reed-Solomon decode from first k symbols" {
    const alloc = std.testing.allocator;
    var buf: [5]u64 = undefined;
    testResidues(42, 5, &buf);
    const cw = try rsEncode(alloc, &buf, 12);
    defer alloc.free(cw);
    const xs = [_]u64{ 1, 2, 3, 4, 5 };
    const rec = try interpolate(alloc, &xs, cw[0..5]);
    defer alloc.free(rec);
    try std.testing.expectEqualSlices(u64, &buf, rec);
    try std.testing.expect(try rsVerify(alloc, cw, 5));
}

test "opened Reed-Solomon symbol is verifiable against commitment" {
    const alloc = std.testing.allocator;
    const f = [_]u64{ 20, 30, 40, 50 };
    const tau: u64 = 20260701;
    const commit = commitPoly(&f, tau);
    const cw = try rsEncode(alloc, &f, 9);
    defer alloc.free(cw);
    for (0..9) |i| {
        const point: u64 = @intCast(i + 1);
        const proof = try openPoly(alloc, &f, point, tau);
        try std.testing.expectEqual(cw[i], proof.value);
        try std.testing.expect(verifyOpening(commit, proof, tau));
    }
    // forged symbol cannot open against the original commitment
    var fake = try openPoly(alloc, &f, 3, tau);
    fake.value = addMod(fake.value, 1);
    try std.testing.expect(!verifyOpening(commit, fake, tau));
}

test "distinct polynomials bind to distinct commitments on samples" {
    const alloc = std.testing.allocator;
    _ = alloc;
    var buf: [4]u64 = undefined;
    testResidues(7, 4, &buf);
    var other = buf;
    other[3] = addMod(other[3], 1);
    const tau: u64 = 1000003;
    try std.testing.expect(commitPoly(&buf, tau).value != commitPoly(&other, tau).value);
    try std.testing.expectEqual(commitPoly(&buf, tau).value, commitPoly(&buf, tau).value);
    // difference at tau is exactly tau^3 since only leading coeff differs by 1
    const hi = trimDegree(&buf);
    try std.testing.expectEqual(@as(usize, 4), hi);
    try std.testing.expectEqual(powMod(tau, 3), subMod(commitPoly(&other, tau).value, commitPoly(&buf, tau).value));
}

test "powMod table trimDegree and linear quotient exact" {
    const alloc = std.testing.allocator;
    try std.testing.expectEqual(@as(u64, 3), powMod(3, 1));
    try std.testing.expectEqual(@as(u64, 9), powMod(3, 2));
    try std.testing.expectEqual(@as(u64, 27), powMod(3, 3));
    try std.testing.expectEqual(@as(u64, 243), powMod(3, 5));
    try std.testing.expectEqual(@as(u64, 129140163), powMod(3, 17));
    try std.testing.expectEqual(@as(u64, 1), powMod(FIELD_MODULUS - 1, 2));
    try std.testing.expectEqual(@as(u64, FIELD_MODULUS - 1), powMod(FIELD_MODULUS - 1, 3));
    try std.testing.expectEqual(@as(usize, 0), trimDegree(&.{}));
    try std.testing.expectEqual(@as(usize, 0), trimDegree(&.{ 0, 0 }));
    try std.testing.expectEqual(@as(usize, 2), trimDegree(&.{ 1, 2, 0, 0 }));
    try std.testing.expectEqual(@as(usize, 1), trimDegree(&.{ 5, FIELD_MODULUS }));
    try std.testing.expectEqual(@as(u64, 4), evalPoly(&.{ 4, 9 }, FIELD_MODULUS));
    const q = try quotientByLinear(alloc, &.{ 4, 9 }, 77);
    defer alloc.free(q);
    try std.testing.expectEqualSlices(u64, &.{9}, q);
    const self = try polySub(alloc, &.{ 1, 2, 3 }, &.{ 1, 2, 3 });
    defer alloc.free(self);
    try std.testing.expectEqualSlices(u64, &.{0}, self);
    try std.testing.expectError(error.InvalidParameters, rsEncode(alloc, &.{1}, 0));
    try std.testing.expectEqual(@as(usize, 1), countDisagreements(&.{ 1, 2 }, &.{1}));
    try std.testing.expectEqual(@as(usize, 2), countDisagreements(&.{ 1, 2 }, &.{ 9, 8 }));
}
