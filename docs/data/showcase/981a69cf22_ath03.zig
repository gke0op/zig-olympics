//! TOPIC: [tensors and linear algebra] Golub-Kahan bidiagonalization and secular equation SVD step.
//! SOURCE: Golub & Van Loan, Matrix Computations (4th ed.), Ch. 5 & 8; Bunch, Nielsen, Sorensen (1978) rank-one modification.
//! BOAST: Householder bidiagonalization with orthogonal factors plus robust secular-equation root solver, verified by invariants.

const std = @import("std");
const Allocator = std.mem.Allocator;
const testing = std.testing;

pub const Matrix = struct {
    rows: usize,
    cols: usize,
    data: []f64,

    pub fn init(allocator: Allocator, rows: usize, cols: usize) Allocator.Error!Matrix {
        const data = try allocator.alloc(f64, rows * cols);
        @memset(data, 0.0);
        return .{ .rows = rows, .cols = cols, .data = data };
    }

    pub fn deinit(self: *Matrix, allocator: Allocator) void {
        allocator.free(self.data);
        self.* = undefined;
    }

    pub fn clone(self: Matrix, allocator: Allocator) Allocator.Error!Matrix {
        const out = try Matrix.init(allocator, self.rows, self.cols);
        @memcpy(out.data, self.data);
        return out;
    }

    pub fn get(self: Matrix, r: usize, c: usize) f64 {
        return self.data[r * self.cols + c];
    }

    pub fn set(self: *Matrix, r: usize, c: usize, v: f64) void {
        self.data[r * self.cols + c] = v;
    }

    pub fn identity(allocator: Allocator, n: usize) Allocator.Error!Matrix {
        var out = try Matrix.init(allocator, n, n);
        var i: usize = 0;
        while (i < n) : (i += 1) out.set(i, i, 1.0);
        return out;
    }

    pub fn fill(self: *Matrix, v: f64) void {
        @memset(self.data, v);
    }

    pub fn mul(allocator: Allocator, a: Matrix, b: Matrix) Allocator.Error!Matrix {
        std.debug.assert(a.cols == b.rows);
        var out = try Matrix.init(allocator, a.rows, b.cols);
        var i: usize = 0;
        while (i < a.rows) : (i += 1) {
            var j: usize = 0;
            while (j < b.cols) : (j += 1) {
                var s: f64 = 0;
                var k: usize = 0;
                while (k < a.cols) : (k += 1) {
                    s += a.get(i, k) * b.get(k, j);
                }
                out.set(i, j, s);
            }
        }
        return out;
    }

    pub fn transpose(allocator: Allocator, a: Matrix) Allocator.Error!Matrix {
        var out = try Matrix.init(allocator, a.cols, a.rows);
        var i: usize = 0;
        while (i < a.rows) : (i += 1) {
            var j: usize = 0;
            while (j < a.cols) : (j += 1) {
                out.set(j, i, a.get(i, j));
            }
        }
        return out;
    }

    pub fn addScaled(self: *Matrix, alpha: f64, other: Matrix) void {
        std.debug.assert(self.rows == other.rows and self.cols == other.cols);
        var i: usize = 0;
        while (i < self.data.len) : (i += 1) self.data[i] += alpha * other.data[i];
    }

    pub fn frobeniusNorm(self: Matrix) f64 {
        var s: f64 = 0;
        for (self.data) |v| s += v * v;
        return @sqrt(s);
    }

    pub fn maxAbs(self: Matrix) f64 {
        var m: f64 = 0;
        for (self.data) |v| {
            const a = @abs(v);
            if (a > m) m = a;
        }
        return m;
    }
};

pub const BidiagResult = struct {
    u: Matrix,
    b: Matrix,
    v: Matrix,

    pub fn deinit(self: *BidiagResult, allocator: Allocator) void {
        self.u.deinit(allocator);
        self.b.deinit(allocator);
        self.v.deinit(allocator);
    }
};

/// Householder vector for x; fills v and returns tau (0 if no-op).
pub fn householderVector(x: []const f64, v: []f64) f64 {
    std.debug.assert(x.len == v.len);
    const n = x.len;
    if (n == 0) return 0;
    @memcpy(v, x);
    var xnorm: f64 = 0;
    var i: usize = 1;
    while (i < n) : (i += 1) xnorm += x[i] * x[i];
    xnorm = @sqrt(xnorm);
    const alpha = x[0];
    const total = @sqrt(alpha * alpha + xnorm * xnorm);
    if (total == 0) {
        // identity reflector
        v[0] = 1.0;
        var j: usize = 1;
        while (j < n) : (j += 1) v[j] = 0;
        return 0;
    }
    const beta = if (alpha >= 0) -total else total;
    v[0] = alpha - beta;
    var vv: f64 = v[0] * v[0];
    i = 1;
    while (i < n) : (i += 1) vv += v[i] * v[i];
    if (vv == 0) return 0;
    return 2.0 / vv;
}

/// Golub-Kahan bidiagonalization: A = U B V^T with B upper bidiagonal.
pub fn bidiagonalize(allocator: Allocator, a: Matrix) Allocator.Error!BidiagResult {
    const m = a.rows;
    const n = a.cols;
    var b = try a.clone(allocator);
    var u = try Matrix.identity(allocator, m);
    var vmat = try Matrix.identity(allocator, n);

    const maxmn = @max(m, n);
    const xbuf = try allocator.alloc(f64, maxmn);
    defer allocator.free(xbuf);
    const vbuf = try allocator.alloc(f64, maxmn);
    defer allocator.free(vbuf);

    const p = @min(m, n);
    var k: usize = 0;
    while (k < p) : (k += 1) {
        // left reflector on column k, rows k..m-1
        const L = m - k;
        if (L > 0) {
            // gather x
            var i: usize = 0;
            while (i < L) : (i += 1) xbuf[i] = b.get(k + i, k);
            const tau = householderVector(xbuf[0..L], vbuf[0..L]);
            if (tau != 0) {
                // apply to b: rows k..m-1, cols k..n-1
                var col: usize = k;
                while (col < n) : (col += 1) {
                    var s: f64 = 0;
                    var r: usize = 0;
                    while (r < L) : (r += 1) s += vbuf[r] * b.get(k + r, col);
                    var r2: usize = 0;
                    while (r2 < L) : (r2 += 1) {
                        const cur = b.get(k + r2, col);
                        b.set(k + r2, col, cur - tau * s * vbuf[r2]);
                    }
                }
                // update U: U[:, k:m] = U[:,k:m](I - tau v v^T)
                var row: usize = 0;
                while (row < m) : (row += 1) {
                    var s: f64 = 0;
                    var r: usize = 0;
                    while (r < L) : (r += 1) s += u.get(row, k + r) * vbuf[r];
                    var r2: usize = 0;
                    while (r2 < L) : (r2 += 1) {
                        const cur = u.get(row, k + r2);
                        u.set(row, k + r2, cur - tau * s * vbuf[r2]);
                    }
                }
            }
        }

        // right reflector on row k, cols k+1..n-1
        if (k + 1 < n) {
            const L2 = n - k - 1;
            var j: usize = 0;
            while (j < L2) : (j += 1) xbuf[j] = b.get(k, k + 1 + j);
            const tau2 = householderVector(xbuf[0..L2], vbuf[0..L2]);
            if (tau2 != 0) {
                // apply to b rows 0..m-1, cols k+1..n-1
                var row: usize = 0;
                while (row < m) : (row += 1) {
                    var s: f64 = 0;
                    var c: usize = 0;
                    while (c < L2) : (c += 1) s += b.get(row, k + 1 + c) * vbuf[c];
                    var c2: usize = 0;
                    while (c2 < L2) : (c2 += 1) {
                        const cur = b.get(row, k + 1 + c2);
                        b.set(row, k + 1 + c2, cur - tau2 * s * vbuf[c2]);
                    }
                }
                // update V: V[:, k+1:n] = V[:,k+1:n](I - tau v v^T)
                var rowv: usize = 0;
                while (rowv < n) : (rowv += 1) {
                    var s: f64 = 0;
                    var c: usize = 0;
                    while (c < L2) : (c += 1) s += vmat.get(rowv, k + 1 + c) * vbuf[c];
                    var c2: usize = 0;
                    while (c2 < L2) : (c2 += 1) {
                        const cur = vmat.get(rowv, k + 1 + c2);
                        vmat.set(rowv, k + 1 + c2, cur - tau2 * s * vbuf[c2]);
                    }
                }
            }
        }
    }

    // normalize diagonal signs to be non-negative
    var dd: usize = 0;
    while (dd < p) : (dd += 1) {
        if (b.get(dd, dd) < 0) {
            var cc: usize = 0;
            while (cc < n) : (cc += 1) b.set(dd, cc, -b.get(dd, cc));
            var rr: usize = 0;
            while (rr < m) : (rr += 1) u.set(rr, dd, -u.get(rr, dd));
        }
    }

    // zero tiny off-bidiagonal entries for cleanliness
    var i: usize = 0;
    while (i < m) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            const on_diag = (i == j);
            const on_super = (i + 1 == j);
            if (!on_diag and !on_super) b.set(i, j, 0.0);
        }
    }

    return .{ .u = u, .b = b, .v = vmat };
}

/// Secular function: phi(lambda) = 1 - sum_i z_i^2/(d_i^2 - lambda^2).
pub fn secularEq(d: []const f64, z: []const f64, lambda: f64) f64 {
    std.debug.assert(d.len == z.len);
    var s: f64 = 0;
    var i: usize = 0;
    while (i < d.len) : (i += 1) {
        const denom = d[i] * d[i] - lambda * lambda;
        if (denom == 0) continue;
        s += (z[i] * z[i]) / denom;
    }
    return 1.0 - s;
}

/// Derivative of secularEq.
pub fn secularDeriv(d: []const f64, z: []const f64, lambda: f64) f64 {
    std.debug.assert(d.len == z.len);
    var s: f64 = 0;
    var i: usize = 0;
    while (i < d.len) : (i += 1) {
        const denom = d[i] * d[i] - lambda * lambda;
        if (denom == 0) continue;
        s += (z[i] * z[i]) / (denom * denom);
    }
    return -2.0 * lambda * s;
}

/// Find a root of secularEq in (lo, hi) by bisection; requires sign change.
pub fn bisectRoot(d: []const f64, z: []const f64, lo: f64, hi: f64, iters: usize) f64 {
    var a = lo;
    var b = hi;
    var fa = secularEq(d, z, a);
    var fb = secularEq(d, z, b);
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const mid = 0.5 * (a + b);
        const fm = secularEq(d, z, mid);
        if (fa * fm <= 0) {
            b = mid;
            fb = fm;
        } else {
            a = mid;
            fa = fm;
        }
    }
    return 0.5 * (a + b);
}

/// Newton refinement of a secular root starting from guess.
pub fn newtonRoot(d: []const f64, z: []const f64, guess: f64, iters: usize) f64 {
    var x = guess;
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const f = secularEq(d, z, x);
        const fp = secularDeriv(d, z, x);
        if (fp == 0) break;
        x -= f / fp;
    }
    return x;
}

// ---------- tests ----------

fn approxEqual(a: f64, b: f64, tol: f64) bool {
    return @abs(a - b) <= tol;
}

test "matrix identity and mul" {
    const allocator = testing.allocator;
    var I = try Matrix.identity(allocator, 3);
    defer I.deinit(allocator);
    var A = try Matrix.init(allocator, 3, 3);
    defer A.deinit(allocator);
    A.set(0, 1, 2.0);
    A.set(1, 2, 3.0);
    A.set(2, 0, 4.0);
    var P = try Matrix.mul(allocator, I, A);
    defer P.deinit(allocator);
    var i: usize = 0;
    while (i < 9) : (i += 1) try testing.expect(approxEqual(P.data[i], A.data[i], 1e-12));
    try testing.expect(approxEqual(I.frobeniusNorm(), @sqrt(3.0), 1e-12));
    try testing.expect(approxEqual(A.frobeniusNorm(), @sqrt(4.0 + 9.0 + 16.0), 1e-12));
}

test "matrix transpose" {
    const allocator = testing.allocator;
    var A = try Matrix.init(allocator, 2, 3);
    defer A.deinit(allocator);
    var idx: usize = 0;
    while (idx < 6) : (idx += 1) A.data[idx] = @as(f64, @floatFromInt(idx + 1));
    var T = try Matrix.transpose(allocator, A);
    defer T.deinit(allocator);
    try testing.expectEqual(@as(usize, 3), T.rows);
    try testing.expectEqual(@as(usize, 2), T.cols);
    try testing.expect(approxEqual(T.get(0, 1), 4.0, 1e-12));
    try testing.expect(approxEqual(T.get(2, 1), 6.0, 1e-12));
    // round trip
    var TT = try Matrix.transpose(allocator, T);
    defer TT.deinit(allocator);
    var i: usize = 0;
    while (i < 6) : (i += 1) try testing.expect(approxEqual(TT.data[i], A.data[i], 1e-12));
}

test "householder vector basic" {
    const x = [_]f64{ 3.0, 4.0 };
    var v: [2]f64 = undefined;
    const tau = householderVector(&x, &v);
    // H x should be [5,0] or [-5,0]
    const hx0 = x[0] - tau * (v[0] * (v[0] * x[0] + v[1] * x[1]));
    const hx1 = x[1] - tau * (v[1] * (v[0] * x[0] + v[1] * x[1]));
    try testing.expect(approxEqual(hx1, 0.0, 1e-9));
    try testing.expect(approxEqual(@abs(hx0), 5.0, 1e-9));
    try testing.expect(tau > 0);
}

test "bidiagonalization identity" {
    const allocator = testing.allocator;
    var A = try Matrix.identity(allocator, 4);
    defer A.deinit(allocator);
    var res = try bidiagonalize(allocator, A);
    defer res.deinit(allocator);
    // B should be identity-ish bidiagonal
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        try testing.expect(approxEqual(res.b.get(i, i), 1.0, 1e-9));
        if (i + 1 < 4) try testing.expect(approxEqual(res.b.get(i, i + 1), 0.0, 1e-9));
    }
    // off-bidiagonal zero
    try testing.expect(approxEqual(res.b.get(1, 0), 0.0, 1e-9));
    try testing.expect(approxEqual(res.b.get(2, 0), 0.0, 1e-9));
}

test "bidiagonalization reconstructs A" {
    const allocator = testing.allocator;
    const m = 5;
    const n = 4;
    var A = try Matrix.init(allocator, m, n);
    defer A.deinit(allocator);
    var idx: usize = 0;
    while (idx < m * n) : (idx += 1) A.data[idx] = @sin(@as(f64, @floatFromInt(idx + 1))) * 0.7 + @cos(@as(f64, @floatFromInt(idx * 2)));
    var res = try bidiagonalize(allocator, A);
    defer res.deinit(allocator);
    // U,V orthogonal: U^T U = I
    var Ut = try Matrix.transpose(allocator, res.u);
    defer Ut.deinit(allocator);
    var UtU = try Matrix.mul(allocator, Ut, res.u);
    defer UtU.deinit(allocator);
    var I = try Matrix.identity(allocator, m);
    defer I.deinit(allocator);
    var i: usize = 0;
    while (i < m * m) : (i += 1) try testing.expect(approxEqual(UtU.data[i], I.data[i], 1e-9));
    var Vt = try Matrix.transpose(allocator, res.v);
    defer Vt.deinit(allocator);
    var VtV = try Matrix.mul(allocator, Vt, res.v);
    defer VtV.deinit(allocator);
    var In = try Matrix.identity(allocator, n);
    defer In.deinit(allocator);
    i = 0;
    while (i < n * n) : (i += 1) try testing.expect(approxEqual(VtV.data[i], In.data[i], 1e-9));
    // reconstruct A = U B V^T
    var BVt = try Matrix.mul(allocator, res.b, Vt);
    defer BVt.deinit(allocator);
    var UB = try Matrix.mul(allocator, res.u, BVt);
    defer UB.deinit(allocator);
    i = 0;
    while (i < m * n) : (i += 1) try testing.expect(approxEqual(UB.data[i], A.data[i], 1e-7));
}

test "bidiagonalization rectangular tall" {
    const allocator = testing.allocator;
    var A = try Matrix.init(allocator, 3, 5);
    defer A.deinit(allocator);
    var idx: usize = 0;
    while (idx < 15) : (idx += 1) A.data[idx] = @as(f64, @floatFromInt(idx)) * 0.5 - 2.0;
    var res = try bidiagonalize(allocator, A);
    defer res.deinit(allocator);
    try testing.expectEqual(@as(usize, 3), res.u.rows);
    try testing.expectEqual(@as(usize, 5), res.v.cols);
    // reconstruct
    var Vt = try Matrix.transpose(allocator, res.v);
    defer Vt.deinit(allocator);
    var BVt = try Matrix.mul(allocator, res.b, Vt);
    defer BVt.deinit(allocator);
    var UB = try Matrix.mul(allocator, res.u, BVt);
    defer UB.deinit(allocator);
    var i: usize = 0;
    while (i < 15) : (i += 1) try testing.expect(approxEqual(UB.data[i], A.data[i], 1e-7));
}

test "secular equation value" {
    const d = [_]f64{ 1.0, 2.0 };
    const z = [_]f64{ 0.5, 0.5 };
    // at lambda=0: 1 - (0.25/1 + 0.25/4) = 1 - 0.3125 = 0.6875
    try testing.expect(approxEqual(secularEq(&d, &z, 0.0), 0.6875, 1e-12));
    try testing.expect(approxEqual(secularDeriv(&d, &z, 0.0), 0.0, 1e-12));
    // derivative nonzero away from 0
    const der = secularDeriv(&d, &z, 0.5);
    try testing.expect(@abs(der) > 0);
}

test "secular root bisection" {
    const d = [_]f64{ 1.0, 3.0 };
    const z = [_]f64{ 1.0, 1.0 };
    // root between 1 and 3
    const f1 = secularEq(&d, &z, 1.1);
    const f3 = secularEq(&d, &z, 2.9);
    try testing.expect(f1 * f3 < 0);
    const root = bisectRoot(&d, &z, 1.1, 2.9, 60);
    try testing.expect(approxEqual(secularEq(&d, &z, root), 0.0, 1e-8));
    try testing.expect(root > 1.0 and root < 3.0);
}

test "secular newton refinement" {
    const d = [_]f64{2.0};
    const z = [_]f64{0.3};
    // single term: 1 - 0.09/(4 - x^2)=0 => 4 - x^2 = 0.09 => x^2=3.91
    const root = @sqrt(3.91);
    const est = newtonRoot(&d, &z, 1.97, 20);
    try testing.expect(approxEqual(est, root, 1e-9));
    try testing.expect(approxEqual(secularEq(&d, &z, est), 0.0, 1e-9));
}

test "bidiagonalization zero matrix" {
    const allocator = testing.allocator;
    var A = try Matrix.init(allocator, 3, 3);
    defer A.deinit(allocator);
    // all zeros
    var res = try bidiagonalize(allocator, A);
    defer res.deinit(allocator);
    try testing.expect(approxEqual(res.b.frobeniusNorm(), 0.0, 1e-12));
    // U,V still orthogonal
    var Ut = try Matrix.transpose(allocator, res.u);
    defer Ut.deinit(allocator);
    var UtU = try Matrix.mul(allocator, Ut, res.u);
    defer UtU.deinit(allocator);
    var I = try Matrix.identity(allocator, 3);
    defer I.deinit(allocator);
    var i: usize = 0;
    while (i < 9) : (i += 1) try testing.expect(approxEqual(UtU.data[i], I.data[i], 1e-9));
}

test "bidiagonalization single element" {
    const allocator = testing.allocator;
    var A = try Matrix.init(allocator, 1, 1);
    defer A.deinit(allocator);
    A.set(0, 0, 7.25);
    var res = try bidiagonalize(allocator, A);
    defer res.deinit(allocator);
    try testing.expect(approxEqual(res.b.get(0, 0), 7.25, 1e-12));
    try testing.expect(approxEqual(res.u.get(0, 0), 1.0, 1e-12));
    try testing.expect(approxEqual(res.v.get(0, 0), 1.0, 1e-12));
}

test "matrix addScaled" {
    const allocator = testing.allocator;
    var A = try Matrix.init(allocator, 2, 2);
    defer A.deinit(allocator);
    A.data[0] = 1;
    A.data[1] = 2;
    A.data[2] = 3;
    A.data[3] = 4;
    var B = try A.clone(allocator);
    defer B.deinit(allocator);
    A.addScaled(2.0, B);
    try testing.expect(approxEqual(A.data[0], 3.0, 1e-12));
    try testing.expect(approxEqual(A.data[3], 12.0, 1e-12));
    try testing.expect(approxEqual(B.data[0], 1.0, 1e-12));
}

test "bidiagonalization mutation guard residual" {
    const allocator = testing.allocator;
    var A = try Matrix.init(allocator, 2, 2);
    defer A.deinit(allocator);
    A.set(0, 0, 1.0);
    A.set(0, 1, 2.0);
    A.set(1, 0, 3.0);
    A.set(1, 1, 4.0);
    var res = try bidiagonalize(allocator, A);
    defer res.deinit(allocator);
    var Vt = try Matrix.transpose(allocator, res.v);
    defer Vt.deinit(allocator);
    var BVt = try Matrix.mul(allocator, res.b, Vt);
    defer BVt.deinit(allocator);
    var UB = try Matrix.mul(allocator, res.u, BVt);
    defer UB.deinit(allocator);
    var i: usize = 0;
    while (i < 4) : (i += 1) try testing.expect(approxEqual(UB.data[i], A.data[i], 1e-9));
    // superdiag present
    try testing.expect(@abs(res.b.get(0, 1)) > 1e-9);
}
