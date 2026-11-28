//! TOPIC: [tensors and linear algebra] Björck-Pereyra O(n^2) Vandermonde primal and dual linear system solver

const std = @import("std");

/// Evaluate polynomial sum_k coeffs[k] * x^k via Horner's method.
fn evalPoly(coeffs: []const f64, x: f64) f64 {
    var acc: f64 = 0.0;
    var i: usize = coeffs.len;
    while (i > 0) {
        i -= 1;
        acc = acc * x + coeffs[i];
    }
    return acc;
}

/// Björck-Pereyra O(n^2) solver for Vandermonde linear systems.
///
/// Primal: V a = b,  V[i][j] = x[i]^j,  recover monomial coefficients a.
/// Dual:   V^T y = b, sum_i y_i x[i]^j = b[j],  recover nodal weights y.
///
/// Assumes pairwise distinct nodes.  Temporaries are heap-allocated through
/// the supplied allocator; output slices must already have length n.
pub const Vandermonde = struct {
    /// Solve the primal (monomial-coefficient) system in O(n^2).
    pub fn primal(gpa: std.mem.Allocator, n: usize, x: []const f64, b: []const f64, a: []f64) !void {
        if (n == 0) return;
        const xr = x[0..n];
        const br = b[0..n];
        const ar = a[0..n];

        // dd becomes the divided-difference (Newton) coefficient vector c.
        var dd = std.ArrayList(f64).empty;
        defer dd.deinit(gpa);
        try dd.resize(gpa, n);
        for (br, 0..) |v, i| dd.items[i] = v;

        var j: usize = 1;
        while (j < n) {
            var i: usize = n - 1;
            while (i >= j) {
                dd.items[i] = (dd.items[i] - dd.items[i - 1]) / (xr[i] - xr[i - j]);
                i -= 1;
            }
            j += 1;
        }

        // q holds the running Newton basis Q_k = prod_{r<k}(t - x_r).
        var q = std.ArrayList(f64).empty;
        defer q.deinit(gpa);
        try q.resize(gpa, n);
        for (q.items) |*item| item.* = 0.0;
        q.items[0] = 1.0;

        for (ar) |*item| item.* = 0.0;

        var k: usize = 0;
        while (k < n) {
            const ck = dd.items[k];
            var i: usize = 0;
            while (i <= k) {
                ar[i] += ck * q.items[i];
                i += 1;
            }
            if (k + 1 < n) {
                // Q_{k+1} = Q_k * (t - x_k), updated in place high-to-low.
                var m: usize = k + 1;
                while (m > 0) {
                    q.items[m] = q.items[m - 1] - xr[k] * q.items[m];
                    m -= 1;
                }
                q.items[0] = -xr[k] * q.items[0];
            }
            k += 1;
        }
    }

    /// Solve the dual (nodal-weight) system in O(n^2).
    ///
    /// Given moments b[j] = sum_i y_i x_i^j, recovers y_i via
    /// y_i = N(x_i) / D'(x_i) where D = prod(t - x_i) and N is the
    /// polynomial part of D(t) * sum_j b[j] t^{-j-1}.
    pub fn dual(gpa: std.mem.Allocator, n: usize, x: []const f64, b: []const f64, y: []f64) !void {
        if (n == 0) return;
        const xr = x[0..n];
        const br = b[0..n];
        const yr = y[0..n];

        // d[m] = coefficient of t^m in D(t) = prod_{r=0}^{n-1}(t - x_r), d[n] = 1.
        var d = std.ArrayList(f64).empty;
        defer d.deinit(gpa);
        try d.resize(gpa, n + 1);
        for (d.items) |*item| item.* = 0.0;
        d.items[0] = 1.0;
        var deg: usize = 0;
        var k: usize = 0;
        while (k < n) {
            var m: usize = deg + 1;
            while (m > 0) {
                d.items[m] = d.items[m - 1] - xr[k] * d.items[m];
                m -= 1;
            }
            d.items[0] = -xr[k] * d.items[0];
            deg += 1;
            k += 1;
        }

        // N[k] = sum_{j=0}^{n-1-k} d[k+j+1] * b[j]  (polynomial part of D*B).
        var N = std.ArrayList(f64).empty;
        defer N.deinit(gpa);
        try N.resize(gpa, n);
        for (N.items) |*item| item.* = 0.0;
        var kn: usize = 0;
        while (kn < n) {
            var acc: f64 = 0.0;
            var j: usize = 0;
            while (j <= n - 1 - kn) {
                acc += d.items[kn + j + 1] * br[j];
                j += 1;
            }
            N.items[kn] = acc;
            kn += 1;
        }

        var i: usize = 0;
        while (i < n) {
            // Horner: evaluate N at x_i from high degree down.
            var ni: f64 = N.items[n - 1];
            var kk: usize = n - 1;
            while (kk > 0) {
                kk -= 1;
                ni = ni * xr[i] + N.items[kk];
            }
            // D'(x_i) = prod_{r != i} (x_i - x_r).
            var dprime: f64 = 1.0;
            var r: usize = 0;
            while (r < n) {
                if (r != i) dprime *= xr[i] - xr[r];
                r += 1;
            }
            yr[i] = ni / dprime;
            i += 1;
        }
    }
};

test "primal n=1" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{2.0};
    const b = &[_]f64{5.0};
    var a: [1]f64 = @splat(0.0);
    try Vandermonde.primal(gpa, 1, x[0..], b[0..], a[0..]);
    try std.testing.expectEqual(5.0, a[0]);
    try std.testing.expectApproxEqAbs(5.0, evalPoly(a[0..], 2.0), 1e-12);
    try std.testing.expect(std.math.isFinite(a[0]));
}

test "primal n=2 known" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{ 1.0, 2.0 };
    const b = &[_]f64{ 3.0, 5.0 };
    var a: [2]f64 = @splat(0.0);
    try Vandermonde.primal(gpa, 2, x[0..], b[0..], a[0..]);
    try std.testing.expectEqual(1.0, a[0]);
    try std.testing.expectEqual(2.0, a[1]);
    try std.testing.expectApproxEqAbs(3.0, evalPoly(a[0..], 1.0), 1e-12);
    try std.testing.expectApproxEqAbs(5.0, evalPoly(a[0..], 2.0), 1e-12);
}

test "primal n=3 known" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{ 0.0, 1.0, 2.0 };
    const b = &[_]f64{ 1.0, 2.0, 5.0 };
    var a: [3]f64 = @splat(0.0);
    try Vandermonde.primal(gpa, 3, x[0..], b[0..], a[0..]);
    try std.testing.expectEqual(1.0, a[0]);
    try std.testing.expectEqual(0.0, a[1]);
    try std.testing.expectEqual(1.0, a[2]);
    try std.testing.expectApproxEqAbs(5.0, evalPoly(a[0..], 2.0), 1e-12);
}

test "primal recover polynomial coefficients n=4" {
    const gpa = std.testing.allocator;
    // p(t) = t^3 - 2t + 1  ->  a = [1, -2, 0, 1]
    const x = &[_]f64{ -1.0, 0.0, 1.0, 2.0 };
    const b = &[_]f64{ 2.0, 1.0, 0.0, 5.0 };
    var a: [4]f64 = @splat(0.0);
    try Vandermonde.primal(gpa, 4, x[0..], b[0..], a[0..]);
    try std.testing.expectApproxEqAbs(1.0, a[0], 1e-9);
    try std.testing.expectApproxEqAbs(-2.0, a[1], 1e-9);
    try std.testing.expectApproxEqAbs(0.0, a[2], 1e-9);
    try std.testing.expectApproxEqAbs(1.0, a[3], 1e-9);
    var i: usize = 0;
    while (i < 4) {
        try std.testing.expectApproxEqAbs(b[i], evalPoly(a[0..], x[i]), 1e-9);
        i += 1;
    }
}

test "primal round-trip n=5" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{ 0.5, 1.5, 2.5, 3.5, 4.5 };
    const b = &[_]f64{ 3.0, -1.0, 4.0, 0.0, 2.0 };
    var a: [5]f64 = @splat(0.0);
    try Vandermonde.primal(gpa, 5, x[0..], b[0..], a[0..]);
    var i: usize = 0;
    while (i < 5) {
        const v = evalPoly(a[0..], x[i]);
        try std.testing.expectApproxEqAbs(b[i], v, 1e-9);
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(v == v);
        i += 1;
    }
}

test "dual n=1" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{3.0};
    const b = &[_]f64{7.0};
    var y: [1]f64 = @splat(0.0);
    try Vandermonde.dual(gpa, 1, x[0..], b[0..], y[0..]);
    try std.testing.expectEqual(7.0, y[0]);
    try std.testing.expectApproxEqAbs(7.0, y[0] * 1.0, 1e-12);
    try std.testing.expect(std.math.isFinite(y[0]));
}

test "dual n=2 known" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{ 1.0, 2.0 };
    const b = &[_]f64{ 3.0, 5.0 };
    var y: [2]f64 = @splat(0.0);
    try Vandermonde.dual(gpa, 2, x[0..], b[0..], y[0..]);
    try std.testing.expectEqual(1.0, y[0]);
    try std.testing.expectEqual(2.0, y[1]);
    try std.testing.expectApproxEqAbs(3.0, y[0] + y[1], 1e-12);
    try std.testing.expectApproxEqAbs(5.0, y[0] * 1.0 + y[1] * 2.0, 1e-12);
}

test "dual n=3 known" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{ 0.0, 1.0, 2.0 };
    const b = &[_]f64{ 1.0, 2.0, 5.0 };
    var y: [3]f64 = @splat(0.0);
    try Vandermonde.dual(gpa, 3, x[0..], b[0..], y[0..]);
    try std.testing.expectApproxEqAbs(0.5, y[0], 1e-9);
    try std.testing.expectApproxEqAbs(-1.0, y[1], 1e-9);
    try std.testing.expectApproxEqAbs(1.5, y[2], 1e-9);
    try std.testing.expectApproxEqAbs(1.0, y[0] + y[1] + y[2], 1e-9);
    try std.testing.expectApproxEqAbs(2.0, y[1] * 1.0 + y[2] * 2.0, 1e-9);
}

test "dual recover known weights n=3" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{ 1.0, 2.0, 3.0 };
    const y_true = &[_]f64{ 1.0, 2.0, 3.0 };
    var b: [3]f64 = @splat(0.0);
    var j: usize = 0;
    while (j < 3) {
        var acc: f64 = 0.0;
        var i: usize = 0;
        while (i < 3) {
            var xp: f64 = 1.0;
            var p: usize = 0;
            while (p < j) {
                xp *= x[i];
                p += 1;
            }
            acc += y_true[i] * xp;
            i += 1;
        }
        b[j] = acc;
        j += 1;
    }
    var y: [3]f64 = @splat(0.0);
    try Vandermonde.dual(gpa, 3, x[0..], b[0..], y[0..]);
    var k: usize = 0;
    while (k < 3) {
        try std.testing.expectApproxEqAbs(y_true[k], y[k], 1e-9);
        k += 1;
    }
    j = 0;
    while (j < 3) {
        var acc: f64 = 0.0;
        var i: usize = 0;
        while (i < 3) {
            var xp: f64 = 1.0;
            var p: usize = 0;
            while (p < j) {
                xp *= x[i];
                p += 1;
            }
            acc += y[i] * xp;
            i += 1;
        }
        try std.testing.expectApproxEqAbs(b[j], acc, 1e-9);
        j += 1;
    }
}

test "dual round-trip n=4" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{ 0.25, 0.75, 1.25, 1.75 };
    const b = &[_]f64{ 2.0, 1.0, 3.0, 0.5 };
    var y: [4]f64 = @splat(0.0);
    try Vandermonde.dual(gpa, 4, x[0..], b[0..], y[0..]);
    var j: usize = 0;
    while (j < 4) {
        var acc: f64 = 0.0;
        var i: usize = 0;
        while (i < 4) {
            var xp: f64 = 1.0;
            var p: usize = 0;
            while (p < j) {
                xp *= x[i];
                p += 1;
            }
            acc += y[i] * xp;
            i += 1;
        }
        try std.testing.expectApproxEqAbs(b[j], acc, 1e-7);
        try std.testing.expect(std.math.isFinite(acc));
        j += 1;
    }
}

test "primal recover coefficients n=6" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{ -2.0, -1.0, 0.0, 1.0, 2.0, 3.0 };
    const a_true = &[_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    var b: [6]f64 = @splat(0.0);
    var i: usize = 0;
    while (i < 6) {
        b[i] = evalPoly(a_true[0..], x[i]);
        i += 1;
    }
    var a: [6]f64 = @splat(0.0);
    try Vandermonde.primal(gpa, 6, x[0..], b[0..], a[0..]);
    var k: usize = 0;
    while (k < 6) {
        try std.testing.expectApproxEqAbs(a_true[k], a[k], 1e-7);
        k += 1;
    }
    i = 0;
    while (i < 6) {
        try std.testing.expectApproxEqAbs(b[i], evalPoly(a[0..], x[i]), 1e-7);
        i += 1;
    }
}

test "dual round-trip n=6" {
    const gpa = std.testing.allocator;
    const x = &[_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    const y_true = &[_]f64{ 1.0, -1.0, 2.0, -2.0, 3.0, -3.0 };
    var b: [6]f64 = @splat(0.0);
    var j: usize = 0;
    while (j < 6) {
        var acc: f64 = 0.0;
        var i: usize = 0;
        while (i < 6) {
            var xp: f64 = 1.0;
            var p: usize = 0;
            while (p < j) {
                xp *= x[i];
                p += 1;
            }
            acc += y_true[i] * xp;
            i += 1;
        }
        b[j] = acc;
        j += 1;
    }
    var y: [6]f64 = @splat(0.0);
    try Vandermonde.dual(gpa, 6, x[0..], b[0..], y[0..]);
    var k: usize = 0;
    while (k < 6) {
        try std.testing.expectApproxEqAbs(y_true[k], y[k], 1e-7);
        k += 1;
    }
    j = 0;
    while (j < 6) {
        var acc: f64 = 0.0;
        var i: usize = 0;
        while (i < 6) {
            var xp: f64 = 1.0;
            var p: usize = 0;
            while (p < j) {
                xp *= x[i];
                p += 1;
            }
            acc += y[i] * xp;
            i += 1;
        }
        try std.testing.expectApproxEqAbs(b[j], acc, 1e-6);
        j += 1;
    }
}
