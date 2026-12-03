//! TOPIC: [ml and neural nets] Successor Representation Linear Reward Transfer
const std = @import("std");

pub const SrError = error{ InvalidGamma, InvalidTransition, Singular };

fn solve(gpa: std.mem.Allocator, a_in: []const f64, b_in: []const f64, n: usize, nrhs: usize) ![]f64 {
    const a = try gpa.dupe(f64, a_in);
    defer gpa.free(a);
    const b = try gpa.dupe(f64, b_in);
    errdefer gpa.free(b);
    var col: usize = 0;
    while (col < n) : (col += 1) {
        var piv = col;
        var best = @abs(a[col * n + col]);
        var r = col + 1;
        while (r < n) : (r += 1) {
            const v = @abs(a[r * n + col]);
            if (v > best) {
                best = v;
                piv = r;
            }
        }
        if (best < 1e-12) return error.Singular;
        if (piv != col) {
            var c = col;
            while (c < n) : (c += 1) {
                const t = a[col * n + c];
                a[col * n + c] = a[piv * n + c];
                a[piv * n + c] = t;
            }
            var k: usize = 0;
            while (k < nrhs) : (k += 1) {
                const t = b[col * nrhs + k];
                b[col * nrhs + k] = b[piv * nrhs + k];
                b[piv * nrhs + k] = t;
            }
        }
        const inv = 1.0 / a[col * n + col];
        var r2 = col + 1;
        while (r2 < n) : (r2 += 1) {
            const f = a[r2 * n + col] * inv;
            if (f != 0.0) {
                var c = col;
                while (c < n) : (c += 1) a[r2 * n + c] -= f * a[col * n + c];
                var k: usize = 0;
                while (k < nrhs) : (k += 1) b[r2 * nrhs + k] -= f * b[col * nrhs + k];
            }
        }
    }
    var r = n;
    while (r > 0) {
        r -= 1;
        const inv = 1.0 / a[r * n + r];
        var k: usize = 0;
        while (k < nrhs) : (k += 1) b[r * nrhs + k] *= inv;
        var rr = r;
        while (rr > 0) {
            rr -= 1;
            const f = a[rr * n + r];
            if (f != 0.0) {
                var k2: usize = 0;
                while (k2 < nrhs) : (k2 += 1) b[rr * nrhs + k2] -= f * b[r * nrhs + k2];
            }
        }
    }
    return b;
}

pub fn successor(gpa: std.mem.Allocator, p: []const f64, n: usize, gamma: f64) ![]f64 {
    if (!std.math.isFinite(gamma) or gamma < 0.0 or gamma > 1.0) return error.InvalidGamma;
    if (p.len != n * n) return error.InvalidTransition;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var sum: f64 = 0.0;
        var j: usize = 0;
        while (j < n) : (j += 1) {
            const x = p[i * n + j];
            if (!std.math.isFinite(x) or x < -1e-12) return error.InvalidTransition;
            sum += x;
        }
        if (@abs(sum - 1.0) > 1e-9) return error.InvalidTransition;
    }
    const a = try gpa.alloc(f64, n * n);
    defer gpa.free(a);
    const ident = try gpa.alloc(f64, n * n);
    defer gpa.free(ident);
    i = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < n) : (j += 1) {
            const diag: f64 = if (i == j) 1.0 else 0.0;
            a[i * n + j] = diag - gamma * p[i * n + j];
            ident[i * n + j] = diag;
        }
    }
    return solve(gpa, a, ident, n, n);
}

pub fn matVec(gpa: std.mem.Allocator, a: []const f64, x: []const f64, n: usize) ![]f64 {
    if (a.len != n * n or x.len != n) return error.InvalidTransition;
    const out = try gpa.alloc(f64, n);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var acc: f64 = 0.0;
        var j: usize = 0;
        while (j < n) : (j += 1) acc += a[i * n + j] * x[j];
        out[i] = acc;
    }
    return out;
}

pub fn valueFromRewards(gpa: std.mem.Allocator, sr: []const f64, r: []const f64, n: usize) ![]f64 {
    return matVec(gpa, sr, r, n);
}

pub fn fitRidge(gpa: std.mem.Allocator, phi: []const f64, r: []const f64, n: usize, d: usize, lambda: f64) ![]f64 {
    if (phi.len != n * d or r.len != n or lambda < 0.0) return error.InvalidTransition;
    const a = try gpa.alloc(f64, d * d);
    defer gpa.free(a);
    const b = try gpa.alloc(f64, d);
    defer gpa.free(b);
    @memset(a, 0.0);
    @memset(b, 0.0);
    var k: usize = 0;
    while (k < n) : (k += 1) {
        var i: usize = 0;
        while (i < d) : (i += 1) {
            b[i] += phi[k * d + i] * r[k];
            var j: usize = 0;
            while (j < d) : (j += 1) a[i * d + j] += phi[k * d + i] * phi[k * d + j];
        }
    }
    var i: usize = 0;
    while (i < d) : (i += 1) a[i * d + i] += lambda;
    return solve(gpa, a, b, d, 1);
}

pub fn predictRewards(gpa: std.mem.Allocator, phi: []const f64, w: []const f64, n: usize, d: usize) ![]f64 {
    if (phi.len != n * d or w.len != d) return error.InvalidTransition;
    const out = try gpa.alloc(f64, n);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var acc: f64 = 0.0;
        var j: usize = 0;
        while (j < d) : (j += 1) acc += phi[i * d + j] * w[j];
        out[i] = acc;
    }
    return out;
}

pub fn predictValues(gpa: std.mem.Allocator, sr: []const f64, phi: []const f64, w: []const f64, n: usize, d: usize) ![]f64 {
    const rhat = try predictRewards(gpa, phi, w, n, d);
    defer gpa.free(rhat);
    return matVec(gpa, sr, rhat, n);
}

pub fn valueShift(gpa: std.mem.Allocator, sr: []const f64, phi: []const f64, dw: []const f64, n: usize, d: usize) ![]f64 {
    const dr = try predictRewards(gpa, phi, dw, n, d);
    defer gpa.free(dr);
    return matVec(gpa, sr, dr, n);
}

test "identity dynamics successor is scaled identity" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 1.0, 0.0, 0.0, 1.0 };
    const sr = try successor(gpa, &p, 2, 0.5);
    defer gpa.free(sr);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), sr[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), sr[3], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), sr[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), sr[2], 1e-12);
}

test "absorbing chain matches analytic discounted occupancy" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.0, 1.0, 0.0, 1.0 };
    const sr = try successor(gpa, &p, 2, 0.9);
    defer gpa.free(sr);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), sr[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 9.0), sr[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), sr[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), sr[3], 1e-12);
}

test "values are linear in rewards through SR" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.0, 1.0, 0.0, 1.0 };
    const sr = try successor(gpa, &p, 2, 0.9);
    defer gpa.free(sr);
    const r = [_]f64{ 1.0, 2.0 };
    const v = try valueFromRewards(gpa, sr, &r, 2);
    defer gpa.free(v);
    try std.testing.expectApproxEqAbs(@as(f64, 19.0), v[0], 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), v[1], 1e-10);
    try std.testing.expect(std.math.isFinite(v[0]));
}

test "ridge regression recovers linear reward weights" {
    const gpa = std.testing.allocator;
    const phi = [_]f64{ 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0 };
    const w_true = [_]f64{ 3.0, -2.0 };
    const r = [_]f64{ 3.0, -2.0, 1.0, 4.0 };
    const w = try fitRidge(gpa, &phi, &r, 4, 2, 1e-9);
    defer gpa.free(w);
    try std.testing.expectApproxEqAbs(w_true[0], w[0], 1e-6);
    try std.testing.expectApproxEqAbs(w_true[1], w[1], 1e-6);
    const rhat = try predictRewards(gpa, &phi, w, 4, 2);
    defer gpa.free(rhat);
    try std.testing.expectApproxEqAbs(r[2], rhat[2], 1e-6);
}

test "linear reward transfer equals recomputing values" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.0, 1.0, 0.0, 1.0 };
    const sr = try successor(gpa, &p, 2, 0.9);
    defer gpa.free(sr);
    const phi = [_]f64{ 1.0, 0.0, 0.0, 1.0 };
    const w1 = [_]f64{ 1.0, 2.0 };
    const dw = [_]f64{ 0.5, -1.0 };
    const w2 = [_]f64{ w1[0] + dw[0], w1[1] + dw[1] };
    const v1 = try predictValues(gpa, sr, &phi, &w1, 2, 2);
    defer gpa.free(v1);
    const v2 = try predictValues(gpa, sr, &phi, &w2, 2, 2);
    defer gpa.free(v2);
    const dv = try valueShift(gpa, sr, &phi, &dw, 2, 2);
    defer gpa.free(dv);
    try std.testing.expectApproxEqAbs(v2[0] - v1[0], dv[0], 1e-10);
    try std.testing.expectApproxEqAbs(v2[1] - v1[1], dv[1], 1e-10);
    try std.testing.expect(dv[0] != 0.0);
}

test "invalid dynamics and gamma are rejected" {
    const gpa = std.testing.allocator;
    const bad_gamma = [_]f64{ 1.0, 0.0, 0.0, 1.0 };
    try std.testing.expectError(error.InvalidGamma, successor(gpa, &bad_gamma, 2, 1.5));
    const bad_row = [_]f64{ 0.5, 0.0, 0.0, 1.0 };
    try std.testing.expectError(error.InvalidTransition, successor(gpa, &bad_row, 2, 0.9));
    const identity = [_]f64{ 1.0, 0.0, 0.0, 1.0 };
    try std.testing.expectError(error.Singular, successor(gpa, &identity, 2, 1.0));
}

test "direct solver handles multiple right hand sides" {
    const gpa = std.testing.allocator;
    const a = [_]f64{ 2.0, 0.0, 0.0, 4.0 };
    const b = [_]f64{ 1.0, 0.0, 0.0, 1.0 };
    const x = try solve(gpa, &a, &b, 2, 2);
    defer gpa.free(x);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), x[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), x[3], 1e-12);
    const singular = [_]f64{ 1.0, 1.0, 1.0, 1.0 };
    try std.testing.expectError(error.Singular, solve(gpa, &singular, &b, 2, 2));
}

test "stochastic three state SR rows sum to horizon" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.7, 0.2, 0.1, 0.0, 0.5, 0.5, 0.2, 0.3, 0.5 };
    const gamma = 0.8;
    const sr = try successor(gpa, &p, 3, gamma);
    defer gpa.free(sr);
    const horizon = 1.0 / (1.0 - gamma);
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        const row_sum = sr[i * 3] + sr[i * 3 + 1] + sr[i * 3 + 2];
        try std.testing.expectApproxEqAbs(horizon, row_sum, 1e-9);
        try std.testing.expect(sr[i * 3] >= 0.0);
        try std.testing.expect(std.math.isFinite(sr[i * 3 + 2]));
    }
}

test "SR satisfies the defining linear system" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.7, 0.2, 0.1, 0.0, 0.5, 0.5, 0.2, 0.3, 0.5 };
    const gamma = 0.8;
    const sr = try successor(gpa, &p, 3, gamma);
    defer gpa.free(sr);
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        var j: usize = 0;
        while (j < 3) : (j += 1) {
            var acc: f64 = sr[i * 3 + j];
            var k: usize = 0;
            while (k < 3) : (k += 1) acc -= gamma * p[i * 3 + k] * sr[k * 3 + j];
            const expect: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expect, acc, 1e-10);
        }
    }
}

test "values satisfy the Bellman equation" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.7, 0.2, 0.1, 0.0, 0.5, 0.5, 0.2, 0.3, 0.5 };
    const gamma = 0.8;
    const sr = try successor(gpa, &p, 3, gamma);
    defer gpa.free(sr);
    const r = [_]f64{ 1.0, -0.5, 2.0 };
    const v = try valueFromRewards(gpa, sr, &r, 3);
    defer gpa.free(v);
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        var pv: f64 = 0.0;
        var j: usize = 0;
        while (j < 3) : (j += 1) pv += p[i * 3 + j] * v[j];
        try std.testing.expectApproxEqAbs(r[i] + gamma * pv, v[i], 1e-9);
    }
}

test "gamma zero successor is the identity" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.7, 0.2, 0.1, 0.0, 0.5, 0.5, 0.2, 0.3, 0.5 };
    const sr = try successor(gpa, &p, 3, 0.0);
    defer gpa.free(sr);
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        var j: usize = 0;
        while (j < 3) : (j += 1) {
            const expect: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expect, sr[i * 3 + j], 1e-12);
        }
    }
}

test "deterministic cycle SR matches closed form" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.0, 1.0, 1.0, 0.0 };
    const sr = try successor(gpa, &p, 2, 0.5);
    defer gpa.free(sr);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 / 3.0), sr[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 3.0), sr[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 3.0), sr[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 / 3.0), sr[3], 1e-12);
}

test "ridge with unit lambda matches closed form solution" {
    const gpa = std.testing.allocator;
    const phi = [_]f64{ 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0 };
    const r = [_]f64{ 3.0, -2.0, 1.0, 4.0 };
    const w = try fitRidge(gpa, &phi, &r, 4, 2, 1.0);
    defer gpa.free(w);
    try std.testing.expectApproxEqAbs(@as(f64, 39.0 / 19.0), w[0], 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, -15.0 / 19.0), w[1], 1e-10);
    const w0 = try fitRidge(gpa, &phi, &r, 4, 2, 0.0);
    defer gpa.free(w0);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), w0[0], 1e-8);
    try std.testing.expectApproxEqAbs(@as(f64, -2.0), w0[1], 1e-8);
    try std.testing.expect(@abs(w[0]) < @abs(w0[0]));
}

test "matVec computes exact non-symmetric product" {
    const gpa = std.testing.allocator;
    const a = [_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0 };
    const x = [_]f64{ 1.0, -1.0, 2.0 };
    const y = try matVec(gpa, &a, &x, 3);
    defer gpa.free(y);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), y[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 11.0), y[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 19.0), y[2], 1e-12);
}

test "solver pivots rows for zero leading diagonal" {
    const gpa = std.testing.allocator;
    const a = [_]f64{ 0.0, 2.0, 3.0, 0.0 };
    const b = [_]f64{ 6.0, 9.0 };
    const x = try solve(gpa, &a, &b, 2, 1);
    defer gpa.free(x);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), x[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), x[1], 1e-12);
}

test "valueShift matches exact SR times reward delta" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.0, 1.0, 0.0, 1.0 };
    const sr = try successor(gpa, &p, 2, 0.9);
    defer gpa.free(sr);
    const phi = [_]f64{ 1.0, 0.0, 0.0, 1.0 };
    const dw = [_]f64{ 0.5, -1.0 };
    const dv = try valueShift(gpa, sr, &phi, &dw, 2, 2);
    defer gpa.free(dv);
    try std.testing.expectApproxEqAbs(@as(f64, -8.5), dv[0], 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, -10.0), dv[1], 1e-10);
}

test "predictRewards reproduces training rewards exactly" {
    const gpa = std.testing.allocator;
    const phi = [_]f64{ 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0 };
    const w = [_]f64{ 3.0, -2.0 };
    const rhat = try predictRewards(gpa, &phi, &w, 4, 2);
    defer gpa.free(rhat);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), rhat[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -2.0), rhat[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), rhat[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), rhat[3], 1e-12);
}

test "valueFromRewards is linear in the reward vector" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 0.0, 1.0, 0.0, 1.0 };
    const sr = try successor(gpa, &p, 2, 0.9);
    defer gpa.free(sr);
    const r1 = [_]f64{ 1.0, 0.0 };
    const r2 = [_]f64{ 0.0, 1.0 };
    const rsum = [_]f64{ 1.0, 1.0 };
    const v1 = try valueFromRewards(gpa, sr, &r1, 2);
    defer gpa.free(v1);
    const v2 = try valueFromRewards(gpa, sr, &r2, 2);
    defer gpa.free(v2);
    const vs = try valueFromRewards(gpa, sr, &rsum, 2);
    defer gpa.free(vs);
    try std.testing.expectApproxEqAbs(v1[0] + v2[0], vs[0], 1e-12);
    try std.testing.expectApproxEqAbs(v1[1] + v2[1], vs[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), v1[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 9.0), v2[0], 1e-12);
}

test "invalid inputs are rejected across the API" {
    const gpa = std.testing.allocator;
    const p = [_]f64{ 1.0, 0.0, 0.0, 1.0 };
    try std.testing.expectError(error.InvalidGamma, successor(gpa, &p, 2, -0.1));
    try std.testing.expectError(error.InvalidGamma, successor(gpa, &p, 2, std.math.nan(f64)));
    const neg = [_]f64{ 1.2, -0.2, 0.0, 1.0 };
    try std.testing.expectError(error.InvalidTransition, successor(gpa, &neg, 2, 0.5));
    const short = [_]f64{ 1.0, 0.0, 0.0 };
    try std.testing.expectError(error.InvalidTransition, successor(gpa, &short, 2, 0.5));
    const phi = [_]f64{ 1.0, 0.0 };
    const r = [_]f64{1.0};
    try std.testing.expectError(error.InvalidTransition, fitRidge(gpa, &phi, &r, 1, 2, -1.0));
    try std.testing.expectError(error.InvalidTransition, matVec(gpa, &p, &[_]f64{1.0}, 2));
}
