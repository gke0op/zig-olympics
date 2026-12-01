//! TOPIC: [probabilistic and bayesian] MARS forward hinge-pair knot builder with backward GCV pruning

const std = @import("std");

pub const Hinge = struct {
    knot: f64,
    side: f64,
    parent: usize,
};

pub const Model = struct {
    hinges: []Hinge,
    coeffs: []f64,
    gcv: f64,

    pub fn deinit(self: *Model, gpa: std.mem.Allocator) void {
        gpa.free(self.hinges);
        gpa.free(self.coeffs);
    }
};

pub fn evalBasis(hinges: []const Hinge, idx: usize, x: f64) f64 {
    if (idx == 0) return 1.0;
    const h = hinges[idx - 1];
    const pv = evalBasis(hinges, h.parent, x);
    const hv = if (h.side > 0.0) @max(0.0, x - h.knot) else @max(0.0, h.knot - x);
    return pv * hv;
}

pub fn solveLinear(A: []f64, b: []f64, n: usize) bool {
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var piv = i;
        var maxv = @abs(A[i * n + i]);
        var r: usize = i + 1;
        while (r < n) : (r += 1) {
            const v = @abs(A[r * n + i]);
            if (v > maxv) {
                maxv = v;
                piv = r;
            }
        }
        if (maxv < 1e-13) return false;
        if (piv != i) {
            var c: usize = 0;
            while (c < n) : (c += 1) {
                const t = A[i * n + c];
                A[i * n + c] = A[piv * n + c];
                A[piv * n + c] = t;
            }
            const t = b[i];
            b[i] = b[piv];
            b[piv] = t;
        }
        var rr: usize = i + 1;
        while (rr < n) : (rr += 1) {
            const f = A[rr * n + i] / A[i * n + i];
            if (f == 0.0) continue;
            var c: usize = i;
            while (c < n) : (c += 1) A[rr * n + c] -= f * A[i * n + c];
            b[rr] -= f * b[i];
        }
    }
    var ii: usize = n;
    while (ii > 0) {
        ii -= 1;
        var s = b[ii];
        var c: usize = ii + 1;
        while (c < n) : (c += 1) s -= A[ii * n + c] * b[c];
        b[ii] = s / A[ii * n + ii];
    }
    return true;
}

pub fn fitLS(hinges: []const Hinge, x: []const f64, y: []const f64, coeffs: []f64, gpa: std.mem.Allocator) !f64 {
    const n = x.len;
    const p = hinges.len + 1;
    const AtA = try gpa.alloc(f64, p * p);
    defer gpa.free(AtA);
    const Aty = try gpa.alloc(f64, p);
    defer gpa.free(Aty);
    @memset(AtA, 0.0);
    @memset(Aty, 0.0);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        var j: usize = 0;
        while (j < p) : (j += 1) {
            const bj = evalBasis(hinges, j, x[i]);
            Aty[j] += bj * y[i];
            var k: usize = 0;
            while (k < p) : (k += 1) AtA[j * p + k] += bj * evalBasis(hinges, k, x[i]);
        }
    }
    const rhs = try gpa.dupe(f64, Aty);
    defer gpa.free(rhs);
    if (!solveLinear(AtA, rhs, p)) {
        @memset(coeffs, 0.0);
        return std.math.inf(f64);
    }
    @memcpy(coeffs[0..p], rhs);
    var rss: f64 = 0.0;
    i = 0;
    while (i < n) : (i += 1) {
        var pred: f64 = 0.0;
        var j: usize = 0;
        while (j < p) : (j += 1) pred += coeffs[j] * evalBasis(hinges, j, x[i]);
        const r = y[i] - pred;
        rss += r * r;
    }
    return rss;
}

pub fn gcv(rss: f64, n: usize, p: usize, penalty: f64) f64 {
    const nf = @as(f64, @floatFromInt(n));
    const pf = @as(f64, @floatFromInt(p));
    const c = pf + penalty * (pf - 1.0) * 0.5;
    const denom = 1.0 - c / nf;
    if (denom <= 0.0) return std.math.inf(f64);
    return rss / nf / (denom * denom);
}

fn markRemove(hinges: []const Hinge, idx: usize, out: []bool) void {
    if (idx == 0) return;
    out[idx - 1] = true;
    var j: usize = 0;
    while (j < hinges.len) : (j += 1) {
        if (hinges[j].parent == idx) markRemove(hinges, j + 1, out);
    }
}

fn removeBases(gpa: std.mem.Allocator, hinges: []const Hinge, remove: []const bool) ![]Hinge {
    const map = try gpa.alloc(usize, hinges.len + 1);
    defer gpa.free(map);
    map[0] = 0;
    var new_len: usize = 0;
    var i: usize = 0;
    while (i < hinges.len) : (i += 1) {
        if (remove[i]) map[i + 1] = 0 else {
            new_len += 1;
            map[i + 1] = new_len;
        }
    }
    const out = try gpa.alloc(Hinge, new_len);
    i = 0;
    while (i < hinges.len) : (i += 1) {
        if (remove[i]) continue;
        out[map[i + 1] - 1] = .{
            .knot = hinges[i].knot,
            .side = hinges[i].side,
            .parent = map[hinges[i].parent],
        };
    }
    return out;
}

fn collectKnots(gpa: std.mem.Allocator, x: []const f64) ![]f64 {
    const xs = try gpa.dupe(f64, x);
    defer gpa.free(xs);
    std.mem.sort(f64, xs, {}, std.sort.asc(f64));
    var list: std.ArrayList(f64) = .empty;
    defer list.deinit(gpa);
    var i: usize = 1;
    while (i < xs.len) : (i += 1) {
        if (xs[i] > xs[i - 1]) try list.append(gpa, 0.5 * (xs[i] + xs[i - 1]));
    }
    return try list.toOwnedSlice(gpa);
}

pub fn build(gpa: std.mem.Allocator, x: []const f64, y: []const f64, max_terms: usize, penalty: f64) !Model {
    const n = x.len;
    const knots = try collectKnots(gpa, x);
    defer gpa.free(knots);
    var hinges: std.ArrayList(Hinge) = .empty;
    defer hinges.deinit(gpa);
    const coeffs = try gpa.alloc(f64, max_terms + 1);
    defer gpa.free(coeffs);
    var rss = try fitLS(hinges.items, x, y, coeffs, gpa);
    var current_gcv = gcv(rss, n, hinges.items.len + 1, penalty);
    while (hinges.items.len + 2 <= max_terms and knots.len > 0) {
        var best_rss: f64 = rss;
        var best_b: usize = 0;
        var best_t: f64 = 0.0;
        var found = false;
        var b: usize = 0;
        while (b <= hinges.items.len) : (b += 1) {
            for (knots) |t| {
                try hinges.append(gpa, .{ .knot = t, .side = 1.0, .parent = b });
                try hinges.append(gpa, .{ .knot = t, .side = -1.0, .parent = b });
                const r = try fitLS(hinges.items, x, y, coeffs, gpa);
                if (r < best_rss - 1e-9) {
                    best_rss = r;
                    best_b = b;
                    best_t = t;
                    found = true;
                }
                _ = hinges.pop();
                _ = hinges.pop();
            }
        }
        if (!found) break;
        const cand_gcv = gcv(best_rss, n, hinges.items.len + 3, penalty);
        if (cand_gcv >= current_gcv) break;
        try hinges.append(gpa, .{ .knot = best_t, .side = 1.0, .parent = best_b });
        try hinges.append(gpa, .{ .knot = best_t, .side = -1.0, .parent = best_b });
        rss = best_rss;
        current_gcv = cand_gcv;
    }
    rss = try fitLS(hinges.items, x, y, coeffs, gpa);
    current_gcv = gcv(rss, n, hinges.items.len + 1, penalty);
    while (hinges.items.len > 0) {
        var best_g: f64 = current_gcv;
        var best_remove: ?usize = null;
        var i: usize = 0;
        while (i < hinges.items.len) : (i += 1) {
            const remove = try gpa.alloc(bool, hinges.items.len);
            defer gpa.free(remove);
            @memset(remove, false);
            markRemove(hinges.items, i + 1, remove);
            var any = false;
            for (remove) |r| {
                if (r) {
                    any = true;
                    break;
                }
            }
            if (!any) continue;
            const nh = try removeBases(gpa, hinges.items, remove);
            defer gpa.free(nh);
            const nc = try gpa.alloc(f64, nh.len + 1);
            defer gpa.free(nc);
            const nr = try fitLS(nh, x, y, nc, gpa);
            const ng = gcv(nr, n, nh.len + 1, penalty);
            if (ng < best_g - 1e-9) {
                best_g = ng;
                best_remove = i;
            }
        }
        if (best_remove == null) break;
        const remove = try gpa.alloc(bool, hinges.items.len);
        defer gpa.free(remove);
        @memset(remove, false);
        markRemove(hinges.items, best_remove.? + 1, remove);
        const nh = try removeBases(gpa, hinges.items, remove);
        hinges.clearRetainingCapacity();
        try hinges.appendSlice(gpa, nh);
        gpa.free(nh);
        current_gcv = best_g;
    }
    const final_coeffs = try gpa.alloc(f64, hinges.items.len + 1);
    const final_rss = try fitLS(hinges.items, x, y, final_coeffs, gpa);
    const final_gcv = gcv(final_rss, n, hinges.items.len + 1, penalty);
    return Model{
        .hinges = try hinges.toOwnedSlice(gpa),
        .coeffs = final_coeffs,
        .gcv = final_gcv,
    };
}

pub fn predict(m: *const Model, x: f64) f64 {
    var s: f64 = 0.0;
    var j: usize = 0;
    while (j < m.coeffs.len) : (j += 1) s += m.coeffs[j] * evalBasis(m.hinges, j, x);
    return s;
}

test "hinge evaluation" {
    const hinges = [_]Hinge{
        .{ .knot = 2.0, .side = 1.0, .parent = 0 },
        .{ .knot = 2.0, .side = -1.0, .parent = 0 },
    };
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), evalBasis(&hinges, 1, 5.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), evalBasis(&hinges, 1, 1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), evalBasis(&hinges, 2, 1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), evalBasis(&hinges, 2, 5.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), evalBasis(&hinges, 0, 5.0), 1e-12);
}

test "solveLinear 2x2" {
    var A = [_]f64{ 2.0, 1.0, 1.0, 3.0 };
    var b = [_]f64{ 5.0, 6.0 };
    try std.testing.expect(solveLinear(&A, &b, 2));
    try std.testing.expectApproxEqAbs(@as(f64, 1.8), b[0], 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 1.4), b[1], 1e-10);
}

test "fitLS intercept only" {
    const gpa = std.testing.allocator;
    const x = [_]f64{ 1.0, 2.0, 3.0, 4.0 };
    const y = [_]f64{ 2.0, 4.0, 6.0, 8.0 };
    var coeffs: [1]f64 = undefined;
    const rss = try fitLS(&[_]Hinge{}, &x, &y, &coeffs, gpa);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), coeffs[0], 1e-10);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), rss, 1e-8);
    try std.testing.expect(rss > 0.0);
}

test "evalBasis interaction product" {
    const hinges = [_]Hinge{
        .{ .knot = 1.0, .side = 1.0, .parent = 0 },
        .{ .knot = 2.0, .side = 1.0, .parent = 1 },
    };
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), evalBasis(&hinges, 2, 1.5), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), evalBasis(&hinges, 2, 3.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), evalBasis(&hinges, 2, 4.0), 1e-12);
}

test "gcv formula" {
    const g1 = gcv(10.0, 100, 2, 2.0);
    try std.testing.expect(g1 > 0.0);
    try std.testing.expect(std.math.isFinite(g1));
    const g2 = gcv(10.0, 100, 2, 2.0);
    try std.testing.expectApproxEqAbs(g1, g2, 1e-12);
    const g3 = gcv(10.0, 100, 10, 2.0);
    try std.testing.expect(g3 > g1);
}

test "forward fit nonlinear" {
    const gpa = std.testing.allocator;
    const x = [_]f64{ 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0 };
    const y = [_]f64{ 0.0, 0.5, 1.0, 1.5, 4.0, 6.0, 8.0, 10.0 };
    var m = try build(gpa, &x, &y, 6, 1.0);
    defer m.deinit(gpa);
    try std.testing.expect(m.hinges.len >= 2);
    try std.testing.expect(m.gcv < 100.0);
    try std.testing.expect(m.coeffs.len == m.hinges.len + 1);
    const p0 = predict(&m, 0.0);
    try std.testing.expect(@abs(p0 - y[0]) < 1.0);
}

test "predict on linear data" {
    const gpa = std.testing.allocator;
    const x = [_]f64{ 0.0, 1.0, 2.0, 3.0, 4.0, 5.0 };
    const y = [_]f64{ 1.0, 3.0, 5.0, 7.0, 9.0, 11.0 };
    var m = try build(gpa, &x, &y, 4, 2.0);
    defer m.deinit(gpa);
    var i: usize = 0;
    while (i < x.len) : (i += 1) {
        const p = predict(&m, x[i]);
        try std.testing.expect(@abs(p - y[i]) < 0.5);
    }
}

test "backward prunes linear" {
    const gpa = std.testing.allocator;
    const x = [_]f64{ 0.0, 1.0, 2.0, 3.0, 4.0, 5.0 };
    const y = [_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    var m = try build(gpa, &x, &y, 6, 3.0);
    defer m.deinit(gpa);
    try std.testing.expect(m.hinges.len <= 4);
    try std.testing.expect(m.coeffs.len == m.hinges.len + 1);
    try std.testing.expect(std.math.isFinite(m.gcv));
}

test "markRemove subtree" {
    const hinges = [_]Hinge{
        .{ .knot = 1.0, .side = 1.0, .parent = 0 },
        .{ .knot = 2.0, .side = 1.0, .parent = 1 },
        .{ .knot = 3.0, .side = -1.0, .parent = 0 },
    };
    var out = [_]bool{ false, false, false };
    markRemove(&hinges, 1, &out);
    try std.testing.expect(out[0]);
    try std.testing.expect(out[1]);
    try std.testing.expect(!out[2]);
}

test "removeBases renumbers" {
    const gpa = std.testing.allocator;
    const hinges = [_]Hinge{
        .{ .knot = 1.0, .side = 1.0, .parent = 0 },
        .{ .knot = 2.0, .side = 1.0, .parent = 0 },
        .{ .knot = 3.0, .side = -1.0, .parent = 2 },
    };
    const remove = [_]bool{ true, false, false };
    const nh = try removeBases(gpa, &hinges, &remove);
    defer gpa.free(nh);
    try std.testing.expectEqual(@as(usize, 2), nh.len);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), nh[0].knot, 1e-12);
    try std.testing.expectEqual(@as(usize, 0), nh[0].parent);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), nh[1].knot, 1e-12);
    try std.testing.expectEqual(@as(usize, 1), nh[1].parent);
}
