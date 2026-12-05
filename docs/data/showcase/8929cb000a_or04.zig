//! TOPIC: [ml and neural nets] DBSCAN Core-Point Epsilon-Neighborhood Density-Reachable Clustering Engine
const std = @import("std");
pub const Metric = enum { euclidean, manhattan, chebyshev, cosine };
pub const Params = struct { eps: f64, min_pts: usize, metric: Metric };
pub const Result = struct {
    labels: []i32,
    is_core: []bool,
    neighbor_counts: []usize,
    n_clusters: usize,
    noise_count: usize,
    pub fn deinit(self: *const Result, gpa: std.mem.Allocator) void {
        gpa.free(self.labels);
        gpa.free(self.is_core);
        gpa.free(self.neighbor_counts);
    }
};
pub fn distance(a: []const f64, b: []const f64, metric: Metric) f64 {
    if (a.len != b.len) {
        return std.math.inf(f64);
    }
    var sum_sq: f64 = 0.0;
    var sum_abs: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var dot: f64 = 0.0;
    var na_sq: f64 = 0.0;
    var nb_sq: f64 = 0.0;
    for (a, b) |x, y| {
        const d: f64 = x - y;
        sum_sq += d * d;
        sum_abs += @abs(d);
        if (@abs(d) > max_abs) {
            max_abs = @abs(d);
        }
        dot += x * y;
        na_sq += x * x;
        nb_sq += y * y;
    }
    var cosine_dist: f64 = std.math.inf(f64);
    if (na_sq > 0.0 and nb_sq > 0.0) {
        cosine_dist = 1.0 - dot / (@sqrt(na_sq) * @sqrt(nb_sq));
        if (cosine_dist < 0.0) {
            cosine_dist = 0.0;
        }
        if (cosine_dist > 2.0) {
            cosine_dist = 2.0;
        }
    }
    return switch (metric) {
        .euclidean => @sqrt(sum_sq),
        .manhattan => sum_abs,
        .chebyshev => max_abs,
        .cosine => cosine_dist,
    };
}
pub fn validate(points: []const f64, dim: usize, params: Params) !void {
    if (dim == 0 or params.min_pts == 0) {
        return error.InvalidArgument;
    }
    if (!std.math.isFinite(params.eps) or params.eps <= 0.0) {
        return error.InvalidArgument;
    }
    if (points.len % dim != 0) {
        return error.InvalidArgument;
    }
    for (points) |x| {
        if (!std.math.isFinite(x)) {
            return error.InvalidArgument;
        }
    }
}
fn pointAt(points: []const f64, dim: usize, idx: usize) []const f64 {
    return points[idx * dim .. idx * dim + dim];
}
fn sortAsc(xs: []f64) void {
    var i: usize = 1;
    while (i < xs.len) : (i += 1) {
        const key: f64 = xs[i];
        var j: usize = i;
        while (j > 0 and xs[j - 1] > key) : (j -= 1) {
            xs[j] = xs[j - 1];
        }
        xs[j] = key;
    }
}
pub fn dbscan(gpa: std.mem.Allocator, points: []const f64, dim: usize, params: Params) !Result {
    try validate(points, dim, params);
    const n: usize = points.len / dim;
    const labels = try gpa.alloc(i32, n);
    errdefer gpa.free(labels);
    const is_core = try gpa.alloc(bool, n);
    errdefer gpa.free(is_core);
    const counts = try gpa.alloc(usize, n);
    errdefer gpa.free(counts);
    if (n == 0) {
        return Result{ .labels = labels, .is_core = is_core, .neighbor_counts = counts, .n_clusters = 0, .noise_count = 0 };
    }
    @memset(labels, -1);
    @memset(is_core, false);
    @memset(counts, 0);
    const offsets = try gpa.alloc(usize, n + 1);
    defer gpa.free(offsets);
    for (0..n) |i| {
        const pi = pointAt(points, dim, i);
        var c: usize = 0;
        for (0..n) |j| {
            if (distance(pi, pointAt(points, dim, j), params.metric) <= params.eps) {
                c += 1;
            }
        }
        counts[i] = c;
        is_core[i] = c >= params.min_pts;
    }
    offsets[0] = 0;
    for (0..n) |i| {
        offsets[i + 1] = offsets[i] + counts[i];
    }
    const flat = try gpa.alloc(usize, offsets[n]);
    defer gpa.free(flat);
    const fill_pos = try gpa.alloc(usize, n);
    defer gpa.free(fill_pos);
    for (0..n) |i| {
        fill_pos[i] = offsets[i];
    }
    for (0..n) |i| {
        const pi = pointAt(points, dim, i);
        for (0..n) |j| {
            if (distance(pi, pointAt(points, dim, j), params.metric) <= params.eps) {
                const p: usize = fill_pos[i];
                flat[p] = j;
                fill_pos[i] = p + 1;
            }
        }
    }
    const visited = try gpa.alloc(bool, n);
    defer gpa.free(visited);
    @memset(visited, false);
    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(gpa);
    var cluster_id: i32 = 0;
    for (0..n) |i| {
        if (visited[i]) {
            continue;
        }
        visited[i] = true;
        if (!is_core[i]) {
            continue;
        }
        labels[i] = cluster_id;
        queue.items.len = 0;
        try queue.append(gpa, i);
        var head: usize = 0;
        while (head < queue.items.len) {
            const cur: usize = queue.items[head];
            head += 1;
            for (flat[offsets[cur]..offsets[cur + 1]]) |nb| {
                if (!visited[nb]) {
                    visited[nb] = true;
                    labels[nb] = cluster_id;
                    if (is_core[nb]) {
                        try queue.append(gpa, nb);
                    }
                } else if (labels[nb] == -1) {
                    labels[nb] = cluster_id;
                }
            }
        }
        cluster_id += 1;
    }
    var noise: usize = 0;
    for (labels) |lab| {
        if (lab == -1) {
            noise += 1;
        }
    }
    return Result{ .labels = labels, .is_core = is_core, .neighbor_counts = counts, .n_clusters = @as(usize, @intCast(cluster_id)), .noise_count = noise };
}
pub fn regionQuery(gpa: std.mem.Allocator, points: []const f64, dim: usize, idx: usize, eps: f64, metric: Metric) ![]usize {
    try validate(points, dim, .{ .eps = eps, .min_pts = 1, .metric = metric });
    const n: usize = points.len / dim;
    if (idx >= n) {
        return error.InvalidArgument;
    }
    var list: std.ArrayList(usize) = .empty;
    defer list.deinit(gpa);
    const center = pointAt(points, dim, idx);
    for (0..n) |j| {
        if (distance(center, pointAt(points, dim, j), metric) <= eps) {
            try list.append(gpa, j);
        }
    }
    const out = try gpa.alloc(usize, list.items.len);
    @memcpy(out, list.items);
    return out;
}
pub fn kDistances(gpa: std.mem.Allocator, points: []const f64, dim: usize, k: usize, metric: Metric) ![]f64 {
    if (k == 0) {
        return error.InvalidArgument;
    }
    try validate(points, dim, .{ .eps = 1.0, .min_pts = 1, .metric = metric });
    const n: usize = points.len / dim;
    const out = try gpa.alloc(f64, n);
    errdefer gpa.free(out);
    if (n == 0) {
        return out;
    }
    if (k >= n) {
        return error.InvalidArgument;
    }
    const scratch = try gpa.alloc(f64, n - 1);
    defer gpa.free(scratch);
    for (0..n) |i| {
        var m: usize = 0;
        for (0..n) |j| {
            if (j == i) {
                continue;
            }
            scratch[m] = distance(pointAt(points, dim, i), pointAt(points, dim, j), metric);
            m += 1;
        }
        sortAsc(scratch);
        out[i] = scratch[k - 1];
    }
    return out;
}
pub fn sortedKDistances(gpa: std.mem.Allocator, points: []const f64, dim: usize, k: usize, metric: Metric) ![]f64 {
    const kd = try kDistances(gpa, points, dim, k, metric);
    sortAsc(kd);
    return kd;
}
pub fn suggestEps(sorted_kd: []const f64) f64 {
    if (sorted_kd.len == 0) {
        return 0.0;
    }
    if (sorted_kd.len < 3) {
        return sorted_kd[sorted_kd.len - 1];
    }
    const x2: f64 = @as(f64, @floatFromInt(sorted_kd.len - 1));
    const y1: f64 = sorted_kd[0];
    const y2: f64 = sorted_kd[sorted_kd.len - 1];
    const dx: f64 = x2;
    const dy: f64 = y2 - y1;
    const denom: f64 = @sqrt(dx * dx + dy * dy);
    if (denom == 0.0 or !std.math.isFinite(denom)) {
        return y2;
    }
    var best_idx: usize = 0;
    var best_dist: f64 = -1.0;
    for (sorted_kd, 0..) |y, idx| {
        const x: f64 = @as(f64, @floatFromInt(idx));
        const d: f64 = @abs(dy * x - dx * y + x2 * y1) / denom;
        if (d > best_dist) {
            best_dist = d;
            best_idx = idx;
        }
    }
    return sorted_kd[best_idx];
}
pub fn clusterSizes(gpa: std.mem.Allocator, labels: []const i32) ![]usize {
    var max_id: i32 = -1;
    for (labels) |lab| {
        if (lab > max_id) {
            max_id = lab;
        }
    }
    if (max_id < 0) {
        return gpa.alloc(usize, 0);
    }
    const sizes = try gpa.alloc(usize, @as(usize, @intCast(max_id + 1)));
    @memset(sizes, 0);
    for (labels) |lab| {
        if (lab >= 0) {
            const idx: usize = @as(usize, @intCast(lab));
            sizes[idx] += 1;
        }
    }
    return sizes;
}
fn expectSlice(comptime T: type, expected: []const T, actual: []const T) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, a| {
        try std.testing.expectEqual(e, a);
    }
}
test "distance metrics exact values" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const a = [_]f64{ 0.0, 0.0 };
    const b = [_]f64{ 3.0, 4.0 };
    try std.testing.expectApproxEqAbs(5.0, distance(&a, &b, .euclidean), 1e-12);
    try std.testing.expectApproxEqAbs(7.0, distance(&a, &b, .manhattan), 1e-12);
    try std.testing.expectApproxEqAbs(4.0, distance(&a, &b, .chebyshev), 1e-12);
    const c = [_]f64{ 1.0, 0.0 };
    const d = [_]f64{ 0.0, 1.0 };
    const e = [_]f64{ -1.0, 0.0 };
    const z = [_]f64{ 0.0, 0.0 };
    try std.testing.expectApproxEqAbs(1.0, distance(&c, &d, .cosine), 1e-12);
    try std.testing.expectApproxEqAbs(0.0, distance(&c, &c, .cosine), 1e-12);
    try std.testing.expectApproxEqAbs(2.0, distance(&c, &e, .cosine), 1e-12);
    const dz: f64 = distance(&z, &c, .cosine);
    try std.testing.expect(!std.math.isFinite(dz));
    try std.testing.expect(dz > 0.0);
}
test "two separated clusters plus noise" {
    const gpa = std.testing.allocator;
    const pts = [_]f64{ 0.0, 0.0, 0.1, 0.0, 0.0, 0.1, 0.1, 0.1, 10.0, 10.0, 10.1, 10.0, 10.0, 10.1, 10.1, 10.1, 5.0, 5.0 };
    const res = try dbscan(gpa, &pts, 2, .{ .eps = 0.5, .min_pts = 3, .metric = .euclidean });
    defer res.deinit(gpa);
    try expectSlice(i32, &[_]i32{ 0, 0, 0, 0, 1, 1, 1, 1, -1 }, res.labels);
    try expectSlice(bool, &[_]bool{ true, true, true, true, true, true, true, true, false }, res.is_core);
    try expectSlice(usize, &[_]usize{ 4, 4, 4, 4, 4, 4, 4, 4, 1 }, res.neighbor_counts);
    try std.testing.expectEqual(2, res.n_clusters);
    try std.testing.expectEqual(1, res.noise_count);
    try std.testing.expectEqual(-1, res.labels[8]);
    const sizes = try clusterSizes(gpa, res.labels);
    defer gpa.free(sizes);
    try expectSlice(usize, &[_]usize{ 4, 4 }, sizes);
}
test "density reachable chain at epsilon boundary" {
    const gpa = std.testing.allocator;
    const pts = [_]f64{ 0.0, 1.0, 2.0, 3.0, 10.0 };
    const res = try dbscan(gpa, &pts, 1, .{ .eps = 1.0, .min_pts = 3, .metric = .euclidean });
    defer res.deinit(gpa);
    try expectSlice(i32, &[_]i32{ 0, 0, 0, 0, -1 }, res.labels);
    try expectSlice(bool, &[_]bool{ false, true, true, false, false }, res.is_core);
    try expectSlice(usize, &[_]usize{ 2, 3, 3, 2, 1 }, res.neighbor_counts);
    try std.testing.expectEqual(1, res.n_clusters);
    try std.testing.expectEqual(1, res.noise_count);
    try std.testing.expectEqual(res.labels[0], res.labels[3]);
    try std.testing.expect(!res.is_core[0]);
}
test "border point between clusters keeps first cluster" {
    const gpa = std.testing.allocator;
    const pts = [_]f64{ 0.0, 0.2, 0.4, 0.6, 1.5, 2.4, 2.6, 2.8, 3.0 };
    const res = try dbscan(gpa, &pts, 1, .{ .eps = 1.0, .min_pts = 4, .metric = .euclidean });
    defer res.deinit(gpa);
    try expectSlice(i32, &[_]i32{ 0, 0, 0, 0, 0, 1, 1, 1, 1 }, res.labels);
    try expectSlice(bool, &[_]bool{ true, true, true, true, false, true, true, true, true }, res.is_core);
    try expectSlice(usize, &[_]usize{ 4, 4, 4, 5, 3, 5, 4, 4, 4 }, res.neighbor_counts);
    try std.testing.expectEqual(2, res.n_clusters);
    try std.testing.expectEqual(0, res.noise_count);
    try std.testing.expectEqual(0, res.labels[4]);
    try std.testing.expect(!res.is_core[4]);
}
test "metric choice changes clustering" {
    const gpa = std.testing.allocator;
    const pts = [_]f64{ 0.0, 0.0, 1.0, 1.0, 10.0, 10.0, 11.0, 11.0 };
    {
        const res = try dbscan(gpa, &pts, 2, .{ .eps = 1.5, .min_pts = 2, .metric = .euclidean });
        defer res.deinit(gpa);
        try expectSlice(i32, &[_]i32{ 0, 0, 1, 1 }, res.labels);
        try std.testing.expectEqual(2, res.n_clusters);
        try std.testing.expectEqual(0, res.noise_count);
    }
    {
        const res = try dbscan(gpa, &pts, 2, .{ .eps = 1.5, .min_pts = 2, .metric = .manhattan });
        defer res.deinit(gpa);
        try expectSlice(i32, &[_]i32{ -1, -1, -1, -1 }, res.labels);
        try std.testing.expectEqual(0, res.n_clusters);
        try std.testing.expectEqual(4, res.noise_count);
        try std.testing.expect(!res.is_core[0]);
    }
    const cpts = [_]f64{ 1.0, 0.0, 1.0, 0.1, 0.0, 1.0, 0.1, 1.0 };
    {
        const res = try dbscan(gpa, &cpts, 2, .{ .eps = 0.1, .min_pts = 2, .metric = .cosine });
        defer res.deinit(gpa);
        try expectSlice(i32, &[_]i32{ 0, 0, 1, 1 }, res.labels);
        try expectSlice(usize, &[_]usize{ 2, 2, 2, 2 }, res.neighbor_counts);
        try std.testing.expectEqual(2, res.n_clusters);
        try std.testing.expectEqual(1, res.labels[3]);
    }
}
test "region query k distances and epsilon suggestion" {
    const gpa = std.testing.allocator;
    const pts = [_]f64{ 0.0, 1.0, 3.0, 6.0 };
    const r0 = try regionQuery(gpa, &pts, 1, 0, 1.5, .euclidean);
    defer gpa.free(r0);
    try expectSlice(usize, &[_]usize{ 0, 1 }, r0);
    const r1 = try regionQuery(gpa, &pts, 1, 1, 2.0, .euclidean);
    defer gpa.free(r1);
    try expectSlice(usize, &[_]usize{ 0, 1, 2 }, r1);
    try std.testing.expectEqual(2, r0.len);
    try std.testing.expectEqual(2, r1[2]);
    const kd1 = try kDistances(gpa, &pts, 1, 1, .euclidean);
    defer gpa.free(kd1);
    const exp1 = [_]f64{ 1.0, 1.0, 2.0, 3.0 };
    for (kd1, exp1) |actual, expected| {
        try std.testing.expectApproxEqAbs(expected, actual, 1e-12);
    }
    const skd = try sortedKDistances(gpa, &pts, 1, 1, .euclidean);
    defer gpa.free(skd);
    try std.testing.expectApproxEqAbs(1.0, skd[0], 1e-12);
    try std.testing.expectApproxEqAbs(3.0, skd[3], 1e-12);
    try std.testing.expectApproxEqAbs(1.0, suggestEps(skd), 1e-12);
    try std.testing.expectApproxEqAbs(0.0, suggestEps(&[_]f64{}), 1e-12);
    try std.testing.expectApproxEqAbs(2.5, suggestEps(&[_]f64{2.5}), 1e-12);
    const lab = [_]i32{ -1, 0, 0, 2 };
    const sizes = try clusterSizes(gpa, &lab);
    defer gpa.free(sizes);
    try expectSlice(usize, &[_]usize{ 2, 0, 1 }, sizes);
    const none = try clusterSizes(gpa, &[_]i32{ -1, -1 });
    defer gpa.free(none);
    try std.testing.expectEqual(0, none.len);
}
test "validation and edge cases" {
    const gpa = std.testing.allocator;
    const empty_pts = [_]f64{};
    {
        const res = try dbscan(gpa, &empty_pts, 2, .{ .eps = 1.0, .min_pts = 2, .metric = .euclidean });
        defer res.deinit(gpa);
        try std.testing.expectEqual(0, res.labels.len);
        try std.testing.expectEqual(0, res.n_clusters);
        try std.testing.expectEqual(0, res.noise_count);
    }
    const one = [_]f64{ 3.0, 4.0 };
    {
        const res = try dbscan(gpa, &one, 2, .{ .eps = 1.0, .min_pts = 1, .metric = .euclidean });
        defer res.deinit(gpa);
        try expectSlice(i32, &[_]i32{0}, res.labels);
        try std.testing.expectEqual(1, res.n_clusters);
        try std.testing.expect(res.is_core[0]);
    }
    const bad_params = [_]Params{
        .{ .eps = 0.0, .min_pts = 1, .metric = .euclidean },
        .{ .eps = -1.0, .min_pts = 1, .metric = .euclidean },
        .{ .eps = std.math.inf(f64), .min_pts = 1, .metric = .euclidean },
        .{ .eps = 1.0, .min_pts = 0, .metric = .euclidean },
    };
    for (bad_params) |p| {
        try std.testing.expectError(error.InvalidArgument, dbscan(gpa, &one, 2, p));
    }
    try std.testing.expectError(error.InvalidArgument, dbscan(gpa, &one, 0, .{ .eps = 1.0, .min_pts = 1, .metric = .euclidean }));
    const odd = [_]f64{ 1.0, 2.0, 3.0 };
    try std.testing.expectError(error.InvalidArgument, dbscan(gpa, &odd, 2, .{ .eps = 1.0, .min_pts = 1, .metric = .euclidean }));
    const bad = [_]f64{ 0.0, std.math.inf(f64) };
    try std.testing.expectError(error.InvalidArgument, dbscan(gpa, &bad, 2, .{ .eps = 1.0, .min_pts = 1, .metric = .euclidean }));
    try std.testing.expectError(error.InvalidArgument, regionQuery(gpa, &one, 2, 5, 1.0, .euclidean));
    try std.testing.expectError(error.InvalidArgument, kDistances(gpa, &one, 2, 0, .euclidean));
}
test "chebyshev clustering where euclidean fails" {
    const gpa = std.testing.allocator;
    const pts = [_]f64{ 0.0, 0.0, 0.9, 0.9, 10.0, 10.0, 10.9, 10.9 };
    {
        const res = try dbscan(gpa, &pts, 2, .{ .eps = 1.0, .min_pts = 2, .metric = .chebyshev });
        defer res.deinit(gpa);
        try expectSlice(i32, &[_]i32{ 0, 0, 1, 1 }, res.labels);
        try expectSlice(usize, &[_]usize{ 2, 2, 2, 2 }, res.neighbor_counts);
        try std.testing.expectEqual(2, res.n_clusters);
        try std.testing.expectEqual(0, res.noise_count);
        try std.testing.expect(res.is_core[0]);
    }
    {
        const res = try dbscan(gpa, &pts, 2, .{ .eps = 1.0, .min_pts = 2, .metric = .euclidean });
        defer res.deinit(gpa);
        try expectSlice(i32, &[_]i32{ -1, -1, -1, -1 }, res.labels);
        try std.testing.expectEqual(0, res.n_clusters);
        try std.testing.expectEqual(4, res.noise_count);
        try std.testing.expect(!res.is_core[1]);
    }
    const short = [_]f64{ 1.0, 2.0 };
    const long = [_]f64{ 1.0, 2.0, 3.0 };
    const dm: f64 = distance(&short, &long, .euclidean);
    try std.testing.expect(!std.math.isFinite(dm));
    try std.testing.expect(dm > 0.0);
}
test "duplicate points core and all noise case" {
    const gpa = std.testing.allocator;
    const dup = [_]f64{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 5.0 };
    {
        const res = try dbscan(gpa, &dup, 2, .{ .eps = 0.1, .min_pts = 3, .metric = .manhattan });
        defer res.deinit(gpa);
        try expectSlice(i32, &[_]i32{ 0, 0, 0, -1 }, res.labels);
        try expectSlice(bool, &[_]bool{ true, true, true, false }, res.is_core);
        try expectSlice(usize, &[_]usize{ 3, 3, 3, 1 }, res.neighbor_counts);
        try std.testing.expectEqual(1, res.n_clusters);
        try std.testing.expectEqual(1, res.noise_count);
        const sizes = try clusterSizes(gpa, res.labels);
        defer gpa.free(sizes);
        try expectSlice(usize, &[_]usize{3}, sizes);
    }
    const far = [_]f64{ 0.0, 10.0, 20.0 };
    {
        const res = try dbscan(gpa, &far, 1, .{ .eps = 1.0, .min_pts = 5, .metric = .euclidean });
        defer res.deinit(gpa);
        try expectSlice(i32, &[_]i32{ -1, -1, -1 }, res.labels);
        try expectSlice(bool, &[_]bool{ false, false, false }, res.is_core);
        try std.testing.expectEqual(0, res.n_clusters);
        try std.testing.expectEqual(3, res.noise_count);
        try std.testing.expectEqual(1, res.neighbor_counts[2]);
    }
}
test "k2 distances knee and helper edges" {
    const gpa = std.testing.allocator;
    const pts = [_]f64{ 0.0, 1.0, 3.0, 6.0 };
    const kd = try kDistances(gpa, &pts, 1, 2, .euclidean);
    defer gpa.free(kd);
    const exp_kd = [_]f64{ 3.0, 2.0, 3.0, 5.0 };
    for (kd, exp_kd) |actual, expected| {
        try std.testing.expectApproxEqAbs(expected, actual, 1e-12);
    }
    try std.testing.expectApproxEqAbs(3.0, kd[0], 1e-12);
    try std.testing.expectApproxEqAbs(5.0, kd[3], 1e-12);
    const skd = try sortedKDistances(gpa, &pts, 1, 2, .euclidean);
    defer gpa.free(skd);
    try std.testing.expectApproxEqAbs(2.0, skd[0], 1e-12);
    try std.testing.expectApproxEqAbs(3.0, skd[1], 1e-12);
    try std.testing.expectApproxEqAbs(3.0, skd[2], 1e-12);
    try std.testing.expectApproxEqAbs(5.0, skd[3], 1e-12);
    try std.testing.expectApproxEqAbs(3.0, suggestEps(skd), 1e-12);
    try std.testing.expectApproxEqAbs(4.0, suggestEps(&[_]f64{ 1.0, 4.0 }), 1e-12);
    try std.testing.expectApproxEqAbs(0.0, suggestEps(&[_]f64{ 0.0, 0.0, 0.0 }), 1e-12);
    const empty_sizes = try clusterSizes(gpa, &[_]i32{});
    defer gpa.free(empty_sizes);
    try std.testing.expectEqual(0, empty_sizes.len);
    try std.testing.expectError(error.InvalidArgument, kDistances(gpa, &pts, 1, 4, .euclidean));
    const pts2 = [_]f64{ 0.0, 0.0, 0.9, 0.9, 5.0, 5.0 };
    const rq = try regionQuery(gpa, &pts2, 2, 0, 1.0, .chebyshev);
    defer gpa.free(rq);
    try expectSlice(usize, &[_]usize{ 0, 1 }, rq);
    try std.testing.expectEqual(2, rq.len);
}
