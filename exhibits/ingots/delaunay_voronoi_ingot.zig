//! TOPIC: [generative and creative] Bowyer-Watson 2D Delaunay triangulation and dual Voronoi diagram polygon clipper
//! TOPIC: computational geometry Bowyer-Watson Delaunay triangulation and Voronoi polygon clipper

const std = @import("std");

pub const Point = struct {
    x: f64,
    y: f64,
};

pub const Edge = struct {
    a: usize,
    b: usize,
};

pub const Triangle = struct {
    a: usize,
    b: usize,
    c: usize,
};

fn orient(a: Point, b: Point, c: Point) f64 {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

fn inCircle(p: Point, a: Point, b: Point, c: Point) f64 {
    const ax = a.x - p.x;
    const ay = a.y - p.y;
    const bx = b.x - p.x;
    const by = b.y - p.y;
    const cx = c.x - p.x;
    const cy = c.y - p.y;
    const det = (ax * ax + ay * ay) * (bx * cy - by * cx) -
        (bx * bx + by * by) * (ax * cy - ay * cx) +
        (cx * cx + cy * cy) * (ax * by - ay * bx);
    const o = orient(a, b, c);
    return if (o < 0.0) -det else det;
}

fn circumcenter(a: Point, b: Point, c: Point) Point {
    const d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
    if (@abs(d) < 1e-12) {
        return .{ .x = (a.x + b.x + c.x) / 3.0, .y = (a.y + b.y + c.y) / 3.0 };
    }
    const ux = ((a.x * a.x + a.y * a.y) * (b.y - c.y) +
        (b.x * b.x + b.y * b.y) * (c.y - a.y) +
        (c.x * c.x + c.y * c.y) * (a.y - b.y)) / d;
    const uy = ((a.x * a.x + a.y * a.y) * (c.x - b.x) +
        (b.x * b.x + b.y * b.y) * (a.x - c.x) +
        (c.x * c.x + c.y * c.y) * (b.x - a.x)) / d;
    return .{ .x = ux, .y = uy };
}

fn makeSuper(pts: []const Point) [3]Point {
    var minx = pts[0].x;
    var miny = pts[0].y;
    var maxx = pts[0].x;
    var maxy = pts[0].y;
    for (pts[1..]) |p| {
        if (p.x < minx) minx = p.x;
        if (p.y < miny) miny = p.y;
        if (p.x > maxx) maxx = p.x;
        if (p.y > maxy) maxy = p.y;
    }
    const cx = (minx + maxx) * 0.5;
    const cy = (miny + maxy) * 0.5;
    const d = @max(maxx - minx, maxy - miny) * 10.0 + 1.0;
    return .{
        .{ .x = cx - 2.0 * d, .y = cy - d },
        .{ .x = cx, .y = cy + 2.0 * d },
        .{ .x = cx + 2.0 * d, .y = cy - d },
    };
}

fn addEdge(list: *std.ArrayList(Edge), gpa: std.mem.Allocator, e: Edge) !void {
    for (list.items, 0..) |it, i| {
        if ((it.a == e.a and it.b == e.b) or (it.a == e.b and it.b == e.a)) {
            _ = list.swapRemove(i);
            return;
        }
    }
    try list.append(gpa, e);
}

pub fn triangulate(gpa: std.mem.Allocator, pts: []const Point) ![]Triangle {
    const n = pts.len;
    if (n < 3) return try gpa.alloc(Triangle, 0);
    var all: std.ArrayList(Point) = .empty;
    defer all.deinit(gpa);
    try all.appendSlice(gpa, pts);
    const sup = makeSuper(pts);
    try all.appendSlice(gpa, &sup);

    var tris: std.ArrayList(Triangle) = .empty;
    defer tris.deinit(gpa);
    try tris.append(gpa, .{ .a = n, .b = n + 1, .c = n + 2 });

    var bad: std.ArrayList(usize) = .empty;
    defer bad.deinit(gpa);
    var edges: std.ArrayList(Edge) = .empty;
    defer edges.deinit(gpa);

    var i: usize = 0;
    while (i < n) : (i += 1) {
        bad.clearRetainingCapacity();
        edges.clearRetainingCapacity();
        const p = all.items[i];
        for (tris.items, 0..) |t, ti| {
            if (inCircle(p, all.items[t.a], all.items[t.b], all.items[t.c]) > -1e-12) {
                try bad.append(gpa, ti);
            }
        }
        for (bad.items) |ti| {
            const t = tris.items[ti];
            try addEdge(&edges, gpa, .{ .a = t.a, .b = t.b });
            try addEdge(&edges, gpa, .{ .a = t.b, .b = t.c });
            try addEdge(&edges, gpa, .{ .a = t.c, .b = t.a });
        }
        var k = bad.items.len;
        while (k > 0) {
            k -= 1;
            _ = tris.swapRemove(bad.items[k]);
        }
        for (edges.items) |e| {
            try tris.append(gpa, .{ .a = e.a, .b = e.b, .c = i });
        }
    }

    var out: std.ArrayList(Triangle) = .empty;
    defer out.deinit(gpa);
    for (tris.items) |t| {
        if (t.a < n and t.b < n and t.c < n) try out.append(gpa, t);
    }
    return try out.toOwnedSlice(gpa);
}

pub fn boundingBox(pts: []const Point) [4]f64 {
    var minx = pts[0].x;
    var miny = pts[0].y;
    var maxx = pts[0].x;
    var maxy = pts[0].y;
    for (pts[1..]) |p| {
        if (p.x < minx) minx = p.x;
        if (p.y < miny) miny = p.y;
        if (p.x > maxx) maxx = p.x;
        if (p.y > maxy) maxy = p.y;
    }
    return .{ minx, miny, maxx, maxy };
}

fn clipHalfPlane(
    in: []const Point,
    out: *std.ArrayList(Point),
    gpa: std.mem.Allocator,
    site: Point,
    other: Point,
) !void {
    const nx = other.x - site.x;
    const ny = other.y - site.y;
    const mx = (site.x + other.x) * 0.5;
    const my = (site.y + other.y) * 0.5;
    const m = in.len;
    if (m == 0) return;
    var prev = in[m - 1];
    var prev_f = (prev.x - mx) * nx + (prev.y - my) * ny;
    for (in) |cur| {
        const cur_f = (cur.x - mx) * nx + (cur.y - my) * ny;
        const prev_in = prev_f <= 0.0;
        const cur_in = cur_f <= 0.0;
        if (prev_in and cur_in) {
            try out.append(gpa, cur);
        } else if (prev_in and !cur_in) {
            const t = prev_f / (prev_f - cur_f);
            try out.append(gpa, .{
                .x = prev.x + t * (cur.x - prev.x),
                .y = prev.y + t * (cur.y - prev.y),
            });
        } else if (!prev_in and cur_in) {
            const t = prev_f / (prev_f - cur_f);
            try out.append(gpa, .{
                .x = prev.x + t * (cur.x - prev.x),
                .y = prev.y + t * (cur.y - prev.y),
            });
            try out.append(gpa, cur);
        }
        prev = cur;
        prev_f = cur_f;
    }
}

pub fn voronoiCell(
    gpa: std.mem.Allocator,
    pts: []const Point,
    site: usize,
    bbox: [4]f64,
) ![]Point {
    var a: std.ArrayList(Point) = .empty;
    defer a.deinit(gpa);
    var b: std.ArrayList(Point) = .empty;
    defer b.deinit(gpa);
    try a.append(gpa, .{ .x = bbox[0], .y = bbox[1] });
    try a.append(gpa, .{ .x = bbox[2], .y = bbox[1] });
    try a.append(gpa, .{ .x = bbox[2], .y = bbox[3] });
    try a.append(gpa, .{ .x = bbox[0], .y = bbox[3] });
    for (pts, 0..) |q, j| {
        if (j == site) continue;
        b.clearRetainingCapacity();
        try clipHalfPlane(a.items, &b, gpa, pts[site], q);
        std.mem.swap(std.ArrayList(Point), &a, &b);
    }
    return try gpa.dupe(Point, a.items);
}

test "orientation and incircle signs" {
    const a = Point{ .x = 0, .y = 0 };
    const b = Point{ .x = 1, .y = 0 };
    const c = Point{ .x = 0, .y = 1 };
    try std.testing.expect(orient(a, b, c) > 0.0);
    try std.testing.expect(orient(a, c, b) < 0.0);
    const inside = Point{ .x = 0.2, .y = 0.2 };
    try std.testing.expect(inCircle(inside, a, b, c) > 0.0);
    const outside = Point{ .x = 2.0, .y = 2.0 };
    try std.testing.expect(inCircle(outside, a, b, c) < 0.0);
}

test "circumcenter of right triangle" {
    const a = Point{ .x = 0, .y = 0 };
    const b = Point{ .x = 2, .y = 0 };
    const c = Point{ .x = 0, .y = 2 };
    const cc = circumcenter(a, b, c);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), cc.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), cc.y, 1e-12);
    const d = Point{ .x = 2, .y = 2 };
    const cc2 = circumcenter(a, b, d);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), cc2.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), cc2.y, 1e-12);
}

test "delaunay square produces two triangles" {
    const gpa = std.testing.allocator;
    const pts = [_]Point{
        .{ .x = 0, .y = 0 },
        .{ .x = 1, .y = 0 },
        .{ .x = 1, .y = 1 },
        .{ .x = 0, .y = 1 },
    };
    const tris = try triangulate(gpa, &pts);
    defer gpa.free(tris);
    try std.testing.expectEqual(@as(usize, 2), tris.len);
    var area: f64 = 0.0;
    for (tris) |t| {
        const ar = @abs(orient(pts[t.a], pts[t.b], pts[t.c])) * 0.5;
        try std.testing.expect(ar > 0.0);
        area += ar;
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), area, 1e-12);
}

test "delaunay empty circumcircle property" {
    const gpa = std.testing.allocator;
    const pts = [_]Point{
        .{ .x = 0, .y = 0 },
        .{ .x = 2, .y = 0 },
        .{ .x = 2, .y = 2 },
        .{ .x = 0, .y = 2 },
        .{ .x = 1, .y = 1 },
    };
    const tris = try triangulate(gpa, &pts);
    defer gpa.free(tris);
    try std.testing.expect(tris.len >= 4);
    for (tris) |t| {
        const a = pts[t.a];
        const b = pts[t.b];
        const c = pts[t.c];
        for (pts, 0..) |p, i| {
            if (i == t.a or i == t.b or i == t.c) continue;
            try std.testing.expect(inCircle(p, a, b, c) <= 1e-9);
        }
    }
}

test "bounding box extents" {
    const pts = [_]Point{
        .{ .x = -1, .y = 2 },
        .{ .x = 3, .y = -4 },
        .{ .x = 0, .y = 0 },
    };
    const bb = boundingBox(&pts);
    try std.testing.expectApproxEqAbs(@as(f64, -1), bb[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -4), bb[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3), bb[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2), bb[3], 1e-12);
}

test "voronoi half plane cell" {
    const gpa = std.testing.allocator;
    const pts = [_]Point{
        .{ .x = 0, .y = 0 },
        .{ .x = 2, .y = 0 },
    };
    const cell = try voronoiCell(gpa, &pts, 0, .{ -1, -1, 3, 1 });
    defer gpa.free(cell);
    try std.testing.expect(cell.len >= 3);
    var area: f64 = 0.0;
    for (cell, 0..) |p, i| {
        const q = cell[(i + 1) % cell.len];
        area += p.x * q.y - q.x * p.y;
    }
    area = @abs(area) * 0.5;
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), area, 1e-9);
    for (cell) |p| {
        try std.testing.expect(p.x <= 1.0 + 1e-9);
    }
}

test "voronoi center cell diamond" {
    const gpa = std.testing.allocator;
    const pts = [_]Point{
        .{ .x = 0, .y = 0 },
        .{ .x = 2, .y = 0 },
        .{ .x = 2, .y = 2 },
        .{ .x = 0, .y = 2 },
        .{ .x = 1, .y = 1 },
    };
    const cell = try voronoiCell(gpa, &pts, 4, .{ -1, -1, 3, 3 });
    defer gpa.free(cell);
    try std.testing.expect(cell.len >= 3);
    var area: f64 = 0.0;
    for (cell, 0..) |p, i| {
        const q = cell[(i + 1) % cell.len];
        area += p.x * q.y - q.x * p.y;
    }
    area = @abs(area) * 0.5;
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), area, 1e-9);
    for (cell) |p| {
        try std.testing.expect(p.x + p.y >= 1.0 - 1e-9);
        try std.testing.expect(p.x + p.y <= 3.0 + 1e-9);
        try std.testing.expect(p.x - p.y <= 1.0 + 1e-9);
        try std.testing.expect(p.y - p.x <= 1.0 + 1e-9);
    }
}

test "sutherland hodgman clip square" {
    const gpa = std.testing.allocator;
    const square = [_]Point{
        .{ .x = 0, .y = 0 },
        .{ .x = 2, .y = 0 },
        .{ .x = 2, .y = 2 },
        .{ .x = 0, .y = 2 },
    };
    var out: std.ArrayList(Point) = .empty;
    defer out.deinit(gpa);
    try clipHalfPlane(&square, &out, gpa, .{ .x = 0, .y = 0 }, .{ .x = 2, .y = 0 });
    try std.testing.expectEqual(@as(usize, 4), out.items.len);
    var area: f64 = 0.0;
    for (out.items, 0..) |p, i| {
        const q = out.items[(i + 1) % out.items.len];
        area += p.x * q.y - q.x * p.y;
    }
    area = @abs(area) * 0.5;
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), area, 1e-9);
    for (out.items) |p| try std.testing.expect(p.x <= 1.0 + 1e-9);
}
