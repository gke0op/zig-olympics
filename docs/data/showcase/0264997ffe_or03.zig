//! TOPIC: [generative and creative] TrueType / Bezier quadratic-cubic glyph outline Winding-Number signed multi-channel MSDF rasterizer

const std = @import("std");

const Vec2 = struct {
    x: f64,
    y: f64,
    pub fn sub(a: Vec2, b: Vec2) Vec2 {
        return .{ .x = a.x - b.x, .y = a.y - b.y };
    }
    pub fn add(a: Vec2, b: Vec2) Vec2 {
        return .{ .x = a.x + b.x, .y = a.y + b.y };
    }
    pub fn scale(a: Vec2, s: f64) Vec2 {
        return .{ .x = a.x * s, .y = a.y * s };
    }
    pub fn dot(a: Vec2, b: Vec2) f64 {
        return a.x * b.x + a.y * b.y;
    }
    pub fn len(a: Vec2) f64 {
        return @sqrt(a.dot(a));
    }
};

const Edge = struct {
    a: Vec2,
    b: Vec2,
};

fn flattenQuad(out: *std.ArrayList(Edge), gpa: std.mem.Allocator, p0: Vec2, p1: Vec2, p2: Vec2, steps: usize) !void {
    var prev = p0;
    var i: usize = 1;
    while (i <= steps) : (i += 1) {
        const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(steps));
        const mt = 1.0 - t;
        const pt = Vec2{
            .x = mt * mt * p0.x + 2.0 * mt * t * p1.x + t * t * p2.x,
            .y = mt * mt * p0.y + 2.0 * mt * t * p1.y + t * t * p2.y,
        };
        try out.append(gpa, .{ .a = prev, .b = pt });
        prev = pt;
    }
}

fn flattenCubic(out: *std.ArrayList(Edge), gpa: std.mem.Allocator, p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, steps: usize) !void {
    var prev = p0;
    var i: usize = 1;
    while (i <= steps) : (i += 1) {
        const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(steps));
        const mt = 1.0 - t;
        const pt = Vec2{
            .x = mt * mt * mt * p0.x + 3.0 * mt * mt * t * p1.x + 3.0 * mt * t * t * p2.x + t * t * t * p3.x,
            .y = mt * mt * mt * p0.y + 3.0 * mt * mt * t * p1.y + 3.0 * mt * t * t * p2.y + t * t * t * p3.y,
        };
        try out.append(gpa, .{ .a = prev, .b = pt });
        prev = pt;
    }
}

fn windingNumber(p: Vec2, edges: []const Edge) i32 {
    var wn: i32 = 0;
    for (edges) |e| {
        const d = e.b.sub(e.a);
        const ap = p.sub(e.a);
        const cross = d.x * ap.y - d.y * ap.x;
        if (e.a.y <= p.y) {
            if (e.b.y > p.y and cross > 0) wn += 1;
        } else {
            if (e.b.y <= p.y and cross < 0) wn -= 1;
        }
    }
    return wn;
}

fn distToSeg(p: Vec2, a: Vec2, b: Vec2) f64 {
    const ab = b.sub(a);
    const ap = p.sub(a);
    const denom = ab.dot(ab);
    if (denom < 1e-12) return p.sub(a).len();
    const t = std.math.clamp(ap.dot(ab) / denom, 0.0, 1.0);
    const proj = a.add(ab.scale(t));
    return p.sub(proj).len();
}

fn median3(a: f64, b: f64, c: f64) f64 {
    return @max(@min(a, b), @min(@max(a, b), c));
}

fn edgeChannelMask(e: Edge) u8 {
    const d = e.b.sub(e.a);
    const angle = std.math.atan2(d.y, d.x);
    const norm = (angle + std.math.pi) / (2.0 * std.math.pi);
    var g: u8 = @intFromFloat(@floor(norm * 3.0));
    if (g > 2) g = 0;
    return switch (g) {
        0 => 0b101,
        1 => 0b011,
        else => 0b110,
    };
}

fn msdfPixel(p: Vec2, edges: []const Edge) [3]f64 {
    var ch: [3]f64 = .{ 1e30, 1e30, 1e30 };
    for (edges) |e| {
        const mask = edgeChannelMask(e);
        const dist = distToSeg(p, e.a, e.b);
        var c: u8 = 0;
        while (c < 3) : (c += 1) {
            const sh: u3 = @intCast(c);
            if ((mask >> sh) & 1 == 1) {
                if (dist < ch[c]) ch[c] = dist;
            }
        }
    }
    const wn = windingNumber(p, edges);
    const sign: f64 = if (wn != 0) 1.0 else -1.0;
    return .{ sign * ch[0], sign * ch[1], sign * ch[2] };
}

fn msdfSigned(p: Vec2, edges: []const Edge) f64 {
    const m = msdfPixel(p, edges);
    return median3(m[0], m[1], m[2]);
}

test "vec2 arithmetic" {
    const a = Vec2{ .x = 1.0, .y = 2.0 };
    const b = Vec2{ .x = 3.0, .y = 5.0 };
    const d = b.sub(a);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), d.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), d.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 13.0), a.dot(b), 1e-12);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 5.0)), a.len(), 1e-12);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 34.0)), b.len(), 1e-12);
    const s = a.add(b);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), s.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 7.0), s.y, 1e-12);
    const sc = a.scale(3.0);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), sc.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), sc.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), a.sub(a).len(), 1e-12);
}

test "quad bezier flatten" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    try flattenQuad(&list, gpa, .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 2 }, .{ .x = 2, .y = 0 }, 4);
    try std.testing.expectEqual(@as(usize, 4), list.items.len);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), list.items[3].b.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), list.items[3].b.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), list.items[1].b.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), list.items[1].b.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), list.items[0].a.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), list.items[0].a.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), list.items[0].b.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), list.items[0].b.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), list.items[2].b.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), list.items[2].b.y, 1e-12);
}

test "cubic bezier flatten" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    try flattenCubic(&list, gpa, .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 0 }, .{ .x = 1, .y = 1 }, .{ .x = 2, .y = 1 }, 4);
    try std.testing.expectEqual(@as(usize, 4), list.items.len);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), list.items[3].b.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), list.items[3].b.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), list.items[1].b.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), list.items[1].b.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.59375), list.items[0].b.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.15625), list.items[0].b.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.40625), list.items[2].b.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.84375), list.items[2].b.y, 1e-12);
}

test "winding number square" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    const v = [_]Vec2{ .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 0 }, .{ .x = 1, .y = 1 }, .{ .x = 0, .y = 1 } };
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        try list.append(gpa, .{ .a = v[i], .b = v[(i + 1) % 4] });
    }
    try std.testing.expectEqual(@as(i32, 1), windingNumber(.{ .x = 0.5, .y = 0.5 }, list.items));
    try std.testing.expectEqual(@as(i32, 0), windingNumber(.{ .x = 2.0, .y = 2.0 }, list.items));
    try std.testing.expectEqual(@as(i32, 0), windingNumber(.{ .x = -1.0, .y = -1.0 }, list.items));
    try std.testing.expectEqual(@as(i32, 1), windingNumber(.{ .x = 0.1, .y = 0.1 }, list.items));
    try std.testing.expectEqual(@as(i32, 1), windingNumber(.{ .x = 0.9, .y = 0.9 }, list.items));
    try std.testing.expectEqual(@as(i32, 0), windingNumber(.{ .x = 0.5, .y = 1.5 }, list.items));
    try std.testing.expectEqual(@as(i32, 0), windingNumber(.{ .x = 1.5, .y = 0.5 }, list.items));
}

test "winding number CW reversal" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    const v = [_]Vec2{ .{ .x = 0, .y = 0 }, .{ .x = 0, .y = 1 }, .{ .x = 1, .y = 1 }, .{ .x = 1, .y = 0 } };
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        try list.append(gpa, .{ .a = v[i], .b = v[(i + 1) % 4] });
    }
    try std.testing.expectEqual(@as(i32, -1), windingNumber(.{ .x = 0.5, .y = 0.5 }, list.items));
    try std.testing.expectEqual(@as(i32, 0), windingNumber(.{ .x = 2.0, .y = 2.0 }, list.items));
}

test "distance to segment" {
    const a = Vec2{ .x = 0, .y = 0 };
    const b = Vec2{ .x = 1, .y = 0 };
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), distToSeg(.{ .x = 0.5, .y = 0.5 }, a, b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), distToSeg(.{ .x = 0.5, .y = 0.0 }, a, b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), distToSeg(.{ .x = -1.0, .y = 0.0 }, a, b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), distToSeg(.{ .x = 2.0, .y = 0.0 }, a, b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), distToSeg(.{ .x = 2.0, .y = 0.0 }, a, a), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), distToSeg(.{ .x = 0.0, .y = 0.0 }, a, a), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), distToSeg(.{ .x = 0.5, .y = 0.0 }, a, b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), distToSeg(.{ .x = 0.5, .y = 0.25 }, a, b), 1e-12);
}

test "median3" {
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), median3(1.0, 2.0, 3.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), median3(3.0, 2.0, 1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), median3(1.0, 3.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), median3(5.0, 5.0, 5.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), median3(1.0, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), median3(2.0, 1.0, 1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), median3(1.0, 2.0, 1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), median3(3.0, 3.0, 1.0), 1e-12);
}

test "channel mask assignment" {
    const m1 = edgeChannelMask(.{ .a = .{ .x = 0, .y = 0 }, .b = .{ .x = 1, .y = 0 } });
    try std.testing.expectEqual(@as(u8, 0b011), m1);
    const m2 = edgeChannelMask(.{ .a = .{ .x = 1, .y = 0 }, .b = .{ .x = 1, .y = 1 } });
    try std.testing.expectEqual(@as(u8, 0b110), m2);
    const m3 = edgeChannelMask(.{ .a = .{ .x = 0, .y = 1 }, .b = .{ .x = 0, .y = 0 } });
    try std.testing.expectEqual(@as(u8, 0b101), m3);
    const m4 = edgeChannelMask(.{ .a = .{ .x = 0, .y = 0 }, .b = .{ .x = -1, .y = 0 } });
    try std.testing.expectEqual(@as(u8, 0b101), m4);
    const m5 = edgeChannelMask(.{ .a = .{ .x = 0, .y = 0 }, .b = .{ .x = 1, .y = -1 } });
    try std.testing.expectEqual(@as(u8, 0b011), m5);
}

test "msdf square glyph" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    const v = [_]Vec2{ .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 0 }, .{ .x = 1, .y = 1 }, .{ .x = 0, .y = 1 } };
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        try list.append(gpa, .{ .a = v[i], .b = v[(i + 1) % 4] });
    }
    const center = msdfSigned(.{ .x = 0.5, .y = 0.5 }, list.items);
    try std.testing.expect(center > 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), center, 1e-9);
    const outside = msdfSigned(.{ .x = 2.0, .y = 2.0 }, list.items);
    try std.testing.expect(outside < 0.0);
    const near = msdfSigned(.{ .x = 0.5, .y = 0.1 }, list.items);
    try std.testing.expect(near > 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), near, 1e-9);
}

test "msdf triangle glyph" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    const v = [_]Vec2{ .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 0 }, .{ .x = 0.5, .y = 1 } };
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        try list.append(gpa, .{ .a = v[i], .b = v[(i + 1) % 3] });
    }
    const inside = msdfSigned(.{ .x = 0.5, .y = 0.3 }, list.items);
    try std.testing.expect(inside > 0.0);
    const outside = msdfSigned(.{ .x = 2.0, .y = 0.0 }, list.items);
    try std.testing.expect(outside < 0.0);
    try std.testing.expectEqual(@as(i32, 1), windingNumber(.{ .x = 0.5, .y = 0.3 }, list.items));
}

test "msdf pixel channels" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    const v = [_]Vec2{ .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 0 }, .{ .x = 1, .y = 1 }, .{ .x = 0, .y = 1 } };
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        try list.append(gpa, .{ .a = v[i], .b = v[(i + 1) % 4] });
    }
    const m = msdfPixel(.{ .x = 0.5, .y = 0.5 }, list.items);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m[1], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m[2], 1e-9);
    const mo = msdfPixel(.{ .x = 2.0, .y = 2.0 }, list.items);
    try std.testing.expect(mo[0] < 0.0);
    try std.testing.expect(mo[1] < 0.0);
    try std.testing.expect(mo[2] < 0.0);
    try std.testing.expectApproxEqAbs(-@sqrt(@as(f64, 2.0)), mo[0], 1e-9);
    try std.testing.expectApproxEqAbs(-@sqrt(@as(f64, 2.0)), mo[1], 1e-9);
    try std.testing.expectApproxEqAbs(-@sqrt(@as(f64, 2.0)), mo[2], 1e-9);
}

test "msdf triangle value" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    const v = [_]Vec2{ .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 0 }, .{ .x = 0.5, .y = 1 } };
    var i: usize = 0;
    while (i < 3) : (i += 1) {
        try list.append(gpa, .{ .a = v[i], .b = v[(i + 1) % 3] });
    }
    const s = msdfSigned(.{ .x = 0.5, .y = 0.3 }, list.items);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), s, 1e-6);
    try std.testing.expectEqual(@as(i32, 1), windingNumber(.{ .x = 0.5, .y = 0.3 }, list.items));
    try std.testing.expectEqual(@as(i32, 0), windingNumber(.{ .x = 2.0, .y = 2.0 }, list.items));
    try std.testing.expectEqual(@as(i32, 0), windingNumber(.{ .x = 0.5, .y = 1.5 }, list.items));
}

test "quad flatten single step" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    try flattenQuad(&list, gpa, .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 2 }, .{ .x = 2, .y = 0 }, 1);
    try std.testing.expectEqual(@as(usize, 1), list.items.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), list.items[0].a.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), list.items[0].a.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), list.items[0].b.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), list.items[0].b.y, 1e-12);
}

test "winding number boundary y" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    const v = [_]Vec2{ .{ .x = 0, .y = 0 }, .{ .x = 1, .y = 0 }, .{ .x = 1, .y = 1 }, .{ .x = 0, .y = 1 } };
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        try list.append(gpa, .{ .a = v[i], .b = v[(i + 1) % 4] });
    }
    try std.testing.expectEqual(@as(i32, 1), windingNumber(.{ .x = 0.5, .y = 0.0 }, list.items));
    try std.testing.expectEqual(@as(i32, 0), windingNumber(.{ .x = 0.5, .y = 1.0 }, list.items));
    try std.testing.expectEqual(@as(i32, 1), windingNumber(.{ .x = 0.0, .y = 0.5 }, list.items));
    try std.testing.expectEqual(@as(i32, 0), windingNumber(.{ .x = 1.0, .y = 0.5 }, list.items));
}

test "msdf CW winding sign" {
    const gpa = std.testing.allocator;
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    const v = [_]Vec2{ .{ .x = 0, .y = 0 }, .{ .x = 0, .y = 1 }, .{ .x = 1, .y = 1 }, .{ .x = 1, .y = 0 } };
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        try list.append(gpa, .{ .a = v[i], .b = v[(i + 1) % 4] });
    }
    const m = msdfPixel(.{ .x = 0.5, .y = 0.5 }, list.items);
    try std.testing.expect(m[0] > 0.0);
    try std.testing.expect(m[1] > 0.0);
    try std.testing.expect(m[2] > 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m[1], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), m[2], 1e-9);
    const mo = msdfPixel(.{ .x = 2.0, .y = 2.0 }, list.items);
    try std.testing.expect(mo[0] < 0.0);
    try std.testing.expect(mo[1] < 0.0);
    try std.testing.expect(mo[2] < 0.0);
}

test "distToSeg near degenerate" {
    const a = Vec2{ .x = 0, .y = 0 };
    const b = Vec2{ .x = 1e-4, .y = 0 };
    try std.testing.expectApproxEqAbs(@as(f64, 1e-3), distToSeg(.{ .x = 5e-5, .y = 1e-3 }, a, b), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1e-4), distToSeg(.{ .x = 2e-4, .y = 0 }, a, b), 1e-9);
}

test "distToSeg non-unit" {
    const a = Vec2{ .x = 0, .y = 0 };
    const b = Vec2{ .x = 2, .y = 0 };
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), distToSeg(.{ .x = 1.0, .y = 0.5 }, a, b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), distToSeg(.{ .x = 1.0, .y = 0.0 }, a, b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), distToSeg(.{ .x = 3.0, .y = 0.0 }, a, b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), distToSeg(.{ .x = -1.0, .y = 0.0 }, a, b), 1e-12);
}

test "msdf empty edges" {
    const empty = [_]Edge{};
    const m = msdfPixel(.{ .x = 0, .y = 0 }, &empty);
    try std.testing.expect(m[0] < -1e25);
    try std.testing.expect(m[1] < -1e25);
    try std.testing.expect(m[2] < -1e25);
}

test "vec2 edge cases" {
    const a = Vec2{ .x = 1.0, .y = 0.0 };
    const b = Vec2{ .x = 0.0, .y = 1.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), a.dot(b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), a.len(), 1e-12);
    const z = a.scale(0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.y, 1e-12);
    const neg = a.scale(-1.0);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), neg.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), neg.y, 1e-12);
}
