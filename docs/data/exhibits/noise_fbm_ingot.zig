//! TOPIC: [generative and creative] Perlin, Simplex and Worley noise with fBm

const std = @import("std");

pub const Perm = struct {
    p: [512]u8,

    pub fn init(seed: u64) Perm {
        var base: [256]u8 = undefined;
        for (&base, 0..) |*v, i| v.* = @intCast(i);
        var state: u64 = seed ^ 0x9E3779B97F4A7C15;
        var i: usize = 255;
        while (i > 0) : (i -= 1) {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            const denom: u64 = @intCast(i + 1);
            const j: usize = @intCast((state >> 33) % denom);
            const tmp = base[i];
            base[i] = base[j];
            base[j] = tmp;
        }
        var out: [512]u8 = undefined;
        for (0..512) |k| out[k] = base[k & 255];
        return .{ .p = out };
    }
};

fn fade(t: f64) f64 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn lerp(a: f64, b: f64, t: f64) f64 {
    return a + t * (b - a);
}

fn grad2(hash: u8, x: f64, y: f64) f64 {
    const h: u2 = @intCast(hash & 3);
    return switch (h) {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
    };
}

fn grad2s(hash: u8, x: f64, y: f64) f64 {
    const h: u3 = @intCast(hash & 7);
    const u: f64 = if (h < 4) x else y;
    const v: f64 = if (h < 4) y else x;
    const uu: f64 = if ((h & 1) == 0) u else -u;
    const vv: f64 = if ((h & 2) == 0) 2.0 * v else -2.0 * v;
    return uu + vv;
}

pub fn perlin2(perm: *const Perm, x: f64, y: f64) f64 {
    const fx = @floor(x);
    const fy = @floor(y);
    const xi: usize = @intCast(@as(i64, @intFromFloat(fx)) & 255);
    const yi: usize = @intCast(@as(i64, @intFromFloat(fy)) & 255);
    const xf = x - fx;
    const yf = y - fy;
    const u = fade(xf);
    const v = fade(yf);
    const p = perm.p[0..];
    const a = @as(usize, p[xi]) + yi;
    const b = @as(usize, p[xi + 1]) + yi;
    const g00 = grad2(p[a], xf, yf);
    const g01 = grad2(p[a + 1], xf, yf - 1.0);
    const g10 = grad2(p[b], xf - 1.0, yf);
    const g11 = grad2(p[b + 1], xf - 1.0, yf - 1.0);
    return lerp(lerp(g00, g10, u), lerp(g01, g11, u), v);
}

pub fn simplex2(perm: *const Perm, xin: f64, yin: f64) f64 {
    const F2 = 0.5 * (@sqrt(3.0) - 1.0);
    const G2 = (3.0 - @sqrt(3.0)) / 6.0;
    const s = (xin + yin) * F2;
    const fi = @floor(xin + s);
    const fj = @floor(yin + s);
    const i: i32 = @intFromFloat(fi);
    const j: i32 = @intFromFloat(fj);
    const t = (fi + fj) * G2;
    const x0 = xin - (fi - t);
    const y0 = yin - (fj - t);
    const si: i32 = if (x0 > y0) 1 else 0;
    const sj: i32 = if (x0 > y0) 0 else 1;
    const x1 = x0 - @as(f64, @floatFromInt(si)) + G2;
    const y1 = y0 - @as(f64, @floatFromInt(sj)) + G2;
    const x2 = x0 - 1.0 + 2.0 * G2;
    const y2 = y0 - 1.0 + 2.0 * G2;
    const ii: usize = @intCast(@mod(i, 256));
    const jj: usize = @intCast(@mod(j, 256));
    const p = perm.p[0..];
    const gi0 = p[ii + @as(usize, p[jj])] & 7;
    const gi1 = p[ii + @as(usize, @intCast(si)) + @as(usize, p[jj + @as(usize, @intCast(sj))])] & 7;
    const gi2 = p[ii + 1 + @as(usize, p[jj + 1])] & 7;
    const t0 = 0.5 - x0 * x0 - y0 * y0;
    const t1 = 0.5 - x1 * x1 - y1 * y1;
    const t2 = 0.5 - x2 * x2 - y2 * y2;
    const n0 = if (t0 > 0.0) t0 * t0 * t0 * t0 * grad2s(gi0, x0, y0) else 0.0;
    const n1 = if (t1 > 0.0) t1 * t1 * t1 * t1 * grad2s(gi1, x1, y1) else 0.0;
    const n2 = if (t2 > 0.0) t2 * t2 * t2 * t2 * grad2s(gi2, x2, y2) else 0.0;
    return 70.0 * (n0 + n1 + n2);
}

fn hash2(perm: *const Perm, x: i32, y: i32) [2]f64 {
    const xi: usize = @intCast(@mod(x, 256));
    const yi: usize = @intCast(@mod(y, 256));
    const p = perm.p[0..];
    const h1 = p[@as(usize, p[xi]) + yi];
    const h2 = p[@as(usize, p[xi + 1]) + yi + 1];
    return .{ @as(f64, @floatFromInt(h1)) / 255.0, @as(f64, @floatFromInt(h2)) / 255.0 };
}

pub fn worley2(perm: *const Perm, x: f64, y: f64) f64 {
    const xi: i32 = @intFromFloat(@floor(x));
    const yi: i32 = @intFromFloat(@floor(y));
    var min_d: f64 = 1e10;
    var dx: i32 = -1;
    while (dx <= 1) : (dx += 1) {
        var dy: i32 = -1;
        while (dy <= 1) : (dy += 1) {
            const cx = xi + dx;
            const cy = yi + dy;
            const h = hash2(perm, cx, cy);
            const fx = @as(f64, @floatFromInt(cx)) + h[0];
            const fy = @as(f64, @floatFromInt(cy)) + h[1];
            const ddx = fx - x;
            const ddy = fy - y;
            const d = ddx * ddx + ddy * ddy;
            if (d < min_d) min_d = d;
        }
    }
    return @sqrt(min_d);
}

pub const FbmParams = struct {
    octaves: u32 = 4,
    lacunarity: f64 = 2.0,
    gain: f64 = 0.5,
};

pub fn fbm2(perm: *const Perm, x: f64, y: f64, params: FbmParams) f64 {
    var sum: f64 = 0.0;
    var amp: f64 = 1.0;
    var freq: f64 = 1.0;
    var norm: f64 = 0.0;
    var i: u32 = 0;
    while (i < params.octaves) : (i += 1) {
        sum += amp * perlin2(perm, x * freq, y * freq);
        norm += amp;
        amp *= params.gain;
        freq *= params.lacunarity;
    }
    return if (norm > 0.0) sum / norm else 0.0;
}

fn refFade(t: f64) f64 {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn refGrad2(h: u8, x: f64, y: f64) f64 {
    return switch (@as(u2, @intCast(h & 3))) {
        0 => x + y,
        1 => -x + y,
        2 => x - y,
        3 => -x - y,
    };
}

fn refGrad2s(h: u8, x: f64, y: f64) f64 {
    const hh: u3 = @intCast(h & 7);
    const u: f64 = if (hh < 4) x else y;
    const v: f64 = if (hh < 4) y else x;
    const uu: f64 = if ((hh & 1) == 0) u else -u;
    const vv: f64 = if ((hh & 2) == 0) 2.0 * v else -2.0 * v;
    return uu + vv;
}

fn refPerlin2(perm: *const Perm, x: f64, y: f64) f64 {
    const fx = @floor(x);
    const fy = @floor(y);
    const xi: usize = @intCast(@as(i64, @intFromFloat(fx)) & 255);
    const yi: usize = @intCast(@as(i64, @intFromFloat(fy)) & 255);
    const xf = x - fx;
    const yf = y - fy;
    const u = refFade(xf);
    const v = refFade(yf);
    const p = perm.p[0..];
    const a = @as(usize, p[xi]) + yi;
    const b = @as(usize, p[xi + 1]) + yi;
    const g00 = refGrad2(p[a], xf, yf);
    const g01 = refGrad2(p[a + 1], xf, yf - 1.0);
    const g10 = refGrad2(p[b], xf - 1.0, yf);
    const g11 = refGrad2(p[b + 1], xf - 1.0, yf - 1.0);
    const l0 = g00 + u * (g10 - g00);
    const l1 = g01 + u * (g11 - g01);
    return l0 + v * (l1 - l0);
}

fn refSimplex2(perm: *const Perm, xin: f64, yin: f64) f64 {
    const F2 = 0.5 * (@sqrt(3.0) - 1.0);
    const G2 = (3.0 - @sqrt(3.0)) / 6.0;
    const s = (xin + yin) * F2;
    const fi = @floor(xin + s);
    const fj = @floor(yin + s);
    const i: i32 = @intFromFloat(fi);
    const j: i32 = @intFromFloat(fj);
    const t = (fi + fj) * G2;
    const x0 = xin - (fi - t);
    const y0 = yin - (fj - t);
    const si: i32 = if (x0 > y0) 1 else 0;
    const sj: i32 = if (x0 > y0) 0 else 1;
    const x1 = x0 - @as(f64, @floatFromInt(si)) + G2;
    const y1 = y0 - @as(f64, @floatFromInt(sj)) + G2;
    const x2 = x0 - 1.0 + 2.0 * G2;
    const y2 = y0 - 1.0 + 2.0 * G2;
    const ii: usize = @intCast(@mod(i, 256));
    const jj: usize = @intCast(@mod(j, 256));
    const p = perm.p[0..];
    const gi0 = p[ii + @as(usize, p[jj])] & 7;
    const gi1 = p[ii + @as(usize, @intCast(si)) + @as(usize, p[jj + @as(usize, @intCast(sj))])] & 7;
    const gi2 = p[ii + 1 + @as(usize, p[jj + 1])] & 7;
    const t0 = 0.5 - x0 * x0 - y0 * y0;
    const t1 = 0.5 - x1 * x1 - y1 * y1;
    const t2 = 0.5 - x2 * x2 - y2 * y2;
    const n0 = if (t0 > 0.0) t0 * t0 * t0 * t0 * refGrad2s(gi0, x0, y0) else 0.0;
    const n1 = if (t1 > 0.0) t1 * t1 * t1 * t1 * refGrad2s(gi1, x1, y1) else 0.0;
    const n2 = if (t2 > 0.0) t2 * t2 * t2 * t2 * refGrad2s(gi2, x2, y2) else 0.0;
    return 70.0 * (n0 + n1 + n2);
}

test "perm determinism and distinct seeds" {
    const a = Perm.init(42);
    const b = Perm.init(42);
    const c = Perm.init(43);
    try std.testing.expectEqualSlices(u8, a.p[0..], b.p[0..]);
    try std.testing.expect(!std.mem.eql(u8, a.p[0..], c.p[0..]));
    try std.testing.expectEqual(a.p[0], a.p[256]);
    try std.testing.expectEqual(a.p[100], a.p[356]);
}

test "fade and lerp properties" {
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), fade(0.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), fade(1.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), fade(0.5), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), lerp(1.0, 5.0, 0.5), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), lerp(1.0, 5.0, 0.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), lerp(1.0, 5.0, 1.0), 1e-12);
}

test "grad2 exact values" {
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), grad2(0, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), grad2(1, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), grad2(2, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -3.0), grad2(3, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), grad2(4, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -3.0), grad2(7, 1.0, 2.0), 1e-12);
}

test "grad2s exact values" {
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), grad2s(0, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), grad2s(1, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -3.0), grad2s(2, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -5.0), grad2s(3, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), grad2s(4, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), grad2s(5, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), grad2s(6, 1.0, 2.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -4.0), grad2s(7, 1.0, 2.0), 1e-12);
}

test "fade exact values" {
    try std.testing.expectApproxEqAbs(@as(f64, 0.103515625), fade(0.25), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.896484375), fade(0.75), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.00856), fade(0.1), 1e-12);
}

test "perlin2 zero at integer lattice" {
    const perm = Perm.init(7);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), perlin2(&perm, 0.0, 0.0), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), perlin2(&perm, 5.0, 3.0), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), perlin2(&perm, -2.0, 7.0), 1e-9);
}

test "perlin2 matches independent reference" {
    const perm = Perm.init(11);
    const pts = [_][2]f64{ .{ 0.5, 0.5 }, .{ 1.25, 2.75 }, .{ -3.5, 4.25 }, .{ 10.1, -7.3 }, .{ 0.0, 0.0 } };
    for (pts) |pt| {
        try std.testing.expectApproxEqAbs(refPerlin2(&perm, pt[0], pt[1]), perlin2(&perm, pt[0], pt[1]), 1e-12);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), perlin2(&perm, 3.0, 4.0), 1e-12);
}

test "perlin2 continuity and reference agreement" {
    const perm = Perm.init(19);
    const x = 1.234;
    const y = 2.345;
    const v0 = perlin2(&perm, x, y);
    const v1 = perlin2(&perm, x + 1e-6, y);
    const v2 = perlin2(&perm, x, y + 1e-6);
    try std.testing.expectApproxEqAbs(v0, v1, 1e-4);
    try std.testing.expectApproxEqAbs(v0, v2, 1e-4);
    try std.testing.expectApproxEqAbs(refPerlin2(&perm, x, y), v0, 1e-12);
}

test "simplex2 matches independent reference" {
    const perm = Perm.init(23);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), simplex2(&perm, 0.0, 0.0), 1e-9);
    const pts = [_][2]f64{ .{ 0.5, 0.5 }, .{ 1.25, 2.75 }, .{ -3.5, 4.25 }, .{ 10.1, -7.3 }, .{ 0.0, 0.0 } };
    for (pts) |pt| {
        try std.testing.expectApproxEqAbs(refSimplex2(&perm, pt[0], pt[1]), simplex2(&perm, pt[0], pt[1]), 1e-12);
    }
}

test "worley2 non-negative bounded" {
    const perm = Perm.init(29);
    var max_v: f64 = 0.0;
    var i: u32 = 0;
    while (i < 50) : (i += 1) {
        const x = @as(f64, @floatFromInt(i)) * 0.31;
        const y = @as(f64, @floatFromInt(i)) * 0.17;
        const v = worley2(&perm, x, y);
        try std.testing.expect(v >= 0.0);
        if (v > max_v) max_v = v;
    }
    try std.testing.expect(max_v < 2.0);
    try std.testing.expect(max_v > 0.0);
}

test "fbm2 single octave equals perlin2" {
    const perm = Perm.init(31);
    const params = FbmParams{ .octaves = 1, .lacunarity = 2.0, .gain = 0.5 };
    const x = 1.5;
    const y = 2.5;
    const p = perlin2(&perm, x, y);
    const f = fbm2(&perm, x, y, params);
    try std.testing.expectApproxEqAbs(p, f, 1e-9);
}

test "fbm2 bounded and octave effect" {
    const perm = Perm.init(37);
    const p1 = FbmParams{ .octaves = 1 };
    const p4 = FbmParams{ .octaves = 4 };
    const x = 3.14;
    const y = 2.71;
    const v1 = fbm2(&perm, x, y, p1);
    const v4 = fbm2(&perm, x, y, p4);
    try std.testing.expect(@abs(v1) <= 1.0);
    try std.testing.expect(@abs(v4) <= 1.0);
    try std.testing.expect(@abs(v1 - v4) > 1e-6);
}

test "perlin2 determinism across perm instances" {
    const perm = Perm.init(41);
    const v1 = perlin2(&perm, 1.1, 2.2);
    const v2 = perlin2(&perm, 1.1, 2.2);
    try std.testing.expectEqual(v1, v2);
    const perm2 = Perm.init(41);
    const v3 = perlin2(&perm2, 1.1, 2.2);
    try std.testing.expectEqual(v1, v3);
    const perm3 = Perm.init(43);
    try std.testing.expect(!std.mem.eql(u8, perm.p[0..], perm3.p[0..]));
}
