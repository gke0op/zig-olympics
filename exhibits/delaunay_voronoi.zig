//! Argus WASM Exhibit: Bowyer-Watson Delaunay Triangulation & Dual Voronoi Clipper
//! Wraps unmodified verified Olympics ingot `4857c85883` (OR-Particle-1, mut 0.83).

const std = @import("std");
const abi = @import("abi.zig");
const ingot = @import("ingots/delaunay_voronoi_ingot.zig");

const MAX_SITES: usize = 48;

var fb: abi.Framebuffer = .{ .width = 0, .height = 0 };
var scratch_mem: [1024 * 1024]u8 = undefined;

var initialized: bool = false;
var base_seed: u32 = 1;
var sim_time: f32 = 0.0;

var param_density: f32 = 0.55; // 0..1 -> 14..46 sites
var param_dual: f32 = 0.45; // 0..1 -> Delaunay dual glow & drift speed

var ptr_x: f32 = 0.5;
var ptr_y: f32 = 0.5;
var ptr_down: bool = false;
var ptr_seen: bool = false;

const SiteOrbit = struct {
    cx: f32,
    cy: f32,
    ax: f32,
    ay: f32,
    fx: f32,
    fy: f32,
    px: f32,
    py: f32,
    hue: f32,
};

var orbits: [MAX_SITES]SiteOrbit = undefined;
var smooth_focus_x: f32 = 240.0;
var smooth_focus_y: f32 = 160.0;

fn nextRand(state: *u64) f32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    const v: u32 = @truncate(state.* >> 40);
    return @as(f32, @floatFromInt(v)) / 16777216.0;
}

fn activeSiteCount() usize {
    const n_f = 14.0 + std.math.clamp(param_density, 0.0, 1.0) * 32.0;
    return @min(MAX_SITES, @max(@as(usize, 10), @as(usize, @intFromFloat(@round(n_f)))));
}

fn initOrbits(seed: u32) void {
    var rng: u64 = (@as(u64, seed) << 32) ^ 0x9E3779B97F4A7C15;
    if (rng == 0) rng = 0xCAFEBABE12345678;

    const golden: f32 = 2.399963229728653;
    for (0..MAX_SITES) |i| {
        const fi: f32 = @floatFromInt(i);
        const r = 0.08 + 0.45 * @sqrt((fi + 0.5) / @as(f32, @floatFromInt(MAX_SITES)));
        const theta = fi * golden + nextRand(&rng) * 0.45;
        orbits[i] = .{
            .cx = std.math.clamp(0.5 + @cos(theta) * r * 1.18, 0.06, 0.94),
            .cy = std.math.clamp(0.5 + @sin(theta) * r * 1.06, 0.07, 0.93),
            .ax = 0.032 + nextRand(&rng) * 0.055,
            .ay = 0.032 + nextRand(&rng) * 0.055,
            .fx = 0.30 + nextRand(&rng) * 0.55,
            .fy = 0.26 + nextRand(&rng) * 0.52,
            .px = nextRand(&rng) * std.math.tau,
            .py = nextRand(&rng) * std.math.tau,
            .hue = nextRand(&rng),
        };
    }
}

export fn argus_init(width: u32, height: u32, seed: u32) callconv(.c) void {
    fb.resize(width, height);
    base_seed = if (seed == 0) 1337 else seed;
    sim_time = 0.0;
    ptr_seen = false;
    ptr_down = false;
    smooth_focus_x = @as(f32, @floatFromInt(fb.width)) * 0.5;
    smooth_focus_y = @as(f32, @floatFromInt(fb.height)) * 0.5;
    initOrbits(base_seed);
    initialized = true;
}

export fn argus_step(dt_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 1337);
    const dt = std.math.clamp(dt_sec, 0.001, 0.05);
    const speed: f32 = 0.45 + param_dual * 1.15;
    sim_time += dt * speed;

    const wf: f32 = @floatFromInt(fb.width);
    const hf: f32 = @floatFromInt(fb.height);

    const target_x: f32 = if (ptr_seen)
        std.math.clamp(ptr_x, 0.03, 0.97) * wf
    else
        wf * (0.5 + 0.27 * @sin(sim_time * 0.65));

    const target_y: f32 = if (ptr_seen)
        std.math.clamp(ptr_y, 0.03, 0.97) * hf
    else
        hf * (0.5 + 0.23 * @sin(sim_time * 1.30));

    const follow: f32 = if (ptr_seen) 1.0 - @exp(-dt * 18.0) else 1.0 - @exp(-dt * 6.0);
    smooth_focus_x += (target_x - smooth_focus_x) * follow;
    smooth_focus_y += (target_y - smooth_focus_y) * follow;
}

fn drawRing(cx: i32, cy: i32, rad: f32, r: u8, g: u8, b: u8, alpha: u8) void {
    const segs: usize = 28;
    var i: usize = 0;
    while (i < segs) : (i += 1) {
        const a0 = (@as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(segs))) * std.math.tau;
        const a1 = (@as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(segs))) * std.math.tau;
        const x0: i32 = cx + @as(i32, @intFromFloat(@round(@cos(a0) * rad)));
        const y0: i32 = cy + @as(i32, @intFromFloat(@round(@sin(a0) * rad)));
        const x1: i32 = cx + @as(i32, @intFromFloat(@round(@cos(a1) * rad)));
        const y1: i32 = cy + @as(i32, @intFromFloat(@round(@sin(a1) * rad)));
        fb.drawLine(x0, y0, x1, y1, r, g, b, alpha);
    }
}

export fn argus_draw(time_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 1337);
    const wf: f32 = @floatFromInt(fb.width);
    const hf: f32 = @floatFromInt(fb.height);
    const w64: f64 = @floatCast(wf);
    const h64: f64 = @floatCast(hf);

    fb.clear(9, 11, 18);

    const n = activeSiteCount();
    var pts_buf: [MAX_SITES]ingot.Point = undefined;
    const pts = pts_buf[0..n];

    // Site 0 is the interactive focal crystal nucleus
    pts[0] = .{
        .x = std.math.clamp(@as(f64, smooth_focus_x), 8.0, w64 - 8.0),
        .y = std.math.clamp(@as(f64, smooth_focus_y), 8.0, h64 - 8.0),
    };

    const margin_x: f64 = 12.0;
    const margin_y: f64 = 12.0;
    for (1..n) |i| {
        const o = orbits[i];
        var x: f64 = @as(f64, o.cx + o.ax * @cos(sim_time * o.fx + o.px)) * w64;
        var y: f64 = @as(f64, o.cy + o.ay * @sin(sim_time * o.fy + o.py)) * h64;

        // Magnetic crystal distortion when pointer is pressed
        if (ptr_down) {
            const dx = x - pts[0].x;
            const dy = y - pts[0].y;
            const d = @sqrt(dx * dx + dy * dy);
            if (d > 4.0 and d < 140.0) {
                const ring_r: f64 = 52.0;
                const pull = (ring_r - d) * 0.28 * (1.0 - d / 140.0);
                x += (dx / d) * pull;
                y += (dy / d) * pull;
            }
        }

        pts[i] = .{
            .x = std.math.clamp(x, margin_x, w64 - margin_x),
            .y = std.math.clamp(y, margin_y, h64 - margin_y),
        };
    }

    // Separate nearly-coincident sites to prevent degenerate circumcircles
    for (0..n) |i| {
        for (i + 1..n) |j| {
            const dx = pts[j].x - pts[i].x;
            const dy = pts[j].y - pts[i].y;
            const d2 = dx * dx + dy * dy;
            if (d2 < 16.0) {
                const ang: f64 = @as(f64, @floatFromInt(j)) * 1.7 + 0.3;
                pts[j].x = std.math.clamp(pts[j].x + @cos(ang) * 4.5, margin_x, w64 - margin_x);
                pts[j].y = std.math.clamp(pts[j].y + @sin(ang) * 4.5, margin_y, h64 - margin_y);
            }
        }
    }

    var fba = std.heap.FixedBufferAllocator.init(&scratch_mem);
    const alloc = fba.allocator();

    // Call real ingot boundingBox for normalized luminance spread
    const pbox = ingot.boundingBox(pts);
    const span_x = @max(1.0, pbox[2] - pbox[0]);
    const span_y = @max(1.0, pbox[3] - pbox[1]);
    const diag_norm: f64 = @sqrt(span_x * span_x + span_y * span_y);

    // Clip every site's exact dual Voronoi polygon via unmodified ingot.voronoiCell
    const canvas_box = [4]f64{ 0.0, 0.0, w64, h64 };
    const voronoi_dim: f32 = 0.82 - param_dual * 0.24;
    const voronoi_edge_alpha: u8 = @intFromFloat(195.0 - param_dual * 65.0);

    for (0..n) |i| {
        const cell = ingot.voronoiCell(alloc, pts, i, canvas_box) catch continue;
        if (cell.len < 3) continue;

        // Compute polygon centroid and area for obsidian-amber crystal shading
        var cx: f64 = 0.0;
        var cy: f64 = 0.0;
        var area2: f64 = 0.0;
        for (0..cell.len) |k| {
            const p0 = cell[k];
            const p1 = cell[(k + 1) % cell.len];
            cx += p0.x;
            cy += p0.y;
            area2 += p0.x * p1.y - p1.x * p0.y;
        }
        const inv_len = 1.0 / @as(f64, @floatFromInt(cell.len));
        cx *= inv_len;
        cy *= inv_len;
        const area = @abs(area2) * 0.5;
        const avg_area = (w64 * h64) / @as(f64, @floatFromInt(n));
        const compactness: f32 = @floatCast(std.math.clamp(1.12 - (area / (avg_area * 1.85)), 0.0, 1.0));

        const dfx = pts[i].x - pts[0].x;
        const dfy = pts[i].y - pts[0].y;
        const dist_focus: f32 = @floatCast(@sqrt(dfx * dfx + dfy * dfy) / (diag_norm * 0.62));
        const proximity = std.math.clamp(1.0 - dist_focus, 0.0, 1.0);
        const pulse: f32 = 0.04 * @sin(time_sec * 1.8 + orbits[i].hue * std.math.tau);

        const heat: f32 = if (i == 0)
            0.70 + 0.06 * @sin(time_sec * 3.0)
        else
            std.math.clamp((0.06 + compactness * 0.25 + proximity * 0.34 + pulse) * voronoi_dim, 0.04, 0.76);

        const base_col = abi.obsidianAmberColor(heat);
        // Pre-blend against obsidian (9,11,18) and fill opaquely (alpha=255) for zero spoke seams
        const mix: f32 = if (i == 0) 0.80 else 0.72;
        const fr: u8 = @intFromFloat(9.0 * (1.0 - mix) + @as(f32, @floatFromInt(base_col[0])) * mix);
        const fg: u8 = @intFromFloat(11.0 * (1.0 - mix) + @as(f32, @floatFromInt(base_col[1])) * mix);
        const fb_c: u8 = @intFromFloat(18.0 * (1.0 - mix) + @as(f32, @floatFromInt(base_col[2])) * mix);
        const cxf: f32 = @floatCast(cx);
        const cyf: f32 = @floatCast(cy);

        for (0..cell.len) |k| {
            const p0 = cell[k];
            const p1 = cell[(k + 1) % cell.len];
            fb.fillTriangle(
                cxf,
                cyf,
                @floatCast(p0.x),
                @floatCast(p0.y),
                @floatCast(p1.x),
                @floatCast(p1.y),
                fr,
                fg,
                fb_c,
                255,
            );
        }

        // Crisp molten-amber Voronoi crystal edges
        const edge_r: u8 = if (i == 0) 34 else 245;
        const edge_g: u8 = if (i == 0) 211 else 168;
        const edge_b: u8 = if (i == 0) 238 else 42;
        const e_alpha: u8 = if (i == 0) 235 else voronoi_edge_alpha;
        for (0..cell.len) |k| {
            const p0 = cell[k];
            const p1 = cell[(k + 1) % cell.len];
            fb.drawLine(
                @intFromFloat(@round(p0.x)),
                @intFromFloat(@round(p0.y)),
                @intFromFloat(@round(p1.x)),
                @intFromFloat(@round(p1.y)),
                edge_r,
                edge_g,
                edge_b,
                e_alpha,
            );
        }
    }

    // Compute exact Bowyer-Watson Delaunay triangulation via unmodified ingot.triangulate
    const tris = ingot.triangulate(alloc, pts) catch &[_]ingot.Triangle{};
    const delaunay_alpha_f: f32 = 24.0 + param_dual * 185.0;
    const delaunay_alpha: u8 = @intFromFloat(std.math.clamp(delaunay_alpha_f, 16.0, 220.0));

    for (tris) |t| {
        const pa = pts[t.a];
        const pb = pts[t.b];
        const pc = pts[t.c];
        const touches_focus = (t.a == 0 or t.b == 0 or t.c == 0);

        const r: u8 = if (touches_focus) 110 else 34;
        const g: u8 = if (touches_focus) 242 else 211;
        const b: u8 = if (touches_focus) 255 else 238;
        const a: u8 = if (touches_focus) @min(@as(u8, 240), delaunay_alpha + 45) else delaunay_alpha;

        const ax: i32 = @intFromFloat(@round(pa.x));
        const ay: i32 = @intFromFloat(@round(pa.y));
        const bx: i32 = @intFromFloat(@round(pb.x));
        const by: i32 = @intFromFloat(@round(pb.y));
        const cx: i32 = @intFromFloat(@round(pc.x));
        const cy: i32 = @intFromFloat(@round(pc.y));

        fb.drawLine(ax, ay, bx, by, r, g, b, a);
        fb.drawLine(bx, by, cx, cy, r, g, b, a);
        fb.drawLine(cx, cy, ax, ay, r, g, b, a);
    }

    // Draw crystal nuclei nodes
    for (1..n) |i| {
        const sx: i32 = @intFromFloat(@round(pts[i].x));
        const sy: i32 = @intFromFloat(@round(pts[i].y));
        fb.fillCircle(sx, sy, 3, 245, 158, 11, 130);
        fb.fillCircle(sx, sy, 1, 255, 232, 165, 235);
    }

    // Focal interactive nucleus reticle
    const fx: i32 = @intFromFloat(@round(pts[0].x));
    const fy: i32 = @intFromFloat(@round(pts[0].y));
    const ring_r: f32 = if (ptr_down) 11.0 + 2.0 * @sin(time_sec * 8.0) else 8.0 + 1.5 * @sin(time_sec * 3.5);
    drawRing(fx, fy, ring_r, 34, 211, 238, 220);
    fb.fillCircle(fx, fy, 4, 245, 158, 11, 175);
    fb.fillCircle(fx, fy, 2, 230, 252, 255, 255);
}

export fn argus_pixels() callconv(.c) [*]const u8 {
    if (!initialized) argus_init(480, 320, 1337);
    return &fb.pixels;
}

export fn argus_width() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 1337);
    return fb.width;
}

export fn argus_height() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 1337);
    return fb.height;
}

export fn argus_pointer(x: f32, y: f32, down: u32) callconv(.c) void {
    if (x < 0.0 or y < 0.0) {
        ptr_seen = false;
        ptr_down = false;
        return;
    }
    ptr_x = std.math.clamp(x, 0.0, 1.0);
    ptr_y = std.math.clamp(y, 0.0, 1.0);
    ptr_down = (down != 0);
    ptr_seen = true;
}

export fn argus_param(idx: u32, val: f32) callconv(.c) void {
    const v = std.math.clamp(val, 0.0, 1.0);
    switch (idx) {
        0 => param_density = v,
        1 => param_dual = v,
        else => {},
    }
}
