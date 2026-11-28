//! Argus WASM Exhibit: 2D Verlet Cloth & Soft-Body Physics Solver
//! Wraps unmodified verified Olympics ingot `4ce2ba8877` (OR-Particle-1, mut 0.92).

const std = @import("std");
const abi = @import("abi.zig");
const ingot = @import("ingots/verlet_cloth_ingot.zig");

const COLS: usize = 25;
const ROWS: usize = 15;
const SPACING: f64 = 1.0;

var fb: abi.Framebuffer = .{ .width = 0, .height = 0 };
var cloth_mem: [256 * 1024]u8 = undefined;
var fba: std.heap.FixedBufferAllocator = undefined;
var cloth: ingot.Cloth = .{};

var initialized: bool = false;
var sim_time: f32 = 0.0;

var param_wind: f32 = 0.45; // 0..1 -> wind amplitude
var param_stiff: f32 = 0.65; // 0..1 -> stiffness & constraint iterations

var ptr_x: f32 = 0.5;
var ptr_y: f32 = 0.5;
var prev_ptr_x: f32 = 0.5;
var prev_ptr_y: f32 = 0.5;
var ptr_down: bool = false;
var ptr_seen: bool = false;

const ViewTransform = struct {
    scale: f64,
    ox: f64,
    top_y: f64,
};

fn viewTransform() ViewTransform {
    const wf: f64 = @floatFromInt(fb.width);
    const hf: f64 = @floatFromInt(fb.height);
    const grid_w: f64 = @as(f64, @floatFromInt(COLS - 1)) * SPACING;
    const grid_h: f64 = @as(f64, @floatFromInt(ROWS - 1)) * SPACING;
    const s = @min((wf * 0.74) / grid_w, (hf * 0.60) / grid_h);
    return .{
        .scale = s,
        .ox = (wf - grid_w * s) * 0.5,
        .top_y = hf * 0.14,
    };
}

fn worldToScreen(vt: ViewTransform, p: ingot.Vec2) [2]f32 {
    const max_y: f64 = @as(f64, @floatFromInt(ROWS - 1)) * SPACING;
    return .{
        @floatCast(vt.ox + p.x * vt.scale),
        @floatCast(vt.top_y + (max_y - p.y) * vt.scale),
    };
}

fn screenToWorld(vt: ViewTransform, sx: f64, sy: f64) ingot.Vec2 {
    const max_y: f64 = @as(f64, @floatFromInt(ROWS - 1)) * SPACING;
    return ingot.Vec2.init(
        (sx - vt.ox) / vt.scale,
        max_y - (sy - vt.top_y) / vt.scale,
    );
}

export fn argus_init(width: u32, height: u32, seed: u32) callconv(.c) void {
    fb.resize(width, height);
    sim_time = @as(f32, @floatFromInt(seed % 97)) * 0.17;
    ptr_seen = false;
    ptr_down = false;

    fba = std.heap.FixedBufferAllocator.init(&cloth_mem);
    const stiffness: f64 = 0.25 + @as(f64, param_stiff) * 0.75;
    cloth = ingot.buildGrid(fba.allocator(), COLS, ROWS, SPACING, stiffness) catch unreachable;
    cloth.damping = 0.992;
    cloth.gravity = ingot.Vec2.init(0.0, -18.0);
    cloth.dt = 1.0 / 90.0;

    // Sculpt 3 deep gothic catenary arches by pinning 4 anchors with subtle horizontal slack
    const top_row = (ROWS - 1) * COLS;
    const mid_x: f64 = @as(f64, @floatFromInt(COLS - 1)) * SPACING * 0.5;
    for (0..COLS) |x| {
        const is_anchor = (x == 0) or (x == 8) or (x == 16) or (x == COLS - 1);
        cloth.particles.items[top_row + x].pinned = is_anchor;
        cloth.particles.items[top_row + x].inv_mass = if (is_anchor) 0.0 else 1.0;
        if (is_anchor) {
            const px = mid_x + (cloth.particles.items[top_row + x].pos.x - mid_x) * 0.88;
            cloth.particles.items[top_row + x].pos.x = px;
            cloth.particles.items[top_row + x].prev.x = px;
        }
    }

    // Pre-warm natural drape + sweeping lateral gust so Frame 1 is dramatically billowing
    cloth.gravity = ingot.Vec2.init(0.0, -14.5);
    var warm: usize = 0;
    while (warm < 85) : (warm += 1) {
        const wt: f64 = @as(f64, @floatFromInt(warm)) * 0.045;
        cloth.gravity.x = 12.5 * @sin(wt * 1.4) + 5.0 * @cos(wt * 2.7);
        for (cloth.particles.items, 0..) |*p, idx| {
            if (p.pinned) continue;
            const col_f: f64 = @floatFromInt(idx % COLS);
            const row_f: f64 = @floatFromInt(idx / COLS);
            const gust = 9.0 * @sin(wt * 3.1 + col_f * 0.35 - row_f * 0.28);
            p.pos.x += gust * cloth.dt * cloth.dt;
        }
        cloth.step(6);
    }

    initialized = true;
}

export fn argus_step(dt_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 7);
    const dt = std.math.clamp(dt_sec, 0.004, 0.04);
    sim_time += dt;

    const stiff: f64 = 0.22 + @as(f64, param_stiff) * 0.78;
    for (cloth.constraints.items) |*c| {
        c.stiffness = stiff;
    }

    // Layered lateral gust wave + spatially varying flutter across the tapestry
    const t64: f64 = @floatCast(sim_time);
    const wind_amp: f64 = 3.5 + @as(f64, param_wind) * 28.0;
    const base_wind = wind_amp * (0.55 * @sin(t64 * 1.45) + 0.32 * @sin(t64 * 3.1 + 1.1) + 0.22 * @cos(t64 * 0.72));
    cloth.gravity = ingot.Vec2.init(base_wind, -14.5);

    const substeps: usize = 2;
    cloth.dt = @as(f64, dt) / @as(f64, @floatFromInt(substeps));
    const iters: usize = 4 + @as(usize, @intFromFloat(param_stiff * 8.0));

    const vt = viewTransform();
    const wf: f64 = @floatFromInt(fb.width);
    const hf: f64 = @floatFromInt(fb.height);
    const cur_w = screenToWorld(vt, @as(f64, ptr_x) * wf, @as(f64, ptr_y) * hf);
    const prev_w = screenToWorld(vt, @as(f64, prev_ptr_x) * wf, @as(f64, prev_ptr_y) * hf);
    const vel_w = cur_w.sub(prev_w);

    var s: usize = 0;
    while (s < substeps) : (s += 1) {
        // Apply traveling spatial wind ripples and cursor interaction to unpinned nodes
        for (cloth.particles.items, 0..) |*p, idx| {
            if (p.pinned) continue;
            const col_f: f64 = @floatFromInt(idx % COLS);
            const row_f: f64 = @floatFromInt(idx / COLS);
            const flutter = wind_amp * 0.65 * @sin(t64 * 4.2 + col_f * 0.38 - row_f * 0.32);
            const dt2 = cloth.dt * cloth.dt;
            p.pos.x += flutter * dt2;
            p.pos.y += 0.35 * flutter * dt2;

            if (ptr_seen) {
                const d = p.pos.dist(cur_w);
                if (ptr_down and d < 3.6) {
                    const w = (1.0 - d / 3.6);
                    const pull = cur_w.sub(p.pos).scale(0.32 * w);
                    p.pos = p.pos.add(pull);
                    p.prev = p.pos.sub(vel_w.scale(0.35 * w));
                } else if (!ptr_down and d < 2.6) {
                    const w = (1.0 - d / 2.6);
                    p.pos = p.pos.add(vel_w.scale(0.28 * w));
                }
            }
        }

        // Advance Verlet integration + distance constraints via unmodified ingot.Cloth.step
        cloth.step(iters);
    }

    prev_ptr_x = ptr_x;
    prev_ptr_y = ptr_y;
}

export fn argus_draw(time_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 7);
    fb.clear(9, 11, 18);

    const vt = viewTransform();
    const top_row = (ROWS - 1) * COLS;

    // Draw obsidian-gunmetal top suspension rail
    const rail_l = worldToScreen(vt, cloth.particles.items[top_row].pos);
    const rail_r = worldToScreen(vt, cloth.particles.items[top_row + COLS - 1].pos);
    fb.drawThickLine(
        @as(i32, @intFromFloat(rail_l[0])) - 14,
        @intFromFloat(rail_l[1]),
        @as(i32, @intFromFloat(rail_r[0])) + 14,
        @intFromFloat(rail_r[1]),
        2,
        42,
        48,
        66,
        220,
    );

    // Subtle energy shimmer using unmodified ingot.Cloth.maxStretch
    const stretch_norm: f32 = @floatCast(std.math.clamp(cloth.maxStretch() * 2.5, 0.0, 1.0));

    // Pass 1: Shaded translucent cloth membrane quads
    var y: usize = 0;
    while (y + 1 < ROWS) : (y += 1) {
        var x: usize = 0;
        while (x + 1 < COLS) : (x += 1) {
            const idx00 = y * COLS + x;
            const idx10 = idx00 + 1;
            const idx01 = idx00 + COLS;
            const idx11 = idx01 + 1;

            const p00 = cloth.particles.items[idx00].pos;
            const p10 = cloth.particles.items[idx10].pos;
            const p01 = cloth.particles.items[idx01].pos;
            const p11 = cloth.particles.items[idx11].pos;

            const s00 = worldToScreen(vt, p00);
            const s10 = worldToScreen(vt, p10);
            const s01 = worldToScreen(vt, p01);
            const s11 = worldToScreen(vt, p11);

            // Estimate local fold light + strain intensity
            const dx_len = p10.dist(p00);
            const dy_len = p01.dist(p00);
            const strain: f32 = @floatCast(std.math.clamp((@abs(dx_len - SPACING) + @abs(dy_len - SPACING)) * 4.2, 0.0, 0.55));
            const slope: f32 = @floatCast(std.math.clamp((p10.y - p00.y) * 0.65 + (p01.x - p00.x) * 0.55 + 0.48, 0.0, 1.0));
            const depth_grad: f32 = @as(f32, @floatFromInt(y)) / @as(f32, @floatFromInt(ROWS - 1));
            const heat = std.math.clamp(0.10 + slope * 0.28 + strain * 0.52 + depth_grad * 0.14, 0.06, 0.85);
            const col = abi.obsidianAmberColor(heat);
            // Pre-blend with obsidian background and draw opaquely (alpha=255) for zero seam artifacts
            const mix: f32 = 0.68;
            const qr: u8 = @intFromFloat(9.0 * (1.0 - mix) + @as(f32, @floatFromInt(col[0])) * mix);
            const qg: u8 = @intFromFloat(11.0 * (1.0 - mix) + @as(f32, @floatFromInt(col[1])) * mix);
            const qb: u8 = @intFromFloat(18.0 * (1.0 - mix) + @as(f32, @floatFromInt(col[2])) * mix);

            fb.fillTriangle(s00[0], s00[1], s10[0], s10[1], s11[0], s11[1], qr, qg, qb, 255);
            fb.fillTriangle(s00[0], s00[1], s11[0], s11[1], s01[0], s01[1], qr, qg, qb, 255);
        }
    }

    // Pass 2: Structural tension mesh threads (molten amber -> cyan on peak strain)
    for (cloth.constraints.items) |c| {
        const pa = cloth.particles.items[c.a].pos;
        const pb = cloth.particles.items[c.b].pos;
        // Emphasize orthogonal warp/weft threads (skip shear diagonals for clean weave)
        const is_diag = (c.rest > SPACING * 1.15);
        const d = pa.dist(pb);
        const err: f32 = @floatCast(std.math.clamp(@abs(d - c.rest) / c.rest * 10.0, 0.0, 1.0));

        if (is_diag and err < 0.22) continue;

        const sa = worldToScreen(vt, pa);
        const sb = worldToScreen(vt, pb);
        const heat = std.math.clamp(0.46 + err * 0.54 + stretch_norm * 0.08, 0.42, 1.0);
        const col = abi.obsidianAmberColor(heat);
        const alpha: u8 = if (is_diag) 68 else @intFromFloat(155.0 + err * 90.0);

        fb.drawLine(
            @intFromFloat(@round(sa[0])),
            @intFromFloat(@round(sa[1])),
            @intFromFloat(@round(sb[0])),
            @intFromFloat(@round(sb[1])),
            col[0],
            col[1],
            col[2],
            alpha,
        );
    }

    // Pass 3: Glowing electric-cyan pin rivets on anchored top joints
    for (0..COLS) |x| {
        const p = cloth.particles.items[top_row + x];
        if (p.pinned) {
            const sp = worldToScreen(vt, p.pos);
            const ix: i32 = @intFromFloat(@round(sp[0]));
            const iy: i32 = @intFromFloat(@round(sp[1]));
            fb.fillCircle(ix, iy, 5, 34, 211, 238, 120);
            fb.fillCircle(ix, iy, 3, 245, 195, 65, 240);
            fb.fillCircle(ix, iy, 1, 235, 252, 255, 255);
        }
    }

    // Interactive cursor manipulator ring
    if (ptr_seen) {
        const cx: i32 = @intFromFloat(@round(ptr_x * @as(f32, @floatFromInt(fb.width))));
        const cy: i32 = @intFromFloat(@round(ptr_y * @as(f32, @floatFromInt(fb.height))));
        const rad: f32 = if (ptr_down) 16.0 + 2.0 * @sin(time_sec * 9.0) else 10.0;
        const segs: usize = 24;
        var i: usize = 0;
        while (i < segs) : (i += 1) {
            const a0 = (@as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(segs))) * std.math.tau;
            const a1 = (@as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(segs))) * std.math.tau;
            fb.drawLine(
                cx + @as(i32, @intFromFloat(@round(@cos(a0) * rad))),
                cy + @as(i32, @intFromFloat(@round(@sin(a0) * rad))),
                cx + @as(i32, @intFromFloat(@round(@cos(a1) * rad))),
                cy + @as(i32, @intFromFloat(@round(@sin(a1) * rad))),
                if (ptr_down) 245 else 34,
                if (ptr_down) 175 else 211,
                if (ptr_down) 35 else 238,
                215,
            );
        }
    }
}

export fn argus_pixels() callconv(.c) [*]const u8 {
    if (!initialized) argus_init(480, 320, 7);
    return &fb.pixels;
}

export fn argus_width() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 7);
    return fb.width;
}

export fn argus_height() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 7);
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
        0 => param_wind = v,
        1 => param_stiff = v,
        else => {},
    }
}
