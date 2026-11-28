//! Argus WASM Exhibit: 2D Inverse Kinematics (FABRIK vs CCD Dual Articulated Arms)
//! Wraps unmodified verified Olympics ingot `16813ed8ba` (OR-Particle-1, mut 0.83).

const std = @import("std");
const abi = @import("abi.zig");
const ingot = @import("ingots/fabrik_ik_ingot.zig");

const MAX_BONES: usize = 12;
const TRAIL_LEN: usize = 56;

var fb: abi.Framebuffer = .{ .width = 0, .height = 0 };
var initialized: bool = false;
var sim_time: f32 = 0.0;

var param_bones: f32 = 0.50; // 0..1 -> 3..12 articulated segments
var param_iters: f32 = 0.55; // 0..1 -> 1..24 solver iterations per frame

var ptr_x: f32 = 0.5;
var ptr_y: f32 = 0.5;
var ptr_down: bool = false;
var ptr_seen: bool = false;

var active_bones: usize = 7;

// Arm A: FABRIK solver (molten amber)
var fabrik_joints: [MAX_BONES + 1]ingot.Vec2 = undefined;
var fabrik_lengths: [MAX_BONES]f64 = undefined;

// Arm B: CCD solver (electric cyan)
var ccd_joints: [MAX_BONES + 1]ingot.Vec2 = undefined;
var ccd_lengths: [MAX_BONES]f64 = undefined;

var target_pos: ingot.Vec2 = ingot.Vec2.init(240.0, 120.0);
var fabrik_trail: [TRAIL_LEN]ingot.Vec2 = undefined;
var ccd_trail: [TRAIL_LEN]ingot.Vec2 = undefined;
var trail_count: usize = 0;
var trail_head: usize = 0;

fn desiredBoneCount() usize {
    const n = 3.0 + std.math.clamp(param_bones, 0.0, 1.0) * 9.0;
    return @min(MAX_BONES, @max(@as(usize, 3), @as(usize, @intFromFloat(@round(n)))));
}

fn solverIterations() usize {
    const it = 1.0 + std.math.clamp(param_iters, 0.0, 1.0) * 23.0;
    return @min(@as(usize, 24), @max(@as(usize, 1), @as(usize, @intFromFloat(@round(it)))));
}

fn setupChains(bones: usize) void {
    active_bones = bones;
    const wf: f64 = @floatFromInt(fb.width);
    const hf: f64 = @floatFromInt(fb.height);

    // Twin pedestal roots flanking bottom center so both solvers are crystal-clear
    const root_y = hf * 0.78;
    const spread = wf * 0.14;
    const fabrik_root = ingot.Vec2.init(wf * 0.5 - spread, root_y);
    const ccd_root = ingot.Vec2.init(wf * 0.5 + spread, root_y);

    const total_reach = @min(wf, hf) * 0.62;
    var weight_sum: f64 = 0.0;
    for (0..bones) |i| {
        const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(bones));
        weight_sum += 1.25 - 0.5 * t;
    }
    for (0..bones) |i| {
        const t = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(bones));
        const len = total_reach * ((1.25 - 0.5 * t) / weight_sum);
        fabrik_lengths[i] = len;
        ccd_lengths[i] = len;
    }

    fabrik_joints[0] = fabrik_root;
    ccd_joints[0] = ccd_root;

    const fc = ingot.Chain.init(fabrik_joints[0 .. bones + 1], fabrik_lengths[0..bones]);
    const cc = ingot.Chain.init(ccd_joints[0 .. bones + 1], ccd_lengths[0..bones]);

    // Straighten upward via unmodified ingot.straighten
    ingot.straighten(fc, ingot.Vec2.init(0.15, -1.0));
    ingot.straighten(cc, ingot.Vec2.init(-0.15, -1.0));

    trail_count = 0;
    trail_head = 0;
}

export fn argus_init(width: u32, height: u32, seed: u32) callconv(.c) void {
    fb.resize(width, height);
    sim_time = @as(f32, @floatFromInt(seed % 64)) * 0.19;
    ptr_seen = false;
    ptr_down = false;
    setupChains(desiredBoneCount());

    // Pre-solve a few frames so Frame 1 already shows articulated arms + glowing trails
    var i: usize = 0;
    while (i < 24) : (i += 1) {
        argus_step(1.0 / 60.0);
    }
    initialized = true;
}

export fn argus_step(dt_sec: f32) callconv(.c) void {
    const dt = std.math.clamp(dt_sec, 0.002, 0.05);
    sim_time += dt;

    const wanted = desiredBoneCount();
    if (wanted != active_bones) {
        setupChains(wanted);
    }

    const wf: f64 = @floatFromInt(fb.width);
    const hf: f64 = @floatFromInt(fb.height);
    const t64: f64 = @floatCast(sim_time);

    // Target beacon: autonomous graceful spirograph orbit when idle, cursor when active
    const goal = if (ptr_seen)
        ingot.Vec2.init(
            std.math.clamp(@as(f64, ptr_x), 0.04, 0.96) * wf,
            std.math.clamp(@as(f64, ptr_y), 0.05, 0.94) * hf,
        )
    else
        ingot.Vec2.init(
            wf * (0.5 + 0.34 * @sin(t64 * 0.95) * @cos(t64 * 0.31)),
            hf * (0.40 + 0.28 * @sin(t64 * 1.45 + 0.6)),
        );

    const follow = 1.0 - @exp(-@as(f64, dt) * (if (ptr_seen) @as(f64, 22.0) else 10.0));
    target_pos = ingot.Vec2.init(
        target_pos.x + (goal.x - target_pos.x) * follow,
        target_pos.y + (goal.y - target_pos.y) * follow,
    );

    const fc = ingot.Chain.init(fabrik_joints[0 .. active_bones + 1], fabrik_lengths[0..active_bones]);
    const cc = ingot.Chain.init(ccd_joints[0 .. active_bones + 1], ccd_lengths[0..active_bones]);
    const iters = solverIterations();

    // Run BOTH unmodified ingot solvers live on the exact same target!
    _ = ingot.solve(fc, target_pos, .fabrik, 0.25, iters);
    _ = ingot.solve(cc, target_pos, .ccd, 0.25, iters);

    // Record end-effector trails
    fabrik_trail[trail_head] = fc.endEffector();
    ccd_trail[trail_head] = cc.endEffector();
    trail_head = (trail_head + 1) % TRAIL_LEN;
    if (trail_count < TRAIL_LEN) trail_count += 1;
}

fn drawDashedCircle(cx: f64, cy: f64, rad: f64, r: u8, g: u8, b: u8, alpha: u8) void {
    const segs: usize = 64;
    var i: usize = 0;
    while (i < segs) : (i += 2) {
        const a0 = (@as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(segs))) * std.math.tau;
        const a1 = (@as(f64, @floatFromInt(i + 1)) / @as(f64, @floatFromInt(segs))) * std.math.tau;
        fb.drawLine(
            @intFromFloat(@round(cx + @cos(a0) * rad)),
            @intFromFloat(@round(cy + @sin(a0) * rad)),
            @intFromFloat(@round(cx + @cos(a1) * rad)),
            @intFromFloat(@round(cy + @sin(a1) * rad)),
            r,
            g,
            b,
            alpha,
        );
    }
}

fn drawTrail(buf: *const [TRAIL_LEN]ingot.Vec2, r: u8, g: u8, b: u8) void {
    if (trail_count < 2) return;
    const start = (trail_head + TRAIL_LEN - trail_count) % TRAIL_LEN;
    var i: usize = 0;
    while (i + 1 < trail_count) : (i += 1) {
        const p0 = buf[(start + i) % TRAIL_LEN];
        const p1 = buf[(start + i + 1) % TRAIL_LEN];
        const frac = @as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(trail_count));
        const alpha: u8 = @intFromFloat(frac * frac * 195.0);
        const x0: i32 = @intFromFloat(@round(p0.x));
        const y0: i32 = @intFromFloat(@round(p0.y));
        const x1: i32 = @intFromFloat(@round(p1.x));
        const y1: i32 = @intFromFloat(@round(p1.y));
        fb.drawLine(x0, y0, x1, y1, r, g, b, alpha);
        if (frac > 0.45) {
            fb.drawLine(x0, y0 + 1, x1, y1 + 1, r, g, b, alpha / 2);
        }
    }
}

fn drawArm(chain: ingot.Chain, r_main: u8, g_main: u8, b_main: u8, r_hi: u8, g_hi: u8, b_hi: u8) void {
    const n = chain.joints.len;
    if (n < 2) return;

    // Draw articulated tapered bone struts from root to wrist
    var i: usize = 0;
    while (i + 1 < n) : (i += 1) {
        const p0 = chain.joints[i];
        const p1 = chain.joints[i + 1];
        const x0: i32 = @intFromFloat(@round(p0.x));
        const y0: i32 = @intFromFloat(@round(p0.y));
        const x1: i32 = @intFromFloat(@round(p1.x));
        const y1: i32 = @intFromFloat(@round(p1.y));

        const t = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n - 1));
        const thick: i32 = if (t < 0.35) 3 else if (t < 0.7) 2 else 1;

        // Soft glowing aura
        fb.drawThickLine(x0, y0, x1, y1, thick + 2, r_main, g_main, b_main, 46);
        // Dark gunmetal body strut
        fb.drawThickLine(x0, y0, x1, y1, thick, 24, 29, 44, 235);
        // Bright molten/cyan energetic spine
        fb.drawLine(x0, y0, x1, y1, r_hi, g_hi, b_hi, 235);
    }

    // Draw concentric servo joints
    for (chain.joints, 0..) |j, idx| {
        const x: i32 = @intFromFloat(@round(j.x));
        const y: i32 = @intFromFloat(@round(j.y));
        if (idx == 0) {
            fb.fillCircle(x, y, 8, 30, 36, 52, 245);
            fb.fillCircle(x, y, 5, r_main, g_main, b_main, 210);
            fb.fillCircle(x, y, 2, 12, 15, 22, 255);
        } else if (idx == n - 1) {
            fb.fillCircle(x, y, 6, r_main, g_main, b_main, 125);
            fb.fillCircle(x, y, 3, r_hi, g_hi, b_hi, 255);
        } else {
            fb.fillCircle(x, y, 5, r_main, g_main, b_main, 90);
            fb.fillCircle(x, y, 3, 18, 22, 34, 245);
            fb.fillCircle(x, y, 1, r_hi, g_hi, b_hi, 240);
        }
    }
}

export fn argus_draw(time_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 42);
    fb.clear(9, 11, 18);

    const w = fb.width;
    const h = fb.height;

    // Faint architectural blueprint calibration grid
    var gx: i32 = 32;
    while (gx < @as(i32, @intCast(w))) : (gx += 32) {
        fb.drawLine(gx, 0, gx, @intCast(h - 1), 22, 28, 44, 70);
    }
    var gy: i32 = 32;
    while (gy < @as(i32, @intCast(h))) : (gy += 32) {
        fb.drawLine(0, gy, @intCast(w - 1), gy, 22, 28, 44, 70);
    }

    const fc = ingot.Chain.init(fabrik_joints[0 .. active_bones + 1], fabrik_lengths[0..active_bones]);
    const cc = ingot.Chain.init(ccd_joints[0 .. active_bones + 1], ccd_lengths[0..active_bones]);

    // Check reachability via unmodified ingot.isReachable & ingot.Chain.totalLength
    const f_reach = ingot.isReachable(fc, target_pos);
    const c_reach = ingot.isReachable(cc, target_pos);
    const r_len = fc.totalLength();

    // Reach workspace envelopes
    drawDashedCircle(
        fc.joints[0].x,
        fc.joints[0].y,
        r_len,
        if (f_reach) 245 else 255,
        if (f_reach) 158 else 76,
        if (f_reach) 11 else 42,
        if (f_reach) 88 else 150,
    );
    drawDashedCircle(
        cc.joints[0].x,
        cc.joints[0].y,
        r_len,
        if (c_reach) 34 else 255,
        if (c_reach) 211 else 90,
        if (c_reach) 238 else 60,
        if (c_reach) 88 else 150,
    );

    // Calibration plinth beam connecting both shoulder roots
    const x0: i32 = @intFromFloat(@round(fc.joints[0].x));
    const y0: i32 = @intFromFloat(@round(fc.joints[0].y));
    const x1: i32 = @intFromFloat(@round(cc.joints[0].x));
    const y1: i32 = @intFromFloat(@round(cc.joints[0].y));
    fb.drawThickLine(x0 - 18, y0 + 6, x1 + 18, y1 + 6, 3, 28, 34, 50, 235);
    fb.drawLine(x0 - 18, y0 + 3, x1 + 18, y1 + 3, 245, 158, 11, 100);

    // Luminous end-effector ribbons
    drawTrail(&ccd_trail, 34, 211, 238);
    drawTrail(&fabrik_trail, 245, 158, 11);

    // Render CCD arm (Electric Cyan) and FABRIK arm (Molten Amber)
    drawArm(cc, 34, 211, 238, 168, 248, 255);
    drawArm(fc, 245, 158, 11, 255, 224, 130);

    // Interactive target beacon with pulsing reticle
    const tx: i32 = @intFromFloat(@round(target_pos.x));
    const ty: i32 = @intFromFloat(@round(target_pos.y));
    const pulse: f64 = 10.0 + 2.5 * @sin(@as(f64, time_sec) * 5.0);
    const both_ok = f_reach and c_reach;
    drawDashedCircle(
        target_pos.x,
        target_pos.y,
        if (ptr_down) pulse + 4.0 else pulse,
        if (both_ok) 250 else 255,
        if (both_ok) 204 else 88,
        if (both_ok) 64 else 52,
        220,
    );
    fb.drawLine(tx - 14, ty, tx - 5, ty, 34, 211, 238, 210);
    fb.drawLine(tx + 5, ty, tx + 14, ty, 34, 211, 238, 210);
    fb.drawLine(tx, ty - 14, tx, ty - 5, 34, 211, 238, 210);
    fb.drawLine(tx, ty + 5, tx, ty + 14, 34, 211, 238, 210);
    fb.fillCircle(tx, ty, 4, 245, 158, 11, 185);
    fb.fillCircle(tx, ty, 2, 255, 250, 220, 255);
}

export fn argus_pixels() callconv(.c) [*]const u8 {
    if (!initialized) argus_init(480, 320, 42);
    return &fb.pixels;
}

export fn argus_width() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 42);
    return fb.width;
}

export fn argus_height() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 42);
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
        0 => param_bones = v,
        1 => param_iters = v,
        else => {},
    }
}
