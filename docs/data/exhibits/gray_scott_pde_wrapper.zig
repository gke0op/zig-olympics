//! Argus WASM Exhibit: Gray-Scott Reaction-Diffusion PDE (Pearson 1993)
//! Wraps unmodified verified Olympics ingot `11d860050b` (OR-Dots-3, mut 0.83).

const std = @import("std");
const abi = @import("abi.zig");
const ingot = @import("ingots/gray_scott_pde_ingot.zig");

const SIM_W: usize = 96;
const SIM_H: usize = 64;

var fb: abi.Framebuffer = .{ .width = 0, .height = 0 };
var grid_mem: [256 * 1024]u8 = undefined;
var fba: std.heap.FixedBufferAllocator = undefined;
var grid: ingot.Grid = undefined;

var cell_r: [SIM_W * SIM_H]f32 = @splat(0.0);
var cell_g: [SIM_W * SIM_H]f32 = @splat(0.0);
var cell_b: [SIM_W * SIM_H]f32 = @splat(0.0);

var initialized: bool = false;
var base_seed: u64 = 42;
var frame_counter: u32 = 0;

var param_feed: f32 = 0.55; // 0..1 -> feed 0.020..0.062 (0.55 -> ~0.043 labyrinth/coral)
var param_kill: f32 = 0.50; // 0..1 -> kill 0.050..0.070 (0.50 -> 0.060)

var ptr_x: f32 = 0.5;
var ptr_y: f32 = 0.5;
var prev_ptr_x: f32 = 0.5;
var prev_ptr_y: f32 = 0.5;
var ptr_down: bool = false;
var ptr_seen: bool = false;

fn currentParams() ingot.Params {
    const base = ingot.Params.coral();
    const p: ingot.Params = .{
        .feed = 0.020 + @as(f64, param_feed) * 0.042,
        .kill = 0.050 + @as(f64, param_kill) * 0.020,
        .du = base.du,
        .dv = base.dv,
        .dt = 1.0,
    };
    p.validate() catch return base;
    return p;
}

fn injectReagent(cx_f: f32, cy_f: f32, radius: f32, strength: f64) void {
    const r_i: i32 = @intFromFloat(@ceil(radius));
    const cx: i32 = @intFromFloat(@round(cx_f));
    const cy: i32 = @intFromFloat(@round(cy_f));
    const r2: f32 = radius * radius;

    var dy: i32 = -r_i;
    while (dy <= r_i) : (dy += 1) {
        const py = cy + dy;
        if (py < 1 or py >= @as(i32, SIM_H) - 1) continue;
        var dx: i32 = -r_i;
        while (dx <= r_i) : (dx += 1) {
            const px = cx + dx;
            if (px < 1 or px >= @as(i32, SIM_W) - 1) continue;
            const d2: f32 = @floatFromInt(dx * dx + dy * dy);
            if (d2 <= r2) {
                const idx = grid.index(@intCast(px), @intCast(py));
                const falloff: f64 = 1.0 - @sqrt(@as(f64, d2) / @as(f64, @max(r2, 1.0))) * 0.35;
                const s = std.math.clamp(strength * falloff, 0.0, 1.0);
                grid.v[idx] = @max(grid.v[idx], s);
                grid.u[idx] = @min(grid.u[idx], 1.0 - s);
            }
        }
    }
}

fn splitmix(state: *u64) u64 {
    state.* +%= 0x9E3779B97F4A7C15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

fn seedSymphony() void {
    // Reset to homogeneous rest state (u = 1, v = 0) via unmodified ingot.Grid.clear
    grid.clear();

    // Plant organic noisy clusters so morphogenesis immediately branches organically
    var state = base_seed;
    const clusters: usize = 18;
    for (0..clusters) |_| {
        const cx: f32 = 8.0 + @as(f32, @floatFromInt(splitmix(&state) % (SIM_W - 16)));
        const cy: f32 = 8.0 + @as(f32, @floatFromInt(splitmix(&state) % (SIM_H - 16)));
        injectReagent(cx, cy, 2.2, 0.92);
        const off_x: f32 = @as(f32, @floatFromInt(splitmix(&state) % 5)) - 2.0;
        const off_y: f32 = @as(f32, @floatFromInt(splitmix(&state) % 5)) - 2.0;
        injectReagent(cx + off_x, cy + off_y, 1.6, 0.85);
    }

    // Subtle organic wave across the center
    const mid_y: f32 = @as(f32, SIM_H) * 0.5;
    var x: usize = 16;
    while (x < SIM_W - 16) : (x += 6) {
        const fx: f32 = @floatFromInt(x);
        const fy = mid_y + 11.0 * @sin(fx * 0.16);
        injectReagent(fx, fy, 1.9, 0.90);
    }
}

export fn argus_init(width: u32, height: u32, seed: u32) callconv(.c) void {
    fb.resize(width, height);
    base_seed = if (seed == 0) 2026 else @as(u64, seed);
    frame_counter = 0;
    ptr_seen = false;
    ptr_down = false;

    fba = std.heap.FixedBufferAllocator.init(&grid_mem);
    grid = ingot.Grid.init(fba.allocator(), SIM_W, SIM_H) catch unreachable;
    seedSymphony();

    // Pre-warm PDE via unmodified ingot.Grid.evolve so Frame 1 shows lush organic coral
    const warm_p = ingot.Params{
        .feed = 0.041,
        .kill = 0.060,
        .du = 0.16,
        .dv = 0.08,
        .dt = 1.0,
    };
    _ = grid.evolve(warm_p, 820);
    initialized = true;
}

export fn argus_step(dt_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 2026);
    const dt = std.math.clamp(dt_sec, 0.004, 0.05);

    const sx = ptr_x * @as(f32, @floatFromInt(SIM_W - 1));
    const sy = ptr_y * @as(f32, @floatFromInt(SIM_H - 1));

    if (ptr_down) {
        injectReagent(sx, sy, 3.0, 0.95);
    } else if (ptr_seen) {
        const moved = @abs(ptr_x - prev_ptr_x) + @abs(ptr_y - prev_ptr_y);
        if (moved > 0.002) {
            injectReagent(sx, sy, 1.5, 0.72);
        }
    }
    prev_ptr_x = ptr_x;
    prev_ptr_y = ptr_y;

    const p = currentParams();
    const steps: usize = @min(@as(usize, 8), @max(@as(usize, 4), @as(usize, @intFromFloat(@round(dt * 360.0)))));
    _ = grid.evolve(p, steps);

    // Periodically inspect PDE health via ingot.Grid.stats() and revive if extinct
    frame_counter +%= 1;
    if ((frame_counter & 31) == 0) {
        const s = grid.stats();
        if (s.variance_v < 0.0004) {
            const t_ang = @as(f32, @floatFromInt(frame_counter)) * 0.13;
            const cx = @as(f32, @floatFromInt(SIM_W)) * (0.5 + 0.18 * @cos(t_ang));
            const cy = @as(f32, @floatFromInt(SIM_H)) * (0.5 + 0.18 * @sin(t_ang));
            injectReagent(cx, cy, 3.0, 0.96);
        }
    }
}

export fn argus_draw(time_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 2026);

    const shimmer = 0.03 * @sin(time_sec * 1.4);

    // Pass 1: Shade all 96x64 PDE cells once with embossed reaction-front lighting
    var sy: usize = 0;
    while (sy < SIM_H) : (sy += 1) {
        const row = sy * SIM_W;
        const ym = if (sy == 0) 0 else sy - 1;
        const yp = if (sy + 1 >= SIM_H) SIM_H - 1 else sy + 1;
        var sx: usize = 0;
        while (sx < SIM_W) : (sx += 1) {
            const xm = if (sx == 0) 0 else sx - 1;
            const xp = if (sx + 1 >= SIM_W) SIM_W - 1 else sx + 1;

            const v: f32 = @floatCast(grid.v[row + sx]);
            const gx: f32 = @floatCast(grid.v[row + xp] - grid.v[row + xm]);
            const gy: f32 = @floatCast(grid.v[yp * SIM_W + sx] - grid.v[ym * SIM_W + sx]);
            const grad = @sqrt(gx * gx + gy * gy);
            const emboss = (gx + gy) * 0.95;

            const heat = std.math.clamp(v * 2.15 + emboss + grad * 0.55 + shimmer * v, 0.0, 1.0);
            const col = abi.obsidianAmberColor(heat);
            const rim = std.math.clamp((grad - 0.06) * 4.2, 0.0, 1.0);

            const idx = row + sx;
            cell_r[idx] = @as(f32, @floatFromInt(col[0])) * (1.0 - rim * 0.58) + 34.0 * rim * 0.58;
            cell_g[idx] = @as(f32, @floatFromInt(col[1])) * (1.0 - rim * 0.58) + 218.0 * rim * 0.58;
            cell_b[idx] = @as(f32, @floatFromInt(col[2])) * (1.0 - rim * 0.58) + 246.0 * rim * 0.58;
        }
    }

    // Pass 2: Ultra-fast bilinear RGB upsample to full framebuffer (60+ FPS)
    const w = fb.width;
    const h = fb.height;
    const scale_x = @as(f32, @floatFromInt(SIM_W - 2)) / @as(f32, @floatFromInt(w));
    const scale_y = @as(f32, @floatFromInt(SIM_H - 2)) / @as(f32, @floatFromInt(h));

    var py: u32 = 0;
    while (py < h) : (py += 1) {
        const fy = @as(f32, @floatFromInt(py)) * scale_y;
        const y0: usize = @intFromFloat(fy);
        const ty = fy - @as(f32, @floatFromInt(y0));
        const ity = 1.0 - ty;
        const row0 = y0 * SIM_W;
        const row1 = row0 + SIM_W;
        const dst_row: usize = @as(usize, py) * @as(usize, w) * 4;

        var px: u32 = 0;
        while (px < w) : (px += 1) {
            const fx = @as(f32, @floatFromInt(px)) * scale_x;
            const x0: usize = @intFromFloat(fx);
            const tx = fx - @as(f32, @floatFromInt(x0));
            const itx = 1.0 - tx;

            const w00 = itx * ity;
            const w10 = tx * ity;
            const w01 = itx * ty;
            const w11 = tx * ty;

            const idx0 = row0 + x0;
            const idx1 = row1 + x0;
            const rf = cell_r[idx0] * w00 + cell_r[idx0 + 1] * w10 + cell_r[idx1] * w01 + cell_r[idx1 + 1] * w11;
            const gf = cell_g[idx0] * w00 + cell_g[idx0 + 1] * w10 + cell_g[idx1] * w01 + cell_g[idx1 + 1] * w11;
            const bf = cell_b[idx0] * w00 + cell_b[idx0 + 1] * w10 + cell_b[idx1] * w01 + cell_b[idx1 + 1] * w11;

            const off = dst_row + @as(usize, px) * 4;
            fb.pixels[off] = @intFromFloat(std.math.clamp(rf, 0.0, 255.0));
            fb.pixels[off + 1] = @intFromFloat(std.math.clamp(gf, 0.0, 255.0));
            fb.pixels[off + 2] = @intFromFloat(std.math.clamp(bf, 0.0, 255.0));
            fb.pixels[off + 3] = 255;
        }
    }

    // Crisp reagent pipette cursor overlay when hovering/painting
    if (ptr_seen) {
        const cx: i32 = @intFromFloat(@round(ptr_x * @as(f32, @floatFromInt(w))));
        const cy: i32 = @intFromFloat(@round(ptr_y * @as(f32, @floatFromInt(h))));
        const rad: f32 = if (ptr_down) 14.0 else 9.0;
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
                if (ptr_down) 190 else 211,
                if (ptr_down) 45 else 238,
                210,
            );
        }
    }
}

export fn argus_pixels() callconv(.c) [*]const u8 {
    if (!initialized) argus_init(480, 320, 2026);
    return &fb.pixels;
}

export fn argus_width() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 2026);
    return fb.width;
}

export fn argus_height() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 2026);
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
        0 => param_feed = v,
        1 => param_kill = v,
        else => {},
    }
}
