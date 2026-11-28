//! Argus WASM Exhibit: Perlin, Simplex & Worley Noise with Domain-Warped fBm
//! Wraps unmodified verified Olympics ingot `9380fcb823` (OR-Particle-1, mut 0.92).

const std = @import("std");
const abi = @import("abi.zig");
const ingot = @import("ingots/noise_fbm_ingot.zig");

const GRID_W: usize = 120;
const GRID_H: usize = 80;

var fb: abi.Framebuffer = .{ .width = 0, .height = 0 };
var height_field: [GRID_W * GRID_H]f32 = @splat(0.0);
var cell_field: [GRID_W * GRID_H]f32 = @splat(0.0);

var perm_main: ingot.Perm = undefined;
var perm_warp: ingot.Perm = undefined;
var perm_cell: ingot.Perm = undefined;

var initialized: bool = false;
var sim_time: f32 = 0.0;

var param_scale: f32 = 0.50; // 0..1 -> spatial frequency & fBm octaves
var param_blend: f32 = 0.45; // 0..1 -> Perlin fBm <-> Simplex Warp <-> Worley Cellular

var ptr_x: f32 = 0.5;
var ptr_y: f32 = 0.5;
var ptr_down: bool = false;
var ptr_seen: bool = false;
var smooth_lens_x: f32 = 0.5;
var smooth_lens_y: f32 = 0.5;

export fn argus_init(width: u32, height: u32, seed: u32) callconv(.c) void {
    fb.resize(width, height);
    const s: u64 = if (seed == 0) 9001 else @as(u64, seed);
    perm_main = ingot.Perm.init(s);
    perm_warp = ingot.Perm.init(s ^ 0x517CC1B727220A95);
    perm_cell = ingot.Perm.init(s *% 6364136223846793005 +% 1442695040888963407);
    sim_time = 0.0;
    ptr_seen = false;
    ptr_down = false;
    smooth_lens_x = 0.5;
    smooth_lens_y = 0.5;
    initialized = true;
}

export fn argus_step(dt_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 9001);
    const dt = std.math.clamp(dt_sec, 0.001, 0.05);
    sim_time += dt;

    const tx: f32 = if (ptr_seen) ptr_x else 0.5 + 0.28 * @cos(sim_time * 0.48);
    const ty: f32 = if (ptr_seen) ptr_y else 0.5 + 0.24 * @sin(sim_time * 0.72);
    const k = 1.0 - @exp(-dt * 12.0);
    smooth_lens_x += (tx - smooth_lens_x) * k;
    smooth_lens_y += (ty - smooth_lens_y) * k;
}

export fn argus_draw(time_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 9001);

    const freq: f64 = 1.5 + @as(f64, param_scale) * 3.1;
    const octaves: u32 = 2 + @as(u32, @intFromFloat(@round(param_scale * 2.0)));
    const fbm_params = ingot.FbmParams{
        .octaves = octaves,
        .lacunarity = 2.02,
        .gain = 0.50,
    };

    const blend: f64 = @floatCast(param_blend);
    const warp_strength: f64 = 0.28 + 0.44 * @sin(blend * std.math.pi) + (if (ptr_down) @as(f64, 0.25) else 0.0);
    const worley_weight: f64 = std.math.clamp((blend - 0.12) / 0.88, 0.0, 1.0);

    const drift_x: f64 = @as(f64, sim_time) * 0.20;
    const drift_y: f64 = @as(f64, sim_time) * 0.13;
    const aspect: f64 = @as(f64, @floatFromInt(fb.width)) / @as(f64, @floatFromInt(fb.height));
    const lens_x: f64 = @floatCast(smooth_lens_x);
    const lens_y: f64 = @floatCast(smooth_lens_y);
    const swirl_amp: f64 = if (ptr_down) 1.35 else 0.52;

    // Pass 1: Evaluate genuine unmodified ingot Simplex, fBm, Perlin & Worley on 120x80 grid
    var gy: usize = 0;
    while (gy < GRID_H) : (gy += 1) {
        const ny: f64 = @as(f64, @floatFromInt(gy)) / @as(f64, @floatFromInt(GRID_H - 1));
        const row = gy * GRID_W;
        var gx: usize = 0;
        while (gx < GRID_W) : (gx += 1) {
            const nx: f64 = @as(f64, @floatFromInt(gx)) / @as(f64, @floatFromInt(GRID_W - 1));

            // Interactive cursor gravitational vortex domain warp
            const ldx = (nx - lens_x) * aspect;
            const ldy = ny - lens_y;
            const ld2 = ldx * ldx + ldy * ldy;
            const influence = @exp(-ld2 * 14.0);
            const ang = influence * swirl_amp;
            const ca = @cos(ang);
            const sa = @sin(ang);
            const rx = ldx * ca - ldy * sa;
            const ry = ldx * sa + ldy * ca;

            const sx = (lens_x * aspect + rx) * freq + drift_x;
            const sy = (lens_y + ry) * freq + drift_y;

            // Real Simplex domain warp via ingot.simplex2
            const wx = ingot.simplex2(&perm_warp, sx * 0.52 + 2.3, sy * 0.52 - drift_y * 0.5);
            const wy = ingot.simplex2(&perm_warp, sx * 0.52 - drift_x * 0.4, sy * 0.52 + 6.1);

            const px = sx + wx * warp_strength;
            const py = sy + wy * warp_strength;

            // Real multi-octave fBm via ingot.fbm2
            const fbm_val = ingot.fbm2(&perm_main, px, py, fbm_params);
            const fbm_n = std.math.clamp(fbm_val * 0.72 + 0.46, 0.0, 1.0);

            // Real fine Perlin accent via ingot.perlin2
            const perl = ingot.perlin2(&perm_main, px * 1.4 - drift_y * 0.5, py * 1.4 + drift_x * 0.5);
            const ridge = 1.0 - @abs(perl);

            // Real cellular Worley crystal distance via ingot.worley2
            const worley_d = ingot.worley2(&perm_cell, px * 0.92, py * 0.92);
            const worley_n = std.math.clamp(1.0 - worley_d * 0.92, 0.0, 1.0);

            const base = fbm_n * (1.0 - worley_weight * 0.58) + worley_n * (worley_weight * 0.58);
            const mixed = base * 0.88 + ridge * 0.10 + influence * (if (ptr_down) @as(f64, 0.16) else 0.06);

            height_field[row + gx] = @floatCast(std.math.clamp(mixed, 0.0, 1.0));
            cell_field[row + gx] = @floatCast(std.math.clamp(worley_d * 0.95, 0.0, 1.0));
        }
    }

    // Pass 2: Fast single-tap bilinear upsample + razor-sharp topographic iso-contours
    const w = fb.width;
    const h = fb.height;
    const scale_x = @as(f32, @floatFromInt(GRID_W - 2)) / @as(f32, @floatFromInt(w));
    const scale_y = @as(f32, @floatFromInt(GRID_H - 2)) / @as(f32, @floatFromInt(h));
    const contour_freq: f32 = 8.0 + param_scale * 4.0;
    const pulse: f32 = 0.025 * @sin(time_sec * 1.8);

    var py_i: u32 = 0;
    while (py_i < h) : (py_i += 1) {
        const fy = @as(f32, @floatFromInt(py_i)) * scale_y;
        const y0: usize = @intFromFloat(fy);
        const ty = fy - @as(f32, @floatFromInt(y0));
        const ity = 1.0 - ty;
        const row0 = y0 * GRID_W;
        const row1 = row0 + GRID_W;
        const row_off: usize = @as(usize, py_i) * @as(usize, w) * 4;

        var px_i: u32 = 0;
        while (px_i < w) : (px_i += 1) {
            const fx = @as(f32, @floatFromInt(px_i)) * scale_x;
            const x0: usize = @intFromFloat(fx);
            const tx = fx - @as(f32, @floatFromInt(x0));
            const itx = 1.0 - tx;

            const w00 = itx * ity;
            const w10 = tx * ity;
            const w01 = itx * ty;
            const w11 = tx * ty;

            const idx0 = row0 + x0;
            const idx1 = row1 + x0;
            const elev = height_field[idx0] * w00 + height_field[idx0 + 1] * w10 + height_field[idx1] * w01 + height_field[idx1 + 1] * w11;
            const cell_e = cell_field[idx0] * w00 + cell_field[idx0 + 1] * w10 + cell_field[idx1] * w01 + cell_field[idx1 + 1] * w11;

            // Smooth bilinear slope from cell corners (zero vertical banding)
            const dx_g = (height_field[idx0 + 1] - height_field[idx0]) * ity + (height_field[idx1 + 1] - height_field[idx1]) * ty;
            const dy_g = (height_field[idx1] - height_field[idx0]) * itx + (height_field[idx1 + 1] - height_field[idx0 + 1]) * tx;
            const slope = std.math.clamp((dx_g + dy_g) * 1.15, -0.14, 0.14);

            // Moody dark-obsidian valleys rising to glowing molten-amber volcanic ridges
            const shaped = std.math.clamp((elev - 0.14) * 1.18, 0.0, 1.0);
            const heat = std.math.clamp(shaped * shaped * 0.90 + slope + pulse * shaped, 0.0, 0.94);
            var col = abi.obsidianAmberColor(heat);

            // Razor-sharp glowing cartographic iso-elevation contour lines
            const band = elev * contour_freq;
            const frac = band - @floor(band);
            const dist_line = @min(frac, 1.0 - frac);
            const contour = std.math.clamp(1.0 - dist_line * 24.0, 0.0, 1.0);

            if (contour > 0.02 and elev > 0.24) {
                const is_cyan = (elev > 0.62) or (param_blend > 0.60 and cell_e > 0.70);
                const c_amt = contour * (if (is_cyan) @as(f32, 0.82) else 0.58);
                const tr: f32 = if (is_cyan) 34.0 else 245.0;
                const tg: f32 = if (is_cyan) 220.0 else 174.0;
                const tb: f32 = if (is_cyan) 244.0 else 42.0;
                col = .{
                    @intFromFloat(std.math.clamp(@as(f32, @floatFromInt(col[0])) * (1.0 - c_amt) + tr * c_amt, 0.0, 255.0)),
                    @intFromFloat(std.math.clamp(@as(f32, @floatFromInt(col[1])) * (1.0 - c_amt) + tg * c_amt, 0.0, 255.0)),
                    @intFromFloat(std.math.clamp(@as(f32, @floatFromInt(col[2])) * (1.0 - c_amt) + tb * c_amt, 0.0, 255.0)),
                };
            }

            const off = row_off + @as(usize, px_i) * 4;
            fb.pixels[off] = col[0];
            fb.pixels[off + 1] = col[1];
            fb.pixels[off + 2] = col[2];
            fb.pixels[off + 3] = 255;
        }
    }

    // Subtle sonar lens reticle around interactive warp focus
    const cx: i32 = @intFromFloat(@round(smooth_lens_x * @as(f32, @floatFromInt(w))));
    const cy: i32 = @intFromFloat(@round(smooth_lens_y * @as(f32, @floatFromInt(h))));
    const rad: f32 = if (ptr_down) 18.0 + 2.5 * @sin(time_sec * 7.0) else 11.0;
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
            34,
            211,
            238,
            if (ptr_seen) 205 else 110,
        );
    }
    fb.fillCircle(cx, cy, 2, 245, 190, 50, if (ptr_seen) 235 else 130);
}

export fn argus_pixels() callconv(.c) [*]const u8 {
    if (!initialized) argus_init(480, 320, 9001);
    return &fb.pixels;
}

export fn argus_width() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 9001);
    return fb.width;
}

export fn argus_height() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 9001);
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
        0 => param_scale = v,
        1 => param_blend = v,
        else => {},
    }
}
