//! Shared Argus-compatible CPU RGBA framebuffer helpers for Zig Olympics WASM exhibits.
//! Every Tier 2 exhibit exports:
//!   - argus_init(width: u32, height: u32, seed: u32) void
//!   - argus_step(dt: f32) void
//!   - argus_draw(time_s: f32) void
//!   - argus_pixels() [*]const u8   (RGBA8888, width * height * 4 bytes)
//!   - argus_width() u32
//!   - argus_height() u32
//!   - argus_pointer(x: f32, y: f32, down: u32) void   (x, y normalized 0..1)
//!   - argus_param(idx: u32, val: f32) void            (val normalized 0..1)

const std = @import("std");

pub const MAX_W: usize = 640;
pub const MAX_H: usize = 420;
pub const MAX_PIXELS: usize = MAX_W * MAX_H;

pub const Framebuffer = struct {
    width: u32 = 480,
    height: u32 = 320,
    pixels: [MAX_PIXELS * 4]u8 = @splat(0),

    pub fn resize(self: *Framebuffer, w: u32, h: u32) void {
        self.width = @min(@max(w, 64), @as(u32, MAX_W));
        self.height = @min(@max(h, 64), @as(u32, MAX_H));
    }

    pub fn clear(self: *Framebuffer, r: u8, g: u8, b: u8) void {
        const count: usize = @as(usize, self.width) * @as(usize, self.height);
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const off = i * 4;
            self.pixels[off] = r;
            self.pixels[off + 1] = g;
            self.pixels[off + 2] = b;
            self.pixels[off + 3] = 255;
        }
    }

    pub fn fade(self: *Framebuffer, bg_r: u8, bg_g: u8, bg_b: u8, keep_num: u16) void {
        // keep_num in 0..256: blends pixel toward background
        const count: usize = @as(usize, self.width) * @as(usize, self.height);
        const inv: u16 = 256 - keep_num;
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const off = i * 4;
            self.pixels[off] = @intCast((@as(u16, self.pixels[off]) * keep_num + @as(u16, bg_r) * inv) >> 8);
            self.pixels[off + 1] = @intCast((@as(u16, self.pixels[off + 1]) * keep_num + @as(u16, bg_g) * inv) >> 8);
            self.pixels[off + 2] = @intCast((@as(u16, self.pixels[off + 2]) * keep_num + @as(u16, bg_b) * inv) >> 8);
            self.pixels[off + 3] = 255;
        }
    }

    pub inline fn setPixel(self: *Framebuffer, x: i32, y: i32, r: u8, g: u8, b: u8) void {
        if (x < 0 or y < 0) return;
        const ux: u32 = @intCast(x);
        const uy: u32 = @intCast(y);
        if (ux >= self.width or uy >= self.height) return;
        const off: usize = (@as(usize, uy) * @as(usize, self.width) + @as(usize, ux)) * 4;
        self.pixels[off] = r;
        self.pixels[off + 1] = g;
        self.pixels[off + 2] = b;
        self.pixels[off + 3] = 255;
    }

    pub inline fn blendPixel(self: *Framebuffer, x: i32, y: i32, r: u8, g: u8, b: u8, alpha: u8) void {
        if (x < 0 or y < 0) return;
        const ux: u32 = @intCast(x);
        const uy: u32 = @intCast(y);
        if (ux >= self.width or uy >= self.height) return;
        const off: usize = (@as(usize, uy) * @as(usize, self.width) + @as(usize, ux)) * 4;
        const a: u16 = alpha;
        const ia: u16 = 255 - a;
        self.pixels[off] = @intCast((@as(u16, r) * a + @as(u16, self.pixels[off]) * ia) / 255);
        self.pixels[off + 1] = @intCast((@as(u16, g) * a + @as(u16, self.pixels[off + 1]) * ia) / 255);
        self.pixels[off + 2] = @intCast((@as(u16, b) * a + @as(u16, self.pixels[off + 2]) * ia) / 255);
        self.pixels[off + 3] = 255;
    }

    pub fn drawLine(self: *Framebuffer, x0_in: i32, y0_in: i32, x1: i32, y1: i32, r: u8, g: u8, b: u8, alpha: u8) void {
        var x0 = x0_in;
        var y0 = y0_in;
        const dx: i32 = @intCast(@abs(x1 - x0));
        const sx: i32 = if (x0 < x1) 1 else -1;
        const dy: i32 = -@as(i32, @intCast(@abs(y1 - y0)));
        const sy: i32 = if (y0 < y1) 1 else -1;
        var err = dx + dy;
        var guard: usize = 0;
        while (guard < 2048) : (guard += 1) {
            self.blendPixel(x0, y0, r, g, b, alpha);
            if (x0 == x1 and y0 == y1) break;
            const e2 = 2 * err;
            if (e2 >= dy) {
                err += dy;
                x0 += sx;
            }
            if (e2 <= dx) {
                err += dx;
                y0 += sy;
            }
        }
    }

    pub fn drawThickLine(self: *Framebuffer, x0: i32, y0: i32, x1: i32, y1: i32, radius: i32, r: u8, g: u8, b: u8, alpha: u8) void {
        const dx_f: f32 = @floatFromInt(x1 - x0);
        const dy_f: f32 = @floatFromInt(y1 - y0);
        const steps: usize = @intFromFloat(@max(1.0, @ceil(@sqrt(dx_f * dx_f + dy_f * dy_f))));
        const capped = @min(steps, 1024);
        var s: usize = 0;
        while (s <= capped) : (s += 1) {
            const t: f32 = @as(f32, @floatFromInt(s)) / @as(f32, @floatFromInt(capped));
            const cx: i32 = @intFromFloat(@round(@as(f32, @floatFromInt(x0)) + dx_f * t));
            const cy: i32 = @intFromFloat(@round(@as(f32, @floatFromInt(y0)) + dy_f * t));
            self.fillCircle(cx, cy, radius, r, g, b, alpha);
        }
    }

    pub fn fillCircle(self: *Framebuffer, cx: i32, cy: i32, rad: i32, r: u8, g: u8, b: u8, alpha: u8) void {
        const r2 = rad * rad;
        var dy: i32 = -rad;
        while (dy <= rad) : (dy += 1) {
            var dx: i32 = -rad;
            while (dx <= rad) : (dx += 1) {
                if (dx * dx + dy * dy <= r2) {
                    self.blendPixel(cx + dx, cy + dy, r, g, b, alpha);
                }
            }
        }
    }

    pub fn fillTriangle(
        self: *Framebuffer,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        r: u8,
        g: u8,
        b: u8,
        alpha: u8,
    ) void {
        const min_x = @max(@as(i32, 0), @as(i32, @intFromFloat(@floor(@min(x0, @min(x1, x2))))));
        const max_x = @min(@as(i32, @intCast(self.width)) - 1, @as(i32, @intFromFloat(@ceil(@max(x0, @max(x1, x2))))));
        const min_y = @max(@as(i32, 0), @as(i32, @intFromFloat(@floor(@min(y0, @min(y1, y2))))));
        const max_y = @min(@as(i32, @intCast(self.height)) - 1, @as(i32, @intFromFloat(@ceil(@max(y0, @max(y1, y2))))));
        const area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (@abs(area) < 1e-4) return;
        const inv = 1.0 / area;

        var py = min_y;
        while (py <= max_y) : (py += 1) {
            const fy: f32 = @as(f32, @floatFromInt(py)) + 0.5;
            var px = min_x;
            while (px <= max_x) : (px += 1) {
                const fx: f32 = @as(f32, @floatFromInt(px)) + 0.5;
                const w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv;
                const w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv;
                const w2 = 1.0 - w0 - w1;
                if (w0 >= -1e-3 and w1 >= -1e-3 and w2 >= -1e-3) {
                    self.blendPixel(px, py, r, g, b, alpha);
                }
            }
        }
    }
};

/// Obsidian -> Molten Amber -> Cyan heat palette (t in 0..1)
pub fn obsidianAmberColor(t_in: f32) [3]u8 {
    const t = std.math.clamp(t_in, 0.0, 1.0);
    if (t < 0.28) {
        const u = t / 0.28;
        return .{
            @intFromFloat(9.0 + u * 26.0),
            @intFromFloat(11.0 + u * 18.0),
            @intFromFloat(18.0 + u * 30.0),
        };
    } else if (t < 0.62) {
        const u = (t - 0.28) / 0.34;
        return .{
            @intFromFloat(35.0 + u * 185.0),
            @intFromFloat(29.0 + u * 96.0),
            @intFromFloat(48.0 - u * 36.0),
        };
    } else if (t < 0.88) {
        const u = (t - 0.62) / 0.26;
        return .{
            @intFromFloat(220.0 + u * 35.0),
            @intFromFloat(125.0 + u * 85.0),
            @intFromFloat(12.0 + u * 60.0),
        };
    } else {
        const u = (t - 0.88) / 0.12;
        return .{
            @intFromFloat(255.0 - u * 145.0),
            @intFromFloat(210.0 + u * 35.0),
            @intFromFloat(72.0 + u * 180.0),
        };
    }
}
