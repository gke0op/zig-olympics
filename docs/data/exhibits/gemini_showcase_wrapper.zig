//! Argus WASM Exhibit: Kruskal Spanning-Tree Labyrinth & Live A*/BFS Pathfinder
//! Wraps unmodified verified Olympics ingot `8f4b9a5e60` (GM-Gemini-3.6-Flash, mut 0.83).

const std = @import("std");
const abi = @import("abi.zig");
const ingot = @import("ingots/gemini_showcase_ingot.zig");

const MAX_CELLS: usize = 34 * 24;

var fb: abi.Framebuffer = .{ .width = 0, .height = 0 };
var maze_mem: [256 * 1024]u8 = undefined;
var solve_mem: [512 * 1024]u8 = undefined;

var maze: ingot.GridMaze = undefined;
var has_maze: bool = false;
var initialized: bool = false;
var base_seed: u32 = 42;
var sim_time: f32 = 0.0;

var param_density: f32 = 0.50; // 0..1 -> 11x7 .. 31x21 cells
var param_topology: f32 = 0.35; // 0..1 -> selects spanning tree seed variant

var cur_cols: usize = 0;
var cur_rows: usize = 0;
var cur_topo_idx: u32 = 9999;

var start_pt: ingot.MazeSolver.Point = .{ .r = 0, .c = 0 };
var goal_pt: ingot.MazeSolver.Point = .{ .r = 10, .c = 18 };
var last_solved_start: ingot.MazeSolver.Point = .{ .r = 999, .c = 999 };
var last_solved_goal: ingot.MazeSolver.Point = .{ .r = 999, .c = 999 };

var path_buf: [MAX_CELLS]ingot.MazeSolver.Point = undefined;
var path_len: usize = 0;
var bfs_verified_len: usize = 0;
var cell_dist: [MAX_CELLS]u16 = @splat(0);
var max_cell_dist: u16 = 1;

var ptr_x: f32 = 0.75;
var ptr_y: f32 = 0.75;
var ptr_down: bool = false;
var ptr_seen: bool = false;

fn desiredCols() usize {
    const c = 11.0 + std.math.clamp(param_density, 0.0, 1.0) * 20.0;
    return @min(@as(usize, 31), @max(@as(usize, 11), @as(usize, @intFromFloat(@round(c)))));
}

fn desiredRows(cols: usize) usize {
    const aspect = @as(f32, @floatFromInt(fb.height)) / @as(f32, @floatFromInt(@max(fb.width, 1)));
    const r = @as(f32, @floatFromInt(cols)) * aspect;
    return @min(@as(usize, 21), @max(@as(usize, 7), @as(usize, @intFromFloat(@round(r)))));
}

fn desiredTopoIdx() u32 {
    return @intFromFloat(@round(std.math.clamp(param_topology, 0.0, 1.0) * 31.0));
}

fn computeDistanceGlow() void {
    const total = maze.width * maze.height;
    for (0..total) |i| cell_dist[i] = 0xFFFF;
    var queue: [MAX_CELLS]usize = undefined;
    var head: usize = 0;
    var tail: usize = 0;

    const s_idx = maze.index(start_pt.r, start_pt.c);
    cell_dist[s_idx] = 0;
    queue[tail] = s_idx;
    tail += 1;
    max_cell_dist = 1;

    const dirs = [_]ingot.Direction{ .north, .east, .south, .west };
    while (head < tail) {
        const idx = queue[head];
        head += 1;
        const r = idx / maze.width;
        const c = idx % maze.width;
        const d = cell_dist[idx];
        if (d > max_cell_dist) max_cell_dist = d;

        for (dirs) |dir| {
            if (maze.isConnected(r, c, dir)) {
                const nr: usize = @intCast(@as(i32, @intCast(r)) + dir.dRow());
                const nc: usize = @intCast(@as(i32, @intCast(c)) + dir.dCol());
                const nidx = maze.index(nr, nc);
                if (cell_dist[nidx] == 0xFFFF) {
                    cell_dist[nidx] = d + 1;
                    queue[tail] = nidx;
                    tail += 1;
                }
            }
        }
    }
}

fn solveCurrentPath() void {
    if (!has_maze) return;
    if (start_pt.r == last_solved_start.r and start_pt.c == last_solved_start.c and
        goal_pt.r == last_solved_goal.r and goal_pt.c == last_solved_goal.c)
    {
        return;
    }

    var sfba = std.heap.FixedBufferAllocator.init(&solve_mem);
    const salloc = sfba.allocator();

    // Primary optimal route solved by unmodified ingot.MazeSolver.solveAStar
    const astar_opt = ingot.MazeSolver.solveAStar(maze, start_pt, goal_pt, salloc) catch null;
    if (astar_opt) |p| {
        const n = @min(p.len, MAX_CELLS);
        @memcpy(path_buf[0..n], p[0..n]);
        path_len = n;
    } else {
        path_len = 0;
    }

    // Cross-verify shortest path distance using unmodified ingot.MazeSolver.solveBfs
    const bfs_opt = ingot.MazeSolver.solveBfs(maze, start_pt, goal_pt, salloc) catch null;
    bfs_verified_len = if (bfs_opt) |bp| bp.len else 0;

    if (start_pt.r != last_solved_start.r or start_pt.c != last_solved_start.c) {
        computeDistanceGlow();
    }

    last_solved_start = start_pt;
    last_solved_goal = goal_pt;
}

fn rebuildMazeIfNeeded() void {
    const cols = desiredCols();
    const rows = desiredRows(cols);
    const topo = desiredTopoIdx();
    if (has_maze and cols == cur_cols and rows == cur_rows and topo == cur_topo_idx) return;

    var mfba = std.heap.FixedBufferAllocator.init(&maze_mem);
    const malloc = mfba.allocator();

    // Build perfect spanning-tree labyrinth via unmodified ingot.GridMaze + MazeGenerator.generateKruskal
    maze = ingot.GridMaze.init(malloc, cols, rows) catch unreachable;
    const seed64: u64 = (@as(u64, base_seed) *% 2654435761) ^ (@as(u64, topo) *% 0x9E3779B97F4A7C15) ^ (@as(u64, cols) << 8) ^ rows;
    ingot.MazeGenerator.generateKruskal(&maze, seed64, malloc) catch unreachable;

    cur_cols = cols;
    cur_rows = rows;
    cur_topo_idx = topo;
    has_maze = true;

    start_pt = .{ .r = 0, .c = 0 };
    goal_pt = .{ .r = rows - 1, .c = cols - 1 };
    last_solved_start = .{ .r = 999, .c = 999 };
    last_solved_goal = .{ .r = 999, .c = 999 };
    solveCurrentPath();
}

const Layout = struct {
    cell: i32,
    ox: i32,
    oy: i32,
};

fn mazeLayout() Layout {
    const pad: i32 = 16;
    const avail_w: i32 = @as(i32, @intCast(fb.width)) - pad * 2;
    const avail_h: i32 = @as(i32, @intCast(fb.height)) - pad * 2;
    const cw = @divTrunc(avail_w, @as(i32, @intCast(@max(maze.width, 1))));
    const ch = @divTrunc(avail_h, @as(i32, @intCast(@max(maze.height, 1))));
    const cell = @max(@as(i32, 8), @min(cw, ch));
    const total_w = cell * @as(i32, @intCast(maze.width));
    const total_h = cell * @as(i32, @intCast(maze.height));
    return .{
        .cell = cell,
        .ox = @divTrunc(@as(i32, @intCast(fb.width)) - total_w, 2),
        .oy = @divTrunc(@as(i32, @intCast(fb.height)) - total_h, 2),
    };
}

fn pointerToCell(nx: f32, ny: f32) ingot.MazeSolver.Point {
    const lay = mazeLayout();
    const px: i32 = @intFromFloat(nx * @as(f32, @floatFromInt(fb.width)));
    const py: i32 = @intFromFloat(ny * @as(f32, @floatFromInt(fb.height)));
    const c_raw = @divFloor(px - lay.ox, lay.cell);
    const r_raw = @divFloor(py - lay.oy, lay.cell);
    const c: usize = @intCast(std.math.clamp(c_raw, 0, @as(i32, @intCast(maze.width)) - 1));
    const r: usize = @intCast(std.math.clamp(r_raw, 0, @as(i32, @intCast(maze.height)) - 1));
    return .{ .r = r, .c = c };
}

export fn argus_init(width: u32, height: u32, seed: u32) callconv(.c) void {
    fb.resize(width, height);
    base_seed = if (seed == 0) 3600 else seed;
    sim_time = 0.0;
    ptr_seen = false;
    ptr_down = false;
    has_maze = false;
    rebuildMazeIfNeeded();
    initialized = true;
}

export fn argus_step(dt_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 3600);
    const dt = std.math.clamp(dt_sec, 0.002, 0.05);
    sim_time += dt;

    rebuildMazeIfNeeded();

    if (ptr_seen) {
        const pt = pointerToCell(ptr_x, ptr_y);
        if (ptr_down) {
            start_pt = pt;
        } else {
            goal_pt = pt;
        }
    } else {
        // Autonomous labyrinth tour sweeping corners & corridors from Frame 1
        const w_f: f32 = @floatFromInt(maze.width - 1);
        const h_f: f32 = @floatFromInt(maze.height - 1);
        const gx = (0.5 + 0.46 * @cos(sim_time * 0.42)) * w_f;
        const gy = (0.5 + 0.46 * @sin(sim_time * 0.67 + 0.8)) * h_f;
        goal_pt = .{
            .r = @min(maze.height - 1, @as(usize, @intFromFloat(@max(0.0, @round(gy))))),
            .c = @min(maze.width - 1, @as(usize, @intFromFloat(@max(0.0, @round(gx))))),
        };
    }

    solveCurrentPath();
}

fn fillRect(x0: i32, y0: i32, x1: i32, y1: i32, r: u8, g: u8, b: u8, alpha: u8) void {
    var py = y0;
    while (py < y1) : (py += 1) {
        var px = x0;
        while (px < x1) : (px += 1) {
            fb.blendPixel(px, py, r, g, b, alpha);
        }
    }
}

export fn argus_draw(time_sec: f32) callconv(.c) void {
    if (!initialized) argus_init(480, 320, 3600);
    rebuildMazeIfNeeded();
    solveCurrentPath();
    fb.clear(9, 11, 18);
    if (!has_maze) return;

    const lay = mazeLayout();
    const cell = lay.cell;
    const half = @divTrunc(cell, 2);
    const max_d: f32 = @floatFromInt(@max(max_cell_dist, 1));

    // Pass 1: Recessed obsidian chamber floors with radial topological depth sheen
    for (0..maze.height) |r| {
        const y0 = lay.oy + @as(i32, @intCast(r)) * cell;
        for (0..maze.width) |c| {
            const x0 = lay.ox + @as(i32, @intCast(c)) * cell;
            const d_raw = cell_dist[maze.index(r, c)];
            const d_norm: f32 = if (d_raw == 0xFFFF) 0.0 else @as(f32, @floatFromInt(d_raw)) / max_d;
            const wave = 0.05 * @sin(d_norm * 9.0 - time_sec * 2.8);
            const heat = std.math.clamp(0.06 + (1.0 - d_norm) * 0.28 + wave, 0.03, 0.38);
            const col = abi.obsidianAmberColor(heat);
            fillRect(x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1, col[0], col[1], col[2], 235);
        }
    }

    // Pass 2: Soft glowing floor highlight under the solved A* shortest path
    if (path_len > 0) {
        for (path_buf[0..path_len], 0..) |pt, idx| {
            const frac = @as(f32, @floatFromInt(idx)) / @as(f32, @floatFromInt(@max(path_len - 1, 1)));
            const x0 = lay.ox + @as(i32, @intCast(pt.c)) * cell;
            const y0 = lay.oy + @as(i32, @intCast(pt.r)) * cell;
            const col = abi.obsidianAmberColor(0.32 + frac * 0.38);
            fillRect(x0 + 2, y0 + 2, x0 + cell - 2, y0 + cell - 2, col[0], col[1], col[2], 95);
        }
    }

    // Pass 3: Architectural chamfered obsidian-steel labyrinth walls
    const wall_r: u8 = 74;
    const wall_g: u8 = 88;
    const wall_b: u8 = 114;
    for (0..maze.height) |r| {
        const y0 = lay.oy + @as(i32, @intCast(r)) * cell;
        const y1 = y0 + cell;
        for (0..maze.width) |c| {
            const x0 = lay.ox + @as(i32, @intCast(c)) * cell;
            const x1 = x0 + cell;

            if (!maze.isConnected(r, c, .north)) {
                fb.drawLine(x0, y0, x1, y0, wall_r, wall_g, wall_b, 235);
                fb.drawLine(x0, y0 + 1, x1, y0 + 1, 20, 24, 36, 180);
            }
            if (!maze.isConnected(r, c, .west)) {
                fb.drawLine(x0, y0, x0, y1, wall_r, wall_g, wall_b, 235);
                fb.drawLine(x0 + 1, y0, x0 + 1, y1, 20, 24, 36, 180);
            }
            if (r + 1 == maze.height and !maze.isConnected(r, c, .south)) {
                fb.drawLine(x0, y1, x1, y1, wall_r, wall_g, wall_b, 245);
            }
            if (c + 1 == maze.width and !maze.isConnected(r, c, .east)) {
                fb.drawLine(x1, y0, x1, y1, wall_r, wall_g, wall_b, 245);
            }
        }
    }

    // Outer perimeter subtle amber trim
    const rx0 = lay.ox - 2;
    const ry0 = lay.oy - 2;
    const rx1 = lay.ox + @as(i32, @intCast(maze.width)) * cell + 2;
    const ry1 = lay.oy + @as(i32, @intCast(maze.height)) * cell + 2;
    fb.drawLine(rx0, ry0, rx1, ry0, 245, 158, 11, 115);
    fb.drawLine(rx0, ry1, rx1, ry1, 245, 158, 11, 115);
    fb.drawLine(rx0, ry0, rx0, ry1, 245, 158, 11, 115);
    fb.drawLine(rx1, ry0, rx1, ry1, 245, 158, 11, 115);

    // Pass 4: Radiant molten-amber A* shortest-path conduit + racing electric-cyan packets
    if (path_len >= 2) {
        const verified_match = (bfs_verified_len == path_len);
        const aura_rad: i32 = @max(@as(i32, 1), @divTrunc(cell, 5));
        var i: usize = 0;
        while (i + 1 < path_len) : (i += 1) {
            const p0 = path_buf[i];
            const p1 = path_buf[i + 1];
            const x0 = lay.ox + @as(i32, @intCast(p0.c)) * cell + half;
            const y0 = lay.oy + @as(i32, @intCast(p0.r)) * cell + half;
            const x1 = lay.ox + @as(i32, @intCast(p1.c)) * cell + half;
            const y1 = lay.oy + @as(i32, @intCast(p1.r)) * cell + half;

            fb.drawThickLine(x0, y0, x1, y1, aura_rad + 1, 245, 145, 16, 85);
            fb.drawThickLine(x0, y0, x1, y1, @max(@as(i32, 1), aura_rad - 1), 255, 206, 88, 225);
        }

        // Racing electric-cyan packets flowing along the solved A* trajectory
        const seg_count: f32 = @floatFromInt(path_len - 1);
        const packets: usize = 3;
        for (0..packets) |pk| {
            const phase = @mod(time_sec * 0.42 + @as(f32, @floatFromInt(pk)) / @as(f32, @floatFromInt(packets)), 1.0);
            const pos_f = phase * seg_count;
            const idx: usize = @min(path_len - 2, @as(usize, @intFromFloat(@floor(pos_f))));
            const frac = pos_f - @as(f32, @floatFromInt(idx));
            const p0 = path_buf[idx];
            const p1 = path_buf[idx + 1];

            const x0: f32 = @floatFromInt(lay.ox + @as(i32, @intCast(p0.c)) * cell + half);
            const y0: f32 = @floatFromInt(lay.oy + @as(i32, @intCast(p0.r)) * cell + half);
            const x1: f32 = @floatFromInt(lay.ox + @as(i32, @intCast(p1.c)) * cell + half);
            const y1: f32 = @floatFromInt(lay.oy + @as(i32, @intCast(p1.r)) * cell + half);

            const px: i32 = @intFromFloat(@round(x0 + (x1 - x0) * frac));
            const py: i32 = @intFromFloat(@round(y0 + (y1 - y0) * frac));
            const r_glow = @max(@as(i32, 3), @divTrunc(cell, 3));
            fb.fillCircle(px, py, r_glow, if (verified_match) 34 else 255, 220, 248, 125);
            fb.fillCircle(px, py, @max(@as(i32, 1), r_glow - 2), 230, 252, 255, 255);
        }
    }

    // Pass 5: Start portal (Electric Cyan) & Goal beacon (Molten Amber)
    const sx = lay.ox + @as(i32, @intCast(start_pt.c)) * cell + half;
    const sy = lay.oy + @as(i32, @intCast(start_pt.r)) * cell + half;
    const gx = lay.ox + @as(i32, @intCast(goal_pt.c)) * cell + half;
    const gy = lay.oy + @as(i32, @intCast(goal_pt.r)) * cell + half;
    const beacon_r = @max(@as(i32, 3), @divTrunc(cell, 3));

    fb.fillCircle(sx, sy, beacon_r + 2, 34, 211, 238, 115);
    fb.fillCircle(sx, sy, beacon_r, 34, 211, 238, 240);
    fb.fillCircle(sx, sy, @max(@as(i32, 1), beacon_r - 2), 232, 252, 255, 255);

    fb.fillCircle(gx, gy, beacon_r + 2, 245, 158, 11, 130);
    fb.fillCircle(gx, gy, beacon_r, 255, 196, 48, 245);
    fb.fillCircle(gx, gy, @max(@as(i32, 1), beacon_r - 2), 255, 248, 215, 255);
}

export fn argus_pixels() callconv(.c) [*]const u8 {
    if (!initialized) argus_init(480, 320, 3600);
    return &fb.pixels;
}

export fn argus_width() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 3600);
    return fb.width;
}

export fn argus_height() callconv(.c) u32 {
    if (!initialized) argus_init(480, 320, 3600);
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
        1 => param_topology = v,
        else => {},
    }
}
