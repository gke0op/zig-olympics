//! TOPIC: [systems and comptime] maze generation and solving

const std = @import("std");

/// Direction bitflags for 2D Grid Representation
pub const Direction = enum(u4) {
    north = 1,
    east = 2,
    south = 4,
    west = 8,

    pub fn opposite(self: Direction) Direction {
        return switch (self) {
            .north => .south,
            .east => .west,
            .south => .north,
            .west => .east,
        };
    }

    pub fn dRow(self: Direction) i32 {
        return switch (self) {
            .north => -1,
            .south => 1,
            .east, .west => 0,
        };
    }

    pub fn dCol(self: Direction) i32 {
        return switch (self) {
            .east => 1,
            .west => -1,
            .north, .south => 0,
        };
    }
};

/// Represents a 2D rectangular maze with wall state per cell.
pub const GridMaze = struct {
    width: usize,
    height: usize,
    /// Bitmask of open directions per cell (row * width + col)
    walls: []u4,

    pub fn init(gpa: std.mem.Allocator, width: usize, height: usize) !GridMaze {
        const walls = try gpa.alloc(u4, width * height);
        @memset(walls, 0);
        return GridMaze{
            .width = width,
            .height = height,
            .walls = walls,
        };
    }

    pub fn deinit(self: *GridMaze, gpa: std.mem.Allocator) void {
        gpa.free(self.walls);
    }

    pub fn index(self: GridMaze, r: usize, c: usize) usize {
        return r * self.width + c;
    }

    pub fn isValid(self: GridMaze, r: i32, c: i32) bool {
        return r >= 0 and r < @as(i32, @intCast(self.height)) and c >= 0 and c < @as(i32, @intCast(self.width));
    }

    pub fn connect(self: *GridMaze, r1: usize, c1: usize, dir: Direction) void {
        const r2 = @as(i32, @intCast(r1)) + dir.dRow();
        const c2 = @as(i32, @intCast(c1)) + dir.dCol();
        if (self.isValid(r2, c2)) {
            const idx1 = self.index(r1, c1);
            const idx2 = self.index(@as(usize, @intCast(r2)), @as(usize, @intCast(c2)));
            self.walls[idx1] |= @backingInt(dir);
            self.walls[idx2] |= @backingInt(dir.opposite());
        }
    }

    pub fn isConnected(self: GridMaze, r: usize, c: usize, dir: Direction) bool {
        const idx = self.index(r, c);
        return (self.walls[idx] & @backingInt(dir)) != 0;
    }
};

/// Disjoint Set Union (DSU) for Kruskal's Maze Generation
pub const Dsu = struct {
    parent: []usize,
    rank: []usize,

    pub fn init(gpa: std.mem.Allocator, size: usize) !Dsu {
        const parent = try gpa.alloc(usize, size);
        const rank = try gpa.alloc(usize, size);
        for (0..size) |i| {
            parent[i] = i;
            rank[i] = 0;
        }
        return Dsu{ .parent = parent, .rank = rank };
    }

    pub fn deinit(self: *Dsu, gpa: std.mem.Allocator) void {
        gpa.free(self.parent);
        gpa.free(self.rank);
    }

    pub fn find(self: Dsu, i: usize) usize {
        var root = i;
        while (root != self.parent[root]) {
            root = self.parent[root];
        }
        var curr = i;
        while (curr != root) {
            const next_node = self.parent[curr];
            self.parent[curr] = root;
            curr = next_node;
        }
        return root;
    }

    pub fn unite(self: Dsu, i: usize, j: usize) bool {
        const root_i = self.find(i);
        const root_j = self.find(j);
        if (root_i == root_j) return false;

        if (self.rank[root_i] < self.rank[root_j]) {
            self.parent[root_i] = root_j;
        } else if (self.rank[root_i] > self.rank[root_j]) {
            self.parent[root_j] = root_i;
        } else {
            self.parent[root_j] = root_i;
            self.rank[root_i] += 1;
        }
        return true;
    }
};

/// Edge definition for Randomized Kruskal's Algorithm
const Edge = struct {
    r1: usize,
    c1: usize,
    dir: Direction,
};

/// Maze Generator algorithms
pub const MazeGenerator = struct {
    /// Generates a perfect maze using Randomized Kruskal's Algorithm
    pub fn generateKruskal(maze: *GridMaze, seed: u64, gpa: std.mem.Allocator) !void {
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();

        var edges: std.ArrayList(Edge) = .empty;
        defer edges.deinit(gpa);

        for (0..maze.height) |r| {
            for (0..maze.width) |c| {
                if (r + 1 < maze.height) {
                    try edges.append(gpa, Edge{ .r1 = r, .c1 = c, .dir = .south });
                }
                if (c + 1 < maze.width) {
                    try edges.append(gpa, Edge{ .r1 = r, .c1 = c, .dir = .east });
                }
            }
        }

        // Shuffle edges
        var i: usize = edges.items.len;
        while (i > 1) : (i -= 1) {
            const j = rand.uintLessThan(usize, i);
            const tmp = edges.items[i - 1];
            edges.items[i - 1] = edges.items[j];
            edges.items[j] = tmp;
        }

        var dsu = try Dsu.init(gpa, maze.width * maze.height);
        defer dsu.deinit(gpa);

        for (edges.items) |edge| {
            const idx1 = maze.index(edge.r1, edge.c1);
            const r2 = @as(usize, @intCast(@as(i32, @intCast(edge.r1)) + edge.dir.dRow()));
            const c2 = @as(usize, @intCast(@as(i32, @intCast(edge.c1)) + edge.dir.dCol()));
            const idx2 = maze.index(r2, c2);

            if (dsu.unite(idx1, idx2)) {
                maze.connect(edge.r1, edge.c1, edge.dir);
            }
        }
    }
};

/// Maze Solver implementations (BFS and A*)
pub const MazeSolver = struct {
    pub const Point = struct {
        r: usize,
        c: usize,
    };

    /// Breadth-First Search: Returns shortest path from start to goal
    pub fn solveBfs(maze: GridMaze, start: Point, goal: Point, gpa: std.mem.Allocator) !?[]Point {
        const total = maze.width * maze.height;
        const visited = try gpa.alloc(bool, total);
        defer gpa.free(visited);
        @memset(visited, false);

        const parent = try gpa.alloc(usize, total);
        defer gpa.free(parent);

        var queue: std.ArrayList(Point) = .empty;
        defer queue.deinit(gpa);

        const start_idx = maze.index(start.r, start.c);
        const goal_idx = maze.index(goal.r, goal.c);

        visited[start_idx] = true;
        parent[start_idx] = start_idx;
        try queue.append(gpa, start);

        var head: usize = 0;
        var found = false;

        while (head < queue.items.len) {
            const curr = queue.items[head];
            head += 1;

            if (curr.r == goal.r and curr.c == goal.c) {
                found = true;
                break;
            }

            const dirs = [_]Direction{ .north, .east, .south, .west };
            for (dirs) |dir| {
                if (maze.isConnected(curr.r, curr.c, dir)) {
                    const nr = @as(usize, @intCast(@as(i32, @intCast(curr.r)) + dir.dRow()));
                    const nc = @as(usize, @intCast(@as(i32, @intCast(curr.c)) + dir.dCol()));
                    const nidx = maze.index(nr, nc);

                    if (!visited[nidx]) {
                        visited[nidx] = true;
                        parent[nidx] = maze.index(curr.r, curr.c);
                        try queue.append(gpa, Point{ .r = nr, .c = nc });
                    }
                }
            }
        }

        if (!found) return null;

        var path: std.ArrayList(Point) = .empty;
        errdefer path.deinit(gpa);

        var curr_idx = goal_idx;
        while (true) {
            const r = curr_idx / maze.width;
            const c = curr_idx % maze.width;
            try path.append(gpa, Point{ .r = r, .c = c });
            if (curr_idx == start_idx) break;
            curr_idx = parent[curr_idx];
        }

        // Reverse path
        var l: usize = 0;
        var r: usize = path.items.len - 1;
        while (l < r) {
            const tmp = path.items[l];
            path.items[l] = path.items[r];
            path.items[r] = tmp;
            l += 1;
            r -= 1;
        }

        return try path.toOwnedSlice(gpa);
    }

    /// Manhattan Distance Heuristic for A*
    fn manhattan(a: Point, b: Point) usize {
        const dr = if (a.r > b.r) a.r - b.r else b.r - a.r;
        const dc = if (a.c > b.c) a.c - b.c else b.c - a.c;
        return dr + dc;
    }

    /// A* Search Algorithm
    pub fn solveAStar(maze: GridMaze, start: Point, goal: Point, gpa: std.mem.Allocator) !?[]Point {
        const total = maze.width * maze.height;
        const g_score = try gpa.alloc(usize, total);
        defer gpa.free(g_score);
        @memset(g_score, std.math.maxInt(usize));

        const parent = try gpa.alloc(usize, total);
        defer gpa.free(parent);

        const Node = struct {
            p: Point,
            f: usize,
        };

        var open_set: std.ArrayList(Node) = .empty;
        defer open_set.deinit(gpa);

        const start_idx = maze.index(start.r, start.c);
        g_score[start_idx] = 0;
        parent[start_idx] = start_idx;
        try open_set.append(gpa, .{ .p = start, .f = manhattan(start, goal) });

        var found = false;

        while (open_set.items.len > 0) {
            // Find node with lowest f score
            var min_idx: usize = 0;
            for (1..open_set.items.len) |i| {
                if (open_set.items[i].f < open_set.items[min_idx].f) {
                    min_idx = i;
                }
            }

            const curr = open_set.items[min_idx].p;
            _ = open_set.swapRemove(min_idx);

            if (curr.r == goal.r and curr.c == goal.c) {
                found = true;
                break;
            }

            const curr_idx = maze.index(curr.r, curr.c);

            const dirs = [_]Direction{ .north, .east, .south, .west };
            for (dirs) |dir| {
                if (maze.isConnected(curr.r, curr.c, dir)) {
                    const nr = @as(usize, @intCast(@as(i32, @intCast(curr.r)) + dir.dRow()));
                    const nc = @as(usize, @intCast(@as(i32, @intCast(curr.c)) + dir.dCol()));
                    const nidx = maze.index(nr, nc);

                    const tentative_g = g_score[curr_idx] + 1;
                    if (tentative_g < g_score[nidx]) {
                        parent[nidx] = curr_idx;
                        g_score[nidx] = tentative_g;
                        const f = tentative_g + manhattan(Point{ .r = nr, .c = nc }, goal);

                        var in_open = false;
                        for (open_set.items) |node| {
                            if (node.p.r == nr and node.p.c == nc) {
                                in_open = true;
                                break;
                            }
                        }
                        if (!in_open) {
                            try open_set.append(gpa, .{ .p = Point{ .r = nr, .c = nc }, .f = f });
                        }
                    }
                }
            }
        }

        if (!found) return null;

        var path: std.ArrayList(Point) = .empty;
        errdefer path.deinit(gpa);

        var curr_idx = maze.index(goal.r, goal.c);
        while (true) {
            const r = curr_idx / maze.width;
            const c = curr_idx % maze.width;
            try path.append(gpa, Point{ .r = r, .c = c });
            if (curr_idx == start_idx) break;
            curr_idx = parent[curr_idx];
        }

        var l: usize = 0;
        var r: usize = path.items.len - 1;
        while (l < r) {
            const tmp = path.items[l];
            path.items[l] = path.items[r];
            path.items[r] = tmp;
            l += 1;
            r -= 1;
        }

        return try path.toOwnedSlice(gpa);
    }
};

// ==========================================
// TESTS
// ==========================================

test "Direction opposites and movements" {
    const north = Direction.north;
    try std.testing.expectEqual(Direction.south, north.opposite());
    try std.testing.expectEqual(Direction.north, Direction.south.opposite());
    try std.testing.expectEqual(Direction.west, Direction.east.opposite());
    try std.testing.expectEqual(Direction.east, Direction.west.opposite());

    try std.testing.expectEqual(@as(i32, -1), north.dRow());
    try std.testing.expectEqual(@as(i32, 0), north.dCol());
    try std.testing.expectEqual(@as(i32, 1), Direction.east.dCol());
}

test "GridMaze initialization and connectivity" {
    const gpa = std.testing.allocator;
    var maze = try GridMaze.init(gpa, 5, 5);
    defer maze.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 5), maze.width);
    try std.testing.expectEqual(@as(usize, 5), maze.height);
    try std.testing.expect(!maze.isConnected(0, 0, .east));

    maze.connect(0, 0, .east);
    try std.testing.expect(maze.isConnected(0, 0, .east));
    try std.testing.expect(maze.isConnected(0, 1, .west));
    try std.testing.expect(!maze.isConnected(0, 0, .south));
}

test "DSU union and find mechanics" {
    const gpa = std.testing.allocator;
    var dsu = try Dsu.init(gpa, 10);
    defer dsu.deinit(gpa);

    for (0..10) |i| {
        try std.testing.expectEqual(i, dsu.find(i));
    }

    try std.testing.expect(dsu.unite(0, 1));
    try std.testing.expectEqual(dsu.find(0), dsu.find(1));
    try std.testing.expect(!dsu.unite(0, 1));

    try std.testing.expect(dsu.unite(2, 3));
    try std.testing.expect(dsu.unite(1, 2));
    try std.testing.expectEqual(dsu.find(0), dsu.find(3));
}

test "Maze Generation via Kruskal" {
    const gpa = std.testing.allocator;
    var maze = try GridMaze.init(gpa, 6, 6);
    defer maze.deinit(gpa);

    try MazeGenerator.generateKruskal(&maze, 42, gpa);

    // Verify all cells are reachable (Spanning Tree property -> size - 1 edges connected)
    var open_edges: usize = 0;
    for (0..maze.height) |r| {
        for (0..maze.width) |c| {
            if (maze.isConnected(r, c, .east)) open_edges += 1;
            if (maze.isConnected(r, c, .south)) open_edges += 1;
        }
    }
    const expected_edges = maze.width * maze.height - 1;
    try std.testing.expectEqual(expected_edges, open_edges);
}

test "BFS Maze Solver" {
    const gpa = std.testing.allocator;
    var maze = try GridMaze.init(gpa, 4, 4);
    defer maze.deinit(gpa);

    try MazeGenerator.generateKruskal(&maze, 12345, gpa);

    const start = MazeSolver.Point{ .r = 0, .c = 0 };
    const goal = MazeSolver.Point{ .r = 3, .c = 3 };
    const path = (try MazeSolver.solveBfs(maze, start, goal, gpa)).?;
    defer gpa.free(path);

    try std.testing.expect(path.len > 0);
    try std.testing.expectEqual(start.r, path[0].r);
    try std.testing.expectEqual(start.c, path[0].c);
    try std.testing.expectEqual(goal.r, path[path.len - 1].r);
    try std.testing.expectEqual(goal.c, path[path.len - 1].c);
}

test "A* Maze Solver equivalency with BFS" {
    const gpa = std.testing.allocator;
    var maze = try GridMaze.init(gpa, 8, 8);
    defer maze.deinit(gpa);

    try MazeGenerator.generateKruskal(&maze, 999, gpa);

    const start = MazeSolver.Point{ .r = 0, .c = 0 };
    const goal = MazeSolver.Point{ .r = 7, .c = 7 };

    const bfs_path = (try MazeSolver.solveBfs(maze, start, goal, gpa)).?;
    defer gpa.free(bfs_path);

    const astar_path = (try MazeSolver.solveAStar(maze, start, goal, gpa)).?;
    defer gpa.free(astar_path);

    try std.testing.expectEqual(bfs_path.len, astar_path.len);
    for (bfs_path, 0..) |pt, i| {
        try std.testing.expectEqual(pt.r, astar_path[i].r);
        try std.testing.expectEqual(pt.c, astar_path[i].c);
    }
}

test "Unreachable path detection" {
    const gpa = std.testing.allocator;
    var maze = try GridMaze.init(gpa, 3, 3);
    defer maze.deinit(gpa);

    // Completely disconnected grid (walls remain intact)
    const start = MazeSolver.Point{ .r = 0, .c = 0 };
    const goal = MazeSolver.Point{ .r = 2, .c = 2 };

    const bfs_result = try MazeSolver.solveBfs(maze, start, goal, gpa);
    try std.testing.expect(bfs_result == null);

    const astar_result = try MazeSolver.solveAStar(maze, start, goal, gpa);
    try std.testing.expect(astar_result == null);

    try std.testing.expect(!maze.isValid(-1, 0));
}

test "GridMaze boundary validation and indexing" {
    const gpa = std.testing.allocator;
    var maze = try GridMaze.init(gpa, 4, 3);
    defer maze.deinit(gpa);

    try std.testing.expect(maze.isValid(0, 0));
    try std.testing.expect(maze.isValid(2, 3));
    try std.testing.expect(!maze.isValid(3, 3));
    try std.testing.expect(!maze.isValid(0, -1));
    try std.testing.expectEqual(@as(usize, 7), maze.index(1, 3));
}

test "Single cell maze traversal" {
    const gpa = std.testing.allocator;
    var maze = try GridMaze.init(gpa, 1, 1);
    defer maze.deinit(gpa);

    const start = MazeSolver.Point{ .r = 0, .c = 0 };
    const goal = MazeSolver.Point{ .r = 0, .c = 0 };

    const bfs_path = (try MazeSolver.solveBfs(maze, start, goal, gpa)).?;
    defer gpa.free(bfs_path);
    try std.testing.expectEqual(@as(usize, 1), bfs_path.len);

    const astar_path = (try MazeSolver.solveAStar(maze, start, goal, gpa)).?;
    defer gpa.free(astar_path);
    try std.testing.expectEqual(@as(usize, 1), astar_path.len);
    try std.testing.expectEqual(start.r, astar_path[0].r);
}

test "DSU multiple set merges and compression" {
    const gpa = std.testing.allocator;
    var dsu = try Dsu.init(gpa, 5);
    defer dsu.deinit(gpa);

    try std.testing.expect(dsu.unite(0, 1));
    try std.testing.expect(dsu.unite(2, 3));
    try std.testing.expect(dsu.unite(3, 4));

    try std.testing.expectEqual(dsu.find(2), dsu.find(4));
    try std.testing.expect(dsu.find(0) != dsu.find(4));
    try std.testing.expect(dsu.unite(1, 4));
    try std.testing.expectEqual(dsu.find(0), dsu.find(2));
}
