//! TOPIC: [symbolic and abstract math] Hopcroft-Karp maximum bipartite matching and König minimum vertex cover
//!
//! This module implements two classical results for a bipartite graph
//! G = (L ∪ R, E):
//!
//! * Hopcroft-Karp computes a maximum cardinality matching in O(E·√V) time by
//!   repeatedly finding a maximal set of shortest vertex-disjoint augmenting
//!   paths (BFS layering followed by a blocking-flow DFS).
//! * König's theorem states that in a bipartite graph the size of a maximum
//!   matching equals the size of a minimum vertex cover. The cover is read off
//!   the alternating reachability forest grown from the unmatched left
//!   vertices: cover = (L \ Z) ∪ (R ∩ Z).
//!
//! All indices are zero based. Left vertices are `0..n_left`, right vertices are
//! `0..n_right`, and `adj[u]` lists the right neighbours of left vertex `u`.

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Sentinel distance meaning "not reached in the current BFS layer graph".
pub const unreached = std.math.maxInt(usize);

/// A maximum cardinality matching of a bipartite graph.
///
/// `left_match[u]` is the right vertex matched to left vertex `u` (or null),
/// `right_match[v]` is the left vertex matched to right vertex `v`, and `size`
/// is the number of matched pairs.
pub const Matching = struct {
    left_match: []?usize,
    right_match: []?usize,
    size: usize,
    allocator: Allocator,

    /// Releases the two match arrays. The value is not usable afterwards.
    pub fn deinit(self: *Matching) void {
        self.allocator.free(self.left_match);
        self.allocator.free(self.right_match);
        self.* = undefined;
    }

    /// Checks that the matching is well formed with respect to `adj`:
    /// every stored pair is mutual and every stored edge actually exists.
    pub fn isValid(self: Matching, adj: []const []const usize) bool {
        var counted: usize = 0;
        for (self.left_match, 0..) |maybe_v, u| {
            const v = maybe_v orelse continue;
            if (v >= self.right_match.len) return false;
            const back = self.right_match[v] orelse return false;
            if (back != u) return false;
            var edge_exists = false;
            for (adj[u]) |w| {
                if (w == v) {
                    edge_exists = true;
                    break;
                }
            }
            if (!edge_exists) return false;
            counted += 1;
        }
        for (self.right_match) |maybe_u| {
            const u = maybe_u orelse continue;
            if (u >= self.left_match.len) return false;
            const forward = self.left_match[u] orelse return false;
            if (forward >= self.right_match.len) return false;
        }
        return counted == self.size;
    }
};

/// A vertex cover: `left[u]` / `right[v]` are true when the vertex is chosen.
pub const VertexCover = struct {
    left: []bool,
    right: []bool,
    size: usize,
    allocator: Allocator,

    /// Releases the two membership arrays.
    pub fn deinit(self: *VertexCover) void {
        self.allocator.free(self.left);
        self.allocator.free(self.right);
        self.* = undefined;
    }

    /// Returns true when every edge of `adj` has at least one endpoint chosen.
    pub fn covers(self: VertexCover, adj: []const []const usize) bool {
        for (adj, 0..) |neighbours, u| {
            for (neighbours) |v| {
                if (!self.left[u] and !self.right[v]) return false;
            }
        }
        return true;
    }
};

/// Error set for malformed graph input.
pub const GraphError = error{InvalidEdge};

fn validate(n_right: usize, adj: []const []const usize) GraphError!void {
    for (adj) |neighbours| {
        for (neighbours) |v| {
            if (v >= n_right) return error.InvalidEdge;
        }
    }
}

const HopcroftKarp = struct {
    adj: []const []const usize,
    left_match: []?usize,
    right_match: []?usize,
    dist: []usize,
    queue: []usize,

    /// Builds the layer graph of shortest augmenting paths and reports whether
    /// any augmenting path is reachable.
    fn bfs(self: *HopcroftKarp, n_left: usize) bool {
        var head: usize = 0;
        var tail: usize = 0;
        for (0..n_left) |u| {
            if (self.left_match[u] == null) {
                self.dist[u] = 0;
                self.queue[tail] = u;
                tail += 1;
            } else {
                self.dist[u] = unreached;
            }
        }
        var found = false;
        while (head < tail) {
            const u = self.queue[head];
            head += 1;
            for (self.adj[u]) |v| {
                if (self.right_match[v]) |m| {
                    if (self.dist[m] == unreached) {
                        self.dist[m] = self.dist[u] + 1;
                        self.queue[tail] = m;
                        tail += 1;
                    }
                } else {
                    found = true;
                }
            }
        }
        return found;
    }

    /// Finds one augmenting path from `u` inside the current layer graph and
    /// flips it. Marks `u` dead when no path is found so it is not retried.
    fn dfs(self: *HopcroftKarp, u: usize) bool {
        for (self.adj[u]) |v| {
            if (self.right_match[v]) |m| {
                if (self.dist[m] != self.dist[u] + 1) continue;
                if (!self.dfs(m)) continue;
            }
            self.left_match[u] = v;
            self.right_match[v] = u;
            return true;
        }
        self.dist[u] = unreached;
        return false;
    }
};

/// Computes a maximum cardinality matching with the Hopcroft-Karp algorithm.
///
/// Returns `error.InvalidEdge` when some adjacency entry is not a valid right
/// vertex. The returned value owns two allocations and must be `deinit`ed.
pub fn maximumMatching(
    allocator: Allocator,
    n_left: usize,
    n_right: usize,
    adj: []const []const usize,
) (Allocator.Error || GraphError)!Matching {
    std.debug.assert(adj.len == n_left);
    try validate(n_right, adj);

    const left_match = try allocator.alloc(?usize, n_left);
    errdefer allocator.free(left_match);
    const right_match = try allocator.alloc(?usize, n_right);
    errdefer allocator.free(right_match);
    for (left_match) |*slot| slot.* = null;
    for (right_match) |*slot| slot.* = null;

    const dist = try allocator.alloc(usize, n_left);
    defer allocator.free(dist);
    const queue = try allocator.alloc(usize, n_left);
    defer allocator.free(queue);

    var hk = HopcroftKarp{
        .adj = adj,
        .left_match = left_match,
        .right_match = right_match,
        .dist = dist,
        .queue = queue,
    };

    var size: usize = 0;
    while (hk.bfs(n_left)) {
        for (0..n_left) |u| {
            if (left_match[u] == null and hk.dfs(u)) size += 1;
        }
    }

    return Matching{
        .left_match = left_match,
        .right_match = right_match,
        .size = size,
        .allocator = allocator,
    };
}

/// Computes a minimum vertex cover from a maximum matching (König's theorem).
///
/// Grows the alternating forest Z from unmatched left vertices: unmatched edges
/// go left to right, matched edges go right to left. The minimum cover is then
/// `(L \ Z) ∪ (R ∩ Z)` and its cardinality equals `matching.size`.
pub fn minimumVertexCover(
    allocator: Allocator,
    n_left: usize,
    n_right: usize,
    adj: []const []const usize,
    matching: Matching,
) Allocator.Error!VertexCover {
    std.debug.assert(adj.len == n_left);
    std.debug.assert(matching.left_match.len == n_left);
    std.debug.assert(matching.right_match.len == n_right);

    const left = try allocator.alloc(bool, n_left);
    errdefer allocator.free(left);
    const right = try allocator.alloc(bool, n_right);
    errdefer allocator.free(right);
    for (left) |*slot| slot.* = false;
    for (right) |*slot| slot.* = false;

    const queue = try allocator.alloc(usize, n_left);
    defer allocator.free(queue);

    var head: usize = 0;
    var tail: usize = 0;
    for (0..n_left) |u| {
        if (matching.left_match[u] == null) {
            left[u] = true;
            queue[tail] = u;
            tail += 1;
        }
    }
    while (head < tail) {
        const u = queue[head];
        head += 1;
        for (adj[u]) |v| {
            if (matching.left_match[u]) |m| {
                if (m == v) continue;
            }
            if (right[v]) continue;
            right[v] = true;
            if (matching.right_match[v]) |m| {
                if (!left[m]) {
                    left[m] = true;
                    queue[tail] = m;
                    tail += 1;
                }
            }
        }
    }

    var size: usize = 0;
    for (left) |*slot| {
        slot.* = !slot.*;
        if (slot.*) size += 1;
    }
    for (right) |slot| {
        if (slot) size += 1;
    }
    return VertexCover{
        .left = left,
        .right = right,
        .size = size,
        .allocator = allocator,
    };
}

/// Exhaustive maximum matching for tiny graphs, used only by the tests as an
/// independent oracle. Right vertices are tracked in a 64-bit mask.
fn bruteForceRec(adj: []const []const usize, u: usize, used: u64) usize {
    if (u == adj.len) return 0;
    var best = bruteForceRec(adj, u + 1, used);
    for (adj[u]) |v| {
        const bit: u64 = @as(u64, 1) << @intCast(v);
        if ((used & bit) == 0) {
            const take = 1 + bruteForceRec(adj, u + 1, used | bit);
            if (take > best) best = take;
        }
    }
    return best;
}

fn bruteForceMaxMatching(adj: []const []const usize) usize {
    return bruteForceRec(adj, 0, 0);
}

test "empty graph has empty matching and cover" {
    const adj = [_][]const usize{};
    var m = try maximumMatching(std.testing.allocator, 0, 0, &adj);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 0), m.size);
    try std.testing.expect(m.isValid(&adj));

    var cover = try minimumVertexCover(std.testing.allocator, 0, 0, &adj, m);
    defer cover.deinit();
    try std.testing.expectEqual(@as(usize, 0), cover.size);
    try std.testing.expect(cover.covers(&adj));
}

test "complete bipartite K3,3 matches perfectly" {
    const adj = [_][]const usize{ &.{ 0, 1, 2 }, &.{ 0, 1, 2 }, &.{ 0, 1, 2 } };
    var m = try maximumMatching(std.testing.allocator, 3, 3, &adj);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 3), m.size);
    try std.testing.expect(m.isValid(&adj));
    try std.testing.expectEqual(@as(usize, 3), bruteForceMaxMatching(&adj));

    var cover = try minimumVertexCover(std.testing.allocator, 3, 3, &adj, m);
    defer cover.deinit();
    try std.testing.expectEqual(@as(usize, 3), cover.size);
    try std.testing.expect(cover.covers(&adj));
    for (cover.left) |chosen| try std.testing.expect(chosen);
    for (cover.right) |chosen| try std.testing.expect(!chosen);
}

test "augmenting path beats greedy choice" {
    // Greedy taking u0 -> 0 leaves u1 unmatched, but the maximum is 2.
    const adj = [_][]const usize{ &.{ 0, 1 }, &.{0} };
    var m = try maximumMatching(std.testing.allocator, 2, 2, &adj);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 2), m.size);
    try std.testing.expectEqual(@as(?usize, 1), m.left_match[0]);
    try std.testing.expectEqual(@as(?usize, 0), m.left_match[1]);
    try std.testing.expect(m.isValid(&adj));

    var cover = try minimumVertexCover(std.testing.allocator, 2, 2, &adj, m);
    defer cover.deinit();
    try std.testing.expectEqual(m.size, cover.size);
    try std.testing.expect(cover.covers(&adj));
}

test "star graph cover lies entirely on the right" {
    const adj = [_][]const usize{ &.{0}, &.{0}, &.{0}, &.{0} };
    var m = try maximumMatching(std.testing.allocator, 4, 1, &adj);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 1), m.size);
    try std.testing.expect(m.isValid(&adj));
    try std.testing.expectEqual(@as(usize, 1), bruteForceMaxMatching(&adj));

    var cover = try minimumVertexCover(std.testing.allocator, 4, 1, &adj, m);
    defer cover.deinit();
    try std.testing.expectEqual(@as(usize, 1), cover.size);
    try std.testing.expect(cover.right[0]);
    for (cover.left) |chosen| try std.testing.expect(!chosen);
}

test "isolated vertices are handled" {
    const adj = [_][]const usize{ &.{2}, &.{} };
    var m = try maximumMatching(std.testing.allocator, 2, 3, &adj);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 1), m.size);
    try std.testing.expect(m.isValid(&adj));

    var cover = try minimumVertexCover(std.testing.allocator, 2, 3, &adj, m);
    defer cover.deinit();
    try std.testing.expectEqual(@as(usize, 1), cover.size);
    try std.testing.expect(cover.left[0]);
    try std.testing.expect(!cover.left[1]);
    for (cover.right) |chosen| try std.testing.expect(!chosen);
    try std.testing.expect(cover.covers(&adj));
}

test "duplicate edges are not double counted" {
    const adj = [_][]const usize{ &.{ 0, 0, 1 }, &.{0} };
    var m = try maximumMatching(std.testing.allocator, 2, 2, &adj);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 2), m.size);
    try std.testing.expect(m.isValid(&adj));
    try std.testing.expectEqual(@as(usize, 2), bruteForceMaxMatching(&adj));
}

test "unbalanced complete graph saturates the smaller side" {
    const rows = [_][]const usize{ &.{ 0, 1, 2 }, &.{ 0, 1, 2 }, &.{ 0, 1, 2 }, &.{ 0, 1, 2 }, &.{ 0, 1, 2 } };
    var m = try maximumMatching(std.testing.allocator, 5, 3, &rows);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 3), m.size);
    try std.testing.expect(m.isValid(&rows));

    var cover = try minimumVertexCover(std.testing.allocator, 5, 3, &rows, m);
    defer cover.deinit();
    try std.testing.expectEqual(@as(usize, 3), cover.size);
    try std.testing.expect(cover.covers(&rows));
    for (cover.right) |chosen| try std.testing.expect(chosen);
    for (cover.left) |chosen| try std.testing.expect(!chosen);
}

test "invalid adjacency entry is rejected" {
    const adj = [_][]const usize{&.{3}};
    try std.testing.expectError(error.InvalidEdge, maximumMatching(std.testing.allocator, 1, 3, &adj));
    const ok = [_][]const usize{&.{2}};
    var m = try maximumMatching(std.testing.allocator, 1, 3, &ok);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 1), m.size);
}

test "isValid detects a tampered matching" {
    const adj = [_][]const usize{ &.{ 0, 1 }, &.{1} };
    var m = try maximumMatching(std.testing.allocator, 2, 2, &adj);
    defer m.deinit();
    try std.testing.expect(m.isValid(&adj));
    m.left_match[0] = 7;
    try std.testing.expect(!m.isValid(&adj));
}

test "random small graphs agree with exhaustive search" {
    var prng = std.Random.DefaultPrng.init(0x5eed_cafe);
    const rand = prng.random();
    var case: usize = 0;
    while (case < 40) : (case += 1) {
        const n_left = rand.intRangeAtMost(usize, 0, 5);
        const n_right = rand.intRangeAtMost(usize, 0, 5);
        var buf: [5][5]usize = undefined;
        var lens: [5]usize = @splat(0);
        for (0..n_left) |u| {
            for (0..n_right) |v| {
                if (rand.boolean()) {
                    buf[u][lens[u]] = v;
                    lens[u] += 1;
                }
            }
        }
        var adj: [5][]const usize = undefined;
        for (0..n_left) |u| adj[u] = buf[u][0..lens[u]];
        const adj_slice = adj[0..n_left];

        var m = try maximumMatching(std.testing.allocator, n_left, n_right, adj_slice);
        defer m.deinit();
        try std.testing.expectEqual(bruteForceMaxMatching(adj_slice), m.size);
        try std.testing.expect(m.isValid(adj_slice));

        var cover = try minimumVertexCover(std.testing.allocator, n_left, n_right, adj_slice, m);
        defer cover.deinit();
        try std.testing.expectEqual(m.size, cover.size);
        try std.testing.expect(cover.covers(adj_slice));
    }
}

test "isValid rejects an inconsistent pair count" {
    const adj = [_][]const usize{ &.{ 0, 1 }, &.{1} };
    var m = try maximumMatching(std.testing.allocator, 2, 2, &adj);
    defer m.deinit();
    try std.testing.expect(m.isValid(&adj));
    // Claiming a larger cardinality than the stored pairs must be rejected.
    m.size += 1;
    try std.testing.expect(!m.isValid(&adj));
    m.size -= 1;
    // Breaking mutuality on the right side must be rejected too.
    m.right_match[1] = 0;
    try std.testing.expect(!m.isValid(&adj));
}

test "long alternating chain needs several augmentation phases" {
    // A path u0 - r0 - u1 - r1 - u2 - r2 forces successive augmentations.
    const adj = [_][]const usize{ &.{0}, &.{ 0, 1 }, &.{ 1, 2 } };
    var m = try maximumMatching(std.testing.allocator, 3, 3, &adj);
    defer m.deinit();
    try std.testing.expectEqual(@as(usize, 3), m.size);
    try std.testing.expect(m.isValid(&adj));
    try std.testing.expectEqual(@as(usize, 3), bruteForceMaxMatching(&adj));

    var cover = try minimumVertexCover(std.testing.allocator, 3, 3, &adj, m);
    defer cover.deinit();
    try std.testing.expectEqual(@as(usize, 3), cover.size);
    try std.testing.expect(cover.covers(&adj));
}

test "covers detects a missing endpoint" {
    const adj = [_][]const usize{&.{ 0, 1 }};
    const left = try std.testing.allocator.alloc(bool, 1);
    defer std.testing.allocator.free(left);
    const right = try std.testing.allocator.alloc(bool, 2);
    defer std.testing.allocator.free(right);
    left[0] = true;
    right[0] = false;
    right[1] = false;
    const cover = VertexCover{ .left = left, .right = right, .size = 1, .allocator = std.testing.allocator };
    try std.testing.expect(cover.covers(&adj));
    left[0] = false;
    try std.testing.expect(!cover.covers(&adj));
    right[1] = true;
    try std.testing.expect(!cover.covers(&adj));
    right[0] = true;
    try std.testing.expect(cover.covers(&adj));
}
