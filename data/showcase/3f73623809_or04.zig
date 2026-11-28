//! TOPIC: [algorithms] CYK chart parser for CNF context-free grammars

const std = @import("std");

/// A binary production A -> B C (all symbols are nonterminal ids).
pub const BinaryRule = struct { lhs: u16, left: u16, right: u16 };
/// A terminal production A -> c.
pub const TerminalRule = struct { lhs: u16, term: u8 };

pub const Grammar = struct {
    n_nt: u16,
    start: u16,
    binary: []const BinaryRule,
    terminal: []const TerminalRule,
};

/// Precomputed lookup tables.  `pair[b * n_nt + c]` is a bitmask of all A with
/// A -> B C, and `term[ch]` is a bitmask of all A with A -> ch.  Nonterminals
/// are limited to 64 so that a whole chart cell fits in one u64.
pub const Tables = struct {
    n_nt: u16,
    start: u16,
    pair: []u64,
    term: [256]u64,

    pub fn init(gpa: std.mem.Allocator, g: Grammar) !Tables {
        const n: usize = g.n_nt;
        const pair = try gpa.alloc(u64, n * n);
        @memset(pair, 0);
        var t: Tables = .{
            .n_nt = g.n_nt,
            .start = g.start,
            .pair = pair,
            .term = std.mem.zeroes([256]u64),
        };
        for (g.binary) |r| {
            pair[@as(usize, r.left) * n + @as(usize, r.right)] |= @as(u64, 1) << @intCast(r.lhs);
        }
        for (g.terminal) |r| {
            t.term[r.term] |= @as(u64, 1) << @intCast(r.lhs);
        }
        return t;
    }

    pub fn deinit(self: *Tables, gpa: std.mem.Allocator) void {
        gpa.free(self.pair);
        self.* = undefined;
    }
};

/// Upper-triangular CYK chart: `cells[i * n + j]` holds the bitmask of
/// nonterminals deriving `input[i..j+1]`.
pub const Chart = struct {
    n: usize,
    cells: []u64,

    pub fn init(gpa: std.mem.Allocator, n: usize) !Chart {
        const cells = try gpa.alloc(u64, n * n);
        @memset(cells, 0);
        return .{ .n = n, .cells = cells };
    }

    pub fn deinit(self: *Chart, gpa: std.mem.Allocator) void {
        gpa.free(self.cells);
        self.* = undefined;
    }

    pub fn get(self: *const Chart, i: usize, j: usize) u64 {
        return self.cells[i * self.n + j];
    }
};

/// All A such that A -> B C for some B in `left` and C in `right`.
fn combine(t: *const Tables, left: u64, right: u64) u64 {
    const nt: usize = t.n_nt;
    var acc: u64 = 0;
    var lb = left;
    while (lb != 0) {
        const b: usize = @intCast(@ctz(lb));
        lb &= lb - 1;
        var rb = right;
        while (rb != 0) {
            const c: usize = @intCast(@ctz(rb));
            rb &= rb - 1;
            acc |= t.pair[b * nt + c];
        }
    }
    return acc;
}

/// Bottom-up CYK: fill the diagonal from terminal rules, then every longer
/// span by joining all splits.  O(n^3 * |G|) worst case.
pub fn fill(t: *const Tables, chart: *Chart, input: []const u8) void {
    const n = input.len;
    for (input, 0..) |c, i| chart.cells[i * n + i] = t.term[c];
    var len: usize = 2;
    while (len <= n) : (len += 1) {
        var i: usize = 0;
        while (i + len <= n) : (i += 1) {
            const j = i + len - 1;
            var acc: u64 = 0;
            var k: usize = i;
            while (k < j) : (k += 1) {
                acc |= combine(t, chart.cells[i * n + k], chart.cells[(k + 1) * n + j]);
            }
            chart.cells[i * n + j] = acc;
        }
    }
}

/// Membership test: does the start symbol derive the whole input?
pub fn recognizes(t: *const Tables, gpa: std.mem.Allocator, input: []const u8) !bool {
    if (input.len == 0) return false;
    var chart = try Chart.init(gpa, input.len);
    defer chart.deinit(gpa);
    fill(t, &chart, input);
    const mask = chart.cells[input.len - 1];
    return ((mask >> @intCast(t.start)) & 1) == 1;
}

/// Number of distinct parse trees for the whole input under the start symbol.
/// Uses saturating arithmetic so huge ambiguity never traps.
pub fn countParses(t: *const Tables, gpa: std.mem.Allocator, input: []const u8) !u64 {
    const n = input.len;
    if (n == 0) return 0;
    const nt: usize = t.n_nt;
    var chart = try Chart.init(gpa, n);
    defer chart.deinit(gpa);
    fill(t, &chart, input);
    const counts = try gpa.alloc(u64, n * n * nt);
    defer gpa.free(counts);
    @memset(counts, 0);
    for (input, 0..) |c, i| {
        var m = t.term[c];
        while (m != 0) {
            const a: usize = @intCast(@ctz(m));
            m &= m - 1;
            counts[(i * n + i) * nt + a] = 1;
        }
    }
    var len: usize = 2;
    while (len <= n) : (len += 1) {
        var i: usize = 0;
        while (i + len <= n) : (i += 1) {
            const j = i + len - 1;
            var k: usize = i;
            while (k < j) : (k += 1) {
                const lm = chart.cells[i * n + k];
                const rm = chart.cells[(k + 1) * n + j];
                if (lm == 0 or rm == 0) continue;
                var lb = lm;
                while (lb != 0) {
                    const b: usize = @intCast(@ctz(lb));
                    lb &= lb - 1;
                    const lc = counts[(i * n + k) * nt + b];
                    if (lc == 0) continue;
                    var rb = rm;
                    while (rb != 0) {
                        const c: usize = @intCast(@ctz(rb));
                        rb &= rb - 1;
                        const rc = counts[((k + 1) * n + j) * nt + c];
                        if (rc == 0) continue;
                        const prod = lc *| rc;
                        var am = t.pair[b * nt + c];
                        while (am != 0) {
                            const a: usize = @intCast(@ctz(am));
                            am &= am - 1;
                            counts[(i * n + j) * nt + a] +|= prod;
                        }
                    }
                }
            }
        }
    }
    return counts[(n - 1) * nt + t.start];
}

/// Least fixed point of "derives some terminal string".  Nonterminals outside
/// the returned bitmask can never appear in any successful parse.
pub fn productive(t: *const Tables) u64 {
    const nt: usize = t.n_nt;
    var mask: u64 = 0;
    for (t.term) |m| mask |= m;
    var changed = true;
    while (changed) {
        changed = false;
        var b: usize = 0;
        while (b < nt) : (b += 1) {
            if (((mask >> @intCast(b)) & 1) == 0) continue;
            var c: usize = 0;
            while (c < nt) : (c += 1) {
                if (((mask >> @intCast(c)) & 1) == 0) continue;
                const add = t.pair[b * nt + c] & ~mask;
                if (add != 0) {
                    mask |= add;
                    changed = true;
                }
            }
        }
    }
    return mask;
}

/// Canonical CNF grammar for { a^n b^n : n >= 1 } with S=0, C=1, A=2, B=3.
fn anbnTables(gpa: std.mem.Allocator) !Tables {
    const bin = [_]BinaryRule{
        .{ .lhs = 0, .left = 2, .right = 1 }, // S -> A C
        .{ .lhs = 1, .left = 0, .right = 3 }, // C -> S B
        .{ .lhs = 0, .left = 2, .right = 3 }, // S -> A B
    };
    const term = [_]TerminalRule{
        .{ .lhs = 2, .term = 'a' },
        .{ .lhs = 3, .term = 'b' },
    };
    return Tables.init(gpa, .{ .n_nt = 4, .start = 0, .binary = &bin, .terminal = &term });
}

test "CYK recognizes a^n b^n" {
    const gpa = std.testing.allocator;
    var t = try anbnTables(gpa);
    defer t.deinit(gpa);
    try std.testing.expect(try recognizes(&t, gpa, "ab"));
    try std.testing.expect(try recognizes(&t, gpa, "aabb"));
    try std.testing.expect(try recognizes(&t, gpa, "aaabbb"));
    try std.testing.expect(try recognizes(&t, gpa, "aaaaabbbbb"));
    try std.testing.expect(!(try recognizes(&t, gpa, "aab")));
    try std.testing.expect(!(try recognizes(&t, gpa, "ba")));
    try std.testing.expect(!(try recognizes(&t, gpa, "a")));
    try std.testing.expect(!(try recognizes(&t, gpa, "aaabbbb")));
}

test "chart cells expose intermediate nonterminals" {
    const gpa = std.testing.allocator;
    var t = try anbnTables(gpa);
    defer t.deinit(gpa);
    var chart = try Chart.init(gpa, 2);
    defer chart.deinit(gpa);
    fill(&t, &chart, "ab");
    try std.testing.expectEqual(@as(u64, 1) << 2, chart.get(0, 0)); // A
    try std.testing.expectEqual(@as(u64, 1) << 3, chart.get(1, 1)); // B
    try std.testing.expectEqual(@as(u64, 1) << 0, chart.get(0, 1)); // S
    var big = try Chart.init(gpa, 4);
    defer big.deinit(gpa);
    fill(&t, &big, "aabb");
    try std.testing.expectEqual(@as(u64, 1) << 1, big.get(1, 3)); // C
    try std.testing.expectEqual(@as(u64, 1) << 0, big.get(0, 3)); // S
}

test "unambiguous grammar has exactly one parse" {
    const gpa = std.testing.allocator;
    var t = try anbnTables(gpa);
    defer t.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 1), try countParses(&t, gpa, "ab"));
    try std.testing.expectEqual(@as(u64, 1), try countParses(&t, gpa, "aabb"));
    try std.testing.expectEqual(@as(u64, 1), try countParses(&t, gpa, "aaabbb"));
    try std.testing.expectEqual(@as(u64, 0), try countParses(&t, gpa, "aab"));
    try std.testing.expectEqual(@as(u64, 0), try countParses(&t, gpa, ""));
}

test "ambiguous E -> E E | a yields Catalan numbers" {
    const gpa = std.testing.allocator;
    const bin = [_]BinaryRule{.{ .lhs = 0, .left = 0, .right = 0 }};
    const term = [_]TerminalRule{.{ .lhs = 0, .term = 'a' }};
    var t = try Tables.init(gpa, .{ .n_nt = 1, .start = 0, .binary = &bin, .terminal = &term });
    defer t.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 1), try countParses(&t, gpa, "a"));
    try std.testing.expectEqual(@as(u64, 1), try countParses(&t, gpa, "aa"));
    try std.testing.expectEqual(@as(u64, 2), try countParses(&t, gpa, "aaa"));
    try std.testing.expectEqual(@as(u64, 5), try countParses(&t, gpa, "aaaa"));
    try std.testing.expectEqual(@as(u64, 14), try countParses(&t, gpa, "aaaaa"));
    try std.testing.expectEqual(@as(u64, 42), try countParses(&t, gpa, "aaaaaa"));
}

test "productive set excludes dead nonterminals" {
    const gpa = std.testing.allocator;
    const bin = [_]BinaryRule{
        .{ .lhs = 0, .left = 2, .right = 1 },
        .{ .lhs = 1, .left = 0, .right = 3 },
        .{ .lhs = 0, .left = 2, .right = 3 },
        .{ .lhs = 4, .left = 4, .right = 4 }, // X -> X X, no base case
    };
    const term = [_]TerminalRule{
        .{ .lhs = 2, .term = 'a' },
        .{ .lhs = 3, .term = 'b' },
    };
    var t = try Tables.init(gpa, .{ .n_nt = 5, .start = 0, .binary = &bin, .terminal = &term });
    defer t.deinit(gpa);
    const p = productive(&t);
    try std.testing.expectEqual(@as(u64, 0b1111), p);
    try std.testing.expectEqual(@as(u64, 0), (p >> 4) & 1);
    try std.testing.expect(try recognizes(&t, gpa, "aabb"));
}

test "single terminal language and lexical ambiguity" {
    const gpa = std.testing.allocator;
    const no_bin = [_]BinaryRule{};
    const one = [_]TerminalRule{.{ .lhs = 0, .term = 'a' }};
    var t1 = try Tables.init(gpa, .{ .n_nt = 1, .start = 0, .binary = &no_bin, .terminal = &one });
    defer t1.deinit(gpa);
    try std.testing.expect(try recognizes(&t1, gpa, "a"));
    try std.testing.expect(!(try recognizes(&t1, gpa, "aa")));
    try std.testing.expectEqual(@as(u64, 1), try countParses(&t1, gpa, "a"));
    try std.testing.expectEqual(@as(u64, 0), try countParses(&t1, gpa, "aa"));

    // Two nonterminals share the terminal 'a'; S -> A B still has one parse.
    const bin2 = [_]BinaryRule{.{ .lhs = 0, .left = 1, .right = 2 }};
    const term2 = [_]TerminalRule{
        .{ .lhs = 1, .term = 'a' },
        .{ .lhs = 2, .term = 'a' },
    };
    var t2 = try Tables.init(gpa, .{ .n_nt = 3, .start = 0, .binary = &bin2, .terminal = &term2 });
    defer t2.deinit(gpa);
    try std.testing.expect(try recognizes(&t2, gpa, "aa"));
    try std.testing.expectEqual(@as(u64, 1), try countParses(&t2, gpa, "aa"));
    try std.testing.expect(!(try recognizes(&t2, gpa, "a")));
    try std.testing.expectEqual(@as(u64, 0), try countParses(&t2, gpa, "aaa"));
}

test "multiple productions for the same pair accumulate" {
    const gpa = std.testing.allocator;
    const bin = [_]BinaryRule{
        .{ .lhs = 0, .left = 1, .right = 1 }, // S -> A A
        .{ .lhs = 2, .left = 1, .right = 1 }, // T -> A A
    };
    const term = [_]TerminalRule{.{ .lhs = 1, .term = 'a' }};
    var t = try Tables.init(gpa, .{ .n_nt = 3, .start = 0, .binary = &bin, .terminal = &term });
    defer t.deinit(gpa);
    try std.testing.expect(try recognizes(&t, gpa, "aa"));
    try std.testing.expectEqual(@as(u64, 1), try countParses(&t, gpa, "aa"));
    const p = productive(&t);
    try std.testing.expectEqual(@as(u64, 0b111), p);
    try std.testing.expect(!(try recognizes(&t, gpa, "aaa")));
}
