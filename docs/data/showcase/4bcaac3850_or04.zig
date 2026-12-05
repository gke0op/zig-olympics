//! TOPIC: [systems and comptime] Zig Comptime Double-Array Trie Static Keyword Automaton Matcher Builder
const std = @import("std");
pub const DoubleArrayTrie = struct {
    pub const Match = struct { start: usize, id: u32, len: usize };
    pub const Stats = struct { count: usize, max_len: usize, total_bytes: usize, distinct_first_bytes: usize };
    pub const BuildError = error{ EmptyKeyword, DuplicateKeyword, OutOfMemory };
    const Node = struct { children: std.AutoHashMapUnmanaged(u8, u32) = .empty, fail: u32 = 0, out_id: i32 = -1, depth: usize = 0 };
    base: []i32,
    check: []i32,
    output: []i32,
    fail: []i32,
    lengths: []usize,
    count: usize,
    max_len: usize,
    node_count: usize,
    allocator: std.mem.Allocator,
    pub fn deinit(self: *DoubleArrayTrie) void {
        const gpa = self.allocator;
        gpa.free(self.base);
        gpa.free(self.check);
        gpa.free(self.output);
        gpa.free(self.fail);
        gpa.free(self.lengths);
    }
    fn ensureSlot(gpa: std.mem.Allocator, list: *std.ArrayList(i32), needed: usize, fill: i32) !void {
        while (list.items.len <= needed) try list.append(gpa, fill);
    }
    fn sortedChildren(nodes: []Node, cur: u32, ch_buf: *[256]u8, child_buf: *[256]u32) usize {
        var n: usize = 0;
        var it = nodes[cur].children.iterator();
        while (it.next()) |entry| {
            ch_buf[n] = entry.key_ptr.*;
            child_buf[n] = entry.value_ptr.*;
            n += 1;
        }
        var i: usize = 1;
        while (i < n) {
            var j: usize = i;
            while (j > 0 and ch_buf[j - 1] > ch_buf[j]) {
                const tc = ch_buf[j];
                ch_buf[j] = ch_buf[j - 1];
                ch_buf[j - 1] = tc;
                const td = child_buf[j];
                child_buf[j] = child_buf[j - 1];
                child_buf[j - 1] = td;
                j -= 1;
            }
            i += 1;
        }
        return n;
    }
    pub fn build(gpa: std.mem.Allocator, keywords: []const []const u8) BuildError!DoubleArrayTrie {
        var nodes: std.ArrayList(Node) = .empty;
        defer nodes.deinit(gpa);
        errdefer {
            for (nodes.items) |*nd| nd.children.deinit(gpa);
        }
        var lens: std.ArrayList(usize) = .empty;
        defer lens.deinit(gpa);
        try nodes.append(gpa, .{});
        var max_len: usize = 0;
        for (keywords, 0..) |kw, idx| {
            if (kw.len == 0) return error.EmptyKeyword;
            if (kw.len > max_len) max_len = kw.len;
            try lens.append(gpa, kw.len);
            var cur: u32 = 0;
            for (kw) |ch| {
                if (nodes.items[cur].children.get(ch)) |nxt| {
                    cur = nxt;
                } else {
                    const new_id: u32 = @intCast(nodes.items.len);
                    try nodes.append(gpa, .{ .depth = nodes.items[cur].depth + 1 });
                    try nodes.items[cur].children.put(gpa, ch, new_id);
                    cur = new_id;
                }
            }
            if (nodes.items[cur].out_id != -1) return error.DuplicateKeyword;
            nodes.items[cur].out_id = @intCast(idx);
        }
        var queue: std.ArrayList(u32) = .empty;
        defer queue.deinit(gpa);
        try queue.append(gpa, 0);
        var qhead: usize = 0;
        while (qhead < queue.items.len) {
            const cur = queue.items[qhead];
            qhead += 1;
            var ch_buf: [256]u8 = undefined;
            var child_buf: [256]u32 = undefined;
            const n = sortedChildren(nodes.items, cur, &ch_buf, &child_buf);
            var k: usize = 0;
            while (k < n) {
                const ch = ch_buf[k];
                const child = child_buf[k];
                if (cur == 0) {
                    nodes.items[child].fail = 0;
                } else {
                    var f: u32 = nodes.items[cur].fail;
                    while (true) {
                        if (nodes.items[f].children.get(ch)) |cand| {
                            nodes.items[child].fail = cand;
                            break;
                        }
                        if (f == 0) {
                            nodes.items[child].fail = 0;
                            break;
                        }
                        f = nodes.items[f].fail;
                    }
                }
                try queue.append(gpa, child);
                k += 1;
            }
        }
        var base_list: std.ArrayList(i32) = .empty;
        defer base_list.deinit(gpa);
        var check_list: std.ArrayList(i32) = .empty;
        defer check_list.deinit(gpa);
        var output_list: std.ArrayList(i32) = .empty;
        defer output_list.deinit(gpa);
        var fail_list: std.ArrayList(i32) = .empty;
        defer fail_list.deinit(gpa);
        var pos_list: std.ArrayList(u32) = .empty;
        defer pos_list.deinit(gpa);
        try base_list.append(gpa, 0);
        try check_list.append(gpa, -1);
        try output_list.append(gpa, -1);
        try fail_list.append(gpa, 0);
        var pi: usize = 0;
        while (pi < nodes.items.len) {
            try pos_list.append(gpa, 0);
            pi += 1;
        }
        for (queue.items) |cur| {
            const pos = pos_list.items[cur];
            var ch_buf: [256]u8 = undefined;
            var child_buf: [256]u32 = undefined;
            const n = sortedChildren(nodes.items, cur, &ch_buf, &child_buf);
            if (n == 0) {
                base_list.items[pos] = 0;
                continue;
            }
            var b: i32 = 1;
            while (true) {
                var ok: bool = true;
                var k: usize = 0;
                while (k < n) {
                    const slot: usize = @intCast(b + @as(i32, ch_buf[k]) + 1);
                    if (slot < check_list.items.len and check_list.items[slot] != -1) {
                        ok = false;
                        break;
                    }
                    k += 1;
                }
                if (ok) break;
                b += 1;
            }
            base_list.items[pos] = b;
            const max_slot: usize = @intCast(b + @as(i32, ch_buf[n - 1]) + 1);
            try ensureSlot(gpa, &check_list, max_slot, -1);
            try ensureSlot(gpa, &base_list, max_slot, 0);
            try ensureSlot(gpa, &output_list, max_slot, -1);
            try ensureSlot(gpa, &fail_list, max_slot, 0);
            var k2: usize = 0;
            while (k2 < n) {
                const slot: usize = @intCast(b + @as(i32, ch_buf[k2]) + 1);
                check_list.items[slot] = @intCast(pos);
                pos_list.items[child_buf[k2]] = @intCast(slot);
                k2 += 1;
            }
        }
        var ni: usize = 0;
        while (ni < nodes.items.len) {
            const p = pos_list.items[ni];
            output_list.items[p] = nodes.items[ni].out_id;
            fail_list.items[p] = @intCast(pos_list.items[nodes.items[ni].fail]);
            ni += 1;
        }
        for (nodes.items) |*nd| nd.children.deinit(gpa);
        return .{
            .base = try base_list.toOwnedSlice(gpa),
            .check = try check_list.toOwnedSlice(gpa),
            .output = try output_list.toOwnedSlice(gpa),
            .fail = try fail_list.toOwnedSlice(gpa),
            .lengths = try lens.toOwnedSlice(gpa),
            .count = keywords.len,
            .max_len = max_len,
            .node_count = nodes.items.len,
            .allocator = gpa,
        };
    }
    fn walkStrict(self: *const DoubleArrayTrie, key: []const u8) ?usize {
        var s: usize = 0;
        for (key) |ch| {
            if (self.base[s] == 0) return null;
            const ni: i32 = self.base[s] + @as(i32, ch) + 1;
            if (ni < 0 or ni >= @as(i32, @intCast(self.check.len))) return null;
            const nxt: usize = @intCast(ni);
            if (self.check[nxt] != @as(i32, @intCast(s))) return null;
            s = nxt;
        }
        return s;
    }
    pub fn lookup(self: *const DoubleArrayTrie, key: []const u8) ?u32 {
        const s = self.walkStrict(key) orelse return null;
        const oid = self.output[s];
        if (oid < 0) return null;
        return @intCast(oid);
    }
    pub fn hasPrefix(self: *const DoubleArrayTrie, key: []const u8) bool {
        return self.walkStrict(key) != null;
    }
    pub fn transition(self: *const DoubleArrayTrie, state: usize, ch: u8) usize {
        var s: usize = state;
        if (s >= self.base.len) return 0;
        while (true) {
            if (self.base[s] != 0) {
                const ni: i32 = self.base[s] + @as(i32, ch) + 1;
                if (ni >= 0 and ni < @as(i32, @intCast(self.check.len))) {
                    const nxt: usize = @intCast(ni);
                    if (self.check[nxt] == @as(i32, @intCast(s))) return nxt;
                }
            }
            if (s == 0) return 0;
            s = @intCast(self.fail[s]);
        }
    }
    pub fn scan(self: *const DoubleArrayTrie, text: []const u8, gpa: std.mem.Allocator, out: *std.ArrayList(Match)) BuildError!void {
        var state: usize = 0;
        for (text, 0..) |ch, i| {
            state = self.transition(state, ch);
            var t: usize = state;
            while (true) {
                const oid = self.output[t];
                if (oid >= 0) {
                    const id: u32 = @intCast(oid);
                    const len = self.lengths[id];
                    try out.append(gpa, .{ .start = i + 1 - len, .id = id, .len = len });
                }
                if (t == 0) break;
                t = @intCast(self.fail[t]);
            }
        }
    }
    pub fn density(self: *const DoubleArrayTrie) f64 {
        if (self.check.len == 0) return 0.0;
        var used: usize = 0;
        for (self.check) |c| {
            if (c != -1) used += 1;
        }
        const u: f64 = @as(f64, @floatFromInt(used));
        const tt: f64 = @as(f64, @floatFromInt(self.check.len));
        return u / tt;
    }
    pub fn slotCount(self: *const DoubleArrayTrie) usize {
        return self.check.len;
    }
    pub fn comptimeStats(keywords: []const []const u8) Stats {
        var max_len: usize = 0;
        var total: usize = 0;
        var seen: [256]bool = undefined;
        var si: usize = 0;
        while (si < 256) {
            seen[si] = false;
            si += 1;
        }
        for (keywords) |kw| {
            total += kw.len;
            if (kw.len > max_len) max_len = kw.len;
            if (kw.len > 0) seen[kw[0]] = true;
        }
        var distinct: usize = 0;
        for (seen) |b| {
            if (b) distinct += 1;
        }
        return .{ .count = keywords.len, .max_len = max_len, .total_bytes = total, .distinct_first_bytes = distinct };
    }
};
pub fn main() !void {
    const gpa = std.heap.page_allocator;
    var trie = try DoubleArrayTrie.build(gpa, &[_][]const u8{ "he", "she", "his", "hers" });
    defer trie.deinit();
    var out: std.ArrayList(DoubleArrayTrie.Match) = .empty;
    defer out.deinit(gpa);
    try trie.scan("ushers", gpa, &out);
    std.debug.print("keywords={d} slots={d} nodes={d} matches={d}\n", .{ trie.count, trie.slotCount(), trie.node_count, out.items.len });
}
test "exact lookup prefix and transition" {
    const gpa = std.testing.allocator;
    var t = try DoubleArrayTrie.build(gpa, &[_][]const u8{ "he", "she", "his", "hers", "a" });
    defer t.deinit();
    try std.testing.expectEqual(@as(?u32, 0), t.lookup("he"));
    try std.testing.expectEqual(@as(?u32, 1), t.lookup("she"));
    try std.testing.expectEqual(@as(?u32, 4), t.lookup("a"));
    try std.testing.expectEqual(@as(?u32, null), t.lookup("h"));
    try std.testing.expectEqual(@as(?u32, null), t.lookup("hell"));
    try std.testing.expect(t.hasPrefix("her"));
    try std.testing.expect(!t.hasPrefix("hx"));
    try std.testing.expectEqual(@as(usize, 0), t.transition(0, 'z'));
    const sh = t.transition(t.transition(0, 's'), 'h');
    try std.testing.expectEqual(@as(i32, 1), t.output[t.transition(sh, 'e')]);
    try std.testing.expectEqual(@as(i32, 0), t.fail[t.transition(0, 'h')]);
}
test "aho scan ushers and overlaps" {
    const gpa = std.testing.allocator;
    var t = try DoubleArrayTrie.build(gpa, &[_][]const u8{ "he", "she", "his", "hers" });
    defer t.deinit();
    var out: std.ArrayList(DoubleArrayTrie.Match) = .empty;
    defer out.deinit(gpa);
    try t.scan("ushers", gpa, &out);
    try std.testing.expectEqual(@as(usize, 3), out.items.len);
    try std.testing.expectEqual(@as(usize, 1), out.items[0].start);
    try std.testing.expectEqual(@as(u32, 1), out.items[0].id);
    try std.testing.expectEqual(@as(usize, 2), out.items[1].start);
    try std.testing.expectEqual(@as(u32, 0), out.items[1].id);
    try std.testing.expectEqual(@as(u32, 3), out.items[2].id);
    try std.testing.expectEqual(@as(usize, 4), out.items[2].len);
    {
        var t2 = try DoubleArrayTrie.build(gpa, &[_][]const u8{ "a", "aa", "aaa" });
        defer t2.deinit();
        var o2: std.ArrayList(DoubleArrayTrie.Match) = .empty;
        defer o2.deinit(gpa);
        try t2.scan("aaaa", gpa, &o2);
        try std.testing.expectEqual(@as(usize, 9), o2.items.len);
        try std.testing.expectEqual(@as(u32, 2), o2.items[3].id);
        try std.testing.expectEqual(@as(u32, 0), o2.items[8].id);
        try std.testing.expectEqual(@as(usize, 3), o2.items[8].start);
    }
}
test "empty input and build errors" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.DuplicateKeyword, DoubleArrayTrie.build(gpa, &[_][]const u8{ "a", "b", "a" }));
    try std.testing.expectError(error.EmptyKeyword, DoubleArrayTrie.build(gpa, &[_][]const u8{ "ok", "" }));
    var e = try DoubleArrayTrie.build(gpa, &[_][]const u8{});
    defer e.deinit();
    try std.testing.expectEqual(@as(usize, 0), e.count);
    try std.testing.expectEqual(@as(?u32, null), e.lookup("a"));
    try std.testing.expect(e.hasPrefix(""));
    try std.testing.expect(!e.hasPrefix("a"));
    var out: std.ArrayList(DoubleArrayTrie.Match) = .empty;
    defer out.deinit(gpa);
    try e.scan("abc", gpa, &out);
    try std.testing.expectEqual(@as(usize, 0), out.items.len);
    try e.scan("", gpa, &out);
    try std.testing.expectEqual(@as(usize, 0), out.items.len);
}
test "double array structural invariants" {
    const gpa = std.testing.allocator;
    var t = try DoubleArrayTrie.build(gpa, &[_][]const u8{ "he", "she", "his", "hers", "a", "ab" });
    defer t.deinit();
    try std.testing.expectEqual(@as(i32, -1), t.check[0]);
    try std.testing.expectEqual(@as(i32, 0), t.fail[0]);
    try std.testing.expect(t.base[0] > 0);
    var used: usize = 0;
    var terms: usize = 0;
    for (t.check) |c| {
        if (c != -1) used += 1;
    }
    for (t.output) |o| {
        if (o >= 0) terms += 1;
    }
    try std.testing.expectEqual(t.node_count - 1, used);
    try std.testing.expectEqual(t.count, terms);
    try std.testing.expect(t.density() > 0.0 and t.density() < 1.0);
    const expd: f64 = @as(f64, @floatFromInt(used)) / @as(f64, @floatFromInt(t.check.len));
    try std.testing.expectApproxEqAbs(expd, t.density(), 0.000000000001);
    var slot: usize = 1;
    while (slot < t.check.len) {
        const c = t.check[slot];
        if (c != -1) {
            const p: usize = @intCast(c);
            try std.testing.expect(t.base[p] > 0);
            try std.testing.expect(slot - @as(usize, @intCast(t.base[p])) >= 1);
            try std.testing.expect(slot - @as(usize, @intCast(t.base[p])) <= 256);
        }
        slot += 1;
    }
    var t2 = try DoubleArrayTrie.build(gpa, &[_][]const u8{ "he", "she", "his", "hers", "a", "ab" });
    defer t2.deinit();
    try std.testing.expectEqual(t.slotCount(), t2.slotCount());
    var i: usize = 0;
    while (i < t.check.len) {
        try std.testing.expectEqual(t.base[i], t2.base[i]);
        try std.testing.expectEqual(t.check[i], t2.check[i]);
        i += 1;
    }
}
test "binary bytes and case sensitivity" {
    const gpa = std.testing.allocator;
    var t = try DoubleArrayTrie.build(gpa, &[_][]const u8{ "A", "a", "Aa", "\xff\x00\x01", "aA" });
    defer t.deinit();
    try std.testing.expectEqual(@as(?u32, 0), t.lookup("A"));
    try std.testing.expectEqual(@as(?u32, 2), t.lookup("Aa"));
    try std.testing.expectEqual(@as(?u32, 3), t.lookup("\xff\x00\x01"));
    try std.testing.expectEqual(@as(?u32, null), t.lookup("AA"));
    try std.testing.expectEqual(@as(?u32, null), t.lookup("\xff\x00"));
    try std.testing.expect(t.hasPrefix("\xff\x00"));
    var out: std.ArrayList(DoubleArrayTrie.Match) = .empty;
    defer out.deinit(gpa);
    try t.scan("xAaaA\xff\x00\x01y", gpa, &out);
    try std.testing.expectEqual(@as(usize, 7), out.items.len);
    try std.testing.expectEqual(@as(u32, 2), out.items[1].id);
    try std.testing.expectEqual(@as(u32, 4), out.items[4].id);
    try std.testing.expectEqual(@as(usize, 3), out.items[4].start);
    try std.testing.expectEqual(@as(u32, 3), out.items[6].id);
    try std.testing.expectEqual(@as(usize, 5), out.items[6].start);
}
test "comptime stats and reversed ids" {
    const gpa = std.testing.allocator;
    const st = comptime DoubleArrayTrie.comptimeStats(&[_][]const u8{ "he", "hello", "world", "hi" });
    try std.testing.expectEqual(@as(usize, 4), st.count);
    try std.testing.expectEqual(@as(usize, 5), st.max_len);
    try std.testing.expectEqual(@as(usize, 14), st.total_bytes);
    try std.testing.expectEqual(@as(usize, 2), st.distinct_first_bytes);
    var t = try DoubleArrayTrie.build(gpa, &[_][]const u8{ "b", "ac", "ab" });
    defer t.deinit();
    try std.testing.expectEqual(@as(?u32, 0), t.lookup("b"));
    try std.testing.expectEqual(@as(?u32, 1), t.lookup("ac"));
    try std.testing.expectEqual(@as(?u32, 2), t.lookup("ab"));
    try std.testing.expectEqual(@as(?u32, null), t.lookup("a"));
    try std.testing.expect(t.hasPrefix("a"));
}
test "long keyword growth" {
    const gpa = std.testing.allocator;
    const buf: [120]u8 = @splat('a');
    var t = try DoubleArrayTrie.build(gpa, &[_][]const u8{ buf[0..120], buf[0..60], "b" });
    defer t.deinit();
    try std.testing.expectEqual(@as(?u32, 0), t.lookup(buf[0..120]));
    try std.testing.expectEqual(@as(?u32, 1), t.lookup(buf[0..60]));
    try std.testing.expectEqual(@as(?u32, null), t.lookup(buf[0..119]));
    try std.testing.expect(t.hasPrefix(buf[0..119]));
    try std.testing.expectEqual(@as(usize, 120), t.max_len);
    const textbuf: [130]u8 = @splat('a');
    var out: std.ArrayList(DoubleArrayTrie.Match) = .empty;
    defer out.deinit(gpa);
    try t.scan(textbuf[0..130], gpa, &out);
    try std.testing.expectEqual(@as(usize, 82), out.items.len);
    try std.testing.expectEqual(@as(u32, 0), out.items[out.items.len - 2].id);
    try std.testing.expectEqual(@as(usize, 10), out.items[out.items.len - 2].start);
    try std.testing.expectEqual(@as(u32, 1), out.items[out.items.len - 1].id);
}
test "scan matches brute force" {
    const gpa = std.testing.allocator;
    const kws = [_][]const u8{ "he", "she", "his", "hers", "a", "aa" };
    var t = try DoubleArrayTrie.build(gpa, &kws);
    defer t.deinit();
    const text = "ushers aaa hishe";
    var brute: usize = 0;
    var p: usize = 0;
    while (p < text.len) {
        for (kws) |kw| {
            if (p + kw.len <= text.len and std.mem.eql(u8, text[p .. p + kw.len], kw)) brute += 1;
        }
        p += 1;
    }
    var out: std.ArrayList(DoubleArrayTrie.Match) = .empty;
    defer out.deinit(gpa);
    try t.scan(text, gpa, &out);
    try std.testing.expectEqual(@as(usize, 11), brute);
    try std.testing.expectEqual(brute, out.items.len);
    var prev_end: usize = 0;
    for (out.items) |m| {
        try std.testing.expect(std.mem.eql(u8, text[m.start .. m.start + m.len], kws[m.id]));
        try std.testing.expect(m.start + m.len >= prev_end);
        prev_end = m.start + m.len;
    }
}
