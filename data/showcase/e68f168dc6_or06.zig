//! TOPIC: [information and coding theory] Bloom-Filter Kirsch-Mitzenmacher + Quotient-Filter Rank-Select Metadata
const std = @import("std");

pub fn splitmix64(x: u64) u64 {
    var z: u64 = x +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}
pub fn hash64(data: []const u8) u64 {
    var h: u64 = 14695981039346656037;
    for (data) |b| {
        h ^= @as(u64, b);
        h *%= 1099511628211;
    }
    return splitmix64(h ^ @as(u64, @intCast(data.len)));
}
pub const HashPair = struct { h1: u64, h2: u64 };
pub fn hashPair(data: []const u8) HashPair {
    const h1 = hash64(data);
    return .{ .h1 = h1, .h2 = splitmix64(h1 ^ 0xa0761d6478bd642f) | 1 };
}
pub fn bloomPosition(h1: u64, h2: u64, i: usize, m: usize) usize {
    const v: u128 = (@as(u128, h1) + @as(u128, i) * @as(u128, h2)) % @as(u128, m);
    return @as(usize, @intCast(v));
}
pub fn optimalBits(n: usize, p: f64) usize {
    if (n == 0) return 64;
    const nn: f64 = @as(f64, @floatFromInt(n));
    const raw: f64 = -nn * @log(p) / (std.math.ln2 * std.math.ln2);
    const m: usize = @as(usize, @intFromFloat(@ceil(raw)));
    return if (m < 64) 64 else m;
}
pub fn optimalK(m: usize, n: usize) usize {
    if (n == 0 or m == 0) return 1;
    const ratio: f64 = @as(f64, @floatFromInt(m)) / @as(f64, @floatFromInt(n));
    const k: usize = @as(usize, @intFromFloat(@round(ratio * std.math.ln2)));
    if (k < 1) return 1;
    return if (k > 64) 64 else k;
}
pub fn falsePositiveRate(m: usize, k: usize, n: usize) f64 {
    if (m == 0) return 1.0;
    const mf: f64 = @as(f64, @floatFromInt(m));
    const kf: f64 = @as(f64, @floatFromInt(k));
    const nf: f64 = @as(f64, @floatFromInt(n));
    return std.math.pow(f64, 1.0 - @exp(-kf * nf / mf), kf);
}
pub fn quotientBitsFor(expected: usize) u8 {
    var q: u8 = 4;
    var cap: usize = 16;
    const target: usize = expected * 2 + 16;
    while (cap < target and q < 24) : (q += 1) {
        cap *= 2;
    }
    return q;
}
pub fn bitGet(words: []const u64, idx: usize) bool {
    return (words[idx >> 6] >> @as(u6, @intCast(idx & 63))) & 1 == 1;
}
pub fn bitSet(words: []u64, idx: usize) void {
    words[idx >> 6] |= @as(u64, 1) << @as(u6, @intCast(idx & 63));
}
pub fn bitClear(words: []u64, idx: usize) void {
    words[idx >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(idx & 63)));
}
pub fn rank1(words: []const u64, idx: usize) usize {
    var r: usize = 0;
    const full: usize = idx >> 6;
    var wi: usize = 0;
    while (wi < full and wi < words.len) : (wi += 1) {
        r += @as(usize, @popCount(words[wi]));
    }
    if (idx >= words.len * 64) return r;
    const off: usize = idx & 63;
    if (off != 0 and full < words.len) {
        const mask: u64 = (@as(u64, 1) << @as(u6, @intCast(off))) - 1;
        r += @as(usize, @popCount(words[full] & mask));
    }
    return r;
}
pub fn select1(words: []const u64, k: usize) usize {
    var rem: usize = k;
    var wi: usize = 0;
    while (wi < words.len) : (wi += 1) {
        const c: usize = @as(usize, @popCount(words[wi]));
        if (rem < c) {
            var w: u64 = words[wi];
            var b: usize = 0;
            while (true) {
                if ((w & 1) == 1) {
                    if (rem == 0) return wi * 64 + b;
                    rem -= 1;
                }
                w >>= 1;
                b += 1;
            }
        }
        rem -= c;
    }
    return words.len * 64;
}
pub const RankSelectIndex = struct {
    words: []const u64,
    blocks: []usize,
    pub fn init(gpa: std.mem.Allocator, words: []const u64) !RankSelectIndex {
        const blocks = try gpa.alloc(usize, words.len + 1);
        var acc: usize = 0;
        blocks[0] = 0;
        for (words, 0..) |w, i| {
            acc += @as(usize, @popCount(w));
            blocks[i + 1] = acc;
        }
        return .{ .words = words, .blocks = blocks };
    }
    pub fn deinit(self: *RankSelectIndex, gpa: std.mem.Allocator) void {
        gpa.free(self.blocks);
    }
    pub fn total(self: *const RankSelectIndex) usize {
        return self.blocks[self.blocks.len - 1];
    }
    pub fn rank(self: *const RankSelectIndex, idx: usize) usize {
        if (idx >= self.words.len * 64) return self.total();
        const wi: usize = idx >> 6;
        const off: usize = idx & 63;
        var r: usize = self.blocks[wi];
        if (off != 0) {
            const mask: u64 = (@as(u64, 1) << @as(u6, @intCast(off))) - 1;
            r += @as(usize, @popCount(self.words[wi] & mask));
        }
        return r;
    }
    pub fn select(self: *const RankSelectIndex, k: usize) usize {
        if (k >= self.total()) return self.words.len * 64;
        var wi: usize = 0;
        while (wi < self.words.len and k >= self.blocks[wi + 1]) : (wi += 1) {}
        var rem: usize = k - self.blocks[wi];
        var w: u64 = self.words[wi];
        var b: usize = 0;
        while (true) {
            if ((w & 1) == 1) {
                if (rem == 0) return wi * 64 + b;
                rem -= 1;
            }
            w >>= 1;
            b += 1;
        }
    }
};
pub const BloomFilter = struct {
    words: []u64,
    m: usize,
    k: usize,
    inserted: usize,
    pub fn init(gpa: std.mem.Allocator, m: usize, k: usize) !BloomFilter {
        if (m == 0 or k == 0) return error.InvalidSize;
        const words = try gpa.alloc(u64, (m + 63) / 64);
        @memset(words, 0);
        return .{ .words = words, .m = m, .k = k, .inserted = 0 };
    }
    pub fn deinit(self: *BloomFilter, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
    }
    pub fn setBitCount(self: *const BloomFilter) usize {
        var t: usize = 0;
        for (self.words) |w| {
            t += @as(usize, @popCount(w));
        }
        return t;
    }
    pub fn addHash(self: *BloomFilter, h1: u64, h2: u64) void {
        for (0..self.k) |i| {
            bitSet(self.words, bloomPosition(h1, h2, i, self.m));
        }
        self.inserted += 1;
    }
    pub fn add(self: *BloomFilter, data: []const u8) void {
        const p = hashPair(data);
        self.addHash(p.h1, p.h2);
    }
    pub fn containsHash(self: *const BloomFilter, h1: u64, h2: u64) bool {
        for (0..self.k) |i| {
            if (!bitGet(self.words, bloomPosition(h1, h2, i, self.m))) return false;
        }
        return true;
    }
    pub fn contains(self: *const BloomFilter, data: []const u8) bool {
        const p = hashPair(data);
        return self.containsHash(p.h1, p.h2);
    }
    pub fn fillRatio(self: *const BloomFilter) f64 {
        return @as(f64, @floatFromInt(self.setBitCount())) / @as(f64, @floatFromInt(self.m));
    }
    pub fn estimatedInserted(self: *const BloomFilter) f64 {
        const x = self.setBitCount();
        if (x == 0) return 0.0;
        if (x >= self.m) return std.math.inf(f64);
        const mf: f64 = @as(f64, @floatFromInt(self.m));
        const kf: f64 = @as(f64, @floatFromInt(self.k));
        return -(mf / kf) * @log(1.0 - @as(f64, @floatFromInt(x)) / mf);
    }
    pub fn falsePositiveEstimate(self: *const BloomFilter) f64 {
        return falsePositiveRate(self.m, self.k, self.inserted);
    }
    pub fn clear(self: *BloomFilter) void {
        @memset(self.words, 0);
        self.inserted = 0;
    }
};
pub const CountingBloom = struct {
    counters: []u8,
    m: usize,
    k: usize,
    inserted: usize,
    pub fn init(gpa: std.mem.Allocator, m: usize, k: usize) !CountingBloom {
        if (m == 0 or k == 0) return error.InvalidSize;
        const c = try gpa.alloc(u8, m);
        @memset(c, 0);
        return .{ .counters = c, .m = m, .k = k, .inserted = 0 };
    }
    pub fn deinit(self: *CountingBloom, gpa: std.mem.Allocator) void {
        gpa.free(self.counters);
    }
    pub fn addHash(self: *CountingBloom, h1: u64, h2: u64) void {
        for (0..self.k) |i| {
            const p = bloomPosition(h1, h2, i, self.m);
            if (self.counters[p] < 255) self.counters[p] += 1;
        }
        self.inserted += 1;
    }
    pub fn removeHash(self: *CountingBloom, h1: u64, h2: u64) void {
        for (0..self.k) |i| {
            const p = bloomPosition(h1, h2, i, self.m);
            if (self.counters[p] > 0) self.counters[p] -= 1;
        }
        if (self.inserted > 0) self.inserted -= 1;
    }
    pub fn containsHash(self: *const CountingBloom, h1: u64, h2: u64) bool {
        for (0..self.k) |i| {
            if (self.counters[bloomPosition(h1, h2, i, self.m)] == 0) return false;
        }
        return true;
    }
    pub fn add(self: *CountingBloom, d: []const u8) void {
        const p = hashPair(d);
        self.addHash(p.h1, p.h2);
    }
    pub fn remove(self: *CountingBloom, d: []const u8) void {
        const p = hashPair(d);
        self.removeHash(p.h1, p.h2);
    }
    pub fn contains(self: *const CountingBloom, d: []const u8) bool {
        const p = hashPair(d);
        return self.containsHash(p.h1, p.h2);
    }
};
pub const Slot = struct { quotient: u32, remainder: u64, deleted: bool };
pub const Split = struct { quotient: usize, remainder: u64 };
pub const RunRange = struct { start: usize, end: usize };
pub const QuotientFilter = struct {
    slots: []Slot,
    occupied: []u64,
    runend: []u64,
    qbits: u8,
    rbits: u8,
    capacity: usize,
    used: usize,
    active: usize,
    pub fn init(gpa: std.mem.Allocator, qbits: u8, rbits: u8) !QuotientFilter {
        if (qbits == 0 or qbits > 24 or rbits > 32) return error.InvalidSize;
        const capacity: usize = @as(usize, 1) << @as(u6, @intCast(qbits));
        const nw: usize = (capacity + 63) / 64;
        const occupied = try gpa.alloc(u64, nw);
        errdefer gpa.free(occupied);
        const runend = try gpa.alloc(u64, nw);
        errdefer gpa.free(runend);
        const slots = try gpa.alloc(Slot, capacity);
        @memset(occupied, 0);
        @memset(runend, 0);
        for (0..capacity) |i| {
            slots[i] = .{ .quotient = 0, .remainder = 0, .deleted = false };
        }
        return .{ .slots = slots, .occupied = occupied, .runend = runend, .qbits = qbits, .rbits = rbits, .capacity = capacity, .used = 0, .active = 0 };
    }
    pub fn deinit(self: *QuotientFilter, gpa: std.mem.Allocator) void {
        gpa.free(self.slots);
        gpa.free(self.occupied);
        gpa.free(self.runend);
    }
    pub fn split(self: *const QuotientFilter, h: u64) Split {
        const shift: u6 = @intCast(@as(usize, 64) - @as(usize, self.qbits));
        const quotient: usize = @as(usize, @intCast(h >> shift));
        const fingerprint: u64 = h & ((@as(u64, 1) << shift) - 1);
        var remainder: u64 = fingerprint;
        if (self.rbits < 64) {
            const rmask: u64 = (@as(u64, 1) << @as(u6, @intCast(self.rbits))) - 1;
            remainder = fingerprint & rmask;
        }
        return .{ .quotient = quotient, .remainder = remainder };
    }
    fn rebuild(self: *QuotientFilter) void {
        @memset(self.occupied, 0);
        @memset(self.runend, 0);
        for (0..self.used) |i| {
            bitSet(self.occupied, @as(usize, self.slots[i].quotient));
            const is_end: bool = (i + 1 == self.used) or (self.slots[i + 1].quotient != self.slots[i].quotient);
            if (is_end) bitSet(self.runend, i);
        }
    }
    pub fn runRange(self: *const QuotientFilter, q: usize) ?RunRange {
        if (q >= self.capacity or !bitGet(self.occupied, q)) return null;
        const run_idx: usize = rank1(self.occupied, q);
        const start: usize = if (run_idx == 0) 0 else select1(self.runend, run_idx - 1) + 1;
        return .{ .start = start, .end = select1(self.runend, run_idx) };
    }
    pub fn insertHash(self: *QuotientFilter, h: u64) !void {
        if (self.used >= self.capacity) return error.TableFull;
        const s = self.split(h);
        var pos: usize = self.used;
        if (!bitGet(self.occupied, s.quotient)) {
            const run_idx: usize = rank1(self.occupied, s.quotient);
            pos = if (run_idx == 0) 0 else select1(self.runend, run_idx - 1) + 1;
        } else {
            const range = self.runRange(s.quotient).?;
            pos = range.end + 1;
            var i: usize = range.start;
            while (i <= range.end) : (i += 1) {
                if (self.slots[i].remainder > s.remainder) {
                    pos = i;
                    break;
                }
            }
        }
        if (pos < self.used) std.mem.copyBackwards(Slot, self.slots[pos + 1 .. self.used + 1], self.slots[pos..self.used]);
        self.slots[pos] = .{ .quotient = @as(u32, @intCast(s.quotient)), .remainder = s.remainder, .deleted = false };
        self.used += 1;
        self.active += 1;
        self.rebuild();
    }
    pub fn insert(self: *QuotientFilter, d: []const u8) !void {
        try self.insertHash(hash64(d));
    }
    pub fn containsHash(self: *const QuotientFilter, h: u64) bool {
        const s = self.split(h);
        const range = self.runRange(s.quotient) orelse return false;
        var i: usize = range.start;
        while (i <= range.end) : (i += 1) {
            if (!self.slots[i].deleted and self.slots[i].remainder == s.remainder) return true;
        }
        return false;
    }
    pub fn contains(self: *const QuotientFilter, d: []const u8) bool {
        return self.containsHash(hash64(d));
    }
    pub fn removeHash(self: *QuotientFilter, h: u64) bool {
        const s = self.split(h);
        const range = self.runRange(s.quotient) orelse return false;
        var i: usize = range.start;
        while (i <= range.end) : (i += 1) {
            if (!self.slots[i].deleted and self.slots[i].remainder == s.remainder) {
                self.slots[i].deleted = true;
                self.active -= 1;
                return true;
            }
        }
        return false;
    }
    pub fn remove(self: *QuotientFilter, d: []const u8) bool {
        return self.removeHash(hash64(d));
    }
    pub fn compact(self: *QuotientFilter) void {
        var w: usize = 0;
        var i: usize = 0;
        while (i < self.used) : (i += 1) {
            if (!self.slots[i].deleted) {
                self.slots[w] = self.slots[i];
                w += 1;
            }
        }
        self.used = w;
        self.active = w;
        self.rebuild();
    }
    pub fn loadFactor(self: *const QuotientFilter) f64 {
        return @as(f64, @floatFromInt(self.used)) / @as(f64, @floatFromInt(self.capacity));
    }
    pub fn rankOccupied(self: *const QuotientFilter, idx: usize) usize {
        return rank1(self.occupied, idx);
    }
    pub fn selectRunEnd(self: *const QuotientFilter, k: usize) usize {
        return select1(self.runend, k);
    }
};

test "hash pair determinism and KM positions" {
    const a = hashPair("hello");
    const b = hashPair("hello");
    try std.testing.expectEqual(a.h1, b.h1);
    try std.testing.expectEqual(a.h2, b.h2);
    try std.testing.expect((a.h2 & 1) == 1);
    try std.testing.expect(hash64("hello") != hash64("hellp"));
    try std.testing.expect(hash64("") != hash64("a"));
    try std.testing.expect(bloomPosition(a.h1, a.h2, 0, 1024) != bloomPosition(a.h1, a.h2, 1, 1024));
    try std.testing.expect(bloomPosition(a.h1, a.h2, 0, 1024) != bloomPosition(a.h1, a.h2, 2, 1024));
    var i: usize = 0;
    while (i < 16) : (i += 1) {
        try std.testing.expect(bloomPosition(a.h1, a.h2, i, 1024) < 1024);
    }
}
test "optimal bloom parameters and false positive formula" {
    const m = optimalBits(1000, 0.01);
    try std.testing.expect(m >= 9500 and m <= 9700);
    try std.testing.expectEqual(@as(usize, 7), optimalK(10000, 1000));
    try std.testing.expectEqual(@as(usize, 1), optimalK(100, 1000));
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), falsePositiveRate(m, optimalK(m, 1000), 1000), 0.003);
    try std.testing.expect(optimalBits(1000, 0.001) > optimalBits(1000, 0.01));
    try std.testing.expect(optimalBits(2000, 0.01) > m);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), falsePositiveRate(10000, 7, 0), 1e-12);
    try std.testing.expect(falsePositiveRate(0, 7, 10) == 1.0);
}
test "bitmap rank and select boundaries" {
    var words = [_]u64{ 0, 0, 0 };
    words[0] = 0b1011;
    words[1] = (@as(u64, 1) << 63) | 1;
    words[2] = @as(u64, 1) << 10;
    const s = words[0..];
    try std.testing.expectEqual(@as(usize, 0), rank1(s, 0));
    try std.testing.expectEqual(@as(usize, 1), rank1(s, 1));
    try std.testing.expectEqual(@as(usize, 2), rank1(s, 2));
    try std.testing.expectEqual(@as(usize, 3), rank1(s, 4));
    try std.testing.expectEqual(@as(usize, 3), rank1(s, 64));
    try std.testing.expectEqual(@as(usize, 4), rank1(s, 65));
    try std.testing.expectEqual(@as(usize, 5), rank1(s, 128));
    try std.testing.expectEqual(@as(usize, 6), rank1(s, 192));
    try std.testing.expectEqual(@as(usize, 6), rank1(s, 1000));
    try std.testing.expectEqual(@as(usize, 0), select1(s, 0));
    try std.testing.expectEqual(@as(usize, 3), select1(s, 2));
    try std.testing.expectEqual(@as(usize, 64), select1(s, 3));
    try std.testing.expectEqual(@as(usize, 127), select1(s, 4));
    try std.testing.expectEqual(@as(usize, 138), select1(s, 5));
    try std.testing.expectEqual(@as(usize, 192), select1(s, 6));
    try std.testing.expect(bitGet(s, 127) and !bitGet(s, 126));
}
test "rank-select index matches linear rank and select" {
    const gpa = std.testing.allocator;
    var words = [_]u64{ 0, 0, 0, 0 };
    words[0] = 0xff;
    words[1] = @as(u64, 1) << 63;
    words[2] = 0b1010;
    words[3] = ~@as(u64, 0);
    var idx = try RankSelectIndex.init(gpa, words[0..]);
    defer idx.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 75), idx.total());
    try std.testing.expectEqual(@as(usize, 8), idx.rank(64));
    try std.testing.expectEqual(@as(usize, 9), idx.rank(128));
    try std.testing.expectEqual(@as(usize, 11), idx.rank(192));
    try std.testing.expectEqual(@as(usize, 75), idx.rank(256));
    try std.testing.expectEqual(@as(usize, 7), idx.select(7));
    try std.testing.expectEqual(@as(usize, 127), idx.select(8));
    try std.testing.expectEqual(@as(usize, 129), idx.select(9));
    try std.testing.expectEqual(@as(usize, 192), idx.select(11));
    try std.testing.expectEqual(@as(usize, 255), idx.select(74));
    try std.testing.expectEqual(@as(usize, 256), idx.select(75));
    try std.testing.expectEqual(rank1(words[0..], 130), idx.rank(130));
    try std.testing.expectEqual(select1(words[0..], 10), idx.select(10));
}
test "bloom filter basic insert and membership" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.InvalidSize, BloomFilter.init(gpa, 0, 3));
    var bf = try BloomFilter.init(gpa, 1024, 7);
    defer bf.deinit(gpa);
    try std.testing.expect(!bf.contains("alpha"));
    bf.add("alpha");
    bf.add("beta");
    bf.add("gamma");
    try std.testing.expect(bf.contains("alpha") and bf.contains("beta") and bf.contains("gamma"));
    try std.testing.expectEqual(@as(usize, 3), bf.inserted);
    try std.testing.expect(bf.fillRatio() > 0.0 and bf.fillRatio() < 0.1);
    try std.testing.expect(bf.setBitCount() >= 7 and bf.setBitCount() <= 21);
    bf.clear();
    try std.testing.expect(!bf.contains("alpha"));
    try std.testing.expectEqual(@as(usize, 0), bf.inserted);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), bf.fillRatio(), 1e-12);
}
test "bloom KM hash API and estimator" {
    const gpa = std.testing.allocator;
    const m = optimalBits(500, 0.01);
    var bf = try BloomFilter.init(gpa, m, optimalK(m, 500));
    defer bf.deinit(gpa);
    var i: usize = 0;
    while (i < 200) : (i += 1) {
        var buf: [32]u8 = undefined;
        const s = try std.fmt.bufPrint(&buf, "item-{d}", .{i});
        bf.add(s);
    }
    try std.testing.expectEqual(@as(usize, 200), bf.inserted);
    try std.testing.expect(bf.contains("item-0") and bf.contains("item-42") and bf.contains("item-199"));
    const est = bf.estimatedInserted();
    try std.testing.expect(est > 160 and est < 240);
    try std.testing.expect(bf.falsePositiveEstimate() > 0.0 and bf.falsePositiveEstimate() < 0.05);
    const p = hashPair("item-42");
    try std.testing.expect(bf.containsHash(p.h1, p.h2));
    bf.addHash(12345, 6789);
    try std.testing.expect(bf.containsHash(12345, 6789));
    try std.testing.expectEqual(@as(usize, 201), bf.inserted);
}
test "counting bloom add and remove" {
    const gpa = std.testing.allocator;
    var cb = try CountingBloom.init(gpa, 512, 5);
    defer cb.deinit(gpa);
    try std.testing.expect(!cb.contains("x"));
    cb.add("x");
    cb.add("x");
    cb.add("y");
    try std.testing.expect(cb.contains("x") and cb.contains("y"));
    try std.testing.expectEqual(@as(usize, 3), cb.inserted);
    cb.remove("x");
    try std.testing.expect(cb.contains("x"));
    cb.remove("x");
    try std.testing.expect(!cb.contains("x") and cb.contains("y"));
    try std.testing.expectEqual(@as(usize, 1), cb.inserted);
    const p = hashPair("y");
    try std.testing.expect(cb.containsHash(p.h1, p.h2));
    cb.removeHash(p.h1, p.h2);
    try std.testing.expect(!cb.containsHash(p.h1, p.h2));
}
test "quotient filter duplicate tombstone and compact" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.InvalidSize, QuotientFilter.init(gpa, 0, 16));
    var qf = try QuotientFilter.init(gpa, 8, 16);
    defer qf.deinit(gpa);
    try std.testing.expect(!qf.contains("alpha"));
    try qf.insert("alpha");
    try qf.insert("beta");
    try qf.insert("alpha");
    try std.testing.expect(qf.contains("alpha") and qf.contains("beta"));
    try std.testing.expectEqual(@as(usize, 3), qf.active);
    try std.testing.expect(qf.remove("alpha") and qf.contains("alpha"));
    try std.testing.expectEqual(@as(usize, 2), qf.active);
    try std.testing.expect(qf.remove("alpha"));
    try std.testing.expect(!qf.contains("alpha") and qf.contains("beta"));
    try std.testing.expect(!qf.remove("alpha"));
    try std.testing.expectApproxEqAbs(@as(f64, 3.0 / 256.0), qf.loadFactor(), 1e-12);
    qf.compact();
    try std.testing.expectEqual(@as(usize, 1), qf.used);
    try std.testing.expectEqual(@as(usize, 1), qf.active);
    try std.testing.expect(qf.contains("beta"));
}
test "quotient filter rank-select metadata over many keys" {
    const gpa = std.testing.allocator;
    var qf = try QuotientFilter.init(gpa, quotientBitsFor(120), 20);
    defer qf.deinit(gpa);
    var i: usize = 0;
    while (i < 120) : (i += 1) {
        var buf: [32]u8 = undefined;
        const s = try std.fmt.bufPrint(&buf, "key-{d}", .{i});
        try qf.insert(s);
    }
    try std.testing.expectEqual(@as(usize, 120), qf.active);
    try std.testing.expectEqual(@as(usize, 120), qf.used);
    try std.testing.expect(qf.contains("key-0") and qf.contains("key-57") and qf.contains("key-119"));
    try std.testing.expect(!qf.contains("absent-xyz-123"));
    const distinct = qf.rankOccupied(qf.capacity);
    try std.testing.expect(distinct >= 50 and distinct <= 120);
    try std.testing.expectEqual(@as(usize, 119), qf.selectRunEnd(distinct - 1));
    try std.testing.expectEqual(@as(usize, 0), qf.rankOccupied(0));
    var sorted: bool = true;
    var j: usize = 1;
    while (j < qf.used) : (j += 1) {
        if (qf.slots[j].quotient == qf.slots[j - 1].quotient and qf.slots[j].remainder < qf.slots[j - 1].remainder) sorted = false;
        if (qf.slots[j].quotient < qf.slots[j - 1].quotient) sorted = false;
    }
    try std.testing.expect(sorted);
    try std.testing.expect(qf.runRange(qf.slots[0].quotient) != null);
}
test "quotient filter split full table and hash API" {
    const gpa = std.testing.allocator;
    try std.testing.expectEqual(@as(u8, 8), quotientBitsFor(120));
    var qf = try QuotientFilter.init(gpa, 3, 12);
    defer qf.deinit(gpa);
    const s = qf.split(0xaabbccddeeff0011);
    try std.testing.expectEqual(@as(usize, 5), s.quotient);
    try std.testing.expectEqual(@as(u64, 17), s.remainder);
    try std.testing.expect(s.remainder < 4096);
    try qf.insertHash(0xdeadbeef);
    try std.testing.expect(qf.containsHash(0xdeadbeef));
    try std.testing.expect(qf.removeHash(0xdeadbeef));
    try std.testing.expect(!qf.containsHash(0xdeadbeef));
    qf.compact();
    try std.testing.expectEqual(@as(usize, 0), qf.used);
    var i: usize = 0;
    while (i < 8) : (i += 1) {
        var buf: [16]u8 = undefined;
        const t = try std.fmt.bufPrint(&buf, "f{d}", .{i});
        try qf.insert(t);
    }
    try std.testing.expectEqual(@as(usize, 8), qf.active);
    try std.testing.expectError(error.TableFull, qf.insert("overflow"));
    try std.testing.expect(qf.contains("f0") and qf.contains("f7"));
}

test "exact hash constants and KM arithmetic" {
    const inputs = [_]u64{ 0, 1, 12345, 0xdeadbeef };
    for (inputs) |x| {
        var z: u64 = x +% 0x9e3779b97f4a7c15;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        try std.testing.expectEqual(z ^ (z >> 31), splitmix64(x));
    }
    const samples = [_][]const u8{ "", "a", "hello", "item-42" };
    for (samples) |data| {
        var h: u64 = 14695981039346656037;
        for (data) |b| {
            h ^= @as(u64, b);
            h *%= 1099511628211;
        }
        var z2: u64 = (h ^ @as(u64, @intCast(data.len))) +% 0x9e3779b97f4a7c15;
        z2 = (z2 ^ (z2 >> 30)) *% 0xbf58476d1ce4e5b9;
        z2 = (z2 ^ (z2 >> 27)) *% 0x94d049bb133111eb;
        const expected: u64 = z2 ^ (z2 >> 31);
        try std.testing.expectEqual(expected, hash64(data));
        const p = hashPair(data);
        try std.testing.expectEqual(expected, p.h1);
        try std.testing.expectEqual(splitmix64(expected ^ 0xa0761d6478bd642f) | 1, p.h2);
    }
    var pi: usize = 0;
    while (pi < 32) : (pi += 1) {
        var buf: [32]u8 = undefined;
        const s = try std.fmt.bufPrint(&buf, "probe-{d}", .{pi});
        const p = hashPair(s);
        try std.testing.expectEqual(splitmix64(p.h1 ^ 0xa0761d6478bd642f) | 1, p.h2);
        try std.testing.expect((p.h2 & 1) == 1);
    }
    try std.testing.expectEqual(@as(usize, 10), bloomPosition(10, 3, 0, 100));
    try std.testing.expectEqual(@as(usize, 13), bloomPosition(10, 3, 1, 100));
    try std.testing.expectEqual(@as(usize, 16), bloomPosition(10, 3, 2, 100));
    try std.testing.expectEqual(@as(usize, 25), bloomPosition(10, 3, 5, 100));
    try std.testing.expectEqual(@as(usize, 861), bloomPosition(5, 7, 1000, 1024));
    try std.testing.expectEqual(@as(usize, 10), bloomPosition(90, 20, 1, 100));
    try std.testing.expectEqual(@as(usize, 30), bloomPosition(90, 20, 2, 100));
    try std.testing.expectEqual(@as(usize, 23), bloomPosition(123, 0, 9, 100));
    try std.testing.expectEqual(@as(usize, 0), bloomPosition(99, 1, 1, 100));
    try std.testing.expectEqual(@as(usize, 0), bloomPosition(12345, 6789, 3, 1));
}

test "exact optimal parameters and false positive values" {
    const ns = [_]usize{ 1000, 500, 2000, 123, 10000 };
    const ps = [_]f64{ 0.01, 0.001, 0.05, 0.2, 0.01 };
    for (ns, ps) |n, p| {
        const nn: f64 = @as(f64, @floatFromInt(n));
        const raw: f64 = -nn * @log(p) / (std.math.ln2 * std.math.ln2);
        const mceil: usize = @as(usize, @intFromFloat(@ceil(raw)));
        const expected: usize = if (mceil < 64) @as(usize, 64) else mceil;
        try std.testing.expectEqual(expected, optimalBits(n, p));
    }
    try std.testing.expectEqual(@as(usize, 9586), optimalBits(1000, 0.01));
    try std.testing.expectEqual(@as(usize, 64), optimalBits(0, 0.01));
    try std.testing.expectEqual(@as(usize, 64), optimalBits(1, 0.5));
    try std.testing.expectEqual(@as(usize, 64), optimalBits(10, 0.9));
    const ms = [_]usize{ 10000, 1000, 1443, 2170, 2886, 3600, 3650, 7200, 100, 100000, 0, 1000, 0 };
    const nsk = [_]usize{ 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0, 0 };
    const eks = [_]usize{ 7, 1, 1, 2, 2, 2, 3, 5, 1, 64, 1, 1, 1 };
    for (ms, nsk, eks) |m, n, ek| {
        try std.testing.expectEqual(ek, optimalK(m, n));
    }
    const mf = [_]usize{ 10000, 1000, 1000, 512, 100, 1024 };
    const kf = [_]usize{ 7, 1, 2, 5, 3, 7 };
    const nf = [_]usize{ 1000, 1000, 500, 100, 10, 200 };
    for (mf, kf, nf) |m, k, n| {
        const mm: f64 = @as(f64, @floatFromInt(m));
        const kk: f64 = @as(f64, @floatFromInt(k));
        const nn2: f64 = @as(f64, @floatFromInt(n));
        const expected2: f64 = std.math.pow(f64, 1.0 - @exp(-kk * nn2 / mm), kk);
        try std.testing.expectApproxEqAbs(expected2, falsePositiveRate(m, k, n), 1e-12);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 0.6321205588285577), falsePositiveRate(1000, 1, 1000), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), falsePositiveRate(1000, 0, 999), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), falsePositiveRate(1000, 7, 0), 1e-12);
    const qin = [_]usize{ 0, 1, 8, 9, 120, 121, 1000, 100000, 10000000 };
    const qexp = [_]u8{ 4, 5, 5, 6, 8, 9, 11, 18, 24 };
    for (qin, qexp) |v, e| {
        try std.testing.expectEqual(e, quotientBitsFor(v));
    }
}

test "exact bit operations rank select and index blocks" {
    const gpa = std.testing.allocator;
    var words = [_]u64{ 0, 0, 0 };
    words[2] = 0;
    bitSet(words[0..], 0);
    bitSet(words[0..], 63);
    bitSet(words[0..], 64);
    bitSet(words[0..], 65);
    bitSet(words[0..], 127);
    try std.testing.expectEqual(@as(u64, 1) | (@as(u64, 1) << 63), words[0]);
    try std.testing.expectEqual(@as(u64, 3) | (@as(u64, 1) << 63), words[1]);
    try std.testing.expectEqual(@as(u64, 0), words[2]);
    try std.testing.expect(bitGet(words[0..], 63) and bitGet(words[0..], 64) and !bitGet(words[0..], 62));
    bitClear(words[0..], 63);
    try std.testing.expectEqual(@as(u64, 1), words[0]);
    bitClear(words[0..], 0);
    try std.testing.expectEqual(@as(u64, 0), words[0]);
    bitSet(words[0..], 138);
    try std.testing.expectEqual(@as(u64, 1) << 10, words[2]);
    try std.testing.expect(bitGet(words[0..], 138) and !bitGet(words[0..], 137));
    const pat = [_]u64{ 0b1010, (@as(u64, 1) << 63) | 1, 0 };
    const s = pat[0..];
    try std.testing.expectEqual(@as(usize, 0), rank1(s, 0));
    try std.testing.expectEqual(@as(usize, 0), rank1(s, 1));
    try std.testing.expectEqual(@as(usize, 1), rank1(s, 2));
    try std.testing.expectEqual(@as(usize, 1), rank1(s, 3));
    try std.testing.expectEqual(@as(usize, 2), rank1(s, 4));
    try std.testing.expectEqual(@as(usize, 2), rank1(s, 64));
    try std.testing.expectEqual(@as(usize, 3), rank1(s, 65));
    try std.testing.expectEqual(@as(usize, 3), rank1(s, 127));
    try std.testing.expectEqual(@as(usize, 4), rank1(s, 128));
    try std.testing.expectEqual(@as(usize, 4), rank1(s, 192));
    try std.testing.expectEqual(@as(usize, 4), rank1(s, 9999));
    try std.testing.expectEqual(@as(usize, 1), select1(s, 0));
    try std.testing.expectEqual(@as(usize, 3), select1(s, 1));
    try std.testing.expectEqual(@as(usize, 64), select1(s, 2));
    try std.testing.expectEqual(@as(usize, 127), select1(s, 3));
    try std.testing.expectEqual(@as(usize, 192), select1(s, 4));
    var kk: usize = 0;
    while (kk < 4) : (kk += 1) {
        const pos = select1(s, kk);
        try std.testing.expect(bitGet(s, pos));
        try std.testing.expectEqual(kk, rank1(s, pos));
        try std.testing.expectEqual(kk + 1, rank1(s, pos + 1));
    }
    const w2 = [_]u64{ 0xff, @as(u64, 1) << 63, 0b1010, ~@as(u64, 0) };
    var idx = try RankSelectIndex.init(gpa, w2[0..]);
    defer idx.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), idx.blocks[0]);
    try std.testing.expectEqual(@as(usize, 8), idx.blocks[1]);
    try std.testing.expectEqual(@as(usize, 9), idx.blocks[2]);
    try std.testing.expectEqual(@as(usize, 11), idx.blocks[3]);
    try std.testing.expectEqual(@as(usize, 75), idx.blocks[4]);
    try std.testing.expectEqual(@as(usize, 8), idx.rank(63));
    try std.testing.expectEqual(@as(usize, 8), idx.rank(65));
    try std.testing.expectEqual(@as(usize, 8), idx.rank(127));
    try std.testing.expectEqual(@as(usize, 9), idx.rank(129));
    try std.testing.expectEqual(@as(usize, 10), idx.rank(130));
    try std.testing.expectEqual(@as(usize, 10), idx.rank(131));
    try std.testing.expectEqual(@as(usize, 11), idx.rank(132));
    try std.testing.expectEqual(@as(usize, 0), idx.select(0));
    try std.testing.expectEqual(@as(usize, 127), idx.select(8));
    try std.testing.expectEqual(@as(usize, 129), idx.select(9));
    try std.testing.expectEqual(@as(usize, 131), idx.select(10));
    try std.testing.expectEqual(@as(usize, 192), idx.select(11));
    try std.testing.expectEqual(@as(usize, 255), idx.select(74));
    try std.testing.expectEqual(@as(usize, 256), idx.select(75));
    try std.testing.expectEqual(@as(usize, 256), idx.select(1000));
}

test "bloom exact positions estimator and counting saturation" {
    const gpa = std.testing.allocator;
    var bf = try BloomFilter.init(gpa, 100, 3);
    defer bf.deinit(gpa);
    bf.addHash(10, 7);
    try std.testing.expectEqual(@as(usize, 3), bf.setBitCount());
    try std.testing.expect(bitGet(bf.words, 10) and bitGet(bf.words, 17) and bitGet(bf.words, 24));
    try std.testing.expect(!bitGet(bf.words, 11) and !bitGet(bf.words, 16) and !bitGet(bf.words, 18) and !bitGet(bf.words, 25));
    try std.testing.expectEqual(@as(usize, 1), bf.inserted);
    bf.addHash(10, 7);
    try std.testing.expectEqual(@as(usize, 3), bf.setBitCount());
    try std.testing.expectEqual(@as(usize, 2), bf.inserted);
    bf.addHash(90, 20);
    try std.testing.expectEqual(@as(usize, 5), bf.setBitCount());
    try std.testing.expect(bitGet(bf.words, 90) and bitGet(bf.words, 30));
    try std.testing.expect(bf.containsHash(90, 20) and bf.containsHash(10, 7));
    try std.testing.expect(!bf.containsHash(11, 7));
    try std.testing.expect(!bf.containsHash(10, 8));
    try std.testing.expect(!bf.containsHash(90, 21));
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), bf.fillRatio(), 1e-12);
    const expected_est: f64 = -(100.0 / 3.0) * @log(1.0 - 5.0 / 100.0);
    try std.testing.expectApproxEqAbs(expected_est, bf.estimatedInserted(), 1e-12);
    const expected_fp: f64 = std.math.pow(f64, 1.0 - @exp(-3.0 * 3.0 / 100.0), 3.0);
    try std.testing.expectApproxEqAbs(expected_fp, bf.falsePositiveEstimate(), 1e-12);
    bf.clear();
    try std.testing.expectEqual(@as(usize, 0), bf.setBitCount());
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), bf.estimatedInserted(), 1e-12);
    try std.testing.expect(!bf.containsHash(10, 7));
    var bf2 = try BloomFilter.init(gpa, 64, 1);
    defer bf2.deinit(gpa);
    var i: usize = 0;
    while (i < 64) : (i += 1) {
        bf2.addHash(@as(u64, @intCast(i)), 1);
    }
    try std.testing.expectEqual(@as(usize, 64), bf2.setBitCount());
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), bf2.fillRatio(), 1e-12);
    try std.testing.expect(bf2.estimatedInserted() == std.math.inf(f64));
    try std.testing.expect(bf2.containsHash(200, 999));
    var cb = try CountingBloom.init(gpa, 100, 3);
    defer cb.deinit(gpa);
    cb.addHash(10, 7);
    try std.testing.expectEqual(@as(u8, 1), cb.counters[10]);
    try std.testing.expectEqual(@as(u8, 1), cb.counters[17]);
    try std.testing.expectEqual(@as(u8, 1), cb.counters[24]);
    try std.testing.expectEqual(@as(u8, 0), cb.counters[11]);
    cb.addHash(90, 20);
    try std.testing.expectEqual(@as(u8, 2), cb.counters[10]);
    try std.testing.expectEqual(@as(u8, 1), cb.counters[90]);
    try std.testing.expectEqual(@as(u8, 1), cb.counters[30]);
    try std.testing.expectEqual(@as(usize, 2), cb.inserted);
    cb.removeHash(10, 7);
    try std.testing.expectEqual(@as(u8, 1), cb.counters[10]);
    try std.testing.expectEqual(@as(u8, 0), cb.counters[17]);
    try std.testing.expectEqual(@as(u8, 0), cb.counters[24]);
    try std.testing.expect(!cb.containsHash(10, 7));
    try std.testing.expect(cb.containsHash(90, 20));
    try std.testing.expectEqual(@as(usize, 1), cb.inserted);
    cb.removeHash(90, 20);
    try std.testing.expectEqual(@as(u8, 0), cb.counters[10]);
    try std.testing.expectEqual(@as(u8, 0), cb.counters[90]);
    try std.testing.expectEqual(@as(usize, 0), cb.inserted);
    cb.removeHash(90, 20);
    try std.testing.expectEqual(@as(u8, 0), cb.counters[90]);
    try std.testing.expectEqual(@as(usize, 0), cb.inserted);
    var cb2 = try CountingBloom.init(gpa, 100, 1);
    defer cb2.deinit(gpa);
    var j: usize = 0;
    while (j < 300) : (j += 1) {
        cb2.addHash(5, 99);
    }
    try std.testing.expectEqual(@as(u8, 255), cb2.counters[5]);
    try std.testing.expectEqual(@as(usize, 300), cb2.inserted);
    try std.testing.expect(cb2.containsHash(5, 99));
    cb2.removeHash(5, 99);
    try std.testing.expectEqual(@as(u8, 254), cb2.counters[5]);
}

test "quotient exact split ordering runs and tombstones" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.InvalidSize, QuotientFilter.init(gpa, 25, 16));
    try std.testing.expectError(error.InvalidSize, QuotientFilter.init(gpa, 8, 33));
    var qf = try QuotientFilter.init(gpa, 4, 8);
    defer qf.deinit(gpa);
    var s = qf.split((@as(u64, 1) << 60) | 0xAB);
    try std.testing.expectEqual(@as(usize, 1), s.quotient);
    try std.testing.expectEqual(@as(u64, 0xAB), s.remainder);
    s = qf.split(@as(u64, 15) << 60);
    try std.testing.expectEqual(@as(usize, 15), s.quotient);
    try std.testing.expectEqual(@as(u64, 0), s.remainder);
    s = qf.split((@as(u64, 3) << 60) | (@as(u64, 0xFF) << 8));
    try std.testing.expectEqual(@as(usize, 3), s.quotient);
    try std.testing.expectEqual(@as(u64, 0), s.remainder);
    s = qf.split(0);
    try std.testing.expectEqual(@as(usize, 0), s.quotient);
    try std.testing.expectEqual(@as(u64, 0), s.remainder);
    {
        var q0 = try QuotientFilter.init(gpa, 4, 0);
        defer q0.deinit(gpa);
        const s0 = q0.split((@as(u64, 7) << 60) | 0xFFFF);
        try std.testing.expectEqual(@as(usize, 7), s0.quotient);
        try std.testing.expectEqual(@as(u64, 0), s0.remainder);
        try q0.insertHash((@as(u64, 7) << 60) | 0xFFFF);
        try std.testing.expect(q0.containsHash((@as(u64, 7) << 60) | 0x1234));
        try std.testing.expect(!q0.containsHash((@as(u64, 8) << 60) | 0xFFFF));
    }
    {
        var q32 = try QuotientFilter.init(gpa, 4, 32);
        defer q32.deinit(gpa);
        const s32 = q32.split((@as(u64, 1) << 60) | 0xDEADBEEF);
        try std.testing.expectEqual(@as(usize, 1), s32.quotient);
        try std.testing.expectEqual(@as(u64, 0xDEADBEEF), s32.remainder);
        try q32.insertHash((@as(u64, 1) << 60) | 0xDEADBEEF);
        try std.testing.expect(q32.containsHash((@as(u64, 1) << 60) | 0xDEADBEEF));
        try std.testing.expect(!q32.containsHash((@as(u64, 1) << 60) | 0xDEADBEEE));
    }
    var qf2 = try QuotientFilter.init(gpa, 8, 16);
    defer qf2.deinit(gpa);
    try qf2.insertHash((@as(u64, 10) << 56) | 30);
    try qf2.insertHash((@as(u64, 10) << 56) | 10);
    try qf2.insertHash((@as(u64, 20) << 56) | 1);
    try qf2.insertHash((@as(u64, 10) << 56) | 20);
    try qf2.insertHash((@as(u64, 5) << 56) | 99);
    try std.testing.expectEqual(@as(usize, 5), qf2.used);
    try std.testing.expectEqual(@as(usize, 5), qf2.active);
    const exp_q = [_]u32{ 5, 10, 10, 10, 20 };
    const exp_r = [_]u64{ 99, 10, 20, 30, 1 };
    var idx2: usize = 0;
    while (idx2 < 5) : (idx2 += 1) {
        try std.testing.expectEqual(exp_q[idx2], qf2.slots[idx2].quotient);
        try std.testing.expectEqual(exp_r[idx2], qf2.slots[idx2].remainder);
        try std.testing.expect(!qf2.slots[idx2].deleted);
    }
    const rr = qf2.runRange(10).?;
    try std.testing.expectEqual(@as(usize, 1), rr.start);
    try std.testing.expectEqual(@as(usize, 3), rr.end);
    const r5 = qf2.runRange(5).?;
    try std.testing.expectEqual(@as(usize, 0), r5.start);
    try std.testing.expectEqual(@as(usize, 0), r5.end);
    const r20 = qf2.runRange(20).?;
    try std.testing.expectEqual(@as(usize, 4), r20.start);
    try std.testing.expectEqual(@as(usize, 4), r20.end);
    try std.testing.expect(qf2.runRange(6) == null);
    try std.testing.expect(qf2.runRange(256) == null);
    try std.testing.expectEqual(@as(usize, 0), qf2.rankOccupied(0));
    try std.testing.expectEqual(@as(usize, 0), qf2.rankOccupied(5));
    try std.testing.expectEqual(@as(usize, 1), qf2.rankOccupied(6));
    try std.testing.expectEqual(@as(usize, 1), qf2.rankOccupied(10));
    try std.testing.expectEqual(@as(usize, 2), qf2.rankOccupied(11));
    try std.testing.expectEqual(@as(usize, 2), qf2.rankOccupied(20));
    try std.testing.expectEqual(@as(usize, 3), qf2.rankOccupied(21));
    try std.testing.expectEqual(@as(usize, 3), qf2.rankOccupied(256));
    try std.testing.expectEqual(@as(usize, 0), qf2.selectRunEnd(0));
    try std.testing.expectEqual(@as(usize, 3), qf2.selectRunEnd(1));
    try std.testing.expectEqual(@as(usize, 4), qf2.selectRunEnd(2));
    try std.testing.expectEqual(@as(usize, 256), qf2.selectRunEnd(3));
    try std.testing.expect(qf2.containsHash((@as(u64, 10) << 56) | 20));
    try std.testing.expect(!qf2.containsHash((@as(u64, 10) << 56) | 15));
    try std.testing.expect(!qf2.containsHash((@as(u64, 6) << 56) | 10));
    try std.testing.expectApproxEqAbs(@as(f64, 5.0 / 256.0), qf2.loadFactor(), 1e-12);
    try qf2.insertHash((@as(u64, 10) << 56) | 10);
    try std.testing.expectEqual(@as(usize, 6), qf2.used);
    try std.testing.expectEqual(@as(u64, 10), qf2.slots[1].remainder);
    try std.testing.expectEqual(@as(u64, 10), qf2.slots[2].remainder);
    try std.testing.expectEqual(@as(u64, 20), qf2.slots[3].remainder);
    const rr2 = qf2.runRange(10).?;
    try std.testing.expectEqual(@as(usize, 1), rr2.start);
    try std.testing.expectEqual(@as(usize, 4), rr2.end);
    try std.testing.expect(qf2.removeHash((@as(u64, 10) << 56) | 10));
    try std.testing.expect(qf2.slots[1].deleted);
    try std.testing.expect(!qf2.slots[2].deleted);
    try std.testing.expectEqual(@as(usize, 5), qf2.active);
    try std.testing.expect(qf2.containsHash((@as(u64, 10) << 56) | 10));
    try std.testing.expect(qf2.removeHash((@as(u64, 10) << 56) | 10));
    try std.testing.expect(!qf2.containsHash((@as(u64, 10) << 56) | 10));
    try std.testing.expect(!qf2.removeHash((@as(u64, 10) << 56) | 10));
    try std.testing.expectEqual(@as(usize, 4), qf2.active);
    try std.testing.expectEqual(@as(usize, 6), qf2.used);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0 / 256.0), qf2.loadFactor(), 1e-12);
    qf2.compact();
    try std.testing.expectEqual(@as(usize, 4), qf2.used);
    try std.testing.expectEqual(@as(usize, 4), qf2.active);
    const exp_q2 = [_]u32{ 5, 10, 10, 20 };
    const exp_r2 = [_]u64{ 99, 20, 30, 1 };
    var idx3: usize = 0;
    while (idx3 < 4) : (idx3 += 1) {
        try std.testing.expectEqual(exp_q2[idx3], qf2.slots[idx3].quotient);
        try std.testing.expectEqual(exp_r2[idx3], qf2.slots[idx3].remainder);
        try std.testing.expect(!qf2.slots[idx3].deleted);
    }
    const rr3 = qf2.runRange(10).?;
    try std.testing.expectEqual(@as(usize, 1), rr3.start);
    try std.testing.expectEqual(@as(usize, 2), rr3.end);
    try std.testing.expectEqual(@as(usize, 2), qf2.selectRunEnd(1));
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 / 256.0), qf2.loadFactor(), 1e-12);
}

test "bloom empty single-bit and invalid sizes" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.InvalidSize, BloomFilter.init(gpa, 64, 0));
    var bf = try BloomFilter.init(gpa, 64, 1);
    defer bf.deinit(gpa);
    try std.testing.expect(!bf.containsHash(0, 0) and bf.setBitCount() == 0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), bf.estimatedInserted(), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), bf.falsePositiveEstimate(), 1e-12);
    bf.addHash(0, 0);
    try std.testing.expectEqual(@as(usize, 1), bf.setBitCount());
    try std.testing.expect(bf.containsHash(0, 0) and !bf.containsHash(1, 0));
    bf.addHash(63, 5);
    try std.testing.expectEqual(@as(usize, 2), bf.setBitCount());
    try std.testing.expect(bitGet(bf.words, 63) and !bitGet(bf.words, 62));
    bf.clear();
    try std.testing.expect(bf.setBitCount() == 0 and bf.inserted == 0 and !bf.containsHash(0, 0));
}

test "quotient empty filter metadata edges" {
    const gpa = std.testing.allocator;
    var qf = try QuotientFilter.init(gpa, 4, 8);
    defer qf.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 16), qf.capacity);
    try std.testing.expect(qf.used == 0 and qf.active == 0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), qf.loadFactor(), 1e-12);
    try std.testing.expect(!qf.containsHash(0) and !qf.removeHash(0));
    try std.testing.expect(qf.runRange(0) == null);
    try std.testing.expectEqual(@as(usize, 0), qf.rankOccupied(16));
    try std.testing.expectEqual(@as(usize, 64), qf.selectRunEnd(0));
    try qf.insertHash((@as(u64, 2) << 60) | 5);
    try std.testing.expect(qf.containsHash((@as(u64, 2) << 60) | 5) and !qf.containsHash((@as(u64, 2) << 60) | 6));
    const rr = qf.runRange(2).?;
    try std.testing.expect(rr.start == 0 and rr.end == 0);
    try std.testing.expect(qf.rankOccupied(3) == 1 and qf.selectRunEnd(0) == 0);
}

test "counting bloom absent remove and hash distinctness" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.InvalidSize, CountingBloom.init(gpa, 128, 0));
    var cb = try CountingBloom.init(gpa, 128, 3);
    defer cb.deinit(gpa);
    cb.removeHash(10, 7);
    try std.testing.expect(cb.inserted == 0 and cb.counters[10] == 0 and !cb.containsHash(10, 7));
    cb.add("same");
    cb.add("same");
    try std.testing.expect(cb.inserted == 2 and cb.contains("same"));
    cb.remove("same");
    try std.testing.expect(cb.contains("same"));
    try std.testing.expect(hash64("same") != hash64("diff") and hashPair("").h1 != hashPair("a").h1);
    try std.testing.expect(bloomPosition(63, 1, 1, 64) == 0 and bloomPosition(63, 1, 0, 64) == 63);
}

test "rank select empty and single word edges" {
    const gpa = std.testing.allocator;
    const empty = [_]u64{};
    var idx = try RankSelectIndex.init(gpa, empty[0..]);
    defer idx.deinit(gpa);
    try std.testing.expect(idx.total() == 0 and idx.rank(0) == 0 and idx.rank(100) == 0);
    try std.testing.expect(idx.select(0) == 0 and select1(empty[0..], 0) == 0 and rank1(empty[0..], 0) == 0);
    const one = [_]u64{0};
    var idx1 = try RankSelectIndex.init(gpa, one[0..]);
    defer idx1.deinit(gpa);
    try std.testing.expect(idx1.total() == 0 and idx1.select(0) == 64 and idx1.rank(64) == 0);
    const full = [_]u64{~@as(u64, 0)};
    var idx2 = try RankSelectIndex.init(gpa, full[0..]);
    defer idx2.deinit(gpa);
    try std.testing.expect(idx2.total() == 64 and idx2.select(63) == 63);
    try std.testing.expect(idx2.rank(64) == 64 and idx2.rank(32) == 32);
}
