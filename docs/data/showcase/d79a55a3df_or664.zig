//! TOPIC: [information and coding theory] Roaring Bitmap 16-bit container hybrid
const std = @import("std");

pub const Run = struct { start: u16, len: u32 };

pub const Kind = enum { array, bitset, run };

pub const Container = struct {
    kind: Kind,
    array: []u16 = &.{},
    bits: []u64 = &.{},
    runs: []Run = &.{},
};
const Op = enum { and_op, or_op, xor_op, and_not };
const ARRAY_MAX: usize = 4096;
const WORDS: usize = 1024;

fn newContainer(gpa: std.mem.Allocator, kind: Kind) !*Container {
    const c = try gpa.create(Container);
    c.* = .{ .kind = kind };
    return c;
}
fn deinitContainer(gpa: std.mem.Allocator, c: *Container) void {
    switch (c.kind) {
        .array => if (c.array.len > 0) gpa.free(c.array),
        .bitset => if (c.bits.len > 0) gpa.free(c.bits),
        .run => if (c.runs.len > 0) gpa.free(c.runs),
    }
    gpa.destroy(c);
}
fn cardOf(c: *const Container) u64 {
    var s: u64 = 0;
    switch (c.kind) {
        .array => s = @as(u64, @intCast(c.array.len)),
        .bitset => for (c.bits) |w| {
            s += @as(u64, @intCast(@popCount(w)));
        },
        .run => for (c.runs) |r| {
            s += @as(u64, r.len);
        },
    }
    return s;
}
fn containsC(c: *const Container, v: u16) bool {
    switch (c.kind) {
        .array => {
            var lo: usize = 0;
            var hi: usize = c.array.len;
            while (lo < hi) {
                const mid: usize = (lo + hi) / 2;
                if (c.array[mid] < v) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo < c.array.len and c.array[lo] == v;
        },
        .bitset => {
            const w: usize = @as(usize, v) / 64;
            const b: u6 = @as(u6, @intCast(@as(usize, v) % 64));
            return (c.bits[w] >> b) & 1 == 1;
        },
        .run => {
            var lo: usize = 0;
            var hi: usize = c.runs.len;
            while (lo < hi) {
                const mid: usize = (lo + hi) / 2;
                if (@as(u32, c.runs[mid].start) <= @as(u32, v)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (lo == 0) return false;
            const r = c.runs[lo - 1];
            const off: u32 = @as(u32, v) - @as(u32, r.start);
            return off < r.len;
        },
    }
}
const CIter = struct {
    c: *const Container,
    a_idx: usize = 0,
    w_idx: usize = 0,
    w_rem: u64 = 0,
    r_idx: usize = 0,
    r_off: u32 = 0,
    pub fn next(self: *CIter) ?u16 {
        switch (self.c.kind) {
            .array => {
                if (self.a_idx >= self.c.array.len) return null;
                const v = self.c.array[self.a_idx];
                self.a_idx += 1;
                return v;
            },
            .bitset => {
                while (true) {
                    if (self.w_rem == 0) {
                        if (self.w_idx >= self.c.bits.len) return null;
                        self.w_rem = self.c.bits[self.w_idx];
                        if (self.w_rem == 0) {
                            self.w_idx += 1;
                            continue;
                        }
                    }
                    const tz: u32 = @as(u32, @intCast(@ctz(self.w_rem)));
                    const bit: u32 = @as(u32, @intCast(self.w_idx * 64)) + tz;
                    self.w_rem &= self.w_rem - 1;
                    if (self.w_rem == 0) self.w_idx += 1;
                    return @as(u16, @intCast(bit));
                }
            },
            .run => {
                while (self.r_idx < self.c.runs.len) {
                    const r = self.c.runs[self.r_idx];
                    if (self.r_off < r.len) {
                        const v: u32 = @as(u32, r.start) + self.r_off;
                        self.r_off += 1;
                        if (self.r_off == r.len) {
                            self.r_idx += 1;
                            self.r_off = 0;
                        }
                        return @as(u16, @intCast(v));
                    }
                    self.r_idx += 1;
                    self.r_off = 0;
                }
                return null;
            },
        }
    }
};
fn countRunsArray(a: []const u16) usize {
    if (a.len == 0) return 0;
    var n: usize = 1;
    var i: usize = 1;
    while (i < a.len) : (i += 1) {
        if (@as(u32, a[i]) != @as(u32, a[i - 1]) + 1) n += 1;
    }
    return n;
}
fn countRunsBits(bits: []const u64) usize {
    var n: usize = 0;
    var prev: bool = false;
    var v: u32 = 0;
    while (v < 65536) : (v += 1) {
        const w: usize = @as(usize, @intCast(v)) / 64;
        const b: u6 = @as(u6, @intCast(@as(usize, @intCast(v)) % 64));
        const cur: bool = (bits[w] >> b) & 1 == 1;
        if (cur and !prev) n += 1;
        prev = cur;
    }
    return n;
}
fn toBitset(gpa: std.mem.Allocator, c: *const Container) ![]u64 {
    const bits = try gpa.alloc(u64, WORDS);
    for (bits) |*w| w.* = 0;
    var it = CIter{ .c = c };
    while (it.next()) |v| {
        const w: usize = @as(usize, v) / 64;
        const b: u6 = @as(u6, @intCast(@as(usize, v) % 64));
        bits[w] |= @as(u64, 1) << b;
    }
    return bits;
}
fn runsFromArray(gpa: std.mem.Allocator, a: []const u16) ![]Run {
    var list: std.ArrayList(Run) = .empty;
    defer list.deinit(gpa);
    var i: usize = 0;
    while (i < a.len) {
        var j: usize = i + 1;
        while (j < a.len and @as(u32, a[j]) == @as(u32, a[j - 1]) + 1) j += 1;
        try list.append(gpa, .{ .start = a[i], .len = @as(u32, @intCast(j - i)) });
        i = j;
    }
    return list.toOwnedSlice(gpa);
}
fn runsFromBits(gpa: std.mem.Allocator, bits: []const u64) ![]Run {
    var list: std.ArrayList(Run) = .empty;
    defer list.deinit(gpa);
    var v: u32 = 0;
    while (v < 65536) {
        const w: usize = @as(usize, @intCast(v)) / 64;
        const b: u6 = @as(u6, @intCast(@as(usize, @intCast(v)) % 64));
        if ((bits[w] >> b) & 1 == 0) {
            v += 1;
            continue;
        }
        const start: u32 = v;
        while (v < 65536) {
            const ww: usize = @as(usize, @intCast(v)) / 64;
            const bb: u6 = @as(u6, @intCast(@as(usize, @intCast(v)) % 64));
            if ((bits[ww] >> bb) & 1 == 0) break;
            v += 1;
        }
        try list.append(gpa, .{ .start = @as(u16, @intCast(start)), .len = v - start });
    }
    return list.toOwnedSlice(gpa);
}
fn fromArrayOwned(gpa: std.mem.Allocator, a: []u16) !*Container {
    if (a.len == 0) {
        if (a.len == 0) gpa.free(a);
        return newContainer(gpa, .array);
    }
    if (a.len <= ARRAY_MAX) {
        const c = try newContainer(gpa, .array);
        c.array = a;
        return c;
    }
    const rc: usize = countRunsArray(a);
    if (rc <= a.len / 8) {
        const runs = try runsFromArray(gpa, a);
        gpa.free(a);
        const c = try newContainer(gpa, .run);
        c.runs = runs;
        return c;
    }
    const tmp = Container{ .kind = .array, .array = a };
    const bits = try toBitset(gpa, &tmp);
    gpa.free(a);
    const c = try newContainer(gpa, .bitset);
    c.bits = bits;
    return c;
}
fn fromBitsOwned(gpa: std.mem.Allocator, bits: []u64) !*Container {
    var card: u64 = 0;
    for (bits) |w| {
        card += @as(u64, @intCast(@popCount(w)));
    }
    if (card == 0) {
        gpa.free(bits);
        return newContainer(gpa, .array);
    }
    if (card <= ARRAY_MAX) {
        const arr = try gpa.alloc(u16, @as(usize, @intCast(card)));
        var idx: usize = 0;
        var v: u32 = 0;
        while (v < 65536) : (v += 1) {
            const w: usize = @as(usize, @intCast(v)) / 64;
            const b: u6 = @as(u6, @intCast(@as(usize, @intCast(v)) % 64));
            if ((bits[w] >> b) & 1 == 1) {
                arr[idx] = @as(u16, @intCast(v));
                idx += 1;
            }
        }
        gpa.free(bits);
        const c = try newContainer(gpa, .array);
        c.array = arr;
        return c;
    }
    const rc: usize = countRunsBits(bits);
    if (rc <= @as(usize, @intCast(card)) / 8) {
        const runs = try runsFromBits(gpa, bits);
        gpa.free(bits);
        const c = try newContainer(gpa, .run);
        c.runs = runs;
        return c;
    }
    const c = try newContainer(gpa, .bitset);
    c.bits = bits;
    return c;
}
fn fromRunsOwned(gpa: std.mem.Allocator, runs: []Run) !*Container {
    var card: u64 = 0;
    for (runs) |r| {
        card += @as(u64, r.len);
    }
    if (card == 0) {
        if (runs.len > 0) gpa.free(runs);
        return newContainer(gpa, .array);
    }
    if (card <= ARRAY_MAX) {
        const arr = try gpa.alloc(u16, @as(usize, @intCast(card)));
        var idx: usize = 0;
        for (runs) |r| {
            var k: u32 = 0;
            while (k < r.len) : (k += 1) {
                arr[idx] = @as(u16, @intCast(@as(u32, r.start) + k));
                idx += 1;
            }
        }
        if (runs.len > 0) gpa.free(runs);
        const c = try newContainer(gpa, .array);
        c.array = arr;
        return c;
    }
    if (runs.len > @as(usize, @intCast(card)) / 8) {
        const tmp = Container{ .kind = .run, .runs = runs };
        const bits = try toBitset(gpa, &tmp);
        if (runs.len > 0) gpa.free(runs);
        const c = try newContainer(gpa, .bitset);
        c.bits = bits;
        return c;
    }
    const c = try newContainer(gpa, .run);
    c.runs = runs;
    return c;
}
fn applyOp(op: Op, a: bool, b: bool) bool {
    return switch (op) {
        .and_op => a and b,
        .or_op => a or b,
        .xor_op => a != b,
        .and_not => a and !b,
    };
}
fn arrayOp(gpa: std.mem.Allocator, a: []const u16, b: []const u16, op: Op) !*Container {
    const cap: usize = a.len + b.len;
    const buf = try gpa.alloc(u16, @max(cap, 1));
    var n: usize = 0;
    var i: usize = 0;
    var j: usize = 0;
    while (i < a.len and j < b.len) {
        if (a[i] == b[j]) {
            if (applyOp(op, true, true)) {
                buf[n] = a[i];
                n += 1;
            }
            i += 1;
            j += 1;
        } else if (a[i] < b[j]) {
            if (applyOp(op, true, false)) {
                buf[n] = a[i];
                n += 1;
            }
            i += 1;
        } else {
            if (applyOp(op, false, true)) {
                buf[n] = b[j];
                n += 1;
            }
            j += 1;
        }
    }
    while (i < a.len) {
        if (applyOp(op, true, false)) {
            buf[n] = a[i];
            n += 1;
        }
        i += 1;
    }
    while (j < b.len) {
        if (applyOp(op, false, true)) {
            buf[n] = b[j];
            n += 1;
        }
        j += 1;
    }
    const shrunk = try gpa.realloc(buf, n);
    return fromArrayOwned(gpa, shrunk);
}
fn runOp(gpa: std.mem.Allocator, a: []const Run, b: []const Run, op: Op) !*Container {
    var list: std.ArrayList(Run) = .empty;
    defer list.deinit(gpa);
    if (op == .and_op) {
        var i: usize = 0;
        var j: usize = 0;
        while (i < a.len and j < b.len) {
            const a0: u32 = a[i].start;
            const a1: u32 = a0 + a[i].len;
            const b0: u32 = b[j].start;
            const b1: u32 = b0 + b[j].len;
            const s: u32 = @max(a0, b0);
            const e: u32 = @min(a1, b1);
            if (s < e) try list.append(gpa, .{ .start = @as(u16, @intCast(s)), .len = e - s });
            if (a1 < b1) {
                i += 1;
            } else {
                j += 1;
            }
        }
    } else {
        var i: usize = 0;
        var j: usize = 0;
        var cur_s: u32 = 0;
        var cur_e: u32 = 0;
        var has: bool = false;
        while (i < a.len or j < b.len) {
            var s: u32 = 0;
            var e: u32 = 0;
            if (j >= b.len or (i < a.len and a[i].start < b[j].start)) {
                s = a[i].start;
                e = s + a[i].len;
                i += 1;
            } else {
                s = b[j].start;
                e = s + b[j].len;
                j += 1;
            }
            if (!has) {
                cur_s = s;
                cur_e = e;
                has = true;
            } else if (s <= cur_e) {
                cur_e = @max(cur_e, e);
            } else {
                try list.append(gpa, .{ .start = @as(u16, @intCast(cur_s)), .len = cur_e - cur_s });
                cur_s = s;
                cur_e = e;
            }
        }
        if (has) try list.append(gpa, .{ .start = @as(u16, @intCast(cur_s)), .len = cur_e - cur_s });
    }
    return fromRunsOwned(gpa, try list.toOwnedSlice(gpa));
}
fn binaryContainer(gpa: std.mem.Allocator, a: *const Container, b: *const Container, op: Op) !*Container {
    if (a.kind == .array and b.kind == .array) return arrayOp(gpa, a.array, b.array, op);
    if (a.kind == .bitset and b.kind == .bitset) {
        const bits = try gpa.alloc(u64, WORDS);
        var i: usize = 0;
        while (i < WORDS) : (i += 1) {
            bits[i] = switch (op) {
                .and_op => a.bits[i] & b.bits[i],
                .or_op => a.bits[i] | b.bits[i],
                .xor_op => a.bits[i] ^ b.bits[i],
                .and_not => a.bits[i] & ~b.bits[i],
            };
        }
        return fromBitsOwned(gpa, bits);
    }
    if (a.kind == .run and b.kind == .run and (op == .and_op or op == .or_op)) return runOp(gpa, a.runs, b.runs, op);
    const ba = try toBitset(gpa, a);
    defer gpa.free(ba);
    const bb = try toBitset(gpa, b);
    defer gpa.free(bb);
    const bits = try gpa.alloc(u64, WORDS);
    var i: usize = 0;
    while (i < WORDS) : (i += 1) {
        bits[i] = switch (op) {
            .and_op => ba[i] & bb[i],
            .or_op => ba[i] | bb[i],
            .xor_op => ba[i] ^ bb[i],
            .and_not => ba[i] & ~bb[i],
        };
    }
    return fromBitsOwned(gpa, bits);
}
fn containerAdd(gpa: std.mem.Allocator, c: *Container, v: u16) !void {
    if (containsC(c, v)) return;
    switch (c.kind) {
        .array => {
            if (c.array.len < ARRAY_MAX) {
                const arr = try gpa.alloc(u16, c.array.len + 1);
                var pos: usize = 0;
                while (pos < c.array.len and c.array[pos] < v) : (pos += 1) {}
                var i: usize = 0;
                while (i < pos) : (i += 1) {
                    arr[i] = c.array[i];
                }
                arr[pos] = v;
                i = pos;
                while (i < c.array.len) : (i += 1) {
                    arr[i + 1] = c.array[i];
                }
                if (c.array.len > 0) gpa.free(c.array);
                c.array = arr;
            } else {
                const bits = try toBitset(gpa, c);
                if (c.array.len > 0) gpa.free(c.array);
                c.array = &.{};
                const w: usize = @as(usize, v) / 64;
                const b: u6 = @as(u6, @intCast(@as(usize, v) % 64));
                bits[w] |= @as(u64, 1) << b;
                const nc = try fromBitsOwned(gpa, bits);
                c.kind = nc.kind;
                c.array = nc.array;
                c.bits = nc.bits;
                c.runs = nc.runs;
                gpa.destroy(nc);
            }
        },
        .bitset => {
            const w: usize = @as(usize, v) / 64;
            const b: u6 = @as(u6, @intCast(@as(usize, v) % 64));
            c.bits[w] |= @as(u64, 1) << b;
        },
        .run => {
            var list: std.ArrayList(Run) = .empty;
            defer list.deinit(gpa);
            var inserted: bool = false;
            for (c.runs) |r| {
                if (!inserted and v < r.start) {
                    try list.append(gpa, .{ .start = v, .len = 1 });
                    inserted = true;
                }
                try list.append(gpa, r);
            }
            if (!inserted) try list.append(gpa, .{ .start = v, .len = 1 });
            // merge adjacent created by left-extension followed by next run if needed
            var merged: std.ArrayList(Run) = .empty;
            defer merged.deinit(gpa);
            for (list.items) |r| {
                if (merged.items.len > 0) {
                    const last = merged.items[merged.items.len - 1];
                    if (@as(u32, last.start) + last.len == @as(u32, r.start)) {
                        merged.items[merged.items.len - 1] = .{ .start = last.start, .len = last.len + r.len };
                        continue;
                    }
                }
                try merged.append(gpa, r);
            }
            const owned = try merged.toOwnedSlice(gpa);
            if (c.runs.len > 0) gpa.free(c.runs);
            c.runs = owned;
        },
    }
}
fn rankC(c: *const Container, v: u16) u64 {
    var s: u64 = 0;
    switch (c.kind) {
        .array => for (c.array) |x| {
            if (x <= v) s += 1;
        },
        .bitset => {
            var i: usize = 0;
            while (i < WORDS) : (i += 1) {
                const base: u32 = @as(u32, @intCast(i * 64));
                if (base > @as(u32, v)) break;
                if (base + 64 <= @as(u32, v) + 1) {
                    s += @as(u64, @intCast(@popCount(c.bits[i])));
                } else {
                    const rem: u32 = @as(u32, v) - base + 1;
                    const mask: u64 = if (rem >= 64) @as(u64, 0xffffffffffffffff) else (@as(u64, 1) << @as(u6, @intCast(rem))) - 1;
                    s += @as(u64, @intCast(@popCount(c.bits[i] & mask)));
                }
            }
        },
        .run => for (c.runs) |r| {
            const s0: u32 = r.start;
            const e0: u32 = s0 + r.len;
            if (@as(u32, v) >= s0) s += @as(u64, @min(e0, @as(u32, v) + 1) - s0);
        },
    }
    return s;
}
fn sortedKeys(gpa: std.mem.Allocator, map: *std.AutoHashMapUnmanaged(u16, *Container)) ![]u16 {
    var list: std.ArrayList(u16) = .empty;
    defer list.deinit(gpa);
    var it = map.keyIterator();
    while (it.next()) |k| try list.append(gpa, k.*);
    const owned = try list.toOwnedSlice(gpa);
    std.sort.block(u16, owned, {}, struct {
        fn lt(_: void, a: u16, b: u16) bool {
            return a < b;
        }
    }.lt);
    return owned;
}

pub const RoaringBitmap = struct {
    gpa: std.mem.Allocator,
    map: std.AutoHashMapUnmanaged(u16, *Container) = .empty,
    pub fn init(gpa: std.mem.Allocator) RoaringBitmap {
        return .{ .gpa = gpa };
    }
    pub fn deinit(self: *RoaringBitmap) void {
        var it = self.map.valueIterator();
        while (it.next()) |vp| deinitContainer(self.gpa, vp.*);
        self.map.deinit(self.gpa);
    }
    pub fn add(self: *RoaringBitmap, v: u32) !void {
        const hi: u16 = @as(u16, @intCast(v >> 16));
        const lo: u16 = @as(u16, @intCast(v & 0xffff));
        if (self.map.get(hi)) |c| {
            try containerAdd(self.gpa, c, lo);
            return;
        }
        const c = try newContainer(self.gpa, .array);
        const arr = try self.gpa.alloc(u16, 1);
        arr[0] = lo;
        c.array = arr;
        try self.map.put(self.gpa, hi, c);
    }
    pub fn addRange(self: *RoaringBitmap, start: u32, end_exclusive: u32) !void {
        var v: u32 = start;
        while (v < end_exclusive) : (v += 1) try self.add(v);
    }
    pub fn contains(self: *const RoaringBitmap, v: u32) bool {
        const hi: u16 = @as(u16, @intCast(v >> 16));
        const lo: u16 = @as(u16, @intCast(v & 0xffff));
        const c = self.map.get(hi) orelse return false;
        return containsC(c, lo);
    }
    pub fn remove(self: *RoaringBitmap, v: u32) !bool {
        const hi: u16 = @as(u16, @intCast(v >> 16));
        const lo: u16 = @as(u16, @intCast(v & 0xffff));
        const c = self.map.get(hi) orelse return false;
        if (!containsC(c, lo)) return false;
        const card: usize = @as(usize, @intCast(cardOf(c) - 1));
        const arr = try self.gpa.alloc(u16, @max(card, 1));
        var it = CIter{ .c = c };
        var idx: usize = 0;
        while (it.next()) |x| {
            if (x != lo) {
                arr[idx] = x;
                idx += 1;
            }
        }
        const shrunk = try self.gpa.realloc(arr, card);
        const nc = try fromArrayOwned(self.gpa, shrunk);
        const new_card = cardOf(nc);
        switch (c.kind) {
            .array => if (c.array.len > 0) self.gpa.free(c.array),
            .bitset => if (c.bits.len > 0) self.gpa.free(c.bits),
            .run => if (c.runs.len > 0) self.gpa.free(c.runs),
        }
        c.kind = nc.kind;
        c.array = nc.array;
        c.bits = nc.bits;
        c.runs = nc.runs;
        self.gpa.destroy(nc);
        if (new_card == 0) {
            _ = self.map.remove(hi);
            self.gpa.destroy(c);
        }
        return true;
    }
    pub fn cardinality(self: *const RoaringBitmap) u64 {
        var s: u64 = 0;
        var it = self.map.valueIterator();
        while (it.next()) |vp| s += cardOf(vp.*);
        return s;
    }
    pub fn rank(self: *const RoaringBitmap, v: u32) u64 {
        const hi: u16 = @as(u16, @intCast(v >> 16));
        const lo: u16 = @as(u16, @intCast(v & 0xffff));
        var s: u64 = 0;
        var it = self.map.iterator();
        while (it.next()) |e| {
            if (e.key_ptr.* < hi) {
                s += cardOf(e.value_ptr.*);
            } else if (e.key_ptr.* == hi) {
                s += rankC(e.value_ptr.*, lo);
            }
        }
        return s;
    }
    pub fn select(self: *const RoaringBitmap, k: u64) !?u32 {
        if (k >= self.cardinality()) return null;
        var map_copy = self.map;
        const keys = try sortedKeys(self.gpa, &map_copy);
        defer self.gpa.free(keys);
        var rem: u64 = k;
        for (keys) |hi| {
            const c = self.map.get(hi).?;
            const cc = cardOf(c);
            if (rem < cc) {
                var it = CIter{ .c = c };
                var i: u64 = 0;
                while (i < rem) : (i += 1) {
                    _ = it.next();
                }
                const lo = it.next().?;
                return (@as(u32, hi) << 16) | @as(u32, lo);
            }
            rem -= cc;
        }
        return null;
    }
    fn binary(self: *const RoaringBitmap, other: *const RoaringBitmap, op: Op) !RoaringBitmap {
        var out = RoaringBitmap.init(self.gpa);
        errdefer out.deinit();
        var it = self.map.iterator();
        while (it.next()) |e| {
            const hi = e.key_ptr.*;
            const a = e.value_ptr.*;
            if (other.map.get(hi)) |b| {
                const rc = try binaryContainer(self.gpa, a, b, op);
                if (cardOf(rc) > 0) {
                    try out.map.put(self.gpa, hi, rc);
                } else {
                    deinitContainer(self.gpa, rc);
                }
            } else if (op == .or_op or op == .xor_op or op == .and_not) {
                const rc = try binaryContainer(self.gpa, a, a, .and_op);
                const copy_rc = rc;
                if (cardOf(copy_rc) > 0) {
                    try out.map.put(self.gpa, hi, copy_rc);
                } else {
                    deinitContainer(self.gpa, copy_rc);
                }
            }
        }
        if (op == .or_op or op == .xor_op) {
            var it2 = other.map.iterator();
            while (it2.next()) |e| {
                const hi = e.key_ptr.*;
                if (self.map.get(hi) == null) {
                    const b = e.value_ptr.*;
                    const rc = try binaryContainer(self.gpa, b, b, .and_op);
                    if (cardOf(rc) > 0) {
                        try out.map.put(self.gpa, hi, rc);
                    } else {
                        deinitContainer(self.gpa, rc);
                    }
                }
            }
        }
        return out;
    }
    pub fn intersect(self: *const RoaringBitmap, other: *const RoaringBitmap) !RoaringBitmap {
        return self.binary(other, .and_op);
    }
    pub fn unionWith(self: *const RoaringBitmap, other: *const RoaringBitmap) !RoaringBitmap {
        return self.binary(other, .or_op);
    }
    pub fn xorWith(self: *const RoaringBitmap, other: *const RoaringBitmap) !RoaringBitmap {
        return self.binary(other, .xor_op);
    }
    pub fn andNot(self: *const RoaringBitmap, other: *const RoaringBitmap) !RoaringBitmap {
        return self.binary(other, .and_not);
    }
    pub const Iterator = struct {
        gpa: std.mem.Allocator,
        keys: []u16,
        idx: usize = 0,
        c_iter: ?CIter = null,
        cur_hi: u16 = 0,
        bm: *RoaringBitmap,
        pub fn deinit(self: *Iterator) void {
            if (self.keys.len > 0) self.gpa.free(self.keys);
        }
        pub fn next(self: *Iterator) ?u32 {
            while (true) {
                if (self.c_iter) |*ci| {
                    if (ci.next()) |lo| return (@as(u32, self.cur_hi) << 16) | @as(u32, lo);
                    self.c_iter = null;
                }
                if (self.idx >= self.keys.len) return null;
                self.cur_hi = self.keys[self.idx];
                self.idx += 1;
                const c = self.bm.map.get(self.cur_hi).?;
                self.c_iter = CIter{ .c = c };
            }
        }
    };
    pub fn iterator(self: *RoaringBitmap) !Iterator {
        var mc = self.map;
        const keys = try sortedKeys(self.gpa, &mc);
        return .{ .gpa = self.gpa, .keys = keys, .bm = self };
    }
    pub fn containerKind(self: *const RoaringBitmap, hi: u16) ?u8 {
        const c = self.map.get(hi) orelse return null;
        return switch (c.kind) {
            .array => 0,
            .bitset => 1,
            .run => 2,
        };
    }
};

test "basic add contains cardinality boundaries" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    try bm.add(0);
    try bm.add(65535);
    try bm.add(65536);
    try bm.add(65536);
    try std.testing.expectEqual(@as(u64, 3), bm.cardinality());
    try std.testing.expect(bm.contains(0));
    try std.testing.expect(bm.contains(65535));
    try std.testing.expect(bm.contains(65536));
    try std.testing.expect(!bm.contains(1));
    try std.testing.expect(!bm.contains(65537));
    try std.testing.expectEqual(@as(?u8, 0), bm.containerKind(0));
}
test "range becomes run container and iterates" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    try bm.addRange(10, 10010);
    try std.testing.expectEqual(@as(u64, 10000), bm.cardinality());
    try std.testing.expectEqual(@as(?u8, 2), bm.containerKind(0));
    try std.testing.expect(bm.contains(10));
    try std.testing.expect(bm.contains(10009));
    try std.testing.expect(!bm.contains(10010));
    try std.testing.expect(!bm.contains(9));
    var it = try bm.iterator();
    defer it.deinit();
    try std.testing.expectEqual(@as(?u32, 10), it.next());
    try std.testing.expectEqual(@as(?u32, 11), it.next());
}
test "scattered large becomes bitset" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    var i: u32 = 0;
    while (i < 5000) : (i += 1) try bm.add(i * 13);
    try std.testing.expectEqual(@as(u64, 5000), bm.cardinality());
    try std.testing.expectEqual(@as(?u8, 1), bm.containerKind(0));
    try std.testing.expect(bm.contains(13 * 4999));
    try std.testing.expect(!bm.contains(1));
}
test "and or xor andnot on arrays" {
    const gpa = std.testing.allocator;
    var a = RoaringBitmap.init(gpa);
    defer a.deinit();
    var b = RoaringBitmap.init(gpa);
    defer b.deinit();
    try a.addRange(0, 100);
    try b.addRange(50, 150);
    var inter = try a.intersect(&b);
    defer inter.deinit();
    var uni = try a.unionWith(&b);
    defer uni.deinit();
    var xr = try a.xorWith(&b);
    defer xr.deinit();
    var diff = try a.andNot(&b);
    defer diff.deinit();
    try std.testing.expectEqual(@as(u64, 50), inter.cardinality());
    try std.testing.expectEqual(@as(u64, 150), uni.cardinality());
    try std.testing.expectEqual(@as(u64, 100), xr.cardinality());
    try std.testing.expectEqual(@as(u64, 50), diff.cardinality());
    try std.testing.expect(inter.contains(50));
    try std.testing.expect(inter.contains(99));
    try std.testing.expect(!inter.contains(100));
    try std.testing.expect(!xr.contains(75));
    try std.testing.expect(xr.contains(0));
    try std.testing.expect(xr.contains(149));
    try std.testing.expect(diff.contains(0));
    try std.testing.expect(!diff.contains(50));
}
test "mixed container ops run bitset array" {
    const gpa = std.testing.allocator;
    var a = RoaringBitmap.init(gpa);
    defer a.deinit();
    var b = RoaringBitmap.init(gpa);
    defer b.deinit();
    try a.addRange(0, 10000);
    try b.addRange(5000, 15000);
    var inter = try a.intersect(&b);
    defer inter.deinit();
    var uni = try a.unionWith(&b);
    defer uni.deinit();
    try std.testing.expectEqual(@as(u64, 5000), inter.cardinality());
    try std.testing.expectEqual(@as(u64, 15000), uni.cardinality());
    try std.testing.expect(uni.contains(0));
    try std.testing.expect(uni.contains(14999));
    try std.testing.expect(!uni.contains(15000));
    try std.testing.expect(inter.contains(5000));
    try std.testing.expect(!inter.contains(4999));
}
test "rank and select across high keys" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    try bm.addRange(0, 10);
    try bm.addRange(65536, 65546);
    try bm.add(200000);
    try std.testing.expectEqual(@as(u64, 10), bm.rank(9));
    try std.testing.expectEqual(@as(u64, 10), bm.rank(65535));
    try std.testing.expectEqual(@as(u64, 11), bm.rank(65536));
    try std.testing.expectEqual(@as(u64, 21), bm.rank(200000));
    try std.testing.expectEqual(@as(?u32, 0), try bm.select(0));
    try std.testing.expectEqual(@as(?u32, 65536), try bm.select(10));
    try std.testing.expectEqual(@as(?u32, 200000), try bm.select(20));
    try std.testing.expectEqual(@as(?u32, null), try bm.select(21));
}
test "remove splits and empties" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    try bm.addRange(0, 100);
    try std.testing.expect(try bm.remove(50));
    try std.testing.expect(!bm.contains(50));
    try std.testing.expect(bm.contains(49));
    try std.testing.expect(bm.contains(51));
    try std.testing.expectEqual(@as(u64, 99), bm.cardinality());
    try std.testing.expect(!(try bm.remove(50)));
    try std.testing.expect(!(try bm.remove(9999)));
    var i: u32 = 0;
    while (i < 100) : (i += 1) {
        _ = try bm.remove(i);
    }
    try std.testing.expectEqual(@as(u64, 0), bm.cardinality());
    try std.testing.expectEqual(@as(?u8, null), bm.containerKind(0));
}
test "iterator sorted across containers" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    try bm.add(131072 + 5);
    try bm.add(3);
    try bm.add(65537);
    try bm.add(1);
    var it = try bm.iterator();
    defer it.deinit();
    try std.testing.expectEqual(@as(?u32, 1), it.next());
    try std.testing.expectEqual(@as(?u32, 3), it.next());
    try std.testing.expectEqual(@as(?u32, 65537), it.next());
    try std.testing.expectEqual(@as(?u32, 131077), it.next());
    try std.testing.expectEqual(@as(?u32, null), it.next());
}
test "xor andnot with disjoint high keys" {
    const gpa = std.testing.allocator;
    var a = RoaringBitmap.init(gpa);
    defer a.deinit();
    var b = RoaringBitmap.init(gpa);
    defer b.deinit();
    try a.add(1);
    try a.add(70000);
    try b.add(2);
    try b.add(140000);
    var xr = try a.xorWith(&b);
    defer xr.deinit();
    var diff = try a.andNot(&b);
    defer diff.deinit();
    var inter = try a.intersect(&b);
    defer inter.deinit();
    try std.testing.expectEqual(@as(u64, 4), xr.cardinality());
    try std.testing.expectEqual(@as(u64, 2), diff.cardinality());
    try std.testing.expectEqual(@as(u64, 0), inter.cardinality());
    try std.testing.expect(xr.contains(140000));
    try std.testing.expect(diff.contains(70000));
    try std.testing.expect(!diff.contains(2));
}
test "empty bitmap ops" {
    const gpa = std.testing.allocator;
    var a = RoaringBitmap.init(gpa);
    defer a.deinit();
    var b = RoaringBitmap.init(gpa);
    defer b.deinit();
    try b.add(42);
    var uni = try a.unionWith(&b);
    defer uni.deinit();
    var inter = try a.intersect(&b);
    defer inter.deinit();
    try std.testing.expectEqual(@as(u64, 0), a.cardinality());
    try std.testing.expectEqual(@as(u64, 1), uni.cardinality());
    try std.testing.expectEqual(@as(u64, 0), inter.cardinality());
    try std.testing.expectEqual(@as(?u32, null), try a.select(0));
    try std.testing.expectEqual(@as(u64, 0), a.rank(123456));
}
test "duplicate adds idempotent scattered" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    var i: u32 = 0;
    while (i < 100) : (i += 1) try bm.add(i * 7);
    i = 0;
    while (i < 100) : (i += 1) try bm.add(i * 7);
    try std.testing.expectEqual(@as(u64, 100), bm.cardinality());
    try std.testing.expect(bm.contains(0));
    try std.testing.expect(bm.contains(693));
    try std.testing.expect(!bm.contains(694));
    try std.testing.expect(!bm.contains(1));
}
test "rank boundaries on bitset container" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    var i: u32 = 0;
    while (i < 5000) : (i += 1) try bm.add(i * 13);
    try std.testing.expectEqual(@as(?u8, 1), bm.containerKind(0));
    try std.testing.expectEqual(@as(u64, 1), bm.rank(0));
    try std.testing.expectEqual(@as(u64, 1), bm.rank(12));
    try std.testing.expectEqual(@as(u64, 2), bm.rank(13));
    try std.testing.expectEqual(@as(u64, 5000), bm.rank(64987));
    try std.testing.expectEqual(@as(u64, 5000), bm.rank(65535));
}
test "select on bitset and run containers" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    try bm.addRange(100, 10100);
    try std.testing.expectEqual(@as(?u32, 100), try bm.select(0));
    try std.testing.expectEqual(@as(?u32, 101), try bm.select(1));
    try std.testing.expectEqual(@as(?u32, 10099), try bm.select(9999));
    try std.testing.expectEqual(@as(?u32, null), try bm.select(10000));
    try std.testing.expectEqual(@as(u64, 10000), bm.rank(10099));
}
test "xor identical and andnot self are empty" {
    const gpa = std.testing.allocator;
    var a = RoaringBitmap.init(gpa);
    defer a.deinit();
    try a.addRange(0, 5000);
    var xr = try a.xorWith(&a);
    defer xr.deinit();
    var diff = try a.andNot(&a);
    defer diff.deinit();
    var inter = try a.intersect(&a);
    defer inter.deinit();
    try std.testing.expectEqual(@as(u64, 0), xr.cardinality());
    try std.testing.expectEqual(@as(u64, 0), diff.cardinality());
    try std.testing.expectEqual(@as(u64, 5000), inter.cardinality());
    try std.testing.expect(!xr.contains(0));
    try std.testing.expect(inter.contains(4999));
}
test "addRange crossing container boundary" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    try bm.addRange(65530, 65550);
    try std.testing.expectEqual(@as(u64, 20), bm.cardinality());
    try std.testing.expect(bm.contains(65535));
    try std.testing.expect(bm.contains(65536));
    try std.testing.expect(!bm.contains(65529));
    try std.testing.expect(!bm.contains(65550));
    try std.testing.expectEqual(@as(?u32, 65536), try bm.select(6));
    try std.testing.expectEqual(@as(u64, 7), bm.rank(65536));
}
test "run extension by adjacent adds" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    try bm.addRange(100, 10100);
    try bm.add(10100);
    try bm.add(99);
    try bm.add(10100);
    try std.testing.expectEqual(@as(u64, 10002), bm.cardinality());
    try std.testing.expect(bm.contains(99));
    try std.testing.expect(bm.contains(10100));
    try std.testing.expect(!bm.contains(98));
    try std.testing.expect(!bm.contains(10101));
    try std.testing.expectEqual(@as(?u8, 2), bm.containerKind(0));
}
test "empty iterator and max value" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    var it0 = try bm.iterator();
    defer it0.deinit();
    try std.testing.expectEqual(@as(?u32, null), it0.next());
    try bm.add(4294967295);
    try bm.add(4294967294);
    try std.testing.expectEqual(@as(u64, 2), bm.cardinality());
    try std.testing.expect(bm.contains(4294967295));
    try std.testing.expect(!bm.contains(4294967293));
    try std.testing.expectEqual(@as(?u32, 4294967294), try bm.select(0));
    try std.testing.expectEqual(@as(?u32, 4294967295), try bm.select(1));
    try std.testing.expectEqual(@as(u64, 2), bm.rank(4294967295));
}
test "remove from bitset keeps remaining" {
    const gpa = std.testing.allocator;
    var bm = RoaringBitmap.init(gpa);
    defer bm.deinit();
    var i: u32 = 0;
    while (i < 5000) : (i += 1) try bm.add(i * 13);
    try std.testing.expect(try bm.remove(0));
    try std.testing.expect(try bm.remove(64987));
    try std.testing.expect(!(try bm.remove(0)));
    try std.testing.expectEqual(@as(u64, 4998), bm.cardinality());
    try std.testing.expect(!bm.contains(0));
    try std.testing.expect(bm.contains(13));
    try std.testing.expect(!bm.contains(64987));
}
