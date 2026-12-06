//! TOPIC: [systems and comptime] HPACK Header Compression Dynamic Eviction Table Size-Bounded Ring Store
const std = @import("std");

pub const Entry = struct {
    name: []const u8,
    value: []const u8,
};

pub fn entrySize(name: []const u8, value: []const u8) usize {
    return name.len + value.len + 32;
}

pub const static_table = [_]Entry{
    .{ .name = ":authority", .value = "" },          .{ .name = ":method", .value = "GET" },
    .{ .name = ":method", .value = "POST" },         .{ .name = ":path", .value = "/" },
    .{ .name = ":path", .value = "/index.html" },    .{ .name = ":scheme", .value = "http" },
    .{ .name = ":scheme", .value = "https" },        .{ .name = ":status", .value = "200" },
    .{ .name = ":status", .value = "204" },          .{ .name = ":status", .value = "206" },
    .{ .name = ":status", .value = "304" },          .{ .name = ":status", .value = "400" },
    .{ .name = ":status", .value = "404" },          .{ .name = ":status", .value = "500" },
    .{ .name = "accept-charset", .value = "" },      .{ .name = "accept-encoding", .value = "gzip, deflate" },
    .{ .name = "accept-language", .value = "" },     .{ .name = "accept-ranges", .value = "" },
    .{ .name = "accept", .value = "" },              .{ .name = "access-control-allow-origin", .value = "" },
    .{ .name = "age", .value = "" },                 .{ .name = "allow", .value = "" },
    .{ .name = "authorization", .value = "" },       .{ .name = "cache-control", .value = "" },
    .{ .name = "content-disposition", .value = "" }, .{ .name = "content-encoding", .value = "" },
    .{ .name = "content-language", .value = "" },    .{ .name = "content-length", .value = "" },
    .{ .name = "content-location", .value = "" },    .{ .name = "content-range", .value = "" },
    .{ .name = "content-type", .value = "" },        .{ .name = "cookie", .value = "" },
    .{ .name = "date", .value = "" },                .{ .name = "etag", .value = "" },
    .{ .name = "expect", .value = "" },              .{ .name = "expires", .value = "" },
    .{ .name = "from", .value = "" },                .{ .name = "host", .value = "" },
    .{ .name = "if-match", .value = "" },            .{ .name = "if-modified-since", .value = "" },
    .{ .name = "if-none-match", .value = "" },       .{ .name = "if-range", .value = "" },
    .{ .name = "if-unmodified-since", .value = "" }, .{ .name = "last-modified", .value = "" },
    .{ .name = "link", .value = "" },                .{ .name = "location", .value = "" },
    .{ .name = "max-forwards", .value = "" },        .{ .name = "proxy-authenticate", .value = "" },
    .{ .name = "proxy-authorization", .value = "" }, .{ .name = "range", .value = "" },
    .{ .name = "referer", .value = "" },             .{ .name = "refresh", .value = "" },
    .{ .name = "retry-after", .value = "" },         .{ .name = "server", .value = "" },
    .{ .name = "set-cookie", .value = "" },          .{ .name = "strict-transport-security", .value = "" },
    .{ .name = "transfer-encoding", .value = "" },   .{ .name = "user-agent", .value = "" },
    .{ .name = "vary", .value = "" },                .{ .name = "via", .value = "" },
    .{ .name = "www-authenticate", .value = "" },
};

pub fn staticEntry(index: usize) ?Entry {
    if (index == 0 or index > static_table.len) return null;
    return static_table[index - 1];
}

pub const DecodedInt = struct { value: u64, consumed: usize };
pub const DecodedString = struct { value: []const u8, consumed: usize };

pub fn encodeInteger(alloc: std.mem.Allocator, prefix_bits: u5, value: u64) ![]u8 {
    if (prefix_bits == 0 or prefix_bits > 8) return error.InvalidPrefix;
    const threshold: u64 = (@as(u64, 1) << @as(u6, @intCast(prefix_bits))) - 1;
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(alloc);
    if (value < threshold) {
        try list.append(alloc, @as(u8, @intCast(value)));
        return try list.toOwnedSlice(alloc);
    }
    try list.append(alloc, @as(u8, @intCast(threshold)));
    var rem: u64 = value - threshold;
    while (rem >= 128) {
        try list.append(alloc, @as(u8, @intCast((rem % 128) + 128)));
        rem /= 128;
    }
    try list.append(alloc, @as(u8, @intCast(rem)));
    return try list.toOwnedSlice(alloc);
}

pub fn decodeInteger(bytes: []const u8, prefix_bits: u5) !DecodedInt {
    if (prefix_bits == 0 or prefix_bits > 8) return error.InvalidPrefix;
    if (bytes.len == 0) return error.Truncated;
    const mask: u64 = (@as(u64, 1) << @as(u6, @intCast(prefix_bits))) - 1;
    var value: u64 = @as(u64, bytes[0]) & mask;
    if (value < mask) return .{ .value = value, .consumed = 1 };
    var shift: u32 = 0;
    var i: usize = 1;
    var terminated: bool = false;
    while (i < bytes.len) {
        const b: u8 = bytes[i];
        i += 1;
        if (shift >= 64) return error.Overflow;
        const part: u64 = @as(u64, b & 0x7f);
        value += part << @as(u6, @intCast(shift));
        shift += 7;
        if ((b & 0x80) == 0) {
            terminated = true;
            break;
        }
    }
    if (!terminated) return error.Truncated;
    return .{ .value = value, .consumed = i };
}

pub fn encodeString(alloc: std.mem.Allocator, s: []const u8) ![]u8 {
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(alloc);
    const len_enc = try encodeInteger(alloc, 7, @as(u64, @intCast(s.len)));
    defer alloc.free(len_enc);
    for (len_enc) |b| try list.append(alloc, b);
    for (s) |b| try list.append(alloc, b);
    return try list.toOwnedSlice(alloc);
}

pub fn decodeString(bytes: []const u8) !DecodedString {
    if (bytes.len == 0) return error.Truncated;
    if ((bytes[0] & 0x80) != 0) return error.HuffmanUnsupported;
    const d = try decodeInteger(bytes, 7);
    const start: usize = d.consumed;
    if (d.value > @as(u64, @intCast(bytes.len - start))) return error.Truncated;
    const n: usize = @intCast(d.value);
    return .{ .value = bytes[start .. start + n], .consumed = start + n };
}

pub const DynamicTable = struct {
    alloc: std.mem.Allocator,
    buf: []Entry,
    head: usize,
    count: usize,
    size: usize,
    max_size: usize,

    pub fn init(alloc: std.mem.Allocator, max_size: usize) !DynamicTable {
        const buf = try alloc.alloc(Entry, 8);
        return .{ .alloc = alloc, .buf = buf, .head = 0, .count = 0, .size = 0, .max_size = max_size };
    }

    pub fn deinit(self: *DynamicTable) void {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const idx: usize = (self.head + i) % self.buf.len;
            self.alloc.free(self.buf[idx].name);
            self.alloc.free(self.buf[idx].value);
        }
        self.alloc.free(self.buf);
        self.count = 0;
        self.size = 0;
        self.head = 0;
    }

    pub fn len(self: *const DynamicTable) usize {
        return self.count;
    }
    pub fn totalSize(self: *const DynamicTable) usize {
        return self.size;
    }
    pub fn maxSize(self: *const DynamicTable) usize {
        return self.max_size;
    }
    pub fn capacity(self: *const DynamicTable) usize {
        return self.buf.len;
    }

    fn physical(self: *const DynamicTable, logical: usize) usize {
        return (self.head + logical) % self.buf.len;
    }

    fn evictOldest(self: *DynamicTable) void {
        if (self.count == 0) return;
        const e: Entry = self.buf[self.head];
        self.size -= entrySize(e.name, e.value);
        self.alloc.free(e.name);
        self.alloc.free(e.value);
        self.head = (self.head + 1) % self.buf.len;
        self.count -= 1;
        if (self.count == 0) self.head = 0;
    }

    fn evictAll(self: *DynamicTable) void {
        while (self.count > 0) self.evictOldest();
    }

    fn ensureCapacity(self: *DynamicTable) !void {
        if (self.count < self.buf.len) return;
        const new_cap: usize = self.buf.len * 2;
        const new_buf = try self.alloc.alloc(Entry, new_cap);
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            new_buf[i] = self.buf[(self.head + i) % self.buf.len];
        }
        self.alloc.free(self.buf);
        self.buf = new_buf;
        self.head = 0;
    }

    pub fn clear(self: *DynamicTable) void {
        self.evictAll();
    }

    pub fn resize(self: *DynamicTable, new_max: usize) void {
        self.max_size = new_max;
        while (self.size > self.max_size and self.count > 0) self.evictOldest();
    }

    pub fn insert(self: *DynamicTable, name: []const u8, value: []const u8) !void {
        const sz: usize = entrySize(name, value);
        if (sz > self.max_size) {
            self.evictAll();
            return;
        }
        while (self.size + sz > self.max_size) self.evictOldest();
        try self.ensureCapacity();
        const name_copy = try self.alloc.dupe(u8, name);
        errdefer self.alloc.free(name_copy);
        const value_copy = try self.alloc.dupe(u8, value);
        const idx: usize = (self.head + self.count) % self.buf.len;
        self.buf[idx] = .{ .name = name_copy, .value = value_copy };
        self.count += 1;
        self.size += sz;
    }

    pub fn get(self: *const DynamicTable, dyn_index: usize) ?Entry {
        if (dyn_index >= self.count) return null;
        const logical: usize = self.count - 1 - dyn_index;
        return self.buf[self.physical(logical)];
    }

    pub fn lookup(self: *const DynamicTable, hpack_index: usize) ?Entry {
        if (hpack_index == 0) return null;
        if (hpack_index <= static_table.len) return static_table[hpack_index - 1];
        return self.get(hpack_index - 62);
    }

    pub fn findExact(self: *const DynamicTable, name: []const u8, value: []const u8) ?usize {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const e: Entry = self.get(i).?;
            if (std.mem.eql(u8, e.name, name) and std.mem.eql(u8, e.value, value)) return 62 + i;
        }
        var j: usize = 0;
        while (j < static_table.len) : (j += 1) {
            const e: Entry = static_table[j];
            if (std.mem.eql(u8, e.name, name) and std.mem.eql(u8, e.value, value)) return j + 1;
        }
        return null;
    }

    pub fn findName(self: *const DynamicTable, name: []const u8) ?usize {
        var i: usize = 0;
        while (i < self.count) : (i += 1) {
            const e: Entry = self.get(i).?;
            if (std.mem.eql(u8, e.name, name)) return 62 + i;
        }
        var j: usize = 0;
        while (j < static_table.len) : (j += 1) {
            if (std.mem.eql(u8, static_table[j].name, name)) return j + 1;
        }
        return null;
    }
};

test "static table boundaries and contents" {
    try std.testing.expectEqual(@as(usize, 61), @as(usize, static_table.len));
    try std.testing.expectEqualStrings(":authority", staticEntry(1).?.name);
    try std.testing.expectEqualStrings("", staticEntry(1).?.value);
    try std.testing.expectEqualStrings(":method", staticEntry(2).?.name);
    try std.testing.expectEqualStrings("GET", staticEntry(2).?.value);
    try std.testing.expectEqualStrings("POST", staticEntry(3).?.value);
    try std.testing.expectEqualStrings("/index.html", staticEntry(5).?.value);
    try std.testing.expectEqualStrings("gzip, deflate", staticEntry(16).?.value);
    try std.testing.expectEqualStrings("content-type", staticEntry(31).?.name);
    try std.testing.expectEqualStrings("www-authenticate", staticEntry(61).?.name);
    try std.testing.expect(staticEntry(0) == null);
    try std.testing.expect(staticEntry(62) == null);
    try std.testing.expect(staticEntry(1000) == null);
}

test "insert order size accounting and lookup" {
    const gpa = std.testing.allocator;
    var t = try DynamicTable.init(gpa, 4096);
    defer t.deinit();
    try std.testing.expectEqual(@as(usize, 0), t.len());
    try std.testing.expectEqual(@as(usize, 0), t.totalSize());
    try t.insert("x-a", "1");
    try t.insert("x-b", "22");
    try std.testing.expectEqual(@as(usize, 2), t.len());
    try std.testing.expectEqual(@as(usize, 73), t.totalSize());
    try std.testing.expectEqual(@as(usize, 73), entrySize("x-a", "1") + entrySize("x-b", "22"));
    try std.testing.expectEqualStrings("x-b", t.get(0).?.name);
    try std.testing.expectEqualStrings("22", t.get(0).?.value);
    try std.testing.expectEqualStrings("x-a", t.get(1).?.name);
    try std.testing.expect(t.get(2) == null);
    try std.testing.expectEqualStrings("x-b", t.lookup(62).?.name);
    try std.testing.expectEqualStrings("x-a", t.lookup(63).?.name);
    try std.testing.expect(t.lookup(64) == null);
    try std.testing.expect(t.lookup(0) == null);
    try std.testing.expectEqualStrings("GET", t.lookup(2).?.value);
}

test "exact fit does not evict and overflow evicts oldest only" {
    const gpa = std.testing.allocator;
    var t = try DynamicTable.init(gpa, 72);
    defer t.deinit();
    try t.insert("n1", "v1");
    try t.insert("n2", "v2");
    try std.testing.expectEqual(@as(usize, 2), t.len());
    try std.testing.expectEqual(@as(usize, 72), t.totalSize());
    try std.testing.expectEqualStrings("n1", t.get(1).?.name);
    try t.insert("n3", "v3");
    try std.testing.expectEqual(@as(usize, 2), t.len());
    try std.testing.expectEqual(@as(usize, 72), t.totalSize());
    try std.testing.expectEqualStrings("n3", t.get(0).?.name);
    try std.testing.expectEqualStrings("n2", t.get(1).?.name);
    try t.insert("n4", "v4");
    try std.testing.expectEqualStrings("n4", t.get(0).?.name);
    try std.testing.expectEqualStrings("n3", t.get(1).?.name);
    try std.testing.expect(t.get(2) == null);
}

test "oversize entry evicts all and is not stored" {
    const gpa = std.testing.allocator;
    var t = try DynamicTable.init(gpa, 40);
    defer t.deinit();
    try t.insert("a", "b");
    try std.testing.expectEqual(@as(usize, 1), t.len());
    try std.testing.expectEqual(@as(usize, 34), t.totalSize());
    try t.insert("longname", "longvalue");
    try std.testing.expectEqual(@as(usize, 0), t.len());
    try std.testing.expectEqual(@as(usize, 0), t.totalSize());
    try std.testing.expect(t.get(0) == null);
    try std.testing.expect(t.lookup(62) == null);
    try std.testing.expectEqualStrings(":authority", t.lookup(1).?.name);
    try t.insert("c", "d");
    try std.testing.expectEqual(@as(usize, 1), t.len());
    try t.insert("n123", "v123");
    try std.testing.expectEqual(@as(usize, 1), t.len());
    try std.testing.expectEqual(@as(usize, 40), t.totalSize());
    try std.testing.expectEqualStrings("n123", t.get(0).?.name);
}

test "resize shrink evicts oldest and grow preserves" {
    const gpa = std.testing.allocator;
    var t = try DynamicTable.init(gpa, 4096);
    defer t.deinit();
    try t.insert("n1", "v1");
    try t.insert("n2", "v2");
    try t.insert("n3", "v3");
    try t.insert("n4", "v4");
    try std.testing.expectEqual(@as(usize, 144), t.totalSize());
    t.resize(72);
    try std.testing.expectEqual(@as(usize, 2), t.len());
    try std.testing.expectEqual(@as(usize, 72), t.totalSize());
    try std.testing.expectEqualStrings("n4", t.get(0).?.name);
    try std.testing.expectEqualStrings("n3", t.get(1).?.name);
    try std.testing.expectEqualStrings("n4", t.lookup(62).?.name);
    t.resize(500);
    try std.testing.expectEqual(@as(usize, 2), t.len());
    try std.testing.expectEqual(@as(usize, 500), t.maxSize());
    try t.insert("n5", "v5");
    try std.testing.expectEqual(@as(usize, 3), t.len());
    try std.testing.expectEqualStrings("n5", t.get(0).?.name);
    t.resize(0);
    try std.testing.expectEqual(@as(usize, 0), t.len());
    try std.testing.expectEqual(@as(usize, 0), t.totalSize());
    try std.testing.expect(t.lookup(62) == null);
    t.resize(10);
    try t.insert("a", "b");
    try std.testing.expectEqual(@as(usize, 0), t.len());
    try std.testing.expectEqual(@as(usize, 10), t.maxSize());
}

test "find exact and name search dynamic before static" {
    const gpa = std.testing.allocator;
    var t = try DynamicTable.init(gpa, 4096);
    defer t.deinit();
    try t.insert(":path", "/custom");
    try std.testing.expectEqual(@as(usize, 62), t.findExact(":path", "/custom").?);
    try std.testing.expectEqual(@as(usize, 62), t.findName(":path").?);
    try std.testing.expectEqual(@as(usize, 2), t.findExact(":method", "GET").?);
    try std.testing.expectEqual(@as(usize, 31), t.findName("content-type").?);
    try std.testing.expectEqual(@as(usize, 8), t.findExact(":status", "200").?);
    try std.testing.expect(t.findExact("nope", "x") == null);
    try std.testing.expect(t.findName("nope") == null);
    try t.insert("content-type", "text/plain");
    try std.testing.expectEqual(@as(usize, 62), t.findName("content-type").?);
    try std.testing.expectEqual(@as(usize, 63), t.findExact(":path", "/custom").?);
    try std.testing.expectEqual(@as(usize, 62), t.findExact("content-type", "text/plain").?);
    try std.testing.expectEqual(@as(usize, 31), t.findExact("content-type", "").?);
}

test "integer coding RFC examples and errors" {
    const gpa = std.testing.allocator;
    {
        const enc = try encodeInteger(gpa, 5, 10);
        defer gpa.free(enc);
        try std.testing.expectEqualSlices(u8, &[_]u8{0x0a}, enc);
        const dec = try decodeInteger(enc, 5);
        try std.testing.expectEqual(@as(u64, 10), dec.value);
        try std.testing.expectEqual(@as(usize, 1), dec.consumed);
    }
    {
        const enc = try encodeInteger(gpa, 5, 31);
        defer gpa.free(enc);
        try std.testing.expectEqualSlices(u8, &[_]u8{ 0x1f, 0x00 }, enc);
        const dec = try decodeInteger(enc, 5);
        try std.testing.expectEqual(@as(u64, 31), dec.value);
        try std.testing.expectEqual(@as(usize, 2), dec.consumed);
    }
    {
        const enc = try encodeInteger(gpa, 5, 1337);
        defer gpa.free(enc);
        try std.testing.expectEqualSlices(u8, &[_]u8{ 0x1f, 0x9a, 0x0a }, enc);
        const dec = try decodeInteger(enc, 5);
        try std.testing.expectEqual(@as(u64, 1337), dec.value);
        try std.testing.expectEqual(@as(usize, 3), dec.consumed);
    }
    {
        const enc = try encodeInteger(gpa, 8, 256);
        defer gpa.free(enc);
        try std.testing.expectEqualSlices(u8, &[_]u8{ 0xff, 0x01 }, enc);
        const dec = try decodeInteger(enc, 8);
        try std.testing.expectEqual(@as(u64, 256), dec.value);
    }
    const vals = [_]u64{ 0, 1, 30, 31, 32, 127, 128, 1000, 100000 };
    for (vals) |v| {
        const enc = try encodeInteger(gpa, 5, v);
        const dec = try decodeInteger(enc, 5);
        try std.testing.expectEqual(v, dec.value);
        try std.testing.expectEqual(enc.len, dec.consumed);
        gpa.free(enc);
    }
    try std.testing.expectError(error.Truncated, decodeInteger(&[_]u8{0x1f}, 5));
    try std.testing.expectError(error.Truncated, decodeInteger(&[_]u8{}, 5));
    try std.testing.expectError(error.InvalidPrefix, encodeInteger(gpa, 0, 1));
    try std.testing.expectError(error.InvalidPrefix, decodeInteger(&[_]u8{0}, 0));
    try std.testing.expectError(error.InvalidPrefix, decodeInteger(&[_]u8{0}, 9));
}

test "string literal plain roundtrip and errors" {
    const gpa = std.testing.allocator;
    {
        const enc = try encodeString(gpa, "hello");
        defer gpa.free(enc);
        try std.testing.expectEqualSlices(u8, &[_]u8{ 0x05, 'h', 'e', 'l', 'l', 'o' }, enc);
        const dec = try decodeString(enc);
        try std.testing.expectEqualStrings("hello", dec.value);
        try std.testing.expectEqual(@as(usize, 6), dec.consumed);
    }
    {
        const enc = try encodeString(gpa, "");
        defer gpa.free(enc);
        try std.testing.expectEqualSlices(u8, &[_]u8{0x00}, enc);
        const dec = try decodeString(enc);
        try std.testing.expectEqual(@as(usize, 0), dec.value.len);
        try std.testing.expectEqual(@as(usize, 1), dec.consumed);
    }
    {
        const buf: [130]u8 = @splat('a');
        const enc = try encodeString(gpa, buf[0..]);
        defer gpa.free(enc);
        try std.testing.expectEqual(@as(u8, 0x7f), enc[0]);
        try std.testing.expectEqual(@as(u8, 0x03), enc[1]);
        try std.testing.expectEqual(@as(usize, 132), enc.len);
        const dec = try decodeString(enc);
        try std.testing.expectEqual(@as(usize, 130), dec.value.len);
        try std.testing.expectEqual(@as(usize, 132), dec.consumed);
        try std.testing.expectEqualStrings(buf[0..], dec.value);
    }
    try std.testing.expectError(error.HuffmanUnsupported, decodeString(&[_]u8{ 0x81, 'x' }));
    try std.testing.expectError(error.Truncated, decodeString(&[_]u8{ 0x05, 'h' }));
    try std.testing.expectError(error.Truncated, decodeString(&[_]u8{}));
}

test "ring growth wrap and eviction order" {
    const gpa = std.testing.allocator;
    var t = try DynamicTable.init(gpa, 4096);
    defer t.deinit();
    try std.testing.expectEqual(@as(usize, 8), t.capacity());
    const digits = "0123456789";
    var i: usize = 0;
    while (i < 20) : (i += 1) {
        var name_buf: [3]u8 = @splat(0);
        name_buf[0] = 'k';
        name_buf[1] = digits[i / 10];
        name_buf[2] = digits[i % 10];
        var value_buf: [3]u8 = @splat(0);
        value_buf[0] = 'v';
        value_buf[1] = digits[i / 10];
        value_buf[2] = digits[i % 10];
        try t.insert(name_buf[0..], value_buf[0..]);
    }
    try std.testing.expectEqual(@as(usize, 20), t.len());
    try std.testing.expect(t.capacity() >= 32);
    try std.testing.expectEqual(@as(usize, 760), t.totalSize());
    try std.testing.expectEqualStrings("v19", t.get(0).?.value);
    try std.testing.expectEqualStrings("v10", t.get(9).?.value);
    try std.testing.expectEqualStrings("v00", t.get(19).?.value);
    try std.testing.expectEqualStrings("k00", t.get(19).?.name);
    t.resize(76);
    try std.testing.expectEqual(@as(usize, 2), t.len());
    try std.testing.expectEqualStrings("v19", t.get(0).?.value);
    try std.testing.expectEqualStrings("v18", t.get(1).?.value);
    try t.insert("n20", "w20");
    try t.insert("n21", "w21");
    try t.insert("n22", "w22");
    try std.testing.expectEqual(@as(usize, 2), t.len());
    try std.testing.expectEqualStrings("w22", t.get(0).?.value);
    try std.testing.expectEqualStrings("w21", t.get(1).?.value);
    try std.testing.expectEqualStrings("n22", t.lookup(62).?.name);
    try std.testing.expectEqualStrings("n21", t.lookup(63).?.name);
}

test "duplicates empty entries and clear" {
    const gpa = std.testing.allocator;
    var t = try DynamicTable.init(gpa, 4096);
    defer t.deinit();
    try t.insert("dup", "same");
    try t.insert("dup", "same");
    try std.testing.expectEqual(@as(usize, 2), t.len());
    try std.testing.expectEqualStrings("dup", t.get(0).?.name);
    try std.testing.expectEqualStrings("dup", t.get(1).?.name);
    try std.testing.expectEqual(@as(usize, 62), t.findExact("dup", "same").?);
    try t.insert("", "");
    try std.testing.expectEqual(@as(usize, 3), t.len());
    try std.testing.expectEqual(@as(usize, 110), t.totalSize());
    try std.testing.expectEqualStrings("", t.get(0).?.name);
    try std.testing.expectEqualStrings("", t.get(0).?.value);
    try std.testing.expectEqual(@as(usize, 62), t.findExact("", "").?);
    try std.testing.expectEqual(@as(usize, 62), t.findName("").?);
    try std.testing.expectEqual(@as(usize, 32), entrySize("", ""));
    t.clear();
    try std.testing.expectEqual(@as(usize, 0), t.len());
    try std.testing.expectEqual(@as(usize, 0), t.totalSize());
    try std.testing.expect(t.get(0) == null);
    try std.testing.expect(t.findExact("dup", "same") == null);
    try t.insert("x-a", "1");
    try std.testing.expectEqual(@as(usize, 1), t.len());
    try std.testing.expectEqualStrings("x-a", t.lookup(62).?.name);
}
