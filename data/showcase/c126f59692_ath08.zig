//! TOPIC: [information and coding theory] Canonical Huffman code length-limited (Package-Merge) encoder and fast LUT decoder
//!
//! Optimal prefix-code lengths under a hard depth bound are obtained with
//! the Larmore-Hirschberg package-merge reduction.  Canonical assignment
//! then derives concrete codes from lengths alone, an MSB-first bit writer
//! emits them, and two independent decoders (a replicated flat lookup table
//! and a bit-by-bit canonical walker) read them back.  The test suite checks
//! known textbook codes, exhaustive brute-force optimality on small inputs,
//! Kraft bookkeeping, bit-exact output, corruption handling, and round trips.

const std = @import("std");

/// Largest code length supported by the u32 canonical codes.
pub const max_code_bits: u8 = 32;

/// Largest code length the flat lookup-table decoder will materialise.
/// A 20-bit table has about one million entries, which is a sane ceiling;
/// the byte-oriented `compress` helper only ever needs 15 bits in practice.
pub const max_lut_bits: u8 = 20;

/// Every failure this module reports through one error set.
pub const Error = error{
    OutOfMemory,
    InvalidLimit,
    TooManySymbols,
    LengthTooLong,
    Oversubscribed,
    InvalidSymbol,
    InvalidCode,
    CorruptData,
    Truncated,
};

/// Kraft-sum classification of a length multiset.
pub const KraftStatus = enum { empty, incomplete, complete, oversubscribed };

/// One package-merge item: a weighted leaf, or a package pairing two items
/// from the previous level.  `leaf` holds the symbol for leaves and -1
/// for packages, whose children are node-pool indices `left`/`right`.
const Item = struct {
    weight: u64,
    sym: u32,
    leaf: i32,
    left: u32,
    right: u32,
};

/// Saturating addition used for package weights, so frequencies near
/// `maxInt(u64)` cannot wrap and corrupt the ordering.
fn satAdd(a: u64, b: u64) u64 {
    return std.math.add(u64, a, b) catch std.math.maxInt(u64);
}

/// Compute optimal length-limited code lengths for `freqs`.
///
/// Symbols with frequency zero receive length zero.  With two or more used
/// symbols the result is a *complete* prefix code (Kraft sum exactly one)
/// minimising the weighted code length among all codes whose lengths are
/// at most `limit`.  A single used symbol receives length one.
pub fn computeLengths(
    gpa: std.mem.Allocator,
    freqs: []const u64,
    limit: u8,
    lengths: []u8,
) Error!void {
    std.debug.assert(freqs.len == lengths.len);
    @memset(lengths, 0);
    if (limit == 0 or limit > max_code_bits) return error.InvalidLimit;

    var used: usize = 0;
    var only: usize = 0;
    for (freqs, 0..) |f, i| {
        if (f != 0) {
            used += 1;
            only = i;
        }
    }
    if (used == 0) return;
    if (used == 1) {
        lengths[only] = 1;
        return;
    }
    if (used > (@as(usize, 1) << @intCast(limit))) return error.TooManySymbols;

    const level_count: usize = limit;
    const capacity = std.math.mul(usize, used, level_count + 1) catch
        return error.TooManySymbols;
    const nodes = gpa.alloc(Item, capacity) catch return error.OutOfMemory;
    defer gpa.free(nodes);

    var node_count: usize = 0;
    for (freqs, 0..) |f, i| {
        if (f == 0) continue;
        nodes[node_count] = .{
            .weight = f,
            .sym = @intCast(i),
            .leaf = @intCast(i),
            .left = 0,
            .right = 0,
        };
        node_count += 1;
    }
    std.mem.sort(Item, nodes[0..used], {}, struct {
        fn lessThan(_: void, x: Item, y: Item) bool {
            if (x.weight != y.weight) return x.weight < y.weight;
            return x.sym < y.sym;
        }
    }.lessThan);

    // Two reusable index lists, ping-ponged between levels.  A merged list
    // holds every leaf plus at most one package per pair, hence `2 * used`.
    const prev_buf = gpa.alloc(usize, 2 * used) catch return error.OutOfMemory;
    defer gpa.free(prev_buf);
    const cur_buf = gpa.alloc(usize, 2 * used) catch return error.OutOfMemory;
    defer gpa.free(cur_buf);
    var prev: []usize = prev_buf;
    var cur: []usize = cur_buf;
    for (0..used) |i| prev[i] = i;
    var prev_len = used;

    var level: usize = 1;
    while (level < limit) : (level += 1) {
        // Package adjacent pairs of the previous level, in order.
        const pkg_begin = node_count;
        var p: usize = 0;
        while (p + 1 < prev_len) : (p += 2) {
            const a = prev[p];
            const b = prev[p + 1];
            nodes[node_count] = .{
                .weight = satAdd(nodes[a].weight, nodes[b].weight),
                .sym = 0,
                .leaf = -1,
                .left = @intCast(a),
                .right = @intCast(b),
            };
            node_count += 1;
        }
        const pkg_end = node_count;

        // Merge the sorted leaves with the sorted packages; leaves win ties
        // so the whole construction stays deterministic in the symbols.
        var leaf_i: usize = 0;
        var pkg_i: usize = pkg_begin;
        var out: usize = 0;
        while (leaf_i < used or pkg_i < pkg_end) {
            const take_leaf = pkg_i >= pkg_end or
                (leaf_i < used and nodes[leaf_i].weight <= nodes[pkg_i].weight);
            if (take_leaf) {
                cur[out] = leaf_i;
                leaf_i += 1;
            } else {
                cur[out] = pkg_i;
                pkg_i += 1;
            }
            out += 1;
        }
        std.mem.swap([]usize, &prev, &cur);
        prev_len = out;
    }

    // Expand the first 2n-2 final items: each leaf occurrence inside them
    // contributes one to that symbol's code length.
    var stack: std.ArrayList(u32) = .empty;
    defer stack.deinit(gpa);
    for (prev[0 .. 2 * used - 2]) |head| {
        stack.append(gpa, @intCast(head)) catch return error.OutOfMemory;
        while (stack.pop()) |idx| {
            const node = nodes[idx];
            if (node.leaf >= 0) {
                lengths[@intCast(node.leaf)] += 1;
            } else {
                stack.append(gpa, node.left) catch return error.OutOfMemory;
                stack.append(gpa, node.right) catch return error.OutOfMemory;
            }
        }
    }
}

/// Assign canonical codes for `lengths` into `codes`.
///
/// Codes increase by length first and by symbol second, matching the
/// DEFLATE convention.  Zero lengths yield code zero.  Returns
/// `LengthTooLong` above 32 bits and `Oversubscribed` when the Kraft sum
/// would exceed one.
pub fn assignCanonical(lengths: []const u8, codes: []u32) Error!void {
    std.debug.assert(lengths.len == codes.len);
    var counts: [max_code_bits + 1]u32 = @splat(0);
    for (lengths) |l| {
        if (l == 0) continue;
        if (l > max_code_bits) return error.LengthTooLong;
        counts[l] += 1;
    }
    var next_code: [max_code_bits + 1]u32 = @splat(0);
    var code: u128 = 0;
    for (1..max_code_bits + 1) |len| {
        code = (code + counts[len - 1]) << 1;
        if (counts[len] != 0 and
            code + counts[len] > (@as(u128, 1) << @intCast(len)))
        {
            return error.Oversubscribed;
        }
        if (counts[len] != 0) next_code[len] = @intCast(code);
    }
    for (lengths, codes) |l, *c| {
        if (l == 0) {
            c.* = 0;
        } else {
            c.* = next_code[l];
            next_code[l] += 1;
        }
    }
}

/// Kraft sum scaled by 2^32: a complete code sums to exactly `1 << 32`.
/// Lengths above 32 bits make the result overflow the scale, so such
/// inputs are reported as oversubscribed by `kraftStatus` separately.
pub fn kraftSum32(lengths: []const u8) u64 {
    var sum: u64 = 0;
    for (lengths) |l| {
        if (l == 0) continue;
        if (l > max_code_bits) return std.math.maxInt(u64);
        sum += @as(u64, 1) << @intCast(max_code_bits - l);
    }
    return sum;
}

/// Classify a length multiset by its Kraft sum.
pub fn kraftStatus(lengths: []const u8) KraftStatus {
    var any = false;
    for (lengths) |l| {
        if (l != 0) any = true;
    }
    if (!any) return .empty;
    const sum = kraftSum32(lengths);
    const full: u64 = @as(u64, 1) << max_code_bits;
    if (sum == full) return .complete;
    if (sum > full) return .oversubscribed;
    return .incomplete;
}

/// Maximum nonzero length in `lengths`, or zero when the code is empty.
pub fn maxLength(lengths: []const u8) u8 {
    var m: u8 = 0;
    for (lengths) |l| m = @max(m, l);
    return m;
}

/// Total encoded size in bits, `sum(freq * len)`, computed in u128 so
/// large frequencies cannot overflow the accumulator.
pub fn weightedCost(freqs: []const u64, lengths: []const u8) u128 {
    std.debug.assert(freqs.len == lengths.len);
    var total: u128 = 0;
    for (freqs, lengths) |f, l| {
        total += @as(u128, f) * @as(u128, l);
    }
    return total;
}

/// True when `lengths` form a valid prefix code bounded by `limit`:
/// every length is within the bound, the code is not oversubscribed, and
/// no canonical code is a prefix of another.  A single length-one code
/// (incomplete) is accepted, as is the empty code.
pub fn isValidPrefixCode(lengths: []const u8, limit: u8) bool {
    if (limit == 0 or limit > max_code_bits) return false;
    var tmp_stack: [512]u8 = undefined;
    if (lengths.len > tmp_stack.len) return false;
    @memcpy(tmp_stack[0..lengths.len], lengths);
    const lens = tmp_stack[0..lengths.len];
    for (lens) |l| {
        if (l > limit) return false;
    }
    if (kraftStatus(lens) == .oversubscribed) return false;

    var codes_stack: [512]u32 = undefined;
    assignCanonical(lens, codes_stack[0..lens.len]) catch return false;
    const codes = codes_stack[0..lens.len];
    for (lens, 0..) |li, i| {
        if (li == 0) continue;
        for (lens, 0..) |lj, j| {
            if (lj == 0 or i == j) continue;
            if (lj > li) {
                const shift: u5 = @intCast(lj - li);
                if ((codes[j] >> shift) == codes[i]) return false;
            }
        }
    }
    return true;
}

/// MSB-first bit writer over a growable byte buffer.
///
/// Codes are appended starting with their most significant bit; the final
/// partial byte is padded with zero bits on the right.
pub const BitWriter = struct {
    buf: std.ArrayList(u8) = .empty,
    acc: u64 = 0,
    pending: u32 = 0,
    bits_written: u64 = 0,

    /// Release the underlying buffer.
    pub fn deinit(self: *BitWriter, gpa: std.mem.Allocator) void {
        self.buf.deinit(gpa);
    }

    /// Bytes produced so far (complete bytes only, before `finish`).
    pub fn bytes(self: *const BitWriter) []const u8 {
        return self.buf.items;
    }

    /// Append `code`, using `len` bits, most significant bit first.
    pub fn writeCode(
        self: *BitWriter,
        gpa: std.mem.Allocator,
        code: u32,
        len: u8,
    ) Error!void {
        if (len == 0 or len > max_code_bits) return error.InvalidCode;
        if (len < max_code_bits and (code >> @intCast(len)) != 0)
            return error.InvalidCode;
        self.acc = (self.acc << @intCast(len)) | @as(u64, code);
        self.pending += len;
        self.bits_written += len;
        while (self.pending >= 8) {
            const shift: u6 = @intCast(self.pending - 8);
            const byte: u8 = @truncate(self.acc >> shift);
            self.buf.append(gpa, byte) catch return error.OutOfMemory;
            self.pending -= 8;
            if (self.pending == 0) {
                self.acc = 0;
            } else {
                const mask: u64 = (@as(u64, 1) << @intCast(self.pending)) - 1;
                self.acc &= mask;
            }
        }
    }

    /// Append a single bit (any nonzero value counts as one).
    pub fn writeBit(self: *BitWriter, gpa: std.mem.Allocator, bit: u8) Error!void {
        try self.writeCode(gpa, @as(u32, @intCast(bit & 1)), 1);
    }

    /// Pad the final partial byte with zero bits.  Idempotent per call
    /// site usage: call once when the message is complete.
    pub fn finish(self: *BitWriter, gpa: std.mem.Allocator) Error!void {
        if (self.pending == 0) return;
        const shift: u6 = @intCast(8 - self.pending);
        const byte: u8 = @truncate(self.acc << shift);
        self.buf.append(gpa, byte) catch return error.OutOfMemory;
        self.acc = 0;
        self.pending = 0;
    }
};

/// MSB-first bit reader over a byte slice.
pub const BitReader = struct {
    data: []const u8,
    pos: usize = 0,

    /// Create a reader positioned at the first bit of `data`.
    pub fn init(data: []const u8) BitReader {
        return .{ .data = data, .pos = 0 };
    }

    /// Total number of bits in the stream, padding included.
    pub fn totalBits(self: *const BitReader) usize {
        return self.data.len * 8;
    }

    /// Bits not yet consumed.
    pub fn remainingBits(self: *const BitReader) usize {
        if (self.pos >= self.totalBits()) return 0;
        return self.totalBits() - self.pos;
    }

    fn bitAt(self: *const BitReader, idx: usize) u8 {
        const byte = self.data[idx / 8];
        const shift: u3 = @intCast(7 - (idx % 8));
        return (byte >> shift) & 1;
    }

    /// Read one bit, or fail with `Truncated` at end of stream.
    pub fn readBit(self: *BitReader) Error!u8 {
        if (self.pos >= self.totalBits()) return error.Truncated;
        const b = self.bitAt(self.pos);
        self.pos += 1;
        return b;
    }

    /// Peek the next `count` bits without consuming them.  Bits past the
    /// end of the stream read as zero, which mirrors zero padding.
    pub fn peekBits(self: *const BitReader, count: u8) u32 {
        var result: u32 = 0;
        var i: usize = 0;
        while (i < count) : (i += 1) {
            result <<= 1;
            const idx = self.pos + i;
            if (idx < self.totalBits()) result |= self.bitAt(idx);
        }
        return result;
    }

    /// Consume `count` bits; fails with `Truncated` if too few remain.
    pub fn consumeBits(self: *BitReader, count: u8) Error!void {
        if (self.remainingBits() < count) return error.Truncated;
        self.pos += count;
    }
};

/// Encoder for a fixed alphabet of `n` symbols, holding canonical codes.
pub fn Encoder(comptime n: usize) type {
    return struct {
        codes: [n]u32 = @splat(0),
        lengths: [n]u8 = @splat(0),

        const Self = @This();

        /// Build codes from a length table of exactly `n` entries.
        pub fn init(self: *Self, lengths: []const u8) Error!void {
            if (lengths.len != n) return error.InvalidSymbol;
            @memcpy(self.lengths[0..], lengths);
            try assignCanonical(lengths, self.codes[0..]);
        }

        /// Write the code for `sym`; symbols without a code are rejected.
        pub fn writeSymbol(
            self: *const Self,
            w: *BitWriter,
            gpa: std.mem.Allocator,
            sym: usize,
        ) Error!void {
            if (sym >= n or self.lengths[sym] == 0)
                return error.InvalidSymbol;
            try w.writeCode(gpa, self.codes[sym], self.lengths[sym]);
        }
    };
}

/// Fast decoder: a flat table indexed by the next `table_bits` stream bits.
///
/// Each entry packs `symbol << 6 | length`; a zero length marks an invalid
/// prefix.  Short codes are replicated across every suffix they match, so
/// decoding is one peek, one lookup, and one consume.
pub const LutDecoder = struct {
    table: []u32 = &.{},
    table_bits: u8 = 0,
    gpa: std.mem.Allocator,

    /// Create an empty decoder bound to `gpa` for its table allocation.
    pub fn init(gpa: std.mem.Allocator) LutDecoder {
        return .{ .gpa = gpa };
    }

    /// Free the table.
    pub fn deinit(self: *LutDecoder) void {
        if (self.table.len != 0) self.gpa.free(self.table);
        self.table = &.{};
    }

    /// Build the table for `lengths`.  Rejects over-long and
    /// oversubscribed length tables.
    pub fn build(self: *LutDecoder, lengths: []const u8) Error!void {
        if (self.table.len != 0) self.deinit();
        const bits = maxLength(lengths);
        if (bits > max_lut_bits) return error.LengthTooLong;
        var codes_buf: std.ArrayList(u32) = .empty;
        defer codes_buf.deinit(self.gpa);
        codes_buf.ensureTotalCapacity(self.gpa, lengths.len) catch
            return error.OutOfMemory;
        codes_buf.resize(self.gpa, lengths.len) catch
            return error.OutOfMemory;
        try assignCanonical(lengths, codes_buf.items);

        self.table_bits = bits;
        const size: usize = @as(usize, 1) << @intCast(bits);
        self.table = self.gpa.alloc(u32, size) catch
            return error.OutOfMemory;
        @memset(self.table, 0);
        if (bits == 0) return;

        for (lengths, codes_buf.items, 0..) |len, code, sym| {
            if (len == 0) continue;
            const entry: u32 = (@as(u32, @intCast(sym)) << 6) | len;
            const shift: u5 = @intCast(bits - len);
            const span: usize = @as(usize, 1) << shift;
            const base: usize = @as(usize, code) << shift;
            for (0..span) |off| self.table[base + off] = entry;
        }
    }

    /// Decode one symbol, or fail on an invalid prefix / truncated input.
    pub fn decode(self: *const LutDecoder, r: *BitReader) Error!u32 {
        if (self.table.len == 0) return error.CorruptData;
        const key = r.peekBits(self.table_bits);
        const entry = self.table[key];
        const len: u8 = @intCast(entry & 0x3f);
        if (len == 0) return error.CorruptData;
        try r.consumeBits(len);
        return entry >> 6;
    }
};

/// Reference decoder that walks the stream one bit at a time using the
/// canonical first-code/count tables.  Slower than `LutDecoder` but tiny,
/// and used in tests to cross-check the table implementation.
pub const CanonicalDecoder = struct {
    counts: [max_code_bits + 1]u32 = @splat(0),
    first_code: [max_code_bits + 1]u32 = @splat(0),
    offsets: [max_code_bits + 1]u32 = @splat(0),
    sorted: []u32 = &.{},
    max_len: u8 = 0,
    gpa: std.mem.Allocator,

    /// Create an empty decoder bound to `gpa`.
    pub fn init(gpa: std.mem.Allocator) CanonicalDecoder {
        return .{ .gpa = gpa };
    }

    /// Free the sorted-symbol buffer.
    pub fn deinit(self: *CanonicalDecoder) void {
        if (self.sorted.len != 0) self.gpa.free(self.sorted);
        self.sorted = &.{};
    }

    /// Build decode tables for `lengths`.
    pub fn build(self: *CanonicalDecoder, lengths: []const u8) Error!void {
        if (self.sorted.len != 0) self.deinit();
        self.* = .{ .gpa = self.gpa };
        self.max_len = maxLength(lengths);
        if (self.max_len > max_code_bits) return error.LengthTooLong;

        const codes = self.gpa.alloc(u32, lengths.len) catch
            return error.OutOfMemory;
        defer self.gpa.free(codes);
        try assignCanonical(lengths, codes);

        for (lengths) |l| {
            if (l != 0) self.counts[l] += 1;
        }
        var code: u128 = 0;
        var running: u32 = 0;
        for (1..max_code_bits + 1) |len| {
            code = (code + self.counts[len - 1]) << 1;
            if (self.counts[len] != 0) self.first_code[len] = @intCast(code);
            self.offsets[len] = running;
            running += self.counts[len];
        }
        self.sorted = self.gpa.alloc(u32, running) catch
            return error.OutOfMemory;
        var cursor: [max_code_bits + 1]u32 = self.offsets;
        for (lengths, 0..) |l, sym| {
            if (l == 0) continue;
            self.sorted[cursor[l]] = @intCast(sym);
            cursor[l] += 1;
        }
    }

    /// Decode one symbol bit by bit.
    pub fn decode(self: *const CanonicalDecoder, r: *BitReader) Error!u32 {
        var code: u64 = 0;
        var len: u8 = 1;
        while (len <= self.max_len) : (len += 1) {
            const bit = try r.readBit();
            code = (code << 1) | bit;
            if (self.counts[len] == 0) continue;
            const first: u64 = self.first_code[len];
            if (code >= first and
                code - first < self.counts[len])
            {
                const idx = self.offsets[len] + @as(u32, @intCast(code - first));
                return self.sorted[idx];
            }
        }
        return error.CorruptData;
    }
};

/// A 256-symbol compressed message: lengths, payload, and bit count.
pub const Compressed = struct {
    lengths: [256]u8 = @splat(0),
    bytes: []u8 = &.{},
    bit_len: usize = 0,
    symbol_count: usize = 0,

    /// Free the payload buffer.
    pub fn deinit(self: *Compressed, gpa: std.mem.Allocator) void {
        if (self.bytes.len != 0) gpa.free(self.bytes);
        self.bytes = &.{};
    }
};

/// Compress `data` with a code limited to `limit` bits per symbol.
pub fn compress(
    gpa: std.mem.Allocator,
    data: []const u8,
    limit: u8,
) Error!Compressed {
    var freqs: [256]u64 = @splat(0);
    for (data) |b| freqs[b] += 1;

    var out: Compressed = .{ .symbol_count = data.len };
    try computeLengths(gpa, freqs[0..], limit, out.lengths[0..]);

    var enc: Encoder(256) = .{};
    try enc.init(out.lengths[0..]);
    var w: BitWriter = .{};
    defer w.deinit(gpa);
    for (data) |b| try enc.writeSymbol(&w, gpa, b);
    try w.finish(gpa);
    out.bit_len = @intCast(w.bits_written);
    out.bytes = w.buf.toOwnedSlice(gpa) catch return error.OutOfMemory;
    return out;
}

/// Decompress a message produced by `compress`.
pub fn decompress(
    gpa: std.mem.Allocator,
    msg: *const Compressed,
) Error![]u8 {
    const out = gpa.alloc(u8, msg.symbol_count) catch
        return error.OutOfMemory;
    errdefer gpa.free(out);
    if (msg.symbol_count == 0) return out;

    var dec = LutDecoder.init(gpa);
    defer dec.deinit();
    try dec.build(msg.lengths[0..]);
    var r = BitReader.init(msg.bytes);
    for (out) |*slot| {
        const sym = try dec.decode(&r);
        slot.* = @intCast(sym);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

/// Lengths for `freqs` in a fixed 64-slot scratch array, returned by value.
fn lengthsOf(freqs: []const u64, limit: u8) ![64]u8 {
    var out: [64]u8 = @splat(0);
    try computeLengths(testing.allocator, freqs, limit, out[0..freqs.len]);
    return out;
}

/// Exhaustive minimum weighted cost over all length assignments with
/// lengths in 1..limit satisfying the Kraft inequality.  Small inputs only.
fn bruteMinCost(freqs: []const u64, limit: u8) u128 {
    const n = freqs.len;
    var best: u128 = std.math.maxInt(u128);
    var combos: u64 = 1;
    for (0..n) |_| combos *= limit;
    var counter: u64 = 0;
    while (counter < combos) : (counter += 1) {
        var rest = counter;
        var kraft: u64 = 0;
        var cost: u128 = 0;
        for (freqs) |f| {
            const len: u8 = @intCast(rest % limit + 1);
            rest /= limit;
            kraft += @as(u64, 1) << @intCast(limit - len);
            cost += @as(u128, f) * len;
        }
        if (kraft <= (@as(u64, 1) << @intCast(limit)) and cost < best)
            best = cost;
    }
    return best;
}

test "textbook lengths for 1,1,2,4 and powers of two" {
    const a = try lengthsOf(&.{ 1, 1, 2, 4 }, 15);
    try testing.expectEqualSlices(u8, &.{ 3, 3, 2, 1 }, a[0..4]);
    const b = try lengthsOf(&.{ 1, 2, 4, 8, 16 }, 15);
    try testing.expectEqualSlices(u8, &.{ 4, 4, 3, 2, 1 }, b[0..5]);
    const c = try lengthsOf(&.{ 1, 1, 2, 3, 5, 8 }, 15);
    try testing.expectEqualSlices(u8, &.{ 5, 5, 4, 3, 2, 1 }, c[0..6]);
}

test "equal frequencies get near-equal lengths" {
    const a = try lengthsOf(&.{ 7, 7, 7, 7 }, 15);
    try testing.expectEqualSlices(u8, &.{ 2, 2, 2, 2 }, a[0..4]);
    const b = try lengthsOf(&.{ 3, 3, 3, 3, 3, 3, 3, 3 }, 3);
    try testing.expectEqualSlices(u8, &.{ 3, 3, 3, 3, 3, 3, 3, 3 }, b[0..8]);
    const c = try lengthsOf(&.{ 9, 9, 9, 9, 9 }, 15);
    var twos: usize = 0;
    var threes: usize = 0;
    for (c[0..5]) |l| {
        if (l == 2) twos += 1;
        if (l == 3) threes += 1;
    }
    try testing.expectEqual(@as(usize, 2), threes);
    try testing.expectEqual(@as(usize, 3), twos);
}

test "empty and single-symbol alphabets" {
    const empty = try lengthsOf(&.{ 0, 0, 0, 0 }, 15);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, empty[0..4]);
    try testing.expectEqual(KraftStatus.empty, kraftStatus(empty[0..4]));
    const single = try lengthsOf(&.{ 0, 42, 0 }, 15);
    try testing.expectEqualSlices(u8, &.{ 0, 1, 0 }, single[0..3]);
    try testing.expectEqual(@as(u64, 1) << 31, kraftSum32(single[0..3]));
}

test "infeasible limits and bad limits are rejected" {
    var out: [4]u8 = undefined;
    try testing.expectError(error.TooManySymbols, computeLengths(
        testing.allocator,
        &.{ 1, 1, 1 },
        1,
        out[0..3],
    ));
    try testing.expectError(error.InvalidLimit, computeLengths(
        testing.allocator,
        &.{ 1, 1 },
        0,
        out[0..2],
    ));
    try testing.expectError(error.InvalidLimit, computeLengths(
        testing.allocator,
        &.{ 1, 1 },
        33,
        out[0..2],
    ));
}

test "limit one gives both symbols length one" {
    const lens = try lengthsOf(&.{ 5, 9 }, 1);
    try testing.expectEqualSlices(u8, &.{ 1, 1 }, lens[0..2]);
    try testing.expectEqual(KraftStatus.complete, kraftStatus(lens[0..2]));
    const cost = weightedCost(&.{ 5, 9 }, lens[0..2]);
    try testing.expectEqual(@as(u128, 14), cost);
}

test "package-merge is optimal against brute force on small inputs" {
    const cases = [_][]const u64{
        &.{ 1, 1, 2, 4 },
        &.{ 5, 1, 1, 1, 1 },
        &.{ 3, 7, 2, 9, 4 },
        &.{ 1, 2, 3, 4, 5, 6 },
    };
    const limits = [_]u8{ 15, 3, 4, 3 };
    for (cases, limits) |freqs, limit| {
        const lens = try lengthsOf(freqs, limit);
        const got = weightedCost(freqs, lens[0..freqs.len]);
        try testing.expectEqual(bruteMinCost(freqs, limit), got);
        try testing.expectEqual(KraftStatus.complete, kraftStatus(lens[0..freqs.len]));
        for (lens[0..freqs.len]) |l| {
            try testing.expect(l >= 1 and l <= limit);
        }
    }
}

test "fibonacci frequencies respect a tight limit and stay complete" {
    var freqs: [12]u64 = undefined;
    var a: u64 = 1;
    var b: u64 = 1;
    for (&freqs) |*f| {
        f.* = a;
        const t = a + b;
        a = b;
        b = t;
    }
    for ([_]u8{ 4, 5, 6, 11 }) |limit| {
        const lens = try lengthsOf(freqs[0..], limit);
        try testing.expectEqual(@as(u8, limit), maxLength(lens[0..12]));
        try testing.expectEqual(KraftStatus.complete, kraftStatus(lens[0..12]));
        try testing.expect(isValidPrefixCode(lens[0..12], limit));
    }
}

test "canonical assignment matches the RFC 1951 example" {
    const lengths = [_]u8{ 3, 3, 3, 3, 3, 2, 4, 4 };
    var codes: [8]u32 = undefined;
    try assignCanonical(lengths[0..], codes[0..]);
    try testing.expectEqualSlices(u32, &.{
        0b010, 0b011, 0b100, 0b101, 0b110, 0b00, 0b1110, 0b1111,
    }, codes[0..]);
}

test "canonical assignment rejects oversubscribed and overlong codes" {
    var codes: [8]u32 = undefined;
    try testing.expectError(error.Oversubscribed, assignCanonical(&.{ 1, 1, 1 }, codes[0..3]));
    try testing.expectError(error.LengthTooLong, assignCanonical(&.{ 33, 1 }, codes[0..2]));
    try testing.expectError(error.Oversubscribed, assignCanonical(&.{ 2, 2, 2, 2, 2 }, codes[0..5]));
}

test "kraft sums and statuses are exact" {
    try testing.expectEqual(@as(u64, 1) << 32, kraftSum32(&.{ 1, 2, 3, 3 }));
    try testing.expectEqual(KraftStatus.complete, kraftStatus(&.{ 1, 2, 3, 3 }));
    try testing.expectEqual(KraftStatus.incomplete, kraftStatus(&.{ 2, 2 }));
    try testing.expectEqual(@as(u64, 1) << 31, kraftSum32(&.{ 2, 2 }));
    try testing.expectEqual(KraftStatus.oversubscribed, kraftStatus(&.{ 1, 1, 1 }));
    try testing.expectEqual(KraftStatus.empty, kraftStatus(&.{ 0, 0 }));
}

test "weighted cost matches hand-computed values" {
    try testing.expectEqual(@as(u128, 0), weightedCost(&.{ 0, 0 }, &.{ 0, 0 }));
    try testing.expectEqual(@as(u128, 14), weightedCost(&.{ 5, 9 }, &.{ 1, 1 }));
    // Dyadic distribution: cost equals entropy times total frequency.
    const lens = try lengthsOf(&.{ 8, 4, 2, 1, 1 }, 15);
    try testing.expectEqual(@as(u128, 30), weightedCost(&.{ 8, 4, 2, 1, 1 }, lens[0..5]));
}

test "monotonicity: larger frequency never gets a longer code here" {
    const freqs = [_]u64{ 100, 1, 50, 2, 25, 3, 10 };
    const lens = try lengthsOf(freqs[0..], 15);
    try testing.expect(lens[0] <= lens[1]);
    try testing.expect(lens[0] <= lens[4]);
    try testing.expect(lens[2] <= lens[5]);
    try testing.expect(lens[0] == 1);
}

test "huge frequencies saturate instead of overflowing" {
    const top = std.math.maxInt(u64);
    const lens = try lengthsOf(&.{ top, top - 1, 3 }, 15);
    try testing.expectEqual(KraftStatus.complete, kraftStatus(lens[0..3]));
    try testing.expect(lens[0] <= lens[2]);
    try testing.expect(isValidPrefixCode(lens[0..3], 15));
}

test "bit writer emits exact MSB-first bytes with zero padding" {
    var w: BitWriter = .{};
    defer w.deinit(testing.allocator);
    // Codes 0(1), 10(2), 110(3), 111(3): bits 010110111 -> 5B 80.
    try w.writeCode(testing.allocator, 0b0, 1);
    try w.writeCode(testing.allocator, 0b10, 2);
    try w.writeCode(testing.allocator, 0b110, 3);
    try w.writeCode(testing.allocator, 0b111, 3);
    try testing.expectEqual(@as(u64, 9), w.bits_written);
    try testing.expectEqualSlices(u8, &.{0x5b}, w.bytes());
    try w.finish(testing.allocator);
    try testing.expectEqualSlices(u8, &.{ 0x5b, 0x80 }, w.bytes());
}

test "bit writer rejects malformed codes" {
    var w: BitWriter = .{};
    defer w.deinit(testing.allocator);
    try testing.expectError(error.InvalidCode, w.writeCode(testing.allocator, 0, 0));
    try testing.expectError(error.InvalidCode, w.writeCode(testing.allocator, 0, 33));
    try testing.expectError(error.InvalidCode, w.writeCode(testing.allocator, 0b101, 2));
    try testing.expectEqual(@as(u64, 0), w.bits_written);
}

test "bit reader peeks, consumes, and reports truncation" {
    var r = BitReader.init(&.{0b1010_0110});
    try testing.expectEqual(@as(u32, 0b101), r.peekBits(3));
    try testing.expectEqual(@as(usize, 8), r.remainingBits());
    try testing.expectEqual(@as(u8, 1), try r.readBit());
    try testing.expectEqual(@as(u32, 0b010011), r.peekBits(6));
    try r.consumeBits(7);
    try testing.expectEqual(@as(usize, 0), r.remainingBits());
    try testing.expectError(error.Truncated, r.readBit());
    try testing.expectError(error.Truncated, r.consumeBits(1));
    try testing.expectEqual(@as(u32, 0), r.peekBits(4));
}

test "encoder rejects symbols without codes and wrong alphabets" {
    var enc: Encoder(4) = .{};
    try testing.expectError(error.InvalidSymbol, enc.init(&.{ 1, 2, 3 }));
    try enc.init(&.{ 1, 2, 3, 3 });
    var w: BitWriter = .{};
    defer w.deinit(testing.allocator);
    try testing.expectError(error.InvalidSymbol, enc.writeSymbol(&w, testing.allocator, 4));
    try testing.expect(isValidPrefixCode(enc.lengths[0..], 3));
    try testing.expect(!isValidPrefixCode(&.{ 1, 1, 1 }, 15));
    try testing.expect(!isValidPrefixCode(&.{ 1, 2, 16 }, 15));
}

test "LUT decoder replicates short codes across the table" {
    var dec = LutDecoder.init(testing.allocator);
    defer dec.deinit();
    try dec.build(&.{ 1, 2, 3, 3 });
    try testing.expectEqual(@as(u8, 3), dec.table_bits);
    try testing.expectEqual(@as(usize, 8), dec.table.len);
    // Symbol 0 has code 0b0: four table entries, each packing sym 0, len 1.
    var hits: usize = 0;
    for (dec.table) |e| {
        if ((e >> 6) == 0 and (e & 0x3f) == 1) hits += 1;
    }
    try testing.expectEqual(@as(usize, 4), hits);
    // Last entry is symbol 3 (code 0b111), exactly once.
    try testing.expectEqual(@as(u32, (3 << 6) | 3), dec.table[7]);
}

test "LUT and canonical decoders agree on a long deterministic stream" {
    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rand = prng.random();
    var freqs: [40]u64 = undefined;
    for (&freqs) |*f| f.* = rand.uintLessThan(u64, 5000) + 1;
    const lens = try lengthsOf(freqs[0..], 9);

    var enc: Encoder(40) = .{};
    try enc.init(lens[0..40]);
    var w: BitWriter = .{};
    defer w.deinit(testing.allocator);
    var syms: [400]u32 = undefined;
    for (&syms) |*s| {
        s.* = rand.uintLessThan(u32, 40);
        try enc.writeSymbol(&w, testing.allocator, s.*);
    }
    try w.finish(testing.allocator);

    var lut = LutDecoder.init(testing.allocator);
    defer lut.deinit();
    try lut.build(lens[0..40]);
    var slow = CanonicalDecoder.init(testing.allocator);
    defer slow.deinit();
    try slow.build(lens[0..40]);

    var r1 = BitReader.init(w.bytes());
    var r2 = BitReader.init(w.bytes());
    for (syms) |s| {
        try testing.expectEqual(s, try lut.decode(&r1));
        try testing.expectEqual(s, try slow.decode(&r2));
    }
    try testing.expectEqual(r1.pos, r2.pos);
}

test "decoders reject corrupt prefixes and truncated codes" {
    var lut = LutDecoder.init(testing.allocator);
    defer lut.deinit();
    try testing.expectError(error.Oversubscribed, lut.build(&.{ 1, 1, 1 }));
    try lut.build(&.{ 2, 2 });
    // Bits 10... match neither 00 nor 01.
    var r = BitReader.init(&.{0b1000_0000});
    try testing.expectError(error.CorruptData, lut.decode(&r));

    var slow = CanonicalDecoder.init(testing.allocator);
    defer slow.deinit();
    try slow.build(&.{ 2, 2 });
    var r2 = BitReader.init(&.{0b1100_0000});
    try testing.expectError(error.CorruptData, slow.decode(&r2));
    // A lone 0 bit then end of an empty stream: truncated mid-code.
    var r3 = BitReader.init(&.{});
    try testing.expectError(error.Truncated, slow.decode(&r3));
}

test "slow decoder finds symbols at every length boundary" {
    var slow = CanonicalDecoder.init(testing.allocator);
    defer slow.deinit();
    try slow.build(&.{ 1, 2, 3, 3 });
    // Stream: 111 10 0 111 -> symbols 3,1,0,3.
    var w: BitWriter = .{};
    defer w.deinit(testing.allocator);
    var enc: Encoder(4) = .{};
    try enc.init(&.{ 1, 2, 3, 3 });
    for ([_]usize{ 3, 1, 0, 3 }) |s| try enc.writeSymbol(&w, testing.allocator, s);
    try w.finish(testing.allocator);
    var r = BitReader.init(w.bytes());
    try testing.expectEqual(@as(u32, 3), try slow.decode(&r));
    try testing.expectEqual(@as(u32, 1), try slow.decode(&r));
    try testing.expectEqual(@as(u32, 0), try slow.decode(&r));
    try testing.expectEqual(@as(u32, 3), try slow.decode(&r));
}

test "compress and decompress round-trip varied payloads" {
    const payloads = [_][]const u8{
        "",
        "aaaaaaaaaaaaaaaaaaaaaaaa",
        "the quick brown fox jumps over the lazy dog",
        "aaaaabbbbcccdde",
    };
    for (payloads) |p| {
        var msg = try compress(testing.allocator, p, 15);
        defer msg.deinit(testing.allocator);
        const back = try decompress(testing.allocator, &msg);
        defer testing.allocator.free(back);
        try testing.expectEqualSlices(u8, p, back);
        try testing.expectEqual(p.len, msg.symbol_count);
    }
}

test "compress handles all 256 byte values and a tight limit" {
    var data: [4096]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(12345);
    const rand = prng.random();
    for (&data, 0..) |*b, i| {
        b.* = @truncate(i * 37 + rand.uintLessThan(u8, 5));
    }
    var msg = try compress(testing.allocator, data[0..], 12);
    defer msg.deinit(testing.allocator);
    try testing.expect(maxLength(msg.lengths[0..]) <= 12);
    try testing.expectEqual(KraftStatus.complete, kraftStatus(msg.lengths[0..]));
    const back = try decompress(testing.allocator, &msg);
    defer testing.allocator.free(back);
    try testing.expectEqualSlices(u8, data[0..], back);
}

test "compressed size beats raw for skewed text and bit_len is exact" {
    const text = "aaaaaaaaabbbbbbbbccccccccddddddddddeeeeeeeeeeaaaaaaaaaa";
    var msg = try compress(testing.allocator, text, 15);
    defer msg.deinit(testing.allocator);
    var freqs: [256]u64 = @splat(0);
    for (text) |b| freqs[b] += 1;
    try testing.expectEqual(weightedCost(freqs[0..], msg.lengths[0..]), @as(u128, @intCast(msg.bit_len)));
    try testing.expect(msg.bit_len < text.len * 8);
    try testing.expectEqual(@as(usize, (msg.bit_len + 7) / 8), msg.bytes.len);
}

test "length computation is deterministic across runs" {
    const freqs = [_]u64{ 9, 3, 3, 17, 1, 1, 42, 8 };
    const first = try lengthsOf(freqs[0..], 6);
    const second = try lengthsOf(freqs[0..], 6);
    try testing.expectEqualSlices(u8, first[0..8], second[0..8]);
    var codes_a: [8]u32 = undefined;
    var codes_b: [8]u32 = undefined;
    try assignCanonical(first[0..8], codes_a[0..]);
    try assignCanonical(second[0..8], codes_b[0..]);
    try testing.expectEqualSlices(u32, codes_a[0..], codes_b[0..]);
}

test "32-bit codes and single bits are bit-exact" {
    var w: BitWriter = .{};
    defer w.deinit(testing.allocator);
    try w.writeCode(testing.allocator, 0xdeadbeef, 32);
    try testing.expectEqualSlices(u8, &.{ 0xde, 0xad, 0xbe, 0xef }, w.bytes());
    try testing.expectEqual(@as(u64, 32), w.bits_written);
    var r = BitReader.init(w.bytes());
    try testing.expectEqual(@as(u32, 0xdeadbeef), r.peekBits(32));
    try r.consumeBits(32);
    try testing.expectEqual(@as(usize, 0), r.remainingBits());

    var w2: BitWriter = .{};
    defer w2.deinit(testing.allocator);
    for ([_]u8{ 1, 0, 1, 1, 0, 0, 0, 0 }) |b| try w2.writeBit(testing.allocator, b);
    try testing.expectEqualSlices(u8, &.{0xb0}, w2.bytes());
    try w2.finish(testing.allocator);
    try testing.expectEqualSlices(u8, &.{0xb0}, w2.bytes());
}

test "boundary constants in kraft, limits, and validators" {
    try testing.expectEqual(@as(u64, 1), kraftSum32(&.{32}));
    try testing.expectEqual(std.math.maxInt(u64), kraftSum32(&.{33}));
    try testing.expectEqual(KraftStatus.oversubscribed, kraftStatus(&.{33}));
    try testing.expectEqual(@as(u8, 0), maxLength(&.{ 0, 0, 0 }));
    try testing.expectEqual(@as(u8, 5), maxLength(&.{ 0, 5, 2 }));
    try testing.expect(!isValidPrefixCode(&.{ 1, 2 }, 0));
    try testing.expect(!isValidPrefixCode(&.{ 1, 2 }, 33));
    try testing.expect(!isValidPrefixCode(&.{ 1, 2 }, 1));
    try testing.expect(isValidPrefixCode(&.{ 1, 2 }, 2));
    var big: [513]u8 = @splat(0);
    big[0] = 1;
    try testing.expect(!isValidPrefixCode(big[0..], 15));
    const top: u128 = @as(u128, std.math.maxInt(u64)) * 32;
    try testing.expectEqual(top, weightedCost(&.{std.math.maxInt(u64)}, &.{32}));
}

test "incomplete canonical codes decode and reject the missing branch" {
    var codes: [2]u32 = undefined;
    try assignCanonical(&.{ 1, 2 }, codes[0..]);
    try testing.expectEqualSlices(u32, &.{ 0, 0b10 }, codes[0..]);
    var slow = CanonicalDecoder.init(testing.allocator);
    defer slow.deinit();
    try slow.build(&.{ 1, 2 });
    var enc: Encoder(2) = .{};
    try enc.init(&.{ 1, 2 });
    var w: BitWriter = .{};
    defer w.deinit(testing.allocator);
    var enc_gap: Encoder(2) = .{};
    try enc_gap.init(&.{ 1, 0 });
    try testing.expectError(
        error.InvalidSymbol,
        enc_gap.writeSymbol(&w, testing.allocator, 1),
    );
    try enc.writeSymbol(&w, testing.allocator, 1);
    try w.finish(testing.allocator);
    var r = BitReader.init(w.bytes());
    try testing.expectEqual(@as(u32, 1), try slow.decode(&r));
    var bad = BitReader.init(&.{0b1100_0000});
    try testing.expectError(error.CorruptData, slow.decode(&bad));
    var over = CanonicalDecoder.init(testing.allocator);
    defer over.deinit();
    try testing.expectError(error.Oversubscribed, over.build(&.{ 1, 1, 1 }));
}

test "LUT limits, empty decoder, reader padding, and exact-fit alphabets" {
    var dec = LutDecoder.init(testing.allocator);
    defer dec.deinit();
    var r0 = BitReader.init(&.{0});
    try testing.expectError(error.CorruptData, dec.decode(&r0));
    try testing.expectError(error.LengthTooLong, dec.build(&.{21}));
    try dec.build(&.{});
    try testing.expectEqual(@as(usize, 1), dec.table.len);

    var r = BitReader.init(&.{0x80});
    try testing.expectEqual(@as(u32, 0b100000000), r.peekBits(9));
    try testing.expectError(error.Truncated, r.consumeBits(9));
    try r.consumeBits(8);
    try testing.expectEqual(@as(usize, 0), r.remainingBits());

    var out: [16]u8 = undefined;
    try testing.expectError(error.TooManySymbols, computeLengths(
        testing.allocator,
        &.{ 1, 1, 1, 1, 1, 1, 1, 1, 1 },
        3,
        out[0..9],
    ));
    try testing.expect(isValidPrefixCode(&.{ 3, 3, 3, 3, 3, 3, 3, 3 }, 3));
}

test "single-symbol and empty compression are byte-exact" {
    var msg = try compress(testing.allocator, "zzzzzzzz", 15);
    defer msg.deinit(testing.allocator);
    try testing.expectEqual(@as(u8, 1), msg.lengths['z']);
    try testing.expectEqual(@as(usize, 8), msg.bit_len);
    try testing.expectEqualSlices(u8, &.{0x00}, msg.bytes);
    const back = try decompress(testing.allocator, &msg);
    defer testing.allocator.free(back);
    try testing.expectEqualSlices(u8, "zzzzzzzz", back);

    var empty_msg = try compress(testing.allocator, "", 15);
    defer empty_msg.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), empty_msg.bytes.len);
    try testing.expectEqual(@as(usize, 0), empty_msg.bit_len);
    try testing.expectEqual(KraftStatus.empty, kraftStatus(empty_msg.lengths[0..]));
}
