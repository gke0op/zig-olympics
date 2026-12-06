//! TOPIC: [information and coding theory] Lempel-Ziv-Welch variable-width 9..16-bit dictionary stream codec with CLEAR code
//!
//! Encoder and decoder for an LSB-first LZW stream. Byte values 0..255 are
//! literal codes, 256 is CLEAR, 257 is EOI, and phrase codes start at 258.
//! Code width begins at 9 bits and grows as the shared dictionary grows,
//! up to a caller-selected maximum of 9..16 bits. When the encoder's next
//! phrase code would exceed the maximum for the chosen width, it emits the
//! current phrase, then CLEAR, and both sides restart their dictionaries.
//!
//! Width synchronisation is the subtle part of LZW. Before emitting each
//! code the encoder simulates the decoder's dictionary size (including the
//! special KwKwK case, where a code may equal the decoder's next available
//! code). It therefore writes every code using exactly the width the
//! decoder will use to read it. The decoder applies the mirror rule: after
//! processing a data code (and adding one dictionary entry, unless it was
//! the first code after CLEAR), its next width is the number of bits needed
//! to represent its new next-available code, clamped to [9, max_bits].

const std = @import("std");

/// Literal byte codes occupy 0..255.
pub const CLEAR_CODE: u32 = 256;
/// End-of-information code.
pub const EOI_CODE: u32 = 257;
/// First assignable phrase code.
pub const FIRST_FREE_CODE: u32 = 258;
/// Smallest permitted maximum code width.
pub const MIN_MAX_BITS: u8 = 9;
/// Largest permitted maximum code width.
pub const MAX_MAX_BITS: u8 = 16;
/// Width used immediately after reset.
pub const INITIAL_WIDTH: u8 = 9;
/// Sentinel prefix marking a single-byte dictionary entry.
pub const INVALID_PREFIX: u32 = std.math.maxInt(u32);

/// Errors returned by the codec. `OutOfMemory` comes from the allocator.
pub const CodecError = error{
    InvalidMaxBits,
    InvalidWidth,
    InvalidCode,
    DictionaryOverflow,
    TruncatedStream,
    OutOfMemory,
};

/// Statistics gathered while encoding.
pub const EncodeStats = struct {
    data_codes: u32 = 0,
    clear_codes: u32 = 0,
    eoi_codes: u32 = 0,
    max_width_used: u8 = 0,
    dictionary_additions: u32 = 0,
    output_bytes: usize = 0,
};

/// Encoded bytes plus the statistics that describe how they were produced.
pub const Encoded = struct {
    bytes: []u8,
    stats: EncodeStats,
};

/// Statistics gathered while decoding.
pub const DecodeStats = struct {
    data_codes: u32 = 0,
    clear_codes: u32 = 0,
    eoi_codes: u32 = 0,
    max_width_used: u8 = 0,
    dictionary_additions: u32 = 0,
    output_len: usize = 0,
};

/// Decoded bytes plus the statistics that describe how they were produced.
pub const Decoded = struct {
    bytes: []u8,
    stats: DecodeStats,
};

/// Largest code value representable in `width` bits: `2^width - 1`.
pub fn maxCodeForWidth(width: u8) u32 {
    return (@as(u32, 1) << @intCast(width)) - 1;
}

/// Number of bits needed to represent `value`. Zero needs zero bits.
pub fn bitsNeeded(value: u32) u8 {
    var remaining = value;
    var bits: u8 = 0;
    while (remaining != 0) {
        bits += 1;
        remaining >>= 1;
    }
    return bits;
}

/// Width needed to read a code that may be as large as `available`
/// (the decoder's next available code, needed for the KwKwK case),
/// clamped into `[9, max_bits]`.
pub fn widthForAvailableCode(available: u32, max_bits: u8) u8 {
    const needed = bitsNeeded(available);
    if (needed < INITIAL_WIDTH) return INITIAL_WIDTH;
    if (needed > max_bits) return max_bits;
    return needed;
}

/// Reject maximum widths outside the supported 9..16 bit range.
pub fn validateMaxBits(max_bits: u8) CodecError!void {
    if (max_bits < MIN_MAX_BITS or max_bits > MAX_MAX_BITS) {
        return error.InvalidMaxBits;
    }
}

/// LSB-first bit writer used to pack variable-width codes into bytes.
///
/// Codes are appended starting at the least-significant bit of the next
/// fresh byte. `finish` pads the final partial byte with zero bits.
pub const BitWriter = struct {
    allocator: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,
    buffer: u32 = 0,
    bits: u8 = 0,

    pub fn init(allocator: std.mem.Allocator) BitWriter {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *BitWriter) void {
        self.bytes.deinit(self.allocator);
    }

    /// Number of bytes fully flushed so far (excluding a partial byte).
    pub fn flushedLen(self: *const BitWriter) usize {
        return self.bytes.items.len;
    }

    /// Append `code` using exactly `width` bits, least-significant bit first.
    pub fn writeCode(self: *BitWriter, code: u32, width: u8) CodecError!void {
        if (width == 0 or width > 16) return error.InvalidWidth;
        const mask = maxCodeForWidth(width);
        if (code > mask) return error.InvalidCode;
        self.buffer |= (code & mask) << @intCast(self.bits);
        self.bits += width;
        while (self.bits >= 8) {
            try self.bytes.append(self.allocator, @truncate(self.buffer));
            self.buffer >>= 8;
            self.bits -= 8;
        }
    }

    /// Flush any partial byte (zero padded) and return the owned bytes.
    pub fn finish(self: *BitWriter) CodecError![]u8 {
        if (self.bits > 0) {
            try self.bytes.append(self.allocator, @truncate(self.buffer));
            self.buffer = 0;
            self.bits = 0;
        }
        const slice = try self.bytes.toOwnedSlice(self.allocator);
        self.bytes = .empty;
        return slice;
    }
};

/// LSB-first bit reader, the mirror image of `BitWriter`.
pub const BitReader = struct {
    data: []const u8,
    pos: usize = 0,

    pub fn init(data: []const u8) BitReader {
        return .{ .data = data };
    }

    /// Bits not yet consumed, including zero padding in the final byte.
    pub fn bitsRemaining(self: *const BitReader) usize {
        return self.data.len * 8 - self.pos;
    }

    /// True when every bit of the input has been consumed.
    pub fn isExhausted(self: *const BitReader) bool {
        return self.pos >= self.data.len * 8;
    }

    /// Read one code of `width` bits, least-significant bit first.
    pub fn readCode(self: *BitReader, width: u8) CodecError!u32 {
        if (width == 0 or width > 16) return error.InvalidWidth;
        var code: u32 = 0;
        var i: u8 = 0;
        while (i < width) : (i += 1) {
            const byte_index = self.pos / 8;
            if (byte_index >= self.data.len) return error.TruncatedStream;
            const bit: u32 = (self.data[byte_index] >> @intCast(self.pos % 8)) & 1;
            code |= bit << @intCast(i);
            self.pos += 1;
        }
        return code;
    }
};

const CodeKind = enum { data, clear, eoi };

/// Simulated decoder state maintained by the encoder so that it always
/// writes each code with the width the real decoder will use for it.
const DecoderSim = struct {
    max_bits: u8,
    next_code: u32 = FIRST_FREE_CODE,
    have_prev: bool = false,
    width: u8 = INITIAL_WIDTH,

    fn reset(self: *DecoderSim) void {
        self.next_code = FIRST_FREE_CODE;
        self.have_prev = false;
        self.width = INITIAL_WIDTH;
    }

    fn afterDataCode(self: *DecoderSim) void {
        if (self.have_prev) self.next_code += 1;
        self.have_prev = true;
        self.width = widthForAvailableCode(self.next_code, self.max_bits);
    }
};

fn emitCode(
    writer: *BitWriter,
    sim: *DecoderSim,
    code: u32,
    kind: CodeKind,
    stats: *EncodeStats,
) CodecError!void {
    const width = sim.width;
    try writer.writeCode(code, width);
    if (width > stats.max_width_used) stats.max_width_used = width;
    switch (kind) {
        .data => {
            stats.data_codes += 1;
            sim.afterDataCode();
        },
        .clear => {
            stats.clear_codes += 1;
            sim.reset();
        },
        .eoi => {
            stats.eoi_codes += 1;
        },
    }
}

/// Encode `input` with dictionary widths growing from 9 bits up to
/// `max_bits` (which must lie in 9..16). The caller owns the returned bytes.
pub fn encodeWithStats(
    allocator: std.mem.Allocator,
    input: []const u8,
    max_bits: u8,
) CodecError!Encoded {
    try validateMaxBits(max_bits);
    const max_code = maxCodeForWidth(max_bits);

    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    var stats = EncodeStats{};
    var sim = DecoderSim{ .max_bits = max_bits };
    var dictionary: std.AutoHashMapUnmanaged(u64, u32) = .empty;
    defer dictionary.deinit(allocator);

    try emitCode(&writer, &sim, CLEAR_CODE, .clear, &stats);

    if (input.len == 0) {
        try emitCode(&writer, &sim, EOI_CODE, .eoi, &stats);
        const bytes = try writer.finish();
        stats.output_bytes = bytes.len;
        return .{ .bytes = bytes, .stats = stats };
    }

    var next_code: u32 = FIRST_FREE_CODE;
    var w: u32 = input[0];
    for (input[1..]) |k| {
        const key: u64 = (@as(u64, w) << 8) | @as(u64, k);
        if (dictionary.get(key)) |code| {
            w = code;
            continue;
        }
        try emitCode(&writer, &sim, w, .data, &stats);
        if (next_code > max_code) {
            try emitCode(&writer, &sim, CLEAR_CODE, .clear, &stats);
            dictionary.clearRetainingCapacity();
            next_code = FIRST_FREE_CODE;
        } else {
            try dictionary.put(allocator, key, next_code);
            stats.dictionary_additions += 1;
            next_code += 1;
        }
        w = k;
    }
    try emitCode(&writer, &sim, w, .data, &stats);
    try emitCode(&writer, &sim, EOI_CODE, .eoi, &stats);

    const bytes = try writer.finish();
    stats.output_bytes = bytes.len;
    return .{ .bytes = bytes, .stats = stats };
}

/// Encode `input`; see `encodeWithStats` for the full contract. The caller
/// owns the returned slice.
pub fn encode(
    allocator: std.mem.Allocator,
    input: []const u8,
    max_bits: u8,
) CodecError![]u8 {
    const encoded = try encodeWithStats(allocator, input, max_bits);
    return encoded.bytes;
}

/// One decoder dictionary entry. Byte entries have `INVALID_PREFIX` and
/// length 1; phrase entries point at the code for their prefix phrase and
/// store the final byte of the phrase in `suffix`.
const Entry = struct {
    prefix: u32,
    suffix: u8,
    first: u8,
    length: u32,
};

fn resetDictionary(entries: []Entry) void {
    for (entries[0..256], 0..) |*entry, i| {
        entry.* = .{
            .prefix = INVALID_PREFIX,
            .suffix = @intCast(i),
            .first = @intCast(i),
            .length = 1,
        };
    }
}

/// Write the phrase for `code` into `buf` in forward order by collecting
/// suffix bytes from the prefix chain and reversing them in place. `buf`
/// must have exactly the phrase length.
fn collectPhrase(entries: []const Entry, code: u32, buf: []u8) void {
    var current = code;
    var i: usize = 0;
    while (true) {
        buf[i] = entries[current].suffix;
        i += 1;
        const prefix = entries[current].prefix;
        if (prefix == INVALID_PREFIX) break;
        current = prefix;
    }
    std.mem.reverse(u8, buf);
}

/// Decode a stream produced by `encodeWithStats` using the same
/// `max_bits`. Decoding stops at EOI; trailing bytes are ignored. The
/// caller owns the returned slice.
pub fn decodeWithStats(
    allocator: std.mem.Allocator,
    input: []const u8,
    max_bits: u8,
) CodecError!Decoded {
    try validateMaxBits(max_bits);
    const max_code = maxCodeForWidth(max_bits);
    const capacity: usize = @as(usize, 1) << @intCast(max_bits);

    var entries = try allocator.alloc(Entry, capacity);
    defer allocator.free(entries);
    resetDictionary(entries);
    var scratch = try allocator.alloc(u8, capacity + 2);
    defer allocator.free(scratch);

    var reader = BitReader.init(input);
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    var stats = DecodeStats{};

    var next_code: u32 = FIRST_FREE_CODE;
    var prev_code: ?u32 = null;
    var width: u8 = INITIAL_WIDTH;

    while (true) {
        if (width > stats.max_width_used) stats.max_width_used = width;
        const code = try reader.readCode(width);

        if (code == CLEAR_CODE) {
            stats.clear_codes += 1;
            resetDictionary(entries);
            next_code = FIRST_FREE_CODE;
            prev_code = null;
            width = INITIAL_WIDTH;
            continue;
        }
        if (code == EOI_CODE) {
            stats.eoi_codes += 1;
            break;
        }
        stats.data_codes += 1;

        var phrase_len: usize = 0;
        var phrase_first: u8 = 0;
        if (code == next_code and prev_code != null) {
            const prev = prev_code.?;
            const prev_len: usize = @intCast(entries[prev].length);
            phrase_len = prev_len + 1;
            phrase_first = entries[prev].first;
            collectPhrase(entries, prev, scratch[0..prev_len]);
            scratch[prev_len] = phrase_first;
        } else if (code < next_code) {
            phrase_len = @intCast(entries[code].length);
            phrase_first = entries[code].first;
            collectPhrase(entries, code, scratch[0..phrase_len]);
        } else {
            return error.InvalidCode;
        }

        try out.appendSlice(allocator, scratch[0..phrase_len]);

        if (prev_code) |prev| {
            if (next_code > max_code) return error.DictionaryOverflow;
            entries[next_code] = .{
                .prefix = prev,
                .suffix = phrase_first,
                .first = entries[prev].first,
                .length = entries[prev].length + 1,
            };
            stats.dictionary_additions += 1;
            next_code += 1;
        }

        width = widthForAvailableCode(next_code, max_bits);
        prev_code = code;
    }

    stats.output_len = out.items.len;
    const bytes = try out.toOwnedSlice(allocator);
    return .{ .bytes = bytes, .stats = stats };
}

/// Decode a stream; see `decodeWithStats` for the full contract. The caller
/// owns the returned slice.
pub fn decode(
    allocator: std.mem.Allocator,
    input: []const u8,
    max_bits: u8,
) CodecError![]u8 {
    const decoded = try decodeWithStats(allocator, input, max_bits);
    return decoded.bytes;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn expectRoundTrip(
    allocator: std.mem.Allocator,
    input: []const u8,
    max_bits: u8,
) !void {
    const encoded = try encodeWithStats(allocator, input, max_bits);
    defer allocator.free(encoded.bytes);
    const decoded = try decodeWithStats(allocator, encoded.bytes, max_bits);
    defer allocator.free(decoded.bytes);
    try std.testing.expectEqual(input.len, decoded.bytes.len);
    try std.testing.expectEqualSlices(u8, input, decoded.bytes);
    try std.testing.expectEqual(@as(u32, 1), decoded.stats.eoi_codes);
    try std.testing.expectEqual(encoded.bytes.len, encoded.stats.output_bytes);
    try std.testing.expectEqual(decoded.bytes.len, decoded.stats.output_len);
}

fn lcgFill(buf: []u8, seed: u32) void {
    var state = seed;
    for (buf) |*byte| {
        state = state *% 1664525 +% 1013904223;
        byte.* = @truncate(state >> 24);
    }
}

fn patternFill(buf: []u8, pattern: []const u8) void {
    for (buf, 0..) |*byte, i| {
        byte.* = pattern[i % pattern.len];
    }
}

test "bitsNeeded counts boundaries exactly" {
    try std.testing.expectEqual(@as(u8, 0), bitsNeeded(0));
    try std.testing.expectEqual(@as(u8, 1), bitsNeeded(1));
    try std.testing.expectEqual(@as(u8, 2), bitsNeeded(2));
    try std.testing.expectEqual(@as(u8, 2), bitsNeeded(3));
    try std.testing.expectEqual(@as(u8, 3), bitsNeeded(4));
    try std.testing.expectEqual(@as(u8, 8), bitsNeeded(255));
    try std.testing.expectEqual(@as(u8, 9), bitsNeeded(256));
    try std.testing.expectEqual(@as(u8, 9), bitsNeeded(511));
    try std.testing.expectEqual(@as(u8, 10), bitsNeeded(512));
    try std.testing.expectEqual(@as(u8, 16), bitsNeeded(65535));
    try std.testing.expectEqual(@as(u8, 17), bitsNeeded(65536));
}

test "widthForAvailableCode grows at powers of two and clamps" {
    try std.testing.expectEqual(@as(u8, 9), widthForAvailableCode(0, 12));
    try std.testing.expectEqual(@as(u8, 9), widthForAvailableCode(255, 12));
    try std.testing.expectEqual(@as(u8, 9), widthForAvailableCode(258, 12));
    try std.testing.expectEqual(@as(u8, 9), widthForAvailableCode(511, 12));
    try std.testing.expectEqual(@as(u8, 10), widthForAvailableCode(512, 12));
    try std.testing.expectEqual(@as(u8, 10), widthForAvailableCode(1023, 12));
    try std.testing.expectEqual(@as(u8, 11), widthForAvailableCode(1024, 12));
    try std.testing.expectEqual(@as(u8, 12), widthForAvailableCode(4095, 12));
    try std.testing.expectEqual(@as(u8, 12), widthForAvailableCode(4096, 12));
    try std.testing.expectEqual(@as(u8, 13), widthForAvailableCode(4096, 16));
    try std.testing.expectEqual(@as(u8, 16), widthForAvailableCode(65535, 16));
    try std.testing.expectEqual(@as(u8, 16), widthForAvailableCode(65536, 16));
    try std.testing.expectEqual(@as(u8, 9), widthForAvailableCode(512, 9));
}

test "maxCodeForWidth and validateMaxBits" {
    try std.testing.expectEqual(@as(u32, 511), maxCodeForWidth(9));
    try std.testing.expectEqual(@as(u32, 4095), maxCodeForWidth(12));
    try std.testing.expectEqual(@as(u32, 65535), maxCodeForWidth(16));
    try std.testing.expectEqual(@as(u32, 1), maxCodeForWidth(1));
    try validateMaxBits(9);
    try validateMaxBits(12);
    try validateMaxBits(16);
    try std.testing.expectError(error.InvalidMaxBits, validateMaxBits(8));
    try std.testing.expectError(error.InvalidMaxBits, validateMaxBits(17));
    try std.testing.expectError(error.InvalidMaxBits, validateMaxBits(0));
    try std.testing.expectError(error.InvalidMaxBits, validateMaxBits(255));
}

test "BitWriter packs LSB-first codes with known bytes" {
    const allocator = std.testing.allocator;
    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    try writer.writeCode(65, 9);
    try std.testing.expectEqual(@as(usize, 1), writer.flushedLen());
    const bytes = try writer.finish();
    defer allocator.free(bytes);
    try std.testing.expectEqual(@as(usize, 2), bytes.len);
    try std.testing.expectEqualSlices(u8, &.{ 65, 0 }, bytes);

    var second = BitWriter.init(allocator);
    defer second.deinit();
    try second.writeCode(CLEAR_CODE, 9);
    try second.writeCode(EOI_CODE, 9);
    const pair = try second.finish();
    defer allocator.free(pair);
    try std.testing.expectEqualSlices(u8, &.{ 0x00, 0x03, 0x02 }, pair);
}

test "BitWriter rejects bad widths and oversized codes" {
    const allocator = std.testing.allocator;
    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    try std.testing.expectError(error.InvalidWidth, writer.writeCode(0, 0));
    try std.testing.expectError(error.InvalidWidth, writer.writeCode(0, 17));
    try std.testing.expectError(error.InvalidCode, writer.writeCode(512, 9));
    try std.testing.expectError(error.InvalidCode, writer.writeCode(4096, 12));
    try writer.writeCode(4095, 12);
    try writer.writeCode(65535, 16);
    const bytes = try writer.finish();
    defer allocator.free(bytes);
    try std.testing.expectEqual(@as(usize, 4), bytes.len);
}

test "BitReader reads packed codes and reports truncation" {
    var reader = BitReader.init(&.{ 65, 0 });
    try std.testing.expectEqual(@as(u32, 65), try reader.readCode(9));
    try std.testing.expectEqual(@as(usize, 7), reader.bitsRemaining());
    try std.testing.expect(!reader.isExhausted());

    var short = BitReader.init(&.{0xFF});
    try std.testing.expectError(error.TruncatedStream, short.readCode(9));

    var empty = BitReader.init(&.{});
    try std.testing.expect(empty.isExhausted());
    try std.testing.expectError(error.TruncatedStream, empty.readCode(9));
    try std.testing.expectError(error.InvalidWidth, empty.readCode(0));
    try std.testing.expectError(error.InvalidWidth, empty.readCode(17));
}

test "BitWriter and BitReader agree at width 16" {
    const allocator = std.testing.allocator;
    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    try writer.writeCode(0xBEEF, 16);
    try writer.writeCode(256, 9);
    try writer.writeCode(1, 1);
    try writer.writeCode(0, 1);
    const bytes = try writer.finish();
    defer allocator.free(bytes);
    try std.testing.expectEqual(@as(usize, 4), bytes.len);

    var reader = BitReader.init(bytes);
    try std.testing.expectEqual(@as(u32, 0xBEEF), try reader.readCode(16));
    try std.testing.expectEqual(@as(u32, 256), try reader.readCode(9));
    try std.testing.expectEqual(@as(u32, 1), try reader.readCode(1));
    try std.testing.expectEqual(@as(u32, 0), try reader.readCode(1));
    try std.testing.expectEqual(@as(usize, 5), reader.bitsRemaining());
}

test "empty input encodes to CLEAR then EOI and decodes to empty" {
    const allocator = std.testing.allocator;
    const encoded = try encodeWithStats(allocator, "", 12);
    defer allocator.free(encoded.bytes);
    try std.testing.expectEqualSlices(u8, &.{ 0x00, 0x03, 0x02 }, encoded.bytes);
    try std.testing.expectEqual(@as(u32, 0), encoded.stats.data_codes);
    try std.testing.expectEqual(@as(u32, 1), encoded.stats.clear_codes);
    try std.testing.expectEqual(@as(u32, 1), encoded.stats.eoi_codes);
    try std.testing.expectEqual(@as(u8, 9), encoded.stats.max_width_used);

    const decoded = try decode(allocator, encoded.bytes, 12);
    defer allocator.free(decoded);
    try std.testing.expectEqual(@as(usize, 0), decoded.len);
}

test "single byte round trip with exact stats" {
    const allocator = std.testing.allocator;
    const encoded = try encodeWithStats(allocator, "A", 12);
    defer allocator.free(encoded.bytes);
    try std.testing.expectEqual(@as(u32, 1), encoded.stats.data_codes);
    try std.testing.expectEqual(@as(u32, 0), encoded.stats.dictionary_additions);
    try std.testing.expectEqual(@as(usize, 4), encoded.stats.output_bytes);
    try expectRoundTrip(allocator, "A", 12);
    try expectRoundTrip(allocator, "\x00", 9);
    try expectRoundTrip(allocator, "\xff", 16);
}

test "AAAA uses KwKwK path and has exact code statistics" {
    const allocator = std.testing.allocator;
    const encoded = try encodeWithStats(allocator, "AAAA", 12);
    defer allocator.free(encoded.bytes);
    try std.testing.expectEqual(@as(u32, 3), encoded.stats.data_codes);
    try std.testing.expectEqual(@as(u32, 2), encoded.stats.dictionary_additions);
    try std.testing.expectEqual(@as(u32, 1), encoded.stats.clear_codes);
    try std.testing.expectEqual(@as(u8, 9), encoded.stats.max_width_used);
    try std.testing.expectEqual(@as(usize, 6), encoded.stats.output_bytes);
    try expectRoundTrip(allocator, "AAAA", 12);
}

test "repeated single byte exercises long KwKwK chains" {
    const allocator = std.testing.allocator;
    var buf: [4096]u8 = undefined;
    @memset(&buf, 'A');
    try expectRoundTrip(allocator, &buf, 12);
    try expectRoundTrip(allocator, &buf, 9);
    @memset(&buf, 0);
    try expectRoundTrip(allocator, &buf, 10);
}

test "all 256 byte values round trip in both orders" {
    const allocator = std.testing.allocator;
    var ascending: [256]u8 = undefined;
    for (&ascending, 0..) |*byte, i| byte.* = @intCast(i);
    try expectRoundTrip(allocator, &ascending, 12);
    try expectRoundTrip(allocator, &ascending, 9);

    var descending: [256]u8 = undefined;
    for (&descending, 0..) |*byte, i| byte.* = @intCast(255 - i);
    try expectRoundTrip(allocator, &descending, 16);
    const encoded = try encode(allocator, &descending, 16);
    defer allocator.free(encoded);
    try std.testing.expect(encoded.len > 256);
    const decoded = try decodeWithStats(allocator, encoded, 16);
    defer allocator.free(decoded.bytes);
    try std.testing.expectEqual(@as(u32, 256), decoded.stats.data_codes);
    try std.testing.expectEqualSlices(u8, &descending, decoded.bytes);
}

test "alternating AB pattern builds growing phrases" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(u8, 10001);
    defer allocator.free(buf);
    patternFill(buf, "AB");
    try expectRoundTrip(allocator, buf, 12);
    try expectRoundTrip(allocator, buf, 9);
    patternFill(buf, "ABCABCAB");
    try expectRoundTrip(allocator, buf, 11);
}

test "natural text pattern compresses and round trips" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(u8, 8192);
    defer allocator.free(buf);
    patternFill(buf, "the quick brown fox jumps over the lazy dog. ");
    const encoded = try encodeWithStats(allocator, buf, 12);
    defer allocator.free(encoded.bytes);
    try std.testing.expect(encoded.stats.output_bytes < buf.len);
    try std.testing.expect(encoded.stats.data_codes < buf.len);
    try std.testing.expectEqual(@as(u32, 1), encoded.stats.clear_codes);
    try expectRoundTrip(allocator, buf, 12);
}

test "pseudo-random data grows width beyond 9 bits" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(u8, 6000);
    defer allocator.free(buf);
    lcgFill(buf, 0x12345678);
    const encoded = try encodeWithStats(allocator, buf, 12);
    defer allocator.free(encoded.bytes);
    try std.testing.expect(encoded.stats.max_width_used >= 11);
    try std.testing.expect(encoded.stats.dictionary_additions >= 1024);
    try std.testing.expect(encoded.stats.data_codes > 1024);
    try expectRoundTrip(allocator, buf, 12);
}

test "width reaches 12 bits before dictionary fills at max 12" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(u8, 30000);
    defer allocator.free(buf);
    lcgFill(buf, 0xDEADBEEF);
    const encoded = try encodeWithStats(allocator, buf, 12);
    defer allocator.free(encoded.bytes);
    try std.testing.expectEqual(@as(u8, 12), encoded.stats.max_width_used);
    try std.testing.expect(encoded.stats.clear_codes >= 2);
    try std.testing.expect(encoded.stats.dictionary_additions > 4095);
    try expectRoundTrip(allocator, buf, 12);
}

test "max_bits 9 forces repeated CLEAR resets and still round trips" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(u8, 5000);
    defer allocator.free(buf);
    lcgFill(buf, 0x0BADF00D);
    const encoded = try encodeWithStats(allocator, buf, 9);
    defer allocator.free(encoded.bytes);
    try std.testing.expectEqual(@as(u32, 4987), encoded.stats.data_codes);
    try std.testing.expectEqual(@as(u32, 20), encoded.stats.clear_codes);
    try std.testing.expectEqual(@as(u32, 4967), encoded.stats.dictionary_additions);
    try std.testing.expectEqual(@as(usize, 5634), encoded.stats.output_bytes);
    try std.testing.expectEqual(@as(u8, 9), encoded.stats.max_width_used);
    try std.testing.expect(encoded.stats.clear_codes >= 5);
    try std.testing.expect(encoded.stats.dictionary_additions >= 254);

    const decoded = try decodeWithStats(allocator, encoded.bytes, 9);
    defer allocator.free(decoded.bytes);
    try std.testing.expectEqualSlices(u8, buf, decoded.bytes);
    try std.testing.expectEqual(
        encoded.stats.clear_codes,
        decoded.stats.clear_codes,
    );
    try std.testing.expectEqual(
        encoded.stats.data_codes,
        decoded.stats.data_codes,
    );
    try std.testing.expectEqual(@as(u32, 4967), decoded.stats.dictionary_additions);
    try std.testing.expectEqual(@as(u8, 9), decoded.stats.max_width_used);
    try std.testing.expectEqual(@as(u32, 1), decoded.stats.eoi_codes);
}

test "max_bits 16 grows far past 12 bits on long random data" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(u8, 30000);
    defer allocator.free(buf);
    lcgFill(buf, 0xFEEDFACE);
    const encoded = try encodeWithStats(allocator, buf, 16);
    defer allocator.free(encoded.bytes);
    try std.testing.expect(encoded.stats.max_width_used >= 13);
    try std.testing.expectEqual(@as(u32, 1), encoded.stats.clear_codes);
    try std.testing.expect(encoded.stats.dictionary_additions > 8192);
    try expectRoundTrip(allocator, buf, 16);
}

test "max_bits 10 crosses its width boundary repeatedly" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(u8, 9000);
    defer allocator.free(buf);
    lcgFill(buf, 0xABCDEF01);
    const encoded = try encodeWithStats(allocator, buf, 10);
    defer allocator.free(encoded.bytes);
    try std.testing.expectEqual(@as(u8, 10), encoded.stats.max_width_used);
    try std.testing.expect(encoded.stats.clear_codes >= 3);
    try expectRoundTrip(allocator, buf, 10);
}

test "encoding is deterministic" {
    const allocator = std.testing.allocator;
    const first = try encode(allocator, "deterministic determinism determines", 12);
    defer allocator.free(first);
    const second = try encode(allocator, "deterministic determinism determines", 12);
    defer allocator.free(second);
    try std.testing.expectEqualSlices(u8, first, second);
    try std.testing.expectEqual(first.len, second.len);
    try std.testing.expect(first.len > 10);
}

test "decode rejects a code ahead of the dictionary after CLEAR" {
    const allocator = std.testing.allocator;
    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    try writer.writeCode(CLEAR_CODE, 9);
    try writer.writeCode(300, 9);
    try writer.writeCode(EOI_CODE, 9);
    const bytes = try writer.finish();
    defer allocator.free(bytes);
    try std.testing.expectError(error.InvalidCode, decode(allocator, bytes, 12));
    try std.testing.expectError(error.InvalidCode, decode(allocator, bytes, 9));
}

test "decode rejects a code ahead of the dictionary after a literal" {
    const allocator = std.testing.allocator;
    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    try writer.writeCode(CLEAR_CODE, 9);
    try writer.writeCode('A', 9);
    try writer.writeCode(259, 9);
    try writer.writeCode(EOI_CODE, 9);
    const bytes = try writer.finish();
    defer allocator.free(bytes);
    try std.testing.expectError(error.InvalidCode, decode(allocator, bytes, 12));
    try std.testing.expect(bytes.len > 0);
}

test "decode of the KwKwK code 258 right after a literal is valid" {
    const allocator = std.testing.allocator;
    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    try writer.writeCode(CLEAR_CODE, 9);
    try writer.writeCode('A', 9);
    try writer.writeCode(258, 9);
    try writer.writeCode(EOI_CODE, 9);
    const bytes = try writer.finish();
    defer allocator.free(bytes);
    const decoded = try decode(allocator, bytes, 12);
    defer allocator.free(decoded);
    try std.testing.expectEqualSlices(u8, "AAA", decoded);
    try std.testing.expectEqual(@as(usize, 3), decoded.len);
}

test "truncated streams are rejected" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.TruncatedStream, decode(allocator, "", 12));
    try std.testing.expectError(error.TruncatedStream, decode(allocator, &.{0x00}, 12));

    const encoded = try encode(allocator, "some stream that will be cut in half", 12);
    defer allocator.free(encoded);
    const half = encoded.len / 2;
    try std.testing.expect(half > 0);
    try std.testing.expectError(
        error.TruncatedStream,
        decode(allocator, encoded[0..half], 12),
    );
}

test "stream without EOI is truncated" {
    const allocator = std.testing.allocator;
    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    try writer.writeCode(CLEAR_CODE, 9);
    try writer.writeCode('X', 9);
    const bytes = try writer.finish();
    defer allocator.free(bytes);
    try std.testing.expectError(error.TruncatedStream, decode(allocator, bytes, 12));
    try std.testing.expectEqual(@as(usize, 3), bytes.len);
}

test "decoder stops at EOI and ignores trailing bytes" {
    const allocator = std.testing.allocator;
    const encoded = try encode(allocator, "hello hello hello", 12);
    defer allocator.free(encoded);
    var padded = try allocator.alloc(u8, encoded.len + 3);
    defer allocator.free(padded);
    @memcpy(padded[0..encoded.len], encoded);
    padded[encoded.len] = 0xFF;
    padded[encoded.len + 1] = 0xFF;
    padded[encoded.len + 2] = 0xFF;
    const decoded = try decode(allocator, padded, 12);
    defer allocator.free(decoded);
    try std.testing.expectEqualSlices(u8, "hello hello hello", decoded);
    try std.testing.expectEqual(@as(usize, 17), decoded.len);
}

test "encode and decode reject invalid max_bits" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.InvalidMaxBits, encode(allocator, "data", 8));
    try std.testing.expectError(error.InvalidMaxBits, encode(allocator, "data", 17));
    try std.testing.expectError(error.InvalidMaxBits, decode(allocator, &.{ 0, 3, 2 }, 8));
    try std.testing.expectError(error.InvalidMaxBits, decode(allocator, &.{ 0, 3, 2 }, 17));
}

test "two byte and short inputs round trip at every width" {
    const allocator = std.testing.allocator;
    const samples = [_][]const u8{ "AB", "AA", "ABAB", "mississippi", "\x00\x00\x00\x01" };
    for (samples) |sample| {
        try expectRoundTrip(allocator, sample, 9);
        try expectRoundTrip(allocator, sample, 12);
        try std.testing.expect(sample.len >= 2);
        try std.testing.expect(sample.len <= 32);
    }
}

test "exact decoder statistics for small known streams" {
    const allocator = std.testing.allocator;

    const empty_bytes = try encode(allocator, "", 12);
    defer allocator.free(empty_bytes);
    const empty_decoded = try decodeWithStats(allocator, empty_bytes, 12);
    defer allocator.free(empty_decoded.bytes);
    try std.testing.expectEqual(@as(u32, 1), empty_decoded.stats.clear_codes);
    try std.testing.expectEqual(@as(u32, 0), empty_decoded.stats.data_codes);
    try std.testing.expectEqual(@as(u32, 0), empty_decoded.stats.dictionary_additions);
    try std.testing.expectEqual(@as(u8, 9), empty_decoded.stats.max_width_used);

    const aaaa = try encode(allocator, "AAAA", 12);
    defer allocator.free(aaaa);
    const aaaa_decoded = try decodeWithStats(allocator, aaaa, 12);
    defer allocator.free(aaaa_decoded.bytes);
    try std.testing.expectEqual(@as(u32, 3), aaaa_decoded.stats.data_codes);
    try std.testing.expectEqual(@as(u32, 2), aaaa_decoded.stats.dictionary_additions);
    try std.testing.expectEqual(@as(u32, 1), aaaa_decoded.stats.clear_codes);
    try std.testing.expectEqual(@as(u32, 1), aaaa_decoded.stats.eoi_codes);
    try std.testing.expectEqual(@as(usize, 4), aaaa_decoded.stats.output_len);

    const ab = try encode(allocator, "AB", 12);
    defer allocator.free(ab);
    const ab_decoded = try decodeWithStats(allocator, ab, 12);
    defer allocator.free(ab_decoded.bytes);
    try std.testing.expectEqual(@as(u32, 2), ab_decoded.stats.data_codes);
    try std.testing.expectEqual(@as(u32, 1), ab_decoded.stats.dictionary_additions);
    try std.testing.expectEqualSlices(u8, "AB", ab_decoded.bytes);
}

test "code equal to next available right after CLEAR is invalid" {
    const allocator = std.testing.allocator;
    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    try writer.writeCode(CLEAR_CODE, 9);
    try writer.writeCode(FIRST_FREE_CODE, 9);
    try writer.writeCode(EOI_CODE, 9);
    const bytes = try writer.finish();
    defer allocator.free(bytes);
    try std.testing.expectError(error.InvalidCode, decode(allocator, bytes, 12));
    try std.testing.expectEqual(@as(usize, 4), bytes.len);
}

test "BitWriter finish at a byte boundary adds no padding byte" {
    const allocator = std.testing.allocator;
    var writer = BitWriter.init(allocator);
    defer writer.deinit();
    try writer.writeCode(0x1234, 16);
    try std.testing.expectEqual(@as(usize, 2), writer.flushedLen());
    try writer.writeCode(0xABCD, 16);
    try std.testing.expectEqual(@as(usize, 4), writer.flushedLen());
    const bytes = try writer.finish();
    defer allocator.free(bytes);
    try std.testing.expectEqualSlices(u8, &.{ 0x34, 0x12, 0xCD, 0xAB }, bytes);
    try std.testing.expectEqual(@as(usize, 4), bytes.len);
}

test "decoder max width tracks growth to 12 bits" {
    const allocator = std.testing.allocator;
    const buf = try allocator.alloc(u8, 30000);
    defer allocator.free(buf);
    lcgFill(buf, 0xDEADBEEF);
    const encoded = try encodeWithStats(allocator, buf, 12);
    defer allocator.free(encoded.bytes);
    const decoded = try decodeWithStats(allocator, encoded.bytes, 12);
    defer allocator.free(decoded.bytes);
    try std.testing.expectEqual(@as(u8, 12), decoded.stats.max_width_used);
    try std.testing.expectEqual(
        encoded.stats.clear_codes,
        decoded.stats.clear_codes,
    );
    try std.testing.expectEqual(
        encoded.stats.data_codes,
        decoded.stats.data_codes,
    );
    try std.testing.expectEqualSlices(u8, buf, decoded.bytes);
}
