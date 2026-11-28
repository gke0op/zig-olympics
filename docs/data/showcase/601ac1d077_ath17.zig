//! TOPIC: [information and coding theory] Rate-1/2 convolutional encoder + soft-decision Viterbi decoder
//!
//! A rate-1/2 binary convolutional code with an arbitrary constraint length
//! K (here K=7, NASA/Voyager generators 0o171, 0o133 by default) is encoded
//! with zero-tail termination. The decoder is a soft-decision Viterbi
//! algorithm operating on signed log-likelihood ratios: a positive LLR
//! favors a transmitted 0, a negative LLR favors a transmitted 1, and the
//! magnitude is the confidence. Branch metrics are correlation sums
//! (equivalent to minimizing squared Euclidean distance up to a constant),
//! add-compare-select uses i64 accumulators to stay exact, and traceback
//! starts from the known all-zero tail state.

const std = @import("std");
const testing = std.testing;

/// Constraint length of the default NASA/Voyager code.
pub const default_k: u6 = 7;
/// Generator polynomial 171 (octal): x^6 + x^5 + x^4 + x^3 + 1.
pub const nasa_g1: u7 = 0o171;
/// Generator polynomial 133 (octal): x^6 + x^4 + x^3 + x + 1.
pub const nasa_g2: u7 = 0o133;
/// Free distance of the (171, 133) rate-1/2 code.
pub const nasa_free_distance: u32 = 10;

/// Number of trellis states for constraint length `k_bits`.
pub fn stateCount(k_bits: u6) u32 {
    return @as(u32, 1) << @intCast(k_bits - 1);
}

/// Parity (popcount mod 2) of a generator tap mask against a register value.
pub fn parity(reg: u7, gen: u7) u1 {
    return @intCast(@popCount(reg & gen) & 1);
}

/// Hamming weight of a bit slice.
pub fn bitWeight(bits: []const u1) u32 {
    var w: u32 = 0;
    for (bits) |b| w += b;
    return w;
}

/// Errors that can occur while encoding or decoding.
pub const CodeError = error{
    /// The LLR stream does not carry a whole number of two-bit symbols.
    OddSymbolCount,
    /// The message is longer than the decoder trellis can hold.
    MessageTooLong,
    /// Allocator failed.
    OutOfMemory,
};

/// A rate-1/2 convolutional code defined by its two generator polynomials.
pub const RateHalfCode = struct {
    /// Generator taps for the first output stream (low K bits used).
    gen1: u7,
    /// Generator taps for the second output stream (low K bits used).
    gen2: u7,
    /// Constraint length in bits (>= 2).
    k_bits: u6,

    fn mask(self: RateHalfCode) u7 {
        const bits: u7 = @intCast(self.k_bits);
        if (bits >= 7) return 0x7F;
        return (@as(u7, 1) << @as(u3, @intCast(bits))) - 1;
    }

    fn stateMask(self: RateHalfCode) u7 {
        return self.mask() >> 1;
    }

    fn tail(self: RateHalfCode) u6 {
        return self.k_bits - 1;
    }

    /// Number of encoder input bits implied by a zero-terminated message.
    pub fn encodedInputLen(self: RateHalfCode, msg_len: usize) usize {
        return msg_len + self.tail();
    }

    /// Number of transmitted (channel) bits for a zero-terminated message.
    pub fn encodedOutputLen(self: RateHalfCode, msg_len: usize) usize {
        return 2 * self.encodedInputLen(msg_len);
    }

    /// Output pair produced by shifting `reg` (full K bits) through the taps.
    pub fn outputPair(self: RateHalfCode, reg: u7) [2]u1 {
        return .{ parity(reg, self.gen1), parity(reg, self.gen2) };
    }

    /// BPSK symbol value for a coded bit: bit 0 -> +1, bit 1 -> -1.
    pub fn bpsk(bit: u1) i32 {
        return if (bit == 0) 1 else -1;
    }

    /// Encode `msg` (zero-terminated) into a freshly allocated bit slice.
    /// Caller owns the returned memory. Output length is `2 * (msg.len + K - 1)`.
    pub fn encode(self: RateHalfCode, allocator: std.mem.Allocator, msg: []const u1) CodeError![]u1 {
        const total = self.encodedInputLen(msg.len);
        var out = try allocator.alloc(u1, 2 * total);
        errdefer allocator.free(out);
        var reg: u7 = 0;
        var i: usize = 0;
        while (i < total) : (i += 1) {
            const bit: u1 = if (i < msg.len) msg[i] else 0; // zero tail
            reg = ((reg << 1) | bit) & self.mask();
            const pair = self.outputPair(reg);
            out[2 * i] = pair[0];
            out[2 * i + 1] = pair[1];
        }
        return out;
    }

    /// Branch metric for one coded bit given its LLR: positive correlation is good.
    fn branchMetric(comptime S: type, llr: S, coded: u1) S {
        return llr * @as(S, if (coded == 0) 1 else -1);
    }

    /// Soft-decision Viterbi decode of `llr` (positive favors 0).
    /// Returns the message bits (tail removed); caller owns the memory.
    pub fn decodeSoft(self: RateHalfCode, allocator: std.mem.Allocator, llr: []const i8) CodeError![]u1 {
        if (llr.len % 2 != 0) return CodeError.OddSymbolCount;
        const symbols = llr.len / 2;
        const tail_len: usize = self.tail();
        if (symbols < tail_len) return CodeError.OddSymbolCount;
        const msg_len = symbols - tail_len;
        const nstates: usize = @intCast(stateCount(self.k_bits));

        const NEG: i64 = -std.math.maxInt(i32);
        var metrics = try allocator.alloc(i64, nstates);
        defer allocator.free(metrics);
        var next_metrics = try allocator.alloc(i64, nstates);
        defer allocator.free(next_metrics);
        for (metrics) |*m| m.* = NEG;
        metrics[0] = 0;

        const choice = try allocator.alloc(u1, symbols * nstates);
        defer allocator.free(choice);
        const parent = try allocator.alloc(u7, symbols * nstates);
        defer allocator.free(parent);

        const full_mask = self.mask();
        const s_mask = self.stateMask();
        var t: usize = 0;
        while (t < symbols) : (t += 1) {
            for (next_metrics) |*m| m.* = NEG;
            var s: usize = 0;
            while (s < nstates) : (s += 1) {
                const base = metrics[s];
                if (base == NEG) continue;
                for ([_]u1{ 0, 1 }) |b| {
                    const reg: u7 = ((@as(u7, @intCast(s)) << 1) | b) & full_mask;
                    const pair = self.outputPair(reg);
                    const l0: i64 = llr[2 * t];
                    const l1: i64 = llr[2 * t + 1];
                    const bm = branchMetric(i64, l0, pair[0]) + branchMetric(i64, l1, pair[1]);
                    const cand = base + bm;
                    const ns: usize = @intCast(reg & s_mask);
                    if (cand > next_metrics[ns]) {
                        next_metrics[ns] = cand;
                        choice[t * nstates + ns] = b;
                        parent[t * nstates + ns] = @intCast(s);
                    }
                }
            }
            const tmp = metrics;
            metrics = next_metrics;
            next_metrics = tmp;
        }

        // Zero-tail termination: the only surviving end state is 0.
        var state: u7 = 0;
        var full_bits = try allocator.alloc(u1, symbols);
        defer allocator.free(full_bits);
        var i: usize = symbols;
        while (i > 0) {
            i -= 1;
            const b = choice[i * nstates + @as(usize, state)];
            full_bits[i] = b;
            state = parent[i * nstates + @as(usize, state)] & s_mask;
        }

        const out = try allocator.alloc(u1, msg_len);
        errdefer allocator.free(out);
        @memcpy(out, full_bits[0..msg_len]);
        return out;
    }

    /// Hard-decision convenience wrapper: bits -> +/-LLR with given confidence.
    pub fn decodeHard(self: RateHalfCode, allocator: std.mem.Allocator, channel_bits: []const u1, confidence: i8) CodeError![]u1 {
        const llr = try allocator.alloc(i8, channel_bits.len);
        defer allocator.free(llr);
        for (channel_bits, llr) |b, *l| l.* = if (b == 0) confidence else -confidence;
        return self.decodeSoft(allocator, llr);
    }
};

/// The classic NASA/Voyager (171, 133) code with K=7.
pub const nasa_code = RateHalfCode{ .gen1 = nasa_g1, .gen2 = nasa_g2, .k_bits = default_k };

/// Build the BPSK-sign LLR vector for a clean channel (for tests).
fn cleanLlr(allocator: std.mem.Allocator, codeword: []const u1, confidence: i8) ![]i8 {
    const llr = try allocator.alloc(i8, codeword.len);
    for (codeword, llr) |b, *l| l.* = if (b == 0) confidence else -confidence;
    return llr;
}

test "state count grows with constraint length" {
    try testing.expectEqual(@as(u32, 4), stateCount(3));
    try testing.expectEqual(@as(u32, 64), stateCount(7));
}

test "parity matches popcount" {
    try testing.expectEqual(@as(u1, 1), parity(0b1010, 0o171));
    try testing.expectEqual(@as(u1, 1), parity(0b0000001, 0o171));
    try testing.expectEqual(@as(u1, 1), parity(0b0000001, 0o133));
    try testing.expectEqual(@as(u1, 0), parity(0b0000000, 0o171));
}

test "known NASA codeword for single 1 bit" {
    const code = nasa_code;
    const msg = [_]u1{ 1, 0, 0, 0, 0, 0 };
    const cw = try code.encode(testing.allocator, &msg);
    defer testing.allocator.free(cw);
    try testing.expectEqual(@as(usize, 24), cw.len);
    // Hand-traced taps: the lone 1 reaches g1/g2 MSB at t=6, then clears.
    const expected = [_]u1{ 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1 };
    for (expected, cw[0..expected.len]) |e, a| try testing.expectEqual(e, a);
    for (cw[14..]) |b| try testing.expectEqual(@as(u1, 0), b);
}

test "all-zero message encodes to all-zero codeword" {
    const code = nasa_code;
    const msg = [_]u1{ 0, 0, 0, 0 };
    const cw = try code.encode(testing.allocator, &msg);
    defer testing.allocator.free(cw);
    try testing.expectEqual(@as(usize, 20), cw.len);
    try testing.expectEqual(@as(u32, 0), bitWeight(cw));
}

test "empty message yields pure tail and decodes to empty" {
    const code = nasa_code;
    const msg = [_]u1{};
    const cw = try code.encode(testing.allocator, &msg);
    defer testing.allocator.free(cw);
    try testing.expectEqual(@as(usize, 12), cw.len);
    try testing.expectEqual(@as(u32, 0), bitWeight(cw));
    const llr = try cleanLlr(testing.allocator, cw, 4);
    defer testing.allocator.free(llr);
    const back = try code.decodeSoft(testing.allocator, llr);
    defer testing.allocator.free(back);
    try testing.expectEqual(@as(usize, 0), back.len);
}

test "free distance lower bound over short messages is 10" {
    const code = nasa_code;
    var min_w: u32 = std.math.maxInt(u32);
    var m: u16 = 1;
    while (m < 256) : (m += 1) {
        var msg: [8]u1 = undefined;
        for (&msg, 0..) |*b, i| b.* = @intCast((m >> @intCast(7 - i)) & 1);
        const cw = try code.encode(testing.allocator, &msg);
        defer testing.allocator.free(cw);
        min_w = @min(min_w, bitWeight(cw));
    }
    try testing.expect(min_w >= nasa_free_distance);
    try testing.expect(min_w <= nasa_free_distance + 4);
}

test "clean channel round trips messages exactly" {
    const code = nasa_code;
    const msgs = [_][]const u1{
        &.{1},
        &.{ 1, 1, 0, 1, 0 },
        &.{ 0, 1, 1, 0, 0, 1, 1, 1, 0, 1 },
        &.{ 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0 },
    };
    for (msgs) |msg| {
        const cw = try code.encode(testing.allocator, msg);
        defer testing.allocator.free(cw);
        const llr = try cleanLlr(testing.allocator, cw, 8);
        defer testing.allocator.free(llr);
        const back = try code.decodeSoft(testing.allocator, llr);
        defer testing.allocator.free(back);
        try testing.expectEqualSlices(u1, msg, back);
    }
}

test "decoder corrects isolated channel sign flips" {
    const code = nasa_code;
    const msg = [_]u1{ 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1 };
    const cw = try code.encode(testing.allocator, &msg);
    defer testing.allocator.free(cw);
    const llr = try cleanLlr(testing.allocator, cw, 10);
    defer testing.allocator.free(llr);
    // Flip three LLR signs (three channel symbol errors).
    llr[3] = -llr[3];
    llr[17] = -llr[17];
    llr[2 * cw.len / 3] = -llr[2 * cw.len / 3];
    const back = try code.decodeSoft(testing.allocator, llr);
    defer testing.allocator.free(back);
    try testing.expectEqualSlices(u1, &msg, back);
}

test "hard decode path agrees with soft decode on clean input" {
    const code = nasa_code;
    const msg = [_]u1{ 1, 1, 1, 0, 0, 1, 0, 1, 1, 0 };
    const cw = try code.encode(testing.allocator, &msg);
    defer testing.allocator.free(cw);
    const back = try code.decodeHard(testing.allocator, cw, 6);
    defer testing.allocator.free(back);
    try testing.expectEqualSlices(u1, &msg, back);
    try testing.expectEqual(@as(usize, msg.len), back.len);
}

test "odd LLR length is rejected" {
    const code = nasa_code;
    const llr = [_]i8{ 1, -1, 1 };
    try testing.expectError(CodeError.OddSymbolCount, code.decodeSoft(testing.allocator, &llr));
    const short = [_]i8{1};
    try testing.expectError(CodeError.OddSymbolCount, code.decodeSoft(testing.allocator, &short));
}

test "zero-confidence LLRs decode to the zero message" {
    const code = nasa_code;
    const llr = @as([40]i8, @splat(0));
    const back = try code.decodeSoft(testing.allocator, &llr);
    defer testing.allocator.free(back);
    try testing.expectEqual(@as(usize, 14), back.len);
    try testing.expectEqual(@as(u32, 0), bitWeight(back));
}

test "encoder output length invariant holds across sizes" {
    const code = nasa_code;
    var n: usize = 0;
    while (n <= 33) : (n += 1) {
        var msg: [33]u1 = undefined;
        for (&msg, 0..) |*b, i| b.* = @intCast((i * 2654435761 +% n) & 1);
        const cw = try code.encode(testing.allocator, msg[0..n]);
        defer testing.allocator.free(cw);
        try testing.expectEqual(code.encodedOutputLen(n), cw.len);
        const llr = try cleanLlr(testing.allocator, cw, 3);
        defer testing.allocator.free(llr);
        const back = try code.decodeSoft(testing.allocator, llr);
        defer testing.allocator.free(back);
        try testing.expectEqualSlices(u1, msg[0..n], back);
    }
}

test "bpsk mapping is sign-consistent with LLR polarity" {
    try testing.expectEqual(@as(i32, 1), RateHalfCode.bpsk(0));
    try testing.expectEqual(@as(i32, -1), RateHalfCode.bpsk(1));
    // A positive LLR and coded bit 0 must reinforce, never cancel.
    const m = RateHalfCode.bpsk(0);
    try testing.expect(m > 0);
    try testing.expectEqual(@as(i32, -1), RateHalfCode.bpsk(1));
}

test "output pairs depend on full K-bit register, not only the low bit" {
    const code = nasa_code;
    const a = code.outputPair(0b1000000);
    const b = code.outputPair(0b0000000);
    try testing.expect(a[0] != b[0] or a[1] != b[1]);
    try testing.expectEqual(@as(u1, 1), a[0]);
    try testing.expectEqual(@as(u1, 1), a[1]);
}

test "long pseudo-random message survives a clean channel" {
    const code = nasa_code;
    var msg: [211]u1 = undefined;
    var seed: u32 = 0xC0FFEE;
    for (&msg) |*b| {
        seed = seed *% 1664525 +% 1013904223;
        b.* = @intCast((seed >> 31) & 1);
    }
    const cw = try code.encode(testing.allocator, &msg);
    defer testing.allocator.free(cw);
    try testing.expectEqual(2 * (msg.len + 6), cw.len);
    const llr = try cleanLlr(testing.allocator, cw, 5);
    defer testing.allocator.free(llr);
    const back = try code.decodeSoft(testing.allocator, llr);
    defer testing.allocator.free(back);
    try testing.expectEqualSlices(u1, &msg, back);
}

test "weak confidence still decodes clean input deterministically" {
    const code = nasa_code;
    const msg = [_]u1{ 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1 };
    const cw = try code.encode(testing.allocator, &msg);
    defer testing.allocator.free(cw);
    const llr = try cleanLlr(testing.allocator, cw, 1);
    defer testing.allocator.free(llr);
    const a = try code.decodeSoft(testing.allocator, llr);
    defer testing.allocator.free(a);
    const b = try code.decodeSoft(testing.allocator, llr);
    defer testing.allocator.free(b);
    try testing.expectEqualSlices(u1, &msg, a);
    try testing.expectEqualSlices(u1, a, b);
}

test "encoder is not invariant to generator swap" {
    const msg = [_]u1{ 1, 0, 0, 0, 0, 0, 0 };
    const a = try nasa_code.encode(testing.allocator, &msg);
    defer testing.allocator.free(a);
    const swapped = RateHalfCode{ .gen1 = nasa_g2, .gen2 = nasa_g1, .k_bits = default_k };
    const b = try swapped.encode(testing.allocator, &msg);
    defer testing.allocator.free(b);
    // Same taps swapped: pairs are transposed, not identical, for this input.
    try testing.expect(a[0] == b[1] and a[1] == b[0]);
    try testing.expect(!std.mem.eql(u1, a, b));
}

test "bitWeight counts exactly" {
    const bits = [_]u1{ 1, 0, 1, 1, 0, 0, 1 };
    try testing.expectEqual(@as(u32, 4), bitWeight(&bits));
    const zeros = @as([9]u1, @splat(0));
    try testing.expectEqual(@as(u32, 0), bitWeight(&zeros));
}
