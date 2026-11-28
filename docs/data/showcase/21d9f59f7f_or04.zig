//! TOPIC: [information and coding theory] Hamming SEC-DED (72,64) ECC encoder/decoder with syndrome correction

const std = @import("std");

pub const SecDed = struct {
    pub const DATA_BITS: usize = 64;
    pub const CODEWORD_BITS: usize = 72;
    pub const PARITY_POS: u7 = 72;

    // Hamming check bits at powers of two (1,2,4,8,16,32,64); overall parity at 72.
    pub const check_positions = [_]u7{ 1, 2, 4, 8, 16, 32, 64 };

    // Data bits occupy the remaining non-power-of-two positions in 1..71.
    pub const data_positions: [64]u7 = blk: {
        var arr: [64]u7 = undefined;
        var di: usize = 0;
        var p: u7 = 1;
        while (p <= 71) : (p += 1) {
            const is_pow2 = (p & (p - 1)) == 0;
            if (is_pow2) continue;
            arr[di] = p;
            di += 1;
        }
        break :blk arr;
    };

    pub const ErrorType = enum { none, single_corrected, double_detected };

    pub const DecodeResult = struct {
        data: u64,
        error_type: ErrorType,
    };

    /// Encode 64 data bits into a 72-bit SEC-DED codeword (stored in u128).
    pub fn encode(data: u64) u128 {
        var cw: u128 = 0;
        var i: usize = 0;
        while (i < DATA_BITS) : (i += 1) {
            if ((data >> @intCast(i)) & 1 != 0) {
                cw |= @as(u128, 1) << (data_positions[i] - 1);
            }
        }
        // Seven Hamming check bits from data bits only.
        for (check_positions) |cp| {
            var parity: u1 = 0;
            for (data_positions) |dp| {
                if ((dp & cp) != 0) {
                    parity ^= @intCast((cw >> (dp - 1)) & 1);
                }
            }
            if (parity != 0) {
                cw |= @as(u128, 1) << (cp - 1);
            }
        }
        // Overall parity bit at position 72 (even total parity).
        var total: u1 = 0;
        var q: u7 = 1;
        while (q <= 71) : (q += 1) {
            total ^= @intCast((cw >> (q - 1)) & 1);
        }
        if (total != 0) {
            cw |= @as(u128, 1) << 71;
        }
        return cw;
    }

    /// Compute the 7-bit Hamming syndrome over positions 1..71 (excludes overall parity bit at 72).
    pub fn computeSyndrome(cw: u128) u7 {
        var syn: u7 = 0;
        for (check_positions, 0..) |cp, k| {
            var parity: u1 = 0;
            var q: u7 = 1;
            while (q <= 71) : (q += 1) {
                if ((q & cp) != 0) {
                    parity ^= @intCast((cw >> (q - 1)) & 1);
                }
            }
            if (parity != 0) {
                syn |= @as(u7, 1) << @intCast(k);
            }
        }
        return syn;
    }

    /// Overall parity of all 72 bits (0 = even, 1 = odd).
    pub fn overallParity(cw: u128) u1 {
        var total: u1 = 0;
        var q: u7 = 1;
        while (q <= 72) : (q += 1) {
            total ^= @intCast((cw >> (q - 1)) & 1);
        }
        return total;
    }

    /// Decode: correct single-bit errors, detect double-bit errors.
    pub fn decode(cw: u128) DecodeResult {
        const syn = computeSyndrome(cw);
        const total = overallParity(cw);

        var corrected = cw;
        var etype: ErrorType = .none;

        if (syn == 0 and total == 0) {
            etype = .none;
        } else if (syn != 0 and total == 1) {
            // Single-bit error in positions 1..71 (syndrome gives position)
            corrected ^= @as(u128, 1) << (syn - 1);
            etype = .single_corrected;
        } else if (syn == 0 and total == 1) {
            // Single-bit error in overall parity bit (position 72)
            corrected ^= @as(u128, 1) << 71;
            etype = .single_corrected;
        } else {
            // syn != 0 and total == 0: double-bit error detected
            etype = .double_detected;
        }

        var data: u64 = 0;
        var i: usize = 0;
        while (i < DATA_BITS) : (i += 1) {
            const pos = data_positions[i];
            if ((corrected >> (pos - 1)) & 1 != 0) {
                data |= @as(u64, 1) << @intCast(i);
            }
        }
        return .{ .data = data, .error_type = etype };
    }

    /// Flip a single bit at 1-indexed position `pos` (for testing).
    pub fn injectError(cw: u128, pos: u7) u128 {
        return cw ^ (@as(u128, 1) << (pos - 1));
    }
};

test "encode/decode round-trip for assorted data" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const vals = [_]u64{ 0, 1, 0xFFFFFFFFFFFFFFFF, 0xDEADBEEFCAFEBABE, 0x123456789ABCDEF0 };
    for (vals) |v| {
        const cw = SecDed.encode(v);
        const r = SecDed.decode(cw);
        try std.testing.expectEqual(v, r.data);
        try std.testing.expectEqual(SecDed.ErrorType.none, r.error_type);
    }
}

test "all 72 single-bit errors are corrected" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const data: u64 = 0xDEADBEEFCAFEBABE;
    const cw = SecDed.encode(data);
    var pos: u7 = 1;
    while (pos <= 72) : (pos += 1) {
        const bad = SecDed.injectError(cw, pos);
        const r = SecDed.decode(bad);
        try std.testing.expectEqual(data, r.data);
        try std.testing.expectEqual(SecDed.ErrorType.single_corrected, r.error_type);
    }
}

test "all double-bit error pairs are detected" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const data: u64 = 0x123456789ABCDEF0;
    const cw = SecDed.encode(data);
    var p1: u7 = 1;
    while (p1 <= 72) : (p1 += 1) {
        var p2: u7 = p1 + 1;
        while (p2 <= 72) : (p2 += 1) {
            var bad = SecDed.injectError(cw, p1);
            bad = SecDed.injectError(bad, p2);
            const r = SecDed.decode(bad);
            try std.testing.expectEqual(SecDed.ErrorType.double_detected, r.error_type);
        }
    }
}

test "codeword has even overall parity" {
    const gpa = std.testing.allocator;
    _ = gpa;
    var v: u64 = 0;
    while (v < 256) : (v += 1) {
        const cw = SecDed.encode(v *% 0x0101010101010101);
        try std.testing.expectEqual(@as(u1, 0), SecDed.overallParity(cw));
    }
}

test "syndrome of a valid codeword is zero" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const cw = SecDed.encode(0xAAAAAAAAAAAAAAAA);
    try std.testing.expectEqual(@as(u7, 0), SecDed.computeSyndrome(cw));
    try std.testing.expectEqual(@as(u1, 0), SecDed.overallParity(cw));
}

test "syndrome equals error position for single-bit errors in 1..71" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const cw = SecDed.encode(0x5555555555555555);
    var pos: u7 = 1;
    while (pos <= 71) : (pos += 1) {
        const bad = SecDed.injectError(cw, pos);
        try std.testing.expectEqual(pos, SecDed.computeSyndrome(bad));
    }
    // Position 72 (overall parity bit) is not covered by Hamming syndrome.
    const bad72 = SecDed.injectError(cw, 72);
    try std.testing.expectEqual(@as(u7, 0), SecDed.computeSyndrome(bad72));
}

test "data positions exclude check and parity positions" {
    const gpa = std.testing.allocator;
    _ = gpa;
    for (SecDed.data_positions) |dp| {
        try std.testing.expect(dp >= 1 and dp <= 71);
        try std.testing.expect(dp != 1 and dp != 2 and dp != 4 and dp != 8);
        try std.testing.expect(dp != 16 and dp != 32 and dp != 64);
    }
}

test "specific encoding of data=1" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const cw = SecDed.encode(1);
    try std.testing.expect((cw & 1) != 0); // c1
    try std.testing.expect((cw & 2) != 0); // c2
    try std.testing.expect((cw & 4) != 0); // data bit at position 3
    try std.testing.expect((cw & 8) == 0); // c4
    try std.testing.expect(((cw >> 71) & 1) != 0); // overall parity
}

test "round-trip for every single-bit data pattern" {
    const gpa = std.testing.allocator;
    _ = gpa;
    var i: usize = 0;
    while (i < 64) : (i += 1) {
        const data = @as(u64, 1) << @intCast(i);
        const cw = SecDed.encode(data);
        const r = SecDed.decode(cw);
        try std.testing.expectEqual(data, r.data);
        try std.testing.expectEqual(SecDed.ErrorType.none, r.error_type);
    }
}

test "errors in check bits are corrected" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const data: u64 = 0xFFFFFFFFFFFFFFFF;
    const cw = SecDed.encode(data);
    for (SecDed.check_positions) |cp| {
        const bad = SecDed.injectError(cw, cp);
        const r = SecDed.decode(bad);
        try std.testing.expectEqual(data, r.data);
        try std.testing.expectEqual(SecDed.ErrorType.single_corrected, r.error_type);
    }
}

test "error in overall parity bit is corrected" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const data: u64 = 0x0123456789ABCDEF;
    const cw = SecDed.encode(data);
    const bad = SecDed.injectError(cw, 72);
    const r = SecDed.decode(bad);
    try std.testing.expectEqual(data, r.data);
    try std.testing.expectEqual(SecDed.ErrorType.single_corrected, r.error_type);
}
