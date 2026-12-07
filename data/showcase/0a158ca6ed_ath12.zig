//! TOPIC: [symbolic and abstract math] Arbitrary-precision unsigned BigUint with Karatsuba multiplication and Knuth Algorithm D division

const std = @import("std");
const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;

const BASE_BITS: usize = 32;
const BASE: u64 = 1 << 32;
const KARATSUBA_THRESHOLD: usize = 6;

/// Result pair returned by [`BigUint.divMod`].
pub const DivModResult = struct {
    quotient: BigUint,
    remainder: BigUint,
};

/// Errors specific to BigUint operations (allocation errors are added inferred).
pub const BigUintError = error{
    DivisionByZero,
    SubtractionUnderflow,
    InvalidCharacter,
    EmptyInput,
    Overflow,
};

/// Arbitrary-precision unsigned integer.
///
/// Representation invariant:
/// - limbs are little-endian base 2^32 (`limbs[0]` is least significant);
/// - the most significant limb, when present, is non-zero (canonical trim);
/// - zero is represented by an empty limb slice.
/// Every public constructor and operation re-establishes this invariant.
pub const BigUint = struct {
    limbs: []u32,
    allocator: Allocator,

    /// Release the limb storage owned by this value.
    pub fn deinit(self: *BigUint) void {
        self.allocator.free(self.limbs);
        self.limbs = &.{};
    }

    /// Construct zero. The result owns empty storage and must be deinitialised.
    pub fn zero(allocator: Allocator) BigUint {
        return .{ .limbs = allocator.alloc(u32, 0) catch &.{}, .allocator = allocator };
    }

    /// Construct from a single 32-bit limb (zero if `value == 0`).
    pub fn fromU32(allocator: Allocator, value: u32) !BigUint {
        if (value == 0) return zero(allocator);
        const limbs = try allocator.alloc(u32, 1);
        limbs[0] = value;
        return .{ .limbs = limbs, .allocator = allocator };
    }

    /// Construct from a 64-bit word, splitting into at most two limbs.
    pub fn fromU64(allocator: Allocator, value: u64) !BigUint {
        if (value == 0) return zero(allocator);
        const lo: u32 = @truncate(value);
        const hi: u32 = @truncate(value >> 32);
        if (hi == 0) return fromU32(allocator, lo);
        const limbs = try allocator.alloc(u32, 2);
        limbs[0] = lo;
        limbs[1] = hi;
        return .{ .limbs = limbs, .allocator = allocator };
    }

    /// Copy `source` (little-endian limbs), trimming leading zero limbs.
    pub fn fromLimbs(allocator: Allocator, source: []const u32) !BigUint {
        const n = trimmedLen(source);
        if (n == 0) return zero(allocator);
        const limbs = try allocator.dupe(u32, source[0..n]);
        return .{ .limbs = limbs, .allocator = allocator };
    }

    /// Deep copy this value.
    pub fn clone(self: *const BigUint) !BigUint {
        return fromLimbs(self.allocator, self.limbs);
    }

    /// Number of significant limbs (0 for zero).
    pub fn limbLen(self: *const BigUint) usize {
        return trimmedLen(self.limbs);
    }

    /// True iff this value is zero.
    pub fn isZero(self: *const BigUint) bool {
        return trimmedLen(self.limbs) == 0;
    }

    /// True iff this value is odd.
    pub fn isOdd(self: *const BigUint) bool {
        return self.limbs.len != 0 and (self.limbs[0] & 1) == 1;
    }

    /// Number of bits needed to represent this value (0 for zero).
    pub fn bitLen(self: *const BigUint) usize {
        const n = trimmedLen(self.limbs);
        if (n == 0) return 0;
        const top = self.limbs[n - 1];
        return (n - 1) * BASE_BITS + (BASE_BITS - @as(usize, @intCast(@clz(top))));
    }

    /// Compare magnitudes: -1 if self < other, 0 if equal, 1 if greater.
    pub fn cmp(self: *const BigUint, other: *const BigUint) i32 {
        return sliceCmp(self.limbs, other.limbs);
    }

    /// Numeric equality.
    pub fn eql(self: *const BigUint, other: *const BigUint) bool {
        return self.cmp(other) == 0;
    }

    /// Convert to u64, or return `error.Overflow` when it does not fit.
    pub fn toU64(self: *const BigUint) BigUintError!u64 {
        const n = trimmedLen(self.limbs);
        if (n > 2) return error.Overflow;
        if (n == 0) return 0;
        var value: u64 = self.limbs[0];
        if (n == 2) value |= @as(u64, self.limbs[1]) << 32;
        return value;
    }

    /// Sum of two values (new allocation owned by the result).
    pub fn add(self: *const BigUint, other: *const BigUint) !BigUint {
        const limbs = try sliceAdd(self.allocator, self.limbs, other.limbs);
        return .{ .limbs = limbs, .allocator = self.allocator };
    }

    /// Difference `self - other`; error if `other > self`.
    pub fn sub(self: *const BigUint, other: *const BigUint) !BigUint {
        if (sliceCmp(self.limbs, other.limbs) < 0) return error.SubtractionUnderflow;
        const limbs = try sliceSub(self.allocator, self.limbs, other.limbs);
        return .{ .limbs = limbs, .allocator = self.allocator };
    }

    /// Schoolbook product (new allocation). Used below the Karatsuba
    /// threshold and as an independent reference in tests.
    pub fn mulNaive(self: *const BigUint, other: *const BigUint) !BigUint {
        const limbs = try sliceMulNaive(self.allocator, self.limbs, other.limbs);
        return .{ .limbs = limbs, .allocator = self.allocator };
    }

    /// Karatsuba product (new allocation): recursively splits operands in
    /// half, evaluates three half-size products, and recombines
    /// `z0 + (z1 - z0 - z2) * B^m + z2 * B^(2m)` in limb arithmetic.
    pub fn mulKaratsuba(self: *const BigUint, other: *const BigUint) !BigUint {
        const limbs = try sliceMulKaratsuba(self.allocator, self.limbs, other.limbs);
        return .{ .limbs = limbs, .allocator = self.allocator };
    }

    /// Default product: Karatsuba above the threshold, naive below it.
    pub fn mul(self: *const BigUint, other: *const BigUint) !BigUint {
        return self.mulKaratsuba(other);
    }

    /// Multiply by a 32-bit scalar (new allocation).
    pub fn mulSmall(self: *const BigUint, scalar: u32) !BigUint {
        const limbs = try sliceMulSmall(self.allocator, self.limbs, scalar);
        return .{ .limbs = limbs, .allocator = self.allocator };
    }

    /// Add a 32-bit scalar (new allocation).
    pub fn addSmall(self: *const BigUint, scalar: u32) !BigUint {
        const limbs = try sliceAddSmall(self.allocator, self.limbs, scalar);
        return .{ .limbs = limbs, .allocator = self.allocator };
    }

    /// Left shift by `bits` bits (new allocation).
    pub fn shlBits(self: *const BigUint, bits: usize) !BigUint {
        const limbs = try sliceShlBits(self.allocator, self.limbs, bits);
        return .{ .limbs = limbs, .allocator = self.allocator };
    }

    /// Right (logical) shift by `bits` bits; bits shifted out are lost.
    pub fn shrBits(self: *const BigUint, bits: usize) !BigUint {
        const limbs = try sliceShrBits(self.allocator, self.limbs, bits);
        return .{ .limbs = limbs, .allocator = self.allocator };
    }

    /// Quotient and remainder by Knuth Algorithm D (TAOCP vol. 2, §4.3.1):
    /// operands are normalised by a power-of-two shift so the divisor's top
    /// limb is at least 2^31, a two-limb estimate of each quotient limb is
    /// corrected using the divisor's second limb, the estimate is multiplied
    /// and subtracted, and a rare negative result is repaired by adding the
    /// divisor back. Single-limb divisors use the equivalent u64 fast path.
    pub fn divMod(self: *const BigUint, divisor: *const BigUint) (BigUintError || Allocator.Error)!DivModResult {
        try validateDivisor(divisor);
        const alloc = self.allocator;
        if (sliceCmp(self.limbs, divisor.limbs) < 0) {
            return .{
                .quotient = zero(alloc),
                .remainder = try fromLimbs(alloc, self.limbs),
            };
        }
        const n = divisor.limbs.len;
        if (n == 1) return divModSingleLimb(self, divisor.limbs[0]);

        const m = self.limbs.len - n;
        const shift: u5 = @intCast(@clz(divisor.limbs[n - 1]));
        const vn = try sliceShlBits(alloc, divisor.limbs, shift);
        defer alloc.free(vn);
        std.debug.assert(vn.len == n); // normalisation fills exactly n limbs

        var un = try alloc.alloc(u32, self.limbs.len + 1);
        @memset(un, 0);
        const un_shifted = try sliceShlBits(alloc, self.limbs, shift);
        defer alloc.free(un_shifted);
        @memcpy(un[0..un_shifted.len], un_shifted);

        var q = try alloc.alloc(u32, m + 1);
        @memset(q, 0);
        const v_top: u64 = vn[n - 1];
        const v_next: u64 = vn[n - 2];

        var j_signed: i64 = @intCast(m);
        while (j_signed >= 0) {
            const j: usize = @intCast(j_signed);
            const numerator: u64 = (@as(u64, un[j + n]) << 32) | un[j + n - 1];
            var qhat: u64 = numerator / v_top;
            var rhat: u64 = numerator % v_top;
            while (qhat >= BASE or qhat * v_next > BASE * rhat + @as(u64, un[j + n - 2])) {
                qhat -= 1;
                rhat += v_top;
                if (rhat >= BASE) break;
            }
            // Multiply and subtract: un[j .. j+n] -= qhat * vn.
            var borrow: u128 = 0;
            for (0..n) |i| {
                const p: u128 = @as(u128, qhat) * vn[i] + borrow;
                const p_low: u128 = p & 0xffff_ffff;
                const digit: i128 = @as(i128, un[j + i]) - @as(i128, @intCast(@as(u64, @truncate(p_low))));
                if (digit < 0) {
                    un[j + i] = @intCast(digit + @as(i128, @intCast(BASE)));
                    borrow = (p >> 32) + 1;
                } else {
                    un[j + i] = @intCast(digit);
                    borrow = p >> 32;
                }
            }
            const extra: i128 = @as(i128, un[j + n]) - @as(i128, @intCast(@as(u64, @truncate(borrow))));
            if (extra < 0) {
                // qhat was one too large: add the divisor back.
                qhat -= 1;
                var carry: u64 = 0;
                for (0..n) |i| {
                    const t: u64 = @as(u64, un[j + i]) + vn[i] + carry;
                    un[j + i] = @truncate(t);
                    carry = t >> 32;
                }
                const t_extra: u64 = @as(u64, @intCast(extra + @as(i128, @intCast(BASE)))) + carry;
                un[j + n] = @truncate(t_extra);
            } else {
                un[j + n] = @intCast(extra);
            }
            q[j] = @truncate(qhat);
            j_signed -= 1;
        }
        const rem_limbs = try sliceShrBits(alloc, un[0..n], shift);
        alloc.free(un);
        const q_limbs = try finishLimbs(alloc, q);
        return .{
            .quotient = .{ .limbs = q_limbs, .allocator = alloc },
            .remainder = .{ .limbs = rem_limbs, .allocator = alloc },
        };
    }

    /// Quotient only (`self / divisor`); see `divMod`.
    pub fn div(self: *const BigUint, divisor: *const BigUint) (BigUintError || Allocator.Error)!BigUint {
        var res = try self.divMod(divisor);
        defer res.remainder.deinit();
        return res.quotient;
    }

    /// Remainder only (`self % divisor`); see `divMod`.
    pub fn rem(self: *const BigUint, divisor: *const BigUint) (BigUintError || Allocator.Error)!BigUint {
        var res = try self.divMod(divisor);
        defer res.quotient.deinit();
        return res.remainder;
    }

    /// `self ^ exponent` by binary exponentiation.
    pub fn pow(self: *const BigUint, exponent: u64) !BigUint {
        var result = try fromU64(self.allocator, 1);
        errdefer result.deinit();
        if (exponent == 0) return result;
        var base = try self.clone();
        defer base.deinit();
        var e = exponent;
        while (e > 0) {
            if ((e & 1) == 1) {
                const next = try result.mul(&base);
                result.deinit();
                result = next;
            }
            e >>= 1;
            if (e > 0) {
                const squared = try base.mul(&base);
                base.deinit();
                base = squared;
            }
        }
        return result;
    }

    /// `n!` for this process (static constructor): 0! = 1.
    pub fn factorial(allocator: Allocator, n: u32) !BigUint {
        var result = try fromU64(allocator, 1);
        errdefer result.deinit();
        var k: u32 = 2;
        while (k <= n) {
            const next = try result.mulSmall(k);
            result.deinit();
            result = next;
            k += 1;
        }
        return result;
    }

    /// Greatest common divisor of `a` and `b` by Euclid's algorithm.
    /// gcd(0, 0) is defined here as 0; gcd(0, b) = b.
    pub fn gcd(a: *const BigUint, b: *const BigUint) !BigUint {
        var x = try a.clone();
        errdefer x.deinit();
        var y = try b.clone();
        errdefer y.deinit();
        while (!y.isZero()) {
            const r = try x.rem(&y);
            x.deinit();
            x = y;
            y = r;
        }
        y.deinit();
        return x;
    }

    /// Parse a decimal string (only ASCII digits; leading zeros allowed).
    pub fn fromDecimal(allocator: Allocator, text: []const u8) !BigUint {
        if (text.len == 0) return error.EmptyInput;
        var result = zero(allocator);
        errdefer result.deinit();
        for (text) |ch| {
            if (ch < '0' or ch > '9') return error.InvalidCharacter;
            var scaled = try result.mulSmall(10);
            result.deinit();
            const digit: u32 = ch - '0';
            if (digit != 0) {
                const next = try scaled.addSmall(digit);
                scaled.deinit();
                result = next;
            } else {
                result = scaled;
            }
        }
        return result;
    }

    /// Format in decimal (new allocation, caller frees). Zero formats as "0".
    pub fn toDecimal(self: *const BigUint) ![]u8 {
        const alloc = self.allocator;
        if (self.isZero()) return alloc.dupe(u8, "0");
        var current = try self.clone();
        defer current.deinit();
        var chunks: std.ArrayList(u32) = .empty;
        defer chunks.deinit(alloc);
        const chunk_base: u32 = 1_000_000_000;
        while (!current.isZero()) {
            const r = divModSmallInPlace(&current, chunk_base);
            try chunks.append(alloc, r);
        }
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(alloc);
        var idx: usize = chunks.items.len;
        while (idx > 0) {
            idx -= 1;
            const chunk = chunks.items[idx];
            if (idx == chunks.items.len - 1) {
                try appendU32Decimal(&out, alloc, chunk);
            } else {
                try appendPadded9(&out, alloc, chunk);
            }
        }
        return out.toOwnedSlice(alloc);
    }
};

fn validateDivisor(divisor: *const BigUint) BigUintError!void {
    if (divisor.isZero()) return error.DivisionByZero;
}

fn divModSingleLimb(self: *const BigUint, d: u32) !DivModResult {
    const alloc = self.allocator;
    var q = try alloc.alloc(u32, self.limbs.len);
    @memset(q, 0);
    var rem: u64 = 0;
    var i: usize = self.limbs.len;
    while (i > 0) {
        i -= 1;
        const cur: u64 = (rem << 32) | self.limbs[i];
        q[i] = @truncate(cur / d);
        rem = cur % d;
    }
    const q_trimmed = try finishLimbs(alloc, q);
    var r = try BigUint.fromU32(alloc, @truncate(rem));
    std.debug.assert(r.limbLen() <= 1);
    _ = &r;
    return .{ .quotient = .{ .limbs = q_trimmed, .allocator = alloc }, .remainder = r };
}

/// Divide limbs in place by a small scalar; returns the remainder.
/// `value` must be kept trimmed by the caller afterwards if needed;
/// here we only use it until its trimmed length reaches zero.
fn divModSmallInPlace(value: *BigUint, d: u32) u32 {
    var rem: u64 = 0;
    var i: usize = trimmedLen(value.limbs);
    while (i > 0) {
        i -= 1;
        const cur: u64 = (rem << 32) | value.limbs[i];
        value.limbs[i] = @truncate(cur / d);
        rem = cur % d;
    }
    // Physical length is unchanged; logical trimming is by trimmedLen.
    return @truncate(rem);
}

fn appendU32Decimal(out: *std.ArrayList(u8), alloc: Allocator, value: u32) !void {
    var buf: [10]u8 = undefined;
    var v = value;
    var pos: usize = buf.len;
    while (v > 0) {
        pos -= 1;
        buf[pos] = @intCast('0' + (v % 10));
        v /= 10;
    }
    try out.appendSlice(alloc, buf[pos..]);
}

fn appendPadded9(out: *std.ArrayList(u8), alloc: Allocator, value: u32) !void {
    var v = value;
    var digits: [9]u8 = undefined;
    var i: usize = 9;
    while (i > 0) {
        i -= 1;
        digits[i] = @intCast('0' + (v % 10));
        v /= 10;
    }
    try out.appendSlice(alloc, &digits);
}

/// Effective (trimmed) length of a limb slice.
fn trimmedLen(limbs: []const u32) usize {
    var n = limbs.len;
    while (n > 0 and limbs[n - 1] == 0) n -= 1;
    return n;
}

/// Shrink/trim a freshly allocated buffer to its trimmed exact allocation.
fn finishLimbs(alloc: Allocator, buf: []u32) ![]u32 {
    const n = trimmedLen(buf);
    if (n == 0) {
        alloc.free(buf);
        return alloc.alloc(u32, 0);
    }
    if (n < buf.len) return alloc.realloc(buf, n);
    return buf;
}

fn sliceCmp(a: []const u32, b: []const u32) i32 {
    const na = trimmedLen(a);
    const nb = trimmedLen(b);
    if (na < nb) return -1;
    if (na > nb) return 1;
    var i: usize = na;
    while (i > 0) {
        i -= 1;
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    return 0;
}

fn sliceAdd(alloc: Allocator, a: []const u32, b: []const u32) ![]u32 {
    const na = trimmedLen(a);
    const nb = trimmedLen(b);
    const n = @max(na, nb);
    const buf = try alloc.alloc(u32, n + 1);
    var carry: u64 = 0;
    for (0..n) |i| {
        const av: u64 = if (i < na) a[i] else 0;
        const bv: u64 = if (i < nb) b[i] else 0;
        const t = av + bv + carry;
        buf[i] = @truncate(t);
        carry = t >> 32;
    }
    buf[n] = @truncate(carry);
    return finishLimbs(alloc, buf);
}

fn sliceSub(alloc: Allocator, a: []const u32, b: []const u32) ![]u32 {
    const na = trimmedLen(a);
    const nb = trimmedLen(b);
    const buf = try alloc.alloc(u32, na);
    var borrow: i64 = 0;
    for (0..na) |i| {
        const bv: i64 = if (i < nb) b[i] else 0;
        var diff: i64 = @as(i64, a[i]) - bv - borrow;
        if (diff < 0) {
            diff += @as(i64, @intCast(BASE));
            borrow = 1;
        } else {
            borrow = 0;
        }
        buf[i] = @intCast(diff);
    }
    std.debug.assert(borrow == 0);
    return finishLimbs(alloc, buf);
}

fn sliceMulNaive(alloc: Allocator, a_in: []const u32, b_in: []const u32) ![]u32 {
    const na = trimmedLen(a_in);
    const nb = trimmedLen(b_in);
    if (na == 0 or nb == 0) return alloc.alloc(u32, 0);
    const a = a_in[0..na];
    const b = b_in[0..nb];
    const buf = try alloc.alloc(u32, na + nb);
    @memset(buf, 0);
    for (a, 0..) |av, i| {
        if (av == 0) continue;
        var carry: u64 = 0;
        for (b, 0..) |bv, j| {
            const t: u64 = @as(u64, buf[i + j]) + @as(u64, av) * bv + carry;
            buf[i + j] = @truncate(t);
            carry = t >> 32;
        }
        var k = i + nb;
        while (carry > 0) {
            const t: u64 = @as(u64, buf[k]) + carry;
            buf[k] = @truncate(t);
            carry = t >> 32;
            k += 1;
        }
    }
    return finishLimbs(alloc, buf);
}

fn sliceMulSmall(alloc: Allocator, a_in: []const u32, scalar: u32) ![]u32 {
    const na = trimmedLen(a_in);
    if (na == 0 or scalar == 0) return alloc.alloc(u32, 0);
    const buf = try alloc.alloc(u32, na + 1);
    var carry: u64 = 0;
    for (0..na) |i| {
        const t: u64 = @as(u64, a_in[i]) * scalar + carry;
        buf[i] = @truncate(t);
        carry = t >> 32;
    }
    buf[na] = @truncate(carry);
    return finishLimbs(alloc, buf);
}

fn sliceAddSmall(alloc: Allocator, a_in: []const u32, scalar: u32) ![]u32 {
    const na = trimmedLen(a_in);
    const buf = try alloc.alloc(u32, na + 1);
    var carry: u64 = scalar;
    for (0..na) |i| {
        const t: u64 = @as(u64, a_in[i]) + carry;
        buf[i] = @truncate(t);
        carry = t >> 32;
    }
    buf[na] = @truncate(carry);
    return finishLimbs(alloc, buf);
}

fn sliceShlBits(alloc: Allocator, a_in: []const u32, bits: usize) ![]u32 {
    const na = trimmedLen(a_in);
    if (na == 0) return alloc.alloc(u32, 0);
    const limb_shift = bits / BASE_BITS;
    const bit_shift: u5 = @intCast(bits % BASE_BITS);
    const buf = try alloc.alloc(u32, na + limb_shift + 1);
    @memset(buf, 0);
    if (bit_shift == 0) {
        @memcpy(buf[limb_shift .. limb_shift + na], a_in[0..na]);
    } else {
        var carry: u32 = 0;
        for (0..na) |i| {
            const v = a_in[i];
            buf[limb_shift + i] = (v << bit_shift) | carry;
            carry = v >> @as(u5, @intCast(32 - @as(usize, @intCast(bit_shift))));
        }
        buf[limb_shift + na] = carry;
    }
    return finishLimbs(alloc, buf);
}

fn sliceShrBits(alloc: Allocator, a_in: []const u32, bits: usize) ![]u32 {
    const na = trimmedLen(a_in);
    if (na == 0) return alloc.alloc(u32, 0);
    const limb_shift = bits / BASE_BITS;
    if (limb_shift >= na) return alloc.alloc(u32, 0);
    const bit_shift: u5 = @intCast(bits % BASE_BITS);
    const out_len = na - limb_shift;
    const buf = try alloc.alloc(u32, out_len);
    if (bit_shift == 0) {
        @memcpy(buf, a_in[limb_shift..na]);
    } else {
        var i: usize = out_len;
        while (i > 0) {
            i -= 1;
            const src = limb_shift + i;
            var v: u32 = a_in[src] >> bit_shift;
            if (src + 1 < na) v |= a_in[src + 1] << @as(u5, @intCast(32 - @as(usize, @intCast(bit_shift))));
            buf[i] = v;
        }
    }
    return finishLimbs(alloc, buf);
}

/// Add `src` into `dst` starting at limb `offset` (dst must be large enough).
fn addInto(dst: []u32, src: []const u32, offset: usize) void {
    var carry: u64 = 0;
    for (src, 0..) |sv, i| {
        const t: u64 = @as(u64, dst[offset + i]) + sv + carry;
        dst[offset + i] = @truncate(t);
        carry = t >> 32;
    }
    var k = offset + src.len;
    while (carry > 0) {
        const t: u64 = @as(u64, dst[k]) + carry;
        dst[k] = @truncate(t);
        carry = t >> 32;
        k += 1;
    }
}

fn sliceMulKaratsuba(alloc: Allocator, a_in: []const u32, b_in: []const u32) ![]u32 {
    const na = trimmedLen(a_in);
    const nb = trimmedLen(b_in);
    if (na == 0 or nb == 0) return alloc.alloc(u32, 0);
    const a = a_in[0..na];
    const b = b_in[0..nb];
    if (@min(na, nb) <= KARATSUBA_THRESHOLD) return sliceMulNaive(alloc, a, b);

    const n = @max(na, nb);
    const m = n / 2;
    const a0 = a[0..@min(m, na)];
    const a1 = if (na > m) a[m..na] else &.{};
    const b0 = b[0..@min(m, nb)];
    const b1 = if (nb > m) b[m..nb] else &.{};

    const z0 = try sliceMulKaratsuba(alloc, a0, b0);
    defer alloc.free(z0);
    const z2 = try sliceMulKaratsuba(alloc, a1, b1);
    defer alloc.free(z2);
    const sum_a = try sliceAdd(alloc, a0, a1);
    defer alloc.free(sum_a);
    const sum_b = try sliceAdd(alloc, b0, b1);
    defer alloc.free(sum_b);
    const main_prod = try sliceMulKaratsuba(alloc, sum_a, sum_b);
    defer alloc.free(main_prod);
    const z0z2 = try sliceAdd(alloc, z0, z2);
    defer alloc.free(z0z2);
    const middle = try sliceSub(alloc, main_prod, z0z2);
    defer alloc.free(middle);

    const total = na + nb + 1;
    const buf = try alloc.alloc(u32, total);
    @memset(buf, 0);
    addInto(buf, z0, 0);
    addInto(buf, middle, m);
    addInto(buf, z2, 2 * m);
    return finishLimbs(alloc, buf);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "zero, small values, and canonical trimming" {
    const alloc = std.testing.allocator;
    var z = BigUint.zero(alloc);
    defer z.deinit();
    try expect(z.isZero());
    try expectEqual(@as(usize, 0), z.bitLen());
    try expectEqual(@as(usize, 0), z.limbLen());
    try expectEqual(@as(u64, 0), try z.toU64());

    var v = try BigUint.fromLimbs(alloc, &.{ 1, 2, 0, 0, 0 });
    defer v.deinit();
    try expectEqual(@as(usize, 2), v.limbLen());
    try expectEqual(@as(usize, 34), v.bitLen());

    var top = try BigUint.fromU32(alloc, 0x8000_0000);
    defer top.deinit();
    try expectEqual(@as(usize, 32), top.bitLen());
    try expect(top.isOdd() == false);

    var one = try BigUint.fromU64(alloc, 1);
    defer one.deinit();
    try expect(one.isOdd());
    try expectEqual(@as(u64, 1), try one.toU64());
}

test "toU64 boundaries and overflow" {
    const alloc = std.testing.allocator;
    var max64 = try BigUint.fromU64(alloc, std.math.maxInt(u64));
    defer max64.deinit();
    try expectEqual(std.math.maxInt(u64), try max64.toU64());
    try expectEqual(@as(usize, 64), max64.bitLen());

    var too_big = try BigUint.fromLimbs(alloc, &.{ 0, 0, 1 });
    defer too_big.deinit();
    try expectError(error.Overflow, too_big.toU64());
    // 2^64 exactly overflows too.
    var pow64 = try BigUint.fromLimbs(alloc, &.{ 0, 0, 1 });
    defer pow64.deinit();
    try expectEqual(@as(usize, 65), pow64.bitLen());
}

test "addition carries across limbs" {
    const alloc = std.testing.allocator;
    var a = try BigUint.fromU64(alloc, std.math.maxInt(u64));
    defer a.deinit();
    var one = try BigUint.fromU64(alloc, 1);
    defer one.deinit();
    var sum = try a.add(&one);
    defer sum.deinit();
    try expectEqual(@as(usize, 65), sum.bitLen());
    const s = try sum.toDecimal();
    defer alloc.free(s);
    try expectEqualStrings("18446744073709551616", s);

    var all_ones = try BigUint.fromLimbs(alloc, &.{ 0xffff_ffff, 0xffff_ffff, 0xffff_ffff });
    defer all_ones.deinit();
    var plus = try all_ones.add(&one);
    defer plus.deinit();
    try expectEqual(@as(usize, 4), plus.limbLen());
    try expectEqual(@as(u32, 1), plus.limbs[3]);
    try expectEqual(@as(u32, 0), plus.limbs[0]);
}

test "subtraction borrows and underflow is an error" {
    const alloc = std.testing.allocator;
    var big = try BigUint.fromDecimal(alloc, "18446744073709551616");
    defer big.deinit();
    var one = try BigUint.fromU64(alloc, 1);
    defer one.deinit();
    var diff = try big.sub(&one);
    defer diff.deinit();
    try expectEqual(std.math.maxInt(u64), try diff.toU64());

    try expectError(error.SubtractionUnderflow, one.sub(&big));

    var same = try big.sub(&big);
    defer same.deinit();
    try expect(same.isZero());
    try expectEqual(@as(usize, 0), same.limbLen());
}

test "comparison ordering including different lengths" {
    const alloc = std.testing.allocator;
    var a = try BigUint.fromU64(alloc, 10);
    defer a.deinit();
    var b = try BigUint.fromU64(alloc, 10);
    defer b.deinit();
    var c = try BigUint.fromU64(alloc, 11);
    defer c.deinit();
    var d = try BigUint.fromDecimal(alloc, "99999999999999999999999999");
    defer d.deinit();
    try expectEqual(@as(i32, 0), a.cmp(&b));
    try expect(a.eql(&b));
    try expectEqual(@as(i32, -1), a.cmp(&c));
    try expectEqual(@as(i32, 1), c.cmp(&a));
    try expectEqual(@as(i32, -1), c.cmp(&d));
    try expectEqual(@as(i32, 1), d.cmp(&c));
    try expect(!a.eql(&c));
}

test "naive multiplication known values including zero and one" {
    const alloc = std.testing.allocator;
    var max32 = try BigUint.fromU32(alloc, 0xffff_ffff);
    defer max32.deinit();
    var sq = try max32.mulNaive(&max32);
    defer sq.deinit();
    const s = try sq.toDecimal();
    defer alloc.free(s);
    try expectEqualStrings("18446744065119617025", s);

    var zero = BigUint.zero(alloc);
    defer zero.deinit();
    var prod0 = try max32.mul(&zero);
    defer prod0.deinit();
    try expect(prod0.isZero());

    var one = try BigUint.fromU64(alloc, 1);
    defer one.deinit();
    var prod1 = try max32.mul(&one);
    defer prod1.deinit();
    try expect(prod1.eql(&max32));
    try expectEqual(@as(u64, 0xffff_ffff), try prod1.toU64());
}

test "karatsuba matches naive on many deterministic shapes" {
    const alloc = std.testing.allocator;
    var state: u64 = 0x9e37_79b9_7f4a_7c15;
    // Sizes stride across the Karatsuba threshold and unequal lengths.
    const sizes = [_][2]usize{ .{ 1, 1 }, .{ 2, 3 }, .{ 6, 6 }, .{ 7, 7 }, .{ 7, 13 }, .{ 13, 7 }, .{ 16, 16 }, .{ 25, 9 }, .{ 40, 40 }, .{ 33, 65 } };
    for (sizes) |sz| {
        const la = try alloc.alloc(u32, sz[0]);
        defer alloc.free(la);
        const lb = try alloc.alloc(u32, sz[1]);
        defer alloc.free(lb);
        for (la) |*p| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            p.* = @truncate(state >> 32);
        }
        for (lb) |*p| {
            state = state *% 6364136223846793005 +% 1442695040888963407;
            p.* = @truncate(state >> 32);
        }
        // Force non-zero top limbs so sizes are genuine.
        la[sz[0] - 1] |= 0x8000_0000;
        lb[sz[1] - 1] |= 0x8000_0000;
        var a = try BigUint.fromLimbs(alloc, la);
        defer a.deinit();
        var b = try BigUint.fromLimbs(alloc, lb);
        defer b.deinit();
        var naive = try a.mulNaive(&b);
        defer naive.deinit();
        var kara = try a.mulKaratsuba(&b);
        defer kara.deinit();
        try expect(naive.eql(&kara));
        try expect(naive.limbLen() == sz[0] + sz[1] or naive.limbLen() == sz[0] + sz[1] - 1);
    }
}

test "karatsuba with zero limbs inside operands" {
    const alloc = std.testing.allocator;
    var a = try BigUint.fromLimbs(alloc, &.{ 0, 0, 0, 5, 0, 0, 7 });
    defer a.deinit();
    var b = try BigUint.fromLimbs(alloc, &.{ 3, 0, 1, 0, 0, 0, 0, 2 });
    defer b.deinit();
    var naive = try a.mulNaive(&b);
    defer naive.deinit();
    var kara = try a.mulKaratsuba(&b);
    defer kara.deinit();
    try expect(naive.eql(&kara));
    var swapped = try b.mulKaratsuba(&a);
    defer swapped.deinit();
    try expect(swapped.eql(&naive));
}

test "multiplication algebraic invariants: commutativity and distributivity" {
    const alloc = std.testing.allocator;
    var a = try BigUint.fromDecimal(alloc, "123456789012345678901234567890");
    defer a.deinit();
    var b = try BigUint.fromDecimal(alloc, "98765432109876543210987654321");
    defer b.deinit();
    var c = try BigUint.fromU64(alloc, 12345);
    defer c.deinit();
    var ab = try a.mul(&b);
    defer ab.deinit();
    var ba = try b.mul(&a);
    defer ba.deinit();
    try expect(ab.eql(&ba));

    var a_plus_b = try a.add(&b);
    defer a_plus_b.deinit();
    var lhs = try a_plus_b.mul(&c);
    defer lhs.deinit();
    var ac = try a.mul(&c);
    defer ac.deinit();
    var bc = try b.mul(&c);
    defer bc.deinit();
    var rhs = try ac.add(&bc);
    defer rhs.deinit();
    try expect(lhs.eql(&rhs));
}

test "divmod exact known values" {
    const alloc = std.testing.allocator;
    var dividend = try BigUint.fromDecimal(alloc, "1000000000000000000000000000000"); // 10^30
    defer dividend.deinit();
    var divisor = try BigUint.fromU64(alloc, 7);
    defer divisor.deinit();
    var res = try dividend.divMod(&divisor);
    defer res.quotient.deinit();
    defer res.remainder.deinit();
    const qs = try res.quotient.toDecimal();
    defer alloc.free(qs);
    try expectEqualStrings("142857142857142857142857142857", qs);
    try expectEqual(@as(u64, 1), try res.remainder.toU64()); // 10^30 mod 7 = 1

    // (2^128 - 1) / (2^64 - 1) = 2^64 + 1 exactly.
    var top = try BigUint.fromLimbs(alloc, &.{ 0xffff_ffff, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff });
    defer top.deinit();
    var d2 = try BigUint.fromU64(alloc, std.math.maxInt(u64));
    defer d2.deinit();
    var res2 = try top.divMod(&d2);
    defer res2.quotient.deinit();
    defer res2.remainder.deinit();
    try expect(res2.remainder.isZero());
    try expectEqual(@as(usize, 3), res2.quotient.limbLen());
    try expectEqual(@as(u32, 1), res2.quotient.limbs[0]);
    try expectEqual(@as(u32, 0), res2.quotient.limbs[1]);
    try expectEqual(@as(u32, 1), res2.quotient.limbs[2]);
    try expectError(error.Overflow, res2.quotient.toU64());
}

test "divmod by zero and smaller dividend" {
    const alloc = std.testing.allocator;
    var a = try BigUint.fromU64(alloc, 5);
    defer a.deinit();
    var zero = BigUint.zero(alloc);
    defer zero.deinit();
    try expectError(error.DivisionByZero, a.divMod(&zero));
    try expectError(error.DivisionByZero, zero.divMod(&zero));

    var nine = try BigUint.fromU64(alloc, 9);
    defer nine.deinit();
    var res = try a.divMod(&nine);
    defer res.quotient.deinit();
    defer res.remainder.deinit();
    try expect(res.quotient.isZero());
    try expect(res.remainder.eql(&a));
}

test "divmod identity on deterministic pseudo-random operands" {
    const alloc = std.testing.allocator;
    var state: u64 = 0x1234_5678_9abc_def0;
    const cases = [_][2]usize{ .{ 1, 1 }, .{ 5, 1 }, .{ 5, 3 }, .{ 12, 4 }, .{ 20, 7 }, .{ 40, 13 }, .{ 9, 9 }, .{ 3, 8 } };
    for (cases) |cs| {
        const la = try alloc.alloc(u32, cs[0]);
        defer alloc.free(la);
        const lb = try alloc.alloc(u32, cs[1]);
        defer alloc.free(lb);
        for (la) |*p| {
            state = state *% 2862933555777941757 +% 3037000493;
            p.* = @truncate(state >> 29);
        }
        for (lb) |*p| {
            state = state *% 2862933555777941757 +% 3037000493;
            p.* = @truncate(state >> 29);
        }
        la[cs[0] - 1] |= 0x8000_0000;
        lb[cs[1] - 1] |= 0x4000_0000;
        var a = try BigUint.fromLimbs(alloc, la);
        defer a.deinit();
        var b = try BigUint.fromLimbs(alloc, lb);
        defer b.deinit();
        var res = try a.divMod(&b);
        defer res.quotient.deinit();
        defer res.remainder.deinit();
        try expect(res.remainder.cmp(&b) < 0);
        var qb = try res.quotient.mul(&b);
        defer qb.deinit();
        var rebuilt = try qb.add(&res.remainder);
        defer rebuilt.deinit();
        try expect(rebuilt.eql(&a));
    }
}

test "pow known values and exponent laws" {
    const alloc = std.testing.allocator;
    var two = try BigUint.fromU64(alloc, 2);
    defer two.deinit();
    var p100 = try two.pow(100);
    defer p100.deinit();
    const s = try p100.toDecimal();
    defer alloc.free(s);
    try expectEqualStrings("1267650600228229401496703205376", s);
    try expectEqual(@as(usize, 101), p100.bitLen());

    var p0 = try two.pow(0);
    defer p0.deinit();
    try expectEqual(@as(u64, 1), try p0.toU64());

    var three = try BigUint.fromU64(alloc, 3);
    defer three.deinit();
    var p10 = try three.pow(10);
    defer p10.deinit();
    try expectEqual(@as(u64, 59049), try p10.toU64());

    // 2^64 * 2^36 = 2^100
    var p64 = try two.pow(64);
    defer p64.deinit();
    var p36 = try two.pow(36);
    defer p36.deinit();
    var prod = try p64.mul(&p36);
    defer prod.deinit();
    try expect(prod.eql(&p100));
}

test "factorials known values" {
    const alloc = std.testing.allocator;
    var f0 = try BigUint.factorial(alloc, 0);
    defer f0.deinit();
    try expectEqual(@as(u64, 1), try f0.toU64());
    var f20 = try BigUint.factorial(alloc, 20);
    defer f20.deinit();
    const s20 = try f20.toDecimal();
    defer alloc.free(s20);
    try expectEqualStrings("2432902008176640000", s20);
    var f25 = try BigUint.factorial(alloc, 25);
    defer f25.deinit();
    const s25 = try f25.toDecimal();
    defer alloc.free(s25);
    try expectEqualStrings("15511210043330985984000000", s25);
    try expect(f25.cmp(&f20) > 0);
}

test "gcd known values and edge cases" {
    const alloc = std.testing.allocator;
    var a = try BigUint.fromU64(alloc, 1071);
    defer a.deinit();
    var b = try BigUint.fromU64(alloc, 462);
    defer b.deinit();
    var g = try BigUint.gcd(&a, &b);
    defer g.deinit();
    try expectEqual(@as(u64, 21), try g.toU64());

    var zero = BigUint.zero(alloc);
    defer zero.deinit();
    var g2 = try BigUint.gcd(&zero, &b);
    defer g2.deinit();
    try expect(g2.eql(&b));
    var g3 = try BigUint.gcd(&zero, &zero);
    defer g3.deinit();
    try expect(g3.isZero());

    // gcd(2^100, 2^64) = 2^64 ; gcd of distinct large primes-ish powers of two / three.
    var big_a = try BigUint.fromDecimal(alloc, "1267650600228229401496703205376");
    defer big_a.deinit();
    var big_b = try BigUint.fromU64(alloc, 1 << 10);
    defer big_b.deinit();
    var g4 = try BigUint.gcd(&big_a, &big_b);
    defer g4.deinit();
    try expectEqual(@as(u64, 1024), try g4.toU64());
}

test "bit shifts round trips and known values" {
    const alloc = std.testing.allocator;
    var v = try BigUint.fromU64(alloc, 1);
    defer v.deinit();
    var shifted = try v.shlBits(100);
    defer shifted.deinit();
    try expectEqual(@as(usize, 101), shifted.bitLen());
    var back = try shifted.shrBits(100);
    defer back.deinit();
    try expect(back.eql(&v));

    var w = try BigUint.fromLimbs(alloc, &.{ 0x1234_5678, 0x9abc_def0 });
    defer w.deinit();
    var left = try w.shlBits(4);
    defer left.deinit();
    try expectEqual(@as(u32, 0x2345_6780), left.limbs[0]);
    var right = try w.shrBits(4);
    defer right.deinit();
    try expectEqual(@as(u32, 0x0123_4567), right.limbs[0]);
    var round = try right.shlBits(4);
    defer round.deinit();
    var masked = try w.shrBits(4);
    defer masked.deinit();
    var masked_back = try masked.shlBits(4);
    defer masked_back.deinit();
    try expect(round.eql(&masked_back));

    var gone = try w.shrBits(1000);
    defer gone.deinit();
    try expect(gone.isZero());
    var same = try w.shlBits(0);
    defer same.deinit();
    try expect(same.eql(&w));
    var same2 = try w.shrBits(0);
    defer same2.deinit();
    try expect(same2.eql(&w));

    var l32 = try w.shlBits(32);
    defer l32.deinit();
    try expectEqual(@as(usize, 3), l32.limbLen());
    try expectEqual(@as(u32, 0), l32.limbs[0]);
    try expectEqual(@as(u32, 0x1234_5678), l32.limbs[1]);
    var r32 = try w.shrBits(32);
    defer r32.deinit();
    try expectEqual(@as(usize, 1), r32.limbLen());
    try expectEqual(@as(u32, 0x9abc_def0), r32.limbs[0]);
    var l63 = try w.shlBits(63);
    defer l63.deinit();
    try expectEqual(@as(usize, 127), l63.bitLen());
}

test "decimal parsing errors and round trips" {
    const alloc = std.testing.allocator;
    try expectError(error.EmptyInput, BigUint.fromDecimal(alloc, ""));
    try expectError(error.InvalidCharacter, BigUint.fromDecimal(alloc, "12a3"));
    try expectError(error.InvalidCharacter, BigUint.fromDecimal(alloc, "-5"));
    try expectError(error.InvalidCharacter, BigUint.fromDecimal(alloc, " 12"));

    var v = try BigUint.fromDecimal(alloc, "000123456789000000000000000001");
    defer v.deinit();
    const s = try v.toDecimal();
    defer alloc.free(s);
    try expectEqualStrings("123456789000000000000000001", s);

    var zero = try BigUint.fromDecimal(alloc, "0000");
    defer zero.deinit();
    try expect(zero.isZero());
    const zs = try zero.toDecimal();
    defer alloc.free(zs);
    try expectEqualStrings("0", zs);

    var big = try BigUint.factorial(alloc, 50);
    defer big.deinit();
    const bs = try big.toDecimal();
    defer alloc.free(bs);
    try expectEqualStrings("30414093201713378043612608166064768844377641568960512000000000000", bs);
}

test "mulSmall and addSmall" {
    const alloc = std.testing.allocator;
    var v = try BigUint.fromU32(alloc, 0xffff_ffff);
    defer v.deinit();
    var m = try v.mulSmall(0xffff_ffff);
    defer m.deinit();
    const s = try m.toDecimal();
    defer alloc.free(s);
    try expectEqualStrings("18446744065119617025", s);

    var z = try v.mulSmall(0);
    defer z.deinit();
    try expect(z.isZero());

    var a = try v.addSmall(1);
    defer a.deinit();
    try expectEqual(@as(u64, 0x1_0000_0000), try a.toU64());

    var b = try v.addSmall(0);
    defer b.deinit();
    try expect(b.eql(&v));
}

test "decimal chunk padding at powers of ten" {
    const alloc = std.testing.allocator;
    const cases = [_][]const u8{ "1000000005", "1002003004005", "1000000000000000000", "999999999999999999" };
    for (cases) |text| {
        var v = try BigUint.fromDecimal(alloc, text);
        defer v.deinit();
        const s = try v.toDecimal();
        defer alloc.free(s);
        try expectEqualStrings(text, s);
    }
}

test "clone independence and pow zero one bases" {
    const alloc = std.testing.allocator;
    var v = try BigUint.fromU64(alloc, 42);
    defer v.deinit();
    var c = try v.clone();
    defer c.deinit();
    c.limbs[0] = 7;
    try expectEqual(@as(u64, 42), try v.toU64());
    try expectEqual(@as(u64, 7), try c.toU64());
    try expect(!v.isOdd());
    try expect(c.isOdd());
    var z = BigUint.zero(alloc);
    defer z.deinit();
    var z0 = try z.pow(0);
    defer z0.deinit();
    try expectEqual(@as(u64, 1), try z0.toU64());
    var z5 = try z.pow(5);
    defer z5.deinit();
    try expect(z5.isZero());
    var one = try BigUint.fromU64(alloc, 1);
    defer one.deinit();
    var o99 = try one.pow(99);
    defer o99.deinit();
    try expectEqual(@as(u64, 1), try o99.toU64());
}

test "exact division and division by one and self" {
    const alloc = std.testing.allocator;
    var dividend = try BigUint.fromLimbs(alloc, &.{ 0xffff_ffff, 0xffff_ffff, 0xffff_ffff });
    defer dividend.deinit();
    var d = try BigUint.fromU32(alloc, 0xffff_ffff);
    defer d.deinit();
    var res = try dividend.divMod(&d);
    defer res.quotient.deinit();
    defer res.remainder.deinit();
    try expect(res.remainder.isZero());
    try expectEqual(@as(usize, 3), res.quotient.limbLen());
    for (res.quotient.limbs) |limb| try expectEqual(@as(u32, 1), limb);
    var one = try BigUint.fromU64(alloc, 1);
    defer one.deinit();
    var same = try dividend.divMod(&one);
    defer same.quotient.deinit();
    defer same.remainder.deinit();
    try expect(same.quotient.eql(&dividend));
    try expect(same.remainder.isZero());
    var self_div = try dividend.divMod(&dividend);
    defer self_div.quotient.deinit();
    defer self_div.remainder.deinit();
    try expectEqual(@as(u64, 1), try self_div.quotient.toU64());
    try expect(self_div.remainder.isZero());

    // Normalisation shifts 0, 31, and 1 respectively (top limb 2^31, 1, ~2^31).
    const divisors = [_][2]u32{ .{ 0xffff_ffff, 0x8000_0000 }, .{ 0x1234_5678, 1 }, .{ 1, 0x7fff_ffff } };
    for (divisors) |dl| {
        var dv = try BigUint.fromLimbs(alloc, &dl);
        defer dv.deinit();
        var rr = try dividend.divMod(&dv);
        defer rr.quotient.deinit();
        defer rr.remainder.deinit();
        try expect(rr.remainder.cmp(&dv) < 0);
        var prod = try rr.quotient.mul(&dv);
        defer prod.deinit();
        var rebuilt = try prod.add(&rr.remainder);
        defer rebuilt.deinit();
        try expect(rebuilt.eql(&dividend));
    }
}
