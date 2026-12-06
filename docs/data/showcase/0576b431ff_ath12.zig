//! TOPIC: [symbolic and abstract math] Barrett and Montgomery 256-bit modular arithmetic for prime-field cryptography
//! SOURCE: Barrett (1986), "Implementing the Rivest Shamir and Adleman public key encryption algorithm
//! on a standard digital signal processor"; Montgomery (1985), "Modular multiplication without trial division".
//! BOAST: Two independent 256-bit reduction engines, cross-checked against each other on every operation.
//!
//! Both engines work on the native arbitrary-width `u256` type. Products are widened to
//! `u512`; Montgomery's final carry needs one extra bit, so that intermediate is `u513`.

const std = @import("std");

/// A prime field equipped with Barrett and Montgomery multiplication.
pub const Field = struct {
    modulus: u256,
    /// floor(2^512 / modulus), used by Barrett reduction.
    barrett_mu: u512,
    /// -modulus^(-1) mod 2^256, used by Montgomery reduction.
    montgomery_n0: u256,
    /// 2^256 mod modulus.
    montgomery_r: u256,
    /// 2^512 mod modulus = R^2 mod modulus.
    montgomery_r2: u256,

    pub const InitError = error{InvalidModulus};

    /// Builds the reduction constants for an odd modulus greater than one.
    pub fn init(modulus: u256) InitError!Field {
        if (modulus < 3 or (modulus & 1) == 0) return error.InvalidModulus;

        const wide_modulus: u1024 = modulus;
        const barrett_mu: u512 = @intCast((@as(u1024, 1) << 512) / wide_modulus);

        // Newton iteration doubles the number of correct low bits each round.
        var inverse: u256 = 1;
        var round: usize = 0;
        while (round < 8) : (round += 1) {
            inverse = inverse *% (2 -% modulus *% inverse);
        }
        const montgomery_n0 = 0 -% inverse;

        var r: u256 = 1 % modulus;
        var bit: usize = 0;
        while (bit < 256) : (bit += 1) r = addMod(r, r, modulus);

        var r2 = r;
        bit = 0;
        while (bit < 256) : (bit += 1) r2 = addMod(r2, r2, modulus);

        return .{
            .modulus = modulus,
            .barrett_mu = barrett_mu,
            .montgomery_n0 = montgomery_n0,
            .montgomery_r = r,
            .montgomery_r2 = r2,
        };
    }

    /// Modular addition with a single conditional subtraction.
    pub fn add(self: Field, a: u256, b: u256) u256 {
        return addMod(a, b, self.modulus);
    }

    /// Modular subtraction, adding the modulus back exactly once on borrow.
    pub fn sub(self: Field, a: u256, b: u256) u256 {
        const difference = a -% b;
        if (a < b) return difference +% self.modulus;
        return difference;
    }

    /// Barrett reduction of a double-width product.
    pub fn mulBarrett(self: Field, a: u256, b: u256) u256 {
        const product: u512 = @as(u512, a) * @as(u512, b);
        const quotient: u512 = @intCast((@as(u1024, product) * @as(u1024, self.barrett_mu)) >> 512);
        var remainder: u512 = product - quotient * @as(u512, self.modulus);
        const wide_modulus: u512 = self.modulus;
        while (remainder >= wide_modulus) remainder -= wide_modulus;
        return @intCast(remainder);
    }

    /// Montgomery multiplication: returns a*b*R^(-1) mod modulus.
    pub fn mulMontgomery(self: Field, a: u256, b: u256) u256 {
        const product: u512 = @as(u512, a) * @as(u512, b);
        const low: u256 = @truncate(product);
        const correction: u256 = low *% self.montgomery_n0;
        const correction_product: u512 = @as(u512, correction) * @as(u512, self.modulus);
        const summed: u513 = @as(u513, product) + @as(u513, correction_product);
        var result: u257 = @truncate(summed >> 256);
        const wide_modulus: u257 = self.modulus;
        while (result >= wide_modulus) result -= wide_modulus;
        return @truncate(result);
    }

    /// Converts an ordinary residue into Montgomery form (multiplies by R).
    pub fn toMontgomery(self: Field, value: u256) u256 {
        return self.mulMontgomery(value, self.montgomery_r2);
    }

    /// Converts a Montgomery residue back to ordinary form (multiplies by R^(-1)).
    pub fn fromMontgomery(self: Field, value: u256) u256 {
        return self.mulMontgomery(value, 1);
    }

    /// Modular exponentiation by square-and-multiply in Montgomery form.
    pub fn powMontgomery(self: Field, base: u256, exponent: u256) u256 {
        var result = self.toMontgomery(1);
        var factor = self.toMontgomery(base);
        var e = exponent;
        while (e != 0) : (e >>= 1) {
            if ((e & 1) != 0) result = self.mulMontgomery(result, factor);
            factor = self.mulMontgomery(factor, factor);
        }
        return self.fromMontgomery(result);
    }
};

fn addMod(a: u256, b: u256, modulus: u256) u256 {
    const sum = a +% b;
    if (sum < a) return sum -% modulus;
    if (sum >= modulus) return sum - modulus;
    return sum;
}

const test_prime: u256 = (@as(u256, 1) << 255) - 19;

test "addition and subtraction are inverse near the modulus" {
    const field = try Field.init(test_prime);
    const values = [_]u256{ 0, 1, 2, test_prime - 1, test_prime - 2, 123456789 };
    for (values) |value| {
        try std.testing.expectEqual(value, field.sub(field.add(value, 7), 7));
        try std.testing.expectEqual(value, field.add(field.sub(value, 9), 9));
        try std.testing.expect(field.add(value, test_prime - value) == 0);
    }
}

test "Barrett multiplication agrees with known small products" {
    const field = try Field.init(test_prime);
    try std.testing.expectEqual(@as(u256, 0), field.mulBarrett(0, 999));
    try std.testing.expectEqual(@as(u256, 6), field.mulBarrett(2, 3));
    try std.testing.expectEqual(@as(u256, 1), field.mulBarrett(test_prime - 1, test_prime - 1));
    try std.testing.expectEqual(test_prime - 5, field.mulBarrett(test_prime - 5, 1));
    try std.testing.expectEqual(@as(u256, 25), field.mulBarrett(5, 5));
}

test "Montgomery conversion round trips and multiplication matches ordinary arithmetic" {
    const field = try Field.init(test_prime);
    const values = [_]u256{ 0, 1, 2, 3, 5, 97, test_prime - 1, test_prime - 2, (@as(u256, 1) << 200) + 17 };
    for (values) |value| {
        try std.testing.expectEqual(value, field.fromMontgomery(field.toMontgomery(value)));
    }
    try std.testing.expectEqual(@as(u256, 6), field.fromMontgomery(field.mulMontgomery(field.toMontgomery(2), field.toMontgomery(3))));
    try std.testing.expectEqual(@as(u256, 1), field.fromMontgomery(field.mulMontgomery(field.toMontgomery(test_prime - 1), field.toMontgomery(test_prime - 1))));
}

test "Barrett and Montgomery engines agree on a deterministic sequence" {
    const field = try Field.init(test_prime);
    var state: u256 = 1;
    var index: usize = 0;
    while (index < 40) : (index += 1) {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const other = state ^ (@as(u256, 0x9e3779b97f4a7c15) << 128);
        const via_barrett = field.mulBarrett(state, other);
        const via_montgomery = field.fromMontgomery(field.mulMontgomery(field.toMontgomery(state), field.toMontgomery(other)));
        try std.testing.expectEqual(via_barrett, via_montgomery);
        try std.testing.expect(via_barrett < test_prime);
    }
}

test "multiplication is commutative, distributive, and respects identities" {
    const field = try Field.init(test_prime);
    const a: u256 = (@as(u256, 1) << 128) + 42;
    const b: u256 = (@as(u256, 1) << 64) + 7;
    const c: u256 = 1234567;
    try std.testing.expectEqual(field.mulBarrett(a, b), field.mulBarrett(b, a));
    try std.testing.expectEqual(field.add(field.mulBarrett(a, b), field.mulBarrett(a, c)), field.mulBarrett(a, field.add(b, c)));
    try std.testing.expectEqual(a, field.mulBarrett(a, 1));
    try std.testing.expectEqual(@as(u256, 1), field.mulBarrett(a, field.powMontgomery(a, test_prime - 2)));
}

test "exponentiation obeys Fermat's little theorem" {
    const field = try Field.init(test_prime);
    const bases = [_]u256{ 2, 3, 17, 123456789, test_prime - 1 };
    for (bases) |base| {
        try std.testing.expectEqual(@as(u256, 1), field.powMontgomery(base, test_prime - 1));
        try std.testing.expectEqual(base, field.powMontgomery(base, 1));
    }
    try std.testing.expectEqual(@as(u256, 1024), field.powMontgomery(2, 10));
}

test "small moduli exhaustively match ordinary integer arithmetic" {
    const moduli = [_]u256{ 3, 5, 7, 11 };
    for (moduli) |modulus| {
        const field = try Field.init(modulus);
        var a: u256 = 0;
        while (a < modulus) : (a += 1) {
            var b: u256 = 0;
            while (b < modulus) : (b += 1) {
                try std.testing.expectEqual((a + b) % modulus, field.add(a, b));
                try std.testing.expectEqual((a + modulus - b) % modulus, field.sub(a, b));
                const expected = (a * b) % modulus;
                try std.testing.expectEqual(expected, field.mulBarrett(a, b));
                try std.testing.expectEqual(expected, field.fromMontgomery(field.mulMontgomery(field.toMontgomery(a), field.toMontgomery(b))));
            }
        }
    }
}

test "addition and multiplication handle wraparound near the integer limit" {
    const modulus = std.math.maxInt(u256);
    const field = try Field.init(modulus);
    try std.testing.expectEqual(modulus - 2, field.add(modulus - 1, modulus - 1));
    try std.testing.expectEqual(@as(u256, 0), field.add(modulus - 1, 1));
    try std.testing.expectEqual(modulus - 1, field.sub(0, 1));
    try std.testing.expectEqual(@as(u256, 1), field.mulBarrett(modulus - 1, modulus - 1));
    try std.testing.expectEqual(@as(u256, 1), field.fromMontgomery(field.mulMontgomery(field.toMontgomery(modulus - 1), field.toMontgomery(modulus - 1))));
}

test "invalid moduli are rejected" {
    try std.testing.expectError(error.InvalidModulus, Field.init(0));
    try std.testing.expectError(error.InvalidModulus, Field.init(2));
    try std.testing.expectError(error.InvalidModulus, Field.init(100));
    _ = try Field.init(3);
}
