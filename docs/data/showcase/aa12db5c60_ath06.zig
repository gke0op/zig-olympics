//! TOPIC: [information and coding theory] Convolutional rate-1/2 encoder + soft-decision Viterbi trellis traceback decoder

/// Rate-1/2 convolutional coding with the classic NASA K=7 generators
/// 133 and 171 (octal), plus hard- and soft-decision Viterbi decoding.
///
/// Conventions used throughout this module:
///
/// * A trellis state is the previous six input bits.  Its most significant
///   bit is the input from the immediately preceding step, and its least
///   significant bit is the input from five steps ago.
/// * For current input bit `b`, the seven-bit window is
///   `(b << 6) | state`.  Each output bit is the parity of that window
///   masked by the corresponding generator.
/// * The next state is `(window >> 1) & 0x3F`: the current input becomes
///   the state's most significant bit and every older bit moves one place
///   toward the least significant end.
/// * Encoded streams are terminated by six zero input bits, which drive
///   every state back to zero.  A terminated decoder exploits that fact by
///   tracing back from state zero; an unterminated decoder instead traces
///   back from the surviving path of least total metric.
/// * A soft symbol is a pair of log-likelihood-ratio-like values.  A
///   positive value favours output bit 0 and a negative value favours
///   output bit 1.  The soft branch metric below rewards agreement with
///   that sign convention by subtracting the value for an expected 0 and
///   adding it for an expected 1, so smaller metrics are always better.
const std = @import("std");

/// Number of stored previous-input bits in the encoder/trellis state.
pub const STATE_BITS: usize = 6;
/// Total constraint length, including the current input bit.
pub const CONSTRAINT_LENGTH: usize = 7;
/// Number of states in the 64-state trellis.
pub const NUM_STATES: usize = 64;
/// Number of zero flush bits needed to return the encoder to state zero.
pub const FLUSH_BITS: usize = STATE_BITS;

/// First generator, octal 133, written in binary with bit 6 on the left.
pub const GENERATOR_1: u8 = 0b1011011;
/// Second generator, octal 171, written in binary with bit 6 on the left.
pub const GENERATOR_2: u8 = 0b1111001;

/// Errors returned by the encoding operations in this module.
pub const EncodeError = error{ BufferTooShort, BufferTooLong, OutOfMemory };

/// Errors returned by Viterbi decoding operations.
pub const DecodeError = error{
    InvalidLength,
    BufferTooShort,
    BufferTooLong,
    NonFiniteInput,
    InvalidFinalState,
    OutOfMemory,
};

/// Selects how the final trellis state is treated during traceback.
pub const DecodeOptions = struct {
    /// When true, tracing starts at state zero because six terminating
    /// zero bits were appended.  When false, tracing starts at the state
    /// reached by the minimum-metric surviving path.
    terminated: bool = true,
};

/// Returns one parity bit: the parity of `window & generator`.
pub fn parityBit(window: u8, generator: u8) bool {
    // Only the seven constraint bits (6 down to 0) are meaningful.  Other
    // bits in either argument would merely be caller error, but masking
    // the window after the AND makes the invariant local and explicit.
    const masked: u8 = window & generator & 0x7F;
    return (@popCount(masked) & 1) == 1;
}

/// One encoder step and its generated output pair.
pub const Transition = struct {
    /// State reached after consuming the input bit.
    next_state: u6,
    /// The two coded bits, generator 1 first and generator 2 second.
    output: [2]bool,
};

/// Computes the output pair and next state for one state/input pair.
pub fn transition(state: u6, input: bool) Transition {
    const input_bit: u8 = if (input) @as(u8, 1) else @as(u8, 0);
    const window: u8 = (input_bit << 6) | @as(u8, state);
    const next_window: u8 = (window >> 1) & 0x3F;
    return .{
        .next_state = @intCast(next_window),
        .output = .{
            parityBit(window, GENERATOR_1),
            parityBit(window, GENERATOR_2),
        },
    };
}

/// Stateful rate-1/2 convolutional encoder.
pub const Encoder = struct {
    /// Previous six input bits; see the module-level state convention.
    state: u6 = 0,

    /// Creates an encoder in the all-zero state.
    pub fn init() Encoder {
        return .{ .state = 0 };
    }

    /// Returns an encoder to the all-zero state, discarding its history.
    pub fn reset(self: *Encoder) void {
        self.state = 0;
    }

    /// Reports whether the encoder is in the all-zero state.
    pub fn isZero(self: *const Encoder) bool {
        return self.state == 0;
    }

    /// Consumes one input bit and returns the corresponding output pair.
    pub fn step(self: *Encoder, input: bool) [2]bool {
        const result = transition(self.state, input);
        self.state = result.next_state;
        return result.output;
    }

    /// Consumes six zero bits and returns their twelve coded bits.
    ///
    /// Six flush steps are sufficient for any starting state: after the
    /// sixth zero has shifted through the register, the state is zero.
    pub fn flush(self: *Encoder) [2 * FLUSH_BITS]bool {
        var output: [2 * FLUSH_BITS]bool = undefined;
        for (0..FLUSH_BITS) |i| {
            const pair = self.step(false);
            output[2 * i] = pair[0];
            output[2 * i + 1] = pair[1];
        }
        return output;
    }
};

/// Number of coded bits produced for `input_len` terminated input bits.
pub fn encodedLength(input_len: usize) usize {
    return 2 * (input_len + FLUSH_BITS);
}

/// Encodes `bits` plus the six-bit zero termination into `out`.
///
/// `out` must have exactly `encodedLength(bits.len)` elements.  The
/// distinct short/long errors make off-by-one caller mistakes visible
/// instead of silently truncating or leaving a suffix undefined.
pub fn encodeInto(bits: []const bool, out: []bool) EncodeError!void {
    const needed = encodedLength(bits.len);
    if (out.len < needed) return error.BufferTooShort;
    if (out.len > needed) return error.BufferTooLong;

    var encoder = Encoder.init();
    var index: usize = 0;
    for (bits) |bit| {
        const pair = encoder.step(bit);
        out[index] = pair[0];
        out[index + 1] = pair[1];
        index += 2;
    }
    const tail = encoder.flush();
    for (tail) |bit| {
        out[index] = bit;
        index += 1;
    }
}

/// Allocates and returns the terminated encoding of `bits`.
///
/// The caller owns the returned slice.  This convenience wrapper is the
/// allocation counterpart of `encodeInto`.
pub fn encodeAlloc(allocator: std.mem.Allocator, bits: []const bool) EncodeError![]bool {
    const output = allocator.alloc(bool, encodedLength(bits.len)) catch {
        return error.OutOfMemory;
    };
    encodeInto(bits, output) catch unreachable;
    return output;
}

/// Hamming distance between two coded-bit pairs, in the range 0...2.
pub fn hammingDistance(a: [2]bool, b: [2]bool) u32 {
    var distance: u32 = 0;
    for (0..2) |i| {
        if (a[i] != b[i]) distance += 1;
    }
    return distance;
}

/// Hard-decision branch metric: the Hamming distance to the received pair.
pub fn hardBranchMetric(expected: [2]bool, received: [2]bool) f32 {
    return @floatFromInt(hammingDistance(expected, received));
}

/// Soft branch metric for one expected pair and one pair of soft values.
///
/// A positive soft value votes for bit 0, hence it lowers the metric of
/// an expected 0 and raises the metric of an expected 1.  A negative
/// value votes symmetrically for bit 1.
pub fn softBranchMetric(expected: [2]bool, soft: [2]f32) f32 {
    var metric: f32 = 0;
    for (expected, soft) |expected_bit, value| {
        if (expected_bit) {
            metric += value;
        } else {
            metric -= value;
        }
    }
    return metric;
}

/// Computes the metric contribution of one trellis branch for pair type
/// `T`, which is either a hard coded pair (`[2]bool`) or a soft pair.
fn branchMetric(comptime T: type, expected: [2]bool, symbol: T) f32 {
    if (comptime T == [2]bool) {
        const received: [2]bool = symbol;
        return hardBranchMetric(expected, received);
    } else if (comptime T == [2]f32) {
        return softBranchMetric(expected, symbol);
    } else {
        @compileError("Viterbi symbols must be bool pairs or [2]f32 pairs");
    }
}

/// Shared Viterbi core for hard pairs (`[2]bool`) and soft pairs
/// (`[2]f32`).  It keeps, for every end state and time step, the
/// predecessor state of the best surviving path; traceback then follows
/// those predecessor links.  Ties retain the path encountered first in
/// the deterministic scan order (predecessor state ascending, input 0
/// before input 1), so decoding is reproducible.
fn viterbi(
    comptime T: type,
    allocator: std.mem.Allocator,
    received: []const T,
    terminated: bool,
    out: []bool,
) DecodeError!void {
    const symbols = received.len;
    if (out.len < symbols) return error.BufferTooShort;
    if (out.len > symbols) return error.BufferTooLong;
    if (comptime T == [2]f32) {
        for (received) |pair| {
            if (!std.math.isFinite(pair[0]) or !std.math.isFinite(pair[1])) {
                return error.NonFiniteInput;
            }
        }
    }
    if (symbols == 0) return;

    const predecessors = allocator.alloc(u6, symbols * NUM_STATES) catch {
        return error.OutOfMemory;
    };
    defer allocator.free(predecessors);

    var current: [NUM_STATES]f32 = @splat(std.math.inf(f32));
    var next: [NUM_STATES]f32 = @splat(std.math.inf(f32));
    current[0] = 0;

    for (0..symbols) |step_index| {
        next = @splat(std.math.inf(f32));
        const symbol: T = received[step_index];

        for (0..NUM_STATES) |state_index| {
            const state: u6 = @intCast(state_index);
            for ([_]bool{ false, true }) |input| {
                const outcome = transition(state, input);
                const next_index: usize = outcome.next_state;
                const candidate = current[state_index] +
                    branchMetric(T, outcome.output, symbol);
                if (candidate < next[next_index]) {
                    next[next_index] = candidate;
                    predecessors[step_index * NUM_STATES + next_index] = state;
                }
            }
        }
        current = next;
    }

    var state: u6 = 0;
    if (!terminated) {
        var best_metric = current[0];
        for (1..NUM_STATES) |i| {
            if (current[i] < best_metric) {
                best_metric = current[i];
                state = @intCast(i);
            }
        }
    }

    // Traceback.  At step t, the current state's most significant bit is
    // precisely the input consumed at that step, by the shift-register
    // convention.  Its stored predecessor is the state at step t-1.
    var t = symbols;
    while (t > 0) {
        t -= 1;
        out[t] = (state >> 5) != 0;
        state = predecessors[t * NUM_STATES + @as(usize, state)];
    }
    if (terminated and state != 0) return error.InvalidFinalState;
}

/// Decodes a hard-decision terminated or unterminated coded stream.
///
/// `received` contains coded bits in encoder order, two per input bit.
/// `out` must contain exactly one decoded bit per received pair.
pub fn decodeHard(
    allocator: std.mem.Allocator,
    received: []const bool,
    options: DecodeOptions,
    out: []bool,
) DecodeError!void {
    if (received.len % 2 != 0) return error.InvalidLength;
    const pairs = allocator.alloc([2]bool, received.len / 2) catch {
        return error.OutOfMemory;
    };
    defer allocator.free(pairs);
    for (0..pairs.len) |i| {
        pairs[i] = .{ received[2 * i], received[2 * i + 1] };
    }
    try viterbi([2]bool, allocator, pairs, options.terminated, out);
}

/// Decodes a soft-decision terminated or unterminated coded stream.
///
/// Each entry holds the two soft values for one input bit, in encoder
/// output order.  Positive values favour bit 0 and negative values
/// favour bit 1; their magnitudes express confidence.
pub fn decodeSoft(
    allocator: std.mem.Allocator,
    received: []const [2]f32,
    options: DecodeOptions,
    out: []bool,
) DecodeError!void {
    try viterbi([2]f32, allocator, received, options.terminated, out);
}

test "generator constants have the documented octal values and weights" {
    try std.testing.expectEqual(@as(u8, 91), GENERATOR_1);
    try std.testing.expectEqual(@as(u8, 121), GENERATOR_2);
    try std.testing.expectEqual(@as(u8, 0b1011011), GENERATOR_1);
    try std.testing.expectEqual(@as(u8, 0b1111001), GENERATOR_2);
    try std.testing.expectEqual(@as(u8, 5), @popCount(GENERATOR_1));
    try std.testing.expectEqual(@as(u8, 5), @popCount(GENERATOR_2));
    try std.testing.expectEqual(@as(usize, 7), CONSTRAINT_LENGTH);
    try std.testing.expectEqual(@as(usize, 64), NUM_STATES);
    try std.testing.expectEqual(@as(usize, 6), FLUSH_BITS);
}

test "parityBit computes exact generator parities for selected windows" {
    try std.testing.expectEqual(false, parityBit(0b0000000, GENERATOR_1));
    try std.testing.expectEqual(false, parityBit(0b0000000, GENERATOR_2));
    try std.testing.expectEqual(true, parityBit(0b1000000, GENERATOR_1));
    try std.testing.expectEqual(true, parityBit(0b1000000, GENERATOR_2));
    try std.testing.expectEqual(false, parityBit(0b0100000, GENERATOR_1));
    try std.testing.expectEqual(true, parityBit(0b0100000, GENERATOR_2));
    try std.testing.expectEqual(true, parityBit(0b0010000, GENERATOR_1));
    try std.testing.expectEqual(true, parityBit(0b0010000, GENERATOR_2));
    try std.testing.expectEqual(false, parityBit(0b0000100, GENERATOR_1));
    try std.testing.expectEqual(false, parityBit(0b0000100, GENERATOR_2));
    try std.testing.expectEqual(true, parityBit(0b0000010, GENERATOR_1));
    try std.testing.expectEqual(false, parityBit(0b0000010, GENERATOR_2));
    try std.testing.expectEqual(true, parityBit(0b1111111, GENERATOR_1));
    try std.testing.expectEqual(true, parityBit(0b1111111, GENERATOR_2));
    try std.testing.expectEqual(false, parityBit(0b1100000, GENERATOR_2));
}

test "transition from zero distinguishes input and advances the register" {
    const zero_in = transition(0, false);
    try std.testing.expectEqual(@as(u6, 0), zero_in.next_state);
    try std.testing.expectEqual([2]bool{ false, false }, zero_in.output);

    const one_in = transition(0, true);
    try std.testing.expectEqual(@as(u6, 32), one_in.next_state);
    try std.testing.expectEqual([2]bool{ true, true }, one_in.output);
}

test "transition shifts older bits toward the least significant end" {
    const from_32_false = transition(32, false);
    try std.testing.expectEqual(@as(u6, 16), from_32_false.next_state);
    try std.testing.expectEqual([2]bool{ false, true }, from_32_false.output);

    const from_32_true = transition(32, true);
    try std.testing.expectEqual(@as(u6, 48), from_32_true.next_state);
    try std.testing.expectEqual([2]bool{ true, false }, from_32_true.output);

    const from_31_true = transition(31, true);
    try std.testing.expectEqual(@as(u6, 47), from_31_true.next_state);
    try std.testing.expectEqual([2]bool{ true, false }, from_31_true.output);

    const from_63_false = transition(63, false);
    try std.testing.expectEqual(@as(u6, 31), from_63_false.next_state);
    try std.testing.expectEqual([2]bool{ false, false }, from_63_false.output);
}

test "encoder step, flush, isZero and reset follow the shift register" {
    var encoder = Encoder.init();
    try std.testing.expect(encoder.isZero());
    try std.testing.expectEqual([2]bool{ true, true }, encoder.step(true));
    try std.testing.expectEqual(@as(u6, 32), encoder.state);
    try std.testing.expectEqual([2]bool{ false, true }, encoder.step(false));
    try std.testing.expectEqual(@as(u6, 16), encoder.state);
    try std.testing.expectEqual([2]bool{ false, false }, encoder.step(true));
    try std.testing.expectEqual(@as(u6, 40), encoder.state);
    try std.testing.expectEqual(false, encoder.isZero());

    const first_flush_pair = encoder.flush();
    try std.testing.expectEqual([2]bool{ true, false }, .{ first_flush_pair[0], first_flush_pair[1] });
    try std.testing.expect(encoder.isZero());

    _ = encoder.step(true);
    encoder.reset();
    try std.testing.expectEqual(@as(u6, 0), encoder.state);
    try std.testing.expectEqual([2]bool{ false, false }, encoder.step(false));
}

test "encodeInto of a single one is the impulse response of weight ten" {
    var out: [14]bool = undefined;
    try encodeInto(&.{true}, &out);
    const expected = [_]bool{ true, true, false, true, true, true, true, true, false, false, true, false, true, true };
    try std.testing.expectEqualSlices(bool, &expected, &out);

    var weight: u32 = 0;
    for (out) |bit| {
        if (bit) weight += 1;
    }
    try std.testing.expectEqual(@as(u32, 10), weight);
}

test "encoding empty and all-zero inputs yields only terminating zeros" {
    try std.testing.expectEqual(@as(usize, 12), encodedLength(0));
    try std.testing.expectEqual(@as(usize, 14), encodedLength(1));
    try std.testing.expectEqual(@as(usize, 30), encodedLength(9));

    var empty_out: [12]bool = undefined;
    try encodeInto(&.{}, &empty_out);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false, false, false, false, false, false, false }, &empty_out);

    var zero_out: [18]bool = undefined;
    try encodeInto(&[_]bool{ false, false, false }, &zero_out);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false }, &zero_out);
}

test "encodeInto matches known output for a mixed five-bit word" {
    var out: [22]bool = undefined;
    try encodeInto(&.{ true, false, true, true, false }, &out);
    const expected = [_]bool{
        true,  true,  false, true,  false, false, false, true, true, false,
        true,  false, false, false, true,  false, false, true, true, true,
        false, false,
    };
    for (expected, out) |want, got| {
        try std.testing.expectEqual(want, got);
    }
    try std.testing.expectEqual(@as(usize, 22), out.len);
}

test "encodeInto matches known output for seven one bits" {
    var out: [26]bool = undefined;
    try encodeInto(&[_]bool{ true, true, true, true, true, true, true }, &out);
    const expected = [_]bool{
        true,  true,  true,  false, false, true,  true,  false, true, false,
        false, false, true,  true,  false, false, false, true,  true, false,
        false, true,  false, true,  true,  true,
    };
    try std.testing.expectEqualSlices(bool, &expected, &out);
    try std.testing.expectEqual(true, out[0]);
    try std.testing.expectEqual(false, out[3]);
}

test "encodeInto matches known output for alternating bits" {
    var out: [36]bool = undefined;
    try encodeInto(&.{ true, false, true, false, true, false, true, false, true, false, true, false }, &out);
    const expected = [_]bool{
        true,  true,  false, true,  false, false, true,  false, false, false,
        false, false, true,  true,  false, false, true,  true,  false, false,
        true,  true,  false, false, false, false, false, true,  true,  true,
        true,  false, true,  true,  false, false,
    };
    try std.testing.expectEqualSlices(bool, &expected, &out);
    try std.testing.expectEqual(@as(usize, 36), out.len);
}

test "encodeAlloc returns the known sixteen-bit encoding and frees cleanly" {
    const allocator = std.testing.allocator;
    const bits = [_]bool{ true, true, false, true, false, false, true, false, true, true, true, false, false, true, false, true };
    const encoded = try encodeAlloc(allocator, &bits);
    defer allocator.free(encoded);

    const expected = [_]bool{
        true,  true,  true,  false, true, false, true,  true,  true,  false,
        false, true,  false, true,  true, false, true,  false, true,  false,
        false, true,  true,  true,  true, true,  true,  false, false, false,
        false, true,  false, true,  true, true,  false, true,  true,  true,
        true,  false, true,  true,
    };
    try std.testing.expectEqual(@as(usize, 44), encoded.len);
    try std.testing.expectEqualSlices(bool, &expected, encoded);
}

test "encodeInto rejects short and long output buffers distinctly" {
    var short_out: [13]bool = undefined;
    try std.testing.expectError(error.BufferTooShort, encodeInto(&.{true}, &short_out));
    var long_out: [15]bool = undefined;
    try std.testing.expectError(error.BufferTooLong, encodeInto(&.{true}, &long_out));

    var empty_short: [11]bool = undefined;
    try std.testing.expectError(error.BufferTooShort, encodeInto(&.{}, &empty_short));
    var exact: [12]bool = undefined;
    try encodeInto(&.{}, &exact);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false, false, false, false, false, false, false }, &exact);
}

test "hamming distance and hard branch metric are exact for all pair patterns" {
    const base = [2]bool{ false, true };
    try std.testing.expectEqual(@as(u32, 0), hammingDistance(base, .{ false, true }));
    try std.testing.expectEqual(@as(f32, 0), hardBranchMetric(base, .{ false, true }));
    try std.testing.expectEqual(@as(u32, 1), hammingDistance(base, .{ true, true }));
    try std.testing.expectEqual(@as(f32, 1), hardBranchMetric(base, .{ true, true }));
    try std.testing.expectEqual(@as(u32, 1), hammingDistance(base, .{ false, false }));
    try std.testing.expectEqual(@as(f32, 1), hardBranchMetric(base, .{ false, false }));
    try std.testing.expectEqual(@as(u32, 2), hammingDistance(base, .{ true, false }));
    try std.testing.expectEqual(@as(f32, 2), hardBranchMetric(base, .{ true, false }));
    try std.testing.expectEqual(@as(u32, 2), hammingDistance(.{ true, false }, base));
    try std.testing.expectEqual(@as(f32, 2), hardBranchMetric(.{ true, true }, .{ false, false }));
}

test "soft branch metric rewards the sign convention exactly" {
    const soft = [2]f32{ 2.5, -1.5 };
    try std.testing.expectEqual(@as(f32, -1.0), softBranchMetric(.{ false, false }, soft));
    try std.testing.expectEqual(@as(f32, 1.0), softBranchMetric(.{ true, true }, soft));
    try std.testing.expectEqual(@as(f32, -4.0), softBranchMetric(.{ false, true }, soft));
    try std.testing.expectEqual(@as(f32, 4.0), softBranchMetric(.{ true, false }, soft));

    const weak = [2]f32{ 0.25, 0.5 };
    try std.testing.expectEqual(@as(f32, -0.75), softBranchMetric(.{ false, false }, weak));
    try std.testing.expectEqual(@as(f32, 0.75), softBranchMetric(.{ true, true }, weak));
    try std.testing.expectEqual(@as(f32, -0.25), softBranchMetric(.{ true, false }, weak));
    try std.testing.expectEqual(@as(f32, 0.25), softBranchMetric(.{ false, true }, weak));
}

test "hard Viterbi round-trips clean terminated streams" {
    const allocator = std.testing.allocator;

    const bits_a = [_]bool{ true, false, true, true, false };
    const encoded_a = try encodeAlloc(allocator, &bits_a);
    defer allocator.free(encoded_a);
    var decoded_a: [11]bool = undefined;
    try decodeHard(allocator, encoded_a, .{ .terminated = true }, &decoded_a);
    try std.testing.expectEqualSlices(bool, &bits_a, decoded_a[0..5]);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, decoded_a[5..11]);

    const bits_b = [_]bool{ false, false, true, false, false, false, false, false };
    const encoded_b = try encodeAlloc(allocator, &bits_b);
    defer allocator.free(encoded_b);
    var decoded_b: [14]bool = undefined;
    try decodeHard(allocator, encoded_b, .{ .terminated = true }, &decoded_b);
    try std.testing.expectEqualSlices(bool, &bits_b, decoded_b[0..8]);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, decoded_b[8..14]);
}

test "hard Viterbi corrects a single flipped coded bit at many positions" {
    const allocator = std.testing.allocator;
    const bits = [_]bool{ true, true, false, true, false, false, true, false, true, true, true, false, false, true, false, true };
    const clean = try encodeAlloc(allocator, &bits);
    defer allocator.free(clean);

    const positions = [_]usize{ 0, 1, 5, 10, 21, 30, 43 };
    for (positions) |pos| {
        var received: [44]bool = undefined;
        @memcpy(&received, clean);
        received[pos] = !received[pos];
        var decoded: [22]bool = undefined;
        try decodeHard(allocator, &received, .{ .terminated = true }, &decoded);
        try std.testing.expectEqualSlices(bool, &bits, decoded[0..16]);
        try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, decoded[16..22]);
    }
}

test "hard Viterbi corrects both bits flipped in one symbol and separated errors" {
    const allocator = std.testing.allocator;
    const bits = [_]bool{ false, true, true, false, true, false, false, true, false, true, true, false, true, false, false, false };
    const clean = try encodeAlloc(allocator, &bits);
    defer allocator.free(clean);

    var both_flipped: [44]bool = undefined;
    @memcpy(&both_flipped, clean);
    both_flipped[12] = !both_flipped[12];
    both_flipped[13] = !both_flipped[13];
    var decoded_one: [22]bool = undefined;
    try decodeHard(allocator, &both_flipped, .{ .terminated = true }, &decoded_one);
    try std.testing.expectEqualSlices(bool, &bits, decoded_one[0..16]);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, decoded_one[16..22]);

    var separated: [44]bool = undefined;
    @memcpy(&separated, clean);
    separated[2] = !separated[2];
    separated[34] = !separated[34];
    separated[41] = !separated[41];
    var decoded_two: [22]bool = undefined;
    try decodeHard(allocator, &separated, .{ .terminated = true }, &decoded_two);
    try std.testing.expectEqualSlices(bool, &bits, decoded_two[0..16]);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, decoded_two[16..22]);
}

test "soft Viterbi round-trips clean unit-confidence symbols" {
    const allocator = std.testing.allocator;
    const bits = [_]bool{ true, false, true, false, true, false, true, false, true, false, true, false };
    const encoded = try encodeAlloc(allocator, &bits);
    defer allocator.free(encoded);

    var soft: [18][2]f32 = undefined;
    for (0..18) |i| {
        soft[i] = .{ if (encoded[2 * i]) @as(f32, -3.0) else @as(f32, 3.0), if (encoded[2 * i + 1]) @as(f32, -3.0) else @as(f32, 3.0) };
    }
    var decoded: [18]bool = undefined;
    try decodeSoft(allocator, &soft, .{ .terminated = true }, &decoded);
    try std.testing.expectEqualSlices(bool, &bits, decoded[0..12]);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, decoded[12..18]);
}

test "soft Viterbi uses magnitude so strong evidence beats weak flips" {
    const allocator = std.testing.allocator;
    const bits = [_]bool{ true, true, false, true, false, false, true, false, true, true, true, false, false, true, false, true };
    const encoded = try encodeAlloc(allocator, &bits);
    defer allocator.free(encoded);

    var soft: [22][2]f32 = undefined;
    for (0..22) |i| {
        const amplitude: f32 = if (i % 3 == 0) @as(f32, 0.125) else @as(f32, 4.0);
        soft[i] = .{ if (encoded[2 * i]) -amplitude else amplitude, if (encoded[2 * i + 1]) -amplitude else amplitude };
    }
    // Reverse the sign of three very weak evidence pairs.  They are wrong
    // individually, but the strong neighbouring evidence must dominate.
    const weak_bad = [_]usize{ 0, 9, 18 };
    for (weak_bad) |i| {
        soft[i][0] = -soft[i][0];
        soft[i][1] = -soft[i][1];
    }

    var decoded: [22]bool = undefined;
    try decodeSoft(allocator, &soft, .{ .terminated = true }, &decoded);
    try std.testing.expectEqualSlices(bool, &bits, decoded[0..16]);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, decoded[16..22]);
}

test "soft decoding agrees with hard decoding on clean and isolated-error streams" {
    const allocator = std.testing.allocator;
    const bits = [_]bool{ true, false, false, true, true, false, true, true, false, false, true, false };

    const encoded = try encodeAlloc(allocator, &bits);
    defer allocator.free(encoded);
    var received: [36]bool = undefined;
    @memcpy(&received, encoded);
    received[7] = !received[7];
    received[22] = !received[22];

    var hard_decoded: [18]bool = undefined;
    try decodeHard(allocator, &received, .{ .terminated = true }, &hard_decoded);
    try std.testing.expectEqualSlices(bool, &bits, hard_decoded[0..12]);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, hard_decoded[12..18]);

    var soft: [18][2]f32 = undefined;
    for (0..18) |i| {
        soft[i] = .{ if (received[2 * i]) @as(f32, -1.0) else @as(f32, 1.0), if (received[2 * i + 1]) @as(f32, -1.0) else @as(f32, 1.0) };
    }
    var soft_decoded: [18]bool = undefined;
    try decodeSoft(allocator, &soft, .{ .terminated = true }, &soft_decoded);
    try std.testing.expectEqualSlices(bool, &hard_decoded, &soft_decoded);
    try std.testing.expectEqualSlices(bool, &bits, soft_decoded[0..12]);
}

test "unterminated hard and soft decoding recover an unflushed stream exactly" {
    const allocator = std.testing.allocator;
    const bits = [_]bool{ true, false, true, true, false, true, false, false, true, true, false, true };

    var encoder = Encoder.init();
    var received: [24]bool = undefined;
    for (bits, 0..) |bit, i| {
        const pair = encoder.step(bit);
        received[2 * i] = pair[0];
        received[2 * i + 1] = pair[1];
    }
    try std.testing.expectEqual(false, encoder.isZero());

    var decoded_hard: [12]bool = undefined;
    try decodeHard(allocator, &received, .{ .terminated = false }, &decoded_hard);
    try std.testing.expectEqualSlices(bool, &bits, &decoded_hard);

    var soft: [12][2]f32 = undefined;
    for (0..12) |i| {
        soft[i] = .{ if (received[2 * i]) @as(f32, -2.0) else @as(f32, 2.0), if (received[2 * i + 1]) @as(f32, -2.0) else @as(f32, 2.0) };
    }
    var decoded_soft: [12]bool = undefined;
    try decodeSoft(allocator, &soft, .{ .terminated = false }, &decoded_soft);
    try std.testing.expectEqualSlices(bool, &bits, &decoded_soft);
}

test "decoders reject malformed lengths, buffers and non-finite soft values" {
    const allocator = std.testing.allocator;
    var out_three: [3]bool = undefined;
    try std.testing.expectError(error.InvalidLength, decodeHard(allocator, &.{ true, false, true }, .{}, &out_three));

    var out_short: [5]bool = undefined;
    try std.testing.expectError(error.BufferTooShort, decodeHard(allocator, &[_]bool{ false, false, false, false, false, false, false, false, false, false, false, false }, .{}, &out_short));
    var out_long: [7]bool = undefined;
    try std.testing.expectError(error.BufferTooLong, decodeHard(allocator, &[_]bool{ false, false, false, false, false, false, false, false, false, false, false, false }, .{}, &out_long));

    var out_two: [2]bool = undefined;
    const with_nan = [_][2]f32{ .{ 1.0, -1.0 }, .{ std.math.nan(f32), 0.0 } };
    try std.testing.expectError(error.NonFiniteInput, decodeSoft(allocator, &with_nan, .{}, &out_two));
    const with_inf = [_][2]f32{ .{ std.math.inf(f32), -1.0 }, .{ 0.0, 0.0 } };
    try std.testing.expectError(error.NonFiniteInput, decodeSoft(allocator, &with_inf, .{}, &out_two));
    const with_neg_inf = [_][2]f32{ .{ -std.math.inf(f32), -1.0 }, .{ 0.0, 0.0 } };
    try std.testing.expectError(error.NonFiniteInput, decodeSoft(allocator, &with_neg_inf, .{}, &out_two));
    const with_nan_second = [_][2]f32{ .{ 1.0, -1.0 }, .{ 0.0, std.math.nan(f32) } };
    try std.testing.expectError(error.NonFiniteInput, decodeSoft(allocator, &with_nan_second, .{}, &out_two));

    var soft_short_out: [1]bool = undefined;
    try std.testing.expectError(error.BufferTooShort, decodeSoft(allocator, &with_nan, .{}, &soft_short_out));
}

test "decoding an empty stream succeeds and writes nothing" {
    const allocator = std.testing.allocator;
    var empty_out: [0]bool = undefined;
    try decodeHard(allocator, &.{}, .{ .terminated = true }, &empty_out);
    try std.testing.expectEqual(@as(usize, 0), empty_out.len);
    try decodeSoft(allocator, &.{}, .{ .terminated = false }, &empty_out);
    try std.testing.expectEqual(@as(usize, 0), empty_out.len);

    var one_out: [1]bool = .{true};
    try std.testing.expectError(error.BufferTooLong, decodeHard(allocator, &.{}, .{}, &one_out));
    try std.testing.expectEqual(true, one_out[0]);
}

test "termination flush drives every reachable state through zero in six steps" {
    const states = [_]u6{ 0, 1, 7, 21, 32, 47, 63 };
    for (states) |start| {
        var encoder = Encoder{ .state = start };
        _ = encoder.flush();
        try std.testing.expect(encoder.isZero());
        try std.testing.expectEqual(@as(u6, 0), encoder.state);
    }

    // Five steps are not enough from state 63: the oldest one bit remains.
    var partial = Encoder{ .state = 63 };
    for (0..5) |_| {
        _ = partial.step(false);
    }
    try std.testing.expectEqual(@as(u6, 1), partial.state);
    _ = partial.step(false);
    try std.testing.expect(partial.isZero());
}

test "encoding is linear over XOR for equal-length inputs" {
    const allocator = std.testing.allocator;
    const a = [_]bool{ true, false, true, true, false, false, true, false };
    const b = [_]bool{ false, true, true, false, true, false, false, true };
    var xor_bits: [8]bool = undefined;
    for (a, b, 0..) |av, bv, i| {
        xor_bits[i] = av != bv;
    }

    const encoded_a = try encodeAlloc(allocator, &a);
    defer allocator.free(encoded_a);
    const encoded_b = try encodeAlloc(allocator, &b);
    defer allocator.free(encoded_b);
    const encoded_xor = try encodeAlloc(allocator, &xor_bits);
    defer allocator.free(encoded_xor);

    try std.testing.expectEqual(encoded_a.len, encoded_b.len);
    try std.testing.expectEqual(encoded_a.len, encoded_xor.len);
    for (encoded_a, encoded_b, encoded_xor) |av, bv, xv| {
        try std.testing.expectEqual(av != bv, xv);
    }
}

test "deterministic pseudo-random sixty-four bit round trip tolerates sparse errors" {
    const allocator = std.testing.allocator;
    var bits: [64]bool = undefined;
    var rng: u32 = 0x1234_5678;
    for (&bits) |*bit| {
        rng = rng *% 1664525 +% 1013904223;
        bit.* = (rng >> 31) != 0;
    }
    try std.testing.expect(bits[0] != bits[1] or bits[2] != bits[3] or bits[4] != bits[5]);

    const encoded = try encodeAlloc(allocator, &bits);
    defer allocator.free(encoded);
    try std.testing.expectEqual(@as(usize, 140), encoded.len);

    var received: [140]bool = undefined;
    @memcpy(&received, encoded);
    // Flip one coded bit every twenty symbols, far beyond the constraint
    // length, so each error event is isolated and unambiguous.
    const error_positions = [_]usize{ 3, 43, 83, 123 };
    for (error_positions) |pos| {
        received[pos] = !received[pos];
    }

    var decoded: [70]bool = undefined;
    try decodeHard(allocator, &received, .{ .terminated = true }, &decoded);
    try std.testing.expectEqualSlices(bool, &bits, decoded[0..64]);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, decoded[64..70]);
}

test "all-zero codeword is the unique zero-metric clean path for hard decoding" {
    const allocator = std.testing.allocator;
    var received: [20]bool = @splat(false);
    var decoded: [10]bool = undefined;
    try decodeHard(allocator, &received, .{ .terminated = true }, &decoded);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false, false, false, false, false }, &decoded);

    // One flipped bit in an otherwise all-zero stream must still decode
    // to all zeros, because every divergent path has positive weight.
    received[9] = true;
    try decodeHard(allocator, &received, .{ .terminated = true }, &decoded);
    try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false, false, false, false, false }, &decoded);
    try std.testing.expectEqual(false, decoded[4]);
}

test "soft magnitudes scale a clean path metric without changing its winner" {
    const allocator = std.testing.allocator;
    const bits = [_]bool{ true, false, true, true, false, true, false, false };
    const encoded = try encodeAlloc(allocator, &bits);
    defer allocator.free(encoded);

    // Amplifying every soft value by the same positive factor multiplies
    // every complete path metric by that factor, so this is an algebraic
    // invariance check on the winner selection logic, not merely a second
    // unrelated round trip.
    const scales = [_]f32{ 0.5, 7.25 };
    for (scales) |scale| {
        var soft: [14][2]f32 = undefined;
        for (0..14) |i| {
            soft[i] = .{
                if (encoded[2 * i]) -scale else scale,
                if (encoded[2 * i + 1]) -scale else scale,
            };
        }
        var decoded: [14]bool = undefined;
        try decodeSoft(allocator, &soft, .{ .terminated = true }, &decoded);
        try std.testing.expectEqualSlices(bool, &bits, decoded[0..8]);
        try std.testing.expectEqualSlices(bool, &[_]bool{ false, false, false, false, false, false }, decoded[8..14]);
    }
}

test "terminated traceback retains the first path on an exact metric tie" {
    const allocator = std.testing.allocator;
    // This received word has two complete paths of equal minimum metric.
    // The documented deterministic rule keeps the predecessor encountered
    // first (state ascending, input 0 before input 1), giving the output
    // asserted here rather than the equal-metric output 110111000000.
    const received = [_]bool{ true, true, false, false, true, false, false, false, false, true, false, true, false, false, true, true, false, true, false, false, true, true, false, true };
    var decoded: [12]bool = undefined;
    try decodeHard(allocator, &received, .{ .terminated = true }, &decoded);
    const expected = [_]bool{ false, false, true, true, true, false, false, false, false, false, false, false };
    try std.testing.expectEqualSlices(bool, &expected, &decoded);
    try std.testing.expectEqual(false, decoded[0]);
    try std.testing.expectEqual(true, decoded[4]);
}

test "unterminated final-state choice retains the lowest state on an exact tie" {
    const allocator = std.testing.allocator;
    // Here the minimum final metric (5) is attained by more than one
    // state.  Scanning upward and updating only on a strictly smaller
    // metric selects the lowest-indexed winner, whose traceback is the
    // word asserted below; a last-winner rule would give 111100100111.
    const received = [_]bool{ true, false, false, false, false, true, true, false, false, true, false, false, false, true, false, false, false, false, true, true, true, true, true, true };
    var decoded: [12]bool = undefined;
    try decodeHard(allocator, &received, .{ .terminated = false }, &decoded);
    const expected = [_]bool{ false, false, true, true, true, true, false, false, true, true, false, false };
    try std.testing.expectEqualSlices(bool, &expected, &decoded);
    try std.testing.expectEqual(true, decoded[5]);
    try std.testing.expectEqual(false, decoded[11]);
}
