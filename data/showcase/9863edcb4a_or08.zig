//! TOPIC: [systems and comptime] Jacobson-Karels SRTT/RTTVAR Karn-Partridge Exponential-Backoff Timer Machine
const std = @import("std");

fn absF64(x: f64) f64 {
    return if (x < 0) -x else x;
}

pub fn computeRto(srtt: f64, rttvar: f64, k: f64, granularity: f64, min_rto: f64, max_rto: f64) f64 {
    const margin: f64 = @max(granularity, k * rttvar);
    const raw: f64 = srtt + margin;
    return @min(max_rto, @max(min_rto, raw));
}

pub fn validateParams(alpha: f64, beta: f64, k: f64, granularity: f64, min_rto: f64, max_rto: f64, backoff: f64) bool {
    if (!std.math.isFinite(alpha) or !std.math.isFinite(beta)) return false;
    if (alpha <= 0 or alpha >= 1) return false;
    if (beta <= 0 or beta >= 1) return false;
    if (k <= 0 or granularity < 0) return false;
    if (min_rto <= 0 or max_rto < min_rto) return false;
    if (backoff < 1.0) return false;
    return true;
}

pub const Estimator = struct {
    srtt: f64,
    rttvar: f64,
    rto: f64,
    has_sample: bool,
    sample_count: u64,
    timeout_count: u64,
    ignored_count: u64,
    alpha: f64,
    beta: f64,
    k: f64,
    granularity: f64,
    min_rto: f64,
    max_rto: f64,
    backoff: f64,

    pub fn initDefault() Estimator {
        return .{
            .srtt = 0,
            .rttvar = 0,
            .rto = 1.0,
            .has_sample = false,
            .sample_count = 0,
            .timeout_count = 0,
            .ignored_count = 0,
            .alpha = 0.125,
            .beta = 0.25,
            .k = 4.0,
            .granularity = 0.01,
            .min_rto = 0.1,
            .max_rto = 60.0,
            .backoff = 2.0,
        };
    }

    pub fn initCustom(alpha: f64, beta: f64, k: f64, granularity: f64, min_rto: f64, max_rto: f64, backoff: f64) Estimator {
        var est: Estimator = Estimator.initDefault();
        if (alpha > 0 and alpha < 1) est.alpha = alpha;
        if (beta > 0 and beta < 1) est.beta = beta;
        if (k > 0) est.k = k;
        if (granularity >= 0) est.granularity = granularity;
        if (min_rto > 0 and max_rto >= min_rto) {
            est.min_rto = min_rto;
            est.max_rto = max_rto;
        }
        if (backoff >= 1.0) est.backoff = backoff;
        est.rto = @min(est.max_rto, @max(est.min_rto, 1.0));
        return est;
    }

    pub fn recomputeRto(self: *Estimator) void {
        if (!self.has_sample) return;
        self.rto = computeRto(self.srtt, self.rttvar, self.k, self.granularity, self.min_rto, self.max_rto);
    }

    pub fn updateSample(self: *Estimator, r: f64) void {
        if (!self.has_sample) {
            self.srtt = r;
            self.rttvar = r * 0.5;
            self.has_sample = true;
        } else {
            const err: f64 = absF64(self.srtt - r);
            self.rttvar = (1.0 - self.beta) * self.rttvar + self.beta * err;
            self.srtt = (1.0 - self.alpha) * self.srtt + self.alpha * r;
        }
        self.sample_count += 1;
        self.recomputeRto();
    }

    pub fn onAck(self: *Estimator, r: f64, retransmitted: bool) bool {
        if (retransmitted) {
            self.ignored_count += 1;
            return false;
        }
        if (!std.math.isFinite(r) or r <= 0) {
            self.ignored_count += 1;
            return false;
        }
        self.updateSample(r);
        return true;
    }

    pub fn onTimeout(self: *Estimator) f64 {
        self.timeout_count += 1;
        const doubled: f64 = self.rto * self.backoff;
        self.rto = @min(self.max_rto, @max(self.min_rto, doubled));
        return self.rto;
    }

    pub fn reset(self: *Estimator) void {
        self.srtt = 0;
        self.rttvar = 0;
        self.rto = @min(self.max_rto, @max(self.min_rto, 1.0));
        self.has_sample = false;
        self.sample_count = 0;
        self.timeout_count = 0;
        self.ignored_count = 0;
    }
};

pub const TimerState = enum { idle, awaiting_ack, backed_off };

pub const TimerMachine = struct {
    est: Estimator,
    state: TimerState,
    outstanding: u32,
    send_time: f64,
    deadline: f64,
    retransmissions: u32,

    pub fn init() TimerMachine {
        return .{
            .est = Estimator.initDefault(),
            .state = .idle,
            .outstanding = 0,
            .send_time = 0,
            .deadline = 0,
            .retransmissions = 0,
        };
    }

    pub fn send(self: *TimerMachine, now: f64) void {
        self.send_time = now;
        self.deadline = now + self.est.rto;
        self.state = .awaiting_ack;
        self.outstanding += 1;
    }

    pub fn isExpired(self: *TimerMachine, now: f64) bool {
        if (self.state == .idle) return false;
        return now >= self.deadline;
    }

    pub fn onAck(self: *TimerMachine, now: f64, retransmitted: bool) bool {
        if (self.state == .idle) return false;
        const rtt: f64 = now - self.send_time;
        const accepted: bool = self.est.onAck(rtt, retransmitted);
        if (self.outstanding > 0) self.outstanding -= 1;
        if (self.outstanding == 0) {
            self.state = .idle;
        } else {
            self.state = .awaiting_ack;
        }
        return accepted;
    }

    pub fn onTimeout(self: *TimerMachine, now: f64) f64 {
        const new_rto: f64 = self.est.onTimeout();
        self.deadline = now + new_rto;
        self.state = .backed_off;
        self.retransmissions += 1;
        return new_rto;
    }
};

pub const Packet = struct { rtt: f64, timeouts_before_ack: u32 };

pub const Step = struct {
    index: usize,
    rto_before: f64,
    rto_after: f64,
    srtt: f64,
    rttvar: f64,
    timeouts: u32,
    accepted: bool,
};

pub fn simulate(gpa: std.mem.Allocator, packets: []const Packet) !std.ArrayList(Step) {
    var est: Estimator = Estimator.initDefault();
    var out: std.ArrayList(Step) = .empty;
    errdefer out.deinit(gpa);
    for (packets, 0..) |pkt, idx| {
        const rto_before: f64 = est.rto;
        var t: u32 = 0;
        while (t < pkt.timeouts_before_ack) : (t += 1) {
            _ = est.onTimeout();
        }
        const ambiguous: bool = pkt.timeouts_before_ack > 0;
        const accepted: bool = est.onAck(pkt.rtt, ambiguous);
        try out.append(gpa, .{
            .index = idx,
            .rto_before = rto_before,
            .rto_after = est.rto,
            .srtt = est.srtt,
            .rttvar = est.rttvar,
            .timeouts = pkt.timeouts_before_ack,
            .accepted = accepted,
        });
    }
    return out;
}

pub fn replay(packets: []const Packet) Estimator {
    var est: Estimator = Estimator.initDefault();
    for (packets) |pkt| {
        var t: u32 = 0;
        while (t < pkt.timeouts_before_ack) : (t += 1) {
            _ = est.onTimeout();
        }
        _ = est.onAck(pkt.rtt, pkt.timeouts_before_ack > 0);
    }
    return est;
}

test "first sample initializes SRTT RTTVAR RTO" {
    var est: Estimator = Estimator.initDefault();
    try std.testing.expectEqual(false, est.has_sample);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), est.rto, 1e-12);
    const ok: bool = est.onAck(0.1, false);
    try std.testing.expectEqual(true, ok);
    try std.testing.expectEqual(true, est.has_sample);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), est.rttvar, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), est.rto, 1e-12);
    try std.testing.expectEqual(@as(u64, 1), est.sample_count);
}

test "jacobson karels second and third sample exact" {
    var est: Estimator = Estimator.initDefault();
    _ = est.onAck(0.1, false);
    _ = est.onAck(0.2, false);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1125), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0625), est.rttvar, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3625), est.rto, 1e-12);
    _ = est.onAck(0.1, false);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1109375), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), est.rttvar, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3109375), est.rto, 1e-12);
    try std.testing.expectEqual(@as(u64, 3), est.sample_count);
}

test "karn partridge ignores retransmitted ack" {
    var est: Estimator = Estimator.initDefault();
    _ = est.onAck(0.1, false);
    const ok: bool = est.onAck(0.8, true);
    try std.testing.expectEqual(false, ok);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), est.rto, 1e-12);
    try std.testing.expectEqual(@as(u64, 1), est.ignored_count);
    try std.testing.expectEqual(@as(u64, 1), est.sample_count);
    const ok2: bool = est.onAck(0.3, false);
    try std.testing.expectEqual(true, ok2);
    try std.testing.expectApproxEqAbs(@as(f64, 0.125), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0875), est.rttvar, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.475), est.rto, 1e-12);
}

test "exponential backoff doubles caps and preserves estimates" {
    var est: Estimator = Estimator.initDefault();
    _ = est.onAck(0.1, false);
    _ = est.onAck(0.2, false);
    const r1: f64 = est.onTimeout();
    try std.testing.expectApproxEqAbs(@as(f64, 0.725), r1, 1e-12);
    const r2: f64 = est.onTimeout();
    try std.testing.expectApproxEqAbs(@as(f64, 1.45), r2, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1125), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0625), est.rttvar, 1e-12);
    try std.testing.expectEqual(@as(u64, 2), est.timeout_count);
    var i: u32 = 0;
    while (i < 20) : (i += 1) {
        _ = est.onTimeout();
    }
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), est.rto, 1e-12);
    try std.testing.expectEqual(@as(u64, 22), est.timeout_count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1125), est.srtt, 1e-12);
}

test "rto clamping granularity and invalid samples" {
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), computeRto(0.001, 0.0005, 4.0, 0.01, 0.1, 60.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), computeRto(100.0, 10.0, 4.0, 0.01, 0.1, 60.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), computeRto(0.2, 0.001, 4.0, 0.05, 0.01, 60.0), 1e-12);
    var est: Estimator = Estimator.initDefault();
    _ = est.onAck(0.001, false);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), est.rto, 1e-12);
    try std.testing.expectEqual(false, est.onAck(0, false));
    try std.testing.expectEqual(false, est.onAck(-0.5, false));
    try std.testing.expectEqual(false, est.onAck(std.math.inf(f64), false));
    try std.testing.expectEqual(false, est.onAck(std.math.nan(f64), false));
    try std.testing.expectEqual(@as(u64, 4), est.ignored_count);
    try std.testing.expectEqual(@as(u64, 1), est.sample_count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.001), est.srtt, 1e-12);
}

test "timer machine send ack timeout lifecycle" {
    var tm: TimerMachine = TimerMachine.init();
    try std.testing.expectEqual(TimerState.idle, tm.state);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), tm.est.rto, 1e-12);
    tm.send(10.0);
    try std.testing.expectEqual(TimerState.awaiting_ack, tm.state);
    try std.testing.expectApproxEqAbs(@as(f64, 11.0), tm.deadline, 1e-12);
    try std.testing.expectEqual(@as(u32, 1), tm.outstanding);
    try std.testing.expectEqual(false, tm.isExpired(10.5));
    try std.testing.expectEqual(true, tm.isExpired(11.0));
    const accepted: bool = tm.onAck(10.3, false);
    try std.testing.expectEqual(true, accepted);
    try std.testing.expectEqual(TimerState.idle, tm.state);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), tm.est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), tm.est.rto, 1e-12);
    tm.send(20.0);
    const new_rto: f64 = tm.onTimeout(20.9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.8), new_rto, 1e-12);
    try std.testing.expectEqual(TimerState.backed_off, tm.state);
    try std.testing.expectApproxEqAbs(@as(f64, 22.7), tm.deadline, 1e-12);
    try std.testing.expectEqual(@as(u32, 1), tm.retransmissions);
    const ignored: bool = tm.onAck(21.0, true);
    try std.testing.expectEqual(false, ignored);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), tm.est.srtt, 1e-12);
}

test "simulate trace applies karn and backoff" {
    const gpa = std.testing.allocator;
    const packets: []const Packet = &[_]Packet{
        .{ .rtt = 0.1, .timeouts_before_ack = 0 },
        .{ .rtt = 0.2, .timeouts_before_ack = 0 },
        .{ .rtt = 0.9, .timeouts_before_ack = 1 },
        .{ .rtt = 0.1, .timeouts_before_ack = 0 },
    };
    var steps = try simulate(gpa, packets);
    defer steps.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), steps.items.len);
    try std.testing.expectEqual(@as(usize, 0), steps.items[0].index);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), steps.items[0].rto_before, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), steps.items[0].rto_after, 1e-12);
    try std.testing.expectEqual(true, steps.items[1].accepted);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1125), steps.items[1].srtt, 1e-12);
    try std.testing.expectEqual(false, steps.items[2].accepted);
    try std.testing.expectEqual(@as(u32, 1), steps.items[2].timeouts);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3625), steps.items[2].rto_before, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.725), steps.items[2].rto_after, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1125), steps.items[2].srtt, 1e-12);
    try std.testing.expectEqual(true, steps.items[3].accepted);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1109375), steps.items[3].srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3109375), steps.items[3].rto_after, 1e-12);
}

test "convergence to constant rtt and jitter inflates variance" {
    var est: Estimator = Estimator.initDefault();
    var i: u32 = 0;
    while (i < 80) : (i += 1) {
        _ = est.onAck(0.2, false);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), est.srtt, 1e-9);
    try std.testing.expect(est.rttvar < 0.000001);
    try std.testing.expectApproxEqAbs(@as(f64, 0.21), est.rto, 1e-6);
    var jit: Estimator = Estimator.initDefault();
    var j: u32 = 0;
    while (j < 40) : (j += 1) {
        const s: f64 = if (j % 2 == 0) 0.05 else 0.35;
        _ = jit.onAck(s, false);
    }
    try std.testing.expect(jit.rttvar > 0.05);
    try std.testing.expect(jit.srtt > 0.05 and jit.srtt < 0.35);
    try std.testing.expect(jit.rto > jit.srtt);
}

test "custom parameters validation and reset" {
    try std.testing.expectEqual(true, validateParams(0.5, 0.5, 2.0, 0.02, 0.05, 10.0, 3.0));
    try std.testing.expectEqual(false, validateParams(0.0, 0.25, 4.0, 0.01, 0.1, 60.0, 2.0));
    try std.testing.expectEqual(false, validateParams(0.125, 0.25, 4.0, 0.01, 0.1, 60.0, 0.5));
    try std.testing.expectEqual(false, validateParams(0.125, 0.25, 4.0, 0.01, 2.0, 1.0, 2.0));
    var est: Estimator = Estimator.initCustom(0.5, 0.5, 2.0, 0.02, 0.05, 10.0, 3.0);
    _ = est.onAck(0.4, false);
    try std.testing.expectApproxEqAbs(@as(f64, 0.4), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), est.rttvar, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), est.rto, 1e-12);
    _ = est.onAck(0.2, false);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.7), est.rto, 1e-12);
    const backed: f64 = est.onTimeout();
    try std.testing.expectApproxEqAbs(@as(f64, 2.1), backed, 1e-12);
    est.reset();
    try std.testing.expectEqual(false, est.has_sample);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), est.srtt, 1e-12);
    try std.testing.expectEqual(@as(u64, 0), est.sample_count);
    try std.testing.expectEqual(@as(u64, 0), est.timeout_count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), est.alpha, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), est.rto, 1e-12);
}

test "replay matches simulate final state" {
    const packets: []const Packet = &[_]Packet{
        .{ .rtt = 0.1, .timeouts_before_ack = 0 },
        .{ .rtt = 0.2, .timeouts_before_ack = 0 },
        .{ .rtt = 0.9, .timeouts_before_ack = 2 },
        .{ .rtt = 0.1, .timeouts_before_ack = 0 },
    };
    const est: Estimator = replay(packets);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1109375), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3109375), est.rto, 1e-12);
    try std.testing.expectEqual(@as(u64, 2), est.timeout_count);
    try std.testing.expectEqual(@as(u64, 1), est.ignored_count);
    try std.testing.expectEqual(@as(u64, 3), est.sample_count);
}

test "validateParams exhaustive boundaries and nonfinite" {
    const Case = struct { a: f64, b: f64, k: f64, g: f64, mn: f64, mx: f64, bo: f64, want: bool };
    const cases = [_]Case{
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = true },
        .{ .a = 0.0, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 1.0, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = -0.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 1.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 0.0, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 1.0, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = -0.25, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 2.0, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 0.25, .k = 0.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 0.25, .k = -4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = -0.001, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = 0.0, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = true },
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 0.0, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = -0.1, .mx = 60.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 2.0, .mx = 1.0, .bo = 2.0, .want = false },
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 1.0, .mx = 1.0, .bo = 2.0, .want = true },
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 0.5, .want = false },
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 0.999, .want = false },
        .{ .a = 0.125, .b = 0.25, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 1.0, .want = true },
        .{ .a = 0.001, .b = 0.999, .k = 0.001, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = true },
        .{ .a = 0.999, .b = 0.001, .k = 4.0, .g = 0.01, .mn = 0.1, .mx = 60.0, .bo = 2.0, .want = true },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.want, validateParams(c.a, c.b, c.k, c.g, c.mn, c.mx, c.bo));
    }
    try std.testing.expectEqual(false, validateParams(std.math.nan(f64), 0.25, 4.0, 0.01, 0.1, 60.0, 2.0));
    try std.testing.expectEqual(false, validateParams(0.125, std.math.nan(f64), 4.0, 0.01, 0.1, 60.0, 2.0));
    try std.testing.expectEqual(false, validateParams(std.math.inf(f64), 0.25, 4.0, 0.01, 0.1, 60.0, 2.0));
    try std.testing.expectEqual(false, validateParams(0.125, -std.math.inf(f64), 4.0, 0.01, 0.1, 60.0, 2.0));
}

test "initDefault and initCustom fallback clamp boundaries" {
    const d: Estimator = Estimator.initDefault();
    try std.testing.expectApproxEqAbs(@as(f64, 0.125), d.alpha, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), d.beta, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), d.k, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), d.granularity, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), d.min_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), d.max_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), d.backoff, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), d.rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), d.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), d.rttvar, 1e-12);
    try std.testing.expectEqual(false, d.has_sample);
    try std.testing.expectEqual(@as(u64, 0), d.sample_count);
    try std.testing.expectEqual(@as(u64, 0), d.timeout_count);
    try std.testing.expectEqual(@as(u64, 0), d.ignored_count);
    const bad: Estimator = Estimator.initCustom(0.0, 1.0, 0.0, -1.0, 0.0, -1.0, 0.5);
    try std.testing.expectApproxEqAbs(@as(f64, 0.125), bad.alpha, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), bad.beta, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), bad.k, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), bad.granularity, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), bad.min_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), bad.max_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), bad.backoff, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), bad.rto, 1e-12);
    const nan_est: Estimator = Estimator.initCustom(std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64), std.math.nan(f64));
    try std.testing.expectApproxEqAbs(@as(f64, 0.125), nan_est.alpha, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), nan_est.beta, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), nan_est.k, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), nan_est.granularity, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), nan_est.min_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), nan_est.max_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), nan_est.backoff, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), nan_est.rto, 1e-12);
    const partial: Estimator = Estimator.initCustom(0.5, 0.0, -1.0, 0.0, 5.0, 1.0, 1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), partial.alpha, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), partial.beta, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), partial.k, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), partial.granularity, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), partial.min_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), partial.max_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), partial.backoff, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), partial.rto, 1e-12);
    const hi: Estimator = Estimator.initCustom(0.125, 0.25, 4.0, 0.01, 2.0, 10.0, 2.0);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), hi.min_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), hi.max_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), hi.rto, 1e-12);
    const lo: Estimator = Estimator.initCustom(0.125, 0.25, 4.0, 0.01, 0.05, 0.5, 2.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), lo.min_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), lo.max_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), lo.rto, 1e-12);
    const eq: Estimator = Estimator.initCustom(1.0, 0.25, 4.0, 0.01, 3.0, 3.0, 2.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.125), eq.alpha, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), eq.min_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), eq.max_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), eq.rto, 1e-12);
}

test "recomputeRto guard and computeRto boundaries" {
    var est: Estimator = Estimator.initDefault();
    est.recomputeRto();
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), est.rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), est.srtt, 1e-12);
    try std.testing.expectEqual(false, est.has_sample);
    est.srtt = 5.0;
    est.rttvar = 1.0;
    est.recomputeRto();
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), est.rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), est.srtt, 1e-12);
    est.has_sample = true;
    est.recomputeRto();
    try std.testing.expectApproxEqAbs(@as(f64, 9.0), est.rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), est.rttvar, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.6), computeRto(0.2, 0.1, 4.0, 0.01, 0.01, 60.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), computeRto(0.1, 0.025, 4.0, 0.1, 0.01, 60.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), computeRto(0.09, 0.0025, 4.0, 0.01, 0.1, 60.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 60.0), computeRto(59.9, 0.025, 4.0, 0.01, 0.1, 60.0), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), computeRto(0.0, 0.0, 4.0, 0.0, 0.1, 60.0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), computeRto(0.2, 0.001, 4.0, 0.05, 0.01, 60.0), 1e-12);
}

test "timeout and retransmitted before first sample preserve state" {
    var est: Estimator = Estimator.initDefault();
    const r1: f64 = est.onTimeout();
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), r1, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), est.rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), est.rttvar, 1e-12);
    try std.testing.expectEqual(false, est.has_sample);
    try std.testing.expectEqual(@as(u64, 0), est.sample_count);
    try std.testing.expectEqual(@as(u64, 1), est.timeout_count);
    try std.testing.expectEqual(false, est.onAck(0.5, true));
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), est.rto, 1e-12);
    try std.testing.expectEqual(false, est.has_sample);
    try std.testing.expectEqual(@as(u64, 1), est.ignored_count);
    try std.testing.expectEqual(@as(u64, 0), est.sample_count);
    const r2: f64 = est.onTimeout();
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), r2, 1e-12);
    try std.testing.expectEqual(@as(u64, 2), est.timeout_count);
    try std.testing.expectEqual(true, est.onAck(0.1, false));
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), est.rttvar, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), est.rto, 1e-12);
    try std.testing.expectEqual(@as(u64, 1), est.sample_count);
    var fresh: Estimator = Estimator.initDefault();
    try std.testing.expectEqual(false, fresh.onAck(0.0, false));
    try std.testing.expectEqual(false, fresh.onAck(std.math.nan(f64), false));
    try std.testing.expectEqual(false, fresh.has_sample);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), fresh.rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), fresh.srtt, 1e-12);
    try std.testing.expectEqual(@as(u64, 0), fresh.sample_count);
    try std.testing.expectEqual(@as(u64, 2), fresh.ignored_count);
}

test "timer machine idle multiple outstanding and rejected ack" {
    var tm: TimerMachine = TimerMachine.init();
    try std.testing.expectEqual(TimerState.idle, tm.state);
    try std.testing.expectEqual(@as(u32, 0), tm.outstanding);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), tm.deadline, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), tm.send_time, 1e-12);
    try std.testing.expectEqual(@as(u32, 0), tm.retransmissions);
    try std.testing.expectEqual(false, tm.isExpired(0.0));
    try std.testing.expectEqual(false, tm.isExpired(1000.0));
    try std.testing.expectEqual(false, tm.onAck(10.0, false));
    try std.testing.expectEqual(false, tm.onAck(10.0, true));
    try std.testing.expectEqual(TimerState.idle, tm.state);
    try std.testing.expectEqual(@as(u32, 0), tm.outstanding);
    try std.testing.expectEqual(@as(u64, 0), tm.est.sample_count);
    try std.testing.expectEqual(@as(u64, 0), tm.est.ignored_count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), tm.est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), tm.est.rto, 1e-12);
    tm.send(0.0);
    tm.send(0.1);
    try std.testing.expectEqual(@as(u32, 2), tm.outstanding);
    try std.testing.expectEqual(TimerState.awaiting_ack, tm.state);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), tm.send_time, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.1), tm.deadline, 1e-12);
    try std.testing.expectEqual(false, tm.isExpired(1.09));
    try std.testing.expectEqual(true, tm.isExpired(1.1));
    const a1: bool = tm.onAck(0.4, false);
    try std.testing.expectEqual(true, a1);
    try std.testing.expectEqual(@as(u32, 1), tm.outstanding);
    try std.testing.expectEqual(TimerState.awaiting_ack, tm.state);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), tm.est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.15), tm.est.rttvar, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), tm.est.rto, 1e-12);
    const a2: bool = tm.onAck(0.5, false);
    try std.testing.expectEqual(true, a2);
    try std.testing.expectEqual(@as(u32, 0), tm.outstanding);
    try std.testing.expectEqual(TimerState.idle, tm.state);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3125), tm.est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1375), tm.est.rttvar, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8625), tm.est.rto, 1e-12);
    try std.testing.expectEqual(false, tm.isExpired(9999.0));
    tm.send(20.0);
    try std.testing.expectEqual(@as(u32, 1), tm.outstanding);
    try std.testing.expectApproxEqAbs(@as(f64, 20.8625), tm.deadline, 1e-12);
    const a3: bool = tm.onAck(19.0, false);
    try std.testing.expectEqual(false, a3);
    try std.testing.expectEqual(@as(u32, 0), tm.outstanding);
    try std.testing.expectEqual(TimerState.idle, tm.state);
    try std.testing.expectEqual(@as(u64, 1), tm.est.ignored_count);
    try std.testing.expectEqual(@as(u64, 2), tm.est.sample_count);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3125), tm.est.srtt, 1e-12);
    tm.send(30.0);
    const a4: bool = tm.onAck(30.2, true);
    try std.testing.expectEqual(false, a4);
    try std.testing.expectEqual(@as(u32, 0), tm.outstanding);
    try std.testing.expectEqual(TimerState.idle, tm.state);
    try std.testing.expectEqual(@as(u64, 2), tm.est.ignored_count);
    try std.testing.expectEqual(@as(u64, 2), tm.est.sample_count);
    tm.send(40.0);
    const nr: f64 = tm.onTimeout(40.8625);
    try std.testing.expectApproxEqAbs(@as(f64, 1.725), nr, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.725), tm.est.rto, 1e-12);
    try std.testing.expectEqual(TimerState.backed_off, tm.state);
    try std.testing.expectEqual(@as(u32, 1), tm.retransmissions);
    try std.testing.expectEqual(@as(u64, 1), tm.est.timeout_count);
    try std.testing.expectApproxEqAbs(@as(f64, 42.5875), tm.deadline, 1e-12);
    try std.testing.expectEqual(@as(u32, 1), tm.outstanding);
    tm.send(41.0);
    try std.testing.expectEqual(TimerState.awaiting_ack, tm.state);
    try std.testing.expectEqual(@as(u32, 2), tm.outstanding);
    try std.testing.expectApproxEqAbs(@as(f64, 42.725), tm.deadline, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 41.0), tm.send_time, 1e-12);
}

test "reset preserves custom params and clamps rto to custom bounds" {
    var est: Estimator = Estimator.initCustom(0.5, 0.5, 2.0, 0.02, 2.0, 10.0, 3.0);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), est.rto, 1e-12);
    _ = est.onAck(0.4, false);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), est.rto, 1e-12);
    _ = est.onAck(9.0, true);
    const backed: f64 = est.onTimeout();
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), backed, 1e-12);
    try std.testing.expectEqual(@as(u64, 1), est.sample_count);
    try std.testing.expectEqual(@as(u64, 1), est.timeout_count);
    try std.testing.expectEqual(@as(u64, 1), est.ignored_count);
    est.reset();
    try std.testing.expectEqual(false, est.has_sample);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), est.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), est.rttvar, 1e-12);
    try std.testing.expectEqual(@as(u64, 0), est.sample_count);
    try std.testing.expectEqual(@as(u64, 0), est.timeout_count);
    try std.testing.expectEqual(@as(u64, 0), est.ignored_count);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), est.rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), est.alpha, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), est.beta, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), est.k, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.02), est.granularity, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), est.min_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), est.max_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), est.backoff, 1e-12);
    var lo: Estimator = Estimator.initCustom(0.125, 0.25, 4.0, 0.01, 0.05, 0.5, 2.0);
    _ = lo.onAck(0.4, false);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), lo.rto, 1e-12);
    lo.reset();
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), lo.rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), lo.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), lo.rttvar, 1e-12);
    try std.testing.expectEqual(false, lo.has_sample);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), lo.min_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), lo.max_rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.125), lo.alpha, 1e-12);
}

test "simulate and replay empty invalid and multi timeout" {
    const gpa = std.testing.allocator;
    const empty: []const Packet = &[_]Packet{};
    var steps0 = try simulate(gpa, empty);
    defer steps0.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), steps0.items.len);
    const est0: Estimator = replay(empty);
    try std.testing.expectEqual(false, est0.has_sample);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), est0.rto, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), est0.srtt, 1e-12);
    try std.testing.expectEqual(@as(u64, 0), est0.sample_count);
    try std.testing.expectEqual(@as(u64, 0), est0.timeout_count);
    try std.testing.expectEqual(@as(u64, 0), est0.ignored_count);
    const pkts: []const Packet = &[_]Packet{
        .{ .rtt = 0.5, .timeouts_before_ack = 3 },
        .{ .rtt = 0.0, .timeouts_before_ack = 0 },
        .{ .rtt = std.math.inf(f64), .timeouts_before_ack = 0 },
        .{ .rtt = 0.1, .timeouts_before_ack = 0 },
    };
    var steps = try simulate(gpa, pkts);
    defer steps.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), steps.items.len);
    try std.testing.expectEqual(@as(usize, 0), steps.items[0].index);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), steps.items[0].rto_before, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), steps.items[0].rto_after, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), steps.items[0].srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), steps.items[0].rttvar, 1e-12);
    try std.testing.expectEqual(@as(u32, 3), steps.items[0].timeouts);
    try std.testing.expectEqual(false, steps.items[0].accepted);
    try std.testing.expectEqual(@as(usize, 1), steps.items[1].index);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), steps.items[1].rto_before, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), steps.items[1].rto_after, 1e-12);
    try std.testing.expectEqual(false, steps.items[1].accepted);
    try std.testing.expectEqual(@as(u32, 0), steps.items[1].timeouts);
    try std.testing.expectEqual(@as(usize, 2), steps.items[2].index);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), steps.items[2].rto_before, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), steps.items[2].rto_after, 1e-12);
    try std.testing.expectEqual(false, steps.items[2].accepted);
    try std.testing.expectEqual(@as(usize, 3), steps.items[3].index);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), steps.items[3].rto_before, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), steps.items[3].rto_after, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), steps.items[3].srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), steps.items[3].rttvar, 1e-12);
    try std.testing.expectEqual(true, steps.items[3].accepted);
    const est_r: Estimator = replay(pkts);
    try std.testing.expectApproxEqAbs(@as(f64, 0.1), est_r.srtt, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.3), est_r.rto, 1e-12);
    try std.testing.expectEqual(@as(u64, 1), est_r.sample_count);
    try std.testing.expectEqual(@as(u64, 3), est_r.timeout_count);
    try std.testing.expectEqual(@as(u64, 3), est_r.ignored_count);
    try std.testing.expectEqual(true, est_r.has_sample);
}
