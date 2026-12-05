//! TOPIC: [ml and neural nets] Intrinsic Curiosity Module Forward/Inverse Latent Prediction Bonus Generator
const std = @import("std");

fn tanhStable(x: f64) f64 {
    if (x > 20.0) return 1.0;
    if (x < -20.0) return -1.0;
    const e: f64 = @exp(2.0 * x);
    return (e - 1.0) / (e + 1.0);
}

fn fillRandom(weights: []f64, rand: std.Random, scale: f64) void {
    for (weights) |*w| w.* = (rand.float(f64) * 2.0 - 1.0) * scale;
}

fn zeroWeights(icm: *ICM) void {
    @memset(icm.enc, 0.0);
    @memset(icm.inv, 0.0);
    @memset(icm.fwd, 0.0);
}

pub const StepResult = struct {
    bonus_raw: f64,
    bonus_norm: f64,
    loss_inv: f64,
    loss_fwd: f64,
};

pub const ICM = struct {
    s_dim: usize,
    l_dim: usize,
    a_dim: usize,
    enc: []f64,
    inv: []f64,
    fwd: []f64,
    lr_enc: f64,
    lr_inv: f64,
    lr_fwd: f64,
    bonus_mean: f64,
    bonus_m2: f64,
    bonus_count: usize,

    pub fn init(gpa: std.mem.Allocator, s_dim: usize, l_dim: usize, a_dim: usize, seed: u64) !ICM {
        if (s_dim == 0 or l_dim == 0 or a_dim == 0) return error.InvalidDimension;
        const enc = try gpa.alloc(f64, l_dim * s_dim);
        errdefer gpa.free(enc);
        const inv = try gpa.alloc(f64, a_dim * 2 * l_dim);
        errdefer gpa.free(inv);
        const fwd = try gpa.alloc(f64, l_dim * (l_dim + a_dim));
        errdefer gpa.free(fwd);
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        fillRandom(enc, rand, 1.0 / @sqrt(@as(f64, @floatFromInt(s_dim))));
        fillRandom(inv, rand, 1.0 / @sqrt(@as(f64, @floatFromInt(2 * l_dim))));
        fillRandom(fwd, rand, 1.0 / @sqrt(@as(f64, @floatFromInt(l_dim + a_dim))));
        return .{ .s_dim = s_dim, .l_dim = l_dim, .a_dim = a_dim, .enc = enc, .inv = inv, .fwd = fwd, .lr_enc = 0.01, .lr_inv = 0.05, .lr_fwd = 0.05, .bonus_mean = 0.0, .bonus_m2 = 0.0, .bonus_count = 0 };
    }

    pub fn deinit(self: *ICM, gpa: std.mem.Allocator) void {
        gpa.free(self.enc);
        gpa.free(self.inv);
        gpa.free(self.fwd);
    }

    pub fn encode(self: *const ICM, state: []const f64, out_phi: []f64) void {
        std.debug.assert(state.len == self.s_dim);
        std.debug.assert(out_phi.len == self.l_dim);
        for (0..self.l_dim) |i| {
            var acc: f64 = 0.0;
            for (0..self.s_dim) |j| acc += self.enc[i * self.s_dim + j] * state[j];
            out_phi[i] = tanhStable(acc);
        }
    }

    pub fn predictAction(self: *const ICM, phi: []const f64, phi_next: []const f64, out_action: []f64) void {
        std.debug.assert(phi.len == self.l_dim);
        std.debug.assert(phi_next.len == self.l_dim);
        std.debug.assert(out_action.len == self.a_dim);
        const two_l: usize = 2 * self.l_dim;
        for (0..self.a_dim) |i| {
            var acc: f64 = 0.0;
            for (0..two_l) |k| {
                const inp: f64 = if (k < self.l_dim) phi[k] else phi_next[k - self.l_dim];
                acc += self.inv[i * two_l + k] * inp;
            }
            out_action[i] = acc;
        }
    }

    pub fn predictNext(self: *const ICM, phi: []const f64, action: []const f64, out_phi: []f64) void {
        std.debug.assert(phi.len == self.l_dim);
        std.debug.assert(action.len == self.a_dim);
        std.debug.assert(out_phi.len == self.l_dim);
        const width: usize = self.l_dim + self.a_dim;
        for (0..self.l_dim) |i| {
            var acc: f64 = 0.0;
            for (0..width) |k| {
                const inp: f64 = if (k < self.l_dim) phi[k] else action[k - self.l_dim];
                acc += self.fwd[i * width + k] * inp;
            }
            out_phi[i] = acc;
        }
    }

    pub fn predictNextFromState(self: *const ICM, state: []const f64, action: []const f64, out_phi: []f64, scratch_phi: []f64) void {
        self.encode(state, scratch_phi);
        self.predictNext(scratch_phi, action, out_phi);
    }

    pub fn predictActionFromStates(self: *const ICM, state: []const f64, next_state: []const f64, out_action: []f64, scratch_phi: []f64, scratch_next: []f64) void {
        self.encode(state, scratch_phi);
        self.encode(next_state, scratch_next);
        self.predictAction(scratch_phi, scratch_next, out_action);
    }

    pub fn inverseLoss(self: *const ICM, phi: []const f64, phi_next: []const f64, action: []const f64) f64 {
        const two_l: usize = 2 * self.l_dim;
        var loss: f64 = 0.0;
        for (0..self.a_dim) |i| {
            var acc: f64 = 0.0;
            for (0..two_l) |k| {
                const inp: f64 = if (k < self.l_dim) phi[k] else phi_next[k - self.l_dim];
                acc += self.inv[i * two_l + k] * inp;
            }
            const d: f64 = acc - action[i];
            loss += 0.5 * d * d;
        }
        return loss;
    }

    pub fn forwardLoss(self: *const ICM, phi: []const f64, action: []const f64, phi_next: []const f64) f64 {
        const width: usize = self.l_dim + self.a_dim;
        var loss: f64 = 0.0;
        for (0..self.l_dim) |i| {
            var acc: f64 = 0.0;
            for (0..width) |k| {
                const inp: f64 = if (k < self.l_dim) phi[k] else action[k - self.l_dim];
                acc += self.fwd[i * width + k] * inp;
            }
            const d: f64 = acc - phi_next[i];
            loss += 0.5 * d * d;
        }
        return loss;
    }

    pub fn curiosityBonus(self: *const ICM, phi: []const f64, action: []const f64, phi_next: []const f64) f64 {
        return self.forwardLoss(phi, action, phi_next);
    }

    pub fn updateBonusStats(self: *ICM, bonus: f64) void {
        self.bonus_count += 1;
        const n: f64 = @as(f64, @floatFromInt(self.bonus_count));
        const delta: f64 = bonus - self.bonus_mean;
        self.bonus_mean += delta / n;
        const delta2: f64 = bonus - self.bonus_mean;
        self.bonus_m2 += delta * delta2;
    }

    pub fn bonusVariance(self: *const ICM) f64 {
        if (self.bonus_count == 0) return 0.0;
        return self.bonus_m2 / @as(f64, @floatFromInt(self.bonus_count));
    }

    pub fn bonusStd(self: *const ICM) f64 {
        return @sqrt(self.bonusVariance());
    }

    pub fn normalizedBonus(self: *const ICM, raw: f64) f64 {
        if (self.bonus_count == 0) return raw;
        return raw / (self.bonus_mean + 1e-12);
    }

    pub fn trainStep(self: *ICM, gpa: std.mem.Allocator, state: []const f64, action: []const f64, next_state: []const f64) !StepResult {
        std.debug.assert(state.len == self.s_dim);
        std.debug.assert(action.len == self.a_dim);
        std.debug.assert(next_state.len == self.s_dim);
        const phi = try gpa.alloc(f64, self.l_dim);
        defer gpa.free(phi);
        const phi_next = try gpa.alloc(f64, self.l_dim);
        defer gpa.free(phi_next);
        const a_hat = try gpa.alloc(f64, self.a_dim);
        defer gpa.free(a_hat);
        const phi_hat = try gpa.alloc(f64, self.l_dim);
        defer gpa.free(phi_hat);
        const grad_phi = try gpa.alloc(f64, self.l_dim);
        defer gpa.free(grad_phi);
        const grad_next = try gpa.alloc(f64, self.l_dim);
        defer gpa.free(grad_next);
        @memset(grad_phi, 0.0);
        @memset(grad_next, 0.0);
        self.encode(state, phi);
        self.encode(next_state, phi_next);
        self.predictAction(phi, phi_next, a_hat);
        self.predictNext(phi, action, phi_hat);
        var loss_inv: f64 = 0.0;
        var loss_fwd: f64 = 0.0;
        for (0..self.a_dim) |i| {
            const d: f64 = a_hat[i] - action[i];
            loss_inv += 0.5 * d * d;
        }
        for (0..self.l_dim) |i| {
            const d: f64 = phi_hat[i] - phi_next[i];
            loss_fwd += 0.5 * d * d;
        }
        const bonus_raw: f64 = loss_fwd;
        self.updateBonusStats(bonus_raw);
        const bonus_norm: f64 = self.normalizedBonus(bonus_raw);
        const two_l: usize = 2 * self.l_dim;
        const width: usize = self.l_dim + self.a_dim;
        for (0..self.a_dim) |i| {
            const delta_a: f64 = a_hat[i] - action[i];
            for (0..self.l_dim) |k| {
                grad_phi[k] += delta_a * self.inv[i * two_l + k];
                grad_next[k] += delta_a * self.inv[i * two_l + self.l_dim + k];
            }
        }
        for (0..self.a_dim) |i| {
            const delta_a: f64 = a_hat[i] - action[i];
            for (0..two_l) |k| {
                const inp: f64 = if (k < self.l_dim) phi[k] else phi_next[k - self.l_dim];
                self.inv[i * two_l + k] -= self.lr_inv * delta_a * inp;
            }
        }
        for (0..self.l_dim) |i| {
            const delta_f: f64 = phi_hat[i] - phi_next[i];
            for (0..width) |k| {
                const inp: f64 = if (k < self.l_dim) phi[k] else action[k - self.l_dim];
                self.fwd[i * width + k] -= self.lr_fwd * delta_f * inp;
            }
        }
        for (0..self.l_dim) |i| {
            const d_phi: f64 = grad_phi[i] * (1.0 - phi[i] * phi[i]);
            const d_next: f64 = grad_next[i] * (1.0 - phi_next[i] * phi_next[i]);
            for (0..self.s_dim) |j| {
                self.enc[i * self.s_dim + j] -= self.lr_enc * (d_phi * state[j] + d_next * next_state[j]);
            }
        }
        return .{ .bonus_raw = bonus_raw, .bonus_norm = bonus_norm, .loss_inv = loss_inv, .loss_fwd = loss_fwd };
    }

    pub fn trainBatch(self: *ICM, gpa: std.mem.Allocator, states: []const f64, actions: []const f64, next_states: []const f64) !StepResult {
        const batch: usize = states.len / self.s_dim;
        std.debug.assert(actions.len == batch * self.a_dim);
        std.debug.assert(next_states.len == batch * self.s_dim);
        if (batch == 0) return .{ .bonus_raw = 0.0, .bonus_norm = 0.0, .loss_inv = 0.0, .loss_fwd = 0.0 };
        var sum_raw: f64 = 0.0;
        var sum_norm: f64 = 0.0;
        var sum_inv: f64 = 0.0;
        var sum_fwd: f64 = 0.0;
        for (0..batch) |b| {
            const r = try self.trainStep(gpa, states[b * self.s_dim .. (b + 1) * self.s_dim], actions[b * self.a_dim .. (b + 1) * self.a_dim], next_states[b * self.s_dim .. (b + 1) * self.s_dim]);
            sum_raw += r.bonus_raw;
            sum_norm += r.bonus_norm;
            sum_inv += r.loss_inv;
            sum_fwd += r.loss_fwd;
        }
        const n: f64 = @as(f64, @floatFromInt(batch));
        return .{ .bonus_raw = sum_raw / n, .bonus_norm = sum_norm / n, .loss_inv = sum_inv / n, .loss_fwd = sum_fwd / n };
    }
};

test "encode is tanh of linear map and bounded" {
    const gpa = std.testing.allocator;
    var icm = try ICM.init(gpa, 3, 2, 2, 42);
    defer icm.deinit(gpa);
    @memset(icm.enc, 0.0);
    icm.enc[0] = 0.5;
    icm.enc[4] = 2.0;
    var phi: [2]f64 = undefined;
    icm.encode(&[_]f64{ 2.0, 0.0, 99.0 }, &phi);
    try std.testing.expectApproxEqAbs(0.7615941559557649, phi[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, phi[1], 1e-15);
    icm.encode(&[_]f64{ 0.0, 100.0, 0.0 }, &phi);
    try std.testing.expect(phi[1] > 0.999999);
    try std.testing.expect(phi[1] <= 1.0);
    try std.testing.expectApproxEqAbs(0.0, phi[0], 1e-15);
    icm.encode(&[_]f64{ 0.0, -100.0, 0.0 }, &phi);
    try std.testing.expect(phi[1] < -0.999999);
    try std.testing.expect(std.math.isFinite(phi[1]));
}

test "init deterministic by seed and shapes" {
    const gpa = std.testing.allocator;
    var a = try ICM.init(gpa, 3, 4, 2, 7);
    defer a.deinit(gpa);
    var b = try ICM.init(gpa, 3, 4, 2, 7);
    defer b.deinit(gpa);
    var c = try ICM.init(gpa, 3, 4, 2, 8);
    defer c.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), a.s_dim);
    try std.testing.expectEqual(@as(usize, 4), a.l_dim);
    try std.testing.expectEqual(@as(usize, 2), a.a_dim);
    try std.testing.expectEqual(@as(usize, 12), a.enc.len);
    try std.testing.expectEqual(@as(usize, 16), a.inv.len);
    try std.testing.expectEqual(@as(usize, 24), a.fwd.len);
    var same: bool = true;
    for (a.enc, 0..) |v, i| {
        if (v != b.enc[i]) same = false;
    }
    try std.testing.expect(same);
    var diff: usize = 0;
    for (a.enc, 0..) |v, i| {
        if (v != c.enc[i]) diff += 1;
    }
    try std.testing.expect(diff > 0);
    try std.testing.expectEqual(a.inv[0], b.inv[0]);
    try std.testing.expectEqual(a.fwd[5], b.fwd[5]);
    try std.testing.expectError(error.InvalidDimension, ICM.init(gpa, 0, 2, 2, 1));
}

test "manual forward inverse and zero losses exact" {
    const gpa = std.testing.allocator;
    var icm = try ICM.init(gpa, 2, 2, 2, 1);
    defer icm.deinit(gpa);
    zeroWeights(&icm);
    var out_a: [2]f64 = undefined;
    var out_p: [2]f64 = undefined;
    const phi = [_]f64{ 0.5, -0.5 };
    const phi_next = [_]f64{ 1.0, -1.0 };
    icm.predictAction(&phi, &phi_next, &out_a);
    icm.predictNext(&phi, &[_]f64{ 9.0, 9.0 }, &out_p);
    try std.testing.expectEqual(0.0, out_a[0]);
    try std.testing.expectEqual(0.0, out_p[1]);
    try std.testing.expectApproxEqAbs(1.0, icm.forwardLoss(&phi, &[_]f64{ 9.0, 9.0 }, &phi_next), 1e-15);
    try std.testing.expectApproxEqAbs(2.0, icm.inverseLoss(&phi, &phi_next, &[_]f64{ 2.0, 0.0 }), 1e-15);
    icm.fwd[0] = 1.0;
    icm.fwd[2] = 2.0;
    icm.fwd[5] = 1.0;
    icm.fwd[7] = -1.0;
    icm.predictNext(&phi, &[_]f64{ 3.0, 4.0 }, &out_p);
    try std.testing.expectApproxEqAbs(6.5, out_p[0], 1e-12);
    try std.testing.expectApproxEqAbs(-4.5, out_p[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, icm.forwardLoss(&phi, &[_]f64{ 3.0, 4.0 }, &[_]f64{ 6.5, -4.5 }), 1e-12);
    try std.testing.expectApproxEqAbs(31.25, icm.curiosityBonus(&phi, &[_]f64{ 3.0, 4.0 }, &[_]f64{ 0.0, 0.0 }), 1e-12);
    icm.inv[0] = 1.0;
    icm.inv[3] = 1.0;
    icm.inv[5] = 2.0;
    icm.inv[6] = -1.0;
    icm.predictAction(&[_]f64{ 2.0, 3.0 }, &[_]f64{ 4.0, 5.0 }, &out_a);
    try std.testing.expectApproxEqAbs(7.0, out_a[0], 1e-12);
    try std.testing.expectApproxEqAbs(2.0, out_a[1], 1e-12);
    try std.testing.expectApproxEqAbs(26.5, icm.inverseLoss(&[_]f64{ 2.0, 3.0 }, &[_]f64{ 4.0, 5.0 }, &[_]f64{ 0.0, 0.0 }), 1e-12);
    try std.testing.expectApproxEqAbs(0.0, icm.inverseLoss(&[_]f64{ 2.0, 3.0 }, &[_]f64{ 4.0, 5.0 }, &out_a), 1e-12);
}

test "welford bonus stats and normalization exact" {
    const gpa = std.testing.allocator;
    var icm = try ICM.init(gpa, 2, 2, 1, 3);
    defer icm.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), icm.bonus_count);
    try std.testing.expectApproxEqAbs(0.0, icm.bonusVariance(), 1e-15);
    try std.testing.expectApproxEqAbs(3.5, icm.normalizedBonus(3.5), 1e-15);
    icm.updateBonusStats(1.0);
    icm.updateBonusStats(2.0);
    icm.updateBonusStats(3.0);
    icm.updateBonusStats(4.0);
    try std.testing.expectEqual(@as(usize, 4), icm.bonus_count);
    try std.testing.expectApproxEqAbs(2.5, icm.bonus_mean, 1e-15);
    try std.testing.expectApproxEqAbs(1.25, icm.bonusVariance(), 1e-15);
    try std.testing.expectApproxEqAbs(1.118033988749895, icm.bonusStd(), 1e-12);
    try std.testing.expectApproxEqAbs(2.0, icm.normalizedBonus(5.0), 1e-9);
    try std.testing.expectApproxEqAbs(0.0, icm.normalizedBonus(0.0), 1e-15);
}

test "trainStep exact SGD step with frozen encoder" {
    const gpa = std.testing.allocator;
    var icm = try ICM.init(gpa, 2, 2, 1, 3);
    defer icm.deinit(gpa);
    zeroWeights(&icm);
    icm.enc[0] = 1.0;
    icm.enc[3] = 1.0;
    icm.lr_enc = 0.0;
    icm.lr_inv = 0.1;
    icm.lr_fwd = 0.1;
    const atanh_half: f64 = 0.5493061443340549;
    const state = [_]f64{ atanh_half, atanh_half };
    const action = [_]f64{1.0};
    const res = try icm.trainStep(gpa, &state, &action, &state);
    try std.testing.expectApproxEqAbs(0.5, res.loss_inv, 1e-12);
    try std.testing.expectApproxEqAbs(0.25, res.loss_fwd, 1e-12);
    try std.testing.expectApproxEqAbs(0.25, res.bonus_raw, 1e-12);
    try std.testing.expectApproxEqAbs(1.0, res.bonus_norm, 1e-9);
    try std.testing.expectApproxEqAbs(0.05, icm.inv[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.05, icm.inv[3], 1e-12);
    try std.testing.expectApproxEqAbs(0.025, icm.fwd[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.05, icm.fwd[2], 1e-12);
    try std.testing.expectApproxEqAbs(0.025, icm.fwd[4], 1e-12);
    try std.testing.expectEqual(1.0, icm.enc[0]);
    try std.testing.expectEqual(0.0, icm.enc[1]);
    try std.testing.expectEqual(@as(usize, 1), icm.bonus_count);
}

test "repeated trainStep reduces forward and inverse loss" {
    const gpa = std.testing.allocator;
    var icm = try ICM.init(gpa, 3, 4, 2, 11);
    defer icm.deinit(gpa);
    icm.lr_enc = 0.0;
    icm.lr_inv = 0.1;
    icm.lr_fwd = 0.1;
    const state = [_]f64{ 1.0, 0.0, 0.5 };
    const action = [_]f64{ 0.5, -0.5 };
    const next = [_]f64{ 0.0, 1.0, -0.5 };
    var phi: [4]f64 = undefined;
    var phi_next: [4]f64 = undefined;
    icm.encode(&state, &phi);
    icm.encode(&next, &phi_next);
    const loss_inv0: f64 = icm.inverseLoss(&phi, &phi_next, &action);
    const loss_fwd0: f64 = icm.forwardLoss(&phi, &action, &phi_next);
    try std.testing.expect(loss_inv0 > 0.0);
    try std.testing.expect(loss_fwd0 > 0.0);
    var last = try icm.trainStep(gpa, &state, &action, &next);
    for (0..300) |_| last = try icm.trainStep(gpa, &state, &action, &next);
    try std.testing.expect(last.loss_fwd < loss_fwd0 * 0.1);
    try std.testing.expect(last.loss_inv < loss_inv0 * 0.1);
    try std.testing.expectEqual(last.loss_fwd, last.bonus_raw);
    try std.testing.expectEqual(@as(usize, 301), icm.bonus_count);
    try std.testing.expect(std.math.isFinite(last.bonus_norm));
    icm.encode(&state, &phi);
    icm.encode(&next, &phi_next);
    try std.testing.expectApproxEqAbs(last.loss_fwd, icm.forwardLoss(&phi, &action, &phi_next), 1e-12);
}

test "encoder learns from inverse only when enabled" {
    const gpa = std.testing.allocator;
    var frozen = try ICM.init(gpa, 3, 3, 2, 5);
    defer frozen.deinit(gpa);
    var trainable = try ICM.init(gpa, 3, 3, 2, 5);
    defer trainable.deinit(gpa);
    frozen.lr_enc = 0.0;
    trainable.lr_enc = 0.1;
    frozen.lr_inv = 0.05;
    trainable.lr_inv = 0.05;
    frozen.lr_fwd = 0.05;
    trainable.lr_fwd = 0.05;
    var enc_copy: [9]f64 = undefined;
    @memcpy(enc_copy[0..], trainable.enc);
    const state = [_]f64{ 1.0, 0.2, -0.3 };
    const action = [_]f64{ 0.4, -0.2 };
    const next = [_]f64{ -0.2, 0.9, 0.1 };
    const res_f = try frozen.trainStep(gpa, &state, &action, &next);
    const res_t = try trainable.trainStep(gpa, &state, &action, &next);
    try std.testing.expect(res_f.loss_inv > 0.0);
    try std.testing.expect(res_t.loss_fwd > 0.0);
    var diff_frozen: usize = 0;
    var diff_trainable: usize = 0;
    for (frozen.enc, 0..) |v, i| {
        if (v != enc_copy[i]) diff_frozen += 1;
    }
    for (trainable.enc, 0..) |v, i| {
        if (v != enc_copy[i]) diff_trainable += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), diff_frozen);
    try std.testing.expect(diff_trainable > 0);
    try std.testing.expectEqual(frozen.inv[0], trainable.inv[0]);
    try std.testing.expectEqual(frozen.fwd[0], trainable.fwd[0]);
    try std.testing.expect(!std.math.isNan(trainable.enc[0]));
}

test "trainBatch averages and state composition matches manual" {
    const gpa = std.testing.allocator;
    var icm = try ICM.init(gpa, 3, 4, 2, 9);
    defer icm.deinit(gpa);
    icm.lr_enc = 0.0;
    icm.lr_inv = 0.1;
    icm.lr_fwd = 0.1;
    const state = [_]f64{ 1.0, 0.0, 0.5 };
    const action = [_]f64{ 0.5, -0.5 };
    const next = [_]f64{ 0.0, 1.0, -0.5 };
    var phi: [4]f64 = undefined;
    var phi_next: [4]f64 = undefined;
    var pred_manual: [4]f64 = undefined;
    var pred_comp: [4]f64 = undefined;
    var scratch: [4]f64 = undefined;
    var scratch2: [4]f64 = undefined;
    icm.encode(&state, &phi);
    icm.encode(&next, &phi_next);
    icm.predictNext(&phi, &action, &pred_manual);
    icm.predictNextFromState(&state, &action, &pred_comp, &scratch);
    for (0..4) |i| try std.testing.expectEqual(pred_manual[i], pred_comp[i]);
    var a_manual: [2]f64 = undefined;
    var a_comp: [2]f64 = undefined;
    icm.predictAction(&phi, &phi_next, &a_manual);
    icm.predictActionFromStates(&state, &next, &a_comp, &scratch, &scratch2);
    try std.testing.expectEqual(a_manual[0], a_comp[0]);
    try std.testing.expectEqual(a_manual[1], a_comp[1]);
    const loss_before: f64 = icm.forwardLoss(&phi, &action, &phi_next);
    const states = [_]f64{ 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0, 0.5 };
    const actions = [_]f64{ 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5 };
    const nexts = [_]f64{ 0.0, 1.0, -0.5, 0.0, 1.0, -0.5, 0.0, 1.0, -0.5, 0.0, 1.0, -0.5 };
    const batch_res = try icm.trainBatch(gpa, &states, &actions, &nexts);
    try std.testing.expectEqual(@as(usize, 4), icm.bonus_count);
    try std.testing.expect(std.math.isFinite(batch_res.bonus_raw));
    try std.testing.expectApproxEqAbs(batch_res.loss_fwd, batch_res.bonus_raw, 1e-15);
    icm.encode(&state, &phi);
    icm.encode(&next, &phi_next);
    try std.testing.expect(icm.forwardLoss(&phi, &action, &phi_next) < loss_before);
}

test "perfect latent prediction yields zero curiosity" {
    const gpa = std.testing.allocator;
    var icm = try ICM.init(gpa, 2, 2, 1, 4);
    defer icm.deinit(gpa);
    zeroWeights(&icm);
    icm.enc[0] = 1.0;
    icm.enc[3] = 1.0;
    icm.fwd[0] = 1.0;
    icm.fwd[4] = 1.0;
    const state = [_]f64{ 0.3, -0.4 };
    const action = [_]f64{2.0};
    var phi: [2]f64 = undefined;
    var phi_next: [2]f64 = undefined;
    icm.encode(&state, &phi);
    icm.encode(&state, &phi_next);
    try std.testing.expectApproxEqAbs(0.0, icm.curiosityBonus(&phi, &action, &phi_next), 1e-12);
    const next2 = [_]f64{ -0.3, 0.4 };
    icm.encode(&next2, &phi_next);
    const b: f64 = icm.curiosityBonus(&phi, &action, &phi_next);
    try std.testing.expect(b > 0.01);
    try std.testing.expectApproxEqAbs(b, icm.curiosityBonus(&phi, &[_]f64{-99.0}, &phi_next), 1e-15);
    const res = try icm.trainStep(gpa, &state, &action, &state);
    try std.testing.expectApproxEqAbs(0.0, res.bonus_raw, 1e-12);
    try std.testing.expectApproxEqAbs(0.0, res.bonus_norm, 1e-12);
    try std.testing.expect(std.math.isFinite(res.loss_inv));
}
