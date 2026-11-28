//! TOPIC: [ml and neural nets] GRPO advantage normalizer and clipped KL objective
//!
//! Group Relative Policy Optimization (GRPO): for each prompt, a group of G
//! sampled completions is scored by a reward (or reward model). The group mean
//! acts as a baseline so no value network is needed. Advantages are computed as
//!   A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
//! and the policy is updated with a clipped surrogate objective plus an explicit
//! KL regularizer against a reference policy:
//!   ratio_i = exp(logp_policy - logp_ref_old)
//!   surr    = min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
//!   kl      = exp(logp_ref - logp_policy) - (logp_ref - logp_policy) - 1
//!   loss    = -(surr - beta * kl)
//! The KL estimator used here is the non-negative, unbiased-in-k3 style estimator
//! k3 = r' - log(r') - 1 with r' = p_ref/p_policy, which is >= 0 pointwise.

const std = @import("std");

pub const GrpoError = error{
    EmptyGroup,
    LengthMismatch,
    NonFinite,
    InvalidEpsilon,
    ZeroVariance,
};

/// Configuration for a GRPO loss computation.
pub const GrpoConfig = struct {
    /// PPO-style clipping range for the probability ratio. Must be in (0, 1).
    clip_eps: f64 = 0.2,
    /// Strength of the KL penalty against the reference policy. Must be >= 0.
    beta: f64 = 0.01,
    /// Small constant added to the group std-dev to avoid division by zero.
    std_eps: f64 = 1e-8,

    pub fn validate(self: GrpoConfig) GrpoError!void {
        if (std.math.isNan(self.clip_eps) or std.math.isNan(self.beta) or std.math.isNan(self.std_eps))
            return error.NonFinite;
        if (std.math.isInf(self.clip_eps) or std.math.isInf(self.beta) or std.math.isInf(self.std_eps))
            return error.NonFinite;
        if (!(self.clip_eps > 0.0 and self.clip_eps < 1.0)) return error.InvalidEpsilon;
        if (!(self.beta >= 0.0)) return error.InvalidEpsilon;
        if (!(self.std_eps >= 0.0)) return error.InvalidEpsilon;
    }
};

/// Statistics describing a group of scalar scores.
pub const GroupStats = struct {
    mean: f64,
    variance: f64,
    std_dev: f64,
    min: f64,
    max: f64,
    count: usize,

    /// Coefficient of variation, useful as a reward-collapse diagnostic.
    /// Returns 0 for constant groups.
    pub fn coefficientOfVariation(self: GroupStats) f64 {
        if (self.std_dev == 0.0) return 0.0;
        const denom = @abs(self.mean);
        if (denom < 1e-12) return 0.0;
        return self.std_dev / denom;
    }
};

/// Compute group statistics over a slice of rewards. Population variance.
pub fn groupStats(rewards: []const f64) GrpoError!GroupStats {
    if (rewards.len == 0) return error.EmptyGroup;
    var sum: f64 = 0.0;
    var mn: f64 = std.math.floatMax(f64);
    var mx: f64 = -std.math.floatMax(f64);
    for (rewards) |r| {
        if (!std.math.isFinite(r)) return error.NonFinite;
        sum += r;
        if (r < mn) mn = r;
        if (r > mx) mx = r;
    }
    const n: f64 = @floatFromInt(rewards.len);
    const mean = sum / n;
    var sq: f64 = 0.0;
    for (rewards) |r| {
        const d = r - mean;
        sq += d * d;
    }
    const variance = sq / n;
    return .{
        .mean = mean,
        .variance = variance,
        .std_dev = @sqrt(variance),
        .min = mn,
        .max = mx,
        .count = rewards.len,
    };
}

/// Normalize a group of rewards into GRPO advantages.
/// Advantages of a constant group are all exactly 0. The caller owns the
/// returned slice and must free it with the same allocator.
pub fn normalizeAdvantages(
    allocator: std.mem.Allocator,
    rewards: []const f64,
    std_eps: f64,
) (GrpoError || std.mem.Allocator.Error)![]f64 {
    if (!(std_eps >= 0.0) or std.math.isNan(std_eps)) return error.InvalidEpsilon;
    const stats = try groupStats(rewards);
    const out = try allocator.alloc(f64, rewards.len);
    const denom = stats.std_dev + std_eps;
    if (denom == 0.0) {
        // std_eps == 0 and zero variance: define advantages as zero.
        for (out) |*o| o.* = 0.0;
        return out;
    }
    for (rewards, out) |r, *o| o.* = (r - stats.mean) / denom;
    return out;
}

/// Normalize advantages in place, avoiding allocation. Returns group stats.
pub fn normalizeAdvantagesInPlace(rewards: []f64, std_eps: f64) GrpoError!GroupStats {
    if (!(std_eps >= 0.0) or std.math.isNan(std_eps)) return error.InvalidEpsilon;
    const stats = try groupStats(rewards);
    const denom = stats.std_dev + std_eps;
    for (rewards) |*r| {
        r.* = if (denom == 0.0) 0.0 else (r.* - stats.mean) / denom;
    }
    return stats;
}

/// Pointwise k3 KL estimator: exp(ref - pol) - (ref - pol) - 1 >= 0 for all inputs.
/// Approximates KL(policy || ref) per token with the sign convention used by GRPO:
/// ref and pol are the reference and current policy log-probs of sampled tokens.
pub fn klK3(logp_policy: f64, logp_ref: f64) GrpoError!f64 {
    if (!std.math.isFinite(logp_policy) or !std.math.isFinite(logp_ref)) return error.NonFinite;
    const d = logp_ref - logp_policy;
    const v = @exp(d) - d - 1.0;
    return @max(v, 0.0);
}

/// Unclipped likelihood-ratio surrogate term: ratio * advantage.
pub fn surrogateUnclipped(ratio: f64, advantage: f64) f64 {
    return ratio * advantage;
}

/// Clipped surrogate: sign-aware min(ratio*A, clip(ratio)*A).
pub fn surrogateClipped(ratio: f64, advantage: f64, clip_eps: f64) f64 {
    const lo = 1.0 - clip_eps;
    const hi = 1.0 + clip_eps;
    const clipped = std.math.clamp(ratio, lo, hi);
    const a = ratio * advantage;
    const b = clipped * advantage;
    // min() semantics: for A >= 0 take the smaller, for A < 0 the larger
    // is already handled because multiply by negative flips magnitude ordering;
    // PPO uses min() for both and that implements the pessimistic bound.
    return @min(a, b);
}

/// Fraction of ratios clipped given advantages; diagnostic for clipping bias.
pub fn clipFraction(ratios: []const f64, clip_eps: f64) GrpoError!f64 {
    if (ratios.len == 0) return error.EmptyGroup;
    for (ratios) |r| {
        if (!std.math.isFinite(r)) return error.NonFinite;
    }
    var clipped: usize = 0;
    for (ratios) |r| {
        if (r < 1.0 - clip_eps or r > 1.0 + clip_eps) clipped += 1;
    }
    return @as(f64, @floatFromInt(clipped)) / @as(f64, @floatFromInt(ratios.len));
}

/// Signed fraction of advantages that were clipped away (i.e. gradient-inert).
/// Positive advantages with ratio > 1+eps and negative advantages with ratio < 1-eps
/// receive no gradient under the clipped min() objective.
pub fn gradientStarvedFraction(
    ratios: []const f64,
    advantages: []const f64,
    clip_eps: f64,
) GrpoError!f64 {
    if (ratios.len != advantages.len) return error.LengthMismatch;
    if (ratios.len == 0) return error.EmptyGroup;
    var starved: usize = 0;
    for (ratios, advantages) |r, a| {
        if (!std.math.isFinite(r) or !std.math.isFinite(a)) return error.NonFinite;
        const starved_pos = a > 0.0 and r > 1.0 + clip_eps;
        const starved_neg = a < 0.0 and r < 1.0 - clip_eps;
        if (starved_pos or starved_neg) starved += 1;
    }
    return @as(f64, @floatFromInt(starved)) / @as(f64, @floatFromInt(ratios.len));
}

/// Result of a per-token GRPO loss evaluation.
pub const TokenLoss = struct {
    ratio: f64,
    unclipped: f64,
    clipped_value: f64,
    surrogate: f64,
    kl: f64,
    /// Loss (to minimize): -(surrogate - beta * kl)
    loss: f64,
    is_clipped: bool,
};

/// Evaluate the per-token GRPO loss term. `logp_old` is the behavior ("old")
/// policy log-prob that generated the tokens; `logp_policy` is the current
/// policy (being optimized); `logp_ref` the frozen reference model.
pub fn tokenLoss(
    cfg: GrpoConfig,
    advantage: f64,
    logp_old: f64,
    logp_policy: f64,
    logp_ref: f64,
) GrpoError!TokenLoss {
    try cfg.validate();
    if (!std.math.isFinite(advantage) or !std.math.isFinite(logp_old) or
        !std.math.isFinite(logp_policy) or !std.math.isFinite(logp_ref))
        return error.NonFinite;
    const log_ratio = logp_policy - logp_old;
    const ratio = @exp(log_ratio);
    const unclipped = ratio * advantage;
    const lo = 1.0 - cfg.clip_eps;
    const hi = 1.0 + cfg.clip_eps;
    const clipped_ratio = std.math.clamp(ratio, lo, hi);
    const clipped_value = clipped_ratio * advantage;
    const surrogate = surrogateClipped(ratio, advantage, cfg.clip_eps);
    const kl = try klK3(logp_policy, logp_ref);
    const loss = -(surrogate - cfg.beta * kl);
    return .{
        .ratio = ratio,
        .unclipped = unclipped,
        .clipped_value = clipped_value,
        .surrogate = surrogate,
        .kl = kl,
        .loss = loss,
        .is_clipped = (ratio < lo or ratio > hi),
    };
}

/// Batch mean loss and diagnostics over paired per-token values.
pub const BatchReport = struct {
    mean_loss: f64,
    mean_surrogate: f64,
    mean_kl: f64,
    clip_fraction: f64,
    token_count: usize,
};

pub fn batchReport(
    cfg: GrpoConfig,
    advantages: []const f64,
    logp_old: []const f64,
    logp_policy: []const f64,
    logp_ref: []const f64,
) GrpoError!BatchReport {
    try cfg.validate();
    const n = advantages.len;
    if (n == 0) return error.EmptyGroup;
    if (logp_old.len != n or logp_policy.len != n or logp_ref.len != n)
        return error.LengthMismatch;
    var sum_loss: f64 = 0.0;
    var sum_surr: f64 = 0.0;
    var sum_kl: f64 = 0.0;
    var clipped: usize = 0;
    const lo = 1.0 - cfg.clip_eps;
    const hi = 1.0 + cfg.clip_eps;
    for (advantages, logp_old, logp_policy, logp_ref) |a, o, p, r| {
        const tl = try tokenLoss(cfg, a, o, p, r);
        sum_loss += tl.loss;
        sum_surr += tl.surrogate;
        sum_kl += tl.kl;
        const ratio = @exp(p - o);
        if (ratio < lo or ratio > hi) clipped += 1;
    }
    const nf: f64 = @floatFromInt(n);
    return .{
        .mean_loss = sum_loss / nf,
        .mean_surrogate = sum_surr / nf,
        .mean_kl = sum_kl / nf,
        .clip_fraction = @as(f64, @floatFromInt(clipped)) / nf,
        .token_count = n,
    };
}

/// Importance-sampling weight clip used in naive off-policy GRPO variants.
pub fn importanceWeight(ratio: f64, clip_eps: f64) f64 {
    return std.math.clamp(ratio, 0.0, 1.0 + clip_eps);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "groupStats computes mean, variance and extremes" {
    const rewards = [_]f64{ 1.0, 2.0, 3.0, 4.0 };
    const s = try groupStats(&rewards);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), s.mean, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.25), s.variance, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, @sqrt(1.25)), s.std_dev, 1e-12);
    try std.testing.expectEqual(@as(f64, 1.0), s.min);
    try std.testing.expectEqual(@as(f64, 4.0), s.max);
    try std.testing.expectEqual(@as(usize, 4), s.count);
}

test "groupStats rejects empty and non-finite input" {
    try std.testing.expectError(error.EmptyGroup, groupStats(&[_]f64{}));
    try std.testing.expectError(error.NonFinite, groupStats(&[_]f64{ 1.0, std.math.nan(f64) }));
    try std.testing.expectError(error.NonFinite, groupStats(&[_]f64{std.math.inf(f64)}));
}

test "normalizeAdvantages produces zero-mean unit-variance output" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const rewards = [_]f64{ 0.5, -1.5, 2.0, 0.0, 3.25, -0.75 };
    const adv = try normalizeAdvantages(arena.allocator(), &rewards, 1e-8);
    var sum: f64 = 0.0;
    for (adv) |a| sum += a;
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), sum / @as(f64, @floatFromInt(adv.len)), 1e-9);
    var var_sum: f64 = 0.0;
    for (adv) |a| var_sum += a * a;
    const norm_var = var_sum / @as(f64, @floatFromInt(adv.len));
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), norm_var, 1e-6);
    try std.testing.expectEqual(rewards.len, adv.len);
}

test "normalizeAdvantages of a constant group yields all zeros" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const rewards = [_]f64{ 7.0, 7.0, 7.0 };
    const adv = try normalizeAdvantages(arena.allocator(), &rewards, 1e-8);
    for (adv) |a| try std.testing.expectEqual(@as(f64, 0.0), a);
}

test "normalizeAdvantagesInPlace mutates and reports stats" {
    var rewards = [_]f64{ 10.0, 20.0, 30.0 };
    const stats = try normalizeAdvantagesInPlace(&rewards, 1e-8);
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), stats.mean, 1e-10);
    try std.testing.expect(rewards[0] < 0.0);
    try std.testing.expect(rewards[2] > 0.0);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), rewards[0] + rewards[1] + rewards[2], 1e-9);
}

test "klK3 is non-negative and zero at identical distributions" {
    try std.testing.expectEqual(@as(f64, 0.0), try klK3(-2.0, -2.0));
    try std.testing.expect((try klK3(0.0, -1.0)) > 0.0);
    try std.testing.expect((try klK3(-3.0, -0.5)) > 0.0);
    // Known value: d = ln(2) => exp(d) - d - 1 = 2 - ln2 - 1 = 1 - ln2
    const d = @log(@as(f64, 2.0));
    try std.testing.expectApproxEqAbs(1.0 - d, try klK3(-d, 0.0), 1e-12);
    try std.testing.expectError(error.NonFinite, klK3(std.math.inf(f64), 0.0));
}

test "surrogateClipped matches min() of ratios for both signs of advantage" {
    // Positive advantage: ratios above 1+eps clipped to 1+eps.
    const hi_pos = surrogateClipped(1.5, 2.0, 0.2);
    try std.testing.expectApproxEqAbs(@as(f64, 1.2 * 2.0), hi_pos, 1e-12);
    // Negative advantage: ratios below 1-eps clip up to 0.8; min() picks the
    // more pessimistic (clipped) term -1.6.
    const lo_neg = surrogateClipped(0.5, -2.0, 0.2);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8 * -2.0), lo_neg, 1e-12);
    // Inside band: equals unclipped regardless of sign.
    try std.testing.expectApproxEqAbs(@as(f64, 1.1 * 3.0), surrogateClipped(1.1, 3.0, 0.2), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9 * -3.0), surrogateClipped(0.9, -3.0, 0.2), 1e-12);
}

test "tokenLoss decomposes surrogate and kl correctly at identity" {
    const cfg = GrpoConfig{ .clip_eps = 0.2, .beta = 0.1, .std_eps = 1e-8 };
    const tl = try tokenLoss(cfg, 1.5, -1.0, -1.0, -1.0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), tl.ratio, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), tl.surrogate, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), tl.kl, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1.5), tl.loss, 1e-12);
    try std.testing.expect(!tl.is_clipped);
}

test "tokenLoss applies kl penalty and flags clipping" {
    const cfg = GrpoConfig{ .clip_eps = 0.2, .beta = 0.5, .std_eps = 1e-8 };
    // Policy moved a lot from old: ratio > 1+eps, positive advantage => clipped, no grad region.
    const tl = try tokenLoss(cfg, 2.0, -2.0, 0.0, -2.0);
    try std.testing.expect(tl.ratio > 1.2);
    try std.testing.expect(tl.is_clipped);
    // advantage positive & clipped: surrogate == clipped_value < unclipped
    try std.testing.expectApproxEqAbs(@as(f64, 1.2 * 2.0), tl.surrogate, 1e-9);
    // kl: ref=old=-2, policy=0 => d = -2 - 0 = -2 => e^-2 + 2 - 1 = 1 + e^-2
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 + @exp(-2.0)), tl.kl, 1e-9);
    // loss = -(surr - beta*kl)
    try std.testing.expectApproxEqAbs(-(2.4 - 0.5 * (1.0 + @exp(-2.0))), tl.loss, 1e-9);
}

test "tokenLoss rejects invalid configs and non-finite inputs" {
    const bad_clip = GrpoConfig{ .clip_eps = 1.5, .beta = 0.0 };
    try std.testing.expectError(error.InvalidEpsilon, tokenLoss(bad_clip, 1.0, 0.0, 0.0, 0.0));
    const bad_beta = GrpoConfig{ .clip_eps = 0.2, .beta = -0.1 };
    try std.testing.expectError(error.InvalidEpsilon, tokenLoss(bad_beta, 1.0, 0.0, 0.0, 0.0));
    const cfg = GrpoConfig{};
    try std.testing.expectError(error.NonFinite, tokenLoss(cfg, std.math.nan(f64), 0.0, 0.0, 0.0));
}

test "clipFraction and gradientStarvedFraction count correctly" {
    const ratios = [_]f64{ 1.0, 1.5, 0.5, 1.1 };
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), try clipFraction(&ratios, 0.2), 1e-12);
    // adv: +, +, -, + -> starved: ratio 1.5 pos (starved), ratio 0.5 neg (starved) => 2/4
    const adv = [_]f64{ 1.0, 1.0, -1.0, 1.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), try gradientStarvedFraction(&ratios, &adv, 0.2), 1e-12);
    try std.testing.expectError(error.LengthMismatch, gradientStarvedFraction(&ratios, adv[0..2], 0.2));
    try std.testing.expectError(error.EmptyGroup, clipFraction(&[_]f64{}, 0.2));
    // Boundary precision: negative-advantage ratio inside the band is NOT starved,
    // and a ratio exactly at 1 - eps is NOT starved (strict inequality).
    const edge_ratios = [_]f64{ 1.1, 0.8, 1.5 };
    const edge_adv = [_]f64{ -1.0, -1.0, -1.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), try gradientStarvedFraction(&edge_ratios, &edge_adv, 0.2), 1e-12);
    // Positive-advantage ratio exactly at 1 + eps is NOT starved (strict inequality).
    const edge_pos_ratios = [_]f64{ 1.2, 1.3, 1.0 };
    const edge_pos_adv = [_]f64{ 1.0, 1.0, 1.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 / 3.0), try gradientStarvedFraction(&edge_pos_ratios, &edge_pos_adv, 0.2), 1e-12);
}

test "batchReport aggregates means and matches per-token losses" {
    const cfg = GrpoConfig{ .clip_eps = 0.2, .beta = 0.01, .std_eps = 1e-8 };
    const adv = [_]f64{ 1.0, -1.0, 0.5 };
    const old = [_]f64{ -1.0, -1.0, -1.0 };
    const pol = [_]f64{ -0.9, -1.1, -1.0 };
    const ref = [_]f64{ -1.05, -0.95, -1.0 };
    const rep = try batchReport(cfg, &adv, &old, &pol, &ref);
    try std.testing.expectEqual(@as(usize, 3), rep.token_count);
    const t0 = try tokenLoss(cfg, adv[0], old[0], pol[0], ref[0]);
    const t1 = try tokenLoss(cfg, adv[1], old[1], pol[1], ref[1]);
    const t2 = try tokenLoss(cfg, adv[2], old[2], pol[2], ref[2]);
    try std.testing.expectApproxEqAbs((t0.loss + t1.loss + t2.loss) / 3.0, rep.mean_loss, 1e-12);
    try std.testing.expectApproxEqAbs((t0.kl + t1.kl + t2.kl) / 3.0, rep.mean_kl, 1e-12);
    try std.testing.expect(rep.clip_fraction >= 0.0 and rep.clip_fraction <= 1.0);
    // Identity ratios: no clipping expected.
    const rep2 = try batchReport(cfg, &adv, &old, &old, &old);
    try std.testing.expectEqual(@as(f64, 0.0), rep2.clip_fraction);
}

test "importanceWeight clamps negative ratios to zero" {
    try std.testing.expectEqual(@as(f64, 0.0), importanceWeight(-3.0, 0.2));
    try std.testing.expectEqual(@as(f64, 1.2), importanceWeight(5.0, 0.2));
    try std.testing.expectEqual(@as(f64, 1.1), importanceWeight(1.1, 0.2));
}

test "coefficientOfVariation is zero for constant groups" {
    const s = try groupStats(&[_]f64{ 4.0, 4.0, 4.0 });
    try std.testing.expectEqual(@as(f64, 0.0), s.coefficientOfVariation());
    const s2 = try groupStats(&[_]f64{ 1.0, 2.0, 3.0, 4.0 });
    try std.testing.expect(s2.coefficientOfVariation() > 0.0);
}

test "klK3 asymmetry distinguishes direction of divergence" {
    const fwd = try klK3(0.0, -1.0); // policy mass higher than ref
    const rev = try klK3(-1.0, 0.0);
    try std.testing.expect(fwd > 0.0 and rev > 0.0);
    try std.testing.expect(fwd != rev);
}

test "advantages are antisymmetric under reward sign flip" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const rewards = [_]f64{ 1.0, -2.0, 3.0, 0.25 };
    const adv = try normalizeAdvantages(arena.allocator(), &rewards, 1e-8);
    const neg = [_]f64{ -1.0, 2.0, -3.0, -0.25 };
    const adv2 = try normalizeAdvantages(arena.allocator(), &neg, 1e-8);
    for (adv, adv2) |a, b| try std.testing.expectApproxEqAbs(-a, b, 1e-9);
}

test "GrpoConfig.validate boundaries and nan" {
    // valid interior
    const ok = GrpoConfig{ .clip_eps = 0.5, .beta = 0.0, .std_eps = 0.0 };
    try ok.validate();
    // clip_eps boundaries invalid
    try std.testing.expectError(error.InvalidEpsilon, (GrpoConfig{ .clip_eps = 0.0 }).validate());
    try std.testing.expectError(error.InvalidEpsilon, (GrpoConfig{ .clip_eps = 1.0 }).validate());
    try std.testing.expectError(error.InvalidEpsilon, (GrpoConfig{ .clip_eps = -0.1 }).validate());
    try std.testing.expectError(error.InvalidEpsilon, (GrpoConfig{ .clip_eps = 1.1 }).validate());
    // beta negative invalid, zero valid
    try std.testing.expectError(error.InvalidEpsilon, (GrpoConfig{ .beta = -0.01 }).validate());
    // std_eps negative invalid
    try std.testing.expectError(error.InvalidEpsilon, (GrpoConfig{ .std_eps = -1e-9 }).validate());
    // nan config -> NonFinite
    try std.testing.expectError(error.NonFinite, (GrpoConfig{ .clip_eps = std.math.nan(f64) }).validate());
    try std.testing.expectError(error.NonFinite, (GrpoConfig{ .beta = std.math.nan(f64) }).validate());
    try std.testing.expectError(error.NonFinite, (GrpoConfig{ .std_eps = std.math.nan(f64) }).validate());
}

test "normalizeAdvantages handles std_eps zero and invalid" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    // zero variance with zero eps => all zeros (no division by zero)
    const rewards = [_]f64{ 5.0, 5.0, 5.0 };
    const adv = try normalizeAdvantages(arena.allocator(), &rewards, 0.0);
    for (adv) |a| try std.testing.expectEqual(@as(f64, 0.0), a);
    // invalid eps
    try std.testing.expectError(error.InvalidEpsilon, normalizeAdvantages(arena.allocator(), &rewards, -1e-9));
    try std.testing.expectError(error.InvalidEpsilon, normalizeAdvantages(arena.allocator(), &rewards, std.math.nan(f64)));
    // empty group
    try std.testing.expectError(error.EmptyGroup, normalizeAdvantages(arena.allocator(), &[_]f64{}, 1e-8));
    // in-place invalid eps
    var r2 = [_]f64{ 1.0, 2.0 };
    try std.testing.expectError(error.InvalidEpsilon, normalizeAdvantagesInPlace(&r2, -1.0));
}

test "groupStats single element and extremes" {
    const s = try groupStats(&[_]f64{42.0});
    try std.testing.expectEqual(@as(f64, 42.0), s.mean);
    try std.testing.expectEqual(@as(f64, 0.0), s.variance);
    try std.testing.expectEqual(@as(f64, 0.0), s.std_dev);
    try std.testing.expectEqual(@as(f64, 42.0), s.min);
    try std.testing.expectEqual(@as(f64, 42.0), s.max);
    try std.testing.expectEqual(@as(usize, 1), s.count);
    // coefficient of variation zero when mean zero-ish? std zero -> 0
    try std.testing.expectEqual(@as(f64, 0.0), s.coefficientOfVariation());
}

test "klK3 known values and non-negativity" {
    // d=0 => 0
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), try klK3(1.0, 1.0), 1e-12);
    // known: policy=0, ref=ln2 => d=ln2 => v = 2 - ln2 -1 = 1 - ln2
    const d = @log(@as(f64, 2.0));
    try std.testing.expectApproxEqAbs(1.0 - d, try klK3(0.0, d), 1e-12);
    // non-negative for random-ish
    try std.testing.expect((try klK3(-5.0, 5.0)) >= 0.0);
    try std.testing.expect((try klK3(5.0, -5.0)) >= 0.0);
    // non-finite
    try std.testing.expectError(error.NonFinite, klK3(std.math.nan(f64), 0.0));
    try std.testing.expectError(error.NonFinite, klK3(0.0, std.math.inf(f64)));
}

test "surrogateClipped boundary inclusivity" {
    const eps: f64 = 0.2;
    // exactly at bounds is not clipped in value (clamp keeps)
    try std.testing.expectApproxEqAbs(@as(f64, 1.2 * 2.0), surrogateClipped(1.2, 2.0, eps), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8 * -2.0), surrogateClipped(0.8, -2.0, eps), 1e-12);
    // outside
    try std.testing.expectApproxEqAbs(@as(f64, 1.2 * 2.0), surrogateClipped(1.5, 2.0, eps), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8 * -2.0), surrogateClipped(0.5, -2.0, eps), 1e-12);
    // unclipped when inside
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 * 3.0), surrogateClipped(1.0, 3.0, eps), 1e-12);
}

test "clipFraction boundary inclusivity" {
    const eps: f64 = 0.2;
    const lo = 1.0 - eps;
    const hi = 1.0 + eps;
    const ratios = [_]f64{ lo, hi, 1.0 };
    // exactly at bounds are NOT clipped (strict inequality)
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), try clipFraction(&ratios, eps), 1e-12);
    const ratios2 = [_]f64{ lo - 1e-9, hi + 1e-9 };
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), try clipFraction(&ratios2, eps), 1e-12);
    try std.testing.expectError(error.EmptyGroup, clipFraction(&[_]f64{}, eps));
    try std.testing.expectError(error.NonFinite, clipFraction(&[_]f64{std.math.nan(f64)}, eps));
}

test "gradientStarvedFraction boundaries strict" {
    const eps: f64 = 0.2;
    const lo = 1.0 - eps;
    const hi = 1.0 + eps;
    // ratio exactly at hi with positive adv is NOT starved
    const r1 = [_]f64{hi};
    const a1 = [_]f64{1.0};
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), try gradientStarvedFraction(&r1, &a1, eps), 1e-12);
    // ratio exactly at lo with negative adv is NOT starved
    const r2 = [_]f64{lo};
    const a2 = [_]f64{-1.0};
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), try gradientStarvedFraction(&r2, &a2, eps), 1e-12);
    // just outside => starved
    const r3 = [_]f64{hi + 1e-9};
    const a3 = [_]f64{1.0};
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), try gradientStarvedFraction(&r3, &a3, eps), 1e-12);
    try std.testing.expectError(error.LengthMismatch, gradientStarvedFraction(&r1, a1[0..0], eps));
}

test "tokenLoss is_clipped flag boundaries" {
    const cfg = GrpoConfig{ .clip_eps = 0.2, .beta = 0.0, .std_eps = 1e-8 };
    // ratio exactly 1.2 not clipped (strict)
    const tl1 = try tokenLoss(cfg, 1.0, 0.0, @log(@as(f64, 1.2)), 0.0);
    try std.testing.expect(!tl1.is_clipped);
    // ratio > 1.2 clipped
    const tl2 = try tokenLoss(cfg, 1.0, 0.0, @log(@as(f64, 1.3)), 0.0);
    try std.testing.expect(tl2.is_clipped);
    // loss sign check
    try std.testing.expectApproxEqAbs(-(tl2.surrogate - 0.0), tl2.loss, 1e-9);
}

test "batchReport clip_fraction matches and errors" {
    const cfg = GrpoConfig{ .clip_eps = 0.2, .beta = 0.0, .std_eps = 1e-8 };
    const adv = [_]f64{ 1.0, 1.0 };
    const old = [_]f64{ 0.0, 0.0 };
    const pol = [_]f64{ @log(@as(f64, 1.5)), 0.0 };
    const ref = [_]f64{ 0.0, 0.0 };
    const rep = try batchReport(cfg, &adv, &old, &pol, &ref);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), rep.clip_fraction, 1e-12);
    try std.testing.expectEqual(@as(usize, 2), rep.token_count);
    // errors
    try std.testing.expectError(error.EmptyGroup, batchReport(cfg, &[_]f64{}, &old, &pol, &ref));
    try std.testing.expectError(error.LengthMismatch, batchReport(cfg, &adv, old[0..1], &pol, &ref));
    try std.testing.expectError(error.InvalidEpsilon, batchReport(GrpoConfig{ .clip_eps = 2.0 }, &adv, &old, &pol, &ref));
}

test "importanceWeight boundaries" {
    try std.testing.expectEqual(@as(f64, 0.0), importanceWeight(-1.0, 0.2));
    try std.testing.expectEqual(@as(f64, 1.2), importanceWeight(10.0, 0.2));
    try std.testing.expectEqual(@as(f64, 0.5), importanceWeight(0.5, 0.2));
}

test "surrogateUnclipped and coefficientOfVariation" {
    try std.testing.expectEqual(@as(f64, 6.0), surrogateUnclipped(2.0, 3.0));
    const s = try groupStats(&[_]f64{ 2.0, 4.0, 4.0, 4.0 });
    try std.testing.expect(s.coefficientOfVariation() > 0.0);
    const s0 = try groupStats(&[_]f64{ 0.0, 0.0, 0.0 });
    try std.testing.expectEqual(@as(f64, 0.0), s0.coefficientOfVariation());
}
