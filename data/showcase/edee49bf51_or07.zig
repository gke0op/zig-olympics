//! TOPIC: [probabilistic and bayesian] LinUCB Li-Chu Disjoint-Hybrid Ridge Upper-Confidence Contextual Bandit
const std = @import("std");

fn dot(comptime D: usize, a: *const [D]f64, b: *const [D]f64) f64 {
    var s: f64 = 0.0;
    for (0..D) |i| s += a[i] * b[i];
    return s;
}

fn matVec(comptime D: usize, m: *const [D][D]f64, v: *const [D]f64, out: *[D]f64) void {
    for (0..D) |i| {
        var s: f64 = 0.0;
        for (0..D) |j| s += m[i][j] * v[j];
        out[i] = s;
    }
}

// Solve A x = b for SPD A via Cholesky A = L L^T. Returns false if not PD.
fn choleskySolve(comptime D: usize, a: *const [D][D]f64, b: *const [D]f64, out: *[D]f64) bool {
    var l: [D][D]f64 = @splat(@splat(0.0));
    for (0..D) |i| {
        for (0..i + 1) |j| {
            var s: f64 = a[i][j];
            for (0..j) |k| s -= l[i][k] * l[j][k];
            if (i == j) {
                if (s <= 0.0 or !std.math.isFinite(s)) return false;
                l[i][j] = @sqrt(s);
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    var y: [D]f64 = @splat(0.0);
    for (0..D) |i| {
        var s: f64 = b[i];
        for (0..i) |k| s -= l[i][k] * y[k];
        y[i] = s / l[i][i];
    }
    for (0..D) |rev| {
        const i: usize = D - 1 - rev;
        var s: f64 = y[i];
        for (i + 1..D) |k| s -= l[k][i] * out[k];
        out[i] = s / l[i][i];
    }
    return true;
}

fn quadFormInv(comptime D: usize, a_inv: *const [D][D]f64, x: *const [D]f64) f64 {
    var tmp: [D]f64 = @splat(0.0);
    matVec(D, a_inv, x, &tmp);
    return dot(D, x, &tmp);
}

// Disjoint LinUCB: separate theta_a per arm, A_a^{-1} maintained by Sherman-Morrison.
pub fn DisjointLinUCB(comptime D: usize, comptime N: usize) type {
    return struct {
        lambda: f64,
        alpha: f64,
        a_inv: [N][D][D]f64,
        b: [N][D]f64,
        counts: [N]usize,
        total_pulls: usize,
        total_reward: f64,

        pub fn init(lambda: f64, alpha: f64) @This() {
            var self: @This() = undefined;
            self.lambda = lambda;
            self.alpha = alpha;
            self.b = @splat(@splat(0.0));
            self.counts = @splat(0);
            self.total_pulls = 0;
            self.total_reward = 0.0;
            for (0..N) |a| {
                self.a_inv[a] = @splat(@splat(0.0));
                for (0..D) |i| self.a_inv[a][i][i] = 1.0 / lambda;
            }
            return self;
        }

        pub fn theta(self: *const @This(), arm: usize, out: *[D]f64) void {
            matVec(D, &self.a_inv[arm], &self.b[arm], out);
        }

        pub fn confidence(self: *const @This(), arm: usize, x: *const [D]f64) f64 {
            const q: f64 = quadFormInv(D, &self.a_inv[arm], x);
            return self.alpha * @sqrt(@max(q, 0.0));
        }

        pub fn pValue(self: *const @This(), arm: usize, x: *const [D]f64) f64 {
            var th: [D]f64 = @splat(0.0);
            self.theta(arm, &th);
            return dot(D, &th, x) + self.confidence(arm, x);
        }

        pub fn chooseArm(self: *const @This(), x: *const [D]f64) usize {
            var best: usize = 0;
            var best_p: f64 = self.pValue(0, x);
            for (1..N) |a| {
                const p: f64 = self.pValue(a, x);
                if (p > best_p) {
                    best_p = p;
                    best = a;
                }
            }
            return best;
        }

        // Rank-1 Sherman-Morrison: (A+xx^T)^{-1}=A^{-1}-A^{-1}xx^TA^{-1}/(1+x^TA^{-1}x)
        pub fn update(self: *@This(), arm: usize, x: *const [D]f64, reward: f64) void {
            var ax: [D]f64 = @splat(0.0);
            matVec(D, &self.a_inv[arm], x, &ax);
            const denom: f64 = 1.0 + dot(D, x, &ax);
            for (0..D) |i| {
                for (0..D) |j| {
                    self.a_inv[arm][i][j] -= (ax[i] * ax[j]) / denom;
                }
            }
            for (0..D) |i| self.b[arm][i] += reward * x[i];
            self.counts[arm] += 1;
            self.total_pulls += 1;
            self.total_reward += reward;
        }

        pub fn averageReward(self: *const @This()) f64 {
            if (self.total_pulls == 0) return 0.0;
            return self.total_reward / @as(f64, @floatFromInt(self.total_pulls));
        }
    };
}

// Hybrid LinUCB (Li-Chu): shared theta0 plus per-arm deviation.
// A_tilde_a = A_a + A0 - lambda I,  b_tilde_a = b_a + b0,  theta_tilde = A_tilde^{-1} b_tilde
pub fn HybridLinUCB(comptime D: usize, comptime N: usize) type {
    return struct {
        lambda: f64,
        alpha: f64,
        a_arm: [N][D][D]f64,
        b_arm: [N][D]f64,
        a0: [D][D]f64,
        b0: [D]f64,
        counts: [N]usize,
        total_pulls: usize,
        total_reward: f64,

        pub fn init(lambda: f64, alpha: f64) @This() {
            var self: @This() = undefined;
            self.lambda = lambda;
            self.alpha = alpha;
            self.a_arm = @splat(@splat(@splat(0.0)));
            self.b_arm = @splat(@splat(0.0));
            self.a0 = @splat(@splat(0.0));
            self.b0 = @splat(0.0);
            self.counts = @splat(0);
            self.total_pulls = 0;
            self.total_reward = 0.0;
            for (0..N) |a| {
                for (0..D) |i| self.a_arm[a][i][i] = lambda;
            }
            for (0..D) |i| self.a0[i][i] = lambda;
            return self;
        }

        fn tilde(self: *const @This(), arm: usize, a_tilde: *[D][D]f64, b_tilde: *[D]f64) void {
            for (0..D) |i| {
                b_tilde[i] = self.b_arm[arm][i] + self.b0[i];
                for (0..D) |j| {
                    var v: f64 = self.a_arm[arm][i][j] + self.a0[i][j];
                    if (i == j) v -= self.lambda;
                    a_tilde[i][j] = v;
                }
            }
        }

        pub fn theta(self: *const @This(), arm: usize, out: *[D]f64) void {
            var at: [D][D]f64 = @splat(@splat(0.0));
            var bt: [D]f64 = @splat(0.0);
            self.tilde(arm, &at, &bt);
            const ok: bool = choleskySolve(D, &at, &bt, out);
            if (!ok) {
                for (0..D) |i| out[i] = 0.0;
            }
        }

        pub fn confidence(self: *const @This(), arm: usize, x: *const [D]f64) f64 {
            var at: [D][D]f64 = @splat(@splat(0.0));
            var bt: [D]f64 = @splat(0.0);
            self.tilde(arm, &at, &bt);
            var sol: [D]f64 = @splat(0.0);
            // Confidence needs x^T A_tilde^{-1} x: solve A_tilde sol = x (not = b_tilde, which gives theta).
            if (!choleskySolve(D, &at, x, &sol)) return self.alpha * @sqrt(dot(D, x, x) / self.lambda);
            const q: f64 = dot(D, x, &sol);
            return self.alpha * @sqrt(@max(q, 0.0));
        }

        pub fn pValue(self: *const @This(), arm: usize, x: *const [D]f64) f64 {
            var th: [D]f64 = @splat(0.0);
            self.theta(arm, &th);
            return dot(D, &th, x) + self.confidence(arm, x);
        }

        pub fn chooseArm(self: *const @This(), x: *const [D]f64) usize {
            var best: usize = 0;
            var best_p: f64 = self.pValue(0, x);
            for (1..N) |a| {
                const p: f64 = self.pValue(a, x);
                if (p > best_p) {
                    best_p = p;
                    best = a;
                }
            }
            return best;
        }

        pub fn update(self: *@This(), arm: usize, x: *const [D]f64, reward: f64) void {
            for (0..D) |i| {
                self.b_arm[arm][i] += reward * x[i];
                self.b0[i] += reward * x[i];
                for (0..D) |j| {
                    const v: f64 = x[i] * x[j];
                    self.a_arm[arm][i][j] += v;
                    self.a0[i][j] += v;
                }
            }
            self.counts[arm] += 1;
            self.total_pulls += 1;
            self.total_reward += reward;
        }

        pub fn averageReward(self: *const @This()) f64 {
            if (self.total_pulls == 0) return 0.0;
            return self.total_reward / @as(f64, @floatFromInt(self.total_pulls));
        }
    };
}

test "disjoint init: zero theta, pure exploration bonus" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const Bandit = DisjointLinUCB(4, 3);
    var bandit = Bandit.init(1.0, 0.5);
    const x = [4]f64{ 1.0, 0.0, 0.0, 0.0 };
    var th: [4]f64 = @splat(9.0);
    bandit.theta(0, &th);
    try std.testing.expectApproxEqAbs(0.0, th[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, th[3], 1e-12);
    try std.testing.expectApproxEqAbs(0.5, bandit.pValue(0, &x), 1e-12);
    try std.testing.expectApproxEqAbs(0.5, bandit.confidence(1, &x), 1e-12);
    try std.testing.expectEqual(@as(usize, 0), bandit.chooseArm(&x));
    try std.testing.expectEqual(@as(usize, 0), bandit.total_pulls);
}

test "disjoint update shrinks confidence along observed direction only" {
    const Bandit = DisjointLinUCB(3, 2);
    var bandit = Bandit.init(1.0, 1.0);
    const x = [3]f64{ 1.0, 0.0, 0.0 };
    const y = [3]f64{ 0.0, 1.0, 0.0 };
    const c0: f64 = bandit.confidence(0, &x);
    bandit.update(0, &x, 2.0);
    const c1: f64 = bandit.confidence(0, &x);
    try std.testing.expectApproxEqAbs(1.0, c0, 1e-12);
    try std.testing.expectApproxEqAbs(@sqrt(0.5), c1, 1e-12);
    try std.testing.expect(c1 < c0);
    try std.testing.expectApproxEqAbs(1.0, bandit.confidence(0, &y), 1e-12);
    try std.testing.expectApproxEqAbs(1.0, bandit.confidence(1, &x), 1e-12);
    try std.testing.expectEqual(@as(usize, 1), bandit.counts[0]);
}

test "disjoint theta recovers true linear parameter" {
    const Bandit = DisjointLinUCB(2, 2);
    var bandit = Bandit.init(0.01, 0.1);
    const true_th = [2]f64{ 2.0, -1.0 };
    const ctxs = [_][2]f64{ .{ 1.0, 0.0 }, .{ 0.0, 1.0 }, .{ 1.0, 1.0 }, .{ 1.0, -1.0 }, .{ 2.0, 1.0 }, .{ 1.0, 2.0 } };
    for (ctxs) |x| {
        const r: f64 = dot(2, &true_th, &x);
        bandit.update(0, &x, r);
    }
    var th: [2]f64 = @splat(0.0);
    bandit.theta(0, &th);
    try std.testing.expectApproxEqAbs(2.0, th[0], 0.05);
    try std.testing.expectApproxEqAbs(-1.0, th[1], 0.05);
    try std.testing.expectEqual(@as(usize, 6), bandit.total_pulls);
    try std.testing.expect(bandit.pValue(0, &ctxs[2]) > bandit.pValue(0, &ctxs[0]) - 1.0);
}

test "disjoint chooses arm with higher estimated reward after learning" {
    const Bandit = DisjointLinUCB(2, 2);
    var bandit = Bandit.init(1.0, 0.0);
    const x = [2]f64{ 1.0, 0.0 };
    bandit.update(0, &x, 0.0);
    bandit.update(1, &x, 3.0);
    bandit.update(1, &x, 3.0);
    try std.testing.expectEqual(@as(usize, 1), bandit.chooseArm(&x));
    try std.testing.expect(bandit.pValue(1, &x) > bandit.pValue(0, &x));
    try std.testing.expectApproxEqAbs(2.0, bandit.pValue(1, &x), 1e-9);
    try std.testing.expectApproxEqAbs(2.0, bandit.averageReward(), 1e-12);
}

test "disjoint zero context: no bonus, no learning" {
    const Bandit = DisjointLinUCB(3, 3);
    var bandit = Bandit.init(2.0, 1.5);
    const x = [3]f64{ 0.0, 0.0, 0.0 };
    try std.testing.expectApproxEqAbs(0.0, bandit.pValue(2, &x), 1e-12);
    bandit.update(1, &x, 5.0);
    var th: [3]f64 = @splat(7.0);
    bandit.theta(1, &th);
    try std.testing.expectApproxEqAbs(0.0, th[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, bandit.pValue(1, &x), 1e-12);
    try std.testing.expectEqual(@as(usize, 0), bandit.chooseArm(&x));
    try std.testing.expectApproxEqAbs(5.0, bandit.total_reward, 1e-12);
}

test "disjoint lambda scales initial bonus and shrinkage" {
    const B1 = DisjointLinUCB(2, 2);
    var small = B1.init(0.25, 1.0);
    var large = B1.init(4.0, 1.0);
    const x = [2]f64{ 1.0, 0.0 };
    try std.testing.expectApproxEqAbs(2.0, small.pValue(0, &x), 1e-12);
    try std.testing.expectApproxEqAbs(0.5, large.pValue(0, &x), 1e-12);
    small.update(0, &x, 1.0);
    large.update(0, &x, 1.0);
    var ts: [2]f64 = @splat(0.0);
    var tl: [2]f64 = @splat(0.0);
    small.theta(0, &ts);
    large.theta(0, &tl);
    try std.testing.expectApproxEqAbs(0.8, ts[0], 1e-12);
    try std.testing.expectApproxEqAbs(0.2, tl[0], 1e-12);
    try std.testing.expect(ts[0] > tl[0]);
}

test "disjoint Sherman-Morrison matches direct ridge solve" {
    const Bandit = DisjointLinUCB(3, 1);
    var bandit = Bandit.init(1.0, 0.0);
    const xs = [_][3]f64{ .{ 1.0, 2.0, 0.0 }, .{ 0.0, 1.0, 1.0 }, .{ 2.0, 0.0, 1.0 } };
    const rs = [_]f64{ 1.0, -1.0, 2.0 };
    for (0..3) |i| bandit.update(0, &xs[i], rs[i]);
    // A = I + sum xx^T, b = sum r x ; solve via Cholesky and compare theta
    var a: [3][3]f64 = @splat(@splat(0.0));
    var b: [3]f64 = @splat(0.0);
    for (0..3) |i| a[i][i] = 1.0;
    for (0..3) |k| {
        for (0..3) |i| {
            b[i] += rs[k] * xs[k][i];
            for (0..3) |j| a[i][j] += xs[k][i] * xs[k][j];
        }
    }
    var expected: [3]f64 = @splat(0.0);
    try std.testing.expect(choleskySolve(3, &a, &b, &expected));
    var got: [3]f64 = @splat(0.0);
    bandit.theta(0, &got);
    for (0..3) |i| try std.testing.expectApproxEqAbs(expected[i], got[i], 1e-10);
    try std.testing.expectApproxEqAbs(2.0, bandit.total_reward, 1e-12);
}

test "hybrid init and shared learning transfers across arms" {
    const Bandit = HybridLinUCB(2, 3);
    var bandit = Bandit.init(1.0, 0.0);
    const x = [2]f64{ 1.0, 0.0 };
    try std.testing.expectApproxEqAbs(0.0, bandit.pValue(0, &x), 1e-12);
    bandit.update(0, &x, 4.0);
    bandit.update(0, &x, 4.0);
    var th1: [2]f64 = @splat(0.0);
    bandit.theta(1, &th1);
    // Untouched arm 1 still benefits from shared b0/A0: tilde = A1+A0-I
    try std.testing.expect(th1[0] > 0.5);
    try std.testing.expect(bandit.pValue(1, &x) > 1.0);
    try std.testing.expectApproxEqAbs(4.0, bandit.averageReward(), 1e-12);
    try std.testing.expectEqual(@as(usize, 2), bandit.total_pulls);
}

test "hybrid recovers shared theta and chooses best arm" {
    const Bandit = HybridLinUCB(2, 2);
    var bandit = Bandit.init(0.01, 0.0);
    const x = [2]f64{ 1.0, 0.0 };
    const y = [2]f64{ 0.0, 1.0 };
    // arm1 true reward 3*x0, arm0 reward 0 on same context.
    // Hybrid tilde estimator pools shared (A0,b0) with per-arm (Aa,ba), so with
    // 8 pulls of arm1 and 2 of arm0: theta1_0 = 48/18.01 ~= 2.66, theta0_0 = 24/12.01 ~= 2.0.
    // Equal pulls would give theta1_0 ~= 2.0 (shared component averages both arms).
    for (0..8) |_| bandit.update(1, &x, 3.0);
    for (0..2) |_| bandit.update(0, &x, 0.0);
    bandit.update(1, &y, 0.0);
    try std.testing.expectEqual(@as(usize, 1), bandit.chooseArm(&x));
    try std.testing.expect(bandit.pValue(1, &x) > 2.0);
    try std.testing.expect(bandit.pValue(1, &x) > bandit.pValue(0, &x));
    try std.testing.expect(bandit.pValue(0, &x) > 1.5);
    var th: [2]f64 = @splat(0.0);
    bandit.theta(1, &th);
    try std.testing.expectApproxEqAbs(2.665, th[0], 0.05);
    try std.testing.expectApproxEqAbs(0.0, th[1], 0.05);
    try std.testing.expectEqual(@as(usize, 9), bandit.counts[1]);
    try std.testing.expectEqual(@as(usize, 2), bandit.counts[0]);
}

test "hybrid confidence positive and shrinks with pulls" {
    const Bandit = HybridLinUCB(3, 2);
    var bandit = Bandit.init(1.0, 1.0);
    const x = [3]f64{ 1.0, 0.0, 0.0 };
    const c0: f64 = bandit.confidence(0, &x);
    bandit.update(0, &x, 1.0);
    const c1: f64 = bandit.confidence(0, &x);
    bandit.update(0, &x, 1.0);
    const c2: f64 = bandit.confidence(0, &x);
    try std.testing.expectApproxEqAbs(1.0, c0, 1e-9);
    try std.testing.expect(c1 < c0);
    try std.testing.expect(c2 < c1);
    try std.testing.expect(c2 > 0.0);
    try std.testing.expectApproxEqAbs(1.0, bandit.averageReward(), 1e-12);
}

test "cholesky solver handles identity and diagonal systems" {
    const a = [2][2]f64{ .{ 4.0, 0.0 }, .{ 0.0, 9.0 } };
    const b = [2]f64{ 8.0, 27.0 };
    var out: [2]f64 = @splat(0.0);
    try std.testing.expect(choleskySolve(2, &a, &b, &out));
    try std.testing.expectApproxEqAbs(2.0, out[0], 1e-12);
    try std.testing.expectApproxEqAbs(3.0, out[1], 1e-12);
    const bad = [2][2]f64{ .{ 1.0, 2.0 }, .{ 2.0, 1.0 } };
    var out2: [2]f64 = @splat(0.0);
    try std.testing.expect(!choleskySolve(2, &bad, &b, &out2));
}

test "bandit simulation: greedy after exploration earns near-optimal reward" {
    const gpa = std.testing.allocator;
    _ = gpa;
    const Bandit = DisjointLinUCB(2, 2);
    var bandit = Bandit.init(1.0, 0.5);
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();
    const ctxs = [_][2]f64{ .{ 1.0, 0.0 }, .{ 0.0, 1.0 } };
    var optimal_hits: usize = 0;
    for (0..200) |t| {
        const x = ctxs[t % 2];
        const arm: usize = bandit.chooseArm(&x);
        // arm0 pays x0, arm1 pays x1; optimal matches context
        const reward: f64 = if (arm == t % 2) 1.0 else 0.0;
        if (arm == t % 2) optimal_hits += 1;
        bandit.update(arm, &x, reward + 0.01 * (rand.float(f64) - 0.5));
    }
    try std.testing.expect(bandit.total_pulls == 200);
    try std.testing.expect(optimal_hits > 150);
    try std.testing.expect(bandit.averageReward() > 0.7);
    try std.testing.expect(bandit.counts[0] > 20);
    try std.testing.expect(bandit.counts[1] > 20);
}
