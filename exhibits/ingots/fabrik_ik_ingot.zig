//! TOPIC: [generative and creative] 2D Inverse Kinematics (FABRIK and CCD) multi-joint articulated arm solver

const std = @import("std");

pub const Vec2 = struct {
    x: f64,
    y: f64,

    pub fn init(x: f64, y: f64) Vec2 {
        return .{ .x = x, .y = y };
    }
    pub fn add(a: Vec2, b: Vec2) Vec2 {
        return .{ .x = a.x + b.x, .y = a.y + b.y };
    }
    pub fn sub(a: Vec2, b: Vec2) Vec2 {
        return .{ .x = a.x - b.x, .y = a.y - b.y };
    }
    pub fn scale(a: Vec2, s: f64) Vec2 {
        return .{ .x = a.x * s, .y = a.y * s };
    }
    pub fn dot(a: Vec2, b: Vec2) f64 {
        return a.x * b.x + a.y * b.y;
    }
    pub fn len2(a: Vec2) f64 {
        return a.dot(a);
    }
    pub fn len(a: Vec2) f64 {
        return @sqrt(a.len2());
    }
    pub fn normalize(a: Vec2) Vec2 {
        const l = a.len();
        if (l < 1e-12) return .{ .x = 0.0, .y = 0.0 };
        return a.scale(1.0 / l);
    }
    pub fn dist(a: Vec2, b: Vec2) f64 {
        return a.sub(b).len();
    }
};

pub const Chain = struct {
    joints: []Vec2,
    lengths: []f64,

    pub fn init(joints: []Vec2, lengths: []f64) Chain {
        return .{ .joints = joints, .lengths = lengths };
    }
    pub fn totalLength(self: Chain) f64 {
        var s: f64 = 0.0;
        for (self.lengths) |l| s += l;
        return s;
    }
    pub fn endEffector(self: Chain) Vec2 {
        return self.joints[self.joints.len - 1];
    }
};

pub fn isReachable(chain: Chain, target: Vec2) bool {
    return Vec2.dist(chain.joints[0], target) <= chain.totalLength() + 1e-12;
}

pub fn straighten(chain: Chain, dir: Vec2) void {
    const d = dir.normalize();
    var acc: f64 = 0.0;
    for (chain.lengths, 0..) |l, i| {
        acc += l;
        chain.joints[i + 1] = chain.joints[0].add(d.scale(acc));
    }
}

/// FABRIK: Forward And Backward Reaching Inverse Kinematics.
pub fn fabrik(chain: Chain, target: Vec2, tol: f64, max_iter: usize) usize {
    const n = chain.joints.len;
    if (n < 2) return 0;
    const root = chain.joints[0];
    const total = chain.totalLength();
    const d = Vec2.dist(root, target);

    if (d > total) {
        const dir = target.sub(root).normalize();
        var acc: f64 = 0.0;
        for (chain.lengths, 0..) |l, i| {
            acc += l;
            chain.joints[i + 1] = root.add(dir.scale(acc));
        }
        return 1;
    }

    var iter: usize = 0;
    while (iter < max_iter) : (iter += 1) {
        chain.joints[n - 1] = target;
        var i: usize = n - 1;
        while (i > 0) : (i -= 1) {
            const dir = chain.joints[i - 1].sub(chain.joints[i]).normalize();
            chain.joints[i - 1] = chain.joints[i].add(dir.scale(chain.lengths[i - 1]));
        }
        chain.joints[0] = root;
        i = 0;
        while (i < n - 1) : (i += 1) {
            const dir = chain.joints[i + 1].sub(chain.joints[i]).normalize();
            chain.joints[i + 1] = chain.joints[i].add(dir.scale(chain.lengths[i]));
        }
        if (Vec2.dist(chain.joints[n - 1], target) < tol) return iter + 1;
    }
    return max_iter;
}

/// CCD: Cyclic Coordinate Descent.
pub fn ccd(chain: Chain, target: Vec2, tol: f64, max_iter: usize) usize {
    const n = chain.joints.len;
    if (n < 2) return 0;
    var iter: usize = 0;
    while (iter < max_iter) : (iter += 1) {
        var jj: usize = n - 1;
        while (jj > 0) {
            jj -= 1;
            const pivot = chain.joints[jj];
            const end = chain.joints[n - 1];
            const to_end = end.sub(pivot);
            const to_target = target.sub(pivot);
            const a = std.math.atan2(to_end.y, to_end.x);
            const b = std.math.atan2(to_target.y, to_target.x);
            const delta = b - a;
            const c = @cos(delta);
            const s = @sin(delta);
            var k: usize = jj + 1;
            while (k < n) : (k += 1) {
                const rel = chain.joints[k].sub(pivot);
                chain.joints[k] = pivot.add(.{
                    .x = rel.x * c - rel.y * s,
                    .y = rel.x * s + rel.y * c,
                });
            }
            if (Vec2.dist(chain.joints[n - 1], target) < tol) return iter + 1;
        }
    }
    return max_iter;
}

pub const Solver = enum { fabrik, ccd };

pub fn solve(chain: Chain, target: Vec2, solver: Solver, tol: f64, max_iter: usize) usize {
    return switch (solver) {
        .fabrik => fabrik(chain, target, tol, max_iter),
        .ccd => ccd(chain, target, tol, max_iter),
    };
}

test "Vec2 basic arithmetic" {
    const a = Vec2.init(3, 4);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), a.len(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 25.0), a.len2(), 1e-9);
    const b = Vec2.init(1, 2);
    const c = a.add(b);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), c.x, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), c.y, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 11.0), a.dot(b), 1e-9);
    const d = a.sub(b);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), d.x, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), d.y, 1e-9);
}

test "normalize edge cases" {
    const z = Vec2.init(0, 0).normalize();
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.x, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), z.y, 1e-9);
    const n = Vec2.init(3, 4).normalize();
    try std.testing.expectApproxEqAbs(@as(f64, 0.6), n.x, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), n.y, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), n.len(), 1e-9);
}

test "Chain total length and end effector" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), chain.totalLength(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), chain.endEffector().x, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), chain.endEffector().y, 1e-9);
}

test "FABRIK reaches reachable target" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    const iters = fabrik(chain, Vec2.init(1, 1), 1e-6, 100);
    try std.testing.expect(iters <= 100);
    try std.testing.expect(Vec2.dist(chain.endEffector(), Vec2.init(1, 1)) < 1e-4);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), chain.joints[0].x, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), chain.joints[0].y, 1e-9);
}

test "FABRIK stretches toward unreachable target" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    _ = fabrik(chain, Vec2.init(10, 0), 1e-6, 100);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), chain.endEffector().x, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), chain.endEffector().y, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), chain.joints[0].x, 1e-9);
}

test "FABRIK preserves segment lengths" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0), Vec2.init(3, 0) };
    var lengths = [_]f64{ 1.0, 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    _ = fabrik(chain, Vec2.init(1.5, 1.5), 1e-6, 200);
    const l0 = Vec2.dist(chain.joints[0], chain.joints[1]);
    const l1 = Vec2.dist(chain.joints[1], chain.joints[2]);
    const l2 = Vec2.dist(chain.joints[2], chain.joints[3]);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), l0, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), l1, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), l2, 1e-5);
    try std.testing.expect(Vec2.dist(chain.endEffector(), Vec2.init(1.5, 1.5)) < 1e-3);
}

test "CCD reaches reachable target" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    const iters = ccd(chain, Vec2.init(1, 1), 1e-6, 200);
    try std.testing.expect(iters <= 200);
    try std.testing.expect(Vec2.dist(chain.endEffector(), Vec2.init(1, 1)) < 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), chain.joints[0].x, 1e-9);
}

test "CCD preserves segment lengths" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    _ = ccd(chain, Vec2.init(0.5, 1.5), 1e-6, 200);
    const l0 = Vec2.dist(chain.joints[0], chain.joints[1]);
    const l1 = Vec2.dist(chain.joints[1], chain.joints[2]);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), l0, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), l1, 1e-5);
    try std.testing.expect(Vec2.dist(chain.endEffector(), Vec2.init(0.5, 1.5)) < 1e-2);
}

test "FABRIK and CCD agree on target" {
    var j1 = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var l1 = [_]f64{ 1.0, 1.0 };
    const c1 = Chain.init(&j1, &l1);
    _ = fabrik(c1, Vec2.init(1.2, 0.8), 1e-7, 200);

    var j2 = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var l2 = [_]f64{ 1.0, 1.0 };
    const c2 = Chain.init(&j2, &l2);
    _ = ccd(c2, Vec2.init(1.2, 0.8), 1e-7, 500);

    try std.testing.expect(Vec2.dist(c1.endEffector(), Vec2.init(1.2, 0.8)) < 1e-3);
    try std.testing.expect(Vec2.dist(c2.endEffector(), Vec2.init(1.2, 0.8)) < 1e-2);
    try std.testing.expect(Vec2.dist(c1.endEffector(), c2.endEffector()) < 1e-2);
}

test "zero-length segment handled" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(0, 0), Vec2.init(1, 0) };
    var lengths = [_]f64{ 0.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    _ = fabrik(chain, Vec2.init(0, 1), 1e-6, 100);
    try std.testing.expect(Vec2.dist(chain.joints[0], chain.joints[1]) < 1e-6);
    try std.testing.expect(Vec2.dist(chain.endEffector(), Vec2.init(0, 1)) < 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), chain.totalLength(), 1e-9);
}

test "reachability check" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    try std.testing.expect(isReachable(chain, Vec2.init(1, 1)));
    try std.testing.expect(isReachable(chain, Vec2.init(2, 0)));
    try std.testing.expect(!isReachable(chain, Vec2.init(3, 0)));
    try std.testing.expect(!isReachable(chain, Vec2.init(0, 5)));
}

test "straighten chain" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(0, 0), Vec2.init(0, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    straighten(chain, Vec2.init(1, 0));
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), chain.joints[1].x, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), chain.joints[2].x, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), chain.joints[2].y, 1e-9);
}

test "solver dispatcher" {
    var j1 = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var l1 = [_]f64{ 1.0, 1.0 };
    const c1 = Chain.init(&j1, &l1);
    _ = solve(c1, Vec2.init(1, 1), .fabrik, 1e-6, 100);
    try std.testing.expect(Vec2.dist(c1.endEffector(), Vec2.init(1, 1)) < 1e-3);

    var j2 = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var l2 = [_]f64{ 1.0, 1.0 };
    const c2 = Chain.init(&j2, &l2);
    _ = solve(c2, Vec2.init(1, 1), .ccd, 1e-6, 100);
    try std.testing.expect(Vec2.dist(c2.endEffector(), Vec2.init(1, 1)) < 1e-3);
    try std.testing.expect(Vec2.dist(c1.endEffector(), c2.endEffector()) < 1e-2);
}

test "scale and dot exact values" {
    const a = Vec2.init(2, 3);
    const s = a.scale(2.0);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), s.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), s.y, 1e-12);
    const t = a.scale(-1.0);
    try std.testing.expectApproxEqAbs(@as(f64, -2.0), t.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -3.0), t.y, 1e-12);
    // Orthogonal vectors -> dot exactly 0
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), Vec2.init(1, 0).dot(Vec2.init(0, 1)), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), Vec2.init(1, 0).dot(Vec2.init(1, 0)), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), Vec2.init(1, 0).dot(Vec2.init(-1, 0)), 1e-12);
}

test "dist symmetric and exact" {
    const a = Vec2.init(0, 0);
    const b = Vec2.init(3, 4);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), Vec2.dist(a, b), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), Vec2.dist(b, a), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), Vec2.dist(a, a), 1e-12);
}

test "normalize specific directions" {
    const up = Vec2.init(0, 5).normalize();
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), up.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), up.y, 1e-12);
    const left = Vec2.init(-3, 0).normalize();
    try std.testing.expectApproxEqAbs(@as(f64, -1.0), left.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), left.y, 1e-12);
    const diag = Vec2.init(1, 1).normalize();
    try std.testing.expectApproxEqAbs(@as(f64, 0.7071067811865476), diag.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.7071067811865476), diag.y, 1e-12);
}

test "totalLength sums all segments" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0), Vec2.init(3, 0) };
    var lengths = [_]f64{ 0.5, 1.5, 2.0 };
    const chain = Chain.init(&joints, &lengths);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), chain.totalLength(), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), chain.endEffector().x, 1e-12);
}

test "isReachable exact boundary" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    // Exactly at total length -> reachable (<=)
    try std.testing.expect(isReachable(chain, Vec2.init(2, 0)));
    try std.testing.expect(isReachable(chain, Vec2.init(0, 2)));
    // Just beyond -> not reachable
    try std.testing.expect(!isReachable(chain, Vec2.init(2.001, 0)));
    try std.testing.expect(!isReachable(chain, Vec2.init(0, 2.001)));
}

test "straighten normalizes direction" {
    var joints = [_]Vec2{ Vec2.init(1, 1), Vec2.init(0, 0), Vec2.init(0, 0) };
    var lengths = [_]f64{ 2.0, 3.0 };
    const chain = Chain.init(&joints, &lengths);
    straighten(chain, Vec2.init(0, 5));
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), chain.joints[1].x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), chain.joints[1].y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), chain.joints[2].x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), chain.joints[2].y, 1e-12);
}

test "fabrik exact iteration count" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    // Target already at end effector -> converges in exactly 1 iteration
    const iters = fabrik(chain, Vec2.init(2, 0), 1e-6, 100);
    try std.testing.expectEqual(@as(usize, 1), iters);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), chain.endEffector().x, 1e-9);
}

test "fabrik unreachable returns 1" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    const iters = fabrik(chain, Vec2.init(10, 0), 1e-6, 100);
    try std.testing.expectEqual(@as(usize, 1), iters);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), chain.endEffector().x, 1e-9);
}

test "ccd exact iteration count" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    // Target already at end effector -> converges in exactly 1 iteration
    const iters = ccd(chain, Vec2.init(2, 0), 1e-6, 100);
    try std.testing.expectEqual(@as(usize, 1), iters);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), chain.endEffector().x, 1e-9);
}

test "ccd unreachable returns max_iter" {
    var joints = [_]Vec2{ Vec2.init(0, 0), Vec2.init(1, 0), Vec2.init(2, 0) };
    var lengths = [_]f64{ 1.0, 1.0 };
    const chain = Chain.init(&joints, &lengths);
    const iters = ccd(chain, Vec2.init(10, 0), 1e-6, 50);
    try std.testing.expectEqual(@as(usize, 50), iters);
    // End effector stays at max reach along +x
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), chain.endEffector().x, 1e-6);
}
