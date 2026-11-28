//! TOPIC: [physics] 2D Verlet cloth and soft-body solver with distance and pin constraints

const std = @import("std");

pub const Vec2 = struct {
    x: f64,
    y: f64,

    pub const zero: Vec2 = .{ .x = 0.0, .y = 0.0 };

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
    pub fn lenSq(a: Vec2) f64 {
        return a.dot(a);
    }
    pub fn len(a: Vec2) f64 {
        return @sqrt(a.lenSq());
    }
    pub fn dist(a: Vec2, b: Vec2) f64 {
        return a.sub(b).len();
    }
};

pub const Particle = struct {
    pos: Vec2,
    prev: Vec2,
    inv_mass: f64,
    pinned: bool,
};

pub const Constraint = struct {
    a: usize,
    b: usize,
    rest: f64,
    stiffness: f64,
};

pub const Cloth = struct {
    particles: std.ArrayListUnmanaged(Particle) = .empty,
    constraints: std.ArrayListUnmanaged(Constraint) = .empty,
    gravity: Vec2 = .{ .x = 0.0, .y = -9.81 },
    damping: f64 = 0.99,
    dt: f64 = 1.0 / 60.0,

    pub fn deinit(self: *Cloth, gpa: std.mem.Allocator) void {
        self.particles.deinit(gpa);
        self.constraints.deinit(gpa);
    }

    pub fn addParticle(self: *Cloth, gpa: std.mem.Allocator, pos: Vec2, pinned: bool) !usize {
        const idx = self.particles.items.len;
        try self.particles.append(gpa, .{
            .pos = pos,
            .prev = pos,
            .inv_mass = if (pinned) 0.0 else 1.0,
            .pinned = pinned,
        });
        return idx;
    }

    pub fn addConstraint(self: *Cloth, gpa: std.mem.Allocator, a: usize, b: usize, stiffness: f64) !void {
        const rest = self.particles.items[a].pos.dist(self.particles.items[b].pos);
        try self.constraints.append(gpa, .{ .a = a, .b = b, .rest = rest, .stiffness = stiffness });
    }

    pub fn integrate(self: *Cloth) void {
        const dt2 = self.dt * self.dt;
        for (self.particles.items) |*p| {
            if (p.pinned) continue;
            const vel = p.pos.sub(p.prev).scale(self.damping);
            const acc = self.gravity.scale(dt2);
            p.prev = p.pos;
            p.pos = p.pos.add(vel).add(acc);
        }
    }

    pub fn solveConstraints(self: *Cloth, iterations: usize) void {
        var it: usize = 0;
        while (it < iterations) : (it += 1) {
            for (self.constraints.items) |c| {
                const pa = &self.particles.items[c.a];
                const pb = &self.particles.items[c.b];
                const delta = pb.pos.sub(pa.pos);
                const d = delta.len();
                if (d < 1e-12) continue;
                const diff = (d - c.rest) / d;
                const wsum = pa.inv_mass + pb.inv_mass;
                if (wsum < 1e-12) continue;
                const corr = delta.scale(c.stiffness * diff / wsum);
                if (!pa.pinned) pa.pos = pa.pos.add(corr.scale(pa.inv_mass));
                if (!pb.pinned) pb.pos = pb.pos.sub(corr.scale(pb.inv_mass));
            }
        }
    }

    pub fn step(self: *Cloth, iterations: usize) void {
        self.integrate();
        self.solveConstraints(iterations);
    }

    pub fn totalEnergy(self: *Cloth) f64 {
        var e: f64 = 0.0;
        for (self.particles.items) |p| {
            if (p.pinned) continue;
            const v = p.pos.sub(p.prev).scale(1.0 / self.dt);
            e += 0.5 * v.lenSq();
            e += -self.gravity.y * p.pos.y;
        }
        return e;
    }

    pub fn maxStretch(self: *Cloth) f64 {
        var m: f64 = 0.0;
        for (self.constraints.items) |c| {
            const d = self.particles.items[c.a].pos.dist(self.particles.items[c.b].pos);
            const err = @abs(d - c.rest);
            if (err > m) m = err;
        }
        return m;
    }
};

pub fn buildGrid(gpa: std.mem.Allocator, cols: usize, rows: usize, spacing: f64, stiffness: f64) !Cloth {
    var c: Cloth = .{};
    var y: usize = 0;
    while (y < rows) : (y += 1) {
        var x: usize = 0;
        while (x < cols) : (x += 1) {
            const fx: f64 = @floatFromInt(x);
            const fy: f64 = @floatFromInt(y);
            _ = try c.addParticle(gpa, Vec2.init(fx * spacing, fy * spacing), y == rows - 1);
        }
    }
    y = 0;
    while (y < rows) : (y += 1) {
        var x: usize = 0;
        while (x < cols) : (x += 1) {
            const i = y * cols + x;
            if (x + 1 < cols) try c.addConstraint(gpa, i, i + 1, stiffness);
            if (y + 1 < rows) try c.addConstraint(gpa, i, i + cols, stiffness);
            if (x + 1 < cols and y + 1 < rows) try c.addConstraint(gpa, i, i + cols + 1, stiffness);
        }
    }
    return c;
}

test "Vec2 arithmetic" {
    const a = Vec2.init(3.0, 4.0);
    const b = Vec2.init(1.0, 2.0);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), a.len(), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 25.0), a.lenSq(), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 11.0), a.dot(b), 1e-12);
    const c = a.add(b);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), c.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), c.y, 1e-12);
    const d = a.sub(b);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), d.x, 1e-12);
    const e = a.scale(2.0);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), e.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), e.y, 1e-12);
}

test "free fall integration" {
    const gpa = std.testing.allocator;
    var c: Cloth = .{};
    defer c.deinit(gpa);
    _ = try c.addParticle(gpa, Vec2.init(0.0, 0.0), false);
    c.gravity = .{ .x = 0.0, .y = -10.0 };
    c.damping = 1.0;
    c.dt = 0.1;
    c.integrate();
    try std.testing.expectApproxEqAbs(@as(f64, -0.1), c.particles.items[0].pos.y, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), c.particles.items[0].pos.x, 1e-12);
    c.integrate();
    try std.testing.expectApproxEqAbs(@as(f64, -0.3), c.particles.items[0].pos.y, 1e-12);
}

test "pinned particle stationary" {
    const gpa = std.testing.allocator;
    var c: Cloth = .{};
    defer c.deinit(gpa);
    _ = try c.addParticle(gpa, Vec2.init(5.0, 5.0), true);
    c.step(5);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), c.particles.items[0].pos.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), c.particles.items[0].pos.y, 1e-12);
    try std.testing.expect(c.particles.items[0].pinned);
}

test "distance constraint preserves rest length" {
    const gpa = std.testing.allocator;
    var c: Cloth = .{};
    defer c.deinit(gpa);
    _ = try c.addParticle(gpa, Vec2.init(0.0, 0.0), true);
    _ = try c.addParticle(gpa, Vec2.init(1.0, 0.0), false);
    try c.addConstraint(gpa, 0, 1, 1.0);
    c.particles.items[1].pos = Vec2.init(2.0, 0.0);
    c.solveConstraints(10);
    const d = c.particles.items[0].pos.dist(c.particles.items[1].pos);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), d, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), c.particles.items[0].pos.x, 1e-12);
}

test "grid construction" {
    const gpa = std.testing.allocator;
    var c = try buildGrid(gpa, 3, 3, 1.0, 1.0);
    defer c.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 9), c.particles.items.len);
    try std.testing.expect(c.particles.items[6].pinned);
    try std.testing.expect(c.particles.items[8].pinned);
    try std.testing.expect(!c.particles.items[0].pinned);
    try std.testing.expectEqual(@as(usize, 16), c.constraints.items.len);
}

test "cloth simulation stays bounded" {
    const gpa = std.testing.allocator;
    var c = try buildGrid(gpa, 4, 4, 1.0, 1.0);
    defer c.deinit(gpa);
    var i: usize = 0;
    while (i < 50) : (i += 1) c.step(10);
    const ms = c.maxStretch();
    try std.testing.expect(ms < 0.5);
    for (c.particles.items) |p| {
        try std.testing.expect(std.math.isFinite(p.pos.x));
        try std.testing.expect(std.math.isFinite(p.pos.y));
    }
}

test "damping reduces velocity" {
    const gpa = std.testing.allocator;
    var c: Cloth = .{};
    defer c.deinit(gpa);
    _ = try c.addParticle(gpa, Vec2.init(0.0, 0.0), false);
    c.gravity = Vec2.zero;
    c.damping = 0.5;
    c.dt = 1.0;
    c.particles.items[0].prev = Vec2.init(-1.0, 0.0);
    c.integrate();
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), c.particles.items[0].pos.x, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), c.particles.items[0].pos.y, 1e-12);
}

test "lower stiffness leaves more stretch" {
    const gpa = std.testing.allocator;
    var c1: Cloth = .{};
    defer c1.deinit(gpa);
    _ = try c1.addParticle(gpa, Vec2.init(0.0, 0.0), true);
    _ = try c1.addParticle(gpa, Vec2.init(1.0, 0.0), false);
    try c1.addConstraint(gpa, 0, 1, 1.0);
    c1.particles.items[1].pos = Vec2.init(2.0, 0.0);
    c1.solveConstraints(1);
    const d1 = c1.particles.items[0].pos.dist(c1.particles.items[1].pos);

    var c2: Cloth = .{};
    defer c2.deinit(gpa);
    _ = try c2.addParticle(gpa, Vec2.init(0.0, 0.0), true);
    _ = try c2.addParticle(gpa, Vec2.init(1.0, 0.0), false);
    try c2.addConstraint(gpa, 0, 1, 0.5);
    c2.particles.items[1].pos = Vec2.init(2.0, 0.0);
    c2.solveConstraints(1);
    const d2 = c2.particles.items[0].pos.dist(c2.particles.items[1].pos);

    try std.testing.expect(d2 > d1);
    try std.testing.expect(d1 < 2.0);
    try std.testing.expect(d2 < 2.0);
}

test "kinetic energy computed" {
    const gpa = std.testing.allocator;
    var c: Cloth = .{};
    defer c.deinit(gpa);
    _ = try c.addParticle(gpa, Vec2.init(0.0, 0.0), false);
    c.gravity = Vec2.zero;
    c.dt = 1.0;
    c.particles.items[0].prev = Vec2.init(-1.0, 0.0);
    const e = c.totalEnergy();
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), e, 1e-12);
}
