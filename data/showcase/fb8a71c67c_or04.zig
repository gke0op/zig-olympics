//! TOPIC: [tensors and linear algebra] Red-Black Gauss-Seidel, Symmetric SOR, and Chebyshev semi-iterative polynomial PDE smoothers

const std = @import("std");

/// 2D Structured Grid representation for Elliptic PDEs (e.g. -Δu = f).
pub const Grid2D = struct {
    nx: usize,
    ny: usize,
    hx: f64,
    hy: f64,
    data: []f64,

    pub fn init(gpa: std.mem.Allocator, nx: usize, ny: usize, hx: f64, hy: f64) !Grid2D {
        const data = try gpa.alloc(f64, nx * ny);
        @memset(data, 0.0);
        return Grid2D{
            .nx = nx,
            .ny = ny,
            .hx = hx,
            .hy = hy,
            .data = data,
        };
    }

    pub fn deinit(self: *Grid2D, gpa: std.mem.Allocator) void {
        gpa.free(self.data);
    }

    pub inline fn get(self: Grid2D, i: usize, j: usize) f64 {
        return self.data[j * self.nx + i];
    }

    pub inline fn set(self: *Grid2D, i: usize, j: usize, val: f64) void {
        self.data[j * self.nx + i] = val;
    }

    /// Compute L2 norm of the grid vector.
    pub fn l2Norm(self: Grid2D) f64 {
        var sum: f64 = 0.0;
        for (self.data) |v| {
            sum += v * v;
        }
        return @sqrt(sum);
    }

    /// Fill grid with constant value
    pub fn fill(self: *Grid2D, val: f64) void {
        @memset(self.data, val);
    }
};

/// Computes the PDE residual r = f - A*u for 5-point Laplacian operator -Δu = f.
pub fn computeResidual(u: Grid2D, f: Grid2D, res: *Grid2D) void {
    const nx = u.nx;
    const ny = u.ny;
    const hx2 = u.hx * u.hx;
    const hy2 = u.hy * u.hy;
    const inv_hx2 = 1.0 / hx2;
    const inv_hy2 = 1.0 / hy2;
    const center_coef = 2.0 * (inv_hx2 + inv_hy2);

    res.fill(0.0);

    var j: usize = 1;
    while (j < ny - 1) : (j += 1) {
        var i: usize = 1;
        while (i < nx - 1) : (i += 1) {
            const u_c = u.get(i, j);
            const u_w = u.get(i - 1, j);
            const u_e = u.get(i + 1, j);
            const u_s = u.get(i, j - 1);
            const u_n = u.get(i, j + 1);

            const au = center_coef * u_c - (u_w + u_e) * inv_hx2 - (u_s + u_n) * inv_hy2;
            res.set(i, j, f.get(i, j) - au);
        }
    }
}

/// Red-Black Gauss-Seidel PDE Smoother.
/// Color 0 = Red (i + j is even), Color 1 = Black (i + j is odd).
pub fn redBlackGaussSeidelStep(u: *Grid2D, f: Grid2D) void {
    const nx = u.nx;
    const ny = u.ny;
    const hx2 = u.hx * u.hx;
    const hy2 = u.hy * u.hy;
    const inv_hx2 = 1.0 / hx2;
    const inv_hy2 = 1.0 / hy2;
    const inv_diag = 1.0 / (2.0 * (inv_hx2 + inv_hy2));

    // Pass 0: Red points (i + j) % 2 == 0
    // Pass 1: Black points (i + j) % 2 == 1
    var color: usize = 0;
    while (color < 2) : (color += 1) {
        var j: usize = 1;
        while (j < ny - 1) : (j += 1) {
            var i: usize = 1;
            while (i < nx - 1) : (i += 1) {
                if ((i + j) % 2 == color) {
                    const rhs = f.get(i, j);
                    const u_w = u.get(i - 1, j);
                    const u_e = u.get(i + 1, j);
                    const u_s = u.get(i, j - 1);
                    const u_n = u.get(i, j + 1);

                    const val = inv_diag * (rhs + (u_w + u_e) * inv_hx2 + (u_s + u_n) * inv_hy2);
                    u.set(i, j, val);
                }
            }
        }
    }
}

/// Symmetric Successive Over-Relaxation (SSOR) PDE Smoother with parameter omega.
pub fn symmetricSorStep(u: *Grid2D, f: Grid2D, omega: f64) void {
    const nx = u.nx;
    const ny = u.ny;
    const hx2 = u.hx * u.hx;
    const hy2 = u.hy * u.hy;
    const inv_hx2 = 1.0 / hx2;
    const inv_hy2 = 1.0 / hy2;
    const inv_diag = 1.0 / (2.0 * (inv_hx2 + inv_hy2));

    // Forward sweep
    var j: usize = 1;
    while (j < ny - 1) : (j += 1) {
        var i: usize = 1;
        while (i < nx - 1) : (i += 1) {
            const rhs = f.get(i, j);
            const u_w = u.get(i - 1, j);
            const u_e = u.get(i + 1, j);
            const u_s = u.get(i, j - 1);
            const u_n = u.get(i, j + 1);

            const gs_val = inv_diag * (rhs + (u_w + u_e) * inv_hx2 + (u_s + u_n) * inv_hy2);
            const old_val = u.get(i, j);
            u.set(i, j, (1.0 - omega) * old_val + omega * gs_val);
        }
    }

    // Backward sweep
    j = ny - 2;
    while (j >= 1) : (j -= 1) {
        var i: usize = nx - 2;
        while (i >= 1) : (i -= 1) {
            const rhs = f.get(i, j);
            const u_w = u.get(i - 1, j);
            const u_e = u.get(i + 1, j);
            const u_s = u.get(i, j - 1);
            const u_n = u.get(i, j + 1);

            const gs_val = inv_diag * (rhs + (u_w + u_e) * inv_hx2 + (u_s + u_n) * inv_hy2);
            const old_val = u.get(i, j);
            u.set(i, j, (1.0 - omega) * old_val + omega * gs_val);
        }
    }
}

/// Chebyshev Semi-Iterative Polynomial PDE Smoother.
/// Estimates extreme eigenvalues bounds [lambda_min, lambda_max] for 5-pt stencil on 2D grid.
pub fn chebyshevStep(u: *Grid2D, f: Grid2D, gpa: std.mem.Allocator, num_steps: usize, lambda_min: f64, lambda_max: f64) !void {
    var res = try Grid2D.init(gpa, u.nx, u.ny, u.hx, u.hy);
    defer res.deinit(gpa);

    var d = try Grid2D.init(gpa, u.nx, u.ny, u.hx, u.hy);
    defer d.deinit(gpa);

    const d0 = 2.0 / (lambda_max + lambda_min);
    const c0 = (lambda_max - lambda_min) / (lambda_max + lambda_min);

    var omega: f64 = 1.0;

    var step: usize = 0;
    while (step < num_steps) : (step += 1) {
        computeResidual(u.*, f, &res);

        if (step == 0) {
            omega = 1.0;
            var j: usize = 1;
            while (j < u.ny - 1) : (j += 1) {
                var i: usize = 1;
                while (i < u.nx - 1) : (i += 1) {
                    const val = d0 * res.get(i, j);
                    d.set(i, j, val);
                    u.set(i, j, u.get(i, j) + val);
                }
            }
        } else {
            const omega_prev = omega;
            omega = 1.0 / (1.0 - 0.25 * c0 * c0 * omega_prev);
            var j: usize = 1;
            while (j < u.ny - 1) : (j += 1) {
                var i: usize = 1;
                while (i < u.nx - 1) : (i += 1) {
                    const new_d = omega * d0 * res.get(i, j) + (omega - 1.0) * d.get(i, j);
                    d.set(i, j, new_d);
                    u.set(i, j, u.get(i, j) + new_d);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// TESTS
// ---------------------------------------------------------------------------

test "Grid2D allocation and indexing" {
    const gpa = std.testing.allocator;
    var grid = try Grid2D.init(gpa, 5, 5, 0.25, 0.25);
    defer grid.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 5), grid.nx);
    try std.testing.expectEqual(@as(usize, 5), grid.ny);

    grid.set(2, 3, 42.5);
    try std.testing.expectApproxEqAbs(42.5, grid.get(2, 3), 1e-12);

    grid.fill(1.0);
    try std.testing.expectApproxEqAbs(5.0, grid.l2Norm(), 1e-12);
}

test "Residual computation for zero exact solution" {
    const gpa = std.testing.allocator;
    const n = 8;
    const h = 1.0 / @as(f64, @floatFromInt(n - 1));

    var u = try Grid2D.init(gpa, n, n, h, h);
    defer u.deinit(gpa);
    var f = try Grid2D.init(gpa, n, n, h, h);
    defer f.deinit(gpa);
    var res = try Grid2D.init(gpa, n, n, h, h);
    defer res.deinit(gpa);

    computeResidual(u, f, &res);
    try std.testing.expectApproxEqAbs(0.0, res.l2Norm(), 1e-12);
    try std.testing.expectEqual(@as(usize, 8), res.nx);
}

test "Red-Black Gauss-Seidel convergence on 2D Poisson" {
    const gpa = std.testing.allocator;
    const n = 9;
    const h = 1.0 / @as(f64, @floatFromInt(n - 1));

    var u = try Grid2D.init(gpa, n, n, h, h);
    defer u.deinit(gpa);
    var f = try Grid2D.init(gpa, n, n, h, h);
    defer f.deinit(gpa);
    var res = try Grid2D.init(gpa, n, n, h, h);
    defer res.deinit(gpa);

    // Right-hand side f = 1
    f.fill(1.0);

    computeResidual(u, f, &res);
    const initial_res = res.l2Norm();

    var iter: usize = 0;
    while (iter < 50) : (iter += 1) {
        redBlackGaussSeidelStep(&u, f);
    }

    computeResidual(u, f, &res);
    const final_res = res.l2Norm();

    try std.testing.expect(final_res < initial_res);
    try std.testing.expect(final_res < 0.1 * initial_res);
    try std.testing.expect(u.get(4, 4) > 0.0);
}

test "Symmetric SOR smoother convergence with optimal omega" {
    const gpa = std.testing.allocator;
    const n = 9;
    const h = 1.0 / @as(f64, @floatFromInt(n - 1));

    var u = try Grid2D.init(gpa, n, n, h, h);
    defer u.deinit(gpa);
    var f = try Grid2D.init(gpa, n, n, h, h);
    defer f.deinit(gpa);
    var res = try Grid2D.init(gpa, n, n, h, h);
    defer res.deinit(gpa);

    f.fill(2.0);

    const omega = 1.4; // Typical over-relaxation value
    var iter: usize = 0;
    while (iter < 30) : (iter += 1) {
        symmetricSorStep(&u, f, omega);
    }

    computeResidual(u, f, &res);
    const final_res = res.l2Norm();

    try std.testing.expect(final_res < 0.5);
    try std.testing.expect(u.get(4, 4) > 0.0);
    try std.testing.expectEqual(n, u.nx);
}

test "Chebyshev semi-iterative smoother residual reduction" {
    const gpa = std.testing.allocator;
    const n = 9;
    const h = 1.0 / @as(f64, @floatFromInt(n - 1));

    var u = try Grid2D.init(gpa, n, n, h, h);
    defer u.deinit(gpa);
    var f = try Grid2D.init(gpa, n, n, h, h);
    defer f.deinit(gpa);
    var res = try Grid2D.init(gpa, n, n, h, h);
    defer res.deinit(gpa);

    // Model problem: -Δu = 1.0
    f.fill(1.0);

    computeResidual(u, f, &res);
    const initial_res = res.l2Norm();

    // Bounds for 2D Laplacian operator eigenvalues on this grid:
    // λ_min ≈ 2 * (1 - cos(π*h)) / h^2, λ_max ≈ 2 * (1 + cos(π*h)) / h^2
    const pi = std.math.pi;
    const lambda_min = 2.0 * (1.0 - @cos(pi * h)) / (h * h);
    const lambda_max = 8.0 / (h * h);

    try chebyshevStep(&u, f, gpa, 15, lambda_min, lambda_max);

    computeResidual(u, f, &res);
    const final_res = res.l2Norm();

    try std.testing.expect(final_res < initial_res);
    try std.testing.expect(final_res < 0.2 * initial_res);
    try std.testing.expect(u.get(4, 4) > 0.0);
}

test "Boundary conditions invariance across smoothers" {
    const gpa = std.testing.allocator;
    const n = 7;
    const h = 1.0 / @as(f64, @floatFromInt(n - 1));

    var u = try Grid2D.init(gpa, n, n, h, h);
    defer u.deinit(gpa);
    var f = try Grid2D.init(gpa, n, n, h, h);
    defer f.deinit(gpa);

    f.fill(5.0);

    // Grid initialized to 0; Dirichlet boundary nodes (edges) should remain 0
    redBlackGaussSeidelStep(&u, f);
    symmetricSorStep(&u, f, 1.2);

    // Check corner and edge points
    try std.testing.expectApproxEqAbs(0.0, u.get(0, 0), 1e-12);
    try std.testing.expectApproxEqAbs(0.0, u.get(0, 3), 1e-12);
    try std.testing.expectApproxEqAbs(0.0, u.get(6, 6), 1e-12);
}

test "Chebyshev multi-step polynomial stability" {
    const gpa = std.testing.allocator;
    const n = 7;
    const h = 0.2;

    var u = try Grid2D.init(gpa, n, n, h, h);
    defer u.deinit(gpa);
    var f = try Grid2D.init(gpa, n, n, h, h);
    defer f.deinit(gpa);

    f.fill(1.0);

    // Execute multiple iterations of Chebyshev acceleration
    try chebyshevStep(&u, f, gpa, 5, 2.0, 50.0);
    const norm1 = u.l2Norm();

    try chebyshevStep(&u, f, gpa, 5, 2.0, 50.0);
    const norm2 = u.l2Norm();

    try std.testing.expect(norm2 >= norm1);
    try std.testing.expect(!std.math.isNan(norm2));
    try std.testing.expect(!std.math.isInf(norm2));
}
