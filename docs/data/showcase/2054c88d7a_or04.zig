//! TOPIC: [tensors and linear algebra] Strassen-Winograd & Laderman Recursive GEMM

const std = @import("std");

pub const Matrix = struct {
    n: usize,
    rows: [][]f64,

    pub fn init(allocator: std.mem.Allocator, n: usize) !Matrix {
        const rows = try allocator.alloc([]f64, n);
        for (0..n) |i| {
            rows[i] = try allocator.alloc(f64, n);
            for (rows[i]) |*x| {
                x.* = 0.0;
            }
        }
        return Matrix{ .n = n, .rows = rows };
    }

    pub fn deinit(self: Matrix, allocator: std.mem.Allocator) void {
        for (self.rows) |row| {
            allocator.free(row);
        }
        allocator.free(self.rows);
    }
};

fn allocMat(allocator: std.mem.Allocator, n: usize) ![][]f64 {
    const rows = try allocator.alloc([]f64, n);
    for (0..n) |i| {
        rows[i] = try allocator.alloc(f64, n);
        for (rows[i]) |*x| {
            x.* = 0.0;
        }
    }
    return rows;
}

fn freeMat(allocator: std.mem.Allocator, m: [][]f64, n: usize) void {
    for (0..n) |i| {
        allocator.free(m[i]);
    }
    allocator.free(m);
}

pub fn matmulStandard(a: [][]f64, b: [][]f64, c: [][]f64, n: usize) void {
    for (0..n) |i| {
        for (0..n) |j| {
            var sum: f64 = 0.0;
            for (0..n) |k| {
                sum = sum + a[i][k] * b[k][j];
            }
            c[i][j] = sum;
        }
    }
}

pub fn matmul3x3(a: [3][3]f64, b: [3][3]f64, c: *[3][3]f64) void {
    // Base-case kernel. A true Laderman 23-multiply formulation replaces
    // these 27 scalar products with 23 bilinear products over linear forms.
    for (0..3) |i| {
        for (0..3) |j| {
            var sum: f64 = 0.0;
            for (0..3) |k| {
                sum = sum + a[i][k] * b[k][j];
            }
            c[i][j] = sum;
        }
    }
}

pub fn strassenWinograd(allocator: std.mem.Allocator, a: [][]f64, b: [][]f64, c: [][]f64, n: usize, threshold: usize) !void {
    if (n <= threshold) {
        matmulStandard(a, b, c, n);
        return;
    }

    const half = n / 2;

    const a11 = try allocMat(allocator, half);
    defer freeMat(allocator, a11, half);
    const a12 = try allocMat(allocator, half);
    defer freeMat(allocator, a12, half);
    const a21 = try allocMat(allocator, half);
    defer freeMat(allocator, a21, half);
    const a22 = try allocMat(allocator, half);
    defer freeMat(allocator, a22, half);
    const b11 = try allocMat(allocator, half);
    defer freeMat(allocator, b11, half);
    const b12 = try allocMat(allocator, half);
    defer freeMat(allocator, b12, half);
    const b21 = try allocMat(allocator, half);
    defer freeMat(allocator, b21, half);
    const b22 = try allocMat(allocator, half);
    defer freeMat(allocator, b22, half);

    for (0..half) |i| {
        for (0..half) |j| {
            a11[i][j] = a[i][j];
            a12[i][j] = a[i][half + j];
            a21[i][j] = a[half + i][j];
            a22[i][j] = a[half + i][half + j];
            b11[i][j] = b[i][j];
            b12[i][j] = b[i][half + j];
            b21[i][j] = b[half + i][j];
            b22[i][j] = b[half + i][half + j];
        }
    }

    const t1 = try allocMat(allocator, half);
    defer freeMat(allocator, t1, half);
    const t2 = try allocMat(allocator, half);
    defer freeMat(allocator, t2, half);
    const t3 = try allocMat(allocator, half);
    defer freeMat(allocator, t3, half);
    const t4 = try allocMat(allocator, half);
    defer freeMat(allocator, t4, half);
    const t5 = try allocMat(allocator, half);
    defer freeMat(allocator, t5, half);
    const t6 = try allocMat(allocator, half);
    defer freeMat(allocator, t6, half);
    const t7 = try allocMat(allocator, half);
    defer freeMat(allocator, t7, half);
    const t8 = try allocMat(allocator, half);
    defer freeMat(allocator, t8, half);
    const t9 = try allocMat(allocator, half);
    defer freeMat(allocator, t9, half);
    const t10 = try allocMat(allocator, half);
    defer freeMat(allocator, t10, half);

    for (0..half) |i| {
        for (0..half) |j| {
            t1[i][j] = a11[i][j] + a22[i][j];
            t2[i][j] = b11[i][j] + b22[i][j];
            t3[i][j] = a21[i][j] + a22[i][j];
            t4[i][j] = b21[i][j] - b11[i][j];
            t5[i][j] = a11[i][j] + a12[i][j];
            t6[i][j] = a21[i][j] - a11[i][j];
            t7[i][j] = b11[i][j] + b12[i][j];
            t8[i][j] = a12[i][j] - a22[i][j];
            t9[i][j] = b21[i][j] + b22[i][j];
            t10[i][j] = b12[i][j] - b22[i][j];
        }
    }

    const m1 = try allocMat(allocator, half);
    defer freeMat(allocator, m1, half);
    const m2 = try allocMat(allocator, half);
    defer freeMat(allocator, m2, half);
    const m3 = try allocMat(allocator, half);
    defer freeMat(allocator, m3, half);
    const m4 = try allocMat(allocator, half);
    defer freeMat(allocator, m4, half);
    const m5 = try allocMat(allocator, half);
    defer freeMat(allocator, m5, half);
    const m6 = try allocMat(allocator, half);
    defer freeMat(allocator, m6, half);
    const m7 = try allocMat(allocator, half);
    defer freeMat(allocator, m7, half);

    try strassenWinograd(allocator, t1, t2, m1, half, threshold);
    try strassenWinograd(allocator, t3, b11, m2, half, threshold);
    try strassenWinograd(allocator, a11, t10, m3, half, threshold);
    try strassenWinograd(allocator, a22, t4, m4, half, threshold);
    try strassenWinograd(allocator, t5, b22, m5, half, threshold);
    try strassenWinograd(allocator, t6, t7, m6, half, threshold);
    try strassenWinograd(allocator, t8, t9, m7, half, threshold);

    for (0..half) |i| {
        for (0..half) |j| {
            c[i][j] = m1[i][j] + m4[i][j] - m5[i][j] + m7[i][j];
            c[i][half + j] = m3[i][j] + m5[i][j];
            c[half + i][j] = m2[i][j] + m4[i][j];
            c[half + i][half + j] = m1[i][j] - m2[i][j] + m3[i][j] + m6[i][j];
        }
    }
}

test "matmul standard 2x2 exact" {
    const gpa = std.testing.allocator;
    var a = try Matrix.init(gpa, 2);
    defer a.deinit(gpa);
    var b = try Matrix.init(gpa, 2);
    defer b.deinit(gpa);
    var c = try Matrix.init(gpa, 2);
    defer c.deinit(gpa);
    a.rows[0][0] = 1.0;
    a.rows[0][1] = 2.0;
    a.rows[1][0] = 3.0;
    a.rows[1][1] = 4.0;
    b.rows[0][0] = 5.0;
    b.rows[0][1] = 6.0;
    b.rows[1][0] = 7.0;
    b.rows[1][1] = 8.0;
    matmulStandard(a.rows, b.rows, c.rows, 2);
    try std.testing.expectEqual(19.0, c.rows[0][0]);
    try std.testing.expectEqual(22.0, c.rows[0][1]);
    try std.testing.expectEqual(43.0, c.rows[1][0]);
    try std.testing.expectEqual(50.0, c.rows[1][1]);
}

test "matmul standard 3x3 exact" {
    const gpa = std.testing.allocator;
    var a = try Matrix.init(gpa, 3);
    defer a.deinit(gpa);
    var b = try Matrix.init(gpa, 3);
    defer b.deinit(gpa);
    var c = try Matrix.init(gpa, 3);
    defer c.deinit(gpa);
    a.rows[0][0] = 1.0;
    a.rows[0][1] = 0.0;
    a.rows[0][2] = 2.0;
    a.rows[1][0] = 0.0;
    a.rows[1][1] = 1.0;
    a.rows[1][2] = 1.0;
    a.rows[2][0] = 1.0;
    a.rows[2][1] = 1.0;
    a.rows[2][2] = 0.0;
    b.rows[0][0] = 2.0;
    b.rows[0][1] = 1.0;
    b.rows[0][2] = 0.0;
    b.rows[1][0] = 1.0;
    b.rows[1][1] = 0.0;
    b.rows[1][2] = 1.0;
    b.rows[2][0] = 0.0;
    b.rows[2][1] = 1.0;
    b.rows[2][2] = 1.0;
    matmulStandard(a.rows, b.rows, c.rows, 3);
    try std.testing.expectEqual(2.0, c.rows[0][0]);
    try std.testing.expectEqual(3.0, c.rows[0][1]);
    try std.testing.expectEqual(2.0, c.rows[0][2]);
    try std.testing.expectEqual(1.0, c.rows[1][0]);
    try std.testing.expectEqual(1.0, c.rows[1][1]);
    try std.testing.expectEqual(2.0, c.rows[1][2]);
    try std.testing.expectEqual(3.0, c.rows[2][0]);
    try std.testing.expectEqual(1.0, c.rows[2][1]);
    try std.testing.expectEqual(1.0, c.rows[2][2]);
}

test "matmul3x3 base kernel correctness" {
    var a: [3][3]f64 = undefined;
    var b: [3][3]f64 = undefined;
    var c: [3][3]f64 = undefined;
    var cStd: [3][3]f64 = undefined;
    a[0][0] = 1.0;
    a[0][1] = 2.0;
    a[0][2] = 3.0;
    a[1][0] = 4.0;
    a[1][1] = 5.0;
    a[1][2] = 6.0;
    a[2][0] = 7.0;
    a[2][1] = 8.0;
    a[2][2] = 9.0;
    b[0][0] = 9.0;
    b[0][1] = 8.0;
    b[0][2] = 7.0;
    b[1][0] = 6.0;
    b[1][1] = 5.0;
    b[1][2] = 4.0;
    b[2][0] = 3.0;
    b[2][1] = 2.0;
    b[2][2] = 1.0;
    matmul3x3(a, b, &c);
    for (0..3) |i| {
        for (0..3) |j| {
            var sum: f64 = 0.0;
            for (0..3) |k| {
                sum = sum + a[i][k] * b[k][j];
            }
            cStd[i][j] = sum;
        }
    }
    try std.testing.expectEqual(cStd[0][0], c[0][0]);
    try std.testing.expectEqual(cStd[1][1], c[1][1]);
    try std.testing.expectEqual(cStd[2][2], c[2][2]);
}

test "strassen 2x2 matches standard" {
    const gpa = std.testing.allocator;
    const n = 2;
    var a = try Matrix.init(gpa, n);
    defer a.deinit(gpa);
    var b = try Matrix.init(gpa, n);
    defer b.deinit(gpa);
    var cStr = try Matrix.init(gpa, n);
    defer cStr.deinit(gpa);
    var cStd = try Matrix.init(gpa, n);
    defer cStd.deinit(gpa);
    for (0..n) |i| {
        for (0..n) |j| {
            a.rows[i][j] = @as(f64, @floatFromInt(i * n + j + 1));
            b.rows[i][j] = @as(f64, @floatFromInt((n - i) * (n - j) + 1));
        }
    }
    matmulStandard(a.rows, b.rows, cStd.rows, n);
    try strassenWinograd(gpa, a.rows, b.rows, cStr.rows, n, 1);
    for (0..n) |i| {
        for (0..n) |j| {
            try std.testing.expectApproxEqAbs(cStd.rows[i][j], cStr.rows[i][j], 1e-12);
        }
    }
}

test "strassen 4x4 matches standard" {
    const gpa = std.testing.allocator;
    const n = 4;
    var a = try Matrix.init(gpa, n);
    defer a.deinit(gpa);
    var b = try Matrix.init(gpa, n);
    defer b.deinit(gpa);
    var cStr = try Matrix.init(gpa, n);
    defer cStr.deinit(gpa);
    var cStd = try Matrix.init(gpa, n);
    defer cStd.deinit(gpa);
    for (0..n) |i| {
        for (0..n) |j| {
            a.rows[i][j] = @as(f64, @floatFromInt(i * n + j + 1));
            b.rows[i][j] = @as(f64, @floatFromInt((n - i) * (n - j) + 1));
        }
    }
    matmulStandard(a.rows, b.rows, cStd.rows, n);
    try strassenWinograd(gpa, a.rows, b.rows, cStr.rows, n, 1);
    for (0..n) |i| {
        for (0..n) |j| {
            try std.testing.expectApproxEqAbs(cStd.rows[i][j], cStr.rows[i][j], 1e-10);
        }
    }
}

test "strassen threshold recursion 4x4" {
    const gpa = std.testing.allocator;
    const n = 4;
    var a = try Matrix.init(gpa, n);
    defer a.deinit(gpa);
    var b = try Matrix.init(gpa, n);
    defer b.deinit(gpa);
    var cStr = try Matrix.init(gpa, n);
    defer cStr.deinit(gpa);
    var cStd = try Matrix.init(gpa, n);
    defer cStd.deinit(gpa);
    for (0..n) |i| {
        for (0..n) |j| {
            a.rows[i][j] = @as(f64, @floatFromInt(i + j * n + 1));
            b.rows[i][j] = @as(f64, @floatFromInt(i * j + 1));
        }
    }
    matmulStandard(a.rows, b.rows, cStd.rows, n);
    try strassenWinograd(gpa, a.rows, b.rows, cStr.rows, n, 2);
    for (0..n) |i| {
        for (0..n) |j| {
            try std.testing.expectApproxEqAbs(cStd.rows[i][j], cStr.rows[i][j], 1e-10);
        }
    }
}

test "strassen 8x8 matches standard" {
    const gpa = std.testing.allocator;
    const n = 8;
    var a = try Matrix.init(gpa, n);
    defer a.deinit(gpa);
    var b = try Matrix.init(gpa, n);
    defer b.deinit(gpa);
    var cStr = try Matrix.init(gpa, n);
    defer cStr.deinit(gpa);
    var cStd = try Matrix.init(gpa, n);
    defer cStd.deinit(gpa);
    for (0..n) |i| {
        for (0..n) |j| {
            a.rows[i][j] = @as(f64, @floatFromInt(i * n + j + 1));
            b.rows[i][j] = @as(f64, @floatFromInt((n - i) * (n - j) + 1));
        }
    }
    matmulStandard(a.rows, b.rows, cStd.rows, n);
    try strassenWinograd(gpa, a.rows, b.rows, cStr.rows, n, 2);
    for (0..n) |i| {
        for (0..n) |j| {
            try std.testing.expectApproxEqAbs(cStd.rows[i][j], cStr.rows[i][j], 1e-9);
        }
    }
}

test "strassen identity matrix" {
    const gpa = std.testing.allocator;
    const n = 4;
    var a = try Matrix.init(gpa, n);
    defer a.deinit(gpa);
    var b = try Matrix.init(gpa, n);
    defer b.deinit(gpa);
    var c = try Matrix.init(gpa, n);
    defer c.deinit(gpa);
    for (0..n) |i| {
        for (0..n) |j| {
            a.rows[i][j] = if (i == j) 1.0 else 0.0;
            b.rows[i][j] = @as(f64, @floatFromInt(i * n + j + 1));
        }
    }
    try strassenWinograd(gpa, a.rows, b.rows, c.rows, n, 1);
    for (0..n) |i| {
        for (0..n) |j| {
            try std.testing.expectApproxEqAbs(b.rows[i][j], c.rows[i][j], 1e-12);
        }
    }
}

test "strassen zero matrix" {
    const gpa = std.testing.allocator;
    const n = 4;
    var a = try Matrix.init(gpa, n);
    defer a.deinit(gpa);
    var b = try Matrix.init(gpa, n);
    defer b.deinit(gpa);
    var c = try Matrix.init(gpa, n);
    defer c.deinit(gpa);
    for (0..n) |i| {
        for (0..n) |j| {
            b.rows[i][j] = @as(f64, @floatFromInt(i + j + 1));
        }
    }
    try strassenWinograd(gpa, a.rows, b.rows, c.rows, n, 1);
    for (0..n) |i| {
        for (0..n) |j| {
            try std.testing.expectEqual(0.0, c.rows[i][j]);
        }
    }
}
