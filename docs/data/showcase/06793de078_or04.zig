//! TOPIC: [numerics] Discrete Wavelet Transform (Haar and Daubechies D4)

const std = @import("std");

/// Filter coefficients for D4 wavelet decomposition and reconstruction.
pub const D4Coeffs = struct {
    // Forward (Decomposition) Low-pass (h) and High-pass (g)
    pub const h0: f64 = 0.4829629131445341;
    pub const h1: f64 = 0.8365163037378079;
    pub const h2: f64 = 0.2241438680420134;
    pub const h3: f64 = -0.1294095225512603;

    pub const g0: f64 = -0.1294095225512603;
    pub const g1: f64 = -0.2241438680420134;
    pub const g2: f64 = 0.8365163037378079;
    pub const g3: f64 = -0.4829629131445341;

    // Inverse (Reconstruction) Low-pass (ih) and High-pass (ig)
    pub const ih0: f64 = h2;
    pub const ih1: f64 = h1;
    pub const ih2: f64 = h0;
    pub const ih3: f64 = h3;

    pub const ig0: f64 = g2;
    pub const ig1: f64 = g1;
    pub const ig2: f64 = g0;
    pub const ig3: f64 = g3;
};

/// 1D Haar Wavelet Transform (1-level forward)
pub fn haarForward1D(input: []const f64, approx: []f64, detail: []f64) void {
    const half = input.len / 2;
    const inv_sqrt2 = 1.0 / std.math.sqrt(2.0);
    for (0..half) |i| {
        const a = input[2 * i];
        const b = input[2 * i + 1];
        approx[i] = (a + b) * inv_sqrt2;
        detail[i] = (a - b) * inv_sqrt2;
    }
}

/// 1D Haar Wavelet Inverse Transform (1-level inverse)
pub fn haarInverse1D(approx: []const f64, detail: []const f64, output: []f64) void {
    const half = approx.len;
    const inv_sqrt2 = 1.0 / std.math.sqrt(2.0);
    for (0..half) |i| {
        const a = approx[i];
        const d = detail[i];
        output[2 * i] = (a + d) * inv_sqrt2;
        output[2 * i + 1] = (a - d) * inv_sqrt2;
    }
}

/// 1D Daubechies 4 (D4) Wavelet Transform (1-level forward with periodic extension)
pub fn d4Forward1D(input: []const f64, approx: []f64, detail: []f64) void {
    const n = input.len;
    const half = n / 2;
    for (0..half) |i| {
        const idx0 = 2 * i;
        const idx1 = (2 * i + 1) % n;
        const idx2 = (2 * i + 2) % n;
        const idx3 = (2 * i + 3) % n;

        const x0 = input[idx0];
        const x1 = input[idx1];
        const x2 = input[idx2];
        const x3 = input[idx3];

        approx[i] = D4Coeffs.h0 * x0 + D4Coeffs.h1 * x1 + D4Coeffs.h2 * x2 + D4Coeffs.h3 * x3;
        detail[i] = D4Coeffs.g0 * x0 + D4Coeffs.g1 * x1 + D4Coeffs.g2 * x2 + D4Coeffs.g3 * x3;
    }
}

/// 1D Daubechies 4 (D4) Wavelet Inverse Transform (1-level inverse with periodic extension)
pub fn d4Inverse1D(approx: []const f64, detail: []const f64, output: []f64) void {
    const half = approx.len;
    const n = half * 2;

    // Zero-initialize output array before accumulating transposed synthesis filter responses
    for (0..n) |i| output[i] = 0.0;

    for (0..half) |i| {
        const a = approx[i];
        const d = detail[i];

        const idx0 = 2 * i;
        const idx1 = (2 * i + 1) % n;
        const idx2 = (2 * i + 2) % n;
        const idx3 = (2 * i + 3) % n;

        // Synthesis using transposed analysis matrix / orthogonal filter coefficients
        output[idx0] += D4Coeffs.h0 * a + D4Coeffs.g0 * d;
        output[idx1] += D4Coeffs.h1 * a + D4Coeffs.g1 * d;
        output[idx2] += D4Coeffs.h2 * a + D4Coeffs.g2 * d;
        output[idx3] += D4Coeffs.h3 * a + D4Coeffs.g3 * d;
    }
}

/// Multi-level 1D DWT Signal Decomposition
pub const WaveletDecomposition1D = struct {
    levels: usize,
    data: []f64,

    pub fn init(allocator: std.mem.Allocator, signal: []const f64, levels: usize, use_d4: bool) !WaveletDecomposition1D {
        var data = try allocator.alloc(f64, signal.len);
        @memcpy(data, signal);

        var current_len = signal.len;
        const temp_a = try allocator.alloc(f64, signal.len / 2);
        defer allocator.free(temp_a);
        const temp_d = try allocator.alloc(f64, signal.len / 2);
        defer allocator.free(temp_d);

        for (0..levels) |_| {
            const half = current_len / 2;
            const cur_slice = data[0..current_len];
            const a_slice = temp_a[0..half];
            const d_slice = temp_d[0..half];

            if (use_d4) {
                d4Forward1D(cur_slice, a_slice, d_slice);
            } else {
                haarForward1D(cur_slice, a_slice, d_slice);
            }

            @memcpy(data[0..half], a_slice);
            @memcpy(data[half..current_len], d_slice);
            current_len = half;
        }

        return WaveletDecomposition1D{
            .levels = levels,
            .data = data,
        };
    }

    pub fn deinit(self: *WaveletDecomposition1D, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
    }

    pub fn reconstruct(self: *const WaveletDecomposition1D, allocator: std.mem.Allocator, use_d4: bool) ![]f64 {
        var res = try allocator.alloc(f64, self.data.len);
        @memcpy(res, self.data);

        var current_len = self.data.len >> @as(u6, @intCast(self.levels - 1));
        const temp_out = try allocator.alloc(f64, self.data.len);
        defer allocator.free(temp_out);

        var lvl: usize = 0;
        while (lvl < self.levels) : (lvl += 1) {
            const half = current_len / 2;
            const a_slice = res[0..half];
            const d_slice = res[half..current_len];
            const out_slice = temp_out[0..current_len];

            if (use_d4) {
                d4Inverse1D(a_slice, d_slice, out_slice);
            } else {
                haarInverse1D(a_slice, d_slice, out_slice);
            }

            @memcpy(res[0..current_len], out_slice);
            current_len *= 2;
        }

        return res;
    }
};

/// 2D Image Wavelet Transform (1-Level 2D Haar)
pub fn haar2DForward(
    input: []const f64,
    width: usize,
    height: usize,
    ll: []f64,
    lh: []f64,
    hl: []f64,
    hh: []f64,
) void {
    const inv2 = 0.5;
    const half_w = width / 2;
    const half_h = height / 2;

    for (0..half_h) |r| {
        for (0..half_w) |c| {
            const r0 = 2 * r;
            const r1 = 2 * r + 1;
            const c0 = 2 * c;
            const c1 = 2 * c + 1;

            const x00 = input[r0 * width + c0];
            const x01 = input[r0 * width + c1];
            const x10 = input[r1 * width + c0];
            const x11 = input[r1 * width + c1];

            const idx = r * half_w + c;
            ll[idx] = (x00 + x01 + x10 + x11) * inv2;
            lh[idx] = (x00 - x01 + x10 - x11) * inv2;
            hl[idx] = (x00 + x01 - x10 - x11) * inv2;
            hh[idx] = (x00 - x01 - x10 + x11) * inv2;
        }
    }
}

/// 2D Image Wavelet Reconstruction (1-Level 2D Haar)
pub fn haar2DInverse(
    ll: []const f64,
    lh: []const f64,
    hl: []const f64,
    hh: []const f64,
    width: usize,
    height: usize,
    output: []f64,
) void {
    const inv2 = 0.5;
    const half_w = width / 2;
    const half_h = height / 2;

    for (0..half_h) |r| {
        for (0..half_w) |c| {
            const idx = r * half_w + c;
            const a = ll[idx];
            const b = lh[idx];
            const c_val = hl[idx];
            const d = hh[idx];

            const r0 = 2 * r;
            const r1 = 2 * r + 1;
            const c0 = 2 * c;
            const c1 = 2 * c + 1;

            output[r0 * width + c0] = (a + b + c_val + d) * inv2;
            output[r0 * width + c1] = (a - b + c_val - d) * inv2;
            output[r1 * width + c0] = (a + b - c_val - d) * inv2;
            output[r1 * width + c1] = (a - b - c_val + d) * inv2;
        }
    }
}

/// Hard-thresholding for wavelet denoising
pub fn thresholdHard(coeffs: []f64, threshold: f64) void {
    for (coeffs) |*c| {
        if (@abs(c.*) < threshold) {
            c.* = 0.0;
        }
    }
}

// ============================================================================
// TESTS
// ============================================================================

test "Haar 1D energy conservation and exact reconstruction" {
    const gpa = std.testing.allocator;
    const signal = [_]f64{ 4.0, 2.0, 1.0, 7.0, 8.0, 3.0, 5.0, 9.0 };
    var approx: [4]f64 = undefined;
    var detail: [4]f64 = undefined;
    var reconstructed: [8]f64 = undefined;

    haarForward1D(&signal, &approx, &detail);

    var orig_energy: f64 = 0.0;
    for (signal) |x| orig_energy += x * x;

    var coeff_energy: f64 = 0.0;
    for (approx) |a| coeff_energy += a * a;
    for (detail) |d| coeff_energy += d * d;

    try std.testing.expectApproxEqAbs(orig_energy, coeff_energy, 1e-10);

    haarInverse1D(&approx, &detail, &reconstructed);
    for (signal, 0..) |orig, i| {
        try std.testing.expectApproxEqAbs(orig, reconstructed[i], 1e-10);
    }
    try std.testing.expectEqual(signal.len, reconstructed.len);

    _ = gpa;
}

test "D4 1D energy conservation and single-level roundtrip" {
    const gpa = std.testing.allocator;
    const signal = [_]f64{ 1.0, 3.0, -2.0, 4.0, 0.5, -1.5, 2.0, 5.0 };
    var approx: [4]f64 = undefined;
    var detail: [4]f64 = undefined;
    var reconstructed: [8]f64 = undefined;

    d4Forward1D(&signal, &approx, &detail);

    var orig_energy: f64 = 0.0;
    for (signal) |x| orig_energy += x * x;

    var coeff_energy: f64 = 0.0;
    for (approx) |a| coeff_energy += a * a;
    for (detail) |d| coeff_energy += d * d;

    try std.testing.expectApproxEqAbs(orig_energy, coeff_energy, 1e-8);

    d4Inverse1D(&approx, &detail, &reconstructed);
    for (signal, 0..) |orig, i| {
        try std.testing.expectApproxEqAbs(orig, reconstructed[i], 1e-8);
    }
    try std.testing.expect(reconstructed.len == 8);

    _ = gpa;
}

test "Multi-level Haar Decomposition and Reconstruction" {
    const gpa = std.testing.allocator;
    const signal = [_]f64{ 12.0, 16.0, 8.0, 4.0, 2.0, 6.0, 10.0, 14.0 };

    var decomp = try WaveletDecomposition1D.init(gpa, &signal, 2, false);
    defer decomp.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 2), decomp.levels);
    try std.testing.expectEqual(signal.len, decomp.data.len);

    const rec = try decomp.reconstruct(gpa, false);
    defer gpa.free(rec);

    for (signal, 0..) |orig, i| {
        try std.testing.expectApproxEqAbs(orig, rec[i], 1e-10);
    }
}

test "Multi-level D4 Decomposition and Reconstruction" {
    const gpa = std.testing.allocator;
    const signal = [_]f64{ 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0 };

    var decomp = try WaveletDecomposition1D.init(gpa, &signal, 3, true);
    defer decomp.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 3), decomp.levels);

    const rec = try decomp.reconstruct(gpa, true);
    defer gpa.free(rec);

    for (signal, 0..) |orig, i| {
        try std.testing.expectApproxEqAbs(orig, rec[i], 1e-7);
    }
}

test "2D Haar Wavelet Forward and Reconstruction" {
    const gpa = std.testing.allocator;
    const w: usize = 4;
    const h: usize = 4;
    const img = [_]f64{
        10.0, 20.0, 30.0, 40.0,
        50.0, 60.0, 70.0, 80.0,
        90.0, 80.0, 70.0, 60.0,
        50.0, 40.0, 30.0, 20.0,
    };

    var ll: [4]f64 = undefined;
    var lh: [4]f64 = undefined;
    var hl: [4]f64 = undefined;
    var hh: [4]f64 = undefined;
    var out: [16]f64 = undefined;

    haar2DForward(&img, w, h, &ll, &lh, &hl, &hh);
    haar2DInverse(&ll, &lh, &hl, &hh, w, h, &out);

    for (img, 0..) |val, i| {
        try std.testing.expectApproxEqAbs(val, out[i], 1e-10);
    }
    try std.testing.expect(ll.len == 4);
    try std.testing.expect(out.len == 16);

    _ = gpa;
}

test "Wavelet Hard Thresholding Denoising" {
    const gpa = std.testing.allocator;
    var coeffs = [_]f64{ 0.05, 1.2, -0.01, 0.45, -0.8, 0.09 };

    thresholdHard(&coeffs, 0.1);

    try std.testing.expectApproxEqAbs(0.0, coeffs[0], 1e-12);
    try std.testing.expectApproxEqAbs(1.2, coeffs[1], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, coeffs[2], 1e-12);
    try std.testing.expectApproxEqAbs(0.45, coeffs[3], 1e-12);
    try std.testing.expectApproxEqAbs(-0.8, coeffs[4], 1e-12);
    try std.testing.expectApproxEqAbs(0.0, coeffs[5], 1e-12);

    _ = gpa;
}

test "D4 Filter Constants Orthogonality Invariants" {
    const gpa = std.testing.allocator;

    const sum_h = D4Coeffs.h0 + D4Coeffs.h1 + D4Coeffs.h2 + D4Coeffs.h3;
    const norm_h = D4Coeffs.h0 * D4Coeffs.h0 + D4Coeffs.h1 * D4Coeffs.h1 + D4Coeffs.h2 * D4Coeffs.h2 + D4Coeffs.h3 * D4Coeffs.h3;
    const dot_hg = D4Coeffs.h0 * D4Coeffs.g0 + D4Coeffs.h1 * D4Coeffs.g1 + D4Coeffs.h2 * D4Coeffs.g2 + D4Coeffs.h3 * D4Coeffs.g3;

    try std.testing.expectApproxEqAbs(std.math.sqrt(2.0), sum_h, 1e-6);
    try std.testing.expectApproxEqAbs(1.0, norm_h, 1e-6);
    try std.testing.expectApproxEqAbs(0.0, dot_hg, 1e-6);

    _ = gpa;
}
