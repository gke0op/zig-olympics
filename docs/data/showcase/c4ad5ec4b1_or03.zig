//! TOPIC: [information and coding theory] Scalar Quantization SQ8 / SQ4 Per-Dimension Min-Max Affine Asymmetric Vector Cosine Index
const std = @import("std");

pub const QuantMode = enum {
    sq8,
    sq4,

    pub fn maxCode(self: QuantMode) u8 {
        return switch (self) {
            .sq8 => 255,
            .sq4 => 15,
        };
    }

    pub fn bytesPerVector(self: QuantMode, dim: usize) usize {
        return switch (self) {
            .sq8 => dim,
            .sq4 => (dim + 1) / 2,
        };
    }
};

pub const AffineParams = struct {
    min_val: f64,
    max_val: f64,
    scale: f64,
    inv_scale: f64,

    pub fn fromMinMax(min_val: f64, max_val: f64, mode: QuantMode) AffineParams {
        const q_max = @as(f64, @floatFromInt(mode.maxCode()));
        if (max_val <= min_val) {
            return .{
                .min_val = min_val,
                .max_val = min_val,
                .scale = 0.0,
                .inv_scale = 0.0,
            };
        }
        const span = max_val - min_val;
        return .{
            .min_val = min_val,
            .max_val = max_val,
            .scale = span / q_max,
            .inv_scale = q_max / span,
        };
    }

    pub fn quantize(self: AffineParams, val: f64, mode: QuantMode) u8 {
        if (self.inv_scale == 0.0) return 0;
        const clamped = std.math.clamp(val, self.min_val, self.max_val);
        const scaled = (clamped - self.min_val) * self.inv_scale;
        const rounded = @round(scaled);
        const q_max = @as(f64, @floatFromInt(mode.maxCode()));
        const bounded = std.math.clamp(rounded, 0.0, q_max);
        return @as(u8, @intFromFloat(bounded));
    }

    pub fn dequantize(self: AffineParams, code: u8) f64 {
        return self.min_val + @as(f64, @floatFromInt(code)) * self.scale;
    }
};

pub const SearchResult = struct {
    index: usize,
    score: f64,
};

pub const ScalarQuantIndex = struct {
    dim: usize,
    mode: QuantMode,
    count: usize,
    bytes_per_vec: usize,
    params: []AffineParams,
    codes: []u8,
    norms: []f64,

    pub fn init(
        gpa: std.mem.Allocator,
        dim: usize,
        mode: QuantMode,
        dataset: []const []const f64,
    ) !ScalarQuantIndex {
        if (dim == 0) return error.InvalidDimension;
        for (dataset) |vec| {
            if (vec.len != dim) return error.DimensionMismatch;
        }

        const params = try gpa.alloc(AffineParams, dim);
        errdefer gpa.free(params);

        const count = dataset.len;
        const bpv = mode.bytesPerVector(dim);
        const codes = try gpa.alloc(u8, count * bpv);
        errdefer gpa.free(codes);
        @memset(codes, 0);

        const norms = try gpa.alloc(f64, count);
        errdefer gpa.free(norms);

        if (count == 0) {
            for (params) |*p| {
                p.* = AffineParams.fromMinMax(0.0, 0.0, mode);
            }
            return .{
                .dim = dim,
                .mode = mode,
                .count = 0,
                .bytes_per_vec = bpv,
                .params = params,
                .codes = codes,
                .norms = norms,
            };
        }

        // Compute per-dimension min/max bounds
        for (0..dim) |d| {
            var lo: f64 = dataset[0][d];
            var hi: f64 = dataset[0][d];
            for (dataset[1..]) |vec| {
                const v = vec[d];
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            params[d] = AffineParams.fromMinMax(lo, hi, mode);
        }

        // Encode dataset and precompute reconstructed L2 norms
        for (dataset, 0..) |vec, i| {
            const dst = codes[i * bpv .. (i + 1) * bpv];
            var sq_norm: f64 = 0.0;
            for (0..dim) |d| {
                const q = params[d].quantize(vec[d], mode);
                switch (mode) {
                    .sq8 => dst[d] = q,
                    .sq4 => {
                        const byte_idx = d / 2;
                        if (d % 2 == 0) {
                            dst[byte_idx] = (dst[byte_idx] & 0xF0) | (q & 0x0F);
                        } else {
                            dst[byte_idx] = (dst[byte_idx] & 0x0F) | ((q & 0x0F) << 4);
                        }
                    },
                }
                const recon = params[d].dequantize(q);
                sq_norm += recon * recon;
            }
            norms[i] = @sqrt(sq_norm);
        }

        return .{
            .dim = dim,
            .mode = mode,
            .count = count,
            .bytes_per_vec = bpv,
            .params = params,
            .codes = codes,
            .norms = norms,
        };
    }

    pub fn deinit(self: *ScalarQuantIndex, gpa: std.mem.Allocator) void {
        gpa.free(self.params);
        gpa.free(self.codes);
        gpa.free(self.norms);
    }

    pub fn getCode(self: *const ScalarQuantIndex, vec_idx: usize, dim_idx: usize) u8 {
        const base = vec_idx * self.bytes_per_vec;
        return switch (self.mode) {
            .sq8 => self.codes[base + dim_idx],
            .sq4 => blk: {
                const byte = self.codes[base + dim_idx / 2];
                break :blk if (dim_idx % 2 == 0) (byte & 0x0F) else ((byte >> 4) & 0x0F);
            },
        };
    }

    pub fn dequantizeVec(self: *const ScalarQuantIndex, vec_idx: usize, out: []f64) void {
        for (0..self.dim) |d| {
            const q = self.getCode(vec_idx, d);
            out[d] = self.params[d].dequantize(q);
        }
    }

    /// Asymmetric cosine similarity: exact f64 query against quantized database vector.
    pub fn asymmetricCosine(self: *const ScalarQuantIndex, vec_idx: usize, query: []const f64) f64 {
        const db_norm = self.norms[vec_idx];
        if (db_norm == 0.0) return 0.0;

        var dot: f64 = 0.0;
        var q_sq: f64 = 0.0;
        for (0..self.dim) |d| {
            const q_val = query[d];
            const code = self.getCode(vec_idx, d);
            const db_val = self.params[d].dequantize(code);
            dot += q_val * db_val;
            q_sq += q_val * q_val;
        }
        const q_norm = @sqrt(q_sq);
        if (q_norm == 0.0) return 0.0;
        return std.math.clamp(dot / (q_norm * db_norm), -1.0, 1.0);
    }

    pub fn searchTopK(
        self: *const ScalarQuantIndex,
        gpa: std.mem.Allocator,
        query: []const f64,
        k: usize,
    ) ![]SearchResult {
        if (query.len != self.dim) return error.DimensionMismatch;
        const actual_k = @min(k, self.count);
        if (actual_k == 0) return try gpa.alloc(SearchResult, 0);

        const all = try gpa.alloc(SearchResult, self.count);
        defer gpa.free(all);

        for (0..self.count) |i| {
            all[i] = .{
                .index = i,
                .score = self.asymmetricCosine(i, query),
            };
        }

        std.sort.pdq(SearchResult, all, {}, struct {
            fn lessThan(_: void, a: SearchResult, b: SearchResult) bool {
                if (a.score != b.score) return a.score > b.score;
                return a.index < b.index;
            }
        }.lessThan);

        const top = try gpa.alloc(SearchResult, actual_k);
        @memcpy(top, all[0..actual_k]);
        return top;
    }

    pub fn compressionRatio(self: *const ScalarQuantIndex) f64 {
        if (self.bytes_per_vec == 0) return 0.0;
        const raw_bytes = @as(f64, @floatFromInt(self.dim * @sizeOf(f64)));
        const quant_bytes = @as(f64, @floatFromInt(self.bytes_per_vec));
        return raw_bytes / quant_bytes;
    }
};

pub fn exactCosine(a: []const f64, b: []const f64) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom == 0.0) return 0.0;
    return std.math.clamp(dot / denom, -1.0, 1.0);
}

test "affine params sq8 round-trip and clamping" {
    const p = AffineParams.fromMinMax(-10.0, 10.0, .sq8);
    try std.testing.expectEqual(@as(u8, 0), p.quantize(-15.0, .sq8));
    try std.testing.expectEqual(@as(u8, 255), p.quantize(25.0, .sq8));
    try std.testing.expectApproxEqAbs(-10.0, p.dequantize(0), 1e-9);
    try std.testing.expectApproxEqAbs(10.0, p.dequantize(255), 1e-9);
    const q_mid = p.quantize(0.0, .sq8);
    try std.testing.expectApproxEqAbs(0.0, p.dequantize(q_mid), 0.1);
}

test "affine params constant dimension zero-range" {
    const p = AffineParams.fromMinMax(4.25, 4.25, .sq4);
    try std.testing.expectEqual(@as(f64, 0.0), p.scale);
    try std.testing.expectEqual(@as(u8, 0), p.quantize(4.25, .sq4));
    try std.testing.expectEqual(@as(u8, 0), p.quantize(100.0, .sq4));
    try std.testing.expectApproxEqAbs(4.25, p.dequantize(0), 1e-12);
}

test "sq4 nibble packing and unpacking" {
    const gpa = std.testing.allocator;
    const v0 = [_]f64{ 0.0, 15.0, 5.0, 10.0, 3.0 };
    const v1 = [_]f64{ 15.0, 0.0, 15.0, 15.0, 15.0 };
    const v2 = [_]f64{ 0.0, 0.0, 0.0, 0.0, 0.0 };
    const ds = [_][]const f64{ &v0, &v1, &v2 };

    var idx = try ScalarQuantIndex.init(gpa, 5, .sq4, &ds);
    defer idx.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 3), idx.bytes_per_vec);
    try std.testing.expectEqual(@as(u8, 0), idx.getCode(0, 0));
    try std.testing.expectEqual(@as(u8, 15), idx.getCode(0, 1));
    try std.testing.expectEqual(@as(u8, 5), idx.getCode(0, 2));
    try std.testing.expectEqual(@as(u8, 10), idx.getCode(0, 3));
    try std.testing.expectEqual(@as(u8, 3), idx.getCode(0, 4));
}

test "sq8 dequantizeVec reconstructs within quantization bound" {
    const gpa = std.testing.allocator;
    const v0 = [_]f64{ -2.0, 0.5, 4.0, 10.0 };
    const v1 = [_]f64{ 2.0, -0.5, -4.0, -10.0 };
    const ds = [_][]const f64{ &v0, &v1 };

    var idx = try ScalarQuantIndex.init(gpa, 4, .sq8, &ds);
    defer idx.deinit(gpa);

    var out: [4]f64 = undefined;
    idx.dequantizeVec(0, &out);
    for (v0, out) |orig, rec| {
        try std.testing.expectApproxEqAbs(orig, rec, 0.05);
    }
    try std.testing.expectApproxEqAbs(8.0, idx.compressionRatio(), 1e-9);
}

test "asymmetric cosine similarity orthogonal and opposite" {
    const gpa = std.testing.allocator;
    const v0 = [_]f64{ 1.0, 0.0, 0.0 };
    const v1 = [_]f64{ 0.0, 1.0, 0.0 };
    const v2 = [_]f64{ -1.0, 0.0, 0.0 };
    const ds = [_][]const f64{ &v0, &v1, &v2 };

    var idx = try ScalarQuantIndex.init(gpa, 3, .sq8, &ds);
    defer idx.deinit(gpa);

    const q = [_]f64{ 1.0, 0.0, 0.0 };
    try std.testing.expectApproxEqAbs(1.0, idx.asymmetricCosine(0, &q), 0.02);
    try std.testing.expectApproxEqAbs(0.0, idx.asymmetricCosine(1, &q), 0.02);
    try std.testing.expectApproxEqAbs(-1.0, idx.asymmetricCosine(2, &q), 0.02);
}

test "searchTopK ordering and k clamping" {
    const gpa = std.testing.allocator;
    const v0 = [_]f64{ 1.0, 0.0, 0.0 };
    const v1 = [_]f64{ 0.9, 0.4, 0.0 };
    const v2 = [_]f64{ 0.0, 1.0, 0.0 };
    const v3 = [_]f64{ -1.0, 0.0, 0.0 };
    const ds = [_][]const f64{ &v0, &v1, &v2, &v3 };

    var idx = try ScalarQuantIndex.init(gpa, 3, .sq8, &ds);
    defer idx.deinit(gpa);

    const q = [_]f64{ 1.0, 0.0, 0.0 };
    const res = try idx.searchTopK(gpa, &q, 10);
    defer gpa.free(res);

    try std.testing.expectEqual(@as(usize, 4), res.len);
    try std.testing.expectEqual(@as(usize, 0), res[0].index);
    try std.testing.expectEqual(@as(usize, 1), res[1].index);
    try std.testing.expectEqual(@as(usize, 2), res[2].index);
    try std.testing.expectEqual(@as(usize, 3), res[3].index);
}

test "zero vector query and empty dataset handling" {
    const gpa = std.testing.allocator;
    const empty_ds = [_][]const f64{};
    var empty_idx = try ScalarQuantIndex.init(gpa, 3, .sq4, &empty_ds);
    defer empty_idx.deinit(gpa);

    const q = [_]f64{ 0.0, 0.0, 0.0 };
    const empty_res = try empty_idx.searchTopK(gpa, &q, 5);
    defer gpa.free(empty_res);
    try std.testing.expectEqual(@as(usize, 0), empty_res.len);

    const v0 = [_]f64{ 1.0, 2.0, 3.0 };
    const ds = [_][]const f64{&v0};
    var idx = try ScalarQuantIndex.init(gpa, 3, .sq8, &ds);
    defer idx.deinit(gpa);
    try std.testing.expectEqual(@as(f64, 0.0), idx.asymmetricCosine(0, &q));
}

test "sq8 vs sq4 cosine accuracy on random vectors" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5EED_2026);
    const rand = prng.random();

    const dim: usize = 16;
    const n: usize = 32;
    const buf = try gpa.alloc(f64, n * dim);
    defer gpa.free(buf);
    for (buf) |*x| {
        x.* = rand.floatNorm(f64);
    }

    var ds = try gpa.alloc([]const f64, n);
    defer gpa.free(ds);
    for (0..n) |i| {
        ds[i] = buf[i * dim .. (i + 1) * dim];
    }

    var idx8 = try ScalarQuantIndex.init(gpa, dim, .sq8, ds);
    defer idx8.deinit(gpa);
    var idx4 = try ScalarQuantIndex.init(gpa, dim, .sq4, ds);
    defer idx4.deinit(gpa);

    try std.testing.expectApproxEqAbs(8.0, idx8.compressionRatio(), 1e-9);
    try std.testing.expectApproxEqAbs(16.0, idx4.compressionRatio(), 1e-9);

    var err8_sum: f64 = 0.0;
    var err4_sum: f64 = 0.0;
    const query = ds[0];
    for (0..n) |i| {
        const ex = exactCosine(query, ds[i]);
        err8_sum += @abs(ex - idx8.asymmetricCosine(i, query));
        err4_sum += @abs(ex - idx4.asymmetricCosine(i, query));
    }
    const mae8 = err8_sum / @as(f64, @floatFromInt(n));
    const mae4 = err4_sum / @as(f64, @floatFromInt(n));
    try std.testing.expect(mae8 < 0.01);
    try std.testing.expect(mae4 < 0.08);
    try std.testing.expect(mae8 < mae4);
}
