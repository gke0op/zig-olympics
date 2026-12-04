//! TOPIC: [tensors and linear algebra] Sparse Cholesky Supernodal Up-Looking Symbolic + Numeric Factorization CSR Engine
const std = @import("std");

pub const SparseError = error{
    DimensionMismatch,
    NotPositiveDefinite,
    InvalidCsrStructure,
    OutOfMemory,
};

/// Compressed Sparse Row (CSR) matrix for symmetric positive definite (SPD) systems.
/// Stores only the lower triangle (col <= row) with sorted column indices per row.
pub const CsrMatrix = struct {
    n: usize,
    row_ptr: []usize,
    col_idx: []usize,
    values: []f64,

    pub fn initFromTriplets(
        gpa: std.mem.Allocator,
        n: usize,
        rows: []const usize,
        cols: []const usize,
        vals: []const f64,
    ) !CsrMatrix {
        if (rows.len != cols.len or rows.len != vals.len) return SparseError.DimensionMismatch;

        const row_counts = try gpa.alloc(usize, n);
        defer gpa.free(row_counts);
        @memset(row_counts, 0);

        for (rows, cols) |r, c| {
            if (r >= n or c >= n) return SparseError.InvalidCsrStructure;
            if (c <= r) {
                row_counts[r] += 1;
            }
        }

        const row_ptr = try gpa.alloc(usize, n + 1);
        errdefer gpa.free(row_ptr);
        row_ptr[0] = 0;
        for (0..n) |i| {
            row_ptr[i + 1] = row_ptr[i] + row_counts[i];
        }

        const nnz = row_ptr[n];
        const col_idx = try gpa.alloc(usize, nnz);
        errdefer gpa.free(col_idx);
        const values = try gpa.alloc(f64, nnz);
        errdefer gpa.free(values);

        const write_pos = try gpa.alloc(usize, n);
        defer gpa.free(write_pos);
        @memcpy(write_pos, row_ptr[0..n]);

        for (rows, cols, vals) |r, c, v| {
            if (c <= r) {
                const pos = write_pos[r];
                col_idx[pos] = c;
                values[pos] = v;
                write_pos[r] += 1;
            }
        }

        // Sort columns within each row (insertion sort for sparse rows)
        for (0..n) |r| {
            const start = row_ptr[r];
            const end = row_ptr[r + 1];
            var i = start + 1;
            while (i < end) : (i += 1) {
                const key_c = col_idx[i];
                const key_v = values[i];
                var j = i;
                while (j > start and col_idx[j - 1] > key_c) {
                    col_idx[j] = col_idx[j - 1];
                    values[j] = values[j - 1];
                    j -= 1;
                }
                col_idx[j] = key_c;
                values[j] = key_v;
            }
        }

        return .{
            .n = n,
            .row_ptr = row_ptr,
            .col_idx = col_idx,
            .values = values,
        };
    }

    pub fn deinit(self: *CsrMatrix, gpa: std.mem.Allocator) void {
        gpa.free(self.row_ptr);
        gpa.free(self.col_idx);
        gpa.free(self.values);
    }

    /// Symmetric matrix-vector product y = A * x using lower-triangular storage.
    pub fn spmv(self: *const CsrMatrix, x: []const f64, y: []f64) !void {
        if (x.len != self.n or y.len != self.n) return SparseError.DimensionMismatch;
        @memset(y, 0.0);
        for (0..self.n) |r| {
            var sum_r: f64 = 0.0;
            const xr = x[r];
            for (self.row_ptr[r]..self.row_ptr[r + 1]) |idx| {
                const c = self.col_idx[idx];
                const v = self.values[idx];
                sum_r += v * x[c];
                if (c < r) {
                    y[c] += v * xr;
                }
            }
            y[r] += sum_r;
        }
    }
};

/// Symbolic Cholesky structure including elimination tree and fundamental supernodes.
pub const SymbolicCholesky = struct {
    n: usize,
    parent: []usize, // Elimination tree: parent[j] == n means root
    row_ptr: []usize, // CSR row pointers of L (excluding diagonal, or including diagonal)
    col_idx: []usize, // Sorted column indices of L (including diagonal at end of each row)
    supernode_ptr: []usize, // Supernode boundaries in [0..n]
    num_supernodes: usize,

    pub fn deinit(self: *SymbolicCholesky, gpa: std.mem.Allocator) void {
        gpa.free(self.parent);
        gpa.free(self.row_ptr);
        gpa.free(self.col_idx);
        gpa.free(self.supernode_ptr);
    }
};

/// Computes the elimination tree and up-looking symbolic factorization of A.
/// Uses path compression for O(nnz) etree construction and topological row-reach
/// for exact O(nnz(L)) symbolic pattern.
pub fn analyzeSymbolic(gpa: std.mem.Allocator, a: *const CsrMatrix) !SymbolicCholesky {
    const n = a.n;
    const parent = try gpa.alloc(usize, n);
    errdefer gpa.free(parent);
    const ancestor = try gpa.alloc(usize, n);
    defer gpa.free(ancestor);

    @memset(parent, n);
    @memset(ancestor, n);

    // 1. Elimination tree via up-looking path compression
    for (0..n) |k| {
        for (a.row_ptr[k]..a.row_ptr[k + 1]) |idx| {
            var i = a.col_idx[idx];
            if (i >= k) continue;
            while (i != n and i < k) {
                const next_i = ancestor[i];
                ancestor[i] = k;
                if (next_i == n) {
                    parent[i] = k;
                }
                i = next_i;
            }
        }
    }

    // 2. Up-looking symbolic factorization (row-by-row reach in etree)
    const mark = try gpa.alloc(usize, n);
    defer gpa.free(mark);
    @memset(mark, n);

    const row_ptr = try gpa.alloc(usize, n + 1);
    errdefer gpa.free(row_ptr);
    row_ptr[0] = 0;

    var cols_list: std.ArrayList(usize) = .empty;
    errdefer cols_list.deinit(gpa);

    var stack: std.ArrayList(usize) = .empty;
    defer stack.deinit(gpa);

    for (0..n) |k| {
        mark[k] = k;
        stack.clearRetainingCapacity();

        for (a.row_ptr[k]..a.row_ptr[k + 1]) |idx| {
            var j = a.col_idx[idx];
            if (j >= k) continue;
            while (mark[j] != k) {
                mark[j] = k;
                try stack.append(gpa, j);
                j = parent[j];
                if (j == n) break;
            }
        }

        // Sort reach indices for row k so L[k, :] is strictly ascending
        std.mem.sort(usize, stack.items, {}, std.sort.asc(usize));
        try cols_list.appendSlice(gpa, stack.items);
        try cols_list.append(gpa, k); // Diagonal entry at the end of row k
        row_ptr[k + 1] = cols_list.items.len;
    }

    const col_idx = try cols_list.toOwnedSlice(gpa);
    errdefer gpa.free(col_idx);

    // 3. Fundamental supernode detection:
    // Group consecutive columns j, j+1 where parent[j] == j + 1 and
    // row_counts/structure align (simplified: etree chain with single child).
    const child_count = try gpa.alloc(usize, n);
    defer gpa.free(child_count);
    @memset(child_count, 0);
    for (0..n) |j| {
        if (parent[j] < n) {
            child_count[parent[j]] += 1;
        }
    }

    var sn_list: std.ArrayList(usize) = .empty;
    defer sn_list.deinit(gpa);
    try sn_list.append(gpa, 0);
    for (1..n) |j| {
        if (parent[j - 1] != j or child_count[j] != 1) {
            try sn_list.append(gpa, j);
        }
    }
    try sn_list.append(gpa, n);

    const num_supernodes = sn_list.items.len - 1;
    const supernode_ptr = try sn_list.toOwnedSlice(gpa);

    return .{
        .n = n,
        .parent = parent,
        .row_ptr = row_ptr,
        .col_idx = col_idx,
        .supernode_ptr = supernode_ptr,
        .num_supernodes = num_supernodes,
    };
}

/// Numeric Cholesky factor L stored in CSR format (lower triangular, diagonal last per row).
pub const NumericCholesky = struct {
    n: usize,
    row_ptr: []const usize,
    col_idx: []const usize,
    values: []f64,

    pub fn deinit(self: *NumericCholesky, gpa: std.mem.Allocator) void {
        gpa.free(self.values);
    }

    /// Solves A * x = b using forward substitution (L y = b) and backward substitution (L^T x = y).
    pub fn solve(self: *const NumericCholesky, gpa: std.mem.Allocator, b: []const f64, x: []f64) !void {
        if (b.len != self.n or x.len != self.n) return SparseError.DimensionMismatch;
        const n = self.n;
        const y = try gpa.alloc(f64, n);
        defer gpa.free(y);

        // Forward substitution: L * y = b
        for (0..n) |r| {
            var sum = b[r];
            const start = self.row_ptr[r];
            const end = self.row_ptr[r + 1];
            for (start..end - 1) |idx| {
                sum -= self.values[idx] * y[self.col_idx[idx]];
            }
            const diag = self.values[end - 1];
            y[r] = sum / diag;
        }

        // Backward substitution: L^T * x = y
        @memcpy(x, y);
        var r = n;
        while (r > 0) {
            r -= 1;
            const start = self.row_ptr[r];
            const end = self.row_ptr[r + 1];
            const diag = self.values[end - 1];
            const xr = x[r] / diag;
            x[r] = xr;
            for (start..end - 1) |idx| {
                x[self.col_idx[idx]] -= self.values[idx] * xr;
            }
        }
    }
};

/// Up-looking numeric Cholesky factorization: A = L * L^T.
/// For each row k, solves L[0..k-1, 0..k-1] * x = A[0..k-1, k] over the symbolic
/// nonzero pattern of row k, then computes L[k, k] = sqrt(A[k, k] - ||x||_2^2).
pub fn factorizeNumeric(
    gpa: std.mem.Allocator,
    a: *const CsrMatrix,
    sym: *const SymbolicCholesky,
) !NumericCholesky {
    const n = a.n;
    if (n != sym.n) return SparseError.DimensionMismatch;

    const nnz_l = sym.row_ptr[n];
    const values = try gpa.alloc(f64, nnz_l);
    errdefer gpa.free(values);
    @memset(values, 0.0);

    const w = try gpa.alloc(f64, n);
    defer gpa.free(w);
    @memset(w, 0.0);

    for (0..n) |k| {
        // Scatter row k of A into dense workspace w
        for (a.row_ptr[k]..a.row_ptr[k + 1]) |idx| {
            w[a.col_idx[idx]] = a.values[idx];
        }

        const start_k = sym.row_ptr[k];
        const end_k = sym.row_ptr[k + 1];
        var dot_sum: f64 = 0.0;

        // Forward solve over nonzero columns j < k in row k of L
        for (start_k..end_k - 1) |idx_k| {
            const j = sym.col_idx[idx_k];
            var sum = w[j];
            w[j] = 0.0;

            const start_j = sym.row_ptr[j];
            const end_j = sym.row_ptr[j + 1];
            for (start_j..end_j - 1) |idx_j| {
                const p = sym.col_idx[idx_j];
                sum -= values[idx_j] * w[p];
            }

            const l_jj = values[end_j - 1];
            const l_kj = sum / l_jj;
            values[idx_k] = l_kj;
            w[j] = l_kj;
            dot_sum += l_kj * l_kj;
        }

        const diag_val = w[k] - dot_sum;
        w[k] = 0.0;

        // Clear workspace for row k
        for (start_k..end_k - 1) |idx_k| {
            w[sym.col_idx[idx_k]] = 0.0;
        }

        if (diag_val <= 0.0 or !std.math.isFinite(diag_val)) {
            return SparseError.NotPositiveDefinite;
        }
        values[end_k - 1] = @sqrt(diag_val);
    }

    return .{
        .n = n,
        .row_ptr = sym.row_ptr,
        .col_idx = sym.col_idx,
        .values = values,
    };
}

// ============================================================================
// Tests
// ============================================================================

test "CsrMatrix construction and SpMV" {
    const gpa = std.testing.allocator;
    const rows = [_]usize{ 0, 1, 1, 2, 2 };
    const cols = [_]usize{ 0, 0, 1, 1, 2 };
    const vals = [_]f64{ 4.0, 1.0, 5.0, 2.0, 6.0 };

    var mat = try CsrMatrix.initFromTriplets(gpa, 3, &rows, &cols, &vals);
    defer mat.deinit(gpa);

    const x = [_]f64{ 1.0, 2.0, 3.0 };
    var y = [_]f64{ 0.0, 0.0, 0.0 };
    try mat.spmv(&x, &y);

    // A = [[4, 1, 0], [1, 5, 2], [0, 2, 6]]
    try std.testing.expectApproxEqAbs(6.0, y[0], 1e-12);
    try std.testing.expectApproxEqAbs(17.0, y[1], 1e-12);
    try std.testing.expectApproxEqAbs(22.0, y[2], 1e-12);
}

test "Elimination tree on tridiagonal chain" {
    const gpa = std.testing.allocator;
    const rows = [_]usize{ 0, 1, 1, 2, 2, 3, 3 };
    const cols = [_]usize{ 0, 0, 1, 1, 2, 2, 3 };
    const vals = [_]f64{ 2.0, -1.0, 2.0, -1.0, 2.0, -1.0, 2.0 };

    var mat = try CsrMatrix.initFromTriplets(gpa, 4, &rows, &cols, &vals);
    defer mat.deinit(gpa);

    var sym = try analyzeSymbolic(gpa, &mat);
    defer sym.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), sym.parent[0]);
    try std.testing.expectEqual(@as(usize, 2), sym.parent[1]);
    try std.testing.expectEqual(@as(usize, 3), sym.parent[2]);
    try std.testing.expectEqual(@as(usize, 4), sym.parent[3]);
    try std.testing.expectEqual(@as(usize, 1), sym.num_supernodes);
}

test "Symbolic fill-in on arrowhead matrix" {
    const gpa = std.testing.allocator;
    // Arrowhead: row 0 connected to all, plus diagonal
    // Lower triangle: (0,0), (1,0), (1,1), (2,0), (2,2), (3,0), (3,3)
    const rows = [_]usize{ 0, 1, 1, 2, 2, 3, 3 };
    const cols = [_]usize{ 0, 0, 1, 0, 2, 0, 3 };
    const vals = [_]f64{ 10.0, 1.0, 10.0, 1.0, 10.0, 1.0, 10.0 };

    var mat = try CsrMatrix.initFromTriplets(gpa, 4, &rows, &cols, &vals);
    defer mat.deinit(gpa);

    var sym = try analyzeSymbolic(gpa, &mat);
    defer sym.deinit(gpa);

    // Row 0 of A has col 0, so L[1,0], L[2,0], L[3,0] are nonzero -> full lower triangle fill-in!
    try std.testing.expectEqual(@as(usize, 10), sym.row_ptr[4]);
    try std.testing.expectEqual(@as(usize, 1), sym.row_ptr[1] - sym.row_ptr[0]);
    try std.testing.expectEqual(@as(usize, 2), sym.row_ptr[2] - sym.row_ptr[1]);
    try std.testing.expectEqual(@as(usize, 3), sym.row_ptr[3] - sym.row_ptr[2]);
    try std.testing.expectEqual(@as(usize, 4), sym.row_ptr[4] - sym.row_ptr[3]);
}

test "Numeric Cholesky factorization and solve on 4x4 SPD" {
    const gpa = std.testing.allocator;
    const rows = [_]usize{ 0, 1, 1, 2, 2, 3, 3, 3 };
    const cols = [_]usize{ 0, 0, 1, 1, 2, 0, 2, 3 };
    const vals = [_]f64{ 4.0, 1.0, 5.0, 1.0, 6.0, 0.5, 1.0, 7.0 };

    var mat = try CsrMatrix.initFromTriplets(gpa, 4, &rows, &cols, &vals);
    defer mat.deinit(gpa);

    var sym = try analyzeSymbolic(gpa, &mat);
    defer sym.deinit(gpa);

    var num = try factorizeNumeric(gpa, &mat, &sym);
    defer num.deinit(gpa);

    const b = [_]f64{ 1.0, 2.0, 3.0, 4.0 };
    var x = [_]f64{ 0.0, 0.0, 0.0, 0.0 };
    try num.solve(gpa, &b, &x);

    var ax = [_]f64{ 0.0, 0.0, 0.0, 0.0 };
    try mat.spmv(&x, &ax);

    for (0..4) |i| {
        try std.testing.expectApproxEqAbs(b[i], ax[i], 1e-12);
    }
}

test "Non-positive-definite matrix returns error" {
    const gpa = std.testing.allocator;
    const rows = [_]usize{ 0, 1, 1 };
    const cols = [_]usize{ 0, 0, 1 };
    const vals = [_]f64{ 1.0, 2.0, 1.0 }; // det = 1 - 4 = -3 < 0

    var mat = try CsrMatrix.initFromTriplets(gpa, 2, &rows, &cols, &vals);
    defer mat.deinit(gpa);

    var sym = try analyzeSymbolic(gpa, &mat);
    defer sym.deinit(gpa);

    const res = factorizeNumeric(gpa, &mat, &sym);
    try std.testing.expectError(SparseError.NotPositiveDefinite, res);

    // Also test zero diagonal
    mat.values[0] = 0.0;
    const res2 = factorizeNumeric(gpa, &mat, &sym);
    try std.testing.expectError(SparseError.NotPositiveDefinite, res2);

    // And negative diagonal
    mat.values[0] = -2.0;
    const res3 = factorizeNumeric(gpa, &mat, &sym);
    try std.testing.expectError(SparseError.NotPositiveDefinite, res3);
}

test "1D Poisson tridiagonal system N=20" {
    const gpa = std.testing.allocator;
    const n: usize = 20;
    var rows_list: std.ArrayList(usize) = .empty;
    defer rows_list.deinit(gpa);
    var cols_list: std.ArrayList(usize) = .empty;
    defer cols_list.deinit(gpa);
    var vals_list: std.ArrayList(f64) = .empty;
    defer vals_list.deinit(gpa);

    for (0..n) |i| {
        if (i > 0) {
            try rows_list.append(gpa, i);
            try cols_list.append(gpa, i - 1);
            try vals_list.append(gpa, -1.0);
        }
        try rows_list.append(gpa, i);
        try cols_list.append(gpa, i);
        try vals_list.append(gpa, 2.0);
    }

    var mat = try CsrMatrix.initFromTriplets(gpa, n, rows_list.items, cols_list.items, vals_list.items);
    defer mat.deinit(gpa);

    var sym = try analyzeSymbolic(gpa, &mat);
    defer sym.deinit(gpa);

    var num = try factorizeNumeric(gpa, &mat, &sym);
    defer num.deinit(gpa);

    const b = try gpa.alloc(f64, n);
    defer gpa.free(b);
    const x = try gpa.alloc(f64, n);
    defer gpa.free(x);
    const ax = try gpa.alloc(f64, n);
    defer gpa.free(ax);

    for (0..n) |i| {
        b[i] = @as(f64, @floatFromInt(i + 1));
    }

    try num.solve(gpa, b, x);
    try mat.spmv(x, ax);

    var max_err: f64 = 0.0;
    for (0..n) |i| {
        const err = @abs(ax[i] - b[i]);
        if (err > max_err) max_err = err;
    }
    try std.testing.expect(max_err < 1e-11);
    try std.testing.expectEqual(@as(usize, 2 * n - 1), sym.row_ptr[n]);
    try std.testing.expectEqual(@as(usize, 1), sym.num_supernodes);
}

test "Dimension mismatch and invalid CSR guards" {
    const gpa = std.testing.allocator;
    const rows = [_]usize{ 0, 5 };
    const cols = [_]usize{ 0, 0 };
    const vals = [_]f64{ 1.0, 1.0 };

    try std.testing.expectError(SparseError.InvalidCsrStructure, CsrMatrix.initFromTriplets(gpa, 2, &rows, &cols, &vals));

    const bad_vals = [_]f64{1.0};
    try std.testing.expectError(SparseError.DimensionMismatch, CsrMatrix.initFromTriplets(gpa, 2, &rows, &cols, &bad_vals));

    const ok_rows = [_]usize{0};
    const ok_cols = [_]usize{0};
    const ok_vals = [_]f64{4.0};
    var mat = try CsrMatrix.initFromTriplets(gpa, 1, &ok_rows, &ok_cols, &ok_vals);
    defer mat.deinit(gpa);

    const x2 = [_]f64{ 1.0, 2.0 };
    var y1 = [_]f64{0.0};
    try std.testing.expectError(SparseError.DimensionMismatch, mat.spmv(&x2, &y1));
}

test "Diagonal matrix has no fill-in and N supernodes" {
    const gpa = std.testing.allocator;
    const rows = [_]usize{ 0, 1, 2 };
    const cols = [_]usize{ 0, 1, 2 };
    const vals = [_]f64{ 4.0, 9.0, 16.0 };

    var mat = try CsrMatrix.initFromTriplets(gpa, 3, &rows, &cols, &vals);
    defer mat.deinit(gpa);

    var sym = try analyzeSymbolic(gpa, &mat);
    defer sym.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 3), sym.row_ptr[3]);
    try std.testing.expectEqual(@as(usize, 3), sym.num_supernodes);

    var num = try factorizeNumeric(gpa, &mat, &sym);
    defer num.deinit(gpa);

    try std.testing.expectApproxEqAbs(2.0, num.values[0], 1e-12);
    try std.testing.expectApproxEqAbs(3.0, num.values[1], 1e-12);
    try std.testing.expectApproxEqAbs(4.0, num.values[2], 1e-12);
}

test "Unsorted triplets and upper-triangle filtering" {
    const gpa = std.testing.allocator;
    // Include upper-triangle entries (0,2), (1,2) which must be ignored, and out-of-order row 2
    const rows = [_]usize{ 2, 0, 2, 1, 0, 1, 2, 1 };
    const cols = [_]usize{ 2, 0, 0, 1, 2, 0, 1, 2 };
    const vals = [_]f64{ 9.0, 4.0, 1.0, 5.0, 1.0, 1.0, 2.0, 2.0 };

    var mat = try CsrMatrix.initFromTriplets(gpa, 3, &rows, &cols, &vals);
    defer mat.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 6), mat.row_ptr[3]);
    try std.testing.expectEqual(@as(usize, 0), mat.col_idx[3]);
    try std.testing.expectEqual(@as(usize, 1), mat.col_idx[4]);
    try std.testing.expectEqual(@as(usize, 2), mat.col_idx[5]);
}

test "Disconnected two-component SPD system" {
    const gpa = std.testing.allocator;
    // Block 1: {0, 1}, Block 2: {2, 3}
    const rows = [_]usize{ 0, 1, 1, 2, 3, 3 };
    const cols = [_]usize{ 0, 0, 1, 2, 2, 3 };
    const vals = [_]f64{ 4.0, 1.0, 4.0, 5.0, 2.0, 5.0 };

    var mat = try CsrMatrix.initFromTriplets(gpa, 4, &rows, &cols, &vals);
    defer mat.deinit(gpa);

    var sym = try analyzeSymbolic(gpa, &mat);
    defer sym.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 4), sym.parent[1]);
    try std.testing.expectEqual(@as(usize, 4), sym.parent[3]);
    try std.testing.expectEqual(@as(usize, 2), sym.num_supernodes);

    var num = try factorizeNumeric(gpa, &mat, &sym);
    defer num.deinit(gpa);

    const b = [_]f64{ 5.0, 5.0, 7.0, 7.0 };
    var x = [_]f64{ 0.0, 0.0, 0.0, 0.0 };
    try num.solve(gpa, &b, &x);
    for (x) |xi| {
        try std.testing.expectApproxEqAbs(1.0, xi, 1e-12);
    }
}

test "Factorize and solve dimension mismatch guards" {
    const gpa = std.testing.allocator;
    const rows = [_]usize{ 0, 1 };
    const cols = [_]usize{ 0, 1 };
    const vals = [_]f64{ 4.0, 4.0 };

    var mat = try CsrMatrix.initFromTriplets(gpa, 2, &rows, &cols, &vals);
    defer mat.deinit(gpa);

    var sym = try analyzeSymbolic(gpa, &mat);
    defer sym.deinit(gpa);

    var num = try factorizeNumeric(gpa, &mat, &sym);
    defer num.deinit(gpa);

    const b1 = [_]f64{1.0};
    var x2 = [_]f64{ 0.0, 0.0 };
    try std.testing.expectError(SparseError.DimensionMismatch, num.solve(gpa, &b1, &x2));

    const b2 = [_]f64{ 1.0, 1.0 };
    var x1 = [_]f64{0.0};
    try std.testing.expectError(SparseError.DimensionMismatch, num.solve(gpa, &b2, &x1));

    sym.n = 3;
    try std.testing.expectError(SparseError.DimensionMismatch, factorizeNumeric(gpa, &mat, &sym));
    sym.n = 2;
}
