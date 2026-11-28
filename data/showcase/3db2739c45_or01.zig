//! TOPIC: [compilers and languages] APL / BQN rank-polymorphic array combinator interpreter

const std = @import("std");

/// Rank-polymorphic array: shape (leading axes) + row-major flat data.
pub const Arr = struct {
    shape: []const usize,
    data: []const f64,

    pub fn rank(self: Arr) usize {
        return self.shape.len;
    }

    pub fn size(self: Arr) usize {
        var s: usize = 1;
        for (self.shape) |d| s *= d;
        return s;
    }

    /// Row-major index: idx[i] ranges over shape[i].
    pub fn at(self: Arr, idx: []const usize) f64 {
        var off: usize = 0;
        var i: usize = 0;
        while (i < self.shape.len) {
            off = off * self.shape[i] + idx[i];
            i += 1;
        }
        return self.data[off];
    }
};

pub fn reshape(shape: []const usize, data: []const f64) Arr {
    return Arr{ .shape = shape, .data = data };
}

/// Rank-0 combinator: apply scalar f to every cell (element-wise map).
pub fn map1(f: fn (f64) f64, a: Arr, out: []f64) void {
    var i: usize = 0;
    while (i < a.size()) {
        out[i] = f(a.data[i]);
        i += 1;
    }
}

/// Leading-axis agreement binary combinator.
/// Shapes must match exactly, or one side is a rank-0 scalar (size 1).
/// Returns false on shape conflict.
pub fn map2(f: fn (f64, f64) f64, a: Arr, b: Arr, out: []f64) bool {
    if (a.size() != b.size() and a.rank() != 0 and b.rank() != 0) return false;
    var i: usize = 0;
    while (i < out.len) {
        const x = if (a.size() == 1) a.data[0] else a.data[i];
        const y = if (b.size() == 1) b.data[0] else b.data[i];
        out[i] = f(x, y);
        i += 1;
    }
    return true;
}

/// Outer product: result shape = a.shape ++ b.shape.
/// Returns result rank; writes shape prefix into shape_out and flat data into data_out.
pub fn outer(f: fn (f64, f64) f64, a: Arr, b: Arr, shape_out: []usize, data_out: []f64) usize {
    var r: usize = 0;
    while (r < a.shape.len) {
        shape_out[r] = a.shape[r];
        r += 1;
    }
    var s: usize = 0;
    while (s < b.shape.len) {
        shape_out[r + s] = b.shape[s];
        s += 1;
    }
    var ai: usize = 0;
    while (ai < a.size()) {
        var bi: usize = 0;
        while (bi < b.size()) {
            data_out[ai * b.size() + bi] = f(a.data[ai], b.data[bi]);
            bi += 1;
        }
        ai += 1;
    }
    return r + s;
}

/// Scan along leading axis: out[0] = a[0]; out[i] = f(out[i-1], a[i]).
pub fn scan1(f: fn (f64, f64) f64, a: Arr, out: []f64) void {
    if (a.size() == 0) return;
    out[0] = a.data[0];
    var i: usize = 1;
    while (i < a.size()) {
        out[i] = f(out[i - 1], a.data[i]);
        i += 1;
    }
}

fn add(a: f64, b: f64) f64 {
    return a + b;
}
fn mul(a: f64, b: f64) f64 {
    return a * b;
}
fn neg(x: f64) f64 {
    return -x;
}

test "reshape rank and size" {
    const data = [_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    const shape = [_]usize{ 2, 3 };
    const a = reshape(&shape, &data);
    try std.testing.expectEqual(a.rank(), 2);
    try std.testing.expectEqual(a.size(), 6);
    try std.testing.expectApproxEqAbs(a.at(&[_]usize{ 1, 2 }), 6.0, 1e-9);
}

test "map1 negate elementwise" {
    const data = [_]f64{ 1.0, -2.0, 3.0 };
    const shape = [_]usize{3};
    const a = reshape(&shape, &data);
    var out = [_]f64{ 0.0, 0.0, 0.0 };
    map1(neg, a, &out);
    try std.testing.expectApproxEqAbs(out[0], -1.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[1], 2.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[2], -3.0, 1e-9);
}

test "map2 same shape add" {
    const a = reshape(&[_]usize{2}, &[_]f64{ 1.0, 2.0 });
    const b = reshape(&[_]usize{2}, &[_]f64{ 10.0, 20.0 });
    var out = [_]f64{ 0.0, 0.0 };
    try std.testing.expect(map2(add, a, b, &out));
    try std.testing.expectApproxEqAbs(out[0], 11.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[1], 22.0, 1e-9);
}

test "map2 scalar broadcast" {
    const a = reshape(&[_]usize{3}, &[_]f64{ 1.0, 2.0, 3.0 });
    const b = reshape(&[_]usize{}, &[_]f64{100.0});
    var out = [_]f64{ 0.0, 0.0, 0.0 };
    try std.testing.expect(map2(mul, a, b, &out));
    try std.testing.expectApproxEqAbs(out[0], 100.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[1], 200.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[2], 300.0, 1e-9);
}

test "map2 shape mismatch rejected" {
    const a = reshape(&[_]usize{2}, &[_]f64{ 1.0, 2.0 });
    const b = reshape(&[_]usize{3}, &[_]f64{ 1.0, 2.0, 3.0 });
    var out = [_]f64{ 0.0, 0.0, 0.0 };
    try std.testing.expect(!map2(add, a, b, &out));
}

test "outer product shape and values" {
    const a = reshape(&[_]usize{2}, &[_]f64{ 1.0, 2.0 });
    const b = reshape(&[_]usize{3}, &[_]f64{ 10.0, 20.0, 30.0 });
    var shape_out = [_]usize{ 0, 0, 0, 0 };
    var out = [_]f64{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const rank = outer(mul, a, b, &shape_out, &out);
    try std.testing.expectEqual(rank, 2);
    try std.testing.expectEqual(shape_out[0], 2);
    try std.testing.expectEqual(shape_out[1], 3);
    try std.testing.expectApproxEqAbs(out[0], 10.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[1], 20.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[2], 30.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[3], 20.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[4], 40.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[5], 60.0, 1e-9);
}

test "scan1 additive prefix" {
    const a = reshape(&[_]usize{5}, &[_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0 });
    var out = [_]f64{ 0.0, 0.0, 0.0, 0.0, 0.0 };
    scan1(add, a, &out);
    try std.testing.expectApproxEqAbs(out[0], 1.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[1], 3.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[2], 6.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[3], 10.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[4], 15.0, 1e-9);
}

test "scan1 multiplicative prefix" {
    const a = reshape(&[_]usize{4}, &[_]f64{ 1.0, 2.0, 3.0, 4.0 });
    var out = [_]f64{ 0.0, 0.0, 0.0, 0.0 };
    scan1(mul, a, &out);
    try std.testing.expectApproxEqAbs(out[0], 1.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[1], 2.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[2], 6.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[3], 24.0, 1e-9);
}

test "at row-major indexing" {
    const a = reshape(&[_]usize{ 2, 3 }, &[_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 });
    try std.testing.expectApproxEqAbs(a.at(&[_]usize{ 0, 0 }), 1.0, 1e-9);
    try std.testing.expectApproxEqAbs(a.at(&[_]usize{ 0, 2 }), 3.0, 1e-9);
    try std.testing.expectApproxEqAbs(a.at(&[_]usize{ 1, 0 }), 4.0, 1e-9);
    try std.testing.expectApproxEqAbs(a.at(&[_]usize{ 1, 2 }), 6.0, 1e-9);
}

test "scalar rank zero" {
    const s = reshape(&[_]usize{}, &[_]f64{42.0});
    try std.testing.expectEqual(s.rank(), 0);
    try std.testing.expectEqual(s.size(), 1);
    try std.testing.expectApproxEqAbs(s.at(&[_]usize{}), 42.0, 1e-9);
}

test "composed map then scan" {
    const a = reshape(&[_]usize{4}, &[_]f64{ 1.0, 2.0, 3.0, 4.0 });
    var tmp = [_]f64{ 0.0, 0.0, 0.0, 0.0 };
    var out = [_]f64{ 0.0, 0.0, 0.0, 0.0 };
    map1(neg, a, &tmp);
    scan1(add, reshape(&[_]usize{4}, &tmp), &out);
    try std.testing.expectApproxEqAbs(out[0], -1.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[1], -3.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[2], -6.0, 1e-9);
    try std.testing.expectApproxEqAbs(out[3], -10.0, 1e-9);
}
