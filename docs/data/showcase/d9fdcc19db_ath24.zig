//! TOPIC: [tensors and linear algebra] strided N-dimensional tensor view with reshape, transpose and slice

const std = @import("std");

pub const MAX_DIMS: usize = 8;

pub const TensorError = error{
    TooManyDims,
    ShapeMismatch,
    IndexOutOfBounds,
    InvalidAxis,
    DuplicateAxis,
    NonContiguous,
    InvalidSlice,
    Overflow,
};

pub const TensorView = struct {
    data: []f64,
    offset: usize,
    ndim: usize,
    shape: [MAX_DIMS]usize,
    strides: [MAX_DIMS]isize,

    pub fn initContiguous(data: []f64, shape_in: []const usize) TensorError!TensorView {
        if (shape_in.len == 0 or shape_in.len > MAX_DIMS) return TensorError.ShapeMismatch;
        var tv = TensorView{
            .data = data,
            .offset = 0,
            .ndim = shape_in.len,
            .shape = undefined,
            .strides = undefined,
        };
        @memset(&tv.shape, 0);
        @memset(&tv.strides, 0);
        var total: usize = 1;
        var i: usize = 0;
        while (i < tv.ndim) : (i += 1) {
            if (shape_in[i] == 0) return TensorError.ShapeMismatch;
            tv.shape[i] = shape_in[i];
            total = std.math.mul(usize, total, shape_in[i]) catch return TensorError.Overflow;
        }
        if (total > data.len) return TensorError.ShapeMismatch;
        computeContiguousStrides(&tv);
        return tv;
    }

    pub fn computeContiguousStrides(self: *TensorView) void {
        var stride: isize = 1;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            self.strides[i] = stride;
            stride *= @as(isize, @intCast(self.shape[i]));
        }
    }

    pub fn numel(self: TensorView) usize {
        var total: usize = 1;
        var i: usize = 0;
        while (i < self.ndim) : (i += 1) total *= self.shape[i];
        return total;
    }

    pub fn dims(self: *const TensorView) []const usize {
        return self.shape[0..self.ndim];
    }

    pub fn strideSlice(self: *const TensorView) []const isize {
        return self.strides[0..self.ndim];
    }

    pub fn isContiguous(self: TensorView) bool {
        var expected: isize = 1;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            if (self.strides[i] != expected) return false;
            expected *= @as(isize, @intCast(self.shape[i]));
        }
        return true;
    }

    pub fn physicalIndex(self: TensorView, idx: []const usize) TensorError!usize {
        if (idx.len != self.ndim) return TensorError.ShapeMismatch;
        var off: isize = @intCast(self.offset);
        var i: usize = 0;
        while (i < self.ndim) : (i += 1) {
            if (idx[i] >= self.shape[i]) return TensorError.IndexOutOfBounds;
            off += @as(isize, @intCast(idx[i])) * self.strides[i];
        }
        if (off < 0) return TensorError.IndexOutOfBounds;
        const uoff: usize = @intCast(off);
        if (uoff >= self.data.len) return TensorError.IndexOutOfBounds;
        return uoff;
    }

    pub fn get(self: TensorView, idx: []const usize) TensorError!f64 {
        const p = try self.physicalIndex(idx);
        return self.data[p];
    }

    pub fn set(self: TensorView, idx: []const usize, value: f64) TensorError!void {
        const p = try self.physicalIndex(idx);
        self.data[p] = value;
    }

    pub fn reshape(self: TensorView, new_shape: []const usize) TensorError!TensorView {
        if (!self.isContiguous()) return TensorError.NonContiguous;
        if (new_shape.len == 0 or new_shape.len > MAX_DIMS) return TensorError.ShapeMismatch;
        var out = self;
        var total: usize = 1;
        var i: usize = 0;
        while (i < new_shape.len) : (i += 1) {
            if (new_shape[i] == 0) return TensorError.ShapeMismatch;
            out.shape[i] = new_shape[i];
            total = std.math.mul(usize, total, new_shape[i]) catch return TensorError.Overflow;
        }
        while (i < MAX_DIMS) : (i += 1) {
            out.shape[i] = 0;
            out.strides[i] = 0;
        }
        if (total != self.numel()) return TensorError.ShapeMismatch;
        out.ndim = new_shape.len;
        computeContiguousStrides(&out);
        return out;
    }

    pub fn transpose(self: TensorView, axes: []const usize) TensorError!TensorView {
        if (axes.len != self.ndim) return TensorError.ShapeMismatch;
        var used: [MAX_DIMS]bool = undefined;
        @memset(&used, false);
        var out = self;
        var i: usize = 0;
        while (i < axes.len) : (i += 1) {
            const ax = axes[i];
            if (ax >= self.ndim) return TensorError.InvalidAxis;
            if (used[ax]) return TensorError.DuplicateAxis;
            used[ax] = true;
            out.shape[i] = self.shape[ax];
            out.strides[i] = self.strides[ax];
        }
        while (i < MAX_DIMS) : (i += 1) {
            out.shape[i] = 0;
            out.strides[i] = 0;
        }
        out.ndim = self.ndim;
        return out;
    }

    pub fn sliceAxis(self: TensorView, axis: usize, start: usize, end: usize, step: usize) TensorError!TensorView {
        if (axis >= self.ndim) return TensorError.InvalidAxis;
        if (step == 0) return TensorError.InvalidSlice;
        if (start > end or end > self.shape[axis]) return TensorError.InvalidSlice;
        var out = self;
        const len = end - start;
        const new_len = if (len == 0) 0 else (len + step - 1) / step;
        if (new_len == 0) return TensorError.InvalidSlice;
        out.offset += start * @as(usize, @intCast(self.strides[axis]));
        out.shape[axis] = new_len;
        out.strides[axis] = self.strides[axis] * @as(isize, @intCast(step));
        return out;
    }

    pub fn materialize(self: TensorView, out_buf: []f64) TensorError!void {
        if (out_buf.len < self.numel()) return TensorError.ShapeMismatch;
        var idx: [MAX_DIMS]usize = undefined;
        @memset(&idx, 0);
        const n = self.numel();
        var flat: usize = 0;
        while (flat < n) : (flat += 1) {
            out_buf[flat] = try self.get(idx[0..self.ndim]);
            var axis: usize = self.ndim;
            while (axis > 0) {
                axis -= 1;
                idx[axis] += 1;
                if (idx[axis] < self.shape[axis]) break;
                idx[axis] = 0;
            }
        }
    }
};

pub fn dot(a: []const f64, b: []const f64) TensorError!f64 {
    if (a.len != b.len) return TensorError.ShapeMismatch;
    var sum: f64 = 0.0;
    for (a, b) |x, y| sum += x * y;
    return sum;
}

test "contiguous init and indexing" {
    var data = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const t = try TensorView.initContiguous(&data, &[_]usize{ 2, 3 });
    try std.testing.expectEqual(@as(usize, 2), t.ndim);
    try std.testing.expectEqual(@as(usize, 6), t.numel());
    try std.testing.expect(t.isContiguous());
    try std.testing.expectEqual(@as(isize, 3), t.strides[0]);
    try std.testing.expectEqual(@as(isize, 1), t.strides[1]);
    try std.testing.expectEqual(@as(f64, 1.0), try t.get(&[_]usize{ 0, 0 }));
    try std.testing.expectEqual(@as(f64, 6.0), try t.get(&[_]usize{ 1, 2 }));
}

test "set updates backing storage" {
    var data = [_]f64{ 0, 0, 0, 0 };
    const t = try TensorView.initContiguous(&data, &[_]usize{ 2, 2 });
    try t.set(&[_]usize{ 1, 0 }, 7.5);
    try std.testing.expectEqual(@as(f64, 7.5), data[2]);
    try std.testing.expectEqual(@as(f64, 7.5), try t.get(&[_]usize{ 1, 0 }));
}

test "reshape contiguous preserves values" {
    var data = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const t = try TensorView.initContiguous(&data, &[_]usize{ 2, 3 });
    const r = try t.reshape(&[_]usize{ 3, 2 });
    try std.testing.expect(r.isContiguous());
    try std.testing.expectEqual(@as(usize, 3), r.shape[0]);
    try std.testing.expectEqual(@as(usize, 2), r.shape[1]);
    try std.testing.expectEqual(@as(f64, 4.0), try r.get(&[_]usize{ 1, 1 }));
    try std.testing.expectEqual(@as(f64, 6.0), try r.get(&[_]usize{ 2, 1 }));
}

test "reshape rejects noncontiguous and mismatched size" {
    var data = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const t = try TensorView.initContiguous(&data, &[_]usize{ 2, 3 });
    const tr = try t.transpose(&[_]usize{ 1, 0 });
    try std.testing.expectError(TensorError.NonContiguous, tr.reshape(&[_]usize{ 6, 1 }));
    try std.testing.expectError(TensorError.ShapeMismatch, t.reshape(&[_]usize{ 4, 2 }));
}

test "transpose swaps shape and strides" {
    var data = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const t = try TensorView.initContiguous(&data, &[_]usize{ 2, 3 });
    const tr = try t.transpose(&[_]usize{ 1, 0 });
    try std.testing.expectEqual(@as(usize, 3), tr.shape[0]);
    try std.testing.expectEqual(@as(usize, 2), tr.shape[1]);
    try std.testing.expectEqual(@as(isize, 1), tr.strides[0]);
    try std.testing.expectEqual(@as(isize, 3), tr.strides[1]);
    try std.testing.expect(!tr.isContiguous());
    try std.testing.expectEqual(try t.get(&[_]usize{ 0, 2 }), try tr.get(&[_]usize{ 2, 0 }));
    try std.testing.expectEqual(try t.get(&[_]usize{ 1, 1 }), try tr.get(&[_]usize{ 1, 1 }));
}

test "transpose errors on invalid or duplicate axes" {
    var data = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const t = try TensorView.initContiguous(&data, &[_]usize{ 2, 3 });
    try std.testing.expectError(TensorError.InvalidAxis, t.transpose(&[_]usize{ 2, 0 }));
    try std.testing.expectError(TensorError.DuplicateAxis, t.transpose(&[_]usize{ 0, 0 }));
    try std.testing.expectError(TensorError.ShapeMismatch, t.transpose(&[_]usize{0}));
}

test "slice axis basic and stepped" {
    var data = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const t = try TensorView.initContiguous(&data, &[_]usize{ 3, 4 });
    const s = try t.sliceAxis(1, 1, 4, 1);
    try std.testing.expectEqual(@as(usize, 3), s.shape[0]);
    try std.testing.expectEqual(@as(usize, 3), s.shape[1]);
    try std.testing.expectEqual(@as(f64, 2.0), try s.get(&[_]usize{ 0, 0 }));
    try std.testing.expectEqual(@as(f64, 7.0), try s.get(&[_]usize{ 1, 1 }));
    const step = try t.sliceAxis(1, 0, 4, 2);
    try std.testing.expectEqual(@as(usize, 2), step.shape[1]);
    try std.testing.expectEqual(@as(isize, 2), step.strides[1]);
    try std.testing.expectEqual(@as(f64, 1.0), try step.get(&[_]usize{ 0, 0 }));
    try std.testing.expectEqual(@as(f64, 3.0), try step.get(&[_]usize{ 0, 1 }));
}

test "slice errors and bounds" {
    var data = [_]f64{ 1, 2, 3, 4 };
    const t = try TensorView.initContiguous(&data, &[_]usize{ 2, 2 });
    try std.testing.expectError(TensorError.InvalidAxis, t.sliceAxis(2, 0, 1, 1));
    try std.testing.expectError(TensorError.InvalidSlice, t.sliceAxis(0, 1, 1, 1));
    try std.testing.expectError(TensorError.InvalidSlice, t.sliceAxis(0, 0, 2, 0));
    try std.testing.expectError(TensorError.IndexOutOfBounds, t.get(&[_]usize{ 2, 0 }));
    try std.testing.expectError(TensorError.ShapeMismatch, t.get(&[_]usize{0}));
}

test "materialize copies in logical order" {
    var data = [_]f64{ 1, 2, 3, 4, 5, 6 };
    const t = try TensorView.initContiguous(&data, &[_]usize{ 2, 3 });
    const tr = try t.transpose(&[_]usize{ 1, 0 });
    var out: [6]f64 = undefined;
    try tr.materialize(&out);
    try std.testing.expectEqualSlices(f64, &[_]f64{ 1, 4, 2, 5, 3, 6 }, &out);
    try std.testing.expectEqual(@as(f64, 1.0), out[0]);
    try std.testing.expectEqual(@as(f64, 6.0), out[5]);
}

test "dot and init validation" {
    try std.testing.expectEqual(@as(f64, 32.0), try dot(&[_]f64{ 1, 2, 3 }, &[_]f64{ 4, 5, 6 }));
    try std.testing.expectError(TensorError.ShapeMismatch, dot(&[_]f64{ 1, 2 }, &[_]f64{1}));
    var data = [_]f64{ 1, 2, 3, 4 };
    try std.testing.expectError(TensorError.ShapeMismatch, TensorView.initContiguous(&data, &[_]usize{}));
    try std.testing.expectError(TensorError.ShapeMismatch, TensorView.initContiguous(&data, &[_]usize{ 3, 2 }));
    try std.testing.expectError(TensorError.ShapeMismatch, TensorView.initContiguous(&data, &[_]usize{ 2, 0 }));
}
