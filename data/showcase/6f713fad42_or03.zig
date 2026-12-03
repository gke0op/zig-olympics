//! TOPIC: [probabilistic and bayesian] Kalman-Sinkhorn Optimal Transport Regularized Plan & Wasserstein Barycenter Solver
//! TOPIC: information and coding theory RAID-Z Triple-Parity GF(256) Reconstruction
const std = @import("std");

pub const Error = error{ TooManyFailures, InvalidDiskCount, LengthMismatch, SingularMatrix };

pub fn gfAdd(a: u8, b: u8) u8 {
    return a ^ b;
}

pub fn gfMul(a: u8, b: u8) u8 {
    var x: u16 = a;
    var y: u16 = b;
    var p: u16 = 0;
    while (y != 0) : (y >>= 1) {
        if ((y & 1) != 0) p ^= x;
        x <<= 1;
        if ((x & 0x100) != 0) x ^= 0x11d;
    }
    return @intCast(p & 0xff);
}

pub fn gfPow(a: u8, e: u16) u8 {
    var result: u8 = 1;
    var base: u8 = a;
    var exp: u16 = e;
    while (exp != 0) : (exp >>= 1) {
        if ((exp & 1) != 0) result = gfMul(result, base);
        base = gfMul(base, base);
    }
    return result;
}

pub fn gfInv(a: u8) u8 {
    if (a == 0) return 0;
    return gfPow(a, 254);
}

pub fn gfDiv(a: u8, b: u8) u8 {
    return gfMul(a, gfInv(b));
}

fn rowCoeff(row: u8, i: usize) u8 {
    const xi: u8 = @truncate(i + 1);
    return switch (row) {
        0 => 1,
        1 => xi,
        else => gfMul(xi, xi),
    };
}

fn gfSolve(a: *[3][3]u8, rhs: *[3]u8, n: usize, out: *[3]u8) Error!void {
    var m = a.*;
    var b = rhs.*;
    var col: usize = 0;
    while (col < n) : (col += 1) {
        var piv: ?usize = null;
        var r: usize = col;
        while (r < n) : (r += 1) {
            if (m[r][col] != 0) {
                piv = r;
                break;
            }
        }
        const p = piv orelse return Error.SingularMatrix;
        if (p != col) {
            const tr = m[col];
            m[col] = m[p];
            m[p] = tr;
            const tb = b[col];
            b[col] = b[p];
            b[p] = tb;
        }
        const inv = gfInv(m[col][col]);
        var c: usize = col;
        while (c < n) : (c += 1) m[col][c] = gfMul(m[col][c], inv);
        b[col] = gfMul(b[col], inv);
        var r2: usize = 0;
        while (r2 < n) : (r2 += 1) {
            if (r2 != col and m[r2][col] != 0) {
                const factor = m[r2][col];
                var c2: usize = col;
                while (c2 < n) : (c2 += 1) m[r2][c2] ^= gfMul(factor, m[col][c2]);
                b[r2] ^= gfMul(factor, b[col]);
            }
        }
    }
    out.* = .{ 0, 0, 0 };
    var i: usize = 0;
    while (i < n) : (i += 1) out[i] = b[i];
}

pub const RaidZ3 = struct {
    data_disks: usize,

    pub fn init(data_disks: usize) Error!RaidZ3 {
        if (data_disks == 0 or data_disks > 256) return Error.InvalidDiskCount;
        return .{ .data_disks = data_disks };
    }

    pub fn parity(self: RaidZ3, data: []const []const u8, out: *[3][]u8) Error!void {
        const n = data.len;
        if (n != self.data_disks) return Error.InvalidDiskCount;
        const len = data[0].len;
        for (data) |d| if (d.len != len) return Error.LengthMismatch;
        for (out.*) |o| if (o.len != len) return Error.LengthMismatch;
        @memset(out[0], 0);
        @memset(out[1], 0);
        @memset(out[2], 0);
        for (data, 0..) |d, i| {
            const xi: u8 = @truncate(i + 1);
            const x2 = gfMul(xi, xi);
            for (d, 0..) |b, j| {
                out[0][j] ^= b;
                out[1][j] = gfAdd(out[1][j], gfMul(xi, b));
                out[2][j] = gfAdd(out[2][j], gfMul(x2, b));
            }
        }
    }

    pub fn repair(self: RaidZ3, disks: []const ?[]const u8, out: [][]u8) Error!void {
        const total = self.data_disks + 3;
        if (disks.len != total) return Error.InvalidDiskCount;
        var len: ?usize = null;
        for (disks) |d| {
            if (d) |s| {
                if (len) |l| {
                    if (l != s.len) return Error.LengthMismatch;
                } else len = s.len;
            }
        }
        const block_len = len orelse return Error.LengthMismatch;
        var miss: [3]usize = undefined;
        var miss_count: usize = 0;
        var md: [3]usize = undefined;
        var md_count: usize = 0;
        for (disks, 0..) |d, i| {
            if (d == null) {
                if (miss_count >= 3) return Error.TooManyFailures;
                miss[miss_count] = i;
                miss_count += 1;
                if (i < self.data_disks) {
                    md[md_count] = i;
                    md_count += 1;
                }
            }
        }
        if (out.len != miss_count) return Error.LengthMismatch;
        for (out) |o| if (o.len != block_len) return Error.LengthMismatch;
        if (miss_count == 0) return;
        var rows: [3]u8 = undefined;
        var row_count: usize = 0;
        var pr: u8 = 0;
        while (pr < 3) : (pr += 1) {
            if (disks[self.data_disks + pr] != null) {
                rows[row_count] = pr;
                row_count += 1;
            }
        }
        if (row_count < md_count) return Error.TooManyFailures;
        for (0..block_len) |pos| {
            var md_val: [3]u8 = undefined;
            if (md_count > 0) {
                var a: [3][3]u8 = undefined;
                var rhs: [3]u8 = undefined;
                var r: usize = 0;
                while (r < md_count) : (r += 1) {
                    const row = rows[r];
                    var acc: u8 = 0;
                    for (0..self.data_disks) |i| {
                        if (disks[i]) |s| acc ^= gfMul(rowCoeff(row, i), s[pos]);
                    }
                    rhs[r] = disks[self.data_disks + row].?[pos] ^ acc;
                    var c: usize = 0;
                    while (c < md_count) : (c += 1) a[r][c] = rowCoeff(row, md[c]);
                }
                try gfSolve(&a, &rhs, md_count, &md_val);
            }
            var p: u8 = 0;
            var q: u8 = 0;
            var rr: u8 = 0;
            for (0..self.data_disks) |i| {
                var b: u8 = undefined;
                if (disks[i]) |s| {
                    b = s[pos];
                } else {
                    var found: usize = 0;
                    while (found < md_count and md[found] != i) : (found += 1) {}
                    b = md_val[found];
                }
                const xi: u8 = @truncate(i + 1);
                p ^= b;
                q ^= gfMul(xi, b);
                rr ^= gfMul(gfMul(xi, xi), b);
            }
            var oi: usize = 0;
            while (oi < miss_count) : (oi += 1) {
                const disk = miss[oi];
                if (disk < self.data_disks) {
                    var found: usize = 0;
                    while (found < md_count and md[found] != disk) : (found += 1) {}
                    out[oi][pos] = md_val[found];
                } else {
                    const which = disk - self.data_disks;
                    out[oi][pos] = if (which == 0) p else if (which == 1) q else rr;
                }
            }
        }
    }
};

fn patterned(gpa: std.mem.Allocator, k: usize, len: usize, seed: u8) ![][]const u8 {
    const data = try gpa.alloc([]const u8, k);
    var i: usize = 0;
    errdefer {
        for (data[0..i]) |s| gpa.free(s);
        gpa.free(data);
    }
    while (i < k) : (i += 1) {
        const s = try gpa.alloc(u8, len);
        for (s, 0..) |*b, j| b.* = @as(u8, @truncate(i * 131 + j * 17 + @as(usize, seed)));
        data[i] = s;
    }
    return data;
}

fn freeData(gpa: std.mem.Allocator, data: [][]const u8) void {
    for (data) |s| gpa.free(s);
    gpa.free(data);
}

test "gf256 field axioms powers and inverses" {
    const gpa = std.testing.allocator;
    const keep = try gpa.alloc(u8, 1);
    defer gpa.free(keep);
    try std.testing.expectEqual(@as(u8, 4), gfMul(2, 2));
    try std.testing.expectEqual(@as(u8, 0x1d), gfMul(0x80, 2));
    try std.testing.expectEqual(@as(u8, 1), gfMul(0x53, gfInv(0x53)));
    try std.testing.expectEqual(@as(u8, 1), gfPow(0x53, 0));
    try std.testing.expect(gfMul(0x57, 0x83) == gfMul(0x83, 0x57));
}

test "parity symbols match hand computed vandermonde" {
    const gpa = std.testing.allocator;
    const keep = try gpa.alloc(u8, 1);
    defer gpa.free(keep);
    const d0 = [_]u8{0x01};
    const d1 = [_]u8{0x02};
    const d2 = [_]u8{0x04};
    const data = [_][]const u8{ &d0, &d1, &d2 };
    var o0 = [_]u8{0};
    var o1 = [_]u8{0};
    var o2 = [_]u8{0};
    var out = [_][]u8{ &o0, &o1, &o2 };
    const raid = try RaidZ3.init(3);
    try raid.parity(data[0..], &out);
    try std.testing.expectEqual(@as(u8, 0x07), o0[0]);
    try std.testing.expectEqual(@as(u8, 0x09), o1[0]);
    try std.testing.expectEqual(@as(u8, 0x1d), o2[0]);
}

test "repair with no missing disks is a no-op" {
    const gpa = std.testing.allocator;
    const data = try patterned(gpa, 4, 16, 7);
    defer freeData(gpa, data);
    const len = data[0].len;
    const p0 = try gpa.alloc(u8, len);
    const p1 = try gpa.alloc(u8, len);
    const p2 = try gpa.alloc(u8, len);
    defer {
        gpa.free(p0);
        gpa.free(p1);
        gpa.free(p2);
    }
    var parity = [_][]u8{ p0, p1, p2 };
    const raid = try RaidZ3.init(4);
    try raid.parity(data, &parity);
    var disks: [7]?[]const u8 = undefined;
    for (data, 0..) |s, i| disks[i] = s;
    for (parity, 0..) |s, i| disks[4 + i] = s;
    var out: [0][]u8 = .{};
    try raid.repair(disks[0..], out[0..]);
    try std.testing.expectEqual(@as(usize, 0), out.len);
    try std.testing.expectEqual(@as(u8, data[0][0] ^ data[1][0] ^ data[2][0] ^ data[3][0]), p0[0]);
    try std.testing.expect(p1[0] != p2[0] or data[1][0] == 0);
}

test "single data disk erasure reconstructs exactly" {
    const gpa = std.testing.allocator;
    const data = try patterned(gpa, 5, 32, 11);
    defer freeData(gpa, data);
    const len = data[0].len;
    const p0 = try gpa.alloc(u8, len);
    const p1 = try gpa.alloc(u8, len);
    const p2 = try gpa.alloc(u8, len);
    defer {
        gpa.free(p0);
        gpa.free(p1);
        gpa.free(p2);
    }
    var parity = [_][]u8{ p0, p1, p2 };
    const raid = try RaidZ3.init(5);
    try raid.parity(data, &parity);
    var disks: [8]?[]const u8 = undefined;
    for (data, 0..) |s, i| disks[i] = s;
    for (parity, 0..) |s, i| disks[5 + i] = s;
    disks[2] = null;
    const out_buf = try gpa.alloc(u8, len);
    defer gpa.free(out_buf);
    var out = [_][]u8{out_buf};
    try raid.repair(disks[0..], out[0..]);
    try std.testing.expectEqualSlices(u8, data[2], out_buf);
    try std.testing.expectEqual(len, out_buf.len);
    try std.testing.expectEqual(@as(u8, data[0][3] ^ data[1][3] ^ data[2][3] ^ data[3][3] ^ data[4][3]), p0[3]);
}

test "two data and one parity erasures reconstruct all" {
    const gpa = std.testing.allocator;
    const data = try patterned(gpa, 6, 24, 13);
    defer freeData(gpa, data);
    const len = data[0].len;
    const p0 = try gpa.alloc(u8, len);
    const p1 = try gpa.alloc(u8, len);
    const p2 = try gpa.alloc(u8, len);
    defer {
        gpa.free(p0);
        gpa.free(p1);
        gpa.free(p2);
    }
    var parity = [_][]u8{ p0, p1, p2 };
    const raid = try RaidZ3.init(6);
    try raid.parity(data, &parity);
    var disks: [9]?[]const u8 = undefined;
    for (data, 0..) |s, i| disks[i] = s;
    for (parity, 0..) |s, i| disks[6 + i] = s;
    disks[0] = null;
    disks[4] = null;
    disks[6] = null;
    const d0 = try gpa.alloc(u8, len);
    const d4 = try gpa.alloc(u8, len);
    const np = try gpa.alloc(u8, len);
    defer {
        gpa.free(d0);
        gpa.free(d4);
        gpa.free(np);
    }
    var out = [_][]u8{ d0, d4, np };
    try raid.repair(disks[0..], out[0..]);
    try std.testing.expectEqualSlices(u8, data[0], d0);
    try std.testing.expectEqualSlices(u8, data[4], d4);
    try std.testing.expectEqualSlices(u8, p0, np);
}

test "three data erasures reconstruct from surviving parity" {
    const gpa = std.testing.allocator;
    const data = try patterned(gpa, 7, 16, 17);
    defer freeData(gpa, data);
    const len = data[0].len;
    const p0 = try gpa.alloc(u8, len);
    const p1 = try gpa.alloc(u8, len);
    const p2 = try gpa.alloc(u8, len);
    defer {
        gpa.free(p0);
        gpa.free(p1);
        gpa.free(p2);
    }
    var parity = [_][]u8{ p0, p1, p2 };
    const raid = try RaidZ3.init(7);
    try raid.parity(data, &parity);
    var disks: [10]?[]const u8 = undefined;
    for (data, 0..) |s, i| disks[i] = s;
    for (parity, 0..) |s, i| disks[7 + i] = s;
    disks[1] = null;
    disks[3] = null;
    disks[5] = null;
    const r1 = try gpa.alloc(u8, len);
    const r3 = try gpa.alloc(u8, len);
    const r5 = try gpa.alloc(u8, len);
    defer {
        gpa.free(r1);
        gpa.free(r3);
        gpa.free(r5);
    }
    var out = [_][]u8{ r1, r3, r5 };
    try raid.repair(disks[0..], out[0..]);
    try std.testing.expectEqualSlices(u8, data[1], r1);
    try std.testing.expectEqualSlices(u8, data[3], r3);
    try std.testing.expectEqualSlices(u8, data[5], r5);
}

test "three parity erasures recompute from intact data" {
    const gpa = std.testing.allocator;
    const data = try patterned(gpa, 5, 20, 19);
    defer freeData(gpa, data);
    const len = data[0].len;
    const p0 = try gpa.alloc(u8, len);
    const p1 = try gpa.alloc(u8, len);
    const p2 = try gpa.alloc(u8, len);
    defer {
        gpa.free(p0);
        gpa.free(p1);
        gpa.free(p2);
    }
    var parity = [_][]u8{ p0, p1, p2 };
    const raid = try RaidZ3.init(5);
    try raid.parity(data, &parity);
    var disks: [8]?[]const u8 = undefined;
    for (data, 0..) |s, i| disks[i] = s;
    for (parity, 0..) |s, i| disks[5 + i] = s;
    disks[5] = null;
    disks[6] = null;
    disks[7] = null;
    const q0 = try gpa.alloc(u8, len);
    const q1 = try gpa.alloc(u8, len);
    const q2 = try gpa.alloc(u8, len);
    defer {
        gpa.free(q0);
        gpa.free(q1);
        gpa.free(q2);
    }
    var out = [_][]u8{ q0, q1, q2 };
    try raid.repair(disks[0..], out[0..]);
    try std.testing.expectEqualSlices(u8, p0, q0);
    try std.testing.expectEqualSlices(u8, p1, q1);
    try std.testing.expectEqualSlices(u8, p2, q2);
}

test "one data and two parity erasures reconstruct mixed set" {
    const gpa = std.testing.allocator;
    const data = try patterned(gpa, 6, 18, 23);
    defer freeData(gpa, data);
    const len = data[0].len;
    const p0 = try gpa.alloc(u8, len);
    const p1 = try gpa.alloc(u8, len);
    const p2 = try gpa.alloc(u8, len);
    defer {
        gpa.free(p0);
        gpa.free(p1);
        gpa.free(p2);
    }
    var parity = [_][]u8{ p0, p1, p2 };
    const raid = try RaidZ3.init(6);
    try raid.parity(data, &parity);
    var disks: [9]?[]const u8 = undefined;
    for (data, 0..) |s, i| disks[i] = s;
    for (parity, 0..) |s, i| disks[6 + i] = s;
    disks[2] = null;
    disks[7] = null;
    disks[8] = null;
    const rd = try gpa.alloc(u8, len);
    const rq = try gpa.alloc(u8, len);
    const rr = try gpa.alloc(u8, len);
    defer {
        gpa.free(rd);
        gpa.free(rq);
        gpa.free(rr);
    }
    var out = [_][]u8{ rd, rq, rr };
    try raid.repair(disks[0..], out[0..]);
    try std.testing.expectEqualSlices(u8, data[2], rd);
    try std.testing.expectEqualSlices(u8, p1, rq);
    try std.testing.expectEqualSlices(u8, p2, rr);
}

test "four failures are rejected as beyond triple parity" {
    const gpa = std.testing.allocator;
    const data = try patterned(gpa, 4, 8, 29);
    defer freeData(gpa, data);
    const len = data[0].len;
    const p0 = try gpa.alloc(u8, len);
    const p1 = try gpa.alloc(u8, len);
    const p2 = try gpa.alloc(u8, len);
    defer {
        gpa.free(p0);
        gpa.free(p1);
        gpa.free(p2);
    }
    var parity = [_][]u8{ p0, p1, p2 };
    const raid = try RaidZ3.init(4);
    try raid.parity(data, &parity);
    var disks: [7]?[]const u8 = undefined;
    for (data, 0..) |s, i| disks[i] = s;
    for (parity, 0..) |s, i| disks[4 + i] = s;
    disks[0] = null;
    disks[1] = null;
    disks[4] = null;
    disks[5] = null;
    var out: [0][]u8 = .{};
    try std.testing.expectError(Error.TooManyFailures, raid.repair(disks[0..], out[0..]));
    try std.testing.expectEqual(@as(usize, 7), disks.len);
    try std.testing.expect(disks[0] == null and disks[5] == null);
}

test "length mismatch and invalid disk counts are rejected" {
    const gpa = std.testing.allocator;
    const keep = try gpa.alloc(u8, 1);
    defer gpa.free(keep);
    const a = [_]u8{ 1, 2 };
    const b = [_]u8{3};
    const data = [_][]const u8{ &a, &b };
    var o0 = [_]u8{0};
    var o1 = [_]u8{0};
    var o2 = [_]u8{0};
    var out = [_][]u8{ &o0, &o1, &o2 };
    const raid = try RaidZ3.init(2);
    try std.testing.expectError(Error.LengthMismatch, raid.parity(data[0..], &out));
    try std.testing.expectError(Error.InvalidDiskCount, RaidZ3.init(0));
    try std.testing.expectError(Error.InvalidDiskCount, RaidZ3.init(257));
}
