//! TOPIC: [compilers and languages] Pattern-Exhaustiveness Maranget Useless-Arm Witness Constructor Report

const std = @import("std");

pub const CtorDef = struct { name: []const u8, arg_types: []const usize };
pub const TypeDef = struct { name: []const u8, ctors: []const CtorDef };
pub const Kind = enum { wild, ctor, or_ };
pub const Pattern = struct {
    kind: Kind,
    typ: usize,
    ctor: usize,
    args: []Pattern,
    alts: []Pattern,
};
pub const UsefulResult = struct { useful: bool, witness: []Pattern };
pub const ArmReport = struct { useful: bool, witness: []Pattern };

fn emptyPats(gpa: std.mem.Allocator) ![]Pattern {
    return try gpa.alloc(Pattern, 0);
}
pub fn wildPat(gpa: std.mem.Allocator, typ: usize) !Pattern {
    return .{ .kind = .wild, .typ = typ, .ctor = 0, .args = try emptyPats(gpa), .alts = try emptyPats(gpa) };
}
pub fn ctorPat(gpa: std.mem.Allocator, typ: usize, ctor: usize, args: []const Pattern) !Pattern {
    const cp = try gpa.alloc(Pattern, args.len);
    for (args, 0..) |a, i| cp[i] = a;
    return .{ .kind = .ctor, .typ = typ, .ctor = ctor, .args = cp, .alts = try emptyPats(gpa) };
}
pub fn orPat(gpa: std.mem.Allocator, typ: usize, alts: []const Pattern) !Pattern {
    const cp = try gpa.alloc(Pattern, alts.len);
    for (alts, 0..) |a, i| cp[i] = a;
    return .{ .kind = .or_, .typ = typ, .ctor = 0, .args = try emptyPats(gpa), .alts = cp };
}
pub fn clonePat(gpa: std.mem.Allocator, p: Pattern) !Pattern {
    var args = try gpa.alloc(Pattern, p.args.len);
    for (p.args, 0..) |a, i| args[i] = try clonePat(gpa, a);
    var alts = try gpa.alloc(Pattern, p.alts.len);
    for (p.alts, 0..) |a, i| alts[i] = try clonePat(gpa, a);
    return .{ .kind = p.kind, .typ = p.typ, .ctor = p.ctor, .args = args, .alts = alts };
}
fn concatPats(gpa: std.mem.Allocator, a: []const Pattern, b: []const Pattern) ![]Pattern {
    const out = try gpa.alloc(Pattern, a.len + b.len);
    for (a, 0..) |x, i| out[i] = x;
    for (b, 0..) |x, i| out[a.len + i] = x;
    return out;
}
fn wildsFor(gpa: std.mem.Allocator, types: []const TypeDef, typ: usize, ctor: usize) ![]Pattern {
    const ats = types[typ].ctors[ctor].arg_types;
    const out = try gpa.alloc(Pattern, ats.len);
    for (ats, 0..) |t, i| out[i] = try wildPat(gpa, t);
    return out;
}
pub fn matches(pat: Pattern, val: Pattern) bool {
    switch (pat.kind) {
        .wild => return true,
        .or_ => {
            for (pat.alts) |a| {
                if (matches(a, val)) return true;
            }
            return false;
        },
        .ctor => {
            if (val.kind != .ctor) return false;
            if (pat.typ != val.typ or pat.ctor != val.ctor) return false;
            if (pat.args.len != val.args.len) return false;
            for (pat.args, 0..) |a, i| {
                if (!matches(a, val.args[i])) return false;
            }
            return true;
        },
    }
}
pub fn rowMatches(row: []const Pattern, vals: []const Pattern) bool {
    if (row.len != vals.len) return false;
    for (row, 0..) |p, i| {
        if (!matches(p, vals[i])) return false;
    }
    return true;
}
pub fn writePattern(w: *std.Io.Writer, types: []const TypeDef, pat: Pattern) !void {
    switch (pat.kind) {
        .wild => try w.writeAll("_"),
        .ctor => {
            try w.print("{s}", .{types[pat.typ].ctors[pat.ctor].name});
            if (pat.args.len > 0) {
                try w.writeAll("(");
                for (pat.args, 0..) |a, i| {
                    if (i > 0) try w.writeAll(", ");
                    try writePattern(w, types, a);
                }
                try w.writeAll(")");
            }
        },
        .or_ => {
            for (pat.alts, 0..) |a, i| {
                if (i > 0) try w.writeAll(" | ");
                try writePattern(w, types, a);
            }
        },
    }
}
pub fn writeWitness(w: *std.Io.Writer, types: []const TypeDef, wit: []const Pattern) !void {
    for (wit, 0..) |p, i| {
        if (i > 0) try w.writeAll(", ");
        try writePattern(w, types, p);
    }
}
fn specFirst(gpa: std.mem.Allocator, types: []const TypeDef, row: []Pattern, ctor: usize, out: *std.ArrayList([]Pattern)) !void {
    const p = row[0];
    switch (p.kind) {
        .wild => {
            const ws = try wildsFor(gpa, types, p.typ, ctor);
            try out.append(gpa, try concatPats(gpa, ws, row[1..]));
        },
        .ctor => {
            if (p.ctor == ctor and p.typ == row[0].typ) {
                try out.append(gpa, try concatPats(gpa, p.args, row[1..]));
            }
        },
        .or_ => {
            for (p.alts) |a| {
                const r = try concatPats(gpa, &[_]Pattern{a}, row[1..]);
                try specFirst(gpa, types, r, ctor, out);
            }
        },
    }
}
fn specialize(gpa: std.mem.Allocator, types: []const TypeDef, mat: []const []Pattern, ctor: usize) ![][]Pattern {
    var out: std.ArrayList([]Pattern) = .empty;
    for (mat) |row| try specFirst(gpa, types, row, ctor, &out);
    const arr = try gpa.alloc([]Pattern, out.items.len);
    for (out.items, 0..) |r, i| arr[i] = r;
    return arr;
}
fn defaultFirst(gpa: std.mem.Allocator, row: []Pattern, out: *std.ArrayList([]Pattern)) !void {
    const p = row[0];
    switch (p.kind) {
        .wild => {
            const tail = try gpa.alloc(Pattern, row.len - 1);
            for (row[1..], 0..) |x, i| tail[i] = x;
            try out.append(gpa, tail);
        },
        .ctor => {},
        .or_ => {
            for (p.alts) |a| {
                const r = try concatPats(gpa, &[_]Pattern{a}, row[1..]);
                try defaultFirst(gpa, r, out);
            }
        },
    }
}
fn defaultMatrix(gpa: std.mem.Allocator, mat: []const []Pattern) ![][]Pattern {
    var out: std.ArrayList([]Pattern) = .empty;
    for (mat) |row| try defaultFirst(gpa, row, &out);
    const arr = try gpa.alloc([]Pattern, out.items.len);
    for (out.items, 0..) |r, i| arr[i] = r;
    return arr;
}
fn markPresent(p: Pattern, present: []bool) void {
    switch (p.kind) {
        .wild => {},
        .ctor => {
            if (p.ctor < present.len) present[p.ctor] = true;
        },
        .or_ => {
            for (p.alts) |a| markPresent(a, present);
        },
    }
}
fn presentCtors(gpa: std.mem.Allocator, types: []const TypeDef, mat: []const []Pattern, typ: usize) ![]bool {
    const n = types[typ].ctors.len;
    const present = try gpa.alloc(bool, n);
    for (present) |*b| b.* = false;
    for (mat) |row| {
        if (row.len > 0) markPresent(row[0], present);
    }
    return present;
}
fn noWitness(gpa: std.mem.Allocator) !UsefulResult {
    return .{ .useful = false, .witness = try emptyPats(gpa) };
}
pub fn isUseful(gpa: std.mem.Allocator, types: []const TypeDef, mat: []const []Pattern, q: []const Pattern) !UsefulResult {
    if (q.len == 0) {
        if (mat.len == 0) return .{ .useful = true, .witness = try emptyPats(gpa) };
        return noWitness(gpa);
    }
    const q0 = q[0];
    switch (q0.kind) {
        .or_ => {
            for (q0.alts) |a| {
                const qq = try concatPats(gpa, &[_]Pattern{a}, q[1..]);
                const res = try isUseful(gpa, types, mat, qq);
                if (res.useful) return res;
            }
            return noWitness(gpa);
        },
        .ctor => {
            const spec_mat = try specialize(gpa, types, mat, q0.ctor);
            const spec_q = try concatPats(gpa, q0.args, q[1..]);
            const res = try isUseful(gpa, types, spec_mat, spec_q);
            if (!res.useful) return noWitness(gpa);
            const arity = q0.args.len;
            const head = try ctorPat(gpa, q0.typ, q0.ctor, res.witness[0..arity]);
            const wit = try concatPats(gpa, &[_]Pattern{head}, res.witness[arity..]);
            return .{ .useful = true, .witness = wit };
        },
        .wild => {
            const present = try presentCtors(gpa, types, mat, q0.typ);
            var complete: bool = true;
            for (present) |b| {
                if (!b) complete = false;
            }
            if (complete) {
                for (types[q0.typ].ctors, 0..) |cdef, ci| {
                    _ = cdef;
                    const spec_mat = try specialize(gpa, types, mat, ci);
                    const ws = try wildsFor(gpa, types, q0.typ, ci);
                    const spec_q = try concatPats(gpa, ws, q[1..]);
                    const res = try isUseful(gpa, types, spec_mat, spec_q);
                    if (res.useful) {
                        const arity = ws.len;
                        const head = try ctorPat(gpa, q0.typ, ci, res.witness[0..arity]);
                        const wit = try concatPats(gpa, &[_]Pattern{head}, res.witness[arity..]);
                        return .{ .useful = true, .witness = wit };
                    }
                }
                return noWitness(gpa);
            } else {
                var missing: usize = 0;
                for (present, 0..) |b, i| {
                    if (!b) {
                        missing = i;
                        break;
                    }
                }
                const dmat = try defaultMatrix(gpa, mat);
                const res = try isUseful(gpa, types, dmat, q[1..]);
                if (!res.useful) return noWitness(gpa);
                const ws = try wildsFor(gpa, types, q0.typ, missing);
                const head = try ctorPat(gpa, q0.typ, missing, ws);
                const wit = try concatPats(gpa, &[_]Pattern{head}, res.witness);
                return .{ .useful = true, .witness = wit };
            }
        },
    }
}
pub fn analyzeArms(gpa: std.mem.Allocator, types: []const TypeDef, arms: []const []Pattern) ![]ArmReport {
    const reports = try gpa.alloc(ArmReport, arms.len);
    var prev: std.ArrayList([]Pattern) = .empty;
    for (arms, 0..) |arm, i| {
        const prev_slice = try gpa.alloc([]Pattern, prev.items.len);
        for (prev.items, 0..) |r, j| prev_slice[j] = r;
        const res = try isUseful(gpa, types, prev_slice, arm);
        reports[i] = .{ .useful = res.useful, .witness = res.witness };
        try prev.append(gpa, arm);
    }
    return reports;
}
pub fn exhaustiveWitness(gpa: std.mem.Allocator, types: []const TypeDef, arms: []const []Pattern, scrut_types: []const usize) !UsefulResult {
    const q = try gpa.alloc(Pattern, scrut_types.len);
    for (scrut_types, 0..) |t, i| q[i] = try wildPat(gpa, t);
    return isUseful(gpa, types, arms, q);
}
fn testTypes() [3]TypeDef {
    return [_]TypeDef{
        .{ .name = "Bool", .ctors = &[_]CtorDef{
            .{ .name = "True", .arg_types = &[_]usize{} },
            .{ .name = "False", .arg_types = &[_]usize{} },
        } },
        .{ .name = "Opt", .ctors = &[_]CtorDef{
            .{ .name = "None", .arg_types = &[_]usize{} },
            .{ .name = "Some", .arg_types = &[_]usize{0} },
        } },
        .{ .name = "Color", .ctors = &[_]CtorDef{
            .{ .name = "Red", .arg_types = &[_]usize{} },
            .{ .name = "Green", .arg_types = &[_]usize{} },
            .{ .name = "Blue", .arg_types = &[_]usize{} },
        } },
    };
}
fn row1(gpa: std.mem.Allocator, p: Pattern) ![]Pattern {
    const r = try gpa.alloc(Pattern, 1);
    r[0] = p;
    return r;
}
fn groundBool(gpa: std.mem.Allocator, c: usize) !Pattern {
    return ctorPat(gpa, 0, c, &[_]Pattern{});
}
test "bool exhaustive and useless wildcard arm" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const t = try groundBool(a, 0);
    const f = try groundBool(a, 1);
    const w = try wildPat(a, 0);
    const arms = [_][]Pattern{ try row1(a, t), try row1(a, f), try row1(a, w) };
    const reps = try analyzeArms(a, &types, &arms);
    try std.testing.expect(reps[0].useful);
    try std.testing.expect(reps[1].useful);
    try std.testing.expect(!reps[2].useful);
    const ex = try exhaustiveWitness(a, &types, arms[0..2], &[_]usize{0});
    try std.testing.expect(!ex.useful);
    try std.testing.expect(matches(t, try groundBool(a, 0)));
    try std.testing.expect(!matches(t, f));
}
test "missing False witness is ground and unmatched" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const arms = [_][]Pattern{try row1(a, try groundBool(a, 0))};
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{0});
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 1), ex.witness.len);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[0].ctor);
    try std.testing.expect(!rowMatches(arms[0], ex.witness));
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writeWitness(&wr, &types, ex.witness);
    try std.testing.expectEqualStrings("False", wr.buffered());
}
test "option nested specialization Some True missing" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const none = try ctorPat(a, 1, 0, &[_]Pattern{});
    const some_t = try ctorPat(a, 1, 1, &[_]Pattern{try groundBool(a, 0)});
    const arms = [_][]Pattern{ try row1(a, none), try row1(a, some_t) };
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{1});
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[0].ctor);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[0].args[0].ctor);
    try std.testing.expect(!rowMatches(arms[0], ex.witness));
    try std.testing.expect(!rowMatches(arms[1], ex.witness));
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writeWitness(&wr, &types, ex.witness);
    try std.testing.expectEqualStrings("Some(False)", wr.buffered());
}
test "or pattern in arm covers both bools" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const orp = try orPat(a, 0, &[_]Pattern{ try groundBool(a, 0), try groundBool(a, 1) });
    const arms = [_][]Pattern{try row1(a, orp)};
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{0});
    try std.testing.expect(!ex.useful);
    try std.testing.expect(matches(orp, try groundBool(a, 0)));
    try std.testing.expect(matches(orp, try groundBool(a, 1)));
    const reps = try analyzeArms(a, &types, &arms);
    try std.testing.expect(reps[0].useful);
}
test "pair matrix missing combination witness" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const mk = struct {
        fn r(g: std.mem.Allocator, x: usize, y: usize) ![]Pattern {
            const row = try g.alloc(Pattern, 2);
            row[0] = try groundBool(g, x);
            row[1] = try groundBool(g, y);
            return row;
        }
    };
    const arms = [_][]Pattern{ try mk.r(a, 0, 0), try mk.r(a, 0, 1), try mk.r(a, 1, 0) };
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{ 0, 0 });
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 2), ex.witness.len);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[0].ctor);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[1].ctor);
    for (arms) |row| try std.testing.expect(!rowMatches(row, ex.witness));
}
test "useless arm after wildcard and duplicate" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const arms = [_][]Pattern{
        try row1(a, try wildPat(a, 0)),
        try row1(a, try groundBool(a, 0)),
    };
    const reps = try analyzeArms(a, &types, &arms);
    try std.testing.expect(reps[0].useful);
    try std.testing.expect(!reps[1].useful);
    try std.testing.expectEqual(@as(usize, 0), reps[1].witness.len);
    const arms2 = [_][]Pattern{ try row1(a, try groundBool(a, 0)), try row1(a, try groundBool(a, 0)) };
    const reps2 = try analyzeArms(a, &types, &arms2);
    try std.testing.expect(reps2[0].useful);
    try std.testing.expect(!reps2[1].useful);
}
test "color incomplete signature picks missing ctor" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const red = try ctorPat(a, 2, 0, &[_]Pattern{});
    const blue = try ctorPat(a, 2, 2, &[_]Pattern{});
    const arms = [_][]Pattern{ try row1(a, red), try row1(a, blue) };
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{2});
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[0].ctor);
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writeWitness(&wr, &types, ex.witness);
    try std.testing.expectEqualStrings("Green", wr.buffered());
    for (arms) |row| try std.testing.expect(!rowMatches(row, ex.witness));
}
test "or query usefulness and some wildcard subsumes" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const some_w = try ctorPat(a, 1, 1, &[_]Pattern{try wildPat(a, 0)});
    const arms = [_][]Pattern{try row1(a, some_w)};
    const q_or = try orPat(a, 1, &[_]Pattern{
        try ctorPat(a, 1, 1, &[_]Pattern{try groundBool(a, 0)}),
        try ctorPat(a, 1, 0, &[_]Pattern{}),
    });
    const res = try isUseful(a, &types, &arms, try row1(a, q_or));
    try std.testing.expect(res.useful);
    try std.testing.expectEqual(@as(usize, 0), res.witness[0].ctor);
    try std.testing.expect(!rowMatches(arms[0], res.witness));
    try std.testing.expect(matches(q_or, res.witness[0]));
    const res2 = try isUseful(a, &types, &arms, try row1(a, try ctorPat(a, 1, 1, &[_]Pattern{try groundBool(a, 1)})));
    try std.testing.expect(!res2.useful);
}
test "empty matrix and empty scrutinee edge" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const empty_mat = [_][]Pattern{};
    const res = try isUseful(a, &types, &empty_mat, &[_]Pattern{});
    try std.testing.expect(res.useful);
    try std.testing.expectEqual(@as(usize, 0), res.witness.len);
    const one = [_][]Pattern{try a.alloc(Pattern, 0)};
    const res2 = try isUseful(a, &types, &one, &[_]Pattern{});
    try std.testing.expect(!res2.useful);
    const ex = try exhaustiveWitness(a, &types, &empty_mat, &[_]usize{0});
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 0), ex.witness[0].ctor);
}
test "complete signature nested missing False False exact" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const row_t_w = try a.alloc(Pattern, 2);
    row_t_w[0] = try groundBool(a, 0);
    row_t_w[1] = try wildPat(a, 0);
    const row_f_t = try a.alloc(Pattern, 2);
    row_f_t[0] = try groundBool(a, 1);
    row_f_t[1] = try groundBool(a, 0);
    const arms = [_][]Pattern{ row_t_w, row_f_t };
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{ 0, 0 });
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 2), ex.witness.len);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[0].ctor);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[1].ctor);
    try std.testing.expectEqual(@as(usize, 0), ex.witness[0].typ);
    for (arms) |row| try std.testing.expect(!rowMatches(row, ex.witness));
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writeWitness(&wr, &types, ex.witness);
    try std.testing.expectEqualStrings("False, False", wr.buffered());
    const reps = try analyzeArms(a, &types, &arms);
    try std.testing.expect(reps[0].useful);
    try std.testing.expect(reps[1].useful);
}
test "incomplete signature default matrix drops ctor rows" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const row = try a.alloc(Pattern, 2);
    row[0] = try groundBool(a, 0);
    row[1] = try wildPat(a, 0);
    const arms = [_][]Pattern{row};
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{ 0, 0 });
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[0].ctor);
    try std.testing.expectEqual(@as(usize, 0), ex.witness[1].ctor);
    try std.testing.expect(!rowMatches(row, ex.witness));
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writeWitness(&wr, &types, ex.witness);
    try std.testing.expectEqualStrings("False, True", wr.buffered());
    const row2 = try a.alloc(Pattern, 2);
    row2[0] = try wildPat(a, 0);
    row2[1] = try groundBool(a, 1);
    const arms2 = [_][]Pattern{ row, row2 };
    const ex2 = try exhaustiveWitness(a, &types, &arms2, &[_]usize{ 0, 0 });
    try std.testing.expect(ex2.useful);
    try std.testing.expectEqual(@as(usize, 2), ex2.witness.len);
    try std.testing.expectEqual(@as(usize, 1), ex2.witness[0].ctor);
    try std.testing.expectEqual(@as(usize, 0), ex2.witness[1].ctor);
    for (arms2) |r2| try std.testing.expect(!rowMatches(r2, ex2.witness));
}
test "partially overlapped Some arm useful with exact witness" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const some_t = try ctorPat(a, 1, 1, &[_]Pattern{try groundBool(a, 0)});
    const some_w = try ctorPat(a, 1, 1, &[_]Pattern{try wildPat(a, 0)});
    const arms = [_][]Pattern{ try row1(a, some_t), try row1(a, some_w) };
    const reps = try analyzeArms(a, &types, &arms);
    try std.testing.expect(reps[0].useful);
    try std.testing.expect(reps[1].useful);
    try std.testing.expectEqual(@as(usize, 1), reps[1].witness.len);
    try std.testing.expectEqual(@as(usize, 1), reps[1].witness[0].ctor);
    try std.testing.expectEqual(@as(usize, 1), reps[1].witness[0].args[0].ctor);
    try std.testing.expect(!rowMatches(arms[0], reps[1].witness));
    try std.testing.expect(rowMatches(arms[1], reps[1].witness));
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writeWitness(&wr, &types, reps[1].witness);
    try std.testing.expectEqualStrings("Some(False)", wr.buffered());
    const arms_rev = [_][]Pattern{ try row1(a, some_w), try row1(a, some_t) };
    const reps2 = try analyzeArms(a, &types, &arms_rev);
    try std.testing.expect(reps2[0].useful);
    try std.testing.expect(!reps2[1].useful);
    try std.testing.expectEqual(@as(usize, 0), reps2[1].witness.len);
}
test "or in matrix specialization exact witness True False" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const orp = try orPat(a, 0, &[_]Pattern{ try groundBool(a, 0), try groundBool(a, 1) });
    const row = try a.alloc(Pattern, 2);
    row[0] = orp;
    row[1] = try groundBool(a, 0);
    const arms = [_][]Pattern{row};
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{ 0, 0 });
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 2), ex.witness.len);
    try std.testing.expectEqual(@as(usize, 0), ex.witness[0].ctor);
    try std.testing.expectEqual(@as(usize, 1), ex.witness[1].ctor);
    try std.testing.expect(!rowMatches(row, ex.witness));
    try std.testing.expect(matches(orp, ex.witness[0]));
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writeWitness(&wr, &types, ex.witness);
    try std.testing.expectEqualStrings("True, False", wr.buffered());
    var buf2: [64]u8 = undefined;
    var wr2 = std.Io.Writer.fixed(&buf2);
    try writePattern(&wr2, &types, orp);
    try std.testing.expectEqualStrings("True | False", wr2.buffered());
}
test "matches arity type ctor distinctions and or writing" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const some_w = try ctorPat(a, 1, 1, &[_]Pattern{try wildPat(a, 0)});
    const some_t = try ctorPat(a, 1, 1, &[_]Pattern{try groundBool(a, 0)});
    const some_f = try ctorPat(a, 1, 1, &[_]Pattern{try groundBool(a, 1)});
    const none = try ctorPat(a, 1, 0, &[_]Pattern{});
    try std.testing.expect(matches(some_w, some_t));
    try std.testing.expect(matches(some_w, some_f));
    try std.testing.expect(!matches(some_w, none));
    try std.testing.expect(!matches(some_t, some_f));
    try std.testing.expect(!matches(some_t, none));
    try std.testing.expect(!matches(try wildPat(a, 0), some_t) == false);
    const bad_arity = try ctorPat(a, 1, 1, &[_]Pattern{});
    try std.testing.expect(!matches(some_w, bad_arity));
    try std.testing.expect(!matches(some_w, try groundBool(a, 0)));
    const orp = try orPat(a, 1, &[_]Pattern{ none, some_t });
    try std.testing.expect(matches(orp, none));
    try std.testing.expect(matches(orp, some_t));
    try std.testing.expect(!matches(orp, some_f));
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writePattern(&wr, &types, some_w);
    try std.testing.expectEqualStrings("Some(_)", wr.buffered());
    var buf2: [64]u8 = undefined;
    var wr2 = std.Io.Writer.fixed(&buf2);
    try writePattern(&wr2, &types, orp);
    try std.testing.expectEqualStrings("None | Some(True)", wr2.buffered());
    try std.testing.expect(!rowMatches(&[_]Pattern{some_w}, &[_]Pattern{ some_t, some_t }));
    try std.testing.expect(rowMatches(&[_]Pattern{some_w}, &[_]Pattern{some_f}));
}
test "color complete exhaustive and missing Blue exact" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const mk = struct {
        fn c(g: std.mem.Allocator, idx: usize) !Pattern {
            return ctorPat(g, 2, idx, &[_]Pattern{});
        }
    };
    const arms = [_][]Pattern{ try row1(a, try mk.c(a, 0)), try row1(a, try mk.c(a, 1)) };
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{2});
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 2), ex.witness[0].ctor);
    try std.testing.expectEqual(@as(usize, 2), ex.witness[0].typ);
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writeWitness(&wr, &types, ex.witness);
    try std.testing.expectEqualStrings("Blue", wr.buffered());
    const arms_full = [_][]Pattern{ try row1(a, try mk.c(a, 0)), try row1(a, try mk.c(a, 1)), try row1(a, try mk.c(a, 2)) };
    const ex2 = try exhaustiveWitness(a, &types, &arms_full, &[_]usize{2});
    try std.testing.expect(!ex2.useful);
    const reps = try analyzeArms(a, &types, &arms_full);
    try std.testing.expect(reps[0].useful);
    try std.testing.expect(reps[1].useful);
    try std.testing.expect(reps[2].useful);
    const arms_dup = [_][]Pattern{ try row1(a, try mk.c(a, 2)), try row1(a, try mk.c(a, 2)) };
    const reps2 = try analyzeArms(a, &types, &arms_dup);
    try std.testing.expect(reps2[0].useful);
    try std.testing.expect(!reps2[1].useful);
}
test "some both bools missing None and or query first alt useful" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const types = testTypes();
    const some_t = try ctorPat(a, 1, 1, &[_]Pattern{try groundBool(a, 0)});
    const some_f = try ctorPat(a, 1, 1, &[_]Pattern{try groundBool(a, 1)});
    const arms = [_][]Pattern{ try row1(a, some_t), try row1(a, some_f) };
    const ex = try exhaustiveWitness(a, &types, &arms, &[_]usize{1});
    try std.testing.expect(ex.useful);
    try std.testing.expectEqual(@as(usize, 0), ex.witness[0].ctor);
    try std.testing.expectEqual(@as(usize, 0), ex.witness[0].args.len);
    var buf: [64]u8 = undefined;
    var wr = std.Io.Writer.fixed(&buf);
    try writeWitness(&wr, &types, ex.witness);
    try std.testing.expectEqualStrings("None", wr.buffered());
    for (arms) |row| try std.testing.expect(!rowMatches(row, ex.witness));
    const q_or = try orPat(a, 1, &[_]Pattern{ some_t, try ctorPat(a, 1, 0, &[_]Pattern{}) });
    const res = try isUseful(a, &types, &arms, try row1(a, q_or));
    try std.testing.expect(res.useful);
    try std.testing.expectEqual(@as(usize, 0), res.witness[0].ctor);
    try std.testing.expect(matches(q_or, res.witness[0]));
    const res2 = try isUseful(a, &types, &arms, try row1(a, some_f));
    try std.testing.expect(!res2.useful);
    try std.testing.expectEqual(@as(usize, 0), res2.witness.len);
}
