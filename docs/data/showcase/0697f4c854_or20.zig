//! TOPIC: [systems and comptime] ZoneMap-Small-Materialized-Aggregate-MinMax-NullCount-Stripe-Pruner

const std = @import("std");

pub const NCOL: usize = 4;

pub const ColumnStats = struct {
    min: i64 = 0,
    max: i64 = 0,
    sum: i128 = 0,
    null_count: usize = 0,
    row_count: usize = 0,
    has_value: bool = false,
};

pub const Stripe = struct {
    cols: [NCOL]ColumnStats,
    row_count: usize,
};

pub const PredKind = enum { always, never, eq, lt, le, gt, ge, between, is_null, is_not_null };

pub const Pred = struct {
    kind: PredKind,
    col: usize = 0,
    lo: i64 = 0,
    hi: i64 = 0,
};

pub const Aggregate = struct {
    count: usize = 0,
    sum: i128 = 0,
    min: ?i64 = null,
    max: ?i64 = null,
    null_count: usize = 0,
    non_null: usize = 0,
};

pub const QueryResult = struct {
    agg: Aggregate = .{},
    pruned: usize = 0,
    materialized: usize = 0,
    unresolved: usize = 0,
};

pub fn buildColumn(values: []const ?i64) ColumnStats {
    var s: ColumnStats = .{ .row_count = values.len };
    for (values) |v| {
        if (v) |x| {
            if (!s.has_value) {
                s.min = x;
                s.max = x;
                s.has_value = true;
            } else {
                if (x < s.min) s.min = x;
                if (x > s.max) s.max = x;
            }
            s.sum += @as(i128, x);
        } else {
            s.null_count += 1;
        }
    }
    return s;
}

pub fn buildStripe(columns: [NCOL][]const ?i64) !Stripe {
    const n: usize = columns[0].len;
    for (columns) |c| {
        if (c.len != n) return error.LengthMismatch;
    }
    var st: Stripe = .{ .cols = @splat(.{}), .row_count = n };
    for (columns, 0..) |c, i| {
        st.cols[i] = buildColumn(c);
    }
    return st;
}

pub fn emptyStripe() Stripe {
    return .{ .cols = @splat(.{}), .row_count = 0 };
}

pub fn makeStripe(col0: []const ?i64) Stripe {
    var st: Stripe = .{ .cols = @splat(.{}), .row_count = col0.len };
    st.cols[0] = buildColumn(col0);
    return st;
}

/// True iff no row in the stripe can satisfy pred (zone-map pruning).
pub fn canPrune(stripe: Stripe, pred: Pred) bool {
    if (pred.kind == .never) return true;
    if (pred.kind == .always) return stripe.row_count == 0;
    if (pred.col >= NCOL) return true;
    const s: ColumnStats = stripe.cols[pred.col];
    if (stripe.row_count == 0) return true;
    return switch (pred.kind) {
        .always, .never => unreachable,
        .eq => !s.has_value or pred.lo < s.min or pred.lo > s.max,
        .lt => !s.has_value or s.min >= pred.lo,
        .le => !s.has_value or s.min > pred.lo,
        .gt => !s.has_value or s.max <= pred.lo,
        .ge => !s.has_value or s.max < pred.lo,
        .between => !s.has_value or s.max < pred.lo or s.min > pred.hi,
        .is_null => s.null_count == 0,
        .is_not_null => !s.has_value,
    };
}

/// True iff every row in the stripe is guaranteed to satisfy pred.
/// Only then may a materialized aggregate be answered from stats alone.
pub fn guarantees(stripe: Stripe, pred: Pred) bool {
    if (pred.kind == .never) return false;
    if (pred.kind == .always) return true;
    if (pred.col >= NCOL) return false;
    const s: ColumnStats = stripe.cols[pred.col];
    if (stripe.row_count == 0 or !s.has_value) {
        // Vacuous / all-null cases handled per-kind below.
        if (pred.kind == .is_null) return s.null_count == stripe.row_count and stripe.row_count > 0;
        if (pred.kind == .is_not_null) return false;
        return false;
    }
    return switch (pred.kind) {
        .always => true,
        .never => false,
        .eq => s.null_count == 0 and s.min == pred.lo and s.max == pred.lo,
        .lt => s.null_count == 0 and s.max < pred.lo,
        .le => s.null_count == 0 and s.max <= pred.lo,
        .gt => s.null_count == 0 and s.min > pred.lo,
        .ge => s.null_count == 0 and s.min >= pred.lo,
        .between => s.null_count == 0 and s.min >= pred.lo and s.max <= pred.hi,
        .is_null => s.null_count == stripe.row_count,
        .is_not_null => s.null_count == 0,
    };
}

pub fn combine(a: Aggregate, b: Aggregate) Aggregate {
    var r: Aggregate = .{};
    r.count = a.count + b.count;
    r.sum = a.sum + b.sum;
    r.null_count = a.null_count + b.null_count;
    r.non_null = a.non_null + b.non_null;
    if (a.min) |x| {
        r.min = if (b.min) |y| @min(x, y) else x;
    } else {
        r.min = b.min;
    }
    if (a.max) |x| {
        r.max = if (b.max) |y| @max(x, y) else x;
    } else {
        r.max = b.max;
    }
    return r;
}

/// Aggregate of `col` over rows satisfying pred, from stats alone.
/// Returns null when the stripe is neither pruned nor guaranteed
/// (caller must scan raw rows). Pruned stripes yield the zero aggregate.
pub fn materializedAggregate(stripe: Stripe, pred: Pred, col: usize) ?Aggregate {
    if (col >= NCOL) return null;
    if (canPrune(stripe, pred)) return Aggregate{};
    if (!guarantees(stripe, pred)) return null;
    const s: ColumnStats = stripe.cols[col];
    var agg: Aggregate = .{};
    // For is_null on the aggregated column itself, count is rows, values null.
    // For other guaranteed predicates every row matches by definition.
    agg.count = stripe.row_count;
    agg.null_count = s.null_count;
    agg.non_null = s.row_count - s.null_count;
    agg.sum = s.sum;
    if (s.has_value) {
        agg.min = s.min;
        agg.max = s.max;
    }
    return agg;
}

/// Uniform-distribution estimate of matching rows in [0, row_count].
pub fn estimateRows(stripe: Stripe, pred: Pred) f64 {
    if (canPrune(stripe, pred)) return 0.0;
    if (guarantees(stripe, pred)) return @as(f64, @floatFromInt(stripe.row_count));
    if (pred.col >= NCOL) return 0.0;
    const s: ColumnStats = stripe.cols[pred.col];
    const non_null: f64 = @as(f64, @floatFromInt(s.row_count - s.null_count));
    if (pred.kind == .is_null) return @as(f64, @floatFromInt(s.null_count));
    if (pred.kind == .is_not_null) return non_null;
    if (!s.has_value or s.max == s.min) return non_null;
    const lo: f64 = @as(f64, @floatFromInt(s.min));
    const span: f64 = @as(f64, @floatFromInt(s.max - s.min)) + 1.0;
    var frac: f64 = 0.0;
    switch (pred.kind) {
        .eq => frac = 1.0 / span,
        .lt => frac = clamp01((@as(f64, @floatFromInt(pred.lo)) - lo) / span),
        .le => frac = clamp01((@as(f64, @floatFromInt(pred.lo)) - lo + 1.0) / span),
        .gt => frac = clamp01((@as(f64, @floatFromInt(s.max - pred.lo))) / span),
        .ge => frac = clamp01((@as(f64, @floatFromInt(s.max - pred.lo)) + 1.0) / span),
        .between => {
            const a: f64 = @max(lo, @as(f64, @floatFromInt(pred.lo)));
            const b: f64 = @min(@as(f64, @floatFromInt(s.max)), @as(f64, @floatFromInt(pred.hi)));
            frac = if (b >= a) (b - a + 1.0) / span else 0.0;
        },
        .always => frac = 1.0,
        .never, .is_null, .is_not_null => frac = 0.0,
    }
    return non_null * clamp01(frac);
}

fn clamp01(x: f64) f64 {
    if (x < 0.0) return 0.0;
    if (x > 1.0) return 1.0;
    return x;
}

pub fn pruneIndexes(gpa: std.mem.Allocator, stripes: []const Stripe, pred: Pred, out: *std.ArrayList(usize)) !usize {
    var kept: usize = 0;
    for (stripes, 0..) |st, i| {
        if (!canPrune(st, pred)) {
            try out.append(gpa, i);
            kept += 1;
        }
    }
    return kept;
}

/// Answer a materialized aggregate over many stripes. Unresolved stripes
/// (neither pruned nor guaranteed) are counted, not silently approximated.
pub fn queryMaterialized(stripes: []const Stripe, pred: Pred, col: usize) QueryResult {
    var res: QueryResult = .{};
    for (stripes) |st| {
        if (canPrune(st, pred)) {
            res.pruned += 1;
        } else if (materializedAggregate(st, pred, col)) |agg| {
            res.agg = combine(res.agg, agg);
            res.materialized += 1;
        } else {
            res.unresolved += 1;
        }
    }
    return res;
}

/// Exact scan of one column slice under pred (fallback for unresolved stripes).
pub fn scanAggregate(values: []const ?i64, pred: Pred, pred_col_is_this: bool) Aggregate {
    _ = pred_col_is_this;
    var agg: Aggregate = .{};
    for (values) |v| {
        const match: bool = switch (pred.kind) {
            .always => true,
            .never => false,
            .eq => if (v) |x| x == pred.lo else false,
            .lt => if (v) |x| x < pred.lo else false,
            .le => if (v) |x| x <= pred.lo else false,
            .gt => if (v) |x| x > pred.lo else false,
            .ge => if (v) |x| x >= pred.lo else false,
            .between => if (v) |x| x >= pred.lo and x <= pred.hi else false,
            .is_null => v == null,
            .is_not_null => v != null,
        };
        if (!match) continue;
        agg.count += 1;
        if (v) |x| {
            agg.sum += @as(i128, x);
            agg.non_null += 1;
            if (agg.min == null or x < agg.min.?) agg.min = x;
            if (agg.max == null or x > agg.max.?) agg.max = x;
        } else {
            agg.null_count += 1;
        }
    }
    return agg;
}

test "buildColumn computes min max sum nulls" {
    const vals = [_]?i64{ 5, null, -3, 10, null, 5 };
    const s = buildColumn(&vals);
    try std.testing.expectEqual(@as(i64, -3), s.min);
    try std.testing.expectEqual(@as(i64, 10), s.max);
    try std.testing.expectEqual(@as(i128, 17), s.sum);
    try std.testing.expectEqual(@as(usize, 2), s.null_count);
    try std.testing.expectEqual(@as(usize, 6), s.row_count);
    try std.testing.expect(s.has_value);
}

test "buildStripe validates lengths and empty stripe" {
    const a = [_]?i64{ 1, 2, 3 };
    const b = [_]?i64{ 4, 5 };
    try std.testing.expectError(error.LengthMismatch, buildStripe(.{ &a, &b, &a, &a }));
    const st = try buildStripe(.{ &a, &a, &a, &a });
    try std.testing.expectEqual(@as(usize, 3), st.row_count);
    try std.testing.expectEqual(@as(i64, 1), st.cols[2].min);
    const e = emptyStripe();
    try std.testing.expectEqual(@as(usize, 0), e.row_count);
    try std.testing.expect(!e.cols[0].has_value);
    try std.testing.expect(canPrune(e, .{ .kind = .eq, .lo = 1 }));
}

test "prune eq lt le gt ge boundaries are exact" {
    const vals = [_]?i64{ 10, 20, 30 };
    const st = makeStripe(&vals);
    try std.testing.expect(canPrune(st, .{ .kind = .eq, .lo = 9 }));
    try std.testing.expect(canPrune(st, .{ .kind = .eq, .lo = 31 }));
    try std.testing.expect(!canPrune(st, .{ .kind = .eq, .lo = 10 }));
    try std.testing.expect(!canPrune(st, .{ .kind = .eq, .lo = 30 }));
    try std.testing.expect(canPrune(st, .{ .kind = .lt, .lo = 10 }));
    try std.testing.expect(!canPrune(st, .{ .kind = .lt, .lo = 11 }));
    try std.testing.expect(canPrune(st, .{ .kind = .le, .lo = 9 }));
    try std.testing.expect(!canPrune(st, .{ .kind = .le, .lo = 10 }));
    try std.testing.expect(canPrune(st, .{ .kind = .gt, .lo = 30 }));
    try std.testing.expect(!canPrune(st, .{ .kind = .gt, .lo = 29 }));
    try std.testing.expect(canPrune(st, .{ .kind = .ge, .lo = 31 }));
    try std.testing.expect(!canPrune(st, .{ .kind = .ge, .lo = 30 }));
}

test "prune between and null predicates" {
    const vals = [_]?i64{ null, 5, 15 };
    const st = makeStripe(&vals);
    try std.testing.expect(canPrune(st, .{ .kind = .between, .lo = 16, .hi = 20 }));
    try std.testing.expect(canPrune(st, .{ .kind = .between, .lo = 0, .hi = 4 }));
    try std.testing.expect(!canPrune(st, .{ .kind = .between, .lo = 15, .hi = 15 }));
    try std.testing.expect(!canPrune(st, .{ .kind = .is_null }));
    try std.testing.expect(!canPrune(st, .{ .kind = .is_not_null }));
    const no_null = [_]?i64{ 1, 2 };
    try std.testing.expect(canPrune(makeStripe(&no_null), .{ .kind = .is_null }));
    const all_null = [_]?i64{ null, null };
    const an = makeStripe(&all_null);
    try std.testing.expect(canPrune(an, .{ .kind = .is_not_null }));
    try std.testing.expect(canPrune(an, .{ .kind = .eq, .lo = 0 }));
    try std.testing.expect(!canPrune(an, .{ .kind = .is_null }));
    try std.testing.expect(canPrune(st, .{ .kind = .never }));
    try std.testing.expect(!canPrune(st, .{ .kind = .always }));
}

test "guarantees requires null-free and tight bounds" {
    const vals = [_]?i64{ 1, 2, 3 };
    const st = makeStripe(&vals);
    try std.testing.expect(guarantees(st, .{ .kind = .lt, .lo = 4 }));
    try std.testing.expect(!guarantees(st, .{ .kind = .lt, .lo = 3 }));
    try std.testing.expect(guarantees(st, .{ .kind = .ge, .lo = 1 }));
    try std.testing.expect(guarantees(st, .{ .kind = .between, .lo = 0, .hi = 9 }));
    try std.testing.expect(!guarantees(st, .{ .kind = .eq, .lo = 2 }));
    const with_null = [_]?i64{ 1, null, 3 };
    try std.testing.expect(!guarantees(makeStripe(&with_null), .{ .kind = .lt, .lo = 99 }));
    const const_vals = [_]?i64{ 7, 7, 7 };
    try std.testing.expect(guarantees(makeStripe(&const_vals), .{ .kind = .eq, .lo = 7 }));
    try std.testing.expect(guarantees(st, .{ .kind = .always }));
    try std.testing.expect(!guarantees(st, .{ .kind = .never }));
}

test "materialized aggregate only when guaranteed or pruned" {
    const vals = [_]?i64{ 2, 4, 6 };
    const st = makeStripe(&vals);
    const agg = materializedAggregate(st, .{ .kind = .lt, .lo = 100 }, 0).?;
    try std.testing.expectEqual(@as(usize, 3), agg.count);
    try std.testing.expectEqual(@as(i128, 12), agg.sum);
    try std.testing.expectEqual(@as(?i64, 2), agg.min);
    try std.testing.expectEqual(@as(?i64, 6), agg.max);
    try std.testing.expectEqual(@as(usize, 3), agg.non_null);
    try std.testing.expect(materializedAggregate(st, .{ .kind = .lt, .lo = 5 }, 0) == null);
    const pruned = materializedAggregate(st, .{ .kind = .eq, .lo = 99 }, 0).?;
    try std.testing.expectEqual(@as(usize, 0), pruned.count);
    try std.testing.expectEqual(@as(i128, 0), pruned.sum);
    try std.testing.expectEqual(@as(?i64, null), pruned.min);
}

test "materialized is_null aggregate over all-null stripe" {
    const vals = [_]?i64{ null, null, null };
    const st = makeStripe(&vals);
    try std.testing.expect(guarantees(st, .{ .kind = .is_null }));
    const agg = materializedAggregate(st, .{ .kind = .is_null }, 0).?;
    try std.testing.expectEqual(@as(usize, 3), agg.count);
    try std.testing.expectEqual(@as(usize, 3), agg.null_count);
    try std.testing.expectEqual(@as(usize, 0), agg.non_null);
    try std.testing.expectEqual(@as(?i64, null), agg.max);
}

test "combine aggregates is associative on samples" {
    const a: Aggregate = .{ .count = 2, .sum = 30, .min = 10, .max = 20, .non_null = 2 };
    const b: Aggregate = .{ .count = 3, .sum = 15, .min = 1, .max = 9, .null_count = 1, .non_null = 2 };
    const c = combine(a, b);
    try std.testing.expectEqual(@as(usize, 5), c.count);
    try std.testing.expectEqual(@as(i128, 45), c.sum);
    try std.testing.expectEqual(@as(?i64, 1), c.min);
    try std.testing.expectEqual(@as(?i64, 20), c.max);
    try std.testing.expectEqual(@as(usize, 1), c.null_count);
    const d = combine(b, a);
    try std.testing.expectEqual(c.sum, d.sum);
    try std.testing.expectEqual(c.min, d.min);
    const e = combine(Aggregate{}, a);
    try std.testing.expectEqual(a.count, e.count);
    try std.testing.expectEqual(a.max, e.max);
}

test "queryMaterialized partitions pruned materialized unresolved" {
    const gpa = std.testing.allocator;
    const v1 = [_]?i64{ 1, 2 };
    const v2 = [_]?i64{ 100, 200 };
    const v3 = [_]?i64{ 50, 60 };
    const stripes = [_]Stripe{ makeStripe(&v1), makeStripe(&v2), makeStripe(&v3) };
    const res = queryMaterialized(&stripes, .{ .kind = .lt, .lo = 10 }, 0);
    try std.testing.expectEqual(@as(usize, 2), res.pruned);
    try std.testing.expectEqual(@as(usize, 1), res.materialized);
    try std.testing.expectEqual(@as(usize, 0), res.unresolved);
    try std.testing.expectEqual(@as(i128, 3), res.agg.sum);
    const res2 = queryMaterialized(&stripes, .{ .kind = .lt, .lo = 55 }, 0);
    try std.testing.expectEqual(@as(usize, 1), res2.pruned);
    try std.testing.expectEqual(@as(usize, 1), res2.materialized);
    try std.testing.expectEqual(@as(usize, 1), res2.unresolved);
    var kept: std.ArrayList(usize) = .empty;
    defer kept.deinit(gpa);
    const n = try pruneIndexes(gpa, &stripes, .{ .kind = .ge, .lo = 50 }, &kept);
    try std.testing.expectEqual(@as(usize, 2), n);
    try std.testing.expectEqual(@as(usize, 1), kept.items[0]);
    try std.testing.expectEqual(@as(usize, 2), kept.items[1]);
}

test "estimateRows uniform model and scan fallback agree at extremes" {
    const vals = [_]?i64{ 0, 10, 20, 30, null };
    const st = makeStripe(&vals);
    try std.testing.expectApproxEqAbs(0.0, estimateRows(st, .{ .kind = .eq, .lo = 99 }), 1e-12);
    try std.testing.expectApproxEqAbs(5.0, estimateRows(st, .{ .kind = .always }), 1e-12);
    try std.testing.expectApproxEqAbs(1.0, estimateRows(st, .{ .kind = .is_null }), 1e-12);
    try std.testing.expectApproxEqAbs(4.0, estimateRows(st, .{ .kind = .is_not_null }), 1e-12);
    const scanned = scanAggregate(&vals, .{ .kind = .between, .lo = 10, .hi = 20 }, true);
    try std.testing.expectEqual(@as(usize, 2), scanned.count);
    try std.testing.expectEqual(@as(i128, 30), scanned.sum);
    try std.testing.expectEqual(@as(?i64, 10), scanned.min);
    try std.testing.expectEqual(@as(?i64, 20), scanned.max);
    const scanned_null = scanAggregate(&vals, .{ .kind = .is_null }, true);
    try std.testing.expectEqual(@as(usize, 1), scanned_null.count);
    try std.testing.expectEqual(@as(usize, 1), scanned_null.null_count);
    try std.testing.expectApproxEqAbs(60.0 / 31.0, estimateRows(st, .{ .kind = .lt, .lo = 15 }), 1e-12);
    try std.testing.expectApproxEqAbs(64.0 / 31.0, estimateRows(st, .{ .kind = .le, .lo = 15 }), 1e-12);
    try std.testing.expectApproxEqAbs(60.0 / 31.0, estimateRows(st, .{ .kind = .gt, .lo = 15 }), 1e-12);
    try std.testing.expectApproxEqAbs(64.0 / 31.0, estimateRows(st, .{ .kind = .ge, .lo = 15 }), 1e-12);
    try std.testing.expectApproxEqAbs(4.0 / 31.0, estimateRows(st, .{ .kind = .eq, .lo = 10 }), 1e-12);
    try std.testing.expectApproxEqAbs(44.0 / 31.0, estimateRows(st, .{ .kind = .between, .lo = 10, .hi = 20 }), 1e-12);
    try std.testing.expectApproxEqAbs(24.0 / 31.0, estimateRows(st, .{ .kind = .between, .lo = 25, .hi = 100 }), 1e-12);
    try std.testing.expectApproxEqAbs(24.0 / 31.0, estimateRows(st, .{ .kind = .between, .lo = -100, .hi = 5 }), 1e-12);
    try std.testing.expectApproxEqAbs(0.0, estimateRows(st, .{ .kind = .never }), 1e-12);
}

test "guarantees boundaries le gt ge between and null kinds" {
    const v = [_]?i64{ 1, 2, 3 };
    const st = makeStripe(&v);
    try std.testing.expect(guarantees(st, .{ .kind = .le, .lo = 3 }));
    try std.testing.expect(!guarantees(st, .{ .kind = .le, .lo = 2 }));
    try std.testing.expect(guarantees(st, .{ .kind = .gt, .lo = 0 }));
    try std.testing.expect(!guarantees(st, .{ .kind = .gt, .lo = 1 }));
    try std.testing.expect(!guarantees(st, .{ .kind = .ge, .lo = 2 }));
    try std.testing.expect(guarantees(st, .{ .kind = .between, .lo = 1, .hi = 3 }));
    try std.testing.expect(!guarantees(st, .{ .kind = .between, .lo = 2, .hi = 3 }));
    try std.testing.expect(!guarantees(st, .{ .kind = .between, .lo = 1, .hi = 2 }));
    try std.testing.expect(guarantees(st, .{ .kind = .is_not_null }));
    try std.testing.expect(!guarantees(st, .{ .kind = .is_null }));
    try std.testing.expect(!guarantees(st, .{ .kind = .eq, .col = 99, .lo = 1 }));
    try std.testing.expect(canPrune(st, .{ .kind = .eq, .col = 99, .lo = 1 }));
    const wn = [_]?i64{ 1, null, 3 };
    const sw = makeStripe(&wn);
    try std.testing.expect(!guarantees(sw, .{ .kind = .is_not_null }));
    try std.testing.expect(!guarantees(sw, .{ .kind = .is_null }));
    try std.testing.expect(!guarantees(sw, .{ .kind = .ge, .lo = 0 }));
    try std.testing.expect(!guarantees(sw, .{ .kind = .between, .lo = 0, .hi = 9 }));
    const an = [_]?i64{ null, null };
    try std.testing.expect(guarantees(makeStripe(&an), .{ .kind = .is_null }));
    try std.testing.expect(!guarantees(makeStripe(&an), .{ .kind = .is_not_null }));
    try std.testing.expect(!guarantees(makeStripe(&an), .{ .kind = .eq, .lo = 0 }));
    try std.testing.expect(!guarantees(emptyStripe(), .{ .kind = .lt, .lo = 9 }));
    try std.testing.expect(!guarantees(emptyStripe(), .{ .kind = .is_null }));
    try std.testing.expect(guarantees(emptyStripe(), .{ .kind = .always }));
    try std.testing.expect(canPrune(emptyStripe(), .{ .kind = .always }));
    try std.testing.expect(!canPrune(st, .{ .kind = .between, .lo = 3, .hi = 3 }));
    try std.testing.expect(!canPrune(st, .{ .kind = .between, .lo = 1, .hi = 1 }));
}

test "scanAggregate every kind exact on signed values with null" {
    const v = [_]?i64{ -5, 0, 5, null, 10 };
    const e = scanAggregate(&v, .{ .kind = .eq, .lo = 0 }, true);
    try std.testing.expectEqual(@as(usize, 1), e.count);
    try std.testing.expectEqual(@as(i128, 0), e.sum);
    try std.testing.expectEqual(@as(?i64, 0), e.min);
    try std.testing.expectEqual(@as(?i64, 0), e.max);
    const lt = scanAggregate(&v, .{ .kind = .lt, .lo = 0 }, true);
    try std.testing.expectEqual(@as(usize, 1), lt.count);
    try std.testing.expectEqual(@as(i128, -5), lt.sum);
    try std.testing.expectEqual(@as(?i64, -5), lt.max);
    const le = scanAggregate(&v, .{ .kind = .le, .lo = 0 }, true);
    try std.testing.expectEqual(@as(usize, 2), le.count);
    try std.testing.expectEqual(@as(i128, -5), le.sum);
    try std.testing.expectEqual(@as(?i64, 0), le.max);
    const gt = scanAggregate(&v, .{ .kind = .gt, .lo = 5 }, true);
    try std.testing.expectEqual(@as(usize, 1), gt.count);
    try std.testing.expectEqual(@as(i128, 10), gt.sum);
    try std.testing.expectEqual(@as(?i64, 10), gt.min);
    const ge = scanAggregate(&v, .{ .kind = .ge, .lo = 5 }, true);
    try std.testing.expectEqual(@as(usize, 2), ge.count);
    try std.testing.expectEqual(@as(i128, 15), ge.sum);
    try std.testing.expectEqual(@as(?i64, 5), ge.min);
    const bw = scanAggregate(&v, .{ .kind = .between, .lo = -5, .hi = 5 }, true);
    try std.testing.expectEqual(@as(usize, 3), bw.count);
    try std.testing.expectEqual(@as(i128, 0), bw.sum);
    try std.testing.expectEqual(@as(?i64, -5), bw.min);
    try std.testing.expectEqual(@as(?i64, 5), bw.max);
    const al = scanAggregate(&v, .{ .kind = .always }, true);
    try std.testing.expectEqual(@as(usize, 5), al.count);
    try std.testing.expectEqual(@as(i128, 10), al.sum);
    try std.testing.expectEqual(@as(usize, 1), al.null_count);
    try std.testing.expectEqual(@as(usize, 4), al.non_null);
    const nn = scanAggregate(&v, .{ .kind = .is_not_null }, true);
    try std.testing.expectEqual(@as(usize, 4), nn.count);
    try std.testing.expectEqual(@as(usize, 0), nn.null_count);
    const nv = scanAggregate(&v, .{ .kind = .never }, true);
    try std.testing.expectEqual(@as(usize, 0), nv.count);
    try std.testing.expectEqual(@as(?i64, null), nv.min);
    try std.testing.expectEqual(@as(?i64, null), nv.max);
}

test "materialized cross-column combine nulls edges and empty query" {
    const c0 = [_]?i64{ 1, 2, 3 };
    const c1 = [_]?i64{ 100, null, 300 };
    const st = try buildStripe(.{ &c0, &c1, &c0, &c0 });
    const agg = materializedAggregate(st, .{ .kind = .lt, .col = 0, .lo = 100 }, 1).?;
    try std.testing.expectEqual(@as(usize, 3), agg.count);
    try std.testing.expectEqual(@as(i128, 400), agg.sum);
    try std.testing.expectEqual(@as(?i64, 100), agg.min);
    try std.testing.expectEqual(@as(?i64, 300), agg.max);
    try std.testing.expectEqual(@as(usize, 1), agg.null_count);
    try std.testing.expectEqual(@as(usize, 2), agg.non_null);
    try std.testing.expect(materializedAggregate(st, .{ .kind = .always }, 99) == null);
    const pr = materializedAggregate(st, .{ .kind = .never }, 1).?;
    try std.testing.expectEqual(@as(usize, 0), pr.count);
    try std.testing.expectEqual(@as(i128, 0), pr.sum);
    const one: Aggregate = .{ .count = 1, .sum = 5, .min = 5, .max = 5, .non_null = 1 };
    const ce = combine(Aggregate{}, Aggregate{});
    try std.testing.expectEqual(@as(?i64, null), ce.min);
    try std.testing.expectEqual(@as(?i64, null), ce.max);
    try std.testing.expectEqual(@as(usize, 0), ce.count);
    try std.testing.expectEqual(@as(?i64, 5), combine(Aggregate{}, one).min);
    try std.testing.expectEqual(@as(?i64, 5), combine(one, Aggregate{}).max);
    try std.testing.expectEqual(@as(usize, 1), combine(one, Aggregate{}).non_null);
    const empty_q = queryMaterialized(&[_]Stripe{}, .{ .kind = .always }, 0);
    try std.testing.expectEqual(@as(usize, 0), empty_q.pruned + empty_q.materialized + empty_q.unresolved);
    try std.testing.expectEqual(@as(?i64, null), empty_q.agg.min);
    const single = buildColumn(&[_]?i64{-7});
    try std.testing.expectEqual(@as(i64, -7), single.min);
    try std.testing.expectEqual(@as(i64, -7), single.max);
    try std.testing.expectEqual(@as(i128, -7), single.sum);
    const alln = buildColumn(&[_]?i64{ null, null });
    try std.testing.expect(!alln.has_value);
    try std.testing.expectEqual(@as(usize, 2), alln.null_count);
    try std.testing.expectEqual(@as(i128, 0), alln.sum);
    const big = buildColumn(&[_]?i64{ 9223372036854775807, 9223372036854775807 });
    try std.testing.expectEqual(@as(i128, 18446744073709551614), big.sum);
    try std.testing.expectEqual(@as(i64, 9223372036854775807), big.max);
}
