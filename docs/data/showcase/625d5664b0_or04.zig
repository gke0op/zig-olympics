//! TOPIC: [systems and comptime] MVCC Snapshot-Isolation Visibility-Horizon & SSI Antidependency Checker
const std = @import("std");

pub const INF_SEQ: u64 = std.math.maxInt(u64);
pub const Status = enum { active, committed, aborted };
pub const EdgeKind = enum { rw, ww, wr };

pub const Txn = struct {
    id: u64,
    status: Status,
    begin_seq: u64,
    commit_seq: u64,
};

pub const Version = struct {
    key: u64,
    value: i64,
    xmin: u64,
    xmax: u64,
};

pub const Snapshot = struct {
    xmin: u64,
    xmax: u64,
    taken_at: u64,
    active: []const u64,
};

pub const TxnWork = struct {
    id: u64,
    begin_seq: u64,
    commit_seq: u64,
    reads: []const u64,
    writes: []const u64,
};

pub const Edge = struct {
    from: u64,
    to: u64,
    kind: EdgeKind,
    key: u64,
};

pub const HorizonStats = struct {
    horizon_seq: u64,
    prunable: usize,
    live: usize,
    xmin: u64,
};

fn findTxn(txns: []const Txn, id: u64) ?Txn {
    for (txns) |t| if (t.id == id) return t;
    return null;
}

fn findWork(work: []const TxnWork, id: u64) ?TxnWork {
    for (work) |w| if (w.id == id) return w;
    return null;
}

fn containsKey(list: []const u64, key: u64) bool {
    for (list) |x| if (x == key) return true;
    return false;
}

pub fn inActive(snap: Snapshot, id: u64) bool {
    var lo: usize = 0;
    var hi: usize = snap.active.len;
    while (lo < hi) {
        const mid: usize = lo + (hi - lo) / 2;
        if (snap.active[mid] == id) return true;
        if (snap.active[mid] < id) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return false;
}

pub fn visibilityHorizon(active: []const u64, next_id: u64) u64 {
    if (active.len == 0) return next_id;
    var m: u64 = active[0];
    for (active) |a| {
        if (a < m) m = a;
    }
    return m;
}

pub fn vacuumHorizon(active_taken: []const u64, current_seq: u64) u64 {
    if (active_taken.len == 0) return current_seq;
    var m: u64 = active_taken[0];
    for (active_taken) |a| {
        if (a < m) m = a;
    }
    return m;
}

pub fn makeSnapshot(taken_at: u64, next_id: u64, active: []const u64) Snapshot {
    return .{ .xmin = visibilityHorizon(active, next_id), .xmax = next_id, .taken_at = taken_at, .active = active };
}

pub fn isSortedActive(snap: Snapshot) bool {
    for (snap.active, 0..) |a, i| {
        if (i > 0 and a <= snap.active[i - 1]) return false;
    }
    return true;
}

pub fn isVisible(ver: Version, snap: Snapshot, txns: []const Txn, reader_id: u64) bool {
    if (ver.xmin != 0 and ver.xmin != reader_id) {
        if (ver.xmin >= snap.xmax) return false;
        if (inActive(snap, ver.xmin)) return false;
        const creator = findTxn(txns, ver.xmin) orelse return false;
        if (creator.status != .committed) return false;
        if (creator.commit_seq == 0 or creator.commit_seq > snap.taken_at) return false;
    }
    if (ver.xmax == 0) return true;
    if (ver.xmax == reader_id) return false;
    if (inActive(snap, ver.xmax)) return true;
    const deleter = findTxn(txns, ver.xmax) orelse return true;
    if (deleter.status != .committed) return true;
    if (deleter.commit_seq == 0 or deleter.commit_seq > snap.taken_at) return true;
    return false;
}

pub fn readLatest(versions: []const Version, key: u64, snap: Snapshot, txns: []const Txn, reader_id: u64) ?i64 {
    var result: ?i64 = null;
    for (versions) |v| {
        if (v.key != key) continue;
        if (isVisible(v, snap, txns, reader_id)) result = v.value;
    }
    return result;
}

pub fn canPrune(ver: Version, horizon_seq: u64, txns: []const Txn) bool {
    if (ver.xmin != 0) {
        const creator = findTxn(txns, ver.xmin) orelse return false;
        if (creator.status == .aborted) return true;
        if (creator.status == .active) return false;
    }
    if (ver.xmax == 0) return false;
    const deleter = findTxn(txns, ver.xmax) orelse return false;
    if (deleter.status != .committed) return false;
    if (deleter.commit_seq == 0) return false;
    return deleter.commit_seq <= horizon_seq;
}

pub fn pruneCount(versions: []const Version, horizon_seq: u64, txns: []const Txn) usize {
    var n: usize = 0;
    for (versions) |v| {
        if (canPrune(v, horizon_seq, txns)) n += 1;
    }
    return n;
}

pub fn horizonStats(versions: []const Version, txns: []const Txn, active_taken: []const u64, current_seq: u64, active_ids: []const u64, next_id: u64) HorizonStats {
    const hz = vacuumHorizon(active_taken, current_seq);
    const p = pruneCount(versions, hz, txns);
    return .{ .horizon_seq = hz, .prunable = p, .live = versions.len - p, .xmin = visibilityHorizon(active_ids, next_id) };
}

pub fn concurrent(a: TxnWork, b: TxnWork) bool {
    if (a.id == b.id) return false;
    return a.begin_seq < b.commit_seq and b.begin_seq < a.commit_seq;
}

pub fn buildEdges(gpa: std.mem.Allocator, work: []const TxnWork) ![]Edge {
    var list: std.ArrayList(Edge) = .empty;
    defer list.deinit(gpa);
    for (work) |a| {
        for (work) |b| {
            if (a.id == b.id) continue;
            for (a.reads) |k| {
                if (!containsKey(b.writes, k)) continue;
                if (concurrent(a, b) and b.commit_seq > a.begin_seq) {
                    try list.append(gpa, .{ .from = a.id, .to = b.id, .kind = .rw, .key = k });
                } else if (b.commit_seq != INF_SEQ and b.commit_seq <= a.begin_seq) {
                    try list.append(gpa, .{ .from = b.id, .to = a.id, .kind = .wr, .key = k });
                }
            }
            for (a.writes) |k| {
                if (!containsKey(b.writes, k)) continue;
                if (a.commit_seq < b.commit_seq and concurrent(a, b)) {
                    try list.append(gpa, .{ .from = a.id, .to = b.id, .kind = .ww, .key = k });
                }
            }
        }
    }
    return list.toOwnedSlice(gpa);
}

pub fn countKind(edges: []const Edge, kind: EdgeKind) usize {
    var n: usize = 0;
    for (edges) |e| {
        if (e.kind == kind) n += 1;
    }
    return n;
}

pub fn hasEdge(edges: []const Edge, from: u64, to: u64, kind: EdgeKind) bool {
    for (edges) |e| {
        if (e.from == from and e.to == to and e.kind == kind) return true;
    }
    return false;
}

pub fn hasCycle(gpa: std.mem.Allocator, work: []const TxnWork, edges: []const Edge) !bool {
    if (work.len == 0) return false;
    const visited = try gpa.alloc(bool, work.len);
    defer gpa.free(visited);
    for (visited) |*b| b.* = false;
    var done: usize = 0;
    while (done < work.len) {
        var progressed: bool = false;
        for (work, 0..) |w, i| {
            if (visited[i]) continue;
            var has_in: bool = false;
            for (edges) |e| {
                if (e.to != w.id) continue;
                for (work, 0..) |fw, fi| {
                    if (fw.id == e.from and !visited[fi]) {
                        has_in = true;
                        break;
                    }
                }
                if (has_in) break;
            }
            if (!has_in) {
                visited[i] = true;
                done += 1;
                progressed = true;
            }
        }
        if (!progressed) return true;
    }
    return false;
}

pub fn findDangerousPivot(work: []const TxnWork, edges: []const Edge) ?u64 {
    for (work) |p| {
        var in_from: u64 = 0;
        var out_to: u64 = 0;
        var has_in: bool = false;
        var has_out: bool = false;
        for (edges) |e| {
            if (e.kind != .rw) continue;
            if (e.to == p.id) {
                has_in = true;
                in_from = e.from;
            }
            if (e.from == p.id) {
                has_out = true;
                out_to = e.to;
            }
        }
        if (!has_in or !has_out) continue;
        if (in_from == out_to) continue;
        const pw = findWork(work, p.id) orelse continue;
        const tw = findWork(work, out_to) orelse continue;
        const ow = findWork(work, in_from) orelse continue;
        if (tw.commit_seq == INF_SEQ) continue;
        if (tw.commit_seq >= pw.commit_seq) continue;
        if (!concurrent(ow, pw)) continue;
        if (!concurrent(pw, tw)) continue;
        return p.id;
    }
    return null;
}

pub fn needsAbort(gpa: std.mem.Allocator, work: []const TxnWork, edges: []const Edge) !bool {
    if (try hasCycle(gpa, work, edges)) return true;
    return findDangerousPivot(work, edges) != null;
}

pub fn FixedChain(comptime cap: usize) type {
    return struct {
        buf: [cap]Version,
        len: usize,
        pub fn init() @This() {
            var s: @This() = undefined;
            for (&s.buf) |*v| v.* = .{ .key = 0, .value = 0, .xmin = 0, .xmax = 0 };
            s.len = 0;
            return s;
        }
        pub fn append(self: *@This(), v: Version) !void {
            if (self.len >= cap) return error.Overflow;
            self.buf[self.len] = v;
            self.len += 1;
        }
        pub fn slice(self: *const @This()) []const Version {
            return self.buf[0..self.len];
        }
        pub fn visibleCount(self: *const @This(), snap: Snapshot, txns: []const Txn, reader_id: u64) usize {
            var n: usize = 0;
            for (self.slice()) |v| {
                if (isVisible(v, snap, txns, reader_id)) n += 1;
            }
            return n;
        }
    };
}

test "visibility horizon and snapshot xmin" {
    const active = [_]u64{ 3, 5, 9 };
    const snap = makeSnapshot(20, 12, &active);
    try std.testing.expectEqual(@as(u64, 3), snap.xmin);
    try std.testing.expectEqual(@as(u64, 12), snap.xmax);
    try std.testing.expectEqual(@as(u64, 12), visibilityHorizon(&[_]u64{}, 12));
    try std.testing.expect(isSortedActive(snap));
    const unsorted = [_]u64{ 5, 3 };
    const snap2 = makeSnapshot(20, 12, &unsorted);
    try std.testing.expect(!isSortedActive(snap2));
    try std.testing.expectEqual(@as(u64, 3), snap2.xmin);
    try std.testing.expectEqual(@as(u64, 20), snap.taken_at);
    try std.testing.expectEqual(@as(u64, 7), visibilityHorizon(&[_]u64{7}, 12));
    try std.testing.expectEqual(@as(u64, 3), visibilityHorizon(&[_]u64{ 9, 5, 3 }, 12));
    try std.testing.expectEqual(@as(u64, 4), visibilityHorizon(&[_]u64{ 4, 4, 6 }, 12));
    try std.testing.expectEqual(@as(u64, 3), visibilityHorizon(&[_]u64{ 3, 5, 9 }, 12));
    try std.testing.expect(inActive(snap, 3));
    try std.testing.expect(inActive(snap, 5));
    try std.testing.expect(inActive(snap, 9));
    try std.testing.expect(!inActive(snap, 0));
    try std.testing.expect(!inActive(snap, 2));
    try std.testing.expect(!inActive(snap, 4));
    try std.testing.expect(!inActive(snap, 6));
    try std.testing.expect(!inActive(snap, 8));
    try std.testing.expect(!inActive(snap, 10));
    const empty_snap = makeSnapshot(20, 12, &[_]u64{});
    try std.testing.expect(!inActive(empty_snap, 3));
    try std.testing.expect(isSortedActive(empty_snap));
    const one = [_]u64{42};
    const one_snap = makeSnapshot(20, 50, &one);
    try std.testing.expect(isSortedActive(one_snap));
    try std.testing.expect(inActive(one_snap, 42));
    try std.testing.expect(!inActive(one_snap, 41));
    try std.testing.expect(!inActive(one_snap, 43));
    const dup = [_]u64{ 3, 3 };
    try std.testing.expect(!isSortedActive(makeSnapshot(20, 12, &dup)));
    const dup_end = [_]u64{ 3, 5, 5 };
    try std.testing.expect(!isSortedActive(makeSnapshot(20, 12, &dup_end)));
    const desc = [_]u64{ 9, 5, 3 };
    try std.testing.expect(!isSortedActive(makeSnapshot(20, 12, &desc)));
    const inc = [_]u64{ 1, 2, 3 };
    try std.testing.expect(isSortedActive(makeSnapshot(20, 12, &inc)));
}

test "snapshot isolation hides active and aborted creators" {
    const txns = [_]Txn{
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
        .{ .id = 2, .status = .committed, .begin_seq = 0, .commit_seq = 20 },
        .{ .id = 3, .status = .aborted, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 4, .status = .active, .begin_seq = 0, .commit_seq = 0 },
    };
    const active = [_]u64{ 2, 4 };
    const snap = makeSnapshot(10, 10, &active);
    const versions = [_]Version{
        .{ .key = 7, .value = 100, .xmin = 1, .xmax = 0 },
        .{ .key = 7, .value = 101, .xmin = 2, .xmax = 0 },
        .{ .key = 7, .value = 102, .xmin = 3, .xmax = 0 },
        .{ .key = 7, .value = 103, .xmin = 4, .xmax = 0 },
    };
    try std.testing.expect(isVisible(versions[0], snap, &txns, 9));
    try std.testing.expect(!isVisible(versions[1], snap, &txns, 9));
    try std.testing.expect(!isVisible(versions[2], snap, &txns, 9));
    try std.testing.expect(!isVisible(versions[3], snap, &txns, 9));
    try std.testing.expectEqual(@as(?i64, 100), readLatest(&versions, 7, snap, &txns, 9));
    try std.testing.expectEqual(@as(?i64, null), readLatest(&versions, 999, snap, &txns, 9));
    const txns_b = [_]Txn{
        .{ .id = 5, .status = .committed, .begin_seq = 0, .commit_seq = 10 },
        .{ .id = 6, .status = .committed, .begin_seq = 0, .commit_seq = 11 },
        .{ .id = 7, .status = .committed, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
    };
    const empty_active = [_]u64{};
    const snap_b = makeSnapshot(10, 10, &empty_active);
    try std.testing.expect(isVisible(.{ .key = 1, .value = 1, .xmin = 5, .xmax = 0 }, snap_b, &txns_b, 9));
    try std.testing.expect(!isVisible(.{ .key = 1, .value = 2, .xmin = 6, .xmax = 0 }, snap_b, &txns_b, 9));
    try std.testing.expect(!isVisible(.{ .key = 1, .value = 3, .xmin = 7, .xmax = 0 }, snap_b, &txns_b, 9));
    const big_snap = makeSnapshot(10, 200, &empty_active);
    try std.testing.expect(!isVisible(.{ .key = 1, .value = 4, .xmin = 99, .xmax = 0 }, big_snap, &txns_b, 9));
    try std.testing.expect(isVisible(.{ .key = 1, .value = 5, .xmin = 0, .xmax = 0 }, big_snap, &[_]Txn{}, 9));
    const act1 = [_]u64{1};
    const snap_act = makeSnapshot(10, 10, &act1);
    try std.testing.expect(!isVisible(.{ .key = 1, .value = 6, .xmin = 1, .xmax = 0 }, snap_act, &txns_b, 9));
    const chain_v = [_]Version{
        .{ .key = 7, .value = 100, .xmin = 1, .xmax = 0 },
        .{ .key = 8, .value = 999, .xmin = 1, .xmax = 0 },
        .{ .key = 7, .value = 101, .xmin = 5, .xmax = 0 },
        .{ .key = 7, .value = 102, .xmin = 6, .xmax = 0 },
    };
    try std.testing.expectEqual(@as(?i64, 101), readLatest(&chain_v, 7, snap_b, &txns_b, 9));
    try std.testing.expectEqual(@as(?i64, 999), readLatest(&chain_v, 8, snap_b, &txns_b, 9));
    try std.testing.expectEqual(@as(?i64, null), readLatest(&chain_v, 12345, snap_b, &txns_b, 9));
}

test "deleter commit timing controls visibility" {
    const txns = [_]Txn{
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
        .{ .id = 2, .status = .committed, .begin_seq = 0, .commit_seq = 7 },
        .{ .id = 3, .status = .committed, .begin_seq = 0, .commit_seq = 20 },
        .{ .id = 4, .status = .aborted, .begin_seq = 0, .commit_seq = 0 },
    };
    const active = [_]u64{};
    const snap = makeSnapshot(10, 10, &active);
    const versions = [_]Version{
        .{ .key = 10, .value = 10, .xmin = 1, .xmax = 2 },
        .{ .key = 11, .value = 11, .xmin = 1, .xmax = 3 },
        .{ .key = 12, .value = 12, .xmin = 1, .xmax = 4 },
        .{ .key = 13, .value = 13, .xmin = 1, .xmax = 0 },
    };
    try std.testing.expect(!isVisible(versions[0], snap, &txns, 9));
    try std.testing.expect(isVisible(versions[1], snap, &txns, 9));
    try std.testing.expect(isVisible(versions[2], snap, &txns, 9));
    try std.testing.expect(isVisible(versions[3], snap, &txns, 9));
    try std.testing.expectEqual(@as(?i64, null), readLatest(&versions, 10, snap, &txns, 9));
    try std.testing.expectEqual(@as(?i64, 11), readLatest(&versions, 11, snap, &txns, 9));
    const txns_d = [_]Txn{
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
        .{ .id = 10, .status = .committed, .begin_seq = 0, .commit_seq = 10 },
        .{ .id = 11, .status = .committed, .begin_seq = 0, .commit_seq = 11 },
        .{ .id = 12, .status = .committed, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 2, .status = .committed, .begin_seq = 0, .commit_seq = 7 },
    };
    const no_act = [_]u64{};
    const snap_d = makeSnapshot(10, 10, &no_act);
    try std.testing.expect(!isVisible(.{ .key = 1, .value = 1, .xmin = 1, .xmax = 10 }, snap_d, &txns_d, 9));
    try std.testing.expect(isVisible(.{ .key = 1, .value = 2, .xmin = 1, .xmax = 11 }, snap_d, &txns_d, 9));
    try std.testing.expect(isVisible(.{ .key = 1, .value = 3, .xmin = 1, .xmax = 12 }, snap_d, &txns_d, 9));
    try std.testing.expect(isVisible(.{ .key = 1, .value = 4, .xmin = 1, .xmax = 99 }, snap_d, &txns_d, 9));
    const act_d = [_]u64{2};
    const snap_da = makeSnapshot(10, 10, &act_d);
    try std.testing.expect(isVisible(.{ .key = 1, .value = 5, .xmin = 1, .xmax = 2 }, snap_da, &txns_d, 9));
    try std.testing.expect(!isVisible(.{ .key = 1, .value = 6, .xmin = 1, .xmax = 2 }, snap_d, &txns_d, 9));
}

test "own writes visible and future creators hidden" {
    const txns = [_]Txn{
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
        .{ .id = 7, .status = .active, .begin_seq = 9, .commit_seq = 0 },
        .{ .id = 8, .status = .committed, .begin_seq = 0, .commit_seq = 6 },
    };
    const active = [_]u64{};
    const snap = makeSnapshot(10, 8, &active);
    const versions = [_]Version{
        .{ .key = 20, .value = 200, .xmin = 7, .xmax = 0 },
        .{ .key = 21, .value = 201, .xmin = 7, .xmax = 7 },
        .{ .key = 22, .value = 202, .xmin = 8, .xmax = 0 },
        .{ .key = 23, .value = 203, .xmin = 1, .xmax = 0 },
    };
    try std.testing.expect(isVisible(versions[0], snap, &txns, 7));
    try std.testing.expect(!isVisible(versions[1], snap, &txns, 7));
    try std.testing.expect(!isVisible(versions[2], snap, &txns, 7));
    try std.testing.expect(isVisible(versions[3], snap, &txns, 7));
    try std.testing.expectEqual(@as(?i64, 200), readLatest(&versions, 20, snap, &txns, 7));
    try std.testing.expectEqual(@as(?i64, null), readLatest(&versions, 21, snap, &txns, 7));
    try std.testing.expect(!isVisible(versions[0], snap, &txns, 9));
    try std.testing.expect(!isVisible(.{ .key = 24, .value = 204, .xmin = 7, .xmax = 1 }, snap, &txns, 7));
    try std.testing.expect(!isVisible(.{ .key = 25, .value = 205, .xmin = 1, .xmax = 7 }, snap, &txns, 7));
    try std.testing.expect(isVisible(.{ .key = 26, .value = 206, .xmin = 0, .xmax = 0 }, snap, &txns, 7));
    try std.testing.expect(isVisible(.{ .key = 27, .value = 207, .xmin = 7, .xmax = 0 }, snap, &[_]Txn{}, 7));
    try std.testing.expect(!isVisible(.{ .key = 28, .value = 208, .xmin = 7, .xmax = 8 }, snap, &txns, 7));
    const snap9 = makeSnapshot(10, 9, &active);
    try std.testing.expect(isVisible(versions[2], snap9, &txns, 7));
    try std.testing.expect(!isVisible(versions[2], snap, &txns, 7));
}

test "vacuum horizon and prune rules" {
    const txns = [_]Txn{
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
        .{ .id = 2, .status = .committed, .begin_seq = 0, .commit_seq = 7 },
        .{ .id = 3, .status = .aborted, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 4, .status = .active, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 5, .status = .committed, .begin_seq = 0, .commit_seq = 20 },
    };
    const versions = [_]Version{
        .{ .key = 30, .value = 30, .xmin = 3, .xmax = 0 },
        .{ .key = 31, .value = 31, .xmin = 1, .xmax = 2 },
        .{ .key = 32, .value = 32, .xmin = 1, .xmax = 5 },
        .{ .key = 33, .value = 33, .xmin = 1, .xmax = 0 },
        .{ .key = 34, .value = 34, .xmin = 4, .xmax = 0 },
    };
    const taken = [_]u64{ 15, 10, 20 };
    const active_ids = [_]u64{ 4, 6 };
    try std.testing.expectEqual(@as(u64, 10), vacuumHorizon(&taken, 100));
    try std.testing.expectEqual(@as(u64, 100), vacuumHorizon(&[_]u64{}, 100));
    try std.testing.expect(canPrune(versions[0], 10, &txns));
    try std.testing.expect(canPrune(versions[1], 10, &txns));
    try std.testing.expect(!canPrune(versions[2], 10, &txns));
    try std.testing.expect(!canPrune(versions[3], 10, &txns));
    try std.testing.expect(!canPrune(versions[4], 10, &txns));
    try std.testing.expectEqual(@as(usize, 2), pruneCount(&versions, 10, &txns));
    const stats = horizonStats(&versions, &txns, &taken, 100, &active_ids, 9);
    try std.testing.expectEqual(@as(usize, 2), stats.prunable);
    try std.testing.expectEqual(@as(usize, 3), stats.live);
    try std.testing.expectEqual(@as(u64, 4), stats.xmin);
    try std.testing.expectEqual(@as(u64, 10), stats.horizon_seq);
    try std.testing.expectEqual(@as(u64, 42), vacuumHorizon(&[_]u64{42}, 100));
    try std.testing.expectEqual(@as(u64, 10), vacuumHorizon(&[_]u64{ 20, 15, 10 }, 100));
    try std.testing.expectEqual(@as(u64, 10), vacuumHorizon(&[_]u64{ 10, 10, 20 }, 100));
    const txns_p = [_]Txn{
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
        .{ .id = 10, .status = .committed, .begin_seq = 0, .commit_seq = 10 },
        .{ .id = 11, .status = .committed, .begin_seq = 0, .commit_seq = 11 },
        .{ .id = 12, .status = .committed, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 13, .status = .aborted, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 14, .status = .active, .begin_seq = 0, .commit_seq = 0 },
    };
    try std.testing.expect(canPrune(.{ .key = 1, .value = 1, .xmin = 1, .xmax = 10 }, 10, &txns_p));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 2, .xmin = 1, .xmax = 11 }, 10, &txns_p));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 3, .xmin = 1, .xmax = 12 }, 10, &txns_p));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 4, .xmin = 1, .xmax = 13 }, 10, &txns_p));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 5, .xmin = 1, .xmax = 14 }, 10, &txns_p));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 6, .xmin = 1, .xmax = 99 }, 10, &txns_p));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 7, .xmin = 99, .xmax = 10 }, 10, &txns_p));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 8, .xmin = 14, .xmax = 10 }, 10, &txns_p));
    try std.testing.expect(canPrune(.{ .key = 1, .value = 9, .xmin = 0, .xmax = 10 }, 10, &txns_p));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 10, .xmin = 0, .xmax = 0 }, 10, &txns_p));
    try std.testing.expect(canPrune(.{ .key = 1, .value = 11, .xmin = 12, .xmax = 10 }, 10, &txns_p));
    try std.testing.expect(canPrune(.{ .key = 1, .value = 12, .xmin = 13, .xmax = 0 }, 10, &txns_p));
    try std.testing.expectEqual(@as(usize, 0), pruneCount(&[_]Version{}, 10, &txns_p));
    const stats2 = horizonStats(&versions, &txns, &[_]u64{}, 7, &[_]u64{}, 42);
    try std.testing.expectEqual(@as(u64, 7), stats2.horizon_seq);
    try std.testing.expectEqual(@as(usize, 2), stats2.prunable);
    try std.testing.expectEqual(@as(usize, 3), stats2.live);
    try std.testing.expectEqual(@as(u64, 42), stats2.xmin);
}

test "comptime fixed chain capacity and visibility" {
    const Chain = FixedChain(3);
    var chain = Chain.init();
    try chain.append(.{ .key = 1, .value = 10, .xmin = 1, .xmax = 0 });
    try chain.append(.{ .key = 1, .value = 11, .xmin = 1, .xmax = 0 });
    try chain.append(.{ .key = 2, .value = 20, .xmin = 1, .xmax = 0 });
    chain.len = 3;
    try std.testing.expectEqual(@as(usize, 3), chain.slice().len);
    try std.testing.expectError(error.Overflow, chain.append(.{ .key = 3, .value = 30, .xmin = 1, .xmax = 0 }));
    const txns = [_]Txn{.{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 }};
    const active = [_]u64{};
    const snap = makeSnapshot(10, 10, &active);
    try std.testing.expectEqual(@as(usize, 3), chain.visibleCount(snap, &txns, 9));
    try std.testing.expectEqual(@as(i64, 11), chain.slice()[1].value);
    try std.testing.expectEqual(@as(i64, 10), chain.slice()[0].value);
    try std.testing.expectEqual(@as(u64, 1), chain.slice()[0].key);
    try std.testing.expectEqual(@as(u64, 1), chain.slice()[0].xmin);
    try std.testing.expectEqual(@as(u64, 0), chain.slice()[0].xmax);
    const EmptyChain = FixedChain(2);
    const empty_chain = EmptyChain.init();
    try std.testing.expectEqual(@as(usize, 0), empty_chain.len);
    try std.testing.expectEqual(@as(usize, 0), empty_chain.slice().len);
    try std.testing.expectEqual(@as(usize, 0), empty_chain.visibleCount(snap, &txns, 9));
    const OneChain = FixedChain(1);
    var one_chain = OneChain.init();
    try one_chain.append(.{ .key = 9, .value = 90, .xmin = 1, .xmax = 0 });
    try std.testing.expectEqual(@as(usize, 1), one_chain.slice().len);
    try std.testing.expectError(error.Overflow, one_chain.append(.{ .key = 9, .value = 91, .xmin = 1, .xmax = 0 }));
    try std.testing.expectEqual(@as(usize, 1), one_chain.len);
    try std.testing.expectEqual(@as(i64, 90), one_chain.slice()[0].value);
    try std.testing.expectEqual(@as(u64, 9), one_chain.slice()[0].key);
    const ZeroChain = FixedChain(0);
    var zero_chain = ZeroChain.init();
    try std.testing.expectEqual(@as(usize, 0), zero_chain.slice().len);
    try std.testing.expectError(error.Overflow, zero_chain.append(.{ .key = 1, .value = 1, .xmin = 1, .xmax = 0 }));
    try std.testing.expectEqual(@as(usize, 0), zero_chain.len);
    const MixedChain = FixedChain(4);
    var mixed = MixedChain.init();
    try mixed.append(.{ .key = 1, .value = 10, .xmin = 1, .xmax = 0 });
    try mixed.append(.{ .key = 1, .value = 11, .xmin = 99, .xmax = 0 });
    try mixed.append(.{ .key = 1, .value = 12, .xmin = 1, .xmax = 1 });
    try mixed.append(.{ .key = 2, .value = 20, .xmin = 0, .xmax = 0 });
    try std.testing.expectEqual(@as(usize, 2), mixed.visibleCount(snap, &txns, 9));
    try std.testing.expectEqual(@as(i64, 20), mixed.slice()[3].value);
    try std.testing.expectEqual(@as(u64, 0), mixed.slice()[3].xmin);
}

test "rw and wr edge construction" {
    const gpa = std.testing.allocator;
    const work = [_]TxnWork{
        .{ .id = 1, .begin_seq = 10, .commit_seq = 30, .reads = &[_]u64{100}, .writes = &[_]u64{} },
        .{ .id = 2, .begin_seq = 20, .commit_seq = 25, .reads = &[_]u64{}, .writes = &[_]u64{100} },
        .{ .id = 3, .begin_seq = 0, .commit_seq = 5, .reads = &[_]u64{}, .writes = &[_]u64{100} },
        .{ .id = 4, .begin_seq = 40, .commit_seq = 50, .reads = &[_]u64{100}, .writes = &[_]u64{} },
    };
    const edges = try buildEdges(gpa, &work);
    defer gpa.free(edges);
    try std.testing.expectEqual(@as(usize, 4), edges.len);
    try std.testing.expect(hasEdge(edges, 1, 2, .rw));
    try std.testing.expect(hasEdge(edges, 3, 1, .wr));
    try std.testing.expect(hasEdge(edges, 2, 4, .wr));
    try std.testing.expect(hasEdge(edges, 3, 4, .wr));
    try std.testing.expect(!hasEdge(edges, 1, 2, .wr));
    try std.testing.expectEqual(@as(usize, 1), countKind(edges, .rw));
    try std.testing.expectEqual(@as(usize, 3), countKind(edges, .wr));
    try std.testing.expectEqual(@as(usize, 0), countKind(edges, .ww));
    try std.testing.expect(!try hasCycle(gpa, &work, edges));
    try std.testing.expect(!try needsAbort(gpa, &work, edges));
    {
        const t1: TxnWork = .{ .id = 1, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{} };
        const t2: TxnWork = .{ .id = 2, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} };
        const t3: TxnWork = .{ .id = 3, .begin_seq = 9, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} };
        const t1b: TxnWork = .{ .id = 1, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{} };
        try std.testing.expect(!concurrent(t1, t2));
        try std.testing.expect(!concurrent(t2, t1));
        try std.testing.expect(concurrent(t1, t3));
        try std.testing.expect(concurrent(t3, t1));
        try std.testing.expect(!concurrent(t1, t1b));
        try std.testing.expect(!concurrent(work[0], work[2]));
        try std.testing.expect(!concurrent(work[2], work[3]));
    }
    {
        const wb = [_]TxnWork{
            .{ .id = 1, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{100} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{100}, .writes = &[_]u64{} },
        };
        const eb = try buildEdges(gpa, &wb);
        defer gpa.free(eb);
        try std.testing.expectEqual(@as(usize, 1), eb.len);
        try std.testing.expect(hasEdge(eb, 1, 2, .wr));
        try std.testing.expect(!hasEdge(eb, 2, 1, .rw));
        try std.testing.expect(!hasEdge(eb, 1, 2, .rw));
        try std.testing.expectEqual(@as(u64, 1), eb[0].from);
        try std.testing.expectEqual(@as(u64, 2), eb[0].to);
        try std.testing.expectEqual(@as(u64, 100), eb[0].key);
        try std.testing.expectEqual(EdgeKind.wr, eb[0].kind);
    }
    {
        const wc = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{100}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 30, .commit_seq = 40, .reads = &[_]u64{}, .writes = &[_]u64{100} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{200}, .writes = &[_]u64{} },
        };
        const ec = try buildEdges(gpa, &wc);
        defer gpa.free(ec);
        try std.testing.expectEqual(@as(usize, 0), ec.len);
    }
    {
        const ws = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{100}, .writes = &[_]u64{100} },
        };
        const es = try buildEdges(gpa, &ws);
        defer gpa.free(es);
        try std.testing.expectEqual(@as(usize, 0), es.len);
        try std.testing.expect(!hasEdge(es, 1, 1, .rw));
    }
    {
        const wd = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{100}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 15, .commit_seq = 30, .reads = &[_]u64{}, .writes = &[_]u64{100} },
        };
        const ed = try buildEdges(gpa, &wd);
        defer gpa.free(ed);
        try std.testing.expectEqual(@as(usize, 1), ed.len);
        try std.testing.expect(hasEdge(ed, 1, 2, .rw));
        try std.testing.expect(!hasEdge(ed, 2, 1, .rw));
        try std.testing.expectEqual(@as(u64, 100), ed[0].key);
        try std.testing.expectEqual(EdgeKind.rw, ed[0].kind);
    }
    {
        const wi = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{100}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 15, .commit_seq = INF_SEQ, .reads = &[_]u64{}, .writes = &[_]u64{100} },
        };
        const ei = try buildEdges(gpa, &wi);
        defer gpa.free(ei);
        try std.testing.expectEqual(@as(usize, 1), ei.len);
        try std.testing.expect(hasEdge(ei, 1, 2, .rw));
        try std.testing.expectEqual(@as(u64, 100), ei[0].key);
    }
    {
        const winf2 = [_]TxnWork{
            .{ .id = 1, .begin_seq = INF_SEQ, .commit_seq = INF_SEQ, .reads = &[_]u64{100}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 0, .commit_seq = INF_SEQ, .reads = &[_]u64{}, .writes = &[_]u64{100} },
        };
        const einf2 = try buildEdges(gpa, &winf2);
        defer gpa.free(einf2);
        try std.testing.expectEqual(@as(usize, 0), einf2.len);
    }
    {
        const eempty = try buildEdges(gpa, &[_]TxnWork{});
        defer gpa.free(eempty);
        try std.testing.expectEqual(@as(usize, 0), eempty.len);
    }
}

test "ww edge for concurrent writers" {
    const gpa = std.testing.allocator;
    const work = [_]TxnWork{
        .{ .id = 1, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{5} },
        .{ .id = 2, .begin_seq = 15, .commit_seq = 30, .reads = &[_]u64{}, .writes = &[_]u64{5} },
    };
    const edges = try buildEdges(gpa, &work);
    defer gpa.free(edges);
    try std.testing.expectEqual(@as(usize, 1), edges.len);
    try std.testing.expect(hasEdge(edges, 1, 2, .ww));
    try std.testing.expect(!hasEdge(edges, 2, 1, .ww));
    try std.testing.expectEqual(@as(usize, 1), countKind(edges, .ww));
    try std.testing.expect(concurrent(work[0], work[1]));
    try std.testing.expect(!concurrent(work[0], work[0]));
    {
        const we = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{5} },
            .{ .id = 2, .begin_seq = 15, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{5} },
        };
        const ee = try buildEdges(gpa, &we);
        defer gpa.free(ee);
        try std.testing.expect(concurrent(we[0], we[1]));
        try std.testing.expectEqual(@as(usize, 0), ee.len);
        try std.testing.expectEqual(@as(usize, 0), countKind(ee, .ww));
    }
    {
        const w3 = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{5} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 30, .reads = &[_]u64{}, .writes = &[_]u64{5} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 40, .reads = &[_]u64{}, .writes = &[_]u64{5} },
        };
        const e3 = try buildEdges(gpa, &w3);
        defer gpa.free(e3);
        try std.testing.expectEqual(@as(usize, 3), e3.len);
        try std.testing.expect(hasEdge(e3, 1, 2, .ww));
        try std.testing.expect(hasEdge(e3, 1, 3, .ww));
        try std.testing.expect(hasEdge(e3, 2, 3, .ww));
        try std.testing.expect(!hasEdge(e3, 2, 1, .ww));
        try std.testing.expect(!hasEdge(e3, 3, 2, .ww));
        try std.testing.expect(!hasEdge(e3, 3, 1, .ww));
        try std.testing.expectEqual(@as(usize, 3), countKind(e3, .ww));
        try std.testing.expectEqual(@as(u64, 2), e3[2].from);
        try std.testing.expectEqual(@as(u64, 3), e3[2].to);
        try std.testing.expectEqual(@as(u64, 5), e3[2].key);
        try std.testing.expectEqual(EdgeKind.ww, e3[2].kind);
    }
    {
        const wseq = [_]TxnWork{
            .{ .id = 1, .begin_seq = 0, .commit_seq = 5, .reads = &[_]u64{}, .writes = &[_]u64{5} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{5} },
            .{ .id = 3, .begin_seq = 20, .commit_seq = 30, .reads = &[_]u64{}, .writes = &[_]u64{5} },
        };
        const eseq = try buildEdges(gpa, &wseq);
        defer gpa.free(eseq);
        try std.testing.expectEqual(@as(usize, 0), eseq.len);
        try std.testing.expect(!concurrent(wseq[0], wseq[1]));
        try std.testing.expect(!concurrent(wseq[1], wseq[2]));
    }
}

test "dependency cycle detection" {
    const gpa = std.testing.allocator;
    const work = [_]TxnWork{
        .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{1}, .writes = &[_]u64{3} },
        .{ .id = 2, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{2}, .writes = &[_]u64{1} },
        .{ .id = 3, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{3}, .writes = &[_]u64{2} },
    };
    const edges = try buildEdges(gpa, &work);
    defer gpa.free(edges);
    try std.testing.expectEqual(@as(usize, 3), edges.len);
    try std.testing.expectEqual(@as(usize, 3), countKind(edges, .rw));
    try std.testing.expect(hasEdge(edges, 1, 2, .rw));
    try std.testing.expect(hasEdge(edges, 2, 3, .rw));
    try std.testing.expect(hasEdge(edges, 3, 1, .rw));
    try std.testing.expect(try hasCycle(gpa, &work, edges));
    try std.testing.expect(try needsAbort(gpa, &work, edges));
    {
        try std.testing.expect(!try hasCycle(gpa, &[_]TxnWork{}, &[_]Edge{}));
        const w1 = [_]TxnWork{.{ .id = 1, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{} }};
        try std.testing.expect(!try hasCycle(gpa, &w1, &[_]Edge{}));
        const self_loop = [_]Edge{.{ .from = 1, .to = 1, .kind = .rw, .key = 1 }};
        try std.testing.expect(try hasCycle(gpa, &w1, &self_loop));
        try std.testing.expect(try needsAbort(gpa, &w1, &self_loop));
    }
    {
        const w2 = [_]TxnWork{
            .{ .id = 1, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 3, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 4, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{} },
        };
        const cyc2 = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 1 },
            .{ .from = 2, .to = 1, .kind = .rw, .key = 1 },
        };
        try std.testing.expect(try hasCycle(gpa, &w2, &cyc2));
        const diamond = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 1 },
            .{ .from = 1, .to = 3, .kind = .rw, .key = 1 },
            .{ .from = 2, .to = 4, .kind = .rw, .key = 1 },
            .{ .from = 3, .to = 4, .kind = .rw, .key = 1 },
        };
        try std.testing.expect(!try hasCycle(gpa, &w2, &diamond));
        try std.testing.expect(!try needsAbort(gpa, &w2, &diamond));
        const disc = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 1 },
            .{ .from = 3, .to = 4, .kind = .rw, .key = 1 },
            .{ .from = 4, .to = 3, .kind = .rw, .key = 1 },
        };
        try std.testing.expect(try hasCycle(gpa, &w2, &disc));
        const entry = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 1 },
            .{ .from = 2, .to = 3, .kind = .rw, .key = 1 },
            .{ .from = 3, .to = 2, .kind = .rw, .key = 1 },
        };
        try std.testing.expect(try hasCycle(gpa, &w2, &entry));
        const unknown_edge = [_]Edge{.{ .from = 99, .to = 1, .kind = .rw, .key = 1 }};
        try std.testing.expect(!try hasCycle(gpa, &w2, &unknown_edge));
    }
}

test "SSI dangerous pivot aborts" {
    const gpa = std.testing.allocator;
    const work = [_]TxnWork{
        .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{100}, .writes = &[_]u64{} },
        .{ .id = 2, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{200}, .writes = &[_]u64{100} },
        .{ .id = 3, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{200} },
    };
    const edges = try buildEdges(gpa, &work);
    defer gpa.free(edges);
    try std.testing.expectEqual(@as(usize, 2), edges.len);
    try std.testing.expect(hasEdge(edges, 1, 2, .rw));
    try std.testing.expect(hasEdge(edges, 2, 3, .rw));
    try std.testing.expectEqual(@as(?u64, 2), findDangerousPivot(&work, edges));
    try std.testing.expect(!try hasCycle(gpa, &work, edges));
    try std.testing.expect(try needsAbort(gpa, &work, edges));
    {
        const weq = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{100}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{200}, .writes = &[_]u64{100} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{200} },
        };
        const eeq = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 100 },
            .{ .from = 2, .to = 3, .kind = .rw, .key = 200 },
        };
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&weq, &eeq));
        try std.testing.expect(!try needsAbort(gpa, &weq, &eeq));
    }
    {
        const wio = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{} },
        };
        const eio = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 1 },
            .{ .from = 2, .to = 1, .kind = .rw, .key = 2 },
        };
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&wio, &eio));
    }
    {
        const wbase = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} },
        };
        const eww = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .ww, .key = 100 },
            .{ .from = 2, .to = 3, .kind = .ww, .key = 200 },
        };
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&wbase, &eww));
        try std.testing.expect(!try needsAbort(gpa, &wbase, &eww));
        const ein = [_]Edge{.{ .from = 1, .to = 2, .kind = .rw, .key = 100 }};
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&wbase, &ein));
        const eout = [_]Edge{.{ .from = 2, .to = 3, .kind = .rw, .key = 200 }};
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&wbase, &eout));
        const enone = [_]Edge{};
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&wbase, &enone));
    }
    {
        const wnc1 = [_]TxnWork{
            .{ .id = 1, .begin_seq = 0, .commit_seq = 5, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} },
        };
        const enc1 = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 100 },
            .{ .from = 2, .to = 3, .kind = .rw, .key = 200 },
        };
        try std.testing.expect(!concurrent(wnc1[0], wnc1[1]));
        try std.testing.expect(concurrent(wnc1[1], wnc1[2]));
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&wnc1, &enc1));
    }
    {
        const wnc2 = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 3, .begin_seq = 0, .commit_seq = 5, .reads = &[_]u64{}, .writes = &[_]u64{} },
        };
        const enc2 = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 100 },
            .{ .from = 2, .to = 3, .kind = .rw, .key = 200 },
        };
        try std.testing.expect(concurrent(wnc2[0], wnc2[1]));
        try std.testing.expect(!concurrent(wnc2[1], wnc2[2]));
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&wnc2, &enc2));
    }
    {
        const wtwo = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 4, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 5, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 6, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} },
        };
        const etwo = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 1 },
            .{ .from = 2, .to = 3, .kind = .rw, .key = 2 },
            .{ .from = 4, .to = 5, .kind = .rw, .key = 3 },
            .{ .from = 5, .to = 6, .kind = .rw, .key = 4 },
        };
        try std.testing.expectEqual(@as(?u64, 5), findDangerousPivot(&wtwo, &etwo));
    }
    {
        const wboth = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 4, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 5, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 6, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} },
        };
        const eboth = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 1 },
            .{ .from = 2, .to = 3, .kind = .rw, .key = 2 },
            .{ .from = 4, .to = 5, .kind = .rw, .key = 3 },
            .{ .from = 5, .to = 6, .kind = .rw, .key = 4 },
        };
        try std.testing.expectEqual(@as(?u64, 2), findDangerousPivot(&wboth, &eboth));
    }
    {
        const winf = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = INF_SEQ, .reads = &[_]u64{}, .writes = &[_]u64{} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = INF_SEQ, .reads = &[_]u64{}, .writes = &[_]u64{} },
        };
        const einf = [_]Edge{
            .{ .from = 1, .to = 2, .kind = .rw, .key = 1 },
            .{ .from = 2, .to = 3, .kind = .rw, .key = 2 },
        };
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&winf, &einf));
    }
}

test "SSI pivot requires successor commits first" {
    const gpa = std.testing.allocator;
    const work = [_]TxnWork{
        .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{100}, .writes = &[_]u64{} },
        .{ .id = 2, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{200}, .writes = &[_]u64{100} },
        .{ .id = 3, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{200} },
    };
    const edges = try buildEdges(gpa, &work);
    defer gpa.free(edges);
    try std.testing.expectEqual(@as(usize, 2), edges.len);
    try std.testing.expect(hasEdge(edges, 1, 2, .rw));
    try std.testing.expect(hasEdge(edges, 2, 3, .rw));
    try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&work, edges));
    try std.testing.expect(!try hasCycle(gpa, &work, edges));
    try std.testing.expect(!try needsAbort(gpa, &work, edges));
    {
        const wb = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{100}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{200}, .writes = &[_]u64{100} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 49, .reads = &[_]u64{}, .writes = &[_]u64{200} },
        };
        const eb = try buildEdges(gpa, &wb);
        defer gpa.free(eb);
        try std.testing.expectEqual(@as(usize, 2), eb.len);
        try std.testing.expectEqual(@as(u64, 100), eb[0].key);
        try std.testing.expectEqual(@as(u64, 200), eb[1].key);
        try std.testing.expectEqual(@as(?u64, 2), findDangerousPivot(&wb, eb));
        try std.testing.expect(try needsAbort(gpa, &wb, eb));
    }
    {
        const wc = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{100}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{200}, .writes = &[_]u64{100} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{}, .writes = &[_]u64{200} },
        };
        const ec = try buildEdges(gpa, &wc);
        defer gpa.free(ec);
        try std.testing.expectEqual(@as(usize, 2), ec.len);
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&wc, ec));
        try std.testing.expect(!try needsAbort(gpa, &wc, ec));
    }
    {
        const wd = [_]TxnWork{
            .{ .id = 1, .begin_seq = 10, .commit_seq = 100, .reads = &[_]u64{100}, .writes = &[_]u64{} },
            .{ .id = 2, .begin_seq = 10, .commit_seq = 50, .reads = &[_]u64{200}, .writes = &[_]u64{100} },
            .{ .id = 3, .begin_seq = 10, .commit_seq = 51, .reads = &[_]u64{}, .writes = &[_]u64{200} },
        };
        const ed = try buildEdges(gpa, &wd);
        defer gpa.free(ed);
        try std.testing.expectEqual(@as(?u64, null), findDangerousPivot(&wd, ed));
        try std.testing.expect(!try needsAbort(gpa, &wd, ed));
    }
}

test "helpers countKind hasEdge and empty inputs" {
    const edges = [_]Edge{
        .{ .from = 1, .to = 2, .kind = .rw, .key = 10 },
        .{ .from = 2, .to = 3, .kind = .ww, .key = 20 },
        .{ .from = 3, .to = 1, .kind = .wr, .key = 30 },
        .{ .from = 1, .to = 3, .kind = .rw, .key = 40 },
    };
    try std.testing.expectEqual(@as(usize, 2), countKind(&edges, .rw));
    try std.testing.expectEqual(@as(usize, 1), countKind(&edges, .ww));
    try std.testing.expectEqual(@as(usize, 1), countKind(&edges, .wr));
    try std.testing.expectEqual(@as(usize, 0), countKind(&[_]Edge{}, .rw));
    try std.testing.expect(hasEdge(&edges, 1, 2, .rw));
    try std.testing.expect(hasEdge(&edges, 1, 3, .rw));
    try std.testing.expect(!hasEdge(&edges, 2, 1, .rw));
    try std.testing.expect(!hasEdge(&edges, 1, 2, .ww));
    try std.testing.expect(!hasEdge(&edges, 1, 2, .wr));
    try std.testing.expect(!hasEdge(&edges, 9, 9, .rw));
    try std.testing.expect(!hasEdge(&[_]Edge{}, 1, 2, .rw));
    const txns = [_]Txn{.{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 }};
    const act = [_]u64{};
    const snap = makeSnapshot(10, 10, &act);
    const vers = [_]Version{
        .{ .key = 5, .value = 50, .xmin = 1, .xmax = 0 },
        .{ .key = 5, .value = 51, .xmin = 1, .xmax = 0 },
        .{ .key = 6, .value = 60, .xmin = 1, .xmax = 0 },
    };
    try std.testing.expectEqual(@as(?i64, 51), readLatest(&vers, 5, snap, &txns, 9));
    try std.testing.expectEqual(@as(?i64, 60), readLatest(&vers, 6, snap, &txns, 9));
    try std.testing.expectEqual(@as(?i64, null), readLatest(&vers, 7, snap, &txns, 9));
    try std.testing.expectEqual(@as(usize, 0), pruneCount(&[_]Version{}, 10, &txns));
    const stats = horizonStats(&[_]Version{}, &txns, &[_]u64{}, 33, &[_]u64{}, 44);
    try std.testing.expectEqual(@as(u64, 33), stats.horizon_seq);
    try std.testing.expectEqual(@as(usize, 0), stats.prunable);
    try std.testing.expectEqual(@as(usize, 0), stats.live);
    try std.testing.expectEqual(@as(u64, 44), stats.xmin);
}

test "extra horizon minima" {
    try std.testing.expectEqual(@as(u64, 99), vacuumHorizon(&[_]u64{}, 99));
    try std.testing.expectEqual(@as(u64, 7), vacuumHorizon(&[_]u64{7}, 99));
    try std.testing.expectEqual(@as(u64, 3), vacuumHorizon(&[_]u64{ 9, 3, 5 }, 99));
    try std.testing.expectEqual(@as(u64, 55), visibilityHorizon(&[_]u64{}, 55));
    try std.testing.expectEqual(@as(u64, 2), visibilityHorizon(&[_]u64{ 8, 2, 4 }, 55));
}

test "extra inActive boundaries" {
    const act = [_]u64{ 2, 4, 6, 8, 10 };
    const snap = makeSnapshot(100, 20, &act);
    try std.testing.expect(inActive(snap, 2));
    try std.testing.expect(inActive(snap, 10));
    try std.testing.expect(inActive(snap, 6));
    try std.testing.expect(!inActive(snap, 1));
    try std.testing.expect(!inActive(snap, 11));
    try std.testing.expect(!inActive(snap, 5));
}

test "extra sorted active cases" {
    try std.testing.expect(isSortedActive(makeSnapshot(1, 9, &[_]u64{})));
    try std.testing.expect(isSortedActive(makeSnapshot(1, 9, &[_]u64{5})));
    try std.testing.expect(isSortedActive(makeSnapshot(1, 9, &[_]u64{ 1, 2, 3 })));
    try std.testing.expect(!isSortedActive(makeSnapshot(1, 9, &[_]u64{ 1, 1 })));
    try std.testing.expect(!isSortedActive(makeSnapshot(1, 9, &[_]u64{ 3, 2 })));
}

test "extra readLatest last visible wins" {
    const txns = [_]Txn{.{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 }};
    const act = [_]u64{};
    const snap = makeSnapshot(10, 10, &act);
    const vers = [_]Version{
        .{ .key = 1, .value = 10, .xmin = 1, .xmax = 0 },
        .{ .key = 1, .value = 11, .xmin = 1, .xmax = 0 },
        .{ .key = 1, .value = 12, .xmin = 99, .xmax = 0 },
    };
    try std.testing.expect(isVisible(vers[0], snap, &txns, 9));
    try std.testing.expect(!isVisible(vers[2], snap, &txns, 9));
    try std.testing.expectEqual(@as(?i64, 11), readLatest(&vers, 1, snap, &txns, 9));
    try std.testing.expectEqual(@as(?i64, null), readLatest(&vers, 2, snap, &txns, 9));
}

test "extra canPrune aborted and boundary" {
    const txns = [_]Txn{
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
        .{ .id = 2, .status = .committed, .begin_seq = 0, .commit_seq = 10 },
        .{ .id = 3, .status = .aborted, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 4, .status = .active, .begin_seq = 0, .commit_seq = 0 },
    };
    try std.testing.expect(canPrune(.{ .key = 1, .value = 1, .xmin = 3, .xmax = 0 }, 10, &txns));
    try std.testing.expect(canPrune(.{ .key = 1, .value = 2, .xmin = 1, .xmax = 2 }, 10, &txns));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 3, .xmin = 1, .xmax = 2 }, 9, &txns));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 4, .xmin = 4, .xmax = 0 }, 10, &txns));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 5, .xmin = 1, .xmax = 0 }, 10, &txns));
    try std.testing.expect(!canPrune(.{ .key = 1, .value = 6, .xmin = 99, .xmax = 2 }, 10, &txns));
}

test "extra concurrent boundaries" {
    const t1: TxnWork = .{ .id = 1, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{} };
    const t2: TxnWork = .{ .id = 2, .begin_seq = 10, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} };
    const t3: TxnWork = .{ .id = 3, .begin_seq = 9, .commit_seq = 20, .reads = &[_]u64{}, .writes = &[_]u64{} };
    const t1b: TxnWork = .{ .id = 1, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{}, .writes = &[_]u64{} };
    try std.testing.expect(!concurrent(t1, t2));
    try std.testing.expect(!concurrent(t2, t1));
    try std.testing.expect(concurrent(t1, t3));
    try std.testing.expect(concurrent(t3, t1));
    try std.testing.expect(!concurrent(t1, t1b));
}

test "extra countKind and hasEdge kinds" {
    const edges = [_]Edge{
        .{ .from = 1, .to = 2, .kind = .rw, .key = 10 },
        .{ .from = 1, .to = 2, .kind = .ww, .key = 10 },
        .{ .from = 2, .to = 3, .kind = .rw, .key = 20 },
    };
    try std.testing.expectEqual(@as(usize, 2), countKind(&edges, .rw));
    try std.testing.expectEqual(@as(usize, 1), countKind(&edges, .ww));
    try std.testing.expectEqual(@as(usize, 0), countKind(&edges, .wr));
    try std.testing.expect(hasEdge(&edges, 1, 2, .ww));
    try std.testing.expect(!hasEdge(&edges, 2, 1, .rw));
    try std.testing.expect(!hasEdge(&edges, 1, 2, .wr));
}

test "extra fixed chain capacity two" {
    const txns = [_]Txn{.{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 }};
    const act = [_]u64{};
    const snap = makeSnapshot(10, 10, &act);
    const Chain = FixedChain(2);
    var chain = Chain.init();
    try chain.append(.{ .key = 5, .value = 50, .xmin = 1, .xmax = 0 });
    try chain.append(.{ .key = 5, .value = 51, .xmin = 1, .xmax = 0 });
    try std.testing.expectEqual(@as(usize, 2), chain.len);
    try std.testing.expectEqual(@as(usize, 2), chain.slice().len);
    try std.testing.expectEqual(@as(i64, 51), chain.slice()[1].value);
    try std.testing.expectError(error.Overflow, chain.append(.{ .key = 5, .value = 52, .xmin = 1, .xmax = 0 }));
    try std.testing.expectEqual(@as(usize, 2), chain.visibleCount(snap, &txns, 9));
    const Empty = FixedChain(1);
    const empty = Empty.init();
    try std.testing.expectEqual(@as(usize, 0), empty.visibleCount(snap, &txns, 9));
}

test "extra horizonStats prune counts" {
    const txns = [_]Txn{
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
        .{ .id = 3, .status = .aborted, .begin_seq = 0, .commit_seq = 0 },
    };
    const vers = [_]Version{
        .{ .key = 1, .value = 1, .xmin = 3, .xmax = 0 },
        .{ .key = 2, .value = 2, .xmin = 1, .xmax = 0 },
    };
    const stats = horizonStats(&vers, &txns, &[_]u64{}, 20, &[_]u64{}, 30);
    try std.testing.expectEqual(@as(u64, 20), stats.horizon_seq);
    try std.testing.expectEqual(@as(usize, 1), stats.prunable);
    try std.testing.expectEqual(@as(usize, 1), stats.live);
    try std.testing.expectEqual(@as(u64, 30), stats.xmin);
    const empty_stats = horizonStats(&[_]Version{}, &txns, &[_]u64{}, 33, &[_]u64{}, 44);
    try std.testing.expectEqual(@as(usize, 0), empty_stats.prunable);
    try std.testing.expectEqual(@as(u64, 44), empty_stats.xmin);
}

test "extra deleter status visibility" {
    const txns = [_]Txn{
        .{ .id = 1, .status = .committed, .begin_seq = 0, .commit_seq = 5 },
        .{ .id = 2, .status = .active, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 3, .status = .aborted, .begin_seq = 0, .commit_seq = 0 },
        .{ .id = 4, .status = .committed, .begin_seq = 0, .commit_seq = 7 },
    };
    const act = [_]u64{};
    const snap = makeSnapshot(10, 10, &act);
    try std.testing.expect(isVisible(.{ .key = 1, .value = 1, .xmin = 1, .xmax = 2 }, snap, &txns, 9));
    try std.testing.expect(isVisible(.{ .key = 1, .value = 2, .xmin = 1, .xmax = 3 }, snap, &txns, 9));
    try std.testing.expect(!isVisible(.{ .key = 1, .value = 3, .xmin = 1, .xmax = 4 }, snap, &txns, 9));
    try std.testing.expect(isVisible(.{ .key = 1, .value = 4, .xmin = 1, .xmax = 0 }, snap, &txns, 9));
    try std.testing.expect(isVisible(.{ .key = 1, .value = 5, .xmin = 1, .xmax = 99 }, snap, &txns, 9));
}

test "extra buildEdges empty and single" {
    const gpa = std.testing.allocator;
    const e0 = try buildEdges(gpa, &[_]TxnWork{});
    defer gpa.free(e0);
    try std.testing.expectEqual(@as(usize, 0), e0.len);
    try std.testing.expectEqual(@as(usize, 0), countKind(e0, .rw));
    try std.testing.expect(!hasEdge(e0, 1, 2, .rw));
    const w = [_]TxnWork{.{ .id = 1, .begin_seq = 0, .commit_seq = 10, .reads = &[_]u64{1}, .writes = &[_]u64{1} }};
    const e1 = try buildEdges(gpa, &w);
    defer gpa.free(e1);
    try std.testing.expectEqual(@as(usize, 0), e1.len);
    try std.testing.expect(!hasEdge(e1, 1, 1, .ww));
}
