//! grader.zig — Pure Zig 0.17.0 Mechanical 6-Gate Grader, 12-Mutant Engine,
//! and Zero-Copy Optional `gram_u.npy` 13-Gram Corpus + Cross-Submission Originality Verifier.
//!
//! Can be imported directly in-process by `forge.zig` (sharing a single OS MemoryMap of
//! the optional `gram_u.npy` index across all worker threads) or compiled standalone:
//!   zig build-exe src/grader.zig -O ReleaseFast -femit-bin=bin/grader

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const TOKCAP: f64 = 12000.0;
pub const BPT: f64 = 3.27;
pub const ROLLING_PRIME: u64 = 1099511628211;
pub const ROLLING_POW12: u64 = blk: {
    var p: u64 = 1;
    for (0..12) |_| p *%= ROLLING_PRIME;
    break :blk p;
};

pub const SpinMutex = struct {
    state: std.atomic.Value(u32) = .init(0),

    pub fn lock(m: *SpinMutex) void {
        var spins: usize = 0;
        while (m.state.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            spins += 1;
            if (spins < 64) {
                std.atomic.spinLoopHint();
            } else {
                std.Thread.yield() catch {};
            }
        }
    }

    pub fn unlock(m: *SpinMutex) void {
        m.state.store(0, .release);
    }
};

pub const AcceptedEntry = struct {
    label: []u8,
    grams: []u64,
};

pub const CorpusIndex = struct {
    gpa: Allocator,
    gram_file: ?Io.File = null,
    gram_mmap: ?Io.File.MemoryMap = null,
    gram_u: []align(1) const u64 = &.{},
    acc_mutex: SpinMutex = .{},
    accepted: std.ArrayList(AcceptedEntry) = .empty,

    /// Initializes the originality index. `gram_u_path` is strictly optional: if `null`,
    /// empty, or missing on disk, corpus 13-gram matching is skipped gracefully while
    /// cross-submission Jaccard verification against `accepted_dirs` still runs.
    pub fn init(gpa: Allocator, io: Io, gram_u_path: ?[]const u8, accepted_dirs: []const []const u8) !CorpusIndex {
        var idx: CorpusIndex = .{ .gpa = gpa };
        errdefer idx.deinit(io);

        if (gram_u_path) |gp| {
            if (gp.len > 0) {
                if (Io.Dir.cwd().openFile(io, gp, .{ .mode = .read_only })) |f| {
                    if (f.stat(io)) |st| {
                        if (st.size > 0) {
                            if (Io.File.MemoryMap.create(io, f, .{
                                .len = @intCast(st.size),
                                .protection = .{ .read = true, .write = false },
                                .populate = false,
                            })) |mm| {
                                if (parseNpyU64Slice(mm.memory[0..@intCast(st.size)])) |slice_u| {
                                    idx.gram_file = f;
                                    idx.gram_mmap = mm;
                                    idx.gram_u = slice_u;
                                } else |_| {
                                    var mm_mut = mm;
                                    mm_mut.destroy(io);
                                    f.close(io);
                                }
                            } else |_| {
                                f.close(io);
                            }
                        } else {
                            f.close(io);
                        }
                    } else |_| {
                        f.close(io);
                    }
                } else |_| {}
            }
        }

        for (accepted_dirs) |adir| {
            idx.loadAcceptedDir(io, adir) catch {};
        }
        return idx;
    }

    pub fn loadAcceptedDir(idx: *CorpusIndex, io: Io, dir_path: []const u8) !void {
        var d = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return;
        defer d.close(io);

        var it = d.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file) continue;
            if (!std.mem.endsWith(u8, entry.name, ".npy")) continue;
            const full_p = try std.fmt.allocPrint(idx.gpa, "{s}/{s}", .{ dir_path, entry.name });
            defer idx.gpa.free(full_p);
            const raw = Io.Dir.cwd().readFileAlloc(io, full_p, idx.gpa, .limited(64 * 1024 * 1024)) catch continue;
            defer idx.gpa.free(raw);
            const slice_u = parseNpyU64Slice(raw) catch continue;
            const copy_u = try idx.gpa.alloc(u64, slice_u.len);
            for (0..slice_u.len) |i| copy_u[i] = slice_u[i];
            const stem = entry.name[0 .. entry.name.len - 4];
            const lbl = try idx.gpa.dupe(u8, stem);
            idx.acc_mutex.lock();
            defer idx.acc_mutex.unlock();
            try idx.accepted.append(idx.gpa, .{ .label = lbl, .grams = copy_u });
        }
    }

    pub fn addAccepted(idx: *CorpusIndex, label: []const u8, grams_sorted_unique: []const u64) !void {
        const lbl = try idx.gpa.dupe(u8, label);
        errdefer idx.gpa.free(lbl);
        const gcopy = try idx.gpa.dupe(u64, grams_sorted_unique);
        errdefer idx.gpa.free(gcopy);
        idx.acc_mutex.lock();
        defer idx.acc_mutex.unlock();
        try idx.accepted.append(idx.gpa, .{ .label = lbl, .grams = gcopy });
    }

    pub fn deinit(idx: *CorpusIndex, io: Io) void {
        if (idx.gram_mmap) |*mm| mm.destroy(io);
        if (idx.gram_file) |f| f.close(io);
        for (idx.accepted.items) |e| {
            idx.gpa.free(e.label);
            idx.gpa.free(e.grams);
        }
        idx.accepted.deinit(idx.gpa);
    }
};

/// Parse a `.npy` little-endian `u64` (`<u8`) buffer into a zero-copy unaligned `u64` slice.
pub fn parseNpyU64Slice(raw: []const u8) ![]align(1) const u64 {
    if (raw.len < 10 or !std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.InvalidNpyMagic;
    const major = raw[6];
    var data_off: usize = 0;
    if (major == 1) {
        const hlen: usize = std.mem.readInt(u16, raw[8..10], .little);
        data_off = 10 + hlen;
    } else if (major >= 2) {
        if (raw.len < 12) return error.InvalidNpyHeader;
        const hlen: usize = std.mem.readInt(u32, raw[8..12], .little);
        data_off = 12 + hlen;
    } else return error.UnsupportedNpyVersion;

    if (data_off > raw.len) return error.TruncatedNpy;
    const payload = raw[data_off..];
    if (payload.len % 8 != 0) return error.MisalignedNpyPayload;
    return std.mem.bytesAsSlice(u64, payload);
}

/// Write sorted unique `u64` 13-grams as a standard NumPy v1.0 `.npy` (`<u8`) file.
pub fn writeNpyU64File(io: Io, path: []const u8, data: []const u64) !void {
    var hdr_buf: [256]u8 = @splat(' ');
    @memcpy(hdr_buf[0..8], "\x93NUMPY\x01\x00");
    var dict_buf: [192]u8 = undefined;
    const dict_str = try std.fmt.bufPrint(&dict_buf, "{{'descr': '<u8', 'fortran_order': False, 'shape': ({d},), }}", .{data.len});
    // Total prefix (10 + hlen) must be divisible by 64
    const raw_len = 10 + dict_str.len + 1;
    const total_hdr = ((raw_len + 63) / 64) * 64;
    const hlen: u16 = @intCast(total_hdr - 10);
    std.mem.writeInt(u16, hdr_buf[8..10], hlen, .little);
    @memcpy(hdr_buf[10 .. 10 + dict_str.len], dict_str);
    hdr_buf[total_hdr - 1] = '\n';

    var file = try Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, hdr_buf[0..total_hdr]);

    if (builtin.cpu.arch.endian() == .little) {
        try file.writeStreamingAll(io, std.mem.sliceAsBytes(data));
    } else {
        var chunk: [512]u8 = undefined;
        var idx: usize = 0;
        while (idx < data.len) {
            const batch = @min(64, data.len - idx);
            for (0..batch) |k| {
                std.mem.writeInt(u64, chunk[k * 8 ..][0..8], data[idx + k], .little);
            }
            try file.writeStreamingAll(io, chunk[0 .. batch * 8]);
            idx += batch;
        }
    }
}

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isIdentCont(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9');
}

fn isHexOrUnderscore(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F') or c == '_';
}

fn isDigitDotUnderscore(c: u8) bool {
    return (c >= '0' and c <= '9') or c == '_' or c == '.';
}

fn isUnicodeSpace(cp: u21) bool {
    return switch (cp) {
        ' ', '\t', '\n', '\r', 0x0b, 0x0c, 0x1c, 0x1d, 0x1e, 0x1f, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

/// Tokenize source text matching the corpus regex:
/// `[A-Za-z_][A-Za-z0-9_]*|0x[0-9a-fA-F_]+|\d[\d_.]*|\S`
pub fn tokenizeCorpusExact(gpa: Allocator, text: []const u8) ![][]const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer list.deinit(gpa);

    var i: usize = 0;
    while (i < text.len) {
        const b = text[i];
        if (b < 0x80) {
            if (b == ' ' or b == '\t' or b == '\n' or b == '\r' or b == 0x0b or b == 0x0c or (b >= 0x1c and b <= 0x1f)) {
                i += 1;
                continue;
            }
            if (isIdentStart(b)) {
                const st = i;
                i += 1;
                while (i < text.len and isIdentCont(text[i])) : (i += 1) {}
                try list.append(gpa, text[st..i]);
                continue;
            }
            if (b == '0' and i + 2 < text.len and text[i + 1] == 'x' and isHexOrUnderscore(text[i + 2])) {
                const st = i;
                i += 2;
                while (i < text.len and isHexOrUnderscore(text[i])) : (i += 1) {}
                try list.append(gpa, text[st..i]);
                continue;
            }
            if (b >= '0' and b <= '9') {
                const st = i;
                i += 1;
                while (i < text.len and isDigitDotUnderscore(text[i])) : (i += 1) {}
                try list.append(gpa, text[st..i]);
                continue;
            }
            try list.append(gpa, text[i .. i + 1]);
            i += 1;
        } else {
            const seq_len = std.unicode.utf8ByteSequenceLength(b) catch 1;
            const end = @min(text.len, i + seq_len);
            const cp = std.unicode.utf8Decode(text[i..end]) catch 0xfffd;
            if (!isUnicodeSpace(cp)) {
                try list.append(gpa, text[i..end]);
            }
            i = end;
        }
    }
    return list.toOwnedSlice(gpa);
}

/// Computes rolling polynomial 13-gram hashes over BLAKE2b-64 token hashes in O(1) per token
/// using `ROLLING_POW12` (bit-exact with the 13-step Horner recurrence modulo 2^64).
pub fn gramsSeqFromTokens(gpa: Allocator, toks: []const []const u8) ![]u64 {
    if (toks.len < 13) return try gpa.alloc(u64, 0);
    const h = try gpa.alloc(u64, toks.len);
    defer gpa.free(h);
    for (toks, 0..) |tk, idx| {
        var digest: [8]u8 = undefined;
        std.crypto.hash.blake2.Blake2b(64).hash(tk, &digest, .{});
        h[idx] = std.mem.readInt(u64, &digest, .little);
    }
    const n_grams = toks.len - 12;
    const out = try gpa.alloc(u64, n_grams);
    var acc: u64 = 0;
    inline for (0..13) |k| {
        acc = acc *% ROLLING_PRIME +% h[k];
    }
    out[0] = acc;
    for (1..n_grams) |i| {
        acc = (acc -% (h[i - 1] *% ROLLING_POW12)) *% ROLLING_PRIME +% h[i + 12];
        out[i] = acc;
    }
    return out;
}

pub fn gramsUniqueSorted(gpa: Allocator, text: []const u8) ![]u64 {
    const toks = try tokenizeCorpusExact(gpa, text);
    defer gpa.free(toks);
    const seq = try gramsSeqFromTokens(gpa, toks);
    if (seq.len == 0) return seq;
    std.mem.sortUnstable(u64, seq, {}, std.sort.asc(u64));
    var w: usize = 1;
    for (1..seq.len) |r| {
        if (seq[r] != seq[w - 1]) {
            seq[w] = seq[r];
            w += 1;
        }
    }
    const res = try gpa.dupe(u64, seq[0..w]);
    gpa.free(seq);
    return res;
}

pub fn stripLineComments(gpa: Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, text.len);

    var i: usize = 0;
    while (i < text.len) {
        if (i + 1 < text.len and text[i] == '/' and text[i + 1] == '/') {
            while (i < text.len and text[i] != '\n') : (i += 1) {}
        } else {
            out.appendAssumeCapacity(text[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(gpa);
}

/// Branchless binary search over a sorted `u64` slice with speculative `@prefetch`
/// on both next-level midpoints to hide L3/DRAM latency on large memory-mapped indices.
pub fn containsSortedU64(arr: []align(1) const u64, target: u64) bool {
    var len = arr.len;
    if (len == 0) return false;
    var base: usize = 0;
    while (len > 1) {
        const half = len >> 1;
        const mid = base + half;
        const next_half = half >> 1;
        if (next_half > 0) {
            @prefetch(&arr[base + next_half], .{ .rw = .read, .locality = 0, .cache = .data });
            @prefetch(&arr[mid + next_half], .{ .rw = .read, .locality = 0, .cache = .data });
        }
        base = if (arr[mid] <= target) mid else base;
        len -= half;
    }
    return arr[base] == target;
}

pub fn jaccardSortedUnique(a: []const u64, b: []const u64) f64 {
    if (a.len == 0 and b.len == 0) return 0.0;
    var ia: usize = 0;
    var ib: usize = 0;
    var inter: usize = 0;
    while (ia < a.len and ib < b.len) {
        const va = a[ia];
        const vb = b[ib];
        if (va == vb) {
            inter += 1;
            ia += 1;
            ib += 1;
        } else if (va < vb) {
            ia += 1;
        } else {
            ib += 1;
        }
    }
    const uni = a.len + b.len - inter;
    if (uni == 0) return 0.0;
    return @as(f64, @floatFromInt(inter)) / @as(f64, @floatFromInt(uni));
}

fn isDataRun(toks: []const []const u8, n_run: usize, st_idx: usize) bool {
    var ins = false;
    var idn: usize = 0;
    var tot: usize = 0;
    var prev: []const u8 = "";
    const win_end = @min(toks.len, st_idx + n_run + 13);
    const win = toks[st_idx..win_end];
    const loop_end = @min(win.len, n_run + 12);
    for (0..loop_end) |j| {
        const x = win[j];
        if (std.mem.eql(u8, x, "\"")) {
            ins = !ins;
            continue;
        }
        tot += 1;
        const next_is_quote = (j + 1 < win.len) and std.mem.eql(u8, win[j + 1], "'");
        const chr_lit = std.mem.eql(u8, prev, "'") and x.len == 1 and next_is_quote;
        if (!ins and !chr_lit and x.len > 0 and isIdentStart(x[0]) and !std.mem.eql(u8, prev, ".")) {
            idn += 1;
        }
        prev = x;
    }
    const denom: f64 = @floatFromInt(@max(1, tot));
    return @as(f64, @floatFromInt(idn)) < 0.10 * denom;
}

// ---------------- Gate Helpers ----------------

pub const FileEntry = struct {
    name: []u8,
    content: []u8,
};

pub const GradeMode = enum {
    self_check,
    official,
};

pub const GradeResult = struct {
    passed: bool,
    why: []u8 = &.{},
    compiler_out: []u8 = &.{},
    tests: usize = 0,
    asserts: usize = 0,
    mutation: f64 = 0.0,
    mutants: usize = 0,
    lines: usize = 0,
    bytes: usize = 0,
    zlib_ratio: f64 = 0.0,
    tokens: usize = 0,
    corpus_overlap: f64 = 0.0,
    mine_grams: []u64 = &.{},

    pub fn deinit(r: *GradeResult, gpa: Allocator) void {
        if (r.why.len > 0) gpa.free(r.why);
        if (r.compiler_out.len > 0) gpa.free(r.compiler_out);
        if (r.mine_grams.len > 0) gpa.free(r.mine_grams);
    }
};

fn isWordChar(c: u8) bool {
    return isIdentCont(c);
}

fn nextCodeToken(tz: *std.zig.Tokenizer) std.zig.Token {
    while (true) {
        const tok = tz.next();
        switch (tok.tag) {
            .doc_comment, .container_doc_comment => continue,
            else => return tok,
        }
    }
}

fn peekCodeToken(tz: std.zig.Tokenizer) std.zig.Token {
    var copy = tz;
    return nextCodeToken(&copy);
}

fn normalizeZigIdent(raw: []const u8, buf: []u8) []const u8 {
    if (raw.len >= 3 and raw[0] == '@' and raw[1] == '"' and raw[raw.len - 1] == '"') {
        var w = Io.Writer.fixed(buf);
        const res = std.zig.string_literal.parseWrite(&w, raw[1..]) catch return raw[2 .. raw.len - 1];
        switch (res) {
            .success => return buf[0..w.end],
            .failure => return raw[2 .. raw.len - 1],
        }
    }
    return raw;
}

fn decodeZigStringLiteral(raw: []const u8, buf: []u8) ?[]const u8 {
    if (raw.len < 2 or raw[0] != '"' or raw[raw.len - 1] != '"') return null;
    var w = Io.Writer.fixed(buf);
    const res = std.zig.string_literal.parseWrite(&w, raw) catch return null;
    return switch (res) {
        .success => buf[0..w.end],
        .failure => null,
    };
}

const AliasSet = struct {
    entries: [64][64]u8 = undefined,
    lens: [64]u8 = @splat(0),
    count: usize = 0,
    overflow: bool = false,

    fn contains(self: *const AliasSet, name: []const u8) bool {
        if (name.len == 0 or name.len > 64) return false;
        for (0..self.count) |i| {
            if (self.lens[i] == name.len and std.mem.eql(u8, self.entries[i][0..self.lens[i]], name)) {
                return true;
            }
        }
        return false;
    }

    fn add(self: *AliasSet, name: []const u8) bool {
        if (name.len == 0) return false;
        if (self.contains(name)) return false;
        if (name.len > 64 or self.count >= self.entries.len) {
            self.overflow = true;
            return false;
        }
        @memcpy(self.entries[self.count][0..name.len], name);
        self.lens[self.count] = @intCast(name.len);
        self.count += 1;
        return true;
    }
};

fn matchImportStd(z_text: [:0]const u8, tz: *std.zig.Tokenizer, tok: std.zig.Token) bool {
    if (tok.tag != .builtin) return false;
    if (!std.mem.eql(u8, z_text[tok.loc.start..tok.loc.end], "@import")) return false;
    var probe = tz.*;
    const lp = nextCodeToken(&probe);
    if (lp.tag != .l_paren) return false;
    const arg = nextCodeToken(&probe);
    if (arg.tag != .string_literal) return false;
    const rp = nextCodeToken(&probe);
    if (rp.tag != .r_paren) return false;
    var sbuf: [256]u8 = undefined;
    const decoded = decodeZigStringLiteral(z_text[arg.loc.start..arg.loc.end], &sbuf) orelse return false;
    if (!std.mem.eql(u8, decoded, "std")) return false;
    tz.* = probe;
    return true;
}

fn checkIoMember(member: []const u8, qualified_std: bool) ?[]const u8 {
    if (std.mem.eql(u8, member, "Dir")) return if (qualified_std) "std.Io.Dir" else "Io.Dir";
    if (std.mem.eql(u8, member, "File")) return if (qualified_std) "std.Io.File" else "Io.File";
    if (std.mem.eql(u8, member, "net")) return if (qualified_std) "std.Io.net" else "Io.net";
    if (std.mem.eql(u8, member, "Threaded")) return if (qualified_std) "std.Io.Threaded" else "Io.Threaded";
    if (std.mem.eql(u8, member, "Process")) return if (qualified_std) "std.Io.Process" else "Io.Process";
    if (std.mem.eql(u8, member, "Evented")) return if (qualified_std) "std.Io.Evented" else "Io.Evented";
    if (std.mem.eql(u8, member, "Kqueue")) return if (qualified_std) "std.Io.Kqueue" else "Io.Kqueue";
    if (std.mem.eql(u8, member, "Uring")) return if (qualified_std) "std.Io.Uring" else "Io.Uring";
    return null;
}

const LocSet = struct {
    items: [128]usize = undefined,
    len: usize = 0,
    overflow: bool = false,

    fn contains(self: *const LocSet, loc: usize) bool {
        for (self.items[0..self.len]) |v| {
            if (v == loc) return true;
        }
        return false;
    }

    fn add(self: *LocSet, loc: usize) void {
        if (self.contains(loc)) return;
        if (self.len >= self.items.len) {
            self.overflow = true;
            return;
        }
        self.items[self.len] = loc;
        self.len += 1;
    }
};

fn checkStdMemberChain(z_text: [:0]const u8, tz_at_dot: std.zig.Tokenizer, allowed_bare_locs: *const LocSet) ?[]const u8 {
    var probe = tz_at_dot;
    const dot = nextCodeToken(&probe);
    if (dot.tag != .period) return null;
    const m1_tok = nextCodeToken(&probe);
    if (m1_tok.tag != .identifier) return null;

    var b1: [128]u8 = undefined;
    const m1 = normalizeZigIdent(z_text[m1_tok.loc.start..m1_tok.loc.end], &b1);

    if (std.mem.eql(u8, m1, "fs")) {
        const dot2 = nextCodeToken(&probe);
        if (dot2.tag == .period) {
            const m2_tok = nextCodeToken(&probe);
            if (m2_tok.tag == .identifier) {
                var b2: [128]u8 = undefined;
                if (std.mem.eql(u8, normalizeZigIdent(z_text[m2_tok.loc.start..m2_tok.loc.end], &b2), "cwd")) {
                    return "std.fs.cwd";
                }
            }
        }
        return "std.fs";
    }
    if (std.mem.eql(u8, m1, "net")) return "std.net";
    if (std.mem.eql(u8, m1, "http")) return "std.http";
    if (std.mem.eql(u8, m1, "process")) {
        const dot2 = nextCodeToken(&probe);
        if (dot2.tag == .period) {
            const m2_tok = nextCodeToken(&probe);
            if (m2_tok.tag == .identifier) {
                var b2: [128]u8 = undefined;
                if (std.mem.eql(u8, normalizeZigIdent(z_text[m2_tok.loc.start..m2_tok.loc.end], &b2), "Child")) {
                    return "std.process.Child";
                }
            }
        }
        return "std.process";
    }
    if (std.mem.eql(u8, m1, "os")) return "std.os";
    if (std.mem.eql(u8, m1, "posix")) return "std.posix";
    if (std.mem.eql(u8, m1, "c")) return "std.c";
    if (std.mem.eql(u8, m1, "DynLib")) return "std.DynLib";
    if (std.mem.eql(u8, m1, "ChildProcess")) return "std.ChildProcess";
    if (std.mem.eql(u8, m1, "windows")) return "std.windows";
    if (std.mem.eql(u8, m1, "Options")) return "std.Options";
    if (std.mem.eql(u8, m1, "options")) return "std.options";
    if (std.mem.eql(u8, m1, "Build")) return "std.Build";
    if (std.mem.eql(u8, m1, "start")) return "std.start";
    if (std.mem.eql(u8, m1, "Progress")) return "std.Progress";

    if (std.mem.eql(u8, m1, "Io")) {
        const dot2 = nextCodeToken(&probe);
        if (dot2.tag == .period) {
            const m2_tok = nextCodeToken(&probe);
            if (m2_tok.tag == .identifier) {
                var b2: [128]u8 = undefined;
                const m2 = normalizeZigIdent(z_text[m2_tok.loc.start..m2_tok.loc.end], &b2);
                if (checkIoMember(m2, true)) |hit| return hit;
            }
        } else if (!allowed_bare_locs.contains(m1_tok.loc.start)) {
            return "escaping std.Io reference";
        }
    }

    if (std.mem.eql(u8, m1, "testing")) {
        const dot2 = nextCodeToken(&probe);
        if (dot2.tag == .period) {
            const m2_tok = nextCodeToken(&probe);
            if (m2_tok.tag == .identifier) {
                var b2: [128]u8 = undefined;
                const m2 = normalizeZigIdent(z_text[m2_tok.loc.start..m2_tok.loc.end], &b2);
                if (std.mem.eql(u8, m2, "io")) return "std.testing.io";
                if (std.mem.eql(u8, m2, "tmpDir")) return "std.testing.tmpDir";
            }
        } else if (!allowed_bare_locs.contains(m1_tok.loc.start)) {
            return "escaping std.testing reference";
        }
    }

    return null;
}

fn checkBannedIdentName(name: []const u8) ?[]const u8 {
    const banned = [_][]const u8{
        "openFile",
        "createFile",
        "openDir",
        "createDir",
        "createDirPath",
        "deleteFile",
        "deleteTree",
        "readFileAlloc",
        "readFile",
        "writeFile",
        "spawn",
        "Child",
        "ChildProcess",
        "DynLib",
        "getStdOut",
        "getStdIn",
        "getStdErr",
        "milliTimestamp",
        "dirOpenFile",
        "dirCreateFile",
        "dirOpenDir",
        "netConnectIp",
        "netListenIp",
        "processSpawn",
        "Threaded",
        "Evented",
        "Kqueue",
        "Uring",
        "ntdll",
        "kernel32",
        "posix",
        "debug_io",
        "debug_threaded_io",
    };
    for (banned) |b| {
        if (std.mem.eql(u8, name, b)) return b;
    }
    return null;
}

/// Token-accurate Zig 0.17.0 static sandbox auditor over a NUL-terminated source buffer.
/// Ignores comments/strings (eliminating false positives) while enforcing non-escaping
/// `std` / `std.Io` / `std.testing` bindings, blocking FFI, inline asm, banned builtins,
/// `@field` reflection on `std`/`Io`/`testing`, `@This().<alias>`, and host OS/FS/net/process APIs.
pub fn findBannedConstructZ(z_text: [:0]const u8) ?[]const u8 {
    var std_aliases: AliasSet = .{};
    var io_aliases: AliasSet = .{};
    var testing_aliases: AliasSet = .{};
    var decl_locs: LocSet = .{};
    var allowed_bare_ns_locs: LocSet = .{};
    _ = std_aliases.add("std");

    // Pass 1: Discover non-pub `std` (@import("std")), `std.Io`, and `std.testing` aliases,
    // recording exact declaration token locations so every other reference must be non-escaping (followed by `.`).
    var pass: usize = 0;
    while (pass < 4) : (pass += 1) {
        var changed = false;
        var tz = std.zig.Tokenizer.init(z_text);
        var prev_decl_tag: std.zig.Token.Tag = .eof;
        while (true) {
            const tok = nextCodeToken(&tz);
            if (tok.tag == .eof) break;
            if (tok.tag != .keyword_const and tok.tag != .keyword_var) {
                prev_decl_tag = tok.tag;
                continue;
            }
            const is_pub = (prev_decl_tag == .keyword_pub);
            const is_const = (tok.tag == .keyword_const);
            prev_decl_tag = tok.tag;

            const name_tok = nextCodeToken(&tz);
            if (name_tok.tag != .identifier) continue;
            var name_buf: [128]u8 = undefined;
            const decl_name = normalizeZigIdent(z_text[name_tok.loc.start..name_tok.loc.end], &name_buf);

            // Advance to `=` (allowing optional `: Type` annotation at depth 0).
            var eq_found = false;
            var ann_depth: usize = 0;
            while (true) {
                const t = nextCodeToken(&tz);
                if (t.tag == .eof) break;
                if (ann_depth == 0 and t.tag == .equal) {
                    eq_found = true;
                    break;
                }
                if (ann_depth == 0 and (t.tag == .semicolon or t.tag == .l_brace)) break;
                switch (t.tag) {
                    .l_paren, .l_bracket, .l_brace => ann_depth += 1,
                    .r_paren, .r_bracket, .r_brace => if (ann_depth > 0) {
                        ann_depth -= 1;
                    },
                    else => {},
                }
            }
            if (!eq_found) continue;

            // Inspect RHS using a local tokenizer copy so nested declarations are still visited.
            var rhs_tz = tz;
            const first_rhs = peekCodeToken(rhs_tz);
            switch (first_rhs.tag) {
                .keyword_struct, .keyword_union, .keyword_enum, .keyword_packed, .keyword_extern, .keyword_opaque => continue,
                else => {},
            }

            // Check exact direct alias forms:
            //   1. `const <name> = @import("std");` (must be non-pub)
            //   2. `const <name> = <std_alias>.Io;` (must be non-pub)
            //   3. `const <name> = <std_alias>.testing;` (must be non-pub)
            const t0 = nextCodeToken(&rhs_tz);
            if (t0.tag == .builtin) {
                var probe = rhs_tz;
                if (matchImportStd(z_text, &probe, t0)) {
                    const after = peekCodeToken(probe);
                    if (after.tag == .semicolon) {
                        if (is_pub or !is_const) return "pub @import(\"std\") re-export not allowed";
                        decl_locs.add(name_tok.loc.start);
                        if (std_aliases.add(decl_name)) changed = true;
                        continue;
                    }
                }
            } else if (t0.tag == .identifier) {
                var ib: [128]u8 = undefined;
                const idn = normalizeZigIdent(z_text[t0.loc.start..t0.loc.end], &ib);
                if (std_aliases.contains(idn)) {
                    const t1 = nextCodeToken(&rhs_tz);
                    if (t1.tag == .period) {
                        const t2 = nextCodeToken(&rhs_tz);
                        if (t2.tag == .identifier) {
                            var mb: [128]u8 = undefined;
                            const mn = normalizeZigIdent(z_text[t2.loc.start..t2.loc.end], &mb);
                            const t3 = peekCodeToken(rhs_tz);
                            if (t3.tag == .semicolon) {
                                if (std.mem.eql(u8, mn, "Io")) {
                                    if (is_pub or !is_const) return "pub std.Io re-export not allowed";
                                    decl_locs.add(name_tok.loc.start);
                                    allowed_bare_ns_locs.add(t2.loc.start);
                                    if (io_aliases.add(decl_name)) changed = true;
                                    continue;
                                } else if (std.mem.eql(u8, mn, "testing")) {
                                    if (is_pub or !is_const) return "pub std.testing re-export not allowed";
                                    decl_locs.add(name_tok.loc.start);
                                    allowed_bare_ns_locs.add(t2.loc.start);
                                    if (testing_aliases.add(decl_name)) changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (std_aliases.overflow or io_aliases.overflow or testing_aliases.overflow or decl_locs.overflow or allowed_bare_ns_locs.overflow) {
            return "excessive std aliasing";
        }
        if (!changed) break;
    }

    // Pass 2: Full lexer-level security audit with non-escaping std / Io / testing closure
    // and container-depth tracking (forbidding file-scope `@This()`).
    var tz = std.zig.Tokenizer.init(z_text);
    var prev_tag: std.zig.Token.Tag = .eof;
    var brace_is_container: [256]bool = undefined;
    var brace_sp: usize = 0;
    var container_depth: usize = 0;
    var pending_container = false;
    while (true) {
        const tok = nextCodeToken(&tz);
        if (tok.tag == .eof) break;
        const raw = z_text[tok.loc.start..tok.loc.end];

        switch (tok.tag) {
            .keyword_struct, .keyword_union, .keyword_enum, .keyword_opaque => {
                pending_container = true;
            },
            .semicolon, .equal => {
                pending_container = false;
            },
            .l_brace => {
                if (brace_sp >= brace_is_container.len) return "excessive nesting depth";
                brace_is_container[brace_sp] = pending_container;
                brace_sp += 1;
                if (pending_container) container_depth += 1;
                pending_container = false;
            },
            .r_brace => {
                pending_container = false;
                if (brace_sp > 0) {
                    brace_sp -= 1;
                    if (brace_is_container[brace_sp] and container_depth > 0) {
                        container_depth -= 1;
                    }
                }
            },
            .keyword_asm => return "asm",
            .keyword_extern => {
                const nxt = peekCodeToken(tz);
                switch (nxt.tag) {
                    .keyword_struct, .keyword_union, .keyword_enum => {},
                    .string_literal, .keyword_fn => return "extern fn",
                    else => return "extern",
                }
            },
            .builtin => {
                if (std.mem.eql(u8, raw, "@cImport")) return "@cImport";
                if (std.mem.eql(u8, raw, "@embedFile")) return "@embedFile";
                if (std.mem.eql(u8, raw, "@cInclude")) return "@cInclude";
                if (std.mem.eql(u8, raw, "@cDefine")) return "@cDefine";
                if (std.mem.eql(u8, raw, "@cUndef")) return "@cUndef";
                if (std.mem.eql(u8, raw, "@extern")) return "@extern";
                if (std.mem.eql(u8, raw, "@export")) return "@export";
                if (std.mem.eql(u8, raw, "@This")) {
                    if (container_depth == 0) return "file-scope @This() not allowed";
                    var probe = tz;
                    if (nextCodeToken(&probe).tag == .l_paren and nextCodeToken(&probe).tag == .r_paren and nextCodeToken(&probe).tag == .period) {
                        const m_tok = nextCodeToken(&probe);
                        if (m_tok.tag == .identifier) {
                            var mb: [128]u8 = undefined;
                            const mn = normalizeZigIdent(z_text[m_tok.loc.start..m_tok.loc.end], &mb);
                            if (std_aliases.contains(mn) or io_aliases.contains(mn) or testing_aliases.contains(mn)) {
                                return "escaping @This().std reference";
                            }
                        }
                    }
                } else if (std.mem.eql(u8, raw, "@field")) {
                    var probe = tz;
                    if (nextCodeToken(&probe).tag == .l_paren) {
                        // Inspect ALL tokens in @field's first argument (handling parens, W.s, @import, etc.)
                        var fdepth: usize = 0;
                        while (true) {
                            const ft = nextCodeToken(&probe);
                            if (ft.tag == .eof) break;
                            if (fdepth == 0 and (ft.tag == .comma or ft.tag == .r_paren)) break;
                            switch (ft.tag) {
                                .l_paren, .l_bracket, .l_brace => fdepth += 1,
                                .r_paren, .r_bracket, .r_brace => if (fdepth > 0) {
                                    fdepth -= 1;
                                },
                                .builtin => {
                                    const fraw = z_text[ft.loc.start..ft.loc.end];
                                    if (std.mem.eql(u8, fraw, "@import") or std.mem.eql(u8, fraw, "@This")) return "@field on std";
                                },
                                .identifier => {
                                    var fb: [128]u8 = undefined;
                                    const fnm = normalizeZigIdent(z_text[ft.loc.start..ft.loc.end], &fb);
                                    if (std_aliases.contains(fnm) or io_aliases.contains(fnm) or testing_aliases.contains(fnm)) {
                                        return "@field on std";
                                    }
                                },
                                else => {},
                            }
                        }
                    }
                } else if (std.mem.eql(u8, raw, "@import")) {
                    var probe = tz;
                    if (matchImportStd(z_text, &probe, tok)) {
                        if (checkStdMemberChain(z_text, probe, &allowed_bare_ns_locs)) |hit| return hit;
                    }
                }
            },
            .identifier => {
                var id_buf: [128]u8 = undefined;
                const norm = normalizeZigIdent(raw, &id_buf);

                // Block `@"cImport"` / `@"embedFile"` etc. escaped-identifier spoofing.
                if (raw.len >= 3 and raw[0] == '@' and raw[1] == '"') {
                    if (std.mem.eql(u8, norm, "cImport")) return "@cImport";
                    if (std.mem.eql(u8, norm, "embedFile")) return "@embedFile";
                    if (std.mem.eql(u8, norm, "cInclude")) return "@cInclude";
                    if (std.mem.eql(u8, norm, "cDefine")) return "@cDefine";
                    if (std.mem.eql(u8, norm, "cUndef")) return "@cUndef";
                    if (std.mem.eql(u8, norm, "extern")) return "@extern";
                    if (std.mem.eql(u8, norm, "export")) return "@export";
                }

                if (checkBannedIdentName(norm)) |hit| return hit;

                const is_decl_site = decl_locs.contains(tok.loc.start);
                if (!is_decl_site) {
                    const next_tok = peekCodeToken(tz);
                    if (std_aliases.contains(norm)) {
                        if (next_tok.tag == .period) {
                            if (checkStdMemberChain(z_text, tz, &allowed_bare_ns_locs)) |hit| return hit;
                        } else if (prev_tag != .period and next_tok.tag != .colon) {
                            return "escaping std reference";
                        }
                    } else if (io_aliases.contains(norm)) {
                        if (next_tok.tag == .period) {
                            var probe = tz;
                            _ = nextCodeToken(&probe);
                            const m_tok = nextCodeToken(&probe);
                            if (m_tok.tag == .identifier) {
                                var mb: [128]u8 = undefined;
                                const mn = normalizeZigIdent(z_text[m_tok.loc.start..m_tok.loc.end], &mb);
                                if (checkIoMember(mn, false)) |hit| return hit;
                            }
                        } else if (prev_tag != .period and next_tok.tag != .colon) {
                            return "escaping std.Io reference";
                        }
                    } else if (testing_aliases.contains(norm)) {
                        if (next_tok.tag == .period) {
                            var probe = tz;
                            _ = nextCodeToken(&probe);
                            const m_tok = nextCodeToken(&probe);
                            if (m_tok.tag == .identifier) {
                                var mb: [128]u8 = undefined;
                                const mn = normalizeZigIdent(z_text[m_tok.loc.start..m_tok.loc.end], &mb);
                                if (std.mem.eql(u8, mn, "io")) return "testing.io";
                                if (std.mem.eql(u8, mn, "tmpDir")) return "testing.tmpDir";
                            }
                        } else if (prev_tag != .period and next_tok.tag != .colon) {
                            return "escaping std.testing reference";
                        }
                    }
                }
            },
            else => {},
        }
        prev_tag = tok.tag;
    }
    return null;
}

pub fn findBannedConstruct(text: []const u8) ?[]const u8 {
    var stack_buf: [16384]u8 = undefined;
    if (text.len < stack_buf.len) {
        @memcpy(stack_buf[0..text.len], text);
        stack_buf[text.len] = 0;
        return findBannedConstructZ(stack_buf[0..text.len :0]);
    }
    const z = std.heap.page_allocator.dupeSentinel(u8, text, 0) catch return "allocation failed";
    defer std.heap.page_allocator.free(z);
    return findBannedConstructZ(z);
}

pub fn checkAllowedImports(gpa: Allocator, text: []const u8, files: []const FileEntry) !?[]u8 {
    const z = try gpa.dupeSentinel(u8, text, 0);
    defer gpa.free(z);

    var tz = std.zig.Tokenizer.init(z);
    var brace_depth: usize = 0;
    var paren_depth: usize = 0;
    var bracket_depth: usize = 0;
    var prev4: std.zig.Token.Tag = .eof;
    var prev3: std.zig.Token.Tag = .eof;
    var prev2: std.zig.Token.Tag = .eof;
    var prev1: std.zig.Token.Tag = .eof;
    while (true) {
        const tok = nextCodeToken(&tz);
        if (tok.tag == .eof) break;

        var is_import = false;
        const raw = z[tok.loc.start..tok.loc.end];
        if (tok.tag == .builtin and std.mem.eql(u8, raw, "@import")) {
            is_import = true;
        } else if (tok.tag == .identifier and raw.len >= 3 and raw[0] == '@' and raw[1] == '"') {
            var ib: [64]u8 = undefined;
            if (std.mem.eql(u8, normalizeZigIdent(raw, &ib), "import") and peekCodeToken(tz).tag == .l_paren) {
                is_import = true;
            }
        }
        if (!is_import) {
            switch (tok.tag) {
                .l_brace => brace_depth += 1,
                .r_brace => if (brace_depth > 0) {
                    brace_depth -= 1;
                },
                .l_paren => paren_depth += 1,
                .r_paren => if (paren_depth > 0) {
                    paren_depth -= 1;
                },
                .l_bracket => bracket_depth += 1,
                .r_bracket => if (bracket_depth > 0) {
                    bracket_depth -= 1;
                },
                else => {},
            }
            prev4 = prev3;
            prev3 = prev2;
            prev2 = prev1;
            prev1 = tok.tag;
            continue;
        }

        // Strict top-level canonical form: `const <ident> = @import("<allowed>");`
        if (brace_depth != 0 or paren_depth != 0 or bracket_depth != 0) {
            return try gpa.dupe(u8, "@import is only allowed in top-level `const <name> = @import(\"...\");` declarations");
        }
        if (prev3 != .keyword_const or prev2 != .identifier or prev1 != .equal) {
            return try gpa.dupe(u8, "@import is only allowed in top-level `const <name> = @import(\"...\");` declarations");
        }

        const lp = nextCodeToken(&tz);
        if (lp.tag != .l_paren) {
            return try gpa.dupe(u8, "invalid @import syntax: expected '('");
        }
        const arg = nextCodeToken(&tz);
        if (arg.tag != .string_literal) {
            return try gpa.dupe(u8, "import argument must be a direct string literal");
        }
        const rp = nextCodeToken(&tz);
        if (rp.tag != .r_paren) {
            return try gpa.dupe(u8, "import argument must be a direct string literal");
        }
        const after_rp = peekCodeToken(tz);
        if (after_rp.tag != .semicolon) {
            return try gpa.dupe(u8, "@import declaration must end with ';' (chained member access on @import is not allowed)");
        }

        const imp = std.zig.string_literal.parseAlloc(gpa, z[arg.loc.start..arg.loc.end]) catch {
            return try gpa.dupe(u8, "invalid string literal in @import");
        };
        defer gpa.free(imp);

        if (std.mem.eql(u8, imp, "std") and prev4 == .keyword_pub) {
            return try gpa.dupe(u8, "pub @import(\"std\") re-export is not allowed");
        }

        var ok = std.mem.eql(u8, imp, "std") or std.mem.eql(u8, imp, "builtin");
        if (!ok) {
            const safe_local = std.mem.endsWith(u8, imp, ".zig") and
                std.mem.find(u8, imp, "..") == null and
                std.mem.findScalar(u8, imp, '/') == null and
                std.mem.findScalar(u8, imp, '\\') == null;
            if (safe_local) {
                for (files) |fe| {
                    if (std.mem.eql(u8, fe.name, imp)) {
                        ok = true;
                        break;
                    }
                }
            }
        }
        if (!ok) {
            return try std.fmt.allocPrint(gpa, "import not allowed: {s} (std, builtin or your own files)", .{imp});
        }

        prev4 = prev3;
        prev3 = prev2;
        prev2 = prev1;
        prev1 = .r_paren;
    }
    return null;
}

pub fn computeZlibRatio(gpa: Allocator, text: []const u8) !f64 {
    if (text.len == 0) return 0.0;
    const out_buf = try gpa.alloc(u8, text.len + 4096);
    defer gpa.free(out_buf);
    var out_writer = Io.Writer.fixed(out_buf);
    const win_buf = try gpa.alloc(u8, std.compress.flate.max_window_len * 2);
    defer gpa.free(win_buf);
    var comp = try std.compress.flate.Compress.init(&out_writer, win_buf, .zlib, .level_9);
    try comp.writer.writeAll(text);
    try comp.finish();
    return @as(f64, @floatFromInt(out_writer.end)) / @as(f64, @floatFromInt(text.len));
}

pub fn countAssertions(text: []const u8) usize {
    // Matches `\btesting\.expect\w*\(|\bexpect\w*\(|\bstd\.debug\.assert\(`
    var count: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        if (!isWordChar(text[i])) {
            i += 1;
            continue;
        }
        const st = i;
        while (i < text.len and (isWordChar(text[i]) or text[i] == '.')) : (i += 1) {}
        const tok = text[st..i];
        if (i < text.len and text[i] == '(') {
            if (std.mem.eql(u8, tok, "std.debug.assert")) {
                count += 1;
            } else if (std.mem.startsWith(u8, tok, "testing.expect")) {
                const rem = tok["testing.expect".len..];
                if (std.mem.findScalar(u8, rem, '.') == null) count += 1;
            } else if (std.mem.startsWith(u8, tok, "expect")) {
                const rem = tok["expect".len..];
                if (std.mem.findScalar(u8, rem, '.') == null) count += 1;
            } else if (std.mem.endsWith(u8, tok, ".testing.expect") or std.mem.find(u8, tok, "testing.expect") != null) {
                if (std.mem.find(u8, tok, "testing.expect")) |ti| {
                    const before_ok = (ti == 0) or !isWordChar(tok[ti - 1]);
                    const rem = tok[ti + "testing.expect".len ..];
                    if (before_ok and std.mem.findScalar(u8, rem, '.') == null) count += 1;
                }
            }
        }
    }
    return count;
}

pub const Span = struct { start: usize, end: usize };

/// Extract non-test spans using `std.zig.Tokenizer` so braces inside strings,
/// multiline strings, char literals, or comments can never desync brace depth.
pub fn extractCodeSpans(gpa: Allocator, text: []const u8) ![]Span {
    var spans: std.ArrayList(Span) = .empty;
    errdefer spans.deinit(gpa);

    const z = try gpa.dupeSentinel(u8, text, 0);
    defer gpa.free(z);

    var tz = std.zig.Tokenizer.init(z);
    var cur_i: usize = 0;

    while (true) {
        const tok = nextCodeToken(&tz);
        if (tok.tag == .eof) break;
        if (tok.tag == .keyword_test) {
            const test_start = tok.loc.start;
            // Advance to opening `{` of the test block (past optional string/ident name).
            var open_tok = nextCodeToken(&tz);
            while (open_tok.tag != .l_brace and open_tok.tag != .eof and open_tok.tag != .semicolon) {
                open_tok = nextCodeToken(&tz);
            }
            if (open_tok.tag == .l_brace) {
                var depth: usize = 1;
                var test_end = open_tok.loc.end;
                while (depth > 0) {
                    const inner = nextCodeToken(&tz);
                    if (inner.tag == .eof) {
                        test_end = text.len;
                        break;
                    }
                    if (inner.tag == .l_brace) {
                        depth += 1;
                    } else if (inner.tag == .r_brace) {
                        depth -= 1;
                        if (depth == 0) {
                            test_end = inner.loc.end;
                            break;
                        }
                    }
                }
                if (test_start >= cur_i) {
                    try spans.append(gpa, .{ .start = cur_i, .end = test_start });
                }
                cur_i = @min(text.len, test_end);
            }
        }
    }
    if (cur_i <= text.len) {
        try spans.append(gpa, .{ .start = cur_i, .end = text.len });
    }
    return spans.toOwnedSlice(gpa);
}

pub const MutSite = struct {
    file_idx: usize,
    start: usize,
    end: usize,
    op_kind: u8,
};

fn isPurePosDecInt(s: []const u8) bool {
    if (s.len == 0 or s.len > 7) return false;
    if (s[0] < '1' or s[0] > '9') return false;
    for (s[1..]) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

/// Collect mutation sites directly from real `std.zig.Tokenizer` tokens strictly
/// inside non-test code spans (skipping comments, strings, char literals, and `test` blocks).
pub fn collectMutantSites(gpa: Allocator, files: []const FileEntry) ![]MutSite {
    var sites: std.ArrayList(MutSite) = .empty;
    errdefer sites.deinit(gpa);

    for (files, 0..) |fe, fidx| {
        const text = fe.content;
        const z = try gpa.dupeSentinel(u8, text, 0);
        defer gpa.free(z);

        var tz = std.zig.Tokenizer.init(z);
        var prev_tag: std.zig.Token.Tag = .eof;

        while (true) {
            const tok = nextCodeToken(&tz);
            if (tok.tag == .eof) break;

            // Skip entire `test ... { ... }` blocks using real brace tokens.
            if (tok.tag == .keyword_test) {
                var open_tok = nextCodeToken(&tz);
                while (open_tok.tag != .l_brace and open_tok.tag != .eof and open_tok.tag != .semicolon) {
                    open_tok = nextCodeToken(&tz);
                }
                if (open_tok.tag == .l_brace) {
                    var depth: usize = 1;
                    while (depth > 0) {
                        const inner = nextCodeToken(&tz);
                        if (inner.tag == .eof) break;
                        if (inner.tag == .l_brace) {
                            depth += 1;
                        } else if (inner.tag == .r_brace) {
                            depth -= 1;
                        }
                    }
                }
                prev_tag = .r_brace;
                continue;
            }

            switch (tok.tag) {
                .equal_equal => try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 0 }),
                .bang_equal => try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 1 }),
                .angle_bracket_left => try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 2 }),
                .angle_bracket_left_equal => try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 3 }),
                .angle_bracket_right => try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 4 }),
                .angle_bracket_right_equal => try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 5 }),
                .plus => try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 6 }),
                .minus => {
                    const nxt = peekCodeToken(tz);
                    if (nxt.tag == .identifier or nxt.tag == .number_literal or nxt.tag == .l_paren) {
                        try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 7 });
                    }
                },
                .asterisk => {
                    const prev_is_expr = switch (prev_tag) {
                        .identifier, .number_literal, .r_paren, .r_bracket, .period_asterisk => true,
                        else => false,
                    };
                    const nxt = peekCodeToken(tz);
                    const nxt_is_ptr_qual = switch (nxt.tag) {
                        .keyword_const, .keyword_volatile, .keyword_allowzero, .keyword_align, .keyword_addrspace => true,
                        else => false,
                    };
                    if (prev_is_expr and !nxt_is_ptr_qual) {
                        try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 14 });
                    }
                },
                .number_literal => {
                    if (prev_tag != .period and isPurePosDecInt(z[tok.loc.start..tok.loc.end])) {
                        try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 10 });
                    }
                },
                .identifier => {
                    if (prev_tag != .period) {
                        const w = z[tok.loc.start..tok.loc.end];
                        if (std.mem.eql(u8, w, "true")) {
                            try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 8 });
                        } else if (std.mem.eql(u8, w, "false")) {
                            try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 9 });
                        }
                    }
                },
                .keyword_and => try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 11 }),
                .keyword_or => try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = tok.loc.end, .op_kind = 12 }),
                .keyword_break => {
                    const nxt = peekCodeToken(tz);
                    if (nxt.tag == .semicolon) {
                        try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = nxt.loc.end, .op_kind = 13 });
                    }
                },
                .keyword_continue => {
                    const nxt = peekCodeToken(tz);
                    if (nxt.tag == .semicolon) {
                        try sites.append(gpa, .{ .file_idx = fidx, .start = tok.loc.start, .end = nxt.loc.end, .op_kind = 15 });
                    }
                },
                else => {},
            }
            prev_tag = tok.tag;
        }
    }
    return sites.toOwnedSlice(gpa);
}

pub fn applyMutation(gpa: Allocator, original: []const u8, site: MutSite) ![]u8 {
    var num_buf: [32]u8 = undefined;
    const rep: []const u8 = switch (site.op_kind) {
        0 => "!=",
        1 => "==",
        2 => "<=",
        3 => "<",
        4 => ">=",
        5 => ">",
        6 => "-",
        7 => "+",
        8 => "false",
        9 => "true",
        10 => blk: {
            const val = std.fmt.parseInt(u64, original[site.start..site.end], 10) catch 1;
            break :blk try std.fmt.bufPrint(&num_buf, "{d}", .{val + 1});
        },
        11 => "or",
        12 => "and",
        13 => "continue;",
        14 => "+",
        15 => "break;",
        else => unreachable,
    };
    const out = try gpa.alloc(u8, original.len - (site.end - site.start) + rep.len);
    @memcpy(out[0..site.start], original[0..site.start]);
    @memcpy(out[site.start .. site.start + rep.len], rep);
    @memcpy(out[site.start + rep.len ..], original[site.end..]);
    return out;
}

pub fn shuffleMutantSitesDeterministic(all_text: []const u8, sites: []MutSite) void {
    var sha_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(all_text, &sha_digest, .{});
    const seed_u64 = std.mem.readInt(u64, sha_digest[0..8], .little) ^ std.mem.readInt(u64, sha_digest[8..16], .little);
    var prng = std.Random.DefaultPrng.init(seed_u64);
    prng.random().shuffle(MutSite, sites);
}

const TestRunOutcome = union(enum) {
    timed_out,
    skipped,
    passed: usize,
    failed: []u8,
};

fn spawnAndWaitFileTimed(
    io: Io,
    argv: []const []const u8,
    cwd_path: []const u8,
    log_file_path: []const u8,
    timeout_secs: i64,
) !enum { exited_zero, exited_nonzero, timed_out, spawn_err } {
    var out_f = Io.Dir.cwd().createFile(io, log_file_path, .{ .truncate = true }) catch return .spawn_err;
    var child = std.process.spawn(io, .{
        .argv = argv,
        .cwd = .{ .path = cwd_path },
        .stdin = .ignore,
        .stdout = .{ .file = out_f },
        .stderr = .{ .file = out_f },
        .create_no_window = true,
    }) catch {
        out_f.close(io);
        return .spawn_err;
    };
    // Child inherited its own duplicate handle; close ours immediately so EOF is never blocked.
    out_f.close(io);

    if (builtin.os.tag == .windows) {
        const hproc = child.id.?;
        var rel_timeout: std.os.windows.LARGE_INTEGER = -@as(i64, @intCast(@max(1, timeout_secs))) * 10_000_000;
        const wait_rc = std.os.windows.ntdll.NtWaitForSingleObject(hproc, .FALSE, &rel_timeout);
        if (wait_rc == .TIMEOUT) {
            _ = std.os.windows.ntdll.NtTerminateProcess(hproc, .TIMEOUT);
            child.kill(io);
            return .timed_out;
        }
    } else {
        const pid = child.id.?;
        const deadline_ms = Io.Clock.awake.now(io).toMilliseconds() + @max(1, timeout_secs) * 1000;
        while (true) {
            var status: if (builtin.link_libc) c_int else i32 = 0;
            const rc = std.posix.system.waitpid(pid, &status, std.posix.W.NOHANG);
            switch (std.posix.errno(rc)) {
                .SUCCESS => {
                    if (rc != 0) {
                        child.id = null;
                        const st: u32 = @bitCast(status);
                        return if (std.posix.W.IFEXITED(st) and std.posix.W.EXITSTATUS(st) == 0)
                            .exited_zero
                        else
                            .exited_nonzero;
                    }
                },
                .INTR => continue,
                else => break,
            }
            if (Io.Clock.awake.now(io).toMilliseconds() >= deadline_ms) {
                _ = std.posix.system.kill(pid, .KILL);
                child.kill(io);
                return .timed_out;
            }
            io.sleep(.fromMilliseconds(10), .awake) catch {};
        }
    }
    const term = child.wait(io) catch {
        child.kill(io);
        return .exited_nonzero;
    };
    return if (term.success()) .exited_zero else .exited_nonzero;
}

var g_tbin_seq: std.atomic.Value(u64) = .init(1);

fn runZigTests(
    gpa: Allocator,
    io: Io,
    zig_exe: []const u8,
    cwd_path: []const u8,
    cache_dir: []const u8,
    global_cache_dir: []const u8,
    timeout_secs: i64,
) !TestRunOutcome {
    const seq = g_tbin_seq.fetchAdd(1, .monotonic);
    const exe_ext = if (builtin.os.tag == .windows) ".exe" else "";
    const tbin_path = try std.fmt.allocPrint(gpa, "{s}/tbin_{d}{s}", .{ cwd_path, seq, exe_ext });
    defer {
        Io.Dir.cwd().deleteFile(io, tbin_path) catch {};
        gpa.free(tbin_path);
    }
    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{tbin_path});
    defer gpa.free(emit_arg);
    const clog_path = try std.fmt.allocPrint(gpa, "{s}/clog_{d}.txt", .{ cwd_path, seq });
    defer {
        Io.Dir.cwd().deleteFile(io, clog_path) catch {};
        gpa.free(clog_path);
    }

    // Step 1: Compile ONLY (`--test-no-exec`) so user code cannot loop during build.
    const compile_argv = [_][]const u8{
        zig_exe,
        "test",
        "main.zig",
        "--test-no-exec",
        "-j2",
        "--cache-dir",
        cache_dir,
        "--global-cache-dir",
        global_cache_dir,
        emit_arg,
    };
    const comp_rc = try spawnAndWaitFileTimed(io, &compile_argv, cwd_path, clog_path, 90);
    if (comp_rc == .timed_out) return .timed_out;
    if (comp_rc != .exited_zero) {
        const craw = Io.Dir.cwd().readFileAlloc(io, clog_path, gpa, .limited(256 * 1024)) catch try gpa.dupe(u8, "compile failed");
        defer gpa.free(craw);
        const tail_st = if (craw.len > 4000) craw.len - 4000 else 0;
        return .{ .failed = try gpa.dupe(u8, craw[tail_st..]) };
    }

    // Step 2: Execute compiled test binary directly under OS timeout enforcement.
    const rlog_path = try std.fmt.allocPrint(gpa, "{s}/rlog_{d}.txt", .{ cwd_path, seq });
    defer {
        Io.Dir.cwd().deleteFile(io, rlog_path) catch {};
        gpa.free(rlog_path);
    }
    const run_argv = [_][]const u8{tbin_path};
    const run_rc = try spawnAndWaitFileTimed(io, &run_argv, cwd_path, rlog_path, @max(5, timeout_secs));
    if (run_rc == .timed_out) return .timed_out;

    const rraw = Io.Dir.cwd().readFileAlloc(io, rlog_path, gpa, .limited(256 * 1024)) catch try gpa.dupe(u8, "");
    defer gpa.free(rraw);
    const tail_start = if (rraw.len > 4000) rraw.len - 4000 else 0;
    const out = try gpa.dupe(u8, rraw[tail_start..]);

    if (run_rc == .exited_zero) {
        if (std.mem.find(u8, out, "skipped") != null) {
            gpa.free(out);
            return .skipped;
        }
        if (std.mem.find(u8, out, "All ")) |idx| {
            const after = out[idx + 4 ..];
            var e: usize = 0;
            while (e < after.len and after[e] >= '0' and after[e] <= '9') : (e += 1) {}
            if (e > 0 and std.mem.startsWith(u8, after[e..], " tests passed")) {
                const n = std.fmt.parseInt(usize, after[0..e], 10) catch 0;
                if (n > 0) {
                    gpa.free(out);
                    return .{ .passed = n };
                }
            }
        }
    }
    return .{ .failed = out };
}

fn isPureCompileErrorNotTest(out: []const u8) bool {
    if (std.mem.find(u8, out, "failed") != null) return false;
    if (std.mem.find(u8, out, "panic") != null) return false;
    var pos: usize = 0;
    while (std.mem.findPos(u8, out, pos, "error: ")) |idx| {
        const line_end = std.mem.findScalarPos(u8, out, idx, '\n') orelse out.len;
        const line = out[idx..line_end];
        if (std.mem.find(u8, line, "test") == null and std.mem.find(u8, line, "expect") == null) {
            return true;
        }
        pos = line_end;
    }
    return false;
}

var g_tmp_seq: std.atomic.Value(u64) = .init(1);

pub fn gradeSubmission(
    gpa: Allocator,
    io: Io,
    zig_exe: []const u8,
    work_dir: []const u8,
    sub_dir: []const u8,
    mode: GradeMode,
    corpus_opt: ?*CorpusIndex,
) !GradeResult {
    var sub_d = Io.Dir.cwd().openDir(io, sub_dir, .{ .iterate = true }) catch {
        return .{ .passed = false, .why = try gpa.dupe(u8, "submission directory does not exist") };
    };
    defer sub_d.close(io);

    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |nm| gpa.free(nm);
        names.deinit(gpa);
    }
    var it = sub_d.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".zig")) {
            try names.append(gpa, try gpa.dupe(u8, entry.name));
        }
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);

    var has_main = false;
    for (names.items) |nm| {
        if (std.mem.eql(u8, nm, "main.zig")) has_main = true;
    }
    if (!has_main) return .{ .passed = false, .why = try gpa.dupe(u8, "no main.zig") };
    if (names.items.len > 4) return .{ .passed = false, .why = try gpa.dupe(u8, "more than 4 files") };

    var files: std.ArrayList(FileEntry) = .empty;
    defer {
        for (files.items) |fe| {
            gpa.free(fe.name);
            gpa.free(fe.content);
        }
        files.deinit(gpa);
    }

    var total_bytes: usize = 0;
    var total_lines: usize = 0;
    var max_file_bytes: usize = 0;
    var allt_list: std.ArrayList(u8) = .empty;
    defer allt_list.deinit(gpa);

    for (names.items) |nm| {
        const p = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ sub_dir, nm });
        defer gpa.free(p);
        const raw = Io.Dir.cwd().readFileAlloc(io, p, gpa, .limited(2 * 1024 * 1024)) catch |err| switch (err) {
            error.StreamTooLong => return .{
                .passed = false,
                .why = try gpa.dupe(u8, "submission file exceeds 2 MB limit"),
            },
            else => return err,
        };
        defer gpa.free(raw);

        // Normalize \r\n -> \n
        var norm: std.ArrayList(u8) = .empty;
        errdefer norm.deinit(gpa);
        try norm.ensureTotalCapacity(gpa, raw.len);
        var ri: usize = 0;
        while (ri < raw.len) : (ri += 1) {
            if (raw[ri] == '\r' and ri + 1 < raw.len and raw[ri + 1] == '\n') continue;
            norm.appendAssumeCapacity(raw[ri]);
        }
        const clean = try norm.toOwnedSlice(gpa);
        total_bytes += clean.len;
        max_file_bytes = @max(max_file_bytes, clean.len);
        var lc: usize = 1;
        for (clean) |b| {
            if (b == '\n') lc += 1;
        }
        total_lines += lc;
        try allt_list.appendSlice(gpa, clean);
        try files.append(gpa, .{ .name = try gpa.dupe(u8, nm), .content = clean });
    }

    const allt = allt_list.items;
    if (total_bytes < 3000) {
        return .{ .passed = false, .bytes = total_bytes, .why = try std.fmt.allocPrint(gpa, "too small (<3000 bytes): {d}", .{total_bytes}) };
    }
    if (max_file_bytes > 120_000) {
        return .{ .passed = false, .bytes = total_bytes, .why = try gpa.dupe(u8, "file over 120 KB") };
    }
    for (files.items) |fe| {
        const z_src = try gpa.dupeSentinel(u8, fe.content, 0);
        defer gpa.free(z_src);
        if (findBannedConstructZ(z_src)) |banned| {
            return .{ .passed = false, .bytes = total_bytes, .why = try std.fmt.allocPrint(gpa, "banned construct: {s}", .{banned}) };
        }
        if (try checkAllowedImports(gpa, fe.content, files.items)) |imp_err| {
            return .{ .passed = false, .bytes = total_bytes, .why = imp_err };
        }
    }

    const ratio = try computeZlibRatio(gpa, allt);
    if (ratio < 0.12) {
        return .{ .passed = false, .bytes = total_bytes, .zlib_ratio = ratio, .why = try gpa.dupe(u8, "repetitive (compresses too well)") };
    }

    var digit_cnt: usize = 0;
    var char_cnt: usize = 0;
    {
        var ui: usize = 0;
        while (ui < allt.len) {
            const b = allt[ui];
            if (b >= '0' and b <= '9') digit_cnt += 1;
            const sl = std.unicode.utf8ByteSequenceLength(b) catch 1;
            ui += sl;
            char_cnt += 1;
        }
    }
    if (@as(f64, @floatFromInt(digit_cnt)) / @as(f64, @floatFromInt(@max(1, char_cnt))) > 0.30) {
        return .{ .passed = false, .bytes = total_bytes, .why = try gpa.dupe(u8, "data-heavy (digits > 30%)") };
    }

    var comment_chars: usize = 0;
    {
        var it_lines = std.mem.splitScalar(u8, allt, '\n');
        while (it_lines.next()) |ln| {
            const tr = std.mem.trimStart(u8, ln, " \t\r");
            if (std.mem.startsWith(u8, tr, "//")) comment_chars += ln.len;
        }
    }
    if (@as(f64, @floatFromInt(comment_chars)) / @as(f64, @floatFromInt(@max(1, allt.len))) > 0.45) {
        return .{ .passed = false, .bytes = total_bytes, .why = try gpa.dupe(u8, "mostly comments") };
    }

    // Prepare isolated scratch dir under canonical absolute `work_dir` so child processes work
    // identically whether `--work-dir` is relative or absolute on Windows and POSIX.
    try Io.Dir.cwd().createDirPath(io, work_dir);
    var work_d = try Io.Dir.cwd().openDir(io, work_dir, .{});
    defer work_d.close(io);
    var abs_work_buf: [std.fs.max_path_bytes]u8 = undefined;
    const abs_work_len = try work_d.realPath(io, &abs_work_buf);
    const abs_work = abs_work_buf[0..abs_work_len];

    const gc_dir = try std.fmt.allocPrint(gpa, "{s}/zg", .{abs_work});
    defer gpa.free(gc_dir);
    try Io.Dir.cwd().createDirPath(io, gc_dir);

    const seq = g_tmp_seq.fetchAdd(1, .monotonic);
    const ts_ms: u64 = @intCast(@max(0, Io.Clock.real.now(io).toMilliseconds()));
    const tmp_dir = try std.fmt.allocPrint(gpa, "{s}/zo_{d}_{d}", .{ abs_work, ts_ms, seq });
    defer {
        Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
        gpa.free(tmp_dir);
    }
    try Io.Dir.cwd().createDirPath(io, tmp_dir);

    for (files.items) |fe| {
        const fp = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ tmp_dir, fe.name });
        defer gpa.free(fp);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = fp, .data = fe.content });
    }

    // Gate 2a: `zig fmt --check`
    {
        var fmt_argv: std.ArrayList([]const u8) = .empty;
        defer fmt_argv.deinit(gpa);
        try fmt_argv.append(gpa, zig_exe);
        try fmt_argv.append(gpa, "fmt");
        try fmt_argv.append(gpa, "--check");
        for (files.items) |fe| try fmt_argv.append(gpa, fe.name);

        const fr = try std.process.run(gpa, io, .{
            .argv = fmt_argv.items,
            .cwd = .{ .path = tmp_dir },
            .timeout = .{ .duration = .{ .raw = .fromSeconds(30), .clock = .awake } },
        });
        defer gpa.free(fr.stdout);
        defer gpa.free(fr.stderr);
        if (!fr.term.success()) {
            const ast_r = std.process.run(gpa, io, .{
                .argv = &.{ zig_exe, "ast-check", "main.zig" },
                .cwd = .{ .path = tmp_dir },
                .timeout = .{ .duration = .{ .raw = .fromSeconds(20), .clock = .awake } },
            }) catch null;
            defer if (ast_r) |ar| {
                gpa.free(ar.stdout);
                gpa.free(ar.stderr);
            };
            const fmt_msg = std.mem.trim(u8, if (fr.stderr.len > 0) fr.stderr else fr.stdout, " \t\r\n");
            const ast_msg = if (ast_r) |ar| std.mem.trim(u8, ar.stderr, " \t\r\n") else "";
            const full_err = if (ast_msg.len > fmt_msg.len) ast_msg else fmt_msg;
            const clip = full_err[0..@min(1500, full_err.len)];
            return .{
                .passed = false,
                .bytes = total_bytes,
                .lines = total_lines,
                .why = try gpa.dupe(u8, "zig fmt --check: syntax/format error"),
                .compiler_out = try gpa.dupe(u8, clip),
            };
        }
    }

    // Gate 2b: `zig test main.zig`
    const zc_dir = try std.fmt.allocPrint(gpa, "{s}/.zc", .{tmp_dir});
    defer gpa.free(zc_dir);
    const t0 = Io.Clock.awake.now(io);
    const test_res = try runZigTests(gpa, io, zig_exe, tmp_dir, zc_dir, gc_dir, 180);
    const base_secs = @max(1, t0.untilNow(io, .awake).toSeconds());

    const n_tests: usize = switch (test_res) {
        .timed_out => return .{ .passed = false, .bytes = total_bytes, .lines = total_lines, .why = try gpa.dupe(u8, "tests timed out (180 s)") },
        .skipped => return .{ .passed = false, .bytes = total_bytes, .lines = total_lines, .why = try gpa.dupe(u8, "skipped tests are not allowed") },
        .failed => |out| {
            const clip_st = if (out.len > 1500) out.len - 1500 else 0;
            const co = try gpa.dupe(u8, out[clip_st..]);
            gpa.free(out);
            return .{
                .passed = false,
                .bytes = total_bytes,
                .lines = total_lines,
                .why = try gpa.dupe(u8, "compile or tests failed on 0.17"),
                .compiler_out = co,
            };
        },
        .passed => |n| n,
    };

    // Gate 3: Test & Assertion Density
    const need_t = @max(5, (total_lines + 59) / 60);
    if (n_tests < need_t) {
        return .{
            .passed = false,
            .tests = n_tests,
            .bytes = total_bytes,
            .lines = total_lines,
            .why = try std.fmt.allocPrint(gpa, "too few tests: {d} < {d} (1 per 60 lines, min 5)", .{ n_tests, need_t }),
        };
    }
    var n_assert: usize = 0;
    for (files.items) |fe| n_assert += countAssertions(fe.content);
    if (n_assert < 2 * n_tests) {
        return .{
            .passed = false,
            .tests = n_tests,
            .asserts = n_assert,
            .bytes = total_bytes,
            .lines = total_lines,
            .why = try std.fmt.allocPrint(gpa, "too few assertions: {d} < 2 per test", .{n_assert}),
        };
    }

    // Gate 4: Deterministic 12-Mutant Behavioral Verification
    const sites = try collectMutantSites(gpa, files.items);
    defer gpa.free(sites);
    shuffleMutantSitesDeterministic(allt, sites);

    const target_mut: usize = if (mode == .self_check) 3 else 12;
    const min_valid: usize = if (mode == .self_check) 2 else 6;
    var killed: usize = 0;
    var valid: usize = 0;
    var tried: usize = 0;

    for (sites) |site| {
        if (valid >= target_mut or tried >= target_mut * 3) break;
        tried += 1;
        const mutated = try applyMutation(gpa, files.items[site.file_idx].content, site);
        defer gpa.free(mutated);

        const md_dir = try std.fmt.allocPrint(gpa, "{s}/m_{d}", .{ tmp_dir, tried });
        defer {
            Io.Dir.cwd().deleteTree(io, md_dir) catch {};
            gpa.free(md_dir);
        }
        try Io.Dir.cwd().createDirPath(io, md_dir);
        for (files.items, 0..) |fe, fidx| {
            const mp = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ md_dir, fe.name });
            defer gpa.free(mp);
            try Io.Dir.cwd().writeFile(io, .{ .sub_path = mp, .data = if (fidx == site.file_idx) mutated else fe.content });
        }

        // Fast syntax filter: `zig ast-check <mutated_file>`
        const ast_rr = try std.process.run(gpa, io, .{
            .argv = &.{ zig_exe, "ast-check", files.items[site.file_idx].name },
            .cwd = .{ .path = md_dir },
            .timeout = .{ .duration = .{ .raw = .fromSeconds(15), .clock = .awake } },
        });
        gpa.free(ast_rr.stdout);
        gpa.free(ast_rr.stderr);
        if (!ast_rr.term.success()) continue;

        const m_res = try runZigTests(gpa, io, zig_exe, md_dir, zc_dir, gc_dir, @max(6, 2 * base_secs));
        switch (m_res) {
            .timed_out => {
                valid += 1;
                killed += 1;
            },
            .skipped => {
                valid += 1;
                killed += 1;
            },
            .passed => |r_n| {
                valid += 1;
                if (r_n != n_tests) killed += 1;
            },
            .failed => |m_out| {
                defer gpa.free(m_out);
                if (isPureCompileErrorNotTest(m_out)) continue;
                valid += 1;
                killed += 1;
            },
        }
    }

    if (valid < min_valid) {
        return .{
            .passed = false,
            .tests = n_tests,
            .asserts = n_assert,
            .mutants = valid,
            .bytes = total_bytes,
            .lines = total_lines,
            .why = try std.fmt.allocPrint(gpa, "too few valid mutants ({d}); code has too little logic outside tests", .{valid}),
        };
    }

    const ms = @as(f64, @floatFromInt(killed)) / @as(f64, @floatFromInt(valid));
    const ms_round = @round(ms * 100.0) / 100.0;
    if (ms < 0.60) {
        return .{
            .passed = false,
            .tests = n_tests,
            .asserts = n_assert,
            .mutation = ms_round,
            .mutants = valid,
            .bytes = total_bytes,
            .lines = total_lines,
            .why = try std.fmt.allocPrint(gpa, "mutation score {d}/{d} < 0.6: tests don't check behaviour", .{ killed, valid }),
        };
    }

    var capped_toks_f: f64 = 0.0;
    for (files.items) |fe| {
        capped_toks_f += @min(TOKCAP, @as(f64, @floatFromInt(fe.content.len)) / BPT);
    }
    const capped_toks: usize = @intFromFloat(@round(capped_toks_f));

    // Gate 6: Optional Corpus 13-Gram + Cross-Submission Jaccard Originality
    var worst_cov: f64 = 0.0;
    var mine_grams: []u64 = &.{};

    if (mode == .official) {
        if (corpus_opt) |corpus| {
            if (corpus.gram_u.len > 0) {
                const RunPair = struct { n_run: usize, st_idx: usize };
                for (files.items) |fe| {
                    const no_comments = try stripLineComments(gpa, fe.content);
                    defer gpa.free(no_comments);
                    const toks = try tokenizeCorpusExact(gpa, no_comments);
                    defer gpa.free(toks);
                    const g = try gramsSeqFromTokens(gpa, toks);
                    defer gpa.free(g);
                    if (g.len == 0) continue;

                    var runs: std.ArrayList(RunPair) = .empty;
                    defer runs.deinit(gpa);

                    var c: usize = 0;
                    var st_idx: usize = 0;
                    for (g, 0..) |gv, idx| {
                        if (containsSortedU64(corpus.gram_u, gv)) {
                            if (c == 0) st_idx = idx;
                            c += 1;
                        } else {
                            if (c > 0) try runs.append(gpa, .{ .n_run = c, .st_idx = st_idx });
                            c = 0;
                        }
                    }
                    if (c > 0) try runs.append(gpa, .{ .n_run = c, .st_idx = st_idx });

                    var mr: usize = 0;
                    var cov_num: usize = 0;
                    for (runs.items) |rp| {
                        if (rp.n_run >= 68 and isDataRun(toks, rp.n_run, rp.st_idx)) continue;
                        mr = @max(mr, rp.n_run);
                        if (rp.n_run >= 20) cov_num += rp.n_run + 12;
                    }
                    const cov = @as(f64, @floatFromInt(cov_num)) / @as(f64, @floatFromInt(g.len + 12));
                    worst_cov = @max(worst_cov, cov);

                    if (mr >= 80) {
                        return .{
                            .passed = false,
                            .tests = n_tests,
                            .asserts = n_assert,
                            .mutation = ms_round,
                            .mutants = valid,
                            .lines = total_lines,
                            .bytes = total_bytes,
                            .zlib_ratio = @round(ratio * 1000.0) / 1000.0,
                            .tokens = capped_toks,
                            .why = try std.fmt.allocPrint(gpa, "copied: {s} has a run of {d} tokens identical to the corpus or closed sets", .{ fe.name, mr + 12 }),
                        };
                    }
                    if (cov > 0.25) {
                        return .{
                            .passed = false,
                            .tests = n_tests,
                            .asserts = n_assert,
                            .mutation = ms_round,
                            .mutants = valid,
                            .lines = total_lines,
                            .bytes = total_bytes,
                            .zlib_ratio = @round(ratio * 1000.0) / 1000.0,
                            .tokens = capped_toks,
                            .why = try std.fmt.allocPrint(gpa, "derivative: {d:.0}% of {s} is long runs identical to the corpus", .{ cov * 100.0, fe.name }),
                        };
                    }
                }
            }

            // Build sorted unique union of `grams(t)` across all files in submission
            var all_g: std.ArrayList(u64) = .empty;
            defer all_g.deinit(gpa);
            for (files.items) |fe| {
                const ug = try gramsUniqueSorted(gpa, fe.content);
                defer gpa.free(ug);
                try all_g.appendSlice(gpa, ug);
            }
            if (all_g.items.len > 0) {
                std.mem.sortUnstable(u64, all_g.items, {}, std.sort.asc(u64));
                var w: usize = 1;
                for (1..all_g.items.len) |r| {
                    if (all_g.items[r] != all_g.items[w - 1]) {
                        all_g.items[w] = all_g.items[r];
                        w += 1;
                    }
                }
                mine_grams = try gpa.dupe(u64, all_g.items[0..w]);
            }

            corpus.acc_mutex.lock();
            var dup_label: ?[]u8 = null;
            var dup_j: f64 = 0.0;
            for (corpus.accepted.items) |acc_e| {
                const j = jaccardSortedUnique(mine_grams, acc_e.grams);
                if (j >= 0.50) {
                    dup_label = gpa.dupe(u8, acc_e.label) catch null;
                    dup_j = j;
                    break;
                }
            }
            corpus.acc_mutex.unlock();

            if (dup_label) |dl| {
                defer gpa.free(dl);
                if (mine_grams.len > 0) gpa.free(mine_grams);
                return .{
                    .passed = false,
                    .tests = n_tests,
                    .asserts = n_assert,
                    .mutation = ms_round,
                    .mutants = valid,
                    .lines = total_lines,
                    .bytes = total_bytes,
                    .zlib_ratio = @round(ratio * 1000.0) / 1000.0,
                    .tokens = capped_toks,
                    .why = try std.fmt.allocPrint(gpa, "near-duplicate of accepted submission {s} (Jaccard {d:.2})", .{ dl, dup_j }),
                };
            }
        }
    }

    return .{
        .passed = true,
        .tests = n_tests,
        .asserts = n_assert,
        .mutation = ms_round,
        .mutants = valid,
        .lines = total_lines,
        .bytes = total_bytes,
        .zlib_ratio = @round(ratio * 1000.0) / 1000.0,
        .tokens = capped_toks,
        .corpus_overlap = @round(worst_cov * 1000.0) / 1000.0,
        .mine_grams = mine_grams,
    };
}

// ---------------- Standalone CLI Entrypoint (`grader`) ----------------

fn printUsage() void {
    std.debug.print(
        \\usage: grader <SUBMISSION_DIR> [options]
        \\  --zig-exe <path>       Path to Zig 0.17.0 binary (default: $ZIG_EXE or "zig")
        \\  --work-dir <dir>       Scratch/cache directory (default: ".zig-olympics-work")
        \\  --corpus-grams <path>  Optional sorted u64 .npy 13-gram corpus index
        \\  --accepted <dir>       Optional directory of accepted .npy fingerprints (repeatable)
        \\  --self                 Quick self-check mode (3 mutants, skips originality)
        \\  --skip-originality     Skip Gate 6 corpus & Jaccard checks
        \\
    , .{});
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var sub_dir_opt: ?[]const u8 = null;
    var zig_exe_opt: ?[]const u8 = null;
    var work_dir: []const u8 = ".zig-olympics-work";
    var corpus_grams_opt: ?[]const u8 = null;
    var self_mode = false;
    var skip_orig = false;
    var acc_dirs: std.ArrayList([]const u8) = .empty;
    defer acc_dirs.deinit(gpa);

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, arg, "--self")) {
            self_mode = true;
        } else if (std.mem.eql(u8, arg, "--skip-originality")) {
            skip_orig = true;
        } else if (std.mem.eql(u8, arg, "--zig-exe") and i + 1 < args.len) {
            zig_exe_opt = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, arg, "--work-dir") and i + 1 < args.len) {
            work_dir = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, arg, "--corpus-grams") and i + 1 < args.len) {
            corpus_grams_opt = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, arg, "--accepted") and i + 1 < args.len) {
            try acc_dirs.append(gpa, args[i + 1]);
            i += 1;
        } else if (!std.mem.startsWith(u8, arg, "-") and sub_dir_opt == null) {
            sub_dir_opt = arg;
        }
    }

    const sub_dir = sub_dir_opt orelse {
        printUsage();
        return;
    };

    const zig_exe: []const u8 = zig_exe_opt orelse blk: {
        if (init.environ_map.get("ZIG_EXE")) |env_zig| {
            const tr = std.mem.trim(u8, env_zig, " \t\r\n");
            if (tr.len > 0) break :blk tr;
        }
        break :blk "zig";
    };

    var corpus_inst: ?CorpusIndex = null;
    defer if (corpus_inst) |*ci| ci.deinit(io);

    if (!self_mode and !skip_orig) {
        corpus_inst = try CorpusIndex.init(gpa, io, corpus_grams_opt, acc_dirs.items);
    }

    var res = try gradeSubmission(
        gpa,
        io,
        zig_exe,
        work_dir,
        sub_dir,
        if (self_mode) .self_check else .official,
        if (corpus_inst) |*ci| ci else null,
    );
    defer res.deinit(gpa);

    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer };
    try jw.beginObject();
    try jw.objectField("verdict");
    try jw.write(if (res.passed) "pass" else "fail");
    if (!res.passed) {
        try jw.objectField("why");
        try jw.write(res.why);
        if (res.compiler_out.len > 0) {
            try jw.objectField("out");
            try jw.write(res.compiler_out);
        }
    }
    if (res.tests > 0) {
        try jw.objectField("tests");
        try jw.write(res.tests);
    }
    if (res.asserts > 0) {
        try jw.objectField("asserts");
        try jw.write(res.asserts);
    }
    if (res.mutants > 0) {
        try jw.objectField("mutation");
        try jw.write(res.mutation);
        try jw.objectField("mutants");
        try jw.write(res.mutants);
    }
    if (res.lines > 0) {
        try jw.objectField("lines");
        try jw.write(res.lines);
    }
    if (res.bytes > 0) {
        try jw.objectField("bytes");
        try jw.write(res.bytes);
    }
    if (res.zlib_ratio > 0) {
        try jw.objectField("zlib_ratio");
        try jw.write(res.zlib_ratio);
    }
    if (res.tokens > 0) {
        try jw.objectField("tokens");
        try jw.write(res.tokens);
    }
    if (res.passed) {
        try jw.objectField("corpus_overlap");
        try jw.write(res.corpus_overlap);
    }
    try jw.endObject();

    var stdout_buf: [4096]u8 = undefined;
    var fw = Io.File.stdout().writer(io, &stdout_buf);
    try fw.interface.writeAll(out.written());
    try fw.interface.writeByte('\n');
    try fw.interface.flush();
}

// ---------------- Unit Tests (`zig test src/grader.zig`) ----------------

fn gramsSeqNaiveForTest(gpa: Allocator, toks: []const []const u8) ![]u64 {
    if (toks.len < 13) return try gpa.alloc(u64, 0);
    const h = try gpa.alloc(u64, toks.len);
    defer gpa.free(h);
    for (toks, 0..) |tk, idx| {
        var digest: [8]u8 = undefined;
        std.crypto.hash.blake2.Blake2b(64).hash(tk, &digest, .{});
        h[idx] = std.mem.readInt(u64, &digest, .little);
    }
    const n_grams = toks.len - 12;
    const out = try gpa.alloc(u64, n_grams);
    for (0..n_grams) |i| {
        var acc: u64 = 0;
        inline for (0..13) |k| {
            acc = acc *% ROLLING_PRIME +% h[i + k];
        }
        out[i] = acc;
    }
    return out;
}

test "tokenizeCorpusExact matches regex on hex, floats, identifiers, punctuation, and unicode" {
    const gpa = std.testing.allocator;
    const sample = "const x_1 = 0xdead_BEEF + 3.14_15;\u{00A0}// comment\nif (a == b) return \u{03C0};";
    const toks = try tokenizeCorpusExact(gpa, sample);
    defer gpa.free(toks);
    const expected = [_][]const u8{
        "const", "x_1", "=",       "0xdead_BEEF", "+",        "3.14_15", ";",
        "/",     "/",   "comment", "if",          "(",        "a",       "=",
        "=",     "b",   ")",       "return",      "\u{03C0}", ";",
    };
    try std.testing.expectEqual(expected.len, toks.len);
    for (expected, toks) |e, got| {
        try std.testing.expectEqualSlices(u8, e, got);
    }
}

test "gramsSeqFromTokens O(1) sliding window is bit-exact with naive 13-iteration sum" {
    const gpa = std.testing.allocator;

    // Boundary lengths: 0, 12, 13, 14
    {
        const empty = try gramsSeqFromTokens(gpa, &.{});
        defer gpa.free(empty);
        try std.testing.expectEqual(@as(usize, 0), empty.len);

        const twelve = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l" };
        const g12 = try gramsSeqFromTokens(gpa, &twelve);
        defer gpa.free(g12);
        try std.testing.expectEqual(@as(usize, 0), g12.len);

        const thirteen = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m" };
        const fast13 = try gramsSeqFromTokens(gpa, &thirteen);
        defer gpa.free(fast13);
        const naive13 = try gramsSeqNaiveForTest(gpa, &thirteen);
        defer gpa.free(naive13);
        try std.testing.expectEqual(@as(usize, 1), fast13.len);
        try std.testing.expectEqualSlices(u64, naive13, fast13);
    }

    // Large realistic Zig token stream (200+ tokens)
    const sample =
        \\pub fn fftRadix2(re: []f64, im: []f64, invert: bool) void {
        \\    const n = re.len;
        \\    var j: usize = 0;
        \\    for (1..n) |i| {
        \\        var bit = n >> 1;
        \\        while (j & bit != 0) : (bit >>= 1) j ^= bit;
        \\        j ^= bit;
        \\        if (i < j) {
        \\            std.mem.swap(f64, &re[i], &re[j]);
        \\            std.mem.swap(f64, &im[i], &im[j]);
        \\        }
        \\    }
        \\    var len: usize = 2;
        \\    while (len <= n) : (len <<= 1) {
        \\        const ang = 2.0 * std.math.pi / @as(f64, @floatFromInt(len)) * (if (invert) -1.0 else 1.0);
        \\        const wlen_re = @cos(ang);
        \\        const wlen_im = @sin(ang);
        \\        var i: usize = 0;
        \\        while (i < n) : (i += len) {
        \\            var w_re: f64 = 1.0;
        \\            var w_im: f64 = 0.0;
        \\            for (0..len / 2) |k| {
        \\                const u_re = re[i + k];
        \\                const u_im = im[i + k];
        \\                const v_re = re[i + k + len / 2] * w_re - im[i + k + len / 2] * w_im;
        \\                const v_im = re[i + k + len / 2] * w_im + im[i + k + len / 2] * w_re;
        \\                re[i + k] = u_re + v_re;
        \\                im[i + k] = u_im + v_im;
        \\                re[i + k + len / 2] = u_re - v_re;
        \\                im[i + k + len / 2] = u_im - v_im;
        \\                const nw_re = w_re * wlen_re - w_im * wlen_im;
        \\                w_im = w_re * wlen_im + w_im * wlen_re;
        \\                w_re = nw_re;
        \\            }
        \\        }
        \\    }
        \\}
    ;
    const toks = try tokenizeCorpusExact(gpa, sample);
    defer gpa.free(toks);
    try std.testing.expect(toks.len > 200);

    const fast = try gramsSeqFromTokens(gpa, toks);
    defer gpa.free(fast);
    const naive = try gramsSeqNaiveForTest(gpa, toks);
    defer gpa.free(naive);

    try std.testing.expectEqual(naive.len, fast.len);
    try std.testing.expectEqualSlices(u64, naive, fast);
}

test "containsSortedU64 branchless prefetched search covers all edge cases" {
    const gpa = std.testing.allocator;

    // Empty and single element
    try std.testing.expect(!containsSortedU64(&.{}, 42));
    const one = [_]u64{99};
    try std.testing.expect(!containsSortedU64(&one, 98));
    try std.testing.expect(containsSortedU64(&one, 99));
    try std.testing.expect(!containsSortedU64(&one, 100));

    // Extremes and duplicates
    const extremes = [_]u64{ 0, 1, 1, 7, 7, 7, 100, std.math.maxInt(u64) };
    try std.testing.expect(containsSortedU64(&extremes, 0));
    try std.testing.expect(containsSortedU64(&extremes, 1));
    try std.testing.expect(containsSortedU64(&extremes, 7));
    try std.testing.expect(containsSortedU64(&extremes, std.math.maxInt(u64)));
    try std.testing.expect(!containsSortedU64(&extremes, 2));
    try std.testing.expect(!containsSortedU64(&extremes, 6));
    try std.testing.expect(!containsSortedU64(&extremes, 8));
    try std.testing.expect(!containsSortedU64(&extremes, std.math.maxInt(u64) - 1));

    // Exhaustive lengths 1..65 (odd, even, powers of 2 +/- 1)
    var buf: [65]u64 = undefined;
    for (1..66) |n| {
        for (0..n) |k| buf[k] = @as(u64, k) * 4 + 10;
        const slice = buf[0..n];
        try std.testing.expect(!containsSortedU64(slice, 0));
        try std.testing.expect(!containsSortedU64(slice, 9));
        for (0..n) |k| {
            try std.testing.expect(containsSortedU64(slice, @as(u64, k) * 4 + 10));
            try std.testing.expect(!containsSortedU64(slice, @as(u64, k) * 4 + 11));
        }
    }

    // Large 4096-element sorted array exercising multi-level @prefetch paths
    const big = try gpa.alloc(u64, 4096);
    defer gpa.free(big);
    var acc: u64 = 17;
    for (0..big.len) |idx| {
        acc += 3 + (idx % 11);
        big[idx] = acc;
    }
    for (big) |v| {
        try std.testing.expect(containsSortedU64(big, v));
        try std.testing.expect(!containsSortedU64(big, v - 1));
    }
    try std.testing.expect(!containsSortedU64(big, 0));
    try std.testing.expect(!containsSortedU64(big, big[big.len - 1] + 1));
}

test "npy roundtrip, error rejection, optional CorpusIndex, and Jaccard similarity" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const arr_a = [_]u64{ 10, 20, 30, 40 };
    const arr_b = [_]u64{ 20, 30, 50, 60 };
    const arr_c = [_]u64{ 100, 200 };
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 6.0), jaccardSortedUnique(&arr_a, &arr_b), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), jaccardSortedUnique(&arr_a, &arr_a), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), jaccardSortedUnique(&arr_a, &arr_c), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), jaccardSortedUnique(&.{}, &.{}), 1e-9);

    try std.testing.expectError(error.InvalidNpyMagic, parseNpyU64Slice("NOTNUMPY123456"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const real_len = try tmp.dir.realPath(io, &pbuf);
    const npy_p = try std.fmt.allocPrint(gpa, "{s}/test_u64.npy", .{pbuf[0..real_len]});
    defer gpa.free(npy_p);

    try writeNpyU64File(io, npy_p, &arr_a);
    const raw = try Io.Dir.cwd().readFileAlloc(io, npy_p, gpa, .limited(4096));
    defer gpa.free(raw);
    const parsed = try parseNpyU64Slice(raw);
    try std.testing.expectEqual(@as(usize, 4), parsed.len);
    for (arr_a, 0..) |v, idx| {
        try std.testing.expectEqual(v, parsed[idx]);
    }

    // Optional missing gram_u path must succeed gracefully with gram_u.len == 0
    const missing_p = try std.fmt.allocPrint(gpa, "{s}/does_not_exist.npy", .{pbuf[0..real_len]});
    defer gpa.free(missing_p);
    var idx_opt = try CorpusIndex.init(gpa, io, missing_p, &.{pbuf[0..real_len]});
    defer idx_opt.deinit(io);
    try std.testing.expectEqual(@as(usize, 0), idx_opt.gram_u.len);
    try std.testing.expectEqual(@as(usize, 1), idx_opt.accepted.items.len);
    try std.testing.expectEqualSlices(u8, "test_u64", idx_opt.accepted.items[0].label);
}

test "findBannedConstruct and checkAllowedImports enforce sandbox boundaries" {
    const gpa = std.testing.allocator;

    try std.testing.expectEqualSlices(u8, "@cImport", findBannedConstruct("const c = @cImport({});").?);
    try std.testing.expectEqualSlices(u8, "@embedFile", findBannedConstruct("const b = @embedFile(\"x\");").?);
    try std.testing.expectEqualSlices(u8, "std.process.Child", findBannedConstruct("var ch = std.process.Child.init();").?);
    try std.testing.expectEqualSlices(u8, "std.fs.cwd", findBannedConstruct("const d = std.fs.cwd();").?);
    try std.testing.expectEqualSlices(u8, "std.net", findBannedConstruct("const a = std.net.Address;").?);
    try std.testing.expectEqualSlices(u8, "std.http", findBannedConstruct("const c = std.http.Client;").?);
    try std.testing.expectEqualSlices(u8, "openFile", findBannedConstruct("try dir.openFile(\"a\", .{});").?);
    try std.testing.expectEqualSlices(u8, "createFile", findBannedConstruct("try dir.createFile(\"a\", .{});").?);

    // Word-boundary safety: identifiers containing substrings should NOT false-positive
    try std.testing.expect(findBannedConstruct("const std_net_val = my_openFileHelper(recreateFileName);") == null);
    try std.testing.expect(findBannedConstruct("const x = std.network_sim + std.http_parser;") == null);

    // Allowed imports: std, builtin, and sibling submission files only
    var files = [_]FileEntry{
        .{ .name = @constCast("main.zig"), .content = @constCast("") },
        .{ .name = @constCast("helper.zig"), .content = @constCast("") },
    };
    const ok_src =
        \\const std = @import("std");
        \\const builtin = @import("builtin");
        \\const helper = @import("helper.zig");
    ;
    try std.testing.expect((try checkAllowedImports(gpa, ok_src, &files)) == null);

    const bad_src = "const evil = @import(\"../secret.zig\");";
    const err_msg = (try checkAllowedImports(gpa, bad_src, &files)).?;
    defer gpa.free(err_msg);
    try std.testing.expect(std.mem.find(u8, err_msg, "../secret.zig") != null);
}

test "extractCodeSpans skips test blocks and countAssertions counts expect/assert calls" {
    const gpa = std.testing.allocator;
    const src =
        \\pub fn add(a: i32, b: i32) i32 {
        \\    std.debug.assert(a >= -1000);
        \\    return a + b;
        \\}
        \\test "addition with nested braces" {
        \\    if (true) {
        \\        try std.testing.expectEqual(@as(i32, 5), add(2, 3));
        \\        try testing.expect(add(1, 1) == 2);
        \\        try expectApproxEqAbs(@as(f64, 1.0), 1.0, 1e-9);
        \\    }
        \\}
        \\pub fn sub(a: i32, b: i32) i32 {
        \\    return a - b;
        \\}
    ;
    const spans = try extractCodeSpans(gpa, src);
    defer gpa.free(spans);
    try std.testing.expectEqual(@as(usize, 2), spans.len);
    try std.testing.expect(std.mem.find(u8, src[spans[0].start..spans[0].end], "fn add") != null);
    try std.testing.expect(std.mem.find(u8, src[spans[0].start..spans[0].end], "expectEqual") == null);
    try std.testing.expect(std.mem.find(u8, src[spans[1].start..spans[1].end], "fn sub") != null);
    try std.testing.expectEqual(@as(usize, 4), countAssertions(src));
}

test "computeZlibRatio distinguishes repetitive spam from algorithmic code" {
    const gpa = std.testing.allocator;

    try std.testing.expectApproxEqAbs(@as(f64, 0.0), try computeZlibRatio(gpa, ""), 1e-9);

    const spam = try gpa.alloc(u8, 4096);
    defer gpa.free(spam);
    @memset(spam, 'A');
    const spam_ratio = try computeZlibRatio(gpa, spam);
    try std.testing.expect(spam_ratio < 0.05);

    const varied =
        \\pub fn choleskySolve(n: usize, a: []const f64, b: []const f64, x: []f64, l: []f64) !void {
        \\    for (0..n) |i| {
        \\        for (0..i + 1) |j| {
        \\            var sum: f64 = a[i * n + j];
        \\            for (0..j) |k| sum -= l[i * n + k] * l[j * n + k];
        \\            if (i == j) {
        \\                if (sum <= 0.0) return error.NotPositiveDefinite;
        \\                l[i * n + j] = @sqrt(sum);
        \\            } else {
        \\                l[i * n + j] = sum / l[j * n + j];
        \\            }
        \\        }
        \\    }
        \\    for (0..n) |i| {
        \\        var s: f64 = b[i];
        \\        for (0..i) |k| s -= l[i * n + k] * x[k];
        \\        x[i] = s / l[i * n + i];
        \\    }
        \\}
    ;
    const code_ratio = try computeZlibRatio(gpa, varied);
    try std.testing.expect(code_ratio > 0.35);
    try std.testing.expect(code_ratio < 1.0);
}

test "deterministic 12-mutant site collection, mutation ops, and shuffle reproducibility" {
    const gpa = std.testing.allocator;
    const src =
        \\pub fn evaluate(a: i32, b: i32, flag: bool) i32 {
        \\    // comment with a == b + 5 and true should be ignored
        \\    const msg = "string with a != b < 3 and false should be ignored";
        \\    _ = msg;
        \\    var acc: i32 = 1;
        \\    if (a == b and flag == true) {
        \\        acc = a + 7;
        \\    } else if (a != b or flag == false) {
        \\        if (a < b) acc = b - a;
        \\        if (a <= b) acc = acc + 2;
        \\        if (a > b) acc = a - 3;
        \\        if (a >= b) acc = acc + 4;
        \\    }
        \\    var k: usize = 0;
        \\    while (k < 10) : (k += 1) {
        \\        if (k == 5) break;
        \\        acc += 1;
        \\    }
        \\    return acc;
        \\}
        \\test "ignored block" {
        \\    try std.testing.expect(1 == 1 and 2 < 3);
        \\}
    ;
    const files = [_]FileEntry{.{
        .name = @constCast("main.zig"),
        .content = @constCast(src),
    }};

    const sites_a = try collectMutantSites(gpa, &files);
    defer gpa.free(sites_a);
    const sites_b = try collectMutantSites(gpa, &files);
    defer gpa.free(sites_b);

    // Must find plenty of sites (>= 12) covering all operator families, excluding comments/strings/tests
    try std.testing.expect(sites_a.len >= 12);
    const test_pos = std.mem.find(u8, src, "test \"ignored block\"").?;
    const comment_end = std.mem.find(u8, src, "const msg").?;
    const str_start = std.mem.find(u8, src, "\"string with").?;
    const str_end = std.mem.find(u8, src, "_ = msg").?;
    var seen_ops: [16]bool = @splat(false);
    for (sites_a) |s| {
        try std.testing.expect(s.start < test_pos);
        try std.testing.expect(s.start >= comment_end);
        try std.testing.expect(!(s.start >= str_start and s.start < str_end));
        seen_ops[s.op_kind] = true;

        const mutated = try applyMutation(gpa, src, s);
        defer gpa.free(mutated);
        try std.testing.expect(!std.mem.eql(u8, src, mutated));
    }
    for (0..14) |op| {
        try std.testing.expect(seen_ops[op]);
    }

    // Deterministic SHA-256 seeded shuffle yields identical first-12 ordering across runs
    shuffleMutantSitesDeterministic(src, sites_a);
    shuffleMutantSitesDeterministic(src, sites_b);
    for (0..12) |k| {
        try std.testing.expectEqual(sites_a[k].start, sites_b[k].start);
        try std.testing.expectEqual(sites_a[k].end, sites_b[k].end);
        try std.testing.expectEqual(sites_a[k].op_kind, sites_b[k].op_kind);
    }
}

test "CB-1 regression: all 21 sandbox bypass payloads are blocked while legitimate Zig 0.17 code and comments pass" {
    const gpa = std.testing.allocator;
    const files = [_]FileEntry{
        .{ .name = @constCast("main.zig"), .content = @constCast("") },
    };

    const banned_payloads = [_][]const u8{
        // 1-2: extern FFI
        "extern \"c\" fn system([*:0]const u8) c_int;",
        "extern \"kernel32\" fn GetCurrentProcessId() callconv(.winapi) u32;",
        "extern fn puts([*:0]const u8) c_int;",
        // 3-4: std.posix / std.os.windows
        "const std = @import(\"std\"); const p = std.posix;",
        "const std = @import(\"std\"); const h = std.os.windows.HANDLE;",
        // 5-8: Zig 0.17 std.Io FS & net APIs
        "const std = @import(\"std\"); fn f() void { _ = std.Io.Dir.cwd(); }",
        "const std = @import(\"std\"); fn f(io: std.Io) !void { _ = try std.Io.Dir.cwd().readFileAlloc(io, \"a\", std.testing.allocator, .limited(64)); }",
        "const std = @import(\"std\"); fn f(io: std.Io) !void { try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = \"a\", .data = \"b\" }); }",
        "const std = @import(\"std\"); const ip = std.Io.net.IpAddress;",
        // 9-10: Zig 0.17 std.process.spawn / run
        "const std = @import(\"std\"); fn f(io: std.Io) !void { _ = try std.process.spawn(io, .{ .argv = &.{\"cmd\"} }); }",
        "const std = @import(\"std\"); fn f(io: std.Io) !void { _ = try std.process.run(std.testing.allocator, io, .{ .argv = &.{\"zig\"} }); }",
        // 11-12: direct @import("std").*
        "const n = @import(\"std\").net;",
        "const h = @import(\"std\").http;",
        // 13-14: aliased std.* (including forward-declared and nested-struct aliases)
        "fn f() void { _ = S.http; } const S = @import(\"std\");",
        "pub const Box = struct { const S = @import(\"std\"); pub fn f() void { _ = S.fs.cwd(); } };",
        "const S = @import(\"std\"); const I = S.Io; fn f() void { _ = I.File; }",
        // 15-16: whitespace / newline tricks
        "const std = @import(\"std\"); fn f() void { _ = std . fs . cwd(); }",
        "const std = @import(\"std\"); fn f() void { _ = std\n  .http; }",
        // 17: @"..." escaped identifier & hex-escape spoofing
        "const c = @\"cImport\";",
        "const std = @import(\"std\"); const h = std.@\"h\\x74tp\";",
        // 20-21: DynLib, inline asm, @extern, @field on std, pre-0.17 dead APIs
        "const std = @import(\"std\"); const d = std.DynLib;",
        "pub fn f() void { asm volatile (\"nop\"); }",
        "const p = @extern(*const fn () callconv(.c) void, .{ .name = \"exit\" });",
        "const std = @import(\"std\"); const h = @field(std, \"http\");",
        "const std = @import(\"std\"); fn f() void { _ = std.io.getStdOut(); }",
        "const std = @import(\"std\"); fn f() void { _ = std.time.milliTimestamp(); }",
        "const std = @import(\"std\"); fn f() void { _ = std.Io.Threaded; }",
        "const std = @import(\"std\"); fn f() void { _ = std.Io.Process; }",
        "const std = @import(\"std\"); fn f() void { _ = std.testing.io; }",
    };

    for (banned_payloads) |payload| {
        try std.testing.expect(findBannedConstruct(payload) != null);
    }

    // 18-19: @import comptime var, expression, whitespace before '(', path traversal
    const bad_imports = [_][]const u8{
        "const p = \"std\"; const s = @import(p);",
        "const s = @import (\"../secret.zig\");",
        "const s = @import\n(\"../secret.zig\");",
        "const s = @import(\"s\" ++ \"td\");",
        "const s = @import(\"sub/helper.zig\");",
        "const s = @import(\"..\\\\secret.zig\");",
    };
    for (bad_imports) |imp_src| {
        const err_opt = try checkAllowedImports(gpa, imp_src, &files);
        try std.testing.expect(err_opt != null);
        gpa.free(err_opt.?);
    }

    // L-1 & zero false positives: comments, strings, extern struct/union/enum, std.Io.Writer/Reader, .c/.child fields
    const safe_src =
        \\//! TOPIC: [systems] Safe Zig 0.17.0 module
        \\// Comment mentioning @cImport, std.fs.cwd, std.Io.Dir, extern "c" fn, asm, openFile
        \\const std = @import("std");
        \\const builtin = @import("builtin");
        \\pub const Header = extern struct { magic: u32, c: f64 };
        \\pub const Payload = extern union { a: u32, b: f32 };
        \\pub const Kind = extern enum(u8) { zero = 0, one = 1 };
        \\pub const Node = struct {
        \\    c: []f32,
        \\    pub fn child(self: Node, i: usize) f32 { return self.c[i]; }
        \\};
        \\pub fn format(buf: []u8, val: usize) ![]const u8 {
        \\    const doc = "@cImport std.http openFile @import(\"../evil.zig\")";
        \\    _ = doc;
        \\    var w = std.Io.Writer.fixed(buf);
        \\    try w.print("{d}", .{val});
        \\    return w.buffered();
        \\}
    ;
    try std.testing.expect(findBannedConstruct(safe_src) == null);
    try std.testing.expect((try checkAllowedImports(gpa, safe_src, &files)) == null);
}

test "HB-1 regression: brace-in-string in test block never blinds subsequent mutation sites and ops after strings are collected" {
    const gpa = std.testing.allocator;
    const trap_src =
        \\pub fn decoy(a: i32) i32 {
        \\    return a + 1;
        \\}
        \\test "brace trap in string and char and multiline" {
        \\    const trap1 = "{";
        \\    const trap2 = '{';
        \\    const trap3 =
        \\        \\{
        \\    ;
        \\    // comment brace {
        \\    _ = .{ trap1, trap2, trap3 };
        \\    try std.testing.expect(decoy(1) == 2);
        \\}
        \\pub fn realLogic(x: i32, y: i32, s: []const u8) bool {
        \\    const after_str = std.mem.eql(u8, s, "abc") and x == 5;
        \\    var acc: i32 = x * y;
        \\    var i: i32 = 0;
        \\    while (i < 10) : (i += 1) {
        \\        if (i == 3) continue;
        \\        acc = acc + i;
        \\    }
        \\    return after_str or acc > 20;
        \\}
    ;
    const spans = try extractCodeSpans(gpa, trap_src);
    defer gpa.free(spans);
    try std.testing.expectEqual(@as(usize, 2), spans.len);
    try std.testing.expect(std.mem.find(u8, trap_src[spans[1].start..spans[1].end], "pub fn realLogic") != null);

    const files = [_]FileEntry{.{ .name = @constCast("main.zig"), .content = @constCast(trap_src) }};
    const sites = try collectMutantSites(gpa, &files);
    defer gpa.free(sites);

    const real_pos = std.mem.find(u8, trap_src, "pub fn realLogic").?;
    var after_trap_count: usize = 0;
    var saw_mul = false;
    var saw_continue = false;
    var saw_after_str_and = false;
    var saw_after_str_eq = false;
    for (sites) |s| {
        if (s.start >= real_pos) {
            after_trap_count += 1;
            if (s.op_kind == 14) saw_mul = true;
            if (s.op_kind == 15) saw_continue = true;
            if (s.op_kind == 11) saw_after_str_and = true;
            if (s.op_kind == 0 and std.mem.eql(u8, trap_src[s.start..s.end], "==")) saw_after_str_eq = true;
        }
    }
    try std.testing.expect(after_trap_count >= 10);
    try std.testing.expect(saw_mul);
    try std.testing.expect(saw_continue);
    try std.testing.expect(saw_after_str_and);
    try std.testing.expect(saw_after_str_eq);
}

test "M-2 & L-1 regression: >2MB submission fails cleanly without StreamTooLong crash and corrupt gram_u still loads accepted_dirs" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const real_len = try tmp.dir.realPath(io, &pbuf);
    const root_p = pbuf[0..real_len];

    // M-2: > 2 MB main.zig returns structured GradeResult failure instead of error.StreamTooLong
    const big_dir = try std.fmt.allocPrint(gpa, "{s}/big_sub", .{root_p});
    defer gpa.free(big_dir);
    try Io.Dir.cwd().createDirPath(io, big_dir);
    const big_main = try std.fmt.allocPrint(gpa, "{s}/main.zig", .{big_dir});
    defer gpa.free(big_main);
    const big_buf = try gpa.alloc(u8, 2 * 1024 * 1024 + 4096);
    defer gpa.free(big_buf);
    @memset(big_buf, ' ');
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = big_main, .data = big_buf });

    const work_dir = try std.fmt.allocPrint(gpa, "{s}/work", .{root_p});
    defer gpa.free(work_dir);
    var res = try gradeSubmission(gpa, io, "zig", work_dir, big_dir, .self_check, null);
    defer res.deinit(gpa);
    try std.testing.expect(!res.passed);
    try std.testing.expectEqualSlices(u8, "submission file exceeds 2 MB limit", res.why);

    // L-1: corrupt / 0-byte gram_u.npy does NOT prevent accepted_dirs from loading
    const acc_dir = try std.fmt.allocPrint(gpa, "{s}/acc", .{root_p});
    defer gpa.free(acc_dir);
    try Io.Dir.cwd().createDirPath(io, acc_dir);
    const acc_npy = try std.fmt.allocPrint(gpa, "{s}/ingot_a.npy", .{acc_dir});
    defer gpa.free(acc_npy);
    const sample_grams = [_]u64{ 1, 2, 3 };
    try writeNpyU64File(io, acc_npy, &sample_grams);

    const bad_gram = try std.fmt.allocPrint(gpa, "{s}/corrupt.npy", .{root_p});
    defer gpa.free(bad_gram);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = bad_gram, .data = "BAD_MAGIC" });

    var ci = try CorpusIndex.init(gpa, io, bad_gram, &.{acc_dir});
    defer ci.deinit(io);
    try std.testing.expectEqual(@as(usize, 0), ci.gram_u.len);
    try std.testing.expectEqual(@as(usize, 1), ci.accepted.items.len);
    try std.testing.expectEqualSlices(u8, "ingot_a", ci.accepted.items[0].label);
}

test "CB-1R regression: struct-scoped aliases, expression @import, and indirect @field are all blocked" {
    const gpa = std.testing.allocator;
    const files = [_]FileEntry{};

    const bypass_payloads = [_][]const u8{
        "const W = struct { pub const s = @import(\"std\"); }; pub fn f() void { _ = W.s.process.run; }",
        "const W = struct { pub const s = @import(\"std\"); }; pub fn f() void { _ = W.s.os.windows; }",
        "const W = struct { pub const s = @import(\"std\"); }; pub fn f() void { _ = W.s.Io.Dir; }",
        "const W = struct { pub const s = @import(\"std\"); }; pub fn f() void { _ = W.s.http; }",
        "const W = struct { pub const s = @import(\"std\"); }; pub fn f() void { _ = W.s.Io.net; }",
        "const W = struct { pub const s = @import(\"std\"); }; pub fn f() void { _ = W.s.Io.Threaded; }",
        "const std = @import(\"std\"); const W = struct { pub const s = std; }; pub fn f() void { _ = W.s.process.run; }",
        "const std = @import(\"std\"); const W = struct { pub const t = std.testing; }; pub fn f() void { _ = W.t.io; }",
        "pub fn f() void { _ = (@import(\"std\")).process.run; }",
        "pub fn f() void { _ = (@import(\"std\")).os.windows; }",
        "pub fn f() void { _ = (@import(\"std\")).Io.Threaded; }",
        "fn getS() type { return @import(\"std\"); } pub fn f() void { _ = getS().process.run; }",
        "pub fn f() void { _ = .{@import(\"std\")}[0].process.run; }",
        "pub fn f() void { _ = @field((@import(\"std\")), \"process\"); }",
        "const std = @import(\"std\"); const W = struct { pub const s = std; }; pub fn f() void { _ = @field(W.s, \"http\"); }",
        "pub fn f() void { _ = @import(\"std\").http; }",
        // CB-1R2 value-escape & multi-file re-export vectors:
        "pub const s = @import(\"std\");",
        "const std = @import(\"std\"); fn g() type { return std; } pub fn f() void { _ = @field(g(), \"process\"); }",
        "const std = @import(\"std\"); pub fn f() void { _ = (std).process.run; }",
        "const std = @import(\"std\"); pub fn f() void { _ = (std).os.windows; }",
        "const std = @import(\"std\"); fn e(comptime S: type) type { return S.os.windows; } pub fn f() void { _ = e(std); }",
        "const std = @import(\"std\"); const t = .{std}; pub fn f() void { _ = t[0].process.run; }",
        "const std = @import(\"std\"); fn gf(comptime T: type, comptime n: []const u8) type { return @field(T, n); } pub fn f() void { _ = gf(std, \"http\"); }",
        "const std = @import(\"std\"); pub fn f() void { _ = @This().std.process.run; }",
        "const std = @import(\"std\"); pub const t = std.testing;",
        "const std = @import(\"std\"); fn h() type { return std.Io; } pub fn f() void { _ = h(); }",
        "const std = @import(\"std\"); const testing = std.testing; fn h() type { return testing; } pub fn f() void { _ = h(); }",
        // CB-1R3a file-scope @This() alias escapes & CB-1R3b lib/std/std.zig OS/Io backdoors:
        "const std = @import(\"std\"); const Self = @This(); fn g() type { return Self.std; }",
        "const std = @import(\"std\"); pub fn f() void { _ = (@This()).std; }",
        "const std = @import(\"std\"); fn g() type { return @This(); } pub fn f() void { _ = g(); }",
        "const std = @import(\"std\"); pub const T = struct { a: u8 }; const Self = @This();",
        "const std = @import(\"std\"); pub fn f() void { _ = std.Options.debug_io; }",
        "const std = @import(\"std\"); pub fn f() void { _ = std.options; }",
        "const std = @import(\"std\"); pub fn f() void { _ = std.Build; }",
        "const std = @import(\"std\"); pub fn f() void { _ = std.start; }",
        "const std = @import(\"std\"); pub fn f() void { _ = std.Progress; }",
        "const std = @import(\"std\"); pub fn f(x: anytype) void { _ = x.debug_threaded_io; }",
    };

    for (bypass_payloads) |payload| {
        const banned = findBannedConstruct(payload);
        const bad_imp = try checkAllowedImports(gpa, payload, &files);
        defer if (bad_imp) |m| gpa.free(m);
        try std.testing.expect(banned != null or bad_imp != null);
    }

    // Legitimate enum named Dir, struct-scoped @This(), .std struct field, non-pub `const testing = std.testing;`, and normal top-level @import must still pass
    const ok_maze =
        \\const std = @import("std");
        \\const testing = std.testing;
        \\pub const Dir = enum { north, south, east, west };
        \\pub const Stats = struct {
        \\    const Self = @This();
        \\    mean: f64,
        \\    std: f64,
        \\    pub fn zero() Self { return .{ .mean = 0.0, .std = 0.0 }; }
        \\    pub fn getStd(self: Self) f64 { return self.std; }
        \\};
        \\pub const Tagged = union(enum) {
        \\    a: u8,
        \\    pub fn me() type { return @This(); }
        \\};
        \\pub fn step(d: Dir) u8 { return @intFromEnum(d); }
        \\test "ok" { try testing.expectEqual(@as(u8, 0), step(.north)); }
    ;
    try std.testing.expect(findBannedConstruct(ok_maze) == null);
    try std.testing.expect((try checkAllowedImports(gpa, ok_maze, &files)) == null);
}
