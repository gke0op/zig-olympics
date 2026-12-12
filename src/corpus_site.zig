//! corpus_site — living-dataset importer for the Arena's "Verified Corpus" section.
//!
//! Streams Hellanodikai verified batches (`<batch_dir>/tiers/tier_{S,A,B}.jsonl`, one module per
//! line: sha256, id, origin, house, model, task, tier, verified_zig, mutant_kill, purity_score,
//! max_jaccard, source) and writes a static, zero-dependency dataset for GitHub Pages:
//!
//!   docs/data/corpus/manifest.json    full-corpus totals (every verified module, all batches)
//!   docs/data/corpus/growth.json      one point per day, so the totals grow visibly over time
//!   docs/data/corpus/index.json       compact metadata for the browsable site window
//!   docs/data/corpus/shards/NNNN.json sources for the site window, fetched lazily by the page
//!
//! The full corpus is far larger than a Pages site may hold, so only a bounded window of sources
//! ships (`--max-modules`, `--max-bytes`): tier S first, then A, then B, round-robin across houses
//! so every house is represented, best mutant-kill first. Totals always count everything.
//! Input batch directories are only read, never written. Tier files the judge uploaded gzipped
//! (`tier_S.jsonl.gz`) and/or split by `scripts/chunk.sh` (`<file>.part.aa`.. + `<file>.parts.sha256`)
//! are checked against that manifest and unpacked into `.zig-cache/corpus-unpack/`, then removed.
//!
//! usage: corpus_site --verified <batch_dir> [--verified <batch_dir> ...] [--verified-root <dir>] [--repo <dir>]
//! (`--verified-root` imports every batch directory directly under <dir>, sorted by name, so the
//! whole history is re-counted on each run; totals cover only the batches given.)
//!                    [--max-modules 3000] [--max-bytes 50331648] [--shard-modules 100]

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const site = @import("sync_site.zig");

const TIERS = [_][]const u8{ "S", "A", "B" };
/// Share of the site window each tier may claim before leftovers roll to the next tier.
const TIER_QUOTA_PCT = [_]usize{ 50, 35, 15 };
const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;
const MAX_MODULE_BYTES: usize = 256 * 1024;
const MAX_TASK_LEN: usize = 160;

const InRow = struct {
    sha256: []const u8 = "",
    id: []const u8 = "",
    house: []const u8 = "",
    model: []const u8 = "",
    task: []const u8 = "",
    athlete: []const u8 = "",
    verified_zig: []const u8 = "",
    mutant_kill: f64 = 0,
    purity_score: f64 = 0,
    max_jaccard: f64 = 0,
    source: []const u8 = "",
};

const Cand = struct {
    sha: [32]u8,
    tier: u8,
    kill: f32,
    purity: f32,
    jaccard: f32,
    bytes: u32,
    lines: u32,
    house: u16,
    batch: u16,
    file: u16,
    offset: u64,
    len: u32,
    id: []const u8,
    athlete: []const u8,
    task: []const u8,
    shard: u32 = 0,
};

const Agg = struct {
    modules: u64 = 0,
    bytes: u64 = 0,
    tier: [3]u64 = .{ 0, 0, 0 },
    kill_sum: f64 = 0,
};

const Named = struct {
    name: []const u8,
    model: []const u8 = "",
    zig: []const u8 = "",
    /// Batches only: the judge's `mutant_style` ("boundary" or "negate"), which sets the kill bar.
    style: []const u8 = "",
    agg: Agg = .{},
};

const Ctx = struct {
    arena: Allocator,
    gpa: Allocator,
    io: Io,
    seen: std.AutoHashMapUnmanaged([32]u8, void) = .empty,
    houses: std.ArrayList(Named) = .empty,
    house_idx: std.StringHashMapUnmanaged(u16) = .empty,
    batches: std.ArrayList(Named) = .empty,
    athletes: std.StringHashMapUnmanaged(Agg) = .empty,
    files: std.ArrayList([]const u8) = .empty,
    temp_files: std.ArrayList([]const u8) = .empty,
    cands: std.ArrayList(Cand) = .empty,
    total: Agg = .{},
    dup: u64 = 0,
    malformed: u64 = 0,
    oversize_lines: u64 = 0,
    withheld: u64 = 0,
};

/// Athlete = `id` up to its last `_<hash>` suffix (bank ids are `<athlete>_<hash12>`).
pub fn athleteFromId(id: []const u8) []const u8 {
    const us = std.mem.findScalarLast(u8, id, '_') orelse return id;
    if (us == 0) return id;
    return id[0..us];
}

pub fn parseSha(hex: []const u8) ?[32]u8 {
    if (hex.len != 64) return null;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, hex) catch return null;
    return out;
}

fn countLines(src: []const u8) u32 {
    if (src.len == 0) return 0;
    var n: u32 = 1;
    for (src) |c| {
        if (c == '\n') n += 1;
    }
    if (src[src.len - 1] == '\n') n -= 1;
    return n;
}

fn clip(s: []const u8, max: usize) []const u8 {
    if (s.len <= max) return s;
    var end = max;
    while (end > 0 and (s[end] & 0xC0) == 0x80) end -= 1; // keep UTF-8 intact
    return s[0..end];
}

fn round3(v: f64) f64 {
    return @round(v * 1000.0) / 1000.0;
}

fn houseIndex(ctx: *Ctx, house: []const u8, model: []const u8, zig: []const u8) !u16 {
    const name = if (house.len == 0) "unknown_house" else house;
    if (ctx.house_idx.get(name)) |i| return i;
    const i: u16 = @intCast(ctx.houses.items.len);
    const owned = try ctx.arena.dupe(u8, name);
    try ctx.houses.append(ctx.arena, .{
        .name = owned,
        .model = try ctx.arena.dupe(u8, model),
        .zig = try ctx.arena.dupe(u8, zig),
    });
    try ctx.house_idx.put(ctx.arena, owned, i);
    return i;
}

fn bump(a: *Agg, tier: u8, bytes: u64, kill: f64) void {
    a.modules += 1;
    a.bytes += bytes;
    a.tier[tier] += 1;
    a.kill_sum += kill;
}

/// Streams one tier file line by line (no whole-file load: real batches run to gigabytes).
fn scanTierFile(ctx: *Ctx, path: []const u8, tier: u8, batch: u16) !void {
    var f = Io.Dir.cwd().openFile(ctx.io, path, .{}) catch return;
    defer f.close(ctx.io);
    const file_idx: u16 = @intCast(ctx.files.items.len);
    try ctx.files.append(ctx.arena, try ctx.arena.dupe(u8, path));

    const buf = try ctx.gpa.alloc(u8, MAX_LINE_BYTES);
    defer ctx.gpa.free(buf);
    var fr = f.reader(ctx.io, buf);
    const r = &fr.interface;

    var offset: u64 = 0;
    while (true) {
        const line = r.takeDelimiter('\n') catch |err| switch (err) {
            error.StreamTooLong => {
                const skipped = r.discardDelimiterInclusive('\n') catch break;
                offset += skipped;
                ctx.oversize_lines += 1;
                continue;
            },
            else => return err,
        } orelse break;
        const line_off = offset;
        offset += line.len + 1;
        if (line.len == 0) continue;

        const parsed = std.json.parseFromSlice(InRow, ctx.gpa, line, .{ .ignore_unknown_fields = true }) catch {
            ctx.malformed += 1;
            continue;
        };
        defer parsed.deinit();
        const row = parsed.value;
        const sha = parseSha(row.sha256) orelse {
            ctx.malformed += 1;
            continue;
        };
        if (row.source.len == 0) {
            ctx.malformed += 1;
            continue;
        }
        const gop = try ctx.seen.getOrPut(ctx.gpa, sha);
        if (gop.found_existing) {
            ctx.dup += 1;
            continue;
        }

        const kill = std.math.clamp(row.mutant_kill, 0, 1);
        const bytes: u64 = row.source.len;
        const h = try houseIndex(ctx, row.house, row.model, row.verified_zig);
        bump(&ctx.total, tier, bytes, kill);
        bump(&ctx.houses.items[h].agg, tier, bytes, kill);
        bump(&ctx.batches.items[batch].agg, tier, bytes, kill);

        const ath_raw = if (row.athlete.len > 0) row.athlete else athleteFromId(row.id);
        const ath_gop = try ctx.athletes.getOrPut(ctx.arena, ath_raw);
        if (!ath_gop.found_existing) {
            ath_gop.key_ptr.* = try ctx.arena.dupe(u8, ath_raw);
            ath_gop.value_ptr.* = .{};
        }
        bump(ath_gop.value_ptr, tier, bytes, kill);

        // Site-window candidates must be small, publishable and free of leaks/internal names.
        if (bytes > MAX_MODULE_BYTES or site.scanForLeaks(row.source) != null or site.hasBabelCodename(row.source)) {
            ctx.withheld += 1;
            continue;
        }
        try ctx.cands.append(ctx.gpa, .{
            .sha = sha,
            .tier = tier,
            .kill = @floatCast(kill),
            .purity = @floatCast(row.purity_score),
            .jaccard = @floatCast(row.max_jaccard),
            .bytes = @intCast(bytes),
            .lines = countLines(row.source),
            .house = h,
            .batch = batch,
            .file = file_idx,
            .offset = line_off,
            .len = @intCast(line.len),
            .id = try ctx.arena.dupe(u8, clip(row.id, 96)),
            .athlete = ath_gop.key_ptr.*,
            .task = try ctx.arena.dupe(u8, clip(row.task, MAX_TASK_LEN)),
        });
    }
}

fn candBetter(_: void, a: Cand, b: Cand) bool {
    if (a.kill != b.kill) return a.kill > b.kill;
    if (a.purity != b.purity) return a.purity > b.purity;
    if (a.jaccard != b.jaccard) return a.jaccard < b.jaccard;
    return std.mem.order(u8, &a.sha, &b.sha) == .lt;
}

/// Picks the site window: tiers in order with quotas (leftovers roll forward), round-robin
/// across houses inside a tier, best candidate first, under a module and byte budget.
pub fn selectWindow(gpa: Allocator, cands: []Cand, n_houses: usize, max_modules: usize, max_bytes: u64) ![]Cand {
    std.mem.sort(Cand, cands, {}, candBetter);
    var picked: std.ArrayList(Cand) = .empty;
    errdefer picked.deinit(gpa);
    var used_bytes: u64 = 0;

    // One bucket per (tier, house), best first; `next` is each bucket's cursor.
    const n_b = TIERS.len * n_houses;
    const buckets = try gpa.alloc(std.ArrayList(Cand), n_b);
    defer gpa.free(buckets);
    for (buckets) |*b| b.* = .empty;
    defer for (buckets) |*b| b.deinit(gpa);
    const next = try gpa.alloc(usize, n_b);
    defer gpa.free(next);
    @memset(next, 0);
    for (cands) |c| try buckets[@as(usize, c.tier) * n_houses + c.house].append(gpa, c);

    // Pass 0 applies the tier quotas to both modules and bytes (unused share carries to the next
    // tier, so a byte-heavy tier S cannot crowd A and B out); pass 1 fills any room still left,
    // again best tier first, so a thin tier never leaves the window short.
    for (0..2) |pass| {
        var carry: usize = 0;
        var byte_carry: u64 = 0;
        for (0..TIERS.len) |t| {
            const quota = if (pass == 0) max_modules * TIER_QUOTA_PCT[t] / 100 + carry else max_modules -| picked.items.len;
            const byte_quota: u64 = if (pass == 0) max_bytes / 100 * TIER_QUOTA_PCT[t] + byte_carry else max_bytes;
            var tier_bytes: u64 = 0;
            var took: usize = 0;
            var progressed = true;
            while (took < quota and progressed) {
                progressed = false;
                for (0..n_houses) |h| {
                    if (took >= quota) break;
                    const bi = t * n_houses + h;
                    while (next[bi] < buckets[bi].items.len) {
                        const c = buckets[bi].items[next[bi]];
                        if (pass == 0 and tier_bytes + c.bytes > byte_quota) break; // left for pass 1
                        next[bi] += 1;
                        if (used_bytes + c.bytes > max_bytes) continue;
                        used_bytes += c.bytes;
                        tier_bytes += c.bytes;
                        try picked.append(gpa, c);
                        took += 1;
                        progressed = true;
                        break;
                    }
                }
            }
            carry = quota - took;
            byte_carry = byte_quota -| tier_bytes;
        }
    }
    return picked.toOwnedSlice(gpa);
}

fn formatIsoUtc(buf: *[32]u8, secs_signed: i64) []const u8 {
    const secs: u64 = if (secs_signed < 0) 0 else @intCast(secs_signed);
    const es: std.time.epoch.EpochSeconds = .{ .secs = secs };
    const ds = es.getDaySeconds();
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        yd.year,              md.month.numeric(),      @as(u32, md.day_index) + 1,
        ds.getHoursIntoDay(), ds.getMinutesIntoHour(), ds.getSecondsIntoMinute(),
    }) catch "1970-01-01T00:00:00Z";
}

fn writeAgg(jw: *std.json.Stringify, a: Agg) !void {
    try jw.objectField("modules");
    try jw.write(a.modules);
    try jw.objectField("approx_tokens");
    try jw.write(a.bytes / 4);
    try jw.objectField("bytes");
    try jw.write(a.bytes);
    for (TIERS, 0..) |t, i| {
        try jw.objectField(t);
        try jw.write(a.tier[i]);
    }
    try jw.objectField("mean_kill");
    try jw.write(if (a.modules == 0) 0 else round3(a.kill_sum / @as(f64, @floatFromInt(a.modules))));
}

fn writeOut(ctx: *Ctx, path: []const u8, data: []const u8) !void {
    if (site.scanForLeaks(data)) |leak| {
        std.debug.print("LEAK GUARD: pattern at byte {d} in {s}; refusing to write\n", .{ leak.offset, path });
        return error.PublicArtifactLeakDetected;
    }
    try Io.Dir.cwd().writeFile(ctx.io, .{ .sub_path = path, .data = data });
}

fn writeManifest(ctx: *Ctx, out_dir: []const u8, generated_at: []const u8, window: []const Cand, window_bytes: u64, n_shards: usize, cfg: Config) !void {
    var out: Io.Writer.Allocating = .init(ctx.gpa);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };
    try jw.beginObject();
    try jw.objectField("generated_at");
    try jw.write(generated_at);
    try jw.objectField("token_estimate");
    try jw.write("bytes / 4 (same estimate the judge reports)");
    try jw.objectField("totals");
    try jw.beginObject();
    try writeAgg(&jw, ctx.total);
    try jw.endObject();
    try jw.objectField("duplicates_skipped");
    try jw.write(ctx.dup);
    try jw.objectField("malformed_rows");
    try jw.write(ctx.malformed + ctx.oversize_lines);
    try jw.objectField("withheld_from_site");
    try jw.write(ctx.withheld);

    try jw.objectField("site_window");
    try jw.beginObject();
    try jw.objectField("modules");
    try jw.write(window.len);
    try jw.objectField("bytes");
    try jw.write(window_bytes);
    try jw.objectField("shards");
    try jw.write(n_shards);
    try jw.objectField("max_modules");
    try jw.write(cfg.max_modules);
    try jw.objectField("max_bytes");
    try jw.write(cfg.max_bytes);
    try jw.endObject();

    try jw.objectField("houses");
    try jw.beginArray();
    for (ctx.houses.items) |h| {
        try jw.beginObject();
        try jw.objectField("house");
        try jw.write(h.name);
        try jw.objectField("model");
        try jw.write(h.model);
        try writeAgg(&jw, h.agg);
        try jw.endObject();
    }
    try jw.endArray();

    try jw.objectField("batches");
    try jw.beginArray();
    for (ctx.batches.items) |b| {
        try jw.beginObject();
        try jw.objectField("batch");
        try jw.write(b.name);
        if (b.style.len > 0) {
            try jw.objectField("mutant_style");
            try jw.write(b.style);
        }
        try writeAgg(&jw, b.agg);
        try jw.endObject();
    }
    try jw.endArray();

    // Top athletes by verified modules.
    const AthRow = struct { name: []const u8, agg: Agg };
    var aths: std.ArrayList(AthRow) = .empty;
    defer aths.deinit(ctx.gpa);
    var it = ctx.athletes.iterator();
    while (it.next()) |e| try aths.append(ctx.gpa, .{ .name = e.key_ptr.*, .agg = e.value_ptr.* });
    std.mem.sort(AthRow, aths.items, {}, struct {
        fn lt(_: void, a: AthRow, b: AthRow) bool {
            if (a.agg.modules != b.agg.modules) return a.agg.modules > b.agg.modules;
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    }.lt);
    try jw.objectField("athletes_total");
    try jw.write(aths.items.len);
    try jw.objectField("athletes");
    try jw.beginArray();
    for (aths.items[0..@min(aths.items.len, 50)]) |a| {
        try jw.beginObject();
        try jw.objectField("athlete");
        try jw.write(a.name);
        try writeAgg(&jw, a.agg);
        try jw.endObject();
    }
    try jw.endArray();
    try jw.endObject();
    try out.writer.writeByte('\n');

    const p = try std.fmt.allocPrint(ctx.arena, "{s}/manifest.json", .{out_dir});
    try writeOut(ctx, p, out.written());
}

/// Upserts today's point into growth.json, keeping earlier days, so the page can chart growth.
fn writeGrowth(ctx: *Ctx, out_dir: []const u8, generated_at: []const u8) !void {
    const p = try std.fmt.allocPrint(ctx.arena, "{s}/growth.json", .{out_dir});
    const Point = struct { date: []const u8, modules: u64 = 0, approx_tokens: u64 = 0, S: u64 = 0, A: u64 = 0, B: u64 = 0 };
    var points: std.ArrayList(Point) = .empty;
    defer points.deinit(ctx.gpa);
    const today = generated_at[0..10];

    if (Io.Dir.cwd().readFileAlloc(ctx.io, p, ctx.arena, .limited(4 * 1024 * 1024))) |raw| {
        if (std.json.parseFromSliceLeaky([]Point, ctx.arena, raw, .{ .ignore_unknown_fields = true })) |old| {
            for (old) |pt| {
                if (site.isValidIsoDate(pt.date) and !std.mem.eql(u8, pt.date, today)) try points.append(ctx.gpa, pt);
            }
        } else |_| {}
    } else |_| {}
    try points.append(ctx.gpa, .{
        .date = today,
        .modules = ctx.total.modules,
        .approx_tokens = ctx.total.bytes / 4,
        .S = ctx.total.tier[0],
        .A = ctx.total.tier[1],
        .B = ctx.total.tier[2],
    });
    std.mem.sort(Point, points.items, {}, struct {
        fn lt(_: void, a: Point, b: Point) bool {
            return std.mem.order(u8, a.date, b.date) == .lt;
        }
    }.lt);

    var out: Io.Writer.Allocating = .init(ctx.gpa);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };
    try jw.write(points.items);
    try out.writer.writeByte('\n');
    try writeOut(ctx, p, out.written());
}

fn readSourceAt(ctx: *Ctx, c: Cand) ![]u8 {
    var f = try Io.Dir.cwd().openFile(ctx.io, ctx.files.items[c.file], .{});
    defer f.close(ctx.io);
    const line = try ctx.gpa.alloc(u8, c.len);
    defer ctx.gpa.free(line);
    const n = try f.readPositionalAll(ctx.io, line, c.offset);
    if (n != c.len) return error.ShortRead;
    const parsed = try std.json.parseFromSlice(InRow, ctx.gpa, line, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    return site.sanitizeZigSource(ctx.gpa, parsed.value.source);
}

fn writeShardsAndIndex(ctx: *Ctx, out_dir: []const u8, window: []Cand, shard_modules: usize) !usize {
    const shard_dir = try std.fmt.allocPrint(ctx.arena, "{s}/shards", .{out_dir});
    try Io.Dir.cwd().createDirPath(ctx.io, shard_dir);

    const n_shards = (window.len + shard_modules - 1) / shard_modules;
    var s: usize = 0;
    while (s < n_shards) : (s += 1) {
        const lo = s * shard_modules;
        const hi = @min(window.len, lo + shard_modules);
        var out: Io.Writer.Allocating = .init(ctx.gpa);
        defer out.deinit();
        var jw: std.json.Stringify = .{ .writer = &out.writer };
        try jw.beginObject();
        try jw.objectField("shard");
        try jw.write(s);
        try jw.objectField("rows");
        try jw.beginArray();
        for (window[lo..hi]) |*c| {
            c.shard = @intCast(s);
            const src = try readSourceAt(ctx, c.*);
            defer ctx.gpa.free(src);
            const hex = std.fmt.bytesToHex(c.sha, .lower);
            try jw.beginObject();
            try jw.objectField("sha256");
            try jw.write(&hex);
            try jw.objectField("source");
            try jw.write(src);
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();
        try out.writer.writeByte('\n');
        const p = try std.fmt.allocPrint(ctx.arena, "{s}/{d:0>4}.json", .{ shard_dir, s });
        try writeOut(ctx, p, out.written());
    }

    // Prune shards left over from a larger earlier window.
    var d = Io.Dir.cwd().openDir(ctx.io, shard_dir, .{ .iterate = true }) catch return n_shards;
    defer d.close(ctx.io);
    var stale: std.ArrayList([]const u8) = .empty;
    defer stale.deinit(ctx.gpa);
    var it = d.iterate();
    while (try it.next(ctx.io)) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.name, ".json")) continue;
        const num = std.fmt.parseInt(usize, e.name[0 .. e.name.len - 5], 10) catch continue;
        if (num >= n_shards) try stale.append(ctx.gpa, try ctx.arena.dupe(u8, e.name));
    }
    for (stale.items) |name| d.deleteFile(ctx.io, name) catch {};

    // Compact columnar index: one small array per module, house/batch by index.
    var out: Io.Writer.Allocating = .init(ctx.gpa);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer };
    try jw.beginObject();
    try jw.objectField("fields");
    try jw.write([_][]const u8{ "sha256", "id", "tier", "house", "athlete", "task", "approx_tokens", "lines", "kill", "purity", "jaccard", "batch", "shard" });
    try jw.objectField("houses");
    try jw.beginArray();
    for (ctx.houses.items) |h| {
        try jw.beginArray();
        try jw.write(h.name);
        try jw.write(h.model);
        try jw.endArray();
    }
    try jw.endArray();
    try jw.objectField("batches");
    try jw.beginArray();
    for (ctx.batches.items) |b| try jw.write(b.name);
    try jw.endArray();
    try jw.objectField("rows");
    try jw.beginArray();
    for (window) |c| {
        const hex = std.fmt.bytesToHex(c.sha, .lower);
        try jw.beginArray();
        try jw.write(&hex);
        try jw.write(c.id);
        try jw.write(TIERS[c.tier]);
        try jw.write(c.house);
        try jw.write(c.athlete);
        try jw.write(c.task);
        try jw.write(c.bytes / 4);
        try jw.write(c.lines);
        try jw.write(round3(c.kill));
        try jw.write(round3(c.purity));
        try jw.write(round3(c.jaccard));
        try jw.write(c.batch);
        try jw.write(c.shard);
        try jw.endArray();
    }
    try jw.endArray();
    try jw.endObject();
    try out.writer.writeByte('\n');
    const ip = try std.fmt.allocPrint(ctx.arena, "{s}/index.json", .{out_dir});
    try writeOut(ctx, ip, out.written());
    return n_shards;
}

const Config = struct {
    repo: []const u8 = ".",
    max_modules: usize = 3000,
    max_bytes: u64 = 48 * 1024 * 1024,
    shard_modules: usize = 100,
};

fn fileExists(io: Io, path: []const u8) bool {
    var f = Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

fn fileSha256Hex(io: Io, path: []const u8, buf: []u8) ![64]u8 {
    var f = try Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    var fr = f.reader(io, &.{});
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    while (true) {
        const n = try fr.interface.readSliceShort(buf);
        h.update(buf[0..n]);
        if (n < buf.len) break;
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

fn lessStr(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// One `sha256sum` line of a chunk.sh manifest: `<64 hex>  <name>` or `<64 hex>  <name>  #whole`.
const ManLine = struct { hex: []const u8, name: []const u8, whole: bool };

fn parseManLine(line: []const u8) ?ManLine {
    const t = std.mem.trim(u8, line, " \t\r");
    if (t.len < 66) return null;
    const hex = t[0..64];
    for (hex) |c| if (!std.ascii.isHex(c)) return null;
    var it = std.mem.tokenizeAny(u8, t[64..], " \t*");
    const name = it.next() orelse return null;
    const whole = if (it.next()) |tag| std.mem.eql(u8, tag, "#whole") else false;
    return .{ .hex = hex, .name = name, .whole = whole };
}

/// Rebuilds `<name>` from its chunk.sh parts in `src_dir` into `dest`. When `<name>.parts.sha256`
/// exists every part and the joined whole must match it (a missing or truncated part fails the run
/// rather than silently shrinking the corpus). Returns false when there are no parts.
fn joinParts(ctx: *Ctx, src_dir: []const u8, name: []const u8, dest: []const u8) !bool {
    var parts: std.ArrayList([]const u8) = .empty;
    {
        var d = Io.Dir.cwd().openDir(ctx.io, src_dir, .{ .iterate = true }) catch return false;
        defer d.close(ctx.io);
        var it = d.iterate();
        while (try it.next(ctx.io)) |e| {
            if (e.name.len == name.len + 8 and std.mem.startsWith(u8, e.name, name) and
                std.mem.eql(u8, e.name[name.len..][0..6], ".part."))
                try parts.append(ctx.arena, try ctx.arena.dupe(u8, e.name));
        }
    }
    if (parts.items.len == 0) return false;
    std.mem.sort([]const u8, parts.items, {}, lessStr);

    const hbuf = try ctx.gpa.alloc(u8, 1 << 20);
    defer ctx.gpa.free(hbuf);
    const man_path = try std.fmt.allocPrint(ctx.arena, "{s}/{s}.parts.sha256", .{ src_dir, name });
    var whole_hex: ?[]const u8 = null;
    if (Io.Dir.cwd().readFileAlloc(ctx.io, man_path, ctx.arena, .limited(1 << 20))) |man| {
        var listed: usize = 0;
        var lines = std.mem.splitScalar(u8, man, '\n');
        while (lines.next()) |line| {
            const ml = parseManLine(line) orelse continue;
            if (ml.whole) {
                whole_hex = ml.hex;
                continue;
            }
            listed += 1;
            const pp = try std.fmt.allocPrint(ctx.arena, "{s}/{s}", .{ src_dir, ml.name });
            const got = fileSha256Hex(ctx.io, pp, hbuf) catch {
                std.debug.print("error: {s} lists {s}, which is missing\n", .{ man_path, ml.name });
                return error.ChunkPartMissing;
            };
            if (!std.ascii.eqlIgnoreCase(&got, ml.hex)) {
                std.debug.print("error: {s} does not match {s}\n", .{ ml.name, man_path });
                return error.ChunkPartCorrupt;
            }
        }
        if (listed != parts.items.len) {
            std.debug.print("error: {s} lists {d} parts, found {d}\n", .{ man_path, listed, parts.items.len });
            return error.ChunkPartCountMismatch;
        }
    } else |_| {
        std.debug.print("warning: joining {s} without {s} (unchecked)\n", .{ name, man_path });
    }

    {
        var out = try Io.Dir.cwd().createFile(ctx.io, dest, .{});
        defer out.close(ctx.io);
        var wbuf: [64 * 1024]u8 = undefined;
        var fw = out.writer(ctx.io, &wbuf);
        for (parts.items) |part| {
            const pp = try std.fmt.allocPrint(ctx.arena, "{s}/{s}", .{ src_dir, part });
            var f = try Io.Dir.cwd().openFile(ctx.io, pp, .{});
            defer f.close(ctx.io);
            var rbuf: [64 * 1024]u8 = undefined;
            var fr = f.reader(ctx.io, &rbuf);
            _ = try fr.interface.streamRemaining(&fw.interface);
        }
        try fw.interface.flush();
    }
    if (whole_hex) |want| {
        const got = try fileSha256Hex(ctx.io, dest, hbuf);
        if (!std.ascii.eqlIgnoreCase(&got, want)) {
            std.debug.print("error: joined {s} does not match its #whole sha256\n", .{name});
            return error.ChunkWholeCorrupt;
        }
    }
    return true;
}

fn gunzipTo(ctx: *Ctx, gz_path: []const u8, dest: []const u8) !void {
    var in = try Io.Dir.cwd().openFile(ctx.io, gz_path, .{});
    defer in.close(ctx.io);
    var rbuf: [64 * 1024]u8 = undefined;
    var fr = in.reader(ctx.io, &rbuf);
    const window = try ctx.gpa.alloc(u8, std.compress.flate.max_window_len);
    defer ctx.gpa.free(window);
    var dec = std.compress.flate.Decompress.init(&fr.interface, .gzip, window);
    var out = try Io.Dir.cwd().createFile(ctx.io, dest, .{});
    defer out.close(ctx.io);
    var wbuf: [64 * 1024]u8 = undefined;
    var fw = out.writer(ctx.io, &wbuf);
    _ = try dec.reader.streamRemaining(&fw.interface);
    try fw.interface.flush();
}

/// Path of a plain `tier_<t>.jsonl` for a batch (under `tiers/` or flat in the batch dir); a gzipped
/// and/or split copy is unpacked into `cache_dir` first. Null when the batch has no such tier.
fn resolveTierFile(ctx: *Ctx, dir: []const u8, t: []const u8, cache_dir: []const u8) !?[]const u8 {
    const tiers_sub = try std.fmt.allocPrint(ctx.arena, "{s}/tiers", .{dir});
    // The judge's run dir keeps tiers under tiers/; its Drive upload lays them flat in the batch dir.
    return (try resolveTierIn(ctx, tiers_sub, t, cache_dir)) orelse try resolveTierIn(ctx, dir, t, cache_dir);
}

fn resolveTierIn(ctx: *Ctx, tiers_dir: []const u8, t: []const u8, cache_dir: []const u8) !?[]const u8 {
    const plain_name = try std.fmt.allocPrint(ctx.arena, "tier_{s}.jsonl", .{t});
    const gz_name = try std.fmt.allocPrint(ctx.arena, "{s}.gz", .{plain_name});
    const plain = try std.fmt.allocPrint(ctx.arena, "{s}/{s}", .{ tiers_dir, plain_name });
    if (fileExists(ctx.io, plain)) return plain;

    try Io.Dir.cwd().createDirPath(ctx.io, cache_dir);
    const cache_plain = try std.fmt.allocPrint(ctx.arena, "{s}/{s}", .{ cache_dir, plain_name });
    if (try joinParts(ctx, tiers_dir, plain_name, cache_plain)) {
        try ctx.temp_files.append(ctx.arena, cache_plain);
        return cache_plain;
    }
    var gz_path = try std.fmt.allocPrint(ctx.arena, "{s}/{s}", .{ tiers_dir, gz_name });
    if (!fileExists(ctx.io, gz_path)) {
        const cache_gz = try std.fmt.allocPrint(ctx.arena, "{s}/{s}", .{ cache_dir, gz_name });
        if (!try joinParts(ctx, tiers_dir, gz_name, cache_gz)) return null;
        try ctx.temp_files.append(ctx.arena, cache_gz);
        gz_path = cache_gz;
    }
    try gunzipTo(ctx, gz_path, cache_plain);
    try ctx.temp_files.append(ctx.arena, cache_plain);
    return cache_plain;
}

/// The batch's `manifest.json` `mutant_style`, when it is a plain word.
fn readMutantStyle(ctx: *Ctx, dir: []const u8) []const u8 {
    const p = std.fmt.allocPrint(ctx.arena, "{s}/manifest.json", .{dir}) catch return "";
    const raw = Io.Dir.cwd().readFileAlloc(ctx.io, p, ctx.arena, .limited(4 * 1024 * 1024)) catch return "";
    const M = struct { mutant_style: []const u8 = "" };
    const parsed = std.json.parseFromSliceLeaky(M, ctx.arena, raw, .{ .ignore_unknown_fields = true }) catch return "";
    const st = parsed.mutant_style;
    return if (st.len <= 24 and site.isSafePathSegment(st)) st else "";
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = try init.minimal.args.toSlice(arena);

    var cfg: Config = .{};
    var inputs: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const has_val = i + 1 < args.len;
        if (std.mem.eql(u8, a, "--verified") and has_val) {
            try inputs.append(arena, args[i + 1]);
            i += 1;
        } else if (std.mem.eql(u8, a, "--verified-root") and has_val) {
            const root = args[i + 1];
            i += 1;
            var d = try Io.Dir.cwd().openDir(io, root, .{ .iterate = true });
            defer d.close(io);
            var names: std.ArrayList([]const u8) = .empty;
            var it = d.iterate();
            while (try it.next(io)) |e| {
                if (e.kind == .directory and e.name[0] != '.') try names.append(arena, try arena.dupe(u8, e.name));
            }
            std.mem.sort([]const u8, names.items, {}, lessStr);
            for (names.items) |n| try inputs.append(arena, try std.fmt.allocPrint(arena, "{s}/{s}", .{ root, n }));
        } else if (std.mem.eql(u8, a, "--repo") and has_val) {
            cfg.repo = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, a, "--max-modules") and has_val) {
            cfg.max_modules = try std.fmt.parseInt(usize, args[i + 1], 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--max-bytes") and has_val) {
            cfg.max_bytes = try std.fmt.parseInt(u64, args[i + 1], 10);
            i += 1;
        } else if (std.mem.eql(u8, a, "--shard-modules") and has_val) {
            cfg.shard_modules = @max(1, try std.fmt.parseInt(usize, args[i + 1], 10));
            i += 1;
        } else if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print("usage: corpus_site --verified <batch_dir> [--verified ...] [--verified-root <dir>] [--repo <dir>] [--max-modules N] [--max-bytes N] [--shard-modules N]\n", .{});
            return;
        }
    }
    if (inputs.items.len == 0) {
        std.debug.print("error: give at least one --verified <batch_dir> (holding tiers/tier_S.jsonl etc.)\n", .{});
        return error.MissingVerifiedArg;
    }

    var ctx: Ctx = .{ .arena = arena, .gpa = gpa, .io = io };
    defer ctx.seen.deinit(gpa);
    defer ctx.cands.deinit(gpa);

    for (inputs.items) |dir| {
        const base = std.fs.path.basename(std.mem.trimEnd(u8, dir, "/"));
        const batch_name = if (site.isSafePathSegment(base)) base else "batch";
        const b: u16 = @intCast(ctx.batches.items.len);
        try ctx.batches.append(arena, .{ .name = try arena.dupe(u8, batch_name), .style = readMutantStyle(&ctx, dir) });
        const cache_dir = try std.fmt.allocPrint(arena, "{s}/.zig-cache/corpus-unpack/b{d}", .{ cfg.repo, b });
        var found: usize = 0;
        for (TIERS, 0..) |t, ti| {
            const p = try resolveTierFile(&ctx, dir, t, cache_dir) orelse continue;
            found += 1;
            try scanTierFile(&ctx, p, @intCast(ti), b);
        }
        if (found == 0) std.debug.print("warning: {s} has no tier_S/A/B.jsonl (plain, .gz or chunk.sh parts, under tiers/ or flat)\n", .{dir});
    }
    defer for (ctx.temp_files.items) |tf| Io.Dir.cwd().deleteFile(io, tf) catch {};

    if (ctx.total.modules == 0) {
        std.debug.print("error: no verified modules found in the given batches; leaving docs/data/corpus/ untouched\n", .{});
        return error.NoVerifiedModules;
    }
    const window = try selectWindow(gpa, ctx.cands.items, ctx.houses.items.len, cfg.max_modules, cfg.max_bytes);
    defer gpa.free(window);
    var window_bytes: u64 = 0;
    for (window) |c| window_bytes += c.bytes;

    const out_dir = try std.fmt.allocPrint(arena, "{s}/docs/data/corpus", .{cfg.repo});
    try Io.Dir.cwd().createDirPath(io, out_dir);
    var ts_buf: [32]u8 = undefined;
    const generated_at = formatIsoUtc(&ts_buf, Io.Clock.real.now(io).toSeconds());

    const n_shards = try writeShardsAndIndex(&ctx, out_dir, window, cfg.shard_modules);
    try writeManifest(&ctx, out_dir, generated_at, window, window_bytes, n_shards, cfg);
    try writeGrowth(&ctx, out_dir, generated_at);

    std.debug.print(
        "corpus_site OK: {d} verified modules (S {d} / A {d} / B {d}), ~{d} tokens, {d} batches, {d} houses | site window {d} modules, {d} bytes, {d} shards | {d} duplicates, {d} malformed, {d} withheld\n",
        .{
            ctx.total.modules,   ctx.total.tier[0],     ctx.total.tier[1],    ctx.total.tier[2],
            ctx.total.bytes / 4, ctx.batches.items.len, ctx.houses.items.len, window.len,
            window_bytes,        n_shards,              ctx.dup,              ctx.malformed + ctx.oversize_lines,
            ctx.withheld,
        },
    );
}

test "athleteFromId strips the trailing hash" {
    try std.testing.expectEqualStrings("or98", athleteFromId("or98_124ae0260279"));
    try std.testing.expectEqualStrings("Ironwood", athleteFromId("Ironwood_3a556add9ab7"));
    try std.testing.expectEqualStrings("plain", athleteFromId("plain"));
}

test "parseSha rejects bad hex" {
    try std.testing.expect(parseSha("zz") == null);
    try std.testing.expect(parseSha("3a556add9ab7c0b5c85ae3a0441215ed9cf620f0199e6b071b44204a9805f50d") != null);
}

test "selectWindow honours tier order, house round-robin and budgets" {
    const gpa = std.testing.allocator;
    var cands: [6]Cand = undefined;
    for (&cands, 0..) |*c, k| {
        c.* = .{
            .sha = @splat(@intCast(k)),
            .tier = if (k < 4) 0 else 1,
            .kill = 1.0 - @as(f32, @floatFromInt(k)) * 0.1,
            .purity = 0.5,
            .jaccard = 0.1,
            .bytes = 100,
            .lines = 10,
            .house = @intCast(k % 2),
            .batch = 0,
            .file = 0,
            .offset = 0,
            .len = 0,
            .id = "x",
            .athlete = "a",
            .task = "t",
        };
    }
    // 4 modules: S quota 2 (round-robin -> one per house), A quota 1, B has none, so the fill
    // pass tops the window up from S again.
    const w = try selectWindow(gpa, &cands, 2, 4, 1 << 20);
    defer gpa.free(w);
    try std.testing.expectEqual(@as(usize, 4), w.len);
    try std.testing.expectEqual(@as(u8, 0), w[0].tier);
    try std.testing.expect(w[0].house != w[1].house);

    // Byte budget caps the window.
    const w2 = try selectWindow(gpa, &cands, 2, 6, 250);
    defer gpa.free(w2);
    try std.testing.expectEqual(@as(usize, 2), w2.len);
}

test "parseManLine reads chunk.sh manifests" {
    const part = parseManLine("3a556add9ab7c0b5c85ae3a0441215ed9cf620f0199e6b071b44204a9805f50d  tier_S.jsonl.gz.part.aa").?;
    try std.testing.expectEqualStrings("tier_S.jsonl.gz.part.aa", part.name);
    try std.testing.expect(!part.whole);
    const whole = parseManLine("3a556add9ab7c0b5c85ae3a0441215ed9cf620f0199e6b071b44204a9805f50d  tier_S.jsonl.gz  #whole").?;
    try std.testing.expect(whole.whole);
    try std.testing.expect(parseManLine("not a line") == null);
}

test "countLines and clip" {
    try std.testing.expectEqual(@as(u32, 2), countLines("a\nb\n"));
    try std.testing.expectEqual(@as(u32, 2), countLines("a\nb"));
    try std.testing.expectEqualStrings("ab", clip("abc", 2));
}
