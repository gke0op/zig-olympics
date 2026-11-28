//! sync_site.zig — Pure Zig 0.17.0 Snapshot Importer, Sanitizer, WASM Test Compiler,
//! Hugging Face Dataset Packager, README Generator & SIMD Leak Self-Audit Gate.
//!
//! Reads a live tournament directory STRICTLY READ-ONLY and emits all sanitized
//! public artifacts into `zig-olympics/`:
//!   - `data/leaderboard.json` + `docs/data/leaderboard.json`
//!   - `data/history/YYYY-MM-DD.json` + `index.json` (mirrored to `docs/data/history/`)
//!   - `data/showcase/<id>.zig` + `index.json` (mirrored to `docs/data/showcase/`)
//!   - `docs/wasm/tests/<id>.wasm` (Tier 1 live in-browser Zig 0.17.0 test suites)
//!   - `docs/commentary.json` (sanitized Maximus & Dr. Vespera broadcast feed)
//!   - `README.md` (auto-updated daily leaderboard with 3 orthogonal tables)
//!   - `dist/ingot-zig-olympics/{verdicts.jsonl,ingots.jsonl,README.md}`
//!
//! CLI:
//!   sync_site --source <olympics_dir> [--repo <dir>] [--zig-exe <path>]
//!             [--skip-wasm] [--skip-dataset]

const builtin = @import("builtin");
const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

// Comptime-constructed sensitive host identifier so source contains no raw local paths.
const NEEDLE_WIN_BS = "C:\\Users";
const NEEDLE_WIN_FS = "C:/Users";
const NEEDLE_USER = "Mon" ++ "ster";
const NEEDLE_USER_LO = "mon" ++ "ster";
const NEEDLE_USER_UP = "MON" ++ "STER";
const NEEDLE_PILAB = "pi-" ++ "lab";
const NEEDLE_FILE_URI = "file:///";

// ---------------- Public Data Structures ----------------

pub const LeakMatch = struct {
    pattern: []const u8,
    offset: usize,
};

pub const ShowcaseRef = struct {
    id: []const u8,
    task: []const u8,
    athlete_id: []const u8,
};

const TopicInfo = struct {
    area: []const u8,
    title: []const u8,
};

const StateHouse = struct {
    key: []const u8,
    house: []const u8,
    model_full: []const u8,
    provider: []const u8,
    cuts: u64,
};

const StateAthlete = struct {
    id: []const u8,
    name: []const u8,
    home_model: []const u8,
    passes: u64,
    fails: u64,
    cuts: u64,
    tokens: u64,
};

const Verdict = struct {
    task: []const u8,
    title: []const u8,
    domain: []const u8,
    ath: []const u8,
    name: []const u8,
    house: []const u8,
    model: []const u8,
    provider: []const u8,
    track: []const u8,
    passed: bool,
    cutoff: bool,
    duplicate_pass: bool = false,
    why: []const u8,
    timestamp: []const u8,
    date: []const u8,
    sha256: []const u8,
    secs: f64,
    tool_calls: u64,
    llm_in: u64,
    llm_out: u64,
    tests: u64,
    asserts: u64,
    mutation: f64,
    mutants: u64,
    lines: u64,
    bytes: u64,
    zlib_ratio: f64,
    tokens: u64,
    corpus_overlap: f64,
};

const HouseAgg = struct {
    house: []const u8,
    model: []const u8,
    provider: []const u8,
    track: []const u8,
    passes: u64 = 0,
    fails: u64 = 0,
    cuts: u64 = 0,
    verdict_cuts: u64 = 0,
    perfect_100: u64 = 0,
    verified_tokens: u64 = 0,
    mut_sum: f64 = 0.0,
    tests_sum: u64 = 0,
    secs_sum: f64 = 0.0,
    secs_cnt: u64 = 0,
};

const ConstructorRow = struct {
    rank: u32,
    house: []const u8,
    model: []const u8,
    provider: []const u8,
    track: []const u8,
    passes: u64,
    fails: u64,
    cuts: u64,
    pass_rate: f64,
    cut_rate: f64,
    mean_mutation: f64,
    perfect_100: u64,
    verified_tokens: u64,
    avg_tok_per_pass: u64,
    avg_tests: f64,
    avg_secs: f64,
};

const DomainHouseAgg = struct {
    house: []const u8,
    passes: u64 = 0,
    fails: u64 = 0,
    mut_sum: f64 = 0.0,
    tokens: u64 = 0,
};

const DomainHouseRow = struct {
    house: []const u8,
    passes: u64,
    fails: u64,
    pass_rate: f64,
    mean_mutation: f64,
    tokens: u64,
};

const DomainRow = struct {
    domain: []const u8,
    passes: u64,
    fails: u64,
    pass_rate: f64,
    mean_mutation: f64,
    verified_tokens: u64,
    perfect_100: u64,
    top_house: []const u8,
    by_house: []DomainHouseRow,
};

const GladiatorAgg = struct {
    id: []const u8,
    name: []const u8,
    home_house: []const u8,
    passes: u64 = 0,
    fails: u64 = 0,
    cuts: u64 = 0,
    verdict_cuts: u64 = 0,
    verified_tokens: u64 = 0,
    state_passes: u64 = 0,
    state_fails: u64 = 0,
    state_tokens: u64 = 0,
    house_tokens: std.StringHashMapUnmanaged(u64) = .empty,
};

const GladiatorRow = struct {
    rank: u32,
    name: []const u8,
    id: []const u8,
    house: []const u8,
    passes: u64,
    fails: u64,
    cuts: u64,
    verified_tokens: u64,
};

const DayAgg = struct {
    date: []const u8,
    passes: u64 = 0,
    fails: u64 = 0,
    tokens: u64 = 0,
    mut_sum: f64 = 0.0,
    perfect_100: u64 = 0,
    track_a_passes: u64 = 0,
    track_a_fails: u64 = 0,
    track_b_passes: u64 = 0,
    track_b_fails: u64 = 0,
};

const DayRow = struct {
    date: []const u8,
    passes: u64,
    fails: u64,
    pass_rate: f64,
    tokens: u64,
    cum_passes: u64,
    cum_tokens: u64,
    mean_mutation: f64,
    perfect_100: u64,
    track_a_passes: u64,
    track_a_fails: u64,
    track_b_passes: u64,
    track_b_fails: u64,
};

const ShowcaseItem = struct {
    id: []const u8,
    task: []const u8,
    title: []const u8,
    domain: []const u8,
    house: []const u8,
    model: []const u8,
    track: []const u8,
    athlete_id: []const u8,
    athlete: []const u8,
    date: []const u8,
    sha256: []const u8,
    mutation: f64,
    mutants: u64,
    tests: u64,
    asserts: u64,
    lines: u64,
    tokens: u64,
    zlib_ratio: f64,
    file: []const u8,
    wasm_test: ?[]const u8,
    src_path: []const u8,
};

const CommentaryEpisode = struct {
    id: u32,
    timestamp: []const u8,
    date: []const u8,
    title: []const u8,
    maximus: []const u8,
    vespera: []const u8,
    body: []const u8,
};

const Totals = struct {
    passes: u64,
    fails: u64,
    cuts: u64,
    pass_rate: f64,
    verified_tokens: u64,
    mean_mutation: f64,
    perfect_100: u64,
    houses_total: u64,
    houses_passing: u64,
    topic_cards: u64,
};

// ---------------- Math & Formatting Helpers ----------------

fn round1(v: f64) f64 {
    return @round(v * 10.0) / 10.0;
}

fn round2(v: f64) f64 {
    return @round(v * 100.0) / 100.0;
}

fn round3(v: f64) f64 {
    return @round(v * 1000.0) / 1000.0;
}

fn classifyTrack(provider: []const u8) []const u8 {
    return if (std.mem.eql(u8, provider, "opencode")) "B" else "A";
}

/// Computes lowercase hex canonical SHA-256 over arbitrary bytes.
pub fn sha256Hex(data: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    const alphabet = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, idx| {
        out[idx * 2] = alphabet[b >> 4];
        out[idx * 2 + 1] = alphabet[b & 0x0f];
    }
    return out;
}

/// Returns true iff `code` contains zero legacy pre-0.17 dead-code API calls
/// (`std.io.getStdOut`, `std.time.milliTimestamp`) that evade lazy `zig test` analysis.
pub fn isClean017Strict(code: []const u8) bool {
    return std.mem.find(u8, code, "std.io.getStdOut") == null and
        std.mem.find(u8, code, "std.time.milliTimestamp") == null;
}

/// Returns true iff `src` contains a case-insensitive word-bounded internal codename ("Project Babel" / "Babel").
pub fn hasBabelCodename(src: []const u8) bool {
    var i: usize = 0;
    while (i + 5 <= src.len) : (i += 1) {
        if (startsWithIgnoreCase(src[i..], "babel")) {
            const prev_ok = i == 0 or !std.ascii.isAlphanumeric(src[i - 1]);
            const next_ok = i + 5 >= src.len or !std.ascii.isAlphanumeric(src[i + 5]);
            if (prev_ok and next_ok) return true;
        }
    }
    return false;
}

/// Strictly validates an ISO calendar date `YYYY-MM-DD` (year 2000..2100, month 01..12, day 01..31).
pub fn isValidIsoDate(s: []const u8) bool {
    if (s.len != 10) return false;
    if (s[4] != '-' or s[7] != '-') return false;
    const digit_idxs = [_]usize{ 0, 1, 2, 3, 5, 6, 8, 9 };
    for (digit_idxs) |idx| {
        if (!std.ascii.isDigit(s[idx])) return false;
    }
    const year = std.fmt.parseInt(u32, s[0..4], 10) catch return false;
    const month = std.fmt.parseInt(u32, s[5..7], 10) catch return false;
    const day = std.fmt.parseInt(u32, s[8..10], 10) catch return false;
    return year >= 2000 and year <= 2100 and month >= 1 and month <= 12 and day >= 1 and day <= 31;
}

/// Extracts a validated `YYYY-MM-DD` prefix or falls back safely to `"unknown-date"`.
pub fn sanitizeIsoDate(raw: []const u8) []const u8 {
    if (raw.len >= 10 and isValidIsoDate(raw[0..10])) return raw[0..10];
    return "unknown-date";
}

/// Validates a single filesystem path component (`[A-Za-z0-9_-]+`, rejecting traversal / separators).
pub fn isSafePathSegment(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    }
    return true;
}

fn formatIsoUtc(buf: *[32]u8, epoch_secs_signed: i64) []const u8 {
    const secs: u64 = if (epoch_secs_signed < 0) 0 else @intCast(epoch_secs_signed);
    const es: std.time.epoch.EpochSeconds = .{ .secs = secs };
    const ds = es.getDaySeconds();
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    return std.fmt.bufPrint(
        buf,
        "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z",
        .{
            yd.year,
            md.month.numeric(),
            @as(u32, md.day_index) + 1,
            ds.getHoursIntoDay(),
            ds.getMinutesIntoHour(),
            ds.getSecondsIntoMinute(),
        },
    ) catch "1970-01-01T00:00:00Z";
}

fn formatCommas(buf: *[32]u8, value: u64) []const u8 {
    var raw_buf: [24]u8 = undefined;
    const raw = std.fmt.bufPrint(&raw_buf, "{d}", .{value}) catch return "0";
    var out_idx: usize = 0;
    for (raw, 0..) |ch, i| {
        if (i > 0 and (raw.len - i) % 3 == 0) {
            buf[out_idx] = ',';
            out_idx += 1;
        }
        buf[out_idx] = ch;
        out_idx += 1;
    }
    return buf[0..out_idx];
}

// ---------------- Domain Normalization ----------------

pub fn normalizeDomain(raw: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return "systems and comptime";

    var lower_buf: [128]u8 = undefined;
    const n = @min(trimmed.len, lower_buf.len);
    for (0..n) |i| lower_buf[i] = std.ascii.toLower(trimmed[i]);
    const s = lower_buf[0..n];

    if (std.mem.eql(u8, s, "cryptography andcodecs") or
        std.mem.eql(u8, s, "cryptography and codecs") or
        std.mem.eql(u8, s, "cryptography"))
    {
        return "cryptography and codecs";
    }
    if (std.mem.eql(u8, s, "linear-algebra") or
        std.mem.eql(u8, s, "tensors") or
        std.mem.eql(u8, s, "tensors and linear algebra"))
    {
        return "tensors and linear algebra";
    }
    if (std.mem.eql(u8, s, "symbolic math") or
        std.mem.eql(u8, s, "symbolic and abstract math") or
        std.mem.eql(u8, s, "abstract math") or
        std.mem.eql(u8, s, "abstract algebra") or
        std.mem.eql(u8, s, "algebraic topology") or
        std.mem.eql(u8, s, "number theory") or
        std.mem.eql(u8, s, "math"))
    {
        return "symbolic and abstract math";
    }
    if (std.mem.eql(u8, s, "generative") or
        std.mem.eql(u8, s, "generative and creative") or
        std.mem.eql(u8, s, "generative geometry") or
        std.mem.eql(u8, s, "geometry") or
        std.mem.eql(u8, s, "computational geometry") or
        std.mem.eql(u8, s, "graphics") or
        std.mem.eql(u8, s, "image processing") or
        std.mem.eql(u8, s, "audio-dsp") or
        std.mem.eql(u8, s, "cellular-automata"))
    {
        return "generative and creative";
    }
    if (std.mem.eql(u8, s, "compilers") or
        std.mem.eql(u8, s, "compilers and languages") or
        std.mem.eql(u8, s, "tensors and compilers"))
    {
        return "compilers and languages";
    }
    if (std.mem.eql(u8, s, "ml and neural nets") or
        std.mem.eql(u8, s, "tensors and neural nets"))
    {
        return "ml and neural nets";
    }
    if (std.mem.eql(u8, s, "information and coding theory") or
        std.mem.eql(u8, s, "coding theory") or
        std.mem.eql(u8, s, "information theory"))
    {
        return "information and coding theory";
    }
    if (std.mem.eql(u8, s, "probabilistic") or
        std.mem.eql(u8, s, "probabilistic and bayesian"))
    {
        return "probabilistic and bayesian";
    }
    if (std.mem.eql(u8, s, "systems") or
        std.mem.eql(u8, s, "systems and comptime") or
        std.mem.eql(u8, s, "io programs"))
    {
        return "systems and comptime";
    }
    if (std.mem.eql(u8, s, "numerics") or
        std.mem.eql(u8, s, "numerical analysis") or
        std.mem.eql(u8, s, "physics"))
    {
        return "numerics";
    }
    if (std.mem.eql(u8, s, "algorithms") or
        std.mem.eql(u8, s, "collision detection") or
        std.mem.eql(u8, s, "graphs"))
    {
        return "algorithms";
    }
    if (std.mem.eql(u8, s, "data structures") or
        std.mem.eql(u8, s, "spatial") or
        std.mem.eql(u8, s, "spatial indexing") or
        std.mem.eql(u8, s, "spatial-index"))
    {
        return "data structures";
    }
    if (std.mem.eql(u8, s, "parsers and formats")) {
        return "parsers and formats";
    }
    if (std.mem.eql(u8, s, "markets") or
        std.mem.eql(u8, s, "finance") or
        std.mem.eql(u8, s, "quantitative finance"))
    {
        return "markets";
    }
    return trimmed;
}

// ---------------- Sanitization & Commentary Link Rewriting ----------------

fn isWordChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn isPathDelim(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n' or
        c == ')' or c == ']' or c == '"' or c == '\'' or c == '`' or c == '<' or c == '>';
}

fn startsWithIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (haystack.len < needle.len) return false;
    for (0..needle.len) |i| {
        if (std.ascii.toLower(haystack[i]) != std.ascii.toLower(needle[i])) return false;
    }
    return true;
}

fn isHexStr(s: []const u8) bool {
    if (s.len < 6) return false;
    for (s) |c| {
        if (!std.ascii.isHex(c)) return false;
    }
    return true;
}

/// Rewrites `[label](file:///...created/<task>/<ath>_<sha>/main.zig...)` links.
/// If `<task>` matches a Showcase item, emits `[<label>](#showcase:<id>)` (or `[main.zig](#showcase:<id>)`).
/// Otherwise emits `` `<task>/main.zig` `` (or strips any other `file:///` link).
pub fn rewriteCommentaryLinks(gpa: Allocator, text: []const u8, showcase_refs: []const ShowcaseRef) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '[') {
            var depth: usize = 1;
            var j: usize = i + 1;
            var close_b_opt: ?usize = null;
            while (j < text.len and text[j] != '\n') : (j += 1) {
                if (text[j] == '[') {
                    depth += 1;
                } else if (text[j] == ']') {
                    depth -= 1;
                    if (depth == 0) {
                        close_b_opt = j;
                        break;
                    }
                }
            }
            if (close_b_opt) |close_b| {
                if (close_b + 1 < text.len and text[close_b + 1] == '(' and
                    startsWithIgnoreCase(text[close_b + 2 ..], NEEDLE_FILE_URI))
                {
                    if (std.mem.findScalarPos(u8, text, close_b + 2, ')')) |close_p| {
                        const label = text[i + 1 .. close_b];
                        const url = text[close_b + 2 .. close_p];
                        if (extractCreatedTaskAndAth(url)) |info| {
                            if (findShowcaseId(showcase_refs, info.task, info.ath)) |sid| {
                                const display = if (std.mem.eql(u8, label, "main.zig") or label.len == 0)
                                    "main.zig"
                                else
                                    label;
                                try out.append(gpa, '[');
                                try out.appendSlice(gpa, display);
                                try out.appendSlice(gpa, "](#showcase:");
                                try out.appendSlice(gpa, sid);
                                try out.append(gpa, ')');
                            } else {
                                try out.append(gpa, '`');
                                try out.appendSlice(gpa, info.task);
                                try out.appendSlice(gpa, "/main.zig`");
                            }
                        } else {
                            // Non-created file:/// link: keep label or basename safely
                            const base = extractUrlBasename(url);
                            try out.append(gpa, '`');
                            try out.appendSlice(gpa, if (label.len > 0) label else base);
                            try out.append(gpa, '`');
                        }
                        i = close_p + 1;
                        continue;
                    }
                }
            }
        }
        try out.append(gpa, text[i]);
        i += 1;
    }

    return out.toOwnedSlice(gpa);
}

const CreatedLinkInfo = struct {
    task: []const u8,
    ath: []const u8,
};

fn extractCreatedTaskAndAth(url: []const u8) ?CreatedLinkInfo {
    const marker_idx = std.mem.find(u8, url, "/created/") orelse
        (std.mem.find(u8, url, "\\created\\") orelse return null);
    const after = url[marker_idx + 9 ..];
    var slash1: usize = 0;
    while (slash1 < after.len and after[slash1] != '/' and after[slash1] != '\\' and after[slash1] != '#') : (slash1 += 1) {}
    const task = after[0..slash1];
    if (!isHexStr(task)) return null;

    var ath: []const u8 = "";
    if (slash1 < after.len and (after[slash1] == '/' or after[slash1] == '\\')) {
        const rest = after[slash1 + 1 ..];
        var us: usize = 0;
        while (us < rest.len and rest[us] != '_' and rest[us] != '/' and rest[us] != '\\') : (us += 1) {}
        if (us > 0 and us < rest.len and rest[us] == '_') {
            ath = rest[0..us];
        }
    }
    return .{ .task = task, .ath = ath };
}

fn extractUrlBasename(url: []const u8) []const u8 {
    var end = url.len;
    if (std.mem.findScalar(u8, url, '#')) |h| end = h;
    const clean = url[0..end];
    var pos = clean.len;
    while (pos > 0 and clean[pos - 1] != '/' and clean[pos - 1] != '\\') : (pos -= 1) {}
    const base = clean[pos..];
    return if (base.len > 0) base else "artifact";
}

fn findShowcaseId(refs: []const ShowcaseRef, task: []const u8, ath: []const u8) ?[]const u8 {
    if (ath.len > 0) {
        for (refs) |r| {
            if (std.mem.eql(u8, r.task, task) and std.mem.eql(u8, r.athlete_id, ath)) {
                return r.id;
            }
        }
    }
    for (refs) |r| {
        if (std.mem.eql(u8, r.task, task)) return r.id;
    }
    return null;
}

fn isOrgIdChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-';
}

fn isSecretTailChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '-' or c == '_';
}

fn countAlnumPrefix(s: []const u8) usize {
    var n: usize = 0;
    while (n < s.len and std.ascii.isAlphanumeric(s[n])) : (n += 1) {}
    return n;
}

fn countWordPrefix(s: []const u8) usize {
    var n: usize = 0;
    while (n < s.len and isWordChar(s[n])) : (n += 1) {}
    return n;
}

fn matchesWinUsersAt(rem: []const u8) usize {
    if (rem.len >= 8 and std.ascii.isAlphabetic(rem[0]) and rem[1] == ':') {
        if ((rem[2] == '\\' or rem[2] == '/') and startsWithIgnoreCase(rem[3..], "users")) return 8;
        if (rem.len >= 9 and rem[2] == '\\' and rem[3] == '\\' and startsWithIgnoreCase(rem[4..], "users")) return 9;
    }
    return 0;
}

const SecretMatch = struct {
    pattern: []const u8,
    end: usize,
};

fn matchSecretToken(buf: []const u8, pos: usize) ?SecretMatch {
    if (pos > 0 and isWordChar(buf[pos - 1])) return null;
    const rem = buf[pos..];
    var prefix_len: usize = 0;
    var pattern: []const u8 = "";

    switch (buf[pos]) {
        's' => {
            if (std.mem.startsWith(u8, rem, "sk-") and rem.len > 3 and std.ascii.isAlphanumeric(rem[3])) {
                prefix_len = 3;
                pattern = "sk-";
            }
        },
        'n' => {
            if (std.mem.startsWith(u8, rem, "nvapi-")) {
                prefix_len = 6;
                pattern = "nvapi-";
            }
        },
        'g' => {
            if (std.mem.startsWith(u8, rem, "gsk_")) {
                prefix_len = 4;
                pattern = "gsk_";
            } else if (std.mem.startsWith(u8, rem, "github_pat_") and countWordPrefix(rem[11..]) >= 8) {
                prefix_len = 11;
                pattern = "github_pat_";
            } else if ((std.mem.startsWith(u8, rem, "gho_") or
                std.mem.startsWith(u8, rem, "ghp_") or
                std.mem.startsWith(u8, rem, "ghu_") or
                std.mem.startsWith(u8, rem, "ghs_") or
                std.mem.startsWith(u8, rem, "ghr_")) and countAlnumPrefix(rem[4..]) >= 8)
            {
                prefix_len = 4;
                pattern = rem[0..4];
            }
        },
        'A' => {
            if (std.mem.startsWith(u8, rem, "AIza")) {
                prefix_len = 4;
                pattern = "AIza";
            }
        },
        'h' => {
            if (std.mem.startsWith(u8, rem, "hf_") and countAlnumPrefix(rem[3..]) >= 8) {
                prefix_len = 3;
                pattern = "hf_";
            }
        },
        'c' => {
            if (std.mem.startsWith(u8, rem, "csk-") and countAlnumPrefix(rem[4..]) >= 8) {
                prefix_len = 4;
                pattern = "csk-";
            }
        },
        'x' => {
            if (std.mem.startsWith(u8, rem, "xai-") and countAlnumPrefix(rem[4..]) >= 8) {
                prefix_len = 4;
                pattern = "xai-";
            }
        },
        else => {},
    }

    if (prefix_len == 0) return null;
    var e = pos + prefix_len;
    while (e < buf.len and isSecretTailChar(buf[e])) : (e += 1) {}
    return .{ .pattern = pattern, .end = e };
}

/// Sanitizes prose, titles, error messages, metadata, and commentary (case-insensitive):
/// - strips `file:///...`, URL-encoded `file%3a%2f%2f...`, `[A-Za-z]:\Users...`, `[A-Za-z]:/Users...`,
///   URL-encoded `%5cusers` / `%2fusers`, `/Users/...`, `/home/<word>...`
/// - replaces `org_[A-Za-z0-9_-]{4,}` (case-insensitive, word-bounded) -> `org_redacted`
/// - redacts secret token prefixes (`sk-`, `nvapi-`, `gsk_`, `AIza`, `hf_`, `gho_`, `ghp_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_`, `csk-`, `xai-`)
/// - removes internal host/project codenames (lab directory, `olympics6`, `Babel`, `O5/O6`, host user)
pub fn sanitizeText(gpa: Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var i: usize = 0;
    while (i < text.len) {
        const rem = text[i..];

        // 1. Bare file:/// URI or URL-encoded file%3a%2f%2f URI (case-insensitive)
        if (startsWithIgnoreCase(rem, NEEDLE_FILE_URI) or startsWithIgnoreCase(rem, "file%3a%2f%2f")) {
            var e = i + if (startsWithIgnoreCase(rem, NEEDLE_FILE_URI)) NEEDLE_FILE_URI.len else "file%3a%2f%2f".len;
            while (e < text.len and !isPathDelim(text[e])) : (e += 1) {}
            try out.appendSlice(gpa, "<local-path>");
            i = e;
            continue;
        }

        // 2. Drive-letter Windows user path [A-Za-z]:\Users... / [A-Za-z]:\\Users... / [A-Za-z]:/Users... (case-insensitive)
        if (i == 0 or !std.ascii.isAlphanumeric(text[i - 1])) {
            const win_len = matchesWinUsersAt(rem);
            if (win_len > 0) {
                var e = i + win_len;
                while (e < text.len and !isPathDelim(text[e])) : (e += 1) {}
                try out.appendSlice(gpa, "<local-path>");
                i = e;
                continue;
            }
            // URL-encoded drive path e.g. C%3A%5CUsers... or C%3A%2FUsers...
            if (rem.len >= 12 and std.ascii.isAlphabetic(rem[0]) and startsWithIgnoreCase(rem[1..], "%3a") and
                (startsWithIgnoreCase(rem[4..], "%5cusers") or startsWithIgnoreCase(rem[4..], "%2fusers")))
            {
                var e = i + 12;
                while (e < text.len and !isPathDelim(text[e])) : (e += 1) {}
                try out.appendSlice(gpa, "<local-path>");
                i = e;
                continue;
            }
        }

        // 2b. Bare URL-encoded %5cusers / %2fusers path fragments (case-insensitive)
        if (startsWithIgnoreCase(rem, "%5cusers") or startsWithIgnoreCase(rem, "%2fusers")) {
            var e = i + 8;
            while (e < text.len and !isPathDelim(text[e])) : (e += 1) {}
            try out.appendSlice(gpa, "<local-path>");
            i = e;
            continue;
        }

        // 3. Unix user paths /Users/... or /home/<word>... (case-insensitive)
        if ((i == 0 or !isWordChar(text[i - 1])) and
            (startsWithIgnoreCase(rem, "/users/") or
                (startsWithIgnoreCase(rem, "/home/") and rem.len > 6 and isWordChar(rem[6]))))
        {
            var e = i + 6;
            while (e < text.len and !isPathDelim(text[e])) : (e += 1) {}
            try out.appendSlice(gpa, "<local-path>");
            i = e;
            continue;
        }

        // 4. Organization IDs: org_[A-Za-z0-9_-]{4,} (case-insensitive, word-bounded) -> org_redacted
        if ((i == 0 or !isWordChar(text[i - 1])) and startsWithIgnoreCase(rem, "org_")) {
            var e = i + 4;
            while (e < text.len and isOrgIdChar(text[e])) : (e += 1) {}
            if (e - (i + 4) >= 4) {
                try out.appendSlice(gpa, "org_redacted");
                i = e;
                continue;
            }
        }

        // 5. Secret tokens / API keys at non-word boundary
        if (matchSecretToken(text, i)) |sm| {
            try out.appendSlice(gpa, "[REDACTED]");
            i = sm.end;
            continue;
        }

        // 6. Internal project codenames & host username
        if ((i == 0 or !isWordChar(text[i - 1])) and startsWithIgnoreCase(rem, NEEDLE_PILAB)) {
            const after_idx = i + NEEDLE_PILAB.len;
            if (after_idx >= text.len or !isWordChar(text[after_idx])) {
                try out.appendSlice(gpa, "arena");
                i = after_idx;
                continue;
            }
        }

        if ((i == 0 or !isWordChar(text[i - 1])) and startsWithIgnoreCase(rem, "olympics6")) {
            const after_idx = i + 9;
            if (after_idx >= text.len or !isWordChar(text[after_idx])) {
                try out.appendSlice(gpa, "zig-olympics");
                i = after_idx;
                continue;
            }
        }

        if (startsWithIgnoreCase(rem, "Project Babel")) {
            try out.appendSlice(gpa, "Zig Olympics");
            i += 13;
            continue;
        }

        if ((i == 0 or !std.ascii.isAlphanumeric(text[i - 1])) and startsWithIgnoreCase(rem, "babel")) {
            const after_idx = i + 5;
            if (after_idx >= text.len or !std.ascii.isAlphanumeric(text[after_idx])) {
                if (std.mem.startsWith(u8, rem, "BABEL")) {
                    try out.appendSlice(gpa, "OLYMPICS");
                } else {
                    try out.appendSlice(gpa, "Olympics");
                }
                i = after_idx;
                continue;
            }
        }

        if (startsWithIgnoreCase(rem, NEEDLE_USER)) {
            if (std.mem.startsWith(u8, rem, NEEDLE_USER_UP)) {
                try out.appendSlice(gpa, "COLOSSAL");
            } else if (std.mem.startsWith(u8, rem, NEEDLE_USER)) {
                try out.appendSlice(gpa, "Colossal");
            } else {
                try out.appendSlice(gpa, "colossal");
            }
            i += NEEDLE_USER.len;
            continue;
        }

        if (std.mem.startsWith(u8, rem, "O5/O6")) {
            try out.appendSlice(gpa, "Multi-Season");
            i += 5;
            continue;
        }
        if (std.mem.startsWith(u8, rem, "O5-seeded")) {
            try out.appendSlice(gpa, "prior-season");
            i += 9;
            continue;
        }
        if ((i == 0 or !isWordChar(text[i - 1])) and std.mem.startsWith(u8, rem, "O5") and
            (i + 2 >= text.len or !isWordChar(text[i + 2])))
        {
            try out.appendSlice(gpa, "prior-season");
            i += 2;
            continue;
        }
        if ((i == 0 or !isWordChar(text[i - 1])) and std.mem.startsWith(u8, rem, "O6") and
            (i + 2 >= text.len or !isWordChar(text[i + 2])))
        {
            try out.appendSlice(gpa, "Zig Olympics");
            i += 2;
            continue;
        }

        try out.append(gpa, text[i]);
        i += 1;
    }

    return out.toOwnedSlice(gpa);
}

/// Preserves clean Zig source code byte-for-byte verbatim while redacting leaks inside
/// full-line comments, inline trailing `//` comments, `\\` multiline string lines, and `"..."` string literals.
pub fn sanitizeZigSource(gpa: Allocator, src: []const u8) ![]u8 {
    if (scanForLeaks(src) == null) {
        return gpa.dupe(u8, src);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var it = std.mem.splitScalar(u8, src, '\n');
    var first = true;
    while (it.next()) |line| {
        if (!first) try out.append(gpa, '\n');
        first = false;
        if (scanForLeaks(line) == null) {
            try out.appendSlice(gpa, line);
            continue;
        }
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, "//")) {
            const clean = try sanitizeText(gpa, line);
            defer gpa.free(clean);
            try out.appendSlice(gpa, clean);
            continue;
        }
        if (std.mem.startsWith(u8, trimmed, "\\\\")) {
            const indent_len = line.len - trimmed.len;
            try out.appendSlice(gpa, line[0 .. indent_len + 2]);
            const clean = try sanitizeText(gpa, trimmed[2..]);
            defer gpa.free(clean);
            try out.appendSlice(gpa, clean);
            continue;
        }

        // Walk code line: sanitize `"..."` string literals and trailing `//` comments
        var j: usize = 0;
        while (j < line.len) {
            if (line[j] == '"') {
                const str_start = j + 1;
                var k = str_start;
                while (k < line.len) : (k += 1) {
                    if (line[k] == '\\' and k + 1 < line.len) {
                        k += 1;
                        continue;
                    }
                    if (line[k] == '"') break;
                }
                if (k < line.len and line[k] == '"') {
                    const interior = line[str_start..k];
                    try out.append(gpa, '"');
                    if (scanForLeaks(interior) != null) {
                        const clean_str = try sanitizeText(gpa, interior);
                        defer gpa.free(clean_str);
                        try out.appendSlice(gpa, clean_str);
                    } else {
                        try out.appendSlice(gpa, interior);
                    }
                    try out.append(gpa, '"');
                    j = k + 1;
                    continue;
                }
            } else if (line[j] == '\'') {
                // Skip char literal verbatim
                var k = j + 1;
                while (k < line.len) : (k += 1) {
                    if (line[k] == '\\' and k + 1 < line.len) {
                        k += 1;
                        continue;
                    }
                    if (line[k] == '\'') {
                        k += 1;
                        break;
                    }
                }
                try out.appendSlice(gpa, line[j..k]);
                j = k;
                continue;
            } else if (j + 1 < line.len and line[j] == '/' and line[j + 1] == '/') {
                const comment = line[j..];
                if (scanForLeaks(comment) != null) {
                    const clean_cmt = try sanitizeText(gpa, comment);
                    defer gpa.free(clean_cmt);
                    try out.appendSlice(gpa, clean_cmt);
                } else {
                    try out.appendSlice(gpa, comment);
                }
                break;
            }
            try out.append(gpa, line[j]);
            j += 1;
        }
    }
    return out.toOwnedSlice(gpa);
}

// ---------------- SIMD @Vector(32, u8) Leak Self-Audit Gate ----------------

fn checkLeakAt(buf: []const u8, pos: usize) ?LeakMatch {
    const rem = buf[pos..];
    const b = buf[pos];

    // 1. Drive-letter Windows user paths: [A-Za-z]:\Users, [A-Za-z]:\\Users, [A-Za-z]:/Users (case-insensitive)
    if (b == ':' and pos >= 1 and std.ascii.isAlphabetic(buf[pos - 1]) and
        (pos == 1 or !std.ascii.isAlphanumeric(buf[pos - 2])))
    {
        if (matchesWinUsersAt(buf[pos - 1 ..]) > 0) {
            return .{ .pattern = "[drive]:/users", .offset = pos - 1 };
        }
    }

    // 2. Unix user paths: /Users/ and /home/<word> (case-insensitive)
    if (b == '/' and (pos == 0 or !isWordChar(buf[pos - 1]))) {
        if (startsWithIgnoreCase(rem, "/users/")) {
            return .{ .pattern = "/users/", .offset = pos };
        }
        if (startsWithIgnoreCase(rem, "/home/") and rem.len > 6 and isWordChar(rem[6])) {
            return .{ .pattern = "/home/", .offset = pos };
        }
    }

    // 3. URL-encoded path segments: %5cusers / %2fusers (case-insensitive)
    if (b == '%') {
        if (startsWithIgnoreCase(rem, "%5cusers")) return .{ .pattern = "%5cusers", .offset = pos };
        if (startsWithIgnoreCase(rem, "%2fusers")) return .{ .pattern = "%2fusers", .offset = pos };
    }

    // 4. Case-insensitive path URIs, host user, internal lab dir, org IDs, olympics6
    switch (std.ascii.toLower(b)) {
        'f' => {
            if (startsWithIgnoreCase(rem, NEEDLE_FILE_URI)) return .{ .pattern = NEEDLE_FILE_URI, .offset = pos };
            if (startsWithIgnoreCase(rem, "file%3a%2f%2f")) return .{ .pattern = "file%3a%2f%2f", .offset = pos };
        },
        'm' => {
            if (startsWithIgnoreCase(rem, NEEDLE_USER_LO)) return .{ .pattern = NEEDLE_USER_LO, .offset = pos };
        },
        'p' => {
            if ((pos == 0 or !isWordChar(buf[pos - 1])) and
                startsWithIgnoreCase(rem, NEEDLE_PILAB) and
                (pos + NEEDLE_PILAB.len >= buf.len or !isWordChar(buf[pos + NEEDLE_PILAB.len])))
            {
                return .{ .pattern = NEEDLE_PILAB, .offset = pos };
            }
        },
        'o' => {
            if ((pos == 0 or !isWordChar(buf[pos - 1])) and startsWithIgnoreCase(rem, "org_")) {
                var e = pos + 4;
                while (e < buf.len and isOrgIdChar(buf[e])) : (e += 1) {}
                const suffix = buf[pos + 4 .. e];
                if (suffix.len >= 4 and !std.ascii.eqlIgnoreCase(suffix, "redacted")) {
                    return .{ .pattern = "org_<id>", .offset = pos };
                }
            }
            if ((pos == 0 or !isWordChar(buf[pos - 1])) and
                startsWithIgnoreCase(rem, "olympics6") and
                (pos + 9 >= buf.len or !isWordChar(buf[pos + 9])))
            {
                return .{ .pattern = "olympics6", .offset = pos };
            }
        },
        else => {},
    }

    // 5. Secret token prefixes (exact-case, word-bounded)
    switch (b) {
        's', 'n', 'g', 'A', 'h', 'c', 'x' => {
            if (matchSecretToken(buf, pos)) |sm| {
                return .{ .pattern = sm.pattern, .offset = pos };
            }
        },
        else => {},
    }
    return null;
}

/// Fast `@Vector(32, u8)` SIMD leak detector scanning case-insensitively for drive-letter Windows paths,
/// Unix user paths, URL-encoded path/URI leaks, `file:///`, host user, internal lab dir, `olympics6`,
/// provider org IDs (excluding `org_redacted`), and API/token prefixes (`sk-`, `nvapi-`, `gsk_`, `AIza`,
/// `hf_`, `gho_`, `ghp_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_`, `csk-`, `xai-`).
pub fn scanForLeaks(buf: []const u8) ?LeakMatch {
    const Vec = @Vector(32, u8);
    const v_case_bit: Vec = @splat(0x20);
    const c_colon: Vec = @splat(':');
    const c_slash: Vec = @splat('/');
    const c_pct: Vec = @splat('%');
    const c_f: Vec = @splat('f');
    const c_m: Vec = @splat('m');
    const c_p: Vec = @splat('p');
    const c_o: Vec = @splat('o');
    const c_s: Vec = @splat('s');
    const c_n: Vec = @splat('n');
    const c_g: Vec = @splat('g');
    const c_A: Vec = @splat('A');
    const c_h: Vec = @splat('h');
    const c_c: Vec = @splat('c');
    const c_x: Vec = @splat('x');

    var i: usize = 0;
    while (i + 32 <= buf.len) : (i += 32) {
        const chunk: Vec = buf[i..][0..32].*;
        const lo: Vec = chunk | v_case_bit;
        const m1 = @as(u32, @bitCast(chunk == c_colon)) |
            @as(u32, @bitCast(chunk == c_slash)) |
            @as(u32, @bitCast(chunk == c_pct)) |
            @as(u32, @bitCast(lo == c_f)) |
            @as(u32, @bitCast(lo == c_m)) |
            @as(u32, @bitCast(lo == c_p)) |
            @as(u32, @bitCast(lo == c_o));
        const m2 = @as(u32, @bitCast(chunk == c_s)) |
            @as(u32, @bitCast(chunk == c_n)) |
            @as(u32, @bitCast(chunk == c_g)) |
            @as(u32, @bitCast(chunk == c_A)) |
            @as(u32, @bitCast(chunk == c_h)) |
            @as(u32, @bitCast(chunk == c_c)) |
            @as(u32, @bitCast(chunk == c_x));
        var mask: u32 = m1 | m2;
        while (mask != 0) {
            const bit: usize = @intCast(@ctz(mask));
            mask &= mask - 1;
            if (checkLeakAt(buf, i + bit)) |hit| return hit;
        }
    }

    while (i < buf.len) : (i += 1) {
        if (checkLeakAt(buf, i)) |hit| return hit;
    }
    return null;
}

fn shouldAuditFilename(name: []const u8) bool {
    if (std.mem.endsWith(u8, name, ".wasm")) return false;
    if (std.mem.endsWith(u8, name, ".png")) return false;
    if (std.mem.endsWith(u8, name, ".jpg")) return false;
    if (std.mem.endsWith(u8, name, ".ico")) return false;
    if (std.mem.endsWith(u8, name, ".woff2")) return false;
    return true;
}

fn auditSingleFile(gpa: Allocator, io: Io, path: []const u8, audited_count: *usize) !void {
    const raw = Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 * 1024 * 1024)) catch return;
    defer gpa.free(raw);
    audited_count.* += 1;
    if (scanForLeaks(raw)) |hit| {
        const start = if (hit.offset > 24) hit.offset - 24 else 0;
        const end = @min(raw.len, hit.offset + 48);
        std.debug.print(
            "LEAK AUDIT FAILED: {s} matched '{s}' at byte {d}: ...{s}...\n",
            .{ path, hit.pattern, hit.offset, raw[start..end] },
        );
        return error.LeakDetected;
    }
}

fn auditDirRecursive(gpa: Allocator, io: Io, dir_path: []const u8, audited_count: *usize) !void {
    var d = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return;
    defer d.close(io);

    var it = d.iterate();
    while (try it.next(io)) |entry| {
        const child_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir_path, entry.name });
        defer gpa.free(child_path);

        if (entry.kind == .directory) {
            try auditDirRecursive(gpa, io, child_path, audited_count);
        } else if (entry.kind == .file) {
            if (!shouldAuditFilename(entry.name)) continue;
            try auditSingleFile(gpa, io, child_path, audited_count);
        }
    }
}

// ---------------- WASM Compilation & Zero-Import Validator ----------------

fn readLebU32(bytes: []const u8, pos: *usize) ?u32 {
    var result: u32 = 0;
    var shift: u5 = 0;
    while (pos.* < bytes.len) {
        const b = bytes[pos.*];
        pos.* += 1;
        result |= @as(u32, b & 0x7f) << shift;
        if ((b & 0x80) == 0) return result;
        if (shift >= 28) return null;
        shift += 7;
    }
    return null;
}

/// Verifies valid WASM magic/version, zero host imports (import section absent or empty),
/// and presence of `run_all_tests` export so browser instantiation `{ env: {} }` is guaranteed.
pub fn wasmHasZeroImportsAndRunnerExport(bytes: []const u8) bool {
    if (bytes.len < 8) return false;
    if (!std.mem.eql(u8, bytes[0..4], "\x00asm")) return false;
    if (!std.mem.eql(u8, bytes[4..8], "\x01\x00\x00\x00")) return false;

    var has_runner_export = false;
    var i: usize = 8;
    while (i < bytes.len) {
        const sec_id = bytes[i];
        i += 1;
        const sec_len = readLebU32(bytes, &i) orelse return false;
        const sec_end = i + sec_len;
        if (sec_end > bytes.len) return false;

        if (sec_id == 2) {
            // Import section: must be empty for zero-import browser execution
            var p = i;
            const cnt = readLebU32(bytes, &p) orelse return false;
            if (cnt > 0) return false;
        } else if (sec_id == 7) {
            // Export section: look for "run_all_tests"
            var p = i;
            const cnt = readLebU32(bytes, &p) orelse return false;
            var k: u32 = 0;
            while (k < cnt and p < sec_end) : (k += 1) {
                const nlen = readLebU32(bytes, &p) orelse return false;
                if (p + nlen >= sec_end) return false;
                const name = bytes[p .. p + nlen];
                p += nlen;
                if (p >= sec_end) return false;
                p += 1; // kind byte
                _ = readLebU32(bytes, &p) orelse return false; // index
                if (std.mem.eql(u8, name, "run_all_tests")) {
                    has_runner_export = true;
                }
            }
        }
        i = sec_end;
    }
    return has_runner_export;
}

fn spawnTimed(io: Io, argv: []const []const u8, timeout_secs: i64) bool {
    var child = std.process.spawn(io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .ignore,
        .stderr = .ignore,
        .create_no_window = true,
    }) catch return false;

    if (builtin.os.tag == .windows) {
        const hproc = child.id.?;
        var rel_timeout: std.os.windows.LARGE_INTEGER = -@as(i64, @intCast(@max(1, timeout_secs))) * 10_000_000;
        const wait_rc = std.os.windows.ntdll.NtWaitForSingleObject(hproc, .FALSE, &rel_timeout);
        if (wait_rc == .TIMEOUT) {
            child.kill(io);
            return false;
        }
    }
    const term = child.wait(io) catch {
        child.kill(io);
        return false;
    };
    return term.success();
}

fn compileShowcaseWasm(
    gpa: Allocator,
    io: Io,
    zig_exe: []const u8,
    runner_path: []const u8,
    ingot_path: []const u8,
    out_wasm_path: []const u8,
) !bool {
    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{out_wasm_path});
    defer gpa.free(emit_arg);

    const argv = [_][]const u8{
        zig_exe,
        "test",
        ingot_path,
        "--test-runner",
        runner_path,
        "-target",
        "wasm32-wasi",
        "-mexec-model=reactor",
        "-O",
        "ReleaseFast",
        "-fstrip",
        "-rdynamic",
        "--test-no-exec",
        emit_arg,
    };

    if (!spawnTimed(io, &argv, 30)) {
        Io.Dir.cwd().deleteFile(io, out_wasm_path) catch {};
        return false;
    }

    const wasm_bytes = Io.Dir.cwd().readFileAlloc(io, out_wasm_path, gpa, .limited(16 * 1024 * 1024)) catch {
        Io.Dir.cwd().deleteFile(io, out_wasm_path) catch {};
        return false;
    };
    defer gpa.free(wasm_bytes);

    if (!wasmHasZeroImportsAndRunnerExport(wasm_bytes)) {
        Io.Dir.cwd().deleteFile(io, out_wasm_path) catch {};
        return false;
    }
    return true;
}

// ---------------- JSON Extraction Helpers ----------------

fn jsonStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8) bool {
    const v = obj.get(key) orelse return false;
    return switch (v) {
        .bool => |b| b,
        else => false,
    };
}

pub fn jsonU64(obj: std.json.ObjectMap, key: []const u8) u64 {
    const v = obj.get(key) orelse return 0;
    const max_safe: u64 = 1_000_000_000_000_000_000;
    const max_safe_f: f64 = 1e18;
    return switch (v) {
        .integer => |n| if (n > 0) @min(@as(u64, @intCast(n)), max_safe) else 0,
        .float => |f| if (!std.math.isFinite(f) or f <= 0.0)
            0
        else if (f >= max_safe_f)
            max_safe
        else
            @intFromFloat(f),
        else => 0,
    };
}

pub fn jsonI64(obj: std.json.ObjectMap, key: []const u8) i64 {
    const v = obj.get(key) orelse return 0;
    const max_safe: i64 = 1_000_000_000_000_000_000;
    const min_safe: i64 = -1_000_000_000_000_000_000;
    const max_safe_f: f64 = 1e18;
    const min_safe_f: f64 = -1e18;
    return switch (v) {
        .integer => |n| std.math.clamp(n, min_safe, max_safe),
        .float => |f| if (!std.math.isFinite(f))
            0
        else if (f >= max_safe_f)
            max_safe
        else if (f <= min_safe_f)
            min_safe
        else
            @intFromFloat(f),
        else => 0,
    };
}

pub fn jsonF64(obj: std.json.ObjectMap, key: []const u8) f64 {
    const v = obj.get(key) orelse return 0.0;
    return switch (v) {
        .float => |f| if (std.math.isFinite(f)) f else 0.0,
        .integer => |n| @floatFromInt(n),
        else => 0.0,
    };
}

// ---------------- Readers (Strictly Read-Only on Source) ----------------

fn loadTopics(
    arena: Allocator,
    scratch: Allocator,
    io: Io,
    source_dir: []const u8,
) !struct { map: std.StringHashMapUnmanaged(TopicInfo), count: u64 } {
    var map: std.StringHashMapUnmanaged(TopicInfo) = .empty;
    var count: u64 = 0;

    const path = try std.fmt.allocPrint(scratch, "{s}/stadium/topics.jsonl", .{source_dir});
    defer scratch.free(path);

    const raw = Io.Dir.cwd().readFileAlloc(io, path, scratch, .limited(32 * 1024 * 1024)) catch {
        return .{ .map = map, .count = 0 };
    };
    defer scratch.free(raw);

    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;
        var parsed = std.json.parseFromSlice(std.json.Value, scratch, trimmed, .{}) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const obj = parsed.value.object;
        const id_raw = jsonStr(obj, "id") orelse continue;
        const area_raw = jsonStr(obj, "area") orelse "";
        const title_raw = jsonStr(obj, "title") orelse "";
        count += 1;

        const id = try arena.dupe(u8, id_raw);
        const area = try arena.dupe(u8, normalizeDomain(area_raw));
        const clean_title = try sanitizeText(arena, title_raw);
        try map.put(arena, id, .{ .area = area, .title = clean_title });
    }
    return .{ .map = map, .count = count };
}

const StateSnapshot = struct {
    start_ts: f64 = 0.0,
    houses: std.ArrayList(StateHouse) = .empty,
    athletes: std.ArrayList(StateAthlete) = .empty,
    model_to_house: std.StringHashMapUnmanaged([]const u8) = .empty,
};

fn loadState(arena: Allocator, scratch: Allocator, io: Io, source_dir: []const u8) !StateSnapshot {
    var snap: StateSnapshot = .{};
    const path = try std.fmt.allocPrint(scratch, "{s}/stadium/state.json", .{source_dir});
    defer scratch.free(path);

    const raw = Io.Dir.cwd().readFileAlloc(io, path, scratch, .limited(32 * 1024 * 1024)) catch return snap;
    defer scratch.free(raw);

    var parsed = std.json.parseFromSlice(std.json.Value, scratch, raw, .{}) catch return snap;
    defer parsed.deinit();
    if (parsed.value != .object) return snap;
    const root = parsed.value.object;

    snap.start_ts = jsonF64(root, "start");

    if (root.get("houses")) |hv| {
        if (hv == .object) {
            var it = hv.object.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.* != .object) continue;
                const hobj = entry.value_ptr.*.object;
                const key = try sanitizeText(arena, entry.key_ptr.*);
                const hname = try sanitizeText(arena, jsonStr(hobj, "house") orelse key);
                const prov = try sanitizeText(arena, jsonStr(hobj, "provider") orelse "openrouter");
                const cuts = jsonU64(hobj, "cut");
                const model_full = if (std.mem.startsWith(u8, key, prov) and key.len > prov.len and key[prov.len] == '/')
                    key
                else
                    try std.fmt.allocPrint(arena, "{s}/{s}", .{ prov, key });

                try snap.houses.append(arena, .{
                    .key = key,
                    .house = hname,
                    .model_full = model_full,
                    .provider = prov,
                    .cuts = cuts,
                });
                try snap.model_to_house.put(arena, key, hname);
                try snap.model_to_house.put(arena, model_full, hname);
            }
        }
    }

    if (root.get("athletes")) |av| {
        if (av == .object) {
            var it = av.object.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.* != .object) continue;
                const aobj = entry.value_ptr.*.object;
                const aid = try sanitizeText(arena, entry.key_ptr.*);
                const aname = try sanitizeText(arena, jsonStr(aobj, "name") orelse aid);
                const home_model = try sanitizeText(arena, jsonStr(aobj, "home_model") orelse "");
                var passes: u64 = 0;
                var fails: u64 = 0;
                var cuts: u64 = 0;
                var tokens: u64 = 0;
                if (aobj.get("lane")) |lv| {
                    if (lv == .object) {
                        if (lv.object.get("create")) |cv| {
                            if (cv == .object) {
                                passes = jsonU64(cv.object, "pass");
                                fails = jsonU64(cv.object, "fail");
                                cuts = jsonU64(cv.object, "cut");
                                tokens = jsonU64(cv.object, "tokens");
                            }
                        }
                    }
                }
                // Deliberately ignore `cur_log`, `retry_why`, etc.!
                try snap.athletes.append(arena, .{
                    .id = aid,
                    .name = aname,
                    .home_model = home_model,
                    .passes = passes,
                    .fails = fails,
                    .cuts = cuts,
                    .tokens = tokens,
                });
            }
        }
    }

    return snap;
}

fn loadVerdicts(
    arena: Allocator,
    scratch: Allocator,
    io: Io,
    source_dir: []const u8,
    topics: *const std.StringHashMapUnmanaged(TopicInfo),
) !std.ArrayList(Verdict) {
    var list: std.ArrayList(Verdict) = .empty;
    const vdir_path = try std.fmt.allocPrint(scratch, "{s}/stadium/verdicts", .{source_dir});
    defer scratch.free(vdir_path);

    var dir = try Io.Dir.cwd().openDir(io, vdir_path, .{ .iterate = true });
    defer dir.close(io);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".json")) continue;

        const fpath = try std.fmt.allocPrint(scratch, "{s}/{s}", .{ vdir_path, entry.name });
        defer scratch.free(fpath);

        const raw = Io.Dir.cwd().readFileAlloc(io, fpath, scratch, .limited(8 * 1024 * 1024)) catch continue;
        defer scratch.free(raw);

        var parsed = std.json.parseFromSlice(std.json.Value, scratch, raw, .{}) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const obj = parsed.value.object;

        const task_raw = jsonStr(obj, "task") orelse continue;
        const verdict_str = jsonStr(obj, "verdict") orelse continue;
        const is_cut = jsonBool(obj, "cutoff") or std.mem.endsWith(u8, entry.name, "_cut.json");
        const is_pass = !is_cut and std.mem.eql(u8, verdict_str, "pass");

        var area_raw: []const u8 = "";
        var title_raw: []const u8 = "";
        if (obj.get("card")) |cv| {
            if (cv == .object) {
                area_raw = jsonStr(cv.object, "area") orelse "";
                title_raw = jsonStr(cv.object, "title") orelse "";
            }
        }
        if ((area_raw.len == 0 or title_raw.len == 0)) {
            if (topics.get(task_raw)) |ti| {
                if (area_raw.len == 0) area_raw = ti.area;
                if (title_raw.len == 0) title_raw = ti.title;
            }
        }

        const prov_raw = jsonStr(obj, "provider") orelse "openrouter";
        const ts_raw = jsonStr(obj, "t") orelse "";
        const date_slice = sanitizeIsoDate(ts_raw);

        const why_raw = jsonStr(obj, "why") orelse "";
        const clean_why = if (why_raw.len > 0) try sanitizeText(arena, why_raw) else "";
        const clean_task = try sanitizeText(arena, task_raw);
        const clean_title = if (title_raw.len > 0) try sanitizeText(arena, title_raw) else clean_task;
        const clean_prov = try sanitizeText(arena, prov_raw);

        try list.append(arena, .{
            .task = clean_task,
            .title = clean_title,
            .domain = try sanitizeText(arena, normalizeDomain(area_raw)),
            .ath = try sanitizeText(arena, jsonStr(obj, "ath") orelse ""),
            .name = try sanitizeText(arena, jsonStr(obj, "name") orelse ""),
            .house = try sanitizeText(arena, jsonStr(obj, "house") orelse "Unknown"),
            .model = try sanitizeText(arena, jsonStr(obj, "model") orelse ""),
            .provider = clean_prov,
            .track = classifyTrack(clean_prov),
            .passed = is_pass,
            .cutoff = is_cut,
            .duplicate_pass = false,
            .why = clean_why,
            .timestamp = try sanitizeText(arena, ts_raw),
            .date = try arena.dupe(u8, date_slice),
            .sha256 = try arena.dupe(u8, jsonStr(obj, "sha256") orelse ""),
            .secs = jsonF64(obj, "secs"),
            .tool_calls = jsonU64(obj, "tool_calls"),
            .llm_in = jsonU64(obj, "llm_in"),
            .llm_out = jsonU64(obj, "llm_out"),
            .tests = jsonU64(obj, "tests"),
            .asserts = jsonU64(obj, "asserts"),
            .mutation = jsonF64(obj, "mutation"),
            .mutants = jsonU64(obj, "mutants"),
            .lines = jsonU64(obj, "lines"),
            .bytes = jsonU64(obj, "bytes"),
            .zlib_ratio = jsonF64(obj, "zlib_ratio"),
            .tokens = jsonU64(obj, "tokens"),
            .corpus_overlap = jsonF64(obj, "corpus_overlap"),
        });
    }

    // Deterministic sort: timestamp asc, then task, ath, sha256
    std.mem.sort(Verdict, list.items, {}, struct {
        fn lessThan(_: void, a: Verdict, b: Verdict) bool {
            const c1 = std.mem.order(u8, a.timestamp, b.timestamp);
            if (c1 != .eq) return c1 == .lt;
            const c2 = std.mem.order(u8, a.task, b.task);
            if (c2 != .eq) return c2 == .lt;
            const c3 = std.mem.order(u8, a.ath, b.ath);
            if (c3 != .eq) return c3 == .lt;
            return std.mem.order(u8, a.sha256, b.sha256) == .lt;
        }
    }.lessThan);

    // Deduplicate passing verdicts chronologically by sha256 (earliest author wins).
    _ = try markDuplicatePassingVerdicts(scratch, list.items);

    return list;
}

/// Marks subsequent passing verdicts sharing an already-seen `sha256` as `duplicate_pass = true`.
/// Expects `verdicts` sorted chronologically ascending so the earliest author keeps credit.
pub fn markDuplicatePassingVerdicts(gpa: Allocator, verdicts: []Verdict) !usize {
    var seen_sha = std.StringHashMap(void).init(gpa);
    defer seen_sha.deinit();

    var dups: usize = 0;
    for (verdicts) |*v| {
        if (v.passed and !v.cutoff and v.sha256.len > 0) {
            if (seen_sha.contains(v.sha256)) {
                v.duplicate_pass = true;
                dups += 1;
            } else {
                try seen_sha.put(v.sha256, {});
                v.duplicate_pass = false;
            }
        } else {
            v.duplicate_pass = false;
        }
    }
    return dups;
}

// ---------------- Aggregation & Selection ----------------

fn buildConstructorRows(
    arena: Allocator,
    state: *const StateSnapshot,
    verdicts: []const Verdict,
) ![]ConstructorRow {
    var map: std.StringHashMapUnmanaged(HouseAgg) = .empty;

    // Seed all houses from state.json so zero-verdict and cut-only houses appear too
    for (state.houses.items) |sh| {
        const gop = try map.getOrPut(arena, sh.house);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .house = sh.house,
                .model = sh.model_full,
                .provider = sh.provider,
                .track = classifyTrack(sh.provider),
                .cuts = sh.cuts,
            };
        } else {
            gop.value_ptr.cuts = @max(gop.value_ptr.cuts, sh.cuts);
        }
    }

    for (verdicts) |v| {
        if (v.duplicate_pass) continue;
        const gop = try map.getOrPut(arena, v.house);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .house = v.house,
                .model = v.model,
                .provider = v.provider,
                .track = v.track,
            };
        }
        const h = gop.value_ptr;
        if (v.model.len > 0) h.model = v.model;
        if (v.cutoff) {
            h.verdict_cuts += 1;
        } else if (v.passed) {
            h.passes += 1;
            h.verified_tokens += v.tokens;
            h.mut_sum += v.mutation;
            h.tests_sum += v.tests;
            if (v.mutation >= 0.995) h.perfect_100 += 1;
            if (v.secs > 0) {
                h.secs_sum += v.secs;
                h.secs_cnt += 1;
            }
        } else {
            h.fails += 1;
            if (v.secs > 0) {
                h.secs_sum += v.secs;
                h.secs_cnt += 1;
            }
        }
    }

    var rows: std.ArrayList(ConstructorRow) = .empty;
    var it = map.valueIterator();
    while (it.next()) |h| {
        const cuts = @max(h.cuts, h.verdict_cuts);
        const attempts = h.passes + h.fails;
        const total_runs = attempts + cuts;
        const pass_rate = if (attempts > 0) round1(100.0 * @as(f64, @floatFromInt(h.passes)) / @as(f64, @floatFromInt(attempts))) else 0.0;
        const cut_rate = if (total_runs > 0) round1(100.0 * @as(f64, @floatFromInt(cuts)) / @as(f64, @floatFromInt(total_runs))) else 0.0;
        const mean_mut = if (h.passes > 0) round3(h.mut_sum / @as(f64, @floatFromInt(h.passes))) else 0.0;
        const avg_tok_f = if (h.passes > 0) @round(@as(f64, @floatFromInt(h.verified_tokens)) / @as(f64, @floatFromInt(h.passes))) else 0.0;
        const avg_tok: u64 = if (std.math.isFinite(avg_tok_f) and avg_tok_f > 0.0 and avg_tok_f < 1e18) @intFromFloat(avg_tok_f) else 0;
        const avg_tests = if (h.passes > 0) round1(@as(f64, @floatFromInt(h.tests_sum)) / @as(f64, @floatFromInt(h.passes))) else 0.0;
        const avg_secs = if (h.secs_cnt > 0) round1(h.secs_sum / @as(f64, @floatFromInt(h.secs_cnt))) else 0.0;

        try rows.append(arena, .{
            .rank = 0,
            .house = h.house,
            .model = h.model,
            .provider = h.provider,
            .track = h.track,
            .passes = h.passes,
            .fails = h.fails,
            .cuts = cuts,
            .pass_rate = pass_rate,
            .cut_rate = cut_rate,
            .mean_mutation = mean_mut,
            .perfect_100 = h.perfect_100,
            .verified_tokens = h.verified_tokens,
            .avg_tok_per_pass = avg_tok,
            .avg_tests = avg_tests,
            .avg_secs = avg_secs,
        });
    }

    std.mem.sort(ConstructorRow, rows.items, {}, struct {
        fn lessThan(_: void, a: ConstructorRow, b: ConstructorRow) bool {
            if (a.verified_tokens != b.verified_tokens) return a.verified_tokens > b.verified_tokens;
            if (a.passes != b.passes) return a.passes > b.passes;
            if (a.fails != b.fails) return a.fails > b.fails;
            return std.mem.order(u8, a.house, b.house) == .lt;
        }
    }.lessThan);

    for (rows.items, 0..) |*r, idx| r.rank = @intCast(idx + 1);
    return rows.toOwnedSlice(arena);
}

fn buildHeadToHeadTrack(arena: Allocator, constructors: []const ConstructorRow, track: []const u8, min_attempts: u64) ![]ConstructorRow {
    var list: std.ArrayList(ConstructorRow) = .empty;
    for (constructors) |c| {
        if (!std.mem.eql(u8, c.track, track)) continue;
        if (c.passes + c.fails < min_attempts) continue;
        try list.append(arena, c);
    }
    std.mem.sort(ConstructorRow, list.items, {}, struct {
        fn lessThan(_: void, a: ConstructorRow, b: ConstructorRow) bool {
            if (a.pass_rate != b.pass_rate) return a.pass_rate > b.pass_rate;
            if (a.mean_mutation != b.mean_mutation) return a.mean_mutation > b.mean_mutation;
            if (a.passes != b.passes) return a.passes > b.passes;
            return std.mem.order(u8, a.house, b.house) == .lt;
        }
    }.lessThan);
    for (list.items, 0..) |*r, idx| r.rank = @intCast(idx + 1);
    return list.toOwnedSlice(arena);
}

fn buildDomainRows(arena: Allocator, verdicts: []const Verdict) ![]DomainRow {
    const DomAgg = struct {
        domain: []const u8,
        passes: u64 = 0,
        fails: u64 = 0,
        mut_sum: f64 = 0.0,
        verified_tokens: u64 = 0,
        perfect_100: u64 = 0,
        houses: std.StringHashMapUnmanaged(DomainHouseAgg) = .empty,
    };
    var map: std.StringHashMapUnmanaged(DomAgg) = .empty;

    for (verdicts) |v| {
        if (v.cutoff or v.duplicate_pass) continue;
        const gop = try map.getOrPut(arena, v.domain);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{ .domain = v.domain };
        }
        const d = gop.value_ptr;
        const hgop = try d.houses.getOrPut(arena, v.house);
        if (!hgop.found_existing) {
            hgop.value_ptr.* = .{ .house = v.house };
        }
        const dh = hgop.value_ptr;

        if (v.passed) {
            d.passes += 1;
            d.mut_sum += v.mutation;
            d.verified_tokens += v.tokens;
            if (v.mutation >= 0.995) d.perfect_100 += 1;

            dh.passes += 1;
            dh.mut_sum += v.mutation;
            dh.tokens += v.tokens;
        } else {
            d.fails += 1;
            dh.fails += 1;
        }
    }

    var rows: std.ArrayList(DomainRow) = .empty;
    var it = map.valueIterator();
    while (it.next()) |d| {
        var hlist: std.ArrayList(DomainHouseRow) = .empty;
        var hit = d.houses.valueIterator();
        while (hit.next()) |dh| {
            const att = dh.passes + dh.fails;
            try hlist.append(arena, .{
                .house = dh.house,
                .passes = dh.passes,
                .fails = dh.fails,
                .pass_rate = if (att > 0) round1(100.0 * @as(f64, @floatFromInt(dh.passes)) / @as(f64, @floatFromInt(att))) else 0.0,
                .mean_mutation = if (dh.passes > 0) round3(dh.mut_sum / @as(f64, @floatFromInt(dh.passes))) else 0.0,
                .tokens = dh.tokens,
            });
        }
        std.mem.sort(DomainHouseRow, hlist.items, {}, struct {
            fn lessThan(_: void, a: DomainHouseRow, b: DomainHouseRow) bool {
                if (a.passes != b.passes) return a.passes > b.passes;
                if (a.tokens != b.tokens) return a.tokens > b.tokens;
                return std.mem.order(u8, a.house, b.house) == .lt;
            }
        }.lessThan);

        const att = d.passes + d.fails;
        const top_house = if (hlist.items.len > 0) hlist.items[0].house else "";
        try rows.append(arena, .{
            .domain = d.domain,
            .passes = d.passes,
            .fails = d.fails,
            .pass_rate = if (att > 0) round1(100.0 * @as(f64, @floatFromInt(d.passes)) / @as(f64, @floatFromInt(att))) else 0.0,
            .mean_mutation = if (d.passes > 0) round3(d.mut_sum / @as(f64, @floatFromInt(d.passes))) else 0.0,
            .verified_tokens = d.verified_tokens,
            .perfect_100 = d.perfect_100,
            .top_house = top_house,
            .by_house = try hlist.toOwnedSlice(arena),
        });
    }

    std.mem.sort(DomainRow, rows.items, {}, struct {
        fn lessThan(_: void, a: DomainRow, b: DomainRow) bool {
            if (a.passes != b.passes) return a.passes > b.passes;
            if (a.verified_tokens != b.verified_tokens) return a.verified_tokens > b.verified_tokens;
            return std.mem.order(u8, a.domain, b.domain) == .lt;
        }
    }.lessThan);

    return rows.toOwnedSlice(arena);
}

fn buildGladiatorRows(
    arena: Allocator,
    state: *const StateSnapshot,
    verdicts: []const Verdict,
) ![]GladiatorRow {
    var map: std.StringHashMapUnmanaged(GladiatorAgg) = .empty;

    for (state.athletes.items) |sa| {
        const home_house = state.model_to_house.get(sa.home_model) orelse sa.home_model;
        try map.put(arena, sa.id, .{
            .id = sa.id,
            .name = sa.name,
            .home_house = home_house,
            .cuts = sa.cuts,
            .state_passes = sa.passes,
            .state_fails = sa.fails,
            .state_tokens = sa.tokens,
        });
    }

    for (verdicts) |v| {
        if (v.ath.len == 0 or v.duplicate_pass) continue;
        const gop = try map.getOrPut(arena, v.ath);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .id = v.ath,
                .name = if (v.name.len > 0) v.name else v.ath,
                .home_house = v.house,
            };
        }
        const g = gop.value_ptr;
        if (v.name.len > 0 and g.name.len == 0) g.name = v.name;
        if (v.cutoff) {
            g.verdict_cuts += 1;
        } else if (v.passed) {
            g.passes += 1;
            g.verified_tokens += v.tokens;
            const hgop = try g.house_tokens.getOrPut(arena, v.house);
            if (!hgop.found_existing) hgop.value_ptr.* = 0;
            hgop.value_ptr.* += v.tokens;
        } else {
            g.fails += 1;
        }
    }

    var rows: std.ArrayList(GladiatorRow) = .empty;
    var it = map.valueIterator();
    while (it.next()) |g| {
        var best_house = g.home_house;
        var best_tok: u64 = 0;
        var hit = g.house_tokens.iterator();
        while (hit.next()) |entry| {
            if (entry.value_ptr.* > best_tok) {
                best_tok = entry.value_ptr.*;
                best_house = entry.key_ptr.*;
            }
        }
        const passes = @max(g.passes, g.state_passes);
        const fails = @max(g.fails, g.state_fails);
        const cuts = @max(g.cuts, g.verdict_cuts);
        const tokens = @max(g.verified_tokens, g.state_tokens);

        try rows.append(arena, .{
            .rank = 0,
            .name = g.name,
            .id = g.id,
            .house = best_house,
            .passes = passes,
            .fails = fails,
            .cuts = cuts,
            .verified_tokens = tokens,
        });
    }

    std.mem.sort(GladiatorRow, rows.items, {}, struct {
        fn lessThan(_: void, a: GladiatorRow, b: GladiatorRow) bool {
            if (a.verified_tokens != b.verified_tokens) return a.verified_tokens > b.verified_tokens;
            if (a.passes != b.passes) return a.passes > b.passes;
            return std.mem.order(u8, a.id, b.id) == .lt;
        }
    }.lessThan);

    const limit = @min(rows.items.len, 50);
    const top = rows.items[0..limit];
    for (top, 0..) |*r, idx| r.rank = @intCast(idx + 1);
    return try arena.dupe(GladiatorRow, top);
}

fn buildDayRows(arena: Allocator, verdicts: []const Verdict) ![]DayRow {
    var map: std.StringHashMapUnmanaged(DayAgg) = .empty;

    for (verdicts) |v| {
        if (v.cutoff or v.duplicate_pass or !isValidIsoDate(v.date)) continue;
        const gop = try map.getOrPut(arena, v.date);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{ .date = v.date };
        }
        const d = gop.value_ptr;
        const is_b = std.mem.eql(u8, v.track, "B");
        if (v.passed) {
            d.passes += 1;
            d.tokens += v.tokens;
            d.mut_sum += v.mutation;
            if (v.mutation >= 0.995) d.perfect_100 += 1;
            if (is_b) d.track_b_passes += 1 else d.track_a_passes += 1;
        } else {
            d.fails += 1;
            if (is_b) d.track_b_fails += 1 else d.track_a_fails += 1;
        }
    }

    var aggs: std.ArrayList(DayAgg) = .empty;
    var it = map.valueIterator();
    while (it.next()) |d| try aggs.append(arena, d.*);

    std.mem.sort(DayAgg, aggs.items, {}, struct {
        fn lessThan(_: void, a: DayAgg, b: DayAgg) bool {
            return std.mem.order(u8, a.date, b.date) == .lt;
        }
    }.lessThan);

    var rows: std.ArrayList(DayRow) = .empty;
    var cum_passes: u64 = 0;
    var cum_tokens: u64 = 0;
    for (aggs.items) |d| {
        cum_passes += d.passes;
        cum_tokens += d.tokens;
        const att = d.passes + d.fails;
        try rows.append(arena, .{
            .date = d.date,
            .passes = d.passes,
            .fails = d.fails,
            .pass_rate = if (att > 0) round1(100.0 * @as(f64, @floatFromInt(d.passes)) / @as(f64, @floatFromInt(att))) else 0.0,
            .tokens = d.tokens,
            .cum_passes = cum_passes,
            .cum_tokens = cum_tokens,
            .mean_mutation = if (d.passes > 0) round3(d.mut_sum / @as(f64, @floatFromInt(d.passes))) else 0.0,
            .perfect_100 = d.perfect_100,
            .track_a_passes = d.track_a_passes,
            .track_a_fails = d.track_a_fails,
            .track_b_passes = d.track_b_passes,
            .track_b_fails = d.track_b_fails,
        });
    }
    return rows.toOwnedSlice(arena);
}

fn fileExists(io: Io, path: []const u8) bool {
    var f = Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only }) catch return false;
    f.close(io);
    return true;
}

fn selectTop25Showcase(
    arena: Allocator,
    scratch: Allocator,
    io: Io,
    source_dir: []const u8,
    verdicts: []const Verdict,
) ![]ShowcaseItem {
    const Cand = struct {
        v: Verdict,
        src_path: []const u8,
    };

    var cands: std.ArrayList(Cand) = .empty;
    for (verdicts) |v| {
        if (!v.passed or v.duplicate_pass or v.mutation < 0.995 or v.sha256.len < 12) continue;
        if (!isSafePathSegment(v.task) or !isSafePathSegment(v.ath) or !isSafePathSegment(v.sha256[0..12])) continue;
        const p = try std.fmt.allocPrint(
            arena,
            "{s}/stadium/created/{s}/{s}_{s}/main.zig",
            .{ source_dir, v.task, v.ath, v.sha256[0..12] },
        );
        const raw = Io.Dir.cwd().readFileAlloc(io, p, scratch, .limited(4 * 1024 * 1024)) catch continue;
        defer scratch.free(raw);
        // Exclude legacy pre-0.17 dead APIs and internal project codenames from curated Top 25 Showcase
        if (!isClean017Strict(raw) or hasBabelCodename(raw)) continue;
        try cands.append(arena, .{ .v = v, .src_path = p });
    }

    // Sort candidates deterministically: tokens desc, asserts desc, tests desc, sha256 asc
    std.mem.sort(Cand, cands.items, {}, struct {
        fn lessThan(_: void, a: Cand, b: Cand) bool {
            if (a.v.tokens != b.v.tokens) return a.v.tokens > b.v.tokens;
            if (a.v.asserts != b.v.asserts) return a.v.asserts > b.v.asserts;
            if (a.v.tests != b.v.tests) return a.v.tests > b.v.tests;
            return std.mem.order(u8, a.v.sha256, b.v.sha256) == .lt;
        }
    }.lessThan);

    var selected_idx: std.ArrayList(usize) = .empty;
    var used_cand = try scratch.alloc(bool, cands.items.len);
    defer scratch.free(used_cand);
    @memset(used_cand, false);

    var house_counts: std.StringHashMapUnmanaged(usize) = .empty;
    var seen_tasks: std.StringHashMapUnmanaged(void) = .empty;

    const MAX_SHOWCASE: usize = 25;
    const HOUSE_CAP: usize = 8;

    // Pass 1: Highest-token 1.00 ingot from EVERY unique House
    for (cands.items, 0..) |c, idx| {
        if (selected_idx.items.len >= MAX_SHOWCASE) break;
        if (house_counts.contains(c.v.house)) continue;
        used_cand[idx] = true;
        try selected_idx.append(arena, idx);
        try house_counts.put(arena, c.v.house, 1);
        try seen_tasks.put(arena, c.v.task, {});
    }

    // Pass 2a: Unique tasks from non-dominant houses first (round-robin levels 2..HOUSE_CAP),
    // ensuring minority houses with unique-task 1.00s aren't crowded out before filling up to 25.
    var tier: usize = 1;
    while (tier < HOUSE_CAP and selected_idx.items.len < MAX_SHOWCASE) : (tier += 1) {
        for (cands.items, 0..) |c, idx| {
            if (selected_idx.items.len >= MAX_SHOWCASE) break;
            if (used_cand[idx]) continue;
            if (seen_tasks.contains(c.v.task)) continue;
            const cur = house_counts.get(c.v.house) orelse 0;
            if (cur != tier) continue;
            used_cand[idx] = true;
            try selected_idx.append(arena, idx);
            try house_counts.put(arena, c.v.house, cur + 1);
            try seen_tasks.put(arena, c.v.task, {});
        }
    }

    // Pass 2b: Fill any remaining slots up to 25 from remaining unique tasks (any house), then any candidate
    for (cands.items, 0..) |c, idx| {
        if (selected_idx.items.len >= MAX_SHOWCASE) break;
        if (used_cand[idx]) continue;
        if (seen_tasks.contains(c.v.task)) continue;
        used_cand[idx] = true;
        try selected_idx.append(arena, idx);
        try seen_tasks.put(arena, c.v.task, {});
    }
    for (cands.items, 0..) |_, idx| {
        if (selected_idx.items.len >= MAX_SHOWCASE) break;
        if (used_cand[idx]) continue;
        used_cand[idx] = true;
        try selected_idx.append(arena, idx);
    }

    var used_ids: std.StringHashMapUnmanaged(void) = .empty;
    var items: std.ArrayList(ShowcaseItem) = .empty;

    for (selected_idx.items) |idx| {
        const c = cands.items[idx];
        const v = c.v;
        var id = try std.fmt.allocPrint(arena, "{s}_{s}", .{ v.task, v.ath });
        if (used_ids.contains(id)) {
            id = try std.fmt.allocPrint(arena, "{s}_{s}_{s}", .{ v.task, v.ath, v.sha256[0..6] });
        }
        try used_ids.put(arena, id, {});

        const file_rel = try std.fmt.allocPrint(arena, "data/showcase/{s}.zig", .{id});
        try items.append(arena, .{
            .id = id,
            .task = v.task,
            .title = v.title,
            .domain = v.domain,
            .house = v.house,
            .model = v.model,
            .track = v.track,
            .athlete_id = v.ath,
            .athlete = if (v.name.len > 0) v.name else v.ath,
            .date = v.date,
            .sha256 = v.sha256,
            .mutation = round3(v.mutation),
            .mutants = v.mutants,
            .tests = v.tests,
            .asserts = v.asserts,
            .lines = v.lines,
            .tokens = v.tokens,
            .zlib_ratio = round3(v.zlib_ratio),
            .file = file_rel,
            .wasm_test = null,
            .src_path = c.src_path,
        });
    }

    // Sort final showcase list by tokens desc for polished presentation
    std.mem.sort(ShowcaseItem, items.items, {}, struct {
        fn lessThan(_: void, a: ShowcaseItem, b: ShowcaseItem) bool {
            if (a.tokens != b.tokens) return a.tokens > b.tokens;
            return std.mem.order(u8, a.id, b.id) == .lt;
        }
    }.lessThan);

    return items.toOwnedSlice(arena);
}

// ---------------- Writers ----------------

fn writeDualFile(gpa: Allocator, io: Io, path_a: []const u8, path_b: []const u8, data: []const u8) !void {
    _ = gpa;
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = path_a, .data = data });
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = path_b, .data = data });
}

fn writeConstructorObj(jw: *std.json.Stringify, c: ConstructorRow) !void {
    try jw.beginObject();
    try jw.objectField("rank");
    try jw.write(c.rank);
    try jw.objectField("house");
    try jw.write(c.house);
    try jw.objectField("model");
    try jw.write(c.model);
    try jw.objectField("provider");
    try jw.write(c.provider);
    try jw.objectField("track");
    try jw.write(c.track);
    try jw.objectField("passes");
    try jw.write(c.passes);
    try jw.objectField("fails");
    try jw.write(c.fails);
    try jw.objectField("cuts");
    try jw.write(c.cuts);
    try jw.objectField("pass_rate");
    try jw.write(c.pass_rate);
    try jw.objectField("cut_rate");
    try jw.write(c.cut_rate);
    try jw.objectField("mean_mutation");
    try jw.write(c.mean_mutation);
    try jw.objectField("perfect_100");
    try jw.write(c.perfect_100);
    try jw.objectField("verified_tokens");
    try jw.write(c.verified_tokens);
    try jw.objectField("avg_tok_per_pass");
    try jw.write(c.avg_tok_per_pass);
    try jw.objectField("avg_tests");
    try jw.write(c.avg_tests);
    try jw.objectField("avg_secs");
    try jw.write(c.avg_secs);
    try jw.endObject();
}

fn writeDayObj(jw: *std.json.Stringify, d: DayRow) !void {
    try jw.beginObject();
    try jw.objectField("date");
    try jw.write(d.date);
    try jw.objectField("passes");
    try jw.write(d.passes);
    try jw.objectField("fails");
    try jw.write(d.fails);
    try jw.objectField("pass_rate");
    try jw.write(d.pass_rate);
    try jw.objectField("tokens");
    try jw.write(d.tokens);
    try jw.objectField("cum_passes");
    try jw.write(d.cum_passes);
    try jw.objectField("cum_tokens");
    try jw.write(d.cum_tokens);
    try jw.objectField("mean_mutation");
    try jw.write(d.mean_mutation);
    try jw.objectField("perfect_100");
    try jw.write(d.perfect_100);
    try jw.objectField("track_a_passes");
    try jw.write(d.track_a_passes);
    try jw.objectField("track_a_fails");
    try jw.write(d.track_a_fails);
    try jw.objectField("track_b_passes");
    try jw.write(d.track_b_passes);
    try jw.objectField("track_b_fails");
    try jw.write(d.track_b_fails);
    try jw.endObject();
}

fn writeLeaderboardJson(
    gpa: Allocator,
    io: Io,
    repo_dir: []const u8,
    generated_at: []const u8,
    elapsed_hours: f64,
    totals: Totals,
    constructors: []const ConstructorRow,
    track_a: []const ConstructorRow,
    track_b: []const ConstructorRow,
    domains: []const DomainRow,
    gladiators: []const GladiatorRow,
    ingots_count: u64,
    verdicts_count: u64,
) !void {
    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };

    try jw.beginObject();
    try jw.objectField("generated_at");
    try jw.write(generated_at);
    try jw.objectField("zig_version");
    try jw.write("0.17.0");
    try jw.objectField("elapsed_hours");
    try jw.write(elapsed_hours);

    try jw.objectField("totals");
    try jw.beginObject();
    try jw.objectField("passes");
    try jw.write(totals.passes);
    try jw.objectField("fails");
    try jw.write(totals.fails);
    try jw.objectField("cuts");
    try jw.write(totals.cuts);
    try jw.objectField("pass_rate");
    try jw.write(totals.pass_rate);
    try jw.objectField("verified_tokens");
    try jw.write(totals.verified_tokens);
    try jw.objectField("mean_mutation");
    try jw.write(totals.mean_mutation);
    try jw.objectField("perfect_100");
    try jw.write(totals.perfect_100);
    try jw.objectField("houses_total");
    try jw.write(totals.houses_total);
    try jw.objectField("houses_passing");
    try jw.write(totals.houses_passing);
    try jw.objectField("topic_cards");
    try jw.write(totals.topic_cards);
    try jw.endObject();

    try jw.objectField("constructors");
    try jw.beginArray();
    for (constructors) |c| try writeConstructorObj(&jw, c);
    try jw.endArray();

    try jw.objectField("head_to_head");
    try jw.beginObject();
    try jw.objectField("min_attempts");
    try jw.write(@as(u32, 3));
    try jw.objectField("track_a");
    try jw.beginArray();
    for (track_a) |c| try writeConstructorObj(&jw, c);
    try jw.endArray();
    try jw.objectField("track_b");
    try jw.beginArray();
    for (track_b) |c| try writeConstructorObj(&jw, c);
    try jw.endArray();
    try jw.endObject();

    try jw.objectField("domains");
    try jw.beginArray();
    for (domains) |d| {
        try jw.beginObject();
        try jw.objectField("domain");
        try jw.write(d.domain);
        try jw.objectField("passes");
        try jw.write(d.passes);
        try jw.objectField("fails");
        try jw.write(d.fails);
        try jw.objectField("pass_rate");
        try jw.write(d.pass_rate);
        try jw.objectField("mean_mutation");
        try jw.write(d.mean_mutation);
        try jw.objectField("verified_tokens");
        try jw.write(d.verified_tokens);
        try jw.objectField("perfect_100");
        try jw.write(d.perfect_100);
        try jw.objectField("top_house");
        try jw.write(d.top_house);
        try jw.objectField("by_house");
        try jw.beginArray();
        for (d.by_house) |bh| {
            try jw.beginObject();
            try jw.objectField("house");
            try jw.write(bh.house);
            try jw.objectField("passes");
            try jw.write(bh.passes);
            try jw.objectField("fails");
            try jw.write(bh.fails);
            try jw.objectField("pass_rate");
            try jw.write(bh.pass_rate);
            try jw.objectField("mean_mutation");
            try jw.write(bh.mean_mutation);
            try jw.objectField("tokens");
            try jw.write(bh.tokens);
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();
    }
    try jw.endArray();

    try jw.objectField("gladiators");
    try jw.beginArray();
    for (gladiators) |g| {
        try jw.beginObject();
        try jw.objectField("rank");
        try jw.write(g.rank);
        try jw.objectField("name");
        try jw.write(g.name);
        try jw.objectField("id");
        try jw.write(g.id);
        try jw.objectField("house");
        try jw.write(g.house);
        try jw.objectField("passes");
        try jw.write(g.passes);
        try jw.objectField("fails");
        try jw.write(g.fails);
        try jw.objectField("cuts");
        try jw.write(g.cuts);
        try jw.objectField("verified_tokens");
        try jw.write(g.verified_tokens);
        try jw.endObject();
    }
    try jw.endArray();

    try jw.objectField("dataset");
    try jw.beginObject();
    try jw.objectField("name");
    try jw.write("ingot-zig-olympics");
    try jw.objectField("huggingface_repo");
    try jw.write("ego0op/ingot-zig-olympics");
    try jw.objectField("ingots_count");
    try jw.write(ingots_count);
    try jw.objectField("verdicts_count");
    try jw.write(verdicts_count);
    try jw.endObject();

    try jw.endObject();
    try out.writer.writeByte('\n');

    const p1 = try std.fmt.allocPrint(gpa, "{s}/data/leaderboard.json", .{repo_dir});
    defer gpa.free(p1);
    const p2 = try std.fmt.allocPrint(gpa, "{s}/docs/data/leaderboard.json", .{repo_dir});
    defer gpa.free(p2);
    try writeDualFile(gpa, io, p1, p2, out.written());
}

fn writeHistoryFiles(gpa: Allocator, io: Io, repo_dir: []const u8, days: []const DayRow) !void {
    for (days) |d| {
        if (!isValidIsoDate(d.date)) continue;
        var out: Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };
        try writeDayObj(&jw, d);
        try out.writer.writeByte('\n');

        const p1 = try std.fmt.allocPrint(gpa, "{s}/data/history/{s}.json", .{ repo_dir, d.date });
        defer gpa.free(p1);
        const p2 = try std.fmt.allocPrint(gpa, "{s}/docs/data/history/{s}.json", .{ repo_dir, d.date });
        defer gpa.free(p2);
        try writeDualFile(gpa, io, p1, p2, out.written());
    }

    var idx_out: Io.Writer.Allocating = .init(gpa);
    defer idx_out.deinit();
    var jw: std.json.Stringify = .{ .writer = &idx_out.writer, .options = .{ .whitespace = .indent_2 } };
    try jw.beginObject();
    try jw.objectField("days");
    try jw.beginArray();
    for (days) |d| {
        if (!isValidIsoDate(d.date)) continue;
        try writeDayObj(&jw, d);
    }
    try jw.endArray();
    try jw.endObject();
    try idx_out.writer.writeByte('\n');

    const ip1 = try std.fmt.allocPrint(gpa, "{s}/data/history/index.json", .{repo_dir});
    defer gpa.free(ip1);
    const ip2 = try std.fmt.allocPrint(gpa, "{s}/docs/data/history/index.json", .{repo_dir});
    defer gpa.free(ip2);
    try writeDualFile(gpa, io, ip1, ip2, idx_out.written());
}

fn pruneStaleShowcaseFiles(
    gpa: Allocator,
    io: Io,
    dir_path: []const u8,
    ext: []const u8,
    keep_ids: *const std.StringHashMapUnmanaged(void),
) !usize {
    var d = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return 0;
    defer d.close(io);

    var to_delete: std.ArrayList([]u8) = .empty;
    defer {
        for (to_delete.items) |name| gpa.free(name);
        to_delete.deinit(gpa);
    }

    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ext)) continue;
        const stem = entry.name[0 .. entry.name.len - ext.len];
        if (!keep_ids.contains(stem)) {
            try to_delete.append(gpa, try gpa.dupe(u8, entry.name));
        }
    }

    for (to_delete.items) |name| {
        d.deleteFile(io, name) catch {};
    }
    return to_delete.items.len;
}

fn writeShowcaseFiles(
    arena: Allocator,
    gpa: Allocator,
    io: Io,
    repo_dir: []const u8,
    zig_exe: []const u8,
    skip_wasm: bool,
    items: []ShowcaseItem,
) !usize {
    const runner_path = try std.fmt.allocPrint(gpa, "{s}/src/wasm_test_runner.zig", .{repo_dir});
    defer gpa.free(runner_path);
    const runner_mtime_ns: i96 = blk: {
        var rf = Io.Dir.cwd().openFile(io, runner_path, .{}) catch break :blk 0;
        defer rf.close(io);
        const rst = rf.stat(io) catch break :blk 0;
        break :blk rst.mtime.nanoseconds;
    };

    var keep_ids: std.StringHashMapUnmanaged(void) = .empty;
    defer keep_ids.deinit(gpa);

    var wasm_ok_count: usize = 0;
    for (items) |*item| {
        if (!isSafePathSegment(item.id)) continue;
        try keep_ids.put(gpa, item.id, {});

        const raw = try Io.Dir.cwd().readFileAlloc(io, item.src_path, gpa, .limited(4 * 1024 * 1024));
        defer gpa.free(raw);
        const clean = try sanitizeZigSource(gpa, raw);
        defer gpa.free(clean);

        // Canonical SHA-256(main.zig) matches the exported .zig file byte-for-byte (100% uniform)
        const canonical_sha = sha256Hex(clean);
        item.sha256 = try arena.dupe(u8, &canonical_sha);

        const p1 = try std.fmt.allocPrint(gpa, "{s}/data/showcase/{s}.zig", .{ repo_dir, item.id });
        defer gpa.free(p1);
        const p2 = try std.fmt.allocPrint(gpa, "{s}/docs/data/showcase/{s}.zig", .{ repo_dir, item.id });
        defer gpa.free(p2);

        // Check if exported showcase source is already byte-identical for fast WASM cache reuse
        var zig_unchanged = false;
        if (Io.Dir.cwd().readFileAlloc(io, p1, gpa, .limited(4 * 1024 * 1024))) |existing_zig| {
            defer gpa.free(existing_zig);
            if (std.mem.eql(u8, existing_zig, clean)) {
                zig_unchanged = true;
            }
        } else |_| {}

        if (!zig_unchanged) {
            try Io.Dir.cwd().writeFile(io, .{ .sub_path = p1, .data = clean });
        }
        var p2_unchanged = false;
        if (Io.Dir.cwd().readFileAlloc(io, p2, gpa, .limited(4 * 1024 * 1024))) |existing_p2| {
            defer gpa.free(existing_p2);
            if (std.mem.eql(u8, existing_p2, clean)) {
                p2_unchanged = true;
            }
        } else |_| {}
        if (!p2_unchanged) {
            try Io.Dir.cwd().writeFile(io, .{ .sub_path = p2, .data = clean });
        }

        if (!skip_wasm) {
            const wasm_out = try std.fmt.allocPrint(gpa, "{s}/docs/wasm/tests/{s}.wasm", .{ repo_dir, item.id });
            defer gpa.free(wasm_out);

            var cached_wasm_ok = false;
            if (zig_unchanged) {
                const wasm_fresh = blk: {
                    if (runner_mtime_ns == 0) break :blk true;
                    var wf = Io.Dir.cwd().openFile(io, wasm_out, .{}) catch break :blk false;
                    defer wf.close(io);
                    const wst = wf.stat(io) catch break :blk false;
                    break :blk wst.mtime.nanoseconds >= runner_mtime_ns;
                };
                if (wasm_fresh) {
                    if (Io.Dir.cwd().readFileAlloc(io, wasm_out, gpa, .limited(16 * 1024 * 1024))) |existing_wasm| {
                        defer gpa.free(existing_wasm);
                        if (wasmHasZeroImportsAndRunnerExport(existing_wasm)) {
                            cached_wasm_ok = true;
                        }
                    } else |_| {}
                }
            }

            if (cached_wasm_ok) {
                item.wasm_test = try std.fmt.allocPrint(arena, "wasm/tests/{s}.wasm", .{item.id});
                wasm_ok_count += 1;
            } else {
                const ok = try compileShowcaseWasm(gpa, io, zig_exe, runner_path, p1, wasm_out);
                if (ok) {
                    item.wasm_test = try std.fmt.allocPrint(arena, "wasm/tests/{s}.wasm", .{item.id});
                    wasm_ok_count += 1;
                } else {
                    item.wasm_test = null;
                }
            }
        }
    }

    // Prune stale retired showcase .zig and .wasm artifacts no longer in the current Top 25
    const prune_targets = [_]struct { sub: []const u8, ext: []const u8 }{
        .{ .sub = "data/showcase", .ext = ".zig" },
        .{ .sub = "docs/data/showcase", .ext = ".zig" },
        .{ .sub = "docs/showcase", .ext = ".zig" },
        .{ .sub = "docs/wasm/tests", .ext = ".wasm" },
    };
    for (prune_targets) |pt| {
        const dp = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ repo_dir, pt.sub });
        defer gpa.free(dp);
        _ = try pruneStaleShowcaseFiles(gpa, io, dp, pt.ext, &keep_ids);
    }

    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };
    try jw.beginObject();
    try jw.objectField("count");
    try jw.write(items.len);
    try jw.objectField("items");
    try jw.beginArray();
    for (items) |item| {
        try jw.beginObject();
        try jw.objectField("id");
        try jw.write(item.id);
        try jw.objectField("task");
        try jw.write(item.task);
        try jw.objectField("title");
        try jw.write(item.title);
        try jw.objectField("domain");
        try jw.write(item.domain);
        try jw.objectField("house");
        try jw.write(item.house);
        try jw.objectField("model");
        try jw.write(item.model);
        try jw.objectField("track");
        try jw.write(item.track);
        try jw.objectField("athlete");
        try jw.write(item.athlete);
        try jw.objectField("date");
        try jw.write(item.date);
        try jw.objectField("sha256");
        try jw.write(item.sha256);
        try jw.objectField("mutation");
        try jw.write(item.mutation);
        try jw.objectField("mutants");
        try jw.write(item.mutants);
        try jw.objectField("tests");
        try jw.write(item.tests);
        try jw.objectField("asserts");
        try jw.write(item.asserts);
        try jw.objectField("lines");
        try jw.write(item.lines);
        try jw.objectField("tokens");
        try jw.write(item.tokens);
        try jw.objectField("zlib_ratio");
        try jw.write(item.zlib_ratio);
        try jw.objectField("file");
        try jw.write(item.file);
        try jw.objectField("wasm_test");
        try jw.write(item.wasm_test);
        try jw.endObject();
    }
    try jw.endArray();
    try jw.endObject();
    try out.writer.writeByte('\n');

    const ip1 = try std.fmt.allocPrint(gpa, "{s}/data/showcase/index.json", .{repo_dir});
    defer gpa.free(ip1);
    const ip2 = try std.fmt.allocPrint(gpa, "{s}/docs/data/showcase/index.json", .{repo_dir});
    defer gpa.free(ip2);
    try writeDualFile(gpa, io, ip1, ip2, out.written());

    return wasm_ok_count;
}

fn findVesperaSplit(body: []const u8) ?usize {
    var pos: usize = 0;
    while (pos < body.len) {
        const line_end = std.mem.findScalarPos(u8, body, pos, '\n') orelse body.len;
        const line = std.mem.trim(u8, body[pos..line_end], " \t\r");
        if (std.mem.startsWith(u8, line, "### ") and
            (std.mem.find(u8, line, "VESPERA") != null or std.mem.find(u8, line, "Vespera") != null))
        {
            return pos;
        }
        if (line_end >= body.len) break;
        pos = line_end + 1;
    }
    return null;
}

fn trimSection(s: []const u8) []const u8 {
    var cur = std.mem.trim(u8, s, " \t\r\n");
    while (std.mem.endsWith(u8, cur, "---")) {
        cur = std.mem.trimEnd(u8, cur[0 .. cur.len - 3], " \t\r\n");
    }
    while (std.mem.startsWith(u8, cur, "---")) {
        cur = std.mem.trimStart(u8, cur[3..], " \t\r\n");
    }
    return cur;
}

fn stripMaximusHeader(s: []const u8) []const u8 {
    const trimmed = trimSection(s);
    const line_end = std.mem.findScalar(u8, trimmed, '\n') orelse return trimmed;
    const first = std.mem.trim(u8, trimmed[0..line_end], " \t\r");
    if (std.mem.find(u8, first, "MAXIMUS") != null) {
        return std.mem.trim(u8, trimmed[line_end + 1 ..], " \t\r\n");
    }
    return trimmed;
}

fn writeCommentaryJson(
    arena: Allocator,
    gpa: Allocator,
    io: Io,
    source_dir: []const u8,
    repo_dir: []const u8,
    showcase_refs: []const ShowcaseRef,
) !usize {
    const cpath = try std.fmt.allocPrint(gpa, "{s}/public/commentary.md", .{source_dir});
    defer gpa.free(cpath);

    const raw = Io.Dir.cwd().readFileAlloc(io, cpath, gpa, .limited(16 * 1024 * 1024)) catch {
        const empty_out = "{\n  \"episodes\": []\n}\n";
        const out_p = try std.fmt.allocPrint(gpa, "{s}/docs/commentary.json", .{repo_dir});
        defer gpa.free(out_p);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_p, .data = empty_out });
        return 0;
    };
    defer gpa.free(raw);

    const marker = "## [TIMESTAMP:";
    var starts: std.ArrayList(usize) = .empty;
    defer starts.deinit(gpa);

    var search_pos: usize = 0;
    while (search_pos < raw.len) {
        const found = std.mem.findPos(u8, raw, search_pos, marker) orelse break;
        if (found == 0 or raw[found - 1] == '\n') {
            try starts.append(gpa, found);
        }
        search_pos = found + marker.len;
    }

    var episodes: std.ArrayList(CommentaryEpisode) = .empty;
    for (starts.items, 0..) |st, idx| {
        const en = if (idx + 1 < starts.items.len) starts.items[idx + 1] else raw.len;
        const block = raw[st..en];
        const nl = std.mem.findScalar(u8, block, '\n') orelse block.len;
        const heading = std.mem.trim(u8, block[0..nl], " \t\r");
        const raw_body = if (nl < block.len) block[nl + 1 ..] else "";

        var ts: []const u8 = "";
        var title_raw: []const u8 = heading;
        if (std.mem.findScalar(u8, heading, ']')) |rb| {
            ts = std.mem.trim(u8, heading[marker.len..rb], " \t");
            var rest = std.mem.trim(u8, heading[rb + 1 ..], " \t");
            if (std.mem.startsWith(u8, rest, "\xe2\x80\x94")) {
                rest = std.mem.trim(u8, rest[3..], " \t");
            } else if (std.mem.startsWith(u8, rest, "-")) {
                rest = std.mem.trim(u8, rest[1..], " \t");
            }
            title_raw = rest;
        }
        const date_s = sanitizeIsoDate(ts);

        const linked_body = try rewriteCommentaryLinks(gpa, raw_body, showcase_refs);
        defer gpa.free(linked_body);
        const clean_body_full = try sanitizeText(arena, linked_body);
        const clean_body = trimSection(clean_body_full);
        const clean_title = try sanitizeText(arena, title_raw);

        var maximus: []const u8 = "";
        var vespera: []const u8 = "";
        if (findVesperaSplit(clean_body)) |vsplit| {
            maximus = stripMaximusHeader(clean_body[0..vsplit]);
            vespera = trimSection(clean_body[vsplit..]);
        } else {
            maximus = stripMaximusHeader(clean_body);
        }

        try episodes.append(arena, .{
            .id = @intCast(idx + 1),
            .timestamp = try sanitizeText(arena, ts),
            .date = try arena.dupe(u8, date_s),
            .title = clean_title,
            .maximus = maximus,
            .vespera = vespera,
            .body = clean_body,
        });
    }

    // Newest-first (commentary.md is appended chronologically oldest->newest)
    std.mem.reverse(CommentaryEpisode, episodes.items);

    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };
    try jw.beginObject();
    try jw.objectField("episodes");
    try jw.beginArray();
    for (episodes.items) |ep| {
        try jw.beginObject();
        try jw.objectField("id");
        try jw.write(ep.id);
        try jw.objectField("timestamp");
        try jw.write(ep.timestamp);
        try jw.objectField("date");
        try jw.write(ep.date);
        try jw.objectField("title");
        try jw.write(ep.title);
        try jw.objectField("maximus");
        try jw.write(ep.maximus);
        try jw.objectField("vespera");
        try jw.write(ep.vespera);
        try jw.objectField("body");
        try jw.write(ep.body);
        try jw.endObject();
    }
    try jw.endArray();
    try jw.endObject();
    try out.writer.writeByte('\n');

    const out_p = try std.fmt.allocPrint(gpa, "{s}/docs/commentary.json", .{repo_dir});
    defer gpa.free(out_p);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = out_p, .data = out.written() });
    return episodes.items.len;
}

fn writeReadmeMd(
    gpa: Allocator,
    io: Io,
    repo_dir: []const u8,
    generated_at: []const u8,
    totals: Totals,
    constructors: []const ConstructorRow,
    track_a: []const ConstructorRow,
    track_b: []const ConstructorRow,
    domains: []const DomainRow,
    showcase: []const ShowcaseItem,
    ingots_count: u64,
) !void {
    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const w = &out.writer;

    var tok_buf: [32]u8 = undefined;
    var pass_buf: [32]u8 = undefined;
    var cards_buf: [32]u8 = undefined;
    var ing_buf: [32]u8 = undefined;

    const tok_str = formatCommas(&tok_buf, totals.verified_tokens);
    const pass_str = formatCommas(&pass_buf, totals.passes);
    const cards_str = formatCommas(&cards_buf, totals.topic_cards);
    const ing_str = formatCommas(&ing_buf, ingots_count);

    try w.print(
        \\# Zig Olympics — Bare-Metal Zig `0.17.0` LLM Code-Synthesis Benchmark
        \\
        \\[![Zig 0.17.0](https://img.shields.io/badge/Zig-0.17.0-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/)
        \\[![Verified Tokens](https://img.shields.io/badge/Verified_Tokens-{s}-0ea5e9)](https://gke0op.github.io/zig-olympics/)
        \\[![Verified Passes](https://img.shields.io/badge/Verified_Passes-{s}-10b981)](https://gke0op.github.io/zig-olympics/)
        \\[![Perfect 1.00 Kills](https://img.shields.io/badge/Perfect_1.00_Kills-{d}-f59e0b)](data/showcase/index.json)
        \\[![HF Dataset](https://img.shields.io/badge/HuggingFace-ingot--zig--olympics-ffd21e)](https://huggingface.co/datasets/ego0op/ingot-zig-olympics)
        \\
        \\> **Live Interactive Arena (WASM32 Exhibits + In-Browser Zig Test Runner):** https://gke0op.github.io/zig-olympics/
        \\> **Verified Ingots Dataset:** https://huggingface.co/datasets/ego0op/ingot-zig-olympics (`{s}` passing Zig `0.17.0` ingots)
        \\> **Last Snapshot Sync:** `{s}`
        \\
        \\**Zig Olympics** is a 100% Pure Zig `0.17.0` mechanical benchmark and continuous tournament evaluating frontier and open-weights LLMs on standalone bare-metal systems, compilers, SIMD/linear algebra, cryptography, coding theory, and neural-kernel synthesis. Every submission is graded mechanically with **zero LLM-as-a-judge**.
        \\
        \\## Snapshot Totals
        \\
        \\| Verified Tokens | Verified Passes | Overall Pass % | Mean 12-Mutant Kill | Perfect `1.00` (12/12) | Houses (Passing / Total) | Benchmark Cards |
        \\| ---: | ---: | ---: | ---: | ---: | :---: | ---: |
        \\| **{s}** | **{s}** | **{d:.1}%** | **{d:.3}** | **{d}** | **{d} / {d}** | **{s}** |
        \\
        \\## Mechanical Verification Methodology (6 Gates + 12-Mutant AST Engine)
        \\
        \\Every candidate submission must clear six deterministic gates in `src/grader.zig`:
        \\1. **Anti-Boilerplate & Static API Gate:** `flate`/zlib compression ratio `>= 0.12`, minimum density limits, and a Zig-lexer banned-API gate blocking `@cImport`, FFI `extern fn`, inline `asm`, non-top-level `@import`, and `std` host OS/FS/net/process namespaces *(note: static lexer gate + kernel process timeout — run untrusted third-party submissions inside an OS container/VM)*.
        \\2. **Formatting & AST Gate:** Strict `zig fmt --check` and `zig ast-check` on Zig `0.17.0`.
        \\3. **Two-Stage Compile & Isolated Execution:** `zig test --test-no-exec` followed by leaf binary execution under kernel hard timeouts and leak-checked `std.testing.allocator`.
        \\4. **Test & Assertion Density:** `>= max(5, ceil(lines / 60))` tests and `>= 2` assertions per test.
        \\5. **12-Mutant Behavioral Kill Engine:** Deterministic `Sha256`-seeded AST mutations (operator flips, boundary shifts, constant perturbations); requires `>= 0.60` kill rate (`1.00` = 12/12 mutants killed).
        \\6. **Originality Gate:** Optional `Blake2b(64)` 13-gram corpus & cross-submission Jaccard `< 0.50` check (`--corpus-grams <path>`).
        \\
        \\Two evaluation harnesses run in parallel:
        \\- **Track A (`4-Turn Stateless SEARCH/REPLACE`):** Single-shot + compiler-guided diff patching across OpenRouter, Gemini, Groq, and NVIDIA endpoints.
        \\- **Track B (`15-Turn Agentic Tool Loop`):** Interactive multi-turn `zig test` iteration via sharded OpenCode runners.
        \\
        \\---
        \\
        \\## 1. Overall Constructors' Championship (Endurance & Throughput)
        \\
        \\Ranked by **Total Verified Zig `0.17.0` Tokens** (all passing Houses shown; {d} total Houses tracked in [`data/leaderboard.json`](data/leaderboard.json)).
        \\
        \\| Rank | House | Track | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Verified Tokens | Avg Tok/Pass |
        \\| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
        \\
    , .{
        tok_str,
        pass_str,
        totals.perfect_100,
        ing_str,
        generated_at,
        tok_str,
        pass_str,
        totals.pass_rate,
        totals.mean_mutation,
        totals.perfect_100,
        totals.houses_passing,
        totals.houses_total,
        cards_str,
        totals.houses_total,
    });

    for (constructors) |c| {
        if (c.passes == 0) continue;
        var cb1: [32]u8 = undefined;
        var cb2: [32]u8 = undefined;
        try w.print(
            "| {d} | **{s}** | {s} | {d} | {d} | {d:.1}% | {d:.3} | {d} | {s} | {s} |\n",
            .{
                c.rank,
                c.house,
                c.track,
                c.passes,
                c.fails,
                c.pass_rate,
                c.mean_mutation,
                c.perfect_100,
                formatCommas(&cb1, c.verified_tokens),
                formatCommas(&cb2, c.avg_tok_per_pass),
            },
        );
    }

    try w.writeAll(
        \\
        \\---
        \\
        \\## 2. Normalized Per-Attempt Head-to-Head Quality (Min 3 Attempts)
        \\
        \\Ranked by **Pass %** then **Mean 12-Mutant Kill Score**, separating stateless and agentic tracks for apples-to-apples comparison.
        \\
        \\### Track A — 4-Turn Stateless `SEARCH/REPLACE`
        \\
        \\| Rank | House | Provider | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Avg Tok/Pass |
        \\| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
        \\
    );

    for (track_a) |c| {
        if (c.passes == 0 and c.rank > 15) continue;
        var cb: [32]u8 = undefined;
        try w.print(
            "| {d} | **{s}** | `{s}` | {d} | {d} | {d:.1}% | {d:.3} | {d} | {s} |\n",
            .{ c.rank, c.house, c.provider, c.passes, c.fails, c.pass_rate, c.mean_mutation, c.perfect_100, formatCommas(&cb, c.avg_tok_per_pass) },
        );
    }

    try w.writeAll(
        \\
        \\### Track B — 15-Turn Interactive Agentic Tool Loop
        \\
        \\| Rank | House | Passes | Fails | Cuts | Pass % | Mean Mut | `1.00` Kills | Avg Tok/Pass |
        \\| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
        \\
    );

    for (track_b) |c| {
        var cb: [32]u8 = undefined;
        try w.print(
            "| {d} | **{s}** | {d} | {d} | {d} | {d:.1}% | {d:.3} | {d} | {s} |\n",
            .{ c.rank, c.house, c.passes, c.fails, c.cuts, c.pass_rate, c.mean_mutation, c.perfect_100, formatCommas(&cb, c.avg_tok_per_pass) },
        );
    }

    try w.writeAll(
        \\
        \\---
        \\
        \\## 3. Domain Mastery Matrix & Perfect `1.00` Showcase Highlights
        \\
        \\### Domain Breakdown
        \\
        \\| Domain | Passes | Fails | Pass % | Mean Mut | `1.00` Kills | Verified Tokens | Top House |
        \\| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
        \\
    );

    for (domains) |d| {
        var cb: [32]u8 = undefined;
        try w.print(
            "| {s} | {d} | {d} | {d:.1}% | {d:.3} | {d} | {s} | {s} |\n",
            .{ d.domain, d.passes, d.fails, d.pass_rate, d.mean_mutation, d.perfect_100, formatCommas(&cb, d.verified_tokens), d.top_house },
        );
    }

    var wasm_ready: usize = 0;
    for (showcase) |s| {
        if (s.wasm_test != null) wasm_ready += 1;
    }
    try w.print(
        \\
        \\### Perfect `1.00` (12/12) Mutant-Slayer Showcase
        \\
        \\`{d}` curated ingots in [`data/showcase/`](data/showcase/index.json) cover every House with a clean `1.00` kill, and **`{d}` of `{d}`** compile directly to zero-import in-browser WebAssembly test modules in the Arena.
        \\
        \\| Ingot | House | Domain | Tests / Asserts | Tokens | Source |
        \\| :--- | :--- | :--- | :---: | ---: | :--- |
        \\
    , .{ showcase.len, wasm_ready, showcase.len });

    const hl_limit = @min(showcase.len, 12);
    for (showcase[0..hl_limit]) |s| {
        var cb: [32]u8 = undefined;
        try w.print(
            "| {s} | **{s}** | {s} | {d} / {d} | {s} | [`{s}.zig`]({s}) |\n",
            .{ s.title, s.house, s.domain, s.tests, s.asserts, formatCommas(&cb, s.tokens), s.id, s.file },
        );
    }

    try w.writeAll(
        \\
        \\---
        \\
        \\## Quickstart (Pure Zig `0.17.0`, Zero Python / Zero Node)
        \\
        \\```sh
        \\# Build all native ReleaseFast tools (`grader`, `forge`, `radar`, `sync_site`, `serve`)
        \\zig build -Doptimize=ReleaseFast
        \\
        \\# Run full unit test suite (grader, mutant engine, sanitizer, SIMD leak detector)
        \\zig build test
        \\
        \\# Sync a read-only tournament snapshot, compile WASM tests, package dataset & audit leaks
        \\zig build sync -- --source /path/to/tournament
        \\
        \\# Launch the local GitHub Pages Arena + WASM test runner preview server
        \\zig build serve
        \\```
        \\
        \\## License
        \\
        \\MIT — see [`LICENSE`](LICENSE).
        \\
    );

    const readme_path = try std.fmt.allocPrint(gpa, "{s}/README.md", .{repo_dir});
    defer gpa.free(readme_path);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = readme_path, .data = out.written() });
}

fn writeJsonFloat3(jw: *std.json.Stringify, v: f64) !void {
    const finite = if (std.math.isFinite(v)) round3(v) else 0.0;
    const clean = if (@abs(finite) < 1e-9) 0.0 else finite;
    try jw.print("{d:.3}", .{clean});
}

const IngotFile = struct {
    path: []u8,
    content: []u8,
};

fn freeIngotFiles(gpa: Allocator, files: []IngotFile) void {
    for (files) |f| {
        gpa.free(f.path);
        gpa.free(f.content);
    }
    gpa.free(files);
}

fn collectSubmissionZigFilesRec(
    gpa: Allocator,
    io: Io,
    base_dir: []const u8,
    rel_prefix: []const u8,
    out: *std.ArrayList(IngotFile),
) !void {
    const dir_path = if (rel_prefix.len == 0)
        try gpa.dupe(u8, base_dir)
    else
        try std.fmt.allocPrint(gpa, "{s}/{s}", .{ base_dir, rel_prefix });
    defer gpa.free(dir_path);

    var d = Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return;
    defer d.close(io);

    var it = d.iterate();
    while (try it.next(io)) |entry| {
        const rel = if (rel_prefix.len == 0)
            try gpa.dupe(u8, entry.name)
        else
            try std.fmt.allocPrint(gpa, "{s}/{s}", .{ rel_prefix, entry.name });

        if (entry.kind == .directory) {
            defer gpa.free(rel);
            try collectSubmissionZigFilesRec(gpa, io, base_dir, rel, out);
            continue;
        }
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".zig")) {
            gpa.free(rel);
            continue;
        }

        const full_p = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ base_dir, rel });
        defer gpa.free(full_p);
        const raw = Io.Dir.cwd().readFileAlloc(io, full_p, gpa, .limited(4 * 1024 * 1024)) catch {
            gpa.free(rel);
            continue;
        };
        defer gpa.free(raw);
        const clean = sanitizeZigSource(gpa, raw) catch {
            gpa.free(rel);
            continue;
        };
        try out.append(gpa, .{ .path = rel, .content = clean });
    }
}

pub fn collectSubmissionZigFiles(gpa: Allocator, io: Io, sub_dir: []const u8) ![]IngotFile {
    var out: std.ArrayList(IngotFile) = .empty;
    errdefer {
        for (out.items) |f| {
            gpa.free(f.path);
            gpa.free(f.content);
        }
        out.deinit(gpa);
    }

    try collectSubmissionZigFilesRec(gpa, io, sub_dir, "", &out);
    if (out.items.len == 0) return out.toOwnedSlice(gpa);

    std.mem.sort(IngotFile, out.items, {}, struct {
        fn lessThan(_: void, a: IngotFile, b: IngotFile) bool {
            const a_main = std.mem.eql(u8, a.path, "main.zig");
            const b_main = std.mem.eql(u8, b.path, "main.zig");
            if (a_main != b_main) return a_main;
            return std.mem.lessThan(u8, a.path, b.path);
        }
    }.lessThan);

    return out.toOwnedSlice(gpa);
}

fn isTopicStopWord(w: []const u8) bool {
    const stops = [_][]const u8{
        "and",     "the",         "for",           "with",       "from",         "into",
        "via",     "using",       "zig",           "systems",    "comptime",     "numerics",
        "math",    "abstract",    "symbolic",      "generative", "creative",     "data",
        "parsers", "formats",     "algorithms",    "structures", "tensors",      "linear",
        "algebra", "neural",      "nets",          "compilers",  "languages",    "coding",
        "theory",  "information", "probabilistic", "bayesian",   "cryptography", "codecs",
        "markets", "physics",     "solver",        "engine",     "generator",    "implementation",
    };
    for (stops) |s| {
        if (std.mem.eql(u8, w, s)) return true;
    }
    return false;
}

fn extractContentTokensLower(gpa: Allocator, text: []const u8) !std.StringHashMap(void) {
    var set = std.StringHashMap(void).init(gpa);
    errdefer {
        var it = set.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        set.deinit();
    }
    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and !std.ascii.isAlphanumeric(text[i])) : (i += 1) {}
        const start = i;
        while (i < text.len and std.ascii.isAlphanumeric(text[i])) : (i += 1) {}
        if (i - start < 3) continue;
        const low = try gpa.alloc(u8, i - start);
        for (text[start..i], 0..) |c, idx| low[idx] = std.ascii.toLower(c);
        if (isTopicStopWord(low)) {
            gpa.free(low);
            continue;
        }
        const gop = try set.getOrPut(low);
        if (gop.found_existing) {
            gpa.free(low);
        }
    }
    return set;
}

fn freeStringSet(gpa: Allocator, set: *std.StringHashMap(void)) void {
    var it = set.keyIterator();
    while (it.next()) |k| gpa.free(k.*);
    set.deinit();
}

pub const TopicAnalysis = struct {
    implemented_topic: []u8,
    topic_override: bool,
};

pub fn analyzeTopicHeader(gpa: Allocator, card_title: []const u8, code: []const u8) !TopicAnalysis {
    var header2_raw: ?[]const u8 = null;
    var topic_seen: usize = 0;
    var line_no: usize = 0;

    var lit = std.mem.splitScalar(u8, code, '\n');
    while (lit.next()) |raw_line| {
        line_no += 1;
        if (line_no > 20) break;
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (std.mem.startsWith(u8, line, "//! TOPIC:")) {
            topic_seen += 1;
            const rest = std.mem.trim(u8, line["//! TOPIC:".len..], " \t\r");
            if (topic_seen == 2 and rest.len > 0) {
                header2_raw = rest;
                break;
            }
        }
    }

    const h2 = header2_raw orelse {
        return .{
            .implemented_topic = try gpa.dupe(u8, card_title),
            .topic_override = false,
        };
    };

    var card_toks = try extractContentTokensLower(gpa, card_title);
    defer freeStringSet(gpa, &card_toks);
    var h2_toks = try extractContentTokensLower(gpa, h2);
    defer freeStringSet(gpa, &h2_toks);

    if (card_toks.count() == 0 or h2_toks.count() == 0) {
        return .{
            .implemented_topic = try gpa.dupe(u8, card_title),
            .topic_override = false,
        };
    }

    var hits: usize = 0;
    var it = h2_toks.keyIterator();
    while (it.next()) |k| {
        if (card_toks.contains(k.*)) hits += 1;
    }
    const denom: f64 = @floatFromInt(@min(card_toks.count(), h2_toks.count()));
    const overlap = @as(f64, @floatFromInt(hits)) / denom;

    if (overlap < 0.25) {
        return .{
            .implemented_topic = try gpa.dupe(u8, h2),
            .topic_override = true,
        };
    }
    return .{
        .implemented_topic = try gpa.dupe(u8, card_title),
        .topic_override = false,
    };
}

fn writeHfDataset(
    gpa: Allocator,
    io: Io,
    source_dir: []const u8,
    repo_dir: []const u8,
    generated_at: []const u8,
    totals: Totals,
    verdicts: []const Verdict,
    ingots_count_out: *u64,
) !void {
    const dist_dir = try std.fmt.allocPrint(gpa, "{s}/dist/ingot-zig-olympics", .{repo_dir});
    defer gpa.free(dist_dir);
    try Io.Dir.cwd().createDirPath(io, dist_dir);

    // 1. verdicts.jsonl (strict Arrow/Parquet float64 formatting; preserves full raw audit trail with duplicate_pass flag)
    var verdict_houses = std.StringHashMap(void).init(gpa);
    defer verdict_houses.deinit();
    var duplicate_pass_count: u64 = 0;
    {
        const vpath = try std.fmt.allocPrint(gpa, "{s}/verdicts.jsonl", .{dist_dir});
        defer gpa.free(vpath);
        var out: Io.Writer.Allocating = .init(gpa);
        defer out.deinit();

        for (verdicts) |v| {
            try verdict_houses.put(v.house, {});
            if (v.duplicate_pass) duplicate_pass_count += 1;

            var jw: std.json.Stringify = .{ .writer = &out.writer };
            try jw.beginObject();
            try jw.objectField("task");
            try jw.write(v.task);
            try jw.objectField("title");
            try jw.write(v.title);
            try jw.objectField("domain");
            try jw.write(v.domain);
            try jw.objectField("athlete_id");
            try jw.write(v.ath);
            try jw.objectField("athlete");
            try jw.write(v.name);
            try jw.objectField("house");
            try jw.write(v.house);
            try jw.objectField("model");
            try jw.write(v.model);
            try jw.objectField("provider");
            try jw.write(v.provider);
            try jw.objectField("track");
            try jw.write(v.track);
            try jw.objectField("verdict");
            try jw.write(if (v.cutoff) "cut" else if (v.passed) "pass" else "fail");
            try jw.objectField("cutoff");
            try jw.write(v.cutoff);
            try jw.objectField("duplicate_pass");
            try jw.write(v.duplicate_pass);
            try jw.objectField("why");
            try jw.write(v.why);
            try jw.objectField("timestamp");
            try jw.write(v.timestamp);
            try jw.objectField("date");
            try jw.write(v.date);
            try jw.objectField("sha256");
            try jw.write(v.sha256);
            try jw.objectField("secs");
            try writeJsonFloat3(&jw, v.secs);
            try jw.objectField("tool_calls");
            try jw.write(v.tool_calls);
            try jw.objectField("llm_in");
            try jw.write(v.llm_in);
            try jw.objectField("llm_out");
            try jw.write(v.llm_out);
            try jw.objectField("tests");
            try jw.write(v.tests);
            try jw.objectField("asserts");
            try jw.write(v.asserts);
            try jw.objectField("mutation");
            try writeJsonFloat3(&jw, v.mutation);
            try jw.objectField("mutants");
            try jw.write(v.mutants);
            try jw.objectField("lines");
            try jw.write(v.lines);
            try jw.objectField("bytes");
            try jw.write(v.bytes);
            try jw.objectField("zlib_ratio");
            try writeJsonFloat3(&jw, v.zlib_ratio);
            try jw.objectField("tokens");
            try jw.write(v.tokens);
            try jw.objectField("corpus_overlap");
            try writeJsonFloat3(&jw, v.corpus_overlap);
            try jw.endObject();
            try out.writer.writeByte('\n');
        }
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = vpath, .data = out.written() });
    }
    const verdict_houses_count: u64 = verdict_houses.count();

    // 2. ingots.jsonl (strictly SHA-256 deduplicated, multi-file complete, Option-E labeled, canonical SHA-256(code), Arrow float64 typed)
    var ingots_written: u64 = 0;
    var unique_tokens: u64 = 0;
    var multi_file_count: u64 = 0;
    var topic_override_count: u64 = 0;
    var clean_017_strict_count: u64 = 0;
    var dedup_perfect_100: u64 = 0;
    var dedup_mut_sum: f64 = 0.0;
    {
        const ipath = try std.fmt.allocPrint(gpa, "{s}/ingots.jsonl", .{dist_dir});
        defer gpa.free(ipath);
        var f = try Io.Dir.cwd().createFile(io, ipath, .{ .truncate = true });
        defer f.close(io);
        var fbuf: [65536]u8 = undefined;
        var fw = f.writer(io, &fbuf);

        var line_out: Io.Writer.Allocating = .init(gpa);
        defer line_out.deinit();

        var seen_sha = std.StringHashMap(void).init(gpa);
        defer seen_sha.deinit();
        var seen_id = std.StringHashMap(void).init(gpa);
        defer {
            var it = seen_id.keyIterator();
            while (it.next()) |k| gpa.free(k.*);
            seen_id.deinit();
        }

        for (verdicts) |v| {
            if (!v.passed or v.duplicate_pass or v.sha256.len < 12) continue;
            if (!isSafePathSegment(v.task) or !isSafePathSegment(v.ath) or !isSafePathSegment(v.sha256[0..12])) continue;
            if (seen_sha.contains(v.sha256)) continue;

            const sub_dir = try std.fmt.allocPrint(
                gpa,
                "{s}/stadium/created/{s}/{s}_{s}",
                .{ source_dir, v.task, v.ath, v.sha256[0..12] },
            );
            defer gpa.free(sub_dir);

            const files = try collectSubmissionZigFiles(gpa, io, sub_dir);
            defer freeIngotFiles(gpa, files);
            if (files.len == 0 or !std.mem.eql(u8, files[0].path, "main.zig")) continue;

            try seen_sha.put(v.sha256, {});

            var id = try std.fmt.allocPrint(gpa, "{s}_{s}_{s}", .{ v.task, v.ath, v.sha256[0..8] });
            if (seen_id.contains(id)) {
                gpa.free(id);
                id = try std.fmt.allocPrint(gpa, "{s}_{s}_{s}", .{ v.task, v.ath, v.sha256[0..12] });
            }
            try seen_id.put(id, {});

            const topic_info = try analyzeTopicHeader(gpa, v.title, files[0].content);
            defer gpa.free(topic_info.implemented_topic);

            const canonical_sha = sha256Hex(files[0].content);
            var clean_017 = true;
            for (files) |entry| {
                if (!isClean017Strict(entry.content)) {
                    clean_017 = false;
                    break;
                }
            }

            if (files.len > 1) multi_file_count += 1;
            if (topic_info.topic_override) topic_override_count += 1;
            if (clean_017) clean_017_strict_count += 1;
            if (v.mutation >= 0.995) dedup_perfect_100 += 1;
            dedup_mut_sum += v.mutation;
            unique_tokens += v.tokens;

            line_out.clearRetainingCapacity();
            var jw: std.json.Stringify = .{ .writer = &line_out.writer };
            try jw.beginObject();
            try jw.objectField("id");
            try jw.write(id);
            try jw.objectField("task");
            try jw.write(v.task);
            try jw.objectField("title");
            try jw.write(topic_info.implemented_topic);
            try jw.objectField("card_title");
            try jw.write(v.title);
            try jw.objectField("implemented_topic");
            try jw.write(topic_info.implemented_topic);
            try jw.objectField("topic_override");
            try jw.write(topic_info.topic_override);
            try jw.objectField("domain");
            try jw.write(v.domain);
            try jw.objectField("house");
            try jw.write(v.house);
            try jw.objectField("model");
            try jw.write(v.model);
            try jw.objectField("provider");
            try jw.write(v.provider);
            try jw.objectField("track");
            try jw.write(v.track);
            try jw.objectField("athlete");
            try jw.write(v.name);
            try jw.objectField("timestamp");
            try jw.write(v.timestamp);
            try jw.objectField("date");
            try jw.write(v.date);
            try jw.objectField("sha256");
            try jw.write(&canonical_sha);
            try jw.objectField("verdict_sha256");
            try jw.write(v.sha256);
            try jw.objectField("clean_017_strict");
            try jw.write(clean_017);
            try jw.objectField("tests");
            try jw.write(v.tests);
            try jw.objectField("asserts");
            try jw.write(v.asserts);
            try jw.objectField("mutation");
            try writeJsonFloat3(&jw, v.mutation);
            try jw.objectField("mutants");
            try jw.write(v.mutants);
            try jw.objectField("lines");
            try jw.write(v.lines);
            try jw.objectField("bytes");
            try jw.write(v.bytes);
            try jw.objectField("zlib_ratio");
            try writeJsonFloat3(&jw, v.zlib_ratio);
            try jw.objectField("tokens");
            try jw.write(v.tokens);
            try jw.objectField("corpus_overlap");
            try writeJsonFloat3(&jw, v.corpus_overlap);
            try jw.objectField("file_count");
            try jw.write(@as(u64, files.len));
            try jw.objectField("code");
            try jw.write(files[0].content);
            try jw.objectField("files");
            try jw.beginArray();
            for (files) |entry| {
                try jw.beginObject();
                try jw.objectField("path");
                try jw.write(entry.path);
                try jw.objectField("content");
                try jw.write(entry.content);
                try jw.endObject();
            }
            try jw.endArray();
            try jw.endObject();
            try line_out.writer.writeByte('\n');

            try fw.interface.writeAll(line_out.written());
            ingots_written += 1;
        }
        try fw.interface.flush();
    }
    ingots_count_out.* = ingots_written;

    // 3. Hugging Face Dataset Card README.md
    {
        var out: Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var tok_buf: [32]u8 = undefined;
        var ing_buf: [32]u8 = undefined;
        var ing_buf2: [32]u8 = undefined;
        var clean_buf: [32]u8 = undefined;
        var ver_buf: [32]u8 = undefined;
        const mean_mut = if (ingots_written > 0) dedup_mut_sum / @as(f64, @floatFromInt(ingots_written)) else 0.0;
        try out.writer.print(
            \\---
            \\license: mit
            \\language:
            \\  - en
            \\task_categories:
            \\  - text-generation
            \\tags:
            \\  - zig
            \\  - zig-0.17
            \\  - code-generation
            \\  - mutation-testing
            \\  - systems-programming
            \\  - benchmark
            \\size_categories:
            \\  - 1K<n<10K
            \\configs:
            \\  - config_name: ingots
            \\    default: true
            \\    data_files:
            \\      - split: train
            \\        path: ingots.jsonl
            \\  - config_name: verdicts
            \\    data_files:
            \\      - split: train
            \\        path: verdicts.jsonl
            \\---
            \\
            \\# `ingot-zig-olympics` — Mechanically Verified Zig `0.17.0` Code Corpus & Verdicts
            \\
            \\Companion dataset to **[Zig Olympics](https://github.com/gke0op/zig-olympics)** (Live Interactive WASM Arena: https://gke0op.github.io/zig-olympics/).
            \\
            \\- **Snapshot UTC:** `{s}`
            \\- **Unique Verified Passing Ingots (`ingots.jsonl`):** `{s}` deduplicated Zig `0.17.0` modules (`{s}` verified tokens, 100% unique canonical `sha256` = `SHA-256(code)` & `id`)
            \\- **Strict Zig `0.17.0` Clean Modules (`clean_017_strict: true`):** `{s}` / `{s}` ingots with zero legacy `std.io.getStdOut` or `std.time.milliTimestamp` calls in unreferenced declarations
            \\- **Multi-File Packages Preserved:** `{d}` multi-file Zig packages with complete sibling sources in `files[]`
            \\- **Topic-Override Labeling:** `{d}` creative open-synthesis rows explicitly flagged (`topic_override: true`, with both `card_title` and `implemented_topic`)
            \\- **Full Evaluation Verdicts (`verdicts.jsonl`):** `{s}` mechanically graded pass/fail/cut records across `{d}` distinct Houses appearing in `verdicts.jsonl` (`{d}` total tracked Houses in the tournament roster; `{d}` duplicate passing re-grades flagged `duplicate_pass: true` and excluded from leaderboard/ingot totals)
            \\- **Mean 12-Mutant Kill Score:** `{d:.3}` (`{d}` perfect `1.00` 12/12 kills)
            \\
            \\## Quickstart
            \\
            \\```python
            \\from datasets import load_dataset
            \\
            \\# Default config: strictly deduplicated verified Zig 0.17.0 code modules
            \\ingots = load_dataset("ego0op/ingot-zig-olympics", split="train")
            \\
            \\# Filter for strict card-prompt adherence, clean 0.17 APIs, or perfect 12/12 mutant killers
            \\strict_sft = ingots.filter(lambda r: r["clean_017_strict"] and not r["topic_override"] and r["mutation"] >= 0.90)
            \\
            \\# Full pass/fail/cut-off benchmark evaluation telemetry
            \\verdicts = load_dataset("ego0op/ingot-zig-olympics", "verdicts", split="train")
            \\```
            \\
            \\## Verification Guarantees
            \\
            \\Every row in `ingots.jsonl` is byte-authentic Zig `0.17.0` code that cleared all 6 deterministic mechanical gates (zero LLM-as-a-judge):
            \\1. **Anti-Boilerplate & Safety:** `flate`/zlib compression ratio `>= 0.12` and banned-import check (`no @cImport, std.net, std.fs`).
            \\2. **Formatting & AST:** Strict `zig fmt --check` and `zig ast-check`.
            \\3. **Isolated Test Execution:** Clean `zig test` pass with zero leaks under `std.testing.allocator`.
            \\4. **Test & Assertion Density:** `>= max(5, ceil(lines / 60))` tests and `>= 2` assertions per test.
            \\5. **12-Mutant Behavioral Kill Engine:** `>= 0.60` kill score against 12 deterministic `Sha256`-seeded AST mutations.
            \\6. **Originality Gate:** `Blake2b(64)` 13-gram corpus & cross-submission Jaccard verification.
            \\
            \\## Schema
            \\
            \\- **`ingots.jsonl` (`default`):** `id`, `task`, `title` (true implemented topic), `card_title`, `implemented_topic`, `topic_override`, `domain`, `house`, `model`, `provider`, `track`, `athlete`, `timestamp`, `date`, `sha256` (canonical `SHA-256(code)` matching `main.zig` verbatim across Track A & Track B), `verdict_sha256` (original harness verdict hash for raw `verdicts.jsonl` lineage joins), `clean_017_strict` (`true` iff zero `std.io.getStdOut` / `std.time.milliTimestamp`), `tests`, `asserts`, `mutation`, `mutants`, `lines`, `bytes`, `zlib_ratio`, `tokens`, `corpus_overlap`, `file_count`, `code` (`main.zig`), `files` (`[{{"path", "content"}}]`).
            \\- **`verdicts.jsonl`:** `task`, `title`, `domain`, `athlete_id`, `athlete`, `house`, `model`, `provider`, `track`, `verdict`, `cutoff`, `duplicate_pass`, `why`, `timestamp`, `date`, `sha256`, `secs`, `tool_calls`, `llm_in`, `llm_out`, `tests`, `asserts`, `mutation`, `mutants`, `lines`, `bytes`, `zlib_ratio`, `tokens`, `corpus_overlap`.
            \\
            \\All floating-point columns emit explicit decimals (`float64` Arrow/Parquet compatible). All paths, credentials, and provider organization IDs have been sanitized and verified by a `@Vector(32, u8)` SIMD leak-audit gate.
            \\
        , .{
            generated_at,
            formatCommas(&ing_buf, ingots_written),
            formatCommas(&tok_buf, unique_tokens),
            formatCommas(&clean_buf, clean_017_strict_count),
            formatCommas(&ing_buf2, ingots_written),
            multi_file_count,
            topic_override_count,
            formatCommas(&ver_buf, verdicts.len),
            verdict_houses_count,
            totals.houses_total,
            duplicate_pass_count,
            mean_mut,
            dedup_perfect_100,
        });

        const rpath = try std.fmt.allocPrint(gpa, "{s}/README.md", .{dist_dir});
        defer gpa.free(rpath);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = rpath, .data = out.written() });
    }
}

fn countPassingIngotsOnDisk(gpa: Allocator, io: Io, source_dir: []const u8, verdicts: []const Verdict) !u64 {
    var seen_sha = std.StringHashMap(void).init(gpa);
    defer seen_sha.deinit();
    var count: u64 = 0;
    for (verdicts) |v| {
        if (!v.passed or v.duplicate_pass or v.sha256.len < 12) continue;
        if (!isSafePathSegment(v.task) or !isSafePathSegment(v.ath) or !isSafePathSegment(v.sha256[0..12])) continue;
        if (seen_sha.contains(v.sha256)) continue;
        const p = try std.fmt.allocPrint(
            gpa,
            "{s}/stadium/created/{s}/{s}_{s}/main.zig",
            .{ source_dir, v.task, v.ath, v.sha256[0..12] },
        );
        defer gpa.free(p);
        if (fileExists(io, p)) {
            try seen_sha.put(v.sha256, {});
            count += 1;
        }
    }
    return count;
}

// ---------------- Main Entrypoint ----------------

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var source_dir: ?[]const u8 = null;
    var repo_dir: []const u8 = ".";
    var zig_exe_arg: ?[]const u8 = null;
    var skip_wasm = false;
    var skip_dataset = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--source") and i + 1 < args.len) {
            source_dir = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--repo") and i + 1 < args.len) {
            repo_dir = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--zig-exe") and i + 1 < args.len) {
            zig_exe_arg = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--skip-wasm")) {
            skip_wasm = true;
        } else if (std.mem.eql(u8, args[i], "--skip-dataset")) {
            skip_dataset = true;
        } else if (std.mem.eql(u8, args[i], "--help") or std.mem.eql(u8, args[i], "-h")) {
            std.debug.print(
                "usage: sync_site --source <olympics_dir> [--repo <dir>] [--zig-exe <path>] [--skip-wasm] [--skip-dataset]\n",
                .{},
            );
            return;
        }
    }

    const src_dir = source_dir orelse {
        std.debug.print("error: missing required --source <olympics_dir>\n", .{});
        return error.MissingSourceArg;
    };
    const zig_exe = zig_exe_arg orelse (init.environ_map.get("ZIG_EXE") orelse "zig");

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // Ensure output directories exist (never touching docs/data/exhibits or docs/wasm/exhibits)
    const dirs_to_create = [_][]const u8{
        "data",
        "data/history",
        "data/showcase",
        "docs",
        "docs/data",
        "docs/data/history",
        "docs/data/showcase",
        "docs/wasm/tests",
    };
    for (dirs_to_create) |sub| {
        const dp = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ repo_dir, sub });
        defer gpa.free(dp);
        try Io.Dir.cwd().createDirPath(io, dp);
    }

    // 1. Read-only ingest
    const topics_res = try loadTopics(arena, gpa, io, src_dir);
    const state = try loadState(arena, gpa, io, src_dir);
    const verdicts = try loadVerdicts(arena, gpa, io, src_dir, &topics_res.map);

    const now_s = Io.Clock.real.now(io).toSeconds();
    var ts_buf: [32]u8 = undefined;
    const generated_at = formatIsoUtc(&ts_buf, now_s);
    const elapsed_hours = if (state.start_ts > 0.0)
        round2(@max(0.0, (@as(f64, @floatFromInt(now_s)) - state.start_ts) / 3600.0))
    else
        0.0;

    // 2. Aggregate leaderboards, tracks, domains, gladiators, history
    const constructors = try buildConstructorRows(arena, &state, verdicts.items);
    const track_a = try buildHeadToHeadTrack(arena, constructors, "A", 3);
    const track_b = try buildHeadToHeadTrack(arena, constructors, "B", 3);
    const domains = try buildDomainRows(arena, verdicts.items);
    const gladiators = try buildGladiatorRows(arena, &state, verdicts.items);
    const days = try buildDayRows(arena, verdicts.items);

    var total_passes: u64 = 0;
    var total_fails: u64 = 0;
    var total_cuts: u64 = 0;
    var total_tokens: u64 = 0;
    var total_mut_sum: f64 = 0.0;
    var total_perf100: u64 = 0;
    var houses_passing: u64 = 0;

    for (constructors) |c| {
        total_cuts += c.cuts;
        if (c.passes > 0) houses_passing += 1;
    }
    for (verdicts.items) |v| {
        if (v.cutoff or v.duplicate_pass) continue;
        if (v.passed) {
            total_passes += 1;
            total_tokens += v.tokens;
            total_mut_sum += v.mutation;
            if (v.mutation >= 0.995) total_perf100 += 1;
        } else {
            total_fails += 1;
        }
    }

    const total_att = total_passes + total_fails;
    const totals: Totals = .{
        .passes = total_passes,
        .fails = total_fails,
        .cuts = total_cuts,
        .pass_rate = if (total_att > 0) round1(100.0 * @as(f64, @floatFromInt(total_passes)) / @as(f64, @floatFromInt(total_att))) else 0.0,
        .verified_tokens = total_tokens,
        .mean_mutation = if (total_passes > 0) round3(total_mut_sum / @as(f64, @floatFromInt(total_passes))) else 0.0,
        .perfect_100 = total_perf100,
        .houses_total = constructors.len,
        .houses_passing = houses_passing,
        .topic_cards = topics_res.count,
    };

    // 3. Top 25 Perfect 1.00 Showcase + optional Tier 1 WASM test compilation
    const showcase = try selectTop25Showcase(arena, gpa, io, src_dir, verdicts.items);
    const wasm_ok = try writeShowcaseFiles(arena, gpa, io, repo_dir, zig_exe, skip_wasm, showcase);

    var showcase_refs = try arena.alloc(ShowcaseRef, showcase.len);
    for (showcase, 0..) |s, idx| {
        showcase_refs[idx] = .{ .id = s.id, .task = s.task, .athlete_id = s.athlete_id };
    }

    // 4. Dataset packaging (or quick disk count if --skip-dataset)
    var ingots_count: u64 = 0;
    if (skip_dataset) {
        ingots_count = try countPassingIngotsOnDisk(gpa, io, src_dir, verdicts.items);
    } else {
        try writeHfDataset(gpa, io, src_dir, repo_dir, generated_at, totals, verdicts.items, &ingots_count);
    }

    // 5. Write leaderboard, history, commentary, and README
    try writeLeaderboardJson(
        gpa,
        io,
        repo_dir,
        generated_at,
        elapsed_hours,
        totals,
        constructors,
        track_a,
        track_b,
        domains,
        gladiators,
        ingots_count,
        verdicts.items.len,
    );
    try writeHistoryFiles(gpa, io, repo_dir, days);
    const ep_count = try writeCommentaryJson(arena, gpa, io, src_dir, repo_dir, showcase_refs);
    try writeReadmeMd(
        gpa,
        io,
        repo_dir,
        generated_at,
        totals,
        constructors,
        track_a,
        track_b,
        domains,
        showcase,
        ingots_count,
    );

    // 6. Built-in SIMD @Vector(32, u8) Leak Self-Audit Gate
    var audited_files: usize = 0;
    const readme_p = try std.fmt.allocPrint(gpa, "{s}/README.md", .{repo_dir});
    defer gpa.free(readme_p);
    try auditSingleFile(gpa, io, readme_p, &audited_files);

    const data_p = try std.fmt.allocPrint(gpa, "{s}/data", .{repo_dir});
    defer gpa.free(data_p);
    try auditDirRecursive(gpa, io, data_p, &audited_files);

    const docs_p = try std.fmt.allocPrint(gpa, "{s}/docs", .{repo_dir});
    defer gpa.free(docs_p);
    try auditDirRecursive(gpa, io, docs_p, &audited_files);

    if (!skip_dataset) {
        const dist_p = try std.fmt.allocPrint(gpa, "{s}/dist/ingot-zig-olympics", .{repo_dir});
        defer gpa.free(dist_p);
        try auditDirRecursive(gpa, io, dist_p, &audited_files);
    }

    std.debug.print(
        "sync_site OK: {d} verdicts | {d} passes ({d:.1}%) | {d} tokens | {d} days | {d} showcase ({d} wasm) | {d} episodes | {d} ingots | {d} files leak-audited (0 leaks)\n",
        .{
            verdicts.items.len,
            totals.passes,
            totals.pass_rate,
            totals.verified_tokens,
            days.len,
            showcase.len,
            wasm_ok,
            ep_count,
            ingots_count,
            audited_files,
        },
    );
}

// ---------------- Unit Tests (`zig test src/sync_site.zig`) ----------------

test "normalizeDomain fixes typos and canonical aliases" {
    try std.testing.expectEqualStrings("cryptography and codecs", normalizeDomain("cryptography andcodecs"));
    try std.testing.expectEqualStrings("cryptography and codecs", normalizeDomain("cryptography"));
    try std.testing.expectEqualStrings("tensors and linear algebra", normalizeDomain("linear-algebra"));
    try std.testing.expectEqualStrings("symbolic and abstract math", normalizeDomain("symbolic math"));
    try std.testing.expectEqualStrings("generative and creative", normalizeDomain("generative"));
    try std.testing.expectEqualStrings("systems and comptime", normalizeDomain("Io programs"));
    try std.testing.expectEqualStrings("markets", normalizeDomain("quantitative finance"));
    try std.testing.expectEqualStrings("ml and neural nets", normalizeDomain("ml and neural nets"));
}

test "sanitizeText redacts paths, org IDs, API keys, and internal codenames" {
    const gpa = std.testing.allocator;
    const raw =
        "Err in " ++ NEEDLE_WIN_BS ++ "\\" ++ NEEDLE_USER ++ "\\Desktop\\babel\\" ++ NEEDLE_PILAB ++
        "\\olympics6\\log.txt: rate limit for org_abc1234567 and org_redacted, key sk-or-v1-secret999, " ++
        "nvapi-xyz123, gsk_live99, AIzaSyD12345, Project Babel O5/O6 " ++ NEEDLE_USER_UP ++ " wave";
    const clean = try sanitizeText(gpa, raw);
    defer gpa.free(clean);

    try std.testing.expect(scanForLeaks(clean) == null);
    try std.testing.expect(std.mem.find(u8, clean, "org_redacted") != null);
    try std.testing.expect(std.mem.find(u8, clean, "[REDACTED]") != null);
    try std.testing.expect(std.mem.find(u8, clean, "Zig Olympics") != null);
    try std.testing.expect(std.mem.find(u8, clean, "Multi-Season") != null);
    try std.testing.expect(std.mem.find(u8, clean, "COLOSSAL") != null);
    try std.testing.expect(std.mem.find(u8, clean, NEEDLE_WIN_BS) == null);
    try std.testing.expect(std.mem.find(u8, clean, "org_abc1234567") == null);
}

test "rewriteCommentaryLinks maps showcase hits and strips non-showcase local paths" {
    const gpa = std.testing.allocator;
    const refs = [_]ShowcaseRef{
        .{ .id = "136b2d576a_ath13", .task = "136b2d576a", .athlete_id = "ath13" },
    };
    const input =
        "Crown: [main.zig](" ++ NEEDLE_FILE_URI ++ NEEDLE_WIN_FS ++ "/" ++ NEEDLE_USER ++
        "/Desktop/babel/" ++ NEEDLE_PILAB ++ "/olympics6/stadium/created/136b2d576a/ath13_66ba1f24d408/main.zig) " ++
        "and [lines 431-459](" ++ NEEDLE_FILE_URI ++ NEEDLE_WIN_FS ++ "/" ++ NEEDLE_USER ++
        "/Desktop/babel/" ++ NEEDLE_PILAB ++ "/olympics6/stadium/created/136b2d576a/ath13_66ba1f24d408/main.zig#L431-L459) " ++
        "plus other [main.zig](" ++ NEEDLE_FILE_URI ++ NEEDLE_WIN_FS ++ "/" ++ NEEDLE_USER ++
        "/Desktop/babel/" ++ NEEDLE_PILAB ++ "/olympics6/stadium/created/deadbeef01/ath01_112233445566/main.zig) " ++
        "and [25a7ac9c0a (Keccak-f[1600])](" ++ NEEDLE_FILE_URI ++ NEEDLE_WIN_FS ++ "/" ++ NEEDLE_USER ++
        "/Desktop/babel/" ++ NEEDLE_PILAB ++ "/olympics6/stadium/created/25a7ac9c0a/or02_abcdef012345/main.zig).";

    const rewritten = try rewriteCommentaryLinks(gpa, input, &refs);
    defer gpa.free(rewritten);

    try std.testing.expect(scanForLeaks(rewritten) == null);
    try std.testing.expect(std.mem.find(u8, rewritten, "[main.zig](#showcase:136b2d576a_ath13)") != null);
    try std.testing.expect(std.mem.find(u8, rewritten, "[lines 431-459](#showcase:136b2d576a_ath13)") != null);
    try std.testing.expect(std.mem.find(u8, rewritten, "`deadbeef01/main.zig`") != null);
    try std.testing.expect(std.mem.find(u8, rewritten, "`25a7ac9c0a/main.zig`") != null);
}

test "scanForLeaks SIMD catches leaks across chunk boundaries and allows clean inputs" {
    // Clean text containing org_redacted, kpi-label, risk-neutral, mask-image
    const clean =
        "Verified Zig 0.17.0 leaderboard with org_redacted, kpi-label, risk-neutral pricing, " ++
        "mask-image gradients, and 64+ bytes of padding to exercise multiple @Vector(32, u8) lanes cleanly.";
    try std.testing.expect(scanForLeaks(clean) == null);

    // Positive detections across various offsets (>32 bytes to exercise SIMD loop + tail)
    const pad = "0123456789abcdef0123456789abcdef01234567";
    try std.testing.expect(scanForLeaks(pad ++ " " ++ NEEDLE_WIN_BS ++ "\\alice") != null);
    try std.testing.expect(scanForLeaks(pad ++ " " ++ NEEDLE_WIN_FS ++ "/alice") != null);
    try std.testing.expect(scanForLeaks(pad ++ " " ++ NEEDLE_USER) != null);
    try std.testing.expect(scanForLeaks(pad ++ " org_9x8y7z6w") != null);
    try std.testing.expect(scanForLeaks(pad ++ " sk-live123456") != null);
    try std.testing.expect(scanForLeaks(pad ++ " nvapi-abcdef") != null);
    try std.testing.expect(scanForLeaks(pad ++ " gsk_123456") != null);
    try std.testing.expect(scanForLeaks(pad ++ " AIzaSyTest") != null);
    try std.testing.expect(scanForLeaks(pad ++ " /" ++ NEEDLE_PILAB ++ "/data") != null);
    try std.testing.expect(scanForLeaks(pad ++ " " ++ NEEDLE_FILE_URI ++ "tmp/a.zig") != null);

    // Tail (< 32 bytes) detection
    try std.testing.expect(scanForLeaks("tail org_abcdef12") != null);
    try std.testing.expect(scanForLeaks("tail org_redacted") == null);
}

test "wasmHasZeroImportsAndRunnerExport validates export and rejects imports" {
    // Minimal valid WASM with export "run_all_tests" and no import section
    const ok_wasm = [_]u8{
        0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00,
        0x07, // export section
        0x11, // section len = 17
        0x01, // 1 export
        0x0d, // name len = 13
        'r',
        'u',
        'n',
        '_',
        'a',
        'l',
        'l',
        '_',
        't',
        'e',
        's',
        't',
        's',
        0x00, // func kind
        0x00, // func idx 0
    };
    try std.testing.expect(wasmHasZeroImportsAndRunnerExport(&ok_wasm));

    // WASM with 1 import must be rejected
    const bad_wasm = [_]u8{
        0x00, 'a', 's', 'm', 0x01, 0x00, 0x00, 0x00,
        0x02, // import section
        0x01, // len = 1
        0x01, // 1 import -> reject!
    };
    try std.testing.expect(!wasmHasZeroImportsAndRunnerExport(&bad_wasm));
}

test "analyzeTopicHeader detects genuine Option-E overrides vs matching rephrasings" {
    const gpa = std.testing.allocator;

    const override_code =
        \\//! TOPIC: [generative and creative] Conway's Life-like totalistic cellular automata explorer
        \\//! TOPIC: Information and Coding Theory / Galois Field Arithmetic and LFSR Hashing
        \\const std = @import("std");
    ;
    const r1 = try analyzeTopicHeader(gpa, "Conway's Life-like totalistic cellular automata explorer", override_code);
    defer gpa.free(r1.implemented_topic);
    try std.testing.expect(r1.topic_override);
    try std.testing.expectEqualStrings("Information and Coding Theory / Galois Field Arithmetic and LFSR Hashing", r1.implemented_topic);

    const matching_code =
        \\//! TOPIC: [generative and creative] Gray-Scott reaction-diffusion PDE solver generating spots
        \\//! TOPIC: generative-and-creative -- Gray-Scott reaction-diffusion solver.
        \\const std = @import("std");
    ;
    const r2 = try analyzeTopicHeader(gpa, "Gray-Scott reaction-diffusion PDE solver generating spots", matching_code);
    defer gpa.free(r2.implemented_topic);
    try std.testing.expect(!r2.topic_override);
    try std.testing.expectEqualStrings("Gray-Scott reaction-diffusion PDE solver generating spots", r2.implemented_topic);
}

test "writeJsonFloat3 always emits explicit float64 decimals for Arrow/Parquet" {
    const gpa = std.testing.allocator;
    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer };
    try jw.beginObject();
    try jw.objectField("zero");
    try writeJsonFloat3(&jw, 0.0);
    try jw.objectField("one");
    try writeJsonFloat3(&jw, 1.0);
    try jw.objectField("neg_zero");
    try writeJsonFloat3(&jw, -0.0);
    try jw.objectField("frac");
    try writeJsonFloat3(&jw, 0.67);
    try jw.endObject();
    try std.testing.expectEqualStrings("{\"zero\":0.000,\"one\":1.000,\"neg_zero\":0.000,\"frac\":0.670}", out.written());
}

test "CB-3 leak scanner and sanitizer catch all 25+ bypass payloads and avoid false positives" {
    const gpa = std.testing.allocator;
    const pad = "0123456789abcdef0123456789abcdef01234567";

    const payloads = [_][]const u8{
        "c:\\users\\alice\\secret.txt",
        "c:/users/alice/secret.txt",
        "C:/uSeRs/alice/secret.txt",
        "D:\\Users\\alice\\secret.txt",
        "C:\\\\Users\\\\alice\\\\secret.txt",
        "/Users/alice/secret",
        "/users/bob/key.pem",
        "/home/alice/secret",
        "/HOME/Bob/file.zig",
        "C%3A%5CUsers%5Calice%5Ckey",
        "%5CUsers%5Calice",
        "%2fusers%2falice",
        "file%3A%2F%2F%2FC%3A%2FUsers%2Falice",
        "FILE:///tmp/secret.zig",
        "File:///var/log/arena.log",
        "MoN" ++ "sTeR",
        "Pi-" ++ "Lab",
        "PI-" ++ "LAB",
        "olympics6",
        "Olympics6",
        "org_abcd",
        "org_12345",
        "ORG_abcdef123",
        "Org_Abc12345",
        "org_abcd-ef12",
        "sk-live123456",
        "sk-or-v1-secret999999",
        "nvapi-secretToken123456",
        "gsk_liveSecretKey987654",
        "AIzaSyDemoSecretKey123456",
        "hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ123456",
        "gho_1234567890abcdefghij1234567890abcd",
        "ghp_1234567890abcdefghij1234567890abcd",
        "ghu_1234567890abcdef",
        "ghs_1234567890abcdef",
        "ghr_1234567890abcdef",
        "github_pat_11ABCDEFG_1234567890abcdef",
        "csk-1234567890abcdefghij",
        "xai-1234567890abcdefghij",
    };

    for (payloads) |p| {
        // Direct (tail path) detection
        try std.testing.expect(scanForLeaks(p) != null);
        // Padded (>32 bytes, SIMD loop path) detection
        const padded = try std.fmt.allocPrint(gpa, "{s} {s}", .{ pad, p });
        defer gpa.free(padded);
        try std.testing.expect(scanForLeaks(padded) != null);
        // Sanitizer must eliminate every single payload completely
        const clean = try sanitizeText(gpa, padded);
        defer gpa.free(clean);
        try std.testing.expect(scanForLeaks(clean) == null);
    }

    // 32-byte SIMD chunk boundary test: drive letter at index 31, ':' at index 32
    const boundary = "012345678901234567890123456789 d:\\users\\alice\\k";
    try std.testing.expectEqual(@as(usize, 31), scanForLeaks(boundary).?.offset);

    // Zero false positives on legitimate Zig/benchmark strings
    const benign =
        "aizawa attractor, SHF_WRITE ELF flag, ghr_mask predictor, my_org_name, org_redacted, " ++
        "kpi-label, risk-neutral, mask-image, https://example.com/users/list, /home/ alone";
    try std.testing.expect(scanForLeaks(benign) == null);
    const benign_san = try sanitizeText(gpa, benign);
    defer gpa.free(benign_san);
    try std.testing.expectEqualStrings(benign, benign_san);
}

test "CB-3 sanitizeZigSource scrubs inline comments, string literals, and multiline strings while preserving clean code" {
    const gpa = std.testing.allocator;

    const clean_src = "const std = @import(\"std\");\npub fn add(a: i32, b: i32) i32 { return a + b; }\n";
    const untouched = try sanitizeZigSource(gpa, clean_src);
    defer gpa.free(untouched);
    try std.testing.expectEqualStrings(clean_src, untouched);

    const leaky_src =
        "const a = 1; // inline c:\\users\\" ++ NEEDLE_USER ++ "\\secret.txt\n" ++
        "const k = \"sk-or-v1-secret123456\";\n" ++
        "const h = \"hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ123456\";\n" ++
        "const ml =\n" ++
        "    \\\\D:\\Users\\alice\\leak.txt\n" ++
        ";\n";
    const fixed = try sanitizeZigSource(gpa, leaky_src);
    defer gpa.free(fixed);
    try std.testing.expect(scanForLeaks(fixed) == null);
    try std.testing.expect(std.mem.find(u8, fixed, "const a = 1; // inline <local-path>") != null);
    try std.testing.expect(std.mem.find(u8, fixed, "const k = \"[REDACTED]\";") != null);
    try std.testing.expect(std.mem.find(u8, fixed, "const h = \"[REDACTED]\";") != null);
    try std.testing.expect(std.mem.find(u8, fixed, "\\\\<local-path>") != null);
}

test "HB-2 date validation rejects path traversal and jsonU64/jsonI64 clamp non-finite and overflow floats" {
    const gpa = std.testing.allocator;

    // Strict YYYY-MM-DD validation
    try std.testing.expect(isValidIsoDate("2026-11-27"));
    try std.testing.expect(isValidIsoDate("2000-01-01"));
    try std.testing.expect(isValidIsoDate("2100-12-31"));
    try std.testing.expect(!isValidIsoDate("../../pwn1"));
    try std.testing.expect(!isValidIsoDate("..\\..\\pwn"));
    try std.testing.expect(!isValidIsoDate("2026-00-10"));
    try std.testing.expect(!isValidIsoDate("2026-13-01"));
    try std.testing.expect(!isValidIsoDate("2026-01-00"));
    try std.testing.expect(!isValidIsoDate("2026-01-32"));
    try std.testing.expect(!isValidIsoDate("1999-12-31"));
    try std.testing.expect(!isValidIsoDate("2101-01-01"));
    try std.testing.expect(!isValidIsoDate("2026/11/27"));
    try std.testing.expect(!isValidIsoDate("short"));

    try std.testing.expectEqualStrings("2026-11-27", sanitizeIsoDate("2026-11-27T03:16:12+0300"));
    try std.testing.expectEqualStrings("unknown-date", sanitizeIsoDate("../../pwn1T00:00:00Z"));
    try std.testing.expectEqualStrings("unknown-date", sanitizeIsoDate(""));

    try std.testing.expect(isSafePathSegment("136b2d576a_ath13"));
    try std.testing.expect(!isSafePathSegment("../escape"));
    try std.testing.expect(!isSafePathSegment("a/b"));
    try std.testing.expect(!isSafePathSegment("a\\b"));
    try std.testing.expect(!isSafePathSegment(""));

    // Float overflow & non-finite clamping (zero Debug panic, zero ReleaseFast UB)
    const raw_json = "{\"big\":1e25,\"neg\":-42.5,\"huge_neg\":-1e25,\"ok\":1234.9,\"exact_cap\":1e18}";
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw_json, .{});
    defer parsed.deinit();
    var obj = parsed.value.object;
    const obj_alloc = parsed.arena.allocator();
    try obj.put(obj_alloc, "nan", .{ .float = std.math.nan(f64) });
    try obj.put(obj_alloc, "pinf", .{ .float = std.math.inf(f64) });
    try obj.put(obj_alloc, "ninf", .{ .float = -std.math.inf(f64) });

    try std.testing.expectEqual(@as(u64, 1_000_000_000_000_000_000), jsonU64(obj, "big"));
    try std.testing.expectEqual(@as(u64, 1_000_000_000_000_000_000), jsonU64(obj, "exact_cap"));
    try std.testing.expectEqual(@as(u64, 0), jsonU64(obj, "neg"));
    try std.testing.expectEqual(@as(u64, 0), jsonU64(obj, "huge_neg"));
    try std.testing.expectEqual(@as(u64, 1234), jsonU64(obj, "ok"));
    try std.testing.expectEqual(@as(u64, 0), jsonU64(obj, "nan"));
    try std.testing.expectEqual(@as(u64, 0), jsonU64(obj, "pinf"));
    try std.testing.expectEqual(@as(u64, 0), jsonU64(obj, "ninf"));

    try std.testing.expectEqual(@as(i64, 1_000_000_000_000_000_000), jsonI64(obj, "big"));
    try std.testing.expectEqual(@as(i64, -1_000_000_000_000_000_000), jsonI64(obj, "huge_neg"));
    try std.testing.expectEqual(@as(i64, -42), jsonI64(obj, "neg"));
    try std.testing.expectEqual(@as(i64, 0), jsonI64(obj, "nan"));
    try std.testing.expectEqual(@as(i64, 0), jsonI64(obj, "pinf"));
    try std.testing.expectEqual(@as(i64, 0), jsonI64(obj, "ninf"));
    try std.testing.expectEqual(@as(f64, 0.0), jsonF64(obj, "nan"));
    try std.testing.expectEqual(@as(f64, 0.0), jsonF64(obj, "pinf"));
}

test "F1 canonical sha256Hex matches standard NIST vectors" {
    const h_empty = sha256Hex("");
    try std.testing.expectEqualStrings(
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        &h_empty,
    );
    const h_abc = sha256Hex("abc");
    try std.testing.expectEqualStrings(
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        &h_abc,
    );
}

test "F2 isClean017Strict and hasBabelCodename catch legacy dead APIs and internal codenames" {
    try std.testing.expect(isClean017Strict("const std = @import(\"std\");\ntest \"ok\" {}\n"));
    try std.testing.expect(!isClean017Strict("pub fn main() !void { _ = std.io.getStdOut().writer(); }"));
    try std.testing.expect(!isClean017Strict("pub fn benchmark() void { _ = std.time.milliTimestamp(); }"));

    try std.testing.expect(hasBabelCodename("/// Nebula's Project Babel Entry"));
    try std.testing.expect(hasBabelCodename("const input = \"Babel-Forge-Zig\";"));
    try std.testing.expect(!hasBabelCodename("/// Zig Olympics 0.17.0 standalone module"));
}

test "F5 markDuplicatePassingVerdicts keeps earliest author and eliminates phantom cross-house credit" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const makeVerdict = struct {
        fn build(
            house: []const u8,
            ath: []const u8,
            ts: []const u8,
            date: []const u8,
            sha: []const u8,
            passed: bool,
            tokens: u64,
        ) Verdict {
            return .{
                .task = "aeab5c9547",
                .title = "Test Task",
                .domain = "algorithms",
                .ath = ath,
                .name = ath,
                .house = house,
                .model = "test/model",
                .provider = "openrouter",
                .track = "A",
                .passed = passed,
                .cutoff = false,
                .duplicate_pass = false,
                .why = "",
                .timestamp = ts,
                .date = date,
                .sha256 = sha,
                .secs = 50.0,
                .tool_calls = 0,
                .llm_in = 0,
                .llm_out = 0,
                .tests = 8,
                .asserts = 24,
                .mutation = 1.0,
                .mutants = 12,
                .lines = 200,
                .bytes = 6000,
                .zlib_ratio = 0.25,
                .tokens = tokens,
                .corpus_overlap = 0.0,
            };
        }
    }.build;

    var verdicts = [_]Verdict{
        // Earlier fail with same hash must NOT block the real first pass
        makeVerdict("OR-Particle-1", "or01", "2026-11-27T03:30:00+0300", "2026-11-27", "df727b3cb480aaaa", false, 0),
        // True earliest passing author
        makeVerdict("OR-Particle-1", "or01", "2026-11-27T03:32:02+0300", "2026-11-27", "df727b3cb480aaaa", true, 3939),
        // Phantom cross-house duplicate re-grade 4 minutes later
        makeVerdict("GQ-GPT-OSS-120B", "or01", "2026-11-27T03:36:08+0300", "2026-11-27", "df727b3cb480aaaa", true, 3939),
        // Invalid traversal date fail must not create a day row
        makeVerdict("GQ-GPT-OSS-120B", "or02", "bad-ts", "unknown-date", "deadbeef00001111", false, 0),
    };

    const dup_count = try markDuplicatePassingVerdicts(gpa, &verdicts);
    try std.testing.expectEqual(@as(usize, 1), dup_count);
    try std.testing.expect(!verdicts[0].duplicate_pass);
    try std.testing.expect(!verdicts[1].duplicate_pass);
    try std.testing.expect(verdicts[2].duplicate_pass);
    try std.testing.expect(!verdicts[3].duplicate_pass);

    const empty_state: StateSnapshot = .{};
    const constructors = try buildConstructorRows(arena, &empty_state, &verdicts);
    try std.testing.expectEqual(@as(usize, 2), constructors.len);
    for (constructors) |c| {
        if (std.mem.eql(u8, c.house, "OR-Particle-1")) {
            try std.testing.expectEqual(@as(u64, 1), c.passes);
            try std.testing.expectEqual(@as(u64, 1), c.fails);
            try std.testing.expectEqual(@as(u64, 3939), c.verified_tokens);
        } else if (std.mem.eql(u8, c.house, "GQ-GPT-OSS-120B")) {
            try std.testing.expectEqual(@as(u64, 0), c.passes);
            try std.testing.expectEqual(@as(u64, 1), c.fails);
            try std.testing.expectEqual(@as(u64, 0), c.verified_tokens);
        }
    }

    const domains = try buildDomainRows(arena, &verdicts);
    try std.testing.expectEqual(@as(usize, 1), domains.len);
    try std.testing.expectEqual(@as(u64, 1), domains[0].passes);
    try std.testing.expectEqual(@as(u64, 3939), domains[0].verified_tokens);

    const days = try buildDayRows(arena, &verdicts);
    try std.testing.expectEqual(@as(usize, 1), days.len);
    try std.testing.expectEqualStrings("2026-11-27", days[0].date);
    try std.testing.expectEqual(@as(u64, 1), days[0].passes);
    try std.testing.expectEqual(@as(u64, 3939), days[0].tokens);
}
