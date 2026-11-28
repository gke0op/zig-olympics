//! forge.zig — Pure Zig 0.17.0 Multi-Provider Perpetual Benchmark Engine.
//!
//! Coordinates OpenRouter `:free`, Gemini, Groq, Cerebras, and Codestral endpoints across
//! parallel OS threads (`std.Thread`), running a compiler-guided Zig 0.17.0 synthesis and
//! surgical `SEARCH/REPLACE` self-repair loop backed in-process by `grader.zig` (6 mechanical
//! gates, 12-mutant behavioral testing, and optional zero-copy `gram_u.npy` originality).
//!
//! Zero external runtime dependencies beyond `curl` and `zig`. API keys are piped via
//! `curl -K -` stdin and never appear in `argv`, disk files, stdout, or logs.
//!
//! Usage:
//!   forge run [--zig-exe zig] [--topics benchmark/topics.jsonl] [--out-dir .olympics-out]
//!             [--corpus-grams <path>] [--workers 6] [--max-requests 500] [--budget-s 6300]
//!   forge board [--topics benchmark/topics.jsonl] [--out-dir .olympics-out]
//!   forge export [--topics benchmark/topics.jsonl] [--out-dir .olympics-out]

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const grader = @import("grader.zig");

const curl_exe = if (builtin.os.tag == .windows) "curl.exe" else "curl";

pub const EndpointSpec = struct {
    id: []const u8,
    house: []const u8,
    provider: []const u8,
    endpoint_url: []const u8,
    bearer_key: []const u8,
    max_tokens: usize = 32768,
    use_or_reasoning: bool = true,
    use_reasoning_effort_low: bool = false,
};

pub const TopicCard = struct {
    id: []u8,
    area: []u8,
    title: []u8,
    wave: i64,
};

const ATHLETE_NAMES = [_][]const u8{
    "Pulsar",    "Quasar",   "Nebula",  "Magnetar",
    "Supernova", "Blazar",   "Photon",  "Tachyon",
    "Neutrino",  "Graviton", "Horizon", "Singularity",
    "VegaPrime", "Rigel",    "Antares", "Aldebaran",
};

const PRIORITY_AREAS = [_][]const u8{
    "ml and neural nets",
    "tensors and linear algebra",
    "symbolic and abstract math",
    "probabilistic and bayesian",
    "compilers and languages",
    "generative and creative",
    "information and coding theory",
};

fn isPriorityArea(area: []const u8) bool {
    for (PRIORITY_AREAS) |a| {
        if (std.mem.eql(u8, a, area)) return true;
    }
    return false;
}

pub fn resolveKey(gpa: Allocator, io: Io, env_map: *const std.process.Environ.Map, key_name: []const u8) !?[]u8 {
    if (env_map.get(key_name)) |val| {
        const tr = std.mem.trim(u8, val, " \t\r\n");
        if (tr.len > 0) return try gpa.dupe(u8, tr);
    }
    if (builtin.os.tag == .windows) {
        const rr = std.process.run(gpa, io, .{
            .argv = &.{ "reg.exe", "query", "HKCU\\Environment", "/v", key_name },
            .timeout = .{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } },
        }) catch return null;
        defer {
            @memset(rr.stdout, 0);
            gpa.free(rr.stdout);
        }
        defer gpa.free(rr.stderr);
        if (!rr.term.success()) return null;

        if (std.mem.find(u8, rr.stdout, "REG_SZ")) |idx| {
            const after = rr.stdout[idx + 6 ..];
            const line_end = std.mem.findScalar(u8, after, '\n') orelse after.len;
            const tr = std.mem.trim(u8, after[0..line_end], " \t\r\n");
            if (tr.len > 0) return try gpa.dupe(u8, tr);
        }
    }
    return null;
}

/// Formats a Unix timestamp as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn formatIsoUtc(buf: *[32]u8, unix_secs: i64) []const u8 {
    const secs: u64 = @intCast(@max(0, unix_secs));
    const epoch_seconds = std.time.epoch.EpochSeconds{ .secs = secs };
    const day_seconds = epoch_seconds.getDaySeconds();
    const year_day = epoch_seconds.getEpochDay().calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    return std.fmt.bufPrint(
        buf,
        "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z",
        .{
            year_day.year,
            month_day.month.numeric(),
            month_day.day_index + 1,
            day_seconds.getHoursIntoDay(),
            day_seconds.getMinutesIntoHour(),
            day_seconds.getSecondsIntoMinute(),
        },
    ) catch "1970-01-01T00:00:00Z";
}

fn isWordChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn isTokenTailChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '-';
}

fn isBearerTokenChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '-' or c == '~' or c == '+' or c == '/' or c == '=';
}

/// Redacts upstream provider organization IDs (`org_[A-Za-z0-9_-]{4,}`, case-insensitive,
/// word-boundary anchored), common API key prefixes (`sk-`, `AIza`, `gsk_`, `nvapi-`, `hf_`,
/// `gho_`, `ghp_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_`, `csk-`, `xai-`), and `Bearer <token>`
/// values before writing diagnostics to disk or stderr.
pub fn redactSensitive(gpa: Allocator, input: []const u8) ![]u8 {
    const key_prefixes = [_][]const u8{
        "github_pat_",
        "nvapi-",
        "AIza",
        "gsk_",
        "gho_",
        "ghp_",
        "ghu_",
        "ghs_",
        "ghr_",
        "csk-",
        "xai-",
        "sk-",
        "hf_",
    };

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, input.len);

    var i: usize = 0;
    while (i < input.len) {
        const prev_ok = (i == 0) or !isWordChar(input[i - 1]);
        if (prev_ok) {
            // 1. Case-insensitive `org_[A-Za-z0-9_-]{4,}`
            if (i + 4 < input.len and std.ascii.eqlIgnoreCase(input[i .. i + 4], "org_")) {
                var end = i + 4;
                while (end < input.len and isTokenTailChar(input[end])) : (end += 1) {}
                if (end - (i + 4) >= 4) {
                    try out.appendSlice(gpa, "org_redacted");
                    i = end;
                    continue;
                }
            }

            // 2. Case-insensitive `Bearer <token>`
            if (i + 7 < input.len and std.ascii.eqlIgnoreCase(input[i .. i + 6], "bearer") and (input[i + 6] == ' ' or input[i + 6] == '\t')) {
                var tok_st = i + 6;
                while (tok_st < input.len and (input[tok_st] == ' ' or input[tok_st] == '\t')) : (tok_st += 1) {}
                var tok_ed = tok_st;
                while (tok_ed < input.len and isBearerTokenChar(input[tok_ed])) : (tok_ed += 1) {}
                if (tok_ed - tok_st >= 4) {
                    try out.appendSlice(gpa, input[i..tok_st]);
                    try out.appendSlice(gpa, "<redacted>");
                    i = tok_ed;
                    continue;
                }
            }

            // 3. Known provider API key prefixes
            var matched_key = false;
            for (key_prefixes) |pref| {
                if (i + pref.len < input.len and std.mem.startsWith(u8, input[i..], pref)) {
                    var end = i + pref.len;
                    while (end < input.len and isTokenTailChar(input[end])) : (end += 1) {}
                    if (end - (i + pref.len) >= 4) {
                        try out.appendSlice(gpa, "<redacted-key>");
                        i = end;
                        matched_key = true;
                        break;
                    }
                }
            }
            if (matched_key) continue;
        }
        try out.append(gpa, input[i]);
        i += 1;
    }
    return out.toOwnedSlice(gpa);
}

/// Scrubs any exact occurrence of the active `bearer_key` and then runs `redactSensitive`.
pub fn redactSensitiveWithKey(gpa: Allocator, input: []const u8, active_key: []const u8) ![]u8 {
    if (active_key.len >= 6 and std.mem.find(u8, input, active_key) != null) {
        var scrubbed: std.ArrayList(u8) = .empty;
        defer scrubbed.deinit(gpa);
        var pos: usize = 0;
        while (std.mem.findPos(u8, input, pos, active_key)) |hit| {
            try scrubbed.appendSlice(gpa, input[pos..hit]);
            try scrubbed.appendSlice(gpa, "<redacted-key>");
            pos = hit + active_key.len;
        }
        try scrubbed.appendSlice(gpa, input[pos..]);
        return redactSensitive(gpa, scrubbed.items);
    }
    return redactSensitive(gpa, input);
}

/// Backward-compatible alias for `redactSensitive`.
pub fn redactOrgIds(gpa: Allocator, input: []const u8) ![]u8 {
    return redactSensitive(gpa, input);
}

/// Validates `bearer_key` against `curl -K -` directive injection (rejecting control chars,
/// `\r`, `\n`, `"`, and `\`) and dynamically formats the stdin config line. Caller MUST zero
/// and free the returned slice.
pub fn formatCurlAuthConfig(gpa: Allocator, bearer_key: []const u8) ![]u8 {
    if (bearer_key.len == 0) return error.InvalidBearerKey;
    for (bearer_key) |b| {
        if (b < 0x20 or b == 0x7f or b == '"' or b == '\\') {
            return error.InvalidBearerKey;
        }
    }
    return try std.fmt.allocPrint(gpa, "header = \"Authorization: Bearer {s}\"\n", .{bearer_key});
}

fn sha256Hex(data: []const u8, out_hex: *[64]u8) void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
    const hex_chars = "0123456789abcdef";
    for (digest, 0..) |b, idx| {
        out_hex[2 * idx] = hex_chars[b >> 4];
        out_hex[2 * idx + 1] = hex_chars[b & 0x0f];
    }
}

fn appendFilePositional(io: Io, path: []const u8, bytes: []const u8) !void {
    var lf = try Io.Dir.cwd().createFile(io, path, .{ .read = true, .truncate = false });
    defer lf.close(io);
    const st = try lf.stat(io);
    try lf.writePositionalAll(io, bytes, st.size);
}

fn writeFileAtomicTmp(gpa: Allocator, io: Io, path: []const u8, data: []const u8) !void {
    const tmp_p = try std.fmt.allocPrint(gpa, "{s}.tmp", .{path});
    defer gpa.free(tmp_p);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = tmp_p, .data = data });
    Io.Dir.cwd().rename(tmp_p, Io.Dir.cwd(), path, io) catch {
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = data });
        Io.Dir.cwd().deleteFile(io, tmp_p) catch {};
    };
}

fn jsonInt(v: ?std.json.Value) i64 {
    const val = v orelse return 0;
    return switch (val) {
        .integer => |i| i,
        .float => |f| @intFromFloat(@round(f)),
        .number_string => |s| std.fmt.parseInt(i64, s, 10) catch 0,
        .string => |s| std.fmt.parseInt(i64, s, 10) catch 0,
        else => 0,
    };
}

fn jsonFloat(v: ?std.json.Value) f64 {
    const val = v orelse return 0.0;
    return switch (val) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        .number_string => |s| std.fmt.parseFloat(f64, s) catch 0.0,
        .string => |s| std.fmt.parseFloat(f64, s) catch 0.0,
        else => 0.0,
    };
}

fn jsonStr(v: ?std.json.Value, default_s: []const u8) []const u8 {
    const val = v orelse return default_s;
    return switch (val) {
        .string => |s| s,
        else => default_s,
    };
}

fn putJsonStr(a: Allocator, obj: *std.json.ObjectMap, key: []const u8, val: []const u8) !void {
    const k = if (obj.contains(key)) key else try a.dupe(u8, key);
    try obj.put(a, k, .{ .string = try a.dupe(u8, val) });
}

fn putJsonInt(a: Allocator, obj: *std.json.ObjectMap, key: []const u8, val: i64) !void {
    const k = if (obj.contains(key)) key else try a.dupe(u8, key);
    try obj.put(a, k, .{ .integer = val });
}

fn putJsonFloat(a: Allocator, obj: *std.json.ObjectMap, key: []const u8, val: f64) !void {
    const k = if (obj.contains(key)) key else try a.dupe(u8, key);
    try obj.put(a, k, .{ .float = val });
}

fn putJsonBool(a: Allocator, obj: *std.json.ObjectMap, key: []const u8, val: bool) !void {
    const k = if (obj.contains(key)) key else try a.dupe(u8, key);
    try obj.put(a, k, .{ .bool = val });
}

// ---------------- OpenRouter / OpenAI-Compatible Zero-Knowledge Client ----------------

const ChatResponse = struct {
    ok: bool,
    rate_limited: bool = false,
    daily_exhausted: bool = false,
    house_daily_exhausted: bool = false,
    not_found: bool = false,
    content: []u8 = &.{},
    err_msg: []u8 = &.{},
    prompt_tokens: usize = 0,
    completion_tokens: usize = 0,

    pub fn deinit(r: *ChatResponse, gpa: Allocator) void {
        if (r.content.len > 0) gpa.free(r.content);
        if (r.err_msg.len > 0) gpa.free(r.err_msg);
    }
};

pub const MsgPair = struct {
    role: []const u8,
    content: []const u8,
};

fn waitChildWithTimeout(child: *std.process.Child, io: Io, wait_secs: i64) bool {
    if (builtin.os.tag == .windows) {
        const hproc = child.id.?;
        var rel_timeout: std.os.windows.LARGE_INTEGER = -@as(i64, @intCast(@max(5, wait_secs))) * 10_000_000;
        if (std.os.windows.ntdll.NtWaitForSingleObject(hproc, .FALSE, &rel_timeout) == .TIMEOUT) {
            _ = std.os.windows.ntdll.NtTerminateProcess(hproc, .TIMEOUT);
            child.kill(io);
            return false;
        }
        _ = child.wait(io) catch {};
        return true;
    } else {
        const pid = child.id.?;
        const deadline_ms = Io.Clock.awake.now(io).toMilliseconds() + @max(5, wait_secs) * 1000;
        while (true) {
            var status: if (builtin.link_libc) c_int else i32 = 0;
            const rc = std.posix.system.waitpid(pid, &status, std.posix.W.NOHANG);
            switch (std.posix.errno(rc)) {
                .SUCCESS => {
                    if (rc != 0) {
                        child.id = null;
                        return true;
                    }
                },
                .INTR => continue,
                else => break,
            }
            if (Io.Clock.awake.now(io).toMilliseconds() >= deadline_ms) {
                _ = std.posix.system.kill(pid, .KILL);
                child.kill(io);
                return false;
            }
            io.sleep(.fromMilliseconds(20), .awake) catch {};
        }
        _ = child.wait(io) catch {};
        return true;
    }
}

fn callChatCompletion(
    gpa: Allocator,
    io: Io,
    spec: EndpointSpec,
    messages: []const MsgPair,
    temp: f64,
    is_repair: bool,
    req_json_path: []const u8,
    timeout_s: i64,
) !ChatResponse {
    const eff_max_tokens: usize = if (std.mem.eql(u8, spec.provider, "groq"))
        (if (is_repair) @as(usize, 1792) else @as(usize, 3584))
    else
        spec.max_tokens;

    // 1. Serialize public payload to `req_json_path` (no secrets on disk).
    {
        var out: Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        var jw: std.json.Stringify = .{ .writer = &out.writer };
        try jw.beginObject();
        try jw.objectField("model");
        try jw.write(spec.id);
        try jw.objectField("max_tokens");
        try jw.write(eff_max_tokens);
        try jw.objectField("temperature");
        try jw.write(temp);
        try jw.objectField("stream");
        try jw.write(true);
        if (spec.use_or_reasoning) {
            try jw.objectField("reasoning");
            try jw.beginObject();
            try jw.objectField("effort");
            try jw.write("low");
            try jw.endObject();
        } else if (spec.use_reasoning_effort_low) {
            try jw.objectField("reasoning_effort");
            try jw.write("low");
        }
        try jw.objectField("messages");
        try jw.beginArray();
        for (messages) |m| {
            try jw.beginObject();
            try jw.objectField("role");
            try jw.write(m.role);
            try jw.objectField("content");
            try jw.write(m.content);
            try jw.endObject();
        }
        try jw.endArray();
        try jw.endObject();
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = req_json_path, .data = out.written() });
    }
    defer Io.Dir.cwd().deleteFile(io, req_json_path) catch {};

    var tbuf: [16]u8 = undefined;
    const t_str = try std.fmt.bufPrint(&tbuf, "{d}", .{timeout_s});
    const at_file = try std.fmt.allocPrint(gpa, "@{s}", .{req_json_path});
    defer gpa.free(at_file);
    const resp_json_path = try std.fmt.allocPrint(gpa, "{s}.resp", .{req_json_path});
    defer {
        Io.Dir.cwd().deleteFile(io, resp_json_path) catch {};
        gpa.free(resp_json_path);
    }
    const err_log_path = try std.fmt.allocPrint(gpa, "{s}.err", .{req_json_path});
    defer {
        Io.Dir.cwd().deleteFile(io, err_log_path) catch {};
        gpa.free(err_log_path);
    }

    const curl_cfg = formatCurlAuthConfig(gpa, spec.bearer_key) catch {
        return .{ .ok = false, .err_msg = try gpa.dupe(u8, "invalid bearer key characters") };
    };
    defer {
        @memset(curl_cfg, 0);
        gpa.free(curl_cfg);
    }

    var err_f = try Io.Dir.cwd().createFile(io, err_log_path, .{ .truncate = true });
    var child = std.process.spawn(io, .{
        .argv = &.{
            curl_exe,
            "-sS",
            "--max-time",
            t_str,
            "-o",
            resp_json_path,
            "-K",
            "-",
            "-H",
            "Content-Type: application/json",
            "-H",
            "HTTP-Referer: https://github.com/zig-olympics",
            "-H",
            "X-Title: Zig Olympics Benchmark",
            "--data-binary",
            at_file,
            spec.endpoint_url,
        },
        .stdin = .pipe,
        .stdout = .ignore,
        .stderr = .{ .file = err_f },
        .create_no_window = true,
    }) catch |e| {
        err_f.close(io);
        return e;
    };
    err_f.close(io);
    defer child.kill(io);

    if (child.stdin) |stdin_f| {
        stdin_f.writeStreamingAll(io, curl_cfg) catch {};
        stdin_f.close(io);
        child.stdin = null;
    }

    if (!waitChildWithTimeout(&child, io, timeout_s + 10)) {
        return .{ .ok = false, .rate_limited = true, .err_msg = try gpa.dupe(u8, "HTTP kernel wait timeout") };
    }

    const raw_out = Io.Dir.cwd().readFileAlloc(io, resp_json_path, gpa, .limited(32 * 1024 * 1024)) catch try gpa.dupe(u8, "");
    defer gpa.free(raw_out);
    const raw_err = Io.Dir.cwd().readFileAlloc(io, err_log_path, gpa, .limited(64 * 1024)) catch try gpa.dupe(u8, "");
    defer gpa.free(raw_err);

    const trimmed_raw = std.mem.trim(u8, raw_out, " \t\r\n");
    if (trimmed_raw.len == 0) {
        const msg = if (raw_err.len > 0) raw_err[0..@min(200, raw_err.len)] else "empty/keepalive timeout";
        return .{ .ok = false, .rate_limited = true, .err_msg = try redactSensitiveWithKey(gpa, msg, spec.bearer_key) };
    }

    // Handle SSE (`stream: true`) responses starting with `:` or `data:`.
    if (std.mem.startsWith(u8, trimmed_raw, ":") or std.mem.startsWith(u8, trimmed_raw, "data:")) {
        var content_acc: std.ArrayList(u8) = .empty;
        errdefer content_acc.deinit(gpa);
        var p_toks_sse: usize = 0;
        var c_toks_sse: usize = 0;
        var sse_err_msg: ?[]u8 = null;
        var sse_rl = false;
        var sse_daily = false;
        var sse_house_daily = false;
        var sse_404 = false;

        var lit = std.mem.splitScalar(u8, trimmed_raw, '\n');
        while (lit.next()) |raw_ln| {
            const ln = std.mem.trim(u8, raw_ln, " \t\r");
            if (!std.mem.startsWith(u8, ln, "data:")) continue;
            const payload = std.mem.trimStart(u8, ln[5..], " \t");
            if (payload.len == 0 or std.mem.eql(u8, payload, "[DONE]")) continue;
            var cparsed = std.json.parseFromSlice(std.json.Value, gpa, payload, .{}) catch continue;
            defer cparsed.deinit();
            if (cparsed.value != .object) continue;
            const cobj = cparsed.value.object;

            if (cobj.get("error")) |ev| {
                var code: i64 = 0;
                var ms: []const u8 = "stream error";
                if (ev == .object) {
                    code = jsonInt(ev.object.get("code"));
                    ms = jsonStr(ev.object.get("message"), ms);
                } else if (ev == .string) {
                    ms = ev.string;
                }
                sse_daily = std.mem.eql(u8, spec.provider, "openrouter") and
                    ((std.mem.find(u8, ms, "free-models-per-day") != null) or (std.mem.find(u8, ms, "per-day") != null and code == 429));
                sse_house_daily = !sse_daily and (std.mem.find(u8, ms, "tokens per day") != null or
                    std.mem.find(u8, ms, "requests per day") != null or
                    std.mem.find(u8, ms, "PerDay") != null or
                    std.mem.find(u8, ms, "check your plan and billing") != null);
                sse_rl = (code == 429 or code == 502 or code == 503 or code == 504 or std.mem.find(u8, ms, "rate") != null or std.mem.find(u8, ms, "Rate limit") != null or std.mem.find(u8, ms, "quota") != null or std.mem.find(u8, ms, "temporarily") != null);
                sse_404 = (code == 404 or std.mem.find(u8, ms, "No endpoints found") != null or std.mem.find(u8, ms, "no longer available") != null);
                if (sse_err_msg == null) sse_err_msg = redactSensitiveWithKey(gpa, ms[0..@min(240, ms.len)], spec.bearer_key) catch null;
                break;
            }
            if (cobj.get("usage")) |uv| {
                if (uv == .object) {
                    p_toks_sse = @intCast(@max(0, jsonInt(uv.object.get("prompt_tokens"))));
                    c_toks_sse = @intCast(@max(0, jsonInt(uv.object.get("completion_tokens"))));
                }
            }
            if (cobj.get("choices")) |chv| {
                if (chv == .array and chv.array.items.len > 0) {
                    const c0 = chv.array.items[0];
                    if (c0 == .object) {
                        if (c0.object.get("delta")) |dv| {
                            if (dv == .object) {
                                const dc = jsonStr(dv.object.get("content"), "");
                                if (dc.len > 0) try content_acc.appendSlice(gpa, dc);
                            }
                        }
                    }
                }
            }
        }

        if (sse_err_msg) |em| {
            content_acc.deinit(gpa);
            return .{ .ok = false, .rate_limited = sse_rl, .daily_exhausted = sse_daily, .house_daily_exhausted = sse_house_daily, .not_found = sse_404, .err_msg = em };
        }
        if (content_acc.items.len > 0) {
            return .{
                .ok = true,
                .content = try content_acc.toOwnedSlice(gpa),
                .prompt_tokens = p_toks_sse,
                .completion_tokens = if (c_toks_sse > 0) c_toks_sse else content_acc.items.len / 3,
            };
        }
        content_acc.deinit(gpa);
        return .{ .ok = false, .rate_limited = true, .err_msg = try gpa.dupe(u8, "SSE stream ended with 0 content bytes") };
    }

    var parsed = std.json.parseFromSlice(std.json.Value, gpa, trimmed_raw, .{}) catch {
        return .{ .ok = false, .rate_limited = true, .err_msg = try redactSensitiveWithKey(gpa, trimmed_raw[0..@min(200, trimmed_raw.len)], spec.bearer_key) };
    };
    defer parsed.deinit();

    const root = if (parsed.value == .object)
        parsed.value.object
    else if (parsed.value == .array and parsed.value.array.items.len > 0 and parsed.value.array.items[0] == .object)
        parsed.value.array.items[0].object
    else {
        return .{ .ok = false, .rate_limited = true, .err_msg = try gpa.dupe(u8, "non-object JSON response") };
    };

    if (root.get("error")) |err_v| {
        var code: i64 = 0;
        var msg_s: []const u8 = "provider error";
        if (err_v == .object) {
            code = jsonInt(err_v.object.get("code"));
            msg_s = jsonStr(err_v.object.get("message"), msg_s);
            if (err_v.object.get("metadata")) |md| {
                if (md == .object) {
                    const raw_m = jsonStr(md.object.get("raw"), "");
                    if (raw_m.len > 0) msg_s = raw_m;
                }
            }
        } else if (err_v == .string) {
            msg_s = err_v.string;
        }
        const daily_ex = std.mem.eql(u8, spec.provider, "openrouter") and
            ((std.mem.find(u8, msg_s, "free-models-per-day") != null) or (std.mem.find(u8, msg_s, "per-day") != null and code == 429));
        const house_daily_ex = !daily_ex and (std.mem.find(u8, msg_s, "tokens per day") != null or
            std.mem.find(u8, msg_s, "requests per day") != null or
            std.mem.find(u8, msg_s, "PerDay") != null or
            std.mem.find(u8, msg_s, "check your plan and billing") != null);
        const is_rl = (code == 429 or code == 502 or code == 503 or code == 504 or
            std.mem.find(u8, msg_s, "rate") != null or
            std.mem.find(u8, msg_s, "Rate limit") != null or
            std.mem.find(u8, msg_s, "quota") != null or
            std.mem.find(u8, msg_s, "high demand") != null or
            std.mem.find(u8, msg_s, "temporarily") != null);
        const is_404 = (code == 404 or std.mem.find(u8, msg_s, "No endpoints found") != null or std.mem.find(u8, msg_s, "not found") != null);
        return .{
            .ok = false,
            .rate_limited = is_rl,
            .daily_exhausted = daily_ex,
            .house_daily_exhausted = house_daily_ex,
            .not_found = is_404,
            .err_msg = try redactSensitiveWithKey(gpa, msg_s[0..@min(240, msg_s.len)], spec.bearer_key),
        };
    }

    var p_toks: usize = 0;
    var c_toks: usize = 0;
    if (root.get("usage")) |u_v| {
        if (u_v == .object) {
            p_toks = @intCast(@max(0, jsonInt(u_v.object.get("prompt_tokens"))));
            c_toks = @intCast(@max(0, jsonInt(u_v.object.get("completion_tokens"))));
        }
    }

    if (root.get("choices")) |ch_v| {
        if (ch_v == .array and ch_v.array.items.len > 0) {
            const c0 = ch_v.array.items[0];
            if (c0 == .object) {
                if (c0.object.get("message")) |m_v| {
                    if (m_v == .object) {
                        const content_s = jsonStr(m_v.object.get("content"), "");
                        return .{
                            .ok = true,
                            .content = try gpa.dupe(u8, content_s),
                            .prompt_tokens = p_toks,
                            .completion_tokens = c_toks,
                        };
                    }
                }
            }
        }
    }

    return .{ .ok = false, .err_msg = try gpa.dupe(u8, "missing choices[0].message.content") };
}

// ---------------- Zig Code Fence Extraction & Header Parsing ----------------

pub fn extractZigCode(gpa: Allocator, resp: []const u8) !?[]u8 {
    var best: []const u8 = "";
    var pos: usize = 0;
    while (std.mem.findPos(u8, resp, pos, "```")) |fence_st| {
        const line_end = std.mem.findScalarPos(u8, resp, fence_st + 3, '\n') orelse break;
        const body_st = line_end + 1;
        if (std.mem.findPos(u8, resp, body_st, "```")) |fence_ed| {
            const candidate = std.mem.trim(u8, resp[body_st..fence_ed], " \t\r\n");
            if (candidate.len > best.len and (std.mem.find(u8, candidate, "const ") != null or std.mem.find(u8, candidate, "pub fn") != null or std.mem.find(u8, candidate, "test ") != null)) {
                best = candidate;
            }
            pos = fence_ed + 3;
        } else {
            break;
        }
    }
    if (best.len >= 200) {
        var out = try gpa.alloc(u8, best.len + 1);
        @memcpy(out[0..best.len], best);
        out[best.len] = '\n';
        return out;
    }

    const trimmed = std.mem.trim(u8, resp, " \t\r\n");
    if (trimmed.len >= 500 and (std.mem.startsWith(u8, trimmed, "//!") or std.mem.startsWith(u8, trimmed, "//") or std.mem.startsWith(u8, trimmed, "const std"))) {
        var out = try gpa.alloc(u8, trimmed.len + 1);
        @memcpy(out[0..trimmed.len], trimmed);
        out[trimmed.len] = '\n';
        return out;
    }
    return null;
}

pub fn parseTopicHeader(code: []const u8) ?struct { area: []const u8, title: []const u8 } {
    var it = std.mem.splitScalar(u8, code, '\n');
    var line_idx: usize = 0;
    while (it.next()) |ln| : (line_idx += 1) {
        if (line_idx >= 10) break;
        const tr = std.mem.trim(u8, ln, " \t\r");
        if (!std.mem.startsWith(u8, tr, "//")) continue;
        if (std.mem.find(u8, tr, "TOPIC:")) |ti| {
            const after = std.mem.trimStart(u8, tr[ti + 6 ..], " \t");
            if (after.len > 2 and after[0] == '[') {
                if (std.mem.findScalarPos(u8, after, 1, ']')) |br_ed| {
                    const area = std.mem.trim(u8, after[1..br_ed], " \t");
                    const title = std.mem.trim(u8, after[br_ed + 1 ..], " \t\r");
                    if (area.len > 0 and title.len > 0) {
                        return .{ .area = area, .title = title };
                    }
                }
            }
        }
    }
    return null;
}

// ---------------- Pure-Zig Board Generator (`public/board.md`) ----------------

pub fn generateBoardMd(
    gpa: Allocator,
    io: Io,
    state_root: std.json.Value,
    topics: []const TopicCard,
    stadium_dir: []const u8,
    pub_dir: []const u8,
    running_by_house: ?*const std.StringHashMapUnmanaged(usize),
) !void {
    const root_obj = state_root.object;
    const now_s = Io.Clock.real.now(io).toSeconds();
    const now_f: f64 = @floatFromInt(now_s);
    const start_f = blk: {
        const sf = jsonFloat(root_obj.get("start"));
        break :blk if (sf > 0) sf else now_f - 3600.0;
    };
    const elapsed_h = @max(0.001, (now_f - start_f) / 3600.0);

    var tot_pass: i64 = 0;
    var tot_fail: i64 = 0;
    var tot_cut: i64 = 0;
    var tot_tok: f64 = 0.0;
    var tot_secs: f64 = 0.0;
    var tot_in: f64 = 0.0;
    var tot_out: f64 = 0.0;

    const AthRow = struct {
        pts: f64,
        name: []const u8,
        aid: []const u8,
        house_label: []const u8,
        pass: i64,
        fail: i64,
        cut: i64,
        tokens: i64,
        flags: i64,
    };
    var ath_rows: std.ArrayList(AthRow) = .empty;
    defer ath_rows.deinit(gpa);

    const houses_obj = if (root_obj.get("houses")) |hv| (if (hv == .object) hv.object else std.json.ObjectMap.empty) else std.json.ObjectMap.empty;

    if (root_obj.get("athletes")) |av| {
        if (av == .object) {
            var ait = av.object.iterator();
            while (ait.next()) |entry| {
                const aid = entry.key_ptr.*;
                if (entry.value_ptr.* != .object) continue;
                const ao = entry.value_ptr.*.object;
                const pts = jsonFloat(ao.get("points"));
                const nm = jsonStr(ao.get("name"), aid);
                const flags = jsonInt(ao.get("flags"));
                const mid_cur = blk: {
                    const lm = jsonStr(ao.get("last_model"), "");
                    break :blk if (lm.len > 0) lm else jsonStr(ao.get("home_model"), "");
                };
                var h_lbl: []const u8 = mid_cur;
                if (houses_obj.get(mid_cur)) |hmv| {
                    if (hmv == .object) h_lbl = jsonStr(hmv.object.get("house"), mid_cur);
                }

                var p: i64 = 0;
                var f: i64 = 0;
                var c_cut: i64 = 0;
                var tk: f64 = 0.0;
                if (ao.get("lane")) |lv| {
                    if (lv == .object) {
                        if (lv.object.get("create")) |cv| {
                            if (cv == .object) {
                                p = jsonInt(cv.object.get("pass"));
                                f = jsonInt(cv.object.get("fail"));
                                c_cut = jsonInt(cv.object.get("cut"));
                                tk = jsonFloat(cv.object.get("tokens"));
                                tot_secs += jsonFloat(cv.object.get("secs"));
                                tot_in += jsonFloat(cv.object.get("llm_in"));
                                tot_out += jsonFloat(cv.object.get("llm_out"));
                            }
                        }
                    }
                }
                tot_pass += p;
                tot_fail += f;
                tot_cut += c_cut;
                tot_tok += tk;

                try ath_rows.append(gpa, .{
                    .pts = pts,
                    .name = nm,
                    .aid = aid,
                    .house_label = h_lbl,
                    .pass = p,
                    .fail = f,
                    .cut = c_cut,
                    .tokens = @intFromFloat(@round(tk)),
                    .flags = flags,
                });
            }
        }
    }

    std.mem.sort(AthRow, ath_rows.items, {}, struct {
        fn gt(_: void, a: AthRow, b: AthRow) bool {
            if (a.pts != b.pts) return a.pts > b.pts;
            return std.mem.lessThan(u8, a.aid, b.aid);
        }
    }.gt);

    const HouseRow = struct {
        tokens: f64,
        pass: i64,
        fail: i64,
        cut: i64,
        mut_sum: f64,
        hid: []const u8,
        house: []const u8,
        provider: []const u8,
        variant: []const u8,
        retired: bool,
        cooldown_until: f64,
    };
    var h_rows: std.ArrayList(HouseRow) = .empty;
    defer h_rows.deinit(gpa);

    {
        var hit = houses_obj.iterator();
        while (hit.next()) |entry| {
            const hid = entry.key_ptr.*;
            if (entry.value_ptr.* != .object) continue;
            const ho = entry.value_ptr.*.object;
            try h_rows.append(gpa, .{
                .tokens = jsonFloat(ho.get("tokens")),
                .pass = jsonInt(ho.get("pass")),
                .fail = jsonInt(ho.get("fail")),
                .cut = jsonInt(ho.get("cut")),
                .mut_sum = jsonFloat(ho.get("mut_sum")),
                .hid = hid,
                .house = jsonStr(ho.get("house"), hid),
                .provider = jsonStr(ho.get("provider"), "provider"),
                .variant = jsonStr(ho.get("variant"), "default"),
                .retired = if (ho.get("retired")) |rv| (rv == .bool and rv.bool) else false,
                .cooldown_until = jsonFloat(ho.get("cooldown_until")),
            });
        }
    }

    std.mem.sort(HouseRow, h_rows.items, {}, struct {
        fn gt(_: void, a: HouseRow, b: HouseRow) bool {
            if (a.tokens != b.tokens) return a.tokens > b.tokens;
            if (a.pass != b.pass) return a.pass > b.pass;
            return std.mem.lessThan(u8, a.hid, b.hid);
        }
    }.gt);

    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const w = &out.writer;

    var ts_buf: [32]u8 = undefined;
    const iso_now = formatIsoUtc(&ts_buf, now_s);

    try w.print("# Zig Olympics — Multi-Provider Benchmark Forge (Pure Zig 0.17.0)\n", .{});
    try w.print("updated {s}  |  elapsed {d:.2} hours  |  active roster: {d} athletes across {d} Houses  |  engine: `forge` (Zig 0.17.0)\n\n", .{
        iso_now,
        elapsed_h,
        ath_rows.items.len,
        h_rows.items.len,
    });

    try w.writeAll("## Arena Totals\n");
    try w.writeAll("| lane | passes | fails | cut-offs | pass rate | verified tokens | tokens / athlete-hr | wall tokens/hr | LLM tok in / out per verified tok |\n");
    try w.writeAll("|---|---|---|---|---|---|---|---|---|\n");
    const tried = tot_pass + tot_fail;
    if (tried > 0) {
        const pr = 100.0 * @as(f64, @floatFromInt(tot_pass)) / @as(f64, @floatFromInt(tried));
        const ah = tot_secs / 3600.0;
        const tok_ah = if (ah > 0.0) tot_tok / ah else 0.0;
        const wall_h = tot_tok / elapsed_h;
        const in_per = if (tot_tok > 0.0) tot_in / tot_tok else 0.0;
        const out_per = if (tot_tok > 0.0) tot_out / tot_tok else 0.0;
        try w.print("| create | {d} | {d} | {d} | {d:.1}% | {d} | {d:.0} | {d:.0} | {d:.0} / {d:.1} |\n", .{
            tot_pass,
            tot_fail,
            tot_cut,
            pr,
            @as(i64, @intFromFloat(@round(tot_tok))),
            tok_ah,
            wall_h,
            in_per,
            out_per,
        });
    } else {
        try w.print("| create | 0 | 0 | {d} | - | 0 | - | - | - |\n", .{tot_cut});
    }

    try w.print("\n## {d}-House Multi-Provider Constructors' Championship\n", .{h_rows.items.len});
    try w.writeAll("| # | House | Model ID | Variant | Active | Passes | Fails | Cuts | Pass % | Mean Mut | Verified Tokens | Avg Tok/Pass | Status |\n");
    try w.writeAll("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");

    for (h_rows.items, 1..) |hr, rank| {
        const ht = hr.pass + hr.fail;
        var p_buf: [24]u8 = undefined;
        const p_str = if (ht > 0)
            (std.fmt.bufPrint(&p_buf, "{d:.1}%", .{100.0 * @as(f64, @floatFromInt(hr.pass)) / @as(f64, @floatFromInt(ht))}) catch "-")
        else
            "-";

        var m_buf: [24]u8 = undefined;
        const m_str = if (hr.pass > 0)
            (std.fmt.bufPrint(&m_buf, "{d:.2}", .{hr.mut_sum / @as(f64, @floatFromInt(hr.pass))}) catch "-")
        else
            "-";

        var avg_buf: [24]u8 = undefined;
        const avg_str = if (hr.pass > 0)
            (std.fmt.bufPrint(&avg_buf, "{d}", .{@as(i64, @intFromFloat(@round(hr.tokens / @as(f64, @floatFromInt(hr.pass)))))}) catch "-")
        else
            "-";

        var st_buf: [48]u8 = undefined;
        const st_str = if (hr.retired)
            "RETIRED"
        else if (hr.cooldown_until > now_f)
            (std.fmt.bufPrint(&st_buf, "COOLDOWN ({d}s)", .{@as(i64, @intFromFloat(hr.cooldown_until - now_f))}) catch "COOLDOWN")
        else
            "ONLINE";

        const act = if (running_by_house) |rbh| (rbh.get(hr.hid) orelse 0) else 0;
        try w.print("| {d} | **{s}** | `{s}/{s}` | `{s}` | {d} | {d} | {d} | {d} | {s} | {s} | **{d}** | {s} | {s} |\n", .{
            rank,
            hr.house,
            hr.provider,
            hr.hid,
            hr.variant,
            act,
            hr.pass,
            hr.fail,
            hr.cut,
            p_str,
            m_str,
            @as(i64, @intFromFloat(@round(hr.tokens))),
            avg_str,
            st_str,
        });
    }

    try w.writeAll("\n## Individual Athlete Standings (Top 60)\n");
    try w.writeAll("| # | Athlete | ID | House | Passes | Fails | Cuts | Verified Tokens | Flags |\n");
    try w.writeAll("|---|---|---|---|---|---|---|---|---|\n");
    for (ath_rows.items[0..@min(60, ath_rows.items.len)], 1..) |ar, idx| {
        try w.print("| {d} | {s} | {s} | {s} | {d} | {d} | {d} | {d} | {d} |\n", .{
            idx,
            ar.name,
            ar.aid,
            ar.house_label,
            ar.pass,
            ar.fail,
            ar.cut,
            ar.tokens,
            ar.flags,
        });
    }

    var passes_done: usize = 0;
    var in_flight: usize = 0;
    const topics_obj = if (root_obj.get("topics")) |tv| (if (tv == .object) tv.object else std.json.ObjectMap.empty) else std.json.ObjectMap.empty;
    {
        var tit = topics_obj.iterator();
        while (tit.next()) |entry| {
            if (entry.value_ptr.* != .object) continue;
            const to = entry.value_ptr.*.object;
            if (to.get("passed")) |pv| {
                if (pv == .array) passes_done += pv.array.items.len;
            }
            if (to.get("owner") != null or to.get("pending") != null) in_flight += 1;
        }
    }
    var open_cards_all: usize = 0;
    var open_slots_all: usize = 0;
    for (topics) |tp| {
        var passes: usize = 0;
        var fails_sum: i64 = 0;
        var retired_card = false;
        if (topics_obj.get(tp.id)) |tsv| {
            if (tsv == .object) {
                if (tsv.object.get("retired")) |rv| {
                    if (rv == .bool and rv.bool) retired_card = true;
                }
                if (tsv.object.get("passed")) |pv| {
                    if (pv == .array) passes += pv.array.items.len;
                }
                if (tsv.object.get("fails")) |fv| {
                    if (fv == .object) {
                        for (fv.object.values()) |fval| fails_sum += jsonInt(fval);
                    }
                }
            }
        }
        if (!retired_card and fails_sum < 4 and passes < 3) {
            open_cards_all += 1;
            open_slots_all += (3 - passes);
        }
    }

    try w.print("\nCards: {d} total ({d} slots; {d} passes; {d} open cards / {d} open slots; {d} in-flight/grading).\n\nRecent:\n", .{
        topics.len,
        topics.len * 3,
        passes_done,
        open_cards_all,
        open_slots_all,
        in_flight,
    });

    const ledger_p = try std.fmt.allocPrint(gpa, "{s}/ledger.jsonl", .{stadium_dir});
    defer gpa.free(ledger_p);
    if (Io.Dir.cwd().readFileAlloc(io, ledger_p, gpa, .limited(16 * 1024 * 1024))) |lraw| {
        defer gpa.free(lraw);
        var lines_list: std.ArrayList([]const u8) = .empty;
        defer lines_list.deinit(gpa);
        var lit = std.mem.splitScalar(u8, lraw, '\n');
        while (lit.next()) |ln| {
            const tr = std.mem.trim(u8, ln, " \t\r");
            if (tr.len > 2) try lines_list.append(gpa, tr);
        }
        const st_l = if (lines_list.items.len > 25) lines_list.items.len - 25 else 0;
        for (lines_list.items[st_l..]) |ln| {
            if (std.json.parseFromSlice(std.json.Value, gpa, ln, .{})) |lp| {
                defer lp.deinit();
                if (lp.value == .object) {
                    const lo = lp.value.object;
                    const t_full = jsonStr(lo.get("t"), "");
                    const t_short = if (t_full.len >= 19) t_full[11..19] else t_full;
                    const raw_det = jsonStr(lo.get("detail"), "");
                    const safe_det = redactSensitive(gpa, raw_det) catch raw_det;
                    defer if (safe_det.ptr != raw_det.ptr) gpa.free(safe_det);
                    try w.print("- {s} [{s}] {s} ({s}) {s} {s} {s}\n", .{
                        t_short,
                        jsonStr(lo.get("house"), ""),
                        jsonStr(lo.get("name"), ""),
                        jsonStr(lo.get("ath"), ""),
                        jsonStr(lo.get("ev"), ""),
                        jsonStr(lo.get("task"), ""),
                        safe_det,
                    });
                }
            } else |_| {}
        }
    } else |_| {}

    Io.Dir.cwd().createDirPath(io, pub_dir) catch {};
    const board_p = try std.fmt.allocPrint(gpa, "{s}/board.md", .{pub_dir});
    defer gpa.free(board_p);
    try writeFileAtomicTmp(gpa, io, board_p, out.written());
}

// ---------------- Pure-Zig Ingot & Slag Exporter (`forge export`) ----------------

fn classifyFail(why: []const u8) []const u8 {
    if (std.mem.find(u8, why, "compile or tests failed") != null or
        std.mem.find(u8, why, "not formatted") != null or
        std.mem.find(u8, why, "syntax/format error") != null or
        std.mem.find(u8, why, "timed out") != null)
    {
        return "non_compiling_or_test_fail";
    }
    if (std.mem.find(u8, why, "copied:") != null or
        std.mem.find(u8, why, "derivative:") != null or
        std.mem.find(u8, why, "near-duplicate") != null)
    {
        return "originality_fail";
    }
    if (std.mem.find(u8, why, "mutation score") != null or
        std.mem.find(u8, why, "too few tests") != null or
        std.mem.find(u8, why, "too few assertions") != null or
        std.mem.find(u8, why, "too few valid mutants") != null)
    {
        return "weak_tests_or_mutation_fail";
    }
    return "gate_fail";
}

pub fn runExportAll(gpa: Allocator, io: Io, stadium_dir: []const u8, export_dir: []const u8, topics: []const TopicCard) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const ingot_dir = try std.fmt.allocPrint(a, "{s}/ingot", .{export_dir});
    const ingot_files = try std.fmt.allocPrint(a, "{s}/ingot/files", .{export_dir});
    const slag_dir = try std.fmt.allocPrint(a, "{s}/slag", .{export_dir});
    const slag_files = try std.fmt.allocPrint(a, "{s}/slag/files", .{export_dir});
    for ([_][]const u8{ export_dir, ingot_dir, ingot_files, slag_dir, slag_files }) |d| {
        Io.Dir.cwd().createDirPath(io, d) catch {};
    }

    var card_map: std.StringHashMapUnmanaged(TopicCard) = .empty;
    for (topics) |tp| try card_map.put(a, tp.id, tp);

    const verdicts_dir_p = try std.fmt.allocPrint(a, "{s}/verdicts", .{stadium_dir});
    var vd = Io.Dir.cwd().openDir(io, verdicts_dir_p, .{ .iterate = true }) catch return;
    defer vd.close(io);

    const VRec = struct {
        ts: []const u8,
        obj: std.json.ObjectMap,
    };
    var vlist: std.ArrayList(VRec) = .empty;
    var vit = vd.iterate();
    while (try vit.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".json")) continue;
        const fp = try std.fmt.allocPrint(a, "{s}/{s}", .{ verdicts_dir_p, entry.name });
        const raw = Io.Dir.cwd().readFileAlloc(io, fp, a, .limited(4 * 1024 * 1024)) catch continue;
        const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch continue;
        if (parsed != .object) continue;
        try vlist.append(a, .{ .ts = jsonStr(parsed.object.get("t"), ""), .obj = parsed.object });
    }
    std.mem.sort(VRec, vlist.items, {}, struct {
        fn lt(_: void, x: VRec, y: VRec) bool {
            return std.mem.lessThan(u8, x.ts, y.ts);
        }
    }.lt);

    var pass_map: std.StringArrayHashMapUnmanaged(std.json.ObjectMap) = .empty;
    var fail_map: std.StringArrayHashMapUnmanaged(std.json.ObjectMap) = .empty;

    for (vlist.items) |vr| {
        const tid = jsonStr(vr.obj.get("task"), "");
        const ath = jsonStr(vr.obj.get("ath"), "");
        const sha = jsonStr(vr.obj.get("sha256"), "");
        if (tid.len == 0 or ath.len == 0 or sha.len < 12) continue;
        const key = try std.fmt.allocPrint(a, "{s}|{s}|{s}", .{ tid, ath, sha });
        if (std.mem.eql(u8, jsonStr(vr.obj.get("verdict"), ""), "pass")) {
            try pass_map.put(a, key, vr.obj);
        } else {
            try fail_map.put(a, key, vr.obj);
        }
    }

    var seen_sha: std.StringHashMapUnmanaged(void) = .empty;
    var created_out: Io.Writer.Allocating = .init(a);
    var ingot_out: Io.Writer.Allocating = .init(a);
    var nc_pass: usize = 0;
    var ingot_unique_files: usize = 0;
    var ingot_verified_tokens: usize = 0;

    for (pass_map.values()) |v| {
        const tid = jsonStr(v.get("task"), "");
        const ath = jsonStr(v.get("ath"), "");
        const sha = jsonStr(v.get("sha256"), "");
        const sub_d_p = try std.fmt.allocPrint(a, "{s}/created/{s}/{s}_{s}", .{ stadium_dir, tid, ath, sha[0..12] });
        var sub_d = Io.Dir.cwd().openDir(io, sub_d_p, .{ .iterate = true }) catch continue;
        defer sub_d.close(io);

        var fnames: std.ArrayList([]const u8) = .empty;
        var sit = sub_d.iterate();
        while (try sit.next(io)) |e| {
            if (e.kind == .file and std.mem.endsWith(u8, e.name, ".zig")) {
                try fnames.append(a, try a.dupe(u8, e.name));
            }
        }
        if (fnames.items.len == 0) continue;
        std.mem.sort([]const u8, fnames.items, {}, struct {
            fn lt(_: void, x: []const u8, y: []const u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lt);

        var area: []const u8 = "";
        var title: []const u8 = "";
        if (card_map.get(tid)) |c| {
            area = c.area;
            title = c.title;
        }
        if (v.get("card")) |cv| {
            if (cv == .object) {
                area = jsonStr(cv.object.get("area"), area);
                title = jsonStr(cv.object.get("title"), title);
            }
        }

        const FPair = struct { name: []const u8, txt: []const u8 };
        var fpairs: std.ArrayList(FPair) = .empty;
        for (fnames.items) |fnm| {
            const fp = try std.fmt.allocPrint(a, "{s}/{s}", .{ sub_d_p, fnm });
            const txt = Io.Dir.cwd().readFileAlloc(io, fp, a, .limited(2 * 1024 * 1024)) catch continue;
            if (std.mem.eql(u8, fnm, "main.zig")) {
                if (parseTopicHeader(txt)) |th| {
                    area = th.area;
                    title = th.title;
                }
            }
            try fpairs.append(a, .{ .name = fnm, .txt = txt });
        }

        {
            var jw: std.json.Stringify = .{ .writer = &created_out.writer };
            try jw.beginObject();
            try jw.objectField("lane");
            try jw.write("create");
            try jw.objectField("pool");
            try jw.write("ingot");
            try jw.objectField("task");
            try jw.write(tid);
            try jw.objectField("area");
            try jw.write(area);
            try jw.objectField("title");
            try jw.write(title);
            try jw.objectField("athlete");
            try jw.write(jsonStr(v.get("name"), ath));
            try jw.objectField("ath_id");
            try jw.write(ath);
            try jw.objectField("house");
            try jw.write(jsonStr(v.get("house"), ""));
            try jw.objectField("model");
            try jw.write(jsonStr(v.get("model"), ""));
            try jw.objectField("provider");
            try jw.write(jsonStr(v.get("provider"), ""));
            try jw.objectField("graded_at");
            try jw.write(jsonStr(v.get("t"), ""));
            try jw.objectField("zig");
            try jw.write("0.17");
            try jw.objectField("tests");
            try jw.write(jsonInt(v.get("tests")));
            try jw.objectField("asserts");
            try jw.write(jsonInt(v.get("asserts")));
            try jw.objectField("mutation");
            try jw.write(jsonFloat(v.get("mutation")));
            try jw.objectField("tokens");
            try jw.write(jsonInt(v.get("tokens")));
            try jw.objectField("corpus_overlap");
            try jw.write(jsonFloat(v.get("corpus_overlap")));
            try jw.objectField("sha256");
            try jw.write(sha);
            try jw.objectField("files");
            try jw.beginObject();
            for (fpairs.items) |fp| {
                try jw.objectField(fp.name);
                try jw.write(fp.txt);
            }
            try jw.endObject();
            try jw.endObject();
            try created_out.writer.writeByte('\n');
        }
        nc_pass += 1;

        for (fpairs.items) |fp| {
            var h_hex: [64]u8 = undefined;
            sha256Hex(fp.txt, &h_hex);
            const h_dup = try a.dupe(u8, &h_hex);
            if (!seen_sha.contains(h_dup)) {
                try seen_sha.put(a, h_dup, {});
                const dst_f = try std.fmt.allocPrint(a, "{s}/{s}_{s}_{s}_{s}", .{ ingot_files, tid, ath, h_dup[0..10], fp.name });
                Io.Dir.cwd().writeFile(io, .{ .sub_path = dst_f, .data = fp.txt }) catch {};

                const file_toks: usize = @max(1, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(fp.txt.len)) / grader.BPT))));
                ingot_unique_files += 1;
                ingot_verified_tokens += file_toks;

                const rel_path = try std.fmt.allocPrint(a, "created/{s}/{s}_{s}/{s}", .{ tid, ath, sha[0..12], fp.name });
                var jw: std.json.Stringify = .{ .writer = &ingot_out.writer };
                try jw.beginObject();
                try jw.objectField("text");
                try jw.write(fp.txt);
                try jw.objectField("sha256");
                try jw.write(h_dup);
                try jw.objectField("pool");
                try jw.write("ingot");
                try jw.objectField("source");
                try jw.write("olympics_created");
                try jw.objectField("repo");
                try jw.write("zig-olympics/ingot");
                try jw.objectField("path");
                try jw.write(rel_path);
                try jw.objectField("area");
                try jw.write(area);
                try jw.objectField("title");
                try jw.write(title);
                try jw.objectField("task");
                try jw.write(tid);
                try jw.objectField("athlete");
                try jw.write(jsonStr(v.get("name"), ath));
                try jw.objectField("ath_id");
                try jw.write(ath);
                try jw.objectField("house");
                try jw.write(jsonStr(v.get("house"), ""));
                try jw.objectField("model");
                try jw.write(jsonStr(v.get("model"), ""));
                try jw.objectField("provider");
                try jw.write(jsonStr(v.get("provider"), ""));
                try jw.objectField("zig");
                try jw.write("0.17");
                try jw.objectField("tests");
                try jw.write(jsonInt(v.get("tests")));
                try jw.objectField("asserts");
                try jw.write(jsonInt(v.get("asserts")));
                try jw.objectField("mutation");
                try jw.write(jsonFloat(v.get("mutation")));
                try jw.objectField("tokens");
                try jw.write(file_toks);
                try jw.objectField("package_tokens");
                try jw.write(jsonInt(v.get("tokens")));
                try jw.objectField("corpus_overlap");
                try jw.write(jsonFloat(v.get("corpus_overlap")));
                try jw.objectField("graded_at");
                try jw.write(jsonStr(v.get("t"), ""));
                try jw.endObject();
                try ingot_out.writer.writeByte('\n');
            }
        }
    }

    try writeFileAtomicTmp(a, io, try std.fmt.allocPrint(a, "{s}/created.jsonl", .{export_dir}), created_out.written());
    try writeFileAtomicTmp(a, io, try std.fmt.allocPrint(a, "{s}/ingot_verified.jsonl", .{ingot_dir}), ingot_out.written());

    var slag_pkg_out: Io.Writer.Allocating = .init(a);
    var slag_all_out: Io.Writer.Allocating = .init(a);
    var slag_nc_out: Io.Writer.Allocating = .init(a);
    var nc_slag: usize = 0;
    var slag_unique_files: usize = 0;
    var slag_nc_files: usize = 0;

    var fit = fail_map.iterator();
    while (fit.next()) |entry| {
        if (pass_map.contains(entry.key_ptr.*)) continue;
        const v = entry.value_ptr.*;
        const tid = jsonStr(v.get("task"), "");
        const ath = jsonStr(v.get("ath"), "");
        const sha = jsonStr(v.get("sha256"), "");
        const sub_d_p = try std.fmt.allocPrint(a, "{s}/created/{s}/{s}_{s}", .{ stadium_dir, tid, ath, sha[0..12] });
        var sub_d = Io.Dir.cwd().openDir(io, sub_d_p, .{ .iterate = true }) catch continue;
        defer sub_d.close(io);

        var fnames: std.ArrayList([]const u8) = .empty;
        var sit = sub_d.iterate();
        while (try sit.next(io)) |e| {
            if (e.kind == .file and std.mem.endsWith(u8, e.name, ".zig")) {
                try fnames.append(a, try a.dupe(u8, e.name));
            }
        }
        if (fnames.items.len == 0) continue;

        var area: []const u8 = "";
        var title: []const u8 = "";
        if (card_map.get(tid)) |c| {
            area = c.area;
            title = c.title;
        }
        const why = jsonStr(v.get("why"), "failed gate");
        const fcat = classifyFail(why);
        const comp_out = jsonStr(v.get("out"), "");

        const FPair = struct { name: []const u8, txt: []const u8 };
        var fpairs: std.ArrayList(FPair) = .empty;
        for (fnames.items) |fnm| {
            const fp = try std.fmt.allocPrint(a, "{s}/{s}", .{ sub_d_p, fnm });
            const txt = Io.Dir.cwd().readFileAlloc(io, fp, a, .limited(2 * 1024 * 1024)) catch continue;
            if (std.mem.eql(u8, fnm, "main.zig")) {
                if (parseTopicHeader(txt)) |th| {
                    area = th.area;
                    title = th.title;
                }
            }
            try fpairs.append(a, .{ .name = fnm, .txt = txt });
        }

        {
            var jw: std.json.Stringify = .{ .writer = &slag_pkg_out.writer };
            try jw.beginObject();
            try jw.objectField("lane");
            try jw.write("create");
            try jw.objectField("pool");
            try jw.write("slag");
            try jw.objectField("fail_category");
            try jw.write(fcat);
            try jw.objectField("why");
            try jw.write(why);
            try jw.objectField("compiler_out");
            try jw.write(comp_out);
            try jw.objectField("task");
            try jw.write(tid);
            try jw.objectField("area");
            try jw.write(area);
            try jw.objectField("title");
            try jw.write(title);
            try jw.objectField("athlete");
            try jw.write(jsonStr(v.get("name"), ath));
            try jw.objectField("ath_id");
            try jw.write(ath);
            try jw.objectField("house");
            try jw.write(jsonStr(v.get("house"), ""));
            try jw.objectField("model");
            try jw.write(jsonStr(v.get("model"), ""));
            try jw.objectField("provider");
            try jw.write(jsonStr(v.get("provider"), ""));
            try jw.objectField("graded_at");
            try jw.write(jsonStr(v.get("t"), ""));
            try jw.objectField("zig");
            try jw.write("0.17");
            try jw.objectField("sha256");
            try jw.write(sha);
            try jw.endObject();
            try slag_pkg_out.writer.writeByte('\n');
        }
        nc_slag += 1;

        for (fpairs.items) |fp| {
            var h_hex: [64]u8 = undefined;
            sha256Hex(fp.txt, &h_hex);
            const h_dup = try a.dupe(u8, &h_hex);
            if (!seen_sha.contains(h_dup)) {
                try seen_sha.put(a, h_dup, {});
                const dst_f = try std.fmt.allocPrint(a, "{s}/{s}_{s}_{s}_{s}", .{ slag_files, tid, ath, h_dup[0..10], fp.name });
                Io.Dir.cwd().writeFile(io, .{ .sub_path = dst_f, .data = fp.txt }) catch {};

                const rel_path = try std.fmt.allocPrint(a, "created/{s}/{s}_{s}/{s}", .{ tid, ath, sha[0..12], fp.name });
                var row_buf: Io.Writer.Allocating = .init(a);
                var jw: std.json.Stringify = .{ .writer = &row_buf.writer };
                try jw.beginObject();
                try jw.objectField("text");
                try jw.write(fp.txt);
                try jw.objectField("sha256");
                try jw.write(h_dup);
                try jw.objectField("pool");
                try jw.write("slag");
                try jw.objectField("source");
                try jw.write("olympics_slag");
                try jw.objectField("fail_category");
                try jw.write(fcat);
                try jw.objectField("why");
                try jw.write(why);
                try jw.objectField("compiler_out");
                try jw.write(comp_out);
                try jw.objectField("repo");
                try jw.write("zig-olympics/slag");
                try jw.objectField("path");
                try jw.write(rel_path);
                try jw.objectField("area");
                try jw.write(area);
                try jw.objectField("title");
                try jw.write(title);
                try jw.objectField("task");
                try jw.write(tid);
                try jw.objectField("athlete");
                try jw.write(jsonStr(v.get("name"), ath));
                try jw.objectField("ath_id");
                try jw.write(ath);
                try jw.objectField("house");
                try jw.write(jsonStr(v.get("house"), ""));
                try jw.objectField("model");
                try jw.write(jsonStr(v.get("model"), ""));
                try jw.objectField("provider");
                try jw.write(jsonStr(v.get("provider"), ""));
                try jw.objectField("zig");
                try jw.write("0.17");
                try jw.objectField("bytes");
                try jw.write(fp.txt.len);
                try jw.objectField("graded_at");
                try jw.write(jsonStr(v.get("t"), ""));
                try jw.endObject();
                try row_buf.writer.writeByte('\n');

                try slag_all_out.writer.writeAll(row_buf.written());
                slag_unique_files += 1;
                if (std.mem.eql(u8, fcat, "non_compiling_or_test_fail")) {
                    try slag_nc_out.writer.writeAll(row_buf.written());
                    slag_nc_files += 1;
                }
            }
        }
    }

    try writeFileAtomicTmp(a, io, try std.fmt.allocPrint(a, "{s}/slag.jsonl", .{export_dir}), slag_pkg_out.written());
    try writeFileAtomicTmp(a, io, try std.fmt.allocPrint(a, "{s}/slag_all.jsonl", .{slag_dir}), slag_all_out.written());
    try writeFileAtomicTmp(a, io, try std.fmt.allocPrint(a, "{s}/slag_non_compiling.jsonl", .{slag_dir}), slag_nc_out.written());

    std.debug.print(
        "[forge export] ingot_passes={d} ingot_files={d} ingot_raw_tokens={d} | slag_pkgs={d} slag_files={d} slag_non_compiling={d}\n",
        .{ nc_pass, ingot_unique_files, ingot_verified_tokens, nc_slag, slag_unique_files, slag_nc_files },
    );
}

// ---------------- Multi-Threaded Perpetual Forge Coordinator ----------------

const ForgeEngine = struct {
    gpa: Allocator,
    state_arena: *std.heap.ArenaAllocator,
    io: Io,
    zig_exe: []const u8,
    stadium_dir: []const u8,
    pub_dir: []const u8,
    work_dir: []const u8,
    export_dir: []const u8,

    topics: []TopicCard,
    topic_by_id: std.StringHashMapUnmanaged(TopicCard),
    endpoints: []EndpointSpec,
    corpus: grader.CorpusIndex,

    mutex: grader.SpinMutex = .{},
    state_root: std.json.Value,
    running_by_house: std.StringHashMapUnmanaged(usize) = .empty,

    requests_used: std.atomic.Value(usize) = .init(0),
    max_requests: usize,
    deadline_ts: i64,
    stop_flag: std.atomic.Value(bool) = .init(false),
    or_daily_exhausted: std.atomic.Value(bool) = .init(false),
    passes_since_export: usize = 0,

    fn logEventLocked(eng: *ForgeEngine, ev: []const u8, ath: []const u8, name: []const u8, house: []const u8, model: []const u8, task: []const u8, detail: []const u8) void {
        var tmp_arena = std.heap.ArenaAllocator.init(eng.gpa);
        defer tmp_arena.deinit();
        const ta = tmp_arena.allocator();

        const safe_detail = redactSensitive(ta, detail) catch detail;

        var ts_buf: [32]u8 = undefined;
        const iso = formatIsoUtc(&ts_buf, Io.Clock.real.now(eng.io).toSeconds());

        var out: Io.Writer.Allocating = .init(ta);
        var jw: std.json.Stringify = .{ .writer = &out.writer };
        jw.beginObject() catch return;
        jw.objectField("t") catch return;
        jw.write(iso) catch return;
        jw.objectField("ev") catch return;
        jw.write(ev) catch return;
        jw.objectField("ath") catch return;
        jw.write(ath) catch return;
        jw.objectField("name") catch return;
        jw.write(name) catch return;
        jw.objectField("house") catch return;
        jw.write(house) catch return;
        jw.objectField("model") catch return;
        jw.write(model) catch return;
        jw.objectField("task") catch return;
        jw.write(task) catch return;
        jw.objectField("detail") catch return;
        jw.write(safe_detail) catch return;
        jw.endObject() catch return;
        out.writer.writeByte('\n') catch return;

        const lp = std.fmt.allocPrint(ta, "{s}/ledger.jsonl", .{eng.stadium_dir}) catch return;
        appendFilePositional(eng.io, lp, out.written()) catch {};
        std.debug.print("[{s}] [{s}] {s} ({s}) {s} {s}: {s}\n", .{
            iso[11..19],
            house,
            name,
            ath,
            ev,
            task,
            safe_detail,
        });
    }

    fn saveStateAndBoardLocked(eng: *ForgeEngine) void {
        var tmp_arena = std.heap.ArenaAllocator.init(eng.gpa);
        defer tmp_arena.deinit();
        const ta = tmp_arena.allocator();

        var out: Io.Writer.Allocating = .init(ta);
        if (std.json.Stringify.value(eng.state_root, .{ .whitespace = .indent_1 }, &out.writer)) |_| {
            out.writer.writeByte('\n') catch {};
            if (std.fmt.allocPrint(ta, "{s}/state.json", .{eng.stadium_dir})) |sp| {
                writeFileAtomicTmp(ta, eng.io, sp, out.written()) catch {};
            } else |_| {}
        } else |_| {}

        generateBoardMd(ta, eng.io, eng.state_root, eng.topics, eng.stadium_dir, eng.pub_dir, &eng.running_by_house) catch {};
    }

    fn chooseEndpointAndTopicLocked(
        eng: *ForgeEngine,
        aid: []const u8,
        worker_idx: usize,
    ) ?struct {
        ep_idx: usize,
        primary: TopicCard,
        alts: [3]?TopicCard,
    } {
        const now_f: f64 = @floatFromInt(Io.Clock.real.now(eng.io).toSeconds());
        const houses_obj = &eng.state_root.object.getPtr("houses").?.object;
        const or_dead = eng.or_daily_exhausted.load(.acquire);

        var best_ep: ?usize = null;
        var best_eff: f64 = -1e9;

        for (0..eng.endpoints.len) |off| {
            const idx = (worker_idx + off) % eng.endpoints.len;
            const ep = eng.endpoints[idx];
            if (or_dead and std.mem.eql(u8, ep.provider, "openrouter") and std.mem.endsWith(u8, ep.id, ":free")) continue;

            const h_val = houses_obj.get(ep.id) orelse continue;
            if (h_val != .object) continue;
            const ho = h_val.object;
            if (ho.get("retired")) |rv| {
                if (rv == .bool and rv.bool) continue;
            }
            if (jsonFloat(ho.get("cooldown_until")) > now_f) continue;

            const passes = jsonFloat(ho.get("pass"));
            const fails = jsonFloat(ho.get("fail"));
            if (fails >= 8.0 and passes * 12.0 < fails) continue;

            const act = eng.running_by_house.get(ep.id) orelse 0;
            if (std.mem.eql(u8, ep.provider, "groq") and act >= 1) continue;
            const score = (passes + 1.0) / (passes + fails + 2.0);
            const eff = score / (1.0 + 0.30 * @as(f64, @floatFromInt(act)));

            if (eff > best_eff) {
                best_eff = eff;
                best_ep = idx;
            }
        }
        const ep_idx = best_ep orelse return null;

        const topics_obj = &eng.state_root.object.getPtr("topics").?.object;
        const sa = eng.state_arena.allocator();

        var area_counts: std.StringHashMapUnmanaged(usize) = .empty;
        defer area_counts.deinit(eng.gpa);
        for (eng.topics) |tp| {
            if (topics_obj.get(tp.id)) |tv| {
                if (tv == .object) {
                    if (tv.object.get("passed")) |pv| {
                        if (pv == .array and pv.array.items.len > 0) {
                            const cur = area_counts.get(tp.area) orelse 0;
                            area_counts.put(eng.gpa, tp.area, cur + pv.array.items.len) catch {};
                        }
                    }
                }
            }
        }

        const Cand = struct {
            tp: TopicCard,
            partial_rank: u8,
            fail_tier: u8,
            prio_wave: i64,
            tot_passes: usize,
            priority_area_rank: u8,
            area_cnt: usize,
            hash_jitter: u64,
        };
        var cands: std.ArrayList(Cand) = .empty;
        defer cands.deinit(eng.gpa);

        const minute_salt: u64 = @intCast(@max(0, @divTrunc(Io.Clock.real.now(eng.io).toSeconds(), 45)));

        for (eng.topics) |tp| {
            var tot_p: usize = 0;
            var tot_fails: i64 = 0;
            var has_cut = false;
            if (topics_obj.get(tp.id)) |tv| {
                if (tv == .object) {
                    const to = tv.object;
                    if (to.get("retired")) |rv| {
                        if (rv == .bool and rv.bool) continue;
                    }
                    if (to.get("owner")) |ov| {
                        if (ov != .null) continue;
                    }
                    if (to.get("pending")) |pv| {
                        if (pv != .null) continue;
                    }
                    if (to.get("cuts") != null) has_cut = true;
                    if (to.get("passed")) |pv| {
                        if (pv == .array) {
                            tot_p += pv.array.items.len;
                            var already_by_aid = false;
                            for (pv.array.items) |pi| {
                                if (pi == .object and std.mem.eql(u8, jsonStr(pi.object.get("ath"), ""), aid)) {
                                    already_by_aid = true;
                                    break;
                                }
                            }
                            if (already_by_aid) continue;
                        }
                    }
                    if (to.get("fails")) |fv| {
                        if (fv == .object) {
                            if (jsonInt(fv.object.get(aid)) >= 2) continue;
                            for (fv.object.values()) |fval| tot_fails += jsonInt(fval);
                        }
                    }
                }
            }
            if (tot_p >= 3 or tot_fails >= 4) continue;

            const ac = area_counts.get(tp.area) orelse 0;
            const is_prio = isPriorityArea(tp.area);
            const pwave: i64 = if (tp.wave == 0 or (is_prio and ac < 8)) 0 else tp.wave;
            var h_in: [64]u8 = undefined;
            const hs = std.fmt.bufPrint(&h_in, "{s}:{s}:{d}", .{ aid, tp.id, minute_salt }) catch tp.id;
            const jitter = std.hash.Wyhash.hash(0x9e3779b97f4a7c15, hs);

            if (!has_cut and tot_fails < 2 and tot_p == 0) {
                if (findPartialCode(eng.gpa, eng.io, eng.stadium_dir, tp.id)) |pc| {
                    eng.gpa.free(pc);
                    has_cut = true;
                }
            }
            if (tot_fails >= 2) has_cut = false;

            cands.append(eng.gpa, .{
                .tp = tp,
                .partial_rank = if (has_cut and tot_p == 0) 0 else 1,
                .fail_tier = if (tot_fails == 0) 0 else if (tot_fails == 1) 1 else 2,
                .prio_wave = pwave,
                .tot_passes = tot_p,
                .priority_area_rank = if (is_prio) 0 else 1,
                .area_cnt = ac,
                .hash_jitter = jitter,
            }) catch continue;
        }

        if (cands.items.len == 0) return null;

        std.mem.sort(Cand, cands.items, {}, struct {
            fn lt(_: void, a: Cand, b: Cand) bool {
                if (a.partial_rank != b.partial_rank) return a.partial_rank < b.partial_rank;
                if (a.fail_tier != b.fail_tier) return a.fail_tier < b.fail_tier;
                if (a.prio_wave != b.prio_wave) return a.prio_wave < b.prio_wave;
                if (a.tot_passes != b.tot_passes) return a.tot_passes < b.tot_passes;
                if (a.priority_area_rank != b.priority_area_rank) return a.priority_area_rank < b.priority_area_rank;
                if (a.area_cnt != b.area_cnt) return a.area_cnt < b.area_cnt;
                return a.hash_jitter < b.hash_jitter;
            }
        }.lt);

        const primary = cands.items[0].tp;
        var alts: [3]?TopicCard = .{ null, null, null };
        var alt_n: usize = 0;
        for (cands.items[1..]) |c| {
            if (std.mem.eql(u8, c.tp.area, primary.area)) continue;
            var dup_area = false;
            for (0..alt_n) |k| {
                if (std.mem.eql(u8, alts[k].?.area, c.tp.area)) dup_area = true;
            }
            if (dup_area) continue;
            alts[alt_n] = c.tp;
            alt_n += 1;
            if (alt_n >= 3) break;
        }

        if (!topics_obj.contains(primary.id)) {
            topics_obj.put(sa, sa.dupe(u8, primary.id) catch return null, .{ .object = .empty }) catch return null;
        }
        const t_entry = &topics_obj.getPtr(primary.id).?.object;
        putJsonStr(sa, t_entry, "owner", aid) catch return null;

        const ep_id = eng.endpoints[ep_idx].id;
        const cur_act = eng.running_by_house.get(ep_id) orelse 0;
        eng.running_by_house.put(eng.gpa, ep_id, cur_act + 1) catch {};

        const aths_obj = &eng.state_root.object.getPtr("athletes").?.object;
        if (aths_obj.getPtr(aid)) |av| {
            if (av.* == .object) {
                putJsonStr(sa, &av.object, "last_model", ep_id) catch {};
            }
        }

        return .{ .ep_idx = ep_idx, .primary = primary, .alts = alts };
    }
};

const SYSTEM_PROMPT =
    \\You are an elite Zig 0.17.0 systems, mathematics, compiler, and machine-learning engineer competing in the Zig Olympics benchmark.
    \\
    \\MANDATORY MECHANICAL GATES (enforced automatically by `grader`):
    \\1. Put `//! TOPIC: [domain] title` on Line 1 of `main.zig`.
    \\2. Target a crisp, focused 5,000 - 10,500 bytes (~170 - 320 lines) of clean, non-repetitive algorithmic depth + tests (keep reasoning concise so code never truncates!).
    \\3. Imports: ONLY `const std = @import("std");` (and `"builtin"` if needed). NEVER use `@cImport`, `@embedFile`, `std.process.Child`, `std.net`, `std.http`, `openFile`, `createFile`, or `std.fs.cwd`.
    \\4. STRICT ZIG 0.17.0 SYNTAX:
    \\   - NO C ternary `cond ? a : b` -> ALWAYS write `if (cond) a else b`.
    \\   - NO `@pi` builtin -> ALWAYS write `std.math.pi`. Use `@log(x)` / `@exp(x)` / `@sqrt(x)` or 3-arg `std.math.log(f64, std.math.e, x)`, and `std.math.nan(f64)` / `std.math.inf(f64)`.
    \\   - NO `struct Foo {` -> ALWAYS write `pub const Foo = struct { ... };`.
    \\   - `std.testing.allocator` is a VALUE (`const gpa = std.testing.allocator;`), NEVER call `std.testing.allocator()`.
    \\   - Array literals require explicit type or `[_]T`: write `&[_]f64{ 0.0, 1.0 }`.
    \\   - `@splat(0.0)` broadcasts a scalar to the destination array/vector type (`var arr: [8]f64 = @splat(0.0);`).
    \\   - `var list: std.ArrayList(T) = .empty; defer list.deinit(gpa); try list.append(gpa, item);`.
    \\   - `var map: std.AutoHashMapUnmanaged(K, V) = .empty; defer map.deinit(gpa); try map.put(gpa, k, v);`.
    \\   - `std.mem.findScalar(u8, slice, ch)` and `std.mem.find(u8, hay, needle)`.
    \\   - `@Int(.unsigned, bits)` / `@Int(.signed, bits)`; `std.Io.Writer.fixed(&buf)` / `std.Io.Reader.fixed(bytes)`.
    \\   - `@typeInfo(T)` union tags are lowercase/quoted: `.@"struct"`, `.@"union"`, `.@"enum"`, `.int`, `.float`, `.pointer`, `.array`, `.bool`.
    \\   - NEVER use `@intToFloat` / `@floatToInt` or `for (slice) |x, i|` -> ALWAYS write `@as(f64, @floatFromInt(x))`, `@as(usize, @intFromFloat(x))`, and `for (slice, 0..) |x, i|`.
    \\   - Every `var` MUST be mutated (use `const` if never mutated; Zig 0.17 errors on pointless `var` and unused variables).
    \\5. TESTING & 12-MUTANT GATE:
    \\   - Include 7 to 12 `test "..."` blocks (at least 1 test per 50 lines) and at least 3 `try std.testing.expect...` assertions per test.
    \\   - Verify exact outputs, boundary cases, round-trips, and algebraic invariants so tests kill >= 75% of 12 injected code mutants.
;

pub fn formatNumberedLines(gpa: Allocator, code: []const u8) ![]u8 {
    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    var it = std.mem.splitScalar(u8, code, '\n');
    var ln_no: usize = 1;
    while (it.next()) |ln| : (ln_no += 1) {
        try out.writer.print("{d: >4} | {s}\n", .{ ln_no, ln });
    }
    return try gpa.dupe(u8, out.written());
}

fn normalizeLf(gpa: Allocator, text: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, text.len);
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (text[i] == '\r' and i + 1 < text.len and text[i + 1] == '\n') continue;
        out.appendAssumeCapacity(text[i]);
    }
    return out.toOwnedSlice(gpa);
}

pub fn applySearchReplaceBlocks(gpa: Allocator, prev_code: []const u8, resp: []const u8) !?[]u8 {
    const norm_prev = try normalizeLf(gpa, prev_code);
    defer gpa.free(norm_prev);
    const norm_resp = try normalizeLf(gpa, resp);
    defer gpa.free(norm_resp);

    const Block = struct {
        search: []const u8,
        replace: []const u8,
    };
    var blocks: std.ArrayList(Block) = .empty;
    defer blocks.deinit(gpa);

    const ParseState = enum { outside, in_search, in_replace };
    var state: ParseState = .outside;
    var search_start: usize = 0;
    var search_end: usize = 0;
    var replace_start: usize = 0;

    var line_start: usize = 0;
    while (line_start <= norm_resp.len) {
        const nl_opt = std.mem.findScalarPos(u8, norm_resp, line_start, '\n');
        const line_end = nl_opt orelse norm_resp.len;
        const line = norm_resp[line_start..line_end];
        const trimmed = std.mem.trim(u8, line, " \t");
        const next_line_start = if (nl_opt) |nl| nl + 1 else norm_resp.len + 1;

        const is_search_tag = std.mem.eql(u8, trimmed, "<<<<<<< SEARCH");
        const is_eq_tag = std.mem.eql(u8, trimmed, "=======");
        const is_replace_tag = std.mem.eql(u8, trimmed, ">>>>>>> REPLACE");

        switch (state) {
            .outside => {
                if (is_search_tag) {
                    search_start = next_line_start;
                    state = .in_search;
                }
            },
            .in_search => {
                if (is_eq_tag) {
                    search_end = if (line_start > search_start) line_start - 1 else search_start;
                    replace_start = next_line_start;
                    state = .in_replace;
                } else if (is_search_tag) {
                    // Malformed previous block (missing `=======`); reset cleanly to new block.
                    search_start = next_line_start;
                    state = .in_search;
                } else if (is_replace_tag) {
                    // Malformed block (`>>>>>>> REPLACE` before `=======`); discard without swallowing later blocks.
                    state = .outside;
                }
            },
            .in_replace => {
                if (is_replace_tag) {
                    const replace_end = if (line_start > replace_start) line_start - 1 else replace_start;
                    if (search_end > search_start and search_end <= norm_resp.len and replace_end <= norm_resp.len) {
                        try blocks.append(gpa, .{
                            .search = norm_resp[search_start..search_end],
                            .replace = norm_resp[replace_start..replace_end],
                        });
                    }
                    state = .outside;
                } else if (is_search_tag) {
                    // Malformed previous replace block (missing `>>>>>>> REPLACE`); reset to new block.
                    search_start = next_line_start;
                    state = .in_search;
                }
            },
        }
        line_start = next_line_start;
    }

    if (blocks.items.len == 0) return null;

    // Resolve all block spans against the immutable original `norm_prev` so earlier
    // replacements cannot be clobbered or re-matched by later blocks.
    const MatchEdit = struct {
        start: usize,
        end: usize,
        replace: []const u8,
    };
    var edits: std.ArrayList(MatchEdit) = .empty;
    defer edits.deinit(gpa);

    for (blocks.items) |blk| {
        if (blk.search.len == 0) continue;
        var find_from: usize = 0;
        while (std.mem.findPos(u8, norm_prev, find_from, blk.search)) |match_idx| {
            const match_end = match_idx + blk.search.len;
            var overlaps = false;
            for (edits.items) |ed| {
                if (match_idx < ed.end and ed.start < match_end) {
                    overlaps = true;
                    break;
                }
            }
            if (!overlaps) {
                try edits.append(gpa, .{
                    .start = match_idx,
                    .end = match_end,
                    .replace = blk.replace,
                });
                break;
            }
            find_from = match_idx + 1;
        }
    }

    if (edits.items.len == 0) return null;

    std.mem.sort(MatchEdit, edits.items, {}, struct {
        fn lt(_: void, a: MatchEdit, b: MatchEdit) bool {
            return a.start < b.start;
        }
    }.lt);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, norm_prev.len);

    var cursor: usize = 0;
    for (edits.items) |ed| {
        try out.appendSlice(gpa, norm_prev[cursor..ed.start]);
        try out.appendSlice(gpa, ed.replace);
        cursor = ed.end;
    }
    try out.appendSlice(gpa, norm_prev[cursor..]);
    return try out.toOwnedSlice(gpa);
}

fn findPartialCode(gpa: Allocator, io: Io, stadium_dir: []const u8, tid: []const u8) ?[]u8 {
    if (std.fmt.allocPrint(gpa, "{s}/created/{s}", .{ stadium_dir, tid })) |cdir_p| {
        defer gpa.free(cdir_p);
        if (Io.Dir.cwd().openDir(io, cdir_p, .{ .iterate = true })) |cd_val| {
            var cd = cd_val;
            defer cd.close(io);
            var cit = cd.iterate();
            while (cit.next(io) catch null) |entry| {
                if (entry.kind == .directory and std.mem.startsWith(u8, entry.name, "or")) {
                    if (std.fmt.allocPrint(gpa, "{s}/{s}/main.zig", .{ cdir_p, entry.name })) |mp| {
                        defer gpa.free(mp);
                        if (Io.Dir.cwd().readFileAlloc(io, mp, gpa, .limited(512 * 1024))) |raw| {
                            if (raw.len >= 2500) return raw;
                            gpa.free(raw);
                        } else |_| {}
                    } else |_| {}
                }
            }
        } else |_| {}
    } else |_| {}
    return null;
}

fn buildUserPrompt(gpa: Allocator, ath_name: []const u8, house: []const u8, primary: TopicCard, alts: [3]?TopicCard) ![]u8 {
    var out: Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    const w = &out.writer;
    try w.print("Athlete: {s} (representing House {s}).\n", .{ ath_name, house });
    try w.writeAll("Choose ONE of the following cards to implement in clean mathematical and algorithmic depth:\n");
    try w.print("  - Option A (Primary): [{s}] {s}\n", .{ primary.area, primary.title });
    const letters = "BCD";
    for (alts, 0..) |alt_opt, idx| {
        if (alt_opt) |alt| {
            try w.print("  - Option {c}: [{s}] {s}\n", .{ letters[idx], alt.area, alt.title });
        }
    }
    try w.writeAll("  - Option E (Open Creative Synthesis): Design an original, mathematically/ML/compiler/systems deep Zig 0.17.0 module in one of the core domains (`ml and neural nets`, `tensors and linear algebra`, `symbolic and abstract math`, `probabilistic and bayesian`, `compilers and languages`, `information and coding theory`, `systems and comptime`).\n\n");
    try w.writeAll("Output ONLY one complete ```zig ... ``` code block (5,000 - 10,000 bytes, Line 1 `//! TOPIC: [domain] title`, >= 7 `test` blocks using `const gpa = std.testing.allocator;`).");
    return try gpa.dupe(u8, out.written());
}

fn workerLoop(eng: *ForgeEngine, worker_idx: usize) void {
    var aid_buf: [16]u8 = undefined;
    const aid = std.fmt.bufPrint(&aid_buf, "or{d:0>2}", .{worker_idx + 1}) catch "or01";
    const ath_name = ATHLETE_NAMES[worker_idx % ATHLETE_NAMES.len];

    const worker_work = std.fmt.allocPrint(eng.gpa, "{s}/w{d:0>2}", .{ eng.work_dir, worker_idx + 1 }) catch return;
    defer eng.gpa.free(worker_work);
    const sub_dir = std.fmt.allocPrint(eng.gpa, "{s}/sub", .{worker_work}) catch return;
    defer eng.gpa.free(sub_dir);
    const req_json_p = std.fmt.allocPrint(eng.gpa, "{s}/req.json", .{worker_work}) catch return;
    defer eng.gpa.free(req_json_p);
    Io.Dir.cwd().createDirPath(eng.io, sub_dir) catch {};

    while (!eng.stop_flag.load(.acquire)) {
        if (Io.Clock.real.now(eng.io).toSeconds() >= eng.deadline_ts) break;
        if (eng.requests_used.load(.acquire) >= eng.max_requests) break;

        eng.mutex.lock();
        const claim_opt = eng.chooseEndpointAndTopicLocked(aid, worker_idx);
        if (claim_opt) |cl| {
            const ep = eng.endpoints[cl.ep_idx];
            eng.logEventLocked("claim", aid, ath_name, ep.house, ep.id, cl.primary.id, cl.primary.title);
        }
        eng.mutex.unlock();

        const claim = claim_opt orelse {
            if (eng.or_daily_exhausted.load(.acquire)) {
                var any_non_or = false;
                for (eng.endpoints) |ep| {
                    if (!std.mem.eql(u8, ep.provider, "openrouter") or !std.mem.endsWith(u8, ep.id, ":free")) any_non_or = true;
                }
                if (!any_non_or) break;
            }
            eng.io.sleep(.fromSeconds(8), .awake) catch break;
            continue;
        };

        var cur_ep_idx = claim.ep_idx;
        var ep = eng.endpoints[cur_ep_idx];
        const tid = claim.primary.id;
        const started_s = Io.Clock.real.now(eng.io).toSeconds();

        const main_zig_p = std.fmt.allocPrint(eng.gpa, "{s}/main.zig", .{sub_dir}) catch break;
        defer eng.gpa.free(main_zig_p);
        Io.Dir.cwd().deleteFile(eng.io, main_zig_p) catch {};

        const user_p = buildUserPrompt(eng.gpa, ath_name, ep.house, claim.primary, claim.alts) catch break;
        defer eng.gpa.free(user_p);

        var cur_code: ?[]u8 = null;
        defer if (cur_code) |cc| eng.gpa.free(cc);
        var last_feedback: ?[]u8 = null;
        defer if (last_feedback) |lf| eng.gpa.free(lf);

        var preloaded_broken = false;
        var card_tot_fails: i64 = 0;
        var card_tot_passes: usize = 0;
        eng.mutex.lock();
        if (eng.state_root.object.getPtr("topics").?.object.get(tid)) |tv_chk| {
            if (tv_chk == .object) {
                if (tv_chk.object.get("passed")) |pv_chk| {
                    if (pv_chk == .array) card_tot_passes += pv_chk.array.items.len;
                }
                if (tv_chk.object.get("fails")) |fv_chk| {
                    if (fv_chk == .object) {
                        for (fv_chk.object.values()) |fval| card_tot_fails += jsonInt(fval);
                    }
                }
            }
        }
        eng.mutex.unlock();

        if (card_tot_fails < 2 and card_tot_passes == 0) {
            if (findPartialCode(eng.gpa, eng.io, eng.stadium_dir, tid)) |partial| {
                cur_code = partial;
                Io.Dir.cwd().writeFile(eng.io, .{ .sub_path = main_zig_p, .data = cur_code.? }) catch {};
                if (grader.gradeSubmission(eng.gpa, eng.io, eng.zig_exe, eng.work_dir, sub_dir, .official, &eng.corpus)) |sr_init| {
                    var sri = sr_init;
                    defer sri.deinit(eng.gpa);
                    if (!sri.passed) {
                        preloaded_broken = true;
                        last_feedback = std.fmt.allocPrint(eng.gpa, "{s}\n{s}", .{ sri.why, sri.compiler_out }) catch null;
                    } else {
                        last_feedback = null;
                    }
                } else |_| {}
            }
        }

        var total_li: usize = 0;
        var total_lo: usize = 0;
        var api_aborted = false;
        var any_llm_turn_ok = false;
        var turns_used: usize = 0;

        var http_tries: usize = 0;
        while (turns_used < 4 and http_tries < 12) : (http_tries += 1) {
            if (cur_code != null and last_feedback == null and turns_used == 0) break;
            if (Io.Clock.real.now(eng.io).toSeconds() >= eng.deadline_ts) break;
            const prev_req = eng.requests_used.fetchAdd(1, .acq_rel);
            if (prev_req >= eng.max_requests) {
                _ = eng.requests_used.fetchSub(1, .acq_rel);
                break;
            }

            var repair_prompt: ?[]u8 = null;
            defer if (repair_prompt) |rp| eng.gpa.free(rp);

            var msgs_buf: [2]MsgPair = undefined;
            msgs_buf[0] = .{ .role = "system", .content = SYSTEM_PROMPT };
            if (cur_code == null or last_feedback == null) {
                msgs_buf[1] = .{ .role = "user", .content = user_p };
            } else {
                const numbered = formatNumberedLines(eng.gpa, cur_code.?) catch cur_code.?;
                defer if (numbered.ptr != cur_code.?.ptr) eng.gpa.free(numbered);
                repair_prompt = std.fmt.allocPrint(
                    eng.gpa,
                    "Your Zig 0.17.0 module (`main.zig`) for [{s}] {s} failed the mechanical self-check:\n\nGRADER / ZIG 0.17 COMPILER DIAGNOSTICS:\n{s}\n\nCURRENT `main.zig` (with line numbers for reference only — do NOT include line numbers in your patches!):\n```zig\n{s}\n```\n\nIMPORTANT: Do NOT rewrite the whole file unless it was truncated! Instead, emit ONLY minimal surgical `<<<<<<< SEARCH` / `=======` / `>>>>>>> REPLACE` blocks matching exact lines of `main.zig` to fix every error above:\n<<<<<<< SEARCH\nexact existing lines (without line number prefix)\n=======\nreplacement lines\n>>>>>>> REPLACE",
                    .{ claim.primary.area, claim.primary.title, last_feedback.?, numbered },
                ) catch break;
                msgs_buf[1] = .{ .role = "user", .content = repair_prompt.? };
            }

            var resp = callChatCompletion(
                eng.gpa,
                eng.io,
                ep,
                &msgs_buf,
                if (cur_code == null) 0.60 else 0.25,
                cur_code != null,
                req_json_p,
                320,
            ) catch ChatResponse{ .ok = false, .rate_limited = true, .err_msg = eng.gpa.dupe(u8, "call exception") catch &.{} };
            defer resp.deinit(eng.gpa);

            total_li += resp.prompt_tokens;
            total_lo += resp.completion_tokens;

            if (!resp.ok) {
                _ = eng.requests_used.fetchSub(1, .acq_rel);
                api_aborted = true;
                eng.mutex.lock();
                const sa = eng.state_arena.allocator();
                const houses_obj = &eng.state_root.object.getPtr("houses").?.object;
                if (houses_obj.getPtr(ep.id)) |hv| {
                    if (hv.* == .object) {
                        const api_e = jsonInt(hv.object.get("api_errors")) + 1;
                        const ce = jsonInt(hv.object.get("consec_api_err")) + 1;
                        putJsonInt(sa, &hv.object, "api_errors", api_e) catch {};
                        putJsonInt(sa, &hv.object, "consec_api_err", ce) catch {};
                        if (resp.not_found and ce >= 4) {
                            putJsonBool(sa, &hv.object, "retired", true) catch {};
                            eng.logEventLocked("house-retired", aid, ath_name, ep.house, ep.id, tid, resp.err_msg);
                        } else if (resp.daily_exhausted) {
                            eng.or_daily_exhausted.store(true, .release);
                            putJsonFloat(sa, &hv.object, "cooldown_until", @as(f64, @floatFromInt(Io.Clock.real.now(eng.io).toSeconds() + 600))) catch {};
                            eng.logEventLocked("daily-cap", aid, ath_name, ep.house, ep.id, tid, resp.err_msg);
                        } else if (resp.house_daily_exhausted) {
                            const h_cd: i64 = if (std.mem.eql(u8, ep.provider, "groq")) 2700 else 10800;
                            putJsonFloat(sa, &hv.object, "cooldown_until", @as(f64, @floatFromInt(Io.Clock.real.now(eng.io).toSeconds() + h_cd))) catch {};
                            eng.logEventLocked("house-daily-cap", aid, ath_name, ep.house, ep.id, tid, resp.err_msg);
                        } else if (resp.rate_limited or ce >= 2) {
                            const is_dead_stream = std.mem.find(u8, resp.err_msg, "0 content bytes") != null or std.mem.find(u8, resp.err_msg, "timeout") != null or std.mem.find(u8, resp.err_msg, "timed out") != null;
                            const is_champion = jsonInt(hv.object.get("pass")) > jsonInt(hv.object.get("fail"));
                            const is_groq_tpm = std.mem.eql(u8, ep.provider, "groq");
                            const cd_s: i64 = if (is_dead_stream)
                                (if (is_champion) @as(i64, 60) else if (ce >= 3) @as(i64, 1800) else if (ce == 2) @as(i64, 900) else @as(i64, 300))
                            else if (is_groq_tpm)
                                @as(i64, 20)
                            else
                                (if (is_champion) @as(i64, 20) else if (ce >= 3) @as(i64, 90) else if (ce == 2) @as(i64, 45) else @as(i64, 25));
                            putJsonFloat(sa, &hv.object, "cooldown_until", @as(f64, @floatFromInt(Io.Clock.real.now(eng.io).toSeconds() + cd_s))) catch {};
                            eng.logEventLocked("house-cooldown", aid, ath_name, ep.house, ep.id, tid, resp.err_msg);
                        }
                    }
                }
                if (cur_code != null and cur_code.?.len <= 8500 and std.mem.eql(u8, ep.provider, "groq") and !resp.house_daily_exhausted and !resp.daily_exhausted) {
                    eng.mutex.unlock();
                    eng.io.sleep(.fromSeconds(15), .awake) catch {};
                    continue;
                }
                if (cur_code != null and !resp.daily_exhausted) {
                    const now_failover: f64 = @floatFromInt(Io.Clock.real.now(eng.io).toSeconds());
                    var chosen_idx: ?usize = null;
                    for (1..eng.endpoints.len) |step_k| {
                        const cand_idx = (cur_ep_idx + step_k) % eng.endpoints.len;
                        const cand_ep = eng.endpoints[cand_idx];
                        var cand_ok = true;
                        if (eng.or_daily_exhausted.load(.acquire) and std.mem.eql(u8, cand_ep.provider, "openrouter") and std.mem.endsWith(u8, cand_ep.id, ":free")) {
                            cand_ok = false;
                        }
                        if (std.mem.eql(u8, cand_ep.provider, "groq") and ((cur_code != null and cur_code.?.len > 8500) or (eng.running_by_house.get(cand_ep.id) orelse 0) >= 1)) {
                            cand_ok = false;
                        }
                        if (houses_obj.get(cand_ep.id)) |chv| {
                            if (chv == .object) {
                                if (chv.object.get("retired")) |rv| {
                                    if (rv == .bool and rv.bool) cand_ok = false;
                                }
                                if (jsonFloat(chv.object.get("cooldown_until")) > now_failover) cand_ok = false;
                                const cp = jsonFloat(chv.object.get("pass"));
                                const cf = jsonFloat(chv.object.get("fail"));
                                if (cf >= 8.0 and cp * 12.0 < cf) cand_ok = false;
                            }
                        }
                        if (cand_ok) {
                            chosen_idx = cand_idx;
                            break;
                        }
                    }
                    if (chosen_idx) |next_idx| {
                        const next_ep = eng.endpoints[next_idx];
                        if (eng.running_by_house.getPtr(ep.id)) |ap| {
                            if (ap.* > 0) ap.* -= 1;
                        }
                        const next_act = eng.running_by_house.get(next_ep.id) orelse 0;
                        eng.running_by_house.put(eng.gpa, next_ep.id, next_act + 1) catch {};
                        cur_ep_idx = next_idx;
                        ep = next_ep;
                        eng.mutex.unlock();
                        eng.io.sleep(.fromSeconds(3), .awake) catch {};
                        continue;
                    } else if (!resp.house_daily_exhausted) {
                        eng.mutex.unlock();
                        eng.io.sleep(.fromSeconds(22), .awake) catch {};
                        continue;
                    }
                }
                eng.mutex.unlock();
                break;
            }
            eng.mutex.lock();
            if (eng.state_root.object.getPtr("houses").?.object.getPtr(ep.id)) |hv_ok| {
                if (hv_ok.* == .object) {
                    putJsonInt(eng.state_arena.allocator(), &hv_ok.object, "consec_api_err", 0) catch {};
                }
            }
            eng.mutex.unlock();
            any_llm_turn_ok = true;
            turns_used += 1;

            var next_code_opt: ?[]u8 = null;
            if (cur_code) |prev_c| {
                next_code_opt = applySearchReplaceBlocks(eng.gpa, prev_c, resp.content) catch null;
            }
            if (next_code_opt == null) {
                next_code_opt = extractZigCode(eng.gpa, resp.content) catch null;
            }
            if (next_code_opt == null) {
                if (last_feedback) |lf| eng.gpa.free(lf);
                last_feedback = eng.gpa.dupe(u8, "Response did not contain valid `<<<<<<< SEARCH ... >>>>>>> REPLACE` blocks or a ```zig ... ``` module.") catch null;
                continue;
            }
            var extracted = next_code_opt.?;

            if (parseTopicHeader(extracted) == null) {
                const with_hdr = std.fmt.allocPrint(eng.gpa, "//! TOPIC: [{s}] {s}\n{s}", .{ claim.primary.area, claim.primary.title, extracted }) catch extracted;
                if (with_hdr.ptr != extracted.ptr) eng.gpa.free(extracted);
                extracted = with_hdr;
            }

            if (cur_code) |cc| eng.gpa.free(cc);
            cur_code = extracted;

            Io.Dir.cwd().writeFile(eng.io, .{ .sub_path = main_zig_p, .data = cur_code.? }) catch break;

            if (std.process.run(eng.gpa, eng.io, .{
                .argv = &.{ eng.zig_exe, "fmt", main_zig_p },
                .timeout = .{ .duration = .{ .raw = .fromSeconds(25), .clock = .awake } },
            })) |fr| {
                eng.gpa.free(fr.stdout);
                eng.gpa.free(fr.stderr);
                if (Io.Dir.cwd().readFileAlloc(eng.io, main_zig_p, eng.gpa, .limited(2 * 1024 * 1024))) |formatted| {
                    eng.gpa.free(cur_code.?);
                    cur_code = formatted;
                } else |_| {}
            } else |_| {}

            var self_res = grader.gradeSubmission(eng.gpa, eng.io, eng.zig_exe, eng.work_dir, sub_dir, .official, &eng.corpus) catch break;
            defer self_res.deinit(eng.gpa);

            if (self_res.passed) {
                break;
            } else {
                if (last_feedback) |lf| eng.gpa.free(lf);
                last_feedback = std.fmt.allocPrint(eng.gpa, "{s}\n{s}", .{ self_res.why, self_res.compiler_out }) catch null;
            }
        }

        const elapsed_s = @max(1, Io.Clock.real.now(eng.io).toSeconds() - started_s);

        if (cur_code == null or (preloaded_broken and !any_llm_turn_ok)) {
            eng.mutex.lock();
            const topics_obj = &eng.state_root.object.getPtr("topics").?.object;
            if (topics_obj.getPtr(tid)) |tv| {
                if (tv.* == .object) _ = tv.object.fetchOrderedRemove("owner");
            }
            if (eng.running_by_house.getPtr(ep.id)) |act_ptr| {
                if (act_ptr.* > 0) act_ptr.* -= 1;
            }
            if (!api_aborted) {
                const sa = eng.state_arena.allocator();
                const houses_obj = &eng.state_root.object.getPtr("houses").?.object;
                if (houses_obj.getPtr(ep.id)) |hv| {
                    if (hv.* == .object) {
                        putJsonInt(sa, &hv.object, "fail", jsonInt(hv.object.get("fail")) + 1) catch {};
                        putJsonInt(sa, &hv.object, "attempts", jsonInt(hv.object.get("attempts")) + 1) catch {};
                    }
                }
                eng.logEventLocked("no-code", aid, ath_name, ep.house, ep.id, tid, "turns produced no Zig code");
            }
            eng.saveStateAndBoardLocked();
            eng.mutex.unlock();
            continue;
        }

        var sha_hex: [64]u8 = undefined;
        sha256Hex(cur_code.?, &sha_hex);
        const created_dir = std.fmt.allocPrint(eng.gpa, "{s}/created/{s}/{s}_{s}", .{ eng.stadium_dir, tid, aid, sha_hex[0..12] }) catch continue;
        defer eng.gpa.free(created_dir);
        Io.Dir.cwd().createDirPath(eng.io, created_dir) catch {};
        const created_main = std.fmt.allocPrint(eng.gpa, "{s}/main.zig", .{created_dir}) catch continue;
        defer eng.gpa.free(created_main);
        Io.Dir.cwd().writeFile(eng.io, .{ .sub_path = created_main, .data = cur_code.? }) catch {};

        var off_res = grader.gradeSubmission(eng.gpa, eng.io, eng.zig_exe, eng.work_dir, created_dir, .official, &eng.corpus) catch grader.GradeResult{
            .passed = false,
            .why = eng.gpa.dupe(u8, "internal grader error") catch &.{},
        };
        defer off_res.deinit(eng.gpa);

        var actual_area = claim.primary.area;
        var actual_title = claim.primary.title;
        if (parseTopicHeader(cur_code.?)) |th| {
            actual_area = @constCast(th.area);
            actual_title = @constCast(th.title);
        }

        const now_verdict = Io.Clock.real.now(eng.io).toSeconds();
        var iso_buf: [32]u8 = undefined;
        const iso_str = formatIsoUtc(&iso_buf, now_verdict);

        if (off_res.passed and off_res.mine_grams.len > 0) {
            const npy_p = std.fmt.allocPrint(eng.gpa, "{s}/accepted/{s}_{s}_{s}.npy", .{ eng.stadium_dir, tid, aid, sha_hex[0..8] }) catch null;
            if (npy_p) |np| {
                defer eng.gpa.free(np);
                grader.writeNpyU64File(eng.io, np, off_res.mine_grams) catch {};
            }
            var lbl_buf: [64]u8 = undefined;
            const lbl = std.fmt.bufPrint(&lbl_buf, "{s}_{s}_{s}", .{ tid, aid, sha_hex[0..8] }) catch tid;
            eng.corpus.addAccepted(lbl, off_res.mine_grams) catch {};
        }

        {
            var v_out: Io.Writer.Allocating = .init(eng.gpa);
            defer v_out.deinit();
            var jw: std.json.Stringify = .{ .writer = &v_out.writer, .options = .{ .whitespace = .indent_1 } };
            if (blk: {
                jw.beginObject() catch break :blk false;
                jw.objectField("task") catch break :blk false;
                jw.write(tid) catch break :blk false;
                jw.objectField("lane") catch break :blk false;
                jw.write("create") catch break :blk false;
                jw.objectField("ath") catch break :blk false;
                jw.write(aid) catch break :blk false;
                jw.objectField("name") catch break :blk false;
                jw.write(ath_name) catch break :blk false;
                jw.objectField("house") catch break :blk false;
                jw.write(ep.house) catch break :blk false;
                jw.objectField("model") catch break :blk false;
                var mfull_buf: [160]u8 = undefined;
                const mfull = std.fmt.bufPrint(&mfull_buf, "{s}/{s}", .{ ep.provider, ep.id }) catch ep.id;
                jw.write(mfull) catch break :blk false;
                jw.objectField("provider") catch break :blk false;
                jw.write(ep.provider) catch break :blk false;
                jw.objectField("variant") catch break :blk false;
                jw.write("low") catch break :blk false;
                jw.objectField("sha256") catch break :blk false;
                jw.write(&sha_hex) catch break :blk false;
                jw.objectField("secs") catch break :blk false;
                jw.write(elapsed_s) catch break :blk false;
                jw.objectField("tool_calls") catch break :blk false;
                jw.write(turns_used) catch break :blk false;
                jw.objectField("llm_in") catch break :blk false;
                jw.write(total_li) catch break :blk false;
                jw.objectField("llm_out") catch break :blk false;
                jw.write(total_lo) catch break :blk false;
                jw.objectField("t") catch break :blk false;
                jw.write(iso_str) catch break :blk false;
                jw.objectField("card") catch break :blk false;
                jw.beginObject() catch break :blk false;
                jw.objectField("id") catch break :blk false;
                jw.write(tid) catch break :blk false;
                jw.objectField("area") catch break :blk false;
                jw.write(actual_area) catch break :blk false;
                jw.objectField("title") catch break :blk false;
                jw.write(actual_title) catch break :blk false;
                jw.endObject() catch break :blk false;
                jw.objectField("verdict") catch break :blk false;
                jw.write(if (off_res.passed) "pass" else "fail") catch break :blk false;
                if (!off_res.passed) {
                    jw.objectField("why") catch break :blk false;
                    jw.write(off_res.why) catch break :blk false;
                    if (off_res.compiler_out.len > 0) {
                        jw.objectField("out") catch break :blk false;
                        jw.write(off_res.compiler_out) catch break :blk false;
                    }
                }
                jw.objectField("tests") catch break :blk false;
                jw.write(off_res.tests) catch break :blk false;
                jw.objectField("asserts") catch break :blk false;
                jw.write(off_res.asserts) catch break :blk false;
                jw.objectField("mutation") catch break :blk false;
                jw.write(off_res.mutation) catch break :blk false;
                jw.objectField("mutants") catch break :blk false;
                jw.write(off_res.mutants) catch break :blk false;
                jw.objectField("lines") catch break :blk false;
                jw.write(off_res.lines) catch break :blk false;
                jw.objectField("bytes") catch break :blk false;
                jw.write(off_res.bytes) catch break :blk false;
                jw.objectField("zlib_ratio") catch break :blk false;
                jw.write(off_res.zlib_ratio) catch break :blk false;
                jw.objectField("tokens") catch break :blk false;
                jw.write(off_res.tokens) catch break :blk false;
                jw.objectField("corpus_overlap") catch break :blk false;
                jw.write(off_res.corpus_overlap) catch break :blk false;
                jw.endObject() catch break :blk false;
                v_out.writer.writeByte('\n') catch break :blk false;
                break :blk true;
            }) {
                if (std.fmt.allocPrint(eng.gpa, "{s}/verdicts/{s}_{s}_{d}.json", .{ eng.stadium_dir, tid, aid, now_verdict })) |vp| {
                    defer eng.gpa.free(vp);
                    Io.Dir.cwd().writeFile(eng.io, .{ .sub_path = vp, .data = v_out.written() }) catch {};
                } else |_| {}
            }
        }

        var trigger_export = false;
        eng.mutex.lock();
        {
            const sa = eng.state_arena.allocator();
            if (eng.running_by_house.getPtr(ep.id)) |act_ptr| {
                if (act_ptr.* > 0) act_ptr.* -= 1;
            }
            const topics_obj = &eng.state_root.object.getPtr("topics").?.object;
            if (topics_obj.getPtr(tid)) |tv| {
                if (tv.* == .object) {
                    _ = tv.object.fetchOrderedRemove("owner");
                    _ = tv.object.fetchOrderedRemove("pending");
                    if (off_res.passed) {
                        if (!tv.object.contains("passed")) {
                            tv.object.put(sa, sa.dupe(u8, "passed") catch "passed", .{ .array = std.json.Array.init(sa) }) catch {};
                        }
                        if (tv.object.getPtr("passed")) |pv| {
                            if (pv.* == .array) {
                                var pobj: std.json.ObjectMap = .empty;
                                putJsonStr(sa, &pobj, "ath", aid) catch {};
                                putJsonStr(sa, &pobj, "house", ep.house) catch {};
                                putJsonStr(sa, &pobj, "sha256", &sha_hex) catch {};
                                putJsonInt(sa, &pobj, "tokens", @intCast(off_res.tokens)) catch {};
                                pv.array.append(.{ .object = pobj }) catch {};
                            }
                        }
                    } else {
                        if (!tv.object.contains("fails")) {
                            tv.object.put(sa, sa.dupe(u8, "fails") catch "fails", .{ .object = .empty }) catch {};
                        }
                        if (tv.object.getPtr("fails")) |fv| {
                            if (fv.* == .object) {
                                putJsonInt(sa, &fv.object, aid, jsonInt(fv.object.get(aid)) + 1) catch {};
                            }
                        }
                    }
                }
            }

            const houses_obj = &eng.state_root.object.getPtr("houses").?.object;
            if (houses_obj.getPtr(ep.id)) |hv| {
                if (hv.* == .object) {
                    putJsonInt(sa, &hv.object, "consec_api_err", 0) catch {};
                    putJsonInt(sa, &hv.object, "secs", jsonInt(hv.object.get("secs")) + elapsed_s) catch {};
                    putJsonInt(sa, &hv.object, "llm_in", jsonInt(hv.object.get("llm_in")) + @as(i64, @intCast(total_li))) catch {};
                    putJsonInt(sa, &hv.object, "llm_out", jsonInt(hv.object.get("llm_out")) + @as(i64, @intCast(total_lo))) catch {};
                    putJsonInt(sa, &hv.object, "attempts", jsonInt(hv.object.get("attempts")) + 1) catch {};
                    if (off_res.passed) {
                        putJsonInt(sa, &hv.object, "pass", jsonInt(hv.object.get("pass")) + 1) catch {};
                        putJsonFloat(sa, &hv.object, "tokens", jsonFloat(hv.object.get("tokens")) + @as(f64, @floatFromInt(off_res.tokens))) catch {};
                        putJsonFloat(sa, &hv.object, "mut_sum", jsonFloat(hv.object.get("mut_sum")) + off_res.mutation) catch {};
                    } else {
                        putJsonInt(sa, &hv.object, "fail", jsonInt(hv.object.get("fail")) + 1) catch {};
                    }
                }
            }

            const aths_obj = &eng.state_root.object.getPtr("athletes").?.object;
            if (aths_obj.getPtr(aid)) |av| {
                if (av.* == .object) {
                    if (off_res.passed) {
                        putJsonFloat(sa, &av.object, "points", jsonFloat(av.object.get("points")) + @as(f64, @floatFromInt(off_res.tokens))) catch {};
                        putJsonStr(sa, &av.object, "last_area", actual_area) catch {};
                    }
                    if (av.object.getPtr("lane")) |lv| {
                        if (lv.* == .object) {
                            if (lv.object.getPtr("create")) |cv| {
                                if (cv.* == .object) {
                                    putJsonInt(sa, &cv.object, "secs", jsonInt(cv.object.get("secs")) + elapsed_s) catch {};
                                    putJsonInt(sa, &cv.object, "llm_in", jsonInt(cv.object.get("llm_in")) + @as(i64, @intCast(total_li))) catch {};
                                    putJsonInt(sa, &cv.object, "llm_out", jsonInt(cv.object.get("llm_out")) + @as(i64, @intCast(total_lo))) catch {};
                                    putJsonInt(sa, &cv.object, "attempts", jsonInt(cv.object.get("attempts")) + 1) catch {};
                                    if (off_res.passed) {
                                        putJsonInt(sa, &cv.object, "pass", jsonInt(cv.object.get("pass")) + 1) catch {};
                                        putJsonFloat(sa, &cv.object, "tokens", jsonFloat(cv.object.get("tokens")) + @as(f64, @floatFromInt(off_res.tokens))) catch {};
                                    } else {
                                        putJsonInt(sa, &cv.object, "fail", jsonInt(cv.object.get("fail")) + 1) catch {};
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (off_res.passed) {
                var det_buf: [160]u8 = undefined;
                const det = std.fmt.bufPrint(&det_buf, "create +{d} tok, {d} tests, mutation {d:.2}, {d}s ({d} turns)", .{
                    off_res.tokens,
                    off_res.tests,
                    off_res.mutation,
                    elapsed_s,
                    turns_used,
                }) catch "PASS";
                eng.logEventLocked("PASS", aid, ath_name, ep.house, ep.id, tid, det);
                eng.passes_since_export += 1;
                if (eng.passes_since_export >= 3) {
                    eng.passes_since_export = 0;
                    trigger_export = true;
                }
            } else {
                const clip_w = off_res.why[0..@min(140, off_res.why.len)];
                eng.logEventLocked("fail", aid, ath_name, ep.house, ep.id, tid, clip_w);
            }
            eng.saveStateAndBoardLocked();
        }
        eng.mutex.unlock();

        if (trigger_export) {
            runExportAll(eng.gpa, eng.io, eng.stadium_dir, eng.export_dir, eng.topics) catch {};
        }
    }
}

fn loadTopicsList(gpa: Allocator, io: Io, topics_path: []const u8) ![]TopicCard {
    const raw = try Io.Dir.cwd().readFileAlloc(io, topics_path, gpa, .limited(16 * 1024 * 1024));
    defer gpa.free(raw);

    var list: std.ArrayList(TopicCard) = .empty;
    errdefer list.deinit(gpa);

    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |ln| {
        const tr = std.mem.trim(u8, ln, " \t\r");
        if (tr.len < 2) continue;
        var parsed = std.json.parseFromSlice(std.json.Value, gpa, tr, .{}) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const o = parsed.value.object;
        const id_s = jsonStr(o.get("id"), "");
        if (id_s.len == 0) continue;
        try list.append(gpa, .{
            .id = try gpa.dupe(u8, id_s),
            .area = try gpa.dupe(u8, jsonStr(o.get("area"), "systems")),
            .title = try gpa.dupe(u8, jsonStr(o.get("title"), "")),
            .wave = if (o.get("wave") != null) jsonInt(o.get("wave")) else 1,
        });
    }
    return list.toOwnedSlice(gpa);
}

fn loadOrInitState(sa: Allocator, io: Io, state_path: []const u8) !std.json.Value {
    if (Io.Dir.cwd().readFileAlloc(io, state_path, sa, .limited(64 * 1024 * 1024))) |state_raw| {
        var parsed = try std.json.parseFromSliceLeaky(std.json.Value, sa, state_raw, .{});
        if (parsed == .object) {
            if (!parsed.object.contains("houses")) try parsed.object.put(sa, try sa.dupe(u8, "houses"), .{ .object = .empty });
            if (!parsed.object.contains("athletes")) try parsed.object.put(sa, try sa.dupe(u8, "athletes"), .{ .object = .empty });
            if (!parsed.object.contains("topics")) try parsed.object.put(sa, try sa.dupe(u8, "topics"), .{ .object = .empty });
            return parsed;
        }
    } else |_| {}

    var root: std.json.ObjectMap = .empty;
    try putJsonFloat(sa, &root, "start", @floatFromInt(Io.Clock.real.now(io).toSeconds()));
    try root.put(sa, try sa.dupe(u8, "houses"), .{ .object = .empty });
    try root.put(sa, try sa.dupe(u8, "athletes"), .{ .object = .empty });
    try root.put(sa, try sa.dupe(u8, "topics"), .{ .object = .empty });
    return .{ .object = root };
}

fn ensureHouseInState(sa: Allocator, houses_obj: *std.json.ObjectMap, spec: EndpointSpec) !void {
    if (houses_obj.getPtr(spec.id)) |hv| {
        if (hv.* == .object) {
            try putJsonStr(sa, &hv.object, "house", spec.house);
            try putJsonStr(sa, &hv.object, "provider", spec.provider);
            try putJsonBool(sa, &hv.object, "retired", false);
            try putJsonInt(sa, &hv.object, "consec_api_err", 0);
            if (!hv.object.contains("variant")) try putJsonStr(sa, &hv.object, "variant", "low");
            return;
        }
    }
    var hobj: std.json.ObjectMap = .empty;
    try putJsonStr(sa, &hobj, "house", spec.house);
    try putJsonStr(sa, &hobj, "variant", "low");
    try putJsonStr(sa, &hobj, "provider", spec.provider);
    try putJsonInt(sa, &hobj, "pass", 0);
    try putJsonInt(sa, &hobj, "fail", 0);
    try putJsonInt(sa, &hobj, "cut", 0);
    try putJsonFloat(sa, &hobj, "tokens", 0.0);
    try putJsonFloat(sa, &hobj, "mut_sum", 0.0);
    try putJsonInt(sa, &hobj, "secs", 0);
    try putJsonInt(sa, &hobj, "llm_in", 0);
    try putJsonInt(sa, &hobj, "llm_out", 0);
    try putJsonInt(sa, &hobj, "attempts", 0);
    try putJsonInt(sa, &hobj, "api_errors", 0);
    try putJsonInt(sa, &hobj, "consec_api_err", 0);
    try putJsonFloat(sa, &hobj, "cooldown_until", 0.0);
    try putJsonBool(sa, &hobj, "retired", false);
    try houses_obj.put(sa, try sa.dupe(u8, spec.id), .{ .object = hobj });
}

fn ensureAthleteInState(sa: Allocator, aths_obj: *std.json.ObjectMap, aid: []const u8, name: []const u8, home_model: []const u8) !void {
    if (aths_obj.contains(aid)) return;
    var cobj: std.json.ObjectMap = .empty;
    try putJsonInt(sa, &cobj, "pass", 0);
    try putJsonInt(sa, &cobj, "fail", 0);
    try putJsonInt(sa, &cobj, "cut", 0);
    try putJsonFloat(sa, &cobj, "tokens", 0.0);
    try putJsonInt(sa, &cobj, "secs", 0);
    try putJsonInt(sa, &cobj, "llm_in", 0);
    try putJsonInt(sa, &cobj, "llm_out", 0);
    try putJsonInt(sa, &cobj, "attempts", 0);

    var lobj: std.json.ObjectMap = .empty;
    try lobj.put(sa, try sa.dupe(u8, "create"), .{ .object = cobj });

    var aobj: std.json.ObjectMap = .empty;
    try putJsonStr(sa, &aobj, "name", name);
    try putJsonFloat(sa, &aobj, "points", 0.0);
    try putJsonInt(sa, &aobj, "flags", 0);
    try aobj.put(sa, try sa.dupe(u8, "busy"), .null);
    try putJsonStr(sa, &aobj, "home_model", home_model);
    try putJsonStr(sa, &aobj, "last_model", home_model);
    try aobj.put(sa, try sa.dupe(u8, "lane"), .{ .object = lobj });

    try aths_obj.put(sa, try sa.dupe(u8, aid), .{ .object = aobj });
}

fn printUsage() void {
    std.debug.print(
        \\usage:
        \\  forge run [options]
        \\  forge board [--topics <path>] [--out-dir <dir>]
        \\  forge export [--topics <path>] [--out-dir <dir>]
        \\
        \\options:
        \\  --zig-exe <path>       Path to Zig 0.17.0 binary (default: $ZIG_EXE or "zig")
        \\  --topics <path>        Topics JSONL file (default: "benchmark/topics.jsonl")
        \\  --out-dir <dir>        Output root directory (default: ".olympics-out")
        \\  --corpus-grams <path>  Optional sorted u64 .npy 13-gram corpus index
        \\  --workers <N>          Parallel worker threads (default: 6)
        \\  --max-requests <N>     Maximum HTTP requests per run (default: 500)
        \\  --budget-s <N>         Wall-clock run budget in seconds (default: 6300)
        \\  --skip-or              Skip OpenRouter endpoints
        \\
    , .{});
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var cmd: []const u8 = "run";
    var zig_exe_opt: ?[]const u8 = null;
    var topics_path: []const u8 = "benchmark/topics.jsonl";
    var out_dir: []const u8 = ".olympics-out";
    var corpus_grams_opt: ?[]const u8 = null;
    var n_workers: usize = 6;
    var max_requests: usize = 500;
    var budget_s: i64 = 6300;
    var skip_or = false;

    var ai: usize = 1;
    while (ai < args.len) : (ai += 1) {
        const s = args[ai];
        if (std.mem.eql(u8, s, "--help") or std.mem.eql(u8, s, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, s, "run") or std.mem.eql(u8, s, "board") or std.mem.eql(u8, s, "export")) {
            cmd = s;
        } else if (std.mem.eql(u8, s, "--skip-or")) {
            skip_or = true;
        } else if (std.mem.eql(u8, s, "--zig-exe") and ai + 1 < args.len) {
            zig_exe_opt = args[ai + 1];
            ai += 1;
        } else if (std.mem.eql(u8, s, "--topics") and ai + 1 < args.len) {
            topics_path = args[ai + 1];
            ai += 1;
        } else if (std.mem.eql(u8, s, "--out-dir") and ai + 1 < args.len) {
            out_dir = args[ai + 1];
            ai += 1;
        } else if (std.mem.eql(u8, s, "--corpus-grams") and ai + 1 < args.len) {
            corpus_grams_opt = args[ai + 1];
            ai += 1;
        } else if (std.mem.eql(u8, s, "--workers") and ai + 1 < args.len) {
            n_workers = try std.fmt.parseInt(usize, args[ai + 1], 10);
            ai += 1;
        } else if (std.mem.eql(u8, s, "--max-requests") and ai + 1 < args.len) {
            max_requests = try std.fmt.parseInt(usize, args[ai + 1], 10);
            ai += 1;
        } else if (std.mem.eql(u8, s, "--budget-s") and ai + 1 < args.len) {
            budget_s = try std.fmt.parseInt(i64, args[ai + 1], 10);
            ai += 1;
        }
    }

    const zig_exe: []const u8 = zig_exe_opt orelse blk: {
        if (init.environ_map.get("ZIG_EXE")) |env_zig| {
            const tr = std.mem.trim(u8, env_zig, " \t\r\n");
            if (tr.len > 0) break :blk tr;
        }
        break :blk "zig";
    };

    const stadium_dir = try std.fmt.allocPrint(gpa, "{s}/stadium", .{out_dir});
    defer gpa.free(stadium_dir);
    const pub_dir = try std.fmt.allocPrint(gpa, "{s}/public", .{out_dir});
    defer gpa.free(pub_dir);
    const work_dir = try std.fmt.allocPrint(gpa, "{s}/work", .{out_dir});
    defer gpa.free(work_dir);
    const export_dir = try std.fmt.allocPrint(gpa, "{s}/export", .{out_dir});
    defer gpa.free(export_dir);

    for ([_][]const u8{ out_dir, stadium_dir, pub_dir, work_dir, export_dir }) |d| {
        Io.Dir.cwd().createDirPath(io, d) catch {};
    }

    const topics = try loadTopicsList(gpa, io, topics_path);
    defer {
        for (topics) |tp| {
            gpa.free(tp.id);
            gpa.free(tp.area);
            gpa.free(tp.title);
        }
        gpa.free(topics);
    }

    if (std.mem.eql(u8, cmd, "export")) {
        try runExportAll(gpa, io, stadium_dir, export_dir, topics);
        return;
    }

    var state_arena = std.heap.ArenaAllocator.init(gpa);
    defer state_arena.deinit();
    const sa = state_arena.allocator();

    const state_p = try std.fmt.allocPrint(sa, "{s}/state.json", .{stadium_dir});
    const state_root = try loadOrInitState(sa, io, state_p);

    if (std.mem.eql(u8, cmd, "board")) {
        try generateBoardMd(sa, io, state_root, topics, stadium_dir, pub_dir, null);
        std.debug.print("[forge board] Updated {s}/board.md\n", .{pub_dir});
        return;
    }

    // Resolve provider credentials (zero echo; wiped on exit).
    const or_key = try resolveKey(sa, io, init.environ_map, "OPENROUTER_API_KEY");
    const nv_key = try resolveKey(sa, io, init.environ_map, "NVIDIA_API_KEY");
    const cb_key = try resolveKey(sa, io, init.environ_map, "CEREBRAS_API_KEY");
    const gq_key = try resolveKey(sa, io, init.environ_map, "GROQ_API_KEY");
    const cs_key = try resolveKey(sa, io, init.environ_map, "CODESTRAL_API_KEY");
    const gm_key = try resolveKey(sa, io, init.environ_map, "GEMINI_API_KEY");

    defer {
        if (or_key) |k| @memset(k, 0);
        if (nv_key) |k| @memset(k, 0);
        if (cb_key) |k| @memset(k, 0);
        if (gq_key) |k| @memset(k, 0);
        if (cs_key) |k| @memset(k, 0);
        if (gm_key) |k| @memset(k, 0);
    }

    var ep_list: std.ArrayList(EndpointSpec) = .empty;
    defer ep_list.deinit(gpa);

    const or_url = "https://openrouter.ai/api/v1/chat/completions";
    if (!skip_or) {
        if (or_key) |k| {
            const or_specs = [_]EndpointSpec{
                .{ .id = "particle-ai/particle-1:free", .house = "OR-Particle-1", .provider = "openrouter", .endpoint_url = or_url, .bearer_key = k, .max_tokens = 65536 },
                .{ .id = "google/gemma-4-31b-it:free", .house = "OR-Gemma-4-31B", .provider = "openrouter", .endpoint_url = or_url, .bearer_key = k, .max_tokens = 32768, .use_or_reasoning = false },
                .{ .id = "google/gemma-4-26b-a4b-it:free", .house = "OR-Gemma-4-26B", .provider = "openrouter", .endpoint_url = or_url, .bearer_key = k, .max_tokens = 32768, .use_or_reasoning = false },
                .{ .id = "inclusionai/ling-3.2-flash:free", .house = "OR-Ling-3.2", .provider = "openrouter", .endpoint_url = or_url, .bearer_key = k, .max_tokens = 32768, .use_or_reasoning = false },
                .{ .id = "recursive/flint-v1.0:free", .house = "OR-Flint-1.0", .provider = "openrouter", .endpoint_url = or_url, .bearer_key = k, .max_tokens = 24576 },
                .{ .id = "nvidia/nemotron-3.5-super-vl:free", .house = "NV-Nemotron-Super", .provider = "openrouter", .endpoint_url = or_url, .bearer_key = k, .max_tokens = 65536 },
                .{ .id = "nvidia/nemotron-3-ultra-550b-a55b:free", .house = "NV-Nemotron-550B", .provider = "openrouter", .endpoint_url = or_url, .bearer_key = k, .max_tokens = 64000 },
                .{ .id = "nvidia/nemotron-3.5-lightning:free", .house = "NV-Nemotron-Ltn", .provider = "openrouter", .endpoint_url = or_url, .bearer_key = k, .max_tokens = 64000 },
            };
            try ep_list.appendSlice(gpa, &or_specs);
        }
    }
    if (gm_key) |k| {
        const gm_url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";
        const gm_specs = [_]EndpointSpec{
            .{ .id = "gemini-4-hydrogen", .house = "GM-Gemini-4-Hydrogen", .provider = "gemini", .endpoint_url = gm_url, .bearer_key = k, .max_tokens = 65536, .use_or_reasoning = false, .use_reasoning_effort_low = true },
            .{ .id = "gemini-3.8-flash", .house = "GM-Gemini-3.8-Flash", .provider = "gemini", .endpoint_url = gm_url, .bearer_key = k, .max_tokens = 65536, .use_or_reasoning = false, .use_reasoning_effort_low = true },
            .{ .id = "gemini-3.7-flash", .house = "GM-Gemini-3.7-Flash", .provider = "gemini", .endpoint_url = gm_url, .bearer_key = k, .max_tokens = 65536, .use_or_reasoning = false, .use_reasoning_effort_low = true },
            .{ .id = "gemini-3.6-flash", .house = "GM-Gemini-3.6-Flash", .provider = "gemini", .endpoint_url = gm_url, .bearer_key = k, .max_tokens = 65536, .use_or_reasoning = false, .use_reasoning_effort_low = true },
            .{ .id = "gemini-3-flash-preview", .house = "GM-Gemini-3-Flash", .provider = "gemini", .endpoint_url = gm_url, .bearer_key = k, .max_tokens = 65536, .use_or_reasoning = false, .use_reasoning_effort_low = true },
            .{ .id = "gemini-3.5-flash", .house = "GM-Gemini-3.5-Flash", .provider = "gemini", .endpoint_url = gm_url, .bearer_key = k, .max_tokens = 65536, .use_or_reasoning = false, .use_reasoning_effort_low = true },
            .{ .id = "gemini-2.5-flash", .house = "GM-Gemini-2.5-Flash", .provider = "gemini", .endpoint_url = gm_url, .bearer_key = k, .max_tokens = 65536, .use_or_reasoning = false, .use_reasoning_effort_low = true },
            .{ .id = "gemini-3.1-flash-lite", .house = "GM-Gemini-3.1-Lite", .provider = "gemini", .endpoint_url = gm_url, .bearer_key = k, .max_tokens = 65536, .use_or_reasoning = false, .use_reasoning_effort_low = true },
            .{ .id = "gemini-3.5-flash-lite", .house = "GM-Gemini-3.5-Lite", .provider = "gemini", .endpoint_url = gm_url, .bearer_key = k, .max_tokens = 65536, .use_or_reasoning = false, .use_reasoning_effort_low = true },
        };
        try ep_list.appendSlice(gpa, &gm_specs);
    }
    if (gq_key) |k| {
        const gq_url = "https://api.groq.com/openai/v1/chat/completions";
        const gq_specs = [_]EndpointSpec{
            .{ .id = "openai/gpt-oss-120b", .house = "GQ-GPT-OSS-120B", .provider = "groq", .endpoint_url = gq_url, .bearer_key = k, .max_tokens = 6144, .use_or_reasoning = false, .use_reasoning_effort_low = true },
        };
        try ep_list.appendSlice(gpa, &gq_specs);
    }
    if (cb_key) |k| {
        try ep_list.append(gpa, .{
            .id = "qwen-3-32b",
            .house = "Cerebras-Direct",
            .provider = "cerebras",
            .endpoint_url = "https://api.cerebras.ai/v1/chat/completions",
            .bearer_key = k,
            .max_tokens = 16384,
            .use_or_reasoning = false,
        });
    }
    if (cs_key) |k| {
        try ep_list.append(gpa, .{
            .id = "codestral-latest",
            .house = "Codestral-Direct",
            .provider = "codestral",
            .endpoint_url = "https://codestral.mistral.ai/v1/chat/completions",
            .bearer_key = k,
            .max_tokens = 16384,
            .use_or_reasoning = false,
        });
    }

    if (ep_list.items.len == 0) {
        std.debug.print("FATAL: No provider API keys found in environment (OPENROUTER_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, CEREBRAS_API_KEY, CODESTRAL_API_KEY).\n", .{});
        return error.NoProviderEndpoints;
    }

    // Release stale locks in `state.json` and register Houses + Athletes.
    {
        const now_start_s = Io.Clock.real.now(io).toSeconds();
        const now_start_f: f64 = @floatFromInt(now_start_s);
        const pst_reset_f: f64 = @floatFromInt(@divTrunc(now_start_s - 8 * 3600, 86400) * 86400 + 8 * 3600);
        const houses_obj = &state_root.object.getPtr("houses").?.object;
        for (ep_list.items) |ep| {
            try ensureHouseInState(sa, houses_obj, ep);
            if (houses_obj.getPtr(ep.id)) |hvp| {
                if (hvp.* == .object) {
                    const cd_u = jsonFloat(hvp.object.get("cooldown_until"));
                    const rem_cd = cd_u - now_start_f;
                    const crossed_gemini_pst_reset = std.mem.eql(u8, ep.provider, "gemini") and (cd_u - 10800.0 < pst_reset_f) and (now_start_f >= pst_reset_f);
                    if (crossed_gemini_pst_reset or std.mem.eql(u8, ep.provider, "groq") or (rem_cd < 1900.0 and (jsonInt(hvp.object.get("pass")) > jsonInt(hvp.object.get("fail")) or !std.mem.eql(u8, ep.provider, "openrouter")))) {
                        putJsonFloat(sa, &hvp.object, "cooldown_until", 0.0) catch {};
                        putJsonInt(sa, &hvp.object, "consec_api_err", 0) catch {};
                    }
                    if ((std.mem.eql(u8, ep.id, "openai/gpt-oss-120b") or std.mem.eql(u8, ep.id, "gemini-3.5-flash-lite")) and jsonInt(hvp.object.get("pass")) == 0 and jsonInt(hvp.object.get("fail")) <= 5) {
                        putJsonInt(sa, &hvp.object, "fail", 0) catch {};
                    }
                }
            }
        }
        const aths_obj = &state_root.object.getPtr("athletes").?.object;
        for (0..n_workers) |wi| {
            var abuf: [16]u8 = undefined;
            const aid = try std.fmt.bufPrint(&abuf, "or{d:0>2}", .{wi + 1});
            const aname = ATHLETE_NAMES[wi % ATHLETE_NAMES.len];
            const home_m = ep_list.items[wi % ep_list.items.len].id;
            try ensureAthleteInState(sa, aths_obj, aid, aname, home_m);
        }
        const topics_obj = &state_root.object.getPtr("topics").?.object;
        var tit = topics_obj.iterator();
        while (tit.next()) |entry| {
            if (entry.value_ptr.* != .object) continue;
            _ = entry.value_ptr.*.object.fetchOrderedRemove("owner");
            _ = entry.value_ptr.*.object.fetchOrderedRemove("pending");
        }
    }

    for ([_][]const u8{ "logs", "verdicts", "created", "accepted" }) |sub| {
        const dp = try std.fmt.allocPrint(sa, "{s}/{s}", .{ stadium_dir, sub });
        Io.Dir.cwd().createDirPath(io, dp) catch {};
    }

    const accepted_dir = try std.fmt.allocPrint(sa, "{s}/accepted", .{stadium_dir});
    var corpus = try grader.CorpusIndex.init(gpa, io, corpus_grams_opt, &.{accepted_dir});
    defer corpus.deinit(io);

    std.debug.print(
        "[forge] Zig 0.17.0 Multi-Provider Engine online! endpoints={d} workers={d} max_requests={d} budget_s={d} gram_u={d} accepted_fingerprints={d}\n",
        .{ ep_list.items.len, n_workers, max_requests, budget_s, corpus.gram_u.len, corpus.accepted.items.len },
    );

    var topic_by_id: std.StringHashMapUnmanaged(TopicCard) = .empty;
    defer topic_by_id.deinit(gpa);
    for (topics) |tp| try topic_by_id.put(gpa, tp.id, tp);

    var eng = ForgeEngine{
        .gpa = gpa,
        .state_arena = &state_arena,
        .io = io,
        .zig_exe = zig_exe,
        .stadium_dir = stadium_dir,
        .pub_dir = pub_dir,
        .work_dir = work_dir,
        .export_dir = export_dir,
        .topics = topics,
        .topic_by_id = topic_by_id,
        .endpoints = ep_list.items,
        .corpus = corpus,
        .state_root = state_root,
        .max_requests = max_requests,
        .deadline_ts = Io.Clock.real.now(io).toSeconds() + budget_s,
    };
    defer eng.running_by_house.deinit(gpa);

    eng.mutex.lock();
    eng.saveStateAndBoardLocked();
    eng.mutex.unlock();

    var threads = try gpa.alloc(std.Thread, n_workers);
    defer gpa.free(threads);

    for (0..n_workers) |wi| {
        threads[wi] = try std.Thread.spawn(.{}, workerLoop, .{ &eng, wi });
        io.sleep(.fromMilliseconds(350), .awake) catch {};
    }
    for (threads) |th| th.join();

    eng.mutex.lock();
    eng.saveStateAndBoardLocked();
    eng.mutex.unlock();
    try runExportAll(gpa, io, stadium_dir, export_dir, topics);
    std.debug.print("[forge] Run complete! Total HTTP requests used: {d}\n", .{eng.requests_used.load(.acquire)});
}

// ---------------- Unit Tests (`zig test src/forge.zig`) ----------------

test "applySearchReplaceBlocks applies exact single block, multi-block, and rejects misses" {
    const gpa = std.testing.allocator;
    const orig =
        \\const std = @import("std");
        \\pub fn add(a: i32, b: i32) i32 {
        \\    return a - b;
        \\}
        \\pub fn mul(a: i32, b: i32) i32 {
        \\    return a + b;
        \\}
    ;

    // 1. Single exact match
    const patch1 =
        \\Fix sign in add:
        \\<<<<<<< SEARCH
        \\    return a - b;
        \\=======
        \\    return a + b;
        \\>>>>>>> REPLACE
    ;
    const res1 = (try applySearchReplaceBlocks(gpa, orig, patch1)).?;
    defer gpa.free(res1);
    try std.testing.expect(std.mem.find(u8, res1, "return a - b;") == null);
    try std.testing.expect(std.mem.find(u8, res1, "pub fn add(a: i32, b: i32) i32 {\n    return a + b;\n}") != null);

    // 2. Multi-block sequential patch (including CRLF line endings in patch response)
    const patch2 =
        "<<<<<<< SEARCH\r\n" ++
        "    return a - b;\r\n" ++
        "=======\r\n" ++
        "    return a + b;\r\n" ++
        ">>>>>>> REPLACE\r\n" ++
        "<<<<<<< SEARCH\n" ++
        "pub fn mul(a: i32, b: i32) i32 {\n" ++
        "    return a + b;\n" ++
        "=======\n" ++
        "pub fn mul(a: i32, b: i32) i32 {\n" ++
        "    return a * b;\n" ++
        ">>>>>>> REPLACE\n";
    const res2 = (try applySearchReplaceBlocks(gpa, orig, patch2)).?;
    defer gpa.free(res2);
    try std.testing.expect(std.mem.find(u8, res2, "return a * b;") != null);
    try std.testing.expect(std.mem.find(u8, res2, "return a - b;") == null);

    // 3. Failed match returns null without leaking
    const patch_miss =
        \\<<<<<<< SEARCH
        \\    return nonexistent_var;
        \\=======
        \\    return 0;
        \\>>>>>>> REPLACE
    ;
    try std.testing.expect((try applySearchReplaceBlocks(gpa, orig, patch_miss)) == null);
}

test "formatNumberedLines aligns 1-based line numbers cleanly" {
    const gpa = std.testing.allocator;
    const src = "const a = 1;\nconst b = 2;\nreturn a + b;";
    const formatted = try formatNumberedLines(gpa, src);
    defer gpa.free(formatted);
    const expected =
        \\   1 | const a = 1;
        \\   2 | const b = 2;
        \\   3 | return a + b;
        \\
    ;
    try std.testing.expectEqualSlices(u8, expected, formatted);
}

test "redactOrgIds scrubs provider organization tokens while preserving surrounding text" {
    const gpa = std.testing.allocator;

    const sample = "Rate limit exceeded for org_TestAlpha123 on tier; billing account \"org_TestBeta987\" paused";
    const cleaned = try redactOrgIds(gpa, sample);
    defer gpa.free(cleaned);
    try std.testing.expectEqualSlices(
        u8,
        "Rate limit exceeded for org_redacted on tier; billing account \"org_redacted\" paused",
        cleaned,
    );

    // Idempotency on already redacted output
    const cleaned2 = try redactOrgIds(gpa, cleaned);
    defer gpa.free(cleaned2);
    try std.testing.expectEqualSlices(u8, cleaned, cleaned2);

    // Start/end boundaries and non-matching substrings (4+ char tail required, word boundary excludes `_`)
    const edge = "org_A123 mid reorg_9999 my_org_name trailing org_ end org_Z999";
    const edge_clean = try redactOrgIds(gpa, edge);
    defer gpa.free(edge_clean);
    try std.testing.expectEqualSlices(u8, "org_redacted mid reorg_9999 my_org_name trailing org_ end org_redacted", edge_clean);
}

test "HB-3 regression: redactSensitive scrubs case-insensitive org IDs, API keys, Bearer tokens, active keys, and prevents curl -K injection / 479B cap" {
    const gpa = std.testing.allocator;

    // Case-insensitive + hyphenated org IDs
    const cases = [_]struct { in: []const u8, expect_absent: []const u8 }{
        .{ .in = "err for ORG_ABC12345 limit", .expect_absent = "ORG_ABC12345" },
        .{ .in = "err for Org_Abc12345 limit", .expect_absent = "Org_Abc12345" },
        .{ .in = "err for org_abc-12345-xyz limit", .expect_absent = "12345-xyz" },
        .{ .in = "Incorrect API key provided: sk-or-v1-secret987654321", .expect_absent = "sk-or-v1" },
        .{ .in = "API key not valid: AIzaSyDemoSecretKey123456", .expect_absent = "AIzaSy" },
        .{ .in = "Invalid key gsk_liveSecretKey987654", .expect_absent = "gsk_live" },
        .{ .in = "Unauthorized nvapi-secretToken123456", .expect_absent = "nvapi-secret" },
        .{ .in = "Token hf_aBcDeFgHiJkLmNoPqRsTuVwXyZ123456 rejected", .expect_absent = "hf_aBc" },
        .{ .in = "Token gho_1234567890abcdefghij rejected", .expect_absent = "gho_1234" },
        .{ .in = "Token ghp_1234567890abcdefghij rejected", .expect_absent = "ghp_1234" },
        .{ .in = "Token github_pat_11ABCDEFG_1234567890 rejected", .expect_absent = "github_pat_" },
        .{ .in = "Bad key csk-1234567890abcdefghij", .expect_absent = "csk-1234" },
        .{ .in = "Bad key xai-1234567890abcdefghij", .expect_absent = "xai-1234" },
        .{ .in = "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig failed", .expect_absent = "eyJhbGci" },
    };
    for (cases) |c| {
        const out = try redactSensitive(gpa, c.in);
        defer gpa.free(out);
        try std.testing.expect(std.mem.find(u8, out, c.expect_absent) == null);
        // Idempotent
        const out2 = try redactSensitive(gpa, out);
        defer gpa.free(out2);
        try std.testing.expectEqualSlices(u8, out, out2);
    }

    // L-1: word-boundary preservation for identifier `my_org_name`
    const safe_ident = "const my_org_name = 1;";
    const safe_out = try redactSensitive(gpa, safe_ident);
    defer gpa.free(safe_out);
    try std.testing.expectEqualSlices(u8, safe_ident, safe_out);

    // Active custom bearer key scrubbing
    const custom_err = try redactSensitiveWithKey(gpa, "Rejected token rawCustomSecret999888 on upstream", "rawCustomSecret999888");
    defer gpa.free(custom_err);
    try std.testing.expect(std.mem.find(u8, custom_err, "rawCustomSecret999888") == null);

    // curl -K - injection defense
    try std.testing.expectError(error.InvalidBearerKey, formatCurlAuthConfig(gpa, ""));
    try std.testing.expectError(error.InvalidBearerKey, formatCurlAuthConfig(gpa, "foo\"\nuser-agent = \"INJECTED"));
    try std.testing.expectError(error.InvalidBearerKey, formatCurlAuthConfig(gpa, "foo\r\nbar"));
    try std.testing.expectError(error.InvalidBearerKey, formatCurlAuthConfig(gpa, "foo\\bar"));

    // >479B long key succeeds cleanly (dynamic allocation)
    const long_key = try gpa.alloc(u8, 1024);
    defer gpa.free(long_key);
    @memset(long_key, 'A');
    const cfg = try formatCurlAuthConfig(gpa, long_key);
    defer {
        @memset(cfg, 0);
        gpa.free(cfg);
    }
    try std.testing.expect(cfg.len > 1024);
    try std.testing.expect(std.mem.startsWith(u8, cfg, "header = \"Authorization: Bearer "));
}

test "HB-4 regression: applySearchReplaceBlocks handles multiline CRLF, ======= comments, missing =======, and non-clobbering sequential blocks" {
    const gpa = std.testing.allocator;

    // 1. Multi-line CRLF patch applied to LF file
    const lf_orig =
        "const std = @import(\"std\");\n" ++
        "pub fn add(a: i32, b: i32) i32 {\n" ++
        "    return a - b;\n" ++
        "}\n";
    const crlf_multi =
        "<<<<<<< SEARCH\r\n" ++
        "pub fn add(a: i32, b: i32) i32 {\r\n" ++
        "    return a - b;\r\n" ++
        "}\r\n" ++
        "=======\r\n" ++
        "pub fn add(a: i32, b: i32) i32 {\r\n" ++
        "    return a + b;\r\n" ++
        "}\r\n" ++
        ">>>>>>> REPLACE\r\n";
    const r_crlf = (try applySearchReplaceBlocks(gpa, lf_orig, crlf_multi)).?;
    defer gpa.free(r_crlf);
    try std.testing.expect(std.mem.find(u8, r_crlf, "return a + b;") != null);
    try std.testing.expect(std.mem.find(u8, r_crlf, "\r") == null);

    // 2. Code containing `// ================` banner is NOT mistaken for `=======` marker
    const banner_orig =
        "const std = @import(\"std\");\n" ++
        "// ================\n" ++
        "pub fn add(a: i32, b: i32) i32 {\n" ++
        "    return a + b;\n" ++
        "}\n";
    const banner_patch =
        \\<<<<<<< SEARCH
        \\// ================
        \\pub fn add(a: i32, b: i32) i32 {
        \\=======
        \\// --- updated ---
        \\pub fn add(a: i32, b: i32) i32 {
        \\>>>>>>> REPLACE
    ;
    const r_banner = (try applySearchReplaceBlocks(gpa, banner_orig, banner_patch)).?;
    defer gpa.free(r_banner);
    try std.testing.expect(std.mem.find(u8, r_banner, "// --- updated ---") != null);
    try std.testing.expect(std.mem.find(u8, r_banner, "=======") == null);

    // 3. Missing `=======` standalone fails cleanly, and missing `=======` in block 1 does NOT swallow valid block 2
    const broken_only =
        \\<<<<<<< SEARCH
        \\pub fn add(a: i32, b: i32) i32 {
        \\>>>>>>> REPLACE
    ;
    try std.testing.expect((try applySearchReplaceBlocks(gpa, lf_orig, broken_only)) == null);

    const broken_then_valid =
        \\<<<<<<< SEARCH
        \\missing separator in block 1
        \\>>>>>>> REPLACE
        \\<<<<<<< SEARCH
        \\    return a - b;
        \\=======
        \\    return a + b;
        \\>>>>>>> REPLACE
    ;
    const r_blk2 = (try applySearchReplaceBlocks(gpa, lf_orig, broken_then_valid)).?;
    defer gpa.free(r_blk2);
    try std.testing.expect(std.mem.find(u8, r_blk2, "return a + b;") != null);

    // 4. Cascade / overlapping sequential blocks match original code without clobbering earlier replacements
    const cascade_orig =
        "pub fn add(a: i32, b: i32) i32 {\n" ++
        "    return a - b;\n" ++
        "}\n" ++
        "pub fn mul(a: i32, b: i32) i32 {\n" ++
        "    return a + b;\n" ++
        "}\n";
    const cascade_patch =
        \\<<<<<<< SEARCH
        \\    return a - b;
        \\=======
        \\    return a + b;
        \\>>>>>>> REPLACE
        \\<<<<<<< SEARCH
        \\    return a + b;
        \\=======
        \\    return a * b;
        \\>>>>>>> REPLACE
    ;
    const r_casc = (try applySearchReplaceBlocks(gpa, cascade_orig, cascade_patch)).?;
    defer gpa.free(r_casc);
    try std.testing.expect(std.mem.find(u8, r_casc, "pub fn add(a: i32, b: i32) i32 {\n    return a + b;\n}") != null);
    try std.testing.expect(std.mem.find(u8, r_casc, "pub fn mul(a: i32, b: i32) i32 {\n    return a * b;\n}") != null);
}

test "formatIsoUtc formats exact UTC timestamps with Z suffix" {
    var buf: [32]u8 = undefined;
    try std.testing.expectEqualSlices(u8, "1970-01-01T00:00:00Z", formatIsoUtc(&buf, 0));
    try std.testing.expectEqualSlices(u8, "2026-11-27T16:17:42Z", formatIsoUtc(&buf, 1795796262));
}

test "parseTopicHeader extracts domain and title from line 1 doc comment" {
    const src = "//! TOPIC: [numerics] Fast Walsh-Hadamard Transform\nconst std = @import(\"std\");\n";
    const hdr = parseTopicHeader(src).?;
    try std.testing.expectEqualSlices(u8, "numerics", hdr.area);
    try std.testing.expectEqualSlices(u8, "Fast Walsh-Hadamard Transform", hdr.title);
    try std.testing.expect(parseTopicHeader("const std = @import(\"std\");\n") == null);
}
