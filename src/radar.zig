//! radar.zig — Pure Zig 0.17.0 Multi-Provider Quota & Stealth-Alpha Radar.
//!
//! Queries OpenRouter (`/api/v1/key`, `/api/v1/credits`, `/api/v1/models`) and detects
//! NVIDIA NIM, Cerebras, Groq, Codestral, Gemini, and OpenCode credentials with zero secret
//! exposure: API keys are piped via `curl -K -` stdin and never appear in `argv`, disk, stdout,
//! or logs.
//!
//! Usage:
//!   radar [--append] [--out .olympics-out/quota_ledger.jsonl] [--probe]

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;

const curl_exe = if (builtin.os.tag == .windows) "curl.exe" else "curl";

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

fn formatIsoUtc(buf: *[32]u8, unix_secs: i64) []const u8 {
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
            if (i + 4 < input.len and std.ascii.eqlIgnoreCase(input[i .. i + 4], "org_")) {
                var end = i + 4;
                while (end < input.len and isTokenTailChar(input[end])) : (end += 1) {}
                if (end - (i + 4) >= 4) {
                    try out.appendSlice(gpa, "org_redacted");
                    i = end;
                    continue;
                }
            }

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

/// Execute `curl` passing `Authorization: Bearer <key>` over stdin (`-K -`) so secrets
/// never appear in `argv`, disk files, stdout, or logs.
pub fn curlGetJson(gpa: Allocator, io: Io, url: []const u8, bearer_key: ?[]const u8, timeout_s: i64) ![]u8 {
    var curl_cfg_opt: ?[]u8 = null;
    if (bearer_key) |k| {
        curl_cfg_opt = try formatCurlAuthConfig(gpa, k);
    }
    defer if (curl_cfg_opt) |cfg| {
        @memset(cfg, 0);
        gpa.free(cfg);
    };

    var tbuf: [16]u8 = undefined;
    const t_str = try std.fmt.bufPrint(&tbuf, "{d}", .{timeout_s});

    var child = try std.process.spawn(io, .{
        .argv = if (curl_cfg_opt != null)
            &.{ curl_exe, "-sS", "--max-time", t_str, "-K", "-", url }
        else
            &.{ curl_exe, "-sS", "--max-time", t_str, url },
        .stdin = if (curl_cfg_opt != null) .pipe else .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
        .create_no_window = true,
    });
    defer child.kill(io);

    if (curl_cfg_opt) |cfg| {
        if (child.stdin) |stdin_f| {
            stdin_f.writeStreamingAll(io, cfg) catch {};
            stdin_f.close(io);
            child.stdin = null;
        }
    }

    var mr_buf: Io.File.MultiReader.Buffer(2) = undefined;
    var mr: Io.File.MultiReader = undefined;
    mr.init(gpa, io, mr_buf.toStreams(), &.{ child.stdout.?, child.stderr.? });
    defer mr.deinit();

    const deadline: Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(timeout_s + 5), .clock = .awake } };
    while (mr.fill(4096, deadline)) |_| {} else |err| switch (err) {
        error.EndOfStream => {},
        else => |e| return e,
    }
    try mr.checkAnyError();
    const term = try child.wait(io);
    const out = try mr.toOwnedSlice(0);
    errdefer gpa.free(out);
    const err_s = try mr.toOwnedSlice(1);
    defer gpa.free(err_s);

    if (!term.success() and out.len == 0) return error.CurlFailed;
    return out;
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

fn isZeroPrice(v: ?std.json.Value) bool {
    const val = v orelse return false;
    return switch (val) {
        .integer => |i| i == 0,
        .float => |f| f == 0.0,
        .string => |s| std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "0.0") or std.mem.eql(u8, s, "0.00"),
        .number_string => |s| (std.fmt.parseFloat(f64, s) catch 1.0) == 0.0,
        else => false,
    };
}

fn extractModelIds(a: Allocator, raw: []const u8, out_list: *std.ArrayList([]const u8), filter_sub: ?[]const u8, max_items: usize) void {
    const parsed = std.json.parseFromSlice(std.json.Value, a, raw, .{}) catch return;
    if (parsed.value != .object) return;
    const arr = parsed.value.object.get("data") orelse return;
    if (arr != .array) return;
    for (arr.array.items) |item| {
        if (item != .object) continue;
        const id_v = item.object.get("id") orelse continue;
        if (id_v != .string) continue;
        const mid = id_v.string;
        if (filter_sub) |sub| {
            if (std.mem.find(u8, mid, sub) == null) continue;
        }
        out_list.append(a, mid) catch return;
        if (out_list.items.len >= max_items) break;
    }
}

fn probeChatModel(
    a: Allocator,
    io: Io,
    scratch_dir: []const u8,
    provider: []const u8,
    url: []const u8,
    bearer_key: []const u8,
    model_id: []const u8,
    max_toks: usize,
    use_reasoning_effort_low: bool,
) void {
    var payload_out: Io.Writer.Allocating = .init(a);
    var jw: std.json.Stringify = .{ .writer = &payload_out.writer };
    jw.beginObject() catch return;
    jw.objectField("model") catch return;
    jw.write(model_id) catch return;
    jw.objectField("max_tokens") catch return;
    jw.write(max_toks) catch return;
    jw.objectField("temperature") catch return;
    jw.write(@as(f64, 0.2)) catch return;
    jw.objectField("stream") catch return;
    jw.write(true) catch return;
    if (use_reasoning_effort_low) {
        jw.objectField("reasoning_effort") catch return;
        jw.write("low") catch return;
    }
    jw.objectField("messages") catch return;
    jw.beginArray() catch return;
    jw.beginObject() catch return;
    jw.objectField("role") catch return;
    jw.write("user") catch return;
    jw.objectField("content") catch return;
    jw.write("Reply with ONLY: ok") catch return;
    jw.endObject() catch return;
    jw.endArray() catch return;
    jw.endObject() catch return;

    Io.Dir.cwd().createDirPath(io, scratch_dir) catch {};
    const req_p = std.fmt.allocPrint(a, "{s}/probe_req.json", .{scratch_dir}) catch return;
    const at_req = std.fmt.allocPrint(a, "@{s}", .{req_p}) catch return;
    Io.Dir.cwd().writeFile(io, .{ .sub_path = req_p, .data = payload_out.written() }) catch return;
    defer Io.Dir.cwd().deleteFile(io, req_p) catch {};

    const curl_cfg = formatCurlAuthConfig(a, bearer_key) catch return;
    defer {
        @memset(curl_cfg, 0);
        a.free(curl_cfg);
    }

    const t0 = Io.Clock.awake.now(io).toMilliseconds();
    var child = std.process.spawn(io, .{
        .argv = &.{
            curl_exe,
            "-sS",
            "--max-time",
            "15",
            "-K",
            "-",
            "-H",
            "Content-Type: application/json",
            "--data-binary",
            at_req,
            url,
        },
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
        .create_no_window = true,
    }) catch return;
    defer child.kill(io);

    if (child.stdin) |stdin_f| {
        stdin_f.writeStreamingAll(io, curl_cfg) catch {};
        stdin_f.close(io);
        child.stdin = null;
    }

    var mr_buf: Io.File.MultiReader.Buffer(2) = undefined;
    var mr: Io.File.MultiReader = undefined;
    mr.init(a, io, mr_buf.toStreams(), &.{ child.stdout.?, child.stderr.? });
    defer mr.deinit();
    const deadline: Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(18), .clock = .awake } };
    while (mr.fill(4096, deadline)) |_| {} else |_| {}
    _ = child.wait(io) catch {};
    const dt_ms = Io.Clock.awake.now(io).toMilliseconds() - t0;

    const out = mr.toOwnedSlice(0) catch return;
    const tr = std.mem.trim(u8, out, " \t\r\n");
    const has_sse = std.mem.startsWith(u8, tr, "data:") or std.mem.startsWith(u8, tr, ":");
    const has_content = std.mem.find(u8, tr, "\"content\"") != null;
    const raw_sample = tr[0..@min(180, tr.len)];
    const safe_sample = redactSensitiveWithKey(a, raw_sample, bearer_key) catch raw_sample;
    std.debug.print("[PROBE] {s:<8} | {s:<38} | max={d:<5} | {d:>5}ms | sse={any} content={any} | {s}\n", .{
        provider, model_id, max_toks, dt_ms, has_sse, has_content, safe_sample,
    });
}

fn printUsage() void {
    std.debug.print(
        \\usage: radar [options]
        \\  --append       Append JSON snapshot to ledger file
        \\  --out <path>   Ledger output path for --append (default: ".olympics-out/quota_ledger.jsonl")
        \\  --probe        Send live lightweight health probes to configured chat endpoints
        \\
    , .{});
}

pub fn main(init: std.process.Init) !void {
    var arena_state = std.heap.ArenaAllocator.init(init.gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);

    var append_ledger = false;
    var run_probe = false;
    var out_path: []const u8 = ".olympics-out/quota_ledger.jsonl";

    var ai: usize = 1;
    while (ai < args.len) : (ai += 1) {
        const arg = args[ai];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, arg, "--append")) {
            append_ledger = true;
        } else if (std.mem.eql(u8, arg, "--probe")) {
            run_probe = true;
        } else if (std.mem.eql(u8, arg, "--out") and ai + 1 < args.len) {
            out_path = args[ai + 1];
            ai += 1;
        }
    }

    const or_key = try resolveKey(a, io, init.environ_map, "OPENROUTER_API_KEY");
    const nv_key = try resolveKey(a, io, init.environ_map, "NVIDIA_API_KEY");
    const cb_key = try resolveKey(a, io, init.environ_map, "CEREBRAS_API_KEY");
    const gq_key = try resolveKey(a, io, init.environ_map, "GROQ_API_KEY");
    const cs_key = try resolveKey(a, io, init.environ_map, "CODESTRAL_API_KEY");
    const gm_key = try resolveKey(a, io, init.environ_map, "GEMINI_API_KEY");
    const oc_env_key = try resolveKey(a, io, init.environ_map, "OPENCODE_API_KEY");

    defer {
        if (or_key) |k| @memset(k, 0);
        if (nv_key) |k| @memset(k, 0);
        if (cb_key) |k| @memset(k, 0);
        if (gq_key) |k| @memset(k, 0);
        if (cs_key) |k| @memset(k, 0);
        if (gm_key) |k| @memset(k, 0);
        if (oc_env_key) |k| @memset(k, 0);
    }

    if (run_probe) {
        const scratch_dir = std.fs.path.dirname(out_path) orelse ".olympics-out";
        if (gm_key) |k| {
            const gm_u = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions";
            const gm_cands = [_][]const u8{
                "gemini-4-hydrogen",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite-preview",
            };
            for (gm_cands) |m| probeChatModel(a, io, scratch_dir, "gemini", gm_u, k, m, 32768, true);
        }
        if (gq_key) |k| {
            const gq_u = "https://api.groq.com/openai/v1/chat/completions";
            probeChatModel(a, io, scratch_dir, "groq", gq_u, k, "openai/gpt-oss-120b", 2048, false);
        }
        return;
    }

    var vault_online = false;
    if (curlGetJson(a, io, "http://127.0.0.1:41999/health", null, 3)) |vh| {
        if (std.mem.find(u8, vh, "true") != null or std.mem.find(u8, vh, "ok") != null or vh.len > 2) {
            vault_online = true;
        }
    } else |_| {}

    var or_present = false;
    var is_free_tier = true;
    var daily_free_cap: usize = 0;
    var usage_daily: f64 = 0.0;
    var limit_rem: f64 = 0.0;
    var wallet_total: f64 = 0.0;
    var wallet_used: f64 = 0.0;
    var free_models_count: usize = 0;
    var nvidia_free_models: std.ArrayList([]const u8) = .empty;
    var stealth_zero_models: std.ArrayList([]const u8) = .empty;
    var all_free_models: std.ArrayList([]const u8) = .empty;

    if (or_key) |k| {
        or_present = true;
        if (curlGetJson(a, io, "https://openrouter.ai/api/v1/key", k, 15)) |key_raw| {
            if (std.json.parseFromSlice(std.json.Value, a, key_raw, .{})) |parsed| {
                if (parsed.value == .object) {
                    if (parsed.value.object.get("data")) |d| {
                        if (d == .object) {
                            if (d.object.get("is_free_tier")) |ift| {
                                if (ift == .bool) is_free_tier = ift.bool;
                            }
                            daily_free_cap = if (!is_free_tier) 1000 else 50;
                            usage_daily = jsonFloat(d.object.get("usage_daily"));
                            limit_rem = jsonFloat(d.object.get("limit_remaining"));
                        }
                    }
                }
            } else |_| {}
        } else |_| {}

        if (curlGetJson(a, io, "https://openrouter.ai/api/v1/credits", k, 15)) |cred_raw| {
            if (std.json.parseFromSlice(std.json.Value, a, cred_raw, .{})) |parsed| {
                if (parsed.value == .object) {
                    if (parsed.value.object.get("data")) |d| {
                        if (d == .object) {
                            wallet_total = jsonFloat(d.object.get("total_credits"));
                            wallet_used = jsonFloat(d.object.get("total_usage"));
                        }
                    }
                }
            } else |_| {}
        } else |_| {}

        if (curlGetJson(a, io, "https://openrouter.ai/api/v1/models", k, 20)) |mod_raw| {
            if (std.json.parseFromSlice(std.json.Value, a, mod_raw, .{})) |parsed| {
                if (parsed.value == .object) {
                    if (parsed.value.object.get("data")) |arr| {
                        if (arr == .array) {
                            for (arr.array.items) |item| {
                                if (item != .object) continue;
                                const id_v = item.object.get("id") orelse continue;
                                if (id_v != .string) continue;
                                const mid = id_v.string;
                                const pr_v = item.object.get("pricing") orelse continue;
                                if (pr_v != .object) continue;
                                if (isZeroPrice(pr_v.object.get("prompt")) and isZeroPrice(pr_v.object.get("completion"))) {
                                    if (std.mem.endsWith(u8, mid, ":free")) {
                                        free_models_count += 1;
                                        try all_free_models.append(a, mid);
                                        if (std.mem.startsWith(u8, mid, "nvidia/")) {
                                            try nvidia_free_models.append(a, mid);
                                        }
                                    } else if (!std.mem.eql(u8, mid, "openrouter/free") and !std.mem.startsWith(u8, mid, "openrouter/bodybuilder")) {
                                        try stealth_zero_models.append(a, mid);
                                    }
                                }
                            }
                        }
                    }
                }
            } else |_| {}
        } else |_| {}
    }

    var nv_models: std.ArrayList([]const u8) = .empty;
    var gq_models: std.ArrayList([]const u8) = .empty;
    var gm_models: std.ArrayList([]const u8) = .empty;

    if (nv_key) |k| {
        if (curlGetJson(a, io, "https://integrate.api.nvidia.com/v1/models", k, 20)) |mraw| {
            extractModelIds(a, mraw, &nv_models, null, 250);
        } else |_| {}
    }
    if (gq_key) |k| {
        if (curlGetJson(a, io, "https://api.groq.com/openai/v1/models", k, 15)) |mraw| {
            extractModelIds(a, mraw, &gq_models, null, 100);
        } else |_| {}
    }
    if (gm_key) |k| {
        if (curlGetJson(a, io, "https://generativelanguage.googleapis.com/v1beta/openai/models", k, 15)) |mraw| {
            extractModelIds(a, mraw, &gm_models, null, 100);
        } else |_| {}
    }

    const unix_ts = Io.Clock.real.now(io).toSeconds();
    var ts_buf: [32]u8 = undefined;
    const utc_ts = formatIsoUtc(&ts_buf, unix_ts);

    var out: Io.Writer.Allocating = .init(a);
    var jw: std.json.Stringify = .{ .writer = &out.writer };
    try jw.beginObject();
    try jw.objectField("unix_ts");
    try jw.write(unix_ts);
    try jw.objectField("timestamp_utc");
    try jw.write(utc_ts);
    try jw.objectField("engine");
    try jw.write("radar.zig (Zig 0.17.0)");

    try jw.objectField("openrouter");
    try jw.beginObject();
    try jw.objectField("configured");
    try jw.write(or_present);
    try jw.objectField("pro_free_tier_unlocked");
    try jw.write(!is_free_tier);
    try jw.objectField("daily_free_request_cap");
    try jw.write(daily_free_cap);
    try jw.objectField("wallet_credits_total_usd");
    try jw.write(@round(wallet_total * 100.0) / 100.0);
    try jw.objectField("wallet_remaining_usd");
    try jw.write(@round((wallet_total - wallet_used) * 100.0) / 100.0);
    try jw.objectField("key_limit_remaining_usd");
    try jw.write(@round(limit_rem * 1000.0) / 1000.0);
    try jw.objectField("usage_daily_usd");
    try jw.write(@round(usage_daily * 10000.0) / 10000.0);
    try jw.objectField("free_models_count");
    try jw.write(free_models_count);
    try jw.objectField("nvidia_free_models");
    try jw.write(nvidia_free_models.items);
    try jw.objectField("stealth_zero_cost_models");
    try jw.write(stealth_zero_models.items);
    try jw.objectField("free_models");
    try jw.write(all_free_models.items);
    try jw.endObject();

    try jw.objectField("opencode");
    try jw.beginObject();
    try jw.objectField("vault_daemon_online");
    try jw.write(vault_online);
    try jw.objectField("env_key_present");
    try jw.write(oc_env_key != null);
    try jw.endObject();

    try jw.objectField("direct_providers");
    try jw.beginObject();
    try jw.objectField("nvidia_nim_direct");
    try jw.write(nv_key != null);
    try jw.objectField("nvidia_models_count");
    try jw.write(nv_models.items.len);
    try jw.objectField("nvidia_models");
    try jw.write(nv_models.items);
    try jw.objectField("cerebras_direct");
    try jw.write(cb_key != null);
    try jw.objectField("groq_direct");
    try jw.write(gq_key != null);
    try jw.objectField("groq_models_count");
    try jw.write(gq_models.items.len);
    try jw.objectField("groq_models");
    try jw.write(gq_models.items);
    try jw.objectField("codestral_direct");
    try jw.write(cs_key != null);
    try jw.objectField("gemini_direct");
    try jw.write(gm_key != null);
    try jw.objectField("gemini_models_count");
    try jw.write(gm_models.items.len);
    try jw.objectField("gemini_models");
    try jw.write(gm_models.items);
    try jw.endObject();

    try jw.endObject();

    if (append_ledger) {
        if (std.fs.path.dirname(out_path)) |parent| {
            if (parent.len > 0) Io.Dir.cwd().createDirPath(io, parent) catch {};
        }
        var lf = try Io.Dir.cwd().createFile(io, out_path, .{ .read = true, .truncate = false });
        defer lf.close(io);
        const st = try lf.stat(io);
        try lf.writePositionalAll(io, out.written(), st.size);
        try lf.writePositionalAll(io, "\n", st.size + out.written().len);
    }

    var stdout_buf: [4096]u8 = undefined;
    var fw = Io.File.stdout().writer(io, &stdout_buf);
    try fw.interface.writeAll(out.written());
    try fw.interface.writeByte('\n');
    try fw.interface.flush();
}

test "HB-3 regression: radar redactSensitive and formatCurlAuthConfig prevent leaks, injection, and >479B truncation" {
    const gpa = std.testing.allocator;

    const s1 = try redactSensitive(gpa, "ORG_TEST9999 my_org_name sk-or-v1-secret123456 Bearer eyJabc.def.ghi");
    defer gpa.free(s1);
    try std.testing.expectEqualSlices(u8, "org_redacted my_org_name <redacted-key> Bearer <redacted>", s1);

    const s2 = try redactSensitiveWithKey(gpa, "echoed customKey_778899", "customKey_778899");
    defer gpa.free(s2);
    try std.testing.expect(std.mem.find(u8, s2, "customKey_778899") == null);

    try std.testing.expectError(error.InvalidBearerKey, formatCurlAuthConfig(gpa, "bad\"\nuser-agent = \"pwn"));
    try std.testing.expectError(error.InvalidBearerKey, formatCurlAuthConfig(gpa, "bad\\key"));
    try std.testing.expectError(error.InvalidBearerKey, formatCurlAuthConfig(gpa, "bad\r\nkey"));

    const big_key = try gpa.alloc(u8, 800);
    defer gpa.free(big_key);
    @memset(big_key, 'Z');
    const cfg = try formatCurlAuthConfig(gpa, big_key);
    defer {
        @memset(cfg, 0);
        gpa.free(cfg);
    }
    try std.testing.expect(cfg.len > 800);
}
