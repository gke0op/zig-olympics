//! autopublish.zig — Pure Zig 0.17.0 Hands-Free Auto-Publisher for GitHub Pages + Hugging Face.
//!
//! Designed to run unattended on a schedule (e.g. Windows Task Scheduler / cron / systemd timer):
//!   1. Acquires an exclusive lock file (`.autopublish.lock`, auto-reaping stale locks > 30 min).
//!   2. Runs `sync_site` strictly read-only against `--source` (gated by its SIMD leak self-audit;
//!      any failure or leak aborts immediately with zero git/HF mutations).
//!   3. Checks whether actual tournament telemetry changed (passes, fails, cuts, verdicts, ingots,
//!      episodes) vs `.autopublish.state` so zero empty timestamp-only spam commits are ever created.
//!   4. Commits & pushes `README.md`, `data/`, `docs/` to GitHub (auto-deploying GitHub Pages).
//!   5. Uploads `dist/ingot-zig-olympics/` to Hugging Face (`--hf-repo`) only when dataset counts
//!      or digests changed.
//!   6. Persists `.autopublish.state` only after all enabled remote publishes succeed (so offline
//!      ticks automatically retry cleanly on the next schedule).
//!
//! Usage:
//!   autopublish --source <olympics_dir> [--repo <dir>] [--sync-exe <path>] [--zig-exe <path>]
//!               [--git-exe <path>] [--hf-exe <path>] [--hf-repo <owner/dataset>]
//!               [--git-remote <origin>] [--git-branch <main>] [--log <path>] [--dry-run]

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;

const STALE_LOCK_SECS: i64 = 30 * 60;

pub const TelemetryFingerprint = struct {
    passes: u64 = 0,
    fails: u64 = 0,
    cuts: u64 = 0,
    verified_tokens: u64 = 0,
    ingots_count: u64 = 0,
    verdicts_count: u64 = 0,
    episodes_count: u64 = 0,

    pub fn eql(a: TelemetryFingerprint, b: TelemetryFingerprint) bool {
        return a.passes == b.passes and
            a.fails == b.fails and
            a.cuts == b.cuts and
            a.verified_tokens == b.verified_tokens and
            a.ingots_count == b.ingots_count and
            a.verdicts_count == b.verdicts_count and
            a.episodes_count == b.episodes_count;
    }

    pub fn formatStateLine(self: TelemetryFingerprint, buf: *[256]u8) ![]const u8 {
        return std.fmt.bufPrint(
            buf,
            "passes={d} fails={d} cuts={d} tokens={d} ingots={d} verdicts={d} episodes={d}\n",
            .{
                self.passes,
                self.fails,
                self.cuts,
                self.verified_tokens,
                self.ingots_count,
                self.verdicts_count,
                self.episodes_count,
            },
        );
    }
};

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) u64 {
    const v = obj.get(key) orelse return 0;
    return switch (v) {
        .integer => |i| if (i > 0) @intCast(i) else 0,
        .float => |f| if (std.math.isFinite(f) and f >= 0.0 and f <= 1e18) @intFromFloat(@round(f)) else 0,
        else => 0,
    };
}

pub fn parseTelemetryFingerprint(gpa: Allocator, leaderboard_json: []const u8, commentary_json: ?[]const u8) !TelemetryFingerprint {
    var fp: TelemetryFingerprint = .{};
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, leaderboard_json, .{});
    defer parsed.deinit();

    if (parsed.value == .object) {
        const root = parsed.value.object;
        if (root.get("totals")) |tv| {
            if (tv == .object) {
                fp.passes = jsonU64(tv.object, "passes");
                fp.fails = jsonU64(tv.object, "fails");
                fp.cuts = jsonU64(tv.object, "cuts");
                fp.verified_tokens = jsonU64(tv.object, "verified_tokens");
            }
        }
        if (root.get("dataset")) |dv| {
            if (dv == .object) {
                fp.ingots_count = jsonU64(dv.object, "ingots_count");
                fp.verdicts_count = jsonU64(dv.object, "verdicts_count");
            }
        }
    }

    if (commentary_json) |cj| {
        if (std.json.parseFromSlice(std.json.Value, gpa, cj, .{})) |cp| {
            defer cp.deinit();
            if (cp.value == .object) {
                if (cp.value.object.get("episodes")) |ev| {
                    if (ev == .array) fp.episodes_count = ev.array.items.len;
                }
            }
        } else |_| {}
    }

    return fp;
}

pub fn parseStateLine(raw: []const u8) ?TelemetryFingerprint {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    var fp: TelemetryFingerprint = .{};
    var found_any = false;
    var it = std.mem.tokenizeAny(u8, trimmed, " \t\r\n");
    while (it.next()) |tok| {
        const eq = std.mem.findScalar(u8, tok, '=') orelse continue;
        const k = tok[0..eq];
        const val = std.fmt.parseInt(u64, tok[eq + 1 ..], 10) catch continue;
        if (std.mem.eql(u8, k, "passes")) {
            fp.passes = val;
            found_any = true;
        } else if (std.mem.eql(u8, k, "fails")) {
            fp.fails = val;
        } else if (std.mem.eql(u8, k, "cuts")) {
            fp.cuts = val;
        } else if (std.mem.eql(u8, k, "tokens")) {
            fp.verified_tokens = val;
        } else if (std.mem.eql(u8, k, "ingots")) {
            fp.ingots_count = val;
        } else if (std.mem.eql(u8, k, "verdicts")) {
            fp.verdicts_count = val;
        } else if (std.mem.eql(u8, k, "episodes")) {
            fp.episodes_count = val;
        }
    }
    return if (found_any) fp else null;
}

pub fn buildGitCommitMessage(gpa: Allocator, fp: TelemetryFingerprint) ![]u8 {
    return std.fmt.allocPrint(
        gpa,
        "chore(leaderboard): auto-sync ({d} passes, {d} tokens, {d} verdicts)",
        .{ fp.passes, fp.verified_tokens, fp.verdicts_count },
    );
}

pub fn buildHfCommitMessage(gpa: Allocator, fp: TelemetryFingerprint) ![]u8 {
    return std.fmt.allocPrint(
        gpa,
        "chore(snapshot): auto-sync ({d} unique ingots, {d} tokens, {d} verdicts)",
        .{ fp.ingots_count, fp.verified_tokens, fp.verdicts_count },
    );
}

fn formatIsoUtcNow(io: Io, buf: *[32]u8) []const u8 {
    const unix_secs: i64 = @intCast(@divTrunc(Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
    const secs_u: u64 = @intCast(@max(0, unix_secs));
    const es = std.time.epoch.EpochSeconds{ .secs = secs_u };
    const ds = es.getDaySeconds();
    const yd = es.getEpochDay().calculateYearDay();
    const md = yd.calculateMonthDay();
    return std.fmt.bufPrint(
        buf,
        "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z",
        .{
            yd.year,
            @backingInt(md.month),
            @as(u32, md.day_index) + 1,
            ds.getHoursIntoDay(),
            ds.getMinutesIntoHour(),
            ds.getSecondsIntoMinute(),
        },
    ) catch "1970-01-01T00:00:00Z";
}

fn appendLogLine(io: Io, log_path: []const u8, msg: []const u8) void {
    var ts_buf: [32]u8 = undefined;
    const ts = formatIsoUtcNow(io, &ts_buf);

    var line_buf: [1024]u8 = undefined;
    const line = std.fmt.bufPrint(&line_buf, "[{s}] {s}\n", .{ ts, msg }) catch return;

    var stdout_buf: [1024]u8 = undefined;
    var sw = Io.File.stdout().writer(io, &stdout_buf);
    sw.interface.writeAll(line) catch {};
    sw.interface.flush() catch {};

    var lf = Io.Dir.cwd().createFile(io, log_path, .{ .read = true, .truncate = false }) catch return;
    defer lf.close(io);
    const st = lf.stat(io) catch return;
    lf.writePositionalAll(io, line, st.size) catch {};
}

fn acquireLock(io: Io, lock_path: []const u8) !bool {
    const f = Io.Dir.cwd().createFile(io, lock_path, .{ .exclusive = true }) catch |err| switch (err) {
        error.PathAlreadyExists => {
            // Check whether existing lock is stale (> STALE_LOCK_SECS)
            const now_s: i64 = @intCast(@divTrunc(Io.Clock.real.now(io).nanoseconds, std.time.ns_per_s));
            var stale = false;
            if (Io.Dir.cwd().openFile(io, lock_path, .{})) |ef| {
                defer ef.close(io);
                if (ef.stat(io)) |st| {
                    const mtime_s: i64 = @intCast(@divTrunc(st.mtime.nanoseconds, std.time.ns_per_s));
                    if (now_s - mtime_s > STALE_LOCK_SECS) stale = true;
                } else |_| {}
            } else |_| {}

            if (!stale) return false;
            Io.Dir.cwd().deleteFile(io, lock_path) catch return false;
            const retry_f = Io.Dir.cwd().createFile(io, lock_path, .{ .exclusive = true }) catch return false;
            retry_f.close(io);
            return true;
        },
        else => return err,
    };
    f.close(io);
    return true;
}

fn runCmd(gpa: Allocator, io: Io, argv: []const []const u8, timeout_s: i64) !std.process.RunResult {
    return std.process.run(gpa, io, .{
        .argv = argv,
        .create_no_window = true,
        .timeout = .{ .duration = .{ .raw = .fromSeconds(timeout_s), .clock = .awake } },
        .stdout_limit = .limited(2 * 1024 * 1024),
        .stderr_limit = .limited(2 * 1024 * 1024),
    });
}

fn termSucceeded(term: std.process.Child.Term) bool {
    return switch (term) {
        .exited => |code| code == 0,
        else => false,
    };
}

fn firstLineTrimmed(s: []const u8) []const u8 {
    const tr = std.mem.trim(u8, s, " \t\r\n");
    if (std.mem.findScalar(u8, tr, '\n')) |nl| {
        return std.mem.trim(u8, tr[0..nl], " \t\r\n");
    }
    return tr;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var source_dir: ?[]const u8 = null;
    var repo_dir: []const u8 = ".";
    var sync_exe: []const u8 = if (builtin.os.tag == .windows) "zig-out/bin/sync_site.exe" else "zig-out/bin/sync_site";
    var zig_exe: []const u8 = init.environ_map.get("ZIG_EXE") orelse "zig";
    var git_exe: []const u8 = if (builtin.os.tag == .windows) "git.exe" else "git";
    var hf_exe: []const u8 = if (builtin.os.tag == .windows) "hf.exe" else "hf";
    var hf_repo: ?[]const u8 = null;
    var git_remote: []const u8 = "origin";
    var git_branch: []const u8 = "main";
    var log_path_opt: ?[]const u8 = null;
    var dry_run = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--source") and i + 1 < args.len) {
            source_dir = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--repo") and i + 1 < args.len) {
            repo_dir = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--sync-exe") and i + 1 < args.len) {
            sync_exe = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--zig-exe") and i + 1 < args.len) {
            zig_exe = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--git-exe") and i + 1 < args.len) {
            git_exe = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--hf-exe") and i + 1 < args.len) {
            hf_exe = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--hf-repo") and i + 1 < args.len) {
            hf_repo = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--git-remote") and i + 1 < args.len) {
            git_remote = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--git-branch") and i + 1 < args.len) {
            git_branch = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--log") and i + 1 < args.len) {
            log_path_opt = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--dry-run")) {
            dry_run = true;
        } else if (std.mem.eql(u8, args[i], "--help") or std.mem.eql(u8, args[i], "-h")) {
            std.debug.print(
                "usage: autopublish --source <olympics_dir> [--repo <dir>] [--sync-exe <path>] [--zig-exe <path>] [--git-exe <path>] [--hf-exe <path>] [--hf-repo <owner/dataset>] [--git-remote origin] [--git-branch main] [--log <path>] [--dry-run]\n",
                .{},
            );
            return;
        }
    }

    const src = source_dir orelse {
        std.debug.print("error: missing required --source <olympics_dir>\n", .{});
        return error.MissingSourceArg;
    };

    const log_path = if (log_path_opt) |lp|
        try gpa.dupe(u8, lp)
    else
        try std.fmt.allocPrint(gpa, "{s}/.autopublish.log", .{repo_dir});
    defer gpa.free(log_path);

    const lock_path = try std.fmt.allocPrint(gpa, "{s}/.autopublish.lock", .{repo_dir});
    defer gpa.free(lock_path);

    if (!(try acquireLock(io, lock_path))) {
        appendLogLine(io, log_path, "SKIP: another autopublish run holds .autopublish.lock");
        return;
    }
    defer Io.Dir.cwd().deleteFile(io, lock_path) catch {};

    const state_path = try std.fmt.allocPrint(gpa, "{s}/.autopublish.state", .{repo_dir});
    defer gpa.free(state_path);

    const prev_state: ?TelemetryFingerprint = blk: {
        const raw = Io.Dir.cwd().readFileAlloc(io, state_path, gpa, .limited(4096)) catch break :blk null;
        defer gpa.free(raw);
        break :blk parseStateLine(raw);
    };

    // Step 1: Run read-only sync_site (includes built-in SIMD leak self-audit gate).
    const sync_res = runCmd(gpa, io, &.{
        sync_exe,
        "--source",
        src,
        "--repo",
        repo_dir,
        "--zig-exe",
        zig_exe,
    }, 300) catch |err| {
        var b: [256]u8 = undefined;
        const m = std.fmt.bufPrint(&b, "ERROR: failed spawning sync_site ({s})", .{@errorName(err)}) catch "ERROR: sync_site spawn failed";
        appendLogLine(io, log_path, m);
        return err;
    };
    defer gpa.free(sync_res.stdout);
    defer gpa.free(sync_res.stderr);

    if (!termSucceeded(sync_res.term)) {
        const err_line = firstLineTrimmed(if (sync_res.stderr.len > 0) sync_res.stderr else sync_res.stdout);
        var b: [512]u8 = undefined;
        const m = std.fmt.bufPrint(&b, "ABORT: sync_site failed (leak or sync error): {s}", .{err_line[0..@min(err_line.len, 350)]}) catch "ABORT: sync_site failed";
        appendLogLine(io, log_path, m);
        return error.SyncFailed;
    }

    // Step 2: Inspect telemetry fingerprint from freshly generated leaderboard.json & commentary.json.
    const lb_path = try std.fmt.allocPrint(gpa, "{s}/data/leaderboard.json", .{repo_dir});
    defer gpa.free(lb_path);
    const lb_raw = try Io.Dir.cwd().readFileAlloc(io, lb_path, gpa, .limited(16 * 1024 * 1024));
    defer gpa.free(lb_raw);

    const comm_path = try std.fmt.allocPrint(gpa, "{s}/docs/commentary.json", .{repo_dir});
    defer gpa.free(comm_path);
    const comm_raw = Io.Dir.cwd().readFileAlloc(io, comm_path, gpa, .limited(16 * 1024 * 1024)) catch null;
    defer if (comm_raw) |cr| gpa.free(cr);

    const cur_fp = try parseTelemetryFingerprint(gpa, lb_raw, comm_raw);

    if (prev_state) |prev| {
        if (cur_fp.eql(prev)) {
            // Revert timestamp-only churn so working tree stays clean.
            const co = runCmd(gpa, io, &.{ git_exe, "-C", repo_dir, "checkout", "--", "README.md", "data", "docs" }, 30) catch null;
            if (co) |r| {
                gpa.free(r.stdout);
                gpa.free(r.stderr);
            }
            var b: [256]u8 = undefined;
            const m = std.fmt.bufPrint(
                &b,
                "NOOP: telemetry unchanged (passes={d} verdicts={d} ingots={d}); skipped GitHub & HF push",
                .{ cur_fp.passes, cur_fp.verdicts_count, cur_fp.ingots_count },
            ) catch "NOOP: telemetry unchanged";
            appendLogLine(io, log_path, m);
            return;
        }
    }

    if (dry_run) {
        var b: [256]u8 = undefined;
        const m = std.fmt.bufPrint(
            &b,
            "DRY-RUN: would publish passes={d} tokens={d} verdicts={d} ingots={d} episodes={d}",
            .{ cur_fp.passes, cur_fp.verified_tokens, cur_fp.verdicts_count, cur_fp.ingots_count, cur_fp.episodes_count },
        ) catch "DRY-RUN: would publish";
        appendLogLine(io, log_path, m);
        return;
    }

    // Step 3: Stage, commit & push public snapshot to GitHub (auto-deploys GitHub Pages).
    var git_pushed = false;
    {
        const st_res = try runCmd(gpa, io, &.{ git_exe, "-C", repo_dir, "status", "--porcelain", "--", "README.md", "data", "docs" }, 30);
        defer gpa.free(st_res.stdout);
        defer gpa.free(st_res.stderr);
        if (!termSucceeded(st_res.term)) {
            appendLogLine(io, log_path, "ERROR: git status failed");
            return error.GitStatusFailed;
        }
        if (std.mem.trim(u8, st_res.stdout, " \t\r\n").len > 0) {
            const add_res = try runCmd(gpa, io, &.{ git_exe, "-C", repo_dir, "add", "--", "README.md", "data", "docs" }, 30);
            defer gpa.free(add_res.stdout);
            defer gpa.free(add_res.stderr);
            if (!termSucceeded(add_res.term)) {
                appendLogLine(io, log_path, "ERROR: git add failed");
                return error.GitAddFailed;
            }

            const msg = try buildGitCommitMessage(gpa, cur_fp);
            defer gpa.free(msg);
            const commit_res = try runCmd(gpa, io, &.{ git_exe, "-C", repo_dir, "commit", "-m", msg }, 60);
            defer gpa.free(commit_res.stdout);
            defer gpa.free(commit_res.stderr);
            if (!termSucceeded(commit_res.term)) {
                const err_l = firstLineTrimmed(if (commit_res.stderr.len > 0) commit_res.stderr else commit_res.stdout);
                var b: [512]u8 = undefined;
                const lm = std.fmt.bufPrint(&b, "ERROR: git commit failed: {s}", .{err_l[0..@min(err_l.len, 350)]}) catch "ERROR: git commit failed";
                appendLogLine(io, log_path, lm);
                return error.GitCommitFailed;
            }

            const push_res = try runCmd(gpa, io, &.{ git_exe, "-C", repo_dir, "push", git_remote, git_branch }, 120);
            defer gpa.free(push_res.stdout);
            defer gpa.free(push_res.stderr);
            if (!termSucceeded(push_res.term)) {
                const err_l = firstLineTrimmed(if (push_res.stderr.len > 0) push_res.stderr else push_res.stdout);
                var b: [512]u8 = undefined;
                const lm = std.fmt.bufPrint(&b, "ERROR: git push failed: {s}", .{err_l[0..@min(err_l.len, 350)]}) catch "ERROR: git push failed";
                appendLogLine(io, log_path, lm);
                return error.GitPushFailed;
            }
            git_pushed = true;
        }
    }

    // Step 4: Upload sanitized dist/ingot-zig-olympics/ to Hugging Face if --hf-repo is set.
    var hf_uploaded = false;
    if (hf_repo) |hfr| {
        const dist_dir = try std.fmt.allocPrint(gpa, "{s}/dist/ingot-zig-olympics", .{repo_dir});
        defer gpa.free(dist_dir);
        const hf_msg = try buildHfCommitMessage(gpa, cur_fp);
        defer gpa.free(hf_msg);

        const hf_res = try runCmd(gpa, io, &.{
            hf_exe,
            "upload",
            hfr,
            dist_dir,
            ".",
            "--repo-type",
            "dataset",
            "--commit-message",
            hf_msg,
        }, 300);
        defer gpa.free(hf_res.stdout);
        defer gpa.free(hf_res.stderr);
        if (!termSucceeded(hf_res.term)) {
            const err_l = firstLineTrimmed(if (hf_res.stderr.len > 0) hf_res.stderr else hf_res.stdout);
            var b: [512]u8 = undefined;
            const lm = std.fmt.bufPrint(&b, "ERROR: hf upload failed: {s}", .{err_l[0..@min(err_l.len, 350)]}) catch "ERROR: hf upload failed";
            appendLogLine(io, log_path, lm);
            return error.HfUploadFailed;
        }
        hf_uploaded = true;
    }

    // Step 5: Persist state only after all enabled remote updates succeeded.
    var sbuf: [256]u8 = undefined;
    const state_line = try cur_fp.formatStateLine(&sbuf);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = state_path, .data = state_line });

    var summary_buf: [512]u8 = undefined;
    const summary = std.fmt.bufPrint(
        &summary_buf,
        "OK: passes={d} tokens={d} verdicts={d} ingots={d} episodes={d} | git_pushed={} | hf_uploaded={}",
        .{ cur_fp.passes, cur_fp.verified_tokens, cur_fp.verdicts_count, cur_fp.ingots_count, cur_fp.episodes_count, git_pushed, hf_uploaded },
    ) catch "OK: published";
    appendLogLine(io, log_path, summary);
}

// ---------------- Unit Tests ----------------

test "parseTelemetryFingerprint extracts exact counts and ignores timestamps" {
    const gpa = std.testing.allocator;
    const lb1 =
        \\{"generated_at":"2026-11-28T10:00:00Z","totals":{"passes":1979,"fails":2312,"cuts":456,"verified_tokens":7258825},"dataset":{"ingots_count":1979,"verdicts_count":4801}}
    ;
    const lb2 =
        \\{"generated_at":"2026-11-28T16:00:00Z","totals":{"passes":1979,"fails":2312,"cuts":456,"verified_tokens":7258825},"dataset":{"ingots_count":1979,"verdicts_count":4801}}
    ;
    const comm = "{\"episodes\":[{\"id\":1},{\"id\":2}]}";

    const fp1 = try parseTelemetryFingerprint(gpa, lb1, comm);
    const fp2 = try parseTelemetryFingerprint(gpa, lb2, comm);
    try std.testing.expect(fp1.eql(fp2));
    try std.testing.expectEqual(@as(u64, 1979), fp1.passes);
    try std.testing.expectEqual(@as(u64, 7258825), fp1.verified_tokens);
    try std.testing.expectEqual(@as(u64, 4801), fp1.verdicts_count);
    try std.testing.expectEqual(@as(u64, 2), fp1.episodes_count);
}

test "state line roundtrip and commit message formatting" {
    const gpa = std.testing.allocator;
    const fp: TelemetryFingerprint = .{
        .passes = 2042,
        .fails = 2400,
        .cuts = 460,
        .verified_tokens = 7500123,
        .ingots_count = 2042,
        .verdicts_count = 4902,
        .episodes_count = 33,
    };
    var buf: [256]u8 = undefined;
    const line = try fp.formatStateLine(&buf);
    const parsed = parseStateLine(line) orelse return error.TestUnexpectedResult;
    try std.testing.expect(fp.eql(parsed));

    const gmsg = try buildGitCommitMessage(gpa, fp);
    defer gpa.free(gmsg);
    try std.testing.expectEqualStrings("chore(leaderboard): auto-sync (2042 passes, 7500123 tokens, 4902 verdicts)", gmsg);

    const hmsg = try buildHfCommitMessage(gpa, fp);
    defer gpa.free(hmsg);
    try std.testing.expectEqualStrings("chore(snapshot): auto-sync (2042 unique ingots, 7500123 tokens, 4902 verdicts)", hmsg);
}

test "exclusive lock acquires once, blocks concurrent caller, and releases cleanly" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const n = try tmp.dir.realPath(io, &pbuf);
    const lock_p = try std.fmt.allocPrint(gpa, "{s}/.autopublish.lock", .{pbuf[0..n]});
    defer gpa.free(lock_p);

    try std.testing.expect(try acquireLock(io, lock_p));
    try std.testing.expect(!(try acquireLock(io, lock_p)));
    try Io.Dir.cwd().deleteFile(io, lock_p);
    try std.testing.expect(try acquireLock(io, lock_p));
    try Io.Dir.cwd().deleteFile(io, lock_p);
}
