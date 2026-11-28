//! Zero-import WebAssembly custom Zig 0.17.0 test runner.
//!
//! Compile any Zig Olympics ingot (including `std.testing.allocator`-heavy modules)
//! into a zero-import browser-runnable `.wasm` test module:
//!   zig test <ingot.zig> --test-runner src/wasm_test_runner.zig \
//!       -target wasm32-wasi -mexec-model=reactor -O ReleaseFast -fstrip -rdynamic \
//!       --test-no-exec -femit-bin=out.wasm
//! (Note: `-target wasm32-wasi -mexec-model=reactor` avoids Zig 0.17.0's
//! `SafeAllocator -> Thread.getCpuCount` freestanding compileError while emitting
//! zero WASI imports because `std_options_debug_io` and `logFn` are pure no-ops.)
//!
//! Exported C-ABI surface for `docs/wasm_arena.js`:
//!   - `run_all_tests() -> i32` (returns `+passed` when 0 failures, else `-failed`)
//!   - `get_total() -> u32`
//!   - `get_passed() -> u32`
//!   - `get_failed() -> u32`
//!   - `get_log_ptr() -> [*]const u8`
//!   - `get_log_len() -> usize`

const builtin = @import("builtin");
const std = @import("std");
const testing = std.testing;

pub const std_options: std.Options = .{
    .log_level = .err,
    .logFn = wasmLogFn,
};

pub const panic = std.debug.no_panic;

fn wasmLogFn(
    comptime _: std.log.Level,
    comptime _: @EnumLiteral(),
    comptime _: []const u8,
    _: anytype,
) void {}

/// Minimal freestanding `std.Io` sink for `std.debug.print` / `std.testing.failPrint`
/// so tests calling `expectEqual` compile with zero WASI or OS imports.
pub const std_options_debug_io: std.Io = .{
    .userdata = null,
    .vtable = &debug_io_vtable,
};

var sink_file_writer: std.Io.File.Writer = .{
    .io = std_options_debug_io,
    .file = undefined,
    .interface = .{
        .vtable = &sink_writer_vtable,
        .buffer = &.{},
        .end = 0,
    },
};

const sink_writer_vtable: std.Io.Writer.VTable = .{
    .drain = sinkDrain,
};

fn sinkDrain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
    w.end = 0;
    var total_bytes: usize = 0;
    if (data.len > 0) {
        for (data[0 .. data.len - 1]) |chunk| total_bytes += chunk.len;
        total_bytes += data[data.len - 1].len * splat;
    }
    return total_bytes;
}

const debug_io_vtable: std.Io.VTable = blk: {
    var vt: std.Io.VTable = undefined;
    vt.swapCancelProtection = dummySwapCancelProtection;
    vt.lockStderr = dummyLockStderr;
    vt.tryLockStderr = dummyTryLockStderr;
    vt.unlockStderr = dummyUnlockStderr;
    break :blk vt;
};

fn dummySwapCancelProtection(_: ?*anyopaque, new_state: std.Io.CancelProtection) std.Io.CancelProtection {
    return new_state;
}

fn dummyLockStderr(_: ?*anyopaque, _: ?std.Io.Terminal.Mode) std.Io.Cancelable!std.Io.LockedStderr {
    return .{
        .file_writer = &sink_file_writer,
        .terminal_mode = .no_color,
    };
}

fn dummyTryLockStderr(_: ?*anyopaque, _: ?std.Io.Terminal.Mode) std.Io.Cancelable!?std.Io.LockedStderr {
    return .{
        .file_writer = &sink_file_writer,
        .terminal_mode = .no_color,
    };
}

fn dummyUnlockStderr(_: ?*anyopaque) void {}

const LOG_CAP: usize = 64 * 1024;
var log_buf: [LOG_CAP]u8 = undefined;
var log_len: usize = 0;

var g_total: u32 = 0;
var g_passed: u32 = 0;
var g_failed: u32 = 0;

fn logAppend(bytes: []const u8) void {
    const avail = LOG_CAP - log_len;
    if (avail == 0) return;
    const n = @min(bytes.len, avail);
    @memcpy(log_buf[log_len .. log_len + n], bytes[0..n]);
    log_len += n;
}

pub fn main() void {}

pub export fn run_all_tests() callconv(.c) i32 {
    log_len = 0;
    g_total = 0;
    g_passed = 0;
    g_failed = 0;

    const test_fns = builtin.test_functions;
    g_total = @intCast(test_fns.len);

    for (test_fns) |t| {
        testing.allocator_instance = .init(std.heap.wasm_allocator, .{
            .canary = 0xc3a701ba,
            .check_write_after_free = false,
            .stack_trace_frames = 0,
        });

        const res = t.func();
        const leaks = testing.allocator_instance.deinit();

        if (res) |_| {
            if (leaks != 0) {
                g_failed += 1;
                logAppend("[FAIL] ");
                logAppend(t.name);
                logAppend(": MemoryLeak\n");
            } else {
                g_passed += 1;
                logAppend("[PASS] ");
                logAppend(t.name);
                logAppend("\n");
            }
        } else |err| {
            if (err == error.SkipZigTest) {
                g_passed += 1;
                logAppend("[PASS] ");
                logAppend(t.name);
                logAppend(" (skipped)\n");
            } else {
                g_failed += 1;
                logAppend("[FAIL] ");
                logAppend(t.name);
                logAppend(": ");
                logAppend(@errorName(err));
                logAppend("\n");
            }
        }
    }

    if (g_failed == 0) {
        return @intCast(g_passed);
    }
    return -@as(i32, @intCast(g_failed));
}

pub export fn get_total() callconv(.c) u32 {
    return g_total;
}

pub export fn get_passed() callconv(.c) u32 {
    return g_passed;
}

pub export fn get_failed() callconv(.c) u32 {
    return g_failed;
}

pub export fn get_log_ptr() callconv(.c) [*]const u8 {
    return &log_buf;
}

pub export fn get_log_len() callconv(.c) usize {
    return log_len;
}
