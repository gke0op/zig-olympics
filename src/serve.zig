//! serve.zig — Minimal Pure Zig 0.17.0 Local Static HTTP File Server.
//!
//! Serves static HTML, CSS, JS, JSON, WASM, Zig, SVG, and PNG assets over `std.Io.net`
//! with concurrent connection handling, exact MIME types, and strict path-traversal defense.
//!
//! Usage:
//!   zig build serve -- [--port 8080] [--dir docs]

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const MAX_CONCURRENT_CONNS: usize = 64;
pub const SOCKET_TIMEOUT_MS: u32 = 5_000;
pub const MAX_KEEPALIVE_REQS: usize = 64;

const ServerCtx = struct {
    gpa: Allocator,
    io: Io,
    root_dir: Io.Dir,
    active_conns: *std.atomic.Value(usize),
    timeout_ms: u32 = SOCKET_TIMEOUT_MS,
};

pub fn tryAcquireSlot(counter: *std.atomic.Value(usize), limit: usize) bool {
    var cur = counter.load(.acquire);
    while (cur < limit) {
        if (counter.cmpxchgWeak(cur, cur + 1, .acq_rel, .acquire)) |actual| {
            cur = actual;
        } else {
            return true;
        }
    }
    return false;
}

pub fn mimeType(path: []const u8) []const u8 {
    if (std.mem.endsWith(u8, path, ".html")) return "text/html; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".css")) return "text/css; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".js")) return "application/javascript; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".json")) return "application/json; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".wasm")) return "application/wasm";
    if (std.mem.endsWith(u8, path, ".zig")) return "text/plain; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".svg")) return "image/svg+xml";
    if (std.mem.endsWith(u8, path, ".png")) return "image/png";
    if (std.mem.endsWith(u8, path, ".jsonl")) return "application/x-ndjson; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".txt") or std.mem.endsWith(u8, path, ".md")) return "text/plain; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".ico")) return "image/x-icon";
    return "application/octet-stream";
}

fn hexDigit(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

/// Decodes and validates an HTTP request target into a safe relative path under the serve root.
/// Returns `null` on path traversal (`..`, `\`, `:`, NUL, or leading `//`).
pub fn sanitizeTarget(raw_target: []const u8, buf: []u8) ?[]const u8 {
    const q_pos = std.mem.findAny(u8, raw_target, "?#") orelse raw_target.len;
    const raw = raw_target[0..q_pos];
    if (raw.len == 0 or raw[0] != '/') return null;

    var out_len: usize = 0;
    var i: usize = 0;
    while (i < raw.len) {
        const b: u8 = if (raw[i] == '%') blk: {
            if (i + 2 >= raw.len) return null;
            const hi = hexDigit(raw[i + 1]) orelse return null;
            const lo = hexDigit(raw[i + 2]) orelse return null;
            i += 3;
            break :blk (hi << 4) | lo;
        } else blk: {
            const ch = raw[i];
            i += 1;
            break :blk ch;
        };
        if (b == 0 or b == '\\' or b == ':') return null;
        if (out_len >= buf.len) return null;
        buf[out_len] = b;
        out_len += 1;
    }

    const decoded = buf[0..out_len];
    if (decoded.len >= 2 and decoded[0] == '/' and decoded[1] == '/') return null;

    var seg_it = std.mem.splitScalar(u8, decoded, '/');
    while (seg_it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return null;
    }

    if (decoded[decoded.len - 1] == '/') {
        const suffix = "index.html";
        if (out_len + suffix.len > buf.len) return null;
        @memcpy(buf[out_len .. out_len + suffix.len], suffix);
        out_len += suffix.len;
    }
    return buf[1..out_len];
}

const TimedPosixReader = if (builtin.os.tag != .windows) struct {
    io: Io,
    fd: std.posix.fd_t,
    timeout_ms: u32,
    req_deadline_ms: i64,
    interface: Io.Reader,

    fn init(stream: Io.net.Stream, io: Io, buf: []u8, timeout_ms: u32) @This() {
        return .{
            .io = io,
            .fd = stream.socket.handle,
            .timeout_ms = timeout_ms,
            .req_deadline_ms = Io.Clock.awake.now(io).toMilliseconds() + @as(i64, timeout_ms),
            .interface = .{
                .vtable = &.{
                    .stream = streamImpl,
                    .readVec = readVec,
                },
                .buffer = buf,
                .seek = 0,
                .end = 0,
            },
        };
    }

    fn resetDeadline(self: *@This()) void {
        self.req_deadline_ms = Io.Clock.awake.now(self.io).toMilliseconds() + @as(i64, self.timeout_ms);
    }

    fn streamImpl(io_r: *Io.Reader, io_w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
        const dest = limit.slice(try io_w.writableSliceGreedy(1));
        var data: [1][]u8 = .{dest};
        const n = try readVec(io_r, &data);
        io_w.advance(n);
        return n;
    }

    fn readVec(io_r: *Io.Reader, data: [][]u8) Io.Reader.Error!usize {
        const r: *@This() = @alignCast(@fieldParentPtr("interface", io_r));
        var iovecs_buf: [8][]u8 = undefined;
        const dest_n, const data_size = try io_r.writableVector(&iovecs_buf, data);
        const dest = iovecs_buf[0..dest_n];

        var first: []u8 = &.{};
        for (dest) |buf| {
            if (buf.len > 0) {
                first = buf;
                break;
            }
        }
        if (first.len == 0) return 0;

        while (true) {
            const rem = r.req_deadline_ms - Io.Clock.awake.now(r.io).toMilliseconds();
            if (rem <= 0) return error.ReadFailed;

            var pfd = [1]std.posix.pollfd{.{
                .fd = r.fd,
                .events = std.posix.POLL.IN,
                .revents = 0,
            }};
            const wait_ms: i32 = @intCast(@min(rem, @as(i64, std.math.maxInt(i32))));
            const prc = std.posix.system.poll(&pfd, 1, wait_ms);
            switch (std.posix.errno(prc)) {
                .SUCCESS => {
                    if (prc == 0) return error.ReadFailed; // timed out
                },
                .INTR => continue,
                else => return error.ReadFailed,
            }

            const nrc = std.posix.system.read(r.fd, first.ptr, first.len);
            switch (std.posix.errno(nrc)) {
                .SUCCESS => {
                    const n: usize = @intCast(nrc);
                    if (n == 0) return error.EndOfStream;
                    if (n > data_size) {
                        r.interface.end += n - data_size;
                        return data_size;
                    }
                    return n;
                },
                .INTR => continue,
                .AGAIN => continue,
                else => return error.ReadFailed,
            }
        }
    }
} else void;

const TimedPosixWriter = if (builtin.os.tag != .windows) struct {
    io: Io,
    fd: std.posix.fd_t,
    timeout_ms: u32,
    interface: Io.Writer,

    fn init(stream: Io.net.Stream, io: Io, buf: []u8, timeout_ms: u32) @This() {
        return .{
            .io = io,
            .fd = stream.socket.handle,
            .timeout_ms = timeout_ms,
            .interface = .{
                .vtable = &.{
                    .drain = drain,
                },
                .buffer = buf,
            },
        };
    }

    fn writeSliceTimed(self: *const @This(), slice: []const u8, deadline_ms: i64) Io.Writer.Error!usize {
        if (slice.len == 0) return 0;
        while (true) {
            const rem = deadline_ms - Io.Clock.awake.now(self.io).toMilliseconds();
            if (rem <= 0) return error.WriteFailed;

            var pfd = [1]std.posix.pollfd{.{
                .fd = self.fd,
                .events = std.posix.POLL.OUT,
                .revents = 0,
            }};
            const wait_ms: i32 = @intCast(@min(rem, @as(i64, std.math.maxInt(i32))));
            const prc = std.posix.system.poll(&pfd, 1, wait_ms);
            switch (std.posix.errno(prc)) {
                .SUCCESS => {
                    if (prc == 0) return error.WriteFailed;
                },
                .INTR => continue,
                else => return error.WriteFailed,
            }

            const flags: u32 = if (@hasDecl(std.posix.MSG, "NOSIGNAL")) std.posix.MSG.NOSIGNAL else 0;
            const nrc = std.posix.system.sendto(self.fd, slice.ptr, slice.len, flags, null, 0);
            switch (std.posix.errno(nrc)) {
                .SUCCESS => {
                    const n: usize = @intCast(nrc);
                    if (n == 0) return error.WriteFailed;
                    return n;
                },
                .INTR => continue,
                .AGAIN => continue,
                else => return error.WriteFailed,
            }
        }
    }

    fn drain(io_w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
        const w: *@This() = @alignCast(@fieldParentPtr("interface", io_w));
        const deadline_ms = Io.Clock.awake.now(w.io).toMilliseconds() + @as(i64, w.timeout_ms);

        const buffered = io_w.buffered();
        if (buffered.len > 0) {
            const n = try w.writeSliceTimed(buffered, deadline_ms);
            return io_w.consume(n);
        }
        if (data.len == 0) return io_w.consume(0);
        for (data[0 .. data.len - 1]) |bytes| {
            if (bytes.len > 0) {
                const n = try w.writeSliceTimed(bytes, deadline_ms);
                return io_w.consume(n);
            }
        }
        const pattern = data[data.len - 1];
        if (splat == 0 or pattern.len == 0) return io_w.consume(0);
        const n = try w.writeSliceTimed(pattern, deadline_ms);
        return io_w.consume(n);
    }
} else void;

const afdIoControlTimed = if (builtin.os.tag == .windows) struct {
    fn call(
        io: Io,
        handle: std.os.windows.HANDLE,
        code: std.os.windows.CTL_CODE,
        in_bytes: []const u8,
        deadline_ms: i64,
    ) ?std.os.windows.IO_STATUS_BLOCK {
        const windows = std.os.windows;
        const Apc = struct {
            fn doneApc(ctx: ?*anyopaque, _: *windows.IO_STATUS_BLOCK, _: windows.ULONG) align(std.Io.Threaded.apc_align) callconv(.winapi) void {
                const flag: *bool = @ptrCast(ctx.?);
                flag.* = true;
            }
        };

        var iosb: windows.IO_STATUS_BLOCK = undefined;
        var done: bool = false;
        switch (windows.ntdll.NtDeviceIoControlFile(
            handle,
            null,
            Apc.doneApc,
            &done,
            &iosb,
            code,
            if (in_bytes.len > 0) in_bytes.ptr else null,
            @intCast(in_bytes.len),
            null,
            0,
        )) {
            .PENDING, .SUCCESS => {
                while (!done) {
                    const now_ms = Io.Clock.awake.now(io).toMilliseconds();
                    const rem_ms = deadline_ms - now_ms;
                    if (rem_ms <= 0) {
                        var cancel_iosb: windows.IO_STATUS_BLOCK = undefined;
                        _ = windows.ntdll.NtCancelIoFileEx(handle, &iosb, &cancel_iosb);
                        const inf: windows.LARGE_INTEGER = std.math.minInt(windows.LARGE_INTEGER);
                        while (!done) {
                            _ = windows.ntdll.NtDelayExecution(.TRUE, &inf);
                        }
                        return null;
                    }
                    var rel: windows.LARGE_INTEGER = -rem_ms * 10_000;
                    const rc = windows.ntdll.NtDelayExecution(.TRUE, &rel);
                    if (done) break;
                    if (rc == .SUCCESS or rc == .TIMEOUT) {
                        if (Io.Clock.awake.now(io).toMilliseconds() >= deadline_ms) {
                            var cancel_iosb: windows.IO_STATUS_BLOCK = undefined;
                            _ = windows.ntdll.NtCancelIoFileEx(handle, &iosb, &cancel_iosb);
                            const inf: windows.LARGE_INTEGER = std.math.minInt(windows.LARGE_INTEGER);
                            while (!done) {
                                _ = windows.ntdll.NtDelayExecution(.TRUE, &inf);
                            }
                            return null;
                        }
                    }
                }
                return iosb;
            },
            else => |st| {
                iosb.u.Status = st;
                return iosb;
            },
        }
    }
}.call else void;

const TimedWindowsReader = if (builtin.os.tag == .windows) struct {
    io: Io,
    stream: Io.net.Stream,
    timeout_ms: u32,
    req_deadline_ms: i64,
    interface: Io.Reader,

    fn init(stream: Io.net.Stream, io: Io, buf: []u8, timeout_ms: u32) @This() {
        return .{
            .io = io,
            .stream = stream,
            .timeout_ms = timeout_ms,
            .req_deadline_ms = Io.Clock.awake.now(io).toMilliseconds() + @as(i64, timeout_ms),
            .interface = .{
                .vtable = &.{
                    .stream = streamImpl,
                    .readVec = readVec,
                },
                .buffer = buf,
                .seek = 0,
                .end = 0,
            },
        };
    }

    fn resetDeadline(self: *@This()) void {
        self.req_deadline_ms = Io.Clock.awake.now(self.io).toMilliseconds() + @as(i64, self.timeout_ms);
    }

    fn streamImpl(io_r: *Io.Reader, io_w: *Io.Writer, limit: Io.Limit) Io.Reader.StreamError!usize {
        const dest = limit.slice(try io_w.writableSliceGreedy(1));
        var data: [1][]u8 = .{dest};
        const n = try readVec(io_r, &data);
        io_w.advance(n);
        return n;
    }

    fn readVec(io_r: *Io.Reader, data: [][]u8) Io.Reader.Error!usize {
        const r: *@This() = @alignCast(@fieldParentPtr("interface", io_r));
        if (Io.Clock.awake.now(r.io).toMilliseconds() >= r.req_deadline_ms) return error.ReadFailed;

        var iovecs_buf: [8][]u8 = undefined;
        const dest_n, const data_size = try io_r.writableVector(&iovecs_buf, data);
        const dest = iovecs_buf[0..dest_n];

        const windows = std.os.windows;
        var afd_bufs: [8]windows.AFD.WSABUF(.@"var") = undefined;
        var afd_len: u32 = 0;
        for (dest) |buf| {
            if (buf.len == 0) continue;
            afd_bufs[afd_len] = .{
                .len = std.math.lossyCast(u32, buf.len),
                .buf = buf.ptr,
            };
            afd_len += 1;
        }
        if (afd_len == 0) return 0;

        const recv_info: windows.AFD.RECV_INFO = .{
            .BufferArray = &afd_bufs,
            .BufferCount = afd_len,
            .AfdFlags = .{ .NO_FAST_IO = true, .OVERLAPPED = true },
            .TdiFlags = .{ .NORMAL = true },
        };
        const iosb = afdIoControlTimed(
            r.io,
            r.stream.socket.handle,
            windows.IOCTL.AFD.RECEIVE,
            std.mem.asBytes(&recv_info),
            r.req_deadline_ms,
        ) orelse return error.ReadFailed;
        if (iosb.u.Status != .SUCCESS) return error.ReadFailed;
        const n = iosb.Information;
        if (n == 0) return error.EndOfStream;
        if (n > data_size) {
            r.interface.end += n - data_size;
            return data_size;
        }
        return n;
    }
} else void;

const TimedWindowsWriter = if (builtin.os.tag == .windows) struct {
    io: Io,
    stream: Io.net.Stream,
    timeout_ms: u32,
    interface: Io.Writer,

    fn init(stream: Io.net.Stream, io: Io, buf: []u8, timeout_ms: u32) @This() {
        return .{
            .io = io,
            .stream = stream,
            .timeout_ms = timeout_ms,
            .interface = .{
                .vtable = &.{
                    .drain = drain,
                },
                .buffer = buf,
            },
        };
    }

    fn addBuf(bufs: *[8]std.os.windows.AFD.WSABUF(.@"const"), len: *u32, slice: []const u8) void {
        if (slice.len == 0 or len.* >= bufs.len) return;
        bufs[len.*] = .{
            .len = std.math.lossyCast(u32, slice.len),
            .buf = slice.ptr,
        };
        len.* += 1;
    }

    fn drain(io_w: *Io.Writer, data: []const []const u8, splat: usize) Io.Writer.Error!usize {
        const w: *@This() = @alignCast(@fieldParentPtr("interface", io_w));
        const windows = std.os.windows;
        var afd_bufs: [8]windows.AFD.WSABUF(.@"const") = undefined;
        var afd_len: u32 = 0;

        addBuf(&afd_bufs, &afd_len, io_w.buffered());
        if (data.len > 0) {
            for (data[0 .. data.len - 1]) |bytes| addBuf(&afd_bufs, &afd_len, bytes);
            const pattern = data[data.len - 1];
            var splat_tmp: [64]u8 = undefined;
            if (afd_len < afd_bufs.len and pattern.len > 0) switch (splat) {
                0 => {},
                1 => addBuf(&afd_bufs, &afd_len, pattern),
                else => if (pattern.len == 1) {
                    const fill_n = @min(splat_tmp.len, splat);
                    @memset(splat_tmp[0..fill_n], pattern[0]);
                    var rem = splat;
                    while (rem > 0 and afd_len < afd_bufs.len) {
                        const chunk = @min(fill_n, rem);
                        addBuf(&afd_bufs, &afd_len, splat_tmp[0..chunk]);
                        rem -= chunk;
                    }
                } else {
                    for (0..@min(splat, afd_bufs.len - afd_len)) |_| {
                        addBuf(&afd_bufs, &afd_len, pattern);
                    }
                },
            };
        }
        if (afd_len == 0) return io_w.consume(0);

        const send_info: windows.AFD.SEND_INFO = .{
            .BufferArray = &afd_bufs,
            .BufferCount = afd_len,
            .AfdFlags = .{ .NO_FAST_IO = true, .OVERLAPPED = true },
            .TdiFlags = .{},
        };
        const deadline_ms = Io.Clock.awake.now(w.io).toMilliseconds() + @as(i64, w.timeout_ms);
        const iosb = afdIoControlTimed(
            w.io,
            w.stream.socket.handle,
            windows.IOCTL.AFD.SEND,
            std.mem.asBytes(&send_info),
            deadline_ms,
        ) orelse return error.WriteFailed;
        if (iosb.u.Status != .SUCCESS) return error.WriteFailed;
        return io_w.consume(iosb.Information);
    }
} else void;

fn sendServiceUnavailableAndClose(io: Io, stream: Io.net.Stream) void {
    defer stream.close(io);
    const resp = "HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 20\r\n\r\nService Unavailable\n";
    if (comptime builtin.os.tag == .windows) {
        var wbuf: [256]u8 = undefined;
        var w = TimedWindowsWriter.init(stream, io, &wbuf, 100);
        w.interface.writeAll(resp) catch {};
        w.interface.flush() catch {};
    } else {
        var wbuf: [256]u8 = undefined;
        var w = TimedPosixWriter.init(stream, io, &wbuf, 100);
        w.interface.writeAll(resp) catch {};
        w.interface.flush() catch {};
    }
}

fn serveHttpLoop(ctx: ServerCtx, reader_iface: *Io.Reader, writer_iface: *Io.Writer, reset_fn: ?*const fn (*anyopaque) void, reset_ctx: ?*anyopaque) void {
    var http_srv = std.http.Server.init(reader_iface, writer_iface);
    var req_count: usize = 0;

    while (req_count < MAX_KEEPALIVE_REQS) : (req_count += 1) {
        if (reset_fn) |rf| rf(reset_ctx.?);
        var req = http_srv.receiveHead() catch break;
        const keep_alive = req.head.keep_alive and (req_count + 1 < MAX_KEEPALIVE_REQS);

        if (req.head.method != .GET and req.head.method != .HEAD) {
            req.respond("Method Not Allowed\n", .{ .status = .method_not_allowed, .keep_alive = false }) catch break;
            break;
        }

        var path_buf: [2048]u8 = undefined;
        const rel_path = sanitizeTarget(req.head.target, &path_buf) orelse {
            req.respond("Forbidden\n", .{ .status = .forbidden, .keep_alive = false }) catch break;
            break;
        };

        const body = ctx.root_dir.readFileAlloc(ctx.io, rel_path, ctx.gpa, .limited(64 * 1024 * 1024)) catch {
            req.respond("Not Found\n", .{ .status = .not_found, .keep_alive = keep_alive }) catch break;
            if (!keep_alive) break;
            continue;
        };
        defer ctx.gpa.free(body);

        const headers = [_]std.http.Header{
            .{ .name = "content-type", .value = mimeType(rel_path) },
            .{ .name = "cache-control", .value = "no-cache" },
        };
        req.respond(body, .{ .extra_headers = &headers, .keep_alive = keep_alive }) catch break;
        if (!keep_alive) break;
    }
}

fn handleConnection(ctx: ServerCtx, stream: Io.net.Stream) void {
    defer stream.close(ctx.io);
    var rbuf: [8192]u8 = undefined;
    var wbuf: [8192]u8 = undefined;

    if (comptime builtin.os.tag == .windows) {
        var reader = TimedWindowsReader.init(stream, ctx.io, &rbuf, ctx.timeout_ms);
        var writer = TimedWindowsWriter.init(stream, ctx.io, &wbuf, ctx.timeout_ms);
        const reset = struct {
            fn f(ptr: *anyopaque) void {
                const r: *TimedWindowsReader = @ptrCast(@alignCast(ptr));
                r.resetDeadline();
            }
        }.f;
        serveHttpLoop(ctx, &reader.interface, &writer.interface, reset, &reader);
    } else {
        var reader = TimedPosixReader.init(stream, ctx.io, &rbuf, ctx.timeout_ms);
        var writer = TimedPosixWriter.init(stream, ctx.io, &wbuf, ctx.timeout_ms);
        const reset = struct {
            fn f(ptr: *anyopaque) void {
                const r: *TimedPosixReader = @ptrCast(@alignCast(ptr));
                r.resetDeadline();
            }
        }.f;
        serveHttpLoop(ctx, &reader.interface, &writer.interface, reset, &reader);
    }
}

fn handleConnectionWorker(ctx: ServerCtx, stream: Io.net.Stream) void {
    defer _ = ctx.active_conns.fetchSub(1, .acq_rel);
    handleConnection(ctx, stream);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());

    var port: u16 = 8080;
    var dir_path: []const u8 = "docs";

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--port") and i + 1 < args.len) {
            port = try std.fmt.parseInt(u16, args[i + 1], 10);
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--dir") and i + 1 < args.len) {
            dir_path = args[i + 1];
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--help") or std.mem.eql(u8, args[i], "-h")) {
            std.debug.print("usage: serve [--port 8080] [--dir docs]\n", .{});
            return;
        }
    }

    var root_dir = try Io.Dir.cwd().openDir(io, dir_path, .{});
    defer root_dir.close(io);

    const addr: Io.net.IpAddress = .{ .ip4 = .loopback(port) };
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    var stdout_buf: [512]u8 = undefined;
    var out_w = Io.File.stdout().writer(io, &stdout_buf);
    try out_w.interface.print("Serving {s} at http://127.0.0.1:{d}/ (max_conns={d}, timeout={d}ms)\n", .{
        dir_path,
        port,
        MAX_CONCURRENT_CONNS,
        SOCKET_TIMEOUT_MS,
    });
    try out_w.interface.flush();

    var active_conns: std.atomic.Value(usize) = .init(0);
    const ctx: ServerCtx = .{
        .gpa = gpa,
        .io = io,
        .root_dir = root_dir,
        .active_conns = &active_conns,
        .timeout_ms = SOCKET_TIMEOUT_MS,
    };
    while (true) {
        const stream = listener.accept(io) catch continue;
        if (!tryAcquireSlot(&active_conns, MAX_CONCURRENT_CONNS)) {
            sendServiceUnavailableAndClose(io, stream);
            continue;
        }
        if (std.Thread.spawn(.{}, handleConnectionWorker, .{ ctx, stream })) |th| {
            th.detach();
        } else |_| {
            _ = active_conns.fetchSub(1, .acq_rel);
            sendServiceUnavailableAndClose(io, stream);
        }
    }
}

test "sanitizeTarget handles root, subpaths, queries, and blocks traversal" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualSlices(u8, "index.html", sanitizeTarget("/", &buf).?);
    try std.testing.expectEqualSlices(u8, "index.html", sanitizeTarget("/?v=2#top", &buf).?);
    try std.testing.expectEqualSlices(u8, "sub/index.html", sanitizeTarget("/sub/", &buf).?);
    try std.testing.expectEqualSlices(u8, "wasm/demo.wasm", sanitizeTarget("/wasm/demo.wasm?cb=1", &buf).?);
    try std.testing.expectEqualSlices(u8, "a b.zig", sanitizeTarget("/a%20b.zig", &buf).?);

    try std.testing.expect(sanitizeTarget("/../secret.txt", &buf) == null);
    try std.testing.expect(sanitizeTarget("/a/b/../../secret.txt", &buf) == null);
    try std.testing.expect(sanitizeTarget("/%2e%2e/secret.txt", &buf) == null);
    try std.testing.expect(sanitizeTarget("/a\\b", &buf) == null);
    try std.testing.expect(sanitizeTarget("//etc/passwd", &buf) == null);
    try std.testing.expect(sanitizeTarget("/a%00b", &buf) == null);
}

test "mimeType maps required static web and zig/wasm extensions" {
    try std.testing.expectEqualSlices(u8, "text/html; charset=utf-8", mimeType("index.html"));
    try std.testing.expectEqualSlices(u8, "text/css; charset=utf-8", mimeType("style.css"));
    try std.testing.expectEqualSlices(u8, "application/javascript; charset=utf-8", mimeType("app.js"));
    try std.testing.expectEqualSlices(u8, "application/json; charset=utf-8", mimeType("data.json"));
    try std.testing.expectEqualSlices(u8, "application/wasm", mimeType("exhibit.wasm"));
    try std.testing.expectEqualSlices(u8, "text/plain; charset=utf-8", mimeType("main.zig"));
    try std.testing.expectEqualSlices(u8, "image/svg+xml", mimeType("logo.svg"));
    try std.testing.expectEqualSlices(u8, "image/png", mimeType("banner.png"));
    try std.testing.expectEqualSlices(u8, "application/octet-stream", mimeType("blob.bin"));
}

test "M-1 regression: tryAcquireSlot strictly caps active connections at MAX_CONCURRENT_CONNS" {
    var active: std.atomic.Value(usize) = .init(0);
    for (0..MAX_CONCURRENT_CONNS) |_| {
        try std.testing.expect(tryAcquireSlot(&active, MAX_CONCURRENT_CONNS));
    }
    try std.testing.expectEqual(MAX_CONCURRENT_CONNS, active.load(.acquire));
    try std.testing.expect(!tryAcquireSlot(&active, MAX_CONCURRENT_CONNS));
    _ = active.fetchSub(1, .acq_rel);
    try std.testing.expect(tryAcquireSlot(&active, MAX_CONCURRENT_CONNS));
    try std.testing.expect(!tryAcquireSlot(&active, MAX_CONCURRENT_CONNS));
}

test "M-1 regression: Slowloris partial-header socket disconnects on timeout and valid GET returns 200 OK" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "hello.txt", .data = "zig-olympics-ok" });

    const bind_addr: Io.net.IpAddress = .{ .ip4 = .loopback(0) };
    var listener = try bind_addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    const actual_addr = listener.socket.address;

    var active: std.atomic.Value(usize) = .init(0);
    const ctx: ServerCtx = .{
        .gpa = gpa,
        .io = io,
        .root_dir = tmp.dir,
        .active_conns = &active,
        .timeout_ms = 250,
    };

    // 1. Live Slowloris test: partial HTTP header with no terminating CRLFCRLF must time out cleanly.
    const slow_srv = try std.Thread.spawn(.{}, struct {
        fn run(l: *Io.net.Server, c: ServerCtx) void {
            const s = l.accept(c.io) catch return;
            _ = tryAcquireSlot(c.active_conns, MAX_CONCURRENT_CONNS);
            handleConnectionWorker(c, s);
        }
    }.run, .{ &listener, ctx });

    const slow_cli = try actual_addr.connect(io, .{ .mode = .stream });
    defer slow_cli.close(io);
    var slow_wbuf: [128]u8 = undefined;
    var slow_w = slow_cli.writer(io, &slow_wbuf);
    try slow_w.interface.writeAll("GET /hello.txt HTTP/1.1\r\nHost: localhost\r\n");
    try slow_w.interface.flush();

    const t0 = Io.Clock.awake.now(io).toMilliseconds();
    slow_srv.join();
    const dt_ms = Io.Clock.awake.now(io).toMilliseconds() - t0;
    try std.testing.expect(dt_ms >= 150 and dt_ms < 2000);
    try std.testing.expectEqual(@as(usize, 0), active.load(.acquire));

    // 2. Live valid GET test through timed reader/writer returns 200 OK + exact payload.
    const ok_srv = try std.Thread.spawn(.{}, struct {
        fn run(l: *Io.net.Server, c: ServerCtx) void {
            const s = l.accept(c.io) catch return;
            _ = tryAcquireSlot(c.active_conns, MAX_CONCURRENT_CONNS);
            handleConnectionWorker(c, s);
        }
    }.run, .{ &listener, ctx });

    const ok_cli = try actual_addr.connect(io, .{ .mode = .stream });
    defer ok_cli.close(io);
    var ok_wbuf: [256]u8 = undefined;
    var ok_w = ok_cli.writer(io, &ok_wbuf);
    try ok_w.interface.writeAll("GET /hello.txt HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    try ok_w.interface.flush();

    var ok_rbuf: [1024]u8 = undefined;
    var ok_r = ok_cli.reader(io, &ok_rbuf);
    var resp_acc: std.ArrayList(u8) = .empty;
    defer resp_acc.deinit(gpa);
    var chunk: [256]u8 = undefined;
    while (true) {
        const n = ok_r.interface.readSliceShort(&chunk) catch break;
        if (n == 0) break;
        try resp_acc.appendSlice(gpa, chunk[0..n]);
    }
    ok_srv.join();

    try std.testing.expect(std.mem.find(u8, resp_acc.items, "200 OK") != null);
    try std.testing.expect(std.mem.find(u8, resp_acc.items, "zig-olympics-ok") != null);
    try std.testing.expectEqual(@as(usize, 0), active.load(.acquire));
}
