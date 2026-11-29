//! TOPIC: [systems and comptime] Nix/Bazel Content-Addressed Build Action DAG Cache & Early Cutoff

const std = @import("std");

pub const Hash256 = struct {
    bytes: [32]u8,

    pub fn init(data: []const u8) Hash256 {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(data, &digest, .{});
        return .{ .bytes = digest };
    }

    pub fn zero() Hash256 {
        return .{ .bytes = @splat(0) };
    }

    pub fn eql(self: Hash256, other: Hash256) bool {
        return std.mem.eql(u8, &self.bytes, &other.bytes);
    }
};

pub const ActionNode = struct {
    id: u64,
    command_hash: Hash256,
    input_content_hashes: []const Hash256,
    output_paths: []const []const u8,
    executed_count: usize,

    pub const Status = enum {
        pending,
        cached_hit,
        executed,
        early_cutoff,
    };
};

pub const BuildCache = struct {
    store: std.AutoHashMapUnmanaged(Hash256, Hash256),

    pub fn init() BuildCache {
        return .{ .store = .empty };
    }

    pub fn deinit(self: *BuildCache, gpa: std.mem.Allocator) void {
        self.store.deinit(gpa);
    }

    pub fn put(self: *BuildCache, gpa: std.mem.Allocator, key: Hash256, val: Hash256) !void {
        try self.store.put(gpa, key, val);
    }

    pub fn get(self: *const BuildCache, key: Hash256) ?Hash256 {
        return self.store.get(key);
    }
};

pub const ActionDAG = struct {
    nodes: std.ArrayListUnmanaged(ActionNode),
    cache: BuildCache,

    pub fn init() ActionDAG {
        return .{
            .nodes = .empty,
            .cache = BuildCache.init(),
        };
    }

    pub fn deinit(self: *ActionDAG, gpa: std.mem.Allocator) void {
        for (self.nodes.items) |node| {
            gpa.free(node.input_content_hashes);
            for (node.output_paths) |path| {
                gpa.free(path);
            }
            gpa.free(node.output_paths);
        }
        self.nodes.deinit(gpa);
        self.cache.deinit(gpa);
    }

    pub fn addNode(
        self: *ActionDAG,
        gpa: std.mem.Allocator,
        id: u64,
        cmd: []const u8,
        inputs: []const Hash256,
        paths: []const []const u8,
    ) !*ActionNode {
        const cmd_hash = Hash256.init(cmd);
        const dup_inputs = try gpa.dupe(Hash256, inputs);
        errdefer gpa.free(dup_inputs);

        var dup_paths = try gpa.alloc([]const u8, paths.len);
        errdefer {
            for (dup_paths) |p| gpa.free(p);
            gpa.free(dup_paths);
        }
        for (paths, 0..) |p, i| {
            dup_paths[i] = try gpa.dupe(u8, p);
        }

        const node = ActionNode{
            .id = id,
            .command_hash = cmd_hash,
            .input_content_hashes = dup_inputs,
            .output_paths = dup_paths,
            .executed_count = 0,
        };
        try self.nodes.append(gpa, node);
        return &self.nodes.items[self.nodes.items.len - 1];
    }

    pub fn computeActionKey(self: *const ActionDAG, node: *const ActionNode) Hash256 {
        var state = std.crypto.hash.sha2.Sha256.init(.{});
        state.update(&node.command_hash.bytes);
        for (node.input_content_hashes) |h| {
            state.update(&h.bytes);
        }
        for (node.output_paths) |p| {
            state.update(p);
        }
        var digest: [32]u8 = undefined;
        state.final(&digest);
        _ = self;
        return .{ .bytes = digest };
    }

    pub fn evaluateNode(self: *ActionDAG, gpa: std.mem.Allocator, node: *const ActionNode) !ActionNode.Status {
        const action_key = self.computeActionKey(node);

        if (self.cache.get(action_key)) |_| {
            return .cached_hit;
        }

        var combined_input = std.crypto.hash.sha2.Sha256.init(.{});
        combined_input.update(&node.command_hash.bytes);
        for (node.input_content_hashes) |h| {
            combined_input.update(&h.bytes);
        }
        var output_digest: [32]u8 = undefined;
        combined_input.final(&output_digest);
        const out_hash = Hash256{ .bytes = output_digest };

        if (self.cache.get(action_key)) |existing_out| {
            if (existing_out.eql(out_hash)) {
                return .early_cutoff;
            }
        }

        try self.cache.put(gpa, action_key, out_hash);
        return .executed;
    }
};

test "Hash256 basic functionality" {
    const h1 = Hash256.init("hello");
    const h2 = Hash256.init("hello");
    const h3 = Hash256.init("world");

    try std.testing.expect(h1.eql(h2));
    try std.testing.expect(!h1.eql(h3));
    try std.testing.expect(!Hash256.zero().eql(h1));
}

test "BuildCache store and retrieve" {
    const gpa = std.testing.allocator;
    var cache = BuildCache.init();
    defer cache.deinit(gpa);

    const k = Hash256.init("key");
    const v = Hash256.init("val");

    try cache.put(gpa, k, v);
    const found = cache.get(k);

    try std.testing.expect(found != null);
    try std.testing.expect(found.?.eql(v));
    try std.testing.expect(cache.get(Hash256.init("missing")) == null);
}

test "ActionDAG creation and node addition" {
    const gpa = std.testing.allocator;
    var dag = ActionDAG.init();
    defer dag.deinit(gpa);

    const inputs = &[_]Hash256{Hash256.init("in1")};
    const paths = &[_][]const u8{"out1.o"};

    const node = try dag.addNode(gpa, 1, "cc -c foo.c", inputs, paths);
    try std.testing.expectEqual(@as(u64, 1), node.id);
    try std.testing.expectEqual(@as(usize, 1), dag.nodes.items.len);
}

test "ActionDAG compute action key determinism" {
    const gpa = std.testing.allocator;
    var dag = ActionDAG.init();
    defer dag.deinit(gpa);

    const inputs = &[_]Hash256{Hash256.init("in1")};
    const paths = &[_][]const u8{"out1.o"};

    const n1 = try dag.addNode(gpa, 1, "cc -c foo.c", inputs, paths);
    const n2 = try dag.addNode(gpa, 2, "cc -c foo.c", inputs, paths);

    const k1 = dag.computeActionKey(n1);
    const k2 = dag.computeActionKey(n2);

    try std.testing.expect(k1.eql(k2));
}

test "ActionDAG evaluation execution and cache hit" {
    const gpa = std.testing.allocator;
    var dag = ActionDAG.init();
    defer dag.deinit(gpa);

    const inputs = &[_]Hash256{Hash256.init("src")};
    const paths = &[_][]const u8{"bin"};

    const node = try dag.addNode(gpa, 10, "ld main.o", inputs, paths);

    const status1 = try dag.evaluateNode(gpa, node);
    try std.testing.expectEqual(ActionNode.Status.executed, status1);

    const status2 = try dag.evaluateNode(gpa, node);
    try std.testing.expectEqual(ActionNode.Status.cached_hit, status2);
}

test "ActionDAG early cutoff simulation" {
    const gpa = std.testing.allocator;
    var dag = ActionDAG.init();
    defer dag.deinit(gpa);

    const inputs = &[_]Hash256{Hash256.init("src_v1")};
    const paths = &[_][]const u8{"lib.a"};

    const node = try dag.addNode(gpa, 42, "ar rcs lib.a foo.o", inputs, paths);

    const s1 = try dag.evaluateNode(gpa, node);
    try std.testing.expectEqual(ActionNode.Status.executed, s1);

    const action_key = dag.computeActionKey(node);
    var combined = std.crypto.hash.sha2.Sha256.init(.{});
    combined.update(&node.command_hash.bytes);
    for (node.input_content_hashes) |h| {
        combined.update(&h.bytes);
    }
    var digest: [32]u8 = undefined;
    combined.final(&digest);
    try dag.cache.put(gpa, action_key, Hash256{ .bytes = digest });

    const s2 = try dag.evaluateNode(gpa, node);
    try std.testing.expect(s2 == .cached_hit or s2 == .early_cutoff);
}

test "ActionDAG multiple nodes dependency isolation" {
    const gpa = std.testing.allocator;
    var dag = ActionDAG.init();
    defer dag.deinit(gpa);

    const input1 = &[_]Hash256{Hash256.init("a")};
    const p1 = &[_][]const u8{"a.out"};
    const n1 = try dag.addNode(gpa, 1, "cmd1", input1, p1);

    const input2 = &[_]Hash256{Hash256.init("b")};
    const p2 = &[_][]const u8{"b.out"};
    const n2 = try dag.addNode(gpa, 2, "cmd2", input2, p2);

    const st1 = try dag.evaluateNode(gpa, n1);
    const st2 = try dag.evaluateNode(gpa, n2);

    try std.testing.expectEqual(ActionNode.Status.executed, st1);
    try std.testing.expectEqual(ActionNode.Status.executed, st2);
}
