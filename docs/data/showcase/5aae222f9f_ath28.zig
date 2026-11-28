//! TOPIC: [compilers and languages] Binary decision pattern compiler into switch-cascade decision DAG
//!
//! This module compiles a set of bit patterns (over a fixed number of boolean
//! variables) into a *reduced ordered binary decision diagram* (ROBDD) and then
//! lowers that DAG into a flat switch-cascade, i.e. a table of `switch` arms of
//! the form `id => state = if (bit) high else low`. The two representations are
//! semantically identical; the cascade is the executable "machine code" form.
//!
//! The implementation is canonical: structural sharing is enforced by a unique
//! table, and nodes whose two children coincide are collapsed. Because of that,
//! BDD-level operations (`and`, `or`, `xor`, negation) can be combined freely and
//! the resulting diagrams stay reduced, which makes equivalence/normalisation
//! tests meaningful (two different builds of the same function produce the exact
//! same node ids and node count).

const std = @import("std");
const Allocator = std.mem.Allocator;

/// Maximum supported number of boolean variables (a truth table has 2^n rows).
pub const max_vars: u8 = 16;

/// Terminal node ids. Node ids `>= 2` index into `Dag.nodes` at `id - 2`.
pub const terminal_false: u16 = 0;
pub const terminal_true: u16 = 1;

/// A decision node: test the variable at `level`, then follow `low` for a 0 bit
/// and `high` for a 1 bit. Level 0 is the most significant variable.
pub const Node = struct {
    level: u8,
    low: u16,
    high: u16,
};

/// Boolean binary operations supported by `Dag.apply`.
pub const Op = enum {
    op_and,
    op_or,
    op_xor,
};

/// A fixed-width bit pattern where `*` means "don't care".
pub const Pattern = struct {
    /// Bits that must be set in the input. Always a subset of `mask`.
    value: u16,
    /// Mask of bits the pattern constrains.
    mask: u16,

    /// Parse a `0`/`1`/`*` pattern, most significant bit first.
    pub fn parse(text: []const u8) !Pattern {
        if (text.len > max_vars) return error.PatternTooLong;
        var value: u16 = 0;
        var mask: u16 = 0;
        for (text) |c| {
            value <<= 1;
            mask <<= 1;
            switch (c) {
                '0' => mask |= 1,
                '1' => {
                    mask |= 1;
                    value |= 1;
                },
                '*' => {},
                else => return error.BadPatternChar,
            }
        }
        return .{ .value = value, .mask = mask };
    }

    /// True when every constrained bit of the pattern agrees with `input`.
    pub fn matches(self: Pattern, input: u16) bool {
        return (input & self.mask) == self.value;
    }
};

/// Reduced ordered BDD together with the unique table that maintains sharing.
pub const Dag = struct {
    gpa: Allocator,
    num_vars: u8,
    root: u16 = terminal_false,
    nodes: std.ArrayList(Node) = .empty,
    unique: std.AutoHashMapUnmanaged(u64, u16) = .empty,

    /// Create an empty diagram over `num_vars` variables.
    pub fn init(gpa: Allocator, num_vars: u8) !Dag {
        if (num_vars > max_vars) return error.TooManyVariables;
        return .{ .gpa = gpa, .num_vars = num_vars };
    }

    /// Release all storage owned by the diagram.
    pub fn deinit(self: *Dag) void {
        self.nodes.deinit(self.gpa);
        self.unique.deinit(self.gpa);
        self.* = undefined;
    }

    /// True when `id` denotes a Boolean constant rather than a decision node.
    pub fn isTerminal(id: u16) bool {
        return id < 2;
    }

    fn nodeAt(self: *const Dag, id: u16) Node {
        return self.nodes.items[id - 2];
    }

    fn levelOf(self: *const Dag, id: u16) u8 {
        return if (isTerminal(id)) self.num_vars else self.nodeAt(id).level;
    }

    /// Number of decision nodes in the unique table.
    pub fn nodeCount(self: *const Dag) usize {
        return self.nodes.items.len;
    }

    /// Intern a node, collapsing constant branches and reusing existing nodes.
    pub fn mk(self: *Dag, level: u8, low: u16, high: u16) !u16 {
        if (level >= self.num_vars) return error.LevelOutOfRange;
        if (low == high) return low;
        const key = (@as(u64, level) << 32) | (@as(u64, low) << 16) | @as(u64, high);
        if (self.unique.get(key)) |id| return id;
        try self.nodes.append(self.gpa, .{ .level = level, .low = low, .high = high });
        const id: u16 = @intCast(self.nodes.items.len + 1);
        try self.unique.put(self.gpa, key, id);
        return id;
    }

    /// Build the canonical diagram for a full truth table (indexed by input).
    pub fn fromTable(self: *Dag, table: []const bool) !u16 {
        const want = @as(usize, 1) << @intCast(self.num_vars);
        if (table.len != want) return error.TableSizeMismatch;
        return self.buildRange(table, 0, 0, table.len);
    }

    fn buildRange(self: *Dag, table: []const bool, level: u8, start: usize, len: usize) !u16 {
        if (level == self.num_vars) {
            std.debug.assert(len == 1);
            return if (table[start]) terminal_true else terminal_false;
        }
        const half = len / 2;
        const low = try self.buildRange(table, level + 1, start, half);
        const high = try self.buildRange(table, level + 1, start + half, half);
        return self.mk(level, low, high);
    }

    fn pack(op: Op, a: u16, b: u16) u64 {
        return (@as(u64, @backingInt(op)) << 32) | (@as(u64, a) << 16) | @as(u64, b);
    }

    fn terminalOp(op: Op, a: u16, b: u16) u16 {
        const av = a == terminal_true;
        const bv = b == terminal_true;
        const result = switch (op) {
            .op_and => av and bv,
            .op_or => av or bv,
            .op_xor => av != bv,
        };
        return if (result) terminal_true else terminal_false;
    }

    /// Combine two diagrams with a Boolean operation, returning the new root.
    pub fn apply(self: *Dag, op: Op, a: u16, b: u16) !u16 {
        var memo: std.AutoHashMapUnmanaged(u64, u16) = .empty;
        defer memo.deinit(self.gpa);
        return self.applyRec(op, a, b, &memo);
    }

    fn applyRec(
        self: *Dag,
        op: Op,
        a: u16,
        b: u16,
        memo: *std.AutoHashMapUnmanaged(u64, u16),
    ) !u16 {
        if (a == b) {
            return switch (op) {
                .op_and, .op_or => a,
                .op_xor => terminal_false,
            };
        }
        const la = self.levelOf(a);
        const lb = self.levelOf(b);
        if (la == self.num_vars and lb == self.num_vars) return terminalOp(op, a, b);
        if (la > lb) return self.applyRec(op, b, a, memo);
        const key = pack(op, a, b);
        if (memo.get(key)) |id| return id;
        const level = la;
        const an = self.nodeAt(a);
        const bn: ?Node = if (lb > level) null else self.nodeAt(b);
        const b_low = if (bn) |n| n.low else b;
        const b_high = if (bn) |n| n.high else b;
        const low = try self.applyRec(op, an.low, b_low, memo);
        const high = try self.applyRec(op, an.high, b_high, memo);
        const result = try self.mk(level, low, high);
        try memo.put(self.gpa, key, result);
        return result;
    }

    /// Logical negation of a diagram.
    pub fn negate(self: *Dag, id: u16) !u16 {
        var memo: std.AutoHashMapUnmanaged(u16, u16) = .empty;
        defer memo.deinit(self.gpa);
        return self.negateRec(id, &memo);
    }

    fn negateRec(self: *Dag, id: u16, memo: *std.AutoHashMapUnmanaged(u16, u16)) !u16 {
        if (id == terminal_false) return terminal_true;
        if (id == terminal_true) return terminal_false;
        if (memo.get(id)) |v| return v;
        const n = self.nodeAt(id);
        const low = try self.negateRec(n.low, memo);
        const high = try self.negateRec(n.high, memo);
        const result = try self.mk(n.level, low, high);
        try memo.put(self.gpa, id, result);
        return result;
    }

    /// Number of assignments satisfying the function rooted at `id`.
    /// Skipped levels above and within the DAG are accounted for.
    pub fn satCount(self: *const Dag, id: u16) !u64 {
        var memo: std.AutoHashMapUnmanaged(u16, u64) = .empty;
        defer memo.deinit(self.gpa);
        const base = try self.satRec(id, &memo);
        return base << @intCast(self.levelOf(id));
    }

    fn satRec(self: *const Dag, id: u16, memo: *std.AutoHashMapUnmanaged(u16, u64)) !u64 {
        if (id == terminal_false) return 0;
        if (id == terminal_true) return 1;
        if (memo.get(id)) |v| return v;
        const n = self.nodeAt(id);
        const low = try self.satRec(n.low, memo);
        const high = try self.satRec(n.high, memo);
        const shift_low: u6 = @intCast(self.levelOf(n.low) - n.level - 1);
        const shift_high: u6 = @intCast(self.levelOf(n.high) - n.level - 1);
        const total = (low << shift_low) + (high << shift_high);
        try memo.put(self.gpa, id, total);
        return total;
    }

    /// Evaluate the diagram on a concrete assignment.
    pub fn eval(self: *const Dag, root: u16, input: u16) bool {
        var id = root;
        while (!isTerminal(id)) {
            const n = self.nodeAt(id);
            const shift: u4 = @intCast(self.num_vars - 1 - n.level);
            const bit = (input >> shift) & 1;
            id = if (bit == 1) n.high else n.low;
        }
        return id == terminal_true;
    }

    /// Lower the DAG into Zig source implementing a switch cascade. The emitted
    /// body assumes a `state: u16` register, a `bits: []const bool` array indexed
    /// by decision level, and returns a `bool`.
    pub fn emitCascade(self: *const Dag, gpa: Allocator) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(gpa);
        try out.appendSlice(gpa, "switch (state) {\n");
        for (self.nodes.items, 0..) |n, i| {
            const id: u16 = @intCast(i + 2);
            const line = try std.fmt.allocPrint(
                gpa,
                "    {d} => state = if (bits[{d}]) {d} else {d},\n",
                .{ id, n.level, n.high, n.low },
            );
            defer gpa.free(line);
            try out.appendSlice(gpa, line);
        }
        try out.appendSlice(gpa,
            \\    0 => return false,
            \\    1 => return true,
            \\    else => unreachable,
            \\}
        );
        try out.append(gpa, '\n');
        return out.toOwnedSlice(gpa);
    }
};

/// Compile a list of patterns into a DAG matching their disjunction.
pub fn compilePatterns(gpa: Allocator, num_vars: u8, patterns: []const Pattern) !Dag {
    var dag = try Dag.init(gpa, num_vars);
    errdefer dag.deinit();
    const size = @as(usize, 1) << @intCast(num_vars);
    const table = try gpa.alloc(bool, size);
    defer gpa.free(table);
    for (table, 0..) |*slot, i| {
        const input: u16 = @intCast(i);
        var hit = false;
        for (patterns) |p| {
            if (p.matches(input)) {
                hit = true;
                break;
            }
        }
        slot.* = hit;
    }
    dag.root = try dag.fromTable(table);
    return dag;
}

/// Oracle: index of the first pattern matching `input`, or null. Used to
/// differentially check the compiled diagram.
pub fn firstMatch(patterns: []const Pattern, input: u16) ?usize {
    for (patterns, 0..) |p, i| {
        if (p.matches(input)) return i;
    }
    return null;
}

fn truthTable(gpa: Allocator, num_vars: u8, expected: *const fn (u16) bool) ![]bool {
    const size = @as(usize, 1) << @intCast(num_vars);
    const table = try gpa.alloc(bool, size);
    for (table, 0..) |*slot, i| slot.* = expected(@intCast(i));
    return table;
}

fn evalBits(num_vars: u8, input: u16, level: u8) bool {
    const shift: u4 = @intCast(num_vars - 1 - level);
    return (input >> shift) & 1 == 1;
}

test "pattern parse and matches" {
    const p = try Pattern.parse("1*0*");
    try std.testing.expectEqual(@as(u16, 0b1000), p.value);
    try std.testing.expectEqual(@as(u16, 0b1010), p.mask);
    try std.testing.expect(p.matches(0b1100));
    try std.testing.expect(p.matches(0b1101));
    try std.testing.expect(!p.matches(0b0100));
    try std.testing.expect(!p.matches(0b1111));

    const all = try Pattern.parse("****");
    try std.testing.expect(all.matches(0));
    try std.testing.expectEqual(@as(u16, 0), all.mask);

    try std.testing.expectError(error.BadPatternChar, Pattern.parse("10x1"));
    try std.testing.expectError(error.PatternTooLong, Pattern.parse("00000000000000001"));
}

test "fromTable builds canonical and/or diagrams" {
    const gpa = std.testing.allocator;
    var dag = try Dag.init(gpa, 2);
    defer dag.deinit();

    const and_table = [4]bool{ false, false, false, true };
    const and_root = try dag.fromTable(&and_table);
    try std.testing.expectEqual(@as(usize, 2), dag.nodeCount());
    try std.testing.expectEqual(@as(u64, 1), try dag.satCount(and_root));
    try std.testing.expect(dag.eval(and_root, 0b11));
    try std.testing.expect(!dag.eval(and_root, 0b10));
    try std.testing.expect(!dag.eval(and_root, 0b01));
    try std.testing.expect(!dag.eval(and_root, 0b00));

    const or_table = [4]bool{ false, true, true, true };
    const or_root = try dag.fromTable(&or_table);
    try std.testing.expectEqual(@as(u64, 3), try dag.satCount(or_root));
    try std.testing.expect(dag.eval(or_root, 0b01));
    try std.testing.expect(!dag.eval(or_root, 0b00));
}

test "fromTable rejects wrong sized tables" {
    const gpa = std.testing.allocator;
    var dag = try Dag.init(gpa, 3);
    defer dag.deinit();
    const short = [4]bool{ false, true, true, false };
    try std.testing.expectError(error.TableSizeMismatch, dag.fromTable(&short));
    try std.testing.expectEqual(@as(usize, 0), dag.nodeCount());
}

test "constant and projection functions reduce" {
    const gpa = std.testing.allocator;
    var dag = try Dag.init(gpa, 4);
    defer dag.deinit();

    const zero: [16]bool = @splat(false);
    const zero_root = try dag.fromTable(&zero);
    try std.testing.expectEqual(terminal_false, zero_root);
    try std.testing.expectEqual(@as(usize, 0), dag.nodeCount());
    try std.testing.expectEqual(@as(u64, 0), try dag.satCount(zero_root));

    const proj = try truthTable(gpa, 4, struct {
        fn f(input: u16) bool {
            return evalBits(4, input, 1);
        }
    }.f);
    defer gpa.free(proj);
    const proj_root = try dag.fromTable(proj);
    try std.testing.expectEqual(@as(usize, 1), dag.nodeCount());
    try std.testing.expectEqual(@as(u64, 8), try dag.satCount(proj_root));
    try std.testing.expect(dag.eval(proj_root, 0b0100));
    try std.testing.expect(!dag.eval(proj_root, 0b1000));
}

test "truth table round trip over every assignment" {
    const gpa = std.testing.allocator;
    var dag = try Dag.init(gpa, 3);
    defer dag.deinit();
    const table = try truthTable(gpa, 3, struct {
        fn f(input: u16) bool {
            const a = evalBits(3, input, 0);
            const b = evalBits(3, input, 1);
            const c = evalBits(3, input, 2);
            return (a and b) or c;
        }
    }.f);
    defer gpa.free(table);
    const root = try dag.fromTable(table);
    var sat: u64 = 0;
    var i: u16 = 0;
    while (i < 8) : (i += 1) {
        try std.testing.expectEqual(table[i], dag.eval(root, i));
        if (table[i]) sat += 1;
    }
    try std.testing.expectEqual(sat, try dag.satCount(root));
    try std.testing.expect(sat == 5);
}

test "apply identities, xor parity and negation" {
    const gpa = std.testing.allocator;
    var dag = try Dag.init(gpa, 3);
    defer dag.deinit();
    const table = try truthTable(gpa, 3, struct {
        fn f(input: u16) bool {
            return evalBits(3, input, 0) and !evalBits(3, input, 2);
        }
    }.f);
    defer gpa.free(table);
    const a = try dag.fromTable(table);

    try std.testing.expectEqual(a, try dag.apply(.op_and, a, a));
    try std.testing.expectEqual(a, try dag.apply(.op_or, a, a));
    try std.testing.expectEqual(terminal_false, try dag.apply(.op_xor, a, a));

    const b = try dag.negate(a);
    const a_or_not_a = try dag.apply(.op_or, a, b);
    try std.testing.expectEqual(terminal_true, a_or_not_a);
    try std.testing.expectEqual(@as(u64, 2), try dag.satCount(a));
    try std.testing.expectEqual(@as(u64, 6), try dag.satCount(b));
    var i: u16 = 0;
    while (i < 8) : (i += 1) {
        try std.testing.expectEqual(!dag.eval(a, i), dag.eval(b, i));
        try std.testing.expectEqual(dag.eval(a, i) != dag.eval(b, i), dag.eval(try dag.apply(.op_xor, a, b), i));
    }
}

test "De Morgan holds and stays reduced" {
    const gpa = std.testing.allocator;
    var dag = try Dag.init(gpa, 3);
    defer dag.deinit();
    const t1 = try truthTable(gpa, 3, struct {
        fn f(input: u16) bool {
            return evalBits(3, input, 0) or (evalBits(3, input, 1) and evalBits(3, input, 2));
        }
    }.f);
    defer gpa.free(t1);
    const t2 = try truthTable(gpa, 3, struct {
        fn f(input: u16) bool {
            return !(evalBits(3, input, 0) and evalBits(3, input, 1));
        }
    }.f);
    defer gpa.free(t2);
    const a = try dag.fromTable(t1);
    const b = try dag.fromTable(t2);

    const lhs = try dag.negate(try dag.apply(.op_and, a, b));
    const rhs = try dag.apply(.op_or, try dag.negate(a), try dag.negate(b));
    try std.testing.expectEqual(lhs, rhs);
    try std.testing.expectEqual(try dag.satCount(lhs), try dag.satCount(rhs));

    var i: u16 = 0;
    while (i < 8) : (i += 1) {
        try std.testing.expectEqual(dag.eval(lhs, i), dag.eval(rhs, i));
    }
    try std.testing.expectEqual(@as(u64, 5), try dag.satCount(lhs));
}

test "pattern compilation matches the naive oracle" {
    const gpa = std.testing.allocator;
    const patterns = [_]Pattern{
        try Pattern.parse("1**0"),
        try Pattern.parse("01*1"),
        try Pattern.parse("000*"),
    };
    var dag = try compilePatterns(gpa, 4, &patterns);
    defer dag.deinit();
    try std.testing.expectEqual(@as(u64, 8), try dag.satCount(dag.root));
    var i: u16 = 0;
    while (i < 16) : (i += 1) {
        const oracle = firstMatch(&patterns, i) != null;
        try std.testing.expectEqual(oracle, dag.eval(dag.root, i));
        if (oracle) {
            var covered = false;
            for (patterns) |p| covered = covered or p.matches(i);
            try std.testing.expect(covered);
        }
    }
}

test "disjoint and empty pattern sets compile to false" {
    const gpa = std.testing.allocator;
    const none_set = [_]Pattern{};
    var empty_dag = try compilePatterns(gpa, 3, &none_set);
    defer empty_dag.deinit();
    try std.testing.expectEqual(terminal_false, empty_dag.root);
    try std.testing.expectEqual(@as(usize, 0), empty_dag.nodeCount());
    try std.testing.expectEqual(@as(u64, 0), try empty_dag.satCount(empty_dag.root));

    const disjoint = [_]Pattern{
        try Pattern.parse("10"),
        try Pattern.parse("01"),
    };
    var d = try compilePatterns(gpa, 2, &disjoint);
    defer d.deinit();
    try std.testing.expectEqual(@as(u64, 2), try d.satCount(d.root));
    try std.testing.expect(d.eval(d.root, 0b10));
    try std.testing.expect(!d.eval(d.root, 0b11));
}

test "switch cascade emission covers every node exactly once" {
    const gpa = std.testing.allocator;
    var dag = try Dag.init(gpa, 3);
    defer dag.deinit();
    const table = try truthTable(gpa, 3, struct {
        fn f(input: u16) bool {
            return evalBits(3, input, 0) != (evalBits(3, input, 1) or evalBits(3, input, 2));
        }
    }.f);
    defer gpa.free(table);
    dag.root = try dag.fromTable(table);

    const code = try dag.emitCascade(gpa);
    defer gpa.free(code);
    try std.testing.expect(std.mem.find(u8, code, "switch (state) {") != null);
    try std.testing.expect(std.mem.find(u8, code, "0 => return false,") != null);
    try std.testing.expect(std.mem.find(u8, code, "1 => return true,") != null);
    try std.testing.expect(std.mem.find(u8, code, "else => unreachable,") != null);
    try std.testing.expectEqual(dag.nodeCount() + 3, std.mem.count(u8, code, "=>"));

    var id: u16 = 2;
    while (id < dag.nodeCount() + 2) : (id += 1) {
        const needle = try std.fmt.allocPrint(gpa, "    {d} => state", .{id});
        defer gpa.free(needle);
        try std.testing.expect(std.mem.find(u8, code, needle) != null);
    }
}

test "mk collapses and interns identical nodes" {
    const gpa = std.testing.allocator;
    var dag = try Dag.init(gpa, 3);
    defer dag.deinit();
    try std.testing.expectEqual(terminal_true, try dag.mk(0, terminal_true, terminal_true));
    try std.testing.expectEqual(@as(usize, 0), dag.nodeCount());
    const first = try dag.mk(1, terminal_false, terminal_true);
    const again = try dag.mk(1, terminal_false, terminal_true);
    try std.testing.expectEqual(first, again);
    try std.testing.expectEqual(@as(usize, 1), dag.nodeCount());
    try std.testing.expectError(error.LevelOutOfRange, dag.mk(3, 0, 1));
    try std.testing.expect(!dag.eval(first, 0b000));
    try std.testing.expect(dag.eval(first, 0b010));
}
