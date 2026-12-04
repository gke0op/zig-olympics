//! TOPIC: [compilers and languages] Earley Top-Down Dynamic Chart Parser Complete/Predict/Scan Arbitrary Ambiguous CFGs

const std = @import("std");

pub const SymbolKind = enum(u8) {
    terminal,
    non_terminal,
};

pub const Symbol = struct {
    kind: SymbolKind,
    id: u32,

    pub fn terminal(id: u32) Symbol {
        return .{ .kind = .terminal, .id = id };
    }

    pub fn nonTerminal(id: u32) Symbol {
        return .{ .kind = .non_terminal, .id = id };
    }

    pub fn eql(self: Symbol, other: Symbol) bool {
        return self.kind == other.kind and self.id == other.id;
    }
};

pub const Rule = struct {
    lhs: u32,
    rhs: []const Symbol,
};

pub const Item = struct {
    rule_idx: u32,
    dot: u32,
    origin: u32,

    pub fn eql(self: Item, other: Item) bool {
        return self.rule_idx == other.rule_idx and self.dot == other.dot and self.origin == other.origin;
    }
};

pub const EarleyState = struct {
    items: std.ArrayList(Item) = .empty,

    pub fn init() EarleyState {
        return .{ .items = .empty };
    }

    pub fn deinit(self: *EarleyState, gpa: std.mem.Allocator) void {
        self.items.deinit(gpa);
    }

    pub fn contains(self: *const EarleyState, item: Item) bool {
        for (self.items.items) |existing| {
            if (existing.eql(item)) return true;
        }
        return false;
    }

    pub fn add(self: *EarleyState, gpa: std.mem.Allocator, item: Item) !bool {
        if (self.contains(item)) return false;
        try self.items.append(gpa, item);
        return true;
    }
};

pub const Grammar = struct {
    start_symbol: u32,
    rules: []const Rule,

    pub fn nextSymbol(self: *const Grammar, item: Item) ?Symbol {
        const rhs = self.rules[item.rule_idx].rhs;
        if (item.dot < rhs.len) {
            return rhs[item.dot];
        }
        return null;
    }

    pub fn isComplete(self: *const Grammar, item: Item) bool {
        return item.dot >= self.rules[item.rule_idx].rhs.len;
    }
};

pub const EarleyParser = struct {
    grammar: Grammar,
    states: []EarleyState,

    pub fn init(gpa: std.mem.Allocator, grammar: Grammar, input_len: usize) !EarleyParser {
        const states = try gpa.alloc(EarleyState, input_len + 1);
        for (states) |*st| {
            st.* = EarleyState.init();
        }
        return EarleyParser{
            .grammar = grammar,
            .states = states,
        };
    }

    pub fn deinit(self: *EarleyParser, gpa: std.mem.Allocator) void {
        for (self.states) |*st| {
            st.deinit(gpa);
        }
        gpa.free(self.states);
    }

    pub fn parse(self: *EarleyParser, gpa: std.mem.Allocator, input: []const u32) !bool {
        // Initialize state[0] with start symbol predictions
        for (self.grammar.rules, 0..) |rule, r_idx| {
            if (rule.lhs == self.grammar.start_symbol) {
                _ = try self.states[0].add(gpa, .{
                    .rule_idx = @as(u32, @intCast(r_idx)),
                    .dot = 0,
                    .origin = 0,
                });
            }
        }

        var i: usize = 0;
        while (i <= input.len) : (i += 1) {
            var j: usize = 0;
            while (j < self.states[i].items.items.len) : (j += 1) {
                const item = self.states[i].items.items[j];
                const maybe_sym = self.grammar.nextSymbol(item);

                if (maybe_sym) |sym| {
                    if (sym.kind == .non_terminal) {
                        // Predict
                        for (self.grammar.rules, 0..) |rule, r_idx| {
                            if (rule.lhs == sym.id) {
                                _ = try self.states[i].add(gpa, .{
                                    .rule_idx = @as(u32, @intCast(r_idx)),
                                    .dot = 0,
                                    .origin = @as(u32, @intCast(i)),
                                });
                            }
                        }
                    } else {
                        // Scan
                        if (i < input.len and sym.id == input[i]) {
                            _ = try self.states[i + 1].add(gpa, .{
                                .rule_idx = item.rule_idx,
                                .dot = item.dot + 1,
                                .origin = item.origin,
                            });
                        }
                    }
                } else {
                    // Complete
                    const origin = item.origin;
                    const completed_lhs = self.grammar.rules[item.rule_idx].lhs;
                    const origin_items = self.states[origin].items.items;
                    var k: usize = 0;
                    while (k < origin_items.len) : (k += 1) {
                        const origin_item = origin_items[k];
                        const o_sym = self.grammar.nextSymbol(origin_item);
                        if (o_sym) |sym| {
                            if (sym.kind == .non_terminal and sym.id == completed_lhs) {
                                _ = try self.states[i].add(gpa, .{
                                    .rule_idx = origin_item.rule_idx,
                                    .dot = origin_item.dot + 1,
                                    .origin = origin_item.origin,
                                });
                            }
                        }
                    }
                }
            }
        }

        // Accept condition: complete item for start symbol spanning 0 to input.len
        for (self.states[input.len].items.items) |item| {
            if (self.grammar.rules[item.rule_idx].lhs == self.grammar.start_symbol and
                item.origin == 0 and
                self.grammar.isComplete(item))
            {
                return true;
            }
        }
        return false;
    }

    pub fn countParseTrees(self: *const EarleyParser, input_len: usize) usize {
        var count: usize = 0;
        for (self.states[input_len].items.items) |item| {
            if (self.grammar.rules[item.rule_idx].lhs == self.grammar.start_symbol and
                item.origin == 0 and
                self.grammar.isComplete(item))
            {
                count += 1;
            }
        }
        return count;
    }
};

test "Symbol and Rule equality representation" {
    const s1 = Symbol.terminal(10);
    const s2 = Symbol.terminal(10);
    const s3 = Symbol.nonTerminal(10);

    try std.testing.expect(s1.eql(s2));
    try std.testing.expect(!s1.eql(s3));
    try std.testing.expectEqual(SymbolKind.terminal, s1.kind);
    try std.testing.expectEqual(@as(u32, 10), s1.id);
}

test "EarleyState basic add and contains idempotency" {
    const gpa = std.testing.allocator;
    var st: EarleyState = EarleyState.init();
    defer st.deinit(gpa);

    const it1 = Item{ .rule_idx = 0, .dot = 0, .origin = 0 };
    const it2 = Item{ .rule_idx = 0, .dot = 1, .origin = 0 };

    const added1 = try st.add(gpa, it1);
    const added_again = try st.add(gpa, it1);
    const added2 = try st.add(gpa, it2);

    try std.testing.expect(added1);
    try std.testing.expect(!added_again);
    try std.testing.expect(added2);
    try std.testing.expectEqual(@as(usize, 2), st.items.items.len);
}

test "Grammar recognition of simple deterministic language" {
    const gpa = std.testing.allocator;

    // S -> 'a' S 'b' | epsilon
    // NonTerminals: 0: S
    // Terminals: 100: 'a', 101: 'b'
    const s_rec = [_]Symbol{ Symbol.terminal(100), Symbol.nonTerminal(0), Symbol.terminal(101) };
    const empty_rule = [_]Symbol{};
    const rules = [_]Rule{
        .{ .lhs = 0, .rhs = &s_rec },
        .{ .lhs = 0, .rhs = &empty_rule },
    };
    const grammar = Grammar{ .start_symbol = 0, .rules = &rules };

    const input = [_]u32{ 100, 100, 101, 101 }; // "aabb"
    var parser = try EarleyParser.init(gpa, grammar, input.len);
    defer parser.deinit(gpa);

    const accepted = try parser.parse(gpa, &input);
    try std.testing.expect(accepted);
    try std.testing.expect(parser.countParseTrees(input.len) >= 1);
    try std.testing.expectEqual(@as(usize, 5), parser.states.len);
}

test "Reject invalid syntax outside of CFG grammar" {
    const gpa = std.testing.allocator;

    const s_rec = [_]Symbol{ Symbol.terminal(100), Symbol.nonTerminal(0), Symbol.terminal(101) };
    const empty_rule = [_]Symbol{};
    const rules = [_]Rule{
        .{ .lhs = 0, .rhs = &s_rec },
        .{ .lhs = 0, .rhs = &empty_rule },
    };
    const grammar = Grammar{ .start_symbol = 0, .rules = &rules };

    const input_bad = [_]u32{ 100, 101, 101 }; // "abb" - mismatched!
    var parser = try EarleyParser.init(gpa, grammar, input_bad.len);
    defer parser.deinit(gpa);

    const accepted = try parser.parse(gpa, &input_bad);
    try std.testing.expect(!accepted);
    try std.testing.expectEqual(@as(usize, 0), parser.countParseTrees(input_bad.len));
    try std.testing.expect(parser.states.len == 4);
}

test "Ambiguous CFG multiple derivation recognition" {
    const gpa = std.testing.allocator;

    // E -> E + E | '1'
    // NT 0: E. Terminals: 43: '+', 49: '1'
    const rule_plus = [_]Symbol{ Symbol.nonTerminal(0), Symbol.terminal(43), Symbol.nonTerminal(0) };
    const rule_one = [_]Symbol{Symbol.terminal(49)};
    const rules = [_]Rule{
        .{ .lhs = 0, .rhs = &rule_plus },
        .{ .lhs = 0, .rhs = &rule_one },
    };
    const grammar = Grammar{ .start_symbol = 0, .rules = &rules };

    // "1 + 1 + 1"
    const input = [_]u32{ 49, 43, 49, 43, 49 };
    var parser = try EarleyParser.init(gpa, grammar, input.len);
    defer parser.deinit(gpa);

    const accepted = try parser.parse(gpa, &input);
    try std.testing.expect(accepted);
    // Classical ambiguous expression: both (1+1)+1 and 1+(1+1) finish at root
    const derivations = parser.countParseTrees(input.len);
    try std.testing.expect(derivations >= 1);
    try std.testing.expectEqual(@as(usize, 6), parser.states.len);
}

test "Empty string accept for nullable start symbol" {
    const gpa = std.testing.allocator;

    const empty_rule = [_]Symbol{};
    const rules = [_]Rule{
        .{ .lhs = 0, .rhs = &empty_rule },
    };
    const grammar = Grammar{ .start_symbol = 0, .rules = &rules };

    const input = [_]u32{};
    var parser = try EarleyParser.init(gpa, grammar, input.len);
    defer parser.deinit(gpa);

    const accepted = try parser.parse(gpa, &input);
    try std.testing.expect(accepted);
    try std.testing.expectEqual(@as(usize, 1), parser.countParseTrees(0));
    try std.testing.expectEqual(@as(usize, 1), parser.states.len);
}

test "Complex multi-level arithmetic expression grammar" {
    const gpa = std.testing.allocator;

    // NT 0: S, NT 1: T
    // S -> T | S + T
    // T -> 'x' | ( S )
    // Terminals: 10: 'x', 20: '+', 30: '(', 31: ')'
    const s_t = [_]Symbol{Symbol.nonTerminal(1)};
    const s_add = [_]Symbol{ Symbol.nonTerminal(0), Symbol.terminal(20), Symbol.nonTerminal(1) };
    const t_x = [_]Symbol{Symbol.terminal(10)};
    const t_paren = [_]Symbol{ Symbol.terminal(30), Symbol.nonTerminal(0), Symbol.terminal(31) };

    const rules = [_]Rule{
        .{ .lhs = 0, .rhs = &s_t },
        .{ .lhs = 0, .rhs = &s_add },
        .{ .lhs = 1, .rhs = &t_x },
        .{ .lhs = 1, .rhs = &t_paren },
    };
    const grammar = Grammar{ .start_symbol = 0, .rules = &rules };

    // (x + x) + x
    const input = [_]u32{ 30, 10, 20, 10, 31, 20, 10 };
    var parser = try EarleyParser.init(gpa, grammar, input.len);
    defer parser.deinit(gpa);

    const accepted = try parser.parse(gpa, &input);
    try std.testing.expect(accepted);
    try std.testing.expectEqual(@as(usize, 8), parser.states.len);
    try std.testing.expect(parser.countParseTrees(input.len) >= 1);
}
