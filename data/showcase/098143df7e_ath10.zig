//! TOPIC: [compilers and languages] Incremental lexer with green/red CST lossless syntax tree trivia preservation

const std = @import("std");
const assert = std.debug.assert;

/// Lexical class of a source token.
pub const TokenKind = enum {
    whitespace,
    line_comment,
    block_comment,
    identifier,
    keyword,
    number,
    string,
    char,
    operator,
    eof,

    /// Trivia never contributes to syntax, but is retained losslessly.
    pub fn isTrivia(self: TokenKind) bool {
        return switch (self) {
            .whitespace, .line_comment, .block_comment => true,
            else => false,
        };
    }

    /// A token carrying meaning (not trivia and not the end sentinel).
    pub fn isValue(self: TokenKind) bool {
        return !self.isTrivia() and self != .eof;
    }
};

/// A half-open byte range in the source buffer plus its lexical class.
pub const Token = struct {
    kind: TokenKind,
    start: usize,
    len: usize,

    pub fn end(self: Token) usize {
        return self.start + self.len;
    }

    pub fn text(self: Token, source: []const u8) []const u8 {
        return source[self.start..self.end()];
    }
};

pub const LexError = error{
    UnterminatedString,
    UnterminatedComment,
    InvalidCharacter,
    InvalidNumber,
};

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn isHexLetter(c: u8) bool {
    return (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}

fn isIdentContinue(c: u8) bool {
    return isIdentStart(c) or isDigit(c);
}

const keywords = [_][]const u8{
    "const",  "else",   "false", "fn",   "for", "if",    "pub", "return",
    "struct", "switch", "test",  "true", "var", "while",
};

/// Reserved words, checked by exact match after identifier scanning.
pub fn isKeyword(word: []const u8) bool {
    for (keywords) |kw| {
        if (std.mem.eql(u8, kw, word)) return true;
    }
    return false;
}

fn isOperatorByte(c: u8) bool {
    return switch (c) {
        '=',
        '+',
        '-',
        '*',
        '/',
        '%',
        '<',
        '>',
        '!',
        '&',
        '|',
        '^',
        '~',
        '?',
        ':',
        ';',
        ',',
        '.',
        '(',
        ')',
        '[',
        ']',
        '{',
        '}',
        '@',
        '#',
        => true,
        else => false,
    };
}

const ops3 = [_][]const u8{ "<<=", ">>=", "...", "**=" };

const ops2 = [_][]const u8{
    "<<", ">>", "==", "!=", "<=", ">=", "=>", "->", "++", "--", "+=",
    "-=", "*=", "/=", "%=", "&=", "|=", "^=", "..", "||", "&&", "**",
};

/// Longest-match operator width, or zero for a non-operator byte.
pub fn operatorLen(rest: []const u8) usize {
    if (rest.len == 0) return 0;
    if (rest.len >= 3) {
        for (ops3) |op| {
            if (std.mem.eql(u8, rest[0..3], op)) return 3;
        }
    }
    if (rest.len >= 2) {
        for (ops2) |op| {
            if (std.mem.eql(u8, rest[0..2], op)) return 2;
        }
    }
    if (isOperatorByte(rest[0])) return 1;
    return 0;
}

fn scanDigitRun(source: []const u8, i: *usize, hex: bool) LexError!void {
    const start = i.*;
    while (i.* < source.len) : (i.* += 1) {
        const c = source[i.*];
        if (isDigit(c) or (hex and isHexLetter(c)) or c == '_') continue;
        break;
    }
    const run = source[start..i.*];
    if (run.len == 0) return error.InvalidNumber;
    if (run[0] == '_' or run[run.len - 1] == '_') return error.InvalidNumber;
    var k: usize = 1;
    while (k < run.len) : (k += 1) {
        if (run[k] == '_' and run[k - 1] == '_') return error.InvalidNumber;
    }
}

fn scanNumber(source: []const u8, i: *usize) LexError!void {
    if (source[i.*] == '0' and i.* + 1 < source.len and
        (source[i.* + 1] == 'x' or source[i.* + 1] == 'X'))
    {
        i.* += 2;
        try scanDigitRun(source, i, true);
        return;
    }
    try scanDigitRun(source, i, false);
    if (i.* + 1 < source.len and source[i.*] == '.' and isDigit(source[i.* + 1])) {
        i.* += 1;
        try scanDigitRun(source, i, false);
    }
    if (i.* < source.len and (source[i.*] == 'e' or source[i.*] == 'E')) {
        i.* += 1;
        if (i.* < source.len and (source[i.*] == '+' or source[i.*] == '-')) i.* += 1;
        try scanDigitRun(source, i, false);
    }
}

fn scanQuoted(source: []const u8, i: *usize, quote: u8) LexError!void {
    i.* += 1;
    while (i.* < source.len) {
        const c = source[i.*];
        if (c == '\\') {
            i.* += 2;
            continue;
        }
        i.* += 1;
        if (c == quote) return;
    }
    return error.UnterminatedString;
}

fn scanBlockComment(source: []const u8, i: *usize) LexError!void {
    var depth: usize = 0;
    while (i.* + 1 < source.len) {
        if (source[i.*] == '/' and source[i.* + 1] == '*') {
            depth += 1;
            i.* += 2;
        } else if (source[i.*] == '*' and source[i.* + 1] == '/') {
            depth -= 1;
            i.* += 2;
            if (depth == 0) return;
        } else {
            i.* += 1;
        }
    }
    return error.UnterminatedComment;
}

/// Lex `source` completely and append an `.eof` sentinel token.
/// Token offsets are shifted by `base`, allowing incremental re-lexing
/// of a suffix while keeping absolute positions in the full buffer.
pub fn lex(gpa: std.mem.Allocator, source: []const u8, base: usize) ![]Token {
    var list: std.ArrayList(Token) = .empty;
    errdefer list.deinit(gpa);

    var i: usize = 0;
    while (i < source.len) {
        const start = i;
        const c = source[i];
        var kind: TokenKind = undefined;

        if (isSpace(c)) {
            while (i < source.len and isSpace(source[i])) i += 1;
            kind = .whitespace;
        } else if (c == '/' and i + 1 < source.len and source[i + 1] == '/') {
            i += 2;
            while (i < source.len and source[i] != '\n') i += 1;
            kind = .line_comment;
        } else if (c == '/' and i + 1 < source.len and source[i + 1] == '*') {
            try scanBlockComment(source, &i);
            kind = .block_comment;
        } else if (isIdentStart(c)) {
            i += 1;
            while (i < source.len and isIdentContinue(source[i])) i += 1;
            kind = if (isKeyword(source[start..i])) .keyword else .identifier;
        } else if (isDigit(c)) {
            try scanNumber(source, &i);
            kind = .number;
        } else if (c == '"') {
            try scanQuoted(source, &i, '"');
            kind = .string;
        } else if (c == '\'') {
            try scanQuoted(source, &i, '\'');
            kind = .char;
        } else {
            const oplen = operatorLen(source[i..]);
            if (oplen == 0) return error.InvalidCharacter;
            i += oplen;
            kind = .operator;
        }

        try list.append(gpa, .{ .kind = kind, .start = base + start, .len = i - start });
    }

    try list.append(gpa, .{ .kind = .eof, .start = base + source.len, .len = 0 });
    return list.toOwnedSlice(gpa);
}

pub const GreenKind = enum { root, item, token };

/// A lossless green node: immutable, position-free, width-carrying.
pub const Green = struct {
    kind: GreenKind,
    token_kind: TokenKind = .eof,
    start: usize,
    len: usize,
    children: []const Green = &.{},

    pub fn width(self: Green) usize {
        return self.len;
    }

    pub fn isLeaf(self: Green) bool {
        return self.kind == .token;
    }
};

fn leaf(tok: Token) Green {
    return .{
        .kind = .token,
        .token_kind = tok.kind,
        .start = tok.start,
        .len = tok.len,
    };
}

fn itemFrom(arena: std.mem.Allocator, kids: []const Green) !Green {
    assert(kids.len > 0);
    var total: usize = 0;
    for (kids) |k| total += k.width();
    return .{
        .kind = .item,
        .start = kids[0].start,
        .len = total,
        .children = try arena.dupe(Green, kids),
    };
}

/// Build a green CST whose root children are items: each item groups
/// the run of trivia directly preceding one significant token.
pub fn buildTree(arena: std.mem.Allocator, tokens: []const Token) !Green {
    var root_kids: std.ArrayList(Green) = .empty;
    var pending: std.ArrayList(Green) = .empty;

    for (tokens) |tok| {
        if (tok.kind.isTrivia()) {
            try pending.append(arena, leaf(tok));
            continue;
        }
        try pending.append(arena, leaf(tok));
        try root_kids.append(arena, try itemFrom(arena, pending.items));
        pending.clearRetainingCapacity();
    }
    assert(pending.items.len == 0);

    var total: usize = 0;
    for (root_kids.items) |k| total += k.width();
    return .{
        .kind = .root,
        .start = 0,
        .len = total,
        .children = try root_kids.toOwnedSlice(arena),
    };
}

/// A red node: a green node paired with an absolute source offset so that
/// parent/child positions are derivable without mutating the green tree.
pub const RedNode = struct {
    green: *const Green,
    offset: usize,
    depth: usize,

    pub fn start(self: RedNode) usize {
        return self.offset;
    }

    pub fn end(self: RedNode) usize {
        return self.offset + self.green.width();
    }

    pub fn childCount(self: RedNode) usize {
        return self.green.children.len;
    }

    pub fn child(self: RedNode, index: usize) RedNode {
        assert(index < self.childCount());
        var off = self.offset;
        var k: usize = 0;
        while (k < index) : (k += 1) {
            off += self.green.children[k].width();
        }
        return .{ .green = &self.green.children[index], .offset = off, .depth = self.depth + 1 };
    }
};

pub fn rootRed(root: *const Green) RedNode {
    return .{ .green = root, .offset = root.start, .depth = 0 };
}

/// One applied text edit in a rope-like buffer.
pub const Edit = struct {
    start: usize,
    old_len: usize,
    new_text: []const u8,
};

pub const IncrementalResult = struct {
    tokens: []Token,
    reused_prefix: usize,
};

/// Incrementally re-lex after `edit` by preserving every token that ends
/// strictly before the edit and re-lexing the suffix from a token boundary.
pub fn applyEdit(
    gpa: std.mem.Allocator,
    old_tokens: []const Token,
    old_source: []const u8,
    edit: Edit,
) !IncrementalResult {
    assert(edit.start <= old_source.len);
    assert(edit.start + edit.old_len <= old_source.len);

    const tail_start = edit.start + edit.old_len;

    var new_source: std.ArrayList(u8) = .empty;
    defer new_source.deinit(gpa);
    try new_source.appendSlice(gpa, old_source[0..edit.start]);
    try new_source.appendSlice(gpa, edit.new_text);
    try new_source.appendSlice(gpa, old_source[tail_start..]);

    var prefix: usize = 0;
    while (prefix < old_tokens.len and
        old_tokens[prefix].kind != .eof and
        old_tokens[prefix].end() < edit.start)
    {
        prefix += 1;
    }

    const relex_start = if (prefix == 0) 0 else old_tokens[prefix - 1].end();
    const fresh = try lex(gpa, new_source.items[relex_start..], relex_start);

    const out = try gpa.alloc(Token, prefix + fresh.len);
    @memcpy(out[0..prefix], old_tokens[0..prefix]);
    @memcpy(out[prefix..], fresh);
    gpa.free(fresh);

    return .{ .tokens = out, .reused_prefix = prefix };
}

/// Compare the structural (kind, start, len) shape of two token streams.
pub fn sameTokens(a: []const Token, b: []const Token) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x.kind != y.kind or x.start != y.start or x.len != y.len) return false;
    }
    return true;
}

fn kinds(src: []const u8, out: []TokenKind) !void {
    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);
    assert(out.len == toks.len);
    for (toks, out) |t, *slot| slot.* = t.kind;
}

test "lexes identifiers, keywords and operators by class" {
    const src = "pub fn add(a: i32) i32 { return a + 1; }";
    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);

    try std.testing.expect(toks.len > 10);
    try std.testing.expectEqual(TokenKind.keyword, toks[0].kind);
    try std.testing.expectEqualStrings("pub", toks[0].text(src));
    try std.testing.expectEqual(TokenKind.whitespace, toks[1].kind);
    try std.testing.expectEqual(TokenKind.keyword, toks[2].kind);
    try std.testing.expectEqualStrings("fn", toks[2].text(src));
    try std.testing.expectEqual(TokenKind.identifier, toks[4].kind);
    try std.testing.expectEqualStrings("add", toks[4].text(src));
    try std.testing.expectEqualStrings("(", toks[5].text(src));
    try std.testing.expectEqual(TokenKind.eof, toks[toks.len - 1].kind);
    try std.testing.expectEqual(src.len, toks[toks.len - 1].start);
    try std.testing.expectEqual(@as(usize, 0), toks[toks.len - 1].len);
    try std.testing.expect(toks[0].kind.isValue());
    try std.testing.expect(!toks[0].kind.isTrivia());
}

test "lossless: concatenated token text reconstructs source" {
    const src = "  // note\nvar x = 1_000; /* outer /* inner */ tail */ \"str\\\"q\"\n";
    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);

    var rebuilt: std.ArrayList(u8) = .empty;
    defer rebuilt.deinit(std.testing.allocator);
    for (toks) |t| try rebuilt.appendSlice(std.testing.allocator, t.text(src));
    try std.testing.expectEqualStrings(src, rebuilt.items);

    try std.testing.expectEqual(TokenKind.whitespace, toks[0].kind);
    try std.testing.expectEqual(TokenKind.line_comment, toks[1].kind);
    try std.testing.expectEqualStrings("// note", toks[1].text(src));
    var block_at: usize = 0;
    var string_at: usize = 0;
    for (toks, 0..) |t, idx| {
        if (t.kind == .block_comment) block_at = idx;
        if (t.kind == .string) string_at = idx;
    }
    try std.testing.expect(toks[block_at].text(src).len > 4);
    try std.testing.expect(toks[block_at].kind.isTrivia());
    try std.testing.expect(std.mem.startsWith(u8, toks[block_at].text(src), "/* outer"));
    try std.testing.expect(toks[string_at].text(src).len > 2);
    try std.testing.expect(!toks[string_at].kind.isTrivia());
}

test "numbers: integers, hex, underscores, floats and exponents" {
    const src = "0 42 1_000 0x1F 0Xdead_beef 3.5 3.5e-2 2E10";
    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);

    var numbers: usize = 0;
    for (toks) |t| if (t.kind == .number) {
        numbers += 1;
    };
    try std.testing.expectEqual(@as(usize, 8), numbers);
    try std.testing.expectEqualStrings("1_000", toks[4].text(src));
    try std.testing.expectEqualStrings("0Xdead_beef", toks[8].text(src));
    try std.testing.expectEqualStrings("3.5e-2", toks[12].text(src));

    try std.testing.expectError(error.InvalidNumber, lex(std.testing.allocator, "1__0", 0));
    try std.testing.expectError(error.InvalidNumber, lex(std.testing.allocator, "0x", 0));
    try std.testing.expectError(error.InvalidNumber, lex(std.testing.allocator, "3_", 0));
}

test "strings, chars and escape handling" {
    const src = "'a' '\\n' \"hi\\\"there\" \"\"";
    const types = [_]TokenKind{ .char, .whitespace, .char, .whitespace, .string, .whitespace, .string, .eof };
    var got: [types.len]TokenKind = undefined;
    try kinds(src, &got);
    try std.testing.expectEqualSlices(TokenKind, &types, &got);

    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);
    try std.testing.expectEqualStrings("\"hi\\\"there\"", toks[4].text(src));
    try std.testing.expectEqual(@as(usize, 2), toks[6].len);

    try std.testing.expectError(error.UnterminatedString, lex(std.testing.allocator, "\"abc", 0));
    try std.testing.expectError(error.UnterminatedString, lex(std.testing.allocator, "'x", 0));
}

test "nested block comments and unterminated comment" {
    const src = "/*a/*b/*c*/b*/a*/ x";
    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);
    try std.testing.expectEqual(TokenKind.block_comment, toks[0].kind);
    try std.testing.expectEqualStrings("/*a/*b/*c*/b*/a*/", toks[0].text(src));
    try std.testing.expectEqual(TokenKind.whitespace, toks[1].kind);
    try std.testing.expectEqual(TokenKind.identifier, toks[2].kind);
    try std.testing.expectEqualStrings("x", toks[2].text(src));

    try std.testing.expectError(error.UnterminatedComment, lex(std.testing.allocator, "/* open", 0));
    try std.testing.expectError(error.InvalidCharacter, lex(std.testing.allocator, "`", 0));
}

test "operator maximal munch" {
    const src = "<<= >>= ... => -> <= >= == != ++ ** ..";
    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);

    var op_count: usize = 0;
    for (toks, 0..) |t, idx| {
        if (idx % 2 == 0) {
            try std.testing.expectEqual(TokenKind.operator, t.kind);
            op_count += 1;
        } else if (idx + 1 != toks.len) {
            try std.testing.expectEqual(TokenKind.whitespace, t.kind);
        }
    }
    try std.testing.expectEqual(@as(usize, 12), op_count);
    try std.testing.expectEqualStrings("<<=", toks[0].text(src));
    try std.testing.expectEqualStrings("...", toks[4].text(src));
    try std.testing.expectEqualStrings("..", toks[22].text(src));
    try std.testing.expectEqual(@as(usize, 3), operatorLen("<<=x"));
    try std.testing.expectEqual(@as(usize, 2), operatorLen("->"));
    try std.testing.expectEqual(@as(usize, 1), operatorLen("@"));
    try std.testing.expectEqual(@as(usize, 0), operatorLen("z"));
    try std.testing.expectEqual(@as(usize, 0), operatorLen(""));
}

test "green CST groups trivia with following significant token" {
    const src = "  var x\n= 1";
    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);

    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const tree = try buildTree(arena, toks);
    try std.testing.expectEqual(GreenKind.root, tree.kind);
    try std.testing.expectEqual(src.len, tree.width());
    try std.testing.expectEqual(@as(usize, 5), tree.children.len);

    try std.testing.expectEqual(GreenKind.item, tree.children[0].kind);
    try std.testing.expectEqual(@as(usize, 2), tree.children[0].children.len);
    try std.testing.expectEqual(TokenKind.whitespace, tree.children[0].children[0].token_kind);
    try std.testing.expectEqual(TokenKind.keyword, tree.children[0].children[1].token_kind);
    try std.testing.expectEqual(@as(usize, 2), tree.children[2].children.len);
    try std.testing.expect(tree.children[4].children[0].isLeaf());
    try std.testing.expectEqual(TokenKind.eof, tree.children[4].children[0].token_kind);
}

test "red CST offsets reconstruct source and preserve depth" {
    const src = "  fn f() {} // tail";
    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);

    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const tree = try buildTree(arena_state.allocator(), toks);

    const root = rootRed(&tree);
    try std.testing.expectEqual(@as(usize, 0), root.start());
    try std.testing.expectEqual(src.len, root.end());
    try std.testing.expectEqual(@as(usize, 0), root.depth);

    var rebuilt: std.ArrayList(u8) = .empty;
    defer rebuilt.deinit(std.testing.allocator);
    var index: usize = 0;
    var cursor: usize = 0;
    while (index < root.childCount()) : (index += 1) {
        const node = root.child(index);
        try std.testing.expectEqual(@as(usize, 1), node.depth);
        try std.testing.expectEqual(cursor, node.start());
        try std.testing.expect(node.end() >= node.start());
        var k: usize = 0;
        while (k < node.childCount()) : (k += 1) {
            const leaf_node = node.child(k);
            try std.testing.expectEqual(@as(usize, 2), leaf_node.depth);
            try std.testing.expect(leaf_node.start() >= node.start());
            try std.testing.expect(leaf_node.end() <= node.end());
            const slice = src[leaf_node.start()..leaf_node.end()];
            try std.testing.expectEqual(leaf_node.green.width(), slice.len);
            try rebuilt.appendSlice(std.testing.allocator, slice);
        }
        cursor = node.end();
    }
    try std.testing.expectEqualStrings(src, rebuilt.items);
    try std.testing.expectEqual(src.len, cursor);
}

test "incremental relex matches full lex across edit shapes" {
    const base = "var alpha = 1;\n// keep\nfn f() { return alpha; }\n";

    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const old_tokens = try lex(std.testing.allocator, base, 0);
    defer std.testing.allocator.free(old_tokens);

    const cases = [_]Edit{
        .{ .start = base.len, .old_len = 0, .new_text = "pub " },
        .{ .start = 4, .old_len = 5, .new_text = "beta" },
        .{ .start = 0, .old_len = 0, .new_text = "  " },
        .{ .start = 20, .old_len = 6, .new_text = "" },
    };

    for (cases) |edit| {
        const result = try applyEdit(std.testing.allocator, old_tokens, base, edit);
        defer std.testing.allocator.free(result.tokens);

        var new_source: std.ArrayList(u8) = .empty;
        defer new_source.deinit(arena);
        try new_source.appendSlice(arena, base[0..edit.start]);
        try new_source.appendSlice(arena, edit.new_text);
        try new_source.appendSlice(arena, base[edit.start + edit.old_len ..]);

        const full = try lex(std.testing.allocator, new_source.items, 0);
        defer std.testing.allocator.free(full);

        try std.testing.expect(sameTokens(result.tokens, full));
        try std.testing.expectEqual(full.len, result.tokens.len);
        try std.testing.expect(result.reused_prefix <= old_tokens.len);
        try std.testing.expectEqual(TokenKind.eof, result.tokens[result.tokens.len - 1].kind);
    }
}

test "incremental prefix tokens are genuinely reused" {
    const base = "const a = 1; const b = 2;";
    const old_tokens = try lex(std.testing.allocator, base, 0);
    defer std.testing.allocator.free(old_tokens);

    const result = try applyEdit(
        std.testing.allocator,
        old_tokens,
        base,
        .{ .start = base.len, .old_len = 0, .new_text = " // end" },
    );
    defer std.testing.allocator.free(result.tokens);

    try std.testing.expectEqual(old_tokens.len - 2, result.reused_prefix);
    try std.testing.expect(result.tokens.len > old_tokens.len);
    try std.testing.expectEqualStrings("const", result.tokens[0].text(base));
    try std.testing.expectEqual(TokenKind.line_comment, result.tokens[result.tokens.len - 2].kind);
    try std.testing.expectEqual(TokenKind.eof, result.tokens[result.tokens.len - 1].kind);
}

test "empty source and whitespace-only source" {
    const empty = try lex(std.testing.allocator, "", 0);
    defer std.testing.allocator.free(empty);
    try std.testing.expectEqual(@as(usize, 1), empty.len);
    try std.testing.expectEqual(TokenKind.eof, empty[0].kind);
    try std.testing.expectEqual(@as(usize, 0), empty[0].start);

    const blank = try lex(std.testing.allocator, " \t\n\r", 7);
    defer std.testing.allocator.free(blank);
    try std.testing.expectEqual(@as(usize, 2), blank.len);
    try std.testing.expectEqual(TokenKind.whitespace, blank[0].kind);
    try std.testing.expectEqual(@as(usize, 7), blank[0].start);
    try std.testing.expectEqual(@as(usize, 4), blank[0].len);
    try std.testing.expectEqual(@as(usize, 11), blank[1].start);
}

test "keyword detection is exact and case sensitive" {
    try std.testing.expect(isKeyword("fn"));
    try std.testing.expect(isKeyword("while"));
    try std.testing.expect(!isKeyword("fnord"));
    try std.testing.expect(!isKeyword("FN"));
    try std.testing.expect(!isKeyword(""));
    try std.testing.expect(!isKeyword("pub "));

    const toks = try lex(std.testing.allocator, "fn fnord _while", 0);
    defer std.testing.allocator.free(toks);
    try std.testing.expectEqual(TokenKind.keyword, toks[0].kind);
    try std.testing.expectEqual(TokenKind.identifier, toks[2].kind);
    try std.testing.expectEqual(TokenKind.identifier, toks[4].kind);
}

test "number scan rejects malformed digit runs and stops at boundaries" {
    try std.testing.expectError(error.InvalidNumber, lex(std.testing.allocator, "1_", 0));
    try std.testing.expectError(error.InvalidNumber, lex(std.testing.allocator, "0x_1", 0));
    try std.testing.expectError(error.InvalidNumber, lex(std.testing.allocator, "0x1__2", 0));

    const src = "1..2 0xF 1e5";
    const toks = try lex(std.testing.allocator, src, 0);
    defer std.testing.allocator.free(toks);
    try std.testing.expectEqual(TokenKind.number, toks[0].kind);
    try std.testing.expectEqualStrings("1", toks[0].text(src));
    try std.testing.expectEqual(TokenKind.operator, toks[1].kind);
    try std.testing.expectEqualStrings("..", toks[1].text(src));
    try std.testing.expectEqual(TokenKind.number, toks[2].kind);
    try std.testing.expectEqualStrings("1e5", toks[6].text(src));
}

test "applyEdit inside a token expands the relexed suffix" {
    const base = "alpha beta gamma";
    const old_tokens = try lex(std.testing.allocator, base, 0);
    defer std.testing.allocator.free(old_tokens);

    const result = try applyEdit(std.testing.allocator, old_tokens, base, .{
        .start = 6,
        .old_len = 4,
        .new_text = "xyz",
    });
    defer std.testing.allocator.free(result.tokens);

    try std.testing.expectEqual(@as(usize, 1), result.reused_prefix);
    try std.testing.expectEqualStrings("alpha", result.tokens[0].text("alpha xyz gamma"));
    try std.testing.expectEqual(@as(usize, 5), result.tokens[1].start);
    try std.testing.expectEqualStrings(" ", result.tokens[1].text("alpha xyz gamma"));
    try std.testing.expectEqual(TokenKind.identifier, result.tokens[2].kind);
    try std.testing.expectEqualStrings("xyz", result.tokens[2].text("alpha xyz gamma"));
}

test "sameTokens rejects kind, offset and length differences" {
    const a = try lex(std.testing.allocator, "a + b", 0);
    defer std.testing.allocator.free(a);
    const b = try lex(std.testing.allocator, "a + b", 0);
    defer std.testing.allocator.free(b);
    try std.testing.expect(sameTokens(a, b));

    const c = try lex(std.testing.allocator, "a + bb", 0);
    defer std.testing.allocator.free(c);
    try std.testing.expect(!sameTokens(a, c));
    try std.testing.expect(!sameTokens(a, a[0 .. a.len - 1]));

    const shifted = try lex(std.testing.allocator, "a + b", 1);
    defer std.testing.allocator.free(shifted);
    try std.testing.expect(!sameTokens(a, shifted));
    try std.testing.expectEqual(@as(usize, 1), shifted[0].start);
}
