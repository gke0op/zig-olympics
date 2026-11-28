//! TOPIC: [ml and neural nets] Monte Carlo Tree Search (PUCT / AlphaZero backup) with virtual loss and Dirichlet root noise
//! TOPIC: symbolic and abstract math symbolic differentiation and CSE

const std = @import("std");

pub const Op = enum {
    num,
    add,
    sub,
    mul,
    div,
    neg,
    sin,
    cos,
    exp,
    log,
};

pub const Node = struct {
    op: Op = .num,
    arg0: u32 = 0,
    arg1: u32 = 0,
    value: f64 = 0.0,
};

pub const Sym = struct {
    gpa: std.mem.Allocator,
    nodes: std.ArrayList(Node) = .empty,

    pub fn init(gpa: std.mem.Allocator) Sym {
        return .{ .gpa = gpa, .nodes = .empty };
    }

    pub fn deinit(self: *Sym, gpa: std.mem.Allocator) void {
        self.nodes.deinit(gpa);
    }

    fn alloc(self: *Sym, node: Node) !u32 {
        try self.nodes.append(self.gpa, node);
        return @intCast(self.nodes.items.len - 1);
    }

    fn intern(self: *Sym, node: Node) !u32 {
        const items = self.nodes.items;
        var i: usize = 0;
        while (i < items.len) : (i += 1) {
            const existing = items[i];
            if (existing.op == node.op and existing.arg0 == node.arg0 and existing.arg1 == node.arg1 and existing.value == node.value) {
                return @intCast(i);
            }
        }
        return self.alloc(node);
    }

    pub fn num(self: *Sym, value: f64) !u32 {
        const node = Node{ .op = .num, .value = value };
        return self.intern(node);
    }

    pub fn unary(self: *Sym, op: Op, arg: u32) !u32 {
        const node = Node{ .op = op, .arg0 = arg };
        return self.intern(node);
    }

    pub fn binary(self: *Sym, op: Op, lhs: u32, rhs: u32) !u32 {
        const node = Node{ .op = op, .arg0 = lhs, .arg1 = rhs };
        return self.intern(node);
    }

    pub fn derivative(self: *Sym, expr: u32) !u32 {
        const node = self.nodes.items[expr];
        return switch (node.op) {
            .num => self.num(0.0),
            .add => {
                const lhs = try self.derivative(node.arg0);
                const rhs = try self.derivative(node.arg1);
                const one = try self.num(1.0);
                const lhs_term = try self.binary(.mul, lhs, one);
                const rhs_term = try self.binary(.mul, rhs, one);
                return self.binary(.add, lhs_term, rhs_term);
            },
            .sub => {
                const lhs = try self.derivative(node.arg0);
                const rhs = try self.derivative(node.arg1);
                const one = try self.num(1.0);
                const lhs_term = try self.binary(.mul, lhs, one);
                const rhs_term = try self.binary(.mul, rhs, one);
                return self.binary(.sub, lhs_term, rhs_term);
            },
            .mul => {
                const lhs = try self.derivative(node.arg0);
                const rhs = try self.derivative(node.arg1);
                const lhs_term = try self.binary(.mul, lhs, node.arg1);
                const rhs_term = try self.binary(.mul, node.arg0, rhs);
                return self.binary(.add, lhs_term, rhs_term);
            },
            .div => {
                const lhs = try self.derivative(node.arg0);
                const rhs = try self.derivative(node.arg1);
                const lhs_term = try self.binary(.mul, lhs, node.arg1);
                const rhs_term = try self.binary(.mul, node.arg0, rhs);
                const diff = try self.binary(.sub, lhs_term, rhs_term);
                const denom = try self.binary(.mul, node.arg1, node.arg1);
                return self.binary(.div, diff, denom);
            },
            .neg => self.num(-1.0),
            .sin => {
                const arg = try self.derivative(node.arg0);
                const cos_node = try self.unary(.cos, node.arg0);
                return self.binary(.mul, cos_node, arg);
            },
            .cos => {
                const arg = try self.derivative(node.arg0);
                const sin_node = try self.unary(.sin, node.arg0);
                const neg_sin = try self.unary(.neg, sin_node);
                return self.binary(.mul, neg_sin, arg);
            },
            .exp => {
                const arg = try self.derivative(node.arg0);
                const exp_node = try self.unary(.exp, node.arg0);
                return self.binary(.mul, exp_node, arg);
            },
            .log => {
                const arg = try self.derivative(node.arg0);
                return self.binary(.div, arg, node.arg0);
            },
        };
    }
};

test "constant derivative is zero" {
    const gpa = std.testing.allocator;
    var sym = Sym.init(gpa);
    defer sym.deinit(gpa);
    const c = try sym.num(5.0);
    const d = try sym.derivative(c);
    const node = sym.nodes.items[d];
    try std.testing.expectEqual(@as(f64, 0.0), node.value);
    try std.testing.expectEqual(Op.num, node.op);
    try std.testing.expectEqual(@as(u32, 0), node.arg0);
}

test "add derivative uses sum rule" {
    const gpa = std.testing.allocator;
    var sym = Sym.init(gpa);
    defer sym.deinit(gpa);
    const x = try sym.num(1.0);
    const y = try sym.num(2.0);
    const add = try sym.binary(.add, x, y);
    const d = try sym.derivative(add);
    const dnode = sym.nodes.items[d];
    try std.testing.expectEqual(Op.add, dnode.op);
    const lhs = dnode.arg0;
    const rhs = dnode.arg1;
    try std.testing.expectEqual(Op.mul, sym.nodes.items[lhs].op);
    try std.testing.expectEqual(Op.mul, sym.nodes.items[rhs].op);
}

test "mul derivative uses product rule" {
    const gpa = std.testing.allocator;
    var sym = Sym.init(gpa);
    defer sym.deinit(gpa);
    const x = try sym.num(1.0);
    const y = try sym.num(2.0);
    const mul = try sym.binary(.mul, x, y);
    const d = try sym.derivative(mul);
    const dnode = sym.nodes.items[d];
    try std.testing.expectEqual(Op.add, dnode.op);
    const lhs = dnode.arg0;
    const rhs = dnode.arg1;
    try std.testing.expectEqual(Op.mul, sym.nodes.items[lhs].op);
    try std.testing.expectEqual(Op.mul, sym.nodes.items[rhs].op);
}

test "div derivative uses quotient rule" {
    const gpa = std.testing.allocator;
    var sym = Sym.init(gpa);
    defer sym.deinit(gpa);
    const x = try sym.num(1.0);
    const y = try sym.num(2.0);
    const div = try sym.binary(.div, x, y);
    const d = try sym.derivative(div);
    const dnode = sym.nodes.items[d];
    try std.testing.expectEqual(Op.div, dnode.op);
    const diff = dnode.arg0;
    const denom = dnode.arg1;
    try std.testing.expectEqual(Op.sub, sym.nodes.items[diff].op);
    try std.testing.expectEqual(Op.mul, sym.nodes.items[denom].op);
}

test "sin derivative uses chain rule" {
    const gpa = std.testing.allocator;
    var sym = Sym.init(gpa);
    defer sym.deinit(gpa);
    const x = try sym.num(1.0);
    const sin_x = try sym.unary(.sin, x);
    const d = try sym.derivative(sin_x);
    const dnode = sym.nodes.items[d];
    try std.testing.expectEqual(Op.mul, dnode.op);
    const cos_node = dnode.arg0;
    const arg = dnode.arg1;
    try std.testing.expectEqual(Op.cos, sym.nodes.items[cos_node].op);
    try std.testing.expectEqual(Op.num, sym.nodes.items[arg].op);
}

test "cos derivative uses chain rule" {
    const gpa = std.testing.allocator;
    var sym = Sym.init(gpa);
    defer sym.deinit(gpa);
    const x = try sym.num(1.0);
    const cos_x = try sym.unary(.cos, x);
    const d = try sym.derivative(cos_x);
    const dnode = sym.nodes.items[d];
    try std.testing.expectEqual(Op.mul, dnode.op);
    const neg_sin = dnode.arg0;
    const arg = dnode.arg1;
    try std.testing.expectEqual(Op.neg, sym.nodes.items[neg_sin].op);
    try std.testing.expectEqual(Op.num, sym.nodes.items[arg].op);
}

test "exp derivative uses chain rule" {
    const gpa = std.testing.allocator;
    var sym = Sym.init(gpa);
    defer sym.deinit(gpa);
    const x = try sym.num(1.0);
    const exp_x = try sym.unary(.exp, x);
    const d = try sym.derivative(exp_x);
    const dnode = sym.nodes.items[d];
    try std.testing.expectEqual(Op.mul, dnode.op);
    const exp_node = dnode.arg0;
    const arg = dnode.arg1;
    try std.testing.expectEqual(Op.exp, sym.nodes.items[exp_node].op);
    try std.testing.expectEqual(Op.num, sym.nodes.items[arg].op);
}

test "cse interns identical expressions" {
    const gpa = std.testing.allocator;
    var sym = Sym.init(gpa);
    defer sym.deinit(gpa);
    const x = try sym.num(2.0);
    const y = try sym.num(3.0);
    const mul1 = try sym.binary(.mul, x, y);
    const mul2 = try sym.binary(.mul, x, y);
    try std.testing.expectEqual(mul1, mul2);
    const add1 = try sym.binary(.add, mul1, x);
    const add2 = try sym.binary(.add, mul1, x);
    try std.testing.expectEqual(add1, add2);
    const node = sym.nodes.items[mul1];
    try std.testing.expectEqual(Op.mul, node.op);
    try std.testing.expectEqual(x, node.arg0);
    try std.testing.expectEqual(y, node.arg1);
}
