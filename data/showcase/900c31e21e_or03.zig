//! TOPIC: [systems and comptime] Tiny Neural Tensor Compiler & Autograd Engine

const std = @import("std");

pub const TensorType = enum {
    f32_t,
};

pub const Tensor = struct {
    shape: [4]usize,
    data: []f32,
    grad: []f32,
    requires_grad: bool,

    pub fn init(gpa: std.mem.Allocator, shape: [4]usize, requires_grad: bool) !Tensor {
        const total_size = shape[0] * shape[1] * shape[2] * shape[3];
        const data = try gpa.alloc(f32, total_size);
        @memset(data, 0.0);
        const grad = if (requires_grad) blk: {
            const g = try gpa.alloc(f32, total_size);
            @memset(g, 0.0);
            break :blk g;
        } else try gpa.alloc(f32, 0);
        return Tensor{
            .shape = shape,
            .data = data,
            .grad = grad,
            .requires_grad = requires_grad,
        };
    }

    pub fn deinit(self: *Tensor, gpa: std.mem.Allocator) void {
        gpa.free(self.data);
        if (self.requires_grad) {
            gpa.free(self.grad);
        }
    }

    pub fn size(self: Tensor) usize {
        return self.shape[0] * self.shape[1] * self.shape[2] * self.shape[3];
    }
};

pub const OpType = enum {
    add,
    mul,
    relu,
    sum,
};

pub const Node = struct {
    op: OpType,
    inputs: [2]?*Node,
    tensor: Tensor,
    grad_fn: ?*const fn (gpa: std.mem.Allocator, node: *Node) anyerror!void,

    pub fn deinit(self: *Node, gpa: std.mem.Allocator) void {
        self.tensor.deinit(gpa);
        gpa.destroy(self);
    }
};

pub const Graph = struct {
    nodes: std.ArrayListUnmanaged(*Node),

    pub fn init() Graph {
        return Graph{
            .nodes = .empty,
        };
    }

    pub fn deinit(self: *Graph, gpa: std.mem.Allocator) void {
        for (self.nodes.items) |node| {
            node.deinit(gpa);
        }
        self.nodes.deinit(gpa);
    }

    pub fn addNode(self: *Graph, gpa: std.mem.Allocator, op: OpType, inputs: [2]?*Node, tensor: Tensor, grad_fn: ?*const fn (gpa: std.mem.Allocator, node: *Node) anyerror!void) !*Node {
        const node = try gpa.create(Node);
        node.* = Node{
            .op = op,
            .inputs = inputs,
            .tensor = tensor,
            .grad_fn = grad_fn,
        };
        try self.nodes.append(gpa, node);
        return node;
    }
};

fn reluGrad(gpa: std.mem.Allocator, node: *Node) !void {
    _ = gpa;
    const input_node = node.inputs[0] orelse return;
    if (!input_node.tensor.requires_grad) return;

    const n = node.tensor.size();
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const val = node.tensor.data[i];
        const g = if (val > 0.0) node.tensor.grad[i] else 0.0;
        input_node.tensor.grad[i] += g;
    }
}

pub fn tensorRelu(gpa: std.mem.Allocator, graph: *Graph, a: *Node) !*Node {
    const s = a.tensor.shape;
    var out_tensor = try Tensor.init(gpa, s, a.tensor.requires_grad);
    const n = out_tensor.size();
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const val = a.tensor.data[i];
        out_tensor.data[i] = if (val > 0.0) val else 0.0;
    }
    return try graph.addNode(gpa, .relu, .{ a, null }, out_tensor, reluGrad);
}

fn addGrad(gpa: std.mem.Allocator, node: *Node) !void {
    _ = gpa;
    const a = node.inputs[0] orelse return;
    const b = node.inputs[1] orelse return;
    const n = node.tensor.size();
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const g = node.tensor.grad[i];
        if (a.tensor.requires_grad) {
            a.tensor.grad[i] += g;
        }
        if (b.tensor.requires_grad) {
            b.tensor.grad[i] += g;
        }
    }
}

pub fn tensorAdd(gpa: std.mem.Allocator, graph: *Graph, a: *Node, b: *Node) !*Node {
    const s = a.tensor.shape;
    const req = a.tensor.requires_grad or b.tensor.requires_grad;
    var out_tensor = try Tensor.init(gpa, s, req);
    const n = out_tensor.size();
    var i: usize = 0;
    while (i < n) : (i += 1) {
        out_tensor.data[i] = a.tensor.data[i] + b.tensor.data[i];
    }
    return try graph.addNode(gpa, .add, .{ a, b }, out_tensor, addGrad);
}

pub fn backward(gpa: std.mem.Allocator, graph: *Graph) !void {
    const len = graph.nodes.items.len;
    if (len == 0) return;
    const root = graph.nodes.items[len - 1];
    const n = root.tensor.size();
    var i: usize = 0;
    while (i < n) : (i += 1) {
        root.tensor.grad[i] = 1.0;
    }

    var idx: usize = len;
    while (idx > 0) : (idx -= 1) {
        const node = graph.nodes.items[idx - 1];
        if (node.grad_fn) |fn_ptr| {
            try fn_ptr(gpa, node);
        }
    }
}

test "Tensor basic allocation and initialization" {
    const gpa = std.testing.allocator;
    var t = try Tensor.init(gpa, .{ 2, 2, 1, 1 }, true);
    defer t.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 4), t.size());
    try std.testing.expect(t.requires_grad);
    try std.testing.expectEqual(@as(f32, 0.0), t.data[0]);
    try std.testing.expectEqual(@as(f32, 0.0), t.grad[0]);
}

test "Tensor add forward pass" {
    const gpa = std.testing.allocator;
    var graph = Graph.init();
    defer graph.deinit(gpa);

    var ta = try Tensor.init(gpa, .{ 1, 2, 1, 1 }, true);
    ta.data[0] = 1.0;
    ta.data[1] = 2.0;

    var tb = try Tensor.init(gpa, .{ 1, 2, 1, 1 }, true);
    tb.data[0] = 3.0;
    tb.data[1] = 4.0;

    const na = try graph.addNode(gpa, .add, .{ null, null }, ta, null);
    const nb = try graph.addNode(gpa, .add, .{ null, null }, tb, null);
    const n_out = try tensorAdd(gpa, &graph, na, nb);

    try std.testing.expectEqual(@as(f32, 4.0), n_out.tensor.data[0]);
    try std.testing.expectEqual(@as(f32, 6.0), n_out.tensor.data[1]);
}

test "Tensor add backward pass" {
    const gpa = std.testing.allocator;
    var graph = Graph.init();
    defer graph.deinit(gpa);

    var ta = try Tensor.init(gpa, .{ 1, 1, 1, 1 }, true);
    ta.data[0] = 2.0;
    var tb = try Tensor.init(gpa, .{ 1, 1, 1, 1 }, true);
    tb.data[0] = 3.0;

    const na = try graph.addNode(gpa, .add, .{ null, null }, ta, null);
    const nb = try graph.addNode(gpa, .add, .{ null, null }, tb, null);
    _ = try tensorAdd(gpa, &graph, na, nb);

    try backward(gpa, &graph);

    try std.testing.expectEqual(@as(f32, 1.0), na.tensor.grad[0]);
    try std.testing.expectEqual(@as(f32, 1.0), nb.tensor.grad[0]);
}

test "Tensor ReLU forward positive" {
    const gpa = std.testing.allocator;
    var graph = Graph.init();
    defer graph.deinit(gpa);

    var ta = try Tensor.init(gpa, .{ 1, 1, 1, 1 }, true);
    ta.data[0] = 5.5;

    const na = try graph.addNode(gpa, .add, .{ null, null }, ta, null);
    const n_out = try tensorRelu(gpa, &graph, na);

    try std.testing.expectEqual(@as(f32, 5.5), n_out.tensor.data[0]);
}

test "Tensor ReLU forward negative" {
    const gpa = std.testing.allocator;
    var graph = Graph.init();
    defer graph.deinit(gpa);

    var ta = try Tensor.init(gpa, .{ 1, 1, 1, 1 }, true);
    ta.data[0] = -2.5;

    const na = try graph.addNode(gpa, .add, .{ null, null }, ta, null);
    const n_out = try tensorRelu(gpa, &graph, na);

    try std.testing.expectEqual(@as(f32, 0.0), n_out.tensor.data[0]);
}

test "Tensor ReLU backward gradient propagation" {
    const gpa = std.testing.allocator;
    var graph = Graph.init();
    defer graph.deinit(gpa);

    var ta = try Tensor.init(gpa, .{ 1, 2, 1, 1 }, true);
    ta.data[0] = -1.0;
    ta.data[1] = 3.0;

    const na = try graph.addNode(gpa, .add, .{ null, null }, ta, null);
    _ = try tensorRelu(gpa, &graph, na);

    try backward(gpa, &graph);

    try std.testing.expectEqual(@as(f32, 0.0), na.tensor.grad[0]);
    try std.testing.expectEqual(@as(f32, 1.0), na.tensor.grad[1]);
}

test "Graph complex expression add and relu" {
    const gpa = std.testing.allocator;
    var graph = Graph.init();
    defer graph.deinit(gpa);

    var ta = try Tensor.init(gpa, .{ 1, 1, 1, 1 }, true);
    ta.data[0] = -5.0;
    var tb = try Tensor.init(gpa, .{ 1, 1, 1, 1 }, true);
    tb.data[0] = 10.0;

    const na = try graph.addNode(gpa, .add, .{ null, null }, ta, null);
    const nb = try graph.addNode(gpa, .add, .{ null, null }, tb, null);
    const n_add = try tensorAdd(gpa, &graph, na, nb);
    const n_relu = try tensorRelu(gpa, &graph, n_add);

    try std.testing.expectEqual(@as(f32, 5.0), n_relu.tensor.data[0]);

    try backward(gpa, &graph);
    try std.testing.expectEqual(@as(f32, 1.0), na.tensor.grad[0]);
    try std.testing.expectEqual(@as(f32, 1.0), nb.tensor.grad[0]);
}
