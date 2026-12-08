//! TOPIC: [generative and creative] Viola-Jones Integral-Image Summed-Area-Table Box-Filter Haar-Feature

const std = @import("std");

pub const IntegralImage = struct {
    width: usize,
    height: usize,
    data: []u64,

    pub fn init(gpa: std.mem.Allocator, width: usize, height: usize) !IntegralImage {
        const total = (width + 1) * (height + 1);
        const data = try gpa.alloc(u64, total);
        @memset(data, 0);
        return IntegralImage{
            .width = width,
            .height = height,
            .data = data,
        };
    }

    pub fn deinit(self: *IntegralImage, gpa: std.mem.Allocator) void {
        gpa.free(self.data);
    }

    pub fn compute(self: *IntegralImage, pixels: []const u8) void {
        const w = self.width;
        const h = self.height;
        const stride = w + 1;

        for (0..h) |y| {
            var row_sum: u64 = 0;
            const src_row_offset = y * w;
            const dest_row_idx = (y + 1) * stride;
            const prev_row_idx = y * stride;

            for (0..w) |x| {
                const val = @as(u64, pixels[src_row_offset + x]);
                row_sum += val;
                const above = self.data[prev_row_idx + x + 1];
                self.data[dest_row_idx + x + 1] = row_sum + above;
            }
        }
    }

    pub fn query(self: *const IntegralImage, x0: usize, y0: usize, x1: usize, y1: usize) u64 {
        const stride = self.width + 1;
        const ax = x0;
        const ay = y0;
        const bx = x1 + 1;
        const by = y1 + 1;

        const A = self.data[ay * stride + ax];
        const B = self.data[ay * stride + bx];
        const C = self.data[by * stride + ax];
        const D = self.data[by * stride + bx];

        return D + A - B - C;
    }
};

pub const HaarFeature = struct {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    type: enum { two_h, two_v, three_h, four_rect },

    pub fn evaluate(self: HaarFeature, img: *const IntegralImage) i64 {
        const x = @as(usize, @intCast(self.x));
        const y = @as(usize, @intCast(self.y));
        const w = @as(usize, @intCast(self.w));
        const h = @as(usize, @intCast(self.h));

        switch (self.type) {
            .two_h => {
                const half_w = w / 2;
                const left = img.query(x, y, x + half_w - 1, y + h - 1);
                const right = img.query(x + half_w, y, x + w - 1, y + h - 1);
                return @as(i64, @intCast(right)) - @as(i64, @intCast(left));
            },
            .two_v => {
                const half_h = h / 2;
                const top = img.query(x, y, x + w - 1, y + half_h - 1);
                const bottom = img.query(x, y + half_h, x + w - 1, y + h - 1);
                return @as(i64, @intCast(bottom)) - @as(i64, @intCast(top));
            },
            .three_h => {
                const third_w = w / 3;
                const left = img.query(x, y, x + third_w - 1, y + h - 1);
                const mid = img.query(x + third_w, y, x + 2 * third_w - 1, y + h - 1);
                const right = img.query(x + 2 * third_w, y, x + w - 1, y + h - 1);
                return @as(i64, @intCast(mid)) - (@as(i64, @intCast(left)) + @as(i64, @intCast(right)));
            },
            .four_rect => {
                const hw = w / 2;
                const hh = h / 2;
                const tl = img.query(x, y, x + hw - 1, y + hh - 1);
                const tr = img.query(x + hw, y, x + w - 1, y + hh - 1);
                const bl = img.query(x, y + hh, x + hw - 1, y + h - 1);
                const br = img.query(x + hw, y + hh, x + w - 1, y + h - 1);
                return (@as(i64, @intCast(tl)) + @as(i64, @intCast(br))) - (@as(i64, @intCast(tr)) + @as(i64, @intCast(bl)));
            },
        }
    }
};

pub const CascadeClassifier = struct {
    stages: std.ArrayListUnmanaged(Stage),

    pub const Stage = struct {
        threshold: f64,
        features: std.ArrayListUnmanaged(HaarFeature),
        weights: std.ArrayListUnmanaged(f64),
    };

    pub fn init() CascadeClassifier {
        return CascadeClassifier{
            .stages = .empty,
        };
    }

    pub fn deinit(self: *CascadeClassifier, gpa: std.mem.Allocator) void {
        for (self.stages.items) |*stage| {
            stage.features.deinit(gpa);
            stage.weights.deinit(gpa);
        }
        self.stages.deinit(gpa);
    }

    pub fn classify(self: *const CascadeClassifier, img: *const IntegralImage) bool {
        for (self.stages.items) |stage| {
            var sum: f64 = 0.0;
            for (stage.features.items, 0..) |feat, i| {
                const val = @as(f64, @floatFromInt(feat.evaluate(img)));
                sum += val * stage.weights.items[i];
            }
            if (sum < stage.threshold) {
                return false;
            }
        }
        return true;
    }
};

test "IntegralImage basic sum and query" {
    const gpa = std.testing.allocator;
    var img = try IntegralImage.init(gpa, 4, 4);
    defer img.deinit(gpa);

    var pixels: [16]u8 = @splat(1);
    pixels[0] = 10;
    pixels[5] = 20;

    img.compute(&pixels);

    const q1 = img.query(0, 0, 0, 0);
    try std.testing.expectEqual(@as(u64, 10), q1);
    try std.testing.expect(img.width == 4);

    const q2 = img.query(0, 0, 1, 1);
    try std.testing.expectEqual(@as(u64, 10 + 1 + 1 + 20), q2);

    const total = img.query(0, 0, 3, 3);
    try std.testing.expectEqual(@as(u64, 10 + 20 + 14), total);
}

test "IntegralImage uniform patch" {
    const gpa = std.testing.allocator;
    var img = try IntegralImage.init(gpa, 3, 3);
    defer img.deinit(gpa);

    var pixels: [9]u8 = @splat(5);
    img.compute(&pixels);

    try std.testing.expectEqual(@as(u64, 5), img.query(0, 0, 0, 0));
    try std.testing.expectEqual(@as(u64, 45), img.query(0, 0, 2, 2));
    try std.testing.expectEqual(@as(u64, 20), img.query(1, 1, 2, 2));
    try std.testing.expect(img.height == 3);
}

test "HaarFeature two_h evaluation" {
    const gpa = std.testing.allocator;
    var img = try IntegralImage.init(gpa, 4, 2);
    defer img.deinit(gpa);

    var pixels = [_]u8{
        0, 0, 10, 10,
        0, 0, 10, 10,
    };
    img.compute(&pixels);

    const feat = HaarFeature{
        .x = 0,
        .y = 0,
        .w = 4,
        .h = 2,
        .type = .two_h,
    };

    const res = feat.evaluate(&img);
    try std.testing.expectEqual(@as(i64, 40), res);
    try std.testing.expect(feat.type == .two_h);
}

test "HaarFeature two_v evaluation" {
    const gpa = std.testing.allocator;
    var img = try IntegralImage.init(gpa, 2, 4);
    defer img.deinit(gpa);

    var pixels = [_]u8{
        5,  5,
        5,  5,
        20, 20,
        20, 20,
    };
    img.compute(&pixels);

    const feat = HaarFeature{
        .x = 0,
        .y = 0,
        .w = 2,
        .h = 4,
        .type = .two_v,
    };

    const res = feat.evaluate(&img);
    try std.testing.expectEqual(@as(i64, 60), res);
    try std.testing.expect(feat.h == 4);
}

test "HaarFeature three_h evaluation" {
    const gpa = std.testing.allocator;
    var img = try IntegralImage.init(gpa, 3, 1);
    defer img.deinit(gpa);

    var pixels = [_]u8{ 2, 10, 2 };
    img.compute(&pixels);

    const feat = HaarFeature{
        .x = 0,
        .y = 0,
        .w = 3,
        .h = 1,
        .type = .three_h,
    };

    const res = feat.evaluate(&img);
    try std.testing.expectEqual(@as(i64, 10 - 4), res);
    try std.testing.expect(feat.w == 3);
}

test "HaarFeature four_rect evaluation" {
    const gpa = std.testing.allocator;
    var img = try IntegralImage.init(gpa, 2, 2);
    defer img.deinit(gpa);

    var pixels = [_]u8{
        10, 2,
        2,  10,
    };
    img.compute(&pixels);

    const feat = HaarFeature{
        .x = 0,
        .y = 0,
        .w = 2,
        .h = 2,
        .type = .four_rect,
    };

    const res = feat.evaluate(&img);
    try std.testing.expectEqual(@as(i64, (10 + 10) - (2 + 2)), res);
    try std.testing.expect(feat.type == .four_rect);
}

test "CascadeClassifier pass and fail" {
    const gpa = std.testing.allocator;
    var img = try IntegralImage.init(gpa, 2, 2);
    defer img.deinit(gpa);

    var pixels = [_]u8{
        10, 10,
        10, 10,
    };
    img.compute(&pixels);

    var cascade = CascadeClassifier.init();
    defer cascade.deinit(gpa);

    var stage = CascadeClassifier.Stage{
        .threshold = 5.0,
        .features = .empty,
        .weights = .empty,
    };

    try stage.features.append(gpa, HaarFeature{
        .x = 0,
        .y = 0,
        .w = 2,
        .h = 2,
        .type = .two_h,
    });
    try stage.weights.append(gpa, 1.0);

    try cascade.stages.append(gpa, stage);

    try std.testing.expect(!cascade.classify(&img));
    try std.testing.expect(cascade.stages.items.len == 1);
}
