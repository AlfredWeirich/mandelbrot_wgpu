//! WGSL compute shaders for smooth escape-time Mandelbrot & Julia iteration kernels.
//!
//! Both [`COMPUTE_ITER_F32_SHADER`] and [`COMPUTE_ITER_DS64_SHADER`] produce row-major
//! `f32` smooth escape-time iteration buffers matching `mandelbrot_julia`:
//! - Escaped points yield `iter + 1.0 - log2(log2(|z|^2) * 0.5)`.
//! - Mandelbrot interior points yield `f32(max_iter)` (with O(1) cardioid & period-2 bulb early-out).
//! - Julia interior points yield `0.0`.

/// Native GPU `f32` smooth escape-time compute shader (Mandelbrot + Julia, rotation-aware).
pub const COMPUTE_ITER_F32_SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    max_iter: u32,
    is_julia: u32,
    origin_x: f32,
    origin_y: f32,
    dx_x: f32,
    dy_x: f32,
    dx_y: f32,
    dy_y: f32,
    julia_cr: f32,
    julia_ci: f32,
    explode_val: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read_write> iterations_out: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

fn is_in_cardioid_or_bulb(cr: f32, ci: f32) -> bool {
    let y2 = ci * ci;
    let xm = cr - 0.25;
    let q = xm * xm + y2;
    if (q * (q + xm) + 1e-5 < 0.25 * y2) {
        return true;
    }
    let xp1 = cr + 1.0;
    return (xp1 * xp1 + y2 + 1e-5) < 0.0625;
}

@compute @workgroup_size(16, 16)
fn compute_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) {
        return;
    }

    let fx = f32(id.x);
    let fy = f32(id.y);
    let wx = params.origin_x + fx * params.dx_x + fy * params.dx_y;
    let wy = params.origin_y + fx * params.dy_x + fy * params.dy_y;

    let max_iter = max(params.max_iter, 1u);
    let idx = id.y * params.width + id.x;

    var zr: f32;
    var zi: f32;
    var cr: f32;
    var ci: f32;

    if (params.is_julia != 0u) {
        zr = wx;
        zi = wy;
        cr = params.julia_cr;
        ci = params.julia_ci;
    } else {
        if (is_in_cardioid_or_bulb(wx, wy)) {
            iterations_out[idx] = f32(max_iter);
            return;
        }
        zr = 0.0;
        zi = 0.0;
        cr = wx;
        ci = wy;
    }

    let explode = params.explode_val;
    for (var i: u32 = 0u; i < max_iter; i = i + 1u) {
        let zr2 = zr * zr;
        let zi2 = zi * zi;
        let r2 = zr2 + zi2;
        if (r2 > explode) {
            iterations_out[idx] = f32(i) + 1.0 - log2(log2(r2) * 0.5);
            return;
        }
        zi = 2.0 * zr * zi + ci;
        zr = zr2 - zi2 + cr;
    }

    if (params.is_julia != 0u) {
        iterations_out[idx] = 0.0;
    } else {
        iterations_out[idx] = f32(max_iter);
    }
}
"#;

/// Emulated double-single (`vec2<f32>`, ~48-bit significand) smooth escape-time compute shader
/// (Mandelbrot + Julia, rotation-aware).
pub const COMPUTE_ITER_DS64_SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    max_iter: u32,
    is_julia: u32,
    origin_x_hi: f32,
    origin_x_lo: f32,
    origin_y_hi: f32,
    origin_y_lo: f32,
    dx_x_hi: f32,
    dx_x_lo: f32,
    dy_x_hi: f32,
    dy_x_lo: f32,
    dx_y_hi: f32,
    dx_y_lo: f32,
    dy_y_hi: f32,
    dy_y_lo: f32,
    julia_cr_hi: f32,
    julia_cr_lo: f32,
    julia_ci_hi: f32,
    julia_ci_lo: f32,
    explode_val: f32,
    zero_guard: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> iterations_out: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

// Guarded subtraction helper preventing aggressive fast-math algebraic contraction
// (e.g. `(a + b) - a -> b`) on backends such as Apple Metal.
fn ds_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let v = (s + params.zero_guard) - a;
    let e = (a - ((s + params.zero_guard) - v)) + (b - v);
    return vec2<f32>(s, e);
}

fn ds_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let e = b - ((s + params.zero_guard) - a);
    return vec2<f32>(s, e);
}

fn ds_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = ds_two_sum(a.x, b.x);
    let t = a.y + b.y;
    return ds_quick_two_sum(s.x, s.y + t);
}

fn ds_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return ds_add(a, vec2<f32>(-b.x, -b.y));
}

fn ds_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = a.x * b.x;
    let e = fma(a.x, b.x, -p) + a.x * b.y + a.y * b.x;
    return ds_quick_two_sum(p, e);
}

fn ds_mul_f32(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = a.x * b;
    let e = fma(a.x, b, -p) + a.y * b;
    return ds_quick_two_sum(p, e);
}

fn ds_sqr(a: vec2<f32>) -> vec2<f32> {
    let p = a.x * a.x;
    let e = fma(a.x, a.x, -p) + 2.0 * a.x * a.y;
    return ds_quick_two_sum(p, e);
}

fn is_in_cardioid_or_bulb(cr: f32, ci: f32) -> bool {
    let y2 = ci * ci;
    let xm = cr - 0.25;
    let q = xm * xm + y2;
    if (q * (q + xm) + 1e-5 < 0.25 * y2) {
        return true;
    }
    let xp1 = cr + 1.0;
    return (xp1 * xp1 + y2 + 1e-5) < 0.0625;
}

@compute @workgroup_size(16, 16)
fn compute_main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) {
        return;
    }

    let fx = f32(id.x);
    let fy = f32(id.y);

    let origin_x = vec2<f32>(params.origin_x_hi, params.origin_x_lo);
    let origin_y = vec2<f32>(params.origin_y_hi, params.origin_y_lo);
    let dx_x = vec2<f32>(params.dx_x_hi, params.dx_x_lo);
    let dy_x = vec2<f32>(params.dy_x_hi, params.dy_x_lo);
    let dx_y = vec2<f32>(params.dx_y_hi, params.dx_y_lo);
    let dy_y = vec2<f32>(params.dy_y_hi, params.dy_y_lo);

    let wx = ds_add(ds_add(origin_x, ds_mul_f32(dx_x, fx)), ds_mul_f32(dx_y, fy));
    let wy = ds_add(ds_add(origin_y, ds_mul_f32(dy_x, fx)), ds_mul_f32(dy_y, fy));

    let max_iter = max(params.max_iter, 1u);
    let idx = id.y * params.width + id.x;

    var zr: vec2<f32>;
    var zi: vec2<f32>;
    var cr: vec2<f32>;
    var ci: vec2<f32>;

    if (params.is_julia != 0u) {
        zr = wx;
        zi = wy;
        cr = vec2<f32>(params.julia_cr_hi, params.julia_cr_lo);
        ci = vec2<f32>(params.julia_ci_hi, params.julia_ci_lo);
    } else {
        if (is_in_cardioid_or_bulb(wx.x, wy.x)) {
            iterations_out[idx] = f32(max_iter);
            return;
        }
        zr = vec2<f32>(0.0, 0.0);
        zi = vec2<f32>(0.0, 0.0);
        cr = wx;
        ci = wy;
    }

    let explode = params.explode_val;
    for (var i: u32 = 0u; i < max_iter; i = i + 1u) {
        let r2 = zr.x * zr.x + zi.x * zi.x;
        if (r2 > explode) {
            iterations_out[idx] = f32(i) + 1.0 - log2(log2(r2) * 0.5);
            return;
        }
        let zr2 = ds_sqr(zr);
        let zi2 = ds_sqr(zi);
        let next_zr = ds_add(ds_sub(zr2, zi2), cr);
        let two_zr_zi = ds_mul(zr, zi) * 2.0;
        zi = ds_add(two_zr_zi, ci);
        zr = next_zr;
    }

    if (params.is_julia != 0u) {
        iterations_out[idx] = 0.0;
    } else {
        iterations_out[idx] = f32(max_iter);
    }
}
"#;
