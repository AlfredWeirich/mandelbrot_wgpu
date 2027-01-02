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
    zero_mask: u32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var<storage, read_write> iterations_out: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

// Opaque IEEE-754 value barrier: bitwise OR with runtime uniform `zero_mask = 0u` prevents
// GPU shader compilers with `-ffast-math` (e.g. Metal `MTLCompileOptions.fastMathEnabled = YES`)
// from reassociating `(a + b) - a -> b`, performing CSE across rounded intermediates, or
// contracting `p = a * b` before `fma(a, b, -p)`.
fn ds_keep(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) | params.zero_mask);
}

fn ds_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = ds_keep(a + b);
    let v = ds_keep(s - a);
    let e = b - v;
    return vec2<f32>(s, e);
}

fn ds_two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = ds_keep(a + b);
    let v = ds_keep(s - a);
    let sv = ds_keep(s - v);
    let a_err = ds_keep(a - sv);
    let b_err = ds_keep(b - v);
    return vec2<f32>(s, a_err + b_err);
}

// Full IEEE-style double-single addition (Hida-Li-Bailey), preserving ~48-bit accuracy
// even under strong cancellation (such as `zr^2 - zi^2` near `|zr| == |zi|`).
fn ds_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = ds_two_sum(a.x, b.x);
    let t = ds_two_sum(a.y, b.y);
    let c = ds_two_sum(s.x, ds_keep(s.y + t.x));
    return ds_quick_two_sum(c.x, ds_keep(c.y + t.y));
}

fn ds_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return ds_add(a, vec2<f32>(-b.x, -b.y));
}

fn ds_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = ds_keep(a.x * b.x);
    let err = ds_keep(fma(a.x, b.x, -p));
    let cross = ds_keep(a.x * b.y + a.y * b.x);
    return ds_quick_two_sum(p, err + cross);
}

fn ds_mul_f32(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = ds_keep(a.x * b);
    let err = ds_keep(fma(a.x, b, -p));
    let cross = a.y * b;
    return ds_quick_two_sum(p, err + cross);
}

fn ds_sqr(a: vec2<f32>) -> vec2<f32> {
    let p = ds_keep(a.x * a.x);
    let err = ds_keep(fma(a.x, a.x, -p));
    let cross = 2.0 * (a.x * a.y);
    return ds_quick_two_sum(p, err + cross);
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
        let zr2 = ds_sqr(zr);
        let zi2 = ds_sqr(zi);
        let r2 = zr2.x + zi2.x;
        if (r2 > explode) {
            iterations_out[idx] = f32(i) + 1.0 - log2(log2(r2) * 0.5);
            return;
        }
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

/// GPU Perturbation Theory (`f32` delta orbit around a high-precision CPU reference orbit `Z_m`,
/// equipped with Zhuoran single-reference rebasing to eliminate glitches down to `~10^-32`).
pub const COMPUTE_ITER_PERTURB_SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    max_iter: u32,
    is_julia: u32,
    ref_len: u32,
    _pad0: u32,
    delta_origin_x: f32,
    delta_origin_y: f32,
    dx_x: f32,
    dy_x: f32,
    dx_y: f32,
    dy_y: f32,
    ref_cr: f32,
    ref_ci: f32,
    julia_cr: f32,
    julia_ci: f32,
    explode_val: f32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}

@group(0) @binding(0) var<storage, read_write> iterations_out: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> ref_orbit: array<vec2<f32>>;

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
    let dpx = params.delta_origin_x + fx * params.dx_x + fy * params.dx_y;
    let dpy = params.delta_origin_y + fx * params.dy_x + fy * params.dy_y;

    let max_iter = max(params.max_iter, 1u);
    let idx = id.y * params.width + id.x;

    var dr: f32;
    var di: f32;
    var dcr: f32;
    var dci: f32;

    if (params.is_julia != 0u) {
        dr = dpx;
        di = dpy;
        dcr = 0.0;
        dci = 0.0;
    } else {
        if (is_in_cardioid_or_bulb(params.ref_cr + dpx, params.ref_ci + dpy)) {
            iterations_out[idx] = f32(max_iter);
            return;
        }
        dr = 0.0;
        di = 0.0;
        dcr = dpx;
        dci = dpy;
    }

    let explode = params.explode_val;
    var m: u32 = 0u;
    var julia_direct: bool = false;
    var direct_zr: f32 = 0.0;
    var direct_zi: f32 = 0.0;

    for (var i: u32 = 0u; i < max_iter; i = i + 1u) {
        if (julia_direct) {
            let r2 = direct_zr * direct_zr + direct_zi * direct_zi;
            if (r2 > explode) {
                iterations_out[idx] = f32(i) + 1.0 - log2(log2(r2) * 0.5);
                return;
            }
            let nzr = direct_zr * direct_zr - direct_zi * direct_zi + params.julia_cr;
            direct_zi = 2.0 * direct_zr * direct_zi + params.julia_ci;
            direct_zr = nzr;
            continue;
        }

        var zm = ref_orbit[m];
        let zr = zm.x + dr;
        let zi = zm.y + di;
        let r2 = zr * zr + zi * zi;
        if (r2 > explode) {
            iterations_out[idx] = f32(i) + 1.0 - log2(log2(r2) * 0.5);
            return;
        }

        if (params.is_julia == 0u) {
            // Zhuoran single-reference rebasing: when the full orbit `z` passes closer to
            // `Z_0 = 0` than to `Z_m` (`|z|^2 < |delta|^2`), or when the reference orbit ends,
            // rebase `delta = z` back to `m = 0` (`Z_0 = (0, 0)`).
            let d2 = dr * dr + di * di;
            if (r2 < d2 || m >= params.ref_len) {
                dr = zr;
                di = zi;
                m = 0u;
                zm = vec2<f32>(0.0, 0.0);
            }
        } else if (m >= params.ref_len) {
            julia_direct = true;
            direct_zr = zr * zr - zi * zi + params.julia_cr;
            direct_zi = 2.0 * zr * zi + params.julia_ci;
            continue;
        }

        // Perturbation step: delta_{n+1} = 2 * Z_m * delta + delta^2 + dc
        let next_dr = 2.0 * (zm.x * dr - zm.y * di) + (dr * dr - di * di) + dcr;
        let next_di = 2.0 * (zm.x * di + zm.y * dr) + (2.0 * dr * di) + dci;
        dr = next_dr;
        di = next_di;
        m = m + 1u;
    }

    if (params.is_julia != 0u) {
        iterations_out[idx] = 0.0;
    } else {
        iterations_out[idx] = f32(max_iter);
    }
}
"#;
