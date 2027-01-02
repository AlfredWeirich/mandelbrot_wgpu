use mandelbrot_wgpu::{FractalBackend, WgpuFractalError, split_f64};

const COMPUTE_SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    max_iter: u32,
    _pad0: u32,
    zoom_hi: f32,
    zoom_lo: f32,
    center_x_hi: f32,
    center_x_lo: f32,
    center_y_hi: f32,
    center_y_lo: f32,
    zero_guard: f32,
    _pad1: f32,
}

@group(0) @binding(0) var output_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> params: Params;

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
    let hi = a.x * b.x;
    let lo = fma(a.x, b.x, -hi) + a.x * b.y + a.y * b.x;
    return ds_quick_two_sum(hi, lo);
}

fn ds_sqr(a: vec2<f32>) -> vec2<f32> {
    let hi = a.x * a.x;
    let lo = fma(a.x, a.x, -hi) + (a.x * a.y) * 2.0;
    return ds_quick_two_sum(hi, lo);
}

fn hsv_to_rgb(c: vec3<f32>) -> vec3<f32> {
    let k = vec4<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    let p = abs(fract(c.xxx + k.xyz) * 6.0 - k.www);
    return c.z * mix(k.xxx, clamp(p - k.xxx, vec3<f32>(0.0), vec3<f32>(1.0)), c.y);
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

    let aspect = f32(params.width) / f32(params.height);
    let uv_x = (f32(id.x) / f32(params.width) - 0.5) * aspect;
    let uv_y = (f32(id.y) / f32(params.height) - 0.5);

    let zoom = vec2<f32>(params.zoom_hi, params.zoom_lo);
    let center_x = vec2<f32>(params.center_x_hi, params.center_x_lo);
    let center_y = vec2<f32>(params.center_y_hi, params.center_y_lo);

    let x = ds_add(center_x, ds_mul(vec2<f32>(uv_x, 0.0), zoom));
    let y = ds_add(center_y, ds_mul(vec2<f32>(uv_y, 0.0), zoom));

    if (is_in_cardioid_or_bulb(x.x, y.x)) {
        textureStore(output_tex, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    var zx = vec2<f32>(0.0, 0.0);
    var zy = vec2<f32>(0.0, 0.0);
    var iteration = 0u;
    let max_iteration = max(params.max_iter, 1u);

    while (zx.x * zx.x + zy.x * zy.x < 256.0 && iteration < max_iteration) {
        let zx_sqr = ds_sqr(zx);
        let zy_sqr = ds_sqr(zy);
        let diff = ds_sub(zx_sqr, zy_sqr);
        let temp = ds_add(diff, x);
        let zxzy = ds_mul(zx, zy);
        let two_zxzy = zxzy * 2.0;
        zy = ds_add(two_zxzy, y);
        zx = temp;
        iteration += 1u;
    }

    var color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (iteration < max_iteration) {
        let z_sq = zx.x * zx.x + zy.x * zy.x;
        let smooth_iter = f32(iteration) + 1.0 - log2(log2(z_sq) * 0.5);
        let hue = fract(smooth_iter * 0.05);
        let rgb = hsv_to_rgb(vec3<f32>(hue, 0.8, 1.0));
        color = vec4<f32>(rgb, 1.0);
    }

    textureStore(output_tex, vec2<i32>(id.xy), color);
}
"#;

/// Uniform buffer payload for the emulated `f64` (double-single) viewer compute shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms64 {
    width: u32,
    height: u32,
    max_iter: u32,
    _pad0: u32,
    zoom_hi: f32,
    zoom_lo: f32,
    center_x_hi: f32,
    center_x_lo: f32,
    center_y_hi: f32,
    center_y_lo: f32,
    zero_guard: f32,
    _pad1: f32,
}

/// Emulated double-single (`ds64`) Mandelbrot viewer backend.
pub struct Mandel64Backend;

impl FractalBackend for Mandel64Backend {
    type UniformData = Uniforms64;

    fn window_title(&self) -> &'static str {
        "Mandelbrot Set (f64 Emulation)"
    }

    fn compute_shader(&self) -> &'static str {
        COMPUTE_SHADER
    }

    fn default_max_iter(&self) -> u32 {
        4_000
    }

    fn min_zoom(&self) -> f64 {
        1e-12
    }

    fn build_uniforms(
        &self,
        width: u32,
        height: u32,
        zoom: f64,
        center_x: f64,
        center_y: f64,
        max_iter: u32,
    ) -> Self::UniformData {
        let (z_hi, z_lo) = split_f64(zoom);
        let (cx_hi, cx_lo) = split_f64(center_x);
        let (cy_hi, cy_lo) = split_f64(center_y);

        Uniforms64 {
            width,
            height,
            max_iter,
            _pad0: 0,
            zoom_hi: z_hi,
            zoom_lo: z_lo,
            center_x_hi: cx_hi,
            center_x_lo: cx_lo,
            center_y_hi: cy_hi,
            center_y_lo: cy_lo,
            zero_guard: 0.0,
            _pad1: 0.0,
        }
    }
}

fn main() -> Result<(), WgpuFractalError> {
    mandelbrot_wgpu::run_app(|| Mandel64Backend)
}
