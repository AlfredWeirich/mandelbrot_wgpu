use mandelbrot_wgpu::{FractalBackend, WgpuFractalError};

const COMPUTE_SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    max_iter: u32,
    _pad0: u32,
    zoom: f32,
    center_x: f32,
    center_y: f32,
    _pad1: f32,
}

@group(0) @binding(0) var output_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> params: Params;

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

    let x = params.center_x + uv_x * params.zoom;
    let y = params.center_y + uv_y * params.zoom;

    if (is_in_cardioid_or_bulb(x, y)) {
        textureStore(output_tex, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    var zx = 0.0;
    var zy = 0.0;
    var iteration = 0u;
    let max_iteration = max(params.max_iter, 1u);

    while (zx * zx + zy * zy < 512.0 && iteration < max_iteration) {
        let temp = zx * zx - zy * zy + x;
        zy = 2.0 * zx * zy + y;
        zx = temp;
        iteration += 1u;
    }

    var color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (iteration < max_iteration) {
        let z_sq = zx * zx + zy * zy;
        let smooth_iter = f32(iteration) + 1.0 - log2(log2(z_sq) * 0.5);
        let hue = fract(smooth_iter * 0.05);
        let rgb = hsv_to_rgb(vec3<f32>(hue, 0.8, 1.0));
        color = vec4<f32>(rgb, 1.0);
    }

    textureStore(output_tex, vec2<i32>(id.xy), color);
}
"#;

/// Uniform buffer payload for the `f32` viewer compute shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms32 {
    width: u32,
    height: u32,
    max_iter: u32,
    _pad0: u32,
    zoom: f32,
    center_x: f32,
    center_y: f32,
    _pad1: f32,
}

/// Native GPU `f32` Mandelbrot viewer backend.
pub struct Mandel32Backend;

impl FractalBackend for Mandel32Backend {
    type UniformData = Uniforms32;

    fn window_title(&self) -> &'static str {
        "Mandelbrot Set (f32)"
    }

    fn compute_shader(&self) -> &'static str {
        COMPUTE_SHADER
    }

    fn default_max_iter(&self) -> u32 {
        1_000
    }

    fn min_zoom(&self) -> f64 {
        1e-5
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
        Uniforms32 {
            width,
            height,
            max_iter,
            _pad0: 0,
            zoom: zoom as f32,
            center_x: center_x as f32,
            center_y: center_y as f32,
            _pad1: 0.0,
        }
    }
}

fn main() -> Result<(), WgpuFractalError> {
    mandelbrot_wgpu::run_app(|| Mandel32Backend)
}
