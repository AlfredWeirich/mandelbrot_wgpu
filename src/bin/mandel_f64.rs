use mandelbrot_wgpu::{Dd, FractalBackend, WgpuFractalError, build_reference_orbit_dd};

const COMPUTE_SHADER: &str = r#"
struct Params {
    width: u32,
    height: u32,
    max_iter: u32,
    ref_len: u32,
    delta_origin_x: f32,
    delta_origin_y: f32,
    step_x: f32,
    step_y: f32,
    ref_cr: f32,
    ref_ci: f32,
    _pad0: u32,
    _pad1: u32,
}

@group(0) @binding(0) var output_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> ref_orbit: array<vec2<f32>>;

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

    let dcr = params.delta_origin_x + f32(id.x) * params.step_x;
    let dci = params.delta_origin_y + f32(id.y) * params.step_y;

    if (is_in_cardioid_or_bulb(params.ref_cr + dcr, params.ref_ci + dci)) {
        textureStore(output_tex, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let max_iteration = max(params.max_iter, 1u);
    var dr = 0.0;
    var di = 0.0;
    var m = 0u;
    var z_sq = 0.0;
    var iteration = max_iteration;

    for (var i = 0u; i < max_iteration; i = i + 1u) {
        var zm = ref_orbit[m];
        let zr = zm.x + dr;
        let zi = zm.y + di;
        let r2 = zr * zr + zi * zi;
        if (r2 > 256.0) {
            z_sq = r2;
            iteration = i;
            break;
        }

        // Zhuoran single-reference rebasing back to `Z_0 = (0, 0)` whenever `|z|^2 < |delta|^2`
        // or the reference orbit ends.
        let d2 = dr * dr + di * di;
        if (r2 < d2 || m >= params.ref_len) {
            dr = zr;
            di = zi;
            m = 0u;
            zm = vec2<f32>(0.0, 0.0);
        }

        let next_dr = 2.0 * (zm.x * dr - zm.y * di) + (dr * dr - di * di) + dcr;
        let next_di = 2.0 * (zm.x * di + zm.y * dr) + (2.0 * dr * di) + dci;
        dr = next_dr;
        di = next_di;
        m = m + 1u;
    }

    var color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (iteration < max_iteration) {
        let smooth_iter = f32(iteration) + 1.0 - log2(log2(z_sq) * 0.5);
        let hue = fract(smooth_iter * 0.05);
        let rgb = hsv_to_rgb(vec3<f32>(hue, 0.8, 1.0));
        color = vec4<f32>(rgb, 1.0);
    }

    textureStore(output_tex, vec2<i32>(id.xy), color);
}
"#;

/// Uniform buffer payload for the GPU Perturbation (`106-bit` reference orbit + `f32` delta) viewer.
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UniformsPerturb {
    width: u32,
    height: u32,
    max_iter: u32,
    ref_len: u32,
    delta_origin_x: f32,
    delta_origin_y: f32,
    step_x: f32,
    step_y: f32,
    ref_cr: f32,
    ref_ci: f32,
    _pad0: u32,
    _pad1: u32,
}

/// Deep-zoom Mandelbrot viewer backend powered by GPU Perturbation Theory + Zhuoran Rebasing
/// around a 106-bit CPU Double-Double ([`Dd`]) reference orbit (smooth down to `Zoom ~ 2.5e28x`).
pub struct Mandel64Backend;

impl FractalBackend for Mandel64Backend {
    type UniformData = UniformsPerturb;

    fn window_title(&self) -> &'static str {
        "Mandelbrot Set (GPU Perturbation 106-bit)"
    }

    fn compute_shader(&self) -> &'static str {
        COMPUTE_SHADER
    }

    fn default_max_iter(&self) -> u32 {
        4_000
    }

    fn min_zoom(&self) -> f64 {
        1e-28
    }

    fn uses_reference_orbit(&self) -> bool {
        true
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
        self.build_frame(
            width,
            height,
            zoom,
            Dd::from_f64(center_x),
            Dd::from_f64(center_y),
            max_iter,
        )
        .0
    }

    fn build_frame(
        &self,
        width: u32,
        height: u32,
        zoom: f64,
        center_x: Dd,
        center_y: Dd,
        max_iter: u32,
    ) -> (Self::UniformData, Option<Vec<[f32; 2]>>) {
        let w_f64 = f64::from(width.max(1));
        let h_f64 = f64::from(height.max(1));
        let aspect = w_f64 / h_f64;

        let span_x = aspect * zoom;
        let step_x = span_x / w_f64;
        let step_y = zoom / h_f64;

        let origin_x = center_x - Dd::from_f64(0.5 * span_x);
        let origin_y = center_y - Dd::from_f64(0.5 * zoom);

        let ref_orbit = build_reference_orbit_dd(
            origin_x,
            origin_y,
            Dd::from_f64(step_x),
            Dd::ZERO,
            Dd::ZERO,
            Dd::from_f64(step_y),
            width,
            height,
            false,
            (Dd::ZERO, Dd::ZERO),
            max_iter.max(1),
        );

        let uniforms = UniformsPerturb {
            width,
            height,
            max_iter: max_iter.max(1),
            ref_len: ref_orbit.ref_len,
            delta_origin_x: ref_orbit.delta_origin.0,
            delta_origin_y: ref_orbit.delta_origin.1,
            step_x: step_x as f32,
            step_y: step_y as f32,
            ref_cr: ref_orbit.ref_point_f32.0,
            ref_ci: ref_orbit.ref_point_f32.1,
            _pad0: 0,
            _pad1: 0,
        };

        (uniforms, Some(ref_orbit.orbit))
    }
}

fn main() -> Result<(), WgpuFractalError> {
    mandelbrot_wgpu::run_app(|| Mandel64Backend)
}
