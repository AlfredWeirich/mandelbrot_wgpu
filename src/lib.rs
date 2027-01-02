//! GPU-accelerated Mandelbrot & Julia compute engine (and optional `winit` viewer) powered by `wgpu`.
//!
//! # Architecture
//! - **Headless compute engine** ([`GpuFractalEngine`], always available without `winit`):
//!   Computes smooth escape-time iteration fields (`Vec<f32>`) for Mandelbrot and Julia sets
//!   with rotation support, automatic `f32` / emulated double-single (`ds64`) precision dispatch,
//!   and automatic row-band tiling for very large frames.
//! - **Interactive standalone viewer** (`viewer` feature, enabled by default):
//!   Provides [`FractalBackend`] and [`run_app`] for the `mandel32` and `mandel64` binaries.

pub mod compute;
pub mod error;
pub mod shaders;
#[cfg(feature = "viewer")]
pub mod viewer;

pub use compute::{
    ComputeParams, DEFAULT_EXPLODE_VAL, DS64_MIN_REL_STEP, F32_MIN_REL_STEP, GpuComputeOutput,
    GpuFractalEngine, GpuPrecision, select_gpu_precision, split_f64,
};
pub use error::WgpuFractalError;
#[cfg(feature = "viewer")]
pub use viewer::{FractalBackend, run_app};

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU reference smooth escape-time Mandelbrot kernel (matching `mandelbrot_julia`).
    fn cpu_mandelbrot_f64(cr: f64, ci: f64, max_iter: u32, explode: f64) -> f64 {
        let mut zr = 0.0_f64;
        let mut zi = 0.0_f64;
        for i in 0..max_iter {
            let zr2 = zr * zr;
            let zi2 = zi * zi;
            let r2 = zr2 + zi2;
            if r2 > explode {
                return f64::from(i) + 1.0 - (r2.log2() * 0.5).log2();
            }
            zi = 2.0 * zr * zi + ci;
            zr = zr2 - zi2 + cr;
        }
        f64::from(max_iter)
    }

    /// CPU reference smooth escape-time Julia kernel (matching `mandelbrot_julia`).
    fn cpu_julia_f64(zr0: f64, zi0: f64, cr: f64, ci: f64, max_iter: u32, explode: f64) -> f64 {
        let mut zr = zr0;
        let mut zi = zi0;
        for i in 0..max_iter {
            let zr2 = zr * zr;
            let zi2 = zi * zi;
            let r2 = zr2 + zi2;
            if r2 > explode {
                return f64::from(i) + 1.0 - (r2.log2() * 0.5).log2();
            }
            zi = 2.0 * zr * zi + ci;
            zr = zr2 - zi2 + cr;
        }
        0.0
    }

    #[test]
    fn split_f64_reconstructs_value_to_double_single_precision() {
        for v in [
            0.0_f64,
            -0.75,
            std::f64::consts::PI,
            -1.749_999_999_123_456,
            1e-10,
        ] {
            let (hi, lo) = split_f64(v);
            let reconstructed = f64::from(hi) + f64::from(lo);
            let err = (reconstructed - v).abs();
            let tol = v.abs().max(1.0) * 1e-13;
            assert!(
                err <= tol,
                "split_f64({v}) reconstructed {reconstructed} (err={err} > tol={tol})"
            );
        }
    }

    #[test]
    fn select_gpu_precision_thresholds_work_as_expected() {
        assert_eq!(
            select_gpu_precision(-2.0, 1.0, -1.0, 1.0, 1000, 600),
            Some(GpuPrecision::F32)
        );
        assert_eq!(
            select_gpu_precision(-0.75, -0.749_999, 0.1, 0.100_001, 1000, 1000),
            Some(GpuPrecision::Ds64)
        );
        assert_eq!(
            select_gpu_precision(-0.75, -0.75 + 1e-10, 0.1, 0.1 + 1e-10, 1000, 1000),
            None
        );
    }

    fn try_gpu_engine() -> Option<GpuFractalEngine> {
        match GpuFractalEngine::new() {
            Ok(engine) => {
                eprintln!(
                    "[gpu-test] adapter={} backend={:?}",
                    engine.adapter_info().name,
                    engine.adapter_info().backend
                );
                Some(engine)
            }
            Err(err) => {
                eprintln!("[gpu-test] skipped (no GPU adapter available): {err}");
                None
            }
        }
    }

    #[test]
    fn headless_gpu_mandelbrot_matches_cpu_reference() {
        let Some(mut engine) = try_gpu_engine() else {
            return;
        };

        let width = 64u32;
        let height = 48u32;
        let x_min = -2.0;
        let x_max = 1.0;
        let y_min = -1.2;
        let y_max = 1.2;
        let max_iter = 200u32;

        for precision in [GpuPrecision::F32, GpuPrecision::Ds64] {
            let mut params =
                ComputeParams::mandelbrot(width, height, x_min, x_max, y_min, y_max, max_iter);
            params.precision = precision;
            let output = engine.compute(&params).expect("GPU compute succeeds");
            assert_eq!(output.iterations.len(), (width * height) as usize);
            assert_eq!(output.precision_used, precision);

            // Check interior, fast-escaping points (exact within 1e-2), and overall grid agreement.
            let step_x = (x_max - x_min) / f64::from(width);
            let step_y = (y_max - y_min) / f64::from(height);
            let mut max_low_iter_diff = 0.0_f64;
            let mut close_matches = 0usize;
            let total = (width * height) as usize;
            for y in 0..height {
                for x in 0..width {
                    let cr = x_min + f64::from(x) * step_x;
                    let ci = y_min + f64::from(y) * step_y;
                    let expected =
                        cpu_mandelbrot_f64(cr, ci, max_iter, f64::from(DEFAULT_EXPLODE_VAL));
                    let got = f64::from(output.iterations[(y * width + x) as usize]);
                    let diff = (got - expected).abs();
                    if expected < 25.0 {
                        max_low_iter_diff = max_low_iter_diff.max(diff);
                    }
                    if diff < 0.5 {
                        close_matches += 1;
                    }
                }
            }
            assert!(
                max_low_iter_diff < 1e-2,
                "precision {precision} low-iter mismatch vs CPU f64 (max_diff={max_low_iter_diff})"
            );
            assert!(
                close_matches * 100 >= total * 97,
                "precision {precision} matched only {close_matches}/{total} pixels vs CPU f64"
            );
        }
    }

    #[test]
    fn headless_gpu_julia_and_rotation_match_cpu_reference() {
        let Some(mut engine) = try_gpu_engine() else {
            return;
        };

        let width = 32u32;
        let height = 32u32;
        let x_min = -1.5;
        let x_max = 1.5;
        let y_min = -1.5;
        let y_max = 1.5;
        let julia_c = (0.285, 0.01);
        let max_iter = 150u32;

        let mut params = ComputeParams::julia(
            width, height, x_min, x_max, y_min, y_max, julia_c, max_iter,
        );
        params.angle_deg = 25.0;
        params.precision = GpuPrecision::Ds64;

        let output = engine.compute(&params).expect("GPU Julia compute succeeds");
        assert_eq!(output.iterations.len(), (width * height) as usize);

        let center_x = 0.5 * (x_min + x_max);
        let center_y = 0.5 * (y_min + y_max);
        let step_x = (x_max - x_min) / f64::from(width);
        let step_y = (y_max - y_min) / f64::from(height);
        let (sin_a, cos_a) = params.angle_deg.to_radians().sin_cos();

        let mut max_low_iter_diff = 0.0_f64;
        let mut close_matches = 0usize;
        let total = (width * height) as usize;
        for y in 0..height {
            for x in 0..width {
                let tx = x_min + f64::from(x) * step_x - center_x;
                let ty = y_min + f64::from(y) * step_y - center_y;
                let wx = tx * cos_a + ty * sin_a + center_x;
                let wy = -tx * sin_a + ty * cos_a + center_y;
                let expected = cpu_julia_f64(
                    wx,
                    wy,
                    julia_c.0,
                    julia_c.1,
                    max_iter,
                    f64::from(DEFAULT_EXPLODE_VAL),
                );
                let got = f64::from(output.iterations[(y * width + x) as usize]);
                let diff = (got - expected).abs();
                if expected > 0.0 && expected < 40.0 {
                    max_low_iter_diff = max_low_iter_diff.max(diff);
                }
                if diff < 0.25 {
                    close_matches += 1;
                }
            }
        }
        assert!(
            max_low_iter_diff < 1e-2,
            "rotated Julia low-iter mismatch (max_diff={max_low_iter_diff})"
        );
        assert!(
            close_matches * 100 >= total * 99,
            "rotated Julia matched only {close_matches}/{total} pixels vs CPU f64"
        );
    }

    #[test]
    fn headless_gpu_ds64_preserves_precision_below_f32_limit() {
        let Some(mut engine) = try_gpu_engine() else {
            return;
        };

        // Deep zoom at span = 1e-7 (well below f32's ~1e-6 pixel grid collapse).
        let cx = -0.743_643_887_037_151;
        let cy = 0.131_825_904_205_330;
        let half_span = 5e-8;
        let width = 32u32;
        let height = 32u32;
        let max_iter = 500u32;

        let mut params = ComputeParams::mandelbrot(
            width,
            height,
            cx - half_span,
            cx + half_span,
            cy - half_span,
            cy + half_span,
            max_iter,
        );
        params.precision = GpuPrecision::Ds64;

        let output = engine.compute(&params).expect("GPU ds64 deep zoom succeeds");
        let step = (2.0 * half_span) / f64::from(width);
        let mut close_matches = 0usize;
        let total = (width * height) as usize;
        for y in 0..height {
            for x in 0..width {
                let cr = (cx - half_span) + f64::from(x) * step;
                let ci = (cy - half_span) + f64::from(y) * step;
                let expected = cpu_mandelbrot_f64(cr, ci, max_iter, f64::from(DEFAULT_EXPLODE_VAL));
                let got = f64::from(output.iterations[(y * width + x) as usize]);
                if (got - expected).abs() < 0.5 {
                    close_matches += 1;
                }
            }
        }
        assert!(
            close_matches * 100 >= total * 98,
            "ds64 deep zoom matched only {close_matches}/{total} pixels vs CPU f64"
        );
    }
}
