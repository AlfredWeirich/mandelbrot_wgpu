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
pub mod dd;
pub mod error;
pub mod shaders;
#[cfg(feature = "viewer")]
pub mod viewer;

pub use compute::{
    ComputeParams, DEFAULT_EXPLODE_VAL, DS64_MIN_REL_STEP, F32_MIN_REL_STEP,
    F64_BOUNDS_MIN_REL_STEP, GpuComputeOutput, GpuFractalEngine, GpuPrecision, PERTURB_MIN_STEP,
    PerturbedComputeParams, select_gpu_precision, split_f64,
};
pub use dd::{Dd, REF_ORBIT_BAILOUT_SQ, ReferenceOrbit, build_reference_orbit_dd};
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
            Some(GpuPrecision::Perturb)
        );
        assert_eq!(
            select_gpu_precision(-0.75, -0.75 + 1e-13, 0.1, 0.1 + 1e-13, 1000, 1000),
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

    #[test]
    fn headless_gpu_ds64_survives_extreme_1e12_zoom_and_diagonal_cancellation() {
        let Some(mut engine) = try_gpu_engine() else {
            return;
        };

        // 1) Extreme zoom near the West antenna tip `-2 + 0i` at span = 8e-12
        // (pixel step = 2.5e-13, ~470,000x below f32's ~1.2e-7 ULP collapse at x = -2).
        // Points here escape in ~20-35 iterations, cleanly isolating 48-bit `ds64` precision
        // and proving `ds_keep` blocks Metal `-ffast-math` from folding `ds_two_sum`.
        let cx = -2.0 + 1.2e-11;
        let cy = 2.0e-12;
        let half_span = 4.0e-12;
        let width = 32u32;
        let height = 32u32;
        let max_iter = 200u32;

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

        let output = engine
            .compute(&params)
            .expect("GPU ds64 1e-12 deep zoom succeeds");

        // Verify adjacent pixels are distinct (not collapsed to a flat constant block)
        // and closely track the CPU f64 reference across the grid.
        let min_iter = output
            .iterations
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let max_iter_seen = output
            .iterations
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_iter_seen - min_iter > 5.0,
            "ds64 at 4e-12 span collapsed to flat values ({min_iter}..{max_iter_seen})"
        );

        let step = (2.0 * half_span) / f64::from(width);
        let mut close_matches = 0usize;
        let total = (width * height) as usize;
        for y in 0..height {
            for x in 0..width {
                let cr = (cx - half_span) + f64::from(x) * step;
                let ci = (cy - half_span) + f64::from(y) * step;
                let expected =
                    cpu_mandelbrot_f64(cr, ci, max_iter, f64::from(DEFAULT_EXPLODE_VAL));
                let got = f64::from(output.iterations[(y * width + x) as usize]);
                if (got - expected).abs() < 1.0 {
                    close_matches += 1;
                }
            }
        }
        assert!(
            close_matches * 100 >= total * 90,
            "ds64 4e-12 deep zoom matched only {close_matches}/{total} pixels vs CPU f64"
        );

        // 2) Diagonal cancellation stress test (`|zr| == |zi|` where `zr^2 - zi^2` cancels):
        // Julia set with `c = (0, 1)` (dendrite) near `z0 = (0.5, 0.5)` at `span = 2e-11`,
        // where iteration 1 computes `zr^2 - zi^2` with near-total cancellation of high words.
        let jx = 0.500_000_000_01;
        let jy = 0.500_000_000_01;
        let j_half = 1e-11;
        let mut j_params = ComputeParams::julia(
            width,
            height,
            jx - j_half,
            jx + j_half,
            jy - j_half,
            jy + j_half,
            (0.0, 1.0),
            200,
        );
        j_params.precision = GpuPrecision::Ds64;
        let j_out = engine
            .compute(&j_params)
            .expect("GPU ds64 diagonal cancellation Julia succeeds");
        let j_step = (2.0 * j_half) / f64::from(width);
        let mut j_matches = 0usize;
        for y in 0..height {
            for x in 0..width {
                let zr0 = (jx - j_half) + f64::from(x) * j_step;
                let zi0 = (jy - j_half) + f64::from(y) * j_step;
                let expected =
                    cpu_julia_f64(zr0, zi0, 0.0, 1.0, 200, f64::from(DEFAULT_EXPLODE_VAL));
                let got = f64::from(j_out.iterations[(y * width + x) as usize]);
                if (got - expected).abs() < 0.5 {
                    j_matches += 1;
                }
            }
        }
        assert!(
            j_matches * 100 >= total * 95,
            "ds64 diagonal cancellation matched only {j_matches}/{total} pixels vs CPU f64"
        );
    }

    /// 106-bit CPU Double-Double reference Mandelbrot evaluator for ultra-deep perturbation tests.
    fn cpu_mandelbrot_dd(cr: Dd, ci: Dd, max_iter: u32, explode: f64) -> f64 {
        let mut zr = Dd::ZERO;
        let mut zi = Dd::ZERO;
        for i in 0..max_iter {
            let zr2 = zr.sqr();
            let zi2 = zi.sqr();
            let r2 = zr2.to_f64() + zi2.to_f64();
            if r2 > explode {
                return f64::from(i) + 1.0 - (r2.log2() * 0.5).log2();
            }
            let next_zi = (zr * zi).mul_pow2(2.0) + ci;
            let next_zr = (zr2 - zi2) + cr;
            zr = next_zr;
            zi = next_zi;
        }
        f64::from(max_iter)
    }

    #[test]
    fn headless_gpu_perturbation_matches_106bit_dd_at_1e20_zoom() {
        // Verify 106-bit Dd preserves 1e-25 offsets cleanly on CPU.
        let sum = Dd::from_f64(-1.75) + Dd::from_f64(1e-25);
        assert!(((sum - Dd::from_f64(-1.75)).to_f64() - 1e-25).abs() < 1e-38);

        let Some(mut engine) = try_gpu_engine() else {
            return;
        };

        // Ultra-deep zoom at span = 1.6e-20 (Zoom ~ 1.5e20x, 1,000,000,000x past ds64's 1.5e11x
        // limit and 100,000x past IEEE-754 f64's 53-bit limit!) near the West antenna tip `-2 + 0i`.
        let cx = Dd::from_f64(-2.0) + Dd::from_f64(3.0e-20);
        let cy = Dd::from_f64(4.0e-21);
        let half_span = 8.0e-21_f64;
        let width = 32u32;
        let height = 32u32;
        let max_iter = 300u32;

        let step = (2.0 * half_span) / f64::from(width);
        let origin_x = cx - Dd::from_f64(half_span);
        let origin_y = cy - Dd::from_f64(half_span);

        let reference = build_reference_orbit_dd(
            origin_x,
            origin_y,
            Dd::from_f64(step),
            Dd::ZERO,
            Dd::ZERO,
            Dd::from_f64(step),
            width,
            height,
            false,
            (Dd::ZERO, Dd::ZERO),
            max_iter,
        );

        let p_params = PerturbedComputeParams {
            width,
            height,
            reference: &reference,
            dx: (step, 0.0),
            dy: (0.0, step),
            max_iter,
            explode_val: DEFAULT_EXPLODE_VAL,
            is_julia: false,
            julia_c: (0.0, 0.0),
        };

        let out = engine
            .compute_perturbed(&p_params)
            .expect("GPU perturbation at 1e-20 succeeds");
        assert_eq!(out.precision_used, GpuPrecision::Perturb);

        let min_seen = out.iterations.iter().copied().fold(f32::INFINITY, f32::min);
        let max_seen = out
            .iterations
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            max_seen - min_seen > 5.0,
            "perturbation at 1e-20 collapsed to flat values ({min_seen}..{max_seen})"
        );

        let total = (width * height) as usize;
        let mut close_matches = 0usize;
        for y in 0..height {
            for x in 0..width {
                let cr = origin_x + Dd::from_f64(f64::from(x) * step);
                let ci = origin_y + Dd::from_f64(f64::from(y) * step);
                let expected =
                    cpu_mandelbrot_dd(cr, ci, max_iter, f64::from(DEFAULT_EXPLODE_VAL));
                let got = f64::from(out.iterations[(y * width + x) as usize]);
                if (got - expected).abs() < 0.5 {
                    close_matches += 1;
                }
            }
        }
        assert!(
            close_matches * 100 >= total * 97,
            "GPU perturbation at 1e-20 matched only {close_matches}/{total} pixels vs 106-bit Dd"
        );
    }
}
