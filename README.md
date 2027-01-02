# mandelbrot_wgpu

GPU-accelerated **Mandelbrot & Julia** escape-time compute engine and optional interactive viewer powered by [`wgpu`](https://github.com/gfx-rs/wgpu) compute shaders (`f32`, emulated double-single `ds64`, and **GPU Perturbation Theory**).

## Highlights

- **Headless GPU compute library (`default-features = false`)** — zero windowing dependencies (`winit` is opt-in via the `viewer` feature). Plug directly into GUIs (such as [`mandelbrot_julia`](https://crates.io/crates/mandelbrot_julia)), headless poster renderers, or unit tests.
- **Three-tier WGSL precision architecture**:
  1. **`GpuPrecision::F32`** — native GPU `f32` for shallow views (`rel_step > 1e-5`).
  2. **`GpuPrecision::Ds64`** — IEEE-style double-single (`vec2<f32>`, ~48-bit significand with opaque `bitcast` fast-math barriers) for medium zooms (`rel_step > 1e-11`).
  3. **`GpuPrecision::Perturb`** — **GPU Perturbation Theory with Zhuoran single-reference rebasing** (`f32` delta orbits around a 106-bit CPU Double-Double [`Dd`] or caller-supplied `rug` reference orbit), enabling smooth, artifact-free GPU deep zooms down to **`~10⁻³²` pixel spacing (`Zoom ~ 10³⁰x`)** at native `f32` GPU speed!
- **Mandelbrot & Julia sets with viewport rotation** — exact affine pixel-to-complex mapping, O(1) cardioid & period-2 bulb early-out, smooth escape-time values (`iter + 1 - log2(log2(|z|²)/2)`), and automatic horizontal row-band tiling for very large frames.
- **Interactive standalone viewers (`viewer` feature, enabled by default)** — `mandel32` (native `f32`) and `mandel64` (**106-bit `Dd` camera + GPU Perturbation**, smooth zooming down to `Zoom ~ 2.5e28x`!).

## Using as a Headless Compute Library

Add `mandelbrot_wgpu` without the `winit` viewer:

```toml
[dependencies]
mandelbrot_wgpu = { version = "0.1", default-features = false }
```

```rust
use mandelbrot_wgpu::{ComputeParams, GpuFractalEngine};

fn main() -> Result<(), mandelbrot_wgpu::WgpuFractalError> {
    let mut engine = GpuFractalEngine::new()?;
    let params = ComputeParams::mandelbrot(1280, 720, -2.2, 1.0, -1.0, 1.0, 1000);
    let output = engine.compute(&params)?;
    println!(
        "Computed {} pixels using {} in {:?}",
        output.iterations.len(),
        output.precision_used,
        output.elapsed
    );
    Ok(())
}
```

## Running the Standalone Viewers

```bash
# Native GPU f32 viewer
cargo run --release --bin mandel32

# Emulated f64 (double-single) GPU viewer
cargo run --release --bin mandel64
```

### Viewer Controls

| Input | Action |
| :--- | :--- |
| **Left-drag** / **Arrow keys** | Pan across the complex plane |
| **Scroll wheel / trackpad / Pinch** | Smooth exponential zoom centered on cursor |
| `i` / `+` and `o` / `-` | Zoom in / out centered on cursor |
| `[` / `]` (or `,` / `.`) | Halve / double `max_iter` |
| `r` | Reset to default view |
| `Esc` | Exit |

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
