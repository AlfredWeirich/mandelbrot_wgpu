# mandelbrot_wgpu

GPU-accelerated **Mandelbrot & Julia** escape-time compute engine and optional interactive viewer powered by [`wgpu`](https://github.com/gfx-rs/wgpu) compute shaders (`f32` and emulated double-single `ds64`).

## Highlights

- **Headless GPU compute library (`default-features = false`)** — zero windowing dependencies (`winit` is opt-in via the `viewer` feature). Plug directly into GUIs (such as [`mandelbrot_julia`](https://crates.io/crates/mandelbrot_julia)), headless poster renderers, or unit tests.
- **Dual-precision WGSL compute kernels** — native GPU `f32` for shallow views and emulated double-single (`vec2<f32>`, ~48-bit significand) for deeper zooms, with automatic precision selection (`GpuPrecision::Auto`).
- **Mandelbrot & Julia sets with viewport rotation** — exact affine pixel-to-complex mapping, O(1) cardioid & period-2 bulb early-out, smooth escape-time values (`iter + 1 - log2(log2(|z|²)/2)`), and automatic horizontal row-band tiling for very large frames.
- **Interactive standalone viewer (`viewer` feature, enabled by default)** — `mandel32` and `mandel64` binaries using direct `texture_storage_2d<rgba8unorm, write>` output, exponential cursor-centered zoom, left-drag pan, and keyboard shortcuts (`R` reset, `[` / `]` halve/double `max_iter`, `Esc` quit).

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
