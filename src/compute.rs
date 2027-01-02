//! Headless `wgpu` compute engine for Mandelbrot & Julia smooth escape-time fields.
//!
//! This module has no windowing dependencies (`winit` is not required) and can be embedded
//! directly into GUI apps (such as `mandelbrot_julia`), headless CLI renderers, or unit tests.

use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::dd::{Dd, ReferenceOrbit, build_reference_orbit_dd};
use crate::error::WgpuFractalError;
use crate::shaders::{
    COMPUTE_ITER_DS64_SHADER, COMPUTE_ITER_F32_SHADER, COMPUTE_ITER_PERTURB_SHADER,
};

/// Default escape threshold `|z|^2 > explode_val` matching `mandelbrot_julia::constants::EXPLODE_VAL`.
pub const DEFAULT_EXPLODE_VAL: f32 = 1_000_000.0;

/// Minimum relative pixel step (`step / max_coord`) where native GPU `f32` remains artifact-free.
pub const F32_MIN_REL_STEP: f64 = 1e-5;

/// Minimum relative pixel step (`step / max_coord`) where emulated double-single (`ds64`)
/// remains completely smooth before transitioning to GPU Perturbation Theory.
pub const DS64_MIN_REL_STEP: f64 = 1e-11;

/// Minimum relative pixel step where `f64`-specified bounds still carry enough precision (`~1e-14`)
/// to drive [`ComputeParams`] before callers should supply a higher-precision [`ReferenceOrbit`]
/// via [`GpuFractalEngine::compute_perturbed`].
pub const F64_BOUNDS_MIN_REL_STEP: f64 = 1e-14;

/// Minimum absolute pixel step supported by single-precision (`f32`) GPU Perturbation Theory
/// (`1e-32`, keeping `Δc` safely in normal IEEE-754 `f32` range above `1.18e-38`).
pub const PERTURB_MIN_STEP: f64 = 1e-32;

/// Maximum per-dispatch output buffer size (64 MiB = 16M `f32` pixels) used for row-band tiling
/// so very large renders (e.g. 8K/21K posters) never exceed GPU storage binding limits.
const MAX_TILE_BUFFER_BYTES: u64 = 64 * 1024 * 1024;

/// Floating-point precision kernel for [`GpuFractalEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuPrecision {
    /// Automatically choose [`Self::F32`], [`Self::Ds64`], or [`Self::Perturb`] from zoom depth.
    #[default]
    Auto,
    /// Native IEEE-754 single precision (`f32`) on GPU.
    F32,
    /// Emulated double-single precision (`vec2<f32>`, ~48-bit significand) on GPU.
    Ds64,
    /// GPU Perturbation Theory (`f32` delta orbit + Zhuoran rebasing around a CPU reference orbit).
    Perturb,
}

impl std::fmt::Display for GpuPrecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Auto => f.write_str("gpu auto"),
            Self::F32 => f.write_str("gpu f32"),
            Self::Ds64 => f.write_str("gpu ds64"),
            Self::Perturb => f.write_str("gpu perturb"),
        }
    }
}

/// Splits an IEEE-754 `f64` value into an emulated double-single `(hi, lo)` pair such that
/// `f64::from(hi) + f64::from(lo) ≈ v` with ~48 bits of significand precision.
#[inline]
#[must_use]
pub fn split_f64(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - f64::from(hi)) as f32;
    (hi, lo)
}

/// Determines the most suitable GPU compute precision for an `f64`-bounded viewport, or returns
/// `None` when `f64` bounds themselves approach cancellation (`<= 1e-14`) — in which case callers
/// with arbitrary-precision bounds (such as `mandelbrot_julia`) can still use
/// [`GpuFractalEngine::compute_perturbed`] down to [`PERTURB_MIN_STEP`] (`1e-32`).
#[must_use]
pub fn select_gpu_precision(
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    width: u32,
    height: u32,
) -> Option<GpuPrecision> {
    if !(x_min.is_finite() && x_max.is_finite() && y_min.is_finite() && y_max.is_finite()) {
        return None;
    }
    let span_x = (x_max - x_min).abs();
    let span_y = (y_max - y_min).abs();
    if !(span_x.is_finite() && span_y.is_finite() && span_x > 0.0 && span_y > 0.0) {
        return None;
    }

    let step_x = span_x / f64::from(width.max(1));
    let step_y = span_y / f64::from(height.max(1));
    let min_step = step_x.min(step_y);
    let max_coord = x_min
        .abs()
        .max(x_max.abs())
        .max(y_min.abs())
        .max(y_max.abs())
        .max(1.0);

    if min_step > max_coord * F32_MIN_REL_STEP {
        Some(GpuPrecision::F32)
    } else if min_step > max_coord * DS64_MIN_REL_STEP {
        Some(GpuPrecision::Ds64)
    } else if min_step > max_coord * F64_BOUNDS_MIN_REL_STEP && min_step > PERTURB_MIN_STEP {
        Some(GpuPrecision::Perturb)
    } else {
        None
    }
}

/// Self-contained specification for computing a smooth escape-time fractal field on the GPU.
#[derive(Clone, Copy, Debug)]
pub struct ComputeParams {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Minimum real bound of the unrotated complex viewport.
    pub x_min: f64,
    /// Maximum real bound of the unrotated complex viewport.
    pub x_max: f64,
    /// Minimum imaginary bound of the unrotated complex viewport.
    pub y_min: f64,
    /// Maximum imaginary bound of the unrotated complex viewport.
    pub y_max: f64,
    /// Viewport rotation angle in degrees around the viewport center.
    pub angle_deg: f64,
    /// Maximum escape-time iteration count per pixel.
    pub max_iter: u32,
    /// Escape radius squared threshold (`|z|^2 > explode_val`).
    pub explode_val: f32,
    /// When `true`, computes a Julia set for `julia_c`; otherwise computes the Mandelbrot set.
    pub is_julia: bool,
    /// Complex constant `(re, im)` used when `is_julia` is `true`.
    pub julia_c: (f64, f64),
    /// Requested GPU precision kernel (`Auto`, `F32`, `Ds64`, or `Perturb`).
    pub precision: GpuPrecision,
}

impl ComputeParams {
    /// Creates standard Mandelbrot compute parameters over `[x_min..x_max] × [y_min..y_max]`.
    #[must_use]
    pub const fn mandelbrot(
        width: u32,
        height: u32,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        max_iter: u32,
    ) -> Self {
        Self {
            width,
            height,
            x_min,
            x_max,
            y_min,
            y_max,
            angle_deg: 0.0,
            max_iter,
            explode_val: DEFAULT_EXPLODE_VAL,
            is_julia: false,
            julia_c: (0.0, 0.0),
            precision: GpuPrecision::Auto,
        }
    }

    /// Creates Julia set compute parameters for constant `julia_c` over `[x_min..x_max] × [y_min..y_max]`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn julia(
        width: u32,
        height: u32,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        julia_c: (f64, f64),
        max_iter: u32,
    ) -> Self {
        Self {
            width,
            height,
            x_min,
            x_max,
            y_min,
            y_max,
            angle_deg: 0.0,
            max_iter,
            explode_val: DEFAULT_EXPLODE_VAL,
            is_julia: true,
            julia_c,
            precision: GpuPrecision::Auto,
        }
    }

    /// Resolves [`GpuPrecision::Auto`] to a concrete kernel (`F32`, `Ds64`, or `Perturb`).
    #[must_use]
    pub fn resolved_precision(&self) -> GpuPrecision {
        match self.precision {
            GpuPrecision::F32 => GpuPrecision::F32,
            GpuPrecision::Ds64 => GpuPrecision::Ds64,
            GpuPrecision::Perturb => GpuPrecision::Perturb,
            GpuPrecision::Auto => {
                match select_gpu_precision(
                    self.x_min,
                    self.x_max,
                    self.y_min,
                    self.y_max,
                    self.width,
                    self.height,
                ) {
                    Some(GpuPrecision::F32) => GpuPrecision::F32,
                    Some(GpuPrecision::Ds64) => GpuPrecision::Ds64,
                    Some(GpuPrecision::Perturb) | Some(GpuPrecision::Auto) | None => {
                        GpuPrecision::Perturb
                    }
                }
            }
        }
    }
}

/// Specification for running GPU Perturbation Theory around an arbitrary-precision (e.g. `Dd` or
/// `rug::Float`) precomputed [`ReferenceOrbit`].
#[derive(Clone, Copy, Debug)]
pub struct PerturbedComputeParams<'a> {
    /// Output width in pixels.
    pub width: u32,
    /// Output height in pixels.
    pub height: u32,
    /// Precomputed reference orbit `[Z_0, ..., Z_{ref_len}]` and high-precision `delta_origin`.
    pub reference: &'a ReferenceOrbit,
    /// Horizontal pixel step `(re, im)` in the rotated complex plane (`f64` for drift-free tiling).
    pub dx: (f64, f64),
    /// Vertical pixel step `(re, im)` in the rotated complex plane (`f64` for drift-free tiling).
    pub dy: (f64, f64),
    /// Maximum escape-time iteration count per pixel.
    pub max_iter: u32,
    /// Escape radius squared threshold (`|z|^2 > explode_val`).
    pub explode_val: f32,
    /// When `true`, evaluates a Julia set around `reference`; otherwise evaluates Mandelbrot.
    pub is_julia: bool,
    /// Complex Julia constant `(re, im)` in `f32` (used only when a Julia pixel outlives `ref_len`).
    pub julia_c: (f32, f32),
}

/// Result returned by [`GpuFractalEngine::compute`] or [`GpuFractalEngine::compute_perturbed`].
#[derive(Clone, Debug)]
pub struct GpuComputeOutput {
    /// Width of the computed grid in pixels.
    pub width: u32,
    /// Height of the computed grid in pixels.
    pub height: u32,
    /// Row-major smooth escape-time iterations (`width * height`).
    pub iterations: Vec<f32>,
    /// Concrete GPU precision kernel executed (`F32`, `Ds64`, or `Perturb`).
    pub precision_used: GpuPrecision,
    /// Wall-clock duration covering dispatch and readback.
    pub elapsed: Duration,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct IterUniformsF32 {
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

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct IterUniformsDs64 {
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

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct IterUniformsPerturb {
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

/// Affine pixel-to-complex-plane transform matching `mandelbrot_julia::fractal::fill_world_rows_f64`.
struct AffineViewport {
    origin_x: f64,
    origin_y: f64,
    dx_x: f64,
    dy_x: f64,
    dx_y: f64,
    dy_y: f64,
}

impl AffineViewport {
    fn from_params(params: &ComputeParams) -> Self {
        let center_x = 0.5 * (params.x_min + params.x_max);
        let center_y = 0.5 * (params.y_min + params.y_max);
        let span_x = params.x_max - params.x_min;
        let span_y = params.y_max - params.y_min;
        let step_x = span_x / f64::from(params.width.max(1));
        let step_y = span_y / f64::from(params.height.max(1));
        let (sin_a, cos_a) = params.angle_deg.to_radians().sin_cos();

        let tx0 = params.x_min - center_x;
        let ty0 = params.y_min - center_y;
        let origin_x = tx0 * cos_a + ty0 * sin_a + center_x;
        let origin_y = -tx0 * sin_a + ty0 * cos_a + center_y;

        Self {
            origin_x,
            origin_y,
            dx_x: step_x * cos_a,
            dy_x: -step_x * sin_a,
            dx_y: step_y * sin_a,
            dy_y: step_y * cos_a,
        }
    }

    fn shifted_rows(&self, y_offset: u32) -> (f64, f64) {
        let y = f64::from(y_offset);
        (self.origin_x + y * self.dx_y, self.origin_y + y * self.dy_y)
    }
}

/// Reusable headless GPU compute engine that evaluates Mandelbrot & Julia escape-time fields.
///
/// Allocates `wgpu` pipelines once (`f32`, `ds64`, and `perturb`) and reuses GPU storage/staging
/// buffers across frames, automatically tiling huge frames across horizontal row bands when needed.
pub struct GpuFractalEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    max_tile_bytes: u64,

    bind_group_layout: wgpu::BindGroupLayout,
    perturb_bind_group_layout: wgpu::BindGroupLayout,
    pipeline_f32: wgpu::ComputePipeline,
    pipeline_ds64: wgpu::ComputePipeline,
    pipeline_perturb: wgpu::ComputePipeline,
    uniform_buffer_f32: wgpu::Buffer,
    uniform_buffer_ds64: wgpu::Buffer,
    uniform_buffer_perturb: wgpu::Buffer,

    buffer_capacity_pixels: usize,
    storage_buffer: Option<wgpu::Buffer>,
    staging_buffer: Option<wgpu::Buffer>,
    bind_group_f32: Option<wgpu::BindGroup>,
    bind_group_ds64: Option<wgpu::BindGroup>,

    ref_orbit_capacity: usize,
    ref_orbit_buffer: Option<wgpu::Buffer>,
    bind_group_perturb: Option<wgpu::BindGroup>,
}

impl std::fmt::Debug for GpuFractalEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuFractalEngine")
            .field("adapter", &self.adapter_info.name)
            .field("backend", &self.adapter_info.backend)
            .field("buffer_capacity_pixels", &self.buffer_capacity_pixels)
            .field("ref_orbit_capacity", &self.ref_orbit_capacity)
            .finish()
    }
}

impl GpuFractalEngine {
    /// Synchronously initializes a headless [`GpuFractalEngine`] on the best available GPU adapter.
    pub fn new() -> Result<Self, WgpuFractalError> {
        pollster::block_on(Self::new_async())
    }

    /// Asynchronously initializes a headless [`GpuFractalEngine`] on the best available GPU adapter.
    #[tracing::instrument(err)]
    pub async fn new_async() -> Result<Self, WgpuFractalError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await?;

        let adapter_info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("mandelbrot_wgpu compute device"),
                ..Default::default()
            })
            .await?;

        let limits = device.limits();
        let max_tile_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            .min(MAX_TILE_BUFFER_BYTES);

        tracing::info!(
            adapter = %adapter_info.name,
            backend = ?adapter_info.backend,
            max_tile_mib = max_tile_bytes / (1024 * 1024),
            "initialized headless mandelbrot_wgpu compute engine"
        );

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Fractal Compute Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let perturb_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Fractal Perturbation Bind Group Layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Fractal Compute Pipeline Layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let perturb_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Fractal Perturbation Pipeline Layout"),
                bind_group_layouts: &[Some(&perturb_bind_group_layout)],
                immediate_size: 0,
            });

        let module_f32 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fractal Compute Shader (f32)"),
            source: wgpu::ShaderSource::Wgsl(COMPUTE_ITER_F32_SHADER.into()),
        });
        let pipeline_f32 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Fractal Compute Pipeline (f32)"),
            layout: Some(&pipeline_layout),
            module: &module_f32,
            entry_point: Some("compute_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let module_ds64 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fractal Compute Shader (ds64)"),
            source: wgpu::ShaderSource::Wgsl(COMPUTE_ITER_DS64_SHADER.into()),
        });
        let pipeline_ds64 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Fractal Compute Pipeline (ds64)"),
            layout: Some(&pipeline_layout),
            module: &module_ds64,
            entry_point: Some("compute_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let module_perturb = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Fractal Compute Shader (Perturbation)"),
            source: wgpu::ShaderSource::Wgsl(COMPUTE_ITER_PERTURB_SHADER.into()),
        });
        let pipeline_perturb = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Fractal Compute Pipeline (Perturbation)"),
            layout: Some(&perturb_pipeline_layout),
            module: &module_perturb,
            entry_point: Some("compute_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buffer_f32 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fractal Uniforms (f32)"),
            size: std::mem::size_of::<IterUniformsF32>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_buffer_ds64 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fractal Uniforms (ds64)"),
            size: std::mem::size_of::<IterUniformsDs64>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let uniform_buffer_perturb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fractal Uniforms (Perturbation)"),
            size: std::mem::size_of::<IterUniformsPerturb>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            adapter_info,
            max_tile_bytes,
            bind_group_layout,
            perturb_bind_group_layout,
            pipeline_f32,
            pipeline_ds64,
            pipeline_perturb,
            uniform_buffer_f32,
            uniform_buffer_ds64,
            uniform_buffer_perturb,
            buffer_capacity_pixels: 0,
            storage_buffer: None,
            staging_buffer: None,
            bind_group_f32: None,
            bind_group_ds64: None,
            ref_orbit_capacity: 0,
            ref_orbit_buffer: None,
            bind_group_perturb: None,
        })
    }

    /// Returns metadata describing the active `wgpu` adapter (GPU name, vendor, backend).
    #[must_use]
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Ensures the reusable GPU storage and staging buffers can hold at least `min_pixels` `f32` values.
    fn ensure_buffer_capacity(&mut self, min_pixels: usize) {
        if self.buffer_capacity_pixels >= min_pixels && self.storage_buffer.is_some() {
            return;
        }

        let byte_size = (min_pixels as u64) * (std::mem::size_of::<f32>() as u64);
        let storage_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fractal Iteration Storage Buffer"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Fractal Iteration Readback Staging Buffer"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_f32 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fractal Compute Bind Group (f32)"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: storage_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.uniform_buffer_f32.as_entire_binding(),
                },
            ],
        });
        let bind_group_ds64 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Fractal Compute Bind Group (ds64)"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: storage_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.uniform_buffer_ds64.as_entire_binding(),
                },
            ],
        });

        self.buffer_capacity_pixels = min_pixels;
        self.storage_buffer = Some(storage_buffer);
        self.staging_buffer = Some(staging_buffer);
        self.bind_group_f32 = Some(bind_group_f32);
        self.bind_group_ds64 = Some(bind_group_ds64);

        // Recreate perturbation bind group if a reference orbit buffer already exists.
        if self.ref_orbit_buffer.is_some() {
            self.rebuild_perturb_bind_group();
        }
    }

    fn rebuild_perturb_bind_group(&mut self) {
        if let (Some(storage), Some(ref_buf)) = (&self.storage_buffer, &self.ref_orbit_buffer) {
            self.bind_group_perturb =
                Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Fractal Compute Bind Group (Perturbation)"),
                    layout: &self.perturb_bind_group_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: storage.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.uniform_buffer_perturb.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: ref_buf.as_entire_binding(),
                        },
                    ],
                }));
        }
    }

    /// Uploads `orbit` (`[[re, im]; N]`) into the reusable GPU reference-orbit storage buffer.
    fn upload_reference_orbit(&mut self, orbit: &[[f32; 2]]) {
        let needed = orbit.len().max(2);
        if self.ref_orbit_capacity < needed || self.ref_orbit_buffer.is_none() {
            let cap = needed.next_power_of_two().max(1024);
            let byte_size = (cap * std::mem::size_of::<[f32; 2]>()) as u64;
            self.ref_orbit_buffer = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Reference Orbit Storage Buffer"),
                size: byte_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.ref_orbit_capacity = cap;
            self.rebuild_perturb_bind_group();
        }

        if let Some(buf) = &self.ref_orbit_buffer
            && !orbit.is_empty()
        {
            self.queue.write_buffer(buf, 0, bytemuck::cast_slice(orbit));
        }
        if self.bind_group_perturb.is_none() {
            self.rebuild_perturb_bind_group();
        }
    }

    fn validate_and_prepare_bands(
        &mut self,
        width: u32,
        height: u32,
        out: &mut Vec<f32>,
    ) -> Result<u32, WgpuFractalError> {
        if width == 0 || height == 0 {
            return Err(WgpuFractalError::InvalidDimensions { width, height });
        }

        let total_pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or(WgpuFractalError::FrameTooLarge { width, height })?;

        let row_bytes = u64::from(width) * 4;
        if row_bytes > self.max_tile_bytes {
            return Err(WgpuFractalError::FrameTooLarge { width, height });
        }

        let max_rows_per_band = ((self.max_tile_bytes / row_bytes) as u32)
            .max(1)
            .min(height);
        let max_band_pixels = (width as usize) * (max_rows_per_band as usize);
        self.ensure_buffer_capacity(max_band_pixels);
        out.resize(total_pixels, 0.0);
        Ok(max_rows_per_band)
    }

    fn dispatch_and_read_band(
        &self,
        precision: GpuPrecision,
        width: u32,
        band_h: u32,
        band_bytes: u64,
        dst_slice: &mut [f32],
    ) -> Result<(), WgpuFractalError> {
        let storage = self
            .storage_buffer
            .as_ref()
            .ok_or_else(|| WgpuFractalError::BufferMap("missing storage buffer".to_owned()))?;
        let staging = self
            .staging_buffer
            .as_ref()
            .ok_or_else(|| WgpuFractalError::BufferMap("missing staging buffer".to_owned()))?;

        let (pipeline, bind_group) = match precision {
            GpuPrecision::F32 => (
                &self.pipeline_f32,
                self.bind_group_f32.as_ref().ok_or_else(|| {
                    WgpuFractalError::BufferMap("missing f32 bind group".to_owned())
                })?,
            ),
            GpuPrecision::Ds64 | GpuPrecision::Auto => (
                &self.pipeline_ds64,
                self.bind_group_ds64.as_ref().ok_or_else(|| {
                    WgpuFractalError::BufferMap("missing ds64 bind group".to_owned())
                })?,
            ),
            GpuPrecision::Perturb => (
                &self.pipeline_perturb,
                self.bind_group_perturb.as_ref().ok_or_else(|| {
                    WgpuFractalError::BufferMap("missing perturb bind group".to_owned())
                })?,
            ),
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Fractal Compute Encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Fractal Compute Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(16), band_h.div_ceil(16), 1);
        }
        encoder.copy_buffer_to_buffer(storage, 0, staging, 0, band_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..band_bytes);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely())?;

        let map_res = rx
            .recv()
            .map_err(|e| WgpuFractalError::BufferMap(e.to_string()))?;
        map_res.map_err(|e| WgpuFractalError::BufferMap(e.to_string()))?;

        {
            let mapped = slice.get_mapped_range();
            let floats: &[f32] = bytemuck::cast_slice(&mapped);
            dst_slice.copy_from_slice(floats);
        }
        staging.unmap();
        Ok(())
    }

    /// Computes a smooth escape-time field using GPU Perturbation Theory around a caller-supplied
    /// high-precision [`ReferenceOrbit`] (e.g. generated with 106-bit [`Dd`] or arbitrary-precision
    /// `rug::Float`).
    #[tracing::instrument(skip(self, params), err)]
    pub fn compute_perturbed(
        &mut self,
        params: &PerturbedComputeParams<'_>,
    ) -> Result<GpuComputeOutput, WgpuFractalError> {
        let start = Instant::now();
        let mut iterations = Vec::new();
        self.compute_perturbed_into(params, &mut iterations)?;
        Ok(GpuComputeOutput {
            width: params.width,
            height: params.height,
            iterations,
            precision_used: GpuPrecision::Perturb,
            elapsed: start.elapsed(),
        })
    }

    /// Variant of [`Self::compute_perturbed`] writing directly into `out`.
    pub fn compute_perturbed_into(
        &mut self,
        params: &PerturbedComputeParams<'_>,
        out: &mut Vec<f32>,
    ) -> Result<(), WgpuFractalError> {
        let max_rows_per_band =
            self.validate_and_prepare_bands(params.width, params.height, out)?;
        self.upload_reference_orbit(&params.reference.orbit);

        let max_iter = params.max_iter.max(1);
        let is_julia_u32 = u32::from(params.is_julia);
        let ref_len = params
            .reference
            .ref_len
            .min(params.reference.orbit.len().saturating_sub(1) as u32)
            .max(1);
        let d0_x = f64::from(params.reference.delta_origin.0);
        let d0_y = f64::from(params.reference.delta_origin.1);

        let mut y_offset = 0u32;
        while y_offset < params.height {
            let band_h = (params.height - y_offset).min(max_rows_per_band);
            let band_pixels = (params.width as usize) * (band_h as usize);
            let band_bytes = (band_pixels * std::mem::size_of::<f32>()) as u64;
            let y_f = f64::from(y_offset);
            let band_dx0 = (d0_x + y_f * params.dy.0) as f32;
            let band_dy0 = (d0_y + y_f * params.dy.1) as f32;

            let uniforms = IterUniformsPerturb {
                width: params.width,
                height: band_h,
                max_iter,
                is_julia: is_julia_u32,
                ref_len,
                _pad0: 0,
                delta_origin_x: band_dx0,
                delta_origin_y: band_dy0,
                dx_x: params.dx.0 as f32,
                dy_x: params.dx.1 as f32,
                dx_y: params.dy.0 as f32,
                dy_y: params.dy.1 as f32,
                ref_cr: params.reference.ref_point_f32.0,
                ref_ci: params.reference.ref_point_f32.1,
                julia_cr: params.julia_c.0,
                julia_ci: params.julia_c.1,
                explode_val: params.explode_val,
                _pad1: 0,
                _pad2: 0,
                _pad3: 0,
            };
            self.queue.write_buffer(
                &self.uniform_buffer_perturb,
                0,
                bytemuck::bytes_of(&uniforms),
            );

            let dst_start = (y_offset as usize) * (params.width as usize);
            self.dispatch_and_read_band(
                GpuPrecision::Perturb,
                params.width,
                band_h,
                band_bytes,
                &mut out[dst_start..dst_start + band_pixels],
            )?;

            y_offset += band_h;
        }
        Ok(())
    }

    /// Computes a full smooth escape-time field for `params` and returns a freshly allocated output.
    #[tracing::instrument(skip(self), err)]
    pub fn compute(&mut self, params: &ComputeParams) -> Result<GpuComputeOutput, WgpuFractalError> {
        let start = Instant::now();
        let mut iterations = Vec::new();
        let precision_used = self.compute_into(params, &mut iterations)?;
        Ok(GpuComputeOutput {
            width: params.width,
            height: params.height,
            iterations,
            precision_used,
            elapsed: start.elapsed(),
        })
    }

    /// Computes a full smooth escape-time field for `params`, writing row-major results into `out`.
    ///
    /// Automatically splits very large images into horizontal row bands so GPU storage buffer
    /// binding limits are never exceeded.
    pub fn compute_into(
        &mut self,
        params: &ComputeParams,
        out: &mut Vec<f32>,
    ) -> Result<GpuPrecision, WgpuFractalError> {
        let precision_used = params.resolved_precision();
        let affine = AffineViewport::from_params(params);

        if precision_used == GpuPrecision::Perturb {
            let reference = build_reference_orbit_dd(
                Dd::from_f64(affine.origin_x),
                Dd::from_f64(affine.origin_y),
                Dd::from_f64(affine.dx_x),
                Dd::from_f64(affine.dy_x),
                Dd::from_f64(affine.dx_y),
                Dd::from_f64(affine.dy_y),
                params.width,
                params.height,
                params.is_julia,
                (Dd::from_f64(params.julia_c.0), Dd::from_f64(params.julia_c.1)),
                params.max_iter.max(1),
            );
            let p_params = PerturbedComputeParams {
                width: params.width,
                height: params.height,
                reference: &reference,
                dx: (affine.dx_x, affine.dy_x),
                dy: (affine.dx_y, affine.dy_y),
                max_iter: params.max_iter.max(1),
                explode_val: params.explode_val,
                is_julia: params.is_julia,
                julia_c: (params.julia_c.0 as f32, params.julia_c.1 as f32),
            };
            self.compute_perturbed_into(&p_params, out)?;
            return Ok(GpuPrecision::Perturb);
        }

        let max_rows_per_band =
            self.validate_and_prepare_bands(params.width, params.height, out)?;
        let max_iter = params.max_iter.max(1);
        let is_julia_u32 = u32::from(params.is_julia);

        let mut y_offset = 0u32;
        while y_offset < params.height {
            let band_h = (params.height - y_offset).min(max_rows_per_band);
            let band_pixels = (params.width as usize) * (band_h as usize);
            let band_bytes = (band_pixels * std::mem::size_of::<f32>()) as u64;
            let (band_origin_x, band_origin_y) = affine.shifted_rows(y_offset);

            match precision_used {
                GpuPrecision::F32 => {
                    let uniforms = IterUniformsF32 {
                        width: params.width,
                        height: band_h,
                        max_iter,
                        is_julia: is_julia_u32,
                        origin_x: band_origin_x as f32,
                        origin_y: band_origin_y as f32,
                        dx_x: affine.dx_x as f32,
                        dy_x: affine.dy_x as f32,
                        dx_y: affine.dx_y as f32,
                        dy_y: affine.dy_y as f32,
                        julia_cr: params.julia_c.0 as f32,
                        julia_ci: params.julia_c.1 as f32,
                        explode_val: params.explode_val,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    };
                    self.queue.write_buffer(
                        &self.uniform_buffer_f32,
                        0,
                        bytemuck::bytes_of(&uniforms),
                    );
                }
                GpuPrecision::Ds64 | GpuPrecision::Auto | GpuPrecision::Perturb => {
                    let (origin_x_hi, origin_x_lo) = split_f64(band_origin_x);
                    let (origin_y_hi, origin_y_lo) = split_f64(band_origin_y);
                    let (dx_x_hi, dx_x_lo) = split_f64(affine.dx_x);
                    let (dy_x_hi, dy_x_lo) = split_f64(affine.dy_x);
                    let (dx_y_hi, dx_y_lo) = split_f64(affine.dx_y);
                    let (dy_y_hi, dy_y_lo) = split_f64(affine.dy_y);
                    let (julia_cr_hi, julia_cr_lo) = split_f64(params.julia_c.0);
                    let (julia_ci_hi, julia_ci_lo) = split_f64(params.julia_c.1);

                    let uniforms = IterUniformsDs64 {
                        width: params.width,
                        height: band_h,
                        max_iter,
                        is_julia: is_julia_u32,
                        origin_x_hi,
                        origin_x_lo,
                        origin_y_hi,
                        origin_y_lo,
                        dx_x_hi,
                        dx_x_lo,
                        dy_x_hi,
                        dy_x_lo,
                        dx_y_hi,
                        dx_y_lo,
                        dy_y_hi,
                        dy_y_lo,
                        julia_cr_hi,
                        julia_cr_lo,
                        julia_ci_hi,
                        julia_ci_lo,
                        explode_val: params.explode_val,
                        zero_mask: 0,
                        _pad0: 0,
                        _pad1: 0,
                    };
                    self.queue.write_buffer(
                        &self.uniform_buffer_ds64,
                        0,
                        bytemuck::bytes_of(&uniforms),
                    );
                }
            }

            let dst_start = (y_offset as usize) * (params.width as usize);
            self.dispatch_and_read_band(
                precision_used,
                params.width,
                band_h,
                band_bytes,
                &mut out[dst_start..dst_start + band_pixels],
            )?;

            y_offset += band_h;
        }

        Ok(precision_used)
    }
}
