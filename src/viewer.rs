//! Optional interactive `winit` + `wgpu` window viewer (enabled via the `viewer` feature).
//!
//! Renders compute shaders directly into an `Rgba8Unorm` storage texture (avoiding
//! `bytes_per_row` buffer-to-texture copies and BGRA/RGBA channel swaps across OS backends),
//! tracks a 106-bit Double-Double ([`Dd`]) camera center for ultra-deep perturbation zooms
//! (down to `10^-28`), optionally binds a GPU reference-orbit storage buffer at `@binding(2)`,
//! and supports smooth exponential zoom, pan, reset (`R`), iteration tuning (`[` / `]`), and `Esc`.

use std::sync::Arc;
use std::time::Instant;

use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};

use crate::dd::Dd;
use crate::error::WgpuFractalError;

/// Default camera center on the real axis.
const DEFAULT_CENTER_X: f64 = -0.75;
/// Default camera center on the imaginary axis.
const DEFAULT_CENTER_Y: f64 = 0.0;
/// Default camera vertical span (zoom level).
const DEFAULT_ZOOM: f64 = 2.5;
/// Maximum allowed zoom-out span.
const MAX_ZOOM: f64 = 10.0;

/// Represents a specific mathematical implementation for the standalone `winit` viewer.
///
/// Compute shaders receive:
/// - `@group(0) @binding(0)`: `var output_tex: texture_storage_2d<rgba8unorm, write>;`
/// - `@group(0) @binding(1)`: `var<uniform> params: Params;`
/// - `@group(0) @binding(2)` *(only when [`Self::uses_reference_orbit`] returns `true`)*:
///   `var<storage, read> ref_orbit: array<vec2<f32>>;`
pub trait FractalBackend: 'static {
    /// Uniform buffer struct expected by the compute shader.
    type UniformData: bytemuck::Pod + bytemuck::Zeroable + Copy + Send + Sync;

    /// Returns the window title indicating the active backend precision.
    fn window_title(&self) -> &'static str;

    /// Returns the WGSL compute shader source.
    fn compute_shader(&self) -> &'static str;

    /// Returns the default maximum iteration count for this backend.
    fn default_max_iter(&self) -> u32 {
        1_000
    }

    /// Returns the minimum allowed zoom span before floating-point precision degrades.
    fn min_zoom(&self) -> f64 {
        1e-6
    }

    /// Returns `true` when the compute shader expects a read-only reference-orbit storage buffer
    /// (`array<vec2<f32>>`) at `@group(0) @binding(2)` for GPU Perturbation Theory.
    fn uses_reference_orbit(&self) -> bool {
        false
    }

    /// Builds the backend-specific uniform payload from `f64` camera coordinates.
    fn build_uniforms(
        &self,
        width: u32,
        height: u32,
        zoom: f64,
        center_x: f64,
        center_y: f64,
        max_iter: u32,
    ) -> Self::UniformData;

    /// Builds the frame uniforms (and optional reference orbit) from the full 106-bit [`Dd`]
    /// camera coordinates. Backends using [`Self::uses_reference_orbit`] override this method.
    fn build_frame(
        &self,
        width: u32,
        height: u32,
        zoom: f64,
        center_x: Dd,
        center_y: Dd,
        max_iter: u32,
    ) -> (Self::UniformData, Option<Vec<[f32; 2]>>) {
        (
            self.build_uniforms(
                width,
                height,
                zoom,
                center_x.to_f64(),
                center_y.to_f64(),
                max_iter,
            ),
            None,
        )
    }
}

/// Full-screen quad render shader reading directly from the compute storage texture.
const RENDER_SHADER: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
    );
    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}

@group(0) @binding(0) var output_tex: texture_2d<f32>;

@fragment
fn fs_main(@builtin(position) frag_coord: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(output_tex, vec2<i32>(frag_coord.xy), 0);
}
"#;

struct GpuState<B: FractalBackend> {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: winit::dpi::PhysicalSize<u32>,
    window: Arc<Window>,

    uniform_buffer: wgpu::Buffer,
    ref_orbit_buffer: Option<wgpu::Buffer>,
    ref_orbit_capacity: usize,
    compute_pipeline: wgpu::ComputePipeline,
    compute_bind_group: wgpu::BindGroup,
    compute_bind_group_layout: wgpu::BindGroupLayout,

    _texture: wgpu::Texture,
    texture_view: wgpu::TextureView,
    render_pipeline: wgpu::RenderPipeline,
    render_bind_group: wgpu::BindGroup,
    render_bind_group_layout: wgpu::BindGroupLayout,

    zoom: f64,
    center_x: Dd,
    center_y: Dd,
    max_iter: u32,
    needs_compute: bool,

    backend: B,
    is_dragging: bool,
    last_cursor_pos: Option<winit::dpi::PhysicalPosition<f64>>,
    last_left_click: Option<Instant>,
    debug_events: bool,
}

impl<B: FractalBackend> GpuState<B> {
    fn build_compute_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        texture_view: &wgpu::TextureView,
        uniform_buffer: &wgpu::Buffer,
        ref_orbit_buffer: Option<&wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        if let Some(ref_buf) = ref_orbit_buffer {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Compute Bind Group (Perturbation)"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: ref_buf.as_entire_binding(),
                    },
                ],
            })
        } else {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Compute Bind Group"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                ],
            })
        }
    }

    fn create_dependent_resources(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        uniform_buffer: &wgpu::Buffer,
        ref_orbit_buffer: Option<&wgpu::Buffer>,
        compute_bind_group_layout: &wgpu::BindGroupLayout,
        render_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::BindGroup,
        wgpu::BindGroup,
    ) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Mandelbrot Compute Storage Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let compute_bind_group = Self::build_compute_bind_group(
            device,
            compute_bind_group_layout,
            &texture_view,
            uniform_buffer,
            ref_orbit_buffer,
        );

        let render_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Render Bind Group"),
            layout: render_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&texture_view),
            }],
        });

        (texture, texture_view, compute_bind_group, render_bind_group)
    }

    async fn new(window: Arc<Window>, backend: B) -> Result<Self, WgpuFractalError> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance.create_surface(window.clone())?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await?;
        let surface_caps = surface.get_capabilities(&adapter);

        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| surface_caps.formats.first().copied())
            .ok_or(WgpuFractalError::UnsupportedSurface)?;
        let present_mode = surface_caps
            .present_modes
            .first()
            .copied()
            .ok_or(WgpuFractalError::UnsupportedSurface)?;
        let alpha_mode = surface_caps
            .alpha_modes
            .first()
            .copied()
            .ok_or(WgpuFractalError::UnsupportedSurface)?;

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode,
            alpha_mode,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let zoom = DEFAULT_ZOOM;
        let center_x = Dd::from_f64(DEFAULT_CENTER_X);
        let center_y = Dd::from_f64(DEFAULT_CENTER_Y);
        let max_iter = backend.default_max_iter().max(1);
        let (uniforms, initial_orbit) =
            backend.build_frame(width, height, zoom, center_x, center_y, max_iter);

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Params Uniform Buffer"),
            size: std::mem::size_of::<B::UniformData>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let uses_orbit = backend.uses_reference_orbit();
        let (ref_orbit_buffer, ref_orbit_capacity) = if uses_orbit {
            let orbit_slice = initial_orbit.as_deref().unwrap_or(&[[0.0, 0.0]; 2]);
            let cap = orbit_slice.len().max(2).next_power_of_two().max(4096);
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Viewer Reference Orbit Buffer"),
                size: (cap * std::mem::size_of::<[f32; 2]>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !orbit_slice.is_empty() {
                queue.write_buffer(&buf, 0, bytemuck::cast_slice(orbit_slice));
            }
            (Some(buf), cap)
        } else {
            (None, 0)
        };

        let mut layout_entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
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
        ];
        if uses_orbit {
            layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }

        let compute_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Compute Bind Group Layout"),
                entries: &layout_entries,
            });

        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Compute Shader"),
            source: wgpu::ShaderSource::Wgsl(backend.compute_shader().into()),
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compute Pipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Compute Pipeline Layout"),
                bind_group_layouts: &[Some(&compute_bind_group_layout)],
                immediate_size: 0,
            })),
            module: &compute_shader,
            entry_point: Some("compute_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let render_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Render Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });

        let render_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Render Shader"),
            source: wgpu::ShaderSource::Wgsl(RENDER_SHADER.into()),
        });
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: Some(&device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Render Pipeline Layout"),
                bind_group_layouts: &[Some(&render_bind_group_layout)],
                immediate_size: 0,
            })),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let (texture, texture_view, compute_bind_group, render_bind_group) =
            Self::create_dependent_resources(
                &device,
                width,
                height,
                &uniform_buffer,
                ref_orbit_buffer.as_ref(),
                &compute_bind_group_layout,
                &render_bind_group_layout,
            );

        Ok(Self {
            surface,
            device,
            queue,
            config,
            size: winit::dpi::PhysicalSize::new(width, height),
            window,
            uniform_buffer,
            ref_orbit_buffer,
            ref_orbit_capacity,
            compute_pipeline,
            compute_bind_group,
            compute_bind_group_layout,
            _texture: texture,
            texture_view,
            render_pipeline,
            render_bind_group,
            render_bind_group_layout,
            zoom,
            center_x,
            center_y,
            max_iter,
            needs_compute: true,
            backend,
            is_dragging: false,
            last_cursor_pos: None,
            last_left_click: None,
            debug_events: std::env::var_os("MANDEL_DEBUG_EVENTS").is_some(),
        })
    }

    fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);

            let (tex, view, cbg, rbg) = Self::create_dependent_resources(
                &self.device,
                new_size.width,
                new_size.height,
                &self.uniform_buffer,
                self.ref_orbit_buffer.as_ref(),
                &self.compute_bind_group_layout,
                &self.render_bind_group_layout,
            );
            self._texture = tex;
            self.texture_view = view;
            self.compute_bind_group = cbg;
            self.render_bind_group = rbg;
            self.update_uniforms();
        }
    }

    fn reset_view(&mut self) {
        self.zoom = DEFAULT_ZOOM;
        self.center_x = Dd::from_f64(DEFAULT_CENTER_X);
        self.center_y = Dd::from_f64(DEFAULT_CENTER_Y);
        self.max_iter = self.backend.default_max_iter().max(1);
        self.update_uniforms();
    }

    fn zoom_at_cursor(&mut self, zoom_factor: f64) {
        let old_zoom = self.zoom;
        let min_zoom = self.backend.min_zoom().max(1e-30);
        let new_zoom = (old_zoom * zoom_factor).clamp(min_zoom, MAX_ZOOM);

        if let Some(pos) = self.last_cursor_pos {
            let aspect = f64::from(self.size.width) / f64::from(self.size.height);
            let uv_x = (pos.x / f64::from(self.size.width) - 0.5) * aspect;
            let uv_y = pos.y / f64::from(self.size.height) - 0.5;
            let dz = Dd::from_f64(old_zoom) - Dd::from_f64(new_zoom);
            self.center_x = self.center_x + dz.mul_f64(uv_x);
            self.center_y = self.center_y + dz.mul_f64(uv_y);
        }

        self.zoom = new_zoom;
        self.update_uniforms();
    }

    fn pan_fraction(&mut self, dx_frac: f64, dy_frac: f64) {
        let aspect = f64::from(self.size.width) / f64::from(self.size.height);
        self.center_x = self.center_x + Dd::from_f64(dx_frac * aspect * self.zoom);
        self.center_y = self.center_y + Dd::from_f64(dy_frac * self.zoom);
        self.update_uniforms();
    }

    fn update_uniforms(&mut self) {
        let (uniforms, maybe_orbit) = self.backend.build_frame(
            self.size.width,
            self.size.height,
            self.zoom,
            self.center_x,
            self.center_y,
            self.max_iter,
        );
        self.queue
            .write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        if let Some(orbit) = maybe_orbit {
            let needed = orbit.len().max(2);
            if self.ref_orbit_capacity < needed || self.ref_orbit_buffer.is_none() {
                let cap = needed.next_power_of_two().max(4096);
                let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Viewer Reference Orbit Buffer"),
                    size: (cap * std::mem::size_of::<[f32; 2]>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.ref_orbit_buffer = Some(buf);
                self.ref_orbit_capacity = cap;
                self.compute_bind_group = Self::build_compute_bind_group(
                    &self.device,
                    &self.compute_bind_group_layout,
                    &self.texture_view,
                    &self.uniform_buffer,
                    self.ref_orbit_buffer.as_ref(),
                );
            }
            if let Some(buf) = &self.ref_orbit_buffer
                && !orbit.is_empty()
            {
                self.queue.write_buffer(buf, 0, bytemuck::cast_slice(&orbit));
            }
        }

        self.needs_compute = true;
    }

    fn render(&mut self) -> bool {
        let surface_texture = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.resize(self.size);
                return false;
            }
            _ => return false,
        };

        let view = surface_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        if self.needs_compute {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Mandelbrot Compute Pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.compute_pipeline);
            compute_pass.set_bind_group(0, &self.compute_bind_group, &[]);
            compute_pass.dispatch_workgroups(
                self.size.width.div_ceil(16),
                self.size.height.div_ceil(16),
                1,
            );
            self.needs_compute = false;
        }

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &self.render_bind_group, &[]);
            render_pass.draw(0..6, 0..1);
        }

        self.queue.submit(Some(encoder.finish()));
        surface_texture.present();
        true
    }
}

struct MandelbrotApp<B: FractalBackend> {
    state: Option<GpuState<B>>,
    startup_error: Option<WgpuFractalError>,
    initial_render_done: bool,
    backend_factory: Option<Box<dyn FnOnce() -> B>>,
}

impl<B: FractalBackend> ApplicationHandler for MandelbrotApp<B> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() && self.startup_error.is_none() {
            let Some(factory) = self.backend_factory.take() else {
                return;
            };
            let backend = factory();
            let window_attributes = Window::default_attributes()
                .with_title(backend.window_title())
                .with_inner_size(LogicalSize::new(1000, 750));

            let window = match event_loop.create_window(window_attributes) {
                Ok(w) => Arc::new(w),
                Err(e) => {
                    self.startup_error = Some(WgpuFractalError::WindowCreation(e.to_string()));
                    event_loop.exit();
                    return;
                }
            };

            match pollster::block_on(GpuState::new(window, backend)) {
                Ok(state) => self.state = Some(state),
                Err(err) => {
                    self.startup_error = Some(err);
                    event_loop.exit();
                }
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if window_id != state.window.id() {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key,
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => match logical_key {
                Key::Named(NamedKey::Escape) => event_loop.exit(),
                Key::Named(NamedKey::ArrowLeft) => {
                    state.pan_fraction(-0.1, 0.0);
                    state.window.request_redraw();
                }
                Key::Named(NamedKey::ArrowRight) => {
                    state.pan_fraction(0.1, 0.0);
                    state.window.request_redraw();
                }
                Key::Named(NamedKey::ArrowUp) => {
                    state.pan_fraction(0.0, -0.1);
                    state.window.request_redraw();
                }
                Key::Named(NamedKey::ArrowDown) => {
                    state.pan_fraction(0.0, 0.1);
                    state.window.request_redraw();
                }
                Key::Character(ref s) if s.eq_ignore_ascii_case("r") => {
                    state.reset_view();
                    state.window.request_redraw();
                }
                Key::Character(ref s) if s.eq_ignore_ascii_case("i") || s == "+" || s == "=" => {
                    state.zoom_at_cursor(1.0 / 1.35);
                    state.window.request_redraw();
                }
                Key::Character(ref s) if s.eq_ignore_ascii_case("o") || s == "-" => {
                    state.zoom_at_cursor(1.35);
                    state.window.request_redraw();
                }
                Key::Character(ref s) if s == "[" || s == "," => {
                    state.max_iter = (state.max_iter / 2).max(64);
                    state.update_uniforms();
                    state.window.request_redraw();
                }
                Key::Character(ref s) if s == "]" || s == "." => {
                    state.max_iter = (state.max_iter.saturating_mul(2)).min(100_000);
                    state.update_uniforms();
                    state.window.request_redraw();
                }
                _ => {}
            },
            WindowEvent::Resized(physical_size) => {
                state.resize(physical_size);
                state.window.request_redraw();
            }
            WindowEvent::MouseInput {
                state: button_state,
                button,
                ..
            } => {
                if state.debug_events {
                    eprintln!(
                        "[mandel-event] MouseInput button={button:?} state={button_state:?} pos={:?}",
                        state.last_cursor_pos
                    );
                }
                match button {
                    MouseButton::Left => {
                        if button_state == ElementState::Pressed {
                            let now = Instant::now();
                            if state
                                .last_left_click
                                .is_some_and(|prev| now.duration_since(prev).as_millis() < 350)
                            {
                                state.zoom_at_cursor(0.5);
                                state.window.request_redraw();
                                state.last_left_click = None;
                                state.is_dragging = false;
                            } else {
                                state.last_left_click = Some(now);
                                state.is_dragging = true;
                            }
                        } else {
                            state.is_dragging = false;
                        }
                    }
                    MouseButton::Right if button_state == ElementState::Pressed => {
                        state.zoom_at_cursor(1.5);
                        state.window.request_redraw();
                    }
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if state.is_dragging
                    && let Some(last_pos) = state.last_cursor_pos
                {
                    let dx = position.x - last_pos.x;
                    let dy = position.y - last_pos.y;
                    if state.debug_events {
                        eprintln!("[mandel-event] Drag dx={dx:.1} dy={dy:.1}");
                    }
                    let aspect = f64::from(state.size.width) / f64::from(state.size.height);
                    state.center_x = state.center_x
                        - Dd::from_f64((dx / f64::from(state.size.width)) * aspect * state.zoom);
                    state.center_y = state.center_y
                        - Dd::from_f64((dy / f64::from(state.size.height)) * state.zoom);
                    state.update_uniforms();
                    state.window.request_redraw();
                }
                state.last_cursor_pos = Some(position);
            }
            WindowEvent::MouseWheel { delta, phase, .. } => {
                if state.debug_events {
                    eprintln!("[mandel-event] MouseWheel delta={delta:?} phase={phase:?}");
                }
                let scroll_delta = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y) * 0.18,
                    MouseScrollDelta::PixelDelta(pos) => pos.y * 0.01,
                };
                state.zoom_at_cursor((-scroll_delta).exp());
                state.window.request_redraw();
            }
            WindowEvent::PinchGesture { delta, phase, .. } => {
                if state.debug_events {
                    eprintln!("[mandel-event] PinchGesture delta={delta:.4} phase={phase:?}");
                }
                state.zoom_at_cursor((-delta * 1.5).exp());
                state.window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                let start = Instant::now();
                if state.render() {
                    self.initial_render_done = true;
                }
                let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
                let zoom_level = DEFAULT_ZOOM / state.zoom;
                state.window.set_title(&format!(
                    "{} — Zoom: {zoom_level:.2e}x — Iter: {} — Submit: {elapsed_ms:.2}ms",
                    state.backend.window_title(),
                    state.max_iter,
                ));
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = &self.state
            && (!self.initial_render_done || state.needs_compute)
        {
            state.window.request_redraw();
        }
    }
}

/// Launches the standalone interactive `winit` viewer with the supplied [`FractalBackend`].
pub fn run_app<B: FractalBackend>(
    factory: impl FnOnce() -> B + 'static,
) -> Result<(), WgpuFractalError> {
    let event_loop = EventLoop::new().map_err(|e| WgpuFractalError::EventLoop(e.to_string()))?;
    let mut app = MandelbrotApp {
        state: None,
        startup_error: None,
        initial_render_done: false,
        backend_factory: Some(Box::new(factory)),
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| WgpuFractalError::EventLoop(e.to_string()))?;
    if let Some(err) = app.startup_error {
        return Err(err);
    }
    Ok(())
}
