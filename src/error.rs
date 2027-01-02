//! Error types for the `mandelbrot_wgpu` GPU compute engine and viewer.

use thiserror::Error;

/// Domain errors returned by GPU initialization, compute dispatch, or viewer startup.
#[derive(Debug, Error)]
pub enum WgpuFractalError {
    /// Output image dimensions must be strictly positive (`width > 0 && height > 0`).
    #[error("invalid fractal dimensions: {width}x{height} (both must be > 0)")]
    InvalidDimensions {
        /// Requested image width in pixels.
        width: u32,
        /// Requested image height in pixels.
        height: u32,
    },

    /// Output pixel count overflowed addressable memory or exceeded device limits.
    #[error("requested frame size ({width}x{height}) exceeds supported buffer limits")]
    FrameTooLarge {
        /// Requested image width in pixels.
        width: u32,
        /// Requested image height in pixels.
        height: u32,
    },

    /// No compatible GPU adapter was found by `wgpu`.
    #[error("failed to acquire wgpu adapter: {0}")]
    NoAdapter(#[from] wgpu::RequestAdapterError),

    /// Failed to create a logical GPU device and command queue.
    #[error("failed to request wgpu device: {0}")]
    RequestDevice(#[from] wgpu::RequestDeviceError),

    /// Failed to create a window presentation surface.
    #[error("failed to create wgpu surface: {0}")]
    CreateSurface(#[from] wgpu::CreateSurfaceError),

    /// The GPU surface reported no supported texture formats, present modes, or alpha modes.
    #[error("wgpu surface reported empty capabilities")]
    UnsupportedSurface,

    /// Waiting for GPU work completion failed.
    #[error("wgpu device poll failed: {0}")]
    Poll(#[from] wgpu::PollError),

    /// Mapping the GPU readback staging buffer failed.
    #[error("failed to map GPU readback buffer: {0}")]
    BufferMap(String),

    /// Failed to initialize the native `winit` event loop.
    #[cfg(feature = "viewer")]
    #[error("failed to initialize winit event loop: {0}")]
    EventLoop(String),

    /// Failed to create the native viewer window.
    #[cfg(feature = "viewer")]
    #[error("failed to create viewer window: {0}")]
    WindowCreation(String),
}
