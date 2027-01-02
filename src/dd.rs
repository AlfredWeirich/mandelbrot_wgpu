//! Pure-Rust 106-bit Double-Double (`(f64, f64)`) arithmetic and reference-orbit generator
//! for GPU Perturbation Theory.
//!
//! Because IEEE-754 `f64` operations in Rust are strictly rounded (no `-ffast-math`) and use
//! hardware `fma` (`f64::mul_add`), a normalized `(hi, lo)` pair of `f64` values provides
//! ~106 bits of significand (~31.9 decimal digits) with zero external dependencies.
//! Computing a single 4,000-iteration reference orbit on the CPU takes < 0.2 ms, enabling
//! smooth native-`f32` delta evaluation for millions of pixels on the GPU down to `~10^-29`.

use std::ops::{Add, Mul, Neg, Sub};

/// Escape norm-squared bailout used when recording a reference orbit (`|Z_n|^2 > 1e10`).
///
/// Chosen well above the pixel escape threshold (`1e6`) so `Z_n` stays valid past pixel escape
/// while remaining far below `f32::MAX` (`3.4e38`).
pub const REF_ORBIT_BAILOUT_SQ: f64 = 1.0e10;

/// Non-overlapping double-double floating-point number `hi + lo` (~106-bit significand).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Dd {
    /// Most-significant IEEE-754 `f64` word.
    pub hi: f64,
    /// Error / low-order IEEE-754 `f64` word (`|lo| <= 0.5 * ulp(hi)`).
    pub lo: f64,
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let e = b - (s - a);
    Dd { hi: s, lo: e }
}

#[inline]
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    Dd { hi: s, lo: e }
}

#[inline]
fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    let e = a.mul_add(b, -p);
    Dd { hi: p, lo: e }
}

impl Dd {
    /// Zero constant (`0.0`).
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    /// Creates a [`Dd`] from an `f64` value.
    #[inline]
    #[must_use]
    pub const fn from_f64(v: f64) -> Self {
        Self { hi: v, lo: 0.0 }
    }

    /// Creates a normalized [`Dd`] from two `f64` components.
    #[inline]
    #[must_use]
    pub fn new(hi: f64, lo: f64) -> Self {
        two_sum(hi, lo)
    }

    /// Converts back to the nearest `f64`.
    #[inline]
    #[must_use]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// Converts to the nearest `f32`.
    #[inline]
    #[must_use]
    pub fn to_f32(self) -> f32 {
        (self.hi + self.lo) as f32
    }

    /// Returns `true` if both components are finite.
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.hi.is_finite() && self.lo.is_finite()
    }

    /// Computes `self * self` with ~106-bit accuracy.
    #[inline]
    #[must_use]
    pub fn sqr(self) -> Self {
        let p = two_prod(self.hi, self.hi);
        let e = p.lo + 2.0 * (self.hi * self.lo);
        quick_two_sum(p.hi, e)
    }

    /// Multiplies `self` by a scalar `f64` with ~106-bit accuracy.
    #[inline]
    #[must_use]
    pub fn mul_f64(self, rhs: f64) -> Self {
        let p = two_prod(self.hi, rhs);
        let e = p.lo + self.lo * rhs;
        quick_two_sum(p.hi, e)
    }

    /// Multiplies `self` by `2.0` (exact power-of-two exponent increment).
    #[inline]
    #[must_use]
    pub fn mul_pow2(self, factor: f64) -> Self {
        Self {
            hi: self.hi * factor,
            lo: self.lo * factor,
        }
    }
}

impl From<f64> for Dd {
    #[inline]
    fn from(v: f64) -> Self {
        Self::from_f64(v)
    }
}

impl Neg for Dd {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Add for Dd {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        let s = two_sum(self.hi, rhs.hi);
        let t = two_sum(self.lo, rhs.lo);
        let c = two_sum(s.hi, s.lo + t.hi);
        quick_two_sum(c.hi, c.lo + t.lo)
    }
}

impl Sub for Dd {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        self + (-rhs)
    }
}

impl Mul for Dd {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        let p = two_prod(self.hi, rhs.hi);
        let e = p.lo + (self.hi * rhs.lo + self.lo * rhs.hi);
        quick_two_sum(p.hi, e)
    }
}

/// Precomputed high-precision reference orbit ready for upload to the GPU perturbation kernel.
#[derive(Clone, Debug)]
pub struct ReferenceOrbit {
    /// Sequence `[Z_0, Z_1, ..., Z_{ref_len}]` stored as `[re, im]` `f32` pairs.
    ///
    /// For Mandelbrot, `Z_0 == [0.0, 0.0]`. Always contains at least 2 entries (`ref_len >= 1`).
    pub orbit: Vec<[f32; 2]>,
    /// Number of valid reference transitions (`orbit.len() - 1`).
    pub ref_len: u32,
    /// Offset `(origin_x - ref_x, origin_y - ref_y)` computed in high precision before casting to `f32`.
    pub delta_origin: (f32, f32),
    /// Approximate `f32` real/imaginary coordinates of the reference point (used for O(1) cardioid checks).
    pub ref_point_f32: (f32, f32),
}

/// Evaluates how many iterations a candidate reference point `(px, py)` survives before escaping.
fn probe_reference_length_dd(
    px: Dd,
    py: Dd,
    is_julia: bool,
    julia_c: (Dd, Dd),
    max_iter: u32,
) -> u32 {
    let max_iter = max_iter.max(1);
    let (mut zr, mut zi, cr, ci) = if is_julia {
        (px, py, julia_c.0, julia_c.1)
    } else {
        (Dd::ZERO, Dd::ZERO, px, py)
    };

    for step in 0..max_iter {
        let zr2 = zr.sqr();
        let zi2 = zi.sqr();
        if zr2.hi + zi2.hi > REF_ORBIT_BAILOUT_SQ {
            return step.max(1);
        }
        let next_zi = (zr * zi).mul_pow2(2.0) + ci;
        let next_zr = (zr2 - zi2) + cr;
        zr = next_zr;
        zi = next_zi;
    }
    max_iter
}

/// Selects a high-iteration reference point in the viewport (checking the center first, and
/// probing a `3×3` interior grid only when the center escapes early) and records its 106-bit
/// [`Dd`] orbit as `f32` pairs for GPU perturbation.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn build_reference_orbit_dd(
    origin_x: Dd,
    origin_y: Dd,
    dx_x: Dd,
    dy_x: Dd,
    dx_y: Dd,
    dy_y: Dd,
    width: u32,
    height: u32,
    is_julia: bool,
    julia_c: (Dd, Dd),
    max_iter: u32,
) -> ReferenceOrbit {
    let max_iter = max_iter.max(1);
    let w_f = f64::from(width.max(1));
    let h_f = f64::from(height.max(1));

    let point_at = |fx: f64, fy: f64| -> (Dd, Dd) {
        let rx = origin_x + dx_x.mul_f64(fx) + dx_y.mul_f64(fy);
        let ry = origin_y + dy_x.mul_f64(fx) + dy_y.mul_f64(fy);
        (rx, ry)
    };

    let (mut best_x, mut best_y) = point_at(0.5 * w_f, 0.5 * h_f);
    let mut best_len = probe_reference_length_dd(best_x, best_y, is_julia, julia_c, max_iter);

    // If the exact center escaped before `max_iter`, sample 8 surrounding points to prefer a
    // deeper filament or mini-Mandelbrot interior.
    if best_len < max_iter {
        for gy in [0.25_f64, 0.5, 0.75] {
            for gx in [0.25_f64, 0.5, 0.75] {
                if (gx - 0.5).abs() < 1e-9 && (gy - 0.5).abs() < 1e-9 {
                    continue;
                }
                let (cand_x, cand_y) = point_at(gx * w_f, gy * h_f);
                let cand_len =
                    probe_reference_length_dd(cand_x, cand_y, is_julia, julia_c, max_iter);
                if cand_len > best_len {
                    best_len = cand_len;
                    best_x = cand_x;
                    best_y = cand_y;
                    if best_len == max_iter {
                        break;
                    }
                }
            }
            if best_len == max_iter {
                break;
            }
        }
    }

    let mut orbit = Vec::with_capacity((max_iter as usize).min(best_len as usize + 2));
    let (mut zr, mut zi, cr, ci) = if is_julia {
        (best_x, best_y, julia_c.0, julia_c.1)
    } else {
        (Dd::ZERO, Dd::ZERO, best_x, best_y)
    };
    orbit.push([zr.to_f32(), zi.to_f32()]);

    for _ in 0..max_iter {
        let next_zi = (zr * zi).mul_pow2(2.0) + ci;
        let next_zr = (zr.sqr() - zi.sqr()) + cr;
        zr = next_zr;
        zi = next_zi;
        orbit.push([zr.to_f32(), zi.to_f32()]);
        if zr.hi * zr.hi + zi.hi * zi.hi > REF_ORBIT_BAILOUT_SQ {
            break;
        }
    }

    let ref_len = (orbit.len().saturating_sub(1)).max(1) as u32;
    let delta_origin = ((origin_x - best_x).to_f32(), (origin_y - best_y).to_f32());
    let ref_point_f32 = (best_x.to_f32(), best_y.to_f32());

    ReferenceOrbit {
        orbit,
        ref_len,
        delta_origin,
        ref_point_f32,
    }
}
