//! The mathematical functions the operators use, all from `libm`, so the
//! native and the WebAssembly builds compute the same values.

pub const TAU: f64 = core::f64::consts::PI * 2.0;
pub const PI: f64 = core::f64::consts::PI;

#[inline]
pub fn sin(x: f64) -> f64 {
    libm::sin(x)
}

#[inline]
pub fn tan(x: f64) -> f64 {
    libm::tan(x)
}

#[inline]
pub fn exp(x: f64) -> f64 {
    libm::exp(x)
}

#[inline]
pub fn ln(x: f64) -> f64 {
    libm::log(x)
}

#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

#[inline]
pub fn floor(x: f64) -> f64 {
    libm::floor(x)
}

#[inline]
pub fn ceil(x: f64) -> f64 {
    libm::ceil(x)
}

/// Rounding as JavaScript's `Math.round` does it: halves go up (towards +∞),
/// so `-2.5` rounds to `-2`, where Rust's `round` gives `-3`.
#[inline]
pub fn round(x: f64) -> f64 {
    libm::floor(x + 0.5)
}
