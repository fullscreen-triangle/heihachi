//! Sangoma's operators.
//!
//! One implementation, two places. Compiled to WebAssembly it runs in the
//! pad's AudioWorklet, live while you play and offline when a take is
//! printed; compiled natively it runs in the kernel's renders. Every
//! transcendental function comes from `libm` in both builds and the
//! arithmetic is IEEE-754 in both, so a native render and the pad give the
//! same samples bit for bit (`tests/parity.mjs` checks it).
//!
//! The operators are written in their own units (Hz, beats, a feedback
//! amount…); [`pad`] maps the pad's X and Y onto them, as the ten programs of
//! the pad did in JavaScript before this crate.

pub mod catalogue;
pub mod chain;
pub mod m;
pub mod ops;
pub mod pad;
pub mod sampler;
pub mod take;

#[cfg(target_arch = "wasm32")]
mod wasm;

pub use pad::{params_of, Pad, Params, PROGRAMS};
