//! The WebAssembly interface the pad's AudioWorklet calls. Plain C-ABI
//! exports over linear memory, no bindings generator: the worklet
//! instantiates the module itself.
//!
//! Per pad node: `sg_pad_new` once, then per block copy the input into
//! `sg_pad_buffer` (left at 0, right at MAX_BLOCK), call `sg_pad_process`,
//! and read the output from 2·MAX_BLOCK (left) and 3·MAX_BLOCK (right).

use crate::pad::{params_of, Grid, Pad};

/// The longest block the worklet may pass.
pub const MAX_BLOCK: usize = 2048;

pub struct Node {
    pad: Pad,
    buf: Vec<f32>,
}

#[no_mangle]
pub extern "C" fn sg_max_block() -> u32 {
    MAX_BLOCK as u32
}

#[no_mangle]
pub extern "C" fn sg_pad_new(sample_rate: f64, bpm: f64, song_frame0: f64, loop_len: f64, start_frame: f64) -> *mut Node {
    let pad = Pad::new(Grid { sample_rate, bpm, song_frame0, loop_len, start_frame });
    Box::into_raw(Box::new(Node { pad, buf: vec![0.0; 4 * MAX_BLOCK] }))
}

/// # Safety
/// `node` must come from `sg_pad_new` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn sg_pad_free(node: *mut Node) {
    if !node.is_null() {
        drop(Box::from_raw(node));
    }
}

/// # Safety
/// `node` must come from `sg_pad_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_pad_buffer(node: *mut Node) -> *mut f32 {
    (*node).buf.as_mut_ptr()
}

/// # Safety
/// `node` must come from `sg_pad_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_pad_set_start(node: *mut Node, frame: f64) {
    (*node).pad.set_start(frame);
}

/// # Safety
/// `node` must come from `sg_pad_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_pad_process(node: *mut Node, frames: u32, current_frame: f64, program: f64, x: f64, y: f64, touch: f64) {
    let node = &mut *node;
    let n = (frames as usize).min(MAX_BLOCK);
    let (input, output) = node.buf.split_at_mut(2 * MAX_BLOCK);
    let (in_l, in_r) = input.split_at(MAX_BLOCK);
    let (out_l, out_r) = output.split_at_mut(MAX_BLOCK);
    node.pad.process([&in_l[..n], &in_r[..n]], [&mut out_l[..n], &mut out_r[..n]], current_frame, program, x, y, touch);
}

/// One of a program's parameters at a pad position: `which` 0, 1 or 2 for
/// `a`, `b`, `c`. The readout uses it, so it shows what sounds.
#[no_mangle]
pub extern "C" fn sg_params(program: i32, x: f64, y: f64, beat: f64, which: u32) -> f64 {
    let p = params_of(program, x, y, beat);
    match which {
        0 => p.a,
        1 => p.b,
        _ => p.c,
    }
}

// ── the sampler (sketch instruments) ───────────────────────────────────

use crate::catalogue::OPERATORS;
use crate::chain::{Chain, StageSpec};
use crate::ops::Mode;
use crate::sampler::Sampler;

pub struct SamplerNode {
    s: Sampler,
    out: Vec<f32>,
}

/// A sampler with room for `frames` frames of sound; write the sound
/// (interleaved stereo) at `sg_sampler_data`.
#[no_mangle]
pub extern "C" fn sg_sampler_new(sample_rate: f64, frames: u32, root: f64, attack: f64, release: f64) -> *mut SamplerNode {
    let s = Sampler::with_len(sample_rate, frames as usize, root, attack, release);
    Box::into_raw(Box::new(SamplerNode { s, out: vec![0.0; 2 * MAX_BLOCK] }))
}

/// # Safety
/// `node` must come from `sg_sampler_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_sampler_data(node: *mut SamplerNode) -> *mut f32 {
    (*node).s.data_mut().as_mut_ptr()
}

/// # Safety
/// `node` must come from `sg_sampler_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_sampler_out(node: *mut SamplerNode) -> *mut f32 {
    (*node).out.as_mut_ptr()
}

/// # Safety
/// `node` must come from `sg_sampler_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_sampler_note(node: *mut SamplerNode, note: u32, vel: f64, on: u32) {
    let n = note.min(127) as u8;
    if on != 0 {
        (*node).s.note_on(n, vel);
    } else {
        (*node).s.note_off(n);
    }
}

/// # Safety
/// `node` must come from `sg_sampler_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_sampler_all_off(node: *mut SamplerNode) {
    (*node).s.all_off();
}

/// # Safety
/// `node` must come from `sg_sampler_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_sampler_gain(node: *mut SamplerNode, gain: f64) {
    (*node).s.gain = gain;
}

/// Render `frames` (at most MAX_BLOCK) into the out buffer: left at 0,
/// right at MAX_BLOCK.
///
/// # Safety
/// `node` must come from `sg_sampler_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_sampler_process(node: *mut SamplerNode, frames: u32) {
    let node = &mut *node;
    let n = (frames as usize).min(MAX_BLOCK);
    let (l, r) = node.out.split_at_mut(MAX_BLOCK);
    node.s.process([&mut l[..n], &mut r[..n]]);
}

/// # Safety
/// `node` must come from `sg_sampler_new` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn sg_sampler_free(node: *mut SamplerNode) {
    if !node.is_null() {
        drop(Box::from_raw(node));
    }
}

// ── a construct's stages (Sangoma on an instrument) ────────────────────

static mut SPECS: [f64; 1024] = [0.0; 1024];

/// Where to write the stages before `sg_chain_new`: for each stage its
/// operator's index in the catalogue, its mode (0 low, 1 high, 2 band), the
/// number of values, then the values in the catalogue's order.
#[no_mangle]
pub extern "C" fn sg_chain_specs() -> *mut f64 {
    core::ptr::addr_of_mut!(SPECS) as *mut f64
}

pub struct ChainNode {
    c: Chain,
    buf: Vec<f32>,
}

/// A chain of `stages` stages read from `sg_chain_specs`; null if a stage
/// is not an operator that sounds.
#[no_mangle]
pub extern "C" fn sg_chain_new(sample_rate: f64, bpm: f64, stages: u32) -> *mut ChainNode {
    let specs: &[f64] = unsafe { &*core::ptr::addr_of!(SPECS) };
    let mut out = Vec::new();
    let mut i = 0usize;
    for _ in 0..stages {
        if i + 3 > specs.len() {
            return core::ptr::null_mut();
        }
        let Some(op) = OPERATORS.get(specs[i] as usize) else { return core::ptr::null_mut() };
        let mut spec = StageSpec::new(op);
        spec.mode = match specs[i + 1] as u32 {
            1 => Mode::High,
            2 => Mode::Band,
            _ => Mode::Low,
        };
        let n = specs[i + 2] as usize;
        if i + 3 + n > specs.len() || n != spec.values.len() {
            return core::ptr::null_mut();
        }
        spec.values.copy_from_slice(&specs[i + 3..i + 3 + n]);
        out.push(spec);
        i += 3 + n;
    }
    match Chain::new(crate::chain::Grid { sample_rate, bpm, song_frame0: 0.0 }, out) {
        Ok(c) => Box::into_raw(Box::new(ChainNode { c, buf: vec![0.0; 4 * MAX_BLOCK] })),
        Err(_) => core::ptr::null_mut(),
    }
}

/// In: left at 0, right at MAX_BLOCK; out: left at 2·MAX_BLOCK, right at
/// 3·MAX_BLOCK.
///
/// # Safety
/// `node` must come from `sg_chain_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_chain_buffer(node: *mut ChainNode) -> *mut f32 {
    (*node).buf.as_mut_ptr()
}

/// # Safety
/// `node` must come from `sg_chain_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_chain_set(node: *mut ChainNode, stage: u32, param: u32, value: f64) {
    (*node).c.set(stage as usize, param as usize, value);
}

/// # Safety
/// `node` must come from `sg_chain_new`.
#[no_mangle]
pub unsafe extern "C" fn sg_chain_process(node: *mut ChainNode, frames: u32) {
    let node = &mut *node;
    let n = (frames as usize).min(MAX_BLOCK);
    let (input, output) = node.buf.split_at_mut(2 * MAX_BLOCK);
    let (in_l, in_r) = input.split_at(MAX_BLOCK);
    let (out_l, out_r) = output.split_at_mut(MAX_BLOCK);
    node.c.process([&in_l[..n], &in_r[..n]], [&mut out_l[..n], &mut out_r[..n]]);
}

/// # Safety
/// `node` must come from `sg_chain_new` and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn sg_chain_free(node: *mut ChainNode) {
    if !node.is_null() {
        drop(Box::from_raw(node));
    }
}
