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
