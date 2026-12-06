//! Runs a pad scenario natively, for `tests/parity.mjs`.
//!
//!   cargo run --release --example scenario -- <params.f64> <input.f32> <output.f32>
//!
//! params: sample rate, bpm, song frame 0, loop length, start frame, blocks,
//! block length, then per block: context frame, program, x, y, touch (all
//! little-endian f64). input: left then right, f32. output: the same layout.

use sangoma_dsp::pad::{Grid, Pad};
use std::fs;

fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    assert_eq!(a.len(), 3, "usage: scenario <params.f64> <input.f32> <output.f32>");
    let p = f64s(&fs::read(&a[0]).expect("params"));
    let input = f32s(&fs::read(&a[1]).expect("input"));
    let (blocks, len) = (p[5] as usize, p[6] as usize);
    let total = blocks * len;
    assert_eq!(input.len(), 2 * total, "input length");
    let mut pad = Pad::new(Grid { sample_rate: p[0], bpm: p[1], song_frame0: p[2], loop_len: p[3], start_frame: p[4] });
    let (in_l, in_r) = input.split_at(total);
    let mut out_l = vec![0.0f32; total];
    let mut out_r = vec![0.0f32; total];
    for b in 0..blocks {
        let q = &p[7 + b * 5..7 + b * 5 + 5];
        let s = b * len..(b + 1) * len;
        pad.process([&in_l[s.clone()], &in_r[s.clone()]], [&mut out_l[s.clone()], &mut out_r[s]], q[0], q[1], q[2], q[3], q[4]);
    }
    let mut bytes = Vec::with_capacity(total * 8);
    for v in out_l.iter().chain(out_r.iter()) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(&a[2], bytes).expect("output");
}
