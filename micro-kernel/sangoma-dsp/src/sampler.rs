//! A sampler: one recorded sound played at any note, several at once.
//!
//! The sound is read faster or slower (4-point Hermite) so it sounds at the
//! note asked for, as a hardware sampler does: higher notes are shorter.
//! Each voice has a linear attack, holds while its key is down (or until the
//! sound ends) and releases linearly. Notes take effect at the start of the
//! block they fall in, as the chain's `set` lines do, so a pattern rendered
//! natively and the same pattern played in the AudioWorklet give the same
//! samples.

use crate::m;

pub const MAX_VOICES: usize = 16;

#[derive(Clone, Debug)]
struct Voice {
    note: u8,
    pos: f64,
    step: f64,
    vel: f64,
    env: f64,
    /// Envelope change per frame: positive in the attack, negative in the
    /// release, zero while held.
    slope: f64,
    held: bool,
    /// Order of starting, to take the oldest voice when all are busy.
    born: u64,
}

#[derive(Clone, Debug)]
pub struct Sampler {
    data: Vec<f32>,
    frames: usize,
    /// The MIDI note the sound plays at when read at its own speed.
    pub root: f64,
    attack: f64,
    release: f64,
    voices: Vec<Voice>,
    born: u64,
    pub gain: f64,
}

/// Frames for a time in seconds, at least one.
fn frames_of(seconds: f64, sr: f64) -> f64 {
    let f = seconds * sr;
    if f < 1.0 {
        1.0
    } else {
        f
    }
}

impl Sampler {
    /// `data` is interleaved stereo at the rate `sr` the sampler runs at.
    pub fn new(sr: f64, data: Vec<f32>, root: f64, attack_s: f64, release_s: f64) -> Self {
        let frames = data.len() / 2;
        Sampler { data, frames, root, attack: frames_of(attack_s, sr), release: frames_of(release_s, sr), voices: Vec::new(), born: 0, gain: 1.0 }
    }

    /// Space for `frames` frames of sound, written later through [`data_mut`].
    pub fn with_len(sr: f64, frames: usize, root: f64, attack_s: f64, release_s: f64) -> Self {
        Self::new(sr, vec![0.0; frames * 2], root, attack_s, release_s)
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn active(&self) -> usize {
        self.voices.len()
    }

    /// Start a note. The same note already sounding is released first.
    pub fn note_on(&mut self, note: u8, vel: f64) {
        self.note_off(note);
        if self.voices.len() >= MAX_VOICES {
            if let Some((i, _)) = self.voices.iter().enumerate().min_by_key(|(_, v)| v.born) {
                self.voices.remove(i);
            }
        }
        let step = m::pow(2.0, (note as f64 - self.root) / 12.0);
        self.born += 1;
        let vel = if vel < 0.0 { 0.0 } else if vel > 1.0 { 1.0 } else { vel };
        self.voices.push(Voice { note, pos: 0.0, step, vel, env: 0.0, slope: 1.0 / self.attack, held: true, born: self.born });
    }

    /// Let go of a note: it releases from where its envelope is.
    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut().filter(|v| v.note == note && v.held) {
            v.held = false;
            v.slope = -1.0 / self.release;
        }
    }

    pub fn all_off(&mut self) {
        for v in self.voices.iter_mut().filter(|v| v.held) {
            v.held = false;
            v.slope = -1.0 / self.release;
        }
    }

    fn at(&self, i: isize, c: usize) -> f64 {
        if i < 0 || i as usize >= self.frames {
            0.0
        } else {
            self.data[2 * i as usize + c] as f64
        }
    }

    /// Write `out.len()` frames (overwriting).
    pub fn process(&mut self, out: [&mut [f32]; 2]) {
        let [l, r] = out;
        let n = l.len().min(r.len());
        for k in 0..n {
            l[k] = 0.0;
            r[k] = 0.0;
        }
        let mut vs = core::mem::take(&mut self.voices);
        for v in vs.iter_mut() {
            for k in 0..n {
                if v.pos >= self.frames as f64 {
                    v.slope = -1.0;
                    v.env = 0.0;
                    break;
                }
                // the envelope moves first, so an attack of one frame is at once full
                v.env += v.slope;
                if v.slope > 0.0 && v.env >= 1.0 {
                    v.env = 1.0;
                    v.slope = 0.0;
                } else if v.slope < 0.0 && v.env <= 0.0 {
                    v.env = 0.0;
                    break;
                }
                let i = m::floor(v.pos);
                let t = v.pos - i;
                let i = i as isize;
                let g = v.env * v.vel * self.gain;
                for (c, o) in [(0usize, &mut *l), (1usize, &mut *r)] {
                    let (y0, y1, y2, y3) = (self.at(i - 1, c), self.at(i, c), self.at(i + 1, c), self.at(i + 2, c));
                    // 4-point, 3rd-order Hermite
                    let c1 = 0.5 * (y2 - y0);
                    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
                    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
                    let y = ((c3 * t + c2) * t + c1) * t + y1;
                    o[k] += (y * g) as f32;
                }
                v.pos += v.step;
            }
        }
        vs.retain(|v| v.pos < self.frames as f64 && !(v.env <= 0.0 && v.slope < 0.0));
        self.voices = vs;
    }
}

/// A note starting or ending `frame` frames into a render.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    pub frame: u64,
    pub note: u8,
    pub vel: f64,
    pub on: bool,
}

/// Render notes through a sampler, `frames` long, in blocks of
/// [`crate::chain::BLOCK`]: a note acts at the first block starting on or
/// after it, as in the AudioWorklet.
pub fn render(s: &mut Sampler, notes: &[Note], frames: usize) -> [Vec<f32>; 2] {
    use crate::chain::BLOCK;
    let mut l = vec![0.0f32; frames];
    let mut r = vec![0.0f32; frames];
    let mut ns: Vec<Note> = notes.to_vec();
    // offs before ons at the same frame, so a repeated note restarts
    ns.sort_by(|a, b| a.frame.cmp(&b.frame).then(a.on.cmp(&b.on)));
    let mut next = 0;
    let mut at = 0;
    while at < frames {
        while next < ns.len() && ns[next].frame <= at as u64 {
            let e = ns[next];
            if e.on {
                s.note_on(e.note, e.vel);
            } else {
                s.note_off(e.note);
            }
            next += 1;
        }
        let b = (at + BLOCK).min(frames);
        s.process([&mut l[at..b], &mut r[at..b]]);
        at = b;
    }
    [l, r]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(f: f64, sr: f64, n: usize) -> Vec<f32> {
        (0..n).flat_map(|i| {
            let x = (0.5 * m::sin(m::TAU * f * i as f64 / sr)) as f32;
            [x, x]
        })
        .collect()
    }

    fn freq(x: &[f32], sr: f64) -> f64 {
        let (mut first, mut last, mut c) = (None, 0, 0);
        for i in x.len() / 4..3 * x.len() / 4 {
            if x[i - 1] < 0.0 && x[i] >= 0.0 {
                if first.is_none() {
                    first = Some(i);
                } else {
                    c += 1;
                }
                last = i;
            }
        }
        c as f64 * sr / (last - first.unwrap()) as f64
    }

    #[test]
    fn a_note_sounds_at_its_pitch() {
        let sr = 48_000.0;
        // A3 = 220 Hz recorded, root 57
        let mut s = Sampler::new(sr, sine(220.0, sr, 48_000), 57.0, 0.001, 0.05);
        let [l, _] = render(&mut s, &[Note { frame: 0, note: 69, vel: 1.0, on: true }], 20_000);
        let f = freq(&l, sr);
        assert!((f / 440.0 - 1.0).abs() < 0.002, "A4 from an A3 recording: {f}");
        let [l, _] = render(&mut Sampler::new(sr, sine(220.0, sr, 48_000), 57.0, 0.001, 0.05), &[Note { frame: 0, note: 64, vel: 1.0, on: true }], 20_000);
        let f = freq(&l, sr);
        let want = 220.0 * m::pow(2.0, 7.0 / 12.0);
        assert!((f / want - 1.0).abs() < 0.002, "E4: {f} want {want}");
    }

    #[test]
    fn notes_start_on_blocks_and_release_to_silence() {
        let sr = 48_000.0;
        let data = vec![0.5f32; 2 * 48_000];
        let mut s = Sampler::new(sr, data, 60.0, 0.0, 0.01);
        let notes = [Note { frame: 200, note: 60, vel: 1.0, on: true }, Note { frame: 1000, note: 60, vel: 1.0, on: false }];
        let [l, _] = render(&mut s, &notes, 4000);
        // the note waits for the block starting at 256
        assert!(l[..256].iter().all(|x| *x == 0.0));
        assert!(l[256] > 0.0);
        // the off acts at 1024; release 10 ms = 480 frames, then silence
        assert!((l[1023] - 0.5).abs() < 1e-6, "held at full level: {}", l[1023]);
        assert!(l[1024 + 240] > 0.2 && l[1024 + 240] < 0.3, "halfway down the release: {}", l[1024 + 240]);
        assert!(l[1024 + 481..].iter().all(|x| *x == 0.0), "silent after the release");
        assert_eq!(s.active(), 0, "the voice is gone");
    }

    #[test]
    fn chords_and_stealing() {
        let sr = 48_000.0;
        let mut s = Sampler::new(sr, vec![0.1f32; 2 * 48_000], 60.0, 0.0, 0.01);
        for n in 0..20u8 {
            s.note_on(40 + n, 1.0);
        }
        assert_eq!(s.active(), MAX_VOICES, "the oldest voices give way");
        let mut l = vec![0.0f32; 128];
        let mut r = vec![0.0f32; 128];
        s.process([&mut l, &mut r]);
        assert!((l[10] - 1.6).abs() < 1e-5, "sixteen voices sum: {}", l[10]);
    }
}
