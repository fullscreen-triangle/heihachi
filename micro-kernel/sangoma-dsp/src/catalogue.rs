//! What each operator takes: its parameters, their units, ranges, defaults
//! and resolutions, and the kind of signal it reads and writes.
//!
//! This is the one statement of those facts. The `.sgn` checker refuses a
//! value outside a range, or a resolution finer than the operator can make
//! audible, by reading this table, and the renderer takes its defaults from
//! it. The ranges of the pad's ten programs are the ranges `params_of` sweeps.

/// What flows between stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    /// Stereo samples.
    Audio,
    /// Pitch and level over time: what `follow` writes, what a MIDI clip
    /// is, and what `species` plays.
    Control,
}

impl Signal {
    pub fn name(self) -> &'static str {
        match self {
            Signal::Audio => "audio",
            Signal::Control => "control",
        }
    }
}

/// A named, numeric parameter.
#[derive(Clone, Copy, Debug)]
pub struct Param {
    pub name: &'static str,
    pub unit: &'static str,
    pub min: f64,
    pub max: f64,
    pub default: f64,
    /// The finest step the operator turns into a different sound. A value
    /// written with a finer `#floor` claims a distinction nothing makes.
    pub resolution: f64,
}

/// The positional words an operator takes, e.g. a filter's mode.
#[derive(Clone, Copy, Debug)]
pub struct Words {
    /// What the words choose, for messages: "mode", "channel".
    pub what: &'static str,
    /// The words allowed. Empty means any declared name (a species).
    pub allowed: &'static [&'static str],
    pub min: usize,
    pub max: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Operator {
    pub name: &'static str,
    pub reads: Signal,
    pub writes: Signal,
    pub words: Option<Words>,
    pub params: &'static [Param],
    /// Whether this crate renders it yet. An operator that does not is
    /// checked, but a render of a construct using it is refused.
    pub renders: bool,
    pub about: &'static str,
}

impl Operator {
    pub fn param(&self, name: &str) -> Option<&'static Param> {
        self.params.iter().find(|p| p.name == name)
    }
}

const fn p(
    name: &'static str,
    unit: &'static str,
    min: f64,
    max: f64,
    default: f64,
    resolution: f64,
) -> Param {
    Param { name, unit, min, max, default, resolution }
}

const A: Signal = Signal::Audio;
const C: Signal = Signal::Control;

pub const OPERATORS: &[Operator] = &[
    Operator {
        name: "filter",
        reads: A,
        writes: A,
        words: Some(Words { what: "mode", allowed: &["low", "high", "band"], min: 1, max: 1 }),
        params: &[
            p("cutoff", "Hz", 20.0, 20000.0, 1000.0, 1.0),
            p("q", "", 0.5, 16.0, 0.707, 0.01),
        ],
        renders: true,
        about: "state-variable filter, 12 dB/octave",
    },
    Operator {
        name: "delay",
        reads: A,
        writes: A,
        words: None,
        params: &[
            p("beats", "beats", 0.0625, 4.0, 0.75, 0.001),
            p("feedback", "", 0.0, 0.95, 0.35, 0.01),
            p("send", "", 0.0, 1.0, 1.0, 0.01),
            p("mix", "", 0.0, 1.0, 0.3, 0.01),
        ],
        renders: true,
        about: "ping-pong delay synced to the song's tempo, damped repeats",
    },
    Operator {
        name: "reverb",
        reads: A,
        writes: A,
        words: None,
        params: &[
            p("size", "", 0.7, 0.98, 0.84, 0.001),
            p("send", "", 0.0, 1.0, 1.0, 0.01),
            p("mix", "", 0.0, 1.0, 0.3, 0.01),
        ],
        renders: true,
        about: "Schroeder-Moorer room: eight combs, four allpasses",
    },
    Operator {
        name: "flanger",
        reads: A,
        writes: A,
        words: None,
        params: &[
            p("rate", "Hz", 0.05, 6.0, 0.5, 0.01),
            p("depth", "", 0.0, 1.0, 0.5, 0.01),
        ],
        renders: true,
        about: "swept short delay with feedback",
    },
    Operator {
        name: "repeat",
        reads: A,
        writes: A,
        words: None,
        params: &[
            p("beats", "beats", 0.0625, 2.0, 0.25, 0.001),
            p("gate", "", 0.15, 1.0, 1.0, 0.01),
        ],
        renders: true,
        about: "catches a slice on the beat grid and repeats it",
    },
    Operator {
        name: "slice",
        reads: A,
        writes: A,
        words: None,
        params: &[
            p("beats", "beats", 0.0625, 1.0, 0.25, 0.001),
            p("depth", "", 0.0, 1.0, 1.0, 0.01),
        ],
        renders: true,
        about: "gates the sound on the beat grid",
    },
    Operator {
        name: "crush",
        reads: A,
        writes: A,
        words: None,
        params: &[
            p("hold", "frames", 1.0, 64.0, 1.0, 0.01),
            p("bits", "bits", 2.0, 16.0, 16.0, 0.01),
        ],
        renders: true,
        about: "sample-rate and bit-depth reduction",
    },
    Operator {
        name: "ring",
        reads: A,
        writes: A,
        words: None,
        params: &[
            p("frequency", "Hz", 30.0, 3000.0, 300.0, 0.1),
            p("mix", "", 0.0, 1.0, 1.0, 0.01),
        ],
        renders: true,
        about: "ring modulation by a sine",
    },
    Operator {
        name: "drive",
        reads: A,
        writes: A,
        words: None,
        params: &[p("amount", "", 0.0, 1.0, 0.3, 0.01)],
        renders: false,
        about: "soft saturation",
    },
    Operator {
        name: "width",
        reads: A,
        writes: A,
        words: None,
        params: &[p("amount", "", 0.0, 2.0, 1.0, 0.01)],
        renders: false,
        about: "mid/side width: 0 mono, 1 unchanged, 2 twice the side",
    },
    Operator {
        name: "pitch",
        reads: A,
        writes: A,
        words: None,
        params: &[p("semitones", "st", -24.0, 24.0, 0.0, 0.01)],
        renders: false,
        about: "pitch shift without changing length",
    },
    Operator {
        name: "formant",
        reads: A,
        writes: A,
        words: Some(Words { what: "vowel", allowed: &["a", "e", "i", "o", "u"], min: 1, max: 1 }),
        params: &[p("mix", "", 0.0, 1.0, 1.0, 0.01)],
        renders: false,
        about: "vowel filter bank",
    },
    Operator {
        name: "follow",
        reads: A,
        writes: C,
        words: Some(Words {
            what: "channel",
            allowed: &["pitch", "envelope"],
            min: 1,
            max: 2,
        }),
        params: &[],
        renders: false,
        about: "reads pitch and level from audio",
    },
    Operator {
        name: "species",
        reads: C,
        writes: A,
        words: Some(Words { what: "species", allowed: &[], min: 1, max: 1 }),
        params: &[],
        renders: false,
        about: "plays a declared species from pitch and level",
    },
];

pub fn operator(name: &str) -> Option<&'static Operator> {
    OPERATORS.iter().find(|o| o.name == name)
}

/// The words of the pad's ten programs, in `PROGRAMS` order, as operators:
/// the program's operator, its X and Y parameters, and the mode word.
pub const PAD_PROGRAMS: [(&str, Option<&str>, &str, &str); 10] = [
    ("filter", Some("low"), "cutoff", "q"),
    ("filter", Some("high"), "cutoff", "q"),
    ("filter", Some("band"), "cutoff", "q"),
    ("delay", None, "beats", "feedback"),
    ("reverb", None, "size", "mix"),
    ("flanger", None, "rate", "depth"),
    ("repeat", None, "beats", "gate"),
    ("slice", None, "beats", "depth"),
    ("crush", None, "hold", "bits"),
    ("ring", None, "frequency", "mix"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pad::params_of;

    #[test]
    fn every_default_sits_inside_its_range_and_every_resolution_is_positive() {
        for o in OPERATORS {
            for q in o.params {
                assert!(q.min < q.max, "{}.{}", o.name, q.name);
                assert!(q.min <= q.default && q.default <= q.max, "{}.{}", o.name, q.name);
                assert!(q.resolution > 0.0, "{}.{}", o.name, q.name);
            }
        }
    }

    /// The pad sweeps each program's X and Y across the operator's range,
    /// so nothing the pad can play is refused by the checker.
    #[test]
    fn the_pad_never_leaves_the_catalogue() {
        let beat = 24000.0;
        for (i, (op, _, xp, yp)) in PAD_PROGRAMS.iter().enumerate() {
            let o = operator(op).unwrap();
            let (px, py) = (o.param(xp).unwrap(), o.param(yp).unwrap());
            for k in 0..=20 {
                let t = k as f64 / 20.0;
                let a = params_of(i as i32, t, 0.5, beat).a;
                let b = params_of(i as i32, 0.5, t, beat).b;
                assert!(px.min <= a && a <= px.max, "{op}.{xp} = {a}");
                assert!(py.min <= b + 1e-12 && b <= py.max + 1e-12, "{op}.{yp} = {b}");
            }
        }
    }
}
