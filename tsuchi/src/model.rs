//! The report: what was read, from which part of the recording chain, and why a reading
//! is absent when it is. Conforms to `schema/tsuchi.yaml`.

use serde::{Deserialize, Serialize};

/// A closed interval at the declared coverage. Never collapsed to a point.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Band {
    pub lower: f64,
    pub upper: f64,
}

impl Band {
    pub fn new(a: f64, b: f64) -> Band {
        Band {
            lower: a.min(b),
            upper: a.max(b),
        }
    }
    pub fn point(v: f64, half: f64) -> Band {
        Band::new(v - half, v + half)
    }
    pub fn width(&self) -> f64 {
        self.upper - self.lower
    }
    pub fn mid(&self) -> f64 {
        0.5 * (self.lower + self.upper)
    }
    pub fn contains(&self, v: f64) -> bool {
        self.lower <= v && v <= self.upper
    }
}

/// README §1.1 of geodcat-ap-plus-consumer: stated < supplied < derived.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    Stated,
    Supplied,
    Derived,
}

/// The parts of the recording chain a reading depends on. Two readings that share a
/// part are not independent witnesses of each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChainPart {
    /// The transducer and its preamplifier.
    Microphone,
    /// The analogue-to-digital converter and its sample clock.
    Converter,
    /// Everything after the converter: edits, gain, filters, lossy encoding, resampling.
    Processing,
    /// The space between source and microphone.
    Room,
    /// Mains-powered equipment near the signal path.
    MainsSupply,
}

/// Whether a system produced a reading, and if not, why. Only `reading` carries a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// The system produced a measurement.
    Reading,
    /// The signature could be present but was not found.
    NoSignal,
    /// The signature cannot be present in this recording (e.g. one channel for a stereo test).
    PreconditionUnmet,
    /// The recording is too short, too slow or too coarse for the signature.
    BelowResolution,
}

/// How a reading compares with what a microphone recording through a converter carries.
/// This is a property of the audio, not a judgement of how it was made: every `absent`
/// and `incoherent` lists the post-processing that would also produce it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reading {
    /// The imprint is there and behaves as its physical cause does.
    Present,
    /// The imprint is not there.
    Absent,
    /// The imprint is there but does not behave as its physical cause does.
    Incoherent,
    /// Nothing can be said either way.
    Open,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measure {
    pub name: String,
    pub band: Band,
    pub unit: String,
    pub basis: Basis,
}

/// One system's result on one signature.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    pub signature: String,
    /// The signature's ancestors in the class hierarchy, nearest first.
    pub lineage: Vec<String>,
    pub system: String,
    pub outcome: Outcome,
    pub reading: Reading,
    pub measures: Vec<Measure>,
    pub chain: Vec<ChainPart>,
    /// Steps between the raw samples (depth 0) and this reading.
    pub depth: u32,
    pub detail: String,
    /// Other causes that produce the same reading, when it is `absent` or `incoherent`.
    pub also_from: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recording {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub rate_hz: f64,
    pub channels: usize,
    pub duration_s: f64,
    /// Container or codec as reported by the decoder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codec: Option<String>,
}

/// A synchronous area consistent with the hum's nominal frequency (`dct:Location`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Area {
    pub name: String,
    pub nominal_hz: f64,
    pub basis: Basis,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimStatus {
    Consistent,
    Contradicted,
    Undecided,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClaimCheck {
    pub area: String,
    pub claim_status: ClaimStatus,
    pub detail: String,
}

/// A recorded-world element the audio lacks or carries incoherently: what a recording
/// would hold and why, for whoever is making the audio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Element {
    pub signature: String,
    pub reading: Reading,
    pub recorded_world: String,
    pub cause: String,
    pub observed: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub engine: String,
    pub recording: Recording,
    pub findings: Vec<Finding>,
    /// Areas whose grid matches the hum, when the hum was read.
    pub areas: Vec<Area>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claim: Option<ClaimCheck>,
    pub elements: Vec<Element>,
    /// What the findings can and cannot support, in words.
    pub scope: String,
}
