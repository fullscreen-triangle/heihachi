//! tsuchi reads the physical imprints a recording chain and its surroundings leave in
//! audio, and reports for each whether it is present, absent or incoherent, with the
//! processing that would also explain an absence. See `README.md`.

pub mod areas;
pub mod decode;
pub mod dsp;
pub mod hum;
pub mod model;
pub mod signatures;
pub mod systems;

use crate::decode::Audio;
use crate::model::*;
use serde::{Deserialize, Serialize};

pub const SCOPE: &str =
    "Every finding here reads the same microphone and converter, so none is an \
independent witness of another. A report with every imprint present does not show the audio was \
recorded, and one with imprints absent does not show it was generated: each absence lists the \
processing that also produces it. Elements describe what a microphone recording carries; they \
compare the audio with physics, never with records of a particular place and time.";

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub hum: hum::HumConfig,
    pub floor: systems::FloorConfig,
    pub bandwidth: systems::BandwidthConfig,
    pub stereo: systems::StereoConfig,
}

pub fn analyse(
    audio: &Audio,
    name: &str,
    sha256: Option<String>,
    cfg: &Config,
    claim_area: Option<&str>,
) -> Report {
    let (hum, nominal) = systems::mains_hum(audio, &cfg.hum);
    let findings = vec![
        systems::noise_floor(audio, &cfg.floor),
        systems::bandwidth(audio, &cfg.bandwidth),
        hum,
        systems::stereo_field(audio, &cfg.stereo),
    ];
    let areas: Vec<Area> = nominal
        .map(|n| {
            areas::areas_at(n)
                .iter()
                .map(|a| Area {
                    name: (*a).into(),
                    nominal_hz: n,
                    basis: Basis::Stated,
                })
                .collect()
        })
        .unwrap_or_default();
    let claim = claim_area.map(|area| {
        let expected = areas::nominal_of(area);
        let (status, detail) = match (expected.is_empty(), nominal) {
            (true, _) => (ClaimStatus::Undecided, format!("{area} is not in the area table")),
            (false, None) => (ClaimStatus::Undecided, "no mains hum was read".into()),
            (false, Some(n)) if expected.contains(&n) => {
                (ClaimStatus::Consistent, format!("hum at {n} Hz; the grid in {area} runs at {n} Hz"))
            }
            (false, Some(n)) => (
                ClaimStatus::Contradicted,
                format!(
                    "hum at {n} Hz; the grid in {area} runs at {} Hz. The hum came from equipment on another grid, \
                     or from a later stage (playback, re-recording) made elsewhere",
                    expected.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" or ")
                ),
            ),
        };
        ClaimCheck { area: area.into(), claim_status: status, detail }
    });
    let elements = findings
        .iter()
        .filter(|f| matches!(f.reading, Reading::Absent | Reading::Incoherent))
        .filter_map(|f| {
            let c = signatures::class(&f.signature)?;
            Some(Element {
                signature: f.signature.clone(),
                reading: f.reading,
                recorded_world: c.recorded_world.into(),
                cause: c.cause.into(),
                observed: f.detail.clone(),
            })
        })
        .collect();
    Report {
        engine: format!("tsuchi {}", env!("CARGO_PKG_VERSION")),
        recording: Recording {
            name: name.into(),
            sha256,
            rate_hz: audio.rate_hz,
            channels: audio.channels.len(),
            duration_s: audio.duration_s(),
            codec: audio.codec.clone(),
        },
        findings,
        areas,
        claim,
        elements,
        scope: SCOPE.into(),
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The report as text for a terminal.
pub fn render(r: &Report) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "{}  {:.1} s, {} Hz, {} ch{}\n\n",
        r.recording.name,
        r.recording.duration_s,
        r.recording.rate_hz,
        r.recording.channels,
        r.recording
            .codec
            .as_deref()
            .map(|c| format!(", {c}"))
            .unwrap_or_default()
    ));
    for f in &r.findings {
        s.push_str(&format!(
            "{:<14} {:<11} {}\n",
            f.signature,
            format!("{:?}", f.reading).to_lowercase(),
            f.detail
        ));
        if !f.also_from.is_empty() {
            s.push_str(&format!(
                "{:<26} also from: {}\n",
                "",
                f.also_from.join("; ")
            ));
        }
    }
    if let Some(c) = &r.claim {
        s.push_str(&format!(
            "\nclaim {}: {} — {}\n",
            c.area,
            format!("{:?}", c.claim_status).to_lowercase(),
            c.detail
        ));
    }
    if !r.areas.is_empty() {
        s.push_str(&format!(
            "\nhum grid: {} Hz ({} areas in the table)\n",
            r.areas[0].nominal_hz,
            r.areas.len()
        ));
    }
    if !r.elements.is_empty() {
        s.push_str("\nrecorded-world elements absent or incoherent:\n");
        for e in &r.elements {
            s.push_str(&format!(
                "\n  {} ({:?})\n    a recording: {}\n    cause: {}\n    here: {}\n",
                e.signature, e.reading, e.recorded_world, e.cause, e.observed
            ));
        }
    }
    s.push_str(&format!("\n{}\n", r.scope));
    s
}
