//! Margins: how far a bounce sits from each target declared on it.
//!
//! A `sangoma` construct is bound to a bounce by name: `master`, a bus id
//! (also as `<id>_bus`, singular or plural), or a track id. Each target is
//! then compared with the matching measurement, and the result is a signed
//! distance with the resolution it was measured at -- never a verdict. The
//! state says only what the floors allow: `inside`, `outside`, or
//! `unresolved` when the instrument cannot tell which side of the bound the
//! material is on (plan 10 section 9.2 of the documentary series).

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::render::Bounce;
use crate::lang::sangoma;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Margin {
    pub file: String,
    pub construct: String,
    /// The bounce the construct was bound to, as `kind:id`; empty if none.
    pub bound_to: String,
    pub target: String,
    pub channel: String,
    pub relation: String,
    pub bound: f64,
    pub value: Option<f64>,
    pub margin: Option<f64>,
    pub floor: f64,
    /// inside | outside | unresolved | unmeasured | unbound
    pub state: String,
    pub line: usize,
}

/// Target name to measurement channel. A name not here is recorded with no
/// margin: it may name a property no instrument measures yet.
pub fn channel_of(target: &str) -> Option<&'static str> {
    Some(match target {
        "integrated" | "loudness" => "loudness.integrated",
        "true_peak" => "loudness.true_peak",
        "lra" | "range" => "loudness.range",
        "short_term_max" => "loudness.short_term_max",
        "momentary_max" => "loudness.momentary_max",
        "peak" => "level.peak",
        "rms" => "level.rms",
        "crest" => "level.crest",
        "sounding" => "level.sounding",
        "correlation" => "stereo.correlation",
        "centroid" => "spectrum.centroid",
        "low_ratio" => "spectrum.low_ratio",
        _ => return None,
    })
}

fn norm(s: &str) -> String {
    s.to_ascii_lowercase().replace(['-', ' '], "_")
}

fn binds(construct: &str, b: &Bounce) -> bool {
    let c = norm(construct);
    let id = norm(&b.id);
    match b.kind.as_str() {
        "master" => c == "master",
        "bus" => {
            let stem = id.trim_end_matches('s');
            [id.clone(), format!("{id}_bus"), format!("bus_{id}"), stem.to_string(), format!("{stem}_bus")]
                .contains(&c)
        }
        _ => c == id,
    }
}

/// Every target in every `.sgn` under `dir`, measured against `bounces`.
pub fn margins(dir: &Path, bounces: &[Bounce]) -> Vec<Margin> {
    let mut out = Vec::new();
    let mut files = Vec::new();
    collect(dir, &mut files);
    files.sort();
    for path in files {
        let Ok(source) = std::fs::read_to_string(&path) else { continue };
        let Ok(prog) = sangoma::parse(&source) else { continue };
        let file = path.strip_prefix(dir).unwrap_or(&path).to_string_lossy().replace('\\', "/");
        for c in &prog.constructs {
            let bounce = bounces.iter().find(|b| binds(&c.name, b));
            for t in &c.targets {
                let channel = channel_of(&t.name);
                let measured = bounce.zip(channel).and_then(|(b, ch)| b.measurements.iter().find(|m| m.channel == ch));
                let (value, margin, floor, state) = match (bounce, channel, measured) {
                    (None, _, _) => (None, None, t.floor, "unbound"),
                    (_, None, _) | (_, _, None) => (None, None, t.floor, "unmeasured"),
                    (_, _, Some(m)) => {
                        let margin = match t.relation.as_str() {
                            ">=" | ">" => m.value - t.magnitude,
                            "<=" | "<" => t.magnitude - m.value,
                            _ => -(m.value - t.magnitude).abs(),
                        };
                        let floor = t.floor.max(m.floor);
                        let state = if margin > floor {
                            "inside"
                        } else if margin < -floor {
                            "outside"
                        } else {
                            "unresolved"
                        };
                        (Some(m.value), Some(margin), floor, state)
                    }
                };
                out.push(Margin {
                    file: file.clone(),
                    construct: c.name.clone(),
                    bound_to: bounce.map(|b| format!("{}:{}", b.kind, b.id)).unwrap_or_default(),
                    target: t.name.clone(),
                    channel: channel.unwrap_or("").to_string(),
                    relation: t.relation.clone(),
                    bound: t.magnitude,
                    value,
                    margin,
                    floor,
                    state: state.to_string(),
                    line: t.line,
                });
            }
        }
    }
    out
}

fn collect(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with('.')) {
            continue;
        }
        if p.is_dir() {
            collect(&p, out);
        } else if p.extension().and_then(|e| e.to_str()) == Some("sgn") {
            out.push(p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrations::analysis::Measurement;

    fn bounce(kind: &str, id: &str, ms: &[(&str, f64, f64)]) -> Bounce {
        Bounce {
            kind: kind.into(),
            id: id.into(),
            name: id.into(),
            file: String::new(),
            measurements: ms
                .iter()
                .map(|(c, v, f)| Measurement { channel: c.to_string(), value: *v, floor: *f, unit: String::new() })
                .collect(),
        }
    }

    #[test]
    fn each_state_is_reached_and_names_bind() {
        let dir = std::env::temp_dir().join("hk_targets_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sangoma")).unwrap();
        std::fs::write(
            dir.join("sangoma/t.sgn"),
            "floor 0.01\nconstruct master {\n target {\n  integrated >= -24.0#0.01\n  true_peak <= -1.0#0.7\n  crest >= 20.0#0.01\n  midrange >= 0.4#0.05\n }\n}\nconstruct drum_bus { target { crest >= 9.0#0.01 } }\nconstruct nowhere { target { crest >= 1.0#0.01 } }\n",
        )
        .unwrap();
        let bs = vec![
            bounce("master", "master", &[("loudness.integrated", -14.0, 1e-4), ("loudness.true_peak", -1.3, 0.688), ("level.crest", 8.0, 1e-4)]),
            bounce("bus", "drums", &[("level.crest", 12.0, 1e-4)]),
        ];
        let m = margins(&dir, &bs);
        let state = |c: &str, t: &str| m.iter().find(|x| x.construct == c && x.target == t).unwrap().state.clone();
        assert_eq!(state("master", "integrated"), "inside");
        assert_eq!(state("master", "true_peak"), "unresolved"); // 0.3 dB inside, floor 0.688
        assert_eq!(state("master", "crest"), "outside");
        assert_eq!(state("master", "midrange"), "unmeasured");
        assert_eq!(state("drum_bus", "crest"), "inside");
        assert_eq!(state("nowhere", "crest"), "unbound");
        let tp = m.iter().find(|x| x.target == "true_peak").unwrap();
        assert!((tp.margin.unwrap() - 0.3).abs() < 1e-9 && (tp.floor - 0.7).abs() < 1e-9);
    }
}
