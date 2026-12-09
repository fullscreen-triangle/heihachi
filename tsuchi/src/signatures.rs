//! The signature classes: imprints a physical cause leaves on a recording. Classes form
//! a hierarchy under `sosa:ObservableProperty`. A class inherits its parent's chain parts
//! and the post-processing that can mimic its absence; a class with no system of its own
//! is listed and not run. New classes are added here (and in `schema/tsuchi.yaml`) as
//! subclasses of the nearest class whose properties they share.

use crate::model::ChainPart;

pub struct SignatureClass {
    pub id: &'static str,
    pub parent: Option<&'static str>,
    pub label: &'static str,
    /// What a microphone recording through a converter carries, and why.
    pub recorded_world: &'static str,
    pub cause: &'static str,
    /// Parts of the chain this class adds to its parent's.
    pub chain: &'static [ChainPart],
    /// Processing that removes or flattens the imprint, added to the parent's.
    pub also_from: &'static [&'static str],
    /// Whether a system in this crate reads the class.
    pub resolved: bool,
    /// The channel kind the class is read from.
    pub channel: &'static str,
}

use ChainPart::*;

pub const CLASSES: &[SignatureClass] = &[
    SignatureClass {
        id: "imprint",
        parent: None,
        label: "Imprint",
        recorded_world: "A recording carries traces of the chain that made it and the place it was made in.",
        cause: "Every physical transducer, converter and space adds structure that is not part of the source.",
        chain: &[],
        also_from: &[],
        resolved: false,
        channel: "audio",
    },
    // ── left by the recording chain ──────────────────────────────────────────────────
    SignatureClass {
        id: "chain_imprint",
        parent: Some("imprint"),
        label: "Chain imprint",
        recorded_world: "Traces of the microphone, preamplifier and converter.",
        cause: "Thermal and electronic noise, anti-alias filtering, quantisation.",
        chain: &[Converter],
        also_from: &["lossy re-encoding", "resampling"],
        resolved: false,
        channel: "audio",
    },
    SignatureClass {
        id: "noise_floor",
        parent: Some("chain_imprint"),
        label: "Noise floor",
        recorded_world: "Between and under sounds there is a continuous floor of self-noise and room tone; \
                         a converter fed by a live microphone never outputs runs of exact zeros.",
        cause: "Microphone self-noise, preamplifier thermal noise, dither, the ambient sound of the space.",
        chain: &[Microphone],
        also_from: &["noise gate", "denoising", "editing in digital silence", "fades to zero"],
        resolved: true,
        channel: "audio",
    },
    SignatureClass {
        id: "bandwidth",
        parent: Some("chain_imprint"),
        label: "Bandwidth",
        recorded_world: "A converter at rate fs passes content up to its anti-alias filter just below fs/2, \
                         with a roll-off set by that filter and by the microphone.",
        cause: "The anti-alias filter of the converter; the microphone's high-frequency response.",
        chain: &[],
        also_from: &["low-pass of a lossy codec (e.g. about 16 kHz for MP3 at 128 kbit/s)", "upsampling from a lower rate"],
        resolved: true,
        channel: "audio",
    },
    // ── left by the environment ──────────────────────────────────────────────────────
    SignatureClass {
        id: "environment_imprint",
        parent: Some("imprint"),
        label: "Environment imprint",
        recorded_world: "Traces of the place: its power grid, its acoustics, its other sources.",
        cause: "Sources and surfaces around the microphone.",
        chain: &[Microphone],
        also_from: &["close-miking", "heavy filtering"],
        resolved: false,
        channel: "audio",
    },
    SignatureClass {
        id: "periodic_tonal",
        parent: Some("environment_imprint"),
        label: "Periodic tonal",
        recorded_world: "Steady tones from machinery, at frequencies the machinery fixes.",
        cause: "Rotating or alternating-current equipment.",
        chain: &[],
        also_from: &["notch or high-pass filtering"],
        resolved: false,
        channel: "audio",
    },
    SignatureClass {
        id: "mains_hum",
        parent: Some("periodic_tonal"),
        label: "Mains hum",
        recorded_world: "Hum at the grid frequency and its harmonics, whose frequency wanders by millihertz \
                         as load and generation shift; every harmonic wanders together, by k times the fundamental's wander.",
        cause: "Magnetic and ground-loop coupling of mains-powered equipment into the signal path; \
                transformer magnetostriction heard acoustically.",
        chain: &[MainsSupply],
        also_from: &["battery-powered equipment away from mains", "hum removal"],
        resolved: true,
        channel: "audio",
    },
    SignatureClass {
        id: "blade_passing",
        parent: Some("periodic_tonal"),
        label: "Blade passing",
        recorded_world: "Tones at blade count times shaft rate from fans, propellers and turbines; Doppler-shifted when the source moves.",
        cause: "Pressure pulses from rotating blades.",
        chain: &[],
        also_from: &[],
        resolved: false,
        channel: "audio",
    },
    SignatureClass {
        id: "tonal_doppler",
        parent: Some("blade_passing"),
        label: "Tonal Doppler",
        recorded_world: "A passing aircraft's engine tones sweep down along a curve fixed by its track, speed and the speed of sound.",
        cause: "Relative motion of a tonal source.",
        chain: &[],
        also_from: &[],
        resolved: false,
        channel: "audio",
    },
    SignatureClass {
        id: "spatial_field",
        parent: Some("environment_imprint"),
        label: "Stereo field",
        recorded_world: "Two spaced or angled microphones receive the diffuse sound of a room with coherence \
                         that falls with frequency; their channels are never sample-identical.",
        cause: "Different paths from each source and reflection to each capsule.",
        chain: &[Room],
        also_from: &["mono recording copied to two channels", "panning of mono sources"],
        resolved: true,
        channel: "audio",
    },
    SignatureClass {
        id: "reverberation",
        parent: Some("environment_imprint"),
        label: "Reverberation",
        recorded_world: "After an impulsive sound the level decays at a rate the room's volume and absorption set, \
                         the same for every impulse in that room.",
        cause: "Reflections from the room's surfaces.",
        chain: &[Room],
        also_from: &["close-miking", "dereverberation", "added artificial reverb"],
        resolved: false,
        channel: "audio",
    },
    SignatureClass {
        id: "propagated_impulse",
        parent: Some("environment_imprint"),
        label: "Propagated impulse",
        recorded_world: "A distant impulse (a start signal, a clap) arrives later than its image by distance over the speed of sound.",
        cause: "Finite speed of sound, set by air temperature.",
        chain: &[],
        also_from: &[],
        resolved: false,
        channel: "audio",
    },
    SignatureClass {
        id: "known_recording_content",
        parent: Some("environment_imprint"),
        label: "Known recording content",
        recorded_world: "Music or announcements played over a public address system are copies of a published \
                         recording; one released after the claimed date cannot be in the audio.",
        cause: "Playback of an existing recording in the space.",
        chain: &[],
        also_from: &[],
        resolved: false,
        channel: "audio",
    },
    SignatureClass {
        id: "enf_flicker",
        parent: Some("environment_imprint"),
        label: "Mains flicker",
        recorded_world: "Lights on mains flicker at twice the grid frequency; on a rolling shutter this shows as bands \
                         that move with the grid's wander, in step with the hum in the audio.",
        cause: "Alternating current through lamps and their ballasts.",
        chain: &[MainsSupply],
        also_from: &["DC or high-frequency lighting", "daylight only"],
        resolved: false,
        channel: "image",
    },
];

pub fn class(id: &str) -> Option<&'static SignatureClass> {
    CLASSES.iter().find(|c| c.id == id)
}

/// Ancestors, nearest first, excluding the class itself.
pub fn lineage(id: &str) -> Vec<&'static str> {
    let mut out = Vec::new();
    let mut cur = class(id).and_then(|c| c.parent);
    while let Some(p) = cur {
        out.push(p);
        cur = class(p).and_then(|c| c.parent);
    }
    out
}

/// The class's chain parts with every ancestor's, sorted and deduplicated.
pub fn chain(id: &str) -> Vec<ChainPart> {
    let mut v: Vec<ChainPart> = std::iter::once(id)
        .chain(lineage(id))
        .filter_map(class)
        .flat_map(|c| c.chain.iter().copied())
        .collect();
    v.sort();
    v.dedup();
    v
}

/// Processing that mimics the class's absence, nearest class first.
pub fn also_from(id: &str) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    for c in std::iter::once(id).chain(lineage(id)).filter_map(class) {
        for a in c.also_from {
            if !v.iter().any(|x| x == a) {
                v.push((*a).to_string());
            }
        }
    }
    v
}

/// The class tree as indented text, marking classes with a system.
pub fn tree() -> String {
    fn walk(id: &str, depth: usize, out: &mut String) {
        let c = class(id).expect("listed");
        out.push_str(&format!(
            "{}{} — {}{}{}\n",
            "  ".repeat(depth),
            c.id,
            c.label,
            if c.resolved { "  [read]" } else { "" },
            if c.channel != "audio" {
                format!("  ({})", c.channel)
            } else {
                String::new()
            }
        ));
        for child in CLASSES.iter().filter(|k| k.parent == Some(id)) {
            walk(child.id, depth + 1, out);
        }
    }
    let mut out = String::new();
    for root in CLASSES.iter().filter(|c| c.parent.is_none()) {
        walk(root.id, 0, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_parent_exists_and_there_are_no_cycles() {
        for c in CLASSES {
            if let Some(p) = c.parent {
                assert!(class(p).is_some(), "{} has unknown parent {p}", c.id);
            }
            assert!(lineage(c.id).len() < CLASSES.len());
        }
    }

    #[test]
    fn subclasses_inherit_chain_and_mimics() {
        let ch = chain("mains_hum");
        assert!(ch.contains(&ChainPart::MainsSupply) && ch.contains(&ChainPart::Microphone));
        let also = also_from("mains_hum");
        assert_eq!(also[0], "battery-powered equipment away from mains");
        assert!(also.iter().any(|a| a.contains("notch")));
        assert_eq!(
            lineage("tonal_doppler"),
            vec![
                "blade_passing",
                "periodic_tonal",
                "environment_imprint",
                "imprint"
            ]
        );
    }
}
