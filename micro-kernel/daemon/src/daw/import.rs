//! Building a session from a folder of stems.
//!
//! Stems exported from a DAW are usually trimmed to where they sound, so
//! placing them all at zero does not rebuild the song. Most DAWs stamp each
//! export with its position in the original session, in the Broadcast Wave
//! `bext` chunk's `TimeReference` (samples since midnight). Cubase writes
//! that chunk *after* the audio data, so the whole RIFF list is walked
//! rather than stopping at `data`. Stems are then placed relative to the
//! earliest reference among them.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::Serialize;

use super::session::{slug, Bus, Reference, Session, Strip, Track};

#[derive(Debug, Clone, Serialize)]
pub struct WavInfo {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits: u16,
    pub float: bool,
    pub frames: u64,
    /// `bext` TimeReference, when present.
    pub time_reference: Option<u64>,
}

/// Read a WAV's format, length and BWF time reference without decoding it.
pub fn wav_info(path: &Path) -> Result<WavInfo, String> {
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let size = f.metadata().map_err(|e| e.to_string())?.len();
    let mut head = [0u8; 12];
    f.read_exact(&mut head).map_err(|e| e.to_string())?;
    if &head[0..4] != b"RIFF" || &head[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let (mut rate, mut channels, mut bits, mut format, mut data) = (0u32, 0u16, 0u16, 0u16, None);
    let mut time_reference = None;
    let mut pos = 12u64;
    while pos + 8 <= size {
        f.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let mut h = [0u8; 8];
        if f.read_exact(&mut h).is_err() {
            break;
        }
        let len = u32::from_le_bytes([h[4], h[5], h[6], h[7]]) as u64;
        match &h[0..4] {
            b"fmt " => {
                let mut b = vec![0u8; len.min(40) as usize];
                f.read_exact(&mut b).map_err(|e| e.to_string())?;
                format = u16::from_le_bytes([b[0], b[1]]);
                channels = u16::from_le_bytes([b[2], b[3]]);
                rate = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                bits = u16::from_le_bytes([b[14], b[15]]);
                if format == 0xFFFE && b.len() >= 26 {
                    // WAVE_FORMAT_EXTENSIBLE: the real format is the GUID's first word
                    format = u16::from_le_bytes([b[24], b[25]]);
                }
            }
            b"data" => data = Some(len),
            b"bext" if len >= 346 => {
                let mut b = vec![0u8; 346];
                f.read_exact(&mut b).map_err(|e| e.to_string())?;
                let lo = u32::from_le_bytes([b[338], b[339], b[340], b[341]]) as u64;
                let hi = u32::from_le_bytes([b[342], b[343], b[344], b[345]]) as u64;
                time_reference = Some(lo | (hi << 32));
            }
            _ => {}
        }
        pos += 8 + len + (len & 1);
    }
    let data = data.ok_or("no data chunk")?;
    if channels == 0 || bits == 0 || rate == 0 {
        return Err("no usable fmt chunk".into());
    }
    let frames = data / (channels as u64 * (bits as u64 / 8).max(1));
    Ok(WavInfo { sample_rate: rate, channels, bits, float: format == 3, frames, time_reference })
}

/// Roles, in mixer order, each with the words that suggest it and a colour.
/// Matched against the stem's name; the first role that matches wins.
const ROLES: &[(&str, &[&str], &str)] = &[
    ("send", &["SEND FX", "REVerence"], "#707070"),
    ("drums", &["DRUM", "Drum", "Kick", "Snare", "Hi Hat", "Ride", "Crash", "Shaker", "Djembe", "Perc", "Clap"], "#e05a3c"),
    ("bass", &["Bass", "BASS", "HOOK", "Sub"], "#3060d0"),
    ("fx", &["SFX", "Swoo", "Impact", "sweep", "Noise", "Riser"], "#d0a030"),
    ("voice", &["voice", "Voice", "Vox", "VOX", "ahhh", "Duuh", "breath", "Vocal"], "#c05090"),
    ("pad", &["PAD", "Pad", "Atmo", "Drone"], "#70b050"),
    ("synth", &["Synth", "Lead", "Stab", "saw", "Flute", "Keys", "Piano"], "#40a0c0"),
];

pub fn role_of(name: &str) -> (&'static str, &'static str) {
    for (role, words, colour) in ROLES {
        if words.iter().any(|w| name.contains(w)) {
            return (role, colour);
        }
    }
    ("other", "#909090")
}

fn bus_order(role: &str) -> usize {
    ["drums", "bass", "synth", "pad", "voice", "fx", "send", "other"]
        .iter()
        .position(|r| *r == role)
        .unwrap_or(99)
}

fn common_prefix(names: &[String]) -> String {
    let Some(first) = names.first() else { return String::new() };
    let mut len = first.len();
    for n in names {
        len = len.min(
            first
                .char_indices()
                .zip(n.chars())
                .take_while(|((_, a), b)| a == b)
                .last()
                .map(|((i, c), _)| i + c.len_utf8())
                .unwrap_or(0),
        );
    }
    // cut back to the last separator, so a shared first letter of a word is kept
    let prefix = &first[..len];
    match prefix.rfind(['_', ' ', '-']) {
        Some(i) => prefix[..=i].to_string(),
        None => String::new(),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportReport {
    pub imported: usize,
    pub skipped: Vec<(String, String)>,
    pub sample_rate: u32,
    pub positioned_by_bext: usize,
}

/// Build a session from every WAV in `dir`, skipping files whose names
/// contain any of `exclude`. The first file whose name contains `reference`
/// becomes the session's reference (the finished record) instead of a track;
/// it starts at the session origin, which is where a DAW's stem export puts
/// the song's first sample.
pub fn import_folder(
    dir: &Path,
    name: &str,
    tempo: f64,
    exclude: &[String],
    reference: Option<&str>,
) -> Result<(Session, ImportReport), String> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("wav"))
                == Some(true)
        })
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            !exclude.iter().any(|x| !x.is_empty() && n.contains(x.as_str()))
        })
        .collect();
    files.sort();

    let mut skipped = Vec::new();
    let mut infos = Vec::new();
    let mut reference_file = None;
    if let Some(r) = reference.filter(|r| !r.trim().is_empty()) {
        if let Some(i) = files.iter().position(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains(r))) {
            reference_file = Some(files.remove(i));
        }
    }
    for f in files {
        match wav_info(&f) {
            Ok(i) => infos.push((f, i)),
            Err(e) => skipped.push((f.display().to_string(), e)),
        }
    }
    if infos.is_empty() {
        return Err(format!("no readable WAV files in {}", dir.display()));
    }

    // The session runs at the rate most stems share; others are skipped with
    // the reason, because nothing here resamples.
    let mut rates: BTreeMap<u32, usize> = BTreeMap::new();
    for (_, i) in &infos {
        *rates.entry(i.sample_rate).or_default() += 1;
    }
    let rate = rates.iter().max_by_key(|(_, n)| **n).map(|(r, _)| *r).unwrap();
    let t0 = infos
        .iter()
        .filter(|(_, i)| i.sample_rate == rate)
        .filter_map(|(_, i)| i.time_reference)
        .min();

    let stems: Vec<String> = infos
        .iter()
        .map(|(p, _)| p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string())
        .collect();
    let prefix = if stems.len() > 1 { common_prefix(&stems) } else { String::new() };

    let mut tracks = Vec::new();
    let mut positioned = 0;
    for ((path, info), stem) in infos.into_iter().zip(stems) {
        if info.sample_rate != rate {
            skipped.push((
                path.display().to_string(),
                format!("{} Hz; the session runs at {rate} Hz and nothing here resamples", info.sample_rate),
            ));
            continue;
        }
        if info.channels > 2 {
            skipped.push((path.display().to_string(), format!("{} channels; only mono and stereo mix", info.channels)));
            continue;
        }
        let mut display = stem.strip_prefix(prefix.as_str()).unwrap_or(&stem).to_string();
        if let Some(rest) = display.strip_prefix("Stems_") {
            display = rest.to_string();
        }
        let display = display.trim().to_string();
        let (role, colour) = role_of(&display);
        let offset = match (info.time_reference, t0) {
            (Some(t), Some(t0)) => {
                positioned += 1;
                t - t0
            }
            _ => 0,
        };
        tracks.push(Track {
            id: String::new(),
            name: display,
            file: path.display().to_string(),
            role: role.to_string(),
            colour: colour.to_string(),
            offset,
            frames: info.frames,
            channels: info.channels,
            bus: role.to_string(),
            clips: Vec::new(),
            strip: Strip::default(),
        });
    }
    tracks.sort_by(|a, b| {
        (bus_order(&a.role), a.offset, a.name.to_lowercase())
            .cmp(&(bus_order(&b.role), b.offset, b.name.to_lowercase()))
    });
    let mut seen = std::collections::HashSet::new();
    for t in &mut tracks {
        let base = slug(&t.name);
        let mut id = base.clone();
        let mut n = 2;
        while !seen.insert(id.clone()) {
            id = format!("{base}-{n}");
            n += 1;
        }
        t.id = id;
    }

    let mut buses: Vec<Bus> = Vec::new();
    for t in &tracks {
        if !buses.iter().any(|b| b.id == t.bus) {
            buses.push(Bus {
                id: t.bus.clone(),
                name: t.bus.clone(),
                colour: t.colour.clone(),
                strip: Strip::default(),
            });
        }
    }

    let reference = match reference_file {
        Some(path) => match wav_info(&path) {
            Ok(i) => Some(Reference {
                name: path.file_stem().and_then(|s| s.to_str()).unwrap_or("reference").to_string(),
                file: path.display().to_string(),
                offset: 0,
                frames: i.frames,
                channels: i.channels,
                sample_rate: i.sample_rate,
            }),
            Err(e) => {
                skipped.push((path.display().to_string(), format!("reference: {e}")));
                None
            }
        },
        None => None,
    };

    let report = ImportReport {
        imported: tracks.len(),
        skipped,
        sample_rate: rate,
        positioned_by_bext: positioned,
    };
    Ok((
        Session {
            name: name.to_string(),
            sample_rate: rate,
            tempo,
            tracks,
            buses,
            master: Strip::default(),
            tail_seconds: 4.0,
            reference,
            sections: Vec::new(),
            key: None,
            loop_bars: None,
        },
        report,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_prefix_is_cut_at_a_separator() {
        let names = vec!["NL_SF_Remix_Sub Bass".to_string(), "NL_SF_Remix_Snare".to_string()];
        assert_eq!(common_prefix(&names), "NL_SF_Remix_");
    }

    #[test]
    fn a_bext_time_reference_after_the_data_is_found() {
        let dir = std::env::temp_dir().join("hk_import_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("late_bext.wav");
        // RIFF / fmt / data (4 frames, mono 16-bit) / bext with TimeReference 912414
        let mut b = Vec::new();
        let fmt = [1u16.to_le_bytes(), 1u16.to_le_bytes()].concat();
        let mut fmtc = fmt.clone();
        fmtc.extend(44100u32.to_le_bytes());
        fmtc.extend((44100u32 * 2).to_le_bytes());
        fmtc.extend(2u16.to_le_bytes());
        fmtc.extend(16u16.to_le_bytes());
        let mut bext = vec![0u8; 602];
        bext[338..342].copy_from_slice(&912414u32.to_le_bytes());
        let mut body = Vec::new();
        body.extend(b"WAVE");
        body.extend(b"fmt ");
        body.extend((fmtc.len() as u32).to_le_bytes());
        body.extend(&fmtc);
        body.extend(b"data");
        body.extend(8u32.to_le_bytes());
        body.extend([0u8; 8]);
        body.extend(b"bext");
        body.extend((bext.len() as u32).to_le_bytes());
        body.extend(&bext);
        b.extend(b"RIFF");
        b.extend((body.len() as u32).to_le_bytes());
        b.extend(body);
        std::fs::write(&p, b).unwrap();
        let i = wav_info(&p).unwrap();
        assert_eq!(i.frames, 4);
        assert_eq!(i.time_reference, Some(912414));
        let _ = std::fs::remove_file(&p);
    }
}
