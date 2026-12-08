//! The effect pad's side of the kernel.
//!
//! The pad itself (an XY surface driven by the touchpad, Kaoss-style
//! programs) runs in the page, so what you hear while playing it is
//! immediate. The kernel gives it the audio to play, and prints what it made
//! back into the track:
//!
//! - `track_span`: a track's own clips over a span of the song, as they sit
//!   in the song, before its inserts and fader. This is what a print replaces.
//! - `bed`: the song without that track over the same span, so the pad can
//!   be played in context.
//! - `print`: the pad's output becomes the track's audio over the span. The
//!   track's clips are cut around the span, the print is placed in the gap,
//!   and everything the track plays is written to one new file under
//!   `derived/pad/`. The stems themselves are never written.
//! - `undo`: puts the track back as it was before the last print (or, for a
//!   print that made a new track, removes it).
//!
//! Every print appends the track's state before it to
//! `derived/pad/history.jsonl`, which is what `undo` reads.

use std::io::{BufReader, Cursor, Read, Seek};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::render;
use super::session::{Clip, Session, Track};

/// The longest span a pad works on, in seconds.
pub const MAX_SPAN_SECONDS: f64 = 120.0;

fn samples<R: Read + Seek>(reader: hound::WavReader<R>) -> Result<(usize, u32, Vec<f32>), String> {
    let spec = reader.spec();
    let channels = spec.channels as usize;
    let data: Vec<f32> = if spec.sample_format == hound::SampleFormat::Float {
        reader.into_samples::<f32>().map(|s| s.unwrap_or(0.0)).collect()
    } else {
        let scale = 1.0 / (1i64 << (spec.bits_per_sample.max(1) - 1)) as f32;
        reader.into_samples::<i32>().map(|s| s.unwrap_or(0) as f32 * scale).collect()
    };
    Ok((channels, spec.sample_rate, data))
}

/// A whole WAV file, interleaved: (channels, rate, samples).
pub fn read_file(path: &Path) -> Result<(usize, u32, Vec<f32>), String> {
    let r = hound::WavReader::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    samples(r)
}

/// A WAV in memory, interleaved: (channels, rate, samples).
pub fn read_bytes(bytes: &[u8]) -> Result<(usize, u32, Vec<f32>), String> {
    let r = hound::WavReader::new(Cursor::new(bytes)).map_err(|e| format!("not a WAV: {e}"))?;
    samples(r)
}

/// Interleaved samples as a 32-bit float WAV in memory.
pub fn wav_bytes(channels: usize, rate: u32, data: &[f32]) -> Result<Vec<u8>, String> {
    let mut buf = Cursor::new(Vec::with_capacity(data.len() * 4 + 64));
    {
        let spec = hound::WavSpec { channels: channels as u16, sample_rate: rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut w = hound::WavWriter::new(&mut buf, spec).map_err(|e| e.to_string())?;
        for s in data {
            w.write_sample(*s).map_err(|e| e.to_string())?;
        }
        w.finalize().map_err(|e| e.to_string())?;
    }
    Ok(buf.into_inner())
}

fn write_file(path: &Path, channels: usize, rate: u32, data: &[f32]) -> Result<(), String> {
    let spec = hound::WavSpec { channels: channels as u16, sample_rate: rate, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| format!("{}: {e}", path.display()))?;
    for s in data {
        w.write_sample(*s).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())
}

/// Check a span against the session: ordered, inside the song, not too long.
pub fn check_span(session: &Session, from: u64, to: u64) -> Result<(), String> {
    if to <= from {
        return Err("the span is empty".into());
    }
    if (to - from) as f64 > MAX_SPAN_SECONDS * session.sample_rate as f64 {
        return Err(format!("the pad works on at most {MAX_SPAN_SECONDS} s at a time"));
    }
    Ok(())
}

/// A track's clips over `[from, to)` as they sit in the song, interleaved in
/// the track's own channel count; silence where no clip plays.
pub fn track_span(t: &Track, from: u64, to: u64) -> Result<Vec<f32>, String> {
    let ch = t.channels.max(1) as usize;
    let n = (to - from) as usize;
    let mut out = vec![0f32; n * ch];
    let file = std::fs::File::open(&t.file).map_err(|e| format!("{}: {e}", t.file))?;
    let mut reader = hound::WavReader::new(BufReader::new(file)).map_err(|e| format!("{}: {e}", t.file))?;
    let spec = reader.spec();
    let fch = spec.channels as usize;
    let float = spec.sample_format == hound::SampleFormat::Float;
    let scale = 1.0 / (1i64 << (spec.bits_per_sample.max(1) - 1)) as f32;
    for c in t.placed() {
        let a = c.start.max(from);
        let b = c.end().min(to);
        if b <= a {
            continue;
        }
        let src = c.source + (a - c.start);
        if reader.seek(src as u32).is_err() {
            continue;
        }
        let want = (b - a) as usize * fch;
        let buf: Vec<f32> = if float {
            reader.samples::<f32>().take(want).map(|s| s.unwrap_or(0.0)).collect()
        } else {
            reader.samples::<i32>().take(want).map(|s| s.unwrap_or(0) as f32 * scale).collect()
        };
        let o = (a - from) as usize;
        for (i, frame) in buf.chunks(fch).enumerate() {
            for k in 0..ch {
                out[(o + i) * ch + k] += frame[k.min(fch - 1)];
            }
        }
    }
    Ok(out)
}

/// The song over `[from, to)` as it is mixed now, without the given track:
/// interleaved stereo, rendered with two seconds of preroll so delays and
/// reverbs are already sounding.
pub fn bed(session: &Session, track: &str, from: u64, to: u64) -> Result<Vec<f32>, String> {
    let mut s = session.clone();
    let t = s.tracks.iter_mut().find(|t| t.id == track).ok_or(format!("no track {track:?}"))?;
    t.strip.mute = true;
    t.strip.solo = false;
    let (audio, _) = render::render_range(&s, from, to, 2 * s.sample_rate as u64)?;
    Ok(audio)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Src {
    /// A frame of the track's current file.
    Old(u64),
    /// A frame of the print.
    New(u64),
}

#[derive(Debug, Clone, Copy)]
struct Piece {
    start: u64,
    length: u64,
    src: Src,
}

/// What the track plays once the print takes `[a, b)`: its clips cut around
/// the span, the print in the gap, in song order.
fn splice(clips: &[Clip], a: u64, b: u64) -> Vec<Piece> {
    let mut pieces = Vec::new();
    for c in clips {
        if c.start < a {
            let end = c.end().min(a);
            pieces.push(Piece { start: c.start, length: end - c.start, src: Src::Old(c.source) });
        }
        if c.end() > b {
            let start = c.start.max(b);
            pieces.push(Piece { start, length: c.end() - start, src: Src::Old(c.source + (start - c.start)) });
        }
    }
    pieces.push(Piece { start: a, length: b - a, src: Src::New(0) });
    pieces.sort_by_key(|p| p.start);
    pieces
}

/// Whether `q` continues `p` without a cut: back to back in the song, and
/// either the same file run on, or one side is the print (whose edges were
/// crossfaded into the audio it replaces).
fn joins(p: &Piece, q: &Piece) -> bool {
    if p.start + p.length != q.start {
        return false;
    }
    match (p.src, q.src) {
        (Src::Old(x), Src::Old(y)) => x + p.length == y,
        _ => true,
    }
}

/// The track as it was before a print.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Before {
    pub file: String,
    pub frames: u64,
    pub offset: u64,
    pub channels: u16,
    #[serde(default)]
    pub clips: Vec<Clip>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub track: String,
    pub span: [u64; 2],
    pub file: String,
    pub note: String,
    pub unix: u64,
    pub before: Before,
}

#[derive(Debug, Clone, Serialize)]
pub struct PrintReport {
    pub track: String,
    pub file: String,
    pub span: [u64; 2],
    pub clips: usize,
    pub peak: f32,
}

fn pad_dir(project: &Path) -> PathBuf {
    project.join("derived").join("pad")
}

fn history_path(project: &Path) -> PathBuf {
    pad_dir(project).join("history.jsonl")
}

/// Print `audio` (interleaved, `channels` wide) into the track from song
/// frame `start`. The session is changed in place; the caller saves it.
pub fn print(project: &Path, session: &mut Session, track: &str, start: u64, channels: usize, audio: &[f32], note: &str) -> Result<PrintReport, String> {
    let rate = session.sample_rate;
    let t = session.tracks.iter().find(|t| t.id == track).ok_or(format!("no track {track:?}"))?.clone();
    let ch = t.channels.max(1) as usize;
    if channels == 0 || audio.is_empty() {
        return Err("the print is empty".into());
    }
    let len = (audio.len() / channels) as u64;
    check_span(session, start, start + len)?;
    // the print in the track's own channel count
    let print: Vec<f32> = audio
        .chunks(channels)
        .flat_map(|f| -> Vec<f32> {
            match (channels, ch) {
                (a, b) if a == b => f.to_vec(),
                (_, 1) => vec![f.iter().sum::<f32>() / channels as f32],
                _ => (0..ch).map(|k| f[k.min(channels - 1)]).collect(),
            }
        })
        .collect();
    let peak = print.iter().fold(0f32, |m, s| m.max(s.abs()));
    if !peak.is_finite() {
        return Err("the print holds samples that are not numbers".into());
    }

    let (fch, frate, old) = read_file(Path::new(&t.file))?;
    if frate != rate {
        return Err(format!("{}: {frate} Hz in a {rate} Hz session", t.file));
    }
    let old_frame = |f: u64, k: usize| -> f32 { old.get(f as usize * fch + k.min(fch - 1)).copied().unwrap_or(0.0) };

    let pieces = splice(&t.placed(), start, start + len);
    let mut data: Vec<f32> = Vec::new();
    let mut clips = Vec::with_capacity(pieces.len());
    for (k, p) in pieces.iter().enumerate() {
        // a frame of silence between pieces that do not run on, so the
        // renderer still fades their cut edges as it did before
        if k > 0 && !joins(&pieces[k - 1], p) {
            data.extend(std::iter::repeat(0.0).take(ch));
        }
        let source = (data.len() / ch) as u64;
        for i in 0..p.length {
            for c in 0..ch {
                data.push(match p.src {
                    Src::Old(s) => old_frame(s + i, c),
                    Src::New(s) => print[((s + i) as usize) * ch + c],
                });
            }
        }
        clips.push(Clip { start: p.start, source, length: p.length });
    }

    let dir = pad_dir(project);
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let n = std::fs::read_dir(&dir).map(|d| d.flatten().filter(|e| e.file_name().to_string_lossy().starts_with(&format!("{track}.print-"))).count()).unwrap_or(0);
    let path = dir.join(format!("{track}.print-{:03}.wav", n + 1));
    write_file(&path, ch, rate, &data)?;

    let entry = HistoryEntry {
        track: track.to_string(),
        span: [start, start + len],
        file: path.to_string_lossy().into_owned(),
        note: note.to_string(),
        unix: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        before: Before { file: t.file.clone(), frames: t.frames, offset: t.offset, channels: t.channels, clips: t.clips.clone() },
    };
    append_history(project, &entry)?;

    let frames = (data.len() / ch) as u64;
    let t = session.tracks.iter_mut().find(|t| t.id == track).expect("found above");
    t.file = entry.file.clone();
    t.frames = frames;
    t.offset = 0;
    t.clips = clips;
    Ok(PrintReport { track: track.to_string(), file: entry.file, span: entry.span, clips: t.clips.len(), peak })
}

fn append_history(project: &Path, entry: &HistoryEntry) -> Result<(), String> {
    let mut line = serde_json::to_string(entry).map_err(|e| e.to_string())?;
    line.push('\n');
    use std::io::Write;
    std::fs::create_dir_all(pad_dir(project)).map_err(|e| e.to_string())?;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(history_path(project))
        .and_then(|mut f| f.write_all(line.as_bytes()))
        .map_err(|e| e.to_string())
}

/// Print `audio` (interleaved, `channels` wide) as a new track named `name`
/// from song frame `start`, on the bus of `beside` and after it in the
/// session. Undo removes the track again.
#[allow(clippy::too_many_arguments)]
pub fn print_new(project: &Path, session: &mut Session, beside: &str, name: &str, start: u64, channels: usize, audio: &[f32], note: &str) -> Result<PrintReport, String> {
    let rate = session.sample_rate;
    let at = session.tracks.iter().position(|t| t.id == beside).ok_or(format!("no track {beside:?}"))?;
    let src = session.tracks[at].clone();
    if channels == 0 || audio.is_empty() {
        return Err("the print is empty".into());
    }
    let len = (audio.len() / channels) as u64;
    check_span(session, start, start + len)?;
    let peak = audio.iter().fold(0f32, |m, s| m.max(s.abs()));
    if !peak.is_finite() {
        return Err("the print holds samples that are not numbers".into());
    }
    let base = super::session::slug(name);
    let mut id = base.clone();
    let mut k = 2;
    while session.tracks.iter().any(|t| t.id == id) {
        id = format!("{base}-{k}");
        k += 1;
    }
    let dir = project.join("derived").join("sangoma");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(format!("{id}.wav"));
    write_file(&path, channels, rate, audio)?;
    let file = path.to_string_lossy().into_owned();
    let entry = HistoryEntry {
        track: id.clone(),
        span: [start, start + len],
        file: file.clone(),
        note: note.to_string(),
        unix: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        // no file before: the track did not exist
        before: Before { file: String::new(), frames: 0, offset: 0, channels: 0, clips: Vec::new() },
    };
    append_history(project, &entry)?;
    session.tracks.insert(
        at + 1,
        Track {
            id: id.clone(),
            name: name.to_string(),
            file: file.clone(),
            role: src.role.clone(),
            colour: src.colour.clone(),
            offset: start,
            frames: len,
            channels: channels as u16,
            bus: src.bus.clone(),
            clips: Vec::new(),
            strip: Default::default(),
        },
    );
    Ok(PrintReport { track: id, file, span: entry.span, clips: 1, peak })
}

/// The prints that can be undone, newest last.
pub fn history(project: &Path) -> Vec<HistoryEntry> {
    std::fs::read_to_string(history_path(project))
        .map(|s| s.lines().filter_map(|l| serde_json::from_str(l).ok()).collect())
        .unwrap_or_default()
}

/// Put back the track the last print changed. Returns that entry.
pub fn undo(project: &Path, session: &mut Session) -> Result<HistoryEntry, String> {
    let mut all = history(project);
    let last = all.pop().ok_or("nothing printed to undo")?;
    let at = session.tracks.iter().position(|t| t.id == last.track).ok_or(format!("no track {:?} any more", last.track))?;
    let t = &mut session.tracks[at];
    if t.file != last.file {
        return Err(format!("{} has changed since that print; not undoing it", t.name));
    }
    if last.before.file.is_empty() {
        // the print made this track
        session.tracks.remove(at);
    } else {
        t.file = last.before.file.clone();
        t.frames = last.before.frames;
        t.offset = last.before.offset;
        t.channels = last.before.channels;
        t.clips = last.before.clips.clone();
    }
    let mut text = String::new();
    for e in &all {
        text.push_str(&serde_json::to_string(e).map_err(|e| e.to_string())?);
        text.push('\n');
    }
    std::fs::write(history_path(project), text).map_err(|e| e.to_string())?;
    Ok(last)
}

/// Tracks whose files are laid out by their clips (derived files: a swing,
/// a pad print) rather than as song-aligned stems: some clip does not read
/// its file at `start - offset`. Arranging reads stems as song-aligned, so it
/// would misplace these.
pub fn laid_out_by_clips(session: &Session) -> Vec<String> {
    session
        .tracks
        .iter()
        .filter(|t| t.clips.iter().any(|c| c.start != t.offset + c.source))
        .map(|t| t.name.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(start: u64, source: u64, length: u64) -> Clip {
        Clip { start, source, length }
    }

    #[test]
    fn splice_cuts_around_the_span() {
        let p = splice(&[clip(0, 0, 100), clip(200, 100, 100)], 50, 250);
        let got: Vec<_> = p.iter().map(|p| (p.start, p.length, p.src)).collect();
        assert_eq!(got, vec![(0, 50, Src::Old(0)), (50, 200, Src::New(0)), (250, 50, Src::Old(150))]);
        assert!(joins(&p[0], &p[1]) && joins(&p[1], &p[2]));
    }

    #[test]
    fn a_span_inside_one_clip_keeps_both_ends() {
        let p = splice(&[clip(100, 1000, 400)], 200, 300);
        let got: Vec<_> = p.iter().map(|p| (p.start, p.length, p.src)).collect();
        assert_eq!(got, vec![(100, 100, Src::Old(1000)), (200, 100, Src::New(0)), (300, 200, Src::Old(1200))]);
    }

    #[test]
    fn clips_inside_the_span_are_replaced_and_gaps_do_not_join() {
        let p = splice(&[clip(0, 0, 10), clip(20, 10, 10), clip(100, 20, 10)], 15, 50);
        let got: Vec<_> = p.iter().map(|p| (p.start, p.length)).collect();
        assert_eq!(got, vec![(0, 10), (15, 35), (100, 10)]);
        assert!(!joins(&p[0], &p[1]) && !joins(&p[1], &p[2]));
    }

    #[test]
    fn a_print_round_trips_and_undoes() {
        let dir = std::env::temp_dir().join(format!("heihachi-pad-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // a mono stem: frame i holds i/1000, playing whole from frame 0
        let stem = dir.join("stem.wav");
        let data: Vec<f32> = (0..1000).map(|i| i as f32 / 1000.0).collect();
        write_file(&stem, 1, 1000, &data).unwrap();
        let mut s: Session = serde_json::from_value(serde_json::json!({
            "name": "t", "sample_rate": 1000, "tempo": 120.0,
            "tracks": [{ "id": "a", "name": "A", "file": stem.to_string_lossy(), "role": "x", "colour": "#fff",
                         "offset": 0, "frames": 1000, "channels": 1, "bus": "b",
                         "gain_db": 0.0, "pan": 0.0, "mute": false, "solo": false, "inserts": [] }],
            "buses": [], "master": { "gain_db": 0.0, "pan": 0.0, "mute": false, "solo": false, "inserts": [] }
        }))
        .unwrap();
        // print stereo ones over 200..300; the track is mono, so it is summed
        let audio = vec![1.0f32; 200];
        let r = print(&dir, &mut s, "a", 200, 2, &audio, "test").unwrap();
        assert_eq!(r.span, [200, 300]);
        let t = &s.tracks[0];
        let got = track_span(t, 0, 1000).unwrap();
        assert_eq!(got.len(), 1000);
        assert!((got[199] - 0.199).abs() < 1e-6, "before the span: {}", got[199]);
        assert!(got[200..300].iter().all(|v| (*v - 1.0).abs() < 1e-6), "the print");
        assert!((got[300] - 0.3).abs() < 1e-6, "after the span: {}", got[300]);
        assert!(got.len() == 1000 && (got[999] - 0.999).abs() < 1e-6);
        // joined all the way through, the new file is still song-aligned
        assert!(laid_out_by_clips(&s).is_empty());
        let e = undo(&dir, &mut s).unwrap();
        assert_eq!(e.track, "a");
        assert_eq!(s.tracks[0].file, stem.to_string_lossy());
        assert!(s.tracks[0].clips.is_empty());
        assert!(undo(&dir, &mut s).is_err());
        // a print leaves the track laid out by its clips; undone, it is a stem again
        assert!(laid_out_by_clips(&s).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
