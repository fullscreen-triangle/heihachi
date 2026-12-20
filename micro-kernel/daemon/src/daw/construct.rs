//! Sangoma constructs made into sound, and pad takes made into constructs.
//!
//! A construct `from track(id) bars A to B` renders the track's own clips
//! over those bars (as the pad hears them: before the track's inserts and
//! fader) through its stages, with its `set` lines as changes. The result is
//! printed like a pad take: into the track (or the `into` track) over the
//! span, crossfaded for 5 ms at each edge, or as a new track (`into new`).
//! `undo` on the pad takes either back.
//!
//! A take from the pad is written as such a construct, one `set` line per
//! change, into `sangoma/takes/`, and the print is a render of that file:
//! the file is what is kept, and what it says is what the track holds.

use std::path::{Path, PathBuf};

use sangoma_dsp::catalogue::{operator, ON};
use sangoma_dsp::chain::{self, ChainError, Event, Grid, StageSpec};
use sangoma_dsp::ops::Mode;
use sangoma_dsp::take::{self, written, Move};

use super::pad::{self, PrintReport};
use super::session::{Session, Track};
use crate::lang::sangoma::{Construct, Input, Output};

/// Seconds of crossfade at each edge of a print, as the pad has always
/// printed.
pub const PUNCH: f64 = 0.005;

/// The frames `bars A to B` covers: the start of bar A to the end of bar B.
pub fn span_of(session: &Session, (a, b): (f64, f64)) -> (u64, u64) {
    let bf = session.bar_frames();
    (((a - 1.0) * bf).round().max(0.0) as u64, (b * bf).round().max(0.0) as u64)
}

fn mode_of(word: Option<&String>) -> Mode {
    match word.map(String::as_str) {
        Some("high") => Mode::High,
        Some("band") => Mode::Band,
        _ => Mode::Low,
    }
}

/// The construct's audio over its bars, before the punch: interleaved
/// stereo, and the song frame it starts at.
pub fn render(session: &Session, c: &Construct) -> Result<(Vec<f32>, u64), String> {
    let id = match &c.input {
        Some(Input::Track(id)) => id,
        Some(Input::Midi(_)) => return Err(format!("`{}` starts from a midi clip, which needs `species`; that does not render yet", c.name)),
        None => return Err(format!("`{}` takes no input: write `from track(id)` to render it", c.name)),
    };
    let bars = c.bars.ok_or(format!("say which bars `{}` renders: bars A to B", c.name))?;
    let (a, b) = span_of(session, bars);
    pad::check_span(session, a, b)?;
    let t = session.tracks.iter().find(|t| &t.id == id).ok_or(format!("`{}` reads track {id:?}, which this session does not have", c.name))?;

    let (specs, lines) = stages_of(c)?;

    // the set lines, in song order; one before the span holds from its start
    let bf = session.bar_frames();
    let mut sets: Vec<(i64, Event)> = Vec::new();
    for (bar, e) in lines {
        let at = ((bar - 1.0) * bf).round() as i64 - a as i64;
        sets.push((at, e));
    }
    sets.sort_by_key(|(at, _)| *at);
    let len = (b - a) as i64;
    let events: Vec<Event> = sets
        .into_iter()
        .filter(|(at, _)| *at < len)
        .map(|(at, e)| Event { frame: at.max(0) as u64, ..e })
        .collect();

    // the track's own clips, as stereo
    let src = stereo_span(t, a, b)?;
    let left: Vec<f32> = src.iter().step_by(2).copied().collect();
    let right: Vec<f32> = src.iter().skip(1).step_by(2).copied().collect();

    let grid = Grid { sample_rate: session.sample_rate as f64, bpm: session.tempo, song_frame0: a as f64 };
    let [l, r] = chain::render(grid, specs, &events, [&left, &right]).map_err(|e| match e {
        ChainError::Unrendered(op) => format!("{op} does not make sound yet; `{}` cannot be rendered until it does", c.name),
    })?;
    let audio = l.iter().zip(&r).flat_map(|(x, y)| [*x, *y]).collect();
    Ok((audio, a))
}

/// A construct's operator stages as the chain takes them, and its `set`
/// lines as events at their bars (1-based; the event's `frame` is 0).
pub fn stages_of(c: &Construct) -> Result<(Vec<StageSpec>, Vec<(f64, Event)>), String> {
    let mut specs = Vec::new();
    let mut index = Vec::new();
    for s in &c.stages {
        let Some(call) = &s.op else { continue };
        let op = operator(&call.name).ok_or(format!("there is no operator `{}`", call.name))?;
        let mut spec = StageSpec::new(op);
        spec.mode = mode_of(call.words.first());
        for arg in &call.args {
            let k = op.index(&arg.name).ok_or(format!("{} has no parameter `{}`", op.name, arg.name))?;
            spec.values[k] = arg.value;
        }
        index.push((s.name.as_str(), op));
        specs.push(spec);
    }
    if specs.is_empty() {
        return Err(format!("`{}` has no operator to render: write stage x := op(...)", c.name));
    }
    let mut lines = Vec::new();
    for s in &c.sets {
        let Some(si) = index.iter().position(|(n, _)| *n == s.stage) else { continue };
        let Some(param) = index[si].1.index(&s.param) else { continue };
        lines.push((s.bar, Event { frame: 0, stage: si, param, value: s.value }));
    }
    Ok((specs, lines))
}

/// The stages an instrument plays through: the first construct of a Sangoma
/// file in the project (`sangoma/stab.sgn`). Its `set` lines are not used;
/// an instrument's sound changes with its notes, not with bars.
pub fn file_stages(dir: &Path, file: &str) -> Result<(String, Vec<StageSpec>), String> {
    let rel = Path::new(file);
    if rel.is_absolute() || rel.components().any(|c| matches!(c, std::path::Component::ParentDir)) || !file.ends_with(".sgn") {
        return Err(format!("{file:?}: name a .sgn file inside the project, e.g. sangoma/stab.sgn"));
    }
    let source = std::fs::read_to_string(dir.join(rel)).map_err(|_| format!("there is no {file} in this project"))?;
    let program = crate::lang::sangoma::parse(&source).map_err(|d| format!("{file}: {}", d.message))?;
    let c = program.constructs.first().ok_or(format!("{file} has no construct: write construct x {{ stage a := op(...) }}"))?;
    let (specs, _) = stages_of(c)?;
    if let Some(s) = specs.iter().find(|s| !s.op.renders) {
        return Err(format!("{} does not make sound yet, so {file} cannot be played through", s.op.name));
    }
    Ok((c.name.clone(), specs))
}

/// Punch in and out: crossfade (interleaved stereo) from `under`, the audio
/// the print replaces, over the first and last 5 ms. `under` of `None` is
/// silence: a fade in and out.
fn punch(audio: &mut [f32], under: Option<&[f32]>, rate: u32) {
    let n = audio.len() / 2;
    let f = ((PUNCH * rate as f64).round() as usize).min(n / 4);
    let d = |k: usize| under.map_or(0.0, |u| u.get(k).copied().unwrap_or(0.0));
    for i in 0..f {
        let g = i as f32 / f as f32;
        let j = n - 1 - i;
        for c in 0..2 {
            audio[i * 2 + c] = d(i * 2 + c) * (1.0 - g) + audio[i * 2 + c] * g;
            audio[j * 2 + c] = d(j * 2 + c) * (1.0 - g) + audio[j * 2 + c] * g;
        }
    }
}

/// A track's clips over a span as interleaved stereo.
fn stereo_span(t: &Track, a: u64, b: u64) -> Result<Vec<f32>, String> {
    let ch = t.channels.max(1) as usize;
    let src = pad::track_span(t, a, b)?;
    Ok(src.chunks(ch).flat_map(|f| [f[0], f[1.min(ch - 1)]]).collect())
}

/// Render the construct and print it where it says: into its own track,
/// the `into` track, or a new track.
pub fn print(project: &Path, session: &mut Session, c: &Construct) -> Result<PrintReport, String> {
    let (mut audio, start) = render(session, c)?;
    let end = start + (audio.len() / 2) as u64;
    let note = format!("sangoma {}", c.name);
    let source = match &c.input {
        Some(Input::Track(id)) => id.clone(),
        _ => unreachable!("render needs a track"),
    };
    let rate = session.sample_rate;
    let into = match &c.output {
        None => Some(source.clone()),
        Some(Output::Track(id)) => Some(id.clone()),
        Some(Output::New) => None,
    };
    match into {
        Some(id) => {
            let t = session.tracks.iter().find(|t| t.id == id).ok_or(format!("`{}` prints into track {id:?}, which this session does not have", c.name))?;
            let under = stereo_span(t, start, end)?;
            punch(&mut audio, Some(&under), rate);
            pad::print(project, session, &id, start, 2, &audio, &note)
        }
        None => {
            punch(&mut audio, None, rate);
            pad::print_new(project, session, &source, &c.name, start, 2, &audio, &note)
        }
    }
}

/// Where a track's next take is written: `sangoma/takes/<track>-<n>.sgn`.
pub fn next_take_path(project: &Path, track: &str) -> (PathBuf, usize) {
    let dir = project.join("sangoma").join("takes");
    let mut n = 1;
    while dir.join(format!("{track}-{n}.sgn")).exists() {
        n += 1;
    }
    (dir.join(format!("{track}-{n}.sgn")), n)
}

/// A bar written with as many decimals as it takes to land back on its frame.
fn bar_text(frame: u64, bf: f64) -> String {
    let bar = 1.0 + frame as f64 / bf;
    for d in 3..16 {
        let text = format!("{bar:.d$}");
        let back: f64 = text.parse().unwrap_or(bar);
        if ((back - 1.0) * bf).round() as u64 == frame {
            let t = text.trim_end_matches('0').trim_end_matches('.');
            return t.to_string();
        }
    }
    format!("{bar}")
}

/// An id as the grammar reads it back: bare when it is a plain slug.
fn id_text(id: &str) -> String {
    let plain = !id.is_empty()
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        && !id.contains("--")
        && id.chars().next().is_some_and(|c| c.is_ascii_alphabetic());
    if plain {
        id.to_string()
    } else {
        format!("\"{id}\"")
    }
}

/// A pad take on `track` over `bars`, as `.sgn`. `moves` are in frames from
/// the start of the span. `n` numbers the take.
pub fn take_source(session: &Session, track: &Track, bars: (u32, u32), moves: &[Move], n: usize) -> Result<String, String> {
    let beat = session.sample_rate as f64 * 60.0 / session.tempo.max(1.0);
    let tk = take::from_moves(moves, beat, true);
    if tk.stages.is_empty() {
        return Err("the take never touches the pad: nothing to print".into());
    }
    let (a, _) = span_of(session, (bars.0 as f64, bars.1 as f64));
    let bf = session.bar_frames();
    let used: Vec<&str> = tk.stages.iter().map(|s| sangoma_dsp::PROGRAMS[s.program].name).collect();
    let name = format!("{}_take_{n}", track.id.replace('-', "_"));

    let mut out = String::new();
    out += &format!("-- pad take {n} on {}, bars {}-{}: {}\n", track.name, bars.0, bars.1, used.join(", "));
    out += "-- written by the pad. Edit it and print it again from this file;\n";
    out += "-- undo on the pad takes a print back.\n";
    out += "floor 0.01\n\n";
    out += &format!("construct {name} from track({}) bars {} to {} {{\n", id_text(&track.id), bars.0, bars.1);
    for s in &tk.stages {
        let op = s.spec.op;
        let (_, _, xp, yp) = sangoma_dsp::catalogue::PAD_PROGRAMS[s.program];
        let mut args: Vec<String> = s.word.iter().map(|w| w.to_string()).collect();
        for pname in [xp, yp, ON] {
            let k = op.index(pname).expect("program parameters exist");
            let q = &op.params[k];
            args.push(format!("{pname}: {}", written(s.spec.values[k], q.resolution).1));
        }
        out += &format!("  stage {} := {}({})\n", s.name, op.name, args.join(", "));
    }
    out += "\n";
    for e in &tk.events {
        let s = &tk.stages[e.stage];
        let q = &s.spec.op.params[e.param];
        out += &format!("  set {}.{} {} at bar {}\n", s.name, q.name, written(e.value, q.resolution).1, bar_text(a + e.frame, bf));
    }
    out += "}\n";
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::sangoma;

    fn session(dir: &Path) -> Session {
        // a stereo stem: 4 s of a 220 Hz tone and a 3 kHz tone, at 120 bpm
        // (a bar is 2 s)
        let stem = dir.join("stem.wav");
        let spec = hound::WavSpec { channels: 2, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut w = hound::WavWriter::create(&stem, spec).unwrap();
        for i in 0..48000 * 8 {
            let t = i as f64 / 48000.0;
            let v = (0.3 * (std::f64::consts::TAU * 220.0 * t).sin() + 0.2 * (std::f64::consts::TAU * 3000.0 * t).sin()) as f32;
            w.write_sample(v).unwrap();
            w.write_sample(v).unwrap();
        }
        w.finalize().unwrap();
        serde_json::from_value(serde_json::json!({
            "name": "t", "sample_rate": 48000, "tempo": 120.0,
            "tracks": [{ "id": "top-synth", "name": "Top synth", "file": stem.to_string_lossy(), "role": "synth", "colour": "#fff",
                         "offset": 0, "frames": 48000 * 8, "channels": 2, "bus": "synths",
                         "gain_db": 0.0, "pan": 0.0, "mute": false, "solo": false, "inserts": [] }],
            "buses": [], "master": { "gain_db": 0.0, "pan": 0.0, "mute": false, "solo": false, "inserts": [] }
        }))
        .unwrap()
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("heihachi-construct-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn take() -> Vec<Move> {
        let mut v = vec![Move { frame: 0.0, x: 0.5, y: 0.5, touch: 0.0, program: 0 }];
        for k in 1..30 {
            let t = k as f64 / 30.0;
            v.push(Move { frame: 4000.0 + k as f64 * 2711.7, x: 0.2 + 0.6 * t, y: 0.3, touch: if k < 20 { 1.0 } else { 0.0 }, program: if k < 12 { 0 } else { 8 } });
        }
        v
    }

    /// The take written as code checks, and rendering the file gives the
    /// same samples as rendering the take's own events.
    #[test]
    fn a_take_written_as_code_renders_as_the_take() {
        let dir = scratch("take");
        let s = session(&dir);
        let moves = take();
        let src = take_source(&s, &s.tracks[0], (2, 3), &moves, 1).unwrap();
        let prog = sangoma::parse(&src).unwrap_or_else(|d| panic!("{}: {}\n{src}", d.rule, d.message));
        let res = sangoma::check(&prog, 0.0, 0.001);
        assert!(res.accepted, "{:?}\n{src}", res.diagnostics);
        let c = &prog.constructs[0];
        assert_eq!(c.input, Some(Input::Track("top-synth".into())));
        assert_eq!(c.stages.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["lpf", "crush"]);

        let (from_code, start) = render(&s, c).unwrap();
        assert_eq!(start, 96000);

        // the same take, straight from its events
        let tk = take::from_moves(&moves, 24000.0, true);
        let specs = tk.stages.into_iter().map(|s| s.spec).collect();
        let src_audio = pad::track_span(&s.tracks[0], 96000, 96000 * 3).unwrap();
        let l: Vec<f32> = src_audio.iter().step_by(2).copied().collect();
        let [wl, _] = chain::render(Grid { sample_rate: 48000.0, bpm: 120.0, song_frame0: 96000.0 }, specs, &tk.events, [&l, &l]).unwrap();
        let left: Vec<f32> = from_code.iter().step_by(2).copied().collect();
        assert_eq!(left.len(), wl.len());
        assert!(left == wl, "the file renders differently from its take");
        // and the low-pass did something
        let diff = left.iter().zip(&l).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(diff > 0.05, "the take changed nothing: {diff}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_construct_prints_into_its_track_or_a_new_one_and_undoes() {
        let dir = scratch("print");
        let mut s = session(&dir);
        let src = "floor 0.01\n\
                   construct dark from track(top-synth) bars 2 to 2 {\n\
                     stage cut := filter(low, cutoff: 400)\n\
                     set cut.cutoff 2000 at bar 2.5\n\
                   }\n\
                   construct echo from track(top-synth) into new bars 3 to 3 {\n\
                     stage d := delay(beats: 0.5, feedback: 0.4)\n\
                   }\n";
        let prog = sangoma::parse(src).unwrap();
        assert!(sangoma::check(&prog, 0.0, 0.001).accepted);

        let r = print(&dir, &mut s, &prog.constructs[0]).unwrap();
        assert_eq!((r.track.as_str(), r.span), ("top-synth", [96000, 192000]));
        let after = pad::track_span(&s.tracks[0], 0, 48000 * 8).unwrap();
        let before: Vec<f32> = {
            let r = hound::WavReader::open(dir.join("stem.wav")).unwrap();
            r.into_samples::<f32>().map(|x| x.unwrap()).collect()
        };
        // outside the bars, untouched; inside, the 3 kHz is taken down
        assert_eq!(&after[..96000 * 2], &before[..96000 * 2]);
        assert_eq!(&after[192000 * 2..], &before[192000 * 2..]);
        let hi = |v: &[f32]| v.windows(2).map(|w| (w[1] - w[0]).abs() as f64).sum::<f64>();
        assert!(hi(&after[100000 * 2..140000 * 2]) < 0.5 * hi(&before[100000 * 2..140000 * 2]));

        let r2 = print(&dir, &mut s, &prog.constructs[1]).unwrap();
        assert_eq!(s.tracks.len(), 2);
        assert_eq!(s.tracks[1].id, r2.track);
        assert_eq!((s.tracks[1].offset, s.tracks[1].frames), (192000, 96000));

        pad::undo(&dir, &mut s).unwrap();
        assert_eq!(s.tracks.len(), 1, "undo removes the new track");
        pad::undo(&dir, &mut s).unwrap();
        assert!(s.tracks[0].clips.is_empty(), "and puts the track back");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn what_cannot_render_says_why() {
        let dir = scratch("refuse");
        let s = session(&dir);
        for (src, says) in [
            ("construct c from track(top-synth) { stage f := filter(low) }", "bars"),
            ("construct c bars 1 to 2 { stage f := filter(low) }", "from track"),
            ("construct c from track(bass) bars 1 to 2 { stage f := filter(low) }", "does not have"),
            ("construct c from track(top-synth) bars 1 to 2 { stage d := drive(amount: 0.5) }", "does not make sound yet"),
            ("construct c from track(top-synth) bars 1 to 2 { stage a }", "no operator"),
        ] {
            let prog = sangoma::parse(&format!("floor 0.01\n{src}")).unwrap();
            let e = render(&s, &prog.constructs[0]).unwrap_err();
            assert!(e.contains(says), "{src}: {e}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bars_are_written_to_land_on_their_frame() {
        let bf = 4.0 * 60.0 / 174.0 * 44100.0;
        for f in [0u64, 128, 60_928, 1_234_560, 9_999_872] {
            let t = bar_text(f, bf);
            let back: f64 = t.parse().unwrap();
            assert_eq!(((back - 1.0) * bf).round() as u64, f, "{t}");
        }
        assert_eq!(id_text("top-synth"), "top-synth");
        assert_eq!(id_text("808 kick"), "\"808 kick\"");
    }
}
