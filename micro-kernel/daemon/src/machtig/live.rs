//! Live sets: one master, friends joining from their own studios.
//!
//! What travels is code, not audio. The master keeps the set's **record**:
//! an append-only list of entries, each an act with who proposed it and the
//! master's time it was accepted at. Every instance replays the same entries
//! in the same order, so every instance has the same program, the same
//! tracks (by content hash, with the master's analysis) and the same clock,
//! and renders the same mix locally.
//!
//! - `Tracks`: the set's tracks as they now are, analysis included (decks
//!   and markers read the same everywhere; nobody re-analyses).
//! - `Mix`: mix text appended to the set. The program is every `Mix` text in
//!   record order.
//! - `File`: a text file in the set's folder (a `.sgn` a deck plays).
//! - `Play` / `Stop`: the set clock. Set bar `bar` at master time `at_ms`.
//!
//! A proposal is judged against the set as it stands: it must check, and
//! when the clock runs it must act no sooner than [`LOOKAHEAD_BARS`] after
//! the set's present (network delay and each instance's render are absorbed
//! by the bar grid); otherwise it is refused with the next bar it could act
//! at.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::Digest;

use super::analysis::Analysis;
use super::plan::Timeline;
use crate::lang::{mix, CheckResult, Diagnostic, Severity};

/// How far ahead of the set's present a change must act: two bars (2.8 s at
/// 174 BPM), room for the proposal to travel and every instance to render
/// the bars it changes before they play.
pub const LOOKAHEAD_BARS: f64 = 2.0;

/// The master's clock: milliseconds since the Unix epoch.
pub fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

/// A track as every instance knows it: by hash, with the master's analysis.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SharedTrack {
    pub id: String,
    pub name: String,
    pub file_name: String,
    pub hash: String,
    pub bytes: u64,
    pub frames: u64,
    pub sample_rate: u32,
    pub channels: u16,
    pub analysis: Option<Analysis>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Act {
    Tracks { tracks: Vec<SharedTrack> },
    /// `at`: the set bar it first acts at, when the set was playing (an
    /// instance re-renders from there).
    Mix {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        at: Option<f64>,
    },
    File { name: String, text: String },
    Play { bar: f64, at_ms: i64 },
    Stop { at_ms: i64 },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Entry {
    /// Position in the record, from 1.
    pub seq: u64,
    /// Who proposed it (the master's name for its own entries).
    pub by: String,
    /// Master time the entry was accepted.
    pub at_ms: i64,
    pub act: Act,
}

/// The set clock as the record has it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Clock {
    Stopped { bar: f64 },
    Playing { bar: f64, at_ms: i64 },
}

impl Clock {
    /// The set bar (from 1, fractional) at master time `ms`, for a bar of
    /// `bar_ms` milliseconds.
    pub fn bar_at(&self, ms: i64, bar_ms: f64) -> f64 {
        match *self {
            Clock::Stopped { bar } => bar,
            Clock::Playing { bar, at_ms } => bar + (ms - at_ms) as f64 / bar_ms,
        }
    }

    pub fn playing(&self) -> bool {
        matches!(self, Clock::Playing { .. })
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Record {
    pub set: String,
    pub entries: Vec<Entry>,
}

impl Record {
    pub fn new(set: &str) -> Self {
        Record { set: set.into(), entries: Vec::new() }
    }

    pub fn len(&self) -> u64 {
        self.entries.len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Append an act: its position is the next one.
    pub fn push(&mut self, by: &str, at_ms: i64, act: Act) -> &Entry {
        let seq = self.len() + 1;
        self.entries.push(Entry { seq, by: by.into(), at_ms, act });
        self.entries.last().unwrap()
    }

    /// Take entries received from the master: each must be the next one.
    pub fn extend(&mut self, entries: &[Entry]) -> Result<usize, String> {
        let mut added = 0;
        for e in entries {
            if e.seq <= self.len() {
                if self.entries[(e.seq - 1) as usize] != *e {
                    return Err(format!("entry {} differs from the one already held", e.seq));
                }
                continue;
            }
            if e.seq != self.len() + 1 {
                return Err(format!("entry {} arrived before entry {}", e.seq, self.len() + 1));
            }
            self.entries.push(e.clone());
            added += 1;
        }
        Ok(added)
    }

    /// The set's program: every `Mix` text, in record order.
    pub fn program(&self) -> String {
        let mut out = String::new();
        for e in &self.entries {
            if let Act::Mix { text, .. } = &e.act {
                out.push_str(text.trim_end_matches('\n'));
                out.push('\n');
            }
        }
        out
    }

    /// The tracks as the last `Tracks` entry has them.
    pub fn tracks(&self) -> Vec<SharedTrack> {
        self.entries.iter().rev().find_map(|e| match &e.act {
            Act::Tracks { tracks } => Some(tracks.clone()),
            _ => None,
        })
        .unwrap_or_default()
    }

    /// The set's text files: the last entry for each name.
    pub fn files(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = Vec::new();
        for e in &self.entries {
            if let Act::File { name, text } = &e.act {
                if let Some(f) = out.iter_mut().find(|f| &f.0 == name) {
                    f.1 = text.clone();
                } else {
                    out.push((name.clone(), text.clone()));
                }
            }
        }
        out
    }

    pub fn clock(&self) -> Clock {
        let mut c = Clock::Stopped { bar: 1.0 };
        for e in &self.entries {
            match e.act {
                Act::Play { bar, at_ms } => c = Clock::Playing { bar, at_ms },
                Act::Stop { at_ms } => {
                    c = Clock::Stopped { bar: match c {
                        Clock::Playing { .. } => c.bar_at(at_ms, self.bar_ms_hint()),
                        Clock::Stopped { bar } => bar,
                    } }
                }
                _ => {}
            }
        }
        c
    }

    /// The bar length the program's `tempo` line gives (ms), or 174 BPM's.
    pub fn bar_ms_hint(&self) -> f64 {
        let tempo = mix::parse(&self.program()).ok().and_then(|p| p.tempo).map_or(174.0, |t| t.0);
        bar_ms(tempo)
    }
}

pub fn bar_ms(tempo: f64) -> f64 {
    4.0 * 60_000.0 / tempo
}

/// Why a proposal was refused.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Refusal {
    pub rule: String,
    pub message: String,
    pub remedy: String,
    /// Line in the proposed text (from 1), 0 for the whole proposal.
    pub line: usize,
    /// The first set bar it could act at, when it came too late.
    pub next_bar: Option<u32>,
}

impl Refusal {
    fn of(d: &Diagnostic, base_lines: usize) -> Self {
        Refusal { rule: d.rule.clone(), message: d.message.clone(), remedy: d.remedy.clone(), line: d.line.saturating_sub(base_lines), next_bar: None }
    }
}

/// Judge a proposal of mix text against the set as it stands.
///
/// `check` checks a whole program against the set's tracks. `now_ms` is the
/// master's present. On acceptance, returns the set bar the text first acts
/// at (None for text without blocks, e.g. a deck line).
pub fn judge(record: &Record, text: &str, now_ms: i64, check: &dyn Fn(&str) -> (CheckResult, Option<Timeline>)) -> Result<Option<f64>, Vec<Refusal>> {
    if text.trim().is_empty() {
        return Err(vec![Refusal { rule: "rule:live-empty".into(), message: "the proposal is empty".into(), remedy: "write mix lines: deck lines or at-blocks".into(), line: 0, next_bar: None }]);
    }
    let own = match mix::parse(text) {
        Ok(p) => p,
        Err(d) => return Err(vec![Refusal::of(&d, 0)]),
    };
    let mut refusals = Vec::new();
    if let Some((_, line)) = own.tempo {
        refusals.push(Refusal { rule: "rule:live-header".into(), message: "a live set keeps the tempo it started with".into(), remedy: "leave out the tempo line".into(), line, next_bar: None });
    }
    if own.name.is_some() {
        refusals.push(Refusal { rule: "rule:live-header".into(), message: "a live set keeps its name".into(), remedy: "leave out the set line".into(), line: 1, next_bar: None });
    }
    if !refusals.is_empty() {
        return Err(refusals);
    }
    let base = record.program();
    let base_lines = base.lines().count();
    let combined = format!("{base}{}\n", text.trim_end_matches('\n'));
    let (result, timeline) = check(&combined);
    let errors: Vec<Refusal> = result.diagnostics.iter().filter(|d| d.severity == Severity::Error).map(|d| Refusal::of(d, base_lines)).collect();
    if !errors.is_empty() {
        return Err(errors);
    }
    let Some(tl) = timeline else { return Err(vec![Refusal { rule: "rule:live-check".into(), message: "the set does not check with this".into(), remedy: "check the set".into(), line: 0, next_bar: None }]) };
    let first = tl.blocks.iter().filter(|(line, _)| *line > base_lines).map(|(_, f)| *f).fold(f64::INFINITY, f64::min);
    let first_bar = first.is_finite().then(|| tl.bar_of(first));
    let clock = record.clock();
    if let (Some(at), Clock::Playing { .. }) = (first_bar, clock) {
        let now = clock.bar_at(now_ms, bar_ms(tl.tempo));
        if at < now + LOOKAHEAD_BARS {
            let next = (now + LOOKAHEAD_BARS).ceil() as u32;
            let line = tl.blocks.iter().filter(|(l, f)| *l > base_lines && tl.bar_of(*f) < now + LOOKAHEAD_BARS).map(|(l, _)| l - base_lines).next().unwrap_or(0);
            return Err(vec![Refusal {
                rule: "rule:live-late".into(),
                message: format!("this acts at bar {at:.2}, but the set is already at bar {now:.2}"),
                remedy: format!("next possible: bar {next}"),
                line,
                next_bar: Some(next),
            }]);
        }
    }
    Ok(first_bar)
}

// ── invites ────────────────────────────────────────────────────────────

/// A friend the master has invited. Codes and tokens are kept as hashes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Peer {
    pub name: String,
    pub invite: String,
    #[serde(default)]
    pub token: Option<String>,
    #[serde(default)]
    pub joined: bool,
    #[serde(default)]
    pub revoked: bool,
}

pub fn digest(secret: &str) -> String {
    format!("{:x}", sha2::Sha256::digest(secret.as_bytes()))
}

/// 26 letters from a 31-letter alphabet (about 128 random bits), easy to
/// read out and paste.
pub fn secret() -> String {
    use rand::Rng;
    const A: &[u8] = b"abcdefghjkmnpqrstuvwxyz23456789";
    let mut rng = rand::thread_rng();
    (0..26).map(|_| A[rng.gen_range(0..A.len())] as char).collect()
}

/// An invite as the master hands it out: where the set is, and the code.
pub fn invite_text(addr: &str, set: &str, code: &str) -> String {
    format!("machtig://{addr}/{set}/{code}")
}

/// (address, set, code) of an invite.
pub fn parse_invite(text: &str) -> Result<(String, String, String), String> {
    let rest = text.trim().strip_prefix("machtig://").ok_or("an invite starts with machtig://")?;
    let mut parts = rest.splitn(3, '/');
    let (Some(addr), Some(set), Some(code)) = (parts.next(), parts.next(), parts.next()) else {
        return Err("an invite is machtig://address:port/set/code".into());
    };
    if addr.is_empty() || set.is_empty() || code.is_empty() {
        return Err("an invite is machtig://address:port/set/code".into());
    }
    Ok((addr.into(), set.into(), code.into()))
}

/// Whether the peer endpoint may listen on this address: a Tailscale
/// address (100.64.0.0/10 or fd7a:115c:a1e0::/48), or loopback (two studios
/// on one machine).
pub fn peer_address_allowed(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            let o = v4.octets();
            v4.is_loopback() || (o[0] == 100 && (o[1] & 0xC0) == 64)
        }
        std::net::IpAddr::V6(v6) => {
            let s = v6.segments();
            v6.is_loopback() || (s[0] == 0xfd7a && s[1] == 0x115c && s[2] == 0xa1e0)
        }
    }
}

// ── the set clock across machines ──────────────────────────────────────

/// From samples (local send ms, master ms, local receive ms), the offset to
/// add to local time to get master time: from the sample with the shortest
/// round trip, assuming the reply took half of it (as NTP does). Returns
/// (offset, round trip).
pub fn clock_offset(samples: &[(i64, i64, i64)]) -> Option<(i64, i64)> {
    samples
        .iter()
        .min_by_key(|(s, _, r)| r - s)
        .map(|(s, m, r)| (m - (s + (r - s) / 2), r - s))
}

/// A file name a set's folder may hold from a record: a name or a relative
/// path of names, no `..`, no absolute paths.
pub fn safe_name(name: &str) -> bool {
    let p = std::path::Path::new(name);
    !name.is_empty()
        && name.len() <= 200
        && !p.is_absolute()
        && !name.contains(':')
        && p.components().all(|c| matches!(c, std::path::Component::Normal(_)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machtig::analysis::{BarLevel, Key, Marker};
    use crate::machtig::plan::{SetView, SgnChain, TrackView};

    fn analysis(tempo: f64, sections: &[(&str, &str, u32)]) -> Analysis {
        let mut markers = Vec::new();
        let mut bar = 1;
        for (id, kind, n) in sections {
            markers.push(Marker { id: id.to_string(), kind: kind.to_string(), group: id.to_string(), start_bar: bar, end_bar: bar + n });
            bar += n;
        }
        Analysis {
            version: 1,
            seconds: (bar - 1) as f64 * 240.0 / tempo + 0.5,
            tempo,
            first_beat: 0.0,
            grid_strength: 0.5,
            key: Key { name: "F minor".into(), camelot: "4A".into(), confidence: 0.1 },
            markers,
            bars: vec![BarLevel { rms_db: -10.0, low: 0.3 }; (bar - 1) as usize],
            edited: false,
        }
    }

    fn checker<'a>(tracks: &'a [(&'a str, Analysis)]) -> impl Fn(&str) -> (CheckResult, Option<Timeline>) + 'a {
        move |src: &str| {
            let sgn = |_: &str| -> Result<SgnChain, String> { Err("none".into()) };
            let view = SetView { sample_rate: 44_100, tracks: tracks.iter().map(|(f, a)| TrackView { id: f, name: f, file_name: f, analysis: Some(a) }).collect(), sangoma: &sgn };
            mix::check(src, &view)
        }
    }

    fn base() -> Record {
        let mut r = Record::new("friday");
        r.push("master", 0, Act::Mix { text: "set \"friday\"\ntempo 174\ndeck a = \"A.wav\"\ndeck b = \"B.wav\"\nat bar 1 {\n  a: start at a.intro, sync\n}\n".into(), at: None });
        r
    }

    fn tracks() -> Vec<(&'static str, Analysis)> {
        vec![
            ("A.wav", analysis(174.0, &[("intro", "intro", 16), ("drop1", "drop", 32), ("break1", "break", 16), ("drop2", "drop", 32), ("outro", "outro", 16)])),
            ("B.wav", analysis(172.0, &[("intro", "intro", 32), ("drop1", "drop", 32), ("outro", "outro", 16)])),
        ]
    }

    #[test]
    fn a_proposal_that_checks_is_accepted_and_the_program_grows() {
        let t = tracks();
        let check = checker(&t);
        let mut r = base();
        let text = "at a.drop1.end - 8 bars {\n  b: start at b.intro, sync a\n}";
        let at = judge(&r, text, 0, &check).unwrap();
        assert!((at.unwrap() - 41.0).abs() < 1e-6, "{at:?}");
        r.push("friend", 10, Act::Mix { text: text.into(), at: None });
        assert!(r.program().contains("b: start at b.intro"));
        assert!(check(&r.program()).0.accepted);
    }

    #[test]
    fn refusals_name_the_line_in_the_proposal() {
        let t = tracks();
        let check = checker(&t);
        let r = base();
        let e = judge(&r, "at bar 9 {\n  a.low: 9\n}", 0, &check).unwrap_err();
        assert_eq!(e[0].rule, "rule:control-range");
        assert_eq!(e[0].line, 2);
        let e = judge(&r, "tempo 140", 0, &check).unwrap_err();
        assert_eq!(e[0].rule, "rule:live-header");
        let e = judge(&r, "  ", 0, &check).unwrap_err();
        assert_eq!(e[0].rule, "rule:live-empty");
    }

    #[test]
    fn a_change_that_would_arrive_after_its_bar_gets_the_next_possible_bar() {
        let t = tracks();
        let check = checker(&t);
        let mut r = base();
        let bm = bar_ms(174.0);
        // the set started at bar 1 at master time 1000
        r.push("master", 1000, Act::Play { bar: 1.0, at_ms: 1000 });
        // 20.5 bars later it is at bar 21.5
        let now = 1000 + (20.5 * bm) as i64;
        let e = judge(&r, "at bar 23 {\n  a.high: -6\n}", now, &check).unwrap_err();
        assert_eq!(e[0].rule, "rule:live-late");
        assert_eq!(e[0].next_bar, Some(24));
        assert!(e[0].remedy.contains("bar 24"), "{}", e[0].remedy);
        assert!(judge(&r, "at bar 24 {\n  a.high: -6\n}", now, &check).is_ok());
        // a marker that resolves too soon is refused the same way
        assert!(judge(&r, "at a.drop1 {\n  a.high: -6\n}", now, &check).is_err());
        // a deck line acts at no time
        assert_eq!(judge(&r, "deck c = \"B.wav\"", now, &check).unwrap(), None);
        // stopped, any time is fine
        r.push("master", now, Act::Stop { at_ms: now });
        assert!(judge(&r, "at bar 5 {\n  a.high: -6\n}", now + 5000, &check).is_ok());
        assert!((r.clock().bar_at(now + 99_999, bm) - 21.5).abs() < 1e-3);
    }

    #[test]
    fn replicas_take_entries_in_order_only() {
        let mut master = base();
        master.push("master", 5, Act::Play { bar: 1.0, at_ms: 5 });
        master.push("x", 6, Act::Mix { text: "at bar 9 {\n  a.low: -inf\n}".into(), at: None });
        let mut replica = Record::new("friday");
        assert_eq!(replica.extend(&master.entries[..1]).unwrap(), 1);
        assert!(replica.extend(&master.entries[2..]).is_err(), "a gap is refused");
        assert_eq!(replica.extend(&master.entries).unwrap(), 2, "held entries are skipped");
        assert_eq!(replica.program(), master.program());
        assert_eq!(replica.clock(), master.clock());
        let mut forged = master.entries[1].clone();
        forged.by = "someone".into();
        assert!(replica.extend(&[forged]).is_err(), "a different entry at a held position is refused");
    }

    #[test]
    fn invites_round_trip_and_peers_listen_only_on_tailscale_or_loopback() {
        let code = secret();
        assert_eq!(code.len(), 26);
        assert_ne!(code, secret());
        let inv = invite_text("100.77.1.2:7790", "friday", &code);
        assert_eq!(parse_invite(&inv).unwrap(), ("100.77.1.2:7790".into(), "friday".into(), code.clone()));
        assert!(parse_invite("http://x/y/z").is_err());
        assert_eq!(digest(&code).len(), 64);
        for (ip, ok) in [("100.77.1.2", true), ("100.127.255.1", true), ("100.128.0.1", false), ("100.63.0.1", false), ("127.0.0.1", true), ("0.0.0.0", false), ("192.168.1.5", false), ("fd7a:115c:a1e0::1", true), ("::1", true), ("fe80::1", false)] {
            assert_eq!(peer_address_allowed(ip.parse().unwrap()), ok, "{ip}");
        }
    }

    #[test]
    fn the_clock_offset_comes_from_the_quickest_round_trip() {
        // local is 500 ms behind the master; one slow sample with an
        // asymmetric delay would mislead
        let samples = [(1000, 1530, 1060), (2000, 2700, 2400), (3000, 3505, 3010)];
        let (off, rtt) = clock_offset(&samples).unwrap();
        assert_eq!(rtt, 10);
        assert_eq!(off, 500);
    }

    #[test]
    fn only_plain_relative_names_are_written() {
        for (n, ok) in [("pads/stab.sgn", true), ("stab.sgn", true), ("../x.sgn", false), ("/etc/x", false), ("C:/x.sgn", false), ("a/../../b", false), ("", false)] {
            assert_eq!(safe_name(n), ok, "{n}");
        }
    }
}
