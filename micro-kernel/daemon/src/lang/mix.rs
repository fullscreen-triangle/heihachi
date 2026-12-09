//! mix (`.mix`): a set of whole tracks, played on decks.
//!
//! ```mix
//! set "friday"
//! tempo 174
//!
//! deck a = "Sprech Funk (remix).wav"
//! deck b = "Next Track.wav"
//!
//! at bar 1 {
//!   a: start at a.intro, sync
//! }
//! at a.drop1b.end - 16 bars {
//!   b: start at b.intro, sync a
//!   b.low: -inf, swap with a.low at a.break1   -- the bass swap
//!   a.high: 0 to -6 dB over 8 bars
//! }
//! at a.drop2 {
//!   a: hold a.drop2 for 4 bars
//!   a: sangoma "pads/stab.sgn"
//!   a: pad repeat x 0.6 y 0.3 for 4 bars
//! }
//! at a.drop2 + 8 bars {
//!   a: release
//! }
//! ```
//!
//! A block acts at a set time: `bar N` (set bars, from 1), or the moment a
//! deck reaches one of its markers (`a.drop2`, `a.drop1b.end`), plus or
//! minus bars or beats. Marker times are read from the decks as the
//! program has them playing up to that block, so a program reads top to
//! bottom: what the set is when a block is read is what it acts on.
//!
//! The checker refuses what a set cannot do, each with a way forward: a
//! deck that is not in the set, a marker its track does not have, a sync
//! beyond the ±8 % a deck can be pitched, a hold longer than its section, a
//! swap with a deck that has stopped by then, a control out of its range,
//! a time before the set starts.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use super::lexer::{lex, TokKind, Token};
use super::{CheckResult, Declaration, Diagnostic};
use crate::machtig::analysis::Analysis;
use crate::machtig::plan::{
    control_at, ControlEvent, DeckPlan, EffectSpan, Segment, SetView, Timeline, CONTROLS, MAX_BOOST_DB, MAX_PITCH,
};
use sangoma_dsp::chain::Event;
use sangoma_dsp::pad::PROGRAMS;

pub const KEYWORDS: &[&str] = &[
    "set", "tempo", "deck", "at", "bar", "bars", "beat", "beats", "start", "stop", "sync", "hold", "for", "release",
    "sangoma", "pad", "off", "to", "over", "swap", "with", "inf", "dB",
];

pub fn keywords() -> HashSet<&'static str> {
    KEYWORDS.iter().copied().collect()
}

// ── syntax ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Program {
    pub name: Option<String>,
    pub tempo: Option<(f64, usize)>,
    pub decks: Vec<DeckDecl>,
    pub blocks: Vec<Block>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeckDecl {
    pub id: String,
    pub track: String,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Block {
    pub at: Time,
    pub statements: Vec<Statement>,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum Anchor {
    /// Set bar, from 1.
    Bar(f64),
    /// When `deck` reaches its marker's start (or end).
    Marker { deck: String, marker: String, end: bool },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Time {
    pub anchor: Anchor,
    /// In bars (beats are written as quarters of a bar).
    pub offset_bars: f64,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarkerRef {
    pub deck: String,
    pub marker: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Statement {
    /// `d: start at d.marker[, sync [e]]`; `sync` alone matches the set's
    /// tempo, `sync e` deck e's.
    Start { deck: String, at: MarkerRef, sync: Option<Option<String>>, line: usize },
    Stop { deck: String, line: usize },
    /// `d: hold d.marker for N bars`: loop the first N bars of the section.
    Hold { deck: String, at: MarkerRef, bars: f64, line: usize },
    Release { deck: String, line: usize },
    /// `d: sangoma "file.sgn"` / `d: sangoma off`
    Sangoma { deck: String, file: Option<String>, line: usize },
    /// `d: pad <program> x X y Y [for N bars]` / `d: pad off`
    Pad { deck: String, program: Option<String>, x: f64, y: f64, bars: Option<f64>, line: usize },
    /// `d.control: v [to w over N bars] [, swap with e.control at <time>]`
    Control {
        deck: String,
        control: String,
        value: f64,
        ramp: Option<(f64, f64)>,
        swap: Option<(String, String, Time)>,
        line: usize,
    },
}

struct Parser {
    toks: Vec<Token>,
    i: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.toks[self.i]
    }
    fn peek2(&self) -> &Token {
        &self.toks[(self.i + 1).min(self.toks.len() - 1)]
    }
    fn next(&mut self) -> Token {
        let t = self.toks[self.i].clone();
        if self.i + 1 < self.toks.len() {
            self.i += 1;
        }
        t
    }
    fn accept(&mut self, text: &str) -> bool {
        if self.peek().text == text && self.peek().kind != TokKind::Str {
            self.next();
            true
        } else {
            false
        }
    }
    fn syntax(&self, message: impl Into<String>, remedy: impl Into<String>) -> Diagnostic {
        Diagnostic::error("syntax", message, remedy, self.peek().line)
    }
    fn expect(&mut self, text: &str, example: &str) -> Result<Token, Diagnostic> {
        if self.peek().text == text && self.peek().kind != TokKind::Str {
            Ok(self.next())
        } else {
            Err(self.syntax(format!("expected `{text}`, found {}", shown(self.peek())), format!("write {example}")))
        }
    }
    fn name(&mut self, what: &str, example: &str) -> Result<String, Diagnostic> {
        match self.peek().kind {
            TokKind::Ident | TokKind::Keyword => Ok(self.next().text),
            _ => Err(self.syntax(format!("expected {what}, found {}", shown(self.peek())), format!("write {example}"))),
        }
    }
    fn number(&mut self, what: &str, example: &str) -> Result<f64, Diagnostic> {
        let t = self.peek().clone();
        match (t.kind, t.value) {
            (TokKind::Num, Some(v)) => {
                self.next();
                Ok(v)
            }
            _ => Err(self.syntax(format!("expected {what}, found {}", shown(&t)), format!("write {example}"))),
        }
    }
    fn string(&mut self, what: &str, example: &str) -> Result<String, Diagnostic> {
        if self.peek().kind == TokKind::Str {
            Ok(self.next().text)
        } else {
            Err(self.syntax(format!("expected {what} in quotes, found {}", shown(self.peek())), format!("write {example}")))
        }
    }
    /// `bars` / `beats` after a count: the count in bars.
    fn unit(&mut self, n: f64) -> Result<f64, Diagnostic> {
        match self.peek().text.as_str() {
            "bars" | "bar" => {
                self.next();
                Ok(n)
            }
            "beats" | "beat" => {
                self.next();
                Ok(n / 4.0)
            }
            _ => Err(self.syntax(format!("{n} what? found {}", shown(self.peek())), format!("write {n} bars or {n} beats"))),
        }
    }
    /// `deck.marker`
    fn marker(&mut self) -> Result<MarkerRef, Diagnostic> {
        let deck = self.name("a deck", "a.drop1")?;
        self.expect(".", "a.drop1")?;
        let marker = self.name("a marker", "a.drop1")?;
        Ok(MarkerRef { deck, marker })
    }
    fn time(&mut self) -> Result<Time, Diagnostic> {
        let line = self.peek().line;
        let anchor = if self.accept("bar") {
            Anchor::Bar(self.number("a bar number", "bar 33")?)
        } else {
            let m = self.marker()?;
            let mut end = false;
            if self.peek().text == "." && matches!(self.peek2().text.as_str(), "start" | "end") {
                self.next();
                end = self.next().text == "end";
            }
            Anchor::Marker { deck: m.deck, marker: m.marker, end }
        };
        let mut offset_bars = 0.0;
        let t = self.peek().clone();
        if t.line == line && (t.text == "+" || t.text == "-") {
            self.next();
            let n = self.number("a count", "- 16 bars")?;
            let n = self.unit(n)?;
            offset_bars = if t.text == "-" { -n } else { n };
        } else if t.line == line && t.kind == TokKind::Num && t.value.is_some_and(|v| v < 0.0) {
            self.next();
            offset_bars = self.unit(t.value.unwrap_or(0.0))?;
        }
        Ok(Time { anchor, offset_bars, line })
    }
    /// A level: a number (dB or filter position), or `-inf`.
    fn level(&mut self) -> Result<f64, Diagnostic> {
        let v = if self.peek().text == "-" && self.peek2().text == "inf" {
            self.next();
            self.next();
            f64::NEG_INFINITY
        } else {
            self.number("a level", "-6 dB, -inf, or a filter position -1..1")?
        };
        self.accept("dB");
        Ok(v)
    }
}

fn shown(t: &Token) -> String {
    match t.kind {
        TokKind::Eof => "the end of the file".into(),
        TokKind::Str => format!("\"{}\"", t.text),
        _ => format!("`{}`", t.text),
    }
}

pub fn parse(source: &str) -> Result<Program, Diagnostic> {
    let toks = lex(source, &keywords()).map_err(|e| Diagnostic::error("syntax", e.message.clone(), "fix the text at that line", e.line))?;
    let mut p = Parser { toks, i: 0 };
    let mut prog = Program::default();
    while p.peek().kind != TokKind::Eof {
        let t = p.peek().clone();
        match t.text.as_str() {
            "set" if t.kind != TokKind::Str => {
                p.next();
                prog.name = Some(p.string("the set's name", "set \"friday\"")?);
            }
            "tempo" if t.kind != TokKind::Str => {
                p.next();
                let v = p.number("a tempo in BPM", "tempo 174")?;
                prog.tempo = Some((v, t.line));
            }
            "deck" if t.kind != TokKind::Str => {
                p.next();
                let id = p.name("the deck's name", "deck a = \"Track.wav\"")?;
                p.expect("=", "deck a = \"Track.wav\"")?;
                let track = p.string("the track", "deck a = \"Track.wav\"")?;
                prog.decks.push(DeckDecl { id, track, line: t.line });
            }
            "at" if t.kind != TokKind::Str => {
                p.next();
                let at = p.time()?;
                p.expect("{", "at bar 1 { a: start at a.intro }")?;
                let mut statements = Vec::new();
                while !p.accept("}") {
                    if p.peek().kind == TokKind::Eof {
                        return Err(Diagnostic::error("syntax", "this block is never closed", "end it with `}`", t.line));
                    }
                    statements.push(statement(&mut p)?);
                }
                prog.blocks.push(Block { at, statements, line: t.line });
            }
            _ => {
                return Err(p.syntax(
                    format!("a set is made of `set`, `tempo`, `deck` and `at` lines; found {}", shown(&t)),
                    "write e.g. deck a = \"Track.wav\", or at bar 1 { a: start at a.intro }",
                ))
            }
        }
    }
    Ok(prog)
}

fn statement(p: &mut Parser) -> Result<Statement, Diagnostic> {
    let line = p.peek().line;
    let deck = p.name("a deck", "a: start at a.intro")?;
    if p.accept(".") {
        let control = p.name("a control", "a.low: -inf")?;
        p.expect(":", "a.low: -inf")?;
        let value = p.level()?;
        let mut ramp = None;
        if p.accept("to") {
            let to = p.level()?;
            p.expect("over", "-inf to 0 dB over 16 bars")?;
            let n = p.number("a length", "over 16 bars")?;
            ramp = Some((to, p.unit(n)?));
        }
        let mut swap = None;
        if p.peek().text == "," && p.peek().line == line {
            p.next();
            p.expect("swap", "swap with a.low at a.break1")?;
            p.expect("with", "swap with a.low at a.break1")?;
            let other = p.name("a deck", "swap with a.low at a.break1")?;
            p.expect(".", "swap with a.low at a.break1")?;
            let ctl = p.name("a control", "swap with a.low at a.break1")?;
            p.expect("at", "swap with a.low at a.break1")?;
            let t = p.time()?;
            swap = Some((other, ctl, t));
        }
        return Ok(Statement::Control { deck, control, value, ramp, swap, line });
    }
    p.expect(":", "a: start at a.intro")?;
    let verb = p.name("what the deck does", "start, stop, hold, release, sangoma or pad")?;
    match verb.as_str() {
        "start" => {
            p.expect("at", "a: start at a.intro")?;
            let at = p.marker()?;
            let mut sync = None;
            if p.peek().text == "," && p.peek().line == line {
                p.next();
                p.expect("sync", "a: start at a.intro, sync")?;
                let t = p.peek().clone();
                let target = if t.line == line && matches!(t.kind, TokKind::Ident | TokKind::Keyword) && p.peek2().text != ":" && p.peek2().text != "." {
                    Some(p.next().text)
                } else {
                    None
                };
                sync = Some(target);
            }
            Ok(Statement::Start { deck, at, sync, line })
        }
        "stop" => Ok(Statement::Stop { deck, line }),
        "release" => Ok(Statement::Release { deck, line }),
        "hold" => {
            let at = p.marker()?;
            p.expect("for", "a: hold a.drop2 for 4 bars")?;
            let n = p.number("a length", "for 4 bars")?;
            let bars = p.unit(n)?;
            Ok(Statement::Hold { deck, at, bars, line })
        }
        "sangoma" => {
            if p.accept("off") {
                return Ok(Statement::Sangoma { deck, file: None, line });
            }
            let file = p.string("a .sgn file", "a: sangoma \"pads/stab.sgn\"")?;
            Ok(Statement::Sangoma { deck, file: Some(file), line })
        }
        "pad" => {
            if p.accept("off") {
                return Ok(Statement::Pad { deck, program: None, x: 0.0, y: 0.0, bars: None, line });
            }
            let program = p.name("a pad program", "a: pad repeat x 0.6 y 0.3")?;
            let (mut x, mut y) = (None, None);
            while matches!(p.peek().text.as_str(), "x" | "y") && p.peek().line == line {
                let axis = p.next().text;
                let v = p.number("a position 0..1", "x 0.6 y 0.3")?;
                if axis == "x" {
                    x = Some(v);
                } else {
                    y = Some(v);
                }
            }
            let (Some(x), Some(y)) = (x, y) else {
                return Err(Diagnostic::error("syntax", "the pad needs both a position across and up", "write x 0.6 y 0.3 (each 0..1)", line));
            };
            let mut bars = None;
            if p.peek().text == "for" && p.peek().line == line {
                p.next();
                let n = p.number("a length", "for 4 bars")?;
                bars = Some(p.unit(n)?);
            }
            Ok(Statement::Pad { deck, program: Some(program), x, y, bars, line })
        }
        other => Err(Diagnostic::error(
            "syntax",
            format!("a deck cannot `{other}`"),
            "a deck can start, stop, hold, release, sangoma or pad; its controls are written a.gain, a.low, a.mid, a.high, a.filter",
            line,
        )),
    }
}

// ── the checker ────────────────────────────────────────────────────────

/// One deck as the program has it so far.
struct Deck<'a> {
    id: String,
    track: usize,
    a: &'a Analysis,
    segments: Vec<Segment>,
    controls: Vec<ControlEvent>,
    effects: Vec<EffectSpan>,
    /// Open effect spans: index into `effects`, by kind.
    open_sangoma: Option<usize>,
    open_pad: Option<usize>,
}

impl<'a> Deck<'a> {
    fn segment_at(&self, f: f64) -> Option<&Segment> {
        self.segments.iter().rev().find(|s| s.from <= f && f < s.to)
    }
    fn playing(&self, f: f64) -> bool {
        self.segment_at(f).is_some()
    }
    /// End every segment (and open effect) at `f`.
    fn cut(&mut self, f: f64) {
        for s in self.segments.iter_mut() {
            if s.to > f {
                s.to = f.max(s.from);
            }
        }
        self.segments.retain(|s| s.to > s.from);
    }
    fn end_effects(&mut self, f: f64, sangoma: bool, pad: bool) {
        let mut open = Vec::new();
        if sangoma {
            open.extend(self.open_sangoma.take());
        }
        if pad {
            open.extend(self.open_pad.take());
        }
        for i in open {
            let e = &mut self.effects[i];
            if e.to > f {
                e.to = f.max(e.from);
            }
        }
    }
    /// The first set frame at which the deck plays track second `t`.
    fn reaches(&self, t: f64, sr: f64) -> Option<f64> {
        let mut best: Option<f64> = None;
        for s in &self.segments {
            let f = match s.looped {
                Some((ls, len)) => {
                    if t < ls - 1e-9 || t > ls + len + 1e-9 {
                        continue;
                    }
                    let d = (t - s.pos).rem_euclid(len);
                    s.from + d / s.rate * sr
                }
                None => {
                    if t < s.pos - 1e-6 {
                        continue;
                    }
                    s.from + (t - s.pos) / s.rate * sr
                }
            };
            if f < s.to + 1.0 && best.map_or(true, |b| f < b) {
                best = Some(f);
            }
        }
        best
    }
    /// The deck's tempo at `f` (BPM), when playing.
    fn tempo_at(&self, f: f64) -> Option<f64> {
        self.segment_at(f).map(|s| self.a.tempo * s.rate)
    }
}

/// Check a set program against the set, and (when it is accepted) build
/// what it plays.
pub fn check(source: &str, set: &SetView) -> (CheckResult, Option<Timeline>) {
    let prog = match parse(source) {
        Ok(p) => p,
        Err(d) => return (CheckResult::from_diagnostics(vec![d], Vec::new()), None),
    };
    let mut diags: Vec<Diagnostic> = Vec::new();
    let mut decls: Vec<Declaration> = Vec::new();
    let sr = set.sample_rate as f64;

    // decks
    let mut decks: Vec<Deck> = Vec::new();
    for d in &prog.decks {
        if decks.iter().any(|x| x.id == d.id) {
            diags.push(Diagnostic::error("rule:deck-unique", format!("deck {} is declared twice", d.id), "give each deck its own name", d.line));
            continue;
        }
        let want = d.track.to_lowercase();
        let found = set.tracks.iter().position(|t| t.file_name.to_lowercase() == want)
            .or_else(|| set.tracks.iter().position(|t| t.id.to_lowercase() == want || t.name.to_lowercase() == want));
        let Some(ti) = found else {
            let names: Vec<String> = set.tracks.iter().map(|t| format!("\"{}\"", t.file_name)).collect();
            diags.push(Diagnostic::error(
                "rule:deck-track",
                format!("the set has no track {:?}", d.track),
                if names.is_empty() { "add the track to the set first".into() } else { format!("name one of the set's tracks: {}", names.join(", ")) },
                d.line,
            ));
            continue;
        };
        let Some(a) = set.tracks[ti].analysis else {
            diags.push(Diagnostic::error("rule:deck-analysed", format!("{:?} has not been analysed", d.track), "analyse the track (it happens when it is added; re-add it)", d.line));
            continue;
        };
        decls.push(Declaration { kind: "deck".into(), name: format!("{} = {} ({:.2} BPM, {})", d.id, set.tracks[ti].file_name, a.tempo, a.key.camelot), defaulted: Vec::new() });
        decks.push(Deck { id: d.id.clone(), track: ti, a, segments: Vec::new(), controls: Vec::new(), effects: Vec::new(), open_sangoma: None, open_pad: None });
    }
    let tempo = match prog.tempo {
        Some((t, line)) => {
            if !(40.0..=300.0).contains(&t) {
                diags.push(Diagnostic::error("rule:tempo", format!("tempo {t} is not a set tempo"), "write a tempo in BPM, e.g. tempo 174", line));
            }
            t
        }
        None => {
            let t = decks.first().map_or(120.0, |d| d.a.tempo);
            diags.push(Diagnostic::warning("rule:tempo", format!("the set states no tempo; it plays at {t:.2} BPM"), format!("write tempo {:.0} at the top", t), 1));
            t
        }
    };
    let bar = 4.0 * 60.0 / tempo * sr;
    if diags.iter().any(|d| d.severity == super::Severity::Error) {
        return (CheckResult::from_diagnostics(diags, decls), None);
    }

    let mut order = 0usize;
    let mut block_times: Vec<(usize, f64)> = Vec::new();
    for block in &prog.blocks {
        let t = match resolve(&block.at, &decks, sr, bar) {
            Ok(t) => t,
            Err(d) => {
                diags.push(d);
                continue;
            }
        };
        if t < -0.5 {
            diags.push(Diagnostic::error(
                "rule:time",
                format!("this block acts at bar {:.2}, before the set starts", t / bar + 1.0),
                "move it to bar 1 or later",
                block.line,
            ));
            continue;
        }
        let t = t.max(0.0);
        block_times.push((block.line, t));
        let at_bar = t / bar + 1.0;
        for st in &block.statements {
            order += 1;
            let (deck_id, line) = match st {
                Statement::Start { deck, line, .. }
                | Statement::Stop { deck, line }
                | Statement::Hold { deck, line, .. }
                | Statement::Release { deck, line }
                | Statement::Sangoma { deck, line, .. }
                | Statement::Pad { deck, line, .. }
                | Statement::Control { deck, line, .. } => (deck.clone(), *line),
            };
            let Some(di) = decks.iter().position(|d| d.id == deck_id) else {
                diags.push(Diagnostic::error("rule:deck", format!("there is no deck {deck_id}"), format!("declare it (deck {deck_id} = \"Track.wav\") or use one of: {}", names(&decks)), line));
                continue;
            };
            match st {
                Statement::Start { at, sync, .. } => {
                    if at.deck != deck_id {
                        diags.push(Diagnostic::error("rule:own-marker", format!("deck {deck_id} cannot start at {}'s marker", at.deck), format!("write {deck_id}: start at {deck_id}.{}", at.marker), line));
                        continue;
                    }
                    let Some((s, _)) = span(&decks[di], &at.marker, line, &mut diags) else { continue };
                    let target = match sync {
                        None => None,
                        Some(None) => Some((tempo, "the set".to_string())),
                        Some(Some(e)) => match decks.iter().find(|d| &d.id == e) {
                            None => {
                                diags.push(Diagnostic::error("rule:deck", format!("there is no deck {e} to sync to"), format!("sync to one of: {}", names(&decks)), line));
                                continue;
                            }
                            Some(d) => match d.tempo_at(t) {
                                Some(bpm) => Some((bpm, format!("deck {e}"))),
                                None => {
                                    diags.push(Diagnostic::error("rule:sync", format!("deck {e} is not playing at bar {at_bar:.2}, so {deck_id} cannot sync to it"), format!("write `sync` to match the set's tempo, or start {e} first"), line));
                                    continue;
                                }
                            },
                        },
                    };
                    let own = decks[di].a.tempo;
                    let rate = match target {
                        Some((bpm, who)) => {
                            let r = bpm / own;
                            if (r - 1.0).abs() > MAX_PITCH + 1e-9 {
                                diags.push(Diagnostic::error(
                                    "rule:sync-range",
                                    format!("{deck_id} is {own:.2} BPM; matching {who} at {bpm:.2} pitches it {:+.1} %, beyond the ±8 % a deck can be pitched", (r - 1.0) * 100.0),
                                    format!("play a track within {:.1}–{:.1} BPM, set the tempo near {own:.0}, or start it without sync", bpm / (1.0 + MAX_PITCH), bpm / (1.0 - MAX_PITCH)),
                                    line,
                                ));
                                continue;
                            }
                            r
                        }
                        None => {
                            if (own - tempo).abs() > 0.05 {
                                diags.push(Diagnostic::warning("rule:drift", format!("{deck_id} plays at its own {own:.2} BPM against the set's {tempo:.2}: it drifts off the bars"), format!("add `, sync` to pitch it to {tempo:.2}"), line));
                            }
                            1.0
                        }
                    };
                    let d = &mut decks[di];
                    d.cut(t);
                    let pos = d.a.bar_time(s as f64);
                    let to = t + (d.a.seconds - pos).max(0.0) / rate * sr;
                    d.segments.push(Segment { from: t, to, pos, rate, looped: None, seamless: false });
                }
                Statement::Stop { .. } => {
                    let d = &mut decks[di];
                    if !d.playing(t) {
                        diags.push(Diagnostic::warning("rule:stop", format!("{deck_id} is not playing at bar {at_bar:.2}"), "remove the stop, or move it to where the deck plays", line));
                    }
                    d.cut(t);
                    d.end_effects(t, true, true);
                }
                Statement::Hold { at, bars, .. } => {
                    if at.deck != deck_id {
                        diags.push(Diagnostic::error("rule:own-marker", format!("deck {deck_id} cannot hold {}'s marker", at.deck), format!("write {deck_id}: hold {deck_id}.{} for {bars} bars", at.marker), line));
                        continue;
                    }
                    let Some((s, e)) = span(&decks[di], &at.marker, line, &mut diags) else { continue };
                    let len = (e - s) as f64;
                    if !(*bars > 0.0) {
                        diags.push(Diagnostic::error("rule:hold", "a hold needs a length", format!("write for 4 bars (up to {len} for {})", at.marker), line));
                        continue;
                    }
                    if *bars > len + 1e-9 {
                        diags.push(Diagnostic::error(
                            "rule:hold-length",
                            format!("{} is {len} bars; a hold of {bars} bars runs past it", at.marker),
                            format!("hold at most {len} bars"),
                            line,
                        ));
                        continue;
                    }
                    let d = &mut decks[di];
                    let Some(seg) = d.segment_at(t).cloned() else {
                        diags.push(Diagnostic::error("rule:hold-playing", format!("{deck_id} is not playing at bar {at_bar:.2}, so there is nothing to hold"), format!("start {deck_id} first ({deck_id}: start at {deck_id}.{})", at.marker), line));
                        continue;
                    };
                    let ls = d.a.bar_time(s as f64);
                    let ll = bars * d.a.bar_seconds();
                    d.cut(t);
                    d.segments.push(Segment { from: t, to: f64::INFINITY, pos: ls, rate: seg.rate, looped: Some((ls, ll)), seamless: false });
                }
                Statement::Release { .. } => {
                    let d = &mut decks[di];
                    match d.segment_at(t).cloned() {
                        Some(seg) if seg.looped.is_some() => {
                            let pos = seg.pos_at(t, sr);
                            d.cut(t);
                            let to = t + (d.a.seconds - pos).max(0.0) / seg.rate * sr;
                            d.segments.push(Segment { from: t, to, pos, rate: seg.rate, looped: None, seamless: true });
                        }
                        _ => diags.push(Diagnostic::warning("rule:release", format!("{deck_id} is not holding at bar {at_bar:.2}"), "remove the release, or move it after the hold", line)),
                    }
                }
                Statement::Sangoma { file, .. } => {
                    decks[di].end_effects(t, true, false);
                    let Some(file) = file else { continue };
                    match (set.sangoma)(file) {
                        Ok(chain) => {
                            let events: Vec<Event> = chain
                                .events
                                .iter()
                                .map(|(b, e)| Event { frame: (b * bar).max(0.0).round() as u64, ..*e })
                                .collect();
                            let d = &mut decks[di];
                            d.effects.push(EffectSpan { from: t, to: f64::INFINITY, label: format!("sangoma \"{file}\""), line, specs: chain.specs, events });
                            d.open_sangoma = Some(d.effects.len() - 1);
                        }
                        Err(e) => diags.push(Diagnostic::error("rule:sangoma", format!("{file}: {e}"), "write the construct in that file (stage x := op(...)), or name another file", line)),
                    }
                }
                Statement::Pad { program, x, y, bars, .. } => {
                    decks[di].end_effects(t, false, true);
                    let Some(program) = program else { continue };
                    let Some(pi) = PROGRAMS.iter().position(|p| p.id == program.as_str() || p.name.eq_ignore_ascii_case(program)) else {
                        let ids: Vec<&str> = PROGRAMS.iter().map(|p| p.id).collect();
                        diags.push(Diagnostic::error("rule:pad-program", format!("the pad has no program `{program}`"), format!("use one of: {}", ids.join(", ")), line));
                        continue;
                    };
                    if !(0.0..=1.0).contains(x) || !(0.0..=1.0).contains(y) {
                        diags.push(Diagnostic::error("rule:pad-position", format!("the pad position x {x} y {y} is off the pad"), "write x and y between 0 and 1", line));
                        continue;
                    }
                    let to = match bars {
                        Some(n) if *n > 0.0 => t + n * bar,
                        Some(_) => {
                            diags.push(Diagnostic::error("rule:pad-length", "the pad needs a length", "write for 4 bars, or leave it out to play until `pad off`", line));
                            continue;
                        }
                        None => f64::INFINITY,
                    };
                    let beat = bar / 4.0;
                    let len = if to.is_finite() { to - t } else { f64::MAX / 4.0 };
                    let moves = [
                        sangoma_dsp::take::Move { frame: 0.0, x: *x, y: *y, touch: 1.0, program: pi as i32 },
                        sangoma_dsp::take::Move { frame: len, x: *x, y: *y, touch: 0.0, program: pi as i32 },
                    ];
                    let take = sangoma_dsp::take::from_moves(&moves, beat, false);
                    let d = &mut decks[di];
                    d.effects.push(EffectSpan {
                        from: t,
                        to,
                        label: format!("pad {} x {x} y {y}", PROGRAMS[pi].id),
                        line,
                        specs: take.stages.into_iter().map(|s| s.spec).collect(),
                        events: take.events,
                    });
                    if !to.is_finite() {
                        d.open_pad = Some(d.effects.len() - 1);
                    }
                }
                Statement::Control { control, value, ramp, swap, .. } => {
                    if !CONTROLS.contains(&control.as_str()) {
                        diags.push(Diagnostic::error("rule:control", format!("a deck has no control `{control}`"), format!("use one of: {}", CONTROLS.join(", ")), line));
                        continue;
                    }
                    let ok = |v: f64, diags: &mut Vec<Diagnostic>| -> bool {
                        if control == "filter" {
                            if !(-1.0..=1.0).contains(&v) {
                                diags.push(Diagnostic::error("rule:control-range", format!("the filter runs from -1 (low-pass) through 0 (open) to 1 (high-pass); {v} is outside it"), "write a filter position between -1 and 1", line));
                                return false;
                            }
                        } else if v > MAX_BOOST_DB + 1e-9 {
                            diags.push(Diagnostic::error("rule:control-range", format!("{control} {v} dB boosts more than a deck can (+{MAX_BOOST_DB} dB)"), format!("write at most +{MAX_BOOST_DB} dB, or -inf to kill"), line));
                            return false;
                        }
                        true
                    };
                    if !ok(*value, &mut diags) || !ramp.map_or(true, |(to, _)| ok(to, &mut diags)) {
                        continue;
                    }
                    if !decks[di].playing(t) {
                        diags.push(Diagnostic::warning("rule:control-silent", format!("{deck_id} is not playing at bar {at_bar:.2}"), "the setting is kept for when it plays; move it if you meant it to be heard now", line));
                    }
                    let (end, to) = match ramp {
                        Some((w, n)) if *n > 0.0 => (*w, t + n * bar),
                        Some(_) => {
                            diags.push(Diagnostic::error("rule:ramp", "a ramp needs a length", "write over 16 bars", line));
                            continue;
                        }
                        None => (*value, t),
                    };
                    decks[di].controls.push(ControlEvent { control: control.clone(), from: t, to, start: *value, end, order, line });
                    if let Some((other, octl, when)) = swap {
                        let Some(oi) = decks.iter().position(|d| &d.id == other) else {
                            diags.push(Diagnostic::error("rule:deck", format!("there is no deck {other} to swap with"), format!("swap with one of: {}", names(&decks)), line));
                            continue;
                        };
                        if !CONTROLS.contains(&octl.as_str()) || (octl == "filter") != (control == "filter") {
                            diags.push(Diagnostic::error("rule:swap", format!("{deck_id}.{control} cannot swap with {other}.{octl}"), format!("swap like with like, e.g. {deck_id}.{control} with {other}.{control}"), line));
                            continue;
                        }
                        let ts = match resolve(when, &decks, sr, bar) {
                            Ok(v) => v.max(0.0),
                            Err(d) => {
                                diags.push(d);
                                continue;
                            }
                        };
                        let mut ended = false;
                        for (x, who) in [(di, &deck_id), (oi, other)] {
                            if !decks[x].playing(ts) {
                                let last = decks[x].segments.iter().map(|s| s.to).fold(0.0, f64::max);
                                diags.push(Diagnostic::error(
                                    "rule:swap-ended",
                                    format!("the swap at bar {:.2} comes after {who} has stopped", ts / bar + 1.0),
                                    if last > 0.0 && last.is_finite() { format!("swap at or before bar {:.2}, where {who} stops", last / bar + 1.0) } else { format!("start {who} before the swap") },
                                    line,
                                ));
                                ended = true;
                            }
                        }
                        if ended {
                            continue;
                        }
                        let mine = control_at(&decks[di].controls, control, ts - 0.5);
                        let theirs = control_at(&decks[oi].controls, octl, ts - 0.5);
                        order += 1;
                        decks[di].controls.push(ControlEvent { control: control.clone(), from: ts, to: ts, start: theirs, end: theirs, order, line });
                        decks[oi].controls.push(ControlEvent { control: octl.clone(), from: ts, to: ts, start: mine, end: mine, order, line });
                    }
                }
            }
        }
    }

    // a hold that is never released holds to the end of the set
    let mut last = 0f64;
    for d in &decks {
        for s in &d.segments {
            if s.to.is_finite() {
                last = last.max(s.to);
            } else {
                last = last.max(s.from);
            }
        }
    }
    let length = last.max(bar);
    for d in decks.iter_mut() {
        if let Some(s) = d.segments.iter().find(|s| !s.to.is_finite()) {
            diags.push(Diagnostic::warning("rule:hold-open", format!("{} holds from bar {:.2} to the end of the set", d.id, s.from / bar + 1.0), format!("release it ({}: release) where it should go on", d.id), 1));
        }
        for s in d.segments.iter_mut() {
            if !s.to.is_finite() {
                s.to = length.max(s.from + bar);
            }
        }
        for e in d.effects.iter_mut() {
            if !e.to.is_finite() {
                e.to = d.segments.iter().map(|s| s.to).fold(e.from, f64::max);
            }
        }
    }
    let length = decks.iter().flat_map(|d| d.segments.iter().map(|s| s.to)).fold(length, f64::max);

    let result = CheckResult::from_diagnostics(diags, decls);
    if !result.accepted {
        return (result, None);
    }
    let timeline = Timeline {
        tempo,
        sample_rate: set.sample_rate,
        bar_frames: bar,
        length,
        blocks: block_times,
        decks: decks
            .into_iter()
            .map(|d| DeckPlan { id: d.id, track: d.track, track_id: set.tracks[d.track].id.to_string(), segments: d.segments, controls: d.controls, effects: d.effects })
            .collect(),
    };
    (result, Some(timeline))
}

fn names(decks: &[Deck]) -> String {
    decks.iter().map(|d| d.id.as_str()).collect::<Vec<_>>().join(", ")
}

/// A marker's (or group's) bars on a deck, or a refusal naming the markers
/// it has.
fn span(d: &Deck, marker: &str, line: usize, diags: &mut Vec<Diagnostic>) -> Option<(u32, u32)> {
    match d.a.span(marker) {
        Some(s) => Some(s),
        None => {
            diags.push(Diagnostic::error(
                "rule:marker",
                format!("deck {} has no marker `{marker}`", d.id),
                format!("its markers are: {}", d.a.names().join(", ")),
                line,
            ));
            None
        }
    }
}

/// A time in set frames.
fn resolve(t: &Time, decks: &[Deck], sr: f64, bar: f64) -> Result<f64, Diagnostic> {
    let base = match &t.anchor {
        Anchor::Bar(n) => (n - 1.0) * bar,
        Anchor::Marker { deck, marker, end } => {
            let Some(d) = decks.iter().find(|d| &d.id == deck) else {
                let ids: Vec<&str> = decks.iter().map(|d| d.id.as_str()).collect();
                return Err(Diagnostic::error("rule:deck", format!("there is no deck {deck}"), format!("use one of: {}", ids.join(", ")), t.line));
            };
            let Some((s, e)) = d.a.span(marker) else {
                return Err(Diagnostic::error("rule:marker", format!("deck {deck} has no marker `{marker}`"), format!("its markers are: {}", d.a.names().join(", ")), t.line));
            };
            let b = if *end { e } else { s };
            let at = d.a.bar_time(b as f64);
            match d.reaches(at, sr) {
                Some(f) => f,
                None => {
                    let what = if *end { format!("the end of {marker}") } else { marker.clone() };
                    return Err(Diagnostic::error(
                        "rule:marker-reached",
                        format!("deck {deck} never reaches {what} as the set stands"),
                        if d.segments.is_empty() {
                            format!("start {deck} first, at or before {marker} ({deck}: start at {deck}.{marker})")
                        } else {
                            format!("start {deck} at a marker before {marker}, or anchor this block on a bar (at bar N)")
                        },
                        t.line,
                    ));
                }
            }
        }
    };
    Ok(base + t.offset_bars * bar)
}

/// The language's reference, for prompts: what can be written, and the
/// pad's programs.
pub fn reference() -> String {
    let programs: Vec<String> = PROGRAMS.iter().map(|p| format!("{} ({}: x {}, y {})", p.id, p.name, p.x, p.y)).collect();
    format!(
        "The mix language (.mix). A set plays whole tracks on decks.\n\
         Top level: set \"name\" / tempo BPM / deck NAME = \"file name\" / at TIME {{ statements }}.\n\
         TIME: bar N (set bars from 1) | DECK.MARKER (when the deck reaches the marker's start) | DECK.MARKER.end, \
         optionally + N bars / - N bars / + N beats.\n\
         Deck statements (one per line):\n\
         \x20 D: start at D.MARKER [, sync]      -- play from the marker; sync pitches it to the set tempo (at most ±8 %); sync E matches deck E\n\
         \x20 D: stop\n\
         \x20 D: hold D.MARKER for N bars        -- jump to the marker and loop its first N bars (N at most the section's length)\n\
         \x20 D: release                         -- leave the loop and play on\n\
         \x20 D: sangoma \"file.sgn\" | D: sangoma off\n\
         \x20 D: pad PROGRAM x X y Y [for N bars] | D: pad off   -- X, Y in 0..1\n\
         \x20 D.CONTROL: V [to W over N bars] [, swap with E.CONTROL at TIME]\n\
         Controls: gain, low, mid, high in dB (-inf kills, at most +6), filter -1 (low-pass) .. 0 (open) .. 1 (high-pass).\n\
         A swap exchanges the two controls' values at that time (a bass swap: b.low: -inf, swap with a.low at a.break1).\n\
         Pad programs: {}.\n\
         Comments start with --. Blocks are read top to bottom; a marker time is when the deck, as the blocks above have it playing, reaches it.",
        programs.join("; ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machtig::analysis::{BarLevel, Key, Marker};
    use crate::machtig::plan::{SgnChain, TrackView};

    fn track(tempo: f64, sections: &[(&str, &str, u32)]) -> Analysis {
        let mut markers = Vec::new();
        let mut bar = 1;
        for (id, kind, n) in sections {
            let c: Vec<char> = id.chars().collect();
            let lettered = c.len() > 2 && c[c.len() - 1].is_ascii_lowercase() && c[c.len() - 2].is_ascii_digit();
            let group = if lettered { id[..id.len() - 1].to_string() } else { id.to_string() };
            markers.push(Marker { id: id.to_string(), kind: kind.to_string(), group, start_bar: bar, end_bar: bar + n });
            bar += n;
        }
        let bar_s = 240.0 / tempo;
        Analysis {
            version: 1,
            seconds: (bar - 1) as f64 * bar_s + 0.5,
            tempo,
            first_beat: 0.0,
            grid_strength: 0.5,
            key: Key { name: "F minor".into(), camelot: "4A".into(), confidence: 0.1 },
            markers,
            bars: vec![BarLevel { rms_db: -10.0, low: 0.3 }; (bar - 1) as usize],
            edited: false,
        }
    }

    fn view<'a>(tracks: &'a [(&'a str, Analysis)], sgn: &'a dyn Fn(&str) -> Result<SgnChain, String>) -> SetView<'a> {
        SetView {
            sample_rate: 44_100,
            tracks: tracks.iter().map(|(f, a)| TrackView { id: f, name: f, file_name: f, analysis: Some(a) }).collect(),
            sangoma: sgn,
        }
    }

    fn no_sgn(_: &str) -> Result<SgnChain, String> {
        Err("no such file".into())
    }

    fn tracks() -> Vec<(&'static str, Analysis)> {
        vec![
            ("A.wav", track(174.0, &[("intro", "intro", 32), ("build1", "build", 8), ("drop1a", "drop", 16), ("drop1b", "drop", 16), ("break1", "break", 16), ("drop2", "drop", 16), ("outro", "outro", 16)])),
            ("B.wav", track(172.0, &[("intro", "intro", 32), ("drop1", "drop", 32), ("outro", "outro", 16)])),
            ("C.wav", track(140.0, &[("intro", "intro", 16), ("drop1", "drop", 16)])),
        ]
    }

    fn errors(r: &CheckResult) -> Vec<String> {
        r.diagnostics.iter().filter(|d| d.severity == super::super::Severity::Error).map(|d| format!("{}: {} -- {}", d.rule, d.message, d.remedy)).collect()
    }

    const SET: &str = r#"
set "friday"
tempo 174
deck a = "A.wav"
deck b = "B.wav"
at bar 1 {
  a: start at a.intro, sync
}
-- bring b in over the end of a's first drop, bass swap at the break
at a.drop1b.end - 16 bars {
  b: start at b.intro, sync a
  b.low: -inf, swap with a.low at a.break1
  a.high: 0 to -6 dB over 8 bars
}
at a.drop2 {
  a: hold a.drop2 for 4 bars
  a: pad repeat x 0.6 y 0.3 for 4 bars
}
at a.drop2 + 8 bars {
  a: release
}
"#;

    #[test]
    fn the_design_example_checks_and_resolves_its_times() {
        let t = tracks();
        let (r, tl) = check(SET, &view(&t, &no_sgn));
        assert!(r.accepted, "{:?}", errors(&r));
        let tl = tl.unwrap();
        let bar = tl.bar_frames;
        let a = &tl.decks[0];
        let b = &tl.decks[1];
        // a plays from bar 1; drop1b ends at its bar 73 = set bar 73
        assert_eq!(a.segments[0].from, 0.0);
        let b_in = b.segments[0].from / bar + 1.0;
        assert!((b_in - 57.0).abs() < 1e-6, "b comes in at bar {b_in}");
        // b is pitched from 172 to 174
        assert!((b.segments[0].rate - 174.0 / 172.0).abs() < 1e-12);
        // the swap at a.break1 (set bar 73): b's low was killed, a's open;
        // they exchange there
        let swap_at = 72.0 * bar;
        assert_eq!(control_at(&b.controls, "low", swap_at - 1.0), f64::NEG_INFINITY);
        assert_eq!(control_at(&a.controls, "low", swap_at - 1.0), 0.0);
        assert_eq!(control_at(&a.controls, "low", swap_at + 1.0), f64::NEG_INFINITY);
        assert_eq!(control_at(&b.controls, "low", swap_at + 1.0), 0.0);
        // a's highs ramp down from where b comes in
        // (set bar 61 begins 60 bars in: halfway down the 8-bar ramp from bar 57)
        let h = control_at(&a.controls, "high", 60.0 * bar);
        assert!((h + 3.0).abs() < 1e-9, "high at bar 61: {h}; {:?}", a.controls);
        // the hold: a jumps to drop2 at bar 89 and loops 4 bars until 97
        let hold = a.segments.iter().find(|s| s.looped.is_some()).unwrap();
        assert!((hold.from / bar + 1.0 - 89.0).abs() < 1e-6);
        assert!((hold.to / bar + 1.0 - 97.0).abs() < 1e-6);
        let rel = a.segments.last().unwrap();
        assert!(rel.seamless);
        // after the release a continues from the loop's position: 8 bars of a
        // 4-bar loop is back at the loop's start
        let (ls, len) = hold.looped.unwrap();
        let d = (rel.pos - ls).rem_euclid(len);
        assert!(d.min(len - d) < 1e-6, "{d}");
        assert_eq!(a.effects.len(), 1);
    }

    #[test]
    fn impossible_sets_are_refused_with_a_way_forward() {
        let t = tracks();
        let cases: &[(&str, &str)] = &[
            ("deck a = \"Missing.wav\"", "rule:deck-track"),
            ("deck a = \"A.wav\"\nat bar 1 { a: start at a.drop9 }", "rule:marker"),
            ("deck c = \"C.wav\"\ntempo 174\nat bar 1 { c: start at c.intro, sync }", "rule:sync-range"),
            ("deck a = \"A.wav\"\nat bar 1 { a: start at a.intro }\nat bar 2 { a: hold a.drop2 for 32 bars }", "rule:hold-length"),
            ("deck a = \"A.wav\"\nat bar 1 { a: hold a.drop2 for 4 bars }", "rule:hold-playing"),
            ("deck a = \"A.wav\"\ndeck b = \"B.wav\"\nat bar 1 { a: start at a.outro\n b: start at b.intro\n b.low: 0, swap with a.low at bar 40 }", "rule:swap-ended"),
            ("deck a = \"A.wav\"\nat bar 1 { a: start at a.intro\n a.low: 9 }", "rule:control-range"),
            ("deck a = \"A.wav\"\nat bar 1 { a: start at a.intro\n a.filter: 2 }", "rule:control-range"),
            ("deck a = \"A.wav\"\nat bar 1 { a: start at a.intro\n a: pad wobble x 0.5 y 0.5 }", "rule:pad-program"),
            ("deck a = \"A.wav\"\nat a.drop1a - 64 bars { a: start at a.intro }", "rule:marker-reached"),
            ("deck a = \"A.wav\"\nat bar 1 { a: start at a.intro }\nat a.drop1a - 64 bars { a: stop }", "rule:time"),
            ("deck a = \"A.wav\"\ndeck b = \"B.wav\"\nat bar 1 { b: start at a.intro }", "rule:own-marker"),
            ("deck a = \"A.wav\"\nat bar 1 { z: start at z.intro }", "rule:deck"),
            ("deck a = \"A.wav\"\nat bar 1 { a: start at a.intro\n a.bass: 0 }", "rule:control"),
            ("deck a = \"A.wav\"\nat bar 1 { a: sangoma \"pads/none.sgn\" }", "rule:sangoma"),
        ];
        for (src, rule) in cases {
            let (r, tl) = check(src, &view(&t, &no_sgn));
            assert!(!r.accepted && tl.is_none(), "{src:?} should be refused");
            let e = r.diagnostics.iter().find(|d| d.rule == *rule);
            assert!(e.is_some(), "{src:?}: wanted {rule}, got {:?}", errors(&r));
            assert!(!e.unwrap().remedy.is_empty());
        }
    }

    #[test]
    fn syntax_errors_say_what_to_write() {
        for src in ["deck a \"A.wav\"", "at bar 1 { a: dance }", "at bar 1 { a: start at a.intro", "at bar x { }", "at bar 1 { a.low: -inf to 0 over 16 }", "hello"] {
            let e = parse(src).unwrap_err();
            assert_eq!(e.rule, "syntax", "{src}");
            assert!(!e.remedy.is_empty());
        }
    }

    #[test]
    fn group_markers_and_ends_resolve() {
        let t = tracks();
        let src = "tempo 174\ndeck a = \"A.wav\"\nat bar 1 { a: start at a.intro, sync }\nat a.drop1.end { a: stop }";
        let (r, tl) = check(src, &view(&t, &no_sgn));
        assert!(r.accepted, "{:?}", errors(&r));
        let tl = tl.unwrap();
        // drop1 (= drop1a + drop1b) ends at bar 73
        assert!((tl.decks[0].segments[0].to / tl.bar_frames + 1.0 - 73.0).abs() < 1e-6);
    }
}
