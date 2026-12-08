//! sangoma (`.sgn`): constructing material against declared targets.
//!
//! A program declares what the finished sound must satisfy and the
//! resolution at which each requirement is asserted. The checker answers a
//! question a procedure never poses: is this reachable at this resolution?
//! If not, the refusal names the depth that would be required.
//!
//! The rules enforced here are physical -- headroom, latency, resolution,
//! reachability. Everything above them is composable and unjudged: a
//! compiler that refused on taste would enforce its author's present
//! opinions and obstruct the misuse that makes new sounds.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::{composite_power, rungs_required, CheckResult, Declaration, Diagnostic};
use super::lexer::{lex, TokKind, Token};
use sangoma_dsp::catalogue::{operator, Param, Signal, OPERATORS};

pub const KEYWORDS: &[&str] = &[
    "floor", "medium", "species", "source", "motion", "construct", "stage",
    "chain", "assemble", "from", "target", "via", "rung", "at", "observe",
    "assert", "emit", "let", "as", "ceiling", "gain", "latency", "into", "pad",
    "set", "to", "bar",
];

pub fn keywords() -> HashSet<&'static str> {
    KEYWORDS.iter().copied().collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TargetItem {
    pub name: String,
    pub relation: String,
    pub magnitude: f64,
    pub floor: f64,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stage {
    pub name: String,
    /// Declared gain in dB, when stated.
    pub gain_db: Option<f64>,
    /// Declared latency in samples, when stated.
    pub latency: Option<u32>,
    /// The CLAP plugin id this stage renders through, when bound. A stage
    /// with no binding is reachability-checked but not renderable.
    pub clap_id: Option<String>,
    /// The operator, for `stage x := op(...)`. A bare `stage x` names a
    /// step of the ladder and makes no sound of its own.
    #[serde(default)]
    pub op: Option<OpCall>,
    #[serde(default)]
    pub line: usize,
}

/// `op(word, name: value#floor, ...)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpCall {
    pub name: String,
    /// Positional words: a filter's mode, `follow`'s channels, a species.
    pub words: Vec<String>,
    pub args: Vec<Arg>,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Arg {
    pub name: String,
    pub value: f64,
    /// The resolution the writer stated; `None` means the operator's own.
    pub floor: Option<f64>,
    pub line: usize,
}

/// Where a construct's material comes from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "lowercase")]
pub enum Input {
    /// A track's audio.
    Track(String),
    /// A MIDI clip: pitch and level, no audio.
    Midi(String),
}

/// Where its output goes: back onto a track, or onto a new one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "lowercase")]
pub enum Output {
    Track(String),
    New,
}

/// `set stage.param value#floor at bar N`: one point of a take.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetLine {
    pub stage: String,
    pub param: String,
    pub value: f64,
    pub floor: Option<f64>,
    /// 1-based, as the ruler counts; 50.25 is a beat into bar 50 in 4/4.
    pub bar: f64,
    pub line: usize,
}

/// `pad construct { x -> stage.param from a to b [exp] ... }`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PadBlock {
    pub construct: String,
    pub maps: Vec<PadMap>,
    pub line: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PadMap {
    /// `x`, `y` or `touch`, each 0..1.
    pub axis: String,
    pub stage: String,
    pub param: String,
    pub from: f64,
    pub to: f64,
    /// Exponential sweep, for frequencies and times.
    pub exp: bool,
    pub line: usize,
}

pub const PAD_AXES: &[&str] = &["x", "y", "touch"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rung {
    pub name: String,
    pub power: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Construct {
    pub name: String,
    pub stages: Vec<Stage>,
    pub targets: Vec<TargetItem>,
    pub ladder: Vec<Rung>,
    pub line: usize,
    /// `from track(...)` or `from midi(...)`. Without it the construct
    /// binds by name to a bounce (master, a bus, a track), as before.
    #[serde(default)]
    pub input: Option<Input>,
    #[serde(default)]
    pub output: Option<Output>,
    #[serde(default)]
    pub sets: Vec<SetLine>,
    /// `bars A to B`: what a render covers, from the start of bar A to the
    /// end of bar B (bars from 1).
    #[serde(default)]
    pub bars: Option<(f64, f64)>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Program {
    pub ambient_floor: Option<f64>,
    pub species: HashMap<String, HashMap<String, f64>>,
    /// Ceiling declared on the medium, in dBFS.
    pub ceiling_db: Option<f64>,
    pub constructs: Vec<Construct>,
    #[serde(default)]
    pub pads: Vec<PadBlock>,
}

struct Parser {
    toks: Vec<Token>,
    i: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.toks[self.i]
    }
    fn next(&mut self) -> Token {
        let t = self.toks[self.i].clone();
        if self.i + 1 < self.toks.len() {
            self.i += 1;
        }
        t
    }
    fn accept(&mut self, text: &str) -> bool {
        if self.peek().text == text {
            self.next();
            true
        } else {
            false
        }
    }
    fn expect(&mut self, text: &str) -> Result<Token, Diagnostic> {
        if self.peek().text == text {
            Ok(self.next())
        } else {
            let t = self.peek().clone();
            Err(Diagnostic::error(
                "syntax",
                format!("expected {:?}, found {:?}", text, t.text),
                format!("insert {text:?}"),
                t.line,
            ))
        }
    }
    fn syntax(&self, message: impl Into<String>, remedy: impl Into<String>) -> Diagnostic {
        Diagnostic::error("syntax", message, remedy, self.peek().line)
    }
    /// A name: an identifier, or a keyword used as one.
    fn name(&mut self, what: &str, example: &str) -> Result<String, Diagnostic> {
        match self.peek().kind {
            TokKind::Ident | TokKind::Keyword => Ok(self.next().text),
            _ => Err(self.syntax(
                format!("expected {what}, found {:?}", self.peek().text),
                format!("write {example}"),
            )),
        }
    }
    /// A number and the resolution it was written with, if any.
    fn number(&mut self, what: &str, example: &str) -> Result<(f64, Option<f64>), Diagnostic> {
        let t = self.peek().clone();
        match (t.kind, t.value) {
            (TokKind::Num, Some(v)) => {
                self.next();
                Ok((v, t.floor))
            }
            _ => Err(self.syntax(
                format!("expected {what}, found {:?}", t.text),
                format!("write {example}"),
            )),
        }
    }
    /// `(id)`, where the id may be quoted or written with hyphens and dots:
    /// `track(top-synth)`, `track("top synth")`.
    fn paren_id(&mut self, what: &str) -> Result<String, Diagnostic> {
        self.expect("(")?;
        let mut id = String::new();
        while self.peek().text != ")" {
            if self.peek().kind == TokKind::Eof {
                return Err(self.syntax(format!("unterminated {what}(…)"), "close it with `)`"));
            }
            id.push_str(&self.next().text);
        }
        self.next();
        if id.is_empty() {
            return Err(self.syntax(
                format!("{what}() names nothing"),
                format!("write the {what}'s id, e.g. {what}(top-synth)"),
            ));
        }
        Ok(id)
    }
    /// `stage.param`.
    fn reference(&mut self) -> Result<(String, String), Diagnostic> {
        let stage = self.name("a stage", "cut.cutoff")?;
        self.expect(".")?;
        let param = self.name("a parameter", "cut.cutoff")?;
        Ok((stage, param))
    }
}

/// `op(word, name: value#floor, ...)`, after the `:=`.
fn parse_op(p: &mut Parser) -> Result<OpCall, Diagnostic> {
    let line = p.peek().line;
    let name = p.name("an operator", "filter(low, cutoff: 1800#10)")?;
    let mut words = Vec::new();
    let mut args = Vec::new();
    p.expect("(")?;
    while !p.accept(")") {
        if p.peek().kind == TokKind::Eof {
            return Err(Diagnostic::error(
                "syntax",
                format!("unterminated {name}(…)"),
                "close the operator's arguments with `)`",
                line,
            ));
        }
        let t = p.peek().clone();
        if t.kind == TokKind::Num {
            return Err(p.syntax(
                format!("{name}: a number needs a parameter name"),
                format!("write it as name: {}", t.text),
            ));
        }
        let word = p.name("a word or a parameter", "cutoff: 1800#10")?;
        if p.accept(":") {
            if matches!(p.peek().kind, TokKind::Ident | TokKind::Keyword) {
                // `mode: low` -- a word written with its name
                words.push(p.next().text);
            } else {
                let (value, floor) = p.number("a value", &format!("{word}: 0.5#0.01"))?;
                args.push(Arg { name: word, value, floor, line: t.line });
            }
        } else {
            words.push(word);
        }
        if !p.accept(",") && p.peek().text != ")" {
            return Err(p.syntax(
                format!("{name}: expected `,` or `)`, found {:?}", p.peek().text),
                "separate the arguments with commas",
            ));
        }
    }
    Ok(OpCall { name, words, args, line })
}

/// `pad construct { x -> stage.param from a to b [exp] ... }`.
fn parse_pad(p: &mut Parser) -> Result<PadBlock, Diagnostic> {
    let line = p.peek().line;
    p.expect("pad")?;
    let construct = p.name("the construct the pad plays", "pad lead { … }")?;
    p.expect("{")?;
    let mut maps = Vec::new();
    while !p.accept("}") {
        if p.peek().kind == TokKind::Eof {
            return Err(Diagnostic::error(
                "syntax",
                format!("unterminated pad {construct:?}"),
                "close the pad with `}`",
                line,
            ));
        }
        let mline = p.peek().line;
        let axis = p.name("an axis", "x -> cut.cutoff from 200 to 8000 exp")?;
        p.expect("->")?;
        let (stage, param) = p.reference()?;
        p.expect("from")?;
        let (from, _) = p.number("where the axis starts", "from 200")?;
        p.expect("to")?;
        let (to, _) = p.number("where the axis ends", "to 8000")?;
        let exp = p.peek().text == "exp" && {
            p.next();
            true
        };
        maps.push(PadMap { axis, stage, param, from, to, exp, line: mline });
    }
    Ok(PadBlock { construct, maps, line })
}

pub fn parse(source: &str) -> Result<Program, Diagnostic> {
    let toks = lex(source, &keywords()).map_err(|e| {
        Diagnostic::error(
            "rule:floor-positivity",
            e.message.clone(),
            "state a strictly positive resolution",
            e.line,
        )
    })?;
    let mut p = Parser { toks, i: 0 };
    let mut prog = Program::default();

    while p.peek().kind != TokKind::Eof {
        let t = p.peek().clone();
        match t.text.as_str() {
            "floor" => {
                p.next();
                let num = p.next();
                let v = num.value.unwrap_or(0.0);
                if !(v > 0.0) {
                    return Err(Diagnostic::error(
                        "rule:floor-positivity",
                        "the ambient floor must be strictly positive",
                        "declare the resolution your render path delivers",
                        t.line,
                    ));
                }
                prog.ambient_floor = Some(v);
            }
            "species" | "medium" => {
                let is_medium = t.text == "medium";
                p.next();
                let name = p.next().text;
                let mut fields = HashMap::new();
                p.expect("{")?;
                let mut depth = 1;
                while depth > 0 && p.peek().kind != TokKind::Eof {
                    let tk = p.next();
                    match tk.text.as_str() {
                        "{" => depth += 1,
                        "}" => depth -= 1,
                        _ => {
                            if p.peek().text == ":" {
                                p.next();
                                let val = p.next();
                                if let Some(v) = val.value {
                                    fields.insert(tk.text.clone(), v);
                                    if is_medium && tk.text == "ceiling" {
                                        prog.ceiling_db = Some(v);
                                    }
                                }
                            }
                        }
                    }
                }
                prog.species.insert(name, fields);
            }
            "construct" => prog.constructs.push(parse_construct(&mut p)?),
            "pad" => prog.pads.push(parse_pad(&mut p)?),
            _ => {
                p.next();
            }
        }
    }
    Ok(prog)
}

fn parse_construct(p: &mut Parser) -> Result<Construct, Diagnostic> {
    let line = p.peek().line;
    p.expect("construct")?;
    let name = p.next().text;
    let mut input = None;
    let mut output = None;
    let mut bars = None;
    loop {
        if p.peek().text == "bars" {
            p.next();
            let (a, _) = p.number("the first bar", "bars 66 to 69")?;
            p.expect("to")?;
            let (b, _) = p.number("the last bar", "bars 66 to 69")?;
            bars = Some((a, b));
        } else if p.accept("from") {
            let kind = p.name("track or midi", "from track(top-synth)")?;
            let id = p.paren_id(&kind)?;
            input = Some(match kind.as_str() {
                "track" => Input::Track(id),
                "midi" => Input::Midi(id),
                other => {
                    return Err(Diagnostic::error(
                        "syntax",
                        format!("a construct takes its input from a track or a midi clip, not {other:?}"),
                        "write from track(id) or from midi(id)",
                        line,
                    ))
                }
            });
        } else if p.accept("into") {
            if p.accept("new") {
                output = Some(Output::New);
            } else {
                let kind = p.name("track or new", "into new")?;
                if kind != "track" {
                    return Err(Diagnostic::error(
                        "syntax",
                        format!("a construct prints into a track or a new track, not {kind:?}"),
                        "write into track(id) or into new",
                        line,
                    ));
                }
                output = Some(Output::Track(p.paren_id("track")?));
            }
        } else {
            break;
        }
    }
    p.expect("{")?;
    let mut stages = Vec::new();
    let mut targets = Vec::new();
    let mut ladder = Vec::new();
    let mut sets = Vec::new();

    while !p.accept("}") {
        if p.peek().kind == TokKind::Eof {
            return Err(Diagnostic::error(
                "syntax",
                format!("unterminated construct {name:?}"),
                "close the construct with `}`",
                line,
            ));
        }
        let t = p.peek().clone();
        match t.text.as_str() {
            "stage" => {
                p.next();
                let sname = p.next().text;
                let op = if p.accept(":=") { Some(parse_op(p)?) } else { None };
                let mut gain_db = None;
                let mut latency = None;
                let mut clap_id = None;
                // optional trailing declarations: gain <db>, latency <samples>, clap <plugin-id>
                loop {
                    if p.accept("gain") {
                        gain_db = p.next().value;
                    } else if p.accept("latency") {
                        latency = p.next().value.map(|v| v as u32);
                    } else if p.accept("clap") {
                        clap_id = Some(p.next().text);
                    } else {
                        break;
                    }
                }
                stages.push(Stage { name: sname, gain_db, latency, clap_id, op, line: t.line });
            }
            "set" => {
                p.next();
                let (stage, param) = p.reference()?;
                let (value, floor) = p.number("a value", "set cut.cutoff 1200#10 at bar 50.25")?;
                p.expect("at")?;
                p.expect("bar")?;
                let (bar, _) = p.number("a bar", "at bar 50.25")?;
                sets.push(SetLine { stage, param, value, floor, bar, line: t.line });
            }
            "target" => {
                p.next();
                p.expect("{")?;
                while !p.accept("}") {
                    if p.peek().kind == TokKind::Eof {
                        return Err(Diagnostic::error(
                            "syntax",
                            "unterminated target block",
                            "close the block with `}`",
                            line,
                        ));
                    }
                    let item = p.next();
                    let rel = p.next().text;
                    let num = p.next();
                    if num.kind != TokKind::Num {
                        return Err(Diagnostic::error(
                            "syntax",
                            "a target needs a magnitude",
                            "write e.g. crest >= 6.0#0.5",
                            item.line,
                        ));
                    }
                    let Some(floor) = num.floor else {
                        return Err(Diagnostic::error(
                            "rule:floor-on-target",
                            format!("target `{}` states no resolution", item.text),
                            "annotate the magnitude, e.g. 6.0#0.5, so the claim is \
                             checkable",
                            item.line,
                        ));
                    };
                    targets.push(TargetItem {
                        name: item.text,
                        relation: rel,
                        magnitude: num.value.unwrap_or(0.0),
                        floor,
                        line: item.line,
                    });
                }
            }
            "via" => {
                p.next();
                p.expect("{")?;
                while !p.accept("}") {
                    if p.peek().kind == TokKind::Eof {
                        return Err(Diagnostic::error(
                            "syntax",
                            "unterminated via clause",
                            "close the clause with `}`",
                            line,
                        ));
                    }
                    if p.accept("rung") {
                        let rname = p.next().text;
                        let mut power = 0.0;
                        if p.accept("at") {
                            power = p.next().value.unwrap_or(0.0);
                        }
                        ladder.push(Rung { name: rname, power });
                    } else {
                        p.next();
                    }
                }
            }
            _ => {
                p.next();
            }
        }
    }
    Ok(Construct { name, stages, targets, ladder, line, input, output, sets, bars })
}

/// Peak level after a chain of declared gains, and whether it clears.
pub fn headroom(gains_db: &[f64], ceiling_db: f64) -> (f64, bool) {
    let peak: f64 = gains_db.iter().sum();
    (peak, peak <= ceiling_db)
}

/// Detectability: a stage is observable within an assembly iff tau < 1.
pub fn detectability(thickness: f64, extent: f64) -> f64 {
    if extent <= 0.0 {
        f64::INFINITY
    } else {
        thickness / extent
    }
}

pub fn check(
    prog: &Program,
    required_power: f64,
    backend_resolution: f64,
) -> CheckResult {
    let mut diags = Vec::new();
    let mut decls = Vec::new();

    match prog.ambient_floor {
        None => diags.push(Diagnostic::error(
            "rule:floor-declared",
            "no ambient floor was declared",
            "add a `floor` declaration",
            1,
        )),
        Some(floor) => {
            if backend_resolution > floor {
                diags.push(Diagnostic::error(
                    "rule:floor-negotiation",
                    format!(
                        "declared floor {floor} is finer than the render path can \
                         resolve ({backend_resolution})"
                    ),
                    "coarsen the floor, or render at higher resolution",
                    1,
                ));
            }
        }
    }

    for c in &prog.constructs {
        decls.push(Declaration {
            kind: "construct".into(),
            name: c.name.clone(),
            defaulted: if c.ladder.is_empty() {
                vec!["via".into()]
            } else {
                Vec::new()
            },
        });

        if c.targets.is_empty() {
            // material made from a track is judged by ear first; a construct
            // bound to a bounce exists to state its targets
            let make = if c.input.is_some() { Diagnostic::warning } else { Diagnostic::error };
            diags.push(make(
                "rule:target-required",
                format!("construct `{}` declares no target", c.name),
                "state what the finished sound must satisfy",
                c.line,
            ));
        }

        // A target may not claim a resolution finer than the instruments
        // support: that would assert a distinction nothing delivers.
        if let Some(floor) = prog.ambient_floor {
            for t in &c.targets {
                if t.floor < floor {
                    diags.push(Diagnostic::error(
                        "rule:over-claim",
                        format!(
                            "target `{}` claims resolution {}, finer than the \
                             ambient floor {}",
                            t.name, t.floor, floor
                        ),
                        "coarsen the target, or declare a finer floor your tools support",
                        t.line,
                    ));
                }
            }
        }

        // Reachability, with the required depth named on failure.
        if !c.ladder.is_empty() {
            let attainable = composite_power(c.ladder.iter().map(|r| r.power));
            if attainable < required_power {
                let best = c.ladder.iter().map(|r| r.power).fold(0.0_f64, f64::max);
                let remedy = match rungs_required(required_power, best) {
                    Some(n) => format!(
                        "{n} rungs at the strongest available power ({best}) would \
                         reach it"
                    ),
                    None => "no finite depth reaches this target with these stages"
                        .to_string(),
                };
                diags.push(Diagnostic::error(
                    "rule:reachability",
                    format!(
                        "construct `{}` attains {attainable:.4} of a required \
                         {required_power}",
                        c.name
                    ),
                    remedy,
                    c.line,
                ));
            }
        }

        // Headroom: a chain whose declared gains breach the ceiling clips.
        let gains: Vec<f64> = c.stages.iter().filter_map(|s| s.gain_db).collect();
        if !gains.is_empty() {
            let ceiling = prog.ceiling_db.unwrap_or(-1.0);
            let (peak, clears) = headroom(&gains, ceiling);
            if !clears {
                diags.push(Diagnostic::error(
                    "rule:headroom",
                    format!(
                        "declared gains sum to {peak:+.2} dB against a ceiling of \
                         {ceiling:+.2} dB"
                    ),
                    format!(
                        "reduce total gain by at least {:.2} dB, or raise the ceiling",
                        peak - ceiling
                    ),
                    c.line,
                ));
            }
        }

        // Latency is reported rather than refused: it must be compensated,
        // not avoided.
        let latency: u32 = c.stages.iter().filter_map(|s| s.latency).sum();
        if latency > 0 {
            diags.push(Diagnostic::warning(
                "rule:latency",
                format!("chain introduces {latency} samples of latency"),
                "compensate downstream, or account for it in the arrangement",
                c.line,
            ));
        }
    }

    for c in &prog.constructs {
        check_operators(prog, c, &mut diags, &mut decls);
    }
    check_pads(prog, &mut diags, &mut decls);

    CheckResult::from_diagnostics(diags, decls)
}

/// The operators and the grammar that uses them, from the catalogue, for a
/// model that writes `.sgn`: one line per operator, with ranges and
/// resolutions, so what it writes is what the checker accepts.
pub fn operator_reference() -> String {
    let mut out = String::from(
        "sangoma operators (stage <name> := <operator>(<words>, <param>: <value>#<resolution>, ...))\n\
         - construct <name> from track(<track id>) | from midi(<clip id>) [into new | into track(<id>)] [bars <A> to <B>] { stages, set lines, target, via }\n\
         - a construct from a track renders over bars A to B into its own track (or the into track, or a new one); every operator has `on` 0..1, how far it is engaged\n\
         - set <stage>.<param> <value>#<resolution> at bar <N>   one point of a pad take (bars from 1)\n\
         - pad <construct> { x -> <stage>.<param> from <a> to <b> [exp]   y -> ...   touch -> ... }   the trackpad: x, y and touch run 0..1\n\
         - audio flows between stages; follow turns audio into pitch and level, species turns pitch and level into audio; a midi clip is pitch and level\n\
         - a value outside the range, or written finer than the resolution, is refused\n",
    );
    for o in OPERATORS {
        let words = o
            .words
            .map(|w| {
                let allowed = if w.allowed.is_empty() {
                    "<declared species>".to_string()
                } else {
                    w.allowed.join("|")
                };
                format!("{} {allowed}; ", w.what)
            })
            .unwrap_or_default();
        let params = o
            .params
            .iter()
            .map(|q| {
                let unit = if q.unit.is_empty() { String::new() } else { format!(" {}", q.unit) };
                format!("{} {}..{}{unit} (default {}, #{})", q.name, q.min, q.max, q.default, q.resolution)
            })
            .collect::<Vec<_>>()
            .join(", ");
        let sounds = if o.renders { "" } else { " [checked, not yet rendered]" };
        out += &format!("- {}: {}; {}{}{sounds}\n", o.name, o.about, words, params);
    }
    out
}

fn names(list: impl IntoIterator<Item = &'static str>) -> String {
    list.into_iter().collect::<Vec<_>>().join(", ")
}

/// A value against a parameter: inside its range, and written no finer
/// than the operator resolves.
fn check_value(
    what: &str,
    q: &Param,
    value: f64,
    floor: Option<f64>,
    line: usize,
    diags: &mut Vec<Diagnostic>,
) {
    let unit = if q.unit.is_empty() { String::new() } else { format!(" {}", q.unit) };
    if !(q.min <= value && value <= q.max) {
        diags.push(Diagnostic::error(
            "rule:param-range",
            format!("{what} {value}{unit} is outside {}..{}{unit}", q.min, q.max),
            format!("write a value from {} to {}", q.min, q.max),
            line,
        ));
    }
    if let Some(f) = floor {
        if f < q.resolution {
            diags.push(Diagnostic::error(
                "rule:param-resolution",
                format!(
                    "{} is written to #{f}{unit}, finer than the operator resolves \
                     ({}{unit}): a distinction nothing makes",
                    what.trim_end_matches(" ="),
                    q.resolution
                ),
                format!("write the resolution as #{} or coarser", q.resolution),
                line,
            ));
        }
    }
}

/// The stage and parameter a `set` line or a pad axis names.
fn resolve(
    c: &Construct,
    stage: &str,
    param: &str,
    line: usize,
) -> Result<&'static Param, Diagnostic> {
    let Some(s) = c.stages.iter().find(|s| s.name == stage) else {
        return Err(Diagnostic::error(
            "rule:stage-ref",
            format!("construct `{}` has no stage `{stage}`", c.name),
            format!(
                "name one of its stages: {}",
                c.stages.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", ")
            ),
            line,
        ));
    };
    let Some(op) = s.op.as_ref().and_then(|o| operator(&o.name)) else {
        return Err(Diagnostic::error(
            "rule:stage-ref",
            format!("stage `{stage}` has no operator, so it has no `{param}`"),
            format!("give it one: stage {stage} := filter(low)"),
            line,
        ));
    };
    op.param(param).ok_or_else(|| {
        Diagnostic::error(
            "rule:param-known",
            format!("{} has no parameter `{param}`", op.name),
            if op.params.is_empty() {
                format!("{} takes no parameters", op.name)
            } else {
                format!("{} takes {}", op.name, names(op.params.iter().map(|q| q.name)))
            },
            line,
        )
    })
}

/// Operators, their words and parameters, the kind of signal flowing
/// between stages, and the `set` lines of a take.
fn check_operators(
    prog: &Program,
    c: &Construct,
    diags: &mut Vec<Diagnostic>,
    decls: &mut Vec<Declaration>,
) {
    let mut defaulted = Vec::new();
    // Without an input the construct reads the bounce it binds to: audio.
    let mut flowing = match c.input {
        Some(Input::Midi(_)) => Signal::Control,
        _ => Signal::Audio,
    };
    let mut seen = HashSet::new();

    for s in &c.stages {
        if !seen.insert(s.name.as_str()) {
            diags.push(Diagnostic::error(
                "rule:stage-duplicate",
                format!("construct `{}` names stage `{}` twice", c.name, s.name),
                "give each stage its own name, so a pad or a take can address it",
                s.line,
            ));
        }
        let Some(call) = &s.op else { continue };
        let Some(op) = operator(&call.name) else {
            diags.push(Diagnostic::error(
                "rule:operator-known",
                format!("there is no operator `{}`", call.name),
                format!("use one of {}", names(OPERATORS.iter().map(|o| o.name))),
                call.line,
            ));
            continue;
        };

        if op.reads != flowing {
            let remedy = match op.reads {
                Signal::Control => "put `follow(pitch, envelope)` before it, or take the \
                                    construct from a midi clip"
                    .to_string(),
                Signal::Audio => "put `species(…)` before it to make sound from the pitch \
                                  and level"
                    .to_string(),
            };
            diags.push(Diagnostic::error(
                "rule:signal-kind",
                format!(
                    "{} reads {}, but {} arrives at stage `{}`",
                    op.name,
                    op.reads.name(),
                    flowing.name(),
                    s.name
                ),
                remedy,
                call.line,
            ));
        }
        flowing = op.writes;

        match op.words {
            None if !call.words.is_empty() => diags.push(Diagnostic::error(
                "rule:param-known",
                format!("{} takes no words, got {}", op.name, call.words.join(", ")),
                format!("remove them; {} takes only named parameters", op.name),
                call.line,
            )),
            None => {}
            Some(w) => {
                let n = call.words.len();
                if n < w.min || n > w.max {
                    let allowed = if w.allowed.is_empty() {
                        "a declared species".to_string()
                    } else {
                        names(w.allowed.iter().copied())
                    };
                    diags.push(Diagnostic::error(
                        "rule:param-known",
                        format!("{} takes {}..{} {}, got {n}", op.name, w.min, w.max, w.what),
                        format!("choose from {allowed}"),
                        call.line,
                    ));
                }
                for word in &call.words {
                    let ok = if w.allowed.is_empty() {
                        prog.species.contains_key(word)
                    } else {
                        w.allowed.contains(&word.as_str())
                    };
                    if !ok {
                        diags.push(Diagnostic::error(
                            if w.allowed.is_empty() { "rule:species-declared" } else { "rule:param-known" },
                            format!("{} has no {} `{word}`", op.name, w.what),
                            if w.allowed.is_empty() {
                                format!("declare it first: species {word} {{ … }}")
                            } else {
                                format!("choose from {}", names(w.allowed.iter().copied()))
                            },
                            call.line,
                        ));
                    }
                }
            }
        }

        let mut given = HashSet::new();
        for a in &call.args {
            let Some(q) = op.param(&a.name) else {
                diags.push(Diagnostic::error(
                    "rule:param-known",
                    format!("{} has no parameter `{}`", op.name, a.name),
                    if op.params.is_empty() {
                        format!("{} takes no parameters", op.name)
                    } else {
                        format!("{} takes {}", op.name, names(op.params.iter().map(|q| q.name)))
                    },
                    a.line,
                ));
                continue;
            };
            if !given.insert(a.name.as_str()) {
                diags.push(Diagnostic::error(
                    "rule:param-duplicate",
                    format!("{}.{} is set twice", s.name, a.name),
                    "keep one of them",
                    a.line,
                ));
            }
            check_value(&format!("{}.{} =", s.name, a.name), q, a.value, a.floor, a.line, diags);
        }
        for q in op.params {
            if !given.contains(q.name) && q.name != sangoma_dsp::catalogue::ON {
                defaulted.push(format!("{}.{}", s.name, q.name));
            }
        }

        if !op.renders {
            diags.push(Diagnostic::warning(
                "rule:operator-unrendered",
                format!("{} is checked but does not make sound yet", op.name),
                format!(
                    "a render of `{}` is refused until it does; the pad's operators \
                     render now: {}",
                    c.name,
                    names(OPERATORS.iter().filter(|o| o.renders).map(|o| o.name))
                ),
                call.line,
            ));
        }
    }

    if c.stages.iter().any(|s| s.op.is_some()) && flowing == Signal::Control {
        diags.push(Diagnostic::error(
            "rule:signal-kind",
            format!("construct `{}` ends in pitch and level, which make no sound", c.name),
            "end the chain with `species(…)`",
            c.line,
        ));
    }

    for set in &c.sets {
        match resolve(c, &set.stage, &set.param, set.line) {
            Err(d) => diags.push(d),
            Ok(q) => check_value(
                &format!("set {}.{}", set.stage, set.param),
                q,
                set.value,
                set.floor,
                set.line,
                diags,
            ),
        }
        if !(set.bar >= 1.0) {
            diags.push(Diagnostic::error(
                "rule:set-bar",
                format!("bar {} is before the song starts", set.bar),
                "bars count from 1, as the ruler does",
                set.line,
            ));
        }
    }

    if let Some((a, b)) = c.bars {
        if !(a >= 1.0 && b >= a) {
            diags.push(Diagnostic::error(
                "rule:construct-bars",
                format!("bars {a} to {b} is not a span of the song"),
                "bars count from 1, and the last bar is not before the first",
                c.line,
            ));
        }
    }

    if c.stages.iter().any(|s| s.op.is_some()) {
        decls.push(Declaration {
            kind: "chain".into(),
            name: c.name.clone(),
            defaulted,
        });
    }
}

/// Every pad addresses a construct's stage parameter and keeps its sweep
/// inside the parameter's range.
fn check_pads(prog: &Program, diags: &mut Vec<Diagnostic>, decls: &mut Vec<Declaration>) {
    let mut seen = HashSet::new();
    for pad in &prog.pads {
        if !seen.insert(pad.construct.as_str()) {
            diags.push(Diagnostic::error(
                "rule:pad-duplicate",
                format!("construct `{}` has two pads", pad.construct),
                "merge their axes into one pad block",
                pad.line,
            ));
        }
        let Some(c) = prog.constructs.iter().find(|c| c.name == pad.construct) else {
            diags.push(Diagnostic::error(
                "rule:pad-construct",
                format!("there is no construct `{}` for the pad to play", pad.construct),
                format!(
                    "name one of {}",
                    prog.constructs.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", ")
                ),
                pad.line,
            ));
            continue;
        };
        if pad.maps.is_empty() {
            diags.push(Diagnostic::warning(
                "rule:pad-empty",
                format!("the pad for `{}` moves nothing", pad.construct),
                "map an axis: x -> stage.param from a to b",
                pad.line,
            ));
        }
        for m in &pad.maps {
            if !PAD_AXES.contains(&m.axis.as_str()) {
                diags.push(Diagnostic::error(
                    "rule:pad-axis",
                    format!("the pad has no axis `{}`", m.axis),
                    format!("use {}", PAD_AXES.join(", ")),
                    m.line,
                ));
            }
            let q = match resolve(c, &m.stage, &m.param, m.line) {
                Ok(q) => q,
                Err(d) => {
                    diags.push(d);
                    continue;
                }
            };
            let what = format!("{} -> {}.{}", m.axis, m.stage, m.param);
            check_value(&format!("{what} from"), q, m.from, None, m.line, diags);
            check_value(&format!("{what} to"), q, m.to, None, m.line, diags);
            if m.exp && !(m.from > 0.0 && m.to > 0.0) {
                diags.push(Diagnostic::error(
                    "rule:pad-exp",
                    format!("{what} sweeps exponentially through zero"),
                    "start and end above zero, or drop `exp` for a straight sweep",
                    m.line,
                ));
            }
            if m.from == m.to {
                diags.push(Diagnostic::warning(
                    "rule:pad-still",
                    format!("{what} goes from {} to the same value", m.from),
                    "give it two ends, or remove the line",
                    m.line,
                ));
            }
        }
        decls.push(Declaration {
            kind: "pad".into(),
            name: pad.construct.clone(),
            defaulted: PAD_AXES
                .iter()
                .filter(|a| !pad.maps.iter().any(|m| m.axis == **a))
                .map(|a| a.to_string())
                .collect(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r#"
floor 0.02
medium air { ceiling: -1.0 }
species reese {
  source { operators: 2, ratio: 1.0, index: 3.5 }
  motion { rate: 0.3, depth: 0.8 }
}
construct bass {
  stage fm_source
  stage resample
  stage saturate
  target {
    crest    >= 6.0#0.5
    midrange >= 0.40#0.05
    width    <= 0.85#0.02
  }
  via { rung fm_source at 0.40
     >> rung resample  at 0.35
     >> rung saturate  at 0.55 }
}
"#;

    #[test]
    fn worked_example_parses_with_the_expected_power() {
        let prog = parse(GOOD).unwrap();
        assert_eq!(prog.ambient_floor, Some(0.02));
        assert_eq!(prog.ceiling_db, Some(-1.0));
        let c = &prog.constructs[0];
        assert_eq!(c.stages.len(), 3);
        assert_eq!(c.targets.len(), 3);
        let power = composite_power(c.ladder.iter().map(|r| r.power));
        assert!((power - 0.8245).abs() < 1e-9);
        assert!(check(&prog, 0.8, 0.001).accepted);
    }

    #[test]
    fn target_without_resolution_is_refused() {
        let err = parse("floor 0.02\nconstruct b { target { crest >= 6.0 } }")
            .unwrap_err();
        assert_eq!(err.rule, "rule:floor-on-target");
        assert!(!err.remedy.is_empty());
    }

    #[test]
    fn over_claiming_resolution_is_refused() {
        let prog =
            parse("floor 0.05\nconstruct b { target { crest >= 6.0#0.001 } }").unwrap();
        let res = check(&prog, 0.8, 0.001);
        assert!(res.diagnostics.iter().any(|d| d.rule == "rule:over-claim"));
    }

    #[test]
    fn unreachable_target_names_the_required_depth() {
        let prog = parse(
            "floor 0.02\nconstruct b { target { crest >= 6.0#0.5 } \
             via { rung a at 0.2 >> rung b at 0.2 } }",
        )
        .unwrap();
        let res = check(&prog, 0.9, 0.001);
        let d = res
            .diagnostics
            .iter()
            .find(|d| d.rule == "rule:reachability")
            .expect("reachability diagnostic");
        assert!(d.remedy.contains("rungs"), "remedy was {:?}", d.remedy);
    }

    #[test]
    fn a_chain_that_would_clip_is_refused() {
        let prog = parse(
            "floor 0.02\nmedium air { ceiling: -1.0 }\n\
             construct b { stage a gain 3.0 stage c gain 2.0 \
             target { crest >= 6.0#0.5 } }",
        )
        .unwrap();
        let res = check(&prog, 0.0, 0.001);
        assert!(res.diagnostics.iter().any(|d| d.rule == "rule:headroom"));
        assert!(!res.accepted);
    }

    #[test]
    fn detectability_boundary_sits_at_one() {
        assert!(detectability(0.1, 1.0) < 1.0);
        assert!(detectability(0.5, 1.0) < 1.0);
        assert!(detectability(1.0, 1.0) >= 1.0);
        assert!(detectability(2.0, 1.0) >= 1.0);
    }

    /// The design's example (docs/machtig/design.md, phase 2).
    const LEAD: &str = r#"
floor 0.01
medium air { ceiling: -1.0 }

species reese {
  source { operators: 2, ratio: 1.0#0.01, index: 3.5#0.1 }
  motion { rate: 0.35#0.01, depth: 0.8#0.01 }
}

-- a construct takes its input from a track (audio) or a MIDI clip
construct lead from track(top-synth) into new {
  stage follow := follow(pitch, envelope)          -- audio -> pitch + level
  stage voice  := species(reese)                    -- resynthesised by the species
  stage cut    := filter(low, cutoff: 1800#10, q: 2.0#0.01)
  stage dirt   := drive(amount: 0.3#0.01) gain -2.0
  stage space  := delay(beats: 0.75, feedback: 0.35#0.01, mix: 0.2#0.01)

  set cut.cutoff 1200#10 at bar 50.25
  set cut.cutoff 2400#10 at bar 50.5

  target {
    centroid    <= 2500.0#10.77
    correlation >= 0.70#0.01
  }
}

pad lead {
  x -> cut.cutoff     from 200 to 8000 exp
  y -> dirt.amount    from 0 to 0.9
  touch -> space.mix  from 0 to 0.35
}
"#;

    fn rules(src: &str) -> Vec<String> {
        let prog = parse(src).unwrap_or_else(|d| panic!("{}: {}", d.rule, d.message));
        check(&prog, 0.0, 0.001)
            .diagnostics
            .into_iter()
            .filter(|d| d.severity == super::super::Severity::Error)
            .map(|d| d.rule)
            .collect()
    }

    fn one(chain: &str) -> String {
        format!(
            "floor 0.01\nspecies reese {{ source {{ operators: 2 }} }}\n\
             construct c from track(t) {{\n{chain}\n target {{ crest >= 6.0#0.5 }} }}\n"
        )
    }

    #[test]
    fn the_designs_example_parses_and_is_accepted() {
        let prog = parse(LEAD).unwrap();
        let c = &prog.constructs[0];
        assert_eq!(c.input, Some(Input::Track("top-synth".into())));
        assert_eq!(c.output, Some(Output::New));
        assert_eq!(c.stages.len(), 5);
        let cut = c.stages[2].op.as_ref().unwrap();
        assert_eq!((cut.name.as_str(), cut.words.as_slice()), ("filter", &["low".to_string()][..]));
        assert_eq!(cut.args[0].floor, Some(10.0));
        assert_eq!(c.stages[3].gain_db, Some(-2.0));
        assert_eq!(c.sets.len(), 2);
        assert_eq!(c.sets[0].bar, 50.25);
        let pad = &prog.pads[0];
        assert_eq!(pad.maps.len(), 3);
        assert!(pad.maps[0].exp && !pad.maps[1].exp);
        assert_eq!((pad.maps[2].axis.as_str(), pad.maps[2].to), ("touch", 0.35));

        let res = check(&prog, 0.0, 0.001);
        assert!(res.accepted, "{:?}", res.diagnostics);
        // follow, species and drive are checked, and say they don't sound yet
        let unrendered = res.diagnostics.iter().filter(|d| d.rule == "rule:operator-unrendered").count();
        assert_eq!(unrendered, 3);
        let chain = res.declarations.iter().find(|d| d.kind == "chain").unwrap();
        assert!(chain.defaulted.is_empty(), "{:?}", chain.defaulted);
        assert!(!chain.defaulted.contains(&"cut.cutoff".to_string()));
    }

    /// Each of the pad's ten programs, written as a construct and a pad
    /// sweeping the program's own range, is accepted.
    #[test]
    fn the_ten_pad_programs_are_ten_constructs() {
        use sangoma_dsp::catalogue::PAD_PROGRAMS;
        use sangoma_dsp::params_of;
        let mut src = String::from("floor 0.01\n");
        for (i, (op, word, xp, yp)) in PAD_PROGRAMS.iter().enumerate() {
            let at = |x: f64, y: f64| params_of(i as i32, x, y, 24000.0);
            let word = word.map(|w| w.to_string()).unwrap_or_default();
            src += &format!(
                "construct p{i} from track(t) {{ stage fx := {op}({word}) \
                 target {{ crest >= 6.0#0.5 }} }}\n\
                 pad p{i} {{ x -> fx.{xp} from {} to {} y -> fx.{yp} from {} to {} }}\n",
                at(0.0, 0.0).a,
                at(0.999, 0.0).a,
                at(0.0, 0.0).b,
                at(0.0, 1.0).b,
            );
        }
        let res = check(&parse(&src).unwrap(), 0.0, 0.001);
        assert!(res.accepted, "{:?}", res.diagnostics);
        assert_eq!(res.declarations.iter().filter(|d| d.kind == "pad").count(), 10);
    }

    #[test]
    fn values_outside_an_operators_range_are_refused() {
        assert_eq!(rules(&one("stage f := filter(low, cutoff: 30000)")), ["rule:param-range"]);
        assert_eq!(rules(&one("stage f := delay(feedback: 1.2)")), ["rule:param-range"]);
        assert_eq!(rules(&one("stage f := crush(bits: 1)")), ["rule:param-range"]);
    }

    #[test]
    fn a_resolution_finer_than_the_operator_resolves_is_refused() {
        assert_eq!(
            rules(&one("stage f := filter(low, cutoff: 1800#0.1)")),
            ["rule:param-resolution"]
        );
        assert!(rules(&one("stage f := filter(low, cutoff: 1800#1)")).is_empty());
    }

    #[test]
    fn unknown_operators_parameters_and_words_are_refused() {
        assert_eq!(rules(&one("stage f := wobble(rate: 1)")), ["rule:operator-known"]);
        assert_eq!(rules(&one("stage f := filter(low, colour: 1)")), ["rule:param-known"]);
        assert_eq!(rules(&one("stage f := filter(notch)")), ["rule:param-known"]);
        // a filter needs its mode
        assert_eq!(rules(&one("stage f := filter(cutoff: 900)")), ["rule:param-known"]);
        assert!(rules(&one("stage f := filter(mode: band, cutoff: 900)")).is_empty());
        assert_eq!(rules(&one("stage f := delay(beats: 1, beats: 2)")), ["rule:param-duplicate"]);
        assert_eq!(rules(&one("stage v := follow(pitch) stage s := species(hoover)")), ["rule:species-declared"]);
    }

    #[test]
    fn audio_and_pitch_are_not_confused() {
        // a species on audio needs follow first
        assert_eq!(rules(&one("stage s := species(reese)")), ["rule:signal-kind"]);
        assert!(rules(&one("stage f := follow(pitch) stage s := species(reese)")).is_empty());
        // a chain that ends in pitch and level makes no sound
        assert_eq!(rules(&one("stage f := follow(pitch, envelope)")), ["rule:signal-kind"]);
        // a midi clip is pitch and level: a filter cannot read it, a species can
        let midi = |chain: &str| {
            format!(
                "floor 0.01\nspecies reese {{ source {{ operators: 2 }} }}\n\
                 construct c from midi(riff) {{ {chain} target {{ crest >= 6.0#0.5 }} }}"
            )
        };
        assert_eq!(rules(&midi("stage f := filter(low)")), ["rule:signal-kind"]);
        assert!(rules(&midi("stage s := species(reese) stage f := filter(low)")).is_empty());
    }

    #[test]
    fn takes_address_real_parameters_inside_their_ranges() {
        let base = "stage cut := filter(low)\n";
        assert!(rules(&one(&format!("{base} set cut.cutoff 1200#10 at bar 3"))).is_empty());
        assert_eq!(rules(&one(&format!("{base} set cut.cutoff 90000 at bar 3"))), ["rule:param-range"]);
        assert_eq!(rules(&one(&format!("{base} set cutt.cutoff 900 at bar 3"))), ["rule:stage-ref"]);
        assert_eq!(rules(&one(&format!("{base} set cut.size 0.8 at bar 3"))), ["rule:param-known"]);
        assert_eq!(rules(&one(&format!("{base} set cut.cutoff 900 at bar 0.5"))), ["rule:set-bar"]);
        assert_eq!(rules(&one("stage a stage a")), ["rule:stage-duplicate"]);
    }

    #[test]
    fn pads_play_real_parameters_inside_their_ranges() {
        let with = |pad: &str| format!("{}\npad c {{ {pad} }}", one("stage cut := filter(low)"));
        assert!(rules(&with("x -> cut.cutoff from 200 to 8000 exp")).is_empty());
        assert_eq!(rules(&with("z -> cut.cutoff from 200 to 8000")), ["rule:pad-axis"]);
        assert_eq!(rules(&with("x -> cut.cutoff from 200 to 80000")), ["rule:param-range"]);
        assert_eq!(rules(&with("x -> cut.q from 0 to 4")), ["rule:param-range"]);
        assert_eq!(rules(&with("x -> cut.gain from 0 to 4")), ["rule:param-known"]);
        let through_zero = format!("{}\npad c {{ x -> d.mix from 0 to 1 exp }}", one("stage d := delay()"));
        assert_eq!(rules(&through_zero), ["rule:pad-exp"]);
        let nowhere = format!("{}\npad lead {{ }}", one("stage d := delay()"));
        assert_eq!(rules(&nowhere), ["rule:pad-construct"]);
    }

    #[test]
    fn malformed_operator_calls_are_syntax_errors_with_remedies() {
        for bad in [
            "floor 0.01\nconstruct c { stage f := filter(low, 900) }",
            "floor 0.01\nconstruct c { stage f := filter(low cutoff: 900) }",
            "floor 0.01\nconstruct c { stage f := filter(low",
            "floor 0.01\nconstruct c from disk(x) { }",
            "floor 0.01\nconstruct c from track() { }",
            "floor 0.01\nconstruct c { set cut.cutoff at bar 2 }",
            "floor 0.01\npad c { x cut.cutoff from 1 to 2 }",
        ] {
            let d = parse(bad).expect_err(bad);
            assert!(!d.remedy.is_empty(), "{bad}");
        }
    }

    #[test]
    fn every_diagnostic_carries_a_remedy() {
        let sources = [
            "floor 0.02\nconstruct b { stage a }",
            "floor 0.05\nconstruct b { target { crest >= 6.0#0.001 } }",
            "floor 0.02\nconstruct b { target { crest >= 6.0#0.5 } via { rung a at 0.1 } }",
            LEAD,
            "floor 0.02\nconstruct b from midi(m) { stage f := filter(notch, cutoff: 1#0.01) \
             stage w := wobble() set f.colour 2 at bar 0 } pad b { z -> f.cutoff from 0 to 0 exp } pad b { }",
        ];
        let mut total = 0;
        for src in sources {
            let prog = parse(src).unwrap();
            for d in check(&prog, 0.8, 0.001).diagnostics {
                total += 1;
                assert!(!d.remedy.trim().is_empty(), "{} had no remedy", d.rule);
            }
        }
        assert!(total > 0);
    }
}
