//! The heihachi CLI.
//!
//!   heihachi                       run the studio (also: heihachi studio)
//!   heihachi serve --watch <dir>   run the daemon and print a pairing token
//!   heihachi check <file>          check a .mma or .sgn without running it
//!   heihachi observe <render>      measure one render and print the values
//!
//! `serve` binds to loopback. The pairing token lets a page served from
//! anywhere drive compute here; the bind address is what keeps anything
//! else from reaching it.
//!
//! Built with `--features gui` (the installed app), Windows starts it with
//! no console window; it then logs to `.heihachi/studio.log`.
#![cfg_attr(all(windows, feature = "gui"), windows_subsystem = "windows")]

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand};
use rand::Rng;
use tokio::sync::{broadcast, Mutex};

use heihachi_daemon::graph::Runtime;
use heihachi_daemon::integrations::ollama::{Ollama, DEFAULT_ENDPOINT};
use heihachi_daemon::lang::{mishima, sangoma, Severity};
use heihachi_daemon::server::{self, AppState, ServerMessage};
use heihachi_daemon::studio::{self, Studio};

#[derive(Parser)]
#[command(name = "heihachi", version, about = "The heihachi micro-kernel daemon")]
struct Cli {
    /// With no command, run the studio: what a double-click does.
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Run Heihachi Studio: the kernel, the DAW and the IDE, opened in the
    /// browser with pairing already done. The default.
    Studio {
        /// Where projects and the runtime record live. Defaults to
        /// $HEIHACHI_HOME, then Documents/Heihachi Studio.
        #[arg(long)]
        home: Option<PathBuf>,
        /// Preferred loopback port; another is taken if it is busy.
        #[arg(long, default_value_t = 7749)]
        port: u16,
        /// Do not open a browser.
        #[arg(long)]
        no_browser: bool,
    },
    /// Run the local daemon and print a pairing token.
    Serve {
        /// Address to bind. Loopback by default, and you should leave it there.
        #[arg(long, default_value = "127.0.0.1:7749")]
        addr: String,
        /// Folder to watch for renders. Point this at your FL export folder.
        #[arg(long)]
        watch: Option<PathBuf>,
        /// Where .mma and .sgn files live.
        #[arg(long, default_value = "workspace")]
        workspace: PathBuf,
        /// Ollama endpoint.
        #[arg(long, default_value = DEFAULT_ENDPOINT)]
        ollama: String,
        /// Model to use as the constructor rung.
        #[arg(long, default_value = "llama3.2")]
        model: String,
        /// Use this token instead of generating one. For scripts.
        #[arg(long)]
        token: Option<String>,
        /// Loopback address the FL MIDI Controller Script dials into. A
        /// second port, distinct from `--addr`, because FL's scripting
        /// sandbox speaks raw sockets, not HTTP.
        #[arg(long, default_value = "127.0.0.1:7750")]
        fl_addr: String,
        /// Extra directories to scan for `.clap` plugin bundles, beyond the
        /// platform's standard install locations.
        #[arg(long)]
        clap_dir: Vec<PathBuf>,
    },
    /// Check a program without running it.
    Check {
        file: PathBuf,
        /// The resolution your analysis path delivers.
        #[arg(long, default_value = "0.001")]
        backend_resolution: f64,
    },
    /// Measure one render and print what was recovered.
    Observe { render: PathBuf },
    /// Arrange a project as its record: clips where the stems sound, the
    /// song's sections, and repeats of stem bars past the stems' end.
    Arrange {
        /// The project folder (holding session.json).
        project: PathBuf,
        /// Print the arrangement without writing it.
        #[arg(long)]
        dry_run: bool,
    },
    /// Build a project's tag graph (okgg over its parts) and print it; with
    /// --resolve, show what some words resolve to (nothing is recorded).
    Tags {
        project: PathBuf,
        #[arg(long)]
        resolve: Option<String>,
    },
    /// Show the precision touchpads the pad can read; with --watch, print
    /// the fingers on it for that many seconds.
    Touchpad {
        #[arg(long)]
        watch: Option<u64>,
    },
    /// Analyse whole tracks as a set reads them: tempo and beat grid, key,
    /// markers.
    Analyse {
        files: Vec<PathBuf>,
        /// Print the analysis as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Suggest the hits (kick, snare, hat) in an audio file.
    Hits {
        file: PathBuf,
        #[arg(long, default_value = "0")]
        from: f64,
        #[arg(long)]
        to: Option<f64>,
    },
    /// Check a plan against a project and render its passes (to --out, or
    /// the project's bounces/plans/).
    Plan {
        project: PathBuf,
        file: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        /// Only check it.
        #[arg(long)]
        check: bool,
    },
    /// A project's profile (track.profile): its slots and plans, with the
    /// state the session and the edit journal give each. Reads only.
    Profile {
        project: PathBuf,
        /// Print it as JSON.
        #[arg(long)]
        json: bool,
    },
    /// The shape of a track, a bus or the master over a stretch: peak, RMS,
    /// crest, decay and level by octave, as it is and under edit lines that
    /// are run on a copy. Reads only.
    Shape {
        project: PathBuf,
        /// `track:<id>`, `bus:<id>` or `master`.
        target: String,
        /// An insert to add to its chain, as an edit script writes one
        /// (`"clip ceiling_db -6"`); may be given more than once.
        #[arg(long = "insert")]
        inserts: Vec<String>,
        /// The stretch in seconds of the song; left out, the first four bars it sounds in.
        #[arg(long)]
        from: Option<f64>,
        #[arg(long)]
        to: Option<f64>,
        /// Print the whole shape as JSON.
        #[arg(long)]
        json: bool,
    },
    /// What a thing in a project is linked to (`track:<id>`, `bus:<id>`,
    /// `master`, `file:<path>`, `slot:<name>`); with no thing, every link.
    Links {
        project: PathBuf,
        of: Option<String>,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "heihachi_daemon=info,warn".into()),
        )
        .with_target(false)
        .init();

    // Finder once passed a process serial number (-psn_…) to apps it opened
    let args = std::env::args().filter(|a| !a.starts_with("-psn_"));
    let command = Cli::parse_from(args).command.unwrap_or(Command::Studio { home: None, port: 7749, no_browser: false });
    match command {
        Command::Studio { home, port, no_browser } => {
            // the installed app (built with --features gui) has no console
            let windowless = cfg!(feature = "gui");
            let result = heihachi_daemon::app::launch(heihachi_daemon::app::LaunchOptions {
                home,
                port,
                open_browser: !no_browser,
                token: generate_token(),
                windowless,
            })
            .await;
            if let Err(e) = &result {
                eprintln!("\n  Heihachi Studio stopped: {e:#}");
                if windowless {
                    heihachi_daemon::app::alert(&format!("Heihachi Studio stopped: {e:#}"));
                } else {
                    // a double-clicked window closes at once; keep the reason readable
                    eprintln!("  press Enter to close");
                    let _ = std::io::stdin().read_line(&mut String::new());
                }
            }
            result
        }
        Command::Serve { addr, watch, workspace, ollama, model, token, fl_addr, clap_dir } => {
            serve(addr, watch, workspace, ollama, model, token, fl_addr, clap_dir).await
        }
        Command::Check { file, backend_resolution } => check(file, backend_resolution),
        Command::Observe { render } => observe(render),
        Command::Arrange { project, dry_run } => arrange(project, dry_run),
        Command::Tags { project, resolve } => tags(project, resolve),
        Command::Touchpad { watch } => touchpad(watch).await,
        Command::Analyse { files, json } => analyse(&files, json),
        Command::Plan { project, file, out, check } => plan(project, file, out, check),
        Command::Profile { project, json } => profile(project, json),
        Command::Shape { project, target, inserts, from, to, json } => shape(project, target, inserts, from, to, json),
        Command::Links { project, of } => links(project, of),
        Command::Hits { file, from, to } => {
            use heihachi_daemon::daw::examples;
            let (audio, rate, _) = examples::decode(&file).map_err(anyhow::Error::msg)?;
            let end = to.unwrap_or(audio.len() as f64 / 2.0 / rate as f64);
            let hits = examples::suggest_hits(&audio, rate, from, end);
            for l in ["kick", "snare", "hat"] {
                let ts: Vec<String> = hits.iter().filter(|h| h.label == l).map(|h| format!("{:.2}", h.t)).collect();
                println!("  {l:<6} {:>3}  {}", ts.len(), ts.join(" "));
            }
            Ok(())
        }
    }
}

fn plan(dir: PathBuf, file: PathBuf, out: Option<PathBuf>, check_only: bool) -> anyhow::Result<()> {
    use heihachi_daemon::daw::{plan, render, session::slug, tags, Project};
    let p = Project::open(&dir).map_err(anyhow::Error::msg)?;
    let source = std::fs::read_to_string(&file)?;
    let graph = tags::load(&dir);
    let (parsed, result) = plan::parse(&source, &p.session, graph.as_ref());
    for d in &result.diagnostics {
        println!("  {}:{}: {:?} [{}] {} -- {}", file.display(), d.line, d.severity, d.rule, d.message, d.remedy);
    }
    let Some(pl) = parsed else {
        anyhow::bail!("the plan has errors");
    };
    for line in plan::describe(&pl, &p.session) {
        println!("  pass  {line}");
    }
    if check_only {
        return Ok(());
    }
    let folder = out.unwrap_or_else(|| dir.join("bounces").join("plans").join(slug(&pl.name)));
    std::fs::create_dir_all(&folder)?;
    let rate = p.session.sample_rate as f64;
    for (k, pass) in pl.passes.iter().enumerate() {
        let t = std::time::Instant::now();
        let variant = plan::realise(&p.session, pass, &dir, &folder.join("samples")).map_err(anyhow::Error::msg)?;
        let (audio, _) = render::render_range(&variant, (pass.start * rate) as u64, (pass.end * rate) as u64, (pl.preroll * rate) as u64).map_err(anyhow::Error::msg)?;
        let path = folder.join(format!("pass-{}.wav", k + 1));
        render::write_wav(&path, p.session.sample_rate, &audio).map_err(anyhow::Error::msg)?;
        let m = heihachi_daemon::integrations::analysis::analyse(&path);
        let v = |c: &str| m.measurements.iter().find(|x| x.channel == c).map_or(f64::NAN, |x| x.value);
        println!(
            "  {}  {:.2} s in {:.2} s: integrated {:.2} LUFS, true peak {:.2} dBTP, centroid {:.0} Hz",
            path.display(),
            audio.len() as f64 / 2.0 / rate,
            t.elapsed().as_secs_f64(),
            v("loudness.integrated"),
            v("loudness.true_peak"),
            v("spectrum.centroid")
        );
    }
    // the samples the passes' edit lines cut are not kept
    let _ = std::fs::remove_dir_all(folder.join("samples"));
    Ok(())
}

fn profile(dir: PathBuf, json: bool) -> anyhow::Result<()> {
    use heihachi_daemon::daw::{profile, Project};
    let p = Project::open(&dir).map_err(anyhow::Error::msg)?;
    let source = std::fs::read_to_string(profile::path(&dir)).ok();
    let v = profile::view(source.as_deref(), &p.session, &dir);
    if json {
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    if !v.exists {
        println!("  {} has no {} yet", dir.display(), profile::FILE);
        return Ok(());
    }
    for d in &v.diagnostics {
        println!("  {}:{}: {:?} [{}] {} -- {}", profile::FILE, d.line, d.severity, d.rule, d.message, d.remedy);
    }
    println!("  {}: {} of {} slots filled", if v.name.is_empty() { "profile" } else { v.name.as_str() }, v.filled, v.of);
    for s in &v.slots {
        let bars = s.span.as_ref().map(|w| format!("  {}", w.text)).unwrap_or_default();
        println!("  [{}] {}{bars}", s.state, s.name);
        for x in &s.plans {
            let extra = match (&x.ran, &x.problem, x.sounds) {
                (Some(r), _, Some(false)) => format!("  {} (silent in the slot's bars)", r.file),
                (Some(r), _, _) => format!("  {}", r.file),
                (None, Some(why), _) => format!("  {why}"),
                _ => String::new(),
            };
            println!("      {:<8} {}{extra}", x.state, x.name);
        }
    }
    Ok(())
}

fn shape(dir: PathBuf, target: String, inserts: Vec<String>, from: Option<f64>, to: Option<f64>, json: bool) -> anyhow::Result<()> {
    use heihachi_daemon::daw::render::Tap;
    use heihachi_daemon::daw::{edit, shape, Project};
    let p = Project::open(&dir).map_err(anyhow::Error::msg)?;
    // each --insert is checked as the edit line it will be, then given as the chain wanted
    let tap = Tap::parse(&target).map_err(anyhow::Error::msg)?;
    let head = shape::head(&tap);
    let lines: Vec<String> = inserts.iter().map(|i| format!("{head}: insert {i}")).collect();
    let chain = if lines.is_empty() {
        None
    } else {
        let (out, res) = edit::dry_run(&lines.join("\n"), &p.session, &dir);
        let Some((outcome, _)) = out else {
            let why = res.diagnostics.first().map(|d| format!("{} ({})", d.message, d.remedy)).unwrap_or_default();
            anyhow::bail!("the inserts were refused: {why}");
        };
        let strip = match &tap {
            Tap::Master => Some(&outcome.session.master),
            Tap::Bus(id) => outcome.session.buses.iter().find(|b| b.id == *id).map(|b| &b.strip),
            Tap::Track(id) => outcome.session.tracks.iter().find(|t| t.id == *id).map(|t| &t.strip),
        };
        let strip = strip.ok_or_else(|| anyhow::anyhow!("{target}: not in this project"))?;
        let kept = strip.inserts.len() - inserts.len();
        Some(
            strip
                .inserts
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let mut v = serde_json::to_value(x).unwrap_or_default();
                    if i < kept {
                        v["was"] = serde_json::json!(i);
                    }
                    v
                })
                .collect(),
        )
    };
    let r = shape::shape(&p.session, &dir, &shape::Request { target, chain, from, to, ..Default::default() }).map_err(anyhow::Error::msg)?;
    if json {
        println!("{}", serde_json::to_string(&r)?);
        return Ok(());
    }
    for l in shape::describe(&r) {
        println!("  {l}");
    }
    for l in &r.lines {
        println!("  > {l}");
    }
    Ok(())
}

fn links(dir: PathBuf, of: Option<String>) -> anyhow::Result<()> {
    use heihachi_daemon::daw::{links, Project};
    let p = Project::open(&dir).map_err(anyhow::Error::msg)?;
    let g = links::build(&p.session, &dir, &p.renders());
    match of {
        Some(ent) => {
            let found = g.of(&ent);
            if found.is_empty() {
                println!("  {ent}: no links");
            }
            for (other, why) in found {
                println!("  {ent}  --{why}--  {other}");
            }
        }
        None => {
            for l in &g.links {
                println!("  {}  --{}--  {}", l.a, l.why, l.b);
            }
        }
    }
    Ok(())
}

fn analyse(files: &[PathBuf], json: bool) -> anyhow::Result<()> {
    use heihachi_daemon::daw::examples;
    use heihachi_daemon::machtig::analysis;
    for file in files {
        let t0 = std::time::Instant::now();
        let (audio, rate, _) = examples::decode(file).map_err(anyhow::Error::msg)?;
        let decoded = t0.elapsed().as_secs_f64();
        let a = analysis::analyse(&audio, rate);
        let took = t0.elapsed().as_secs_f64() - decoded;
        if json {
            println!("{}", serde_json::to_string(&a)?);
            continue;
        }
        let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        println!("{name}");
        println!(
            "  {:.3} BPM (grid {:.2}), bar 1 at {:.3} s, {} bars, {} ({}, confidence {:.3}); {:.1} s decode, {:.1} s analysis",
            a.tempo, a.grid_strength, a.first_beat, a.bar_count(), a.key.name, a.key.camelot, a.key.confidence, decoded, took
        );
        for m in &a.markers {
            let at = a.bar_time(m.start_bar as f64);
            let sign = if at < 0.0 { "-" } else { " " };
            let at = at.abs();
            println!("  {:<8} bars {:>3}-{:<3} {sign}{}:{:05.2}", m.id, m.start_bar, m.end_bar - 1, (at / 60.0) as u32, at % 60.0);
        }
    }
    Ok(())
}

async fn touchpad(watch: Option<u64>) -> anyhow::Result<()> {
    use heihachi_daemon::touchpad;
    print!("{}", touchpad::describe());
    let info = touchpad::info();
    println!("{}", serde_json::to_string(&info)?);
    let Some(secs) = watch else { return Ok(()) };
    let mut sub = touchpad::subscribe().map_err(anyhow::Error::msg)?;
    println!("watching for {secs} s: put fingers on the touchpad");
    let until = tokio::time::Instant::now() + std::time::Duration::from_secs(secs);
    let mut frames = 0usize;
    loop {
        match tokio::time::timeout_at(until, sub.frames.recv()).await {
            Err(_) => break,
            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
            Ok(Err(_)) => break,
            Ok(Ok(f)) => {
                frames += 1;
                let shown: Vec<String> = f.contacts.iter().map(|c| format!("#{} {:.3},{:.3}", c.id, c.x, c.y)).collect();
                println!("{}", if shown.is_empty() { "(lifted)".to_string() } else { shown.join("  ") });
            }
        }
    }
    println!("{frames} frames");
    Ok(())
}

fn tags(dir: PathBuf, words: Option<String>) -> anyhow::Result<()> {
    use heihachi_daemon::daw::{arrange, tags, Project};
    let p = Project::open(&dir).map_err(anyhow::Error::msg)?;
    let arr = arrange::load(&dir).unwrap_or_default();
    let g = tags::build(&dir, &p.session, &arr);
    tags::save(&dir, &g).map_err(anyhow::Error::msg)?;
    let st = &g.stats;
    println!(
        "  {} entities, {} facets, {} values, {} triples, {} concepts; V = {:.3} ({} of {} pairs certified, {} open, {} indiscernible, {} cells); {:.1} s",
        st.entities, st.facets, g.values.len(), st.triples, g.concepts.len(), st.value, st.certified, st.pairs, st.open, st.indiscernible, st.cells, st.seconds
    );
    if let Some(n) = &g.note {
        println!("  note: {n}");
    }
    let mut cs: Vec<&tags::Concept> = g.concepts.iter().filter(|c| c.extension.len() > 1).collect();
    cs.sort_by_key(|c| std::cmp::Reverse(c.extension.len()));
    for c in cs.iter().take(25) {
        println!("  concept {:<40} {:>4} parts", c.names.join(" / "), c.extension.len());
    }
    if let Some(w) = words {
        let d = tags::resolve(&g, &p.session, &w, &tags::Pointer::default(), &[]);
        println!("  resolve {w:?}: {}", d.state);
        for pr in d.probes.iter().filter(|p| p.invoked) {
            println!("    probe {:<8} reached {}", pr.name, pr.reached.iter().take(6).cloned().collect::<Vec<_>>().join(" "));
        }
        for id in &d.class {
            println!("    -> {id}");
        }
        for (i, c) in d.classes.iter().enumerate() {
            println!("    class {i}: {}", c.join(" "));
        }
    }
    Ok(())
}

fn arrange(dir: PathBuf, dry_run: bool) -> anyhow::Result<()> {
    use heihachi_daemon::daw::{arrange, Project};
    let mut p = Project::open(&dir).map_err(anyhow::Error::msg)?;
    let a = arrange::arrange(&mut p.session, |f, what| eprint!("\r  {:3.0}% {what:<40}", f * 100.0)).map_err(anyhow::Error::msg)?;
    eprintln!();
    println!(
        "  {} bars in the song, {} in the stems; {} clips; own-bar fit median {:.3}, explained above {:.3}; {:.1} s",
        a.song_bars, a.stem_bars, a.clips, a.own_fit_median, a.explained_threshold, a.seconds
    );
    for s in &a.sections {
        println!("  {:>4}-{:<4} {:<12} {:<8} {}", s.start_bar, s.end_bar, s.name, s.kind, s.source);
    }
    for r in &a.repeats {
        println!(
            "  repeat: record {}-{} <- stems {}-{}  fit {:.3}
      present {}
      absent {}
      undetermined {}",
            r.record_bars.0, r.record_bars.1, r.source_bars.0, r.source_bars.1, r.fit,
            r.present.join(" "), r.absent.join(" "), r.undetermined.join(" ")
        );
    }
    for (a0, b0) in &a.unexplained {
        println!("  unexplained: record bars {a0}-{b0} (only the reference holds them)");
    }
    if !dry_run {
        let backup = dir.join("session.before-arrange.json");
        if !backup.exists() {
            std::fs::copy(Project::session_path(&dir), &backup)?;
        }
        p.save().map_err(anyhow::Error::msg)?;
        arrange::save(&dir, &a).map_err(anyhow::Error::msg)?;
        println!("  written: session.json (previous kept as {})", backup.display());
    }
    Ok(())
}

fn generate_token() -> String {
    const ALPHABET: &[u8] = b"abcdefghijkmnopqrstuvwxyz23456789";
    let mut rng = rand::thread_rng();
    let body: String = (0..24)
        .map(|_| ALPHABET[rng.gen_range(0..ALPHABET.len())] as char)
        .collect();
    format!("hk_{body}")
}

async fn serve(
    addr: String,
    watch: Option<PathBuf>,
    workspace: PathBuf,
    ollama_endpoint: String,
    model: String,
    token: Option<String>,
    fl_addr: String,
    clap_dir: Vec<PathBuf>,
) -> anyhow::Result<()> {
    let addr: SocketAddr = addr.parse()?;
    let fl_addr: SocketAddr = fl_addr.parse()?;
    let token = token.unwrap_or_else(generate_token);
    let mut plugin_dirs = heihachi_daemon::integrations::clap_host::standard_dirs();
    plugin_dirs.extend(clap_dir);

    // make the workspace so the file tree is never empty on first run
    for sub in ["mishima", "sangoma"] {
        std::fs::create_dir_all(workspace.join(sub)).ok();
    }
    seed_workspace(&workspace);

    let (tx, _rx) = broadcast::channel(256);
    let mut studio = Studio::new();
    if let Some(dir) = &watch {
        studio.watch(dir.clone());
    }

    let (runtime, restored) = match heihachi_daemon::persist::load(&workspace) {
        Some(snap) => {
            let rt = Runtime::restore(snap);
            let info = (rt.record(), rt.node_count());
            (rt, Some(info))
        }
        None => (Runtime::new(), None),
    };

    let (fl_link, _fl_accept_handle) =
        heihachi_daemon::integrations::fl_control::FlLink::listen(fl_addr);

    let state = Arc::new(AppState {
        token: token.clone(),
        runtime: Mutex::new(runtime),
        studio: Mutex::new(studio),
        ollama: Ollama::new(ollama_endpoint.clone(), model.clone()),
        workspace: workspace.clone(),
        tx: tx.clone(),
        // the analysis path is f64 throughout, so its error is far below
        // any floor an audio measurement will declare
        backend_resolution: 1e-9,
        fl_link,
        plugin_dirs,
    });

    // Take the port before announcing it. The banner asserts the daemon is
    // listening, so it must not be printed until that is true -- otherwise
    // a conflict prints a working-looking address that another program is
    // answering on.
    let listener = server::listener(addr).await?;

    if let Some(dir) = watch.clone() {
        spawn_watcher(dir, Arc::clone(&state));
    }

    let reachable = state.ollama.models().await.is_ok();

    println!();
    println!("  heihachi daemon");
    println!("  ───────────────────────────────────────────────");
    println!("  listening   http://{addr}");
    println!("  token       {token}");
    println!("  workspace   {}", workspace.display());
    match restored {
        Some((record, nodes)) => println!("  restored    record {record} ({nodes} nodes)"),
        None => println!("  restored    (nothing -- fresh runtime)"),
    }
    match &watch {
        Some(d) => println!("  watching    {}", d.display()),
        None => println!("  watching    (nothing -- pass --watch <render folder>)"),
    }
    println!("  fl-link     {fl_addr} (device_heihachi.py dials in here)");
    println!(
        "  ollama      {ollama_endpoint} [{model}] {}",
        if reachable { "reachable" } else { "UNREACHABLE" }
    );
    println!("  ───────────────────────────────────────────────");
    println!("  paste the token into the web tool to pair.");
    println!("  everything stays on this machine.");
    println!();

    server::serve_on(state, listener).await
}

/// Watch a render folder and commit what appears.
///
/// A debounce is used because a DAW writes a render in several bursts; the
/// file is not measured until it has stopped changing.
fn spawn_watcher(dir: PathBuf, state: Arc<AppState>) {
    use notify::{RecursiveMode, Watcher};
    use notify_debouncer_full::new_debouncer;

    // Capture the handle here, on the runtime thread: the watcher runs on a
    // plain OS thread and cannot ask for a reactor it is not inside.
    let runtime = tokio::runtime::Handle::current();

    std::thread::spawn(move || {
        let (tx, rx) = std::sync::mpsc::channel();
        let mut debouncer = match new_debouncer(Duration::from_secs(2), None, tx) {
            Ok(d) => d,
            Err(e) => {
                tracing::error!("cannot watch {}: {e}", dir.display());
                return;
            }
        };
        if let Err(e) = debouncer.watcher().watch(&dir, RecursiveMode::Recursive) {
            tracing::error!("cannot watch {}: {e}", dir.display());
            return;
        }
        tracing::info!("watching {}", dir.display());

        for result in rx {
            let Ok(events) = result else { continue };
            for event in events {
                for path in &event.paths {
                    if !heihachi_daemon::integrations::fl::is_audio(path) {
                        continue;
                    }
                    let path = path.clone();
                    let state = Arc::clone(&state);
                    runtime.spawn(async move {
                        commit_render(path, state).await;
                    });
                }
            }
        }
    });
}

async fn commit_render(path: PathBuf, state: Arc<AppState>) {
    // Claim it before doing any slow work. A single write raises more than
    // one filesystem event, and measurement plus the model rung take long
    // enough that the second event would otherwise pass an unclaimed check.
    {
        let mut studio = state.studio.lock().await;
        if !studio.claim(&path) {
            return;
        }
    }

    let mut event = studio::observe_export(&path);

    // The model rung runs last and may decline to run at all; a rung that
    // did not run drew no distinctions, and says so.
    let described = studio::describe(&event);
    if !described.is_empty() {
        let term_map = state.ollama.draw_distinctions(&described).await;
        event.distinctions = term_map.distinctions;
        if let Some(note) = term_map.note {
            event.notes.push(format!("model: {note}"));
        }
    }

    let deltas = {
        let mut rt = state.runtime.lock().await;
        studio::commit_export(&mut rt, &event);
        let deltas = rt.drain_deltas();
        // Persistence failure must not turn a successful commit into a
        // failed one -- log and continue, matching the "never fails"
        // discipline used throughout the analysis path.
        if let Err(e) = heihachi_daemon::persist::save(&state.workspace, &rt.snapshot()) {
            tracing::warn!("could not persist runtime: {e}");
        }
        deltas
    };

    tracing::info!(
        "committed {} ({} measurements, {} distinctions)",
        event.stem,
        event.audio.measurements.len(),
        event.distinctions.len()
    );

    {
        let mut studio = state.studio.lock().await;
        studio.record_export(path, event.clone());
    }

    let _ = state.tx.send(ServerMessage::Export { event: Box::new(event) });
    if !deltas.is_empty() {
        let _ = state.tx.send(ServerMessage::Delta { deltas });
    }
}

fn check(file: PathBuf, backend_resolution: f64) -> anyhow::Result<()> {
    let source = std::fs::read_to_string(&file)?;
    let is_sangoma = file
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("sgn"))
        .unwrap_or(false);

    let result = if is_sangoma {
        match sangoma::parse(&source) {
            Ok(prog) => sangoma::check(&prog, 0.8, backend_resolution),
            Err(d) => heihachi_daemon::lang::CheckResult::from_diagnostics(
                vec![d],
                Vec::new(),
            ),
        }
    } else {
        match mishima::parse(&source) {
            Ok(prog) => mishima::check(&prog, backend_resolution),
            Err(d) => heihachi_daemon::lang::CheckResult::from_diagnostics(
                vec![d],
                Vec::new(),
            ),
        }
    };

    for d in &result.diagnostics {
        let mark = match d.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        println!(
            "{}:{}: {mark} [{}]\n  {}\n  remedy: {}",
            file.display(),
            d.line,
            d.rule,
            d.message,
            d.remedy
        );
    }
    if result.diagnostics.is_empty() {
        println!("{}: no diagnostics", file.display());
    }
    // A refused program exits non-zero so a shell can act on it. This is a
    // fact about the check, not a verdict from the runtime.
    if result.accepted {
        Ok(())
    } else {
        std::process::exit(1)
    }
}

fn observe(render: PathBuf) -> anyhow::Result<()> {
    let event = studio::observe_export(&render);
    println!("{}", event.stem);
    if event.audio.measurements.is_empty() {
        println!("  (no measurements)");
    }
    for m in &event.audio.measurements {
        println!(
            "  {:<22} {:>10.3} {:<6} resolved to {:.5}",
            m.channel, m.value, m.unit, m.floor
        );
    }
    if let Some(chain) = &event.project {
        if !chain.devices.is_empty() {
            println!("  devices: {}", chain.devices.join(", "));
        }
        if let Some(tempo) = chain.tempo {
            println!("  tempo:   {tempo:.3} bpm");
        }
    }
    for note in &event.notes {
        println!("  note: {note}");
    }
    Ok(())
}

/// Write the worked examples from the papers into an empty workspace, so a
/// first run has something to open.
///
/// Only into an empty one: a project workspace that already holds its own
/// programs would otherwise gain two unrelated examples on every start, and
/// regain them each time they were deleted.
fn seed_workspace(workspace: &PathBuf) {
    if server::workspace_has_programs(workspace) {
        return;
    }
    let recall = workspace.join("mishima").join("recall.mma");
    if !recall.exists() {
        let _ = std::fs::write(
            &recall,
            include_str!("../examples/recall.mma"),
        );
    }
    let reese = workspace.join("sangoma").join("reese.sgn");
    if !reese.exists() {
        let _ = std::fs::write(
            &reese,
            include_str!("../examples/reese.sgn"),
        );
    }
}
