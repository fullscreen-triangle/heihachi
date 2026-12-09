use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;
use tsuchi::{analyse, decode, render, signatures, Config};

#[derive(Parser)]
#[command(
    name = "tsuchi",
    version,
    about = "Reads the physical imprints of a recording chain in audio or in the audio of a video"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Analyse files (WAV, FLAC, MP3, AAC, OGG, MP4/M4A/MOV audio tracks).
    Inspect {
        files: Vec<PathBuf>,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
        /// Area the recording is claimed to come from (e.g. Germany); checks the hum's grid.
        #[arg(long)]
        claim_area: Option<String>,
        /// Configuration as JSON (any subset of the defaults; see `tsuchi config`).
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Print the signature class hierarchy; `[read]` marks classes with a system.
    Classes,
    /// Print the default configuration as JSON.
    Config,
    /// Print the area table by nominal grid frequency.
    Areas,
}

fn main() -> ExitCode {
    match Cli::parse().cmd {
        Cmd::Classes => print!("{}", signatures::tree()),
        Cmd::Config => println!(
            "{}",
            serde_json::to_string_pretty(&Config::default()).unwrap()
        ),
        Cmd::Areas => {
            println!("50 Hz: {}", tsuchi::areas::FIFTY.join(", "));
            println!("60 Hz: {}", tsuchi::areas::SIXTY.join(", "));
        }
        Cmd::Inspect {
            files,
            json,
            claim_area,
            config,
        } => {
            if files.is_empty() {
                eprintln!("no files given");
                return ExitCode::from(2);
            }
            let cfg: Config = match config {
                Some(p) => match std::fs::read_to_string(&p)
                    .map_err(|e| e.to_string())
                    .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
                {
                    Ok(c) => c,
                    Err(e) => {
                        eprintln!("{}: {e}", p.display());
                        return ExitCode::from(2);
                    }
                },
                None => Config::default(),
            };
            let mut failed = false;
            let mut reports = Vec::new();
            for f in &files {
                match decode::decode(f) {
                    Ok(audio) => {
                        let sha = std::fs::read(f).ok().map(|b| tsuchi::sha256_hex(&b));
                        let name = f
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        reports.push(analyse(&audio, &name, sha, &cfg, claim_area.as_deref()));
                    }
                    Err(e) => {
                        eprintln!("{}: {e}", f.display());
                        failed = true;
                    }
                }
            }
            if json {
                let v = if reports.len() == 1 {
                    serde_json::to_value(&reports[0])
                } else {
                    serde_json::to_value(&reports)
                };
                println!("{}", serde_json::to_string_pretty(&v.unwrap()).unwrap());
            } else {
                for r in &reports {
                    println!("{}", render(r));
                }
            }
            if failed {
                return ExitCode::from(2);
            }
        }
    }
    ExitCode::SUCCESS
}
