//! Role H command line. Only offline planning exists so far; discovery, transport
//! and inference are still to come.

use std::{fs, path::PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use dmp_core::{ModelMetadata, SolverConfig, proto::WorkerHandshake, solve_llt};

const BYTES_PER_MIB: u64 = 1024 * 1024;

#[derive(Parser)]
#[command(version, about = "DMP host (Role H)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Compute a Layer Location Table from saved worker handshakes and print it as JSON
    Plan(PlanArgs),
}

#[derive(Args)]
struct PlanArgs {
    /// WorkerHandshake JSON files, one per node
    #[arg(required = true)]
    workers: Vec<PathBuf>,
    #[arg(long, default_value = "unnamed-model")]
    model_id: String,
    #[arg(long, default_value = "Q4_K_M")]
    quantization: String,
    /// Number of transformer layers in the model
    #[arg(long)]
    layers: u32,
    /// Size of one quantized layer in MiB
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=1_048_576))]
    layer_mib: u64,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Plan(args) => plan(args),
    }
}

fn plan(args: PlanArgs) -> Result<()> {
    let workers = args
        .workers
        .iter()
        .map(read_handshake)
        .collect::<Result<Vec<_>>>()?;
    let model = ModelMetadata {
        model_id: args.model_id,
        quantization_format: args.quantization,
        layer_count: args.layers,
        bytes_per_layer: args.layer_mib * BYTES_PER_MIB,
    };
    let llt = solve_llt(&model, &workers, &SolverConfig::default())?;
    println!("{}", serde_json::to_string_pretty(&llt)?);
    Ok(())
}

fn read_handshake(path: &PathBuf) -> Result<WorkerHandshake> {
    let json = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&json)
        .with_context(|| format!("{} is not a valid WorkerHandshake", path.display()))
}
