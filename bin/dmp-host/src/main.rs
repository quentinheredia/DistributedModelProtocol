//! Role H command line: offline planning, and a control plane that workers can join.
//! Running a model is still to come.

use std::{fs, net::SocketAddr, path::PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use dmp_core::{ModelMetadata, SolverConfig, proto::WorkerHandshake, solve_llt};
use dmp_discovery::mesh::Advertisement;
use dmp_transport::control::{ControlTimings, HostEvent, Registry, run_host};
use tokio::{net::UdpSocket, signal};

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
    /// Accept workers on the network and keep their layer assignments up to date
    Serve(ServeArgs),
}

#[derive(Args)]
struct ModelArgs {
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

impl From<ModelArgs> for ModelMetadata {
    fn from(args: ModelArgs) -> Self {
        Self {
            model_id: args.model_id,
            quantization_format: args.quantization,
            layer_count: args.layers,
            bytes_per_layer: args.layer_mib * BYTES_PER_MIB,
        }
    }
}

#[derive(Args)]
struct PlanArgs {
    /// WorkerHandshake JSON files, one per node
    #[arg(required = true)]
    workers: Vec<PathBuf>,
    #[command(flatten)]
    model: ModelArgs,
}

#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Address and UDP port to listen on
    #[arg(long, default_value = "0.0.0.0:9000")]
    listen: SocketAddr,
    /// Name that workers use to find this host
    #[arg(long, default_value = "dmp")]
    cluster: String,
    /// Do not announce this host; workers must then be given its address
    #[arg(long)]
    no_advertise: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Plan(args) => plan(args),
        Command::Serve(args) => serve(args).await,
    }
}

fn plan(args: PlanArgs) -> Result<()> {
    let workers = args
        .workers
        .iter()
        .map(read_handshake)
        .collect::<Result<Vec<_>>>()?;
    let llt = solve_llt(&args.model.into(), &workers, &SolverConfig::default())?;
    println!("{}", serde_json::to_string_pretty(&llt)?);
    Ok(())
}

fn read_handshake(path: &PathBuf) -> Result<WorkerHandshake> {
    let json = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&json)
        .with_context(|| format!("{} is not a valid WorkerHandshake", path.display()))
}

async fn serve(args: ServeArgs) -> Result<()> {
    let socket = UdpSocket::bind(args.listen)
        .await
        .with_context(|| format!("listening on {}", args.listen))?;
    let address = socket.local_addr()?;
    let _advertisement = (!args.no_advertise)
        .then(|| Advertisement::start(&args.cluster, address.port()))
        .transpose()?;
    eprintln!("listening on {address} for cluster {:?}", args.cluster);
    eprintln!("warning: the control plane is not authenticated; use a trusted network");

    let peer_timeout = ControlTimings::default().peer_timeout;
    let registry = Registry::new(args.model.into(), SolverConfig::default(), peer_timeout);
    tokio::select! {
        result = run_host(socket, registry, peer_timeout, report) => result?,
        result = signal::ctrl_c() => result?,
    }
    Ok(())
}

/// Status goes to stderr and tables to stdout, so tables can be piped elsewhere.
fn report(event: HostEvent) {
    match event {
        HostEvent::Joined(id) => eprintln!("{id} joined"),
        HostEvent::Left(id) => eprintln!("{id} left"),
        HostEvent::Lost(id) => eprintln!("{id} stopped responding"),
        HostEvent::Rejected(sender, reason) => eprintln!("rejected {sender}: {reason}"),
        HostEvent::PlanChanged(Err(reason)) => eprintln!("no layer table: {reason}"),
        HostEvent::PlanChanged(Ok(table)) => match serde_json::to_string(&table) {
            Ok(json) => println!("{json}"),
            Err(error) => eprintln!("could not print the layer table: {error}"),
        },
    }
}
