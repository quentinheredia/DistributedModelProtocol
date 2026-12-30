//! Role H command line: offline planning, and a control plane that workers can join and
//! that can run a model across them with llama.cpp.

use std::{fs, net::SocketAddr, path::PathBuf, time::Duration};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use dmp_adapter::{
    llama::{LlamaServer, LlamaServerEvent, split_flags},
    shutdown_signal,
};
use dmp_core::{
    ModelMetadata, SolverConfig,
    proto::{LayerLocationTable, WorkerHandshake},
    solve_llt,
};
use dmp_discovery::mesh::Advertisement;
use dmp_transport::control::{ControlTimings, HostEvent, Registry, run_host};
use tokio::{net::UdpSocket, sync::watch};

const BYTES_PER_MIB: u64 = 1024 * 1024;
const TABLE_SETTLE_TIME: Duration = Duration::from_secs(3);
const RESTART_DELAY: Duration = Duration::from_secs(5);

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
    metadata: ModelArgs,
    /// Address and UDP port to listen on
    #[arg(long, default_value = "0.0.0.0:9000")]
    listen: SocketAddr,
    /// Name that workers use to find this host
    #[arg(long, default_value = "dmp")]
    cluster: String,
    /// Do not announce this host; workers must then be given its address
    #[arg(long)]
    no_advertise: bool,
    /// GGUF file to serve across the workers; without it, only the layer table is computed
    #[arg(long)]
    model: Option<PathBuf>,
    /// The llama-server program, built with RPC support
    #[arg(long, default_value = "llama-server", requires = "model")]
    llama_server: PathBuf,
    /// Further options for llama-server, after `--`
    #[arg(last = true, requires = "model")]
    llama_args: Vec<String>,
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
    let registry = Registry::new(args.metadata.into(), SolverConfig::default(), peer_timeout);
    let (tables, latest_table) = watch::channel(None);
    let on_event = |event| {
        if let HostEvent::PlanChanged(plan) = &event {
            tables.send_replace(plan.as_ref().ok().cloned());
        }
        report(event);
    };
    let llama = args.model.map(|model| LlamaServer {
        program: args.llama_server,
        model,
        extra_args: args.llama_args,
        settle_time: TABLE_SETTLE_TIME,
        restart_delay: RESTART_DELAY,
    });
    let inference = async {
        match &llama {
            Some(server) => server.run(latest_table, report_llama).await,
            None => print_flags(latest_table).await,
        }
    };
    tokio::select! {
        result = run_host(socket, registry, peer_timeout, on_event) => result?,
        () = inference => {}
        result = shutdown_signal() => result?,
    }
    Ok(())
}

/// Shows how to start llama.cpp by hand with each new table.
async fn print_flags(mut tables: watch::Receiver<Option<LayerLocationTable>>) {
    while tables.changed().await.is_ok() {
        if let Some(table) = tables.borrow_and_update().as_ref() {
            eprintln!("llama.cpp options: {}", split_flags(table).join(" "));
        }
    }
}

fn report_llama(event: LlamaServerEvent) {
    match event {
        LlamaServerEvent::Started(version, flags) => {
            eprintln!(
                "started llama-server for table {version}: {}",
                flags.join(" ")
            );
        }
        LlamaServerEvent::Replaced => eprintln!("stopped llama-server: the table changed"),
        LlamaServerEvent::Exited(status) => eprintln!("llama-server stopped ({status})"),
        LlamaServerEvent::Failed(error) => eprintln!("{error}"),
    }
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
