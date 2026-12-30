//! Role W command line. It can describe this machine, and join a Host and
//! compute layers for it with a local llama.cpp `rpc-server`.

use std::{
    io,
    net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket},
    path::PathBuf,
    pin::pin,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use dmp_adapter::{llama::RpcServer, shutdown_signal};
use dmp_core::proto::{MemoryCategory, NetworkTelemetry, NodeRole, WorkerHandshake};
use dmp_discovery::mesh::find_host;
use dmp_probe::{
    ComputeDevice, ProbeError, collect_device_telemetry, collect_link_telemetry,
    collect_memory_tiers, collect_network_telemetry,
};
use dmp_transport::{
    control::{ControlTimings, WorkerEvent, WorkerLink},
    relay::{RelayEvent, run_relay},
};
use tokio::{net::TcpListener, time::sleep};

const DISCOVERY_PATIENCE: Duration = Duration::from_secs(5);
const BYTES_PER_MIB: u64 = 1024 * 1024;
const RETRY_DELAY: Duration = Duration::from_secs(2);

/// A documentation-only address (RFC 5737), used to ask the OS for its default route.
const ANY_REMOTE: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)), 9);

#[derive(Parser)]
#[command(version, about = "DMP worker (Role W)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Measure this machine and print its WorkerHandshake as JSON
    Probe(ProbeArgs),
    /// Join a host and stay registered until interrupted
    Join(JoinArgs),
}

#[derive(Args)]
struct NodeArgs {
    /// Unique name for this node, for example ID-02
    #[arg(long)]
    worker_id: String,
    #[arg(long, default_value_t = 9000)]
    control_port: u16,
    #[arg(long, default_value_t = 9001)]
    tensor_port: u16,
    /// Bandwidth in MB/s of the memory that holds the layers, for hardware that DMP does
    /// not know. The host gives few layers to a worker without one.
    #[arg(long)]
    memory_bandwidth_mbps: Option<u32>,
}

#[derive(Args)]
struct ProbeArgs {
    #[command(flatten)]
    node: NodeArgs,
    /// Host address (IP:port) to measure the link to; defaults to the default route
    #[arg(long)]
    host: Option<SocketAddr>,
}

#[derive(Args)]
struct JoinArgs {
    #[command(flatten)]
    node: NodeArgs,
    /// Host address (IP:port); found automatically when omitted
    #[arg(long)]
    host: Option<SocketAddr>,
    /// The llama.cpp rpc-server program to run on this machine
    #[arg(long, default_value = "ggml-rpc-server")]
    rpc_server: PathBuf,
    /// The device rpc-server should use, for example CUDA0; needed only if it has several
    #[arg(long)]
    rpc_device: Option<String>,
    /// Use an rpc-server that is already running on this port of 127.0.0.1 instead
    #[arg(long, conflicts_with_all = ["rpc_server", "rpc_device"])]
    rpc_port: Option<u16>,
    /// Name of the cluster to look for
    #[arg(long, default_value = "dmp")]
    cluster: String,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Probe(args) => probe(args).await,
        Command::Join(args) => join(args).await,
    }
}

async fn probe(args: ProbeArgs) -> Result<()> {
    let local = local_address(args.host.unwrap_or(ANY_REMOTE))?;
    let network = collect_network_telemetry(args.host);
    let handshake = describe(&args.node, local, &ComputeDevice::Any, network).await?;
    println!("{}", serde_json::to_string_pretty(&handshake)?);
    Ok(())
}

/// Measures this machine. `local` is the address that other nodes can reach it on.
async fn describe(
    node: &NodeArgs,
    local: IpAddr,
    device: &ComputeDevice,
    network: impl Future<Output = Result<NetworkTelemetry, ProbeError>>,
) -> Result<WorkerHandshake> {
    let (mut memory_tiers, network, device) = tokio::try_join!(
        collect_memory_tiers(device),
        network,
        collect_device_telemetry()
    )?;
    if let Some(bandwidth) = node.memory_bandwidth_mbps {
        for tier in &mut memory_tiers {
            if tier.category() != MemoryCategory::Cat3NvmeSwap {
                tier.bandwidth_mbps = bandwidth;
            }
        }
    }
    Ok(WorkerHandshake {
        worker_id: node.worker_id.clone(),
        role: NodeRole::Worker.into(),
        control_endpoint: SocketAddr::new(local, node.control_port).to_string(),
        tensor_endpoint: SocketAddr::new(local, node.tensor_port).to_string(),
        memory_tiers,
        network: Some(network),
        device: Some(device),
        timestamp_unix_ms: SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64,
    })
}

/// Keeps this machine registered, looking for the Host again whenever it disappears.
async fn join(args: JoinArgs) -> Result<()> {
    // One listener for the whole run, so that an interrupt is never missed or split.
    let mut interrupt = pin!(shutdown_signal());
    // Fail now, rather than on every attempt, if the runtime cannot work at all.
    tokio::select! {
        runtime = Runtime::start(&args) => drop(runtime?),
        _ = &mut interrupt => return Ok(()),
    }
    for attempt in 0.. {
        let host = tokio::select! {
            located = locate_host(&args, attempt) => located,
            _ = &mut interrupt => return Ok(()),
        };
        let outcome = match host {
            Ok(host) => stay_joined(&args, host, interrupt.as_mut()).await,
            Err(error) => Err(error),
        };
        match outcome {
            Ok(()) => return Ok(()),
            Err(error) => eprintln!("{error:#}; trying again"),
        }
        tokio::select! {
            () = sleep(RETRY_DELAY) => {}
            _ = &mut interrupt => return Ok(()),
        }
    }
    Ok(())
}

/// The local rpc-server: started and watched by us, or managed by the user.
enum Runtime {
    Managed(Box<RpcServer>),
    External(SocketAddr),
}

impl Runtime {
    async fn start(args: &JoinArgs) -> Result<Self> {
        if let Some(port) = args.rpc_port {
            return Ok(Self::External((Ipv4Addr::LOCALHOST, port).into()));
        }
        let server = RpcServer::start(&args.rpc_server, args.rpc_device.as_deref())
            .await
            .context(
                "llama.cpp's rpc-server is needed: use a build with RPC and pass --rpc-server",
            )?;
        Ok(Self::Managed(Box::new(server)))
    }

    fn address(&self) -> SocketAddr {
        match self {
            Self::Managed(server) => server.address(),
            Self::External(address) => *address,
        }
    }

    /// The device that layers will run on, as far as the server told us.
    fn device(&self) -> ComputeDevice {
        let device = match self {
            Self::Managed(server) => server.device(),
            Self::External(_) => None,
        };
        match device {
            None => ComputeDevice::Any,
            Some(device) if device.is_cpu() => ComputeDevice::Cpu,
            Some(device) => ComputeDevice::Gpu {
                label: device.description.clone(),
                total_bytes: device.total_bytes,
                available_bytes: device.free_bytes,
            },
        }
    }

    /// Waits until a managed server stops unexpectedly.
    async fn stopped(&mut self) -> anyhow::Error {
        match self {
            Self::Managed(server) => server.stopped().await.into(),
            Self::External(_) => std::future::pending().await,
        }
    }
}

async fn locate_host(args: &JoinArgs, attempt: usize) -> Result<SocketAddr> {
    if let Some(host) = args.host {
        return Ok(host);
    }
    let addresses = find_host(&args.cluster, DISCOVERY_PATIENCE).await?;
    // Some addresses may be unreachable from here, so each attempt tries the next one.
    Ok(addresses[attempt % addresses.len()])
}

/// Returns `Ok` when interrupted by the user and an error when the Host is lost.
async fn stay_joined(
    args: &JoinArgs,
    host: SocketAddr,
    interrupt: impl Future<Output = io::Result<()>>,
) -> Result<()> {
    let node = &args.node;
    let local = local_address(host)?;
    let socket = tokio::net::UdpSocket::bind((local, node.control_port))
        .await
        .with_context(|| format!("listening on {local}:{}", node.control_port))?;
    let tensor_listener = TcpListener::bind((local, node.tensor_port))
        .await
        .with_context(|| format!("listening on {local}:{}", node.tensor_port))?;
    // A fresh runtime for each Host also frees whatever the previous one had loaded.
    let mut runtime = Runtime::start(args).await?;
    let device = runtime.device();
    let link_to_host = || collect_link_telemetry(Some(host.ip()));
    let mut latest = describe(node, local, &device, link_to_host()).await?;
    warn_about_unknown_bandwidth(&latest);
    eprintln!("contacting host {host}");

    let link = WorkerLink::new(socket, host, ControlTimings::default());
    let heartbeats = link.run(
        async || {
            match describe(node, local, &device, link_to_host()).await {
                Ok(fresh) => latest = fresh,
                Err(error) => eprintln!("using earlier telemetry: {error:#}"),
            }
            latest.clone()
        },
        |event| report(&node.worker_id, event),
    );
    // Ends together with the heartbeats, so a lost Host's connections are closed too.
    let relay = run_relay(tensor_listener, host.ip(), runtime.address(), report_relay);
    tokio::select! {
        result = heartbeats => Ok(result?),
        () = relay => unreachable!("the relay runs until it is dropped"),
        error = runtime.stopped() => {
            // The Host can then plan without this machine at once.
            link.leave(node.worker_id.clone()).await?;
            Err(error)
        }
        _ = interrupt => Ok(link.leave(node.worker_id.clone()).await?),
    }
}

fn warn_about_unknown_bandwidth(handshake: &WorkerHandshake) {
    // Tiers are listed fastest first, so this is the memory that is filled first.
    if let Some(tier) = handshake.memory_tiers.first()
        && tier.bandwidth_mbps == 0
    {
        eprintln!(
            "the memory bandwidth of {:?} is not known, so the host may give this machine few \
             layers; set it with --memory-bandwidth-mbps",
            tier.hardware_label
        );
    }
}

fn report(worker_id: &str, event: WorkerEvent) {
    match event {
        WorkerEvent::Connected => eprintln!("connected"),
        WorkerEvent::TableChanged(None) => {
            eprintln!("waiting: the cluster cannot hold the model yet");
        }
        WorkerEvent::TableChanged(Some(table)) => {
            let version = table.llt_version;
            let mut assigned = table
                .pipeline
                .iter()
                .filter(|assignment| assignment.worker_id == worker_id)
                .peekable();
            if assigned.peek().is_none() {
                eprintln!("table {version}: no layers assigned");
            }
            for block in assigned {
                let (start, end) = (block.start_layer, block.end_layer);
                let tier = block.target_tier().as_str_name();
                eprintln!("table {version}: layers {start}-{end} in {tier}");
            }
        }
    }
}

/// llama.cpp opens dozens of tiny connections while loading a model, so only those that
/// moved a meaningful amount of data are worth a line.
fn report_relay(event: RelayEvent) {
    match event {
        RelayEvent::Closed {
            peer,
            bytes_from_host,
            bytes_to_host,
        } if bytes_from_host + bytes_to_host >= BYTES_PER_MIB => eprintln!(
            "tensor connection from {peer} closed: {} MiB in, {} MiB out",
            bytes_from_host / BYTES_PER_MIB,
            bytes_to_host / BYTES_PER_MIB,
        ),
        RelayEvent::Opened(_) | RelayEvent::Closed { .. } => {}
        RelayEvent::Refused(peer) => eprintln!("refused {peer}: not the host"),
        RelayEvent::Failed { peer, reason } => eprintln!("tensor connection from {peer}: {reason}"),
        RelayEvent::AcceptFailed(reason) => eprintln!("could not accept a connection: {reason}"),
    }
}

/// Finds which local address reaches `remote`. Connecting UDP sends no packets.
fn local_address(remote: SocketAddr) -> Result<IpAddr> {
    let unspecified = if remote.is_ipv4() {
        "0.0.0.0:0"
    } else {
        "[::]:0"
    };
    let socket = UdpSocket::bind(unspecified)?;
    socket.connect(remote).context("no network route")?;
    Ok(socket.local_addr()?.ip())
}
