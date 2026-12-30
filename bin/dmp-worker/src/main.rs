//! Role W command line. It can describe this machine; joining a Host is still to come.

use std::{
    net::{Ipv4Addr, SocketAddr, UdpSocket},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use dmp_core::proto::{NodeRole, WorkerHandshake};
use dmp_probe::{collect_device_telemetry, collect_memory_tiers, collect_network_telemetry};

/// A documentation-only address (RFC 5737), used to ask the OS for its default route.
const ANY_REMOTE: SocketAddr =
    SocketAddr::new(std::net::IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1)), 9);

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
}

#[derive(Args)]
struct ProbeArgs {
    /// Unique name for this node, for example ID-02
    #[arg(long)]
    worker_id: String,
    /// Host address (IP:port) to measure the link to; defaults to the default route
    #[arg(long)]
    host: Option<SocketAddr>,
    #[arg(long, default_value_t = 9000)]
    control_port: u16,
    #[arg(long, default_value_t = 9001)]
    tensor_port: u16,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Probe(args) => probe(args).await,
    }
}

async fn probe(args: ProbeArgs) -> Result<()> {
    let (memory_tiers, network, device) = tokio::try_join!(
        collect_memory_tiers(),
        collect_network_telemetry(args.host),
        collect_device_telemetry(),
    )?;
    let mut endpoint = local_address(args.host.unwrap_or(ANY_REMOTE))?;
    endpoint.set_port(args.control_port);
    let control_endpoint = endpoint.to_string();
    endpoint.set_port(args.tensor_port);

    let handshake = WorkerHandshake {
        worker_id: args.worker_id,
        role: NodeRole::Worker.into(),
        control_endpoint,
        tensor_endpoint: endpoint.to_string(),
        memory_tiers,
        network: Some(network),
        device: Some(device),
        timestamp_unix_ms: SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis() as u64,
    };
    println!("{}", serde_json::to_string_pretty(&handshake)?);
    Ok(())
}

/// Finds which local address reaches `remote`. Connecting UDP sends no packets.
fn local_address(remote: SocketAddr) -> Result<SocketAddr> {
    let unspecified = if remote.is_ipv4() {
        "0.0.0.0:0"
    } else {
        "[::]:0"
    };
    let socket = UdpSocket::bind(unspecified)?;
    socket.connect(remote).context("no network route")?;
    Ok(socket.local_addr()?)
}
