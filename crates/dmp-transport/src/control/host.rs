use std::{
    net::SocketAddr,
    time::{Duration, Instant},
};

use dmp_core::{
    DmpError,
    proto::{HeartbeatAck, LayerLocationTable, control_message::Body},
};
use tokio::{net::UdpSocket, time::interval};

use super::{
    codec::{MAX_DATAGRAM, decode, encode},
    receive,
    registry::{Registry, Rejection},
};
use crate::TransportError;

const EXPIRY_CHECKS_PER_TIMEOUT: u32 = 8;

#[derive(Debug, Clone, PartialEq)]
pub enum HostEvent {
    Joined(String),
    Left(String),
    /// The worker went silent for longer than the timeout.
    Lost(String),
    Rejected(SocketAddr, Rejection),
    /// There is a new table, or a new reason for not having one.
    PlanChanged(Result<LayerLocationTable, DmpError>),
}

/// Serves workers until the socket fails.
pub async fn run_host(
    socket: UdpSocket,
    mut registry: Registry,
    peer_timeout: Duration,
    mut on_event: impl FnMut(HostEvent),
) -> Result<(), TransportError> {
    let mut expiry_check = interval(peer_timeout / EXPIRY_CHECKS_PER_TIMEOUT);
    let mut buffer = [0; MAX_DATAGRAM];
    loop {
        let previous_plan = registry.plan().clone();
        tokio::select! {
            received = receive(&socket, &mut buffer) => {
                let (length, sender) = received?;
                match decode(&buffer[..length]) {
                    Some(Body::Heartbeat(heartbeat)) => {
                        let Some(handshake) = heartbeat.worker else { continue };
                        let id = handshake.worker_id.clone();
                        match registry.heartbeat(handshake, sender, Instant::now()) {
                            Ok(is_new) => {
                                send_plan(&socket, &registry, sender, heartbeat.sequence).await?;
                                if is_new {
                                    on_event(HostEvent::Joined(id));
                                }
                            }
                            Err(reason) => on_event(HostEvent::Rejected(sender, reason)),
                        }
                    }
                    Some(Body::Leave(leave)) if registry.leave(&leave.worker_id, sender) => {
                        on_event(HostEvent::Left(leave.worker_id));
                    }
                    _ => {}
                }
            }
            _ = expiry_check.tick() => {
                for id in registry.expire(Instant::now()) {
                    on_event(HostEvent::Lost(id));
                }
            }
        }
        if *registry.plan() != previous_plan {
            for address in registry.addresses() {
                send_plan(&socket, &registry, address, 0).await?;
            }
            on_event(HostEvent::PlanChanged(registry.plan().clone()));
        }
    }
}

async fn send_plan(
    socket: &UdpSocket,
    registry: &Registry,
    worker: SocketAddr,
    sequence: u64,
) -> Result<(), TransportError> {
    let ack = encode(Body::HeartbeatAck(HeartbeatAck {
        sequence,
        table: registry.plan().as_ref().ok().cloned(),
    }))?;
    // One unreachable worker must not stop the Host; it will expire if it stays away.
    let _ = socket.send_to(&ack, worker).await;
    Ok(())
}
