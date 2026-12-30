use std::net::SocketAddr;

use dmp_core::proto::{
    Heartbeat, HeartbeatAck, LayerLocationTable, Leave, WorkerHandshake, control_message::Body,
};
use tokio::{
    net::UdpSocket,
    time::{Instant, timeout_at},
};

use super::{
    ControlTimings,
    codec::{MAX_DATAGRAM, decode, encode},
    receive,
};
use crate::TransportError;

#[derive(Debug, Clone, PartialEq)]
pub enum WorkerEvent {
    /// The Host answered for the first time.
    Connected,
    /// The Host sent a different table, or `None` if the cluster cannot hold the model.
    TableChanged(Option<LayerLocationTable>),
}

/// A Worker's connection to one Host.
pub struct WorkerLink {
    socket: UdpSocket,
    host: SocketAddr,
    timings: ControlTimings,
}

impl WorkerLink {
    pub fn new(socket: UdpSocket, host: SocketAddr, timings: ControlTimings) -> Self {
        Self {
            socket,
            host,
            timings,
        }
    }

    /// Sends heartbeats until the Host goes silent, which returns `HostLost`.
    ///
    /// `describe` supplies fresh telemetry for each heartbeat. Its RTT is replaced by
    /// the one measured from the Host's replies.
    pub async fn run(
        &self,
        mut describe: impl AsyncFnMut() -> WorkerHandshake,
        mut on_event: impl FnMut(WorkerEvent),
    ) -> Result<(), TransportError> {
        let mut last_heard = Instant::now();
        let mut table: Option<Option<LayerLocationTable>> = None;
        let mut rtt_microseconds = 0;

        for sequence in 1u64.. {
            let cycle_start = Instant::now();
            let mut handshake = describe().await;
            if let Some(network) = &mut handshake.network {
                network.rtt_microseconds = rtt_microseconds;
            }
            let heartbeat = encode(Body::Heartbeat(Heartbeat {
                sequence,
                worker: Some(handshake),
            }))?;
            let sent = Instant::now();
            // The network may be down for a moment; the timeout below decides when to give up.
            let _ = self.socket.send_to(&heartbeat, self.host).await;

            // Slow telemetry must not leave the Host without time to answer.
            let interval = self.timings.heartbeat_interval;
            let next_cycle = (cycle_start + interval).max(sent + interval / 2);
            while let Ok(ack) = timeout_at(next_cycle, self.receive_ack()).await {
                let ack = ack?;
                last_heard = Instant::now();
                if ack.sequence == sequence {
                    rtt_microseconds = sent.elapsed().as_micros().try_into().unwrap_or(u32::MAX);
                }
                if table.is_none() {
                    on_event(WorkerEvent::Connected);
                }
                if table.as_ref() != Some(&ack.table) {
                    table = Some(ack.table.clone());
                    on_event(WorkerEvent::TableChanged(ack.table));
                }
            }
            if last_heard.elapsed() > self.timings.peer_timeout {
                break;
            }
        }
        Err(TransportError::HostLost(self.host))
    }

    /// Tells the Host that this Worker is shutting down.
    pub async fn leave(&self, worker_id: String) -> Result<(), TransportError> {
        let message = encode(Body::Leave(Leave { worker_id }))?;
        self.socket.send_to(&message, self.host).await?;
        Ok(())
    }

    /// Waits for the next reply, ignoring anything that is not from the Host.
    async fn receive_ack(&self) -> Result<HeartbeatAck, TransportError> {
        let mut buffer = [0; MAX_DATAGRAM];
        loop {
            let (length, sender) = receive(&self.socket, &mut buffer).await?;
            if sender != self.host {
                continue;
            }
            if let Some(Body::HeartbeatAck(ack)) = decode(&buffer[..length]) {
                return Ok(ack);
            }
        }
    }
}
