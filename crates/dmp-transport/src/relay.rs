//! Carries llama.cpp RPC traffic between the Host and a worker's local `rpc-server`.
//!
//! `rpc-server` has no access control, so it should listen on loopback only. This proxy
//! is its one way in, and it accepts connections from the Host alone. The check is by IP
//! address and nothing is encrypted: use it on trusted networks only.

use std::{
    io,
    net::{IpAddr, SocketAddr},
    time::Duration,
};

use socket2::{SockRef, TcpKeepalive};
use tokio::{
    io::copy_bidirectional_with_sizes,
    net::{TcpListener, TcpStream},
    task::JoinSet,
    time::{sleep, timeout},
};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// Avoids spinning when the system is out of file descriptors.
const ACCEPT_RETRY_DELAY: Duration = Duration::from_millis(100);
/// Activations are often megabytes, so larger buffers save system calls.
const BUFFER_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelayEvent {
    Opened(SocketAddr),
    Closed {
        peer: SocketAddr,
        bytes_from_host: u64,
        bytes_to_host: u64,
    },
    /// The connection did not come from the Host.
    Refused(SocketAddr),
    /// The local runtime could not be reached, or the connection broke.
    Failed {
        peer: SocketAddr,
        reason: String,
    },
    AcceptFailed(String),
}

/// Forwards connections from `host` to `backend` until dropped, which closes them all.
pub async fn run_relay(
    listener: TcpListener,
    host: IpAddr,
    backend: SocketAddr,
    mut on_event: impl FnMut(RelayEvent),
) {
    let mut connections = JoinSet::new();
    loop {
        tokio::select! {
            accepted = listener.accept() => match accepted {
                Ok((stream, peer)) if peer.ip() == host => {
                    on_event(RelayEvent::Opened(peer));
                    connections.spawn(async move { (peer, forward(stream, backend).await) });
                }
                Ok((_, peer)) => on_event(RelayEvent::Refused(peer)),
                Err(error) => {
                    on_event(RelayEvent::AcceptFailed(error.to_string()));
                    sleep(ACCEPT_RETRY_DELAY).await;
                }
            },
            Some(Ok((peer, outcome))) = connections.join_next() => on_event(match outcome {
                Ok((bytes_from_host, bytes_to_host)) => RelayEvent::Closed {
                    peer,
                    bytes_from_host,
                    bytes_to_host,
                },
                Err(error) => RelayEvent::Failed { peer, reason: error.to_string() },
            }),
        }
    }
}

/// Copies bytes both ways and returns how many went to the backend and to the Host.
async fn forward(mut host: TcpStream, backend: SocketAddr) -> io::Result<(u64, u64)> {
    let mut runtime = timeout(CONNECT_TIMEOUT, TcpStream::connect(backend))
        .await
        .unwrap_or_else(|_| Err(io::ErrorKind::TimedOut.into()))
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("no runtime listening on {backend}: {error}"),
            )
        })?;
    // RPC is request and response, so waiting to fill packets only adds latency.
    host.set_nodelay(true)?;
    runtime.set_nodelay(true)?;
    // A connection may sit idle between prompts, so probe it instead of timing it out.
    let keepalive = TcpKeepalive::new()
        .with_time(Duration::from_secs(10))
        .with_interval(Duration::from_secs(5))
        .with_retries(3);
    SockRef::from(&host).set_tcp_keepalive(&keepalive)?;
    copy_bidirectional_with_sizes(&mut host, &mut runtime, BUFFER_BYTES, BUFFER_BYTES).await
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;

    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        sync::mpsc,
        task::JoinHandle,
    };

    use super::*;

    const LOCAL: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
    /// Generous, so that a busy CI machine does not cause false failures.
    const TEST_TIMEOUT: Duration = Duration::from_secs(10);

    async fn local_listener() -> (TcpListener, SocketAddr) {
        let listener = TcpListener::bind((LOCAL, 0)).await.unwrap();
        let address = listener.local_addr().unwrap();
        (listener, address)
    }

    struct Relay {
        address: SocketAddr,
        events: mpsc::UnboundedReceiver<RelayEvent>,
        task: JoinHandle<()>,
    }

    impl Relay {
        async fn start(host: IpAddr, backend: SocketAddr) -> Self {
            let (listener, address) = local_listener().await;
            let (sender, events) = mpsc::unbounded_channel();
            let task = tokio::spawn(run_relay(listener, host, backend, move |event| {
                let _ = sender.send(event);
            }));
            Self {
                address,
                events,
                task,
            }
        }

        async fn next_event(&mut self) -> RelayEvent {
            within(self.events.recv()).await.unwrap()
        }
    }

    async fn within<T>(future: impl Future<Output = T>) -> T {
        timeout(TEST_TIMEOUT, future).await.unwrap()
    }

    /// The peer may see a reset or a clean end, depending on timing. Both mean closed.
    async fn assert_closed(stream: &mut TcpStream) {
        let read = within(stream.read(&mut [0; 1])).await;
        assert!(matches!(read, Ok(0) | Err(_)), "still open: {read:?}");
    }

    #[tokio::test]
    async fn large_payloads_pass_through_unchanged_in_both_directions() {
        let (backend, backend_address) = local_listener().await;
        tokio::spawn(async move {
            let (stream, _) = backend.accept().await.unwrap();
            let (mut reader, mut writer) = stream.into_split();
            tokio::io::copy(&mut reader, &mut writer).await.unwrap();
        });
        let mut relay = Relay::start(LOCAL, backend_address).await;

        let payload: Vec<u8> = (0..8_000_000u32).map(|i| (i % 251) as u8).collect();
        let stream = TcpStream::connect(relay.address).await.unwrap();
        let (mut reader, mut writer) = stream.into_split();
        let outgoing = payload.clone();
        tokio::spawn(async move {
            writer.write_all(&outgoing).await.unwrap();
            writer.shutdown().await.unwrap();
        });
        let mut echoed = Vec::new();
        within(reader.read_to_end(&mut echoed)).await.unwrap();

        assert!(echoed == payload, "payload was altered");
        assert!(matches!(relay.next_event().await, RelayEvent::Opened(_)));
        assert!(matches!(
            relay.next_event().await,
            RelayEvent::Closed {
                bytes_from_host: 8_000_000,
                bytes_to_host: 8_000_000,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn only_the_host_may_connect() {
        let (backend, backend_address) = local_listener().await;
        let other_host = IpAddr::from([10, 0, 0, 1]);
        let mut relay = Relay::start(other_host, backend_address).await;

        let mut stream = TcpStream::connect(relay.address).await.unwrap();
        assert!(matches!(relay.next_event().await, RelayEvent::Refused(_)));
        assert_closed(&mut stream).await;
        let contacted = timeout(Duration::from_millis(100), backend.accept()).await;
        assert!(contacted.is_err(), "the runtime was contacted");
    }

    #[tokio::test]
    async fn a_missing_runtime_is_reported_and_the_relay_keeps_working() {
        let (unused, backend_address) = local_listener().await;
        drop(unused);
        let mut relay = Relay::start(LOCAL, backend_address).await;

        for _ in 0..2 {
            let mut stream = TcpStream::connect(relay.address).await.unwrap();
            assert!(matches!(relay.next_event().await, RelayEvent::Opened(_)));
            assert!(matches!(
                relay.next_event().await,
                RelayEvent::Failed { .. }
            ));
            assert_closed(&mut stream).await;
        }
    }

    #[tokio::test]
    async fn stopping_the_relay_closes_open_connections() {
        let (backend, backend_address) = local_listener().await;
        let relay = Relay::start(LOCAL, backend_address).await;
        let mut host_side = TcpStream::connect(relay.address).await.unwrap();
        let (mut runtime_side, _) = within(backend.accept()).await.unwrap();

        relay.task.abort();
        assert_closed(&mut host_side).await;
        assert_closed(&mut runtime_side).await;
    }
}
