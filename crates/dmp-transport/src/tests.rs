use std::{
    net::SocketAddr,
    time::{Duration, Instant},
};

use dmp_core::{
    DmpError, ModelMetadata, SolverConfig,
    proto::{
        Heartbeat, HeartbeatAck, MemoryCategory, MemoryTier, NetworkTelemetry, WorkerHandshake,
        control_message::Body,
    },
};
use tokio::{
    net::UdpSocket,
    sync::mpsc,
    task::{LocalSet, spawn_local},
    time::timeout,
};

use crate::{
    TransportError,
    control::{
        ControlTimings, HostEvent, Registry, Rejection, WorkerEvent, WorkerLink, codec::encode,
        run_host,
    },
};

const PEER_TIMEOUT: Duration = Duration::from_millis(400);
const TIMINGS: ControlTimings = ControlTimings {
    heartbeat_interval: Duration::from_millis(50),
    peer_timeout: PEER_TIMEOUT,
};
/// Generous, so that a busy CI machine does not cause false failures.
const TEST_TIMEOUT: Duration = Duration::from_secs(10);

fn registry(layer_count: usize) -> Registry {
    let model = ModelMetadata {
        model_id: "test-model".into(),
        quantization_format: "Q4_K_M".into(),
        layer_bytes: vec![1; layer_count],
        output_bytes: 0,
        worker_bytes: 0,
    };
    let config = SolverConfig {
        safety_margin_pct: 0.0,
        ..SolverConfig::default()
    };
    Registry::new(model, config, PEER_TIMEOUT)
}

fn address(last_octet: u8) -> SocketAddr {
    SocketAddr::from(([10, 0, 0, last_octet], 9000))
}

/// A worker that can hold ten layers.
fn worker(id: &str, control: SocketAddr) -> WorkerHandshake {
    WorkerHandshake {
        worker_id: id.into(),
        tensor_endpoint: SocketAddr::new(control.ip(), 9001).to_string(),
        memory_tiers: vec![MemoryTier {
            category: MemoryCategory::Cat2SysRam.into(),
            total_bytes: 10,
            available_bytes: 10,
            bandwidth_mbps: 1,
            hardware_label: String::new(),
        }],
        network: Some(NetworkTelemetry::default()),
        ..Default::default()
    }
}

fn version(registry: &Registry) -> u64 {
    registry.plan().as_ref().unwrap().llt_version
}

#[test]
fn a_plan_appears_once_the_cluster_is_large_enough() {
    let mut registry = registry(15);
    let now = Instant::now();
    registry
        .heartbeat(worker("a", address(1)), address(1), now)
        .unwrap();
    assert!(registry.plan().is_err());
    registry
        .heartbeat(worker("b", address(2)), address(2), now)
        .unwrap();
    assert_eq!(registry.plan().as_ref().unwrap().pipeline.len(), 2);
}

#[test]
fn changing_free_memory_does_not_replan() {
    let mut registry = registry(10);
    let now = Instant::now();
    registry
        .heartbeat(worker("a", address(1)), address(1), now)
        .unwrap();
    let mut busier = worker("a", address(1));
    busier.memory_tiers[0].available_bytes = 1;
    registry.heartbeat(busier, address(1), now).unwrap();
    assert_eq!(version(&registry), 1);
}

#[test]
fn only_silent_workers_expire() {
    let mut registry = registry(10);
    let start = Instant::now();
    registry
        .heartbeat(worker("a", address(1)), address(1), start)
        .unwrap();
    registry
        .heartbeat(worker("b", address(2)), address(2), start)
        .unwrap();
    let later = start + PEER_TIMEOUT;
    registry
        .heartbeat(worker("b", address(2)), address(2), later)
        .unwrap();
    assert!(registry.expire(later).is_empty());
    assert_eq!(registry.expire(later + Duration::from_millis(1)), ["a"]);
}

#[test]
fn versions_keep_rising_after_the_plan_is_lost() {
    let mut registry = registry(10);
    let now = Instant::now();
    registry
        .heartbeat(worker("a", address(1)), address(1), now)
        .unwrap();
    assert!(registry.leave("a", address(1)));
    assert!(registry.plan().is_err());
    registry
        .heartbeat(worker("a", address(1)), address(1), now)
        .unwrap();
    assert_eq!(version(&registry), 2);
}

#[test]
fn a_worker_id_cannot_be_taken_over_or_removed_from_another_address() {
    let mut registry = registry(10);
    let now = Instant::now();
    registry
        .heartbeat(worker("a", address(1)), address(1), now)
        .unwrap();
    assert_eq!(
        registry.heartbeat(worker("a", address(2)), address(2), now),
        Err(Rejection::IdInUse("a".into()))
    );
    assert!(!registry.leave("a", address(2)));
}

#[test]
fn tensors_cannot_be_directed_at_a_third_machine() {
    assert!(matches!(
        registry(10).heartbeat(worker("a", address(3)), address(1), Instant::now()),
        Err(Rejection::ForeignEndpoint(_))
    ));
}

#[test]
fn a_bad_handshake_does_not_disturb_the_plan() {
    let mut registry = registry(10);
    let now = Instant::now();
    registry
        .heartbeat(worker("a", address(1)), address(1), now)
        .unwrap();
    let mut broken = worker("b", address(2));
    broken.network = None;
    assert!(matches!(
        registry.heartbeat(broken, address(2), now),
        Err(Rejection::Invalid(DmpError::InvalidTelemetry { .. }))
    ));
    assert_eq!(version(&registry), 1);
}

#[test]
fn the_largest_possible_table_fits_in_one_datagram() {
    let mut registry = registry(16 * 3);
    let now = Instant::now();
    for i in 0..16u16 {
        let ip = std::net::Ipv6Addr::new(
            0xfd00,
            0x1111,
            0x2222,
            0x3333,
            0x4444,
            0x5555,
            0x6666,
            0x1000 + i,
        );
        let control = SocketAddr::from((ip, 65535));
        let mut handshake = worker(&format!("{i:032}"), control);
        handshake.memory_tiers = [
            MemoryCategory::Cat1Gpu,
            MemoryCategory::Cat2SysRam,
            MemoryCategory::Cat3NvmeSwap,
        ]
        .map(|category| MemoryTier {
            category: category.into(),
            total_bytes: 1,
            available_bytes: 1,
            ..Default::default()
        })
        .to_vec();
        registry.heartbeat(handshake, control, now).unwrap();
    }
    let table = registry.plan().clone().unwrap();
    assert_eq!(table.pipeline.len(), 16 * 3);
    let ack = HeartbeatAck {
        sequence: u64::MAX,
        table: Some(table),
    };
    encode(Body::HeartbeatAck(ack)).unwrap();
}

async fn local_socket() -> (UdpSocket, SocketAddr) {
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let address = socket.local_addr().unwrap();
    (socket, address)
}

/// Starts a Host on loopback and returns its address and events.
async fn start_host(layer_count: usize) -> (SocketAddr, mpsc::UnboundedReceiver<HostEvent>) {
    let (socket, address) = local_socket().await;
    let (events, receiver) = mpsc::unbounded_channel();
    tokio::spawn(run_host(
        socket,
        registry(layer_count),
        PEER_TIMEOUT,
        move |event| {
            let _ = events.send(event);
        },
    ));
    (address, receiver)
}

async fn next<T>(events: &mut mpsc::UnboundedReceiver<T>) -> T {
    timeout(TEST_TIMEOUT, events.recv()).await.unwrap().unwrap()
}

#[tokio::test]
async fn a_silent_worker_is_lost_and_the_survivor_gets_a_new_table() {
    LocalSet::new()
        .run_until(async {
            let (host, mut host_events) = start_host(10).await;

            let (socket, a_address) = local_socket().await;
            let (events, mut a_events) = mpsc::unbounded_channel();
            spawn_local(async move {
                let link = WorkerLink::new(socket, host, TIMINGS);
                let describe = async || worker("a", a_address);
                link.run(describe, |event| events.send(event).unwrap())
                    .await
            });
            assert_eq!(next(&mut host_events).await, HostEvent::Joined("a".into()));
            assert!(matches!(
                next(&mut host_events).await,
                HostEvent::PlanChanged(Ok(_))
            ));
            assert_eq!(next(&mut a_events).await, WorkerEvent::Connected);
            let WorkerEvent::TableChanged(Some(alone)) = next(&mut a_events).await else {
                panic!("expected a table");
            };

            let (socket, b_address) = local_socket().await;
            let b = spawn_local(async move {
                let link = WorkerLink::new(socket, host, TIMINGS);
                link.run(async || worker("b", b_address), |_| {}).await
            });
            assert_eq!(next(&mut host_events).await, HostEvent::Joined("b".into()));
            assert!(matches!(
                next(&mut host_events).await,
                HostEvent::PlanChanged(Ok(_))
            ));
            let WorkerEvent::TableChanged(Some(shared)) = next(&mut a_events).await else {
                panic!("expected a table");
            };
            assert_eq!(shared.pipeline.len(), 2);

            b.abort();
            assert_eq!(next(&mut host_events).await, HostEvent::Lost("b".into()));
            let WorkerEvent::TableChanged(Some(recovered)) = next(&mut a_events).await else {
                panic!("expected a table");
            };
            assert_eq!(recovered.pipeline, alone.pipeline);
            assert_eq!(recovered.llt_version, 3);
        })
        .await;
}

#[tokio::test]
async fn a_worker_that_says_goodbye_leaves_at_once() {
    let (host, mut host_events) = start_host(10).await;
    let (socket, own_address) = local_socket().await;
    let link = WorkerLink::new(socket, host, TIMINGS);
    let (connected, mut worker_events) = mpsc::unbounded_channel();
    tokio::select! {
        _ = link.run(async || worker("a", own_address), |event| connected.send(event).unwrap()) => {
            panic!("the host should have answered");
        }
        _ = next(&mut worker_events) => {}
    }
    link.leave("a".into()).await.unwrap();
    assert_eq!(next(&mut host_events).await, HostEvent::Joined("a".into()));
    assert!(matches!(
        next(&mut host_events).await,
        HostEvent::PlanChanged(Ok(_))
    ));
    assert_eq!(next(&mut host_events).await, HostEvent::Left("a".into()));
}

#[tokio::test]
async fn a_worker_reports_a_missing_host() {
    let (_silent, host) = local_socket().await;
    let (socket, own_address) = local_socket().await;
    let link = WorkerLink::new(socket, host, TIMINGS);
    let run = link.run(async || worker("a", own_address), |_| {});
    let result = timeout(TEST_TIMEOUT, run).await.unwrap();
    assert!(matches!(result, Err(TransportError::HostLost(lost)) if lost == host));
}

#[tokio::test]
async fn stray_traffic_does_not_stop_the_host() {
    LocalSet::new()
        .run_until(async {
            let (host, mut host_events) = start_host(10).await;
            let (socket, own_address) = local_socket().await;
            socket
                .send_to(b"\xff\xff not protobuf", host)
                .await
                .unwrap();
            let link = WorkerLink::new(socket, host, TIMINGS);
            spawn_local(async move { link.run(async || worker("a", own_address), |_| {}).await });
            assert_eq!(next(&mut host_events).await, HostEvent::Joined("a".into()));
        })
        .await;
}

/// Windows reports a reply that could not be delivered as an error on the next receive.
#[tokio::test]
async fn a_worker_that_vanished_does_not_stop_the_host() {
    let (host, mut events) = start_host(10).await;
    for id in ["a", "b", "c"] {
        let (socket, control) = local_socket().await;
        let heartbeat = Heartbeat {
            sequence: 1,
            worker: Some(worker(id, control)),
        };
        let message = encode(Body::Heartbeat(heartbeat)).unwrap();
        socket.send_to(&message, host).await.unwrap();
        // Closing the socket at once leaves the Host answering a closed port.
        drop(socket);
        while next(&mut events).await != HostEvent::Joined(id.into()) {}
    }
}
