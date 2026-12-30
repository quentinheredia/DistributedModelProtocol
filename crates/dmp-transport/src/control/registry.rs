use std::{
    collections::BTreeMap,
    net::SocketAddr,
    time::{Duration, Instant},
};

use dmp_core::{
    DmpError, ModelMetadata, SolverConfig,
    proto::{LayerLocationTable, WorkerHandshake},
    solve_llt, validate_handshake,
};
use thiserror::Error;

/// llama.cpp supports 16 RPC servers. Both limits also keep a full table within one
/// datagram.
const MAX_WORKERS: usize = 16;
const MAX_WORKER_ID_BYTES: usize = 32;

/// Why a heartbeat was refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Rejection {
    #[error("{0}")]
    Invalid(#[from] DmpError),
    #[error("worker_id is longer than {MAX_WORKER_ID_BYTES} bytes")]
    IdTooLong,
    #[error("worker_id {0:?} is already in use from another address")]
    IdInUse(String),
    #[error("tensor_endpoint {0:?} is not on the machine that sent it")]
    ForeignEndpoint(String),
    #[error("the cluster already has {MAX_WORKERS} workers")]
    ClusterFull,
}

struct Member {
    handshake: WorkerHandshake,
    address: SocketAddr,
    last_seen: Instant,
}

/// The Host's view of the cluster. The table is recomputed only when a worker joins,
/// leaves or moves, because free memory shifts constantly and would cause churn.
pub struct Registry {
    model: ModelMetadata,
    config: SolverConfig,
    peer_timeout: Duration,
    members: BTreeMap<String, Member>,
    plan: Result<LayerLocationTable, DmpError>,
    last_version: u64,
}

impl Registry {
    pub fn new(model: ModelMetadata, config: SolverConfig, peer_timeout: Duration) -> Self {
        let plan = solve_llt(&model, &[], &config);
        Self {
            model,
            config,
            peer_timeout,
            members: BTreeMap::new(),
            plan,
            last_version: 0,
        }
    }

    /// The current table, or why there is none.
    pub fn plan(&self) -> &Result<LayerLocationTable, DmpError> {
        &self.plan
    }

    pub(crate) fn addresses(&self) -> impl Iterator<Item = SocketAddr> {
        self.members.values().map(|member| member.address)
    }

    /// Records a heartbeat. Returns whether the worker is new.
    pub fn heartbeat(
        &mut self,
        handshake: WorkerHandshake,
        address: SocketAddr,
        now: Instant,
    ) -> Result<bool, Rejection> {
        validate_handshake(&handshake)?;
        let id = handshake.worker_id.clone();
        if id.len() > MAX_WORKER_ID_BYTES {
            return Err(Rejection::IdTooLong);
        }
        // Otherwise one node could steer other workers' tensors to a third machine.
        let endpoint = handshake.tensor_endpoint.parse::<SocketAddr>();
        if endpoint.map(|endpoint| endpoint.ip()) != Ok(address.ip()) {
            return Err(Rejection::ForeignEndpoint(handshake.tensor_endpoint));
        }

        let known = self.members.get(&id);
        match known {
            Some(member) if member.address != address => return Err(Rejection::IdInUse(id)),
            None if self.members.len() == MAX_WORKERS => return Err(Rejection::ClusterFull),
            _ => {}
        }
        let is_new = known.is_none();
        let needs_replan = known
            .is_none_or(|member| member.handshake.tensor_endpoint != handshake.tensor_endpoint);
        self.members.insert(
            id,
            Member {
                handshake,
                address,
                last_seen: now,
            },
        );
        if needs_replan {
            self.replan();
        }
        Ok(is_new)
    }

    /// Removes a worker that says goodbye. Returns whether it was a member.
    pub fn leave(&mut self, worker_id: &str, address: SocketAddr) -> bool {
        let is_member = self
            .members
            .get(worker_id)
            .is_some_and(|member| member.address == address);
        if is_member {
            self.members.remove(worker_id);
            self.replan();
        }
        is_member
    }

    /// Removes workers that have gone silent and returns their IDs.
    pub fn expire(&mut self, now: Instant) -> Vec<String> {
        let timeout = self.peer_timeout;
        let lost: Vec<String> = self
            .members
            .extract_if(.., |_, member| {
                now.saturating_duration_since(member.last_seen) > timeout
            })
            .map(|(id, _)| id)
            .collect();
        if !lost.is_empty() {
            self.replan();
        }
        lost
    }

    fn replan(&mut self) {
        let workers: Vec<WorkerHandshake> = self
            .members
            .values()
            .map(|member| member.handshake.clone())
            .collect();
        let mut plan = solve_llt(&self.model, &workers, &self.config);
        if let Ok(table) = &mut plan {
            let unchanged = matches!(&self.plan, Ok(current) if current.pipeline == table.pipeline);
            if !unchanged {
                self.last_version += 1;
            }
            table.llt_version = self.last_version;
        }
        self.plan = plan;
    }
}
