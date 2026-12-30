use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DmpError {
    #[error("model needs {required_layers} layers but the cluster can hold only {usable_layers}")]
    InsufficientClusterMemory {
        required_layers: u64,
        usable_layers: u64,
    },
    #[error("invalid model metadata: {0}")]
    InvalidModel(String),
    #[error("invalid solver config: {0}")]
    InvalidConfig(String),
    #[error("invalid telemetry from worker {worker_id:?}: {reason}")]
    InvalidTelemetry { worker_id: String, reason: String },
}
