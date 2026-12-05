//! Goal: Define the common inference backend lifecycle contract.
//! Required trait: InferenceBackend with start_worker_runtime, start_host_orchestrator,
//! and drain_and_reload methods. Each method must use strongly typed AdapterError.
