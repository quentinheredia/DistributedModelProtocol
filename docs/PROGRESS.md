---

### 2. `PROGRESS.md`

```markdown
# Distributed Model Protocol (DMP) — Roadmap, Progress & Engineering Guidelines

> **Overall Completion:** `18%` (Phase 1: Architecture & Wire Spec Complete; Phase 2: Core Rust Workspace In Progress)  
> **Visual Dashboard:** Open `docs/status.html` in any browser for an interactive milestone and dependency diagram.

---

## 1. Project Goals & Success Criteria
1. **Zero-Config Heterogeneous Pooling:** Automatically discover and classify compute/memory tiers across mixed OS nodes (Linux, Windows, macOS, Android) within `< 3 seconds`.
2. **Airtime-Safe Wireless Execution:** Sustain multi-node LLM inference over 5GHz/6GHz Wi-Fi (`3–8` nodes in Use Case 2; `10+` nodes in Use Case 1) without triggering CSMA/CA collapse or TCP ACK storms.
3. **Strict Memory Tier Enforcement:** Guarantee `0%` unintended spill to Category 4 (SATA) storage and isolate Category 3 (NVMe/Virtual RAM) strictly to dormant weight buffering.
4. **Drop-In Runtime Compatibility:** Wrap `llama.cpp` RPC and `vLLM` / `llm-d` without modifying upstream model weights or custom CUDA/Vulkan kernels.

---

## 2. Phased Roadmap & Feature Checklist

### Phase 1: Protocol Design & Wire Specification (`100%` Complete)
- [x] Define Use Case 1 (Managed Enterprise WLC + Orchestrator) and Use Case 2 (Autonomous Mobile Mesh) topologies[cite: 1, 5].
- [x] Establish 4-tier Hardware Memory Classification rules (`Cat 1 GPU` -> `Cat 2 RAM` -> `Cat 3 NVMe/Swap` -> `Cat 4 Ignore`)[cite: 3].
- [x] Define Layer Location Table (`LLT`) structure and sequential Pipeline Parallelism flow[cite: 2].
- [x] Author canonical `proto/dmp/v1/telemetry.proto` wire schema (`WorkerHandshake`, `LayerAssignment`, `LayerLocationTable`).
- [x] Specify Inference Engine Wrapper architecture (`dmp-adapter` + `dmp-transport`).

### Phase 2: Core Rust Workspace & Hardware Profiler (`25%` Complete)
- [x] Initialize Cargo workspace (`dmp-core`, `dmp-probe`, `dmp-discovery`, `dmp-transport`, `dmp-adapter`).
- [x] Implement `prost` build script (`build.rs`) to compile `telemetry.proto` into zero-copy Rust structs.
- [ ] **`dmp-probe` (Memory Classifier; macOS and Windows done, Linux/Android pending):** Detect discrete/unified VRAM (`Cat 1`), `LPDDR`/`DDR` capacity & speed (`Cat 2`), and OS swap/ZRAM (`Cat 3`).
- [ ] **`dmp-probe` (Network Telemetry; macOS and Windows done, Linux/Android pending):** Query active Wi-Fi PHY rate, generation (`Wi-Fi 5/6/7`), BSSID, and ICMP/UDP RTT to Host.
- [x] **`dmp-scheduler` (LLT Solver, in `dmp-core`):** Implement bin-packing algorithm that assigns contiguous layer blocks (`start_layer..=end_layer`) weighted by memory bandwidth and hop count.
- [x] **Memory beyond the weights (`dmp-adapter`, `dmp-core`):** Estimate the KV cache per layer, compute buffers and the output layer from the GGUF header and the context options, and place layers so that they fit. Checked against `llama-server` with two hybrid models on the CPU backend; GPU workers and pure attention models are not checked yet.

### Phase 3: Discovery & Transport Layer (`0%` Complete)
- [ ] **Enterprise Discovery (`dmp-discovery::wlc`):** Implement SNMPv3 / REST API poller for WLC client-to-AP association mapping (Use Case 1).
- [ ] **Mesh Discovery (`dmp-discovery::mesh`; mDNS on the local network done, BLE and Wi-Fi Direct pending):** Implement BLE beacon advertisement + automatic upgrade to 5/6GHz Wi-Fi Direct / local WLAN sockets (Use Case 2)[cite: 1].
- [x] **Control Plane (`dmp-transport::control`; unauthenticated):** Lightweight UDP heartbeat & gossip listener (`5s` interval) to handle mobile background sleep states without holding idle TCP sockets open.
- [x] **Tensor Proxy (`dmp-transport::relay`):** Forward the Host's llama.cpp RPC connections to a loopback-only `rpc-server` on each Worker.
- [ ] **Direct Worker-to-Worker Relay (deferred):** `W1 -> W2` forwarding with optional `FP8`/`INT8` activation quantization. llama.cpp RPC servers cannot do this, so it needs another runtime.

### Phase 4: Inference Backend Adapters (`0%` Complete)
- [x] **`llama.cpp` RPC Wrapper:** Auto-spawn `rpc-server` on Workers, bind to loopback, and pass dynamically generated `--rpc` and `--tensor-split` flags to `llama-cli` / `llama-server` on Host.
- [ ] **`vLLM` / `llm-d` Integration:** Export `LLT` topology maps to `llm-d` routing tables for multi-AP enterprise clusters.
- [ ] **Fault Tolerance & Rebalancing (disconnects done by restarting `llama-server`; thermal throttling and reloading only the affected layers pending):** Detect Worker thermal throttling or disconnect mid-session, recompute `LLT`, and hot-reload affected layer shards.

### Phase 5: Sinapse Control Plane & Observability (`0%` Complete)
- [ ] Export live `LLT` and network telemetry as structured JSON/YAML for the Sinapse Rust OSI Topology Modeler.
- [ ] Render real-time L1/L2 wireless links alongside L3/L4 active tensor pipeline flows.

---

## 3. Core Module & Function Signatures (Build Guidelines)

All crates must adhere to these canonical interfaces so components remain decoupled and testable:

### `dmp-core` (`crates/dmp-core/src/scheduler.rs`)
```rust
pub struct SolverConfig {
    pub safety_margin_pct: f32,      // Default: 0.15 (reserve 15% for the OS and whatever is not estimated)
    pub allow_cat3_overflow: bool,   // Default: true (use NVMe/ZRAM if Cat 1+2 full)
    pub max_wireless_hops: u8,       // Default: 2 for Use Case 2, 1 for Use Case 1
}

pub struct ModelMetadata {
    pub model_id: String,
    pub quantization_format: String,
    pub layer_bytes: Vec<u64>,       // Weights and cache of each layer, in order
    pub output_bytes: u64,           // Extra on the worker with the last layer
    pub worker_bytes: u64,           // Extra on every worker in use (compute buffers)
}

/// Computes a deterministic LayerLocationTable from active WorkerHandshakes.
/// Returns Err(DmpError::InsufficientClusterMemory) if model layers exceed usable Cat 1-3 RAM.
pub fn solve_llt(
    model_meta: &ModelMetadata,
    workers: &[WorkerHandshake],
    config: &SolverConfig,
) -> Result<LayerLocationTable, DmpError>;

dmp-probe (crates/dmp-probe/src/lib.rs)

/// Probes local hardware and classifies all storage/memory pools into Categories 1-4.
/// `device` is what runs the layers: ComputeDevice::{Any, Cpu, Gpu { .. }}.
pub async fn collect_memory_tiers(device: &ComputeDevice) -> Result<Vec<MemoryTier>, ProbeError>;

/// Measures active wireless link generation, PHY rate, and RTT to the target Host IP.
pub async fn collect_network_telemetry(host_addr: Option<SocketAddr>) -> Result<NetworkTelemetry, ProbeError>;

dmp-adapter (crates/dmp-adapter/src/llama.rs)

/// A local llama.cpp rpc-server on a free loopback port. Workers start it before joining, so it does not depend on an assignment.
impl RpcServer {
    pub async fn start(program: &Path, device: Option<&str>) -> Result<Self, AdapterError>;
    pub fn device(&self) -> Option<&RpcDevice>;
    pub fn address(&self) -> SocketAddr;
    pub async fn stopped(&mut self) -> AdapterError;
}

/// The context size, cache type and slots. Used both to plan layers and to start llama-server.
pub struct ContextOptions { pub size: u32, pub cache_type: CacheType, pub slots: u32 }

/// Reads a GGUF header and estimates the memory that the solver must allow for.
pub fn read_metadata(path: &Path, context: &ContextOptions) -> Result<ModelMetadata, GgufError>;

/// Translates an LLT into llama.cpp placement options (--rpc, --device, --tensor-split, ...).
pub fn split_flags(table: &LayerLocationTable) -> Vec<String>;

/// Keeps llama-server running for the latest LLT, and restarts it when the LLT changes.
impl LlamaServer {
    pub async fn run(&self, tables: watch::Receiver<Option<LayerLocationTable>>, on_event: impl FnMut(LlamaServerEvent));
}

A shared InferenceBackend trait is left until the vLLM backend shows what the two have in common.

4. Coding & Engineering Standards
Memory & Allocation Discipline:

Never copy tensor payloads across userspace buffers more than once. Use bytes::Bytes and zero-copy framing in dmp-transport.

Keep dmp-worker resident memory footprint under 25 MB (excluding the wrapped inference runtime) so Android/iOS OS killers do not terminate background workers.

Error Handling:

Library crates (dmp-core, dmp-probe, dmp-transport, dmp-adapter) must use strongly typed errors via thiserror.

Binary crates (dmp-host, dmp-worker) may use anyhow at the top-level CLI boundary.

Async & Concurrency:

Use tokio multi-threaded runtime on dmp-host and single/current-thread runtime on dmp-worker to minimize battery and CPU overhead on mobile endpoints.

All network I/O must enforce explicit timeouts (tokio::time::timeout) so a dropped wireless node triggers an LLT recalculation rather than hanging inference.

Testing Requirements:

dmp-scheduler must include unit tests simulating heterogeneous clusters (e.g., 1x RTX 4070 Desktop + 2x LPDDR5 Phones + 1x SATA Laptop) verifying that Cat 4 is excluded and layers align with bandwidth weights.

Network transport tests must validate behavior under simulated packet loss and latency (tc netem / Linux netns).