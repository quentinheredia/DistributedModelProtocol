# Distributed Model Protocol (DMP)

> **Status:** Draft specification (`v0.1.0`). The wire schema and layer solver (`dmp-core`) work, `dmp-worker probe` measures the local machine (macOS and Windows), and `dmp-host plan` runs the solver offline. `dmp-host serve` and `dmp-worker join` find each other on the local network and keep the layer table current as workers come and go. With `--model`, the host runs llama.cpp across the workers according to that table. BLE and WLC discovery and the vLLM backend are not implemented yet.  
> **Core Runtime:** Rust (`tokio`, `prost`, `sysinfo`)  
> **Execution Backends:** `llama.cpp` RPC / `vLLM` / `llm-d`  

The **Distributed Model Protocol (DMP)** is a hardware- and network-aware orchestration protocol designed to distribute and execute Large Language Model (LLM) inference across heterogeneous consumer and enterprise devices.

Rather than relying on monolithic GPU clusters or cloud APIs, DMP pools fragmented compute, unified memory, and wireless/wired network capacity across local devices (desktops, laptops and smartphones) to run models that exceed the memory limits of any single node. The protocol bridges physical network telemetry with neural network layer partitioning, dynamically mapping transformer blocks to the most capable hardware on the network while accounting for wireless bandwidth, hop counts, and memory throughput.

---

## Quick Start

Requires a stable Rust toolchain; `protoc` is not needed.

```bash
cargo test --workspace
```

Plan how a 60-layer model would be split across a desktop GPU and a phone:

```bash
cargo run -p dmp-host -- plan --layers 60 --layer-mib 230 examples/desktop_rtx4070.json example_payload.json
```

On macOS or Windows, measure this machine and plan with the real numbers:

```bash
cargo run -p dmp-worker -- probe --worker-id ID-02 > target/this-mac.json
cargo run -p dmp-host -- plan --layers 60 --layer-mib 230 target/this-mac.json example_payload.json
```

Run a live control plane. Start the host on one machine, then join from others on the same network (workers run on macOS and Windows for now):

```bash
cargo run -p dmp-host -- serve --layers 60 --layer-mib 230
cargo run -p dmp-worker -- join --worker-id ID-02
```

To try both on one machine, give the worker another port with `--control-port 9010`. If mDNS is blocked, pass `--host IP:9000` to the worker.

Each worker starts llama.cpp's RPC server, and stops it again when it leaves. The Homebrew build of llama.cpp does not include RPC. The [release files](https://github.com/ggml-org/llama.cpp/releases) are built with it, or build it yourself with `-DGGML_RPC=ON`. If `ggml-rpc-server` is not on your `PATH`, pass `--rpc-server /path/to/ggml-rpc-server`.

A worker runs layers on one device. If `ggml-rpc-server` offers several, such as two GPUs, choose one with `--rpc-device CUDA0`.

On Windows:

* A worker offers the graphics card's memory if `ggml-rpc-server` uses the card, and system RAM if it is a CPU build. The host fills GPU memory first, so next to a Mac, a CPU worker gets layers only once the Mac is full.
* DMP knows the memory bandwidth of common desktop NVIDIA cards only. For other hardware, the worker asks you to set `--memory-bandwidth-mbps`. Without it, the worker may get no layers at all next to one whose bandwidth is known.
* When Windows Firewall asks, allow `dmp-worker` on private networks.

To run a model across the workers, give the host a GGUF file and a `llama-server` built the same way, from the same llama.cpp version:

```bash
cargo run -p dmp-host -- serve --model model.gguf --llama-server /path/to/llama-server -- --port 8080
```

The layer count and memory needs are read from the file. For a model split into several GGUF files, give `--layers` and `--layer-mib` as well; the count must match the model, or llama.cpp will place layers differently from the table. Options after `--` go to `llama-server`. When a worker joins or leaves, `llama-server` is restarted with the new layer table, and requests in progress are lost. Without `--model`, the host prints the llama.cpp options for each table instead.

### Context size and memory

A longer context needs more memory on every worker, so set it with DMP's own options, before `--`:

| Option | Default | Meaning |
|---|---|---|
| `--ctx-size` | 4096 | Tokens of context, shared by all requests in progress |
| `--cache-type` | `f16` | Number format of the cache; `q8_0` and `q4_0` take about a half and a quarter of the memory |
| `--parallel` | 4 | Requests answered at the same time |

The host plans the layers with these values and passes the same ones to `llama-server`. It refuses options after `--` that would change them, such as `-c`, and others that change memory use, such as `-ub`, `-fa` and `--swa-full`. If the cluster is too small for the context, there is no layer table, and `llama-server` does not start.

From the file's header, DMP estimates:

* **Each layer:** its weights and its part of the cache. Layers may differ, as in hybrid models. Layers of an unknown kind count as full attention, and layers with a sliding window as if they kept the whole context.
* **Each worker:** compute buffers, for batches of 512 tokens with flash attention.
* **The last worker:** the output layer, and the scores it computes for each word in the vocabulary.

The solver also leaves 15% of each worker's available memory free. That margin covers what is not estimated: the OS and other programs, `rpc-server` itself, copies made while loading, devices without flash attention, a draft or vision model, and `llama-server` settings made through environment variables. With both `--layers` and `--layer-mib`, the file is not read, so `--layer-mib` must include the cache, and the margin also has to cover the compute buffers and the output layer.

In MiB, compared with what `llama-server` 1.2.0 reported for two workers on one Mac (12 layers each, CPU backend):

| Model | Context | First worker: estimate / real | Last worker: estimate / real |
|---|---|---|---|
| LFM3-1.7B Q4_K_M | 512 | 589 / 539 | 1042 / 706 |
| | 4096 | 640 / 582 | 1100 / 751 |
| | 32768 | 1046 / 864 | 1562 / 1033 |
| | 262144 | 4294 / 3118 | 5258 / 3287 |
| LFM2.5-8B-A1B Q4_K_M | 4096 | 2364 / 2304 | 3201 / 2871 |
| | 65536 | 2994 / 2908 | 3831 / 3475 |

Layers have only been run on one Mac so far. On Windows, only starting, joining, recovering and stopping are tested, in CI and with a stand-in for `ggml-rpc-server`. [docs/TWO_MACHINE_TEST.md](docs/TWO_MACHINE_TEST.md) is the plan for the first test across Wi-Fi.

> **Security:** nothing is encrypted or authenticated. Anyone on the network can join the control plane. Tensor connections are accepted only from the Host's IP address, which a determined attacker can fake. Use trusted networks only.

---

## Table of Contents
1. [Primary Use Cases](#1-primary-use-cases)
2. [Core Architecture & Protocol Mechanics](#2-core-architecture--protocol-mechanics)
3. [Hardware Memory Classification](#3-hardware-memory-classification)
4. [Wire Protocol & Telemetry Handshake (`dmp.v1`)](#4-wire-protocol--telemetry-handshake-dmpv1)
5. [Inference Engine Wrapper Architecture](#5-inference-engine-wrapper-architecture)
6. [Transport & Execution Strategy](#6-transport--execution-strategy)
7. [Repository Structure](#7-repository-structure)

---

## 1. Primary Use Cases

### Use Case 1: Enterprise & Managed Campus Networks (Primary)
Designed for institutional, office, or lab environments operating managed wireless infrastructure (Wireless LAN Controllers, Wireless Access Points, and L2/L3 switching) alongside dedicated desktop workstations.
* **Target Scenario:** Pooling an office's existing desktop GPUs, employee laptops, and edge devices to run private, on-premise LLMs without purchasing dedicated AI server racks.
* **Mechanism:** A hardwired **Orchestrator Desktop** (acting as the primary compute anchor) queries the Wireless LAN Controller (WLC) to resolve client-to-AP associations and leverages local data switching (bypassing CAPWAP controller tunnels) to distribute lighter model layers to wireless worker nodes.
* **Applications:** Sovereign, air-gapped enterprise AI assistants, local code generation, and internal document processing where data cannot leave the local VLAN.

### Use Case 2: Autonomous Mobile Device Mesh
Designed for decentralized, ad-hoc environments where no managed enterprise controller exists, such as field operations, mobile workstations, or peer-to-peer consumer setups.
* **Target Scenario:** Linking nearby smartphones, tablets, and laptops (e.g., 3 to 8 devices in a single room or local hotspot) to run quantized local models completely offline.
* **Mechanism:** A designated **Host (`Role H`)** initializes discovery with nearby **Workers (`Role W`)** via Bluetooth, upgrades high-throughput links to 5GHz/6GHz Wi-Fi bands, and establishes direct transport channels to pass model activations sequentially across nodes.
* **Applications:** Off-grid field intelligence, privacy-first personal AI clusters using existing household hardware, and collaborative local inference without internet connectivity.

---

## 2. Core Architecture & Protocol Mechanics

### Node Roles
* **Host / Orchestrator (`Role H`):** The control-plane node responsible for topology discovery, hardware telemetry aggregation, Layer Location Table (`LLT`) generation, and prompt/token orchestration. In hybrid setups with a dedicated GPU, the Host also acts as the primary compute anchor for the heaviest model layers.
* **Worker (`Role W`):** Downstream compute nodes that broadcast hardware capabilities upon handshake, host assigned model layer blocks in memory, compute forward-pass tensor activations, and return outputs to the Host, which passes them to the next Worker (see [section 6](#6-transport--execution-strategy)).

### Telemetry & The Layer Location Table (`LLT`)
Upon connection, Worker nodes transmit a hardware telemetry payload to the Host containing:
* **Network Metrics:** Wi-Fi generation (`WiFi=5`, `WiFi=6`, `WiFi=7`), wireless link speed, and physical hop distance.
* **Memory Metrics:** Total system RAM (`RAM`), currently available RAM (`A.RAM`), memory bus speed, and storage-backed virtual memory availability (`Sysmem`).
* **Device Telemetry (`DT`):** Processor class, GPU availability, and thermal/CPU utilization state.

Using this telemetry, the Host constructs and maintains the **Layer Location Table (`LLT`)**a dynamic routing and execution map that assigns discrete blocks of transformer layers (e.g., `L1–L2`, `L3–L4`, `L5–L6`) to specific Worker IDs (`ID-01` through `ID-04+`).

---

## 3. Hardware Memory Classification

To prevent slow storage or congested links from stalling token generation, DMP enforces a strict four-tier hardware classification hierarchy when allocating model weights:

| Priority Tier | Memory / Compute Class | Target Hardware Examples | Protocol Allocation Rule |
| :--- | :--- | :--- | :--- |
| **Category 1** *(Highest)* | Dedicated & Soldered GPUs | Discrete PCIe GPUs (Desktop), Apple Silicon Unified GPU cores | **Strictly Favored:** Takes absolute priority for caching the most frequently accessed layers and heavy prefill operations. |
| **Category 2** | High-Speed System RAM | Soldered `LPDDR5X`/`LPDDR6X` (ARM laptops, modern smartphones), `LPCAMM`, Desktop `DDR5`/`DDR4` | **Primary Worker Tier:** Hosts sequential transformer blocks across mobile and laptop nodes based on available capacity and bus speed. |
| **Category 3** | NVMe Flash / Virtual RAM | Mobile OS virtual memory swap (e.g., `12GB + 2GB` RAM expansion on Snapdragon devices), PCIe NVMe SSDs | **Overflow Buffer:** Used strictly when physical RAM is exhausted to hold dormant or infrequently accessed layer weights. |
| **Category 4** *(Lowest)* | Legacy Storage | SATA SSDs, Mechanical SATA HDDs | **Ignored:** Completely excluded from allocation unless it is the sole storage medium available on the network. |

---

## 4. Wire Protocol & Telemetry Handshake (`dmp.v1`)

To minimize airtime contention on single-duplex 5/6GHz wireless links while keeping mobile background overhead low, DMP separates control-plane telemetry from data-plane tensor streaming:
* **Discovery & Handshake:** Initiated over BLE or WLC polling, upgraded to a multiplexed transport stream (`QUIC` or `TCP` with `TCP_NODELAY`) for initial registration.
* **Wire Serialization:** **Protocol Buffers (`proto3`)** for compact binary framing over wireless hops, with a 1:1 JSON mapping for REST/WLC integration and debugging.

### 4.1 Protocol Buffers Schema (`proto/dmp/v1/telemetry.proto`)

```protobuf
syntax = "proto3";

package dmp.v1;

enum NodeRole {
  NODE_ROLE_UNSPECIFIED = 0;
  NODE_ROLE_HOST = 1;        // Role H: Orchestrator / Control Plane
  NODE_ROLE_WORKER = 2;      // Role W: Downstream Compute Node
}

enum MemoryCategory {
  MEMORY_CATEGORY_UNSPECIFIED = 0;
  MEMORY_CATEGORY_CAT1_GPU = 1;        // Discrete / Soldered GPU (Highest Priority)
  MEMORY_CATEGORY_CAT2_SYS_RAM = 2;    // LPDDR5X/6X, LPCAMM, DDR5/DDR4
  MEMORY_CATEGORY_CAT3_NVME_SWAP = 3;  // NVMe SSD / OS Virtual RAM Expansion
  MEMORY_CATEGORY_CAT4_LEGACY = 4;     // SATA SSD / HDD (Ignored unless fallback)
}

enum WifiGeneration {
  WIFI_GENERATION_UNSPECIFIED = 0;
  WIFI_GENERATION_WIRED = 1;   // Full-duplex Ethernet (Use Case 1 Anchor)
  WIFI_GENERATION_WIFI_5 = 2;  // 802.11ac
  WIFI_GENERATION_WIFI_6 = 3;  // 802.11ax (5/6GHz)
  WIFI_GENERATION_WIFI_7 = 4;  // 802.11be (MLO / 6GHz)
}

message MemoryTier {
  MemoryCategory category = 1;
  uint64 total_bytes = 2;          // Total physical or virtual capacity
  uint64 available_bytes = 3;      // Free capacity eligible for layer caching
  uint32 bandwidth_mbps = 4;       // Estimated memory bus bandwidth
  string hardware_label = 5;       // e.g., "LPDDR5X", "RTX 4070", "ZRAM/Virtual"
}

message NetworkTelemetry {
  WifiGeneration link_type = 1;
  uint32 phy_rate_mbps = 2;        // Negotiated link speed
  uint32 rtt_microseconds = 3;     // Measured RTT to Host (or FTM distance proxy)
  uint32 wireless_hops = 4;        // 0 = Wired, 1 = Direct AP/P2P, 2+ = Mesh relay
  string associated_ap_bssid = 5;  // Populated in Use Case 1 for WLC correlation
}

message DeviceTelemetry {
  string soc_or_cpu_model = 1;     // e.g., "Snapdragon 7s Gen 3", "Apple M3 Pro"
  float cpu_utilization_pct = 2;   // Rolling 5s average
  bool thermal_throttling = 3;     // True if OS reports thermal pressure
  bool battery_powered = 4;
  uint32 battery_level_pct = 5;
}

// Sent by Role W to Role H upon connection and on heartbeat intervals
message WorkerHandshake {
  string worker_id = 1;            // e.g., "ID-02"
  NodeRole role = 2;
  string control_endpoint = 3;     // IP:Port for management/LLT updates
  string tensor_endpoint = 4;      // IP:Port for pipeline activation ingress
  repeated MemoryTier memory_tiers = 5;
  NetworkTelemetry network = 6;
  DeviceTelemetry device = 7;
  uint64 timestamp_unix_ms = 8;
}

// Broadcast by Role H to all active Workers after computing the LLT
message LayerAssignment {
  string worker_id = 1;
  uint32 start_layer = 2;          // Inclusive (e.g., 1)
  uint32 end_layer = 3;            // Inclusive (e.g., 4)
  MemoryCategory target_tier = 4;  // Which memory tier on the worker must hold weights
  string next_hop_endpoint = 5;    // Next Worker in the pipeline; empty = Host. Unused by llama.cpp
  string tensor_endpoint = 6;      // Where the Host reaches this Worker's tensors
}

message LayerLocationTable {
  string model_id = 1;
  string quantization_format = 2;  // e.g., "Q4_K_M", "AWQ-4bit"
  uint64 llt_version = 3;
  repeated LayerAssignment pipeline = 4;
}

4.2 Example JSON Payload (Mobile Worker Node)
Reflects a mid-tier mobile device joining an Autonomous Mesh (Use Case 2) with 12GB physical LPDDR + 2GB virtual RAM expansion:

{
  "worker_id": "ID-03",
  "role": "NODE_ROLE_WORKER",
  "control_endpoint": "192.168.49.14:9000",
  "tensor_endpoint": "192.168.49.14:9001",
  "memory_tiers": [
    {
      "category": "MEMORY_CATEGORY_CAT2_SYS_RAM",
      "total_bytes": 12884901888,
      "available_bytes": 6442450944,
      "bandwidth_mbps": 25600,
      "hardware_label": "LPDDR5"
    },
    {
      "category": "MEMORY_CATEGORY_CAT3_NVME_SWAP",
      "total_bytes": 2147483648,
      "available_bytes": 2147483648,
      "bandwidth_mbps": 1800,
      "hardware_label": "UFS-Virtual-RAM"
    }
  ],
  "network": {
    "link_type": "WIFI_GENERATION_WIFI_6",
    "phy_rate_mbps": 866,
    "rtt_microseconds": 3400,
    "wireless_hops": 1,
    "associated_ap_bssid": ""
  },
  "device": {
    "soc_or_cpu_model": "Qualcomm Snapdragon 7s Gen 3",
    "cpu_utilization_pct": 14.2,
    "thermal_throttling": false,
    "battery_powered": true,
    "battery_level_pct": 82
  },
  "timestamp_unix_ms": 1796450520000
}

5. Inference Engine Wrapper Architecture
DMP does not reimplement matrix multiplication kernels or custom model loaders. Instead, dmp-core acts as a network-aware control plane and transport proxy sitting directly above proven distributed inference runtimes (llama.cpp RPC for heterogeneous consumer/mobile devices, or vLLM/llm-d for enterprise clusters).

+-----------------------------------------------------------------------+
|                         HOST NODE (Role H)                            |
|                                                                       |
|  +-----------------------+       +---------------------------------+  |
|  |  Discovery & Topology |       |       LLT Partition Solver      |  |
|  |  - BLE / Wi-Fi Mesh   | ----> |  - Memory Tier Filter (Cat 1-4) |  |
|  |  - WLC SNMP/REST Poll |       |  - Hop & Airtime Cost Model     |  |
|  +-----------------------+       +----------------+----------------+  |
|                                                   |                   |
|                                                   v                   |
|  +-----------------------------------------------------------------+  |
|  |                 Inference Engine Adapter (Rust)                 |  |
|  |  - Translates LLT -> Backend Split Flags / RPC Worker List      |  |
|  |  - Manages Pipeline Routing (Host -> W1 -> Host -> W2)          |  |
|  +--------------------------------+--------------------------------+  |
+-----------------------------------|-----------------------------------+
                                    | (Control: Protobuf / Data: Tensor Stream)
        +---------------------------+---------------------------+
        |                                                       |
        v (10GbE Wired - Use Case 1)                            v (5/6GHz Wi-Fi - Use Case 2)
+-------------------------------+               +-------------------------------+
|       WORKER NODE (ID-02)     |               |       WORKER NODE (ID-03)     |
|                               |               |                               |
|  +-------------------------+  |               |  +-------------------------+  |
|  |    dmp-worker Daemon    |  |               |  |    dmp-worker Daemon    |  |
|  |  - Hardware Profiler    |  |  Activations  |  |  - Hardware Profiler    |  |
|  |  - Socket / Pipe Proxy  |  | ------------> |  |  - Socket / Pipe Proxy  |  |
|  +------------+------------+  |  (via Host)   |  +------------+------------+  |
|               |               |               |               |               |
|               v               |               |               v               |
|  +-------------------------+  |               |  +-------------------------+  |
|  |  Local Runtime Backend  |  |               |  |  Local Runtime Backend  |  |
|  |  (llama.cpp rpc-server  |  |               |  |  (llama.cpp rpc-server  |  |
|  |   or vLLM Worker)       |  |               |  |   or Mobile NPU/CPU)    |  |
|  +-------------------------+  |               |  +-------------------------+  |
+-------------------------------+               +-------------------------------+

Component Responsibilities
1. Hardware Profiler (dmp-probe): Runs natively on each node (Role H and Role W), inspects VRAM, unified memory (LPDDR/DDR), and OS swap/virtual memory allocations to tag memory pools into Categories 1–4, and queries local wireless interface metrics (PHY rate, band, RSSI).

2. LLT Partition Solver (dmp-scheduler): Filters out Category 4 storage completely unless no higher tiers exist, pins Category 1 devices (e.g., Orchestrator Desktop GPU) to the front of the pipeline for prompt prefill, and orders pipeline hops to minimize wireless airtime.

3. Runtime Backend Adapter (dmp-adapter): Spawns and supervises local rpc-server processes (llama.cpp) or maps LLT assignments to vLLM / llm-d pipeline parallel groups.

4. Tensor Proxy (dmp-transport): Runs on each Worker and forwards the Host's llama.cpp RPC connections to an rpc-server that listens on loopback only. It refuses connections from any other address.

---0---

6. Transport & Execution Strategy
To overcome the physical constraints of half-duplex wireless media (CSMA/CA airtime contention) and mobile OS background process limits:

Pipeline Parallelism (PP): Assigns sequential layer groups to workers rather than splitting single matrix multiplications across nodes (Tensor Parallelism), minimizing wireless chatter and preventing central radio saturation.

Host-Relayed Activations: llama.cpp RPC servers do not send tensors to each other. When consecutive layers sit on two Workers, the activations return to the Host and go out again, so every boundary between wireless Workers costs two wireless transfers. Direct Worker-to-Worker transfer would need a runtime that executes only its own layers.

Quantization-First Partitioning: Models are quantized (e.g., 4-bit/8-bit Q4_K_M or AWQ) prior to distribution to shrink activation payloads and fit cleanly within Category 1 and Category 2 memory boundaries.

Out-of-Band Control vs. Data Plane: Lightweight telemetry and heartbeat checks are decoupled from heavy tensor transfers, allowing the Host to detect node drop-offs and recalculate the LLT without hanging active inference streams.

---0---

7. Repository Structure


dmp/
├── proto/
│   └── dmp/v1/
│       └── telemetry.proto       # Canonical wire definitions (Handshake, LLT)
├── crates/
│   ├── dmp-core/                 # Shared types, LLT solver, memory tier classifier
│   ├── dmp-probe/                # Cross-platform RAM/VRAM/Wi-Fi telemetry collector
│   ├── dmp-discovery/            # BLE/Wi-Fi mesh handshake & WLC SNMP/REST poller
│   ├── dmp-transport/            # UDP control plane, tensor proxy to the local runtime
│   └── dmp-adapter/              # Process supervisor & RPC bridge for llama.cpp / vLLM
├── bin/
│   ├── dmp-host/                 # CLI & daemon entry point for Role H
│   └── dmp-worker/               # Lightweight agent entry point for Role W
├── docs/
│   ├── PROGRESS.md               # Roadmap, feature checklist, and coding standards
│   └── status.html               # Interactive project status & architecture visualizer
└── README.md
