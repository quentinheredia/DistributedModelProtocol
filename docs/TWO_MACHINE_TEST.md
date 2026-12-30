# Two-machine Wi-Fi test plan

Everything in DMP has so far run on one Mac, with the CPU backend. This test answers four questions:

1. Do two machines find each other and share a model over real Wi-Fi?
2. Do heartbeats survive while the model is being sent over the same radio?
3. What limits the speed: compute, latency or bandwidth?
4. Does the cluster recover when a machine drops off the network?

## What to expect

Sizes measured on one Mac with LFM3-1.7B Q4_K_M (24 layers of up to 39 MiB, two workers, 400 tokens). The times are calculated, not measured:

| Traffic | Size | At a real 80 Mbit/s |
|---|---|---|
| Loading the first / last 12 layers onto a worker | about 0.45 / 0.65 GB | about 45 / 65 s |
| Activations, per token and direction | about 9 KB | about 1 ms |
| Output of the worker with the last layers, per token | about 0.5 MB | about 50 ms |

The last row is the likely bottleneck. That worker also computes the output layer, so it sends a score for every word in the vocabulary back to the host for each token. At 80 Mbit/s that alone would cap generation near 20 tokens/s. Stage 5 tests this.

## Setup

**Machines.** Mac A runs the host and one worker. Mac B runs the other worker. Both must be Apple Silicon Macs, since `dmp-worker` supports only macOS. Each needs about 2 GB of free memory.

**Network.** Put both on the same Wi-Fi network and band, 5 GHz or better. Avoid guest networks, which often stop devices from reaching each other. Use a network you trust: nothing DMP sends is encrypted or authenticated.

**On both Macs:**

1. Check out the same DMP commit and run `cargo build --release`.
2. Build the same llama.cpp version with RPC (needs `cmake`):

   ```bash
   git clone --depth 1 --branch v1.2.0 https://github.com/ggml-org/llama.cpp
   cmake -S llama.cpp -B llama.cpp/build -DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release
   cmake --build llama.cpp/build -j 6 --target ggml-rpc-server llama-server
   ```

3. If macOS asks whether the terminal may find devices on the local network, allow it.
4. Plug in power and keep the Mac awake: `caffeinate -dims`.

Mac A also needs the model file. Mac B does not; its layers arrive over the network.

In the commands below, `A_IP` and `B_IP` are the Wi-Fi addresses (`ipconfig getifaddr en0`), and `LLAMA` is the `llama.cpp/build/bin` folder.

## Stages

Stop at the first stage that fails, since later ones depend on it.

### 1. Network baseline

On B, then on A:

```bash
nc -l 5001 > /dev/null
dd if=/dev/zero bs=1m count=200 | nc B_IP 5001
```

`dd` prints the speed. Also run `ping -c 50 B_IP` on A, and `dmp-worker probe --worker-id B --host A_IP:9000` on B.

**Record:** throughput, average and worst ping, Wi-Fi generation and link rate. **Pass:** B reaches A, with no lost pings.

### 2. Discovery and control plane

```bash
# A
target/release/dmp-host serve --model model.gguf --llama-server LLAMA/llama-server -- --port 8080
# B
target/release/dmp-worker join --worker-id B --rpc-server LLAMA/ggml-rpc-server
```

**Pass:** B connects to `A_IP`, not to another address, within 10 seconds and without `--host`. If it finds nothing, retry with `--host A_IP:9000`; if that works, the network blocks mDNS, so record it and continue that way.

### 3. One remote worker

Leave stage 2 running. `llama-server` starts by itself about 3 seconds after B joins, and sends B the whole model. When `curl http://127.0.0.1:8080/health` succeeds on A, run this three times:

```bash
curl -s http://127.0.0.1:8080/completion -d '{"prompt":"The three primary colours are","n_predict":100,"temperature":0,"cache_prompt":false}' \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["content"]); print(d["timings"]["predicted_per_second"], "tokens/s")'
```

**Record:** time from "started llama-server" to healthy, and tokens/s. **Pass:** a sensible answer, and no "stopped responding" on the host while loading.

A worker is dropped after 16 seconds of silence. If loading starves the heartbeats, the host drops B, the table changes, `llama-server` restarts and loading begins again, possibly forever. That loop is the most important failure to look for.

### 4. Two workers

On A, in another terminal, with other ports because the host already uses 9000:

```bash
target/release/dmp-worker join --worker-id A --control-port 9010 --tensor-port 9011 --rpc-server LLAMA/ggml-rpc-server
```

The solver halves B's share for its wireless hop, so two identical Macs should get about 16 and 8 layers. Repeat the measurement from stage 3.

**Record:** the `--tensor-split` the host prints, load time and tokens/s. **Pass:** both workers print layers that match the split, and the answer is sensible. It may differ slightly from stage 3, because different chips round differently.

### 5. Where the output layer runs

Stage 4 puts the last layers, and so the output layer, on B. Restart the host with the workers' order reversed, so that A computes the output. Use the same share for each worker as stage 4 printed. For `--tensor-split 16,9`, B's 9 included the output layer, so B now gets 8 and A gets 17:

```bash
target/release/dmp-host serve --model model.gguf --llama-server LLAMA/llama-server -- --port 8080 --device RPC1,RPC0 --tensor-split 8,17
```

These options apply only while both workers are connected. The workers rejoin by themselves; wait until both are back before measuring.

**Record:** tokens/s. **Meaning:** if this is clearly faster than stage 4, DMP should keep the output layer on the host's side of the Wi-Fi link.

### 6. Disruption

Restart the host as in stage 2 and wait for both workers. Then, on B:

| Action | Expected |
|---|---|
| Turn Wi-Fi off for 5 seconds | B stays in the table. A request in progress may fail. |
| Turn Wi-Fi off for 30 seconds | After about 16 seconds the host drops B and continues on A. B rejoins once Wi-Fi is back. |
| Press Ctrl-C in the worker | The host drops B at once. |
| Close the lid for a minute | As with 30 seconds without Wi-Fi. |

**Record:** time until a new request succeeds. **Pass:** the cluster answers again each time without anyone restarting anything.

### 7. Bandwidth comparison (optional)

Repeat stages 1 and 4 with A on Ethernet, or with both on another band. If tokens/s rises along with throughput, bandwidth is the limit. If it does not, compute or latency is.

## Results

| Stage | Throughput | Ping avg / worst | Load time | Tokens/s | Pass? | Notes |
|---|---|---|---|---|---|---|
| 1 | | | – | – | | |
| 2 | – | – | – | – | | |
| 3 | – | – | | | | |
| 4 | – | – | | | | |
| 5 | – | – | | | | |
| 6 | – | – | – | – | | |
| 7 | | | | | | |

Keep the output of the host and both workers, for example by adding `2>&1 | tee host.log`, along with the DMP commit, both Mac models and their macOS versions.

## What the results decide

- **Heartbeats lost while loading:** allow more silence during loading, or limit the loading speed.
- **Slow loading:** turn on `ggml-rpc-server`'s cache (`-c`), which keeps weights on the worker between restarts.
- **Stage 5 faster than stage 4:** change the solver's order so the host's own machine comes last.
- **Two workers slower than one:** make the solver use fewer workers when the model fits on one.
