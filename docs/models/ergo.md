# Ergo: MXFP4 with DDR expert offloading

Ergo support in this fork reuses upstream [PR #71117](https://github.com/vllm-project/vllm/pull/71117)
at `445d79ccf5423078ab6bdcf4f089218e055b0899`. This fork adds selective DDR
expert offloading through the existing asynchronous prefetch backend. Offloading
is disabled by default.

## Enable selective offloading

The following configuration loaded the full checkpoint and served a real chat
request on eight RTX PRO 5000 72 GB GPUs (SM120):

```bash
vllm serve Amazon-FMR/Ergo \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend marlin \
  --max-model-len 8192 \
  --max-num-seqs 4 \
  --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.90 \
  --enforce-eager \
  --reasoning-parser ergo \
  --offload-backend prefetch \
  --offload-group-size 4 \
  --offload-num-in-group 1 \
  --offload-prefetch-step 1 \
  --offload-params feed_forward.experts
```

For 64 decoder layers, this selects 16 layers: 3, 7, 11, ..., 63
(zero-based). Only their routed experts, including expert quantization scales
and output-normalization scales, move to pinned host DDR. The router, shared
expert, attention and cross-layer normalization remain on GPU. This is weight
offloading: computation still runs on GPU, and KV cache is not offloaded.

Use the existing MXFP4 backend selection; do not reinterpret MXFP4 as NVFP4.
The upstream Ergo implementation does not yet implement pipeline parallelism;
use TP8 with expert parallelism for this bring-up, not TP4/PP2.
Ergo normalizes each expert output before the top-k sum, so TP > 1 requires
`--enable-expert-parallel` to keep each expert output complete on its owning rank.

Ergo reads the next layer's attention-normalization weights from the preceding
layer. Whole-layer offloading would read them outside the owning layer's
prefetch hook. Consequently, this implementation requires the exact parameter
selector above and rejects active UVA offloading. Layer construction feeds a
generator to the offloader, so selected weights leave GPU before construction
continues; it does not first allocate the entire stack.

## Memory and throughput tuning

Start with the fewest offloaded layers that leave enough space for loading,
quantization preparation, activation buffers and KV cache. The 626 GB checkpoint
size is not an exact runtime VRAM requirement. Account for pinned host storage
and temporary loading allocations as well as permanent GPU allocations.

For equally sized expert tensors, if `K` layers are offloaded and `S` is
`offload-prefetch-step`, approximate net VRAM savings per rank are
`(K - S) * expert_bytes_per_layer_per_rank`. Use post-repack tensor sizes, not
checkpoint file size. The buffer pool allocates `S` GPU copies per unique
parameter layout; different shapes/strides can require additional pools.

A step of one reuses one expert buffer. While intervening GPU-resident layers
compute, the copy stream can prefetch the next selected layer. Larger steps
may hide more transfer latency but consume more VRAM. Benchmark steps one and
two rather than assuming the latter is faster. Keep host memory NUMA-local to
the GPUs where possible, and measure aggregate CPU-memory and PCIe bandwidth
under all eight ranks, not one isolated GPU.

Each decode forward transfers the selected layers' full expert weights, not
just the top-eight activated experts. Approximate transfer demand is
`sum(offloaded expert bytes across ranks) * decode_forwards_per_second`.
Batching amortizes these transfers over more tokens; C1 is particularly
sensitive to DDR bandwidth. Do not infer throughput from VRAM capacity alone.

## Validation status and next measurements

The fork includes tiny real-checkpoint reference tests for no offload, selected
layers and all MoE layers, in eager and compiled modes, plus repeated inference
to exercise circular buffer reuse. The tests are selected by the Ergo DDR CI
step. Run from the configured development environment:

```bash
.venv/bin/python -m pytest -v tests/models/ergo/test_offload.py tests/models/ergo/test_model.py
```

The XZSS SM120 run passed 30 policy/loading/transfer checks and all 8 tiny
LLM eager/compiled cases, including real MXFP4 Marlin repacking and DDR
bit-preservation checks. Full-checkpoint MXFP4 inference remains required before
deployment. See [validation results](https://github.com/asterayx/vllm/blob/codex/aws-ergo-mxfp4/research/ergo/validation.md).
Measure resident versus offloaded output agreement, peak loading VRAM, pinned
DDR, prefetch stalls, C1 speed, and throughput/TTFT/TPOT at larger concurrency.
Start at 8K context before increasing context or enabling speculative decoding.
Validation uses an isolated checkout; the production source is unchanged.

## Prepare and profile without the full checkpoint

`benchmarks/ergo/profile_ddr.py --tiny` creates a small deterministic BF16 Ergo
checkpoint locally. It needs a free CUDA GPU and the development test dependencies,
not the downloaded Ergo weights:

```bash
.venv/bin/python benchmarks/ergo/profile_ddr.py --tiny \
  --group-size 1 --prefetch-step 2 --eager --output /tmp/ergo-tiny-ddr
```

Run the same command without `--eager` for compiled execution; use `--group-size 0`
for the resident baseline. The separate loading regression uses real MXFP4 Marlin
repacking and checks that the repacked weight and scale bits survive DDR storage
refresh and repeated circular prefetch:

```bash
.venv/bin/python -m pytest -v tests/models/ergo/test_loading.py \
  -k marlin_repacked_weights_survive_ddr_prefetch
```

For the downloaded model, replace `--tiny` with `--model /path/to/Ergo --tp 8`.
Compare group sizes 16, 8, 4; prefetch steps 1, 2; batches 1, 8, 32, beginning with
8K or shorter context. Keep all other settings fixed. Select the smallest amount
of offload that fits, then tune prefetch and batch size. Run one configuration at
a time on dedicated GPUs.

The harness writes `measurements.json` from unprofiled runs and captures a separate
PyTorch trace under `traces/`. Reported output throughput includes prefill time;
these fixed-length random-token runs isolate performance and do not replace formal
SLO tests. Use the trace to inspect H2D memcpy duration, compute/copy overlap and
`wait_prefetch` / `start_prefetch` ordering. CPU duration of a wait operation is
not GPU stall time; inspect CUDA events and the GPU stream timeline together.

After weight preparation, each rank logs a memory report containing the selected
layer indices, per-layer payload and storage span, H2D payload per layer sweep,
and GPU prefetch buffer size. Net weight-storage savings subtract the buffer pool.
Stride padding is included; allocator rounding, auxiliary backend buffers,
activations and KV cache are excluded. Capture peak CUDA allocation separately
when validating full-model fit.


## Routed expert cache (experimental eager backend)

Replace `--offload-backend prefetch` in the example with
`--offload-backend ergo_expert_cache`. Keep `--enforce-eager`,
`--offload-prefetch-step 1`, and `--all2all-backend allgather_reducescatter`.
The same layer-group selection and expert-only selector apply. This backend
requires DP1, fixed expert placement, and no sequence-parallel MoE, EPLB,
context parallelism or microbatch overlap.

Unlike whole-layer prefetch, the cache consumes the exact top-k IDs produced by
the existing router, then copies only missing local experts from pinned DDR.
One shared buffer holds as many expert rows as a single EP rank's local layer
(32 for the released checkpoint with EP8). Cache keys include both layer and
expert identity. LRU eviction protects every expert required by the current
invocation; prefill can use the full buffer without truncating the routed set.
The original EP ownership remains fixed, while the kernel-facing expert map
addresses cache slots, including each expert's output-normalization scales.

Routing IDs are synchronized to CPU for this initial implementation. Copies,
slot replacement, map updates and computation are ordered on the same CUDA
stream. CUDA graph capture is rejected. Whole-layer prefetch remains available
as the reference backend and is not automatically replaced. Compare fixed-input
outputs and token logprobs before evaluating throughput on a new layout.
`[ErgoExpertCache] Stats` reports cumulative hits, misses and copied bytes every
512 routed layer calls (including warmup/profiling calls).

## DSpark, tools and a 1M configured window on XZSS

With the routed expert cache configuration above, the full Ergo deployment can
use its matching BF16 draft checkpoint and native tool parser:

```bash
# Add to the routed-cache launch, replacing the existing context/memory options:
--max-model-len 1048576 \
--gpu-memory-utilization 0.96 \
--kv-cache-dtype fp8 \
--enable-auto-tool-choice \
--tool-call-parser ergo \
--speculative-config '{"method":"dspark","model":"/data/Ergo-dspark","num_speculative_tokens":3}'
```

Use the `ergo` reasoning parser and retain TP8/EP8, eager execution, seq4 and
batched tokens 1024. This configuration passed startup memory validation on
XZSS; an actual 1M-token request was intentionally not run. The .95 memory
budget was slightly insufficient after warmup (4.12 GiB available versus
4.16 GiB required per rank); .96 passed. Capacity depends on the actual device
and warmup allocations, so use the engine's memory validation.

Keep the default thinking mode for agent tool calls. The tested automatic tool
call and tool-result roundtrip passed with `chat_template_kwargs.thinking=true`;
the initial thinking-disabled probe returned text without calling the tool.
Code generation can separately use `thinking=false`.

DSpark is enabled but its measured acceptance on the initial code workload was
low. Enabling speculation alone is not evidence of improved throughput; record
accepted/drafted tokens and compare non-profiled workloads before tuning width.

## PCIe IPC all-reduce with eager decode

The optional FlashInfer PCIe IPC backend can also initialize in eager mode.
When CUDA Graph capture sizes are absent, it prepares decode batches from one
through `max_num_seqs`, capped by
`VLLM_ALLREDUCE_FLASHINFER_PCIE_IPC_MAX_TOKENS` when set. To limit this experiment
to the small decode reductions on the eight-GPU Ergo deployment:

```bash
export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
export VLLM_ALLREDUCE_FLASHINFER_PCIE_IPC_MAX_TOKENS=4
```

Keep the serving command's `--enforce-eager` and other model settings unchanged.
FlashInfer must provide `PcieIpcAllReduceWorkspace`. Initialization autotunes the
prepared shapes; verify the `Initialized FlashInfer PCIe IPC all-reduce` log.
Unsupported shapes, including larger prefill reductions, retain the existing
backend fallback. Measure end-to-end generation before retaining the option.
Unset these environment variables to return to the previous communication path.
