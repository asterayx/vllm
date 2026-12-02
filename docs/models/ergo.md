# Ergo: MXFP4 with DDR expert offloading

Ergo support in this fork reuses upstream [PR #71117](https://github.com/vllm-project/vllm/pull/71117)
at `445d79ccf5423078ab6bdcf4f089218e055b0899`. This fork adds selective DDR
expert offloading through the existing asynchronous prefetch backend. Offloading
is disabled by default.

## Enable selective offloading

For an eight-GPU CUDA system, the following is a **validation starting point**;
full-checkpoint MXFP4/SM120 qualification is still pending:

```bash
vllm serve Amazon-FMR/Ergo \
  --tensor-parallel-size 8 \
  --max-model-len 8192 \
  --offload-backend prefetch \
  --offload-group-size 8 \
  --offload-num-in-group 1 \
  --offload-prefetch-step 1 \
  --offload-params feed_forward.experts
```

For 64 decoder layers, this selects layers 7, 15, 23, 31, 39, 47, 55, 63
(zero-based). Only their routed experts, including expert quantization scales
and output-normalization scales, move to pinned host DDR. The router, shared
expert, attention and cross-layer normalization remain on GPU. This is weight
offloading: computation still runs on GPU, and KV cache is not offloaded.

Use the existing MXFP4 backend selection; do not reinterpret MXFP4 as NVFP4.
The upstream Ergo implementation does not yet implement pipeline parallelism;
use tensor parallelism for this bring-up, not TP4/PP2.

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

GPU execution and real MXFP4/Marlin repacking remain required before deployment.
Measure resident versus offloaded output agreement, peak loading VRAM, pinned
DDR, prefetch stalls, C1 speed, and throughput/TTFT/TPOT at larger concurrency.
Start at 8K context before increasing context or enabling speculative decoding.
The current production service is not changed by this branch.
