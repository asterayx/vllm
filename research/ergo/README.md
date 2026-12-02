Implementation update: upstream PR #71117 has been applied unchanged in commit
20dcd74ddd, followed by local selective DDR expert-prefetch integration.
See [runtime configuration and validation status](../../docs/models/ergo.md).
The original investigation below describes the main baseline before reuse.

# Amazon Ergo MXFP4: support investigation

Research date: 2026-12-02. Fork base: b6a628c4a9c3c25468b4df09d5bb29bea7033094.
Branch: codex/aws-ergo-mxfp4. No runtime code changed and no XZSS service interrupted.

## Source and current support

- Official checkpoint: https://huggingface.co/Amazon-FMR/Ergo (MXFP4, approximately 626 GB download).
- Official recipe: https://recipes.vllm.ai/Amazon-FMR/Ergo
- Upstream implementation: https://github.com/vllm-project/vllm/pull/71117
  inspected head: 445d79ccf5423078ab6bdcf4f089218e055b0899 (open at inspection).
- Follow-up performance work: https://github.com/vllm-project/vllm/pull/71223
- PP prototype: https://github.com/vllm-project/vllm/pull/71231 (closed, not merged).
  Closure was a coordination request, not a demonstrated functional rejection. Its tiny-model
  tests are useful evidence, but not real-checkpoint qualification.

Our main has no Ergo model registration or implementation. The full #71117 diff passes
`git apply --check` against this branch's base; this is textual compatibility, not runtime validation.
The upstream author reports GPU tests and serving on B300/GB300/GB200/H200. No SM120 result
was identified in that PR. The PR also reports compute-sanitizer errors on ops/tiny-engine
runs; resolve or reproduce these before treating the implementation as qualified.

## Architecture that must be preserved

Config snapshot is included alongside this note. ErgoForCausalLM, 64 layers, hidden 8192,
64 Q heads / 8 KV heads, head dimension 128, first block dense then 63 MoE blocks.
256 routed experts, top-8, shared expert; non-gated ReLU squared activation, sigmoid routing
with bias, and RMSNorm on each expert output BEFORE the weighted top-k sum.
Residual stream is FP32. Three layers per four use 512-token sliding attention and interleaved
RoPE; every fourth is global without position encoding. Context 1048576, maximum output131072.
Checkpoint quant_method is mxfp4: do not reinterpret it as NVFP4 or add a conversion flag.
Always-reasoning behavior and native tokenizer/control-token handling need dedicated validation.

## Port surface and SM120 route

Reuse #71117 rather than implement a second architecture. It supplies model/config registry,
weight loading (including expert slabs), attention/norm/MoE kernels, native tokenizer/renderer,
reasoning and tool parsers, strict-thinking processor, DSpark draft integration, and tests.
It also modifies shared Marlin/DeepGEMM MoE output hooks and quantization utilities; copying
only the new model directory is insufficient.

Start with Python frontend and Marlin MXFP4 experts on RTX PRO 5000. Upstream accepts only
DeepGEMM, Marlin or Triton experts with the required pre-reduction output hook. Marlin rounds
activations to MXFP8 to match reference behavior; check this and expert normalization, routing,
and packed scales with numerical tests. The existing Marlin utility's CUDA capability gate
alone does not prove the whole Ergo path works on SM120. Avoid treating our Inkling NVFP4
shape-specific kernel as a drop-in Ergo backend.

## XZSS capacity constraint

8 x nominal 72 GB cards do not provide enough headroom for a 626 GB checkpoint plus runtime.
Previous device observations were about 71.13 GiB each (569.04 GiB total); 626 decimal GB is
about 583.01 GiB before loader repacking, activations, CUDA graphs and KV cache. These are
planning estimates: download size is not an exact device-memory requirement. Inspect tensor
metadata and post-load allocation before setting an offload budget.

At 1M context, 16 global layers alone require 64 GiB of FP16/BF16 KV per sequence across all
ranks (16 * 1048576 * 8 * 128 * 2 K/V * 2 bytes), or 32 GiB at one byte per element, before
sliding layers, padding and allocator overhead. Start validation at short context.

The inspected implementation constructs all layers with nn.ModuleList, not the standard
per-layer offload wrapper, and does not implement SupportsPP. Therefore neither simply adding
--cpu-offload-gb nor TP4/PP2 is an established solution. Adjacent-layer fused norm reads make
layer residency a real dependency. Candidate options:

1. Qualify correctness on enough GPU memory first (larger GPUs or more GPUs).
2. For XZSS, design selective expert-weight offload/residency with explicit dependencies;
   estimate transfer volume and PCIe cost before promising decode speed.
3. For multi-node deployment, evaluate the closed PP prototype, including DSpark aux-state
   propagation and layer ownership, then validate the real checkpoint. PP does not reduce
   total weight memory requirements on the same eight GPUs.

## Next implementation/validation sequence

1. Pin upstream source and checkpoint revisions; import #71117 into an isolated checkout.
   Recheck its current status and sanitizer fixes before choosing the carrier.
2. Run loader/config/tokenizer/parser/strict-thinking tests; check slab shapes, MXFP4 packing,
   control token escaping, streaming and tool-return termination.
3. Run tiny-model reference logprob and MoE kernel comparisons on SM120, then memory-safety
   tests. Test Marlin activation rounding and pre-top-k normalization explicitly.
4. Determine actual weight/repacking memory by metadata and controlled loading. Choose a
   feasible GPU-memory/offload topology before downloading all weights to XZSS.
5. Full checkpoint: short-context non-speculative smoke and accuracy gate, then DSpark draft
   (Amazon-FMR/Ergo-dspark), then larger contexts and concurrency. Retain separate total-generated
   and visible-output metrics. No throughput estimate is a measured result.

This branch records research only. No full weights downloaded, model loaded, GPU tests run,
or deployment performed. AI assistance was used for source inspection and this note.
