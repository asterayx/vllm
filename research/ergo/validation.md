# Validation record — DDR integration

Base upstream reuse: `20dcd74ddd`, PR #71117 head
`445d79ccf5423078ab6bdcf4f089218e055b0899`.

Completed:

- Ruff check on the four locally changed Python files: `All checks passed!`.
- Python compileall on `vllm/models/ergo` and `tests/models/ergo`: passed.
- `git diff --check`: passed.
- CPU policy regression on XZSS with `CUDA_VISIBLE_DEVICES=""`, using its
  existing vLLM `OffloadConfig` constructors and Python environment:
  `8 passed in 3.49s`.
  Command in `/tmp/ergo-offload-policy-check`:
  `/home/roccen/vllm-issue61-20261127/repo/.venv/bin/python -m pytest --noconftest -q test_offload.py`.
  Only the policy module and test were copied to that temporary directory;
  the test import was changed to `from ergo_offload import validate_ergo_offload`.
  This tests policy behavior, not the full new model package.

Not yet executed:

- Tiny checkpoint LLM reference tests (eager / compiled, groups 0 / 1 / 2,
  repeated inference); CI selection added.
- Real MXFP4 checkpoint loading, Marlin repacking and SM120 numerical validation.
- Peak VRAM/DDR measurements and prefetch/throughput profiling.

The cloud Python environment has no torch. XZSS's production service was not
stopped or replaced; the CPU-only policy tests allocate no GPU memory.
No GPU speedup or full-checkpoint fit is claimed from these checks.

## Follow-up: loading regressions and observability

- Extended tiny Ergo matrix to prefetch step 2 (three offloaded MoE layers),
  exercising non-divisible circular buffer ownership in eager and compiled modes.
- Added real MXFP4 Marlin repacking -> DDR refresh -> three sweeps regression,
  comparing every weight and scale bit for prefetch steps 1 and 2.
- Added per-rank post-repack memory reports, stride-aware buffer storage accounting,
  and a synthetic tiny/full-checkpoint profiling harness. Profiling runs are
  separate from timed throughput runs.
- CPU candidate checks on XZSS, with CUDA disabled:
  `python -m pytest --noconftest -q test_offload.py test_prefetch_candidate.py`:
  **18 passed, 1 warning in 4.00s**. The warning is the repository's
  `skip_global_cleanup` marker being unregistered in the isolated test directory.
  Candidate prefetch module was copied separately and test imports redirected;
  installed torch/vLLM dependencies were reused without changing the service repo.
- Same expanded accounting tests against the prior module:
  **4 failed, 6 passed, 1 warning in 2.03s** (missing `storage_bytes` property).
- Ruff, compileall, diff whitespace checks and profiling CLI `--help` passed.
- All eight XZSS GPUs were occupied (roughly 69–71 GB each); no CUDA tests or
  performance benchmark was run. New CUDA regressions are included in CI selection.

## XZSS SM120 GPU execution

Authorized maintenance window, isolated source directory:
`/home/roccen/ergo-gpu-validation-20261202/repo`.
Reused the installed torch 2.14.0+cu132 environment and native extensions; no
production source edits. Source base `4b4f61c24b` plus the activation-first return fix.

Commands (with `PYTHONPATH` set to the isolated repo and `CUDA_VISIBLE_DEVICES=0`):

- `python -m pytest -q tests/models/ergo/test_offload.py tests/model_executor/offloader/test_prefetch.py tests/models/ergo/test_loading.py`
  **30 passed, 49 warnings in 28.64s**.
- Before fix: `python -m pytest -q tests/models/ergo/test_model.py`
  **3 failed, 5 passed, 1 warning in 309.36s (0:05:09)**.
  All three compiled offload cases failed reference logprob checks; eager cases
  and resident compiled baseline passed. The first error reached 1.7879 logprob
  absolute difference (allowed 0.05).
- After fix, same command and unchanged tests/tolerances:
  **8 passed, 1 warning in 223.25s (0:03:43)**.

Root cause: the generic prefetch hook attaches start_prefetch to output[0], but
Ergo returned (residual, activation) while the next wait_prefetch depended on
activation. The sibling outputs did not enforce the required start -> wait
ordering under compilation. Returning (activation, residual) restores the tensor
dependency across layers. Both layer input and output now follow this convention.

Three successful profiling runs used `benchmarks/ergo/profile_ddr.py --tiny`,
eager, batch 1, 32 input / 16 output tokens, 3 unprofiled repetitions plus one
separate profiled repetition:

| Group / step | Output tok/s including prefill | Expert GPU buffer | Net expert storage saved |
| --- | ---: | ---: | ---: |
| Resident (0 / 1) | 349.521 | — | — |
| All MoE (1 / 1) | 318.247 | 1,056,768 B | 2,113,536 B |
| All MoE (1 / 2) | 313.139 | 2,113,536 B | 1,056,768 B |

Both offload traces contain exactly 50,724,864 expert H2D bytes across 16 forward
sweeps (3,170,304 bytes/sweep), matching memory_report. Recorded expert copies
occupy about 1.025 / 1.029 ms respectively. These tiny eager traces showed zero
temporal overlap between expert copies and GPU kernels: they validate transfer
accounting, not successful latency hiding at full-model scale. Step 2 did not
improve throughput in this workload; keep step 1 as the initial setting.

Logs and three compressed GPU traces downloaded to
`/workspace/vllm-main-promotion/ergo-gpu-results/results/`.
Archive SHA256 verified locally and remotely:
`8e77b1f5597247c9db2b6f23980c1aa6ec17b62655323160b71d988138b187ef`.
Full released-checkpoint MXFP4 inference and TP8 performance remain next-stage work.

Production restoration completed: the original transient unit was recreated from
its preserved server-config.json (deployment script hash verified), with its
original source, command and environment. Health and a real completion both
returned HTTP 200; completion generated 4 tokens. Running/waiting both returned
to zero; all eight GPU workers were present. Service MainPID is 2034764.
The production repository remained clean. Recovery receipt:
`/workspace/vllm-main-promotion/ergo-gpu-results/results/service-restored.json`.


## Full released checkpoint bring-up (2026-12-02)

Source: `1f3b5e33d6` plus the CPU-storage lifetime fix in this change.
Isolated repo: `/home/roccen/ergo-load-20261202/repo`; model: `/data/Ergo`.
Preflight verified all 65 safetensors files against index entries, header offsets
and file sizes: 1,275 tensors, 583.002 GiB payload. This is a structural check.

The first load was interrupted before repacking to address host-memory lifetime:
`_CpuParamOffloader` retained the original pinned CPU tensors while the loader
replaced parameters with repacked CPU tensors. The parameter now owns its initial
CPU storage until post-init synchronization, allowing old storage to be released
as each parameter is replaced. If a processor leaves a parameter on GPU, sync
allocates a CPU snapshot using its final shape/stride/dtype.

After the fix, with `PYTHONPATH` set to this isolated repo and CUDA device 0:

```bash
/home/roccen/vllm-issue61-20261127/repo/.venv/bin/python -m pytest -q \
  tests/models/ergo/test_offload.py \
  tests/model_executor/offloader/test_prefetch.py \
  tests/models/ergo/test_loading.py
```

Result: **30 passed, 49 warnings in 19.93s**.

The full checkpoint then loaded and completed Marlin repacking. Configuration:
TP8 + EP8, `allgather_reducescatter`, Marlin, eager, 8192 context, seq4,
batched tokens 1024, GPU utilization 0.90; prefetch group4/num1/step1,
selector `feed_forward.experts`, reasoning parser `ergo`.
EP is required because expert output RMSNorm precedes the top-k weighted sum.

Post-repack per-rank report: 16 offloaded layers, 18,270,388,224 bytes pinned
expert storage / H2D per full sweep, 1,141,899,264-byte shared GPU buffer,
17,128,488,960-byte net GPU expert-weight savings. GPU usage after startup was
63,926–63,945 MiB per card. After the generation check, host memory available
was 65 GiB, with 136 GiB shared/pinned storage reported by `free`.

Service `ergo-mxfp4-8000` is active; `/health` returns 200. A real OpenAI chat
request (temperature 0, max_tokens 256) asked `What is 17 + 25? Give a brief answer.`
and returned `42`, finish_reason `stop`, HTTP 200. Usage: 63 prompt tokens,
49 generated tokens including 45 reasoning tokens; request wall time 16.305 s.
This is a successful full-model serving smoke check; accuracy evaluation and
formal throughput/concurrency measurement remain outstanding.

DeepSeek was stopped with its configuration preserved. Ergo remains serving on
127.0.0.1:8000, model ID `ergo-mxfp4`; running/waiting returned to zero.
Receipts, launch configuration, test output and server log are preserved at
`/workspace/vllm-main-promotion/ergo-full-load-results/`.

## Routed expert cache: full-model C1 (2026-12-02)

Implementation commits `0d9ef1573d` and `ec2f4223c8` add opt-in
`--offload-backend ergo_expert_cache`. All other deployment settings above remain
unchanged. The eager router supplies exact expert IDs; only missed expert rows,
including quantization and output-normalization scales, are copied from pinned
DDR into the existing one-layer-sized GPU buffer. A cross-layer LRU protects all
experts required by the current call. The kernel expert map is separate from EP
ownership metadata. The default prefetch backend remains available.

Three sequential, non-profiled C1 chat requests, 128 generated tokens each,
temperature 0, using database indexing / CPU cache locality / asynchronous
network programming prompts, produced:

| Metric | Whole-layer prefetch | Routed cache |
| --- | ---: | ---: |
| Aggregate generated throughput, including reasoning | 3.0137 tok/s | 13.6376 tok/s |
| Individual throughput | 3.0139 / 3.0140 / 3.0133 | 13.6574 / 13.6447 / 13.6109 |
| TTFT | 354–365 ms | 302–328 ms |
| TPOT | 331.5–331.7 ms | 71.20–71.66 ms |
| Whole-machine H2D bytes per decode token | 146.163 GB | 2.806 GB |

Throughput improved **4.53×**, and measured H2D bytes fell **98.08%**. All three
128-token outputs consisted of reasoning tokens; this is total generation
throughput. The independent 8-decode-iteration torch trace shows average per-GPU
H2D active time falling from 322.03 to 6.23 ms/token. New trace compute time is
11.62 ms/token and communication-kernel time 59.36 ms/token, including rank wait;
these are profiling measurements, not a prediction from summing categories.
CPU routing synchronization and communication are the next optimization targets.
A post-profile 64-token request completed at 12.41 tok/s. Profiling is stopped;
Ergo remains active with health 200 and requests drained.

Validation on XZSS:

- Offload policy, generic prefetch, loading and eager BF16 model tests:
  **38 passed, 4 deselected** (compiled cases excluded from this eager run).
- Repeated 8-token cache decode tests: **2 passed**.
- Synthetic packed MXFP4 checkpoint, Marlin, TP1 and TP2/EP2:
  **2 passed**, exact token IDs and logprobs between cache and prefetch, including
  repeated requests. No numerical tolerance was added.
- The same MXFP4 parity test with hidden512/64 experts on TP8/EP8:
  **1 passed**, exact token IDs and logprobs. Diagnostic fixture is archived.

Full released-model greedy reasoning text was not bitwise repeatable: the first
cache/reference comparison diverged, so performance acceptance was paused and
the unchanged old prefetch deployment restored as a control. Three cold-cache
old-backend repeats also differed, while all answered the arithmetic question
correctly. This pre-existing full-model repeatability issue remains unresolved;
the exact synthetic MXFP4 parity results above are separate evidence, not a
claim of full-checkpoint numerical equivalence.

Reproduction/evidence: `/home/roccen/ergo-expert-cache-20261202/` contains
`benchmark.py`, launch configuration, source hashes, all test/control logs,
request events, eight raw traces, and `analyze.py`. Downloaded evidence is at
`/workspace/vllm-main-promotion/ergo-expert-cache-results/`. Runtime source is an
isolated checkout; no production repository or system packages were modified.

## DSpark + native tools + configured 1M window (2026-12-02)

User authorized enabling these features, then explicitly replaced the proposed
actual 1M-token probe with a ~3K code-generation request. No 1M prompt was sent.
The same runtime source uses `/data/Ergo-dspark` (BF16, 3 speculative tokens),
`--enable-auto-tool-choice --tool-call-parser ergo`, FP8 KV cache, max model len
1048576 and GPU utilization .96. TP8/EP8/eager/expert-cache settings are retained.
The engine reports 1,220,916 KV token capacity and 1.16x concurrency at 1M.
The initial .95 launch correctly rejected insufficient KV memory after warmup
(4.12 GiB versus 4.16 GiB required); the .96 launch passed.

Native automatic tool calling with thinking enabled returned
`get_temperature({"city":"Shanghai"})`; feeding back a synthetic 18 Celsius tool
result produced the correct final answer. The initial thinking-disabled auto
probe returned text without a call, which is retained in the evidence.

Code workload: 3031 prompt tokens, 1778 output tokens, thinking disabled,
182.464 seconds, **9.7444 tok/s**, TTFT 2007.89 ms, TPOT 101.48 ms. The generated
standalone TTL/LRU cache module parsed successfully and its nine deterministic
unittests passed locally (`Ran 9 tests in 0.001s`, `OK`).

The code request's metrics delta was 1602 drafts, 4806 proposed/verified tokens,
175 accepted draft tokens: **3.6413% acceptance**, mean acceptance length
1.1092 including the bonus token. The three short 128-token thinking C1 runs
measured 10.1091 / 10.0230 / 9.8294 tok/s (aggregate 9.9858). This feature-enabled
configuration is slower than the previous 8K/BF16-KV/non-speculative deployment;
the changes were combined, so this is not an isolated measurement of draft cost.
Speculation is operational, but its acceptance needs separate investigation.

Evidence and reproducible request scripts are under
`/home/roccen/ergo-features-20261202/` and downloaded to
`/workspace/vllm-main-promotion/ergo-features-results/`. The prior working launch
is preserved as `previous-launch.json`. No model implementation was changed.

## Pinned expert-map staging (2026-12-03)

The routed cache previously allocated a CPU expert map and performed a blocking
H2D map copy on every offloaded layer. Reusing a pinned host map and enqueuing its
copy on the compute stream removes that wait behind the expert-weight transfers.
A per-layer CUDA event protects the host source before its next overwrite.
Router IDs still synchronize to CPU; this change does not remove that dependency.

XZSS paired C1 test: TP8/EP8, Marlin, eager, FP8 KV, configured 1048576 context,
OMP4, speculation disabled, 3031 input tokens, 256 output tokens, thinking off,
three requests per configuration with unique cache salts. Median results:

| Metric | Baseline | Pinned map |
| --- | ---: | ---: |
| Decode tok/s | 13.8776 | 18.8461 |
| End-to-end output tok/s | 12.5510 | 16.4931 |
| TTFT ms | 1992.55 | 1985.16 |
| TPOT ms | 72.058 | 53.062 |

Decode improved 35.8%; the candidate is retained. Arithmetic and native automatic
function-call smoke checks passed. Real synthetic MXFP4 model comparisons against
layer prefetch passed TP1 and TP2 with repeated 32-token requests, asserting exact
tokens and logprobs:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m pytest -q tests/models/ergo/test_model.py \
  -k mxfp4_expert_cache_matches_prefetch
```

Result: 2 passed, 10 deselected in 33.78 seconds. This extends the previous
8-token test to exercise more pinned-buffer reuse. Full-checkpoint numerical
repeatability remains as described above. No actual 1M-token request was sent.
Raw requests, streams, results, launch configs and logs are preserved under
`/home/roccen/ergo-route-sync-20261203/` and downloaded to the matching workspace
folder's `results/`. The initial supervisor stopped after GPU tests because a
second stop of a collected transient systemd unit returned exit5. The resumed
supervisor reused the completed baseline and GPU tests, skipping stop for inactive
units; it did not repeat or discard measurements.

## NUMA DMA and increased residency probe (2026-12-03)

Under the shared experiment lock with no model requests, sequential pinned-host
H2D copies of one repacked expert row (35,684,352 bytes) measured 56.72–56.79 GB/s
on all eight GPUs with local NUMA binding (0.628–0.629 ms). Cross-node controls
measured 45.66 GB/s on GPU0 and 45.22 GB/s on GPU4. Each probe used five warmups,
20 CUDA-event timed copies, and checked copied bytes for equality. No system
settings were changed. These are isolated DMA results, not a page-level audit of
the live checkpoint's host allocations. Scripts and results are preserved in
`/workspace/vllm-main-promotion/ergo-numa-20261203/` and its remote counterpart.

A configuration-only candidate changed offload group size4 to5 (16 offloaded
layers to12), and GPU memory utilization .96 to .98. It reduced per-rank host
expert storage from18,270,388,224 to13,702,791,168 bytes, but startup correctly
rejected the configured1048576 context: available KV3.34GiB versus required
4.03GiB (estimated maximum868608 tokens). No candidate throughput was measured;
the supervisor restores the previous group4/.96 configuration. Evidence is under
`/home/roccen/ergo-residency-20261203/`. This candidate must not be presented as a
speed improvement or used by reducing the requested context silently.

## Eager PCIe IPC all-reduce (2026-12-03)

FlashInfer0.7.4 on XZSS provides PcieIpcAllReduceWorkspace. The vLLM wrapper
previously returned without initialization when CUDA Graph capture sizes were
absent. For eager mode, it now prepares decode batches1..max_num_seqs, capped by
the existing MAX_TOKENS environment variable. No new flag or default backend
change is introduced. The tested launch enables
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 and
VLLM_ALLREDUCE_FLASHINFER_PCIE_IPC_MAX_TOKENS=4. Startup explicitly confirmed TP8,
hidden8192, BF16 and max_tokens4. Larger reductions retain the existing fallback.

Eight-rank standalone correctness checks passed random BF16 sums against NCCL
(atol0.0625/rtol0.02) and exact representable integer sums. CUDA-event timings,
100 iterations after10 warmups, maximum across ranks:

| Tokens | torch.distributed NCCL us | PCIe IPC us |
| --- | ---: | ---: |
| 1 | 54.30 | 10.54 |
| 2 | 55.07 | 18.01 |
| 4 | 62.27 | 22.99 |

The NCCL microbenchmark copies input to a distinct output buffer before the
in-place collective. These numbers include that copy and the torch.distributed
launch path; the serving comparison below determines actual deployment benefit.

Full Ergo paired C1:3031 input/256 output, thinking disabled, three trials each,
TP8/EP8/Marlin/eager, OMP4, FP8 KV, configured1048576 context, group4 offload,
GPU utilization.96, no speculation. Median results:

| Metric | NCCL baseline | PCIe IPC |
| --- | ---: | ---: |
| Decode tok/s | 18.7863 | 19.4296 |
| End-to-end output tok/s | 16.4065 | 16.9390 |
| TTFT ms | 2029.59 | 1984.61 |
| TPOT ms | 53.230 | 51.468 |

Decode improved3.42%; the candidate was retained. Arithmetic, native automatic
tool calls and four concurrent arithmetic requests passed. No OOM was logged;
service active and requests drained after testing. No actual1M request was sent.
The existing wrapper regression suite ran as:

```bash
python -m pytest -q tests/distributed/test_flashinfer_pcie_ipc_all_reduce.py
```

Result:9 passed,49 warnings in5.99s. This suite uses existing mocked dispatch
checks; the real eight-GPU correctness and full-checkpoint serving runs above
provide hardware validation. Ruff and git diff --check also passed.
Evidence (micro.py, supervisor, requests/streams, configs, logs, tuning cache)
is preserved under /home/roccen/ergo-pcie-20261203 and downloaded to the matching
workspace directory. The first microbenchmark failed because ninja was absent
from PATH; rerunning with the existing venv/CUDA paths compiled and passed.

## Four-GPU DMA and actual cold-storage NUMA pages (2026-12-03)

Four same-socket processes started behind a shared barrier, each copying2048
expert rows (35,684,352bytes/row), cycling eight pinned source rows per rank
(272.25MiB). Timing includes host launch and waits for GPU completion; final
bytes matched. Aggregate throughput uses the slowest rank duration:
NUMA0 GPUs0–3:223.516GB/s; NUMA1 GPUs4–7:210.665GB/s. Groups were tested separately,
not all eight simultaneously. Individual ranks measured52.67–56.36GB/s.

An isolated diagnostic runtime queried actual offloader CPU storage after
repacking:80storages and18,270,388,224bytes per rank, all pinned. It queried every
covered4096-byte page via move_pages with nodes=NULL and flags0 (no migration).
Initial queries included ENOENT; a second diagnostic load recorded initial counts,
read one byte from each ENOENT page, and repeated the query. All negative statuses
resolved. Final remote-page counts by GPU0..7 were
33232/49457/2914/36194/514/0/485/481 out of4,460,544covered pages per rank:
98.89–100%local. The first load had different remote counts, so placement is not
strictly reproducible under the current automatic preferred NUMA policy.
No strict membind or system setting change was applied.

The runtime retains the existing PCIe IPC and pinned-map inference path; audit
runs once during initialization and writes evidence. Arithmetic/tools passed,
service active and requests drained. No new throughput gain is claimed.
Scripts, initial/final per-storage histograms, DMA results and SHA-verified archive:
/workspace/vllm-main-promotion/ergo-cold-audit-20261203 and remote counterpart.
The per-layer hot/cold cache and compute/copy overlap remain unimplemented.
