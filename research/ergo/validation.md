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
