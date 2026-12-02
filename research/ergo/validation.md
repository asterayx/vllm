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
