# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic DDR tuning harness; use --tiny before the full checkpoint arrives."""

import argparse
import json
import random
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", help="Local Ergo checkpoint path")
    source.add_argument("--tiny", action="store_true", help="Random tiny BF16 Ergo")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--prefetch-step", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--input-tokens", type=int, default=32)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if (
        min(
            args.tp,
            args.prefetch_step,
            args.batch,
            args.input_tokens,
            args.output_tokens,
            args.repeats,
        )
        < 1
        or args.group_size < 0
    ):
        parser.error("counts must be positive; group-size may be zero (resident)")

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ergo-tiny-") as checkpoint:
        options = {}
        if args.tiny:
            from tests.models.ergo.test_model import (
                CONFIG,
                _random_state,
                _write_checkpoint,
            )

            _write_checkpoint(Path(checkpoint), CONFIG, _random_state(CONFIG))
            model = checkpoint
            options["moe_backend"] = "triton"
        else:
            model = args.model
        llm = LLM(
            model=model,
            skip_tokenizer_init=True,
            dtype="bfloat16",
            tensor_parallel_size=args.tp,
            max_model_len=args.input_tokens + args.output_tokens,
            enable_prefix_caching=False,
            enforce_eager=args.eager,
            offload_group_size=args.group_size,
            offload_prefetch_step=args.prefetch_step,
            offload_params={"feed_forward.experts"},
            profiler_config={
                "profiler": "torch",
                "torch_profiler_dir": str((args.output / "traces").resolve()),
            },
            **options,
        )
        vocab = llm.llm_engine.model_config.hf_config.vocab_size
        rng = random.Random(0)
        prompts = [
            TokensPrompt(
                prompt_token_ids=[
                    rng.randrange(2, vocab) for _ in range(args.input_tokens)
                ]
            )
            for _ in range(args.batch)
        ]
        sampling = SamplingParams(
            temperature=0,
            ignore_eos=True,
            max_tokens=args.output_tokens,
            detokenize=False,
        )
        llm.generate(prompts, sampling, use_tqdm=False)  # warmup
        measurements = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            outputs = llm.generate(prompts, sampling, use_tqdm=False)
            elapsed = time.perf_counter() - start
            generated = sum(
                len(item.token_ids) for out in outputs for item in out.outputs
            )
            measurements.append(
                {
                    "seconds": elapsed,
                    "generated_tokens": generated,
                    "end_to_end_output_tok_s": generated / elapsed,
                }
            )
        # Profile a separate run so instrumentation overhead cannot inflate or
        # depress the reported unprofiled throughput measurements.
        llm.start_profile()
        try:
            llm.generate(prompts, sampling, use_tqdm=False)
        finally:
            llm.stop_profile()
        report = {
            "workload": "synthetic fixed-length, includes prefill",
            "config": {**vars(args), "output": str(args.output)},
            "measurements": measurements,
        }
        (args.output / "measurements.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
