# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay PP2 scheduler decisions with synthetic output tokens and no weights."""

import json
import tempfile
from collections import Counter, deque
from pathlib import Path
from statistics import median

from long_mix import AdaptiveLongMixScheduler, FrequentLongMixScheduler

from tests.v1.core.utils import create_requests, create_scheduler, new_mamba_layer
from vllm.v1.outputs import ModelRunnerOutput


def replay(model, n, ctx, budget, cls):
    sch = create_scheduler(
        model=model,
        max_num_seqs=16,
        max_num_batched_tokens=budget,
        max_model_len=1048576,
        skip_tokenizer_init=True,
        pipeline_parallel_size=2,
        async_scheduling=True,
        enable_prefix_caching=True,
        block_size=512,
        num_blocks=20000,
        num_speculative_tokens=3,
        speculative_method="ngram_gpu",
        mamba_layer_config=new_mamba_layer(
            block_size=512, enable_prefix_caching=True, num_speculative_blocks=3
        ),
        scheduler_cls=cls,
    )
    reqs = create_requests(
        num_requests=n, num_tokens=ctx, max_tokens=256, block_size=512, ignore_eos=True
    )
    for r in reqs:
        sch.add_request(r)
    progress = Counter()
    steps = []
    pending = deque()
    for i in range(3000):
        if sch.should_schedule():
            out = sch.schedule()
            pending.append(out)
            steps.append(dict(out.num_scheduled_tokens))
        if len(pending) >= 3 or not sch.should_schedule():
            if not pending:
                break
            out = pending.popleft()
            ids = list(out.num_scheduled_tokens)
            ys = []
            for k in ids:
                progress[k] += out.num_scheduled_tokens[k]
                if progress[k] < ctx:
                    ys.append([])
                elif progress[k] == ctx:
                    ys.append([17])
                else:
                    count = min(
                        1 + len(out.scheduled_spec_decode_tokens.get(k, [])),
                        2 + (i // 2) % 2,
                    )
                    ys.append([17] * count)
            result = ModelRunnerOutput(
                req_ids=ids,
                sampled_token_ids=ys,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            )
            sch.update_from_output(out, result)
    assert all(r.num_output_tokens == 256 for r in reqs)
    assert all(sum(step.values()) <= budget for step in steps)
    return steps


def overlapping_prefills(steps):
    counts = []
    for key in set().union(*steps):
        first = max(i for i, s in enumerate(steps) if s.get(key, 0) > 4)
        last = max(i for i, s in enumerate(steps) if 0 < s.get(key, 0) <= 4)
        counts.append(
            sum(any(n > 4 for n in s.values()) for s in steps[first + 1 : last + 1])
        )
    return median(counts)


def main():
    fixture = {
        "architectures": ["OPTForCausalLM"],
        "model_type": "opt",
        "max_position_embeddings": 1048576,
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "vocab_size": 50272,
    }
    with tempfile.TemporaryDirectory() as model:
        Path(model, "config.json").write_text(json.dumps(fixture))
        for n, ctx in [
            (1, 256),
            (1, 130981),
            (8, 8191),
            (8, 32691),
            (8, 130981),
            (16, 8191),
            (16, 32691),
            (16, 130981),
        ]:
            old = replay(model, n, ctx, 2112, FrequentLongMixScheduler)
            trial = replay(model, n, ctx, 2112, AdaptiveLongMixScheduler)
            before, after = map(overlapping_prefills, (old, trial))
            print(n, ctx, len(old), len(trial), before, after, flush=True)
            if n <= 8 or ctx < 24576:
                assert old == trial
            else:
                assert old != trial
                assert after <= before


if __name__ == "__main__":
    main()
