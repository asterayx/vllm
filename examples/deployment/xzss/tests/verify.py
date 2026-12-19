import time
from uuid import uuid4
from vllm.sampling_params import RequestOutputKind, SamplingParams


async def compare(conn, inp, prior, truth, elapsed):
    # The candidate is never trusted. At a mismatch accept only the model's
    # greedy token. Re-score the realigned suffix under the corrected prefix.
    for stage in (33, 34):
        tic = time.perf_counter()
        confirmed = []
        candidate = list(prior)
        runs = hits = realign = 0
        base = inp["prompt_token_ids"]
        while candidate and runs < 4:
            idx = len(base) + len(confirmed)
            prompt = dict(
                inp,
                prompt_token_ids=base + confirmed + candidate,
                cache_salt=str(uuid4()),
            )
            conn.request_id = f"rt-{uuid4()}"
            params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                prompt_logprobs=1,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            async for out in conn.serving.engine_client.generate(
                prompt=prompt, sampling_params=params, request_id=conn.request_id
            ):
                result = out
            runs += 1
            greedy = [
                max(scores, key=lambda k: scores[k].logprob)
                for scores in result.prompt_logprobs[idx:]
            ]
            assert len(greedy) == len(candidate)
            for i, (g, c) in enumerate(zip(greedy, candidate)):
                confirmed.append(g)
                if g != c:
                    break
                hits += 1
            else:
                break
            if confirmed[-1] in (151643, 151645):
                break
            if stage == 33 or len(confirmed) < 2:
                break
            match = next(
                (
                    j
                    for j in range(max(2, i - 2), min(i + 10, len(candidate)))
                    if candidate[j - 2 : j] == confirmed[-2:]
                ),
                None,
            )
            if match is None:
                # Advance greedily, then look for a new pair in the remaining draft.
                for _ in range(3):
                    nxt = dict(
                        inp, prompt_token_ids=base + confirmed, cache_salt=str(uuid4())
                    )
                    conn.request_id = f"rt-{uuid4()}"
                    params = SamplingParams(
                        temperature=0.0,
                        max_tokens=1,
                        output_kind=RequestOutputKind.FINAL_ONLY,
                    )
                    async for out in conn.serving.engine_client.generate(
                        prompt=nxt, sampling_params=params, request_id=conn.request_id
                    ):
                        tok = out.outputs[0].token_ids
                    if not tok:
                        break
                    confirmed.extend(tok)
                    if confirmed[-1] in (151643, 151645):
                        break
                    match = next(
                        (
                            j
                            for j in range(max(2, i - 1), min(i + 14, len(candidate)))
                            if candidate[j - 2 : j] == confirmed[-2:]
                        ),
                        None,
                    )
                    if match is not None:
                        break
            if match is None:
                break
            realign += 1
            candidate = candidate[match:]
        if confirmed and confirmed[-1] in (151643, 151645):
            full = confirmed
        else:
            prompt = dict(
                inp, prompt_token_ids=base + confirmed, cache_salt=str(uuid4())
            )
            conn.request_id = f"rt-{uuid4()}"
            params = SamplingParams(
                temperature=0.0,
                max_tokens=384,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            async for out in conn.serving.engine_client.generate(
                prompt=prompt, sampling_params=params, request_id=conn.request_id
            ):
                full = confirmed + list(out.outputs[0].token_ids)
        conn.request_id = None
        print(
            "VERIFY",
            stage,
            len(prior),
            hits,
            realign,
            int(full == list(truth)),
            round(elapsed * 1000, 2),
            round((time.perf_counter() - tic) * 1000, 2),
            flush=True,
        )
