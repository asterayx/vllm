"""CPU regression checks for the deployed Qwen3-ASR feature partition."""

from dataclasses import dataclass
from pathlib import Path
import runpy
import torch

partition = runpy.run_path(
    str(
        Path(__file__).resolve().parents[4]
        / "vllm/entrypoints/speech_to_text/realtime/qwen_windows.py"
    )
)["partition"]


@dataclass
class Elem:
    data: object


@dataclass
class Pos:
    offset: int
    length: int
    is_embed: object = None


def case(n, scope="one", change=None):
    x = torch.zeros((128, n), dtype=torch.bfloat16)
    if change is not None:
        x[0, change] = 3.0
    data = dict(
        input_audio_features=Elem(x),
        audio_feature_lengths=Elem(torch.tensor(n)),
        feature_attention_mask=Elem(torch.ones(n)),
    )
    prompt = {
        "mm_kwargs": {"audio": [data]},
        "mm_placeholders": {"audio": [Pos(7, n // 100 * 13 + (n % 100 + 7) // 8)]},
        "mm_hashes": {"audio": ["original"]},
    }
    partition(prompt, scope)
    items = prompt["mm_kwargs"]["audio"]
    parts = prompt["mm_placeholders"]["audio"]
    assert len(items) == (n + 799) // 800
    assert torch.equal(torch.cat([i["input_audio_features"].data for i in items], 1), x)
    assert sum(p.length for p in parts) == n // 100 * 13 + (n % 100 + 7) // 8
    assert all(p.offset == 7 + i * 104 for i, p in enumerate(parts))
    return prompt["mm_hashes"]["audio"]


for n in (1, 8, 13, 99, 100, 799, 800, 801, 1600, 2999, 3000):
    case(n)
a, b = case(1350), case(1700)
assert a[0] == b[0] and a[1] != b[1]
assert a[0] != case(1350, change=799)[0]
assert a[0] == case(1350, change=800)[0]
assert not set(a) & set(case(1350, "other"))
print("window boundaries, features, invalidation and session isolation OK")
