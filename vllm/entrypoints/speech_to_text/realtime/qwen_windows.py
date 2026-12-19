import torch
from dataclasses import replace
from hashlib import sha256


def partition(inp, scope):
    """Only for Qwen3-ASR 100-frame conv / 800-frame local attention."""
    (item,) = inp["mm_kwargs"]["audio"]
    (pos,) = inp["mm_placeholders"]["audio"]
    features = item["input_audio_features"].data
    length = item["audio_feature_lengths"].data
    mask = item["feature_attention_mask"].data
    n = int(length)
    if (
        features.ndim != 2
        or features.shape[1] != n
        or mask.ndim != 1
        or pos.is_embed is not None
    ):
        return
    items = []
    positions = []
    keys = []
    offset = pos.offset
    for i in range(0, n, 800):
        f = features[:, i : i + 800].contiguous()
        frames = f.shape[1]
        tokens = 13 * (frames // 100) + (frames % 100 + 7) // 8
        section = type(item)(item)
        section["input_audio_features"] = replace(item["input_audio_features"], data=f)
        section["audio_feature_lengths"] = replace(
            item["audio_feature_lengths"], data=length.new_full(length.shape, frames)
        )
        section["feature_attention_mask"] = replace(
            item["feature_attention_mask"], data=mask[i : i + frames].contiguous()
        )
        items.append(section)
        positions.append(replace(pos, offset=offset, length=tokens))
        offset += tokens
        # Hash actual processed features. Global mel maxima and STFT right
        # padding may change an earlier window after additional audio arrives.
        keys.append(
            f"{scope}-{i}-" + sha256(f.view(torch.uint8).numpy().tobytes()).hexdigest()
        )
    if offset != pos.offset + pos.length:
        return
    inp["mm_kwargs"]["audio"] = items
    inp["mm_placeholders"]["audio"] = positions
    inp["mm_hashes"]["audio"] = keys
