from pathlib import Path
import numpy as np
import sherpa_onnx as so

root = Path("vits-zh-hf-fanchen-C")
cfg = so.OfflineTtsConfig(
    model=so.OfflineTtsModelConfig(
        vits=so.OfflineTtsVitsModelConfig(
            model=str(root / "vits-zh-hf-fanchen-C.onnx"),
            tokens=str(root / "tokens.txt"),
            lexicon=str(root / "lexicon.txt"),
            dict_dir=str(root / "dict"),
            noise_scale=0.4,
            noise_scale_w=0.5,
        ),
        num_threads=2,
    )
)
tts = so.OfflineTts(cfg)
for name, t in [
    ("plain", "各州对待中央政府的态度十分轻慢。"),
    ("twice", "各州对待中央政府的态度，政府的态度十分轻慢。"),
    ("lead", "在当时的美国，各州对待中央政府的态度十分轻慢，根本不服从命令。"),
    ("emph", "请注意，请注意，政府的态度十分重要。"),
]:
    audio = tts.generate(t, speed=1.12)
    data = np.array(audio.samples)
    wave = np.interp(
        np.arange(0, len(data), audio.sample_rate / 16000), np.arange(len(data)), data
    )
    np.save(name + ".npy", np.clip(wave * 28000, -32768, 32767).astype("<i2"))
    print(name, len(wave) / 16000)
