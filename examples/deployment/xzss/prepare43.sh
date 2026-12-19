#!/usr/bin/env bash
# XZSS P36 -> P43. Stage the CPU worker and a copy of the P36 runtime.
# No change to the running ASR unit. Use deploy43.py separately after evaluation.
set -euo pipefail
umask 077
source_dir=$(cd "$(dirname "$0")" && pwd)
root="$HOME/aux-opt-p3743"
base="$HOME/aux-opt-p3036"
python="$HOME/aux-opt-p2229/.venv/bin/python"
model=sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17
test ! -e "$root/engine"
test ! -e "$HOME/.config/systemd/user/xz-asr-draft.service"
mkdir -p "$root/candidate"
cd "$root"
"$HOME/.local/bin/uv" pip install --python "$python" --target lib sherpa-onnx==2.0.4 sherpa-onnx-core==2.0.4
url=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
curl -fsSL --retry 2 "$url/$model.tar.bz2" -o "$model.tar.bz2"
echo "f6b2a72ebcb1ac7a764d4cfccd886e6bcb2a95c4657c2199d0ba95ed4b9ea71a  $model.tar.bz2" | sha256sum -c -
tar --no-same-owner -xjf "$model.tar.bz2" "$model/model.int8.onnx" "$model/tokens.txt" "$model/LICENSE" "$model/README.md"
cp -a --reflink=auto "$base/engine" engine
rt=vllm/entrypoints/speech_to_text/realtime
cp "$source_dir"/../../../"$rt"/{connection,qwen_boundary,qwen_continuous,qwen_preview,qwen_rolling,qwen_windows}.py candidate/
cp candidate/*.py "engine/$rt/"
cp "$source_dir"/{draft_cpu,deploy43}.py .
cp "$source_dir"/tests/*.{py,service} .
install -m 600 "$source_dir/xz-asr-draft.service" "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user start xz-asr-draft.service
mkdir -p telemetry
cp "$source_dir"/dashboard43.sh .
cp "$source_dir"/telemetry/dashboard.json telemetry/
cp "$base"/telemetry/dashboard.json telemetry/before.json
