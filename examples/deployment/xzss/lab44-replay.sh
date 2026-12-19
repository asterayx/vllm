#!/usr/bin/env bash
# On xzss, in a NEW staging directory with a P43 runtime available.
# Pass a fresh working directory as $1. Does not change the deployed engine.
set -euo pipefail
umask 077
source_dir=$(cd "$(dirname "$0")" && pwd)
export N="$HOME/aux-opt-p3743" P="$HOME/aux-opt-p2229/.venv/bin/python"
mkdir "$1"
export B=$(cd "$1" && pwd)
cd "$B"
cp -a --reflink=auto "$N/engine" .
cp "$source_dir"/tests/*.{py,service} .
cp "$source_dir"/draft_cpu.py .
cp "$source_dir"/../../../vllm/entrypoints/speech_to_text/realtime/qwen_{boundary,continuous}.py engine/vllm/entrypoints/speech_to_text/realtime/
file=engine/vllm/model_executor/models/qwen3_asr_realtime.py
# Instrument the disposable test copy only, never log production audio hashes.
sed -i '/while (segment := buffer.read_audio()) is not None:/a\                print("LAB44_SEGMENT", len(segment), __import__("hashlib").sha256(segment.tobytes()).hexdigest(), flush=True)' "$file"
sed -i '/if remaining is not None and len(remaining) > 0:/a\            print("LAB44_SEGMENT", len(remaining), __import__("hashlib").sha256(remaining.tobytes()).hexdigest(), flush=True)' "$file"
cp "$HOME/aux-opt-p44/"{plain,twice,lead,emph}.npy .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XZ_ASR_DRAFT_SOCKET="$B/lab.sock"
PYTHONPATH="$N/lib" taskset -c 44-51 "$P" draft_cpu.py "$N"/sherpa-onnx-sense*/ "$XZ_ASR_DRAFT_SOCKET" >worker.log 2>&1 &
worker=$!
cleanup() {
    if [[ -n "${tag:-}" ]]; then touch "$tag.stop"; fi
    kill "$worker" 2>/dev/null || true
    wait "$worker" || true
}
trap cleanup EXIT
for tag in p44base p44best; do
    if [[ "$tag" == p44base ]]; then export XZ_ASR_VERIFY_BOUNDARY=0; else export XZ_ASR_VERIFY_BOUNDARY=1; fi
    "$P" hold.py "$tag" >"$tag.hold" 2>&1 &
    engine=$!
    for _ in {1..180}; do
        if grep -q ready "$tag.hold"; then break; fi
        kill -0 "$engine"
        sleep 1
    done
    grep -q ready "$tag.hold"
    "$P" wire44.py "$tag"
    "$P" paced44.py "$tag"
    if [[ "$tag" == p44best ]]; then "$P" stress44.py last; fi
    touch "$tag.stop"
    wait "$engine"
done
"$P" compare44.py p44best
