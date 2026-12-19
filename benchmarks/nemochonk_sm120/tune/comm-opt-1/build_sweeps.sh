#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
cuda="${CUDA_HOME:-/usr/local/cuda-13.2}"
lib="${NCCL_LIB_DIR:?Set NCCL_LIB_DIR to the directory containing libnccl.so.2}"
for target in sweep p48/sweep4; do
    g++ -std=c++17 -O3 -I"$cuda/include" -I"$lib/../include" "$target.cpp" \
        -L"$lib" -L"$cuda/lib64" -Wl,-rpath,"$lib":"$cuda/lib64" \
        -lcudart -l:libnccl.so.2 -o "$target"
done
