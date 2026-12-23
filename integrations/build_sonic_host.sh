#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../GR00T-WholeBodyControl-main/gear_sonic_deploy" && pwd)"
trt="$repo/thirdparty/tensorrt-10.13.3"
ort="$repo/thirdparty/onnxruntime-linux-x64-1.16.3"
deps="$repo/thirdparty/host-deps/usr/include"

cmake -S "$repo" -B "$repo/build-host" \
  -DTensorRT_ROOT="$trt" \
  '-DTensorRT_FIND_COMPONENTS=nvinfer;nvinfer_plugin;nvonnxparser' \
  -Donnxruntime_INCLUDE_DIR="$ort/include" \
  -Donnxruntime_LIBRARY="$ort/lib/libonnxruntime.so" \
  -DMSGPACK_INCLUDE_DIR="$deps" \
  -DZMQ_INCLUDE_DIR="$deps" \
  -DZMQ_LIBRARY=/usr/lib/x86_64-linux-gnu/libzmq.so.5 \
  -DCMAKE_CXX_FLAGS="-I$deps" \
  -DCUDAToolkit_ROOT=/usr/local/cuda-12.9 \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/usr/src/googletest

cmake --build "$repo/build-host" --target g1_deploy_onnx_ref -j 4
