#!/usr/bin/env bash
# Operator-run foreground SONIC controller. Starting this releases built-in
# motion mode and publishes low-level joint commands during INIT.
set -euo pipefail

DEPLOY="/home/winery/bishe/NAVIDA/GR00T-WholeBodyControl-main/gear_sonic_deploy"
INTERFACE="enx6c1ff7d0ef4b"

if pgrep -f '^\./target/release/g1_deploy_onnx_ref ' >/dev/null; then
  echo "Another SONIC controller is already running; stop it with O while the G1 is supported." >&2
  exit 1
fi
if ! ip -4 addr show dev "$INTERFACE" | grep -q '192\.168\.123\.'; then
  echo "$INTERFACE is not configured on the G1 wired network." >&2
  exit 1
fi

cd "$DEPLOY"
export LD_LIBRARY_PATH="$DEPLOY/thirdparty/tensorrt-10.13.3/lib:/usr/local/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}"

echo "This controller will release the built-in motion mode and actuate joints."
echo "Keep the G1 supported and the physical remote stop ready."
read -r -p "输入 start 并按回车启动（大小写均可）：" answer
if [[ "${answer^^}" != START ]]; then
  echo "Cancelled."
  exit 1
fi

exec ./target/release/g1_deploy_onnx_ref \
  "$INTERFACE" \
  policy/release/model_decoder.onnx \
  reference/example/ \
  --obs-config policy/release/observation_config.yaml \
  --encoder-file policy/release/model_encoder.onnx \
  --planner-file planner/target_vel/V2/planner_sonic.onnx \
  --planner-precision 16 \
  --input-type zmq_manager \
  --zmq-host 127.0.0.1 \
  --output-type zmq
