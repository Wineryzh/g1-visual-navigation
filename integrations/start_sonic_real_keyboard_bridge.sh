#!/usr/bin/env bash
# Same operator keyboard control as the successful run, plus a local FIFO for
# the distance script. This script itself launches the real low-level control.
set -euo pipefail

DEPLOY="/home/winery/bishe/NAVIDA/GR00T-WholeBodyControl-main/gear_sonic_deploy"
INTERFACE="enx6c1ff7d0ef4b"
FIFO="/tmp/sonic_g1_keys_$(id -u).fifo"

if pgrep -f '^\./target/release/g1_deploy_onnx_ref ' >/dev/null; then
  echo "A SONIC controller is already running. Support the G1 and stop it with O first." >&2
  exit 1
fi
if ! ip -4 addr show dev "$INTERFACE" | grep -q '192\.168\.123\.'; then
  echo "G1 wired interface $INTERFACE is unavailable." >&2
  exit 1
fi
if [[ -e "$FIFO" ]]; then
  echo "Stale FIFO exists: $FIFO. Remove it only after confirming no SONIC process is running." >&2
  exit 1
fi
mkfifo -m 600 "$FIFO"
trap 'rm -f "$FIFO"' EXIT
export SONIC_KEY_FIFO="$FIFO"

cd "$DEPLOY"
export LD_LIBRARY_PATH="$DEPLOY/thirdparty/tensorrt-10.13.3/lib:/usr/local/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}"
echo "The real G1 controller will release built-in motion mode and drive joints."
echo "Keep the robot supported and the physical remote stop ready."
read -r -p "输入 start 并按回车启动（大小写均可）：" answer
if [[ "${answer^^}" != START ]]; then
  echo "Cancelled."
  exit 1
fi

./target/release/g1_deploy_onnx_ref \
  "$INTERFACE" \
  policy/release/model_decoder.onnx \
  reference/example/ \
  --obs-config policy/release/observation_config.yaml \
  --encoder-file policy/release/model_encoder.onnx \
  --planner-file planner/target_vel/V2/planner_sonic.onnx \
  --planner-precision 16 \
  --input-type keyboard \
  --output-type zmq
