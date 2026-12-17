#!/bin/bash
# Fetch Pollen Robotics' Microduck simulator and balance networks, at the versions these dances were made with.
# Needs git, curl, ffmpeg and uv (https://docs.astral.sh/uv).
set -euo pipefail
cd "$(dirname "$0")"

[ -d microduck_rl ] || git clone -q https://github.com/pollen-robotics/microduck_rl.git
git -C microduck_rl checkout -q 5cb94acc14fdaeca0e0e2b20e076b18761db0aaf
(cd microduck_rl && uv sync --frozen)

mkdir -p balance clips
for network in alpha_stand velstand; do
  curl -sfL -o "balance/$network.onnx" \
    "https://huggingface.co/pollen-robotics/microduck-policies/resolve/df9dd1a8dc0d266234776c71637a34a3da255644/$network.onnx"
done
echo "Ready. Try: source microduck_rl/.venv/bin/activate && python -m duck_dance --test"
