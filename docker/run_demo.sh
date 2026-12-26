#!/bin/bash
# Build the CPU demo image and run it. With a trained network (docker/pack_network.py) it also predicts.
#
#   docker/run_demo.sh [<network.npz>]
set -euo pipefail
options=()
if [ $# -gt 0 ]; then
    options=(-v "$(realpath -e "$1"):/network.npz:ro" -e NETWORK=/network.npz)
fi
cd "$(dirname "$0")/.."
image=osrr/ethz-asl__camera_miscalib_detection:demo
docker build -t "$image" .
docker run --rm --name osrr_cmd_demo --cpus 3 --memory 8g "${options[@]}" "$image"
