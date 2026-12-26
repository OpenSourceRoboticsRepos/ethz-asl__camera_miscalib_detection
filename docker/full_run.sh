#!/bin/bash
# The whole replication, inside the image of docker/Dockerfile.train. Finished steps are skipped.
#
#   full_run.sh <work dir> [data|main|long]...        default: data main long
#
# data   list, choose and fetch the frames (9 GB), draw the calibrations
# main   train.py for both cameras (24 epochs each) and the evaluation
# long   6,800 updates for camera 2 from cached images (47 GB) and its evaluation
set -euo pipefail
cd "$(dirname "$0")/.."
W=$1
shift
STAGES=${*:-data main long}
mkdir -p "$W"/{data,pools,runs,results,done}
INDEX="utils/KITTI index/index.csv"

step() {
    name=$1
    shift
    if [ ! -e "$W/done/$name" ]; then
        echo "== $name"
        "$@"
        touch "$W/done/$name"
    fi
}

pool() {    # name camera day samples seed
    step "pool_$1" python docker/pool.py "$INDEX" "image_$2+$3" "$4" "$5" 3 "$W/pools/$1.npz"
}

train() {   # camera
    mkdir -p "$W/runs/cam$1"
    POOL_TRAIN="$W/pools/image_0$1_train.npz" POOL_VALID="$W/pools/image_0$1_valid.npz" SCALER="$W/runs/cam$1/scaler.npz" \
        python -u docker/train_pool.py "$W/data/index-samecalib-evenodd.csv" "image_0$1+2011_09_26+train" "image_0$1+2011_09_26+valid" \
        -n_train_samples -1 -n_valid_samples 300 -batch_size 24 -buffer_size 3 -epochs 24 -model_path "$W/runs/cam$1/model/" -v 1 -njobs 3
}

stage_data() {
    step list python docker/fetch_kitti.py "$W/data" list "$W/frames.json"
    step select python docker/select_frames.py "$W/frames.json" "$W"
    step fetch python docker/fetch_kitti.py "$W/data" frames "$W/download.txt"
    cp "utils/KITTI index/"*.csv "$W/data/"
    for c in 2 3; do
        pool "image_0${c}_2011_09_26_test" 0$c 2011_09_26 1000 "1${c}0"
        pool "image_0${c}_2011_09_28_test" 0$c 2011_09_28 213 "1${c}1"
        pool "image_0${c}_2011_09_29_test" 0$c 2011_09_29 38 "1${c}2"
        pool "image_0${c}_2011_09_30_test" 0$c 2011_09_30 381 "1${c}3"
        pool "image_0${c}_2011_10_03_test" 0$c 2011_10_03 368 "1${c}4"
        pool "image_0${c}_valid" 0$c 2011_09_26 1200 "2${c}0"
        pool "image_0${c}_train" 0$c 2011_09_26 10000 "3${c}0"
    done
}

stage_main() {
    nets=("cam2=$W/runs/cam2/model:$W/runs/cam2/scaler.npz" "cam3=$W/runs/cam3/model:$W/runs/cam3/scaler.npz")
    step train2 train 2
    step train3 train 3
    step evaluate python docker/evaluate.py "$W/data" "$W/test.txt" "$W/pools" "$W/results/networks.csv" "${nets[@]}"
    step baselines python docker/baselines.py "$W/data" "$W/train.txt" "$W/valid.txt" "$W/test.txt" "$W/pools" "$W/results/baselines.csv"
    python docker/analyze.py "$W/results/networks.csv" "$W/results/baselines.csv"
}

stage_long() {
    net="$W/runs/cam2_long/best:$W/runs/cam2/scaler.npz"
    step cache_valid python docker/train_cached.py render "$W/data" "$W/valid.txt" image_02 "$W/pools/image_02_valid.npz" 1 "$W/valid_cache"
    step cache_train python docker/train_cached.py render "$W/data" "$W/train.txt" image_02 "$W/pools/image_02_train.npz" 8 "$W/train_cache"
    step train_long python -u docker/train_cached.py train "$W/train_cache" "$W/valid_cache" "$W/runs/cam2/scaler.npz" "$W/runs/cam2_long" 6800 400
    step evaluate_long python docker/evaluate.py "$W/data" "$W/test.txt" "$W/pools" "$W/results/long.csv" "cam2=$net"
    python docker/analyze.py "$W/results/long.csv" "$W/results/baselines.csv"
    step diagnostics python docker/diagnostics.py "$W/data" "$W/test.txt" "$W/pools" "$W/results/long.csv" "$W/results/diagnostics_long.csv" "cam2=$net"
    python docker/pack_network.py "$W/runs/cam2_long/best" "$W/runs/cam2/scaler.npz" "$W/results/network_cam2.npz"
}

for stage in $STAGES; do
    "stage_$stage"
done
echo "FULL RUN DONE"
