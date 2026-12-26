# CLAUDE.md

Learning Camera Miscalibration Detection (ICRA 2020). A CNN looks at one rectified image and predicts the
APPD: how far, on average, the pixels are from where the correct calibration would put them (in % of the
image diagonal). Training images are made by rectifying raw images with perturbed parameters.

## Layout

- `train.py`: arguments, training loop; keeps the checkpoint with the lowest validation loss.
- `dataset.py`: reads the index file, samples miscalibrations (package `carnivalmirror`), rectifies, scales.
- `generator.py`: batches in background threads. `model.py`: network, loss, Adam 1e-4 (TensorFlow 1).
- `utils/KITTI index/`: calibrations per folder. `index.csv`: each day's own; `index-samecalib.csv`: the
  training day's everywhere; `*-evenodd.csv`: adds the tags `train` and `valid`. Copy them to the data root.

## Things to know

- A selector is a list of tags: `image_02+2011_09_26+train`.
- The loss stays at the level of a constant prediction for more than 2,000 updates before it drops.
- `train.py` does not save the input scaler; a checkpoint is useless without it.
- Default buffers hold 2 x 32 batches of 32 images as float64: about 35 GB. Lower `-buffer_size`.
- The sampler rejects most draws and gets slower with time; `docker/pool.py` draws ahead of time.

## Docker (replication)

- `Dockerfile`, `docker/demo.py`, `docker/run_demo.sh [<network.npz>]`: CPU demo, ends with `[demo] RESULT: PASS|FAIL`.
- `docker/Dockerfile.train`: NVIDIA TensorFlow 1.15 for training on current GPUs.
- `docker/fetch_kitti.py`: single unrectified KITTI frames through HTTP ranges.
- `docker/pool.py`, `train_pool.py` (unmodified `train.py`), `train_cached.py` (faster, longer training).
- `docker/check_calibrations.py`, `evaluate.py`, `baselines.py`, `diagnostics.py`, `analyze.py`: the evaluation.
- `docker/pack_network.py`: checkpoint and scaler in one 9 MB file.
