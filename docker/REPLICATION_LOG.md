---
venue: ICRA
year: 2020
repo: ethz-asl__camera_miscalib_detection
url: https://github.com/ethz-asl/camera_miscalib_detection
commit: d435d62
paper: "Learning Camera Miscalibration Detection"
languages: Python (TensorFlow 1)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/ (Dockerfile.train, run_demo.sh, demo.py, full_run.sh, fetch_kitti.py, select_frames.py, pool.py, train_pool.py, train_cached.py, evaluate.py, baselines.py, diagnostics.py, analyze.py, check_calibrations.py, pack_network.py)
base_image: "python:3.7-slim-bullseye (demo), python:3.8-slim-bullseye (training)"
gpu_required: "optional"
data: "downloaded (single frames of KITTI raw through HTTP ranges: 45 MB for the demo, 9 GB for training and evaluation)"
demo: "the repository's sampler and miscalibration measure on 40 KITTI images; with a trained network, also its predictions for these images"
run_command: "docker/run_demo.sh [<network.npz>]"
result: partial
result_detail: "Planned trainings (2,640 updates, camera 2 and 3) were too short: constant predictions, test MAE 0.573 and 0.654 (paper 0.084 and 0.068). A longer run decided afterwards (camera 2, one seed, 6,800 updates) learned: MAE 0.153 on unseen days (constant 0.574, best simple baseline 0.351), still 1.8 times the paper's error. The paper's calibration differences between days were not reproduced"
fixes: "NVIDIA TensorFlow 1.15 for a current GPU; calibrations drawn ahead of time with the same sampler; smaller buffers and batches; input scaler saved; evaluation written from scratch (none is released); images cached on disk for the longer run"
image_size: 0.9 GB (training image 5.7 GB)
build_minutes: 15
work_minutes: 560
date: "2026-12-26"
---

## Summary

The paper trains a network to tell from a single image how badly the camera is calibrated. The measure is the APPD: the mean
displacement of the pixels, in % of the image diagonal. Neither trained networks nor an evaluation script are released, so
everything was trained and evaluated here, on KITTI.

- **The planned trainings failed.** The schedule fixed in advance was too short: training stopped after 2,640 updates, while the network was still giving
  the same answer for every image. All checks on the networks that mean something fail for these runs.
- **A longer training worked.** It was decided after seeing the failure, for camera 2 only and with one seed. The loss dropped after
  about 2,500 updates. On days never used for training the mean error is 0.153, against 0.574 for a constant prediction.
- **The paper's accuracy was not reached:** its error for this case is 0.0837. The longer run used about a fifth of the images
  of the default schedule and had not clearly converged.
- **One number in the text of the paper could not be reproduced:** the difference between the calibrations of the days (up to 0.93 and 2.37
  in the paper, 0.19 and 0.48 here).

This log does not show that the method fails, nor that it reaches the paper's accuracy.

## Repository

- `train.py`, `dataset.py` (sampling and rectification), `generator.py` (batches), `model.py` (network).
- `utils/KITTI index/`: calibration of every recording. The sampler is the authors' package `carnivalmirror` 0.6.2.
- The README announces a 3-clause BSD licence, but the LICENSE file is missing.
- The nuScenes experiment (Fig. 6) was not attempted: the data need an account.

## Steps

1. **Criterion** written on 2026-12-26 at 11:39, before anything was computed: checks C1 to C8 below. Five dated addenda;
   the last three were written after the main results and change no check.
2. **Checks without training** (C1, C2).
3. **Data.** 2617 training and 704 validation frames of 2011-09-26 (every 3rd and every 12th frame of the drives that
   `index-samecalib-evenodd.csv` marks `train` and `valid`), and 1000 random frames of the four other days, for both cameras.
4. **Speed.** The repository's sampler rejects most draws and soon needs more than half a second per image. 10,000 calibrations per camera were
   drawn beforehand with the same sampler, restarted every 400 draws, which makes APPD above 2 rarer.
5. **Main training.** `train.py` unchanged, 24 epochs of 2617 images per camera, seed 0, batch 24 (32 did not fit in 16 GB). The defaults are
   100 epochs, batch 32, all frames: about 24,500 updates.
6. **Checkpoints** are the ones `train.py` keeps, with the lowest validation loss: epoch 9 for camera 2, epoch 7 for camera 3. Only training-day images are used for this.
7. **Both networks were constant.** Two checks found no fault in the setup. Images and labels taken from the batches
   belong together (a simple regression predicts the labels with correlation 0.83), and the network can learn 192
   fixed images by heart (correlation 0.97).
8. **Longer training**, camera 2: new start, same network, loss, optimiser, batch size and frames, 6,800 updates (163,000 images) from 20,936 images
   rendered beforehand. The kept checkpoint is the last one. Camera 3 was not trained for longer, because of the limit of 4 GPU-hours.

Hardware: RTX 3080 Laptop (16 GB), 3 CPU cores. The GPU containers were active for about 3.4 hours, plus 2.8 hours of pauses to limit the temperature.

## Result

### Checks fixed in advance (main trainings)

| Check | Limit | Result | Verdict |
|---|---|---|---|
| C1 APPD between training and test days | 0.02 | 0 of 4 limits agree | **fail** |
| C2 Effect of each parameter (Fig. 5) | order as in the paper | as in the paper | pass |
| C3 Six errors of Fig. 4 | 20 % | 1 of 6, by coincidence | **fail** |
| C4 Works on unseen days | below half of the constant's error, correlation 0.9 | same error as a constant, correlation 0 | **fail** |
| C5 Comparisons between cameras and references | all as in the paper | 2 of 5 | **fail** |
| C6 Bias at small and large APPD | too high, too low | yes, but any constant does this | pass, without meaning |
| C7 Better than simple baselines | 20 % lower error | worse than all three | **fail** |
| C8 Detects APPD 0.5 to 1.0 (AUC) | 0.9 | 0.52 and 0.52 | **fail** |

### Error on unseen days (Fig. 4)

Mean absolute error in APPD. "Same": the reference is the calibration of the training day. "True": the calibration of the day itself.
The paper does not say which one it uses across cameras; "same" is assumed.

| Network, images, reference | Paper | Main training | Longer training (post hoc) |
|---|---|---|---|
| camera 2, camera 2, same | 0.0837 | 0.573 | **0.153** (0.143 to 0.165) |
| camera 2, camera 2, true | 0.0957 | 0.539 | **0.176** (0.166 to 0.185) |
| camera 2, camera 3, same | 0.1242 | 0.647 | **0.336** (0.293 to 0.381) |
| camera 2, camera 3, true | - | 0.790 | 0.435 (0.374 to 0.474) |
| camera 3, camera 3, same | 0.0684 | 0.654 | not run |
| camera 3, camera 3, true | 0.2559 | 0.798 | not run |
| camera 3, camera 2, same | 0.4890 | 0.574 | not run |

In brackets: 95 % interval, drawing whole recordings. It does not cover the variation between trainings.

About 2 % of the sampled calibrations of camera 3 have an APPD above 5; Fig. 4 stops below 3. Without them the error from camera 2 to
camera 3 ("same") is 0.260.

### The longer training (all post hoc)

It would have met C6, C7, C8 and the camera 2 part of C4, and the comparison "same" below "true" of C5. It would not have met C3.
The rest of C4 and C5 needs a camera 3 network.

| Camera 2, same | Mean error |
|---|---|
| Constant prediction | 0.574 |
| Regression on a 48 x 18 pixel image | 0.514 |
| Regression on the image border | 0.387 |
| Regression on the frequency spectrum | 0.351 |
| Longer training | 0.153 |
| Paper | 0.084 |

The regressions were trained on 5,234 images, the network on 20,936, so part of the gap may come from the amount of data.

- **Correlation** with the true APPD (Spearman): 0.967 (same), 0.949 (true), 0.882 on camera 3.
- **Bias.** Too high by 0.09 for APPD below 0.25, too low by 0.32 between 2.5 and 2.75. The paper reports the same tendency.
- **Detection.** AUC of correctly rectified images against miscalibrated ones:

| APPD | 0 to 0.25 | 0.25 to 0.5 | 0.5 to 1 | 1 to 1.5 | above 1.5 |
|---|---|---|---|---|---|
| Longer training | 0.890 | 0.970 | 0.999 | 1.000 | 1.000 |
| Spectrum regression | 0.440 | 0.572 | 0.649 | 0.863 | 0.978 |

### What the network may be looking at

The frequency spectrum knows nothing about where things are in the image, yet it predicts the APPD better than a constant, and better than the main networks. So
the way the images are made (crop, enlarge, interpolate) leaves traces that depend on the APPD. This does not show that
the network uses them. Tests with the longer-trained network on camera 2 (334 images, except the last test):

- **Blur.** The raw image was blurred slightly (sigma 1.5 pixels) before rectification, which keeps the geometry. The error doubles, from 0.156 to
  0.325, and correctly rectified images are now predicted as 1.61 instead of 0.19. The network depends on fine detail. It never saw blurred images in training.
- **Changed lens.** This is the case the paper is meant for: the camera changes and the rectification stays the same, simulated by warping the raw image. The network
  notices the change (AUC 0.999 for a displacement of 0.5 to 1), but its prediction is not related to the size of the
  displacement (correlation -0.03). The paper itself says that the two situations are not equivalent (Section IV-D).
- **Control.** Shifting the raw image by half a pixel, which hardly changes the geometry, raises the prediction from 0.19 to 0.25 (100 images). Extra
  interpolation alone therefore has an effect, but a much smaller one than the changed lens (1.67).
- **Input scaling.** Smoothing the stored mean image, a change of 0.4 grey levels on average, moved predictions by up to 0.7.

### Differences between the days (C1)

| APPD to the training day, smallest and largest | Paper | Here |
|---|---|---|
| Camera 2 | 0.12, 0.93 | 0.06, 0.19 |
| Camera 3 | 0.78, 2.37 | 0.14, 0.48 |

KITTI's unrounded calibration files give nearly the same as the index files (0.09, 0.21 and 0.16, 0.44). Uncropped images, other normalisations
or swapped parameters do not give the paper's four values either. The curves of Fig. 5 do agree, so the measure itself seems to be the same. Is another definition
behind these numbers? Not known.

### Code and paper

- The paper keeps 1 % of the training images correctly rectified. The code has no such step (`dataset.py:217-229`), and none of the 20,000 sampled calibrations has APPD 0.
- `train.py:37` keeps the input scaler only in memory, so a saved network cannot be used later.
- The default buffers (`generator.py:27`) hold 64 batches as 64 bit numbers, about 35 GB.
- `-checkpoints` has no type (`train.py:22`), so a value given on the command line stays text.
- Asking for more samples than there are images ends in `IndexError` (`dataset.py:75`).

### Demo

`docker/run_demo.sh` with the longer-trained network, on the CPU:

```
[demo] 40 miscalibrated images, APPD 0.16 to 1.89
[demo] MAE 0.102 (constant prediction 0.348), correlation 0.953
[demo] correctly rectified images: predicted 0.19 +- 0.04; ROC AUC against APPD >= 0.5: 1.000
[demo] RESULT: PASS
```

Without a network file the demo only checks the sampler and the effect of the parameters, and also ends with PASS.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ethz-asl__camera_miscalib_detection.git
cd ethz-asl__camera_miscalib_detection
docker/run_demo.sh                       # CPU, 10 to 20 minutes the first time
```

Training and evaluation (NVIDIA GPU with 16 GB, 20 GB of RAM, 60 GB of disk). `<work>` is an empty folder that user 1000 can write to:

```
docker build -f docker/Dockerfile.train -t osrr/ethz-asl__camera_miscalib_detection:train .
docker run --rm --gpus all --memory 20g -v <work>:/work osrr/ethz-asl__camera_miscalib_detection:train docker/full_run.sh /work
docker/run_demo.sh <work>/results/network_cam2.npz
```

The stages `data`, `main` and `long` can be run one by one, and finished steps are skipped. On this laptop they took about 2, 4 and 3 hours. The checks of C1 and C2:
`docker run --rm osrr/ethz-asl__camera_miscalib_detection:train python docker/check_calibrations.py`.

`full_run.sh` was put together afterwards from the commands that were used. It was tested with the long steps marked as done, not from start to end.

## Limitations / notes

- The longer training is one seed of one camera, chosen after the failure of the planned runs. How much results vary between seeds is not known.
- Training frames, updates and batch size are below the defaults, and the authors' exact schedule is not stated in the paper.
- Batches are filled by several threads, so a training is not repeatable bit by bit. The sampled calibrations and the frame lists are.
- The packed network (9 MB) is not in the repository; it has to be trained with `full_run.sh`.
- KITTI images are under CC BY-NC-SA 3.0; the demo image contains 40 of them.
