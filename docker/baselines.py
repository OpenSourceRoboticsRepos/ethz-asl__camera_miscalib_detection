#!/usr/bin/env python3
"""Simple regressions that see only one part of the information in a rectified image.

  lowres    grey image of 48 x 18 pixels: layout of the scene, no fine detail
  border    the outer 16 pixels only, averaged
  spectrum  energy per spatial frequency band: sharpness and resampling traces, no positions

  baselines.py <data> <train.txt> <valid.txt> <frames.txt> <pools> <out.csv>

Trained like the networks (same frames, same calibrations), with ridge regression and gradient
boosting; the better one on the validation drives is kept. Evaluated on the "same" and "same0" sets
of evaluate.py.
"""
import multiprocessing
import os
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import calibration, jobs, label, render

PASSES = 2        # times the training frames are used, each time with new calibrations
KINDS = ('lowres', 'border', 'spectrum')


def features(image):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    strips = [grey[:16], grey[-16:], grey[:, :16].T, grey[:, -16:].T]
    border = [cv2.resize(s, (max(8, s.shape[1] // 16), 4), interpolation=cv2.INTER_AREA).ravel() for s in strips]
    window = np.outer(np.hanning(512), np.hanning(1392)).astype(np.float32)
    power = np.abs(np.fft.rfft2((grey - grey.mean()) * window)) ** 2
    power = power[:256] + power[:255:-1]                       # rows: |vertical frequency|
    bands = power[:, :696].reshape(16, 16, 24, 29).mean(axis=(1, 3))
    return {'lowres': cv2.resize(grey, (48, 18), interpolation=cv2.INTER_AREA).ravel(),
            'border': np.concatenate(border), 'spectrum': np.log(bands + 1e-3).ravel()}


def work(job):
    path, params, reference = job
    cv2.setNumThreads(1)
    calib = calibration(params)
    image = render(cv2.imread(path, cv2.IMREAD_COLOR), calib)
    return label(calib, calibration(reference)), features(image)


def path_of(data, frame, camera):
    folder, _, name = frame.rpartition('/')
    return os.path.join(data, folder, camera, 'data', name)


def table(results):
    return np.array([r[0] for r in results]), {k: np.array([r[1][k] for r in results]) for k in KINDS}


def main():
    data, train_file, valid_file, test_file, pools, out = sys.argv[1:]
    train, valid, test = (open(p).read().split() for p in (train_file, valid_file, test_file))
    rows = []
    with multiprocessing.Pool(3) as pool:
        for camera in ('image_02', 'image_03'):
            sets = []
            for frames, role in ((train * PASSES, 'train'), (valid, 'valid')):
                stored = np.load(os.path.join(pools, '%s_%s.npz' % (camera, role)))
                sets.append(table(pool.map(work, [(path_of(data, f, camera), stored['params'][i], stored['reference'])
                                                  for i, f in enumerate(frames)], chunksize=16)))
            wanted, todo = [], []
            for kind, frame, calib, reference in jobs(test, pools, camera):
                if kind.startswith('same'):
                    wanted.append((kind, frame))
                    todo.append([list(c.get_K(512)[[0, 1, 0, 1], [0, 1, 2, 2]]) + list(c.get_D()) for c in (calib, reference)])
            truth, x_test = table(pool.map(work, [(path_of(data, f, camera), c, r)
                                                  for (_, f), (c, r) in zip(wanted, todo)], chunksize=16))
            (y, x), (y_valid, x_valid) = sets
            result = pd.DataFrame({'camera': camera, 'set': [w[0] for w in wanted], 'frame': [w[1] for w in wanted], 'appd': truth})
            result['mean'], result['median'] = y.mean(), np.median(y)
            for kind in KINDS:
                best = None
                for name, model in (('ridge', make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 6, 13)))),
                                    ('boosting', HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0))):
                    model.fit(x[kind], y)
                    error = np.abs(model.predict(x_valid[kind]) - y_valid).mean()
                    print('%s %s %s: validation MAE %.4f' % (camera, kind, name, error), flush=True)
                    if best is None or error < best[0]:
                        best = error, model
                result[kind] = best[1].predict(x_test[kind])
            rows.append(result)
    pd.concat(rows).to_csv(out, index=False)
    print('BASELINES DONE', flush=True)


if __name__ == '__main__':
    main()
