#!/usr/bin/env python3
"""Evaluate trained networks on days that were not used for training (the paper's Fig. 4).

  evaluate.py <data> <frames.txt> <pools> <out.csv> name=<model dir>:<scaler.npz> [name=...]
  (or name=<file of pack_network.py>)

frames.txt names one frame per line, as <day>/<drive>_extract/<file>.png; both cameras are evaluated on
the same frames. For each camera there are four image sets:
  same / true          random calibration around the training day's / the recording day's calibration
  same0 / true0        rectified with that reference itself (true APPD 0)
Every network sees the same images. The calibrations come from pool.py files
<pools>/<camera>_<day>_test.npz. The output has one row per image and one column per network.
"""
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from model import init_model
from pool import HEIGHT, PARAMS, WIDTH, FastCalibration

TRAIN_DAY = '2011_09_26'
BATCH = 16


class Network:
    """A checkpoint of train.py (model directory) and its scaler, or one file of pack_network.py."""

    def __init__(self, model, scaler=None):
        shape = (HEIGHT, WIDTH, 3)
        if scaler:
            stored = np.load(scaler)
            self.mean, self.scale = (stored[k].astype(np.float32).reshape(shape) for k in ('mean', 'scale'))
        else:
            stored = np.load(model)
            self.mean, self.scale = (stored['scaler_' + k].reshape(shape) / np.float32(4) for k in ('mean', 'scale'))
        self.graph = tf.Graph()
        with self.graph.as_default():
            init_model(shape)
            config = tf.ConfigProto(intra_op_parallelism_threads=3, inter_op_parallelism_threads=1)
            config.gpu_options.allow_growth = True
            self.session = tf.Session(config=config)
            weights = tf.trainable_variables()
            if model.endswith('.npz'):
                values = np.load(model)
                for v in weights:
                    v.load(values[v.op.name].astype(np.float32), self.session)
            else:
                self.checkpoint = tf.train.latest_checkpoint(model)
                tf.train.Saver(weights).restore(self.session, self.checkpoint)
        # init_model() does not name the output: it is the input of the loss
        self.output = self.graph.get_tensor_by_name('output/MatMul:0')

    def predict(self, images):
        batch = (np.asarray(images, np.float32) - self.mean) / self.scale
        return self.session.run(self.output, {'input_image:0': batch})[:, 0]


def calibration(p):
    return FastCalibration(K=p[:4], D=p[4:], width=WIDTH, height=HEIGHT)


def render(image, calib):
    """The rectification of Dataset.get_outputs()."""
    return calib.rectify(image, result_width=WIDTH, result_height=HEIGHT, mode='preserving')


def label(calib, reference):
    return 100 * calib.appd(reference=reference, width=WIDTH, height=HEIGHT, normalized=True)


def jobs(frames, pools, camera):
    """Yield (set, frame, calibration, reference); the assignment depends only on the order of the frames."""
    same = np.load(os.path.join(pools, '%s_%s_test.npz' % (camera, TRAIN_DAY)))
    same_reference = calibration(same['reference'])
    pool, reference, used = {}, {}, {}
    for i, frame in enumerate(frames):
        day = frame.split('/')[0]
        if day not in pool:
            stored = np.load(os.path.join(pools, '%s_%s_test.npz' % (camera, day)))
            pool[day], reference[day], used[day] = stored['params'], calibration(stored['reference']), 0
        yield 'same', frame, calibration(same['params'][i]), same_reference
        yield 'true', frame, calibration(pool[day][used[day]]), reference[day]
        yield 'same0', frame, same_reference, same_reference
        yield 'true0', frame, reference[day], reference[day]
        used[day] += 1


def main():
    data, frames_file, pools, out = sys.argv[1:5]
    cv2.setNumThreads(3)
    networks = {}
    for item in sys.argv[5:]:
        name, _, files = item.partition('=')
        networks[name] = Network(*files.split(':'))
        print(name, getattr(networks[name], 'checkpoint', files), flush=True)
    with open(frames_file) as f:
        frames = f.read().split()
    rows, start = [], time.time()
    for camera in ('image_02', 'image_03'):
        images, pending, last, raw = [], [], None, None

        def flush():
            for name, net in networks.items():
                for row, value in zip(pending, net.predict(images)):
                    row[name] = value
            rows.extend(pending)
            del images[:], pending[:]

        for kind, frame, calib, reference in jobs(frames, pools, camera):
            if frame != last:
                folder, _, file_name = frame.rpartition('/')
                raw = cv2.imread(os.path.join(data, folder, camera, 'data', file_name), cv2.IMREAD_COLOR)
                last = frame
            images.append(render(raw, calib))
            row = {'camera': camera, 'set': kind, 'frame': frame, 'appd': label(calib, reference)}
            row.update(zip(PARAMS, list(calib.get_K(HEIGHT)[[0, 1, 0, 1], [0, 1, 2, 2]]) + list(calib.get_D())))
            pending.append(row)
            if len(images) == BATCH:
                flush()
        if images:
            flush()
        print('%s done, %.0f s' % (camera, time.time() - start), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print('EVALUATION DONE %d images' % len(rows), flush=True)


if __name__ == '__main__':
    main()
