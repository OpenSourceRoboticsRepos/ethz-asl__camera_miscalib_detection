#!/usr/bin/env python3
"""Run the unmodified train.py with calibrations from pool.py, a seed and a saved scaler.

  POOL_TRAIN=<npz> POOL_VALID=<npz> SCALER=<npz> [SEED=0] [SCALER_EPOCHS=256] \
      python docker/train_pool.py <arguments of train.py>

train.py keeps the input scaler only in memory, so a saved network cannot be used later.
Here the scaler is written to SCALER. If the file exists it is read instead of being computed.
"""
import os
import runpy
import sys

import cv2
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler

import dataset
from pool import ReplaySampler, reference_calibration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
SEED = int(os.environ.get('SEED', 0))
POOLS = [os.environ['POOL_TRAIN'], os.environ['POOL_VALID']]    # train.py builds the two datasets in this order


def initialize_samplers(self):
    pool = np.load(POOLS.pop(0))
    if len(self.cal_groups) != 1:
        raise SystemExit('one calibration expected')
    self.samplers = {}
    for group, row in self.cal_groups.items():
        reference = reference_calibration(row.iloc[0])
        if not np.allclose(pool['reference'], list(reference.get_K(512)[[0, 1, 0, 1], [0, 1, 2, 2]]) + list(reference.get_D())):
            raise SystemExit('the pool belongs to another calibration')
        self.samplers[group] = ReplaySampler(reference, pool['params'])


def train_scaler(self, remove_mean=False, remove_std=False, scaler_batch_size=32):
    path = os.environ['SCALER']
    if os.path.exists(path):
        self.scaler = StandardScaler(with_mean=remove_mean, with_std=remove_std)
        stored = np.load(path)
        self.scaler.mean_, self.scaler.scale_ = (stored[k].astype(np.float64) for k in ('mean', 'scale'))
        self.scaler.var_, self.scaler.n_samples_seen_ = self.scaler.scale_ ** 2, int(stored['n'])
        self.use_scaler = True
        return
    original_train_scaler(self, remove_mean, remove_std, scaler_batch_size, int(os.environ.get('SCALER_EPOCHS', 256)))
    np.savez(path, mean=self.scaler.mean_.astype(np.float32), scale=self.scaler.scale_.astype(np.float32),
             n=self.scaler.n_samples_seen_)


def reset_default_graph():
    original_reset()
    tf.set_random_seed(SEED)


def minimize(self, loss, name=None, **kwargs):
    # NVIDIA's TensorFlow does not give the training operation the plain name that train.py looks for
    return tf.group(original_minimize(self, loss, **kwargs), name=name + '/')


original_train_scaler = dataset.Dataset.train_scaler
original_minimize = tf.train.AdamOptimizer.minimize
original_reset = tf.reset_default_graph
dataset.Dataset.train_scaler = train_scaler
dataset.Dataset.initialize_samplers = initialize_samplers
tf.reset_default_graph = reset_default_graph
tf.train.AdamOptimizer.minimize = minimize
cv2.setNumThreads(int(os.environ.get('CV_THREADS', 3)))
np.random.seed(SEED)
sys.argv[0] = 'train.py'
runpy.run_path(os.path.join(ROOT, 'train.py'), run_name='__main__')
