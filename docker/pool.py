#!/usr/bin/env python3
"""Miscalibration samples drawn ahead of time with the repository's own sampler.

Dataset.initialize_samplers() (dataset.py) draws random calibrations until their APPD is about
uniformly distributed. It rejects most draws, so it is far slower than the network. This script
runs exactly that sampler, with the same ranges, and stores the accepted parameters. ReplaySampler
returns them one by one, and Dataset then computes maps, images and labels as usual.

The sampler gets slower and slower while it waits for the rare high APPD values, so it is started
anew every 400 samples. The distribution is therefore less uniform above an APPD of about 2.

  pool.py <index.csv> <selector> <n samples> <seed> <jobs> <out.npz>
"""
import multiprocessing
import sys
import time

import carnivalmirror as cm
import cv2
import numpy as np
import pandas as pd

from dataset import Dataset

PARAMS = ('fx', 'fy', 'cx', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3')
WIDTH, HEIGHT = 1392, 512
CHUNK = 400


class FastCalibration(cm.Calibration):
    """cm.Calibration that keeps its last cropped maps: same values, computed once instead of twice."""

    def undistortion_maps_preserving(self, *args, **kwargs):
        key = (args, tuple(sorted((k, v) for k, v in kwargs.items() if v is not None)))
        if getattr(self, '_key', None) != key:
            self._maps = super().undistortion_maps_preserving(*args, **kwargs)
            self._key = key
        return self._maps


class ReplaySampler:
    """Stands in for ParallelBufferedSampler: next() returns the stored calibrations in order."""

    def __init__(self, reference, params, start=0):
        self.reference, self.params, self.i = reference, params, start

    def next(self):
        p = self.params[self.i % len(self.params)]
        self.i += 1
        return FastCalibration(K=p[:4], D=p[4:], width=WIDTH, height=HEIGHT)

    def stop(self):
        pass


def reference_calibration(row):
    return FastCalibration(K=[row['fx'], row['fy'], row['cx'], row['cy']],
                           D=[row['k1'], row['k2'], row['p1'], row['p2'], row['k3']],
                           width=row['width'], height=row['height'])


def index_row(index_csv, selector):
    """The calibration of the folders that match the selector (it has to be a single one)."""
    folders = pd.read_csv(index_csv)
    folders = folders[[Dataset.apply_selector(None, tags, selector) for tags in folders['tags']]]
    columns = ['width', 'height', 'fx', 'cx', 'fy', 'cy', 'k1', 'k2', 'p1', 'p2', 'k3']
    unique = folders[columns].drop_duplicates()
    if len(unique) != 1:
        raise SystemExit('%s selects %d calibrations' % (selector, len(unique)))
    return unique


def own_sampler(row):
    """The UniformAPPDSampler that Dataset.initialize_samplers() builds, without background processes."""
    data = Dataset.__new__(Dataset)
    data.n_jobs, data.resolution_reduction_factor, data.cal_groups = 1, 1, {0: row}
    parallel, calibration = cm.ParallelBufferedSampler, cm.Calibration
    cm.ParallelBufferedSampler = lambda sampler, buffer_size, n_jobs: sampler
    cm.Calibration = FastCalibration                 # the reference: its maps are needed for every draw
    try:
        data.initialize_samplers()
    finally:
        cm.ParallelBufferedSampler, cm.Calibration = parallel, calibration
    return data.samplers[0]


def worker(job):
    row, count, seed = job
    np.random.seed(seed)
    cv2.setNumThreads(1)
    sampler = own_sampler(row)
    params, appd = [], []
    for _ in range(count):
        c = sampler.next()
        k = c.get_K(height=HEIGHT)
        params.append([k[0, 0], k[1, 1], k[0, 2], k[1, 2]] + list(c.get_D()))
        appd.append(100 * c.appd(sampler.reference, width=WIDTH, height=HEIGHT, normalized=True))
    return np.array(params), np.array(appd), 100 * np.array(sampler.APPDrange)


def main():
    index_csv, selector, count, seed, jobs, out = sys.argv[1:]
    count, seed, jobs = int(count), int(seed), int(jobs)
    row = index_row(index_csv, selector)
    start = time.time()
    chunks = max(1, round(count / CHUNK))
    share = -(-count // chunks)
    with multiprocessing.Pool(jobs) as pool:
        parts = pool.map(worker, [(row, share, seed * 1000 + j) for j in range(chunks)], chunksize=1)
    params, appd = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    order = np.random.RandomState(seed).permutation(len(appd))[:count]
    np.savez(out, params=params[order], appd=appd[order], reference=row[list(PARAMS)].values[0].astype(float))
    print('%s: %d samples in %.0f s, APPD %.3f to %.3f, mean %.3f, histogram (0.25) %s, upper limits of the sampler %.2f to %.2f' % (
        selector, len(order), time.time() - start, appd.min(), appd.max(), appd.mean(),
        np.histogram(appd, np.arange(0, 4.01, .25))[0].tolist(), min(p[2][1] for p in parts), max(p[2][1] for p in parts)), flush=True)


if __name__ == '__main__':
    main()
