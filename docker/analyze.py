#!/usr/bin/env python3
"""Tables for the paper's Fig. 4 from the output of evaluate.py and baselines.py.

  analyze.py <networks.csv> <baselines.csv>

Works with one network too (columns cam2, cam3 or both).
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

NETWORK = {'image_02': 'cam2', 'image_03': 'cam3'}
PAPER = [('cam2', 'image_02', 'same', .0837), ('cam2', 'image_02', 'true', .0957), ('cam3', 'image_03', 'same', .0684),
         ('cam3', 'image_03', 'true', .2559), ('cam2', 'image_03', 'same', .1242), ('cam3', 'image_02', 'same', .4890),
         ('cam2', 'image_03', 'true', None), ('cam3', 'image_02', 'true', None)]


def interval(error, drives):
    """95 % bootstrap interval of the mean, drawing whole drives (neighbouring frames are alike)."""
    groups = [g.values for _, g in error.groupby(drives)]
    rng = np.random.RandomState(0)
    means = [np.concatenate([groups[k] for k in rng.randint(0, len(groups), len(groups))]).mean() for _ in range(2000)]
    return np.percentile(means, [2.5, 97.5])


def main():
    net, base = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
    net['day'], net['drive'] = net.frame.str[:10], net.frame.str.split('/').str[1]
    mae = {}
    settings = [p for p in PAPER if p[0] in net]
    own = {c: n for c, n in NETWORK.items() if n in net}
    print('network camera reference  MAE [95 %]  paper  bias  Spearman  balanced MAE  MAE per day 28/29/30/03')
    for name, camera, kind, paper in settings:
        d = net[(net.camera == camera) & (net.set == kind)]
        error = (d[name] - d.appd).abs()
        mae[name, camera, kind] = error.mean()
        bins = (d.appd // .25).astype(int)
        low, high = interval(error, d.drive)
        print('%s %s %s  %.4f [%.4f, %.4f]  %s  %+.4f  %.3f  %.4f  %s' % (
            name, camera, kind, error.mean(), low, high, paper, (d[name] - d.appd).mean(), spearmanr(d[name], d.appd)[0],
            error.groupby(bins).mean().mean(), ' '.join('%.3f' % v for v in error.groupby(d.day).mean())))
    print('\nPrediction per 0.25 wide bin of the true APPD: images, mean error, standard deviation')
    for name, camera, kind, _ in settings:
        d = net[(net.camera == camera) & (net.set == kind)]
        error = d[name] - d.appd
        print(name, camera, kind, ' | '.join('%.2f: %d %+.2f %.2f' % (b * .25, len(g), g.mean(), g.std())
                                             for b, g in error.groupby((d.appd // .25).astype(int))))
    print('\nBaselines, "same" sets: MAE')
    for camera, name in own.items():
        d = base[(base.camera == camera) & (base.set == 'same')]
        print(camera, 'network %.4f' % mae[name, camera, 'same'],
              ' '.join('%s %.4f' % (k, (d[k] - d.appd).abs().mean()) for k in ('mean', 'median', 'lowres', 'border', 'spectrum')))
    print('\nDetection: ROC AUC of images with APPD 0 against images in a range of APPD')
    levels = [(0, .25), (.25, .5), (.5, 1), (1, 1.5), (1.5, 9)]
    for camera, name in own.items():
        for kind in ('same', 'true'):
            for table, column in ((net, name), (base, 'lowres'), (base, 'border'), (base, 'spectrum')):
                zero = table[(table.camera == camera) & (table.set == kind + '0')][column]
                d = table[(table.camera == camera) & (table.set == kind)]
                if len(d) == 0:
                    continue
                values = []
                for a, b in levels:
                    bad = d[(d.appd >= a) & (d.appd < b)][column]
                    values.append('%.1f-%.1f: %.3f (%d)' % (a, b, roc_auc_score([0] * len(zero) + [1] * len(bad),
                                                                                np.r_[zero, bad]), len(bad)))
                print(camera, kind, column, 'prediction at 0: %.3f +- %.3f;' % (zero.mean(), zero.std()), ', '.join(values))


if __name__ == '__main__':
    main()
