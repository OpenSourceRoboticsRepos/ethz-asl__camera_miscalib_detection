#!/usr/bin/env python3
"""Demo: sample miscalibrations of KITTI's camera 2, and predict them with a trained network if there is one.

1. The APPD metric: the effect of each parameter (the paper's Fig. 5).
2. The repository's sampler: 40 random miscalibrations, applied to 40 images of the four test days.
3. Only with a network ($NETWORK, a file of pack_network.py): prediction for these images, and for the
   same images rectified correctly.
"""
import os

import cv2
import numpy as np

from pool import FastCalibration, HEIGHT, WIDTH, index_row, own_sampler

HERE = os.path.dirname(os.path.abspath(__file__))


def appd(calib, reference):
    return 100 * calib.appd(reference=reference, width=WIDTH, height=HEIGHT, normalized=True)


def main():
    np.random.seed(0)
    cv2.setNumThreads(3)
    checks = []
    row = index_row(os.path.join(HERE, '..', 'utils', 'KITTI index', 'index-samecalib.csv'), 'image_02')
    sampler = own_sampler(row)
    reference = sampler.reference
    base = np.array(list(reference.get_K(HEIGHT)[[0, 1, 0, 1], [0, 1, 2, 2]]) + list(reference.get_D()))
    effect = {}
    for i, name, factor in ((0, 'fx', 1.2), (1, 'fy', 1.2), (2, 'cx', 1.05), (3, 'cy', 1.05)):
        changed = base.copy()
        changed[i] *= factor
        effect[name] = appd(FastCalibration(K=changed[:4], D=changed[4:], width=WIDTH, height=HEIGHT), reference)
        print('[demo] %s x %.2f: APPD %.3f' % (name, factor, effect[name]))
    checks.append(('Fig. 5: fx matters more than fy, cx more than cy', effect['fx'] > effect['fy'] and effect['cx'] > effect['cy']))

    with open(os.path.join(HERE, 'demo_frames.txt')) as f:
        frames = f.read().split()
    calibs = [sampler.next() for _ in frames]
    truth = np.array([appd(c, reference) for c in calibs])
    raw = [cv2.imread(os.path.join(os.environ.get('KITTI', '/opt/kitti'), name), cv2.IMREAD_COLOR) for name in frames]
    wrong, right = ([c.rectify(image, result_width=WIDTH, result_height=HEIGHT, mode='preserving') for c, image in zip(cs, raw)]
                    for cs in (calibs, [reference] * len(raw)))
    print('[demo] %d miscalibrated images, APPD %.2f to %.2f' % (len(wrong), truth.min(), truth.max()))
    checks.append(('sampler covers small and large APPD', truth.min() < .5 and truth.max() > 1.5))

    network = os.environ.get('NETWORK', os.path.join(HERE, 'network_cam2.npz'))
    if os.path.exists(network):
        from evaluate import Network
        net = Network(network)
        p, zero = (np.concatenate([net.predict(images[i:i + 8]) for i in range(0, len(images), 8)]) for images in (wrong, right))
        error, constant = np.abs(p - truth).mean(), np.abs(truth - np.median(truth)).mean()
        clear = p[truth >= .5]
        auc = np.mean([(clear > z).mean() for z in zero])
        for name, t, v in list(zip(frames, truth, p))[::5]:
            print('[demo] %s  true %.2f  predicted %.2f' % (name.split('/')[1], t, v))
        print('[demo] MAE %.3f (constant prediction %.3f), correlation %.3f' % (error, constant, np.corrcoef(p, truth)[0, 1]))
        print('[demo] correctly rectified images: predicted %.2f +- %.2f; ROC AUC against APPD >= 0.5: %.3f' % (zero.mean(), zero.std(), auc))
        checks += [('MAE below half of a constant prediction', error < constant / 2), ('AUC at least 0.9', auc >= .9)]
    else:
        print('[demo] no trained network given: prediction skipped (see docker/run_demo.sh)')
    for text, ok in checks:
        print('[demo] %s: %s' % (text, 'ok' if ok else 'FAILED'))
    passed = all(ok for _, ok in checks)
    print('[demo] RESULT: %s' % ('PASS' if passed else 'FAIL'))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
