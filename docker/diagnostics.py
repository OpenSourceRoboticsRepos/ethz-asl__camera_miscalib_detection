#!/usr/bin/env python3
"""What do the networks react to? Own tests, not in the paper.

  diagnostics.py <data> <frames.txt> <pools> <evaluate.py output> <out.csv> name=<model dir>:<scaler.npz> [name=...]

Every third test frame, with the calibration it has in the "same" set of evaluate.py:
  blur, blur0  the raw image is blurred (Gaussian, sigma 1.5 pixels) before it is rectified with the
               perturbed calibration / with the reference: same geometry, no fine detail
  lens         the case the paper is after: the lens has changed and the rectification has not. The raw
               image is warped as if taken with the perturbed parameters, then rectified with the
               reference. All images get the same crop and scale.
"appd" for lens is the mean displacement of the image content, in % of the diagonal.
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from evaluate import BATCH, Network, jobs, label, render
from pool import HEIGHT, WIDTH

STEP = 3
DIAGONAL = np.hypot(WIDTH, HEIGHT)


def lens_map(changed, reference):
    """For every pixel of the simulated raw image, the position in the real raw image."""
    grid = np.stack(np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT)), axis=-1).reshape(-1, 1, 2).astype(np.float32)
    rays = cv2.undistortPoints(grid, changed.get_K(HEIGHT), changed.get_D())
    points = cv2.projectPoints(cv2.convertPointsToHomogeneous(rays), np.zeros(3), np.zeros(3),
                               reference.get_K(HEIGHT), reference.get_D())[0]
    return points.reshape(HEIGHT, WIDTH, 2).astype(np.float32)


def lens_image(raw, changed, reference):
    source = lens_map(changed, reference)
    warped = cv2.remap(raw, source, None, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    map_x, map_y = reference.undistortion_maps_preserving(width=WIDTH, height=HEIGHT, map_width=WIDTH, map_height=HEIGHT)
    seen = cv2.remap(source, map_x, map_y, cv2.INTER_LINEAR)
    shift = np.hypot(seen[..., 0] - map_x, seen[..., 1] - map_y).mean()
    return render(warped, reference), 100 * shift / DIAGONAL


def main():
    data, frames_file, pools, clean_file, out = sys.argv[1:6]
    cv2.setNumThreads(3)
    networks = {}
    for item in sys.argv[6:]:
        name, _, files = item.partition('=')
        networks[name] = Network(*files.split(':'))
    with open(frames_file) as f:
        frames = f.read().split()
    chosen, rows = set(frames[::STEP]), []
    for camera in ('image_02', 'image_03'):
        images, first = [], len(rows)
        for kind, frame, calib, reference in jobs(frames, pools, camera):
            if frame not in chosen or not kind.startswith('same'):
                continue
            folder, _, file_name = frame.rpartition('/')
            raw = cv2.imread(os.path.join(data, folder, camera, 'data', file_name), cv2.IMREAD_COLOR)
            new = [(kind.replace('same', 'blur'), render(cv2.GaussianBlur(raw, (0, 0), 1.5), calib), label(calib, reference))]
            if kind == 'same':
                new.append(('lens',) + lens_image(raw, calib, reference))
            for name, image, value in new:
                rows.append({'camera': camera, 'set': name, 'frame': frame, 'appd': value})
                images.append(image)
            if len(images) >= BATCH or frame == frames[::STEP][-1]:
                for name, net in networks.items():
                    for row, value in zip(rows[-len(images):], net.predict(images)):
                        row[name] = value
                images = []
        print(camera, len(rows) - first, 'images', flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    clean = pd.read_csv(clean_file)
    table = pd.concat([table, clean[clean.frame.isin(chosen)]], sort=False)
    print('own camera only: MAE, bias, Spearman, mean prediction at 0, AUC (0 against 0.5 to 1.0; 0 against above 1.0)')
    for camera, name in (('image_02', 'cam2'), ('image_03', 'cam3')):
        if name not in networks:
            continue
        for kind, zero in (('same', 'same0'), ('blur', 'blur0'), ('lens', 'same0')):
            d = table[(table.camera == camera) & (table.set == kind)]
            z = table[(table.camera == camera) & (table.set == zero)][name]
            auc = [roc_auc_score([0] * len(z) + [1] * len(b), np.r_[z, b]) if len(b) else float('nan')
                   for b in (d[(d.appd >= .5) & (d.appd < 1)][name], d[d.appd >= 1][name])]
            print('%s %s %d images: %.4f %+.4f %.3f %.3f  %.3f %.3f' % (
                name, kind, len(d), (d[name] - d.appd).abs().mean(), (d[name] - d.appd).mean(),
                spearmanr(d[name], d.appd)[0], z.mean(), auc[0], auc[1]))
    print('DIAGNOSTICS DONE', flush=True)


if __name__ == '__main__':
    main()
