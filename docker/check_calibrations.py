#!/usr/bin/env python3
"""Checks that need no training: the index files, the APPD between days, and the paper's Fig. 5.

  check_calibrations.py [<data with <day>/calib_cam_to_cam.txt>]
"""
import os
import sys

import numpy as np

from pool import HEIGHT, PARAMS, WIDTH, FastCalibration, index_row, reference_calibration

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils', 'KITTI index')
DAYS = ('2011_09_26', '2011_09_28', '2011_09_29', '2011_09_30', '2011_10_03')


def appd(calib, reference):
    return 100 * calib.appd(reference=reference, width=WIDTH, height=HEIGHT, normalized=True)


def main():
    index = os.path.join(ROOT, 'index.csv')
    calibs, exact = {}, {}
    for camera in ('image_02', 'image_03'):
        for day in DAYS:
            row = index_row(index, '%s+%s' % (camera, day)).iloc[0]
            calibs[camera, day] = reference_calibration(row)
            if len(sys.argv) > 1:
                with open(os.path.join(sys.argv[1], day, 'calib_cam_to_cam.txt')) as f:
                    lines = dict(line.split(':', 1) for line in f if ':' in line)
                k = [float(v) for v in lines['K' + camera[5:]].split()]
                true = np.array([k[0], k[4], k[2], k[5]] + [float(v) for v in lines['D' + camera[5:]].split()])
                exact[camera, day] = FastCalibration(K=true[:4], D=true[4:], width=WIDTH, height=HEIGHT)
                print('%s %s largest relative difference index/KITTI %.4f, APPD between them %.4f' % (
                    camera, day, np.max(np.abs(row[list(PARAMS)].values.astype(float) / true - 1)),
                    appd(calibs[camera, day], exact[camera, day])))
    for name, table in (('index values', calibs), ('KITTI values', exact)):
        for camera in ('image_02', 'image_03'):
            if table:
                values = [appd(table[camera, day], table[camera, DAYS[0]]) for day in DAYS[1:]]
                print('%s %s: APPD of the test days against the training day %s' % (name, camera, np.round(values, 3)))
        if table:
            print('%s: APPD of camera 2 against camera 3, same day %s' % (
                name, np.round([appd(table['image_02', d], table['image_03', d]) for d in DAYS], 3)))
    reference = calibs['image_02', DAYS[0]]
    base = np.array(list(reference.get_K(HEIGHT)[[0, 1, 0, 1], [0, 1, 2, 2]]) + list(reference.get_D()))
    print('Fig. 5: APPD when one parameter of camera 2 is multiplied by a factor')
    for i, name in enumerate(PARAMS):
        low, high = {'f': (.95, 1.2), 'c': (.95, 1.05)}.get(name[0], (.85, 1.15))
        curve = []
        for factor in np.linspace(low, high, 6):
            p = base.copy()
            p[i] *= factor
            curve.append(appd(FastCalibration(K=p[:4], D=p[4:], width=WIDTH, height=HEIGHT), reference))
        print('  %s %.2f to %.2f: %s' % (name, low, high, ' '.join('%.3f' % v for v in curve)))


if __name__ == '__main__':
    main()
