#!/usr/bin/env python3
"""Pack a checkpoint and its scaler into one small file (half precision, scaler in steps of 1/4 grey level).

Do not store the scaler at a lower resolution: the network reacts to differences of 0.4 grey levels in it.

  pack_network.py <model dir> <scaler.npz> <out.npz>
"""
import sys

import numpy as np
import tensorflow as tf


def main():
    model, scaler, out = sys.argv[1:]
    reader = tf.train.load_checkpoint(tf.train.latest_checkpoint(model))
    names = [n for n in reader.get_variable_to_shape_map() if n.endswith(('/kernel', '/bias'))]
    values = {n: reader.get_tensor(n).astype(np.float16) for n in names}
    stored = np.load(scaler)
    for key in ('mean', 'scale'):
        values['scaler_' + key] = np.round(stored[key] * 4).astype(np.uint16)
    np.savez_compressed(out, **values)
    print(len(names), 'variables')


if __name__ == '__main__':
    main()
