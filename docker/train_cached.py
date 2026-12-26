#!/usr/bin/env python3
"""Longer training from rectified images cached on disk (the CPU limits the speed of train.py).

  train_cached.py render <data> <frames.txt> <camera> <pool.npz> <passes> <cache prefix>
  train_cached.py train <train cache> <valid cache> <scaler.npz> <model dir> <updates> [<validate every>]

render writes <prefix>.u8 (2.1 MB per image) and <prefix>.npy (labels): each pass uses all frames, with
the next calibrations of the pool. train uses the network, loss and optimiser of model.py, batches of
24, and keeps the checkpoint with the lowest validation loss, as train.py does. It resumes from
<model dir>/last.
"""
import multiprocessing
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

from pool import HEIGHT, WIDTH

SHAPE = (HEIGHT, WIDTH, 3)
BATCH = 24


def render_one(job):
    from evaluate import calibration, label, render      # needs TensorFlow: only in the workers
    prefix, count, i, path, params, reference = job
    cv2.setNumThreads(1)
    calib = calibration(params)
    images = np.memmap(prefix + '.u8', np.uint8, 'r+', shape=(count,) + SHAPE)
    images[i] = render(cv2.imread(path, cv2.IMREAD_COLOR), calib)
    return label(calib, calibration(reference))


def render_cache(data, frames_file, camera, pool_file, passes, prefix):
    with open(frames_file) as f:
        frames = f.read().split() * int(passes)
    stored = np.load(pool_file)
    np.memmap(prefix + '.u8', np.uint8, 'w+', shape=(len(frames),) + SHAPE).flush()
    todo = []
    for i, frame in enumerate(frames):
        folder, _, name = frame.rpartition('/')
        todo.append((prefix, len(frames), i, os.path.join(data, folder, camera, 'data', name),
                     stored['params'][i % len(stored['params'])], stored['reference']))
    with multiprocessing.Pool(3) as pool:
        np.save(prefix + '.npy', np.array(pool.map(render_one, todo, chunksize=16)))
    print('CACHE DONE', len(frames), flush=True)


class Batches:
    def __init__(self, prefix):
        self.labels = np.load(prefix + '.npy')
        self.images = np.memmap(prefix + '.u8', np.uint8, 'r', shape=(len(self.labels),) + SHAPE)

    def get(self, ids):
        ids = np.sort(ids)
        return self.images[ids], self.labels[ids]

    def random(self, first, last):
        """Batches number first to last of a shuffled sequence that depends only on the seed."""
        ready, todo = queue.Queue(4), []
        per_epoch = len(self.labels) // BATCH
        for k in range(first, last):
            epoch, j = divmod(k, per_epoch)
            if not todo or todo[0] != epoch:
                todo = [epoch, np.random.RandomState(epoch).permutation(len(self.labels))]
            yield_ids = todo[1][j * BATCH:(j + 1) * BATCH]
            if k == first:
                ids = queue.Queue(8)
                for _ in range(2):
                    threading.Thread(target=self._work, args=(ids, ready), daemon=True).start()
            ids.put(yield_ids)
            if k >= first + 4:
                yield ready.get()
        for _ in range(min(4, last - first)):
            yield ready.get()

    def _work(self, ids, ready):
        while True:
            ready.put(self.get(ids.get()))


def train(train_cache, valid_cache, scaler, folder, updates, every=400):
    import tensorflow as tf
    from model import init_model
    updates, every = int(updates), int(every)
    data, valid = Batches(train_cache), Batches(valid_cache)
    tf.set_random_seed(0)
    stored, placeholder = np.load(scaler), tf.placeholder

    def scaled_input(dtype, shape, name):
        # feed 8 bit images and apply the scaler on the GPU: far less work for the CPU
        if name != 'input_image':
            return placeholder(dtype, shape, name)
        raw = placeholder(tf.uint8, shape, 'raw_image')
        return tf.divide(tf.cast(raw, dtype) - stored['mean'].reshape(SHAPE), stored['scale'].reshape(SHAPE), name)

    tf.placeholder = scaled_input
    init_model(SHAPE)
    tf.placeholder = placeholder
    graph = tf.get_default_graph()
    train_op = [o for o in graph.get_operations() if o.name.startswith('train_op') and o.type == 'NoOp'][-1]
    step, best = tf.Variable(0, trainable=False, name='step'), tf.Variable(1e9, trainable=False, name='best')
    advance = tf.assign_add(step, 1)
    best_saver, last_saver = tf.train.Saver(max_to_keep=1), tf.train.Saver(max_to_keep=1)
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True
    with tf.Session(config=config) as sess:
        sess.run(tf.global_variables_initializer())
        last = tf.train.latest_checkpoint(os.path.join(folder, 'last'))
        if last:
            last_saver.restore(sess, last)
        for name in ('best', 'last'):
            os.makedirs(os.path.join(folder, name), exist_ok=True)
        losses, start, done = [], time.time(), sess.run(step)
        print('%d training images, %d validation images, from update %d' % (len(data.labels), len(valid.labels), done), flush=True)
        for x, y in data.random(done, updates):
            losses.append(sess.run([train_op, advance, 'loss_mse:0'],
                                   {'raw_image:0': x, 'y_true:0': y, 'training:0': True})[2])
            done += 1
            if done % every == 0 or done == updates:
                p = np.concatenate([sess.run('output/MatMul:0', {'raw_image:0': valid.get(np.arange(i, min(i + BATCH, len(valid.labels))))[0]})[:, 0]
                                    for i in range(0, len(valid.labels), BATCH)])
                loss = np.mean((p - valid.labels) ** 2)
                print('update %d train loss %.4f | valid loss %.4f MAE %.4f corr %.3f sd %.3f | %.0f s' % (
                    done, np.mean(losses), loss, np.abs(p - valid.labels).mean(), np.corrcoef(p, valid.labels)[0, 1], p.std(),
                    time.time() - start), flush=True)
                losses = []
                if loss < sess.run(best):
                    best.load(loss, sess)
                    best_saver.save(sess, os.path.join(folder, 'best', 'model'), global_step=done, write_meta_graph=False)
                last_saver.save(sess, os.path.join(folder, 'last', 'model'), global_step=done, write_meta_graph=False)
    print('TRAINING DONE', flush=True)


if __name__ == '__main__':
    if len(sys.argv) < 7 or sys.argv[1] not in ('render', 'train'):
        raise SystemExit(__doc__)
    (render_cache if sys.argv[1] == 'render' else train)(*sys.argv[2:])
