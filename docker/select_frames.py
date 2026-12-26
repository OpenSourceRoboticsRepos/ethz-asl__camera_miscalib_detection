#!/usr/bin/env python3
"""Choose the frames of the replication from the counts of "fetch_kitti.py <out> list".

  select_frames.py <frames.json> <out dir>

Writes train.txt (every 3rd frame of the "train" drives of index-samecalib-evenodd.csv), valid.txt (every
12th frame of the "valid" drives), test.txt (1000 random frames of the four other days) and download.txt
(the files of both cameras, for "fetch_kitti.py <out> frames").
"""
import csv
import json
import os
import random
import sys

INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils', 'KITTI index', 'index-samecalib-evenodd.csv')
STEP = {'train': 3, 'valid': 12}


def main():
    source, out = sys.argv[1:]
    with open(source) as f:
        drives = json.load(f)
    with open(INDEX) as f:
        role = {r['path_to_dir'].split('/')[1][:-len('_extract')]: r['tags'].split(',')[-1] for r in csv.DictReader(f)}
    chosen = {'train': [], 'valid': [], 'test': []}
    for drive, entry in sorted(drives.items()):
        numbers = sorted(set(entry['image_02']) & set(entry['image_03']))
        kind = role[drive] if drive.startswith('2011_09_26') else 'test'
        chosen[kind] += ['%s/%s_extract/%010d.png' % (drive[:10], drive, i) for i in numbers[::STEP.get(kind, 1)]]
    random.seed(0)
    chosen['test'] = sorted(random.sample(chosen['test'], 1000))
    for kind, frames in chosen.items():
        with open(os.path.join(out, kind + '.txt'), 'w') as f:
            f.write('\n'.join(frames) + '\n')
        print(kind, len(frames))
    with open(os.path.join(out, 'download.txt'), 'w') as f:
        for frames in chosen.values():
            for folder, _, name in (frame.rpartition('/') for frame in frames):
                f.write('%s/image_02/data/%s\n%s/image_03/data/%s\n' % (folder, name, folder, name))


if __name__ == '__main__':
    main()
