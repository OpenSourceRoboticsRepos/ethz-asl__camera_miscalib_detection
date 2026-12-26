#!/usr/bin/env python3
"""Fetch single unrectified frames of the KITTI raw recordings.

The "_extract" archives (the ones utils/KITTI_download.sh uses) are read through HTTP byte
ranges, so only the wanted images are transferred. One connection, standard library only,
existing files are skipped.

  fetch_kitti.py <out> list <frames.json>     count the frames of every drive of the index
  fetch_kitti.py <out> frames <list.txt>      fetch the images named in the list
  fetch_kitti.py <out> calib                  fetch calib_cam_to_cam.txt of the five days

The layout below <out> is the one the index files expect. KITTI is published under
CC BY-NC-SA 3.0; see https://www.cvlibs.net/datasets/kitti/
"""
import csv
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

BASE = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/'
DAYS = ('2011_09_26', '2011_09_28', '2011_09_29', '2011_09_30', '2011_10_03')
INDEX = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils', 'KITTI index', 'index.csv')


class RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP ranges with one read-ahead block."""

    def __init__(self, url, block):
        super().__init__()
        self.url, self.block = url, block
        self.pos, self.start, self.buf, self.fetched = 0, 0, b'', 0
        with urllib.request.urlopen(urllib.request.Request(url, method='HEAD'), timeout=60) as r:
            self.size = int(r.headers['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        off = self.pos - self.start
        if off < 0 or off + n > len(self.buf):
            self._fill(self.pos, max(n, self.block))
            off = 0
        self.pos += n
        return self.buf[off:off + n]

    def _fill(self, start, length):
        end = min(start + length, self.size) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={'Range': 'bytes=%d-%d' % (start, end)})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if len(data) != end - start + 1:
                    raise OSError('short read')
                break
            except urllib.error.HTTPError:
                raise                     # the server refuses: do not insist
            except OSError as err:
                print('retry', attempt, err, flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            raise OSError('download failed')
        self.start, self.buf = start, data
        self.fetched += len(data)


def archive_url(drive):
    return BASE + '%s/%s_extract.zip' % (drive, drive)


def list_frames(target):
    """Write {drive: {camera: [number of frames, bytes]}} for all drives of the index."""
    with open(INDEX) as f:
        drives = sorted({row['path_to_dir'].split('/')[1][:-len('_extract')] for row in csv.DictReader(f)})
    result = {}
    if os.path.exists(target):
        with open(target) as f:
            result = json.load(f)
    for drive in drives:
        if drive in result:
            continue
        remote = RangeFile(archive_url(drive), 1 << 20)
        entry = {'archive_bytes': remote.size, 'image_02': [], 'image_03': []}
        with zipfile.ZipFile(remote) as archive:
            for info in archive.infolist():
                parts = info.filename.split('/')
                if len(parts) == 5 and parts[3] == 'data' and parts[4].endswith('.png') and parts[2] in entry:
                    entry[parts[2]].append(int(parts[4][:-4]))
        result[drive] = entry
        print(drive, len(entry['image_02']), len(entry['image_03']), '%.1f GB' % (remote.size / 1e9), flush=True)
        with open(target, 'w') as f:
            json.dump(result, f)


def fetch(url, wanted, root):
    """Extract the members in `wanted` (a set of names) of the archive below root."""
    missing = {m for m in wanted if not os.path.exists(os.path.join(root, m))}
    if not missing:
        return
    remote = RangeFile(url, 1 << 20)
    with zipfile.ZipFile(remote) as archive:
        members = [i for i in archive.infolist() if i.filename in missing]
        absent = missing - {i.filename for i in members}
        if absent:
            raise SystemExit('%s: %d files are not in the archive, e.g. %s' % (url, len(absent), min(absent)))
        for info in sorted(members, key=lambda i: i.header_offset):
            remote.block = info.compress_size + 4096
            target = os.path.join(root, info.filename)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target + '.part', 'wb') as f:
                f.write(archive.read(info))      # checks the CRC
            os.rename(target + '.part', target)
    print('%s: %d files, %.0f MB transferred' % (url.split('/')[-1], len(members), remote.fetched / 1e6), flush=True)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out, action = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    if action == 'list':
        list_frames(sys.argv[3])
    elif action == 'calib':
        for day in DAYS:
            fetch(BASE + day + '_calib.zip', {day + '/calib_cam_to_cam.txt'}, out)
    elif action == 'frames':
        drives = {}
        with open(sys.argv[3]) as f:
            for name in f.read().split():
                drives.setdefault(name.split('/')[1], set()).add(name)
        for folder in sorted(drives):
            fetch(archive_url(folder[:-len('_extract')]), drives[folder], out)
    else:
        raise SystemExit(__doc__)
    print('FETCH DONE', flush=True)


if __name__ == '__main__':
    main()
