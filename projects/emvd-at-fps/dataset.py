"""Sequence-paired MP4 decoding. All paths in the index are relative to --data."""
import json
import random
from pathlib import Path
import os
os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def rows(index, split):
    data = json.loads(Path(index).read_text())
    return data[split]


def video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open {path}")
    return cap


def pairs(root, item, start=0, count=None):
    handles = []
    try:
        for key in ("turb", "gt"):
            cap = video(Path(root) / item[key])
            handles.append(cap)
            for _ in range(start):
                if not cap.grab():
                    raise IOError(item[key])
        for i in range(start, start + (count or item["frames"])):
            result = []
            for cap in handles:
                ok, x = cap.read()
                if not ok or x.shape != (item["h"], item["w"], 3):
                    raise IOError(f"decode {item['id']} frame {i}")
                result.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
            yield result
    finally:
        for cap in handles:
            cap.release()


def tensor(x):
    return torch.from_numpy(np.ascontiguousarray(x)).movedim(-1, -3).float().div_(255)


class Clips(Dataset):
    def __init__(self, args):
        self.items = rows(args.index, "train")
        self.root, self.size, self.length = args.data, args.patch_size, args.num_frames
        if self.length > min(x["frames"] for x in self.items):
            raise ValueError("clip length exceeds shortest indexed video")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        row = self.items[idx]
        start = random.randint(0, row["frames"] - self.length)
        p = self.size
        h, w = row["h"], row["w"]
        y, x = random.randint(0, max(0, h-p)), random.randint(0, max(0, w-p))
        rot, flip = random.randrange(4), random.choice((True, False))

        def crop(frame):
            if h < p or w < p:
                frame = cv2.copyMakeBorder(frame, 0, max(0, p-h), 0, max(0, p-w), cv2.BORDER_REFLECT_101)
            tile = np.rot90(frame[y:y+p, x:x+p], rot)
            return tile[:, ::-1] if flip else tile

        clips = np.stack([[crop(a), crop(b)] for a, b in pairs(self.root, row, start, self.length)])
        return dict(turb=tensor(clips[:, 0]), gt=tensor(clips[:, 1]), seq_id=row["id"], start=start)
