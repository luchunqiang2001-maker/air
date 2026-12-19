import csv
from pathlib import Path
import torch


def rate(n, seconds):
    return {"fps": n/seconds, "ms_per_frame": 1000*seconds/n}


def log_speed(path, phase, frames, seconds, **info):
    path = Path(path)
    record = dict(phase=phase, frames=frames, seconds=seconds, **rate(frames,seconds), **info)
    header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=record)
        if header:
            w.writeheader()
        w.writerow(record)
    print(phase, frames, "frames", f"{record['fps']:.3f} FPS {record['ms_per_frame']:.4f} ms/frame", info, flush=True)
    return record


class ForwardTimer:
    def __init__(self):
        self.a, self.b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]

    def step(self, model, x, state):
        self.a.record()
        y, state = model.step(x, state)
        self.b.record()
        self.b.synchronize()
        return y, state, self.a.elapsed_time(self.b)
