"""Numerical spot check only. Relative alignment cannot prove source identity."""
from dataset import np, cv2, rows, pairs
from time import perf_counter
from speed import log_speed

for split in ("train", "val"):
    videos = rows("/save/index/manifest.json", split)
    aligned, shifted = [], []
    start, frames = perf_counter(), 0
    for i in np.linspace(0, len(videos)-1, 12, dtype=int):
        xy = np.stack([[cv2.resize(frame, (32, 32), interpolation=cv2.INTER_AREA)
                        for frame in ab] for ab in pairs("/data", videos[i])]).astype(np.float32)/255
        assert 0 <= xy.min() <= xy.max() <= 1
        x, y = xy[:,0], xy[:,1]
        frames += len(x)
        aligned.append(np.abs(x[:-5]-y[:-5]).mean())
        shifted.append(np.abs(x[:-5]-y[5:]).mean())
    log_speed("/save/alignment_speed.csv", split, frames, perf_counter()-start, unit="paired frames")
    print(split, "12 videos: mean absolute errors, aligned / shifted GT +5",
          float(np.mean(aligned)), float(np.mean(shifted)))
