"""Build a non-destructive RMFAT manifest, checking every paired frame."""
import argparse
from time import perf_counter
from speed import log_speed
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dataset import pairs, video, cv2, np


def inspect(item):
    try:
        info = []
        for k in ("turb", "gt"):
            cap = video(root / item[k])
            info.append(tuple(int(cap.get(i)) for i in (3, 4, 7)))
            cap.release()
        w, h, n = info[0]
        if info[0] != info[1] or n < args.frames or min(w, h) <= 0:
            raise ValueError(str(info))
        item.update(w=w, h=h, frames=n)
        digest = hashlib.sha256()
        for i, (a, b) in enumerate(pairs(root, item)):
            if i in (0, n//2, n-1):
                digest.update(b.tobytes())
        item["gt_hash"] = digest.hexdigest()
    except Exception as exc:
        item["error"] = str(exc)
    return item


def preview(item, split):
    sheet = []
    for i, (a, b) in enumerate(pairs(root, item)):
        if i in (0, item["frames"]//2, item["frames"]-1):
            size = (360, round(360 * item["h"]/item["w"]))
            sheet.append(np.hstack([cv2.resize(x, size) for x in (a,b)]))
    if not cv2.imwrite(str(out / f"{split}-pairs.png"), np.vstack(sheet)[:, :, ::-1]):
        raise IOError("preview")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/data")
    p.add_argument("--out", default="/save/index")
    p.add_argument("--train", default="traindyn")
    p.add_argument("--val", default="valdyn")
    p.add_argument("--frames", type=int, default=10)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    cv2.setNumThreads(1)
    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    db = {"excluded": []}
    for split, name in (("train", args.train), ("val", args.val)):
        files = {k: {x.stem: str(x.relative_to(root)) for x in (root/name/k).glob("*.mp4")}
                 for k in ("turb", "gt")}
        ids = files["turb"].keys() & files["gt"].keys()
        if not ids:
            raise RuntimeError(f"no pairs under {root/name}")
        for key in sorted(files["turb"].keys() ^ files["gt"].keys()):
            db["excluded"].append(dict(split=split, id=key, error="unpaired"))
        tasks = [dict(id=key, turb=files["turb"][key], gt=files["gt"][key]) for key in sorted(ids)]
        db[split] = []
        start = perf_counter()
        with ThreadPoolExecutor(args.workers) as pool:
            for i, row in enumerate(pool.map(inspect, tasks), 1):
                if "error" in row:
                    db["excluded"].append(row)
                else:
                    db[split].append(row)
                if i % 100 == 0:
                    print(split, i, "/", len(tasks), flush=True)
        print(split, len(db[split]), Counter((r['w'], r['h'], r['frames']) for r in db[split]).most_common(5))
        if not db[split]:
            raise RuntimeError("No usable videos")
        log_speed(out/"prepare_speed.csv", split, sum(r["frames"] for r in db[split]),
                  perf_counter()-start, unit="paired frames")
        preview(db[split][0], split)
    for field in ("id", "gt_hash"):
        overlap = {r[field] for r in db["train"]} & {r[field] for r in db["val"]}
        if overlap:
            raise RuntimeError(f"train/val overlap {field}: {sorted(overlap)[:5]}")
    print("excluded", len(db["excluded"]), "overlap 0")
    (out/"manifest.json").write_text(json.dumps(db, indent=2))
