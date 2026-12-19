"""EMVD-AT. One random contiguous clip per video per epoch, full BPTT."""
import argparse
import json
import math
import os
import random
from time import perf_counter
from speed import log_speed
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from dataset import Clips, cv2
from structure import MainDenoise
from loss import objective
from inference import evaluate, perceptual_net


def options():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/data")
    p.add_argument("--index", default="/save/index/manifest.json")
    p.add_argument("--out", required=True)
    p.add_argument("--exp", choices=["E0","E1","E2","E3"], default="E0")
    p.add_argument("--variance", choices=["fixed","proxy"], default="fixed")
    p.add_argument("--v0", type=float, default=0.001)
    p.add_argument("--dwt", type=float, default=0.05)
    p.add_argument("--temp", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=1.)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--patch_size", type=int, default=256)
    p.add_argument("--num_frames", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-every", type=int, default=5)
    p.add_argument("--lpips", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--val-limit", type=int, default=0, help="short acceptance runs only")
    p.add_argument("--steps", type=int, default=0, help="cap batches per epoch for acceptance only")
    a = p.parse_args()
    if (a.num_frames < 2 or a.patch_size % 2 or min(a.epochs, a.val_every, a.patch_size,
            a.batch_size, a.lr) <= 0 or min(a.steps,a.val_limit,a.warmup,a.num_workers,a.v0,a.temp,a.dwt,a.clip)<0):
        p.error("invalid settings; use >=2 frames and positive even crop size")
    return a


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main(a):
    cv2.setNumThreads(1)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=a.resume)
    data = Clips(a)
    net = MainDenoise(a.variance, a.v0).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    first, best = 1, {"psnr": -math.inf, "ssim": -math.inf}
    if a.resume:
        ck = torch.load(root/"last.pt", weights_only=True, map_location="cpu")
        for key, value in vars(a).items():
            if key not in ("resume", "num_workers", "out") and value != ck["args"][key]:
                raise ValueError(f"resume mismatch: {key}")
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        first, best = ck["epoch"]+1, ck["best"]
    else:
        (root/"config.json").write_text(json.dumps(vars(a), indent=2))
    print(vars(a), "params", sum(x.numel() for x in net.parameters()), "videos", len(data))
    metric = perceptual_net("cuda") if a.lpips else None
    for ep in range(first, a.epochs+1):
        random.seed(a.seed+ep)
        loader = DataLoader(data, batch_size=a.batch_size, num_workers=a.num_workers,
                            shuffle=True, pin_memory=True, generator=torch.Generator().manual_seed(a.seed+ep))
        warm = min(a.warmup, a.epochs)
        factor = ep/warm if ep <= warm else (1+math.cos(math.pi*(ep-warm-1)/(a.epochs-warm)))/2
        opt.param_groups[0]["lr"] = lr = a.lr*factor
        net.train()
        torch.cuda.synchronize()
        started = perf_counter()
        frames = 0
        for step, batch in enumerate(loader, 1):
            x, gt = (batch[k].cuda(non_blocking=True) for k in ("turb","gt"))
            opt.zero_grad(set_to_none=True)
            pred = net(x)
            loss, parts = objective(net, pred, gt, a)
            if not torch.isfinite(loss):
                raise FloatingPointError(batch["seq_id"])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip or math.inf, error_if_nonfinite=True)
            opt.step()
            frames += x.size(0)*x.size(1)
            if step == 1 or step % 50 == 0 or step == len(loader) or step == a.steps:
                torch.cuda.synchronize()
                log_speed(root/"training_speed.csv", "train", frames, perf_counter()-started,
                          epoch=ep, step=step, width=x.size(-1), height=x.size(-2))
                values = {k: round(float(v.detach()), 8) for k,v in parts.items()}
                print(f"epoch={ep} step={step}/{len(loader)} lr={lr:.6g} loss={loss.item():.7f} grad={norm.item():.6g}", values)
            if step == a.steps:
                break
        improved = []
        if ep % a.val_every == 0 or ep == a.epochs:
            import tempfile
            folder = Path(tempfile.mkdtemp(dir=root, prefix=f"val-{ep:03d}-"))
            scores = evaluate(net, a, folder/"scores", metric)
            for key in best:
                if scores[key] > best[key]:
                    best[key] = scores[key]
                    improved.append(key)
        ck = dict(epoch=ep, model=net.state_dict(), optimizer=opt.state_dict(), best=best, args=vars(a))
        for key in improved:
            atomic_save(ck, root/f"best_{key}.pt")
        atomic_save(ck, root/"last.pt")
        print("saved", ep, best, "peak_MiB", round(torch.cuda.max_memory_allocated()/2**20))


if __name__ == "__main__":
    main(options())
