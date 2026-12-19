"""Stream all validation frames, resetting the recurrent state per sequence."""
import argparse
import csv
import json
from time import perf_counter
from speed import ForwardTimer, log_speed
from pathlib import Path
import torch
from torch.nn import functional as F
from dataset import rows, pairs, tensor, cv2
from structure import MainDenoise


def ssim(x, y):
    # RGB channels, 11x11 Gaussian, valid region, unit data range.
    g = torch.arange(-5, 6, device=x.device, dtype=x.dtype)
    g = torch.softmax(-g.square()/4.5, 0)
    kernel = torch.outer(g, g).expand(3, 1, 11, 11).contiguous()
    a,b,xx,yy,xy = F.conv2d(torch.cat([x,y,x*x,y*y,x*y]), kernel, groups=3).chunk(5)
    return (((2*a*b+0.0001)*(2*(xy-a*b)+0.0009)) /
            ((a*a+b*b+0.0001)*(xx-a*a+yy-b*b+0.0009))).mean()


def psnr(d):
    return -10 * d.square().mean().clamp_min(1e-12).log10()


def perceptual_net(device):
    import lpips
    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


@torch.no_grad()
def evaluate(model, args, out, perceptual=None, save_images=False):
    out.mkdir(parents=True, exist_ok=False)
    model.eval()
    device = next(model.parameters()).device
    videos = rows(args.index, "val")[:args.val_limit or None]
    totals, counts = {}, {}
    timer = ForwardTimer()
    elapsed_ms = 0.
    torch.cuda.synchronize()
    begin = perf_counter()
    with (out/"frames.csv").open("w", newline="") as file:
        writer = None
        for j, row in enumerate(videos):
            state = prev = None
            if save_images:
                (out / row["id"]).mkdir()
            for i, (a, b) in enumerate(pairs(args.data, row)):
                x, gt = [tensor(v)[None].to(device) for v in (a, b)]
                pred, state, ms = timer.step(model, x, state)
                elapsed_ms += ms
                pred = pred.clamp(0, 1)
                d = pred - gt
                stats = dict(input_psnr=psnr(x-gt), psnr=psnr(d), ssim=ssim(pred,gt),
                             edge=(d.diff(dim=-1).abs().mean()+d.diff(dim=-2).abs().mean())/2,
                             temporal=None if prev is None else (d-prev).abs().mean())
                if perceptual is not None:
                    stats["lpips"] = perceptual(pred*2-1,gt*2-1).mean()
                prev = d
                record = dict(id=row["id"], frame=i, width=row["w"], height=row["h"],
                              forward_ms=ms, forward_fps=1000/ms)
                for key, v in stats.items():
                    if v is None:
                        record[key] = ""
                        continue
                    if not torch.isfinite(v):
                        raise ValueError((key, row["id"], i))
                    record[key] = float(v)
                    totals[key] = totals.get(key, 0.) + float(v)
                    counts[key] = counts.get(key, 0) + 1
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=record.keys())
                    writer.writeheader()
                writer.writerow(record)
                if save_images:
                    rgb = pred[0].permute(1,2,0).mul(255).round().byte().cpu().numpy()
                    if not cv2.imwrite(str(out/row["id"]/f"{i:06d}.png"), rgb[:,:,::-1]):
                        raise IOError("PNG write failed")
            if (j+1) % 20 == 0 or j+1 == len(videos):
                file.flush()
                torch.cuda.synchronize()
                wall = perf_counter()-begin
                print(f"validation {j+1}/{len(videos)}")
                for phase, seconds in (("forward", elapsed_ms/1000), ("validation", wall)):
                    timing = log_speed(out/"speed.csv", phase, counts["psnr"], seconds,
                                       videos=j+1, lpips=perceptual is not None, png=save_images)
                    if phase == "forward":
                        forward = timing
    result = {k: v/counts[k] for k,v in totals.items()}
    result.update(videos=len(videos), frames=counts["psnr"], transitions=counts.get("temporal",0))
    result.update(forward_fps=forward["fps"], forward_ms=forward["ms_per_frame"],
                  validation_fps=timing["fps"], validation_ms=timing["ms_per_frame"],
                  resolutions=sorted({f"{v['w']}x{v['h']}" for v in videos}))
    (out/"metrics.json").write_text(json.dumps(result, indent=2))
    print(result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="/data")
    p.add_argument("--index", default="/save/index/manifest.json")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--save-images", action="store_true")
    p.add_argument("--lpips", action="store_true")
    a = p.parse_args()
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    net = MainDenoise(ck["args"]["variance"], ck["args"]["v0"]).cuda()
    net.load_state_dict(ck["model"])
    evaluate(net, a, a.out, perceptual_net("cuda") if a.lpips else None, a.save_images)
