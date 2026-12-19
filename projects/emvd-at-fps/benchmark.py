"""Paired comparisons of batch-one, causal inference on real RMFAT videos."""
import argparse
import csv
from pathlib import Path
from time import perf_counter
import torch
from dataset import cv2, rows, video, tensor, np
from speed import ForwardTimer, log_speed, rate
from structure import MainDenoise


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/save/E3-YTwBAUtq/run"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--index", default="/save/index/manifest.json")
    p.add_argument("--data", type=Path, default=Path("/data"))
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    clips = rows(a.index,"val")[:a.limit or None]
    sizes = {(r["w"],r["h"]) for r in clips}
    if len(sizes)!=1:
        raise ValueError("Benchmark one resolution at a time")
    w,h = sizes.pop()
    cv2.setNumThreads(1)
    print(torch.cuda.get_device_name(),torch.__version__,"FP32",w,h,len(clips))
    timer = ForwardTimer()
    nets = []
    for name in ("last","best_psnr","best_ssim"):
        ck = torch.load(a.root/(name+".pt"),map_location="cpu",weights_only=True)
        net = MainDenoise(ck["args"]["variance"],ck["args"]["v0"]).cuda().eval()
        net.load_state_dict(ck["model"])
        nets.append((name,ck["epoch"],net,[],[]))
        print(name,ck["epoch"])
        state=None
        x = torch.rand(1,3,h,w,device="cuda")
        for _ in range(50):
            _,state,_ = timer.step(net,x,state)
    with (a.out/"videos.csv").open("x",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model","epoch","video","width","height","frames","source_fps","forward_fps","forward_ms","pipeline_fps","pipeline_ms"])
        for j,row in enumerate(clips):
            # Rotate execution order to balance filesystem caching.
            k = j % len(nets)
            for name,epoch,net,times,durations in nets[k:]+nets[:k]:
                state=None
                values=[]
                begin=perf_counter()
                cap=video(a.data/row["turb"])
                source=cap.get(cv2.CAP_PROP_FPS)
                for i in range(row["frames"]):
                    ok,frame=cap.read()
                    if not ok or frame.shape!=(h,w,3):
                        raise RuntimeError((row["id"],i))
                    x=tensor(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))[None].cuda()
                    out,state,ms=timer.step(net,x,state)
                    rgb=out[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).contiguous().cpu().numpy()
                    values.append(ms)
                cap.release()
                seconds=perf_counter()-begin
                assert rgb.shape==(h,w,3) and torch.isfinite(out).all()
                times.extend(values)
                durations.append(seconds)
                writer.writerow([name,epoch,row["id"],w,h,len(values),source,
                                 *rate(len(values),sum(values)/1000).values(),*rate(len(values),seconds).values()])
            if j%30==0:
                f.flush()
                print(j+1,len(clips),row["id"],source,"FPS source", [(m,round(1000/np.mean(t),2),round(len(t)/sum(d),2)) for m,_,_,t,d in nets])
    for name,epoch,_,times,durations in nets:
        for phase,seconds in [("forward",sum(times)/1000),("pipeline",sum(durations))]:
            log_speed(a.out/"summary.csv",phase,len(times),seconds,model=name,epoch=epoch,width=w,height=h,
                      forward_p50_ms=np.median(times),forward_p95_ms=np.percentile(times,95))


if __name__=="__main__":
    main()
