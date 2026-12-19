import os
import argparse
import logging
import random
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

from torchvision.utils import save_image
from data.dataset_video_train import DataLoaderTurbVideo
from RMFAT_model.TMT_DC import TMT_MS
from utils.general import create_log_folder
from utils.losses import CharbonnierLoss, dwtLoss
from ultralytics import YOLO

import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from ultralytics.utils.ops import non_max_suppression
import lpips 
import time 

def visualize_flow(flow):
    """
    :
        flow: numpy array or torch.Tensor, shape [2, H, W] or [B, 2, H, W]
    :
        RGB flow visualization (np.array)
    """
    if isinstance(flow, torch.Tensor):
        flow = flow.detach().cpu().squeeze(0).numpy()  # remove batch dim if needed

    if flow.shape[0] == 2:  # shape: [2, H, W]
        u, v = flow[0], flow[1]
    else:
        raise ValueError("Flow must have shape [2, H, W]")

    mag, ang = cv2.cartToPolar(u, v, angleInDegrees=True)

    hsv = np.zeros((u.shape[0], u.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = ang / 2               # angle (0~360 0~180 for OpenCV hue)
    hsv[..., 1] = 255                   # saturation
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)  # value (magnitude)

    flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return flow_rgb

def get_args():
    parser = argparse.ArgumentParser(description="Recursive 2-frame restoration training")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1, help="Video sequences per GPU (local batch size)")
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--log_path", type=str, default="./log")
    parser.add_argument("--run_name", type=str, default="Recursive2Frame")
    parser.add_argument("--train_path", type=str, required=True)
    parser.add_argument("--val_path", type=str, required=True)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_frames", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--tmt_dims", type=int, default=16)
    parser.add_argument("--resume_ckpt", type=str, default=None)
    parser.add_argument("--quick_val", action="store_true")
    parser.add_argument("--lambda_dwt", type=float, default=0.02)
    parser.add_argument("--train_label_dir", type=str, required=True)
    parser.add_argument("--val_label_dir", type=str, required=True)
    parser.add_argument("--eval_only", action="store_true", help="Only run validation without training")

    return parser.parse_args()


def box_iou(box1, box2):
    """
    Calculate IoU between two sets of boxes.
    box1: [N, 4], box2: [M, 4]
    Each box: (x1, y1, x2, y2)
    """
    def box_area(box):
        return (box[:, 2] - box[:, 0]).clamp(0) * (box[:, 3] - box[:, 1]).clamp(0)

    area1 = box_area(box1)
    area2 = box_area(box2)

    inter = (torch.min(box1[:, None, 2:], box2[:, 2:]) -
             torch.max(box1[:, None, :2], box2[:, :2])).clamp(0).prod(2)

    union = area1[:, None] + area2 - inter
    return inter / (union + 1e-7)



def person_detection_loss(pred, gt):
    """
    pred: shape [N, 6] from YOLO: [x1, y1, x2, y2, conf, cls]
    gt:   shape [M, 5]: [class, cx, cy, w, h] normalized
    """
    gt = gt[gt[:, 1] == 0]  # class == person

    if len(pred) == 0 or len(gt) == 0:
        return torch.tensor(0.0, requires_grad=True).to(pred.device)

    gt_xy = gt[:, 2:4]
    gt_wh = gt[:, 4:6]
    gt_xy1 = gt_xy - gt_wh / 2
    gt_xy2 = gt_xy + gt_wh / 2
    gt_boxes = torch.cat([gt_xy1, gt_xy2], dim=1)

    pred_boxes = pred[:, :4] / 640  # normalized
    ious = box_iou(pred_boxes, gt_boxes)
    max_iou, _ = ious.max(dim=1)

    conf_loss = F.binary_cross_entropy(pred[:, 4], max_iou.detach())
    iou_loss = 1 - max_iou.mean()

    return conf_loss + iou_loss

def load_yolo_labels(label_path, img_shape, device):
    if not os.path.exists(label_path):
        return torch.zeros((0, 6)).to(device)

    labels = []
    with open(label_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            cls, x, y, w, h = map(float, parts)
            labels.append([0, cls, x, y, w, h])

    return torch.tensor(labels, dtype=torch.float32, device=device).reshape(-1, 6)

def flow_warp(img, flow):
    """
    Warp img using flow.
    img: [B,C,H,W]
    flow: [B,2,H,W], flow vectors (dx,dy) for each pixel
    """
    assert flow.dim() == 4, f"flow must be [B, 2, H, W], but got {flow.shape}"
    B, C, H, W = img.size()
    # mesh grid
    grid_y, grid_x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
    grid = torch.stack((grid_x, grid_y), 2).float().to(img.device)  # [H,W,2]
    grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)  # [B,H,W,2]

    # normalize grid to [-1,1]
    vgrid = grid + flow.permute(0, 2, 3, 1)
    vgrid_x = 2.0 * vgrid[..., 0] / (W - 1) - 1.0
    vgrid_y = 2.0 * vgrid[..., 1] / (H - 1) - 1.0
    vgrid_norm = torch.stack((vgrid_x, vgrid_y), dim=-1)

    output = F.grid_sample(img, vgrid_norm, align_corners=True)
    return output

def collate_fn(batch):
    return tuple(zip(*batch))

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def blend_prev_frame(O_prev, T_t, alpha_t):
    return alpha_t * O_prev + (1 - alpha_t) * T_t.detach()

class TrainForward(nn.Module):
    """Return only the outputs used by this step's loss, for DDP unused-param detection."""
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, x, history_count):
        output, flows = self.network(x)
        if output.ndim == 5:
            output = output[:, :, -1]
        return output, tuple(flows[:history_count]) if history_count else ()


def setup_distributed():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    elif world > 1:
        raise RuntimeError("Multi-GPU DDP requires CUDA")
    else:
        device = torch.device("cpu")
    if world > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    return rank, world, device


def sum_across_ranks(values, device):
    stats = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return stats.cpu().tolist()


def check_equal_steps(B, T, device):
    # Per-step backward calls must match across ranks. Catch inconsistent clip lengths
    # before entering the time loop; same local B also ensures equal loss weighting.
    if dist.is_initialized():
        sizes = torch.tensor([B, T, -B, -T], dtype=torch.int64, device=device)
        dist.all_reduce(sizes, op=dist.ReduceOp.MAX)
        bmax, tmax, neg_bmin, neg_tmin = sizes.cpu().tolist()
        if bmax != -neg_bmin or tmax != -neg_tmin:
            raise RuntimeError("Different batch sizes or clip lengths across DDP ranks")
    if T < 2:
        raise RuntimeError("Each clip needs at least two frames")


def evaluate(base_model, val_loader, lpips_loss_fn, device, rank, image_dir, measure_time=False):
    # Use the unwrapped network: validation shards can have unequal lengths.
    # No DDP collectives occur inside this loop.
    base_model.eval()
    totals = [0.0, 0.0, 0.0, 0.0, 0.0]  # PSNR, SSIM, LPIPS, time, frame count
    with torch.no_grad():
        for idx, data in enumerate(tqdm(val_loader, desc="Validation", disable=rank != 0)):
            full_seq, target_seq = data[0][0].to(device), data[1][0].to(device)
            O_prev = full_seq[0]
            for t in range(1, full_seq.shape[0]):
                I_t, T_t = full_seq[t], target_seq[t]
                x = torch.stack([O_prev, I_t], dim=1).unsqueeze(0)  # 1,C,2,H,W
                if measure_time:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    start = time.perf_counter()
                output, _ = base_model(x)
                if measure_time:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    totals[3] += time.perf_counter() - start
                output = output.squeeze(0)
                if output.ndim == 4:
                    output = output[:, -1]
                O_prev = output
                out_np = output.clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                gt_np = T_t.clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
                totals[0] += compare_psnr(gt_np, out_np, data_range=1.0)
                totals[1] += compare_ssim(gt_np, out_np, data_range=1.0, channel_axis=-1)
                totals[2] += lpips_loss_fn((output * 2 - 1).clamp(-1, 1), (T_t * 2 - 1).clamp(-1, 1)).mean().item()
                totals[4] += 1
                if rank == 0 and idx == 0:
                    os.makedirs(image_dir, exist_ok=True)
                    for name, img in (("input", I_t), ("output", output), ("gt", T_t)):
                        save_image(img, os.path.join(image_dir, f"seq0_frame{t}_{name}.png"))
    psnr, ssim, perceptual, elapsed, count = sum_across_ranks(totals, device)
    if count == 0:
        raise RuntimeError("Validation has no restored frames")
    return psnr/count, ssim/count, perceptual/count, elapsed/count


def save_checkpoint(path, epoch, base_model, optimizer):
    # Preserve checkpoint keys and avoid leaving a truncated latest file.
    tmp = path + ".tmp"
    torch.save({"epoch": epoch, "state_dict": base_model.state_dict(),
                "optimizer": optimizer.state_dict()}, tmp)
    os.replace(tmp, path)


def train(args, rank, world, device):
    if args.val_interval < 1 or args.batch_size < 1 or args.num_frames < 2 or args.epochs < 1:
        raise ValueError("Positive epochs, val_interval, batch_size and num_frames >= 2 required")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    # Same seed during dataset/model construction for consistent indexing across ranks.
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    run_name = args.run_name + "_" + datetime.now().strftime("%m-%d-%Y-%H-%M-%S") if rank == 0 else None
    if world > 1:
        shared = [run_name]
        dist.broadcast_object_list(shared, src=0)
        run_name = shared[0]
    run_path = os.path.join(args.log_path, run_name)
    writer = None
    if rank == 0:
        result_img_path, path_ckpt = create_log_folder(run_path)
        logging.basicConfig(filename=os.path.join(run_path, "training.log"), level=logging.INFO)
        writer = SummaryWriter(log_dir=run_path)
        print(f"DDP world={world}, local batch={args.batch_size}, global batch={world * args.batch_size}", flush=True)
        logging.info(f"world={world}, local_batch={args.batch_size}, global_batch={world * args.batch_size}")
    else:
        result_img_path = None
        path_ckpt = None
    # Only rank 0 writes files; other ranks never use its paths.
    best_score = 0
    if rank == 0:
        best_model_path = os.path.join(path_ckpt, "best_model.pth")
        latest_model_path = os.path.join(path_ckpt, "latest_model.pth")

    # Use the existing dataset interface, including the literal string 'None'.
    val_dataset = DataLoaderTurbVideo(root_dir=args.val_path, label_dir=args.val_label_dir,
        num_frames=args.num_frames, patch_size=args.patch_size, noise=0.0001, is_train=False)
    # Strided, non-padding split: every validation sample is evaluated exactly once.
    val_subset = Subset(val_dataset, range(rank, len(val_dataset), world))
    loader_options = dict(num_workers=args.num_workers, collate_fn=collate_fn)
    if args.num_workers > 0:
        # NCCL is not fork-safe. Spawn DataLoader workers instead.
        loader_options["multiprocessing_context"] = "spawn"
    val_loader = DataLoader(val_subset, batch_size=1, shuffle=False, drop_last=False, **loader_options)

    train_sampler = None
    if not args.eval_only:
        train_dataset = DataLoaderTurbVideo(root_dir=args.train_path, label_dir=args.train_label_dir,
            num_frames=args.num_frames, patch_size=args.patch_size, noise=0.0001,
            is_train=True, max_clips_per_video=1)
        if not len(train_dataset):
            raise RuntimeError("Empty training dataset")
        if world > 1:
            # Padding at most world-1 samples ensures equal steps on all ranks.
            train_sampler = DistributedSampler(train_dataset, num_replicas=world, rank=rank,
                                               shuffle=True, seed=42, drop_last=False)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
            shuffle=train_sampler is None, sampler=train_sampler, drop_last=False, **loader_options)

    base_model = TMT_MS(num_blocks=[2, 3, 3, 4], num_refinement_blocks=2,
                        warp_mode="all", n_frames=2, dim=args.tmt_dims).to(device)
    if args.resume_ckpt:
        if not os.path.isfile(args.resume_ckpt):
            raise FileNotFoundError(args.resume_ckpt)
        ckpt = torch.load(args.resume_ckpt, map_location="cpu")
        state_dict = ckpt.get("state_dict", ckpt)
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
        expected = base_model.state_dict()
        matched = {k: v for k, v in state_dict.items() if k in expected and expected[k].shape == v.shape}
        if not matched:
            raise RuntimeError("Checkpoint has no compatible parameters")
        base_model.load_state_dict(matched, strict=False)
        if rank == 0:
            print(f"Loaded checkpoint weights: {len(matched)}/{len(expected)} tensors; optimizer starts fresh")
    lpips_loss_fn = lpips.LPIPS(net="alex").to(device).eval()

    if args.eval_only:
        metrics = evaluate(base_model, val_loader, lpips_loss_fn, device, rank,
                           os.path.join(result_img_path, "eval_only") if rank == 0 else None, True)
        if rank == 0:
            psnr, ssim, lpips_val, duration = metrics
            msg = f"[EVAL ONLY] PSNR: {psnr:.4f}, SSIM: {ssim:.4f}, LPIPS: {lpips_val:.4f}, avg GPU latency: {duration:.4f} sec/frame"
            print(msg); logging.info(msg); writer.close()
        return

    model = TrainForward(base_model)
    if world > 1:
        # First time step has no history loss; some parameters can be unused.
        model = DDP(model, device_ids=[device.index], output_device=device.index,
                    find_unused_parameters=True)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    criterion = CharbonnierLoss()
    wavelet_criterion = dwtLoss(loss_weight=args.lambda_dwt, wkd_level=1, wkd_basis="haar").to(device)
    # YOLO was diagnostic only in DP. Skip it when no detection labels are supplied.
    yolo_model = None
    if args.train_label_dir and args.train_label_dir.lower() != "none":
        yolo_model = YOLO("/root/autodl-tmp/MitigationDetection/yolov8n.pt").to(device)
        yolo_model.eval()
    elif rank == 0:
        print("YOLO diagnostic disabled: no detection labels supplied")
    # Different per-rank augmentation RNGs after consistent initialization.
    torch.manual_seed(42 + rank)
    np.random.seed(42 + rank)
    random.seed(42 + rank)

    try:
        for epoch in range(args.epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            model.train()
            totals = [0.0] * 7  # total, charb, dwt, flow, frame count, YOLO sum/count
            for data in tqdm(train_loader, desc=f"Train {epoch+1}/{args.epochs}", disable=rank != 0):
                seqs, targets, metas = data
                if args.quick_val:
                    seqs, targets, metas = seqs[:1], targets[:1], metas[:1]
                full_seq = torch.stack(seqs, dim=0).to(device)
                target_seq = torch.stack(targets, dim=0).to(device)
                B, T = full_seq.shape[:2]
                check_equal_steps(B, T, device)
                if target_seq.shape != full_seq.shape:
                    raise RuntimeError(f"Target shape {target_seq.shape} != input shape {full_seq.shape}")
                output_history = []
                O_prev = full_seq[:, 0]
                for t in range(1, T):
                    I_t, T_t = full_seq[:, t], target_seq[:, t]
                    input_cat = torch.stack([O_prev, I_t], dim=2)  # B,C,2,H,W
                    optimizer.zero_grad()
                    output, flows = model(input_cat, len(output_history) if t > 1 else 0)
                    if output.shape != T_t.shape:
                        raise RuntimeError(f"Unexpected output {output.shape}; expected {T_t.shape}")
                    flow_loss = output.new_zeros(())
                    if t > 1:
                        for k, flow in enumerate(flows, 1):
                            flow_k = F.interpolate(flow[:, :, 0], size=output.shape[-2:], mode="bilinear", align_corners=True)
                            warped = flow_warp(output_history[-k], flow_k)
                            flow_loss = flow_loss + (0.5 ** k) * F.l1_loss(output, warped)
                    output_history.append(output.detach())
                    if len(output_history) > 3:
                        output_history.pop(0)
                    lambda_flow = 0.1 + 0.2 * (epoch / args.epochs)
                    charb_loss = torch.stack([criterion(output[b], T_t[b]) for b in range(B)]).mean()
                    dwt_loss = torch.stack([wavelet_criterion(output[b:b+1], T_t[b:b+1]) for b in range(B)]).mean()
                    loss = charb_loss + dwt_loss + lambda_flow * flow_loss
                    loss.backward()  # DDP synchronizes gradients at every time step
                    optimizer.step()
                    for i, value in enumerate((loss, charb_loss, dwt_loss, flow_loss)):
                        totals[i] += value.detach().item() * B
                    totals[4] += B
                    if t == T - 1 and yolo_model is not None:
                        resized = F.interpolate(output.detach(), size=(640, 640), mode="bilinear", align_corners=False).clamp(0, 1)
                        with torch.no_grad():
                            predictions = yolo_model.predict(resized, verbose=False, device=device)
                            if len(predictions) != B:
                                raise RuntimeError("YOLO result count does not match local batch size")
                            for b, result in enumerate(predictions):
                                video_id = metas[b]["image_id"][0]
                                label_path = os.path.join(args.train_label_dir, f"{video_id:012d}.txt")
                                labels = load_yolo_labels(label_path, output.shape[-2:], device)
                                boxes = result.boxes
                                pred = torch.zeros((0, 6), device=device) if boxes is None or boxes.xyxy is None else torch.cat([boxes.xyxy, boxes.conf[:, None], boxes.cls[:, None]], dim=1).to(device)
                                totals[5] += person_detection_loss(pred, labels).item()
                                totals[6] += 1
                    O_prev = I_t.detach() if t % 3 == 0 else output.detach()
                if args.quick_val:
                    break
            total, charb, dwt, flow, count, yolo, yolo_count = sum_across_ranks(totals, device)
            if not count:
                raise RuntimeError("No training frames processed")
            scheduler.step()
            if rank == 0:
                msg = f"[Train@Epoch {epoch+1}] Avg charb: {charb/count:.4f}, dwt: {dwt/count:.4f}, flow: {flow/count:.4f}, yolo: {yolo/max(1,yolo_count):.4f}, total: {total/count:.4f}"
                print(msg, flush=True); logging.info(msg)
                for name, value in (("Loss", total/count), ("Charb", charb/count), ("DWT", dwt/count), ("Flow", flow/count)):
                    writer.add_scalar(f"Train/{name}", value, epoch)
                if yolo_count:
                    writer.add_scalar("Train/YOLO_Loss", yolo/yolo_count, epoch)
                save_checkpoint(latest_model_path, epoch, base_model, optimizer)
                logging.info(f"Latest model saved for epoch {epoch+1}")
            if (epoch+1) % args.val_interval == 0 or epoch+1 == args.epochs:
                # Match rank-0 buffers before unwrapped evaluation (if any buffers exist).
                if world > 1:
                    for buffer in base_model.buffers():
                        if buffer.numel():
                            dist.broadcast(buffer, src=0)
                metrics = evaluate(base_model, val_loader, lpips_loss_fn, device, rank,
                    os.path.join(result_img_path, f"epoch{epoch}") if rank == 0 else None)
                if rank == 0:
                    psnr, ssim, lpips_val, _ = metrics
                    msg = f"[Val@Epoch {epoch+1}] PSNR: {psnr:.4f}, SSIM: {ssim:.4f}, LPIPS: {lpips_val:.4f}"
                    print(msg, flush=True); logging.info(msg)
                    for name, value in (("PSNR", psnr), ("SSIM", ssim), ("LPIPS", lpips_val)):
                        writer.add_scalar(f"Val/{name}", value, epoch)
                    if psnr + ssim > best_score:
                        best_score = psnr + ssim
                        save_checkpoint(best_model_path, epoch, base_model, optimizer)
                        print(f"Best model saved at epoch {epoch+1}", flush=True)
            if world > 1:
                dist.barrier()
    finally:
        if writer is not None:
            writer.close()


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:32")
    args = get_args()
    try:
        rank, world, device = setup_distributed()
        train(args, rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
