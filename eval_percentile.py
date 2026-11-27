#!/usr/bin/env python3
"""Does the drivable head rank cells correctly, even though it is miscalibrated?

Fixed thresholds fail (no threshold is both precise and complete). If the
*ranking* of cells by probability is informative, a per-frame percentile
threshold recovers a usable mask with no retraining at all.

For each frame we take the top X% of valid cells by drivable probability and
score against GT, for X in a grid. Compare with the fixed-threshold numbers:

  * if IoU/F1 at some X clearly beats the fixed-threshold result, the model's
    ordering is fine and only calibration is broken -> cheap fix
  * if all X stay near the all-valid ceiling, the probabilities carry no
    ordering information -> the head has learned nothing (retraining needed)

  eval_percentile.py --cfg ... --ckpt ... --root ... --sessions ...
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

from mmcv import Config
from mmcv.parallel import DataContainer as DC
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model

CLASSES = ["drivable_area", "ped_crossing", "walkway", "stop_line",
           "carpark_area", "divider"]
PCTS = [5, 10, 15, 20, 25, 30, 40, 50, 60, 70]


def to_batch(sample, gpu):
    b = {}
    for k, v in sample.items():
        if torch.is_tensor(v):
            b[k] = v.unsqueeze(0).to(gpu)
        elif isinstance(v, DC):
            d = v.data
            b[k] = [d.to(gpu)] if k == "points" else [d]
        else:
            b[k] = [v]
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--sessions", default="test5")
    ap.add_argument("--cls", default="drivable_area")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--gpu", default="cuda:0")
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path.cwd()))
    from mmdet3d.datasets.eve_map_dataset import EveMapDataset  # noqa: E402

    cfg = Config.fromfile(args.cfg)
    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu", strict=False)
    model.to(args.gpu).eval()

    root = args.root or cfg.data.val.root
    ds = EveMapDataset(root=root, sessions=args.sessions.split(","),
                       is_train=False, test_mode=True)
    n = min(len(ds), args.max_frames) if args.max_frames else len(ds)
    ci = CLASSES.index(args.cls)
    print(f"{n} frames, class {args.cls}, from {args.sessions}", flush=True)

    tp = np.zeros(len(PCTS)); fp = np.zeros(len(PCTS)); fn = np.zeros(len(PCTS))
    gt_tot = 0; valid_tot = 0; pred_frac = np.zeros(len(PCTS))
    for i in range(n):
        with torch.no_grad():
            out = model(return_loss=False, **to_batch(ds[i], args.gpu))[0]
        p = out["masks_bev"].float().cpu().numpy()
        p = p[0] if p.ndim == 4 else p
        rec = ds.records[i]
        m = np.load(pathlib.Path(root) / "masks" / f"{rec['id']}.npz", allow_pickle=True)
        valid = m["valid"].astype(bool) if "valid" in m else np.ones((200, 200), bool)
        g = (m[args.cls] > 0) & valid
        if g.sum() == 0:
            continue
        gt_tot += int(g.sum()); valid_tot += int(valid.sum())
        pr = p[ci][valid]
        for k, pct in enumerate(PCTS):
            thr = np.quantile(pr, 1.0 - pct / 100.0)
            q = (p[ci] > thr) & valid
            tp[k] += int((q & g).sum()); fp[k] += int((q & ~g).sum()); fn[k] += int((~q & g).sum())
            pred_frac[k] += float(q.sum()) / max(1, g.sum())
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    print(f"\nGT {args.cls} = {100.0 * gt_tot / max(1, valid_tot):.1f}% of valid cells")
    print(f"\n{'top%':>5s} {'IoU':>6s} {'P':>6s} {'R':>6s} {'F1':>6s} {'pred/gt':>8s}")
    best = (-1, None)
    for k, pct in enumerate(PCTS):
        iou = tp[k] / max(tp[k] + fp[k] + fn[k], 1)
        prec = tp[k] / max(tp[k] + fp[k], 1)
        rec = tp[k] / max(tp[k] + fn[k], 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        print(f"{pct:5d} {iou:6.3f} {prec:6.3f} {rec:6.3f} {f1:6.3f} "
              f"{pred_frac[k] / max(1, n):8.2f}")
        if iou > best[0]:
            best = (iou, pct)
    print(f"\nbest percentile threshold: top {best[1]}% -> IoU {best[0]:.3f}")
    print("  (fixed-threshold reference: IoU@0.5 ~0.20, IoU@max = flood ceiling)")


if __name__ == "__main__":
    main()
