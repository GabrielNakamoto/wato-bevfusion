#!/usr/bin/env python3
"""Evaluate a checkpoint on a held-out Eve session against lanelet2 masks.

Reports per-class IoU at 0.5 and mIoU@max (best threshold per class, the official
BEVFusion convention), restricted to cells where the lanelet map actually provides
labels -- unmapped ground must not be scored as "not drivable".

  eval_eve_map.py --cfg configs/dualhead/finetune_eve_map.yaml \
      --ckpt runs/<run>/latest.pth --sessions test5 [--max-frames 40]
"""
import argparse
import pathlib
import sys

import numpy as np
import torch
import yaml

from mmcv.parallel import DataContainer as DC
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model

CLASSES = ["drivable_area", "ped_crossing", "walkway", "stop_line",
           "carpark_area", "divider"]
SUPERVISED = ["drivable_area", "ped_crossing", "divider", "stop_line"]
THRS = np.arange(0.02, 0.71, 0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sessions", default="test5")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--gpu", default="cuda:0")
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path.cwd()))
    from mmdet3d.datasets.eve_map_dataset import EveMapDataset  # noqa: E402

    cfg = yaml.safe_load(open(args.cfg))
    model = build_model(cfg["model"], train_cfg=None, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu", strict=False)
    model.to(args.gpu).eval()

    root = cfg["data"]["val"]["root"]
    ds = EveMapDataset(root=root, sessions=[s for s in args.sessions.split(",")],
                       is_train=False, test_mode=True)
    n = len(ds) if not args.max_frames else min(len(ds), args.max_frames)
    print(f"evaluating {n} frames on {args.gpu}")

    # accumulate per class: TP/FP/FN at each threshold, over valid cells only
    tp = {c: np.zeros(len(THRS)) for c in SUPERVISED}
    fp = {c: np.zeros(len(THRS)) for c in SUPERVISED}
    fn = {c: np.zeros(len(THRS)) for c in SUPERVISED}
    present = {c: 0 for c in SUPERVISED}

    for i in range(n):
        s = ds[i]
        batch = {}
        for k, v in s.items():
            # NB: tensors also expose .data, so test for tensors first
            if torch.is_tensor(v):
                batch[k] = v.unsqueeze(0).to(args.gpu)
            elif isinstance(v, DC):
                d = v.data
                if k == "points":
                    batch[k] = [d.to(args.gpu)]      # voxelize wants (N,5) per sample
                else:
                    batch[k] = [d]
            else:
                batch[k] = [v]
        with torch.no_grad():
            out = model(return_loss=False, **batch)[0]
        prob = out["masks_bev"].float().cpu().numpy()

        rec = ds.records[i]
        mask = np.load(pathlib.Path(root) / "masks" / f"{rec['id']}.npz",
                       allow_pickle=True)
        valid = mask["valid"].astype(bool) if "valid" in mask else np.ones_like(prob[0], bool)
        for c in SUPERVISED:
            gt = (mask[c] > 0).astype(bool) & valid
            if gt.sum() == 0:
                continue
            present[c] += 1
            p = prob[CLASSES.index(c)]
            for ti, t in enumerate(THRS):
                pred = (p > t) & valid
                tp[c][ti] += int((pred & gt).sum())
                fp[c][ti] += int((pred & ~gt).sum())
                fn[c][ti] += int((~pred & gt).sum())
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{n} frames", flush=True)

    print(f"\n{'class':15s} {'IoU@0.5':>8s} {'best_thr':>8s} {'IoU@best':>9s} {'frames':>7s}")
    best_ious = []
    for c in SUPERVISED:
        if present[c] == 0:
            print(f"{c:15s} {'-':>8s} {'-':>8s} {'-':>9s} {0:7d}")
            continue
        iou = tp[c] / np.maximum(tp[c] + fp[c] + fn[c], 1)
        i05 = np.argmin(np.abs(THRS - 0.5))
        bi = int(np.argmax(iou))
        best_ious.append(iou[bi])
        print(f"{c:15s} {iou[i05]:8.3f} {THRS[bi]:8.2f} {iou[bi]:9.3f} {present[c]:7d}")
    if best_ious:
        print(f"\nmIoU@max (4 supervised classes) = {np.mean(best_ious):.4f}")
        print("  (nuScenes in-domain reference for these classes: "
              "drivable .735, ped .350, divider .319, stop_line .232)")


if __name__ == "__main__":
    main()
