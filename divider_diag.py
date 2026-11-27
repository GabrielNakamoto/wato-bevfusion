#!/usr/bin/env python3
"""Why is the divider class stuck at IoU 0.055? Separate the three suspects.

For the divider class on the held-out session this reports, at the model's best
threshold:

  std            plain IoU (what the tables report)
  tol1 / tol2    IoU with the GT line dilated by 0.5 m / 1.0 m -- how good the
                 prediction is *spatially*, independent of 1-pixel alignment
  oracle         best whole-frame (dx,dy) shift of the prediction, per frame --
                 an upper bound on what fixing a calibration offset would give
  gt_shift1/2    IoU of the GT against itself shifted by 1/2 px -- the ceiling
                 imposed by rasterising a thin line onto a 0.5 m grid

If gt_shift1 is ~0.35 and tol1 ≫ std, the model is localising well and the
metric/resolution is what is failing. If oracle ≫ std, the error is a
systematic offset (calibration or label geometry), not a detection failure.
"""
import argparse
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
THRS = np.arange(0.02, 0.71, 0.02)


def dilate(m, k):
    if k == 0:
        return m
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return (torch.nn.functional.max_pool2d(t, 2 * k + 1, 1, k)[0, 0].numpy() > 0)


def shift(m, dx, dy):
    out = np.zeros_like(m)
    h, w = m.shape
    ys0, ys1 = max(0, dy), min(h, h + dy)
    xs0, xs1 = max(0, dx), min(w, w + dx)
    out[ys0:ys1, xs0:xs1] = m[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/dualhead/finetune_eve_map_v3.yaml")
    ap.add_argument("--ckpt", default="runs/run-7984145a-f31a63d7/epoch_40.pth")
    ap.add_argument("--cls", default="divider")
    ap.add_argument("--sessions", default="test5")
    ap.add_argument("--gpu", default="cuda:0")
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path.cwd()))
    from mmdet3d.datasets.eve_map_dataset import EveMapDataset  # noqa: E402

    cfg = Config.fromfile(args.cfg)
    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu", strict=False)
    model.to(args.gpu).eval()

    root = cfg.data.val.root
    ds = EveMapDataset(root=root, sessions=args.sessions.split(","),
                       is_train=False, test_mode=True)
    ci = CLASSES.index(args.cls)

    probs, gts, valids, widths = [], [], [], []
    for i in range(len(ds)):
        s = ds[i]
        batch = {}
        for k, v in s.items():
            if torch.is_tensor(v):
                batch[k] = v.unsqueeze(0).to(args.gpu)
            elif isinstance(v, DC):
                batch[k] = [v.data.to(args.gpu)] if k == "points" else [v.data]
            else:
                batch[k] = [v]
        with torch.no_grad():
            out = model(return_loss=False, **batch)[0]
        p = out["masks_bev"].float().cpu().numpy()
        p = p[0] if p.ndim == 4 else p
        m = np.load(pathlib.Path(root) / "masks" / f"{ds.records[i]['id']}.npz",
                    allow_pickle=True)
        valid = m["valid"].astype(bool) if "valid" in m else np.ones((200, 200), bool)
        g = (m[args.cls] > 0) & valid
        if g.sum() == 0:
            continue
        probs.append(p[ci]); gts.append(g); valids.append(valid)
        widths.append(g.sum() / max(1.0, _perimeter(g)))
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(ds)}", flush=True)

    print(f"\n{args.cls}: {len(gts)} scored frames")

    # best global threshold by plain IoU
    best_thr, best_iou = 0.3, -1
    for t in THRS:
        tp = fp = fn = 0.0
        for p, g, v in zip(probs, gts, valids):
            pr = (p > t) & v
            tp += (pr & g).sum(); fp += (pr & ~g).sum(); fn += (~pr & g).sum()
        i = tp / max(tp + fp + fn, 1)
        if i > best_iou:
            best_thr, best_iou = t, i

    preds = [(p > best_thr) & v for p, v in zip(probs, valids)]
    std = np.mean([iou(pr, g) for pr, g in zip(preds, gts)])
    tol1 = np.mean([iou(dilate(pr, 1), dilate(g, 1)) for pr, g in zip(preds, gts)])
    tol2 = np.mean([iou(dilate(pr, 2), dilate(g, 2)) for pr, g in zip(preds, gts)])
    cov1 = np.mean([np.logical_and(pr, dilate(g, 1)).sum() / max(g.sum(), 1)
                    for pr, g in zip(preds, gts)])

    oracle = []
    for pr, g, v in zip(preds, gts, valids):
        best = max(iou(shift(pr, dx, dy), g)
                   for dx in (-2, -1, 0, 1, 2) for dy in (-2, -1, 0, 1, 2))
        oracle.append(best)

    gs1 = np.mean([iou(shift(g, 1, 0), g) for g in gts])
    gs2 = np.mean([iou(shift(g, 2, 0), g) for g in gts])

    print(f"threshold              {best_thr:.2f}")
    print(f"IoU std                {std:.3f}")
    print(f"IoU tol 0.5 m (dil 1)  {tol1:.3f}    recall within 0.5 m {cov1:.3f}")
    print(f"IoU tol 1.0 m (dil 2)  {tol2:.3f}")
    print(f"IoU oracle shift       {np.mean(oracle):.3f}    (best of +-2 px per frame)")
    print(f"GT vs itself shifted   {gs1:.3f} @1 px   {gs2:.3f} @2 px")
    print(f"GT mean pixels/frame   {np.mean([g.sum() for g in gts]):.0f}"
          f"   mean line width {np.mean(widths) * 200:.1f} px at 200x200")


def _perimeter(g):
    """Rough perimeter estimate from boundary pixels."""
    e = g.astype(np.int8)
    b = np.zeros_like(e)
    b[:-1, :] |= e[:-1, :] != e[1:, :]
    b[:, :-1] |= e[:, :-1] != e[:, 1:]
    return float(b.sum())


if __name__ == "__main__":
    main()
