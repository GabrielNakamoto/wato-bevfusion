#!/usr/bin/env python3
"""Honest free-space evaluation of the fine-tuned BEV map head.

IoU@max with valid-cell masking can flatter a model that simply paints most of
the mapped area, so this reports what a planner actually cares about:

  at threshold 0.5 : IoU, precision, recall, F1
  best-F1          : threshold that maximises F1, and the F1/IoU there
  recall@5%FPR     : fraction of drivable GT covered if we allow only 5% of the
                     predicted drivable area to be wrong -- the operating point a
                     costmap would use
  all-valid ceiling: IoU of "paint every valid cell". Any model at or below this
                     has learned nothing.

Per class, for the four supervised classes, on a held-out session.
"""
import argparse
import json
import os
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
SUPERVISED = ["drivable_area", "ped_crossing", "divider", "stop_line"]
THRS = np.arange(0.02, 0.91, 0.02)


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
    ap.add_argument("--sessions", default="test5")
    ap.add_argument("--root", default=None, help="override cfg.data.val.root")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--out", default=None)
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
    print(f"{n} frames from {args.sessions}  ({pathlib.Path(args.ckpt).name})", flush=True)

    tp = {c: np.zeros(len(THRS)) for c in SUPERVISED}
    fp = {c: np.zeros(len(THRS)) for c in SUPERVISED}
    fn = {c: np.zeros(len(THRS)) for c in SUPERVISED}
    gtv = {c: 0 for c in SUPERVISED}          # GT positives
    valid_tot = 0
    present = {c: 0 for c in SUPERVISED}

    for i in range(n):
        s = ds[i]
        with torch.no_grad():
            out = model(return_loss=False, **to_batch(s, args.gpu))[0]
        p = out["masks_bev"].float().cpu().numpy()
        p = p[0] if p.ndim == 4 else p
        rec = ds.records[i]
        m = np.load(pathlib.Path(root) / "masks" / f"{rec['id']}.npz", allow_pickle=True)
        valid = m["valid"].astype(bool) if "valid" in m else np.ones((200, 200), bool)
        valid_tot += int(valid.sum())
        for c in SUPERVISED:
            if c not in m:
                continue
            g = (m[c] > 0) & valid
            gtv[c] += int(g.sum())
            if g.sum() == 0:
                continue
            present[c] += 1
            pr = p[CLASSES.index(c)]
            for ti, t in enumerate(THRS):
                q = (pr > t) & valid
                tp[c][ti] += int((q & g).sum())
                fp[c][ti] += int((q & ~g).sum())
                fn[c][ti] += int((~q & g).sum())
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    print(f"\nvalid cells total {valid_tot}  "
          f"(drivable GT is {100.0 * gtv['drivable_area'] / max(1, valid_tot):.1f}% of valid)")
    print(f"\n{'class':14s} {'frames':>6s} {'IoU@.5':>7s} {'P@.5':>6s} {'R@.5':>6s} {'F1@.5':>6s} "
          f"{'bf1thr':>6s} {'F1best':>7s} {'R@5%FPR':>8s} {'IoUmax':>7s} {'all-valid':>9s}")

    rows = {}
    for c in SUPERVISED:
        if present[c] == 0:
            print(f"{c:14s} {0:6d}  (no GT positives)")
            continue
        iou = tp[c] / np.maximum(tp[c] + fp[c] + fn[c], 1)
        prec = tp[c] / np.maximum(tp[c] + fp[c], 1)
        rec = tp[c] / np.maximum(tp[c] + fn[c], 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
        i05 = int(np.argmin(np.abs(THRS - 0.5)))
        bi = int(np.argmax(f1))
        # recall at a 5% false-positive-rate operating point (per class)
        fpr = fp[c] / np.maximum(fp[c] + tp[c] + 1e-9, 1)
        ok = np.where(fpr <= 0.05)[0]
        r5 = rec[ok.min()] if len(ok) else float("nan")
        allvalid = gtv[c] / max(1, valid_tot)      # IoU of "paint every valid cell"
        rows[c] = dict(frames=present[c], iou05=float(iou[i05]), p05=float(prec[i05]),
                       r05=float(rec[i05]), f105=float(f1[i05]), bf1_thr=float(THRS[bi]),
                       f1_best=float(f1[bi]), iou_max=float(iou[bi]), r_at_5fpr=float(r5),
                       all_valid=float(allvalid), gt_frac=float(gtv[c] / max(1, valid_tot)))
        print(f"{c:14s} {present[c]:6d} {iou[i05]:7.3f} {prec[i05]:6.3f} {rec[i05]:6.3f} "
              f"{f1[i05]:6.3f} {THRS[bi]:6.2f} {f1[bi]:7.3f} {r5:8.3f} {iou[bi]:7.3f} "
              f"{allvalid:9.3f}")

    if args.out:
        json.dump(rows, open(args.out, "w"), indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
