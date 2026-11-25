#!/usr/bin/env python3
"""Dump one real segmentation-head input (the fuser output, 1x512x128x128).

Parity on `torch.randn` is a worst case for interpolation differences; the
deployed comparison should use an input that looks like the real thing.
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
    ap.add_argument("--out", default="qat/head_input.npy")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--gpu", default="cuda:0")
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path.cwd()))
    from mmdet3d.datasets.eve_map_dataset import EveMapDataset  # noqa: E402

    cfg = Config.fromfile(args.cfg)
    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu", strict=False)
    model.to(args.gpu).eval()

    ds = EveMapDataset(root=cfg.data.val.root, is_train=False, test_mode=True)
    head = model.heads["map"]
    cap = {}

    def grab(_m, inp):
        x = inp[0]
        if isinstance(x, (list, tuple)):
            x = x[0]
        cap["x"] = x.detach()

    h = head.register_forward_pre_hook(grab)
    with torch.no_grad():
        model(return_loss=False, **to_batch(ds[args.frame], args.gpu))
    h.remove()
    x = cap["x"].float().cpu().numpy()
    np.save(args.out, x)
    print(f"saved {args.out} {x.shape} {x.dtype}  "
          f"mean {x.mean():.4f} std {x.std():.4f} min {x.min():.3f} max {x.max():.3f}")


if __name__ == "__main__":
    main()
