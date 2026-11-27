#!/usr/bin/env python3
"""Cache BEV features from the fine-tuned BEVFusion trunk, once.

A vector head only needs the BEV feature grid, not the whole model. Computing it
once turns vector-head training into a tiny, fast problem (the trunk forward is
~100 ms/frame; the head trains on cached tensors). This is what makes a smoke
run on 556 frames take minutes instead of hours.

Features are the exact input to the map head:  `transform(decoder-neck output)`,
i.e. 200x200 at 0.5 m in the ego frame -- the same grid the segmentation head
and the planner use.

  precompute_bev_features.py --cfg configs/dualhead/finetune_eve_map_v3.yaml \
      --ckpt runs/<run>/latest.pth --out ~/wato/vector_cache --dtype float16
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


def to_batch(sample, gpu):
    batch = {}
    for k, v in sample.items():
        if torch.is_tensor(v):
            batch[k] = v.unsqueeze(0).to(gpu)
        elif isinstance(v, DC):
            d = v.data
            batch[k] = [d.to(gpu)] if k == "points" else [d]
        else:
            batch[k] = [v]
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sessions", default="")     # comma list; empty = all
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path.cwd()))
    from mmdet3d.datasets.eve_map_dataset import EveMapDataset  # noqa: E402

    cfg = Config.fromfile(args.cfg)
    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu", strict=False)
    model.to(args.gpu).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    root = cfg.data.val.root
    sessions = [s for s in args.sessions.split(",") if s] or None
    ds = EveMapDataset(root=root, sessions=sessions, is_train=False, test_mode=True)
    n = min(len(ds), args.max_frames) if args.max_frames else len(ds)
    print(f"frames: {n}", flush=True)

    head = model.heads["map"]
    cap = {}

    def grab(_m, inp):
        x = inp[0]
        # the eval path hands the head a per-sample list of feature tensors
        if isinstance(x, (list, tuple)):
            x = x[0]
        if x.dim() == 3:
            x = x.unsqueeze(0)
        cap["x"] = x.detach()

    handle = head.register_forward_pre_hook(grab)
    feat_shape = None
    out_dir = pathlib.Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    index, arr = [], None

    for i in range(n):
        batch = to_batch(ds[i], args.gpu)
        with torch.no_grad():
            model(return_loss=False, **batch)          # fills cap["x"]
            feat = head.transform(cap["x"])            # (1, C, 200, 200)
        if arr is None:
            c, h, w = feat.shape[1:]
            feat_shape = (n, c, h, w)
            arr = np.lib.format.open_memmap(
                out_dir / "features.npy", mode="w+",
                dtype=np.dtype(args.dtype), shape=feat_shape)
            print(f"feature tensor {feat_shape} "
                  f"({np.prod(feat_shape) * np.dtype(args.dtype).itemsize / 2**30:.1f} GiB)",
                  flush=True)
        arr[i] = feat[0].to(getattr(torch, args.dtype)).cpu().numpy()
        index.append({"i": i, "id": ds.records[i]["id"], "session": ds.records[i]["session"]})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{n}", flush=True)

    handle.remove()
    arr.flush()
    (out_dir / "index.json").write_text(json.dumps(index))
    print(f"wrote {out_dir}/features.npy {feat_shape} and {len(index)} index entries")


if __name__ == "__main__":
    main()
