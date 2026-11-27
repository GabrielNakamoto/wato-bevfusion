#!/usr/bin/env python3
"""Sanity check: does warping the previous BEV frame by ego-motion actually align it?

With ~20 m between frames the two feature maps overlap heavily, so a correct
warp must make them *more* similar than no warp. If it does not, the SE(2)
convention or the normalisation is wrong and temporal fusion would be noise.
"""
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path.cwd()))
from tools.temporal_utils import build_pose_table, relative_theta, warp_to_current  # noqa: E402

cache = pathlib.Path("/users/gnakamot/wato/vector_cache")
index = json.loads((cache / "index.json").read_text())
feats = np.load(cache / "features.npy", mmap_mode="r")
poses = build_pose_table("/users/gnakamot/wato/map_dataset/manifest.json")

for k in range(1, 4):
    a, b = index[k - 1], index[k]
    cur = torch.from_numpy(np.asarray(feats[[b["i"]]])).float()
    prev = torch.from_numpy(np.asarray(feats[[a["i"]]])).float()
    theta = relative_theta(poses[a["id"]], poses[b["id"]])
    warped = warp_to_current(prev, theta)
    d_raw = (cur - prev).abs().mean().item()
    d_warp = (cur - warped).abs().mean().item()
    print(f"{b['id'][-24:]:26s} |cur-prev| {d_raw:.5f}   |cur-warped| {d_warp:.5f}   "
          f"{'OK' if d_warp < d_raw else 'WORSE'}")
