#!/usr/bin/env python3
"""Temporal fusion, level [C]: post-hoc polyline map memory.

No training, no extra parameters. Per-frame polylines are lifted into a local
world frame with the frame's pose, associated with existing tracks, merged, and
expired after a few unseen frames. This is the map-accumulation form of temporal
fusion, which is the right one for our data: frames are ~20 m apart, so the
overlap is large and per-frame predictions are noisy and short.

Reports, for the raw per-frame stream and for the fused stream:

  jitter   mean displacement (m) of a matched lane's points between consecutive
           frames, measured in the world frame (ego-motion already removed).
           This is the flicker the planner would see.
  recall   fraction of GT lanes matched by a prediction within 0.5 / 1.0 m
  tracks   number of tracks, mean age (frames), mean length (m)

  temporal_memory.py --cache ~/wato/vector_cache --gt ~/wato/vector_gt/vector_gt.jsonl \
      --ckpt ~/wato/vector_runs/v1/head_best.pth --sessions test5
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path.cwd()))
from tools.vector_targets import CLASS_NAMES, VectorTargets  # noqa: E402
from mmdet3d.models.heads.vector import VectorMapHead  # noqa: E402

NUM_CLASSES = len(CLASS_NAMES) + 1


def chamfer(a, b):
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return 0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean())


def to_world(pts, utm, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    r = np.array([[c, -s], [s, c]])
    return pts @ r.T + np.asarray(utm)


def assoc(polys, tracks, radius=2.5):
    """Greedy nearest association of polylines to existing tracks."""
    used, pairs = set(), []
    for i, p in enumerate(polys):
        best, bd = None, radius
        for j, t in enumerate(tracks):
            if j in used:
                continue
            d = chamfer(p, t["pts"])
            if d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            pairs.append((i, best, bd))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="/users/gnakamot/wato/map_dataset/manifest.json")
    ap.add_argument("--sessions", default="test5")
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--points", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--expire", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cache = pathlib.Path(args.cache).expanduser()
    index = json.loads((cache / "index.json").read_text())
    feats = np.load(cache / "features.npy", mmap_mode="r")
    poses = {r["id"]: (tuple(r["utm"]), float(r["yaw"]))
             for r in json.loads(open(args.manifest).read())}
    gt = VectorTargets(args.gt, k=args.points)

    head = VectorMapHead(in_channels=feats.shape[1], d=256, num_queries=args.queries,
                         num_points=args.points, num_classes=NUM_CLASSES,
                         extent=50.0).to(args.device)
    head.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    head.eval()

    want = set(args.sessions.split(","))
    seq = [r for r in index if r["session"] in want]

    raw_hits = {0.5: [0, 0], 1.0: [0, 0]}
    mem_hits = {0.5: [0, 0], 1.0: [0, 0]}
    raw_jit, mem_jit = [], []
    prev_raw, prev_mem = {}, {}
    tracks, n_tracks, ages, lengths = [], 0, [], []

    with torch.no_grad():
        for r in seq:
            f = torch.from_numpy(np.asarray(feats[[r["i"]]])).float().to(args.device)
            out = head(f)
            pts = out["points"][0].cpu().numpy()
            pr = out["logits"][0].softmax(-1).cpu().numpy()
            cls, conf = pr.argmax(-1), pr.max(-1)
            keep = [(pts[q], cls[q]) for q in range(len(cls))
                    if cls[q] != len(CLASS_NAMES) and conf[q] > args.conf]
            raw = [p for p, _ in keep]
            utm, yaw = poses[r["id"]]
            raw_w = [to_world(p, utm, yaw) for p in raw]

            # --- memory: associate, merge, expire (no parameter, pure geometry)
            for i, j, _ in assoc(raw_w, tracks):
                t = tracks[j]
                # the published track only moves by the EMA weight of the update:
                # that is the effective frame-to-frame motion a planner sees
                mem_jit.append(0.3 * float(np.linalg.norm(t["pts"] - raw_w[i], axis=1).mean()))
                t["pts"] = 0.7 * t["pts"] + 0.3 * raw_w[i]
                t["age"] += 1
                t["seen"] = r["i"]
            matched = {i for i, _, _ in assoc(raw_w, tracks)}
            for i, p in enumerate(raw_w):
                if i not in matched:
                    tracks.append({"pts": p, "age": 1, "seen": r["i"]})
                    n_tracks += 1
            tracks = [t for t in tracks if r["i"] - t["seen"] <= args.expire]

            gp, gl, _, _ = gt.get(r["id"])
            for g in range(len(gp)):
                gtw = to_world(gp[g], utm, yaw)
                for t in (0.5, 1.0):
                    raw_hits[t][1] += 1
                    mem_hits[t][1] += 1
                    if raw_w:
                        raw_hits[t][0] += int(min(chamfer(p, gtw) for p in raw_w) < t)
                    if tracks:
                        mem_hits[t][0] += int(min(chamfer(p, gtw) for p in
                                                   [x["pts"] for x in tracks]) < t)
                # jitter: move the previous frame's matched lane into this frame
                if g in prev_raw and raw_w:
                    cur = min(raw_w, key=lambda p: chamfer(p, gtw))
                    raw_jit.append(chamfer(cur, prev_raw[g]))
                    prev_raw[g] = cur
                else:
                    prev_raw.setdefault(g, min(raw_w, key=lambda p: chamfer(p, gtw))
                                        if raw_w else gtw)

            for t in tracks:
                if t["age"] >= 3:
                    ages.append(t["age"])
                    lengths.append(float(np.linalg.norm(np.diff(t["pts"], axis=0),
                                                        axis=1).sum()))

    def rep(name, hits, jit):
        print(f"{name:10s} recall@0.5 {hits[0.5][0] / max(1, hits[0.5][1]):.3f}   "
              f"@1.0 {hits[1.0][0] / max(1, hits[1.0][1]):.3f}   "
              f"jitter {np.mean(jit) if jit else float('nan'):.3f} m")

    print(f"\nframes {len(seq)}  tracks {n_tracks}  "
          f"mean age {np.mean(ages) if ages else 0:.1f} frames  "
          f"mean length {np.mean(lengths) if lengths else 0:.1f} m")
    rep("per-frame", raw_hits, raw_jit)
    rep("+ memory", mem_hits, mem_jit)


if __name__ == "__main__":
    main()
