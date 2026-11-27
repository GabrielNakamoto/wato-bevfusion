#!/usr/bin/env python3
"""Train the vector map head on cached BEVFusion features.

Cached features make this cheap: 556 frames x 512x200x200 fp16 is ~23 GiB in
RAM, and one epoch is a few seconds. Smoke first, then scale.

Matching and losses follow MapTR: per-frame Hungarian assignment on
(point L1 + class cost), focal/CE classification over queries with a background
slot, L1 on the matched polyline points.

Evaluation is the metric that matters for a planner, not raster IoU:
per-class recall of a GT lane matched within 0.5 m / 1.0 m (Chamfer), and the
mean Chamfer distance of the matches.

  train_vector.py --cache ~/wato/vector_cache --gt ~/wato/vector_gt/vector_gt.jsonl \
      --out ~/wato/vector_runs/smoke --epochs 40 [--max-frames 64]
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(pathlib.Path.cwd()))
from tools.vector_targets import BACKGROUND, CLASS_NAMES, VectorTargets  # noqa: E402
from tools.temporal_utils import (build_pose_table, relative_theta,  # noqa: E402
                                  warp_to_current)
from mmdet3d.models.heads.vector import VectorMapHead  # noqa: E402

NUM_CLASSES = len(CLASS_NAMES) + 1          # + background


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    """Standard DETR focal loss: downweights the many easy background queries."""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    a_t = alpha * targets + (1 - alpha) * (1 - targets)
    return (a_t * ce * (1 - p_t) ** gamma).mean()


def chamfer(a, b):
    """Symmetric mean nearest-neighbour distance between two (K,2) polylines."""
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return 0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean())


def match(points, logits, gt_pts, gt_lab):
    """Hungarian assignment for one frame. points (N,K,2), gt (G,K,2)."""
    n = points.shape[0]
    if len(gt_pts) == 0:
        return (torch.zeros(0, dtype=torch.long, device=points.device),
                (torch.full((n,), BACKGROUND, dtype=torch.long, device=points.device),
                 torch.zeros_like(points)))
    with torch.no_grad():
        # (N, G) mean L1 over points
        cost_pt = (points[:, None, :, :] - gt_pts[None, :, :, :]).abs().mean(dim=(2, 3))
        prob = logits.softmax(-1)[:, gt_lab]
        cost = cost_pt + 2.0 * (1.0 - prob)
        rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
    tgt_cls = torch.full((n,), BACKGROUND, dtype=torch.long, device=points.device)
    tgt_pts = torch.zeros_like(points)
    mask = torch.zeros(n, dtype=torch.bool, device=points.device)
    for r, c in zip(rows, cols):
        tgt_cls[r] = gt_lab[c]
        tgt_pts[r] = gt_pts[c]
        mask[r] = True
    return mask, (tgt_cls, tgt_pts)


def evaluate(head, feats, idx, gt, args, load_feats):
    head.eval()
    hits = {t: [0, 0] for t in (0.5, 1.0)}
    ch, geom = [], []
    per_cls = {c: [0, 0] for c in range(len(CLASS_NAMES))}
    with torch.no_grad():
        for j in range(0, len(idx), args.batch):
            f, fprev = load_feats(idx[j:j + args.batch])
            out = head(f, fprev)
            pts = out["points"].cpu().numpy()
            con = out["logits"].softmax(-1).cpu().numpy()
            cls = con.argmax(-1)
            conf = con.max(-1)
            hist = np.bincount(cls.ravel(), minlength=len(CLASS_NAMES) + 1)
            for bi, gi in enumerate(idx[j:j + args.batch]):
                gp, gl, _, _ = gt.get(gt_ids[gi])
                if len(gp) == 0:
                    continue
                # no confidence gate: with 4 classes an untrained head sits at
                # 0.25 and a hard cutoff silently reports zero recall
                preds = [(pts[bi, q], cls[bi, q]) for q in range(pts.shape[1])
                         if cls[bi, q] != BACKGROUND]
                for g in range(len(gp)):
                    for t in hits:
                        hits[t][1] += 1
                    cand = [p for p, c in preds if c == gl[g]]
                    # class-agnostic geometry check: is *any* query on the lane?
                    d_any = min(chamfer(pts[bi, q], gp[g]) for q in range(pts.shape[1]))
                    geom.append(d_any)
                    if not cand:
                        per_cls[gl[g]][1] += 1
                        continue
                    d = min(chamfer(p, gp[g]) for p in cand)
                    ch.append(d)
                    per_cls[gl[g]][1] += 1
                    for t in hits:
                        hits[t][0] += int(d < t)
                    if d < 0.5:
                        per_cls[gl[g]][0] += 1
    r05 = hits[0.5][0] / max(1, hits[0.5][1])
    r10 = hits[1.0][0] / max(1, hits[1.0][1])
    print(f"       [class histogram] " +
          "  ".join(f"{n}:{c}" for n, c in
                    zip(list(CLASS_NAMES) + ["bg"], hist.tolist())) +
          f"   mean conf {np.mean(conf):.2f}", flush=True)
    if geom:
        print(f"       [geometry-only] chamfer {np.mean(geom):.3f} m  "
              f"<0.5 m {np.mean([g < 0.5 for g in geom]):.2f}  "
              f"<1.0 m {np.mean([g < 1.0 for g in geom]):.2f}", flush=True)
    return r05, r10, (float(np.mean(ch)) if ch else float("nan")), per_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--points", type=int, default=20)
    ap.add_argument("--queries", type=int, default=64)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--train-sessions", default="oldbag,test3")
    ap.add_argument("--val-sessions", default="test5")
    ap.add_argument("--val-from-train", action="store_true",
                    help="validate on the training frames (sanity/overfit test)")
    ap.add_argument("--pos-weight", type=float, default=1.0,
                    help="scale the positive (matched query) classification loss")
    ap.add_argument("--temporal", action="store_true",
                    help="fuse the previous frame's features (warped by ego-motion)")
    ap.add_argument("--manifest", default="/users/gnakamot/wato/map_dataset/manifest.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cache = pathlib.Path(args.cache).expanduser()
    index = json.loads((cache / "index.json").read_text())
    global gt_ids
    gt_ids = {r["i"]: r["id"] for r in index}
    feats = np.load(cache / "features.npy", mmap_mode="r")
    gt = VectorTargets(args.gt, k=args.points)

    tr_s = set(args.train_sessions.split(","))
    va_s = set(args.val_sessions.split(","))
    tr = [r["i"] for r in index if r["session"] in tr_s]
    va = [r["i"] for r in index if r["session"] in va_s]
    if args.max_frames:
        tr = tr[: args.max_frames]
        va = tr[: max(1, min(8, len(tr)))] if args.val_from_train else va[: max(8, args.max_frames // 4)]
    print(f"train {len(tr)} frames, val {len(va)} frames, feat {feats.shape}", flush=True)

    torch.manual_seed(0)
    head = VectorMapHead(in_channels=feats.shape[1], d=256, num_queries=args.queries,
                         num_points=args.points, num_classes=NUM_CLASSES,
                         extent=50.0, temporal=args.temporal).to(args.device)

    # previous frame per cache index, for temporal fusion
    poses = build_pose_table(args.manifest) if args.temporal else {}
    pos_of = {r["i"]: k for k, r in enumerate(index)}
    prev_of = {}
    for k, r in enumerate(index):
        prev_of[r["i"]] = index[k - 1]["i"] if k > 0 and index[k - 1]["session"] == r["session"] else r["i"]

    def load_feats(bidx):
        cur = torch.from_numpy(np.asarray(feats[bidx])).float().to(args.device)
        if not args.temporal:
            return cur, None
        prevs = []
        for gi in bidx:
            pi = prev_of[gi]
            raw = torch.from_numpy(np.asarray(feats[[pi]])).float().to(args.device)
            theta = relative_theta(poses[gt_ids[pi]], poses[gt_ids[gi]])
            prevs.append(warp_to_current(raw, theta))
        return cur, torch.cat(prevs, dim=0)
    print(f"head params {sum(p.numel() for p in head.parameters()) / 1e6:.1f} M")
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out_dir = pathlib.Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for ep in range(args.epochs):
        head.train()
        perm = np.random.permutation(tr)
        tot, nb = 0.0, 0
        for j in range(0, len(perm), args.batch):
            bidx = perm[j:j + args.batch]
            f, fprev = load_feats(bidx)
            out = head(f, fprev)
            loss = 0.0
            for bi, gi in enumerate(bidx):
                gp, gl, _, _ = gt.get(gt_ids[gi])
                gpt = torch.from_numpy(gp).float().to(args.device)
                glt = torch.from_numpy(gl).long().to(args.device)
                mask, (tgt_cls, tgt_pts) = match(out["points"][bi], out["logits"][bi], gpt, glt)
                onehot = F.one_hot(tgt_cls, NUM_CLASSES).float()
                lg = out["logits"][bi]
                if mask.any():
                    # positives first-class: with ~12 of 128 queries matched, a
                    # flat focal loss over all queries just learns "background"
                    ce = (args.pos_weight * sigmoid_focal_loss(lg[mask], onehot[mask], alpha=0.5)
                          + 0.5 * sigmoid_focal_loss(lg[~mask], onehot[~mask]))
                else:
                    ce = sigmoid_focal_loss(lg, onehot)
                l1 = ((out["points"][bi][mask] - tgt_pts[mask]).abs().mean()
                      if mask.any() else torch.zeros((), device=args.device))
                loss = loss + ce + 5.0 * l1
            loss = loss / len(bidx)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            nb += 1
        sched.step()
        r05, r10, ch, per = evaluate(head, feats, va, gt, args, load_feats)
        print(f"epoch {ep + 1:3d}  loss {tot / max(1, nb):.3f}  "
              f"recall@0.5 {r05:.3f}  @1.0 {r10:.3f}  chamfer {ch:.3f} m", flush=True)
        if r05 > best:
            best = r05
            torch.save(head.state_dict(), out_dir / "head_best.pth")
    torch.save(head.state_dict(), out_dir / "head_last.pth")
    r05, r10, ch, per = evaluate(head, feats, va, gt, args, load_feats)
    print("\nfinal: recall@0.5 {:.3f}  @1.0 {:.3f}  chamfer {:.3f} m".format(r05, r10, ch))
    for c, (h, t) in per.items():
        print(f"  {CLASS_NAMES[c]:10s} recall@0.5 {h / max(1, t):.3f}  ({h}/{t})")


if __name__ == "__main__":
    gt_ids = {}
    main()  # gt_ids is populated from the cache index inside main()
