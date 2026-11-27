#!/usr/bin/env python3
"""Render a side-by-side clip: lanelet2 GT | epoch-22 map | Eve-fine-tuned map.

Three panels per frame on the same 100 m x 100 m BEV grid the map head uses
(200x200 @ 0.5 m, row = +y, col = +x, ego at centre):

  1. lanelet2 ground truth   (the rasteriser's masks -- our only supervision)
  2. epoch 22, un-finetuned  (shipped dual-head checkpoint: map + detections)
  3. epoch 22 + Eve fine-tune (map head only; detections still from epoch 22)

Panels are painted with a per-pixel argmax (display threshold 0.30) so no class
over-paints another; the numbers reported underneath use the official mIoU@max
convention (best threshold per class over a 0.02..0.70 sweep, valid cells only).

  render_clip.py --cfg configs/dualhead/finetune_eve_map_v3.yaml \
      --ckpt runs/<run>/epoch_40.pth --frames 50 --out clip/
"""
import argparse
import pathlib
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mmcv import Config
from mmcv.parallel import DataContainer as DC
from mmcv.runner import load_checkpoint
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.models import build_model

CLASSES = ["drivable_area", "ped_crossing", "walkway", "stop_line",
           "carpark_area", "divider"]
SUPERVISED = ["drivable_area", "ped_crossing", "divider", "stop_line"]
THRS = np.arange(0.02, 0.71, 0.02)
DISPLAY_THR = 0.30

MAP_COLOURS = {
    "drivable_area": (46, 204, 113),
    "ped_crossing": (241, 196, 15),
    "divider": (231, 76, 60),
    "stop_line": (52, 152, 219),
}
DET_CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer",
               "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
DET_COLOURS = {
    "car": (255, 145, 30), "truck": (255, 90, 40), "bus": (230, 30, 90),
    "trailer": (170, 170, 190), "construction_vehicle": (220, 200, 40),
    "pedestrian": (120, 230, 255), "motorcycle": (200, 120, 255),
    "bicycle": (150, 190, 255), "barrier": (200, 200, 200),
    "traffic_cone": (255, 130, 130),
}

W, H = 1680, 900
PANEL = 460
BG = (14, 16, 20)
PANEL_BG = (34, 37, 43)
INVALID = (22, 24, 28)


def font(size, bold=False):
    names = ["/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
             "/usr/share/fonts/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""),
             "/usr/share/fonts/truetype/liberation/LiberationSans%s.ttf" % ("-Bold" if bold else "")]
    for n in names:
        if pathlib.Path(n).exists():
            return ImageFont.truetype(n, size)
    return ImageFont.load_default()


def build(cfg_path, ckpt, gpu):
    cfg = Config.fromfile(cfg_path)      # Config, not dict: heads read
    model = build_model(cfg.model,       # train_cfg.assigner as an attribute
                        train_cfg=cfg.get("train_cfg"),
                        test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, ckpt, map_location="cpu", strict=False)
    return model.to(gpu).eval(), cfg


def to_batch(sample, gpu):
    batch = {}
    for k, v in sample.items():
        if torch.is_tensor(v):
            batch[k] = v.unsqueeze(0).to(gpu)
        elif isinstance(v, DC):
            d = v.data
            if k in ("metas", "img_metas"):
                # TransFusionHead.get_bboxes reads metas[0]["box_type_3d"]; the eve
                # dataset never needed it (map-only training), so inject it here
                if isinstance(d, dict):
                    d = dict(d, box_type_3d=LiDARInstance3DBoxes)
                elif isinstance(d, (list, tuple)):
                    d = [dict(m, box_type_3d=LiDARInstance3DBoxes) for m in d]
            batch[k] = [d.to(gpu)] if k == "points" else [d]
        else:
            batch[k] = [v]
    return batch


def gt_panel(gt, valid):
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = INVALID
    img[valid] = PANEL_BG
    for c in SUPERVISED:
        if c in gt:
            img[(gt[c] > 0) & valid] = MAP_COLOURS[c]
    return img


def pred_panel(prob, valid, thr=DISPLAY_THR):
    """Per-pixel argmax over the four supervised channels -> no class over-paints."""
    stack = np.stack([prob[CLASSES.index(c)] for c in SUPERVISED])
    best = stack.argmax(0)
    top = stack.max(0)
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = INVALID
    img[valid] = PANEL_BG
    for ci, c in enumerate(SUPERVISED):
        img[(best == ci) & (top > thr) & valid] = MAP_COLOURS[c]
    return img


def draw_boxes(draw, boxes, scores, labels, scale, ox, oy, res=0.5, extent=50.0):
    for b, s, l in zip(boxes, scores, labels):
        if s < 0.32:
            continue
        x, y, yaw = float(b[0]), float(b[1]), float(b[6])
        dx, dy = float(b[3]), float(b[4])
        if abs(x) > extent or abs(y) > extent:
            continue
        cx = ox + (x + extent) / res * scale
        cy = oy + (extent - y) / res * scale
        hx, hy = dx / res * scale / 2, dy / res * scale / 2
        c, sn = np.cos(yaw), np.sin(yaw)
        pts = [(cx + sx * hx * c - sy * hy * sn, cy + sx * hx * sn + sy * hy * c)
               for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        name = DET_CLASSES[l] if 0 <= l < len(DET_CLASSES) else str(l)
        col = DET_COLOURS.get(name, (255, 255, 255))
        draw.line(pts + [pts[0]], fill=col, width=2)


def legend(d, x, y, f_head, f_item):
    d.text((x, y), "lanelet2 / map classes", fill=(190, 196, 208), font=f_head)
    yy = y + 24
    for c in SUPERVISED:
        d.rectangle([x, yy, x + 16, yy + 16], fill=MAP_COLOURS[c])
        d.text((x + 24, yy), c, fill=(222, 226, 234), font=f_item)
        yy += 22
    d.rectangle([x, yy, x + 16, yy + 16], outline=(110, 116, 126))
    d.text((x + 24, yy), "unmapped (not scored)", fill=(150, 156, 168), font=f_item)

    x2 = x + 235
    d.text((x2, y), "detections (epoch 22)", fill=(190, 196, 208), font=f_head)
    yy = y + 24
    for c in ["car", "truck", "bus", "pedestrian", "traffic_cone"]:
        d.rectangle([x2, yy + 3, x2 + 16, yy + 13], outline=DET_COLOURS[c], width=2)
        d.text((x2 + 24, yy), c, fill=(222, 226, 234), font=f_item)
        yy += 22


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--det-cfg", default="configs/dualhead/a5_staged.yaml")
    ap.add_argument("--det-ckpt",
                    default="/users/gnakamot/wato/runs/a5_full_20261114_2243/epoch_22.pth")
    ap.add_argument("--sessions", default="test5")
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--gpu", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path.cwd()))
    from mmdet3d.datasets.eve_map_dataset import EveMapDataset  # noqa: E402

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ft_model, cfg = build(args.cfg, args.ckpt, args.gpu)
    det_model, _ = build(args.det_cfg, args.det_ckpt, args.gpu)

    root = cfg.data.val.root
    ds = EveMapDataset(root=root, sessions=args.sessions.split(","),
                       is_train=False, test_mode=True)
    idxs = list(range(0, len(ds), args.stride))[: args.frames]
    print(f"{len(idxs)} frames from {args.sessions} (of {len(ds)})", flush=True)

    frames = []
    for n, i in enumerate(idxs):
        sample = ds[i]
        batch = to_batch(sample, args.gpu)
        rec = ds.records[i]
        with torch.no_grad():
            o_ft = ft_model(return_loss=False, **batch)[0]
            o_det = det_model(return_loss=False, **batch)[0]

        def probs(o):
            p = o["masks_bev"]
            p = p.float().cpu().numpy()
            return p[0] if p.ndim == 4 else p

        m = np.load(pathlib.Path(root) / "masks" / f"{rec['id']}.npz", allow_pickle=True)
        valid = (m["valid"].astype(bool) if "valid" in m else np.ones((200, 200), bool))
        frames.append({
            "rec": rec, "valid": valid, "idx": i,
            "gt": {c: m[c] for c in SUPERVISED if c in m},
            "ft": probs(o_ft), "base": probs(o_det),
            "boxes": o_det["boxes_3d"].tensor.cpu().numpy()
            if hasattr(o_det["boxes_3d"], "tensor") else np.asarray(o_det["boxes_3d"]),
            "scores": o_det["scores_3d"].cpu().numpy(),
            "labels": o_det["labels_3d"].cpu().numpy(),
        })
        if (n + 1) % 10 == 0:
            print(f"  inferred {n + 1}/{len(idxs)}", flush=True)

    best_thr = {}
    for key in ("ft", "base"):
        best_thr[key] = {}
        for c in SUPERVISED:
            tp = np.zeros(len(THRS)); fp = np.zeros(len(THRS)); fn = np.zeros(len(THRS))
            for f in frames:
                if c not in f["gt"]:
                    continue
                g = (f["gt"][c] > 0) & f["valid"]
                if g.sum() == 0:
                    continue
                p = f[key][CLASSES.index(c)]
                for ti, t in enumerate(THRS):
                    pr = (p > t) & f["valid"]
                    tp[ti] += (pr & g).sum(); fp[ti] += (pr & ~g).sum()
                    fn[ti] += (~pr & g).sum()
            iou = tp / np.maximum(tp + fp + fn, 1)
            best_thr[key][c] = float(THRS[int(np.argmax(iou))])
    print("thresholds:", {k: {c: round(v, 2) for c, v in d.items()}
                          for k, d in best_thr.items()}, flush=True)

    acc = {k: {c: {"tp": np.zeros(len(THRS)), "fp": np.zeros(len(THRS)),
                   "fn": np.zeros(len(THRS))} for c in SUPERVISED}
           for k in ("ft", "base")}
    f_title, f_sub = font(27, True), font(17)
    f_panel, f_head, f_item = font(20, True), font(17, True), font(16)

    xs = [30, 610, 1190]
    ys = 108
    scale = PANEL / 200.0

    for n, f in enumerate(frames):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        rec = f["rec"]
        d.text((30, 16), "Eve ring road  |  lanelet2 labels vs BEVFusion BEV map",
               fill=(240, 242, 248), font=f_title)
        d.text((30, 54), f"session {rec['session']}   frame {n + 1}/{len(frames)}   "
                         f"record {f['idx'] + 1}/{len(ds)}   "
                         f"lanelet map coverage {rec['coverage'] * 100:.0f}%   "
                         f"(masks outside the map are not scored)",
               fill=(150, 158, 172), font=f_sub)

        titles = ["1. lanelet2 ground truth", "2. epoch 22 (un-finetuned)",
                  "3. epoch 22 + Eve fine-tune"]
        for x, t in zip(xs, titles):
            d.text((x + 2, ys - 30), t, fill=(208, 214, 226), font=f_panel)

        d.rectangle([xs[0], ys, xs[0] + PANEL, ys + PANEL], outline=(64, 70, 80))
        img.paste(Image.fromarray(gt_panel(f["gt"], f["valid"]))
                  .resize((PANEL, PANEL), Image.NEAREST), (xs[0], ys))
        for x, key in ((xs[1], "base"), (xs[2], "ft")):
            d.rectangle([x, ys, x + PANEL, ys + PANEL], outline=(64, 70, 80))
            img.paste(Image.fromarray(pred_panel(f[key], f["valid"]))
                      .resize((PANEL, PANEL), Image.NEAREST), (x, ys))
            draw_boxes(d, f["boxes"], f["scores"], f["labels"], scale, x, ys)

        for x in xs:                                   # ego marker
            cx, cy = x + PANEL / 2, ys + PANEL / 2
            d.polygon([(cx, cy - 8), (cx - 6, cy + 6), (cx + 6, cy + 6)],
                      fill=(255, 255, 255))

        # ---- metrics block -------------------------------------------------
        ty = ys + PANEL + 22
        d.text((30, ty), "held-out test5  |  IoU at best threshold",
               fill=(190, 196, 208), font=f_head)
        ty += 28
        d.text((30, ty), "class", fill=(140, 148, 160), font=f_item)
        d.text((250, ty), "epoch 22", fill=(140, 148, 160), font=f_item)
        d.text((370, ty), "fine-tuned", fill=(140, 148, 160), font=f_item)
        d.text((500, ty), "Δ", fill=(140, 148, 160), font=f_item)
        d.line([30, ty + 20, 580, ty + 20], fill=(60, 66, 76))
        ty += 26
        for c in SUPERVISED:
            ious = {}
            for key in ("ft", "base"):
                g = (f["gt"][c] > 0) & f["valid"] if c in f["gt"] else np.zeros((200, 200), bool)
                if g.sum() == 0:
                    ious[key] = None
                    continue
                p = f[key][CLASSES.index(c)]
                pr = (p > best_thr[key][c]) & f["valid"]
                tp = float((pr & g).sum())
                ious[key] = tp / max(tp + float((pr & ~g).sum()) + float((~pr & g).sum()), 1)
                for ti, t in enumerate(THRS):
                    pt = (p > t) & f["valid"]
                    a = acc[key][c]
                    a["tp"][ti] += float((pt & g).sum())
                    a["fp"][ti] += float((pt & ~g).sum())
                    a["fn"][ti] += float((~pt & g).sum())
            fmt = lambda v: "  --  " if v is None else f"{v:.3f}"
            d.text((34, ty), c, fill=(222, 226, 234), font=f_item)
            d.text((250, ty), fmt(ious["base"]), fill=(235, 180, 120), font=f_item)
            d.text((370, ty), fmt(ious["ft"]), fill=(140, 230, 170), font=f_item)
            if ious["base"] is not None and ious["ft"] is not None:
                dd = ious["ft"] - ious["base"]
                d.text((500, ty), f"{dd:+.3f}", fill=(140, 230, 170) if dd > 0 else (220, 120, 120),
                       font=f_item)
            ty += 24

        ry = ys + PANEL + 16
        for key, name, col in (("base", "epoch 22  ", (235, 180, 120)),
                               ("ft", "fine-tuned", (140, 230, 170))):
            best = []
            for c in SUPERVISED:
                a = acc[key][c]
                den = a["tp"] + a["fp"] + a["fn"]
                if den.max() > 0:
                    best.append(float(np.max(a["tp"] / np.maximum(den, 1))))
            d.text((620, ry), f"running mIoU@max  {name}  "
                              f"{(np.mean(best) if best else 0):.3f}",
                   fill=col, font=f_item)
            ry += 24

        legend(d, 620, ys + PANEL + 92, f_head, f_item)
        d.text((30, H - 54), "grid 100 m x 100 m @ 0.5 m, ego at centre (white triangle).  "
                             "Panels drawn at argmax, display thr 0.30; metrics at mIoU@max.",
               fill=(120, 128, 140), font=f_item)
        d.text((30, H - 30), f"fine-tuned checkpoint: {pathlib.Path(args.ckpt).name}   "
                             f"detections: epoch_22.pth (the fine-tune is map-head only)",
               fill=(120, 128, 140), font=f_item)

        img.save(out / f"frame_{n:04d}.png")
        if (n + 1) % 10 == 0:
            print(f"  rendered {n + 1}/{len(frames)}", flush=True)

    print(f"wrote {len(frames)} frames to {out}")


if __name__ == "__main__":
    main()
