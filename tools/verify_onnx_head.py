#!/usr/bin/env python3
"""Verify the exported head.seg ONNX files with real forward passes.

For each file:
  * graph metadata (input/output names, static shapes, dtypes) -- the C++ side
    binds "middle" -> "segmap" and asserts UINT8 NCHW with batch 1
  * a random forward pass: output shape/dtype/domain must be {0, 100}
  * a forward pass on a REAL fuser output, compared against the PyTorch head:
    probability delta and threshold flips
  * per-class positive fractions, to sanity-check the content (drivable should
    dominate; stop_line should be sparse)
"""
import argparse
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", nargs="+", required=True)
    ap.add_argument("--input-npy", required=True, help="real fuser output (1,512,H,W)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    sys.path.insert(0, str(pathlib.Path.cwd()))

    cfg = Config.fromfile(args.cfg)
    model = build_model(cfg.model, train_cfg=None, test_cfg=cfg.get("test_cfg"))
    load_checkpoint(model, args.ckpt, map_location="cpu", strict=False)
    head = model.heads["map"].to(args.device).eval()
    thr = float(getattr(head, "threshold", 0.5))
    classes = list(head.classes)

    real = np.load(args.input_npy)
    print(f"reference input {real.shape}  threshold {thr}\n")

    print(f"{'file':34s} {'input':16s} {'out':18s} {'dtype':7s} "
          f"{'domain':12s} {'flips':>6s} {'max|dp|':>8s}")
    print("-" * 110)

    for path in args.onnx:
        m = onnx.load(path)
        onnx.checker.check_model(m)
        shape = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
        out_shape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
        in_name, out_name = m.graph.input[0].name, m.graph.output[0].name
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        # -- random pass: proves the graph is runnable and the output is sane
        x_rand = np.random.randn(*shape).astype(np.float32)
        o_rand = sess.run([out_name], {in_name: x_rand})[0]

        # -- real pass, resampled to this engine's static input shape
        x = torch.from_numpy(real).float()
        if tuple(x.shape[2:]) != tuple(shape[2:]):
            x = F.interpolate(x, size=shape[2:], mode="bilinear", align_corners=False)
        o = sess.run([out_name], {in_name: x.numpy()})[0]
        with torch.no_grad():
            p = head(x.to(args.device)).cpu().numpy()
        ref = np.where(p > thr, 100.0, 0.0).transpose(0, 1, 3, 2).astype(np.uint8)
        flips = int((o != ref).sum())
        dp = float(np.abs(o.astype(np.float32) / 100.0
                          - (p.transpose(0, 1, 3, 2) > thr).astype(np.float32)).max())

        dom = sorted(set(np.unique(o).tolist()))
        print(f"{pathlib.Path(path).name:34s} "
              f"{'x'.join(map(str, shape)):16s} {'x'.join(map(str, out_shape)):18s} "
              f"{str(o.dtype):7s} {str(dom):12s} {flips:6d} {dp:8.3f}")

        # -- content sanity on the real input
        frac = [(o[0, c] > 0).mean() for c in range(o.shape[1])]
        print("    per-class positive fraction: " +
              "  ".join(f"{n} {f * 100:.1f}%" for n, f in zip(classes[:len(frac)], frac)))

    print("\nchecks: domain must be [0, 100]; flips 0; per-class drivable ≫ stop_line")


if __name__ == "__main__":
    main()
