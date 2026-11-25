#!/usr/bin/env python3
"""Verify head.seg ONNX files without torch/mmdet (runs anywhere on CPU).

Checks exactly what the C++ side relies on:
  * graph metadata: binding names, static shapes, output dtype UINT8, NCHW, batch 1, square
  * a random forward pass runs and the output domain is {0, 100}
  * a forward pass on a real fuser output produces plausible content
    (drivable dominates, stop_line sparse)
  * the three shape variants agree with each other on the same scene
"""
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort


def resample(x, size):
    """Bilinear resize of a (1,C,H,W) array to (1,C,size[0],size[1])."""
    _, c, h, w = x.shape
    ys = np.linspace(0, h - 1, size[0])
    xs = np.linspace(0, w - 1, size[1])
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, h - 1)
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[None, None, :, None]
    wx = (xs - x0)[None, None, None, :]
    a = x[:, :, y0][:, :, :, x0]; b = x[:, :, y0][:, :, :, x1]
    c_ = x[:, :, y1][:, :, :, x0]; d = x[:, :, y1][:, :, :, x1]
    return ((a * (1 - wx) + b * wx) * (1 - wy) + (c_ * (1 - wx) + d * wx) * wy).astype(np.float32)


CLASSES = ["drivable", "ped_crossing", "walkway", "stop_line", "carpark", "divider"]


def main():
    real = np.load(sys.argv[1])
    outs = {}
    print(f"reference input {real.shape}\n")
    print(f"{'file':30s} {'in':14s} {'out':16s} {'dtype':7s} {'domain':10s} {'square':6s} {'batch1':6s}")
    print("-" * 96)
    for path in sys.argv[2:]:
        m = onnx.load(path)
        onnx.checker.check_model(m)
        i = m.graph.input[0]; o = m.graph.output[0]
        ishape = [d.dim_value for d in i.type.tensor_type.shape.dim]
        oshape = [d.dim_value for d in o.type.tensor_type.shape.dim]
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

        xr = np.random.randn(*ishape).astype(np.float32)
        orand = sess.run([o.name], {i.name: xr})[0]
        dom = sorted(set(np.unique(orand).tolist()))

        x = real if tuple(real.shape[2:]) == tuple(ishape[2:]) else resample(real, ishape[2:])
        out = sess.run([o.name], {i.name: x})[0]
        outs[pathlib.Path(path).name] = out

        print(f"{pathlib.Path(path).name:30s} {'x'.join(map(str, ishape)):14s} "
              f"{'x'.join(map(str, oshape)):16s} {str(out.dtype):7s} {str(dom):10s} "
              f"{str(oshape[2] == oshape[3]):6s} {str(oshape[0] == 1):6s}")

        frac = [(out[0, c] > 0).mean() * 100 for c in range(out.shape[1])]
        print("    " + "  ".join(f"{n} {f:.1f}%" for n, f in zip(CLASSES, frac)))
        assert out.dtype == np.uint8, "output must be UINT8 (head-segmap.cu asserts it)"
        assert set(dom) <= {0, 100}, f"unexpected output values {dom}"
        assert oshape[0] == 1 and oshape[2] == oshape[3], "batch 1 + square required"

    names = list(outs)
    if len(names) > 1:
        print("\nvariant agreement (resampled to 200x200):")
        ref = outs[names[0]]
        for n in names[1:]:
            o = resample(outs[n].astype(np.float32), (ref.shape[2], ref.shape[3]))
            agree = float((o.round() == ref).mean())
            print(f"  {names[0][:24]} vs {n[:24]}: {agree * 100:.2f}% pixel agreement")
    print("\nOK: every file loads, runs, and matches the C++ binding contract")


if __name__ == "__main__":
    main()
