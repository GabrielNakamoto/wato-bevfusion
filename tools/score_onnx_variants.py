#!/usr/bin/env python3
"""Score exported head.seg variants against lanelet GT for one frame.

For each ONNX: per-class IoU vs the GT mask (valid cells only) and the positive
fraction. Answers "which baked-in threshold gives the best map" directly, rather
than guessing from the IoU@0.5 vs IoU@max gap.
"""
import json
import pathlib
import sys

import numpy as np
import onnxruntime as ort

CLASSES = ["drivable_area", "ped_crossing", "walkway", "stop_line",
           "carpark_area", "divider"]


def resample(x, size):
    _, c, h, w = x.shape
    ys = np.linspace(0, h - 1, size[0]); xs = np.linspace(0, w - 1, size[1])
    y0 = np.floor(ys).astype(int); y1 = np.minimum(y0 + 1, h - 1)
    x0 = np.floor(xs).astype(int); x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[None, None, :, None]; wx = (xs - x0)[None, None, None, :]
    a = x[:, :, y0][:, :, :, x0]; b = x[:, :, y0][:, :, :, x1]
    c_ = x[:, :, y1][:, :, :, x0]; d = x[:, :, y1][:, :, :, x1]
    return ((a * (1 - wx) + b * wx) * (1 - wy) + (c_ * (1 - wx) + d * wx) * wy).astype(np.float32)


def main():
    inp, mask_file = sys.argv[1], sys.argv[2]
    onnx_files = sys.argv[3:]
    real = np.load(inp)
    m = np.load(mask_file, allow_pickle=True)
    valid = m["valid"].astype(bool) if "valid" in m else np.ones((200, 200), bool)
    gt = {c: (m[c] > 0) & valid for c in CLASSES if c in m}

    print(f"{'variant':26s} " + " ".join(f"{c[:9]:>10s}" for c in CLASSES))
    print(f"{'':26s} " + " ".join(f"{'IoU/fill':>10s}" for _ in CLASSES))
    print("-" * 96)
    for path in onnx_files:
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        i, o = sess.get_inputs()[0], sess.get_outputs()[0]
        shape = tuple(i.shape)
        x = real if tuple(real.shape[2:]) == shape[2:] else resample(real, shape[2:])
        out = sess.run([o.name], {i.name: x})[0]
        row = []
        for ci, c in enumerate(CLASSES):
            pred = (out[0, ci] > 0) & valid
            if c in gt and gt[c].sum() > 0:
                inter = (pred & gt[c]).sum(); union = (pred | gt[c]).sum()
                row.append(f"{inter / max(union, 1):.3f}/{pred.mean() * 100:4.1f}%")
            else:
                row.append(f"   -/{pred.mean() * 100:4.1f}%")
        print(f"{pathlib.Path(path).name[:26]:26s} " + " ".join(f"{v:>10s}" for v in row))


if __name__ == "__main__":
    main()
