#!/usr/bin/env python
"""Create a transplant checkpoint: copy the teacher's map-head classifier into a
student dual-head checkpoint.

The official `bevfusion-seg.pth` and the A5 dual-head model use the same
`BEVSegmentationHead` classifier (keys and shapes match), so this is a pure
state-dict splice. Everything else (camera/LiDAR/fuser/object head, the A5
hi-res branch) stays from the student.

    python scripts/csc3/make_transplant_init.py \
      --student RUNS/a5_full/epoch_22.pth \
      --teacher models/bevfusion-seg.pth \
      --out RUNS/a5x_transplant/transplant_init.pth
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefix", default="heads.map.classifier.")
    args = ap.parse_args()

    student = torch.load(args.student, map_location="cpu")
    teacher = torch.load(args.teacher, map_location="cpu")
    s_sd = student.get("state_dict", student)
    t_sd = teacher.get("state_dict", teacher)

    keys = [k for k in t_sd if k.startswith(args.prefix)]
    replaced, mismatched = [], []
    for k in keys:
        if k in s_sd and s_sd[k].shape == t_sd[k].shape:
            s_sd[k] = t_sd[k].clone()
            replaced.append(k)
        else:
            mismatched.append(k)

    if isinstance(student, dict) and "state_dict" in student:
        student["state_dict"] = s_sd
        torch.save(student, args.out)
    else:
        torch.save(s_sd, args.out)

    print(f"replaced {len(replaced)}/{len(keys)} {args.prefix}* keys")
    for k in replaced:
        print(f"  {k} {tuple(s_sd[k].shape)}")
    if mismatched:
        print("MISMATCHED (not copied):")
        for k in mismatched:
            print(f"  {k} teacher={tuple(t_sd[k].shape)} student={tuple(s_sd[k].shape) if k in s_sd else 'missing'}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
