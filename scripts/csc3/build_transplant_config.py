#!/usr/bin/env python
"""Build the map-head transplant experiment config from the A5 config.

One short stage: train only `heads.map` for 2 epochs at lr 1e-4, starting from a
checkpoint whose map-head classifier was spliced from the official seg model.
The stage hook asserts that `model.training_stages` and `lr_config.stages` agree,
so both are written from the same dict.

    python scripts/csc3/build_transplant_config.py \
      --base configs/dualhead/a5_staged.yaml \
      --load-from RUNS/a5x/transplant_init.pth \
      --run-dir RUNS/a5x \
      --out configs/dualhead/a5x_transplant.yaml
"""
import argparse
import copy

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--load-from", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.base))
    stage = {
        "until_epoch": args.epochs,
        "trainable": ["heads.map"],
        "bn_eval": ["encoders", "fuser", "decoder"],
        "lr": {"heads": args.lr},
    }

    cfg["load_from"] = args.load_from
    cfg["resume_from"] = None
    cfg["run_dir"] = args.run_dir
    cfg["max_epochs"] = args.epochs
    cfg.setdefault("runner", {})["max_epochs"] = args.epochs
    cfg.setdefault("checkpoint_config", {})["interval"] = 1
    cfg["checkpoint_config"]["max_keep_ckpts"] = max(2, args.epochs)
    cfg["model"]["training_stages"] = [copy.deepcopy(stage)]
    cfg["lr_config"]["stages"] = [copy.deepcopy(stage)]

    yaml.safe_dump(cfg, open(args.out, "w"), sort_keys=True, default_flow_style=False)
    print(f"wrote {args.out}: {args.epochs} epoch(s), train=heads.map, lr={args.lr}, load_from={args.load_from}")


if __name__ == "__main__":
    main()
