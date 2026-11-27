#!/usr/bin/env python3
"""Generate the Eve ring-road map fine-tune config from the A5 config.

Head-only adaptation of the dual-head checkpoint to our sensors:
  * trains heads.map only (encoders/fuser/decoder frozen, BN in eval)
  * supervises the four classes the lanelet map supports; walkway and carpark_area
    get zero class weight rather than wrong labels
  * keeps the A5 StagedTrainableHook so the cosine schedule behaves identically
  * train on oldbag+test3, validate on test5 (different recording -> honest split)

  make_finetune_config.py --src configs/dualhead/a5_staged.yaml \
      --ckpt /users/gnakamot/wato/runs/a5_full_20261114_2243/epoch_22.pth \
      --out configs/dualhead/finetune_eve_map.yaml --epochs 30
"""
import argparse

import yaml

CLASSES = ["drivable_area", "ped_crossing", "walkway", "stop_line",
           "carpark_area", "divider"]
SUPERVISED = {"drivable_area", "ped_crossing", "divider", "stop_line"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr-heads", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--root", default="/users/gnakamot/wato/map_dataset")
    ap.add_argument("--dice-weight", type=float, default=None)
    ap.add_argument("--oversample-rare", type=int, default=0)
    ap.add_argument("--normalize-positives", action="store_true",
                    help="divide focal sum by positives (rare classes survive)")
    ap.add_argument("--w-ped", type=float, default=1.0)
    ap.add_argument("--w-stop", type=float, default=1.0)
    ap.add_argument("--w-divider", type=float, default=1.0)
    ap.add_argument("--unfreeze", default="none",
                    choices=["none", "decoder", "camera", "camera+decoder", "trunk"],
                    help="which frozen regions to open up (A5 stage-2 recipe)")
    ap.add_argument("--lr-decoder", type=float, default=1e-4)
    ap.add_argument("--lr-camera", type=float, default=3e-5)
    ap.add_argument("--train-sessions", default="oldbag,test3")
    ap.add_argument("--val-sessions", default="test5")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.src))

    # ---- model: drop the detection head, keep the 6-class map head
    cfg["model"]["heads"].pop("object", None)
    cfg["model"]["loss_scale"] = {"map": 1.0}
    base = {"drivable_area": 1.0, "ped_crossing": args.w_ped,
            "stop_line": args.w_stop, "divider": args.w_divider}
    w = [base.get(c, 0.0) if c in SUPERVISED else 0.0 for c in CLASSES]
    cfg["model"]["heads"]["map"]["class_weights"] = w
    if args.normalize_positives:
        cfg["model"]["heads"]["map"]["normalize_by_positives"] = True
    if args.dice_weight is not None:
        cfg["model"]["heads"]["map"]["dice_weight"] = args.dice_weight
    print("class weights:", dict(zip(CLASSES, w)))

    # ---- one stage: heads only, BN frozen in the trunk.
    # training_stages must exist on the model: apis/train.py only takes the
    # staged-optimizer path when model.training_stages is set, and it checks the
    # stage bounds against lr_config.stages.
    UNFREEZE = {
        "none": ([], {}),
        "decoder": (["decoder"], {"decoder": args.lr_decoder}),
        "camera": (["encoders.camera.backbone", "encoders.camera.neck"],
                   {"camera_backbone": args.lr_camera,
                    "camera_neck": args.lr_camera}),
        "camera+decoder": (["decoder", "encoders.camera.backbone",
                            "encoders.camera.neck"],
                           {"decoder": args.lr_decoder,
                            "camera_backbone": args.lr_camera,
                            "camera_neck": args.lr_camera}),
        "trunk": (["decoder", "fuser", "encoders.camera.backbone",
                   "encoders.camera.neck", "encoders.camera.vtransform"],
                  {"decoder": args.lr_decoder, "fuser": args.lr_camera,
                   "camera_backbone": args.lr_camera,
                   "camera_neck": args.lr_camera,
                   "camera_vtransform": args.lr_camera}),
    }
    extra_specs, extra_lr = UNFREEZE[args.unfreeze]
    stage = {
        "until_epoch": args.epochs,
        "trainable": ["heads.map"] + extra_specs,
        "lr": {"heads": args.lr_heads, **extra_lr},
        # BN stays in eval even for the opened regions: batch 8 is too small to
        # recompute BN stats and the pretrained ones are what we want to keep
        "bn_eval": ["encoders", "fuser", "decoder"],
    }
    print(f"unfreeze: {args.unfreeze} -> {extra_specs} lr {extra_lr}")
    cfg["model"]["training_stages"] = [stage]
    cfg["lr_config"] = {
        "type": "StagedTrainableHook",
        "by_epoch": True,
        "warmup_iters": 100,
        "warmup_ratio": 0.1,
        "stages": [dict(stage)],
    }
    cfg["optimizer"]["lr"] = args.lr_heads
    cfg["runner"]["max_epochs"] = args.epochs
    cfg["checkpoint_config"] = {"interval": 5, "max_keep_ckpts": 10}
    cfg["load_from"] = args.ckpt
    cfg["resume_from"] = None
    cfg["find_unused_parameters"] = True
    cfg.pop("evaluation", None)          # we evaluate offline

    # ---- data: our manifest dataset, split by recording session
    tr = [s.strip() for s in args.train_sessions.split(",") if s.strip()]
    va = [s.strip() for s in args.val_sessions.split(",") if s.strip()]
    cfg["data"] = {
        "samples_per_gpu": args.batch,
        "workers_per_gpu": args.workers,
        "train": {"type": "EveMapDataset", "root": args.root,
                  "sessions": tr, "is_train": True,
                  "oversample_rare": args.oversample_rare},
        "val": {"type": "EveMapDataset", "root": args.root,
                "sessions": va, "is_train": False, "test_mode": True},
        "test": {"type": "EveMapDataset", "root": args.root,
                 "sessions": va, "is_train": False, "test_mode": True},
    }
    print(f"train sessions {tr}  val sessions {va}")

    with open(args.out, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    print(f"wrote {args.out}  ({args.epochs} epochs, heads lr {args.lr_heads})")


if __name__ == "__main__":
    main()
