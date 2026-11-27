# AGENTS.md — WATonomous BEVFusion dual-head (map segmentation + detection)

Living context for agents working in `~/wato`. Update the **Status** and
**Roadmap** sections as things change; leave the *Operational knowledge* and
*Pitfalls* sections alone unless you have verified a change.

Last updated: **2026-11-17 15:25 EST**.

---

## 1. What this workspace is

`~/wato` is a **workspace**, not a monorepo. The outer directory is a near-empty
git repo ("Initial commit"); the real work lives in nested checkouts:

| Path | Role |
|---|---|
| `wato-bevfusion/` | training fork (branch `a5-staged-run`) — the active work |
| `wato-cuda-bevfusion/` | TensorRT / CUDA-BEVFusion deployment (branch `tensorrt-map`) — integration paused |
| `wato_monorepo/` | WATonomous ROS monorepo (branch `gabriel/perception-ci-perf`) — integration paused |
| `bevfusion-dual-head-training-design.md` | original design doc (infra-heavy; still useful for the Iris recipe) |
| `models/` | checkpoints (pretrained + our runs) — **never delete** |
| `artifacts/` | older run logs/configs/checkpoints from the Iris era |
| `bevfusion-finetune-2gpu/` | the 20-epoch map-only run (0.3913) |
| `ros-bevfusion_*.cpp/yaml`, `nuscene_bringup.yaml` | deployment-side code/config, read-only for now |

Do **not** `git clean` the outer repo: most of the tree is untracked by design.

### Persisted ADR

`/Users/raine/.opencode/plan/adr-002-bevfusion-dualhead-map-quality.md`
Covers the decision context, ablation ladder with projections, loss spec, stage
table, distillation assessment and deployment P0 list. If it is still outside
the repo, copy it to `~/wato/docs/` when convenient.

---

## 2. Mission and hard constraints

- **One model, two heads.** Detection (`heads.object`, TransFusion) and BEV map
  segmentation (`heads.map`, `BEVSegmentationHead`) must ship in a single
  network. Two checkpoints / two trunks is not acceptable.
- **ResNet50 base.** Chosen for runtime tractability; the shared camera trunk
  serves both heads and we depend on a released ResNet50 detection checkpoint.
- **Accuracy target ~0.50 mIoU@max** on nuScenes val (stretch; 0.47 acceptable).
  Detection must not regress more than ~0.5 mAP/NDS vs its baseline.
- **Deployment target** RTX 3090, FP16 TensorRT, per-engine composition.
- **Integration is deferred.** Do not change the TRT export, ROS node or
  monorepo unless asked; the A5 run does not depend on them.

---

## 3. Status snapshot (2026-11-17 10:05)

**A5 staged training run is COMPLETE.**

| | |
|---|---|
| SLURM job | none queued; **job 142** finished 2026-11-16 22:28 (1× RTX PRO 6000) |
| Run dir | `/users/gnakamot/wato/runs/a5_full_20261114_2243` |
| Config | `wato-bevfusion/configs/dualhead/a5_staged.yaml` |
| Progress | **22/22 epochs complete**; final full-val eval finished 22:50 |
| Checkpoints | `epoch_1.pth` … **`epoch_22.pth`**; `latest.pth -> epoch_22.pth` |
| Eval | full 6,019-frame val at epochs 2, 15, **22** (`eval_epoch_*.json`) |
| Resilience | in-job `afterany` self-chain + `a5monitor.timer` (now stopped) |

**Release:** `releases/a5_epoch22_20261117/` (checkpoint + config + eval JSONs +
`SHA256SUMS` + README) and the same bundle as
`releases/a5_epoch22_20261117.tar.gz` (394 MB).

**Transplant result (job 176, completed 13:10): negative.** Splicing the
official seg model's `heads.map.classifier.*` into `epoch_22.pth` gives
**0.0313** mIoU@max (per-class: drivable .184, rest ~0), while detection stays
intact (0.6606 mAP / 0.7001 NDS). The head does **not** transfer onto our
ResNet50 BEV features, so the init guard skipped the fine-tune. This is evidence
that the **features/representation**, not the map-head weights, are the
bottleneck; it argues for logit/feature distillation or the 0.3 m path, not
weight transfer. Artifacts: `runs/a5x_transplant_20261117/`.

Schedule: `[0,2)` heads only (lr 3e-4) → `[2,15)` + decoder/neck/camera (1e-4 /
3e-5) → `[15,22)` + fuser/LiDAR/vtransform (3e-5 / 1e-5).

Chronology: job 79 (2 GPUs) was **CANCELLED at 2026-11-15 22:54**, after
`epoch_16.pth` (22:23) and mid-epoch 17. The cluster then began enforcing
**at most 1 GPU per job and a 12 h partition limit**; every resubmit from 22:56
on was rejected (`a job may use at most 1 GPU`), and the login-side resubmitter
died around 00:56. Job 138 resumed from `epoch_16.pth` at 08:47 on Nov 16
(~9.9 h lost). Single-process batch-8 training is ~2× slower per epoch than the
old 2×8 run. Job 138 then **FAILED at 13:38** (batch CANCELLED, exit 1:0, no
traceback in `slurm-138.log`) after saving `epoch_19.pth`; its tmux resubmitter
had died around 12:44. Job 139 started at **14:48**, saved `epoch_20.pth` (16:21) and `epoch_21.pth`
(17:53), then **FAILED at 19:05** mid-epoch 22 (2,750/3,517; batch CANCELLED,
no traceback — same pattern as job 138). Its chained successor **job 142**
started at 20:56, completed epoch 22 (`epoch_22.pth`, 22:28) and the
in-allocation full-val eval (22:50), both rc=0. The monitor timer was stopped
after it reported COMPLETE.

Earlier: epoch 1 finished 23:45 Nov 14; a SIGINT killed the allocation at 00:21;
nothing resubmitted it until job 79 at 11:16 Nov 15 (~10.75 h lost). The resume
loop in `a5.sbatch` dies with its allocation, and `supervise_a5.sh` cannot run
training from login (`ProcessGroupNCCL ... no GPUs found`).

### Stage-0 boundary result (epoch 2, full 6,019-frame val)

| Metric | warm start (epoch 10) | epoch 2 | Δ |
|---|---|---|---|
| mIoU@max | 0.3816 | **0.3630** | −0.0186 |
| mIoU@0.5 | 0.3309 | **0.3570** | +0.0261 |
| det mAP | 0.6610 | **0.6612** | +0.0002 |
| det NDS | 0.6999 | **0.7005** | +0.0006 |

The `@max` drop is entirely `carpark_area` (0.320 → 0.233); the other five
classes are flat (±0.008). The `@0.5` gain is threshold recalibration from the
new focal+dice objective, not a real improvement. Detection is flat, so the
detection gate holds at the stage-0 boundary. Per-class (mIoU@max):
drivable .723 · walkway .423 · ped_crossing .302 · carpark .233 · divider .297 ·
stop_line .201. The official ladder is below.

An overlapping full-val eval on GPU 1 costs ~25–28 % training slowdown during
stage 1 (1.45 → ~1.87 s/it); it also runs at ~4.5–5 task/s. Budget ~25–30 min
per full-val eval while training.

### Stage-1 boundary result (epoch 15, full 6,019-frame val)

| Metric | warm start | epoch 2 | epoch 15 | Δ vs warm |
|---|---|---|---|---|
| mIoU@max | 0.3816 | 0.3630 | **0.3910** | +0.0094 |
| mIoU@0.5 | 0.3309 | 0.3570 | **0.3876** | +0.0567 |
| det mAP | 0.6610 | 0.6612 | **0.6630** | +0.0020 |
| det NDS | 0.6999 | 0.7005 | **0.7015** | +0.0015 |

Per-class @max (epoch 15): drivable .728 · walkway .438 · ped_crossing .339 ·
stop_line .225 · divider .308 · carpark .309. Vs warm start: ped_crossing
+.030, stop_line +.021, divider +.008, walkway +.007, drivable +.002,
carpark −.011. Detection is still flat (+0.002 mAP / +0.0015 NDS), so the
stage-1 gate holds. Stage 2 (`[15,22)`) began 21:34.

### Final result (epoch 22, full 6,019-frame val)

| Metric | warm start | epoch 2 | epoch 15 | epoch 22 | Δ vs warm |
|---|---|---|---|---|---|
| mIoU@max | 0.3816 | 0.3630 | 0.3910 | **0.4051** | **+0.0235** |
| mIoU@0.5 | 0.3309 | 0.3570 | 0.3876 | **0.4018** | +0.0709 |
| det mAP | 0.6610 | 0.6612 | 0.6630 | **0.6605** | −0.0005 |
| det NDS | 0.6999 | 0.7005 | 0.7015 | **0.6998** | −0.0001 |

Per-class @max (epoch 22): drivable .735 · walkway .454 · ped_crossing .350 ·
**carpark .342** · divider .319 · stop_line .232. Every class improved in
stage 2 (carpark +.033, walkway +.016, divider +.011, ped_crossing +.011,
drivable +.007, stop_line +.006). Detection is within the ±0.5 gate
(essentially flat vs the warm start).

**Verdict:** 0.4051 is **0.065 below the 0.47 acceptable target** and 0.095
below the 0.50 stretch. The A5 prior projection (.498) did not materialize; the
observed slope was only ~+0.002 mIoU/epoch in both stage 1 and stage 2.
`epoch_22.pth` is the best map checkpoint and detection is safe.

### Harness is validated

| Check | Result |
|---|---|
| Official `models/bevfusion-seg.pth`, full 6,019-frame val | **0.6294** mIoU@max (paper: 62.95) |
| A5 config, warm start `models/dualhead_epoch10.pth`, full 6,019-frame val | **0.3816 / 0.3309** mIoU; **0.6610 mAP / 0.6999 NDS** |
| Same warm start, 60 strided frames | 0.3828 / 0.3310 |

So: GT rendering, split, class mapping and eval code are correct, and the
numbers are directly comparable to the paper. `mIoU@max` (best threshold per
class) **is** the official metric.

Official per-class (the ladder to chase):
drivable .854 · walkway .673 · ped_crossing .607 · carpark .595 · divider .536 ·
stop_line .511.

Ours at the warm start (full val, same harness):
.726 / .431 / .309 / .320 / .299 / .205.

---

## 4. Operational knowledge — csc3 (`tiramisu`)

`ssh csc3` (user `gnakamot`). **This host is now SLURM-managed.** Details that
cost us a night:

1. **GPUs exist only inside an allocation.** Outside one, `nvidia-smi` fails with
   *"Failed to initialize NVML: Insufficient Permissions"*; `/dev/nvidia*` are
   `root:root 660` with no user ACL. Always run GPU work under `sbatch`/`srun`.
2. **GPU access is MPS-mediated.** Inside a job, `CUDA_MPS_PIPE_DIRECTORY` and
   `CUDA_MPS_LOG_DIRECTORY` must be forwarded to any child process (e.g. through
   `mpiexec -x ...`), or the child sees zero GPUs.
3. **`mpiexec --oversubscribe` is required** in batch jobs: SLURM reports
   `SLURM_NTASKS=1`, so a plain `-np 2` fails with "not enough slots".
4. **Do not use `torchpack dist-run`.** It passes
   `--allow-run-as-root -bind-to none -map-by slot`, which OpenMPI 5/PRRTE
   rejects. Use plain `mpiexec -np 2` and set `MASTER_HOST=localhost:<port>`;
   torchpack's `dist.init()` reads `MASTER_HOST` and gets ranks from mpi4py.
5. **No sudo, no docker** (the account is not in the docker group). Everything
   lives in a conda env.
6. Partition: `gpu`, **`TIMELIMIT 12:00:00`** (was 1 day), 1 node, `gres` =
   `gpu:nvidia_rtx_pro_6000_blackwell_server_edition:2,mps:...:200`, 128 CPUs,
   386 GB RAM. **Since 2026-11-16 a job may use at most 1 GPU**; `--gres=gpu:2`
   is rejected (`a job may use at most 1 GPU`). Use `--gres=gpu:1` +
   `mpiexec -np 1`; the node is MPS-shared across users.
7. Node utility contact: `syscom@csclub.uwaterloo.ca` (motd). Only relevant if
   the scheduler itself is broken.

### Layout on csc3

```
/users/gnakamot/wato/
  data/nuscenes/          dataset + infos + dbinfos + maps/expansion
  data/_stage/            download tarballs (transient)
  envs/bf/                conda env (python 3.12)
  repo/wato-bevfusion/    clone of the fork branch a5-staged-run
  models/                 dualhead_epoch10.pth, bevfusion-seg.pth, bevfusion-det.pth
  runs/                   run dirs (immutable once started)
  artifacts/              eval JSONs, probe JSONs
  logs/                   setup / dataset build logs
```

### Environment (already built, reproducible via `scripts/csc3/setup_env.sh`)

- conda env `envs/bf`, Python 3.12; **torch 2.9.1+cu128**, torchvision 0.24.1
- **mmcv 1.4.0 built with `MMCV_WITH_OPS=0`** (no compiled ops) + a stub
  `mmcv/_ext.py`; **mmdet 2.20.0**
- conda-forge `cuda-toolkit=12.8` + `gxx_linux-64=12`; extensions built with
  `TORCH_CUDA_ARCH_LIST=12.0` (Blackwell sm_120). `setup.py` was patched to
  honour that variable.
- `setup_env.sh deps|ext|verify`; `patch_site_packages.py` applies four
  site-package patches (shapely, mmcv logger, mmdet focal loss, mmdt DDP eval).
- Two GPUs at batch 8/rank use ~60 GB / 51 GB of 98 GB.

---

## 5. Dataset

Minimal nuScenes v1.0-trainval: **camera keyframes + LiDAR blobs only**
(~180 GB). Camera sweeps are not used.

| Item | Value |
|---|---|
| source | `https://motional-nuscenes.s3.ap-northeast-1.amazonaws.com/public/v1.0/` |
| keyframes | 10 parts, 44.5 GB → 34,149 `samples/CAM_FRONT/*.jpg` |
| LiDAR blobs | 10 parts (`*_blobs_lidar.tgz`), 135 GB → 34,149 keyframes, 297,737 sweeps |
| meta + maps | `v1.0-trainval_meta.tgz`, `nuScenes-map-expansion-v1.3.zip` → `maps/expansion` |
| infos | 28,130 train / 6,019 val (`nuscenes_infos_{train,val}.pkl`) |
| dbinfos | `nuscenes_dbinfos_train.pkl` (209 MB) for `ObjectPaste` |

Build order: `scripts/csc3/stage_nuscenes.sh` → `make_infos.sh` →
`backfill_info_location.py --strip-radar` → `make_dbinfos.sh`.

**Do not re-run the ~90 min info conversion casually.** It is single-threaded
(~6 samples/s) and writes 1.3 GB + 276 MB pickles.

### GT probe results (2026-11-14, 400 train / 150 val samples)

Positive-pixel share at 0.5 m: drivable 20.5 %, walkway 7.9 %, divider 2.7 %,
stop_line 2.0 %, ped 1.0 %, **carpark ≈ 0** (parking polygons are sparse and
clustered; 0 hits in 400 random samples).

Raster agreement 0.25 m → 0.5 m: drivable .955, ped .894, stop .888, walkway
.865, **divider .690**. Divider is a 1-px line with a thicker native raster, so
its IoU is offset-sensitive; ~0.50 is a realistic ceiling, not a model bug.

Consequence: class imbalance is **milder than assumed**. Weights in the A5
config are mild (0.5–1.63); dice + resolution + unfreezing carry more of the
expected gain than class weighting.

---

## 6. Training code (branch `a5-staged-run`)

Fork: `https://github.com/GabrielNakamoto/wato-bevfusion` (push with
`GIT_LFS_SKIP_PUSH=1`; GitHub rejects LFS uploads to a public fork, and the
tracked `custom/dual_head_resnet.pth` is an LFS pointer).

Base commit is the local `custom-model` (`c872ef4`), **not** the fork's `main`
(stale infra line) or `slop`.

| File | What it does |
|---|---|
| `mmdet3d/models/utils/freeze.py` | module-spec `set_trainable`, `set_bn_eval`, named param groups; ignores non-float params (`vtransform.nx` is int64) |
| `mmdet3d/core/hook/staged.py` | `StagedTrainableHook` (a `LrUpdaterHook`): per-region lr, per-stage cosine (never exactly 0), warmup, stage switch at epoch boundaries |
| `mmdet3d/models/fusion_models/bevfusion.py` | consumes `training_stages`, `set_stage`, re-applies freeze policy on every `train()`, unwraps stray DataContainers |
| `mmdet3d/apis/train.py` | staged optimizer + group sanity check, `build_lr_hook` (custom hook dicts), torch-2.9 `_sync_params` shim |
| `mmdet3d/models/heads/segm/vanilla.py` | bounded positive-normalised focal, soft dice, class weights, **zero-init hi-res residual branch** |
| `mmdet3d/compat.py` | torch 2.9 `_get_stream` shim for DataParallel/DDP scatter |
| `tools/eval_map.py` | single-process JSON eval: mIoU@max, mIoU@0.5, per-class + best threshold, det mAP/NDS |
| `tools/probe_bev_map.py` | `--mode balance` / `--mode ceiling` label probes |
| `configs/dualhead/a5_staged.yaml` | generated by `scripts/csc3/build_a5_config.py` |
| `configs/dualhead/a5_smoke.yaml` | 4-epoch smoke, all three stages, mini infos |
| `scripts/csc3/a5.sbatch` | SLURM entry point with resume loop |
| `scripts/csc3/watch_eval_slurm.sh` | in-allocation eval steps |
| `tests/` | 20 unit tests (freeze, loss, stage hook) |

### Config invariants (do not change casually)

- `heads.map.in_channels: 512`, `grid_transform` input `[-54,54,0.6]` →
  output `[-50,50,0.5]` (matches the decoder's 180×180 feature).
- `encoders.camera.vtransform`: `DepthLSSTransform`, `use_points: lidar`,
  `depth_input: scalar`, **`add_depth_features: false`, `height_expand: false`**
  — the fork defaults are the BEVFusion-R variants and mismatch the checkpoint
  (`dtransform.0` must be `Conv2d(1, 8, 1)`).
- `loss_scale: {map: 1.0, object: 0.35}`; `find_unused_parameters: true`.
- Generated configs live in `configs/dualhead/` on purpose: torchpack's
  `configs.load(..., recursive=True)` deep-merges every parent `default.yaml`,
  and `configs/nuscenes/default.yaml` injects a CBGS `dataset` key that breaks
  `NuScenesDataset`.

---

## 7. Recipes

All commands run on csc3 unless noted. `R=/users/gnakamot/wato/runs/...`.

```bash
# status
squeue -u $(whoami) -o "%.6i %.2t %.10M"
tr '\r' '\n' < $R/slurm-<job>.log | grep -aE "Epoch \[" | tail -2

# launch / resume (idempotent: resumes from latest.pth; 1 GPU under the 2026-11-16 policy)
cd /users/gnakamot/wato/repo/wato-bevfusion
sbatch --chdir=$PWD --output=$R/slurm-%j.log \
  --export=ALL,RUN=$R,ROOT=/users/gnakamot/wato scripts/csc3/a5_resilient_1gpu.sbatch

# continuous monitor (systemd --user timer, every 2 min; survives logout because Linger=yes)
systemd-run --user --unit=a5monitor --on-calendar='*:0/2' --collect \
  --setenv=PATH=/usr/local/bin:/usr/bin:/bin --setenv=HOME=/users/gnakamot \
  /bin/bash $PWD/scripts/csc3/monitor_a5.sh --once $R

# inspect
systemctl --user list-timers a5monitor.timer
tail -5 $R/monitor.log; cat $R/MONITOR_STATUS

# evaluate a checkpoint (must be inside the allocation; only GPU 0 exists)
srun --jobid=<job> --overlap --ntasks=1 --cpus-per-task=8 --mem=32G \
  /usr/bin/env PATH=/users/gnakamot/wato/envs/bf/bin:/usr/bin:/bin PYTHONPATH=$PWD \
  CUDA_VISIBLE_DEVICES=0 \
  CUDA_MPS_PIPE_DIRECTORY=/dev/shm/nvidia-mps \
  CUDA_MPS_LOG_DIRECTORY=/dev/shm/nvidia-log \
  python tools/eval_map.py configs/dualhead/a5_staged.yaml \
  --checkpoint $R/epoch_N.pth --split val --out $R/eval_epoch_N.json

# detection-only baseline (ResNet50 dual-head arch, map head removed)
python tools/eval_map.py configs/nuscenes/det/official/det_resnet50_check.yaml \
  --checkpoint /users/gnakamot/wato/models/dualhead_epoch10.pth \
  --split val --out artifacts/warmstart_det.json

# label probes (CPU, no GPU needed)
python tools/probe_bev_map.py --mode balance \
  --infos /users/gnakamot/wato/data/nuscenes/nuscenes_infos_train.pkl \
  --dataset-root /users/gnakamot/wato/data/nuscenes --samples 400
```

Eval takes ~15–25 min for the full 6,019-frame val split (up to ~50 min if a
stage-1/2 training step shares the GPUs). Use `--max-samples N` for quick
checks — it **strides**, because val infos are ordered by location (the first
400 are all `singapore-onenorth` and score 0.716 for the official model vs 0.629
on the full split).

Detection metrics are stored as `object/map` (mAP) and `object/nds` (NDS);
`det_summary.mAP/NDS` are the convenience aliases. `eval_map.py` filters `det`
to `object/*` keys — `NuScenesDataset.evaluate()` re-runs `evaluate_map()` when
the results also carry `masks_bev`, so unfiltered output mixes in map metrics.

`tools/train.py --no-validate` is the default in `a5.sbatch`: DDP eval inside
the training process kept breaking on DataContainer scatter, so evaluation is
decoupled. Do not re-enable in-training eval without fixing that path.

---

## 8. Pitfalls already fixed — do not regress

1. `class_weights` was in configs but **not implemented**; `build_head(**cfg)`
   raised. Both the loss and the freeze policy were private, unrecovered code.
2. `frozen_modules` / `trainable_modules` were silently swallowed by `**kwargs`.
3. `np.bool`/`np.long`/`np.float`/`np.int` aliases removed in numpy 1.26
   (`LoadBEVSegmentation`, `dbsampler`, `transforms_3d`, `visualize`).
4. torch 2.9 `_get_stream` rejects int device ids (`mmdet3d/compat.py`).
5. torch 2.9 removed `DDP._sync_params`, which mmcv 1.4 calls
   (`_install_sync_params_shim` in `apis/train.py`).
6. mmcv built without ops → `mmdet` focal loss fell back to the compiled op on
   CUDA; patched to use its one-hot torch path.
7. OpenMPI 5 rejects torchpack's dist-run flags.
8. SLURM + MPS: GPU only inside an allocation, and MPS pipe dir must be
   forwarded to `mpiexec` children.
9. The radar-variant converter wrote infos into a tag-named directory and
   **dropped `location`**; both fixed (`nuscenes_converter.py`,
   `backfill_info_location.py`). Radar sweeps were also crashing
   `PointsRangeFilter` — the dataset now attaches them only when
   `use_radar`.
10. `BaseTransform.forward` / `get_cam_feats` signatures drifted when radar
    support was merged; both now accept `img_metas` / `mats_dict`.
11. `DepthLSSTransform.__init__` didn't forward the depth-feature flags.
12. torchpack merges parent `default.yaml`s (config placement, see §6).
13. The hi-res branch was randomly initialised, which polluted warm-start eval
    (0.177 instead of 0.382). Its last conv is now zero-initialised (identity at
    step 0) — keep it that way.
14. `tools/eval_map.py` must import `mmdet3d.datasets` for the registry, and
    `load_checkpoint` returns the checkpoint dict, not a missing/unexpected
    report.
15. mIoU on a prefix subset is misleading (location ordering) — always stride.
16. `srun` resolves the executable `env` through `PATH`; `~/.local/bin/env` can
    be non-executable on this account (`execve(): Permission denied`). Use
    `/usr/bin/env` explicitly in `srun`/`mpiexec` steps.
17. `eval_map.py` det output: filter to `object/*`; `NuScenesDataset.evaluate()`
    re-runs `evaluate_map()` when results carry `masks_bev`, otherwise the `det`
    field is polluted with map metrics and the old summary print showed `{}`.

---

## 9. Decision log (summary of ADR-002)

| # | Decision |
|---|---|
| D1 | Fix the segmentation objective before spending epochs: bounded class-weighted focal + soft dice. |
| D2 | One model, joint map+det training, detection gate on every run. |
| D3 | Staged unfreeze: heads → decoder/neck/camera → fuser/LiDAR, layer-wise lr + cosine. |
| D4 | Plain repeat, not 20 CBGS epochs (a 10-epoch CBGS run already saw ~44 epoch-equivalents with no gain and cost 4×). |
| D5 | Add a higher-resolution seg branch (0.3 m intent); implemented as a zero-init residual 2× dilated branch (B1). |
| D6 | Swin-T distillation is an optional arm (A6), not a dependency: output grids match, no runtime cost, but it risks shared-trunk interference and adds engineering. |
| D7 | Deployment defects are P0 but deferred with integration. |
| D8 | Record code commit + config + checkpoint SHA + eval JSON per run. |
| D9 | Execute A5 as one staged curriculum with shippable checkpoints at stage boundaries. |

Ablation projections (±0.03): A0 .391 · A1 .420 · A2 .453 · A3 .461 · A4 .487 ·
A5 .498 · A6 .513. Treat them as priors; the A5 run is the measurement.

---

## 10. Roadmap

1. **A5 complete.** Final epoch 22: **0.4051 mIoU@max / 0.4018 @0.5**, det
   0.6605 mAP / 0.6998 NDS. Detection gate holds (flat vs warm start); the map
   target was missed by 0.065 (0.47) / 0.095 (0.50). `epoch_22.pth` is the best
   map checkpoint and detection-safe, so it ships. If 0.47 is a hard
   requirement, the next arm is A6 (Swin-T distillation), more/longer
   fine-tuning, or B2 (real 0.3 m hi-res fusion) — the measured slope is only
   ~+0.002 mIoU/epoch, so repeating this staircase is not enough.
2. **Detection baseline (done).** The released `models/bevfusion-det.pth` is
   **Swin-T**, not ResNet50; it matches `det_check.yaml`. The ResNet50 gate is
   the dual-head warm start `models/dualhead_epoch10.pth`: full-val **0.6610
   mAP / 0.6999 NDS**. Epoch 22 is −0.0005 / −0.0001, i.e. no regression.
   `det_resnet50_check.yaml` is generated (not checked in) by
   `scripts/csc3/build_official_configs.py`.
3. **Deployment P0 (when integration resumes).** `qat/export-segmap.py`
   stretches 108 m into 100 m instead of cropping (+7.4 % radial error); the
   CUDA head thresholds everything at 0.5 (costs ~5 mIoU); the ROS node feeds a
   single scan while training uses 10 sweeps; no temporal filtering.
4. **Target domain (S4).** `ring_road_corrected` is **our vehicle**, not
   nuScenes. nuScenes val mIoU is a research metric, not the deployment KPI.
   Build a 50–100 frame hand-labelled ring-road set + offline PyTorch eval
   before claiming any vehicle-quality improvement; then pseudo-labels from
   `bevfusion-seg.pth` + lanelet2 weak labels.
5. **Only if A5 < 0.47:** Swin-T logit distillation (A6), or a real 0.3 m
   fusion path (B2, changes the TRT contract).

## 11. Open questions

- Where does long-term training run now that csc3 caps jobs at **1 GPU and
  12 h**? The in-job `afterany` self-chain needs no login process; the
  systemd `--user` timer (`Linger=yes`) covers pending-cancels and logging. If
  the user systemd instance dies, the monitor is lost but the chain continues.
- Does the map head need to be INT8/PTQ-friendly? If yes, the hi-res branch is
  FP16-only and the parity gate must cover it.
- ~~Which artifact ships: `epoch_15` or `epoch_22`?~~ **Answered:** ship
  `epoch_22` — best map (0.4051) and detection is flat (0.6605/0.6998).
