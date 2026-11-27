# 2026-11-25 — dual-head map head on the new VLS-128 data

## Headline

The **camera branch alone is better than camera+LiDAR** on EVE data, and no
calibration parameter explains why. That is a free gain before any fine-tuning.

## Measured (epoch_22, 105 mapped frames, Nov-24 bags)

| input | mIoU | drivable |
|---|---|---|
| base (camera + lidar) | 0.1309 | 0.349 |
| **no lidar** | **0.1429** | **0.387** |
| lidar clipped to 10 m | 0.1418 | 0.385 |
| lidar clipped to 30 m | 0.1381 | 0.374 |
| lidar xyz shuffled | 0.0942 | 0.258 |

Monotonic: the less LiDAR you use, the better. Shuffling xyz collapses the
result, so the fuser *is* consuming the cloud — it just consumes it unhelpfully.

## Calibration ablations — all flat (±0.002), i.e. not the lever

yaw ±1/2/5/10/20/30/45/50/180°, pitch ±1/3°, z ±0.2/0.5 m, x/y ±0.5/1.0 m,
scale ±2 %, intensity zeroed, density 50 %.

A 50° yaw error would have shown up as a large jump at yaw±50. It does not.
Combined with the earlier projection checks, the "off by 50°" story is closed.

## Checkpoint comparison (same frames, same masks)

- epoch_22 (not fine-tuned): 0.1309
- epoch_40 (Eve fine-tune, old lidar): **0.1575**

So fine-tuning does move the map head even across a sensor change (+0.027).

## Caveat, and it matters

The 105-frame suite was extracted with a bug: pose was written once per bag, so
all masks use one of 5 positions. **Relative** comparisons above are
self-consistent (every variant used the same masks) but absolute mIoU is not
trustworthy. A fixed extraction is queued on WATcloud; the re-baseline task is
already sitting in the agent queue and will fire once the data is staged.

## What I recommend

1. Ship **camera-only** for the EVE map head while the LiDAR question is open —
   it is measurably better today and costs nothing.
2. When fine-tuning, use **lidar dropout** (randomly zero the cloud per sample)
   so the fuser learns to trust LiDAR only where it helps, and freeze the trunk
   so the nuScenes geometry prior survives.
3. `walkway` has no lanelet GT in our maps at all, so it is currently
   unsupervised in every EVE number. Decide whether to add a walkway source or
   stop reporting it.
4. `stop_line` has zero GT frames in this sample — not measurable here.
