#!/usr/bin/env python3
"""Extract frames with N-sweep LiDAR accumulation (nuScenes-style), motion compensated.

The single-scan frames our extractor produces sample the road surface in rows
~0.4-0.5 m apart at 8 m, so a 0.15 m lane stripe mostly falls between beams.
nuScenes trains on 10 accumulated sweeps for exactly this reason. This script
reproduces that: buffer the last N LiDAR messages, transform each into the
current ego frame using odom, and concatenate.

Output per frame: an npz with BOTH the single scan (`points`) and the
accumulated cloud (`points_multi`), plus the six camera JPEGs and calibration,
so the two can be compared on identical content.

  extract_sweeps.py BAG.mcap --out DIR --sweeps 10 --every 10 --duration 150
"""
import argparse
import io
import math
import os
import pathlib

import numpy as np

from mcap_ros2.reader import read_ros2_messages

LIDAR = "/lidar_cc/velodyne_points"
ODOM = "/novatel/oem7/odom"
# All eight pano cameras. The old 6-camera layout left a blind wedge at +-90
# degrees, which the camera-centric pipeline cannot afford.
PANOS = {
    "/camera_pano_nn/image_rect_compressed": 0,
    "/camera_pano_ne/image_rect_compressed": 1,
    "/camera_pano_nw/image_rect_compressed": 2,
    "/camera_pano_ss/image_rect_compressed": 3,
    "/camera_pano_sw/image_rect_compressed": 4,
    "/camera_pano_se/image_rect_compressed": 5,
    "/camera_pano_ee/image_rect_compressed": 6,
    "/camera_pano_ww/image_rect_compressed": 7,
}
INFO = {k.replace("image_rect_compressed", "camera_info"): v for k, v in PANOS.items()}
FRAME_TO_SLOT = {"camera_pano_nn": 0, "camera_pano_ne": 1, "camera_pano_nw": 2,
                 "camera_pano_ss": 3, "camera_pano_sw": 4, "camera_pano_se": 5,
                 "camera_pano_ee": 6, "camera_pano_ww": 7,
                 "lidar_cc": "lidar"}
CAM_NAMES = ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK",
             "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "CAM_RIGHT", "CAM_LEFT"]


def cloud_to_numpy(msg):
    ps, n = msg.point_step, msg.height * msg.width
    raw = np.frombuffer(msg.data, dtype=np.uint8, count=n * ps).reshape(n, ps)
    offs = {f.name: f.offset for f in msg.fields}
    out = np.zeros((n, 5), dtype=np.float32)
    for k, name in enumerate(("x", "y", "z", "intensity")):
        if name in offs:
            o = offs[name]
            out[:, k] = raw[:, o:o + 4].copy().view("<f4").ravel()
    return out[np.isfinite(out[:, :3]).all(axis=1)]


def quat_to_mat(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def se2(stamp, x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    T[0, 3], T[1, 3] = x, y
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag", nargs="?", default="")
    ap.add_argument("--drive-id", default="", help="Drive file id: read over HTTP ranges, no rclone")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sweeps", type=int, default=10)
    ap.add_argument("--every", type=float, default=10.0, help="seconds between saved frames")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = all)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--single-only", action="store_true", help="skip the accumulated cloud (saves 8x space)")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = pathlib.Path(args.bag).stem if args.bag else args.drive_id[:10]

    K = np.zeros((8, 3, 3))
    gotK = np.zeros(8, bool)
    c2e = np.zeros((8, 4, 4))
    l2e = np.zeros((4, 4))
    edges = {}
    cams = {i: [] for i in range(8)}

    odom = []                      # (stamp, 4x4)
    utm = None
    sweep_buf = []                 # (stamp, cloud, pose)
    t0 = None
    next_emit = 0.0
    written = 0

    def pose_at(stamp):
        if not odom:
            return np.eye(4)
        best = min(odom, key=lambda e: abs(e[0] - stamp))
        return best[1]

    if args.drive_id:
        from drive_http import HttpRangeFile
        stream = HttpRangeFile(args.drive_id)
        print(f"drive stream {stream.size / 2**30:.2f} GiB", flush=True)
        reader = read_ros2_messages(stream)
    else:
        reader = read_ros2_messages(args.bag)
    for m in reader:
        topic, r = m.channel.topic, m.ros_msg
        if topic in PANOS:
            h = getattr(r, "header", None)
            st = (h.stamp.sec * 10 ** 9 + h.stamp.nanosec) if h is not None else 0
            buf = cams[PANOS[topic]]
            buf.append((st, bytes(r.data)))
            if len(buf) > 30:
                del buf[:-15]
        elif topic in INFO and not gotK[INFO[topic]]:
            K[INFO[topic]] = np.array(r.k, np.float64).reshape(3, 3)
            gotK[INFO[topic]] = True
        elif topic in ("/tf", "/tf_static"):
            for tr in r.transforms:
                T = np.eye(4)
                T[:3, :3] = quat_to_mat(tr.transform.rotation.x, tr.transform.rotation.y,
                                        tr.transform.rotation.z, tr.transform.rotation.w)
                T[:3, 3] = [tr.transform.translation.x, tr.transform.translation.y,
                            tr.transform.translation.z]
                edges[tr.child_frame_id] = (tr.header.frame_id, T)
        elif topic == ODOM:
            h = r.header
            st = h.stamp.sec + h.stamp.nanosec * 1e-9
            q = r.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                             1 - 2 * (q.y * q.y + q.z * q.z))
            p = r.pose.pose.position
            odom.append((st, se2(st, p.x, p.y, yaw)))
            if utm is None:
                utm = np.array([p.x, p.y, yaw])
            if len(odom) > 400:
                del odom[:-300]
        elif topic == LIDAR:
            h = r.header
            st = h.stamp.sec + h.stamp.nanosec * 1e-9
            if t0 is None:
                t0 = st
            if args.duration and st - t0 > args.duration:
                break
            pts = cloud_to_numpy(r)
            sweep_buf.append((st, pts, pose_at(st)))
            if len(sweep_buf) > args.sweeps:
                del sweep_buf[0]
            if st - t0 < next_emit:
                continue
            next_emit = st - t0 + args.every
            if len(sweep_buf) < args.sweeps:
                continue

            cur = sweep_buf[-1][2]
            inv_cur = np.linalg.inv(cur)
            acc = []
            for s_st, s_pts, s_pose in sweep_buf:
                T = inv_cur @ s_pose
                p3 = s_pts[:, :3].astype(np.float64)
                out_xyz = (T[:3, :3] @ p3.T).T + T[:3, 3]
                acc.append(np.concatenate([out_xyz, s_pts[:, 3:4]], 1).astype(np.float32))
            multi = np.concatenate(acc, 0)

            jpegs = []
            for k in range(8):
                if not cams[k]:
                    break
                best = min(cams[k], key=lambda e: abs(e[0] - int(st * 1e9)))
                jpegs.append(best[1])
            if len(jpegs) < 8:
                continue
            if not l2e.any() or not c2e.any():
                def pose_in_base(frame, depth=0):
                    if frame not in edges or depth > 8:
                        return None
                    parent, T = edges[frame]
                    if parent == "base_link":
                        return T
                    up = pose_in_base(parent, depth + 1)
                    return None if up is None else up @ T
                for nm, slot in FRAME_TO_SLOT.items():
                    P = pose_in_base(nm)
                    if P is None:
                        continue
                    if slot == "lidar":
                        l2e = P
                    elif not c2e[slot].any():
                        c2e[slot] = P
                np.savez_compressed(out / "calib.npz", K=K, camera2ego=c2e, lidar2ego=l2e,
                                    names=np.array(["CAM_FRONT", "CAM_FRONT_RIGHT",
                                                    "CAM_FRONT_LEFT", "CAM_BACK",
                                                    "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]))
            # pose AT THIS FRAME (not once per bag -- that bug made every mask
            # in a bag use the first frame's position)
            cp = sweep_buf[-1][2]
            pyaw = math.atan2(cp[1, 0], cp[0, 0])
            cur_utm = np.array([cp[0, 3], cp[1, 3], pyaw])
            fields = dict(points=sweep_buf[-1][1].astype(np.float16),
                          jpegs=np.array(jpegs, dtype=object),
                          stamp=st, utm=cur_utm,
                          n_sweeps=len(sweep_buf))
            if not args.single_only:
                fields["points_multi"] = multi.astype(np.float16)
            np.savez_compressed(out / f"frame_{written:03d}.npz", **fields)
            written += 1
            print(f"  [{written}] t={st - t0:6.1f}s  single={len(sweep_buf[-1][1]):7d}  "
                  f"multi={len(multi):8d}", flush=True)
            if args.max_frames and written >= args.max_frames:
                break
    print(f"{name}: wrote {written} frames with {args.sweeps}-sweep accumulation")


if __name__ == "__main__":
    main()
