"""Ego-motion warping for temporal feature fusion.

Our frames are stored in the ego frame, one per ~20 m of travel, with the pose
(UTM + yaw) in the manifest. To fuse frame t-1 into frame t we need the SE(2)
between them: a point p in the current ego frame maps to the previous ego frame
as

    p_prev = R(yaw_t - yaw_{t-1}) p + R(-yaw_{t-1}) (e_t - e_{t-1})

and `affine_grid` wants the inverse direction (output -> input), which is
exactly that map. Both feature maps cover +/-extent metres and are normalised by
`extent`, so the translation scales the same way.
"""
import math

import torch
import torch.nn.functional as F


def relative_theta(prev_pose, cur_pose, extent=50.0):
    """2x3 affine (current-ego normalised -> previous-ego normalised)."""
    (ex_p, ey_p), yaw_p = prev_pose
    (ex_c, ey_c), yaw_c = cur_pose
    dy = yaw_c - yaw_p
    c, s = math.cos(dy), math.sin(dy)
    dx, dy_m = ex_c - ex_p, ey_c - ey_p
    cp, sp = math.cos(-yaw_p), math.sin(-yaw_p)      # rotate the translation back
    tx = cp * dx - sp * dy_m
    ty = sp * dx + cp * dy_m
    return torch.tensor([[c, -s, tx / extent], [s, c, ty / extent]], dtype=torch.float32)


def warp_to_current(prev_feat, theta):
    """Sample prev_feat (1,C,H,W) on the current frame's grid."""
    grid = F.affine_grid(theta.unsqueeze(0), prev_feat.shape, align_corners=False)
    return F.grid_sample(prev_feat, grid, mode="bilinear", align_corners=False,
                         padding_mode="zeros")


def build_pose_table(manifest_path):
    import json
    rows = json.loads(open(manifest_path).read())
    return {r["id"]: (tuple(r["utm"]), float(r["yaw"])) for r in rows}
