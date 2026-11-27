"""Dataset for Eve ring-road frames labelled from the lanelet2 map.

Reads the manifest produced by assemble_dataset.py: one record per frame with the
frame npz path, a calibration npz path, and a mask npz path. Frames stay where the
extractor wrote them; nothing is duplicated.

The six-class BEV head is kept intact. Our lanelet map only supports four classes
(drivable_area, ped_crossing, divider, stop_line), so those channels are filled
from the mask and the other two (walkway, carpark_area) are filled with zeros and
given zero class weight in the config -- supervised on nuScenes weights only if a
mixed run is used later.

  EveMapDataset:
    root / manifest / sessions  -> which records to include
    is_train                    -> ImageAug3D train vs test geometry
"""
import json
import pathlib

import numpy as np
import torch
from PIL import Image

from mmcv.parallel import DataContainer as DC
from mmdet3d.datasets.builder import DATASETS

CLASSES = ("drivable_area", "ped_crossing", "walkway", "stop_line",
           "carpark_area", "divider")
# classes our rasteriser produces, in the model's channel order
SRC = ("drivable_area", "ped_crossing", "divider", "stop_line")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
FINAL_DIM = (256, 704)


def _quat_to_mat(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@DATASETS.register_module()
class EveMapDataset(torch.utils.data.Dataset):
    CLASSES = CLASSES

    def __init__(self, root, manifest="manifest.json", sessions=None,
                 is_train=True, resize_lim=(0.45, 0.55), rot_lim=(-5.4, 5.4),
                 rand_flip=True, oversample_rare=0,
                 rare_classes=("ped_crossing", "stop_line"),
                 pipeline=None, test_mode=False, **kwargs):
        self.root = pathlib.Path(root).expanduser()
        recs = json.loads((self.root / manifest).read_text())
        if sessions:
            want = set(sessions if isinstance(sessions, (list, tuple)) else [sessions])
            recs = [r for r in recs if r["session"] in want]
        self.records = [r for r in recs if r.get("calib_path")]
        if oversample_rare and is_train:
            # rare classes are 0.03-0.3% of pixels; repeat the frames that contain
            # them so the batch sees positives at all
            extra = []
            for r in self.records:
                if any(r["px"].get(c, 0) > 0 for c in rare_classes):
                    extra.extend([r] * int(oversample_rare))
            self.records = self.records + extra
            print(f"[EveMapDataset] oversampled {len(extra)} rare-class draws "
                  f"-> {len(self.records)} samples")
        # mmdet's DistributedGroupSampler requires a per-sample group flag
        self.flag = np.zeros(len(self.records), dtype=np.uint8)
        self.is_train = is_train
        self.resize_lim = list(resize_lim)
        self.rot_lim = list(rot_lim)
        self.rand_flip = rand_flip
        self._aug = None
        print(f"[EveMapDataset] {len(self.records)} frames "
              f"({'train' if is_train else 'test'}) from {self.root}")

    # ------------------------------------------------------------------ helpers
    def _imgs_aug(self, jpegs, K):
        """6 JPEGs -> normalised (6,3,256,704) + aug matrix + aug intrinsics."""
        if self._aug is None:
            from mmdet3d.datasets.pipelines import ImageAug3D
            self._aug = ImageAug3D(
                final_dim=list(FINAL_DIM),
                resize_lim=self.resize_lim if self.is_train else [0.48, 0.48],
                bot_pct_lim=[0.0, 0.2] if self.is_train else [0.0, 0.0],
                rot_lim=self.rot_lim if self.is_train else [0.0, 0.0],
                rand_flip=self.rand_flip and self.is_train,
                is_train=self.is_train,
            )
        imgs = [Image.open(__import__("io").BytesIO(jb)).convert("RGB") for jb in jpegs]
        res = self._aug(dict(
            img=imgs, ori_shape=imgs[0].size,
            camera_intrinsics=[k.copy() for k in K],
            lidar2cam=[np.eye(4) for _ in range(6)],
            img_aug_matrix=[np.eye(4) for _ in range(6)],
            lidar_aug_matrix=np.eye(4), sample_idx=0))
        mats = np.stack([np.asarray(m, np.float64) for m in res["img_aug_matrix"]])
        arrs = []
        for im in res["img"]:
            a = np.asarray(im, np.float32)
            if a.max() > 1.5:
                a = a / 255.0
            arrs.append(((a - MEAN) / STD).transpose(2, 0, 1))
        Kin = np.einsum("nij,njk->nik", mats[:, :3, :3], K)
        return np.stack(arrs).astype(np.float32), mats.astype(np.float32), Kin.astype(np.float32)

    # --------------------------------------------------------------- interface
    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        frame = np.load(self.root / rec["frame_path"], allow_pickle=True)
        calib = np.load(self.root / rec["calib_path"], allow_pickle=True)
        mask = np.load(self.root / "masks" / f"{rec['id']}.npz", allow_pickle=True)

        K = calib["K"].astype(np.float64)
        c2e = calib["camera2ego"].astype(np.float64)
        l2e = calib["lidar2ego"].astype(np.float64)
        img, aug, Kin = self._imgs_aug(frame["jpegs"], K)

        c2l = np.stack([np.linalg.inv(l2e) @ c2e[i] for i in range(6)])
        l2c = np.stack([np.linalg.inv(c2l[i]) for i in range(6)])
        l2i = np.einsum("nij,njk->nik", Kin, l2c[:, :3, :])

        gt = np.zeros((len(CLASSES), 200, 200), dtype=np.float32)
        for name in SRC:
            if name in mask:
                gt[CLASSES.index(name)] = mask[name].astype(np.float32)

        pts = frame["points"].astype(np.float32)
        return dict(
            img=torch.from_numpy(img),
            # variable point counts per sample: collate must not try to stack
            points=DC(torch.from_numpy(pts), stack=False, cpu_only=False),
            camera2ego=torch.from_numpy(c2e.astype(np.float32)),
            lidar2ego=torch.from_numpy(l2e.astype(np.float32)),
            lidar2camera=torch.from_numpy(l2c[:, :3, :].astype(np.float32)),
            lidar2image=torch.from_numpy(l2i.astype(np.float32)),
            camera_intrinsics=torch.from_numpy(Kin),
            camera2lidar=torch.from_numpy(c2l.astype(np.float32)),
            img_aug_matrix=torch.from_numpy(aug),
            lidar_aug_matrix=torch.from_numpy(np.eye(4, dtype=np.float32)),
            # metas stays a python list through collate; unused detection keys
            # are omitted so the model's defaults apply
            metas=DC(dict(sample_id=rec["id"], session=rec["session"]),
                     cpu_only=True, stack=False),
            # forward() requires depths positionally; it is unused when the
            # depth loss is off (our config), so pass a per-sample None
            depths=DC(None, cpu_only=True, stack=False),
            gt_masks_bev=torch.from_numpy(gt),
        )

    def set_epoch(self, epoch):
        """No-op: the fork's runner calls this for epoch-dependent augmentation."""
        self._epoch = epoch

    def evaluate(self, results, **kwargs):
        raise NotImplementedError("use tools/eval_map.py for ring-road metrics")
