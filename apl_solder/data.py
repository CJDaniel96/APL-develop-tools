import csv
import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.model_selection import GroupShuffleSplit
from torchvision.transforms import functional as F

from scripts.crop_voc_sides import Box, crop_side
from scripts.yolo_classify import Detection, obb_angle_degrees


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, data):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in data for k in r))
        )
        w.writeheader()
        w.writerows(data)


def crop(image, d, c):
    p = np.asarray(d.polygon, dtype=float)
    if p.shape != (4, 2) or not np.isfinite(p).all():
        raise ValueError("invalid corners")
    t = np.deg2rad(obb_angle_degrees(d))
    u = np.array([np.cos(t), np.sin(t)])
    v = np.array([-u[1], u[0]])
    L, H = np.ptp(p @ u), np.ptp(p @ v)
    # Old checkpoints embed the original proportional ROI configuration.
    mode = c.get("mode", "legacy" if "outside" in c else "voc_square")
    if mode == "legacy":
        return _legacy_crop(image, p, u, v, L, H, c)
    if mode != "voc_square":
        raise ValueError("unknown ROI mode")
    if round(H) < max(2, c["min_pixels"]) or L < H * c["min_aspect"]:
        raise ValueError("small or ambiguous OBB")
    center = p.mean(0)
    # VOC fills outside pixels black. Reject these samples before scoring.
    extent = (L / 2 + H / 2) * np.abs(u) + H / 2 * np.abs(v)
    if np.any(center - extent < -1e-6) or np.any(
        center + extent > np.array(image.shape[1::-1]) + 1e-6
    ):
        raise ValueError("clipped ROI")
    box = Box(*center, L, H, t)
    source = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    preview = source.copy()
    draw = ImageDraw.Draw(preview)
    pair = []
    for right in (False, True):
        side = crop_side(source, box, right=right, preview=draw)
        if right:
            side = side.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        pair.append(cv2.cvtColor(np.asarray(side), cv2.COLOR_RGB2BGR))
    return pair, cv2.cvtColor(np.asarray(preview), cv2.COLOR_RGB2BGR)


def _legacy_crop(image, p, u, v, L, H, c):
    w, h = round(L * (c["inside"] + c["outside"])), round(H * c["height"])
    if min(w, h, H) < max(2, c["min_pixels"]) or L < H * c["min_aspect"]:
        raise ValueError("small or ambiguous OBB")
    preview = image.copy()
    pair = []
    for sign in (-1, 1):
        q = np.float32(
            [
                p.mean(0) + sign * x * L * u + y * (h - 1) * v
                for y in (-0.5, 0.5)
                for x in (0.5 + c["outside"], 0.5 - c["inside"])
            ]
        )
        if (q < 0).any() or (q > [image.shape[1] - 1, image.shape[0] - 1]).any():
            raise ValueError("clipped ROI")
        M = cv2.getAffineTransform(q[:3], np.float32([[0, 0], [w - 1, 0], [0, h - 1]]))
        pair.append(cv2.warpAffine(image, M, (w, h)))
        cv2.polylines(
            preview,
            [q[[0, 1, 3, 2]].astype("int32")],
            True,
            (0, 255, 0) if sign < 0 else (0, 150, 255),
            1,
        )
    return pair, preview


def save(path, img):
    if not cv2.imwrite(str(path), img):
        raise OSError(str(path))


def prepare(src, out, c):
    valid = []
    bad = []
    for i, r in enumerate(rows(src)):
        try:
            img = cv2.imread(str(src.parent / r["image_path"]))
            if img is None:
                raise ValueError("unreadable image")
            p = tuple(map(tuple, json.loads(r["corners"])))
            pair, preview = crop(
                img, Detection(0, "body", 1, (0, 0, 0, 0), p), c["roi"]
            )
            save(out / f"{i}_preview.png", preview)
            for side, img in zip(("left", "right"), pair):
                name = f"{i}_{side}.png"
                save(out / name, img)
                r[side + "_image_path"] = name
            valid.append(r)
        except (ValueError, TypeError, cv2.error) as e:
            bad.append(dict(r, status="REVIEW", reason=str(e)))
    write(out / "manifest.csv", valid)
    write(out / "review.csv", bad)


def tensor(img, c, train=False):
    if img is None or min(img.shape[:2]) < c["roi"]["min_pixels"]:
        raise ValueError("invalid ROI")
    x = F.to_tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if train:
        a = c["augment"]
        for key, fn in [
            ("brightness", F.adjust_brightness),
            ("contrast", F.adjust_contrast),
            ("saturation", F.adjust_saturation),
            ("gamma", F.adjust_gamma),
        ]:
            x = fn(x, 1 + (2 * torch.rand(()).item() - 1) * a[key])
        if torch.rand(()) < a["blur"]:
            x = F.gaussian_blur(x, 3)
        x = (x + torch.randn_like(x) * a["noise"]).clamp(0, 1)
    n = c["image_size"]
    h, w = x.shape[-2:]
    x = F.resize(x, [max(1, round(n * s / max(h, w))) for s in (h, w)])
    h, w = x.shape[-2:]
    return F.pad(
        F.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        [(n - w) // 2, (n - h) // 2, (n - w + 1) // 2, (n - h + 1) // 2],
    )


def split(src, c, *, for_training=False):
    data = rows(src)
    if len({r["sample_id"] for r in data}) != len(data):
        raise ValueError("duplicate sample_id")
    for r in data:
        if not r[c["group"]].strip():
            raise ValueError("missing group")
        a, b = r["left_label"], r["right_label"]
        if a not in ("0", "1") or b not in ("0", "1"):
            raise ValueError("both side labels required")
        if r.get("component_label") and r["component_label"] != max(a, b):
            raise ValueError("inconsistent component label")
        r.update(component_label=max(a, b), pair_label=int(a != b))

    if data and "dataset_split" in data[0]:
        parts = {"train": [], "val": [], "test": []}
        groups = {}
        for r in data:
            name = r["dataset_split"]
            if name not in parts or (r.get("augmented_from") and name != "train"):
                raise ValueError("invalid dataset_split or augmentation outside train")
            if groups.setdefault(r[c["group"]], name) != name:
                raise ValueError("group crosses dataset splits")
            parts[name].append(r)
        if not all(parts.values()):
            raise ValueError("dataset_split requires train, val and test")
        return parts["train"], parts["val"], parts["test"]

    if len({r[c["group"]] for r in data}) < 3:
        raise ValueError(
            f"train/val/test require at least 3 distinct {c['group']} groups"
        )

    def cuts(items, f, attempts=1):
        splitter = GroupShuffleSplit(attempts, test_size=f, random_state=c["seed"])
        groups = [r[c["group"]] for r in items]
        for i, j in splitter.split(items, groups=groups):
            yield [items[k] for k in i], [items[k] for k in j]

    trainval, test = next(cuts(data, 0.15))
    # Preserve the original first draw and never resample the held-out test set.
    candidates = cuts(trainval, 0.15 / 0.85, 100)
    train, val = next(candidates)
    if for_training and c["thresholds"] is None and not has_both_pairs(val):
        group_counts = [
            len({r[c["group"]] for r in trainval if r["pair_label"] == label})
            for label in (0, 1)
        ]
        if min(group_counts) >= 2:
            for alternative, validation in candidates:
                if has_both_pairs(validation) and has_both_pairs(alternative):
                    print("Resampled train/val for pair calibration (test unchanged).")
                    return alternative, validation, test
        print(f"Train+val groups per pair class (0, 1): {group_counts}")
    return train, val, test


def has_both_pairs(items):
    # An unequal pair alone already provides both pooled side classes.
    return len({r["pair_label"] for r in items}) == 2


class Pairs(torch.utils.data.Dataset):
    def __init__(self, data, root, c, train=False):
        self.data, self.root, self.c, self.train = data, root, c, train

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        r = self.data[i]
        sides = ["left", "right"]
        if self.train and torch.rand(()) < self.c["augment"]["swap"]:
            sides.reverse()
        x = [
            tensor(
                cv2.imread(str(self.root / r[s + "_image_path"])), self.c, self.train
            )
            for s in sides
        ]
        a, b = [int(r[s + "_label"]) for s in sides]
        return *x, torch.tensor([a, b, a ^ b], dtype=torch.float32)
