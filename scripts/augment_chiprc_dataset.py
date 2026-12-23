"""Build a portable ChipRC dataset with paired, train-only augmentation."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from apl_solder.data import has_both_pairs, save, split, write


def transform(pair, rng):
    # Same lighting and geometry for both ends, independent sensor noise.
    gamma = rng.uniform(0.92, 1.08)
    gain = rng.uniform(0.93, 1.07)
    bias = rng.uniform(-6, 6)
    flip = rng.random() < 0.5
    lut = np.clip(255 * gain * (np.arange(256) / 255) ** gamma + bias, 0, 255)
    result = []
    for image in pair:
        x = lut[image]
        if flip:
            x = x[::-1]
        result.append(np.clip(x + rng.normal(0, 1.5, x.shape), 0, 255).astype(np.uint8))
    return result


def build(source, out, config, ok_copies=1, ng_copies=3):
    if min(ok_copies, ng_copies) < 0:
        raise ValueError("copies must be nonnegative")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("請使用新的輸出目錄")
    c = dict(config)
    train, val, test = split(source, c, for_training=True)
    original_ids = {r["sample_id"] for part in (train, val, test) for r in part}
    if any(r.get("augmented_from") for r in train):
        raise ValueError("請使用原始 manifest.csv，避免再次擴增")
    if not has_both_pairs(train):
        print("警告：訓練集只有一種 pair_label，無法學習兩類配對差異。")
    if not has_both_pairs(val) and c["thresholds"] is None:
        c["thresholds"] = [0.5] * 3
        print("警告：驗證集缺配對類別，輸出設定改用未校準門檻 0.5，僅供實驗。")
    # Retain label-aware side swapping, disable extra photometric distortion.
    c["augment"] = {k: v if k == "swap" else 0 for k, v in c["augment"].items()}
    rng = np.random.default_rng(c["seed"])
    sides = ("left", "right")
    for side in sides:
        (out / side).mkdir(parents=True)
    records = []
    for name, part in (("train", train), ("val", val), ("test", test)):
        counts = Counter()
        for row in part:
            pair = []
            for side in sides:
                path = source.parent / row[side + "_image_path"]
                img = cv2.imread(str(path))
                if img is None or min(img.shape[:2]) < c["roi"]["min_pixels"]:
                    raise ValueError(f"無法讀取或 ROI 尺寸不足：{path}")
                pair.append(img)
            labels = row["left_label"] + row["right_label"]
            copies = (
                (ok_copies if labels == "00" else ng_copies) if name == "train" else 0
            )
            for i in range(copies + 1):
                key = f"{name}_{len(records):08d}"
                images = transform(pair, rng) if i else pair
                item = dict(row, dataset_split=name, augmented_from="")
                # Preview and body coordinates refer to the original image only.
                for field in ("image_path", "preview_path", "corners"):
                    item.pop(field, None)
                if i:
                    sample_id = key
                    while sample_id in original_ids:
                        sample_id = "aug_" + sample_id
                    item.update(sample_id=sample_id, augmented_from=row["sample_id"])
                for side, image in zip(sides, images):
                    relative = f"{side}/{key}.png"
                    save(out / relative, image)
                    item[side + "_image_path"] = relative
                counts[labels] += 1
                records.append(item)
        print(f"{name}: {len(part)} -> {counts.total()}  {dict(counts)}")
    write(out / "manifest.csv", records)
    split(out / "manifest.csv", c, for_training=True)
    (out / "train.yaml").write_text(
        yaml.safe_dump(c, sort_keys=False), encoding="utf-8"
    )
    print(
        f'uv run python -m apl_solder.cli train --source "{out / "manifest.csv"}" '
        f'--config "{out / "train.yaml"}" --out results/chiprc_aug_v1'
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, required=True, help="Original labeled manifest.csv"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "configs/solder_siamese.yaml")
    p.add_argument(
        "--ok-copies", type=int, default=1, help="Extra copies per 00 training pair"
    )
    p.add_argument(
        "--ng-copies",
        type=int,
        default=3,
        help="Extra copies per 01/10/11 training pair",
    )
    args = p.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        build(args.source, args.out, config, args.ok_copies, args.ng_copies)
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
