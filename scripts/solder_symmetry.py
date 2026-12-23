"""Measure mirrored Chip R/C solder joints from YOLO OBB images or CSV."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from skimage.feature import hog
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from apl_solder.data import crop, rows, save, write
from scripts.yolo_classify import (
    Detection,
    classify_detections,
    deduplicate_ok_detections,
    detections_from_result,
    find_images,
)


def compare(left, right, weight=0.4):
    """Inputs are aligned BGR crops, with the pad on the same side."""
    if left.shape != right.shape:
        raise ValueError("ROI shapes differ")
    gray = [
        cv2.resize(
            cv2.cvtColor(x, cv2.COLOR_BGR2GRAY),
            (96, 64),
            interpolation=cv2.INTER_LINEAR,
        )
        for x in (left, right)
    ]
    s, local = structural_similarity(*gray, data_range=255, full=True)
    heat = cv2.applyColorMap(
        (255 * np.clip(1 - local, 0, 1)).astype("uint8"), cv2.COLORMAP_JET
    )
    a, b = [
        hog(
            x,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=True,
        )
        for x in gray
    ]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-8:
        return dict(ssim=float(s), hog_similarity=None, symmetry_score=None), heat
    h = float(np.clip(a @ b / norm, 0, 1))
    return dict(
        ssim=float(s),
        hog_similarity=h,
        symmetry_score=float(weight * np.clip(s, 0, 1) + (1 - weight) * h),
    ), heat


def read(path, minimum):
    img = cv2.imread(str(path))
    if img is None or min(img.shape[:2]) < minimum:
        raise ValueError(f"unreadable or undersized: {path}")
    return img


def measure(row, root, model, c, args, prefix):
    minimum = c["roi"]["min_pixels"]
    if model is None and "left_image_path" in row:
        pair = [read(root / row[k + "_image_path"], minimum) for k in ("left", "right")]
    else:
        img = read(root / row["image_path"], minimum)
        if model is None:
            body = Detection(
                0,
                "body",
                1,
                (0, 0, 0, 0),
                tuple(map(tuple, json.loads(row["corners"]))),
            )
        else:
            res = model.predict(img, conf=c["confidence"], verbose=False)[0]
            ds = detections_from_result(res, res.names)
            if not ds:
                raise ValueError("no detection")
            ok = next(k for k, v in res.names.items() if v == c["ok_label"])
            bodies = deduplicate_ok_detections([d for d in ds if d.class_id == ok], 0.8)
            decision = classify_detections(
                ds, ok, 1, img.shape[1::-1], c["center_tolerance"]
            )
            row["yolo_result"] = "OK" if decision.is_ok else "NG"
            row["yolo_reason"] = decision.reason
            if len(bodies) != 1:
                raise ValueError("expected one body")
            body = bodies[0]
        pair, preview = crop(img, body, c["roi"])
        save(prefix / "preview.png", preview)
    for side, img in zip(("left", "right"), pair):
        save(prefix / (side + ".png"), img)
    scores, heat = compare(*pair, args.ssim_weight)
    row.update(scores)
    save(prefix / "heatmap.png", heat)
    score = scores["symmetry_score"]
    if score is None:
        raise ValueError("insufficient gradients")
    if args.threshold is None:
        return "SCORED"
    return "REVIEW" if score < args.threshold else "PASS"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "-s",
        "--source",
        type=Path,
        required=True,
        help="raw.csv, manifest.csv, image or directory",
    )
    p.add_argument("-o", "--out", "--output-dir", type=Path, required=True)
    p.add_argument(
        "-m", "--model", "--yolo", type=Path, help="YOLO OBB weights for images"
    )
    p.add_argument("--config", type=Path, default=ROOT / "configs/solder_siamese.yaml")
    p.add_argument("--ok-label")
    p.add_argument(
        "--threshold",
        type=float,
        help="Review scores below this value (default: measure only)",
    )
    p.add_argument(
        "--ssim-weight", type=float, default=0.4, help="HOG weight = 1 - SSIM weight"
    )
    args = p.parse_args(argv)
    for v in (args.threshold, args.ssim_weight):
        if v is not None and not 0 <= v <= 1:
            p.error("threshold and weight must be in [0,1]")
    src = args.source.resolve()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        p.error("use an empty output directory")
    c = yaml.safe_load(args.config.read_text())
    if args.ok_label:
        c["ok_label"] = args.ok_label
    model = None
    if src.is_file() and src.suffix.lower() == ".csv":
        data = rows(src)
        if args.model:
            p.error("CSV mode uses supplied OBB corners or aligned crops, omit --model")
    else:
        if not args.model or not args.model.is_file():
            p.error("image mode requires --model path to OBB weights")
        from ultralytics import YOLO

        model = YOLO(str(args.model))
        if model.task != "obb" or c["ok_label"] not in model.names.values():
            p.error("check OBB model and --ok-label")
        data = [
            dict(image_path=str(path))
            for path in find_images(
                src, (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"), out
            )
        ]
    if not data:
        p.error("no samples")
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for i, source in enumerate(data):
        prefix = out / f"{i:06d}"
        prefix.mkdir()
        row = {
            k: v for k, v in source.items() if k not in ("yolo_result", "yolo_reason")
        }
        row.update(
            folder=prefix.name,
            ssim=None,
            hog_similarity=None,
            symmetry_score=None,
            reason="",
        )
        try:
            status = measure(row, src.parent, model, c, args, prefix)
        except (
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            IndexError,
            cv2.error,
        ) as exc:
            status = "REVIEW"
            row["reason"] = str(exc)
        row["symmetry_status"] = status
        row["result"] = "NG" if row.get("yolo_result") == "NG" else status
        results.append(row)
    write(out / "scores.csv", results)
    summary = dict(
        counts=Counter(r["result"] for r in results),
        threshold=args.threshold,
        ssim_weight=args.ssim_weight,
        roi=c["roi"],
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(out / "scores.csv", summary["counts"])


if __name__ == "__main__":
    main()
