"""Crop aligned solder pairs from single-component OK and NG images."""

import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from apl_solder.data import crop, save
from scripts.yolo_classify import (
    deduplicate_ok_detections,
    detections_from_result,
    find_images,
)

EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
FIELDS = (
    "sample_id",
    "left_image_path",
    "right_image_path",
    "left_label",
    "right_label",
    "board_id",
    "source_class",
    "image_path",
    "preview_path",
)


def write_csv(path, fields, records):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    temp.replace(path)


def publish(out, records):
    write_csv(out / "annotations.csv", (*FIELDS, "status"), records)
    write_csv(
        out / "manifest.csv", FIELDS, (r for r in records if r["status"] == "labeled")
    )


def prepare(model, folders, out, config, labels, board_regex=None, device=None):
    if model.task != "obb" or not labels.issubset(model.names.values()):
        raise ValueError(f"需要 OBB 模型與有效的本體類別，模型類別為 {model.names}")
    ok, ng = folders
    if ok.is_relative_to(ng) or ng.is_relative_to(ok):
        raise ValueError("OK 和 NG 目錄不可相同或互相包含")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("請使用新的輸出目錄")
    inputs = []
    for source, folder in zip(("OK", "NG"), folders):
        if not folder.is_dir():
            raise ValueError(f"找不到目錄 {folder}")
        paths = find_images(folder, EXTENSIONS, out)
        if not paths:
            raise ValueError(f"找不到影像 {folder}")
        for path in paths:
            sample = f"{source}_{len(inputs):07d}"
            board = sample
            if board_regex:
                match = board_regex.search(path.relative_to(folder).as_posix())
                if not match or not (board := match.group(1)):
                    raise ValueError(f"無法取得板號 {path}")
            inputs.append((source, path, sample, board))

    for name in ("left", "right", "preview"):
        (out / name).mkdir(parents=True)
    records, review = [], []
    for i, (source, path, sample, board) in enumerate(inputs, 1):
        if i % 100 == 0:
            print(f"{i}/{len(inputs)}", flush=True)
        row = {
            "sample_id": sample,
            "image_path": str(path),
            "board_id": board,
            "source_class": source,
        }
        img = cv2.imread(str(path))
        if img is None:
            review.append(dict(row, reason="unreadable image"))
            continue
        result = model.predict(
            img, conf=config["confidence"], device=device, verbose=False
        )[0]
        bodies = deduplicate_ok_detections(
            [
                d
                for d in detections_from_result(result, result.names)
                if d.label in labels
            ],
            0.8,
        )
        if len(bodies) != 1:
            review.append(dict(row, reason=f"expected one body, got {len(bodies)}"))
            continue
        try:
            pair, preview = crop(img, bodies[0], config["roi"])
        except (ValueError, cv2.error) as exc:
            review.append(dict(row, reason=str(exc)))
            continue
        for name, image in zip(("left", "right", "preview"), (*pair, preview)):
            relative = f"{name}/{sample}.png"
            save(out / relative, image)
            row["preview_path" if name == "preview" else name + "_image_path"] = (
                relative
            )
        side = "0" if source == "OK" else ""
        records.append(
            dict(
                row,
                left_label=side,
                right_label=side,
                status="labeled" if side else "pending",
            )
        )
    write_csv(
        out / "review.csv",
        ("sample_id", "source_class", "image_path", "board_id", "reason"),
        review,
    )
    publish(out, records)
    pending = sum(r["status"] == "pending" for r in records)
    print(
        f"OK {len(records) - pending}，NG 待標 {pending}，裁切失敗 {len(review)} → {out}"
    )
    if pending == 0 or pending == len(records):
        print("警告：至少一類沒有成功裁切的影像，請檢查 review.csv 和本體類別。")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", "--yolo", type=Path, required=True)
    for key in ("ok", "ng", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--body-label",
        "--ok-label",
        action="append",
        help="OBB body class name, repeat for multiple classes",
    )
    p.add_argument(
        "--board-regex", help="Capture board ID from relative path (one group)"
    )
    p.add_argument("--device", help="Ultralytics device, e.g. cpu, mps, 0")
    p.add_argument("--config", type=Path, default=ROOT / "configs/solder_siamese.yaml")
    a = p.parse_args()
    if not a.model.is_file():
        p.error("請指定本機 YOLO OBB 權重檔")
    config = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    try:
        regex = re.compile(a.board_regex) if a.board_regex else None
        if regex and regex.groups != 1:
            p.error("--board-regex 必須包含一個擷取群組")
        if not regex:
            print("警告：未指定板號，將以單張圖片分組，同一 PCB 可能跨資料集。")
        from ultralytics import YOLO

        model = YOLO(str(a.model))
        labels = set(a.body_label or [config["ok_label"]])
        prepare(
            model,
            (a.ok.resolve(), a.ng.resolve()),
            a.out.resolve(),
            config,
            labels,
            regex,
            a.device,
        )
    except (ValueError, re.error, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
