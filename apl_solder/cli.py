import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from scripts.yolo_classify import (
    classify_detections,
    deduplicate_ok_detections,
    detections_from_result,
)

from .data import crop, prepare, save, tensor, write
from .train import decide, evaluate, load, logits, train


class Export(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, left, right):
        out = self.model(left, right)
        return tuple(out[n] for n in ("left_logits", "right_logits", "pair_logits"))


def export(model, c, out):
    import onnxruntime as ort

    wrapper = Export(model.cpu()).eval()
    n = c["image_size"]
    names = ["left_roi", "right_roi"]
    targets = ["left_logits", "right_logits", "pair_logits"]
    path = out / "solder.onnx"
    inputs = tuple(torch.randn(1, 3, n, n) for _ in names)
    torch.onnx.export(
        wrapper,
        inputs,
        str(path),
        input_names=names,
        output_names=targets,
        opset_version=17,
        dynamo=False,
        dynamic_axes={k: {0: "batch"} for k in names + targets},
    )
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        for b in (1, 3):
            args = [torch.randn(b, 3, n, n) for _ in names]
            actual = session.run(targets, dict(zip(names, [x.numpy() for x in args])))
            for a, e in zip(actual, wrapper(*args)):
                np.testing.assert_allclose(a, e.numpy(), rtol=1e-4, atol=1e-5)


@torch.inference_mode()
def inspect(img, yolo, model, ck, device, out, i, row):
    c = ck["config"]
    res = yolo.predict(img, conf=c["confidence"], verbose=False)[0]
    ds = detections_from_result(res, res.names)
    if not ds:
        raise ValueError("no detection")
    ok = next(k for k, v in res.names.items() if v == c["ok_label"])
    d = classify_detections(ds, ok, 1, img.shape[1::-1], c["center_tolerance"])
    row.update(yolo_result="OK" if d.is_ok else "NG", reason=d.reason)
    if not d.is_ok:
        return "NG"
    (body,) = deduplicate_ok_detections([x for x in ds if x.class_id == ok], 0.8)
    pair, preview = crop(img, body, c["roi"])
    for name, x in zip(("left", "right", "preview"), [*pair, preview]):
        save(out / f"{i}_{name}.png", x)
    args = [tensor(x, c).unsqueeze(0).to(device) for x in pair]
    p = logits(model(*args)).sigmoid()[0].tolist()
    if not np.isfinite(p).all():
        raise ValueError("invalid scores")
    row.update(
        left_ng_probability=p[0], right_ng_probability=p[1], pair_probability=p[2]
    )
    return decide(p, ck["thresholds"])


def infer(src, out, model, ck, device, weights, ok_label=None):
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    if ok_label is None:
        ok_label = ck["config"].get("ok_label")
    names = yolo.names
    if ok_label not in names.values():
        raise ValueError(
            f"unknown ok_label {ok_label!r}. Use --ok-label with the exact "
            f"YOLO class name (case-sensitive). Available classes: {names}"
        )
    ck = {**ck, "config": {**ck["config"], "ok_label": ok_label}}
    paths = (
        [src]
        if src.is_file()
        else sorted(
            p
            for p in src.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
            and not p.is_relative_to(out)
        )
    )
    if not paths:
        raise ValueError("no images")
    results = []
    for i, path in enumerate(paths):
        start = time.perf_counter()
        row = dict(index=i, image=str(path))
        try:
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError("unreadable")
            result = inspect(img, yolo, model, ck, device, out, i, row)
        except (
            RuntimeError,
            ValueError,
            TypeError,
            cv2.error,
            OSError,
            AssertionError,
            IndexError,
        ) as e:
            result = "REVIEW"
            row.update(reason=str(e))
        row.update(final_result=result, elapsed_ms=1000 * (time.perf_counter() - start))
        (out / result).mkdir(exist_ok=True)
        shutil.copyfile(path, out / result / f"{i}_{path.name}")
        results.append(row)
    write(out / "predictions.csv", results)
    (out / "predictions.json").write_text(json.dumps(results, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("prepare", "train", "evaluate", "infer", "export"):
        s = sub.add_parser(cmd)
        s.add_argument("--out", type=Path, required=True)
        if cmd != "export":
            s.add_argument("--source", type=Path, required=True)
        if cmd in ("prepare", "train"):
            s.add_argument("--config", default="configs/solder_siamese.yaml", type=Path)
        else:
            s.add_argument("--checkpoint", type=Path, required=True)
        if cmd == "train":
            s.add_argument("--resume", type=Path)
        if cmd == "infer":
            s.add_argument("--yolo", type=Path, required=True)
            s.add_argument(
                "--ok-label",
                help="YOLO OK body class name (case-sensitive, defaults to checkpoint)",
            )
        s.add_argument(
            "--device",
            choices=["cpu", "cuda", "mps"],
            default="cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu",
        )
    a = p.parse_args()
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        p.error("use a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd in ("prepare", "train"):
        c = yaml.safe_load(a.config.read_text())
        if a.cmd == "prepare":
            return prepare(a.source, out, c)
        return train(a.source, out, c, a.device, a.resume)
    model, ck = load(a.checkpoint, a.device)
    if a.cmd == "export":
        export(model, ck["config"], out)
        (out / "settings.json").write_text(
            json.dumps(dict(config=ck["config"], thresholds=ck["thresholds"]), indent=2)
        )
    elif a.cmd == "evaluate":
        evaluate(a.source, out, model, ck, a.device)
    else:
        infer(a.source.resolve(), out, model, ck, a.device, a.yolo, a.ok_label)


if __name__ == "__main__":
    main()
