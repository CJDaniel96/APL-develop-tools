import importlib.util
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from apl_solder.cli import export
from apl_solder.data import crop, split, write
from apl_solder.model import SolderSiameseNet, objective
from apl_solder.train import decide, load
from scripts.yolo_classify import Detection

C = dict(
    yaml.safe_load(Path("configs/solder_siamese.yaml").read_text()),
    pretrained=False,
    image_size=64,
)


class Solder(unittest.TestCase):
    def test_crop(self):
        im = np.zeros((200, 200, 3), np.uint8)
        im[:, 45:57] = 200
        im[:, 143:155] = 200
        for angle in (0, 30, 90):
            p = cv2.boxPoints(((100, 100), (80, 40), angle))
            img = cv2.warpAffine(
                im, cv2.getRotationMatrix2D((99.5, 99.5), -angle, 1), (200, 200)
            )
            (a, b), _ = crop(
                img,
                Detection(0, "good", 1, (0, 0, 0, 0), tuple(map(tuple, p))),
                C["roi"],
            )
            self.assertGreater(a.max(), 100)
            self.assertLess(np.abs(a.astype(float) - b).mean(), 2)
        with self.assertRaises(ValueError):
            crop(
                im,
                Detection(0, "good", 1, (0, 0, 0, 0), tuple(map(tuple, p - 90))),
                C["roi"],
            )

    def test_voc_pixels(self):
        from PIL import Image
        from scripts.crop_voc_sides import Box, crop_side

        im = np.random.default_rng(7).integers(256, size=(200, 200, 3), dtype=np.uint8)
        for angle in (0, 30, -90):
            points = cv2.boxPoints(((100, 100), (80, 40), angle))
            det = Detection(0, "good", 1, (0, 0, 0, 0), tuple(map(tuple, points)))
            pair, _ = crop(im, det, C["roi"])
            box = Box(100, 100, 80, 40, np.deg2rad(angle))
            for right, result in enumerate(pair):
                expected = np.asarray(
                    crop_side(Image.fromarray(im), box, right=bool(right))
                )
                if right:
                    expected = expected[:, ::-1]
                self.assertEqual(result.shape, (40, 40, 3))
                np.testing.assert_allclose(result, expected, atol=1)

    def test_split(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.csv"
            data = [
                dict(
                    sample_id=i,
                    board_id=i // 4,
                    left_label=i % 2,
                    right_label=i // 2 % 2,
                )
                for i in range(40)
            ]
            write(path, data)
            tr, val, test = split(path, C)
            self.assertFalse(
                {r["board_id"] for r in tr} & {r["board_id"] for r in val + test}
            )
            for r in tr:
                self.assertEqual(
                    r["pair_label"], int(r["left_label"] != r["right_label"])
                )
            data[0]["left_label"] = ""
            write(path, data)
            with self.assertRaises(ValueError):
                split(path, C)

    def test_pair_calibration_split(self):
        from apl_solder.train import train

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            path = out / "data.csv"
            data = [
                dict(sample_id=i, board_id=i, left_label=i % 2, right_label=i % 2)
                for i in range(20)
            ]
            write(path, data)
            with self.assertRaisesRegex(ValueError, "validation needs pair_label"):
                train(path, out, C, "cpu", None)
            self.assertTrue((out / "split.csv").exists())
            original, _, test = split(path, C)
            for row in original[:2]:
                sample = data[int(row["sample_id"])]
                sample["right_label"] = 1 - sample["left_label"]
            write(path, data)
            parts = split(path, C, for_training=True)
            self.assertEqual(parts, split(path, C, for_training=True))
            self.assertEqual(parts[2], test)
            for part in parts[:2]:
                self.assertEqual({r["pair_label"] for r in part}, {0, 1})
            fixed = dict(C, thresholds=[0.5] * 3)
            self.assertEqual(split(path, fixed, for_training=True), split(path, C))

    def test_decisions(self):
        t = [0.5] * 3
        self.assertEqual(decide([0.9, 0.95, 0.05], t), "NG")
        self.assertEqual(decide([0.1, 0.1, 0.8], t), "REVIEW")
        self.assertEqual(decide([0.1, 0.1, 0.1], t), "OK")
        self.assertEqual(decide([np.nan, 0, 0], t), "REVIEW")

    def test_network(self):
        torch.set_num_threads(2)
        model = SolderSiameseNet(C).eval()
        a, b = torch.randn(2, 1, 3, 64, 64)
        x = model(a, b)
        y = model(b, a)
        torch.testing.assert_close(x["left_logits"], y["right_logits"])
        torch.testing.assert_close(x["pair_logits"], y["pair_logits"])
        loss = objective(x, torch.ones(1, 3), C)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.pt"
            torch.save(dict(config=C, model=model.state_dict()), path)
            restored, _ = load(path, "cpu")
            torch.testing.assert_close(restored(a, b)["left_logits"], x["left_logits"])

    @unittest.skipUnless(
        all(importlib.util.find_spec(k) for k in ("onnx", "onnxruntime")),
        "optional ONNX",
    )
    def test_onnx(self):
        with tempfile.TemporaryDirectory() as d:
            export(SolderSiameseNet(C), C, Path(d))

    def test_infer_ok_label(self):
        from unittest.mock import patch

        from apl_solder.cli import main

        ck = {"config": {"ok_label": "good"}}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("apl_solder.cli.load", return_value=(None, ck)),
            patch("ultralytics.YOLO") as yolo,
            patch("apl_solder.cli.inspect", return_value="OK") as inspect,
        ):
            image = Path(tmp) / "input.png"
            cv2.imwrite(str(image), np.zeros((32, 32, 3), np.uint8))
            args = [
                "cli",
                "infer",
                "--source",
                str(image),
                "--yolo",
                "obb.pt",
                "--checkpoint",
                "best.pt",
                "--out",
            ]
            yolo.return_value.names = {0: "ChipRC"}
            with patch("sys.argv", args + [str(Path(tmp) / "bad")]):
                with self.assertRaisesRegex(ValueError, "good.*--ok-label.*ChipRC"):
                    main()
            with patch(
                "sys.argv", args + [str(Path(tmp) / "run"), "--ok-label", "ChipRC"]
            ):
                main()
            self.assertEqual(inspect.call_args.args[3]["config"]["ok_label"], "ChipRC")
            self.assertEqual(ck["config"]["ok_label"], "good")
            yolo.return_value.names = {0: "good"}
            with patch("sys.argv", args + [str(Path(tmp) / "default")]):
                main()
            self.assertEqual(inspect.call_args.args[3]["config"]["ok_label"], "good")

    def test_yolo_gate(self):
        from unittest.mock import Mock, patch

        from apl_solder.cli import inspect

        image = np.zeros((200, 200, 3), np.uint8)
        detector = Mock()
        detector.predict.return_value = [Mock(names={0: "good", 1: "bad"})]
        ck = dict(config=C, thresholds=[0.5] * 3)
        model = Mock(
            return_value={
                k + "_logits": torch.tensor([[v]])
                for k, v in zip(("left", "right", "pair"), [-2.0, 2.0, 2.0])
            }
        )
        d = Detection(
            0,
            "good",
            0.99,
            (60, 80, 140, 120),
            ((60, 80), (140, 80), (140, 120), (60, 120)),
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "apl_solder.cli.detections_from_result", return_value=[d]
            ) as detections,
        ):
            self.assertEqual(
                inspect(image, detector, model, ck, "cpu", Path(tmp), 0, {}), "NG"
            )
            model.assert_called_once()
            detections.return_value = [Detection(1, "bad", 0.9, d.bbox, d.polygon)]
            self.assertEqual(
                inspect(image, detector, model, ck, "cpu", Path(tmp), 1, {}), "NG"
            )
            model.assert_called_once()
