import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts.solder_symmetry import Detection, compare, main, rows, save, write


class SymmetryTest(unittest.TestCase):
    def test_scores(self):
        x = np.random.default_rng(42).integers(0, 256, (64, 96, 3), dtype=np.uint8)
        self.assertAlmostEqual(compare(x, x)[0]["symmetry_score"], 1)
        y = x.copy()
        y[:, :45] = 0
        self.assertLess(compare(x, y)[0]["symmetry_score"], 0.9)
        self.assertIsNone(compare(x, x * 0)[0]["symmetry_score"])

    def test_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            x = np.zeros((201, 201, 3), np.uint8)
            x[:, 45:55] = 200
            x[:, 145:155] = 200
            save(root / "a.png", x)
            write(
                root / "in.csv",
                [
                    dict(image_path="a.png", corners=c)
                    for c in (
                        "[[60,80],[140,80],[140,120],[60,120]]",
                        "[[1,80],[81,80],[81,120],[1,120]]",
                    )
                ],
            )
            main(
                [
                    "-s",
                    str(root / "in.csv"),
                    "-o",
                    str(root / "out"),
                    "--threshold",
                    ".95",
                ]
            )
            a, b = rows(root / "out/scores.csv")
            self.assertEqual(a["result"], "PASS")
            self.assertEqual(b["result"], "REVIEW")
            self.assertTrue((root / "out/000000/heatmap.png").exists())
            write(
                root / "pair.csv",
                [
                    dict(
                        left_image_path="out/000000/left.png",
                        right_image_path="out/000000/right.png",
                    )
                ],
            )
            main(["-s", str(root / "pair.csv"), "-o", str(root / "pair")])
            r = rows(root / "pair/scores.csv")[0]
            self.assertEqual(r["result"], "SCORED")
            self.assertEqual(r["ssim"], a["ssim"])

    def test_yolo_ng(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("ultralytics.YOLO") as factory,
            patch("scripts.solder_symmetry.detections_from_result") as ds,
        ):
            root = Path(tmp)
            save(root / "a.png", np.zeros((200, 200, 3), np.uint8))
            (root / "model.pt").touch()
            model = factory.return_value
            model.task = "obb"
            model.names = {0: "good", 1: "bad"}
            model.predict.return_value = [Mock(names=model.names)]
            ds.return_value = [Detection(1, "bad", 0.9, (60, 80, 140, 120))]
            main(
                ["-s", str(root), "-m", str(root / "model.pt"), "-o", str(root / "out")]
            )
            self.assertEqual(rows(root / "out/scores.csv")[0]["result"], "NG")
