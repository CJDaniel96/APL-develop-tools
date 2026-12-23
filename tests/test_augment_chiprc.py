import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from apl_solder.data import rows, split, write
from scripts.augment_chiprc_dataset import build


class AugmentChipRC(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source.csv"
        self.out = self.root / "aug"
        self.c = yaml.safe_load(Path("configs/solder_siamese.yaml").read_text())
        self.img = np.random.default_rng(5).integers(
            256, size=(24, 24, 3), dtype=np.uint8
        )
        cv2.imwrite(str(self.root / "roi.png"), self.img)
        self.data = [
            {
                "sample_id": i,
                "board_id": i // 4,
                "left_image_path": "roi.png",
                "right_image_path": "roi.png",
                "left_label": i % 2,
                "right_label": i // 2 % 2,
            }
            for i in range(12)
        ]
        write(self.src, self.data)

    def test_train_only(self):
        build(self.src, self.out, self.c)
        c = yaml.safe_load((self.out / "train.yaml").read_text())
        self.assertIsNone(c["thresholds"])
        self.assertEqual(c["augment"]["noise"], 0)
        original = split(self.src, self.c)
        src = self.out / "manifest.csv"
        result = split(src, dict(c, seed=7))
        self.assertEqual(list(map(len, result)), [14, 4, 4])
        for before, after in zip(original, result):
            self.assertEqual(
                {r["board_id"] for r in before}, {r["board_id"] for r in after}
            )
            for r in after:
                image = cv2.imread(str(self.out / r["left_image_path"]))
                if r["augmented_from"]:
                    self.assertEqual(r["dataset_split"], "train")
                    parent = self.data[int(r["augmented_from"])]
                    for key in ("board_id", "left_label", "right_label"):
                        self.assertEqual(str(parent[key]), r[key])
                    self.assertFalse(np.array_equal(image, self.img))
                else:
                    np.testing.assert_array_equal(image, self.img)
        with self.assertRaises(ValueError):
            build(src, self.root / "repeat", c)
        records = rows(src)
        records[-1]["board_id"] = records[0]["board_id"]
        write(src, records)
        with self.assertRaisesRegex(ValueError, "group crosses"):
            split(src, c)

    def test_missing_pair(self):
        for r in self.data:
            r["right_label"] = r["left_label"]
        write(self.src, self.data)
        build(self.src, self.out, self.c, 0, 1)
        c = yaml.safe_load((self.out / "train.yaml").read_text())
        self.assertEqual(c["thresholds"], [0.5] * 3)
        self.assertIsNone(self.c["thresholds"])
        self.assertEqual(
            {r["pair_label"] for r in rows(self.out / "manifest.csv")}, {"0"}
        )
