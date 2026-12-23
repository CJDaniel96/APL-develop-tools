import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import yaml
from ultralytics.engine.results import Results

from apl_solder.data import rows, split
from scripts.label_chiprc import annotate
from scripts.prepare_chiprc_dataset import prepare, publish


class ChipRC(unittest.TestCase):
    def test_prepare_label_resume_and_split(self):
        config = yaml.safe_load(Path("configs/solder_siamese.yaml").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok, ng, out = (root / name for name in ("OK", "NG", "prepared"))
            image = np.zeros((200, 200, 3), np.uint8)
            image[:, 45:57] = 200
            image[:, 143:155] = 200
            for folder in (ok, ng):
                for board in ("A", "B", "C"):
                    (folder / board).mkdir(parents=True)
                    cv2.imwrite(str(folder / board / "same.png"), image)
            (ng / "C/broken.png").write_bytes(b"")
            cv2.imwrite(str(ng / "C/z.png"), image)
            model = Mock(task="obb", names={0: "chip"})

            def prediction(img, **kwargs):
                box = np.array([[100, 100, 80, 40, 0, 0.95, 0]], dtype=np.float32)
                if model.predict.call_count == 7:
                    box = box[:0]
                return [Results(img, "test.png", model.names, obb=box)]

            model.predict.side_effect = prediction
            prepare(model, (ok, ng), out, config, {"chip"}, re.compile(r"^([^/]+)/"))
            records = rows(out / "annotations.csv")
            self.assertEqual(len(records), 6)
            self.assertEqual(len(rows(out / "review.csv")), 2)
            self.assertEqual(len(rows(out / "manifest.csv")), 3)
            for row in records:
                left, right = (
                    cv2.imread(str(out / row[name + "_image_path"]))
                    for name in ("left", "right")
                )
                self.assertGreater(left.max(), 100)
                self.assertLess(np.abs(left.astype(float) - right).mean(), 2)
                self.assertTrue((out / row["preview_path"]).is_file())
            for row, key in zip(records[3:], "125"):
                annotate(row, key)
            publish(out, records)
            records = rows(out / "annotations.csv")
            self.assertEqual(records[-1]["status"], "excluded")
            self.assertEqual(len(rows(out / "manifest.csv")), 5)
            annotate(records[-1], "3")
            annotate(records[-2], "4")
            annotate(records[-3], "0")
            publish(out, records)
            groups = split(out / "manifest.csv", config)
            self.assertEqual(sum(map(len, groups)), 5)
            self.assertEqual(
                {r["board_id"] for g in groups for r in g}, {"A", "B", "C"}
            )
            self.assertEqual(
                [
                    (r["left_label"], r["right_label"])
                    for r in rows(out / "manifest.csv")[-2:]
                ],
                [("0", "0"), ("1", "1")],
            )
            with self.assertRaises(ValueError):
                prepare(model, (ok, ng), out, config, {"chip"})
