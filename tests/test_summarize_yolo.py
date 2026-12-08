"""Regression checks for counting saved YOLO review artifacts."""

import tempfile
import unittest
from pathlib import Path

from scripts.summarize_yolo import percentage, summarize
from scripts.yolo_classify import _DEFAULT_EXTENSIONS


class SummarizeYoloTest(unittest.TestCase):
    def test_counts_paired_artifacts_once_per_category(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for relative in (
                "OK/original/part.JPG", "OK/inference/part.JPG",
                "OK/original/part.xml", "OK/measurements/part.json",
                "OK/original/part_1.jpg", "NG/scratch/original/part.JPG",
                "NG/scratch/inference/part.JPG", "NG/scratch/original/b.png",
                "NG/_no_detection/inference/c.webp", "NG/loose.png",
                "report/ok_ng_overview.png",
            ):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

            report = summarize(root, set(_DEFAULT_EXTENSIONS))

        self.assertEqual(report.ok, 2)
        self.assertEqual(report.ng_categories, [
            ("scratch", 2),
            ("Uncategorized (NG root)", 1),
            ("_no_detection", 1),
        ])
        self.assertEqual(percentage(report.ok, report.total), "33.33")
        self.assertEqual(percentage(report.ng, report.total), "66.67")
        self.assertEqual(percentage(2, report.ng), "50.00")

    def test_only_ok_directory_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "OK").mkdir()
            (root / "OK" / "part.bmp").touch()

            report = summarize(root, set(_DEFAULT_EXTENSIONS))

        self.assertEqual((report.ok, report.ng), (1, 0))
        self.assertEqual(percentage(report.ng, report.total), "0.00")
        self.assertEqual(percentage(0, 0), "")
