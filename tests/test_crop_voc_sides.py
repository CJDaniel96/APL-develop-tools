import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.crop_voc_sides import main
from scripts.yolo_classify import Detection, write_pascal_voc


class SideCropTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.image = Image.new("RGB", (100, 100))
        for x in range(100):
            for y in range(100):
                self.image.putpixel((x, y), (x, y, 255))
        self.image.save(self.root / "part.png")

    def test_filter_padding_and_multiple_objects(self):
        write_pascal_voc(
            self.root / "part.xml", self.root / "part.png", (100, 100), 3,
            [Detection(0, "skip", 1, (1, 2, 3, 4)),
             Detection(1, "pin", 1, (0, 20, 60, 40)),
             Detection(1, "pin", 1, (10, 30, 20, 60))],
        )
        self.assertEqual(main(["-i", str(self.root), "-o", str(self.out), "-l", "pin"]), 0)
        self.assertEqual(len(list(self.out.glob("*.png"))), 4)
        for name, bounds in [
            ("0002_left", (-10, 20, 10, 40)), ("0002_right", (50, 20, 70, 40)),
            ("0003_left", (-5, 30, 25, 60)), ("0003_right", (5, 30, 35, 60)),
        ]:
            with Image.open(self.out / f"part_{name}.png") as actual:
                self.assertEqual(actual.tobytes(), self.image.crop(bounds).tobytes())

    def test_rotated_export_and_level_crops(self):
        # Width vector (48,36), height vector (-12,16).
        corners = ((32, 24), (80, 60), (68, 76), (20, 40))
        write_pascal_voc(
            self.root / "part.xml", self.root / "part.png", (100, 100), 3,
            [Detection(1, "pin", 1, (20, 24, 80, 76), corners)],
        )
        self.assertEqual(main(["-i", str(self.root), "-o", str(self.out), "-l", "pin"]), 0)
        preview_dir = self.root / "previews"
        with_preview = self.root / "with_preview"
        self.assertEqual(main([
            "-i", str(self.root), "-o", str(with_preview), "-l", "pin",
            "--preview-dir", str(preview_dir),
        ]), 0)
        with Image.open(preview_dir / "part_preview.png") as preview:
            self.assertEqual(preview.size, self.image.size)
            self.assertEqual(preview.getpixel((24, 18)), (0, 255, 255))
            self.assertEqual(preview.getpixel((72, 54)), (255, 165, 0))
            self.assertEqual(preview.getpixel((26, 32)), (26, 32, 255))
        with Image.open(self.root / "part.png") as original:
            self.assertEqual(original.tobytes(), self.image.tobytes())
        for file in self.out.glob("*.png"):
            self.assertEqual(file.read_bytes(), (with_preview / file.name).read_bytes())
        for side, cx, cy in [("left", 26, 32), ("right", 74, 68)]:
            with Image.open(self.out / f"part_0001_{side}.png") as crop:
                self.assertEqual(crop.size, (20, 20))
                for x, y in [(0, 0), (19, 0), (10, 10), (0, 19)]:
                    r, g, _ = crop.getpixel((x, y))
                    dx, dy = x - 9.5, y - 9.5
                    self.assertAlmostEqual(r, cx - .5 + .8 * dx - .6 * dy, delta=1.2)
                    self.assertAlmostEqual(g, cy - .5 + .6 * dx + .8 * dy, delta=1.2)
