#!/usr/bin/env python3
"""Extract two level square crops per matching Pascal VOC object."""

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Box:
    cx: float
    cy: float
    width: float
    height: float
    angle: float  # clockwise radians in image coordinates


def read_box(obj: ET.Element, degrees: bool) -> Box:
    def number(path: str) -> float:
        value = float(obj.findtext(path, ""))
        if not math.isfinite(value):
            raise ValueError(f"Invalid {path}")
        return value

    if obj.find("robndbox") is not None:
        cx, cy, width, height, angle = (
            number(f"robndbox/{key}") for key in ("cx", "cy", "w", "h", "angle")
        )
    else:
        x1, y1, x2, y2 = (
            number(f"bndbox/{key}") for key in ("xmin", "ymin", "xmax", "ymax")
        )
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        width, height = x2 - x1, y2 - y1
        angle = number("bndbox/angle") if obj.find("bndbox/angle") is not None else 0
    if width <= 0 or height <= 0:
        raise ValueError("Expected positive box dimensions")
    return Box(cx, cy, width, height, math.radians(angle) if degrees else angle)


def crop_side(
    image: Image.Image, box: Box, *, right: bool,
    preview: ImageDraw.ImageDraw | None = None,
) -> Image.Image:
    # Map output pixel coordinates directly into the source, sampling only once.
    c, s = math.cos(box.angle), math.sin(box.angle)
    offset = box.width / 2 if right else -box.width / 2
    x, y = box.cx + offset * c, box.cy + offset * s
    size = max(1, round(box.height))
    half = box.height / 2
    scale = box.height / size
    transform = (scale * c, -scale * s, x - half * (c - s),
                 scale * s, scale * c, y - half * (s + c))
    if preview is not None:
        a, b, tx, d, e, ty = transform
        corners = [
            (round(a * u + b * v + tx), round(d * u + e * v + ty))
            for u, v in ((0, 0), (size, 0), (size, size), (0, size))
        ]
        preview.polygon(corners, outline="orange" if right else "cyan",
                        width=max(1, min(size // 8, max(2, max(image.size) // 800))))
    return image.transform(
        (size, size), Image.Transform.AFFINE, transform,
        resample=Image.Resampling.BICUBIC, fillcolor="black",
    )


def image_path(root: ET.Element, directory: Path, stem: str) -> Path:
    name = Path(root.findtext("filename", "").strip().replace("\\", "/")).name
    if name and (directory / name).is_file():
        return directory / name
    matches = [
        p for p in directory.iterdir()
        if p.stem == stem and p.suffix.lower() in Image.registered_extensions()
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one image for {directory / stem}, found {len(matches)}")
    return matches[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True, help="XML file or directory")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("-l", "--label", action="append", required=True, help="Repeat for multiple labels")
    parser.add_argument("--image-dir", type=Path, help="Image root mirroring the XML tree")
    parser.add_argument("--preview-dir", type=Path,
                        help="Save outlined originals here (left: cyan, right: orange)")
    parser.add_argument("--angle-unit", choices=("rad", "deg"), default="rad")
    args = parser.parse_args(argv)
    source = args.input
    if source.is_file():
        base, files = source.parent, [source]
    else:
        base = source
        files = sorted(p for p in source.rglob("*") if p.suffix.lower() == ".xml" and p.is_file())
    if not files:
        parser.error(f"No XML files in {source}")

    written = errors = 0
    for xml in files:
        relative = xml.relative_to(base).parent
        try:
            root = ET.parse(xml).getroot()
            if root.tag != "annotation":
                raise ValueError("Expected Pascal VOC <annotation>")
            selected = [
                (index, obj) for index, obj in enumerate(root.findall("object"), 1)
                if obj.findtext("name", "").strip() in args.label
            ]
            if not selected:
                continue
            path = image_path(root, (args.image_dir or base) / relative, xml.stem)
            with Image.open(path) as original:
                image = original.convert("RGB")
            output = args.output / relative
            output.mkdir(parents=True, exist_ok=True)
            preview = image.copy() if args.preview_dir else None
            draw = ImageDraw.Draw(preview) if preview is not None else None
            before = written
            for index, obj in selected:
                try:
                    box = read_box(obj, args.angle_unit == "deg")
                    for side in ("left", "right"):
                        crop = crop_side(image, box, right=side == "right", preview=draw)
                        crop.save(output / f"{xml.stem}_{index:04d}_{side}.png")
                        written += 1
                except (ValueError, OSError, OverflowError) as exc:
                    print(f"{xml} object {index}: {exc}", file=sys.stderr)
                    errors += 1
            if preview is not None and written > before:
                target = args.preview_dir / relative / f"{xml.stem}_preview.png"
                if target.resolve() == path.resolve():
                    raise ValueError("Preview would overwrite the source image")
                target.parent.mkdir(parents=True, exist_ok=True)
                preview.save(target)
        except (ET.ParseError, OSError, ValueError) as exc:
            print(f"{xml}: {exc}", file=sys.stderr)
            errors += 1
    print(f"XML: {len(files)}, crops: {written}, errors: {errors}")
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
