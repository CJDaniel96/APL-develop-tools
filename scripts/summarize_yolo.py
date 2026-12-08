#!/usr/bin/env python3
"""Export counts and charts from an existing YOLO classification output."""

from __future__ import annotations

import argparse
import csv
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.yolo_classify import (  # noqa: E402
    _DEFAULT_EXTENSIONS,
    _INFERENCE_DIR,
    _ORIGINAL_DIR,
)

_OK_COLOR = "#087E71"
_NG_COLOR = "#C34A30"
_CJK_FONTS = (
    "Microsoft JhengHei", "Heiti TC", "Noto Sans CJK TC", "Noto Sans CJK SC",
)


@dataclass(frozen=True)
class Summary:
    """Image counts and sorted NG categories from the output directory."""

    ok: int
    ng_categories: list[tuple[str, int]]

    @property
    def ng(self) -> int:
        return sum(count for _, count in self.ng_categories)

    @property
    def total(self) -> int:
        return self.ok + self.ng


def image_names(folder: Path, extensions: set[str]) -> set[str]:
    """Return the names of image files immediately inside a folder."""
    if not folder.is_dir():
        return set()
    return {
        image.name for image in folder.iterdir()
        if image.suffix.lower() in extensions and image.is_file()
    }


def count_category(folder: Path, extensions: set[str]) -> int:
    """Count same-named original and annotated images once per category."""
    names = image_names(folder, extensions)
    names.update(image_names(folder / _ORIGINAL_DIR, extensions))
    names.update(image_names(folder / _INFERENCE_DIR, extensions))
    return len(names)


def summarize(input_dir: Path, extensions: set[str]) -> Summary:
    """Read the classifier output, allowing a class directory to be absent."""
    ok_dir = input_dir / "OK"
    ng_dir = input_dir / "NG"
    if not (ok_dir.is_dir() or ng_dir.is_dir()):
        raise ValueError(f"No OK or NG directory found in {input_dir}")

    categories = []
    if ng_dir.is_dir():
        for folder in ng_dir.iterdir():
            if folder.is_dir():
                count = count_category(folder, extensions)
                if count:
                    categories.append((folder.name, count))
        uncategorized = len(image_names(ng_dir, extensions))
        if uncategorized:
            categories.append(("Uncategorized (NG root)", uncategorized))
    categories.sort(key=lambda item: (-item[1], item[0]))
    return Summary(count_category(ok_dir, extensions), categories)


def percentage(count: int, total: int) -> str:
    """Format a percentage for reports, leaving a zero denominator blank."""
    return f"{100 * count / total:.2f}" if total else ""


def write_chart(
    path: Path,
    title: str,
    axis_label: str,
    rows: list[tuple[str, int]],
    total: int,
    colors: list[str],
    font_families: list[str],
) -> None:
    """Render a slide-ready horizontal bar chart with counts and percentages."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    figure = Figure(
        figsize=(10, max(3, 1.9 + 0.55 * len(rows))),
        layout="constrained",
        facecolor="white",
    )
    ax = figure.subplots()
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", pad=18)
    if rows:
        labels = [textwrap.fill(label, width=28) for label, _ in rows]
        values = [100 * count / total if total else 0 for _, count in rows]
        bars = ax.barh(range(len(rows)), values, height=0.55, color=colors)
        ax.set_yticks(range(len(rows)), labels, fontfamily=font_families,
                      fontsize=11, parse_math=False)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xticks(range(0, 101, 20))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_xlabel(axis_label, fontsize=10, labelpad=9)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DCE4EB")
        for bar, (_, count) in zip(bars, rows, strict=True):
            share = f"{percentage(count, total)}%" if total else "N/A"
            ax.text(1.02, bar.get_y() + bar.get_height() / 2,
                    f"{count:,}  ({share})", transform=ax.get_yaxis_transform(),
                    ha="left", va="center", fontsize=11, fontweight="bold")
        ax.spines[:].set_visible(False)
    else:
        ax.text(0.5, 0.5, "No NG images", ha="center", va="center", fontsize=14)
        ax.set_axis_off()
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.24)


def export_report(output_dir: Path, summary: Summary) -> None:
    """Render the charts and CSV before updating their destination files."""
    from matplotlib.font_manager import get_font_names

    output_dir.mkdir(parents=True, exist_ok=True)
    total, ng = summary.total, summary.ng
    verdicts = [("OK", summary.ok), ("NG", ng)]
    installed_fonts = set(get_font_names())
    font_families = ["DejaVu Sans"]
    font_families.extend(font for font in _CJK_FONTS if font in installed_fonts)

    with TemporaryDirectory(prefix=".yolo-report-", dir=output_dir) as staging:
        staging_dir = Path(staging)
        write_chart(staging_dir / "ok_ng_overview.png",
                    f"AI verdict distribution ({total:,} images)",
                    "Share of all classified images", verdicts, total,
                    [_OK_COLOR, _NG_COLOR], font_families)
        write_chart(staging_dir / "ng_breakdown.png",
                    f"NG breakdown ({ng:,} images)", "Share of NG images",
                    summary.ng_categories, ng, [_NG_COLOR], font_families)
        with (staging_dir / "summary.csv").open(
            "w", newline="", encoding="utf-8-sig",
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["group", "label", "images", "percent_of_total",
                             "percent_of_ng"])
            for label, count in [("Total", total), *verdicts]:
                writer.writerow(["summary", label, count,
                                 percentage(count, total), ""])
            for label, count in summary.ng_categories:
                writer.writerow(["NG category", label, count,
                                 percentage(count, total),
                                 percentage(count, ng)])
        staged_files = list(staging_dir.iterdir())
        for path in staged_files:
            target = output_dir / path.name
            if target.is_dir():
                raise IsADirectoryError(f"Expected a report file at {target}")
        for path in staged_files:
            path.replace(output_dir / path.name)


def main(argv: list[str] | None = None) -> int:
    """Run the report CLI or prompt for the classifier output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", "--input-dir", type=Path,
                        help="YOLO output directory containing OK/ and/or NG/.")
    parser.add_argument("-o", "--output-dir", type=Path,
                        help="Report directory (default: <input>/report).")
    parser.add_argument("--ext", nargs="+", metavar="EXT",
                        default=_DEFAULT_EXTENSIONS,
                        help="Image extensions to count (YOLO defaults).")
    args = parser.parse_args(argv)
    input_dir = args.input
    if input_dir is None:
        try:
            entered = input("YOLO output directory: ").strip()
        except (EOFError, KeyboardInterrupt):
            parser.error("Enter an output directory or supply --input.")
        if len(entered) >= 2 and entered[0] == entered[-1] in ('"', "'"):
            entered = entered[1:-1]
        if not entered:
            parser.error("The input directory cannot be empty.")
        input_dir = Path(entered)

    extensions = {"." + ext.lower().lstrip(".") for ext in args.ext}
    try:
        input_dir = input_dir.expanduser().resolve()
        output_dir = args.output_dir or input_dir / "report"
        output_dir = output_dir.expanduser().resolve()
        if any(output_dir.is_relative_to((input_dir / verdict).resolve())
               for verdict in ("OK", "NG")):
            raise ValueError("Report directory cannot be inside OK/ or NG/.")
        summary = summarize(input_dir, extensions)
        export_report(output_dir, summary)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    total = summary.total
    print(f"Images counted: {total:,}")
    for label, count in (("OK", summary.ok), ("NG", summary.ng)):
        share = f"{percentage(count, total)}%" if total else "N/A"
        print(f"{label}: {count:,} ({share})")
    print(f"Report saved to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
