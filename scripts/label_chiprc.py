"""Review cropped NG solder joints and save a training manifest."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apl_solder.data import rows
from scripts.prepare_chiprc_dataset import publish

ACTIONS = {
    "1": ("左側 NG", "1", "0"),
    "2": ("右側 NG", "0", "1"),
    "3": ("雙側 NG", "1", "1"),
    "4": ("雙側 OK", "0", "0"),
    "5": ("排除", "", ""),
    "0": ("取消標註", "", ""),
}


def annotate(row, key):
    _, left, right = ACTIONS[key]
    status = "labeled" if left else "excluded" if key == "5" else "pending"
    row.update(left_label=left, right_label=right, status=status)


def run(folder, records, items):
    import tkinter as tk
    from tkinter import messagebox, ttk

    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("ChipRC 焊點標註")
    frame = ttk.Frame(root, padding=14)
    frame.pack()
    header = ttk.Label(frame, font=("", 16, "bold"))
    header.pack()
    source = ttk.Label(frame, wraplength=740)
    source.pack(pady=4)
    preview = ttk.Label(frame)
    preview.pack()
    sides = ttk.Frame(frame)
    sides.pack(pady=6)
    panels = [preview]
    for col, title in enumerate(("左焊點 · 青框", "右焊點 · 橘框（已翻轉）")):
        ttk.Label(sides, text=title).grid(row=0, column=col)
        panel = ttk.Label(sides)
        panel.grid(row=1, column=col, padx=16)
        panels.append(panel)
    status = ttk.Label(frame, font=("", 14, "bold"))
    status.pack(pady=4)
    actions = ttk.Frame(frame)
    actions.pack()
    nav = ttk.Frame(frame)
    nav.pack(pady=6)
    index = next((i for i, r in enumerate(items) if r["status"] == "pending"), 0)

    def show():
        row = items[index]
        pending = sum(r["status"] == "pending" for r in items)
        excluded = sum(r["status"] == "excluded" for r in items)
        header.config(
            text=f"NG 來源 {index + 1} / {len(items)}     待標 {pending}     排除 {excluded}"
        )
        source.config(text=row["image_path"])
        for panel, field, size in zip(
            panels,
            ("preview_path", "left_image_path", "right_image_path"),
            ((730, 240), (240, 240), (240, 240)),
        ):
            with Image.open(folder / row[field]) as im:
                scale = min(size[0] / im.width, size[1] / im.height)
                dims = tuple(max(1, round(n * scale)) for n in im.size)
                panel.image = ImageTk.PhotoImage(
                    im.resize(dims, Image.Resampling.LANCZOS)
                )
                panel.config(image=panel.image)
        state = {"pending": "待標註", "excluded": "已排除"}.get(row["status"])
        if not state:
            state = next(
                name
                for name, l, r in ACTIONS.values()
                if (l, r) == (row["left_label"], row["right_label"])
            )
        status.config(
            text=state + ("    ·    全部已處理，可關閉視窗" if not pending else "")
        )

    def move(step):
        nonlocal index
        index = (index + step) % len(items)
        show()

    def next_pending():
        for step in range(1, len(items) + 1):
            if items[(index + step) % len(items)]["status"] == "pending":
                return move(step)
        show()

    def apply(key):
        row = items[index]
        annotate(row, key)
        try:
            publish(folder, records)
        except OSError as exc:
            messagebox.showerror("未完成儲存，請關閉佔用 CSV 的程式後重試", str(exc))
            show()
            return
        if key == "0":
            show()
        else:
            next_pending()

    for key, (name, _, _) in ACTIONS.items():
        ttk.Button(actions, text=f"{key}  {name}", command=lambda k=key: apply(k)).pack(
            side="left"
        )
        root.bind(key, lambda event, k=key: apply(k))
    for key, name, command in (
        ("<Left>", "← 上一張", lambda: move(-1)),
        ("<Right>", "下一張 →", lambda: move(1)),
        ("s", "S 跳過至下一張待標", next_pending),
    ):
        ttk.Button(nav, text=name, command=command).pack(side="left")
        root.bind(key, lambda event, fn=command: fn())
    ttk.Label(frame, text="每次標註自動儲存 · 待標與排除樣本不列入 manifest.csv").pack()
    show()
    root.mainloop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", type=Path, required=True, help="Prepared dataset directory"
    )
    folder = p.parse_args().source.resolve()
    path = folder / "annotations.csv"
    if not path.is_file():
        p.error("找不到 annotations.csv，請指定裁切工具的輸出目錄")
    records = rows(path)
    items = [r for r in records if r["source_class"] == "NG"]
    if not items:
        p.error("沒有成功裁切的 NG 樣本，請檢查 review.csv")
    for row in items:
        for field in ("preview_path", "left_image_path", "right_image_path"):
            if not (folder / row[field]).is_file():
                p.error(f"找不到 {row[field]}")
    publish(folder, records)
    try:
        run(folder, records, items)
    except ImportError as exc:
        p.error(f"請使用支援 Tkinter 的 Python 環境：{exc}")


if __name__ == "__main__":
    main()
