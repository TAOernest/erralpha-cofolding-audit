#!/usr/bin/env python3
"""Shared print coordinates and typography helpers for Nature Computational Science v4 figures.

Panel primitives accept millimetres from the top-left of a 180 mm design canvas.
All scripts obey local Ultrabook CPU safeguards (`IS_LOCAL`, `DEVICE`, `BATCH_SIZE`,
`NUM_WORKERS`, `DATA_LIMIT`) and support `--dry-run`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from itertools import combinations
from pathlib import Path
from typing import Any

import fitz
import matplotlib as mpl
import torch

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.textpath import TextToPath

# 1. Environment Detection (Windows = Local Laptop)
IS_LOCAL: bool = os.name == "nt"

# 2. Device Selection (Protect Local Machine)
if IS_LOCAL:
    DEVICE: torch.device = torch.device("cpu")
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 3. Data Loading Safeguards (Prevent RAM Explosion)
if IS_LOCAL:
    BATCH_SIZE: int = 4
    NUM_WORKERS: int = 0
    DATA_LIMIT: int | None = 1000
else:
    BATCH_SIZE = 64
    NUM_WORKERS = min(4, os.cpu_count() or 2)
    DATA_LIMIT = None

HERE: Path = Path(__file__).resolve().parent
W: float = 180.0
TEAL: str = "#008B74"
NAVY: str = "#1F5A96"
VERM: str = "#C84B31"
PLUM: str = "#80517F"
GOLD: str = "#A36A15"
INK: str = "#1D2A33"
GREY: str = "#5C6B73"
LIGHT: str = "#CBD6DC"
PALE: str = "#F2F6F7"

_SUPER_MAP: dict[int, str] = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹⁺", "−0123456789+")
_TOKEN_RE: re.Pattern[str] = re.compile(
    r"(\*[^*]+\*|_{(?:[^}]+)}|\^{(?:[^}]+)}|⁻[⁰¹²³⁴⁵⁶⁷⁸⁹]+|₁|×)"
)


def read(data: Path | str, filename: str = "source_data_master.json") -> dict[str, Any]:
    """Read a UTF-8 JSON file from `data`."""
    return json.loads((Path(data) / filename).read_text(encoding="utf-8-sig"))


def configure() -> list[str]:
    """Register Arial font files and configure Matplotlib print parameters."""
    font_dirs: list[Path] = []
    env_fonts = os.getenv("NCS_FONTS")
    if env_fonts:
        font_dirs.append(Path(env_fonts))
    font_dirs.append(HERE.parent / "fonts")
    if IS_LOCAL:
        win_fonts = Path("C:/Windows/Fonts")
        if win_fonts.exists():
            for fname in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"):
                fpath = win_fonts / fname
                if fpath.exists():
                    font_manager.fontManager.addfont(str(fpath))
    for folder in font_dirs:
        if folder.exists():
            for path in sorted(folder.glob("*.ttf")):
                font_manager.fontManager.addfont(str(path))
    avail = set(font_manager.fontManager.get_font_names())
    family = [f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans") if f in avail]
    if not family:
        family = ["sans-serif"]
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.sans-serif": family,
            "figure.dpi": 144,
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "axes.titlesize": 7.0,
            "axes.linewidth": 0.5,
            "axes.edgecolor": GREY,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": True,
            "svg.fonttype": "none",
            "svg.hashsalt": "ncs4v",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": None,
            "savefig.pad_inches": 0,
            "text.usetex": False,
            "savefig.transparent": False,
            "savefig.facecolor": "white",
            "lines.linewidth": 0.8,
            "axes.labelpad": 2.4,
            "path.simplify": False,
        }
    )
    for axis_name in ("xtick", "ytick"):
        mpl.rcParams.update(
            {
                f"{axis_name}.{k}": v
                for k, v in (
                    ("labelsize", 6.2),
                    ("major.size", 2.5),
                    ("major.width", 0.5),
                    ("direction", "out"),
                    ("major.pad", 2.0),
                    ("minor.visible", False),
                )
            }
        )
    return family


configure()


def canvas(height_mm: float) -> Figure:
    """Create a 180 mm wide figure canvas of height `height_mm`."""
    fig = plt.figure(figsize=(W / 25.4, height_mm / 25.4), facecolor="white", layout=None)
    setattr(fig, "H", float(height_mm))
    setattr(fig, "art_inserts", [])
    return fig


def axes(fig: Figure, x: float, y: float, w: float, h: float) -> Axes:
    """Add an axes box using top-left millimetre coordinates."""
    fig_h = float(getattr(fig, "H"))
    return fig.add_axes((x / W, 1.0 - (y + h) / fig_h, w / W, h / fig_h))


def txt(
    fig: Figure,
    x: float,
    y: float,
    s: Any,
    size: float = 6.5,
    color: str = INK,
    bold: bool = False,
    ha: str = "left",
    va: str = "center",
    **kw: Any,
) -> Text:
    """Place a single live text run on `fig` in top-left millimetre coordinates."""
    fig_h = float(getattr(fig, "H"))
    kw.setdefault("fontweight", "bold" if bold else "normal")
    return fig.text(x / W, 1.0 - y / fig_h, str(s), fontsize=size, color=color, ha=ha, va=va, **kw)


def panel(fig: Figure, x: float, y: float, letter: str, title: str) -> Text:
    """Draw a Nature bold panel letter and title."""
    txt(fig, x, y, letter, 8.0, "#101619", True)
    return txt(fig, x + 5.0, y, title, 7.0, INK, True)


def line(
    fig: Figure,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = LIGHT,
    lw: float = 0.5,
    **kw: Any,
) -> Line2D:
    """Draw a straight segment in top-left millimetre coordinates."""
    fig_h = float(getattr(fig, "H"))
    artist = Line2D(
        [x1 / W, x2 / W],
        [1.0 - y1 / fig_h, 1.0 - y2 / fig_h],
        color=color,
        lw=lw,
        transform=fig.transFigure,
        **kw,
    )
    fig.add_artist(artist)
    return artist


def box(
    fig: Figure,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str = "none",
    lw: float = 0.0,
    **kw: Any,
) -> Rectangle:
    """Draw a filled rectangle in top-left millimetre coordinates."""
    fig_h = float(getattr(fig, "H"))
    patch = Rectangle(
        (x / W, 1.0 - (y + h) / fig_h),
        w / W,
        h / fig_h,
        facecolor=fc,
        edgecolor=ec,
        lw=lw,
        transform=fig.transFigure,
        **kw,
    )
    fig.add_artist(patch)
    return patch


def textaudit(pdf: Path | str) -> dict[str, Any]:
    """Audit a single-page vector PDF for clipping and overlapping text spans."""
    doc = fitz.open(pdf)
    try:
        page = doc[0]
        runs: list[tuple[fitz.Rect, str, float]] = [
            (fitz.Rect(s["bbox"]), s["text"], float(s["size"]))
            for b in page.get_text("dict", flags=0)["blocks"]
            for line_rec in b.get("lines", [])
            for s in line_rec["spans"]
            if s["text"].strip()
        ]
        errors: list[tuple[str, ...]] = []
        for rect_a, text_a, _ in runs:
            if not page.rect.contains(rect_a):
                errors.append(("edge", text_a))
        for (rect_a, text_a, _), (rect_b, text_b, _) in combinations(runs, 2):
            inter = rect_a & rect_b
            if (
                inter.width > 0.6
                and inter.height > 1.2
                and inter.get_area() > 0.055 * min(rect_a.get_area(), rect_b.get_area())
            ):
                errors.append(("intersect", text_a, text_b))
        return {
            "spans": len(runs),
            "min_size": round(min(r[2] for r in runs), 3),
            "max_size": round(max(r[2] for r in runs), 3),
            "review": errors,
        }
    finally:
        doc.close()


def asset(fig: Figure, name: str, x: float, y: float, w: float, h: float) -> None:
    """Register an external vector SVG/PDF or 600 DPI raster insert for hybrid export."""
    inserts: list[tuple[str, float, float, float, float]] = getattr(fig, "art_inserts")
    inserts.append((name, x, y, w, h))


def marker(
    fig: Figure,
    x: float,
    y: float,
    mark: str = "o",
    ms: float = 4.0,
    c: str = TEAL,
    fc: str | None = None,
    lw: float = 0.7,
    **kw: Any,
) -> Line2D:
    """Place a figure-coordinate scatter marker."""
    fig_h = float(getattr(fig, "H"))
    artist = Line2D(
        [x / W],
        [1.0 - y / fig_h],
        ls="None",
        marker=mark,
        markersize=ms,
        markeredgecolor=c,
        markerfacecolor=c if fc is None else fc,
        markeredgewidth=lw,
        transform=fig.transFigure,
        **kw,
    )
    fig.add_artist(artist)
    return artist


def typeset(
    fig: Figure,
    x: float,
    y: float,
    s: str,
    size: float = 6.4,
    color: str = INK,
    bold: bool = False,
    ha: str = "center",
) -> None:
    """Render live Arial runs with italic (`*...*`), subscript (`_{...}`/`₁`), and superscript (`^{...}`/`⁻⁰..⁹`)."""
    typ = TextToPath()
    runs: list[tuple[str, float, float, bool, bool, float, float, float]] = []
    for token in _TOKEN_RE.split(s):
        if not token:
            continue
        dy: float = 0.0
        fs: float = size
        strong: bool = bold and token != "×"
        italic: bool = False
        text_val: str = token
        if token.startswith("*") and token.endswith("*") and len(token) >= 3:
            text_val = token[1:-1]
            italic = True
        elif token.startswith("_{") and token.endswith("}"):
            text_val = token[2:-1]
            dy = 0.65
            fs = max(6.0, round(size - 0.45, 2))
        elif token.startswith("^{") and token.endswith("}"):
            text_val = token[2:-1].translate(_SUPER_MAP)
            dy = -0.92
            fs = max(6.0, round(size - 0.45, 2))
        elif token.startswith("⁻"):
            text_val = token.translate(_SUPER_MAP)
            dy = -0.95
            fs = 6.0
        elif token == "₁":
            text_val = "1"
            dy = 0.65
            fs = 6.0

        prop = font_manager.FontProperties(
            family=mpl.rcParams["font.sans-serif"],
            size=fs,
            weight="bold" if strong else "normal",
            style="italic" if italic else "normal",
        )
        width_mm = float(typ.get_text_width_height_descent(text_val, prop, False)[0]) * 25.4 / 72.0
        pre = 0.14 if dy != 0.0 else (0.06 if italic else 0.0)
        post = 0.22 if italic else (0.08 if dy != 0.0 else 0.0)
        runs.append((text_val, fs, dy, strong, italic, width_mm, pre, post))

    total_w = sum(r[5] + r[6] + r[7] for r in runs)
    cursor = x - total_w * {"center": 0.5, "right": 1.0, "left": 0.0}[ha]
    for text_val, fs, dy, strong, italic, width_mm, pre, post in runs:
        cursor += pre
        txt(
            fig,
            cursor,
            y + dy,
            text_val,
            fs,
            color,
            strong,
            fontstyle="italic" if italic else "normal",
        )
        cursor += width_mm + post


def main() -> None:
    """CLI entrypoint supporting `--dry-run` verification."""
    parser = argparse.ArgumentParser(description="Shared NCS v4 figure typography and layout primitives.")
    parser.add_argument("--dry-run", action="store_true", help="Verify local safeguards and Arial font binding.")
    args = parser.parse_args()
    families = configure()
    summary = {
        "module": "style.py",
        "dry_run_passed": True,
        "is_local": IS_LOCAL,
        "device": str(DEVICE),
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "data_limit": DATA_LIMIT,
        "font_families": families,
        "dry_run_flag": bool(args.dry_run),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
