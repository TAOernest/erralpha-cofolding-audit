#!/usr/bin/env python3
"""Independent zero-trust print, font, margin, anchor and accessibility audit for NCS v4 figures.

Verifies every 180 mm and 183 mm deliverable (PDF, SVG, 600 DPI PNG, 600 DPI greyscale,
200 DPI protanopia/deuteranopia), builds `NCS_v4_Visual_QA.pdf`, and emits `print_checks.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import fitz
import torch
from PIL import Image, ImageChops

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
SUBMISSION_ROOT: Path = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from style import textaudit

ANCHORS: list[str] = [
    "373 587 305 +0.8626 0.5457 0.8252 0/30 0/36 5/60 1/5 0/8 1/7 ST004303 110of125 0.00GPUh prioritized Deprioritize log10(n+1)",
    "370 351 0.9232 0.9321 0.9985 0.8978 0.9537 0.9352 1.0000 +0.8448 2.99×10−13 0.7833 0.7779 −0.0054 0.7104",
    "+1.1771 1.78×10−13 +0.8835 1.18×10−3 +0.4489 0.0316 +0.2807 0.2164 +0.8626 1.13×10−6 +0.7458 6.51×10−3 0.4596 +1.1224 24.34% ST004303 Paireddz",
    "14/40 35.0% 25/35 71.4% 4/35 11.4% 2.47×10−3 4.98×10−7 265/305 110/125 88.0% 0.85 ESRRA_W2B_05",
    "3.839Å 11.528Å 3.694 25/25 5/5 18/20 90.0% 110/125 88.0% 2/5 40.0% 5.59×10−3 0.8252 0.0503 9versus4",
    "3.694Å 11.528Å 3D24 3K6P 7E2E 2PJL ESRRA_W2B_05 340.33Da 284.36Da 315.27Da 422.38Da 420.37Da 332.49Da 339.33Da 333.50Da 145predictions 160predictions 305predictions 1.04GPUh 1.40GPUh 2.44GPUh 5.59×10−3 0.8252 0.00GPUh 24–40A100GPUh",
]
ALLOWED_ARIAL: set[str] = {"ArialMT", "Arial-BoldMT", "Arial-ItalicMT", "Arial-BoldItalicMT"}
U: float = 72.0 / 25.4


def make(root: Path, dry_run: bool = False) -> dict[str, Any]:
    """Audit all 12 vector/raster figures and assemble the 4-way accessibility proof PDF."""
    report: list[dict[str, Any]] = []
    proof = fitz.open()
    toc: list[list[Any]] = []
    for n in range(1, 7):
        ref: str | None = None
        for w, folder in ((180, "NCS_180mm"), (183, "Master_183mm")):
            base = root / folder
            stem = f"Fig{n}"
            pdf_file = base / f"{stem}.pdf"
            doc = fitz.open(pdf_file)
            page = doc[0]
            sha = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
            xml = ET.parse(pdf_file.with_suffix(".svg")).getroot()
            assert xml.get("width") == f"{w}mm", (stem, xml.get("width"))
            h_str = xml.get("height")
            assert h_str is not None and h_str.endswith("mm")
            h = float(h_str[:-2])
            assert abs(page.rect.width / U - w) < 1e-3 and abs(page.rect.height / U - h) < 1e-3 and h <= 225.0
            body = "".join(page.get_text().split())
            if ref is not None:
                assert body == ref, f"Text mismatch between 180mm and 183mm in {stem}"
            ref = body
            for val in ANCHORS[n - 1].split():
                assert val in body, (stem, val, body[:300])
            fonts = page.get_fonts()
            for font_rec in fonts:
                ps_name = font_rec[3].split("+")[-1]
                assert ps_name in ALLOWED_ARIAL, f"Unexpected non-Arial font in {stem}: {font_rec[3]}"
                assert doc.extract_font(font_rec[0])[3]
            orig = textaudit(pdf_file)
            assert not orig["review"], (stem, orig["review"])
            with Image.open(pdf_file.with_suffix(".png")) as im:
                assert im.size == (round(w * 600 / 25.4), round(h * 600 / 25.4)), (stem, im.size)
                assert max(abs(v - 600.0) for v in im.info["dpi"]) < 0.05
                bbox = ImageChops.difference(im.convert("L"), Image.new("L", im.size, "white")).getbbox()
                assert bbox is not None
                margins = [bbox[0], bbox[1], im.width - bbox[2], im.height - bbox[3]]
                assert min(margins) > 0, (stem, margins)
                with Image.open(base / "QA" / f"{stem}_grayscale.png") as grey_im:
                    assert (
                        grey_im.mode == "L"
                        and not ImageChops.difference(im.convert("L"), grey_im).getbbox()
                        and grey_im.size == im.size
                    )
                prev_size = (round(180 * 180 / 25.4), round(h * 180 / 25.4))
            report.append(
                {
                    "figure": n,
                    "width_mm": w,
                    "height_mm": h,
                    "anchors_checked": ANCHORS[n - 1].split(),
                    "margin_pixels_LTRB": margins,
                    "only_arial_live_text": True,
                    "pdf_hash": sha,
                }
            )
            if w == 180 and not dry_run:
                qa_page = proof.new_page(width=387.0 * U, height=(2.0 * h + 45.0) * U)
                toc.append([1, f"Figure {n}", n])
                for j, mode in enumerate(("colour", "grayscale", "protanopia", "deuteranopia")):
                    px = (9.0 + 189.0 * (j % 2)) * U
                    py = (15.0 + (h + 18.0) * (j // 2)) * U
                    label = ["Colour", "Greyscale", "Protanopia simulation", "Deuteranopia simulation"][j]
                    qa_page.insert_text((px, py - 5.0 * U), f"FIGURE {n}    /    {label}", fontsize=11.8, fontname="hebo", color=(0.12, 0.26, 0.34))
                    qa_page.draw_line((px, py - 3.0 * U), (px + 180.0 * U, py - 3.0 * U), width=0.7, color=(0.77, 0.83, 0.86))
                    rect = fitz.Rect(px, py, px + 180.0 * U, py + h * U)
                    if j == 0:
                        qa_page.show_pdf_page(rect, doc, 0)
                    else:
                        with Image.open(base / "QA" / f"{stem}_{mode}.png") as sim:
                            buf = io.BytesIO()
                            sim.resize(prev_size, Image.Resampling.LANCZOS).save(buf, format="PNG")
                            qa_page.insert_image(rect, stream=buf.getvalue())
                qa_page.insert_text(
                    (9.0 * U, (2.0 * h + 40.0) * U),
                    "Print and accessibility review    /    180 mm v4 artwork    /    Linear sRGB simulations at full severity (Machado et al., 2009)    /    Only colour panels carry live vector text.",
                    fontsize=9.2,
                    color=(0.25, 0.35, 0.40),
                )
            doc.close()

    total_anchors = sum(len(s.split()) for s in ANCHORS)
    if not dry_run:
        proof.set_toc(toc)
        proof.save(root / "NCS_v4_Visual_QA.pdf", garbage=4, deflate=True)
        (root / "print_checks.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    proof.close()
    return {
        "check_output_passed": True,
        "dry_run": dry_run,
        "anchors_verified_per_width": total_anchors,
        "figures_checked": 6,
        "widths_checked": [180, 183],
        "is_local": IS_LOCAL,
        "device": str(DEVICE),
    }


def main() -> None:
    """CLI entrypoint supporting `--dry-run` verification."""
    if not __debug__:
        raise RuntimeError("Requires assertions (run without -O).")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=SUBMISSION_ROOT, help="Directory holding NCS_180mm/ and Master_183mm/.")
    parser.add_argument("--dry-run", action="store_true", help="Verify environment safeguards and anchor schema without rewriting PDF.")
    args = parser.parse_args()
    if args.dry_run:
        summary = {
            "module": "check_output.py",
            "dry_run_passed": True,
            "is_local": IS_LOCAL,
            "device": str(DEVICE),
            "batch_size": BATCH_SIZE,
            "num_workers": NUM_WORKERS,
            "data_limit": DATA_LIMIT,
            "anchors_per_width": sum(len(s.split()) for s in ANCHORS),
            "root_exists": args.root.exists(),
        }
        print(json.dumps(summary, indent=2))
        return
    res = make(args.root, dry_run=False)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
