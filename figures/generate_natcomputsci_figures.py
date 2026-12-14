#!/usr/bin/env python3
"""Master offline builder for all six Nature Computational Science v4 figures (180 mm & 183 mm).

Reads the nine immutable frozen workspace inputs directly (or from an optional zip archive),
verifies every SHA-256 fingerprint against `inputs.json`, builds genuine hybrid vector
PDF/SVG pages with live Arial typography, exports 600 DPI RGB PNGs, 600 DPI greyscale QA
proofs, and 200 DPI protanopia/deuteranopia accessibility simulations.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import fitz
import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image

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
REPO_ROOT: Path = HERE.parent
FROZEN_DATA_DIR: Path = REPO_ROOT / "data" / "frozen"
A: Path = HERE / "assets"
UNIT: float = 72.0 / 25.4

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

WORKSPACE_FROZEN_MAP: dict[str, Path] = {
    "source_data_master.json": REPO_ROOT / "workspace/05_figures_manuscript/source_data_master.json",
    "w2_m1_m2_multiomics_results.json": REPO_ROOT / "workspace/04_compute_experiments/w2_m1_m2_multiomics_results.json",
    "w2_s2_boltz2_discrimination_results.json": REPO_ROOT / "workspace/04_compute_experiments/w2_s2_boltz2_discrimination_results.json",
    "w2_s2b_joint_discrimination_results.json": REPO_ROOT / "workspace/04_compute_experiments/w2_s2b_joint_discrimination_results.json",
    "wave1_calibrated_cohort_metadata.csv": REPO_ROOT / "workspace/01_evidence/wave1_calibrated_cohort_metadata.csv",
    "wave1_enpp2_gate_results.json": REPO_ROOT / "workspace/02_omics_structure/wave1_enpp2_gate_results.json",
    "wave1c_branch2_sar_safety_ms2.json": REPO_ROOT / "workspace/03_chem_metabolomics/wave1c_branch2_sar_safety_ms2.json",
    "wave4_consolidated_freeze_receipt.json": REPO_ROOT / "workspace/05_figures_manuscript/wave4_consolidated_freeze_receipt.json",
    "wave4b_per_subject_plot_data.json": REPO_ROOT / "workspace/05_figures_manuscript/wave4b_per_subject_plot_data.json",
}

SIMS: dict[str, list[list[float]]] = {
    "protanopia": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "deuteranopia": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.01182, 0.04294, 0.968881],
    ],
}


def digest(b: bytes) -> str:
    """Compute SHA-256 hex digest."""
    return hashlib.sha256(b).hexdigest()


def vector(fig: Figure, target: Path) -> None:
    """Emit a genuine hybrid vector PDF and SVG, inserting raster only for PyMOL 3D plates."""
    target = Path(target)
    inserts: list[tuple[str, float, float, float, float]] = list(getattr(fig, "art_inserts", []))
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="pdf",
        dpi=600,
        facecolor="none" if inserts else "white",
        metadata={"CreationDate": None, "Creator": "Matplotlib + PyMuPDF"},
    )
    pdf = fitz.open(stream=buf.getvalue(), filetype="pdf")
    page = pdf[0]
    buf_svg = io.BytesIO()
    fig.savefig(buf_svg, format="svg", dpi=600, metadata={"Date": None})
    svg = buf_svg.getvalue().decode("utf-8")
    extra: list[str] = []
    for name, x, y, w, h in inserts:
        src = A / name
        rect = fitz.Rect(x * UNIT, y * UNIT, (x + w) * UNIT, (y + h) * UNIT)
        assert page.rect.contains(rect), f"Insert outside page: {name}"
        if src.suffix == ".png":
            with Image.open(src) as im:
                assert abs(im.width / im.height - w / h) < 0.005 and im.width / w * 25.4 >= 600
            page.insert_image(rect, filename=str(src), overlay=False)
            b64 = base64.b64encode(src.read_bytes()).decode("ascii")
            extra.append(
                f'<image id="{src.stem}" x="{x * UNIT}" y="{y * UNIT}" width="{w * UNIT}" '
                f'height="{h * UNIT}" xlink:href="data:image/png;base64,{b64}"/>'
            )
        else:
            with fitz.open(src.with_suffix(".pdf")) as ins:
                assert abs(ins[0].rect.width / ins[0].rect.height - w / h) < 0.005 and not ins[0].get_images()
                page.show_pdf_page(rect, ins, 0, overlay=False)
            s_text = src.read_text(encoding="utf-8")
            root_match = re.search(r"<svg\b[^>]+>", s_text)
            assert root_match is not None
            root_tag = root_match.group()
            vb_match = re.search(r'viewBox="([^"]+)"', root_tag)
            assert vb_match is not None
            dims = vb_match.group(1)
            body = s_text.split(root_tag, 1)[1].rsplit("</svg>", 1)[0]
            ext = 'stroke-linecap="round" stroke-linejoin="round"' if "icons/" in name else ""
            extra.append(
                f'<svg id="art_{src.stem}" x="{x * UNIT}" y="{y * UNIT}" width="{w * UNIT}" '
                f'height="{h * UNIT}" viewBox="{dims}" {ext}>{body}</svg>'
            )
    if extra:
        tag = '<g id="figure_1">'
        svg = svg.replace(tag, tag + "\n" + "\n".join(extra), 1)
        svg = re.sub(
            r'<g id="patch_1">\s*<path (.*?)</g>',
            '<rect x="0" y="0" width="100%" height="100%" fill="white"/>',
            svg,
            count=1,
            flags=re.S,
        )
        svg = svg.replace('<rect x="0" y="0" width="100%" height="100%" fill="white"/>', "", 1).replace(
            tag, tag + '<rect width="100%" height="100%" fill="white"/>', 1
        )
    target.with_suffix(".svg").write_text(svg, encoding="utf-8")
    pdf.save(target.with_suffix(".pdf"), garbage=4, deflate=True, no_new_id=True)
    pdf.close()


def recover(bundle: Path | None, temp: Path) -> dict[str, Any]:
    """Verify and stage all 9 immutable frozen inputs and 25 art fingerprints read-only."""
    hashes = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    if bundle is not None:
        with zipfile.ZipFile(bundle) as zf:
            for name, sha in hashes["frozen_data"].items():
                (path_in_zip,) = [v for v in zf.namelist() if v.endswith("/frozen_data/" + name)]
                raw = zf.read(path_in_zip)
                if digest(raw) != sha:
                    raise ValueError("Frozen input mismatch: " + name)
                (temp / name).write_bytes(raw)
    else:
        for name, sha in hashes["frozen_data"].items():
            local_frozen = FROZEN_DATA_DIR / name
            src_path = local_frozen if local_frozen.exists() else WORKSPACE_FROZEN_MAP[name]
            if not src_path.exists():
                raise FileNotFoundError(
                    f"Missing frozen input `{name}` in `{FROZEN_DATA_DIR}` or `{WORKSPACE_FROZEN_MAP[name]}`"
                )
            raw = src_path.read_bytes()
            if digest(raw) != sha:
                raise ValueError(f"Frozen input SHA-256 mismatch for {name}: {digest(raw)} != {sha}")
            (temp / name).write_bytes(raw)
    for name, expected_h in hashes["art"].items():
        if digest((A / name).read_bytes()) != expected_h:
            raise ValueError("Art fingerprint changed: " + name)
    receipt = json.loads((temp / "wave4_consolidated_freeze_receipt.json").read_text(encoding="utf-8-sig"))
    assert receipt["freeze_id"] == "frz-5f7712ab5a3a"
    assert receipt["statistical_tables_sha256"] == hashes["frozen_data"]["source_data_master.json"]
    master = json.loads((temp / "source_data_master.json").read_text(encoding="utf-8-sig"))
    assert master["stage_2b_md_executed"] is False
    assert master["upstream_freeze_anchor"] == receipt["locked_anchors"]["upstream_freeze_id"]
    gov = master["figure_6_3d_case_studies_governance"]["compute_governance"]
    assert not gov["stage_2b_openmm_md_executed"] and gov["stage_2b_openmm_md_gpu_hours"] == 0
    assert gov["seven_red_lines_drift"] == gov["oracle_violations"] == 0
    return {
        "freeze": receipt["freeze_id"],
        "upstream_freeze": master["upstream_freeze_anchor"],
        "md_gpu_h": gov["stage_2b_openmm_md_gpu_hours"],
        "hashes": hashes,
    }


def pages(base: Path, dest: Path, w: int, h: float) -> None:
    """Emit 180 mm or symmetrically padded 183 mm vector PDF and SVG deliverables."""
    pad = (w - 180.0) / 2.0 * UNIT
    if w == 180:
        shutil.copyfile(base.with_suffix(".pdf"), dest.with_suffix(".pdf"))
    else:
        with fitz.open(base.with_suffix(".pdf")) as src, fitz.open() as pdf:
            page = pdf.new_page(width=w * UNIT, height=h * UNIT)
            page.show_pdf_page(fitz.Rect(pad, 0, pad + 180.0 * UNIT, h * UNIT), src, 0)
            pdf.save(dest.with_suffix(".pdf"), garbage=4, deflate=True, no_new_id=True)
    svg = base.with_suffix(".svg").read_text(encoding="utf-8")
    svg = re.sub(
        r'width="[^"]+" height="[^"]+" viewBox="[^"]+"',
        f'width="{w}mm" height="{h}mm" viewBox="{-pad:.8f} 0 {w * UNIT:.8f} {h * UNIT:.8f}"',
        svg,
        count=1,
    )
    if w != 180:
        svg = svg.replace(
            '<rect width="100%" height="100%" fill="white"/>',
            f'<rect x="{-pad}" width="{w * UNIT}" height="{h * UNIT}" fill="white"/>',
            1,
        )
    dest.with_suffix(".svg").write_text(svg, encoding="utf-8")


def raster(page: fitz.Page, dpi: int, w: int, h: float) -> Image.Image:
    """Rasterize a vector PDF page to exact print pixel dimensions."""
    pix = page.get_pixmap(dpi=dpi, alpha=False, colorspace=fitz.csRGB)
    size = (round(w * dpi / 25.4), round(h * dpi / 25.4))
    assert 0 <= pix.width - size[0] <= 1 and 0 <= pix.height - size[1] <= 1
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples).crop((0, 0, size[0], size[1]))


def simulate(img: Image.Image, matrix: list[list[float]]) -> Image.Image:
    """Apply Machado et al. (2009) full-severity colour-vision deficiency simulation in linear sRGB."""
    x = np.asarray(img, dtype="float32") / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    out = np.clip(lin @ np.array(matrix, dtype="float32").T, 0.0, 1.0)
    rgb = np.where(out <= 0.0031308, 12.92 * out, 1.055 * out ** (1.0 / 2.4) - 0.055)
    return Image.fromarray(np.rint(rgb * 255.0).astype("uint8"))


def audit_and_raster(dest: Path, n: int, w: int, h: float) -> dict[str, Any]:
    """Audit live vector PDF/SVG geometry and fonts, then write 600 DPI RGB/greyscale and CVD PNGs."""
    from style import textaudit

    report = textaudit(dest.with_suffix(".pdf"))
    root = ET.parse(dest.with_suffix(".svg")).getroot()
    assert root.get("width") == f"{w}mm" and root.get("height") == f"{h}mm"
    ids = [e.get("id") for e in root.iter() if e.get("id")]
    assert len(ids) == len(set(ids)), {i for i in ids if ids.count(i) > 1}
    nt = len(root.findall(".//{*}text"))
    ni = len(root.findall(".//{*}image"))
    assert nt > 20 and ni == [0, 0, 0, 0, 2, 1][n - 1]
    qa = dest.parent / "QA"
    qa.mkdir(exist_ok=True)
    with fitz.open(dest.with_suffix(".pdf")) as doc:
        page = doc[0]
        assert len(doc) == 1 and abs(page.rect.width - w * UNIT) < 0.002 and abs(page.rect.height - h * UNIT) < 0.002
        assert h <= 225.0
        assert len(page.get_image_info()) == ni
        txt_all = page.get_text()
        assert not re.search(r"[\u3400-\u9fff\ufffd]", txt_all)
        spans = [
            s
            for b in page.get_text("dict", flags=0)["blocks"]
            for line_rec in b.get("lines", [])
            for s in line_rec["spans"]
        ]
        fonts = {
            font: "".join(sorted({ch for s in spans if s["font"] == font for ch in s["text"] if ch.strip()}))
            for font in sorted({s["font"] for s in spans})
        }
        assert not report["review"] and report["min_size"] >= 6.0 and report["max_size"] <= 8.01, report
        im = raster(page, 600, w, h)
        size = im.size
        im.save(dest.with_suffix(".png"), dpi=(600, 600), compress_level=4)
        im.convert("L").save(qa / (dest.name + "_grayscale.png"), dpi=(600, 600), compress_level=4)
        del im
        preview = raster(page, 200, w, h)
        for mode, matrix in SIMS.items():
            simulate(preview, matrix).save(qa / (dest.name + "_" + mode + ".png"), dpi=(200, 200), compress_level=4)
        report.update(
            figure=n,
            mm=[w, h],
            png_size=list(size),
            png_dpi=600,
            grey_dpi=600,
            simulation_dpi=200,
            svg_editable_text=nt,
            raster_inserts=ni,
            embedded_subsets=fonts,
        )
    return report


def main() -> None:
    """CLI entrypoint supporting local workspace default and `--dry-run` verification."""
    if not __debug__:
        raise RuntimeError("Verification requires Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=None, help="Optional legacy zip archive of frozen data.")
    parser.add_argument("--out", type=Path, default=SUBMISSION_ROOT, help="Output root directory.")
    parser.add_argument(
        "--system-fonts",
        action="store_true",
        help="Use installed system Arial fonts (enabled automatically when --bundle is omitted).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify all frozen SHA-256 inputs and art assets only.")
    parser.add_argument("--figures", nargs="+", choices=range(1, 7), type=int, default=list(range(1, 7)))
    parser.add_argument("--widths", nargs="+", choices=(180, 183), type=int, default=[180, 183])
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)
        audit = recover(args.bundle, data)
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "dry_run_passed": True,
                        "is_local": IS_LOCAL,
                        "device": str(DEVICE),
                        "batch_size": BATCH_SIZE,
                        "num_workers": NUM_WORKERS,
                        "data_limit": DATA_LIMIT,
                        "freeze_id": audit["freeze"],
                        "upstream_freeze": audit["upstream_freeze"],
                        "frozen_files_verified": len(audit["hashes"]["frozen_data"]),
                        "art_assets_verified": len(audit["hashes"]["art"]),
                        "stage_2b_md_gpu_hours": audit["md_gpu_h"],
                    },
                    indent=2,
                )
            )
            return
        use_system = args.system_fonts or args.bundle is None
        if not use_system and args.bundle is not None:
            os.environ["NCS_FONTS"] = str(data / "fonts")
            import embedded

            embedded.prepare(args.bundle, data / "fonts")
        import style

        audit["pages"] = []
        for n in args.figures:
            fig = importlib.import_module(f"fig{n}").draw(data)
            fig_h = float(getattr(fig, "H"))
            name = f"Fig{n}"
            base = data / name
            vector(fig, base)
            style.plt.close(fig)
            for w in args.widths:
                dest = args.out / ("NCS_180mm" if w == 180 else "Master_183mm") / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                pages(base, dest, w, fig_h)
                report = audit_and_raster(dest, n, w, fig_h)
                audit["pages"].append(report)
                print(name, report["mm"], report["spans"], "PDF spans /", report["svg_editable_text"], "SVG texts", flush=True)
        (args.out / "figure_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
