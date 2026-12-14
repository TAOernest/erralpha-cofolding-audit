# Decoupled Site and Conformational Auditing in ERRα Cofolding for Muscle Ageing

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](requirements.txt)
[![Frozen Snapshot](https://img.shields.io/badge/Freeze-frz--5f7712ab5a3a-0A4683.svg)](data/frozen/wave4_consolidated_freeze_receipt.json)

Official code, Boltz-2 cofolding input configurations, Google Colab GPU notebooks, immutable frozen source tables, representative 3D structures, and turnkey figure-reproduction pipeline accompanying:

> **Decoupled site and conformational auditing exposes coactivator lock-in in ERRα cofolding for muscle ageing**  
> **Zongheng Tao**¹ (ORCID: [0009-0007-8608-4880](https://orcid.org/0009-0007-8608-4880)), **Zheng Lyu**² (ORCID: [0009-0003-5401-4192](https://orcid.org/0009-0003-5401-4192)) & **Ruijie Li**¹\* (ORCID: [0000-0001-9045-8151](https://orcid.org/0000-0001-9045-8151))  
> ¹ *Department of Physical Education (International College of Football), Tongji University, 1239 Siping Road, Shanghai 200092, China.*  
> ² *School of Pharmacy, Naval Medical University, 325 Guohe Road, Shanghai 200433, China.*  
> \*Correspondence: `07208@tongji.edu.cn`

---

## Overview

A structural cofolding model can place a ligand inside the correct orthosteric pocket yet predict a receptor conformational state inconsistent with ligand activity. Combining a cross-platform, within-participant human skeletal muscle audit (`373` participants, `587` *vastus lateralis* biopsies across four cohorts; plus `19` acute-exercise plasma profiles in `ST004303`) with `305` Boltz-2 predictions across `ERRα` and `ERRγ` (`265` with orthosteric site measurements), this repository implements a reusable **three-stage decoupled conformational audit protocol**:

1. **Orthosteric site gating** — require ligand centroid proximity (`< 4.5 Å` to aligned PDB `3K6P` 5FB) and `>= 10` receptor residue contacts (`<= 4.0 Å`) before trusting ligand interface confidence (`110/125` non-orthosteric poses still scored `ligand ipTM >= 0.85`).
2. **Coactivator-ablated inverse-control falsification** — remove effector peptides (PGC-1α) that clamp helix 12 (`25/25`, `100%` of ternary inverse-agonist predictions retained `Phe495–Phe510 <= 4.5 Å`) and evaluate verified inverse-agonist controls (`5FB`, `XCT790`, free `(5Z)`-compound 29, `047`, `Patch2017_39`).
3. **Dual backbone and side-chain concordance gating** — require input-level agreement between global H12 Cα RMSD (`P = 5.59e-3`) and local `Phe495–Phe510` heavy-atom separation (`P = 0.8252`) before unlocking explicit-solvent molecular dynamics (`stage_2b_md_executed = False`; `2.44 GPU h` spent across T4/L4 vs `0.00 GPU h` MD).

---

## Repository Structure

```text
erralpha-cofolding-audit/
├── analysis/
│   ├── 01_genetics_and_deconvolution/   # Stromal deconvolution, ENPP2 audit, mtCOJO MR & 60-gene network
│   ├── 02_chem_metabolomics/            # ChEMBL SAR, safety screen, MoNA/GNPS2 MS2, RDKit 3-ring enumeration
│   ├── 03_multiomics_and_cofolding/     # 4-cohort LOCO/frailty/RT-89 analysis & Boltz-2 scoring harnesses
│   └── 04_colab_gpu_notebooks/          # Exact reproducible T4/L4/A100 Colab notebooks (305 predictions)
├── configs/
│   ├── boltz2_wave2_s1_4ring_ternary/   # 24 Boltz-2 YAMLs (4-ring ERRα/ERRγ ternary comparator panel)
│   ├── boltz2_wave2_s2_binary_ablation/ #  5 Boltz-2 YAMLs (initial binary PGC-1α ablation)
│   └── boltz2_wave2_s1b_joint_compact/  # 32 Boltz-2 YAMLs (compact 3-ring + 5 inverse-agonist controls)
├── data/
│   ├── frozen/                          # 14 immutable frozen JSON/CSV source tables (frz-5f7712ab5a3a)
│   └── structures/                      # 6 representative Boltz-2 mmCIF models illustrated in Figs. 5–6
├── figures/                             # Turnkey publication figure builder (Figs. 1–6, 180 mm & 183 mm)
│   ├── generate_natcomputsci_figures.py # Offline vector PDF/SVG + 600 DPI PNG + CVD QA generator
│   ├── fig1.py .. fig6.py, style.py     # Modular panel scripts and typography/colourblind-safe palette
│   ├── check_output.py                  # Vector font, pixel, clipping, and CVD QA checker
│   └── assets/                          # 25 SHA-256-locked vector icons, chemical structures & PyMOL renders
├── scripts/
│   └── verify_frozen_archive.py         # Zero-trust offline SHA-256, red-line, and headline statistic audit
├── requirements.txt                     # Minimal dependencies for offline verification & figure reproduction
├── environment_full.yml                 # Optional full environment (RDKit, Biopython, Boltz-2, PyMOL)
├── CODE_MANIFEST.json                   # Complete SHA-256 manifest of all repository files
├── CITATION.cff                         # Machine-readable citation metadata
└── LICENSE                              # MIT License
```

---

## Quickstart (Offline Verification & Figure Reproduction)

Tested on **Python 3.11 / 3.12** (Linux and Windows, CPU-only, `< 3 GB` RAM, no GPU or external network required):

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 2. Verify all frozen source data SHA-256 digests, hard red lines (RL-1..RL-7), and 61 Boltz-2 YAMLs
python scripts/verify_frozen_archive.py

# 3. Dry-run figure pipeline (verifies all 9 frozen inputs & 25 art fingerprints)
python figures/generate_natcomputsci_figures.py --system-fonts --dry-run

# 4. Reproduce all six 180 mm publication figures (vector PDF, SVG, 600 DPI PNG, greyscale & CVD QA)
python figures/generate_natcomputsci_figures.py --system-fonts --figures 1 2 3 4 5 6 --widths 180 --out reproduced_figures
```

> **Note on fonts:** `--system-fonts` uses system Arial (standard on Windows/macOS or via `fonts-liberation`/`msttcorefonts` on Linux). All offline figure reproduction finishes in ~30–60 seconds on a standard laptop CPU.

---

## Reproducing Cloud Boltz-2 Cofolding (`305` Predictions, `2.44 GPU h`)

All `61` Boltz-2 input YAML configurations (`5` diffusion samples per job, `recycling_steps=3`, `sampling_steps=200`, `seed=2026`, `--use_msa_server`) are archived in `configs/`, and the three self-contained GPU notebooks used to run them are in `analysis/04_colab_gpu_notebooks/`:

| Batch | Notebook | YAML Configs | Hardware | Models | Output Span (GPU h) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Ternary 4-ring comparator | `Colab_AnyGPU_HND015_W2S2_Boltz2.ipynb` | 24 | NVIDIA T4 | 120 | 0.9911 |
| Initial binary ablation | `Colab_AnyGPU_HND015_Binary_Ablation.ipynb` | 5 | NVIDIA L4 | 25 | 0.0489 |
| Joint compact 3-ring + 5 inverse controls | `Colab_AnyGPU_HND017_W2S2b_Boltz2.ipynb` | 32 | NVIDIA L4 | 160 | 1.4039 |
| Explicit-solvent OpenMM MD (`Stage 2B`) | *Permanently halted by dual-readout gate* | — | — | 0 | **0.0000** |

The geometric/conformational scoring and decision-gate harnesses are in `analysis/03_multiomics_and_cofolding/` (`run_w2_s2_boltz2_harness.py`, `run_w2_s2_binary_ablation.py`, `run_w2_s2b_joint_boltz2.py`). All scripts include `--dry-run` and automatic local CPU vs cloud GPU hardware adaptation.

---

## Public Data Accessions

No new human participants or animal experiments were generated. All upstream public records are publicly accessible:

- **Skeletal muscle transcriptomics (NCBI GEO):** `GSE117525`, `GSE157585`, `GSE47881`, `GSE97084`, `GSE130646`
- **Human muscle ageing atlas:** `E-MTAB-13874` (and `PRJCA014979`)
- **Human metabolomics:** `ST004303`, `ST001907` (Metabolomics Workbench); `MSV000097935` (MassIVE; clinical metadata access-restricted and not analysed)
- **Experimental crystal structures (RCSB PDB):** `3D24`, `7E2E`, `2PJL`, `3K6P`
- **Frozen master source table SHA-256:** `data/frozen/source_data_master.json` = `73b62ede03509e63b961f98885014ac04f2522c0a8495ff471b30e44aac6fdcc` (`freeze_id: frz-5f7712ab5a3a`)

---

## Funding

R.L. discloses support for the research of this work from the **National Social Science Fund of China** (grant no. `24BTY085`; *Research on the Integrated Development of Smart Sports in Chinese Universities*). Z.T. and Z.L. declare no relevant funding.

## License

Released under the [MIT License](LICENSE). Please cite this repository using [CITATION.cff](CITATION.cff).
