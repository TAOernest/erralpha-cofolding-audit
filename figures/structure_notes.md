# ERRα structure panels | Figs. 5a and 6a

The views use the supplied mmCIF coordinates. The script checks both original PyMOL session hashes, starts from the original camera matrix and rebuilds the visible objects from coordinates. It uses orthographic projection, five-light CPU ray tracing, local transparency, depth cueing and cast shadows. All text and leader lines belong to the vector layouts.

## Model and atom checks

| Image | Input | Chain A atoms in canonical numbering | Minimum heavy-atom separation |
|---|---|---|---|
| Fig. 5a, ternary | ESRRA_NEG_5FB_3K6P_model_0.cif | Phe495 Cβ to Phe510 Cζ | 3.839 Å |
| Figs. 5a and 6a, binary inverse control | ESRRA_BIN_NEG_5FB_3K6P_model_4.cif | Phe495 Cβ to Phe510 Cβ | 11.528 Å |
| Fig. 6a, binary hypothesis candidate | ESRRA_BIN_ESRRA_W2B_05_model_2.cif | Phe495 Cβ to Phe510 Cζ | 3.694 Å |

Gemmi enumerates every heavy-atom pair of model residues 208 and 223. A second check measures the indicated atoms in PyMOL after rigid alignment. Both agree with the frozen per-seed fields to 0.001 Å. The binary 5FB model 0 is excluded. These static examples illustrate the geometry measure. They cannot establish receptor activation, physical motion or ligand discrimination across the panel.

## Reading the plates

* **Fig. 5a** uses one shared camera, scale and receptor alignment. Teal and vermilion identify the H12 regions, navy shows the central segment of the PGC-1α peptide (chain C, residues 8–20), ochre shows 5FB carbons and dark side chains mark the Phe pair. Dashed lines connect the measured atoms. The complete peptide remains in the input.
* **Fig. 6a** enlarges the H12 region. The 3D24 core forms the silver background. Thin muted tubes follow the H12 traces in 3D24 and 3K6P. Teal and vermilion mark binary ESRRA_W2B_05 and 5FB, respectively. The candidate carbons are ochre. The 5FB ligand is translucent to reduce overlap. The two views share the same binary inverse-control input. Crystal traces and model termini overlap in projection.
* The core fit uses Cα atoms at canonical residues 297–492 with zero rejection cycles. The reference is 3D24 chain C (offset +96), as used in the original rendering code and supported by the frozen alignment values. The inverse crystal is 3K6P chain A. Model chain A uses offset +287. Residues 502–519 mark the displayed H12 region, including its connecting segment. Display selections do not define the study statistics.
* The metadata file records each image hash, camera, resolution, source filenames and anchor points, expressed as fractions of width and height from the upper left. H12 anchors are Cα centroids. Phe anchors are actual distance endpoints. Distance anchors are projected midpoints.

## Reproduction

From the code directory, use Python 3.12 on Linux with the following packages. Preview mode reduces rendering quality and belongs in a separate destination.

```bash
python -m pip install gemmi==0.7.5 numpy==2.3.5 pymol-open-source==3.2.0a0
python render_models.py /path/to/NatComputSci_Submission_and_Polish_Bundle_v1.zip --check-only
python render_models.py /path/to/NatComputSci_Submission_and_Polish_Bundle_v1.zip --out assets
```

## Sources

The inputs are bundled with the study. Their hashes are tabulated in `assets/views.json`. These include `source_data_master.json` (freeze `frz-5f7712ab5a3a`), `w2_s2b_joint_discrimination_results.json`, the original `pymol_render_manifest.json`, model coordinates, reference coordinates and both original PyMOL sessions. The structural references are [PDB 3D24](https://www.rcsb.org/structure/3D24) and [PDB 3K6P](https://www.rcsb.org/structure/3K6P). The current script adapts the original study's `render_wave4b_pymol.py` with [PyMOL open source](https://github.com/schrodinger/pymol-open-source) and [Gemmi](https://github.com/project-gemmi/gemmi).
