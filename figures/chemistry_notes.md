# Figure 6c molecular layers

All six cards have 54 × 21 mm vector viewports and one common bond scale. Each SVG has viewBox 0 0 252 98 and uniquely prefixed group IDs. The parent figure can insert the inner groups under a single isotropic translation and scale. All input atom labels are black vector paths. Their editable chemical source remains the original CDXML. No additional molecule names are embedded.

The SHA-256 of the input manifest, all six input SVGs and the CDXML were verified. RDKit canonical isomeric SMILES, InChIKeys, formal charges, ring sizes, C29 stereochemistry, the 5FB stereocentre and the 047 ammonium nitrogen matched the source records. The output SVGs retain every original black path. There are 336 paths and 164 distinct bonds across all six. Neither SVG nor PDF contains raster molecular artwork.

Nominal type is 6.07 pt at 54 mm. The smallest ink clearance was 21 pixels at 600 dpi (047). No clipping was observed in the contact sheet. The 5FB and C29 cores are registered identically. Some molecular features are enlarged by the new coloured backgrounds only. No molecular geometry was modified. In particular, the haloes around 5FB and C29 identify the stereobond and double bond in their supplied input representations. The project does not observe a new protein adduct or establish a pharmacological mechanism.

Reproduction uses Python 3.12, RDKit 2026.09.3, PyMuPDF 1.26, Pillow and Inkscape 1.4. The command is `python chemistry.py NatComputSci_Submission_and_Polish_Bundle_v1.zip --out assets/chem`. The only input is the untouched archive.
