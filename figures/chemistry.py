"""Create the six editable molecular vector layers for Fig. 6c.

Python 3.12, RDKit 2026.09.3, PyMuPDF 1.26 and Inkscape 1.4 were used.
Run python chemistry.py NatComputSci_Submission_and_Polish_Bundle_v1.zip --out assets/chem
The supplied CDXML and original SVGs are verified and read only. All black
paths are copied verbatim. Only the tinted underlays and translations change.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import fitz
from rdkit import Chem, rdBase

ANCHOR = 'frz-5f7712ab5a3a'
MANIFEST_SHA = 'eb584031a87bbdbaa5898b687c49c02e627ee5e50d21cad718df7dc6f03c7066'
CDXML = 'fig6c_archetypes_acs1996.cdxml'
X, Y = 252, 98
NS = '{http://www.w3.org/2000/svg}'
PANELS = [
    ('ESRRA_W2B_05', '#CAEBE3', '2,4-dihydroxybenzoate'),
    ('REF_DS45500853_7E2E', '#D6E6F5', 'tert-butyl-substituted phenol'),
    ('DIAG_3RING_01', '#E4EAEE', 'fluorophenol'),
    ('NEG_5FB_3K6P', '#FAE7E1', '5R thiazolidinedione and stereobond'),
    ('NEG_C29_PATCH2011', '#FCF0DA', '5Z thiazolidinedione and exocyclic double bond'),
    ('NEG_2PJL_047', '#EFE6F1', 'cyclohexylmethyl group and secondary ammonium'),
]


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def paths(root):
    return [dict(p.attrib) for p in root.iter(NS + 'path') if '#000000' in str(p.attrib)]


def extent(entries):
    # All source paths are absolute M/L/Q commands. Including Bezier control
    # points gives conservative upper and lower bounds on the black artwork.
    p = []
    for entry in entries:
        d = entry['d']
        assert set(re.findall('[A-Za-z]', d)) <= set('MLQZ')
        vals = [float(x) for x in re.findall(r'-?\d+(?:\.\d+)?',d)]
        assert len(vals)%2 == 0
        p.extend(zip(vals[::2], vals[1::2]))
    xs,ys = zip(*p)
    return (min(xs), min(ys), max(xs), max(ys))


def draw(index, r, m, fragment, src, out):
    n = f'{index:02d}'
    ident, tint, description = PANELS[index-1]
    assert ident == r['archetype_id']
    assert sha(src) == r['outputs']['svg_sha256']
    assert Chem.MolToSmiles(m, isomericSmiles=True) == r['canonical_smiles_ph74']
    assert Chem.MolToInchiKey(m) == r['inchi_key_ph74']
    assert Chem.GetFormalCharge(m) == r['net_formal_charge_ph74']
    rings = m.GetRingInfo().AtomRings()
    assert sorted(map(len,rings)) == r['ring_sizes_verified']
    ref = r['acs1996_styling_and_halo']
    target = set(m.GetSubstructMatch(Chem.MolFromSmarts(ref['halo_smarts'])))
    assert len(target) == ref['halo_atom_count']
    charge = [(a.GetIdx(), a.GetFormalCharge()) for a in m.GetAtoms() if a.GetFormalCharge()]
    chiral = Chem.FindMolChiralCenters(m, includeUnassigned=True)
    stereo = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetStereo()))
              for b in m.GetBonds() if b.GetStereo() != Chem.BondStereo.STEREONONE]
    if index == 1: assert charge == [(16,-1)] and target == set(range(11,22))
    if index == 4: assert chiral == [(6,'R')]
    if index == 5: assert stereo == [(5,6,'STEREOZ')]
    if index == 6: assert charge == [(9,1)] and m.GetAtomWithIdx(9).GetTotalNumHs() == 2

    root = ET.fromstring(src)
    original = paths(root)
    raw = src[src.index(b"<path class='bond-0 atom-0 atom-1'"):src.index(b'</svg>')]
    assert len(re.findall(rb'<path\s',raw)) == len(original)
    assert set(map(int,re.findall(rb"class='bond-(\d+)",raw))) == set(range(m.GetNumBonds()))
    pos = {i:tuple(map(float,a.attrib['p'].split())) for i,a in enumerate(fragment.findall('n'))}
    halo = {int(a.attrib['class'][5:]): (float(a.attrib['cx']),float(a.attrib['cy']))
            for a in root.findall(NS+'ellipse')}
    assert set(halo) == target and len(pos) == m.GetNumAtoms()
    shift = [statistics.mean(halo[i][k] - pos[i][k] for i in halo) for k in (0,1)]
    err = max(abs(pos[i][k]+shift[k]-halo[i][k]) for i in halo for k in (0,1))
    assert err < 0.07
    bounds = extent(original)
    tx,ty = ((X - bounds[0] - bounds[2])/2, (Y - bounds[1] - bounds[3])/2)
    assert min(bounds[0]+tx,bounds[1]+ty,X-bounds[2]-tx,Y-bounds[3]-ty)>4.0
    def pt(i):
        return ','.join(f'{pos[i][k]+shift[k]:.3f}' for k in (0,1))
    layer = [f'<svg xmlns="http://www.w3.org/2000/svg" width="54mm" height="21mm" viewBox="0 0 {X} {Y}">',
             f'<g id="acs{n}_molecule" transform="translate({tx:.4f},{ty:.4f})">',
             f'<g id="acs{n}_tints">']
    def mark(atoms, colour, closed=False, w=11.5):
        tag = 'polygon' if closed else 'polyline'
        assert all(m.GetBondBetweenAtoms(i,j) is not None for i,j in zip(atoms,atoms[1:]))
        if closed: assert m.GetBondBetweenAtoms(atoms[-1],atoms[0]) is not None
        layer.append(f'<{tag} points="{" ".join(pt(i) for i in atoms)}" fill="{colour if closed else "none"}" '
                     f'stroke="{colour}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>')
    def shade_label(i, colour, pad=2.0):
        aa = [e for e in original if e.get('class') == 'atom-'+str(i)]
        if not aa: return
        x0,y0,x1,y1 = extent(aa)
        wd,ht = x1-x0+2*pad, y1-y0+2*pad
        rr = min(wd,ht)/2
        layer.append(f'<rect x="{x0-pad:.2f}" y="{y0-pad:.2f}" width="{wd:.2f}" height="{ht:.2f}" '
                     f'rx="{rr:.2f}" fill="{colour}"/>')

    nonring = []
    for ring in rings:
        if set(ring)<=target:
            mark(ring,tint,True)
        elif index==1:
            assert not set(ring)&target
            mark(ring,'#E4EDF6',True)
    for b in m.GetBonds():
        i,k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if {i,k}<=target and not b.IsInRing():
            mark([i,k],tint)
            nonring.append(b.GetIdx())
    for i in sorted(target): shade_label(i,tint)
    layer.append('</g>')
    accent=None
    if index in (4,5,6):
        layer.append(f'<g id="acs{n}_local_detail">')
        if index in (4,5):
            assert 5 in nonring
            accent='#F5C6BA' if index==4 else '#F5D393'
            mark([5,6],accent,False,9)
        if index==6:
            accent='#DAC5DF'
            shade_label(9,accent,2.1)
        layer.append('</g>')
    layer.append(f'<g id="acs{n}_source_paths">')
    target_svg = out/(n+'.svg')
    target_svg.write_bytes(('\n'.join(layer)+'\n').encode() + raw + b'</g></g></svg>\n')
    assert paths(ET.parse(target_svg).getroot()) == original
    pdf = out/(n+'.pdf')
    subprocess.run(['inkscape',str(target_svg.resolve()),'--export-area-page',
                    '--export-filename='+str(pdf.resolve())],check=True,capture_output=True)
    with fitz.open(pdf) as doc:
        assert len(doc)==1
        page=doc[0]
        assert not page.get_images(full=True) and not page.get_text().strip()
        assert abs(page.rect.width*25.4/72-54)<.001 and abs(page.rect.height*25.4/72-21)<.001
        paths_out = page.get_drawings()
        assert len(paths_out)>=len(original)
        # Ink-only bounding boxes use the page coordinate system and include
        # source marks and tint regions, checked at 600 dpi for stroke extents.
        pix=page.get_pixmap(dpi=600,alpha=True,colorspace=fitz.csGRAY)
        bb=pix.pil_image().getchannel('A').getbbox()
        margins=[bb[0],bb[1],pix.width-bb[2],pix.height-bb[3]]
        assert min(margins)>=15, margins
    return dict(number=n,id=ident,source_svg_sha256=sha(src),output_svg_sha256=sha(target_svg.read_bytes()),
        output_pdf_sha256=sha(pdf.read_bytes()),unchanged_black_paths=len(original),bonds=m.GetNumBonds(),
        identity_checked_by=['isomeric SMILES','InChIKey','formal charge','ring sizes'],
        formal_charges=charge,CIP=chiral,alkene_stereo=stereo,feature=description,highlight_atoms=sorted(target),
        highlight=tint,emphasis=accent,secondary_rings='#E4EDF6' if index==1 else None,
        ink_clearance_px_ltrb_at_600dpi=margins,translation_xy=[round(tx,4),round(ty,4)],
        maximum_CDXML_SVG_residual=round(err,5),vector_only=True)


def main():
    if not __debug__: raise RuntimeError('Run without -O to keep all verifications enabled.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bundle',type=Path)
    ap.add_argument('--out',type=Path,default=Path(__file__).parent/'assets'/'chem')
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with ZipFile(a.bundle) as z:
        def get(name):
            key,=[entry for entry in z.namelist() if entry.endswith('/acs1996_2d/'+name)]
            return z.read(key)
        raw=get('fig6c_acs1996_panel_manifest.json')
        assert sha(raw)==MANIFEST_SHA
        j=json.loads(raw)
        assert j['immutable_freeze_anchor']==ANCHOR
        cd=get(CDXML)
        assert sha(cd)==j['chemdraw_cdxml']['sha256']
        mols=Chem.MolsFromCDXML(cd.decode('utf-8-sig'))
        frags=ET.fromstring(cd).findall('.//fragment')
        assert len(frags)==len(mols)==len(j['archetypes'])==6
        info=dict(freeze_id=ANCHOR,manifest_sha256=sha(raw),cdxml_sha256=sha(cd),rdkit=rdBase.rdkitVersion,
            inkscape=subprocess.check_output(['inkscape','--version'],text=True).strip(),
            viewport_mm=[54,21],viewBox=[0,0,X,Y],bond_length_mm=14.4*54/X,nominal_type_pt=10*54/X*72/25.4,
            shape='All original black paths preserved. Translation only. Atom indices are zero-based.',
            drawings=[])
        for ix,(rec,m,f) in enumerate(zip(j['archetypes'],mols,frags,strict=True),1):
            info['drawings'].append(draw(ix,rec,m,f,get(rec['archetype_id']+'_acs1996.svg'),a.out))
        assert info['drawings'][3]['translation_xy']==info['drawings'][4]['translation_xy']
    (a.out/'chemical_checks.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf-8')
    print('PASS: 6 CDXML fragments, all original black paths and 6 pure-vector SVG/PDF pairs.')


if __name__=='__main__':
    main()
