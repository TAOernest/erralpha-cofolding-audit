"""Recover the editable glyph subsets of the six supplied figures for the revision only.
The temporary cache is private to the print build. Do not distribute it. A local licensed
installation of Arial can be used instead by specifying --system-fonts.
"""
import fitz,io,zipfile,tempfile,hashlib
from pathlib import Path
from fontTools.ttLib import TTFont
def prepare(bundle,cache):
 from fontTools.pens.ttGlyphPen import TTGlyphPen
 from fontTools.pens.recordingPen import DecomposingRecordingPen
 rows={}
 with zipfile.ZipFile(bundle) as z:
  for f in sorted(n for n in z.namelist() if '/02_figures_600dpi_and_vector/' in n and n.endswith('.pdf')):
   d=fitz.open(stream=z.read(f),filetype='pdf')
   for entry in d[0].get_fonts():
    ff=TTFont(io.BytesIO(d.extract_font(entry[0])[3]))
    if ff['name'].getDebugName(1)!='Arial':continue
    assert ff['OS/2'].fsType in (0,8)
    rows.setdefault(ff['name'].getDebugName(2),[]).append(ff)
 cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
 for style,ffs in rows.items():
  dst=max(ffs,key=lambda x:len(x.getBestCmap()))
  for key in ['GDEF','GPOS','GSUB','hdmx','VDMX']:
   if key in dst:del dst[key]
  order=dst.getGlyphOrder().copy()
  for src in ffs:
   if src is dst:continue
   for cp,gn in src.getBestCmap().items():
    if cp in dst.getBestCmap(): continue
    assert src['head'].unitsPerEm==dst['head'].unitsPerEm
    if gn not in order:
     glyphs=src.getGlyphSet(); pen=DecomposingRecordingPen(glyphs);glyphs[gn].draw(pen)
     target=TTGlyphPen(None);pen.replay(target)
     new=target.glyph()
     dst['glyf'][gn]=new;dst['hmtx'][gn]=src['hmtx'][gn];order.append(gn)
    for t in dst['cmap'].tables:
     if t.isUnicode():t.cmap[cp]=gn
  dst.setGlyphOrder(order)
  dst['maxp'].numGlyphs=len(order)
  dst.recalcTimestamp=False
  dst.save(cache/('revision-'+style+'.ttf'))
if __name__=='__main__':
 import sys
 prepare(sys.argv[1],sys.argv[2])
