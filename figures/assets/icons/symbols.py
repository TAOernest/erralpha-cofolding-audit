"""Four independent, diagrammatic SVG symbols derived from the authors' workflow.
No images, sampled colours, measurements, tissue observations or atomic models are inputs.
Requires Python 3.10+ and Inkscape on PATH for PDF export."""
from pathlib import Path
import math,subprocess
out=Path(__file__).parent
T='#008B74';D='#045F57';N='#1F5A96';I='#153850';R='#C84B31';O='#E8ECEF';W='#FFFFFF'
def path(d,fill='none',stroke='none',w=1,extra=''):
 return f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{w}" {extra}/>'
def dot(x,y,r,c,stroke='none',sw=1):
 return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{stroke}" stroke-width="{sw}"/>'
def ellipse(x,y,w,h,c,rot=0):
 return f'<ellipse cx="{x}" cy="{y}" rx="{w}" ry="{h}" fill="{c}" transform="rotate({rot} {x} {y})"/>'
def group(x,g):
 return f'<g transform="{x}">{g}</g>'
def svg(s,vb='0 0 120 105',wh='width="24mm" height="21mm"'):
 return f'<svg xmlns="http://www.w3.org/2000/svg" {wh} viewBox="{vb}" stroke-linecap="round" stroke-linejoin="round">{s}</svg>'
def fibre():
 # Oblique schematic section with rounded extracellular boundaries.
 a=path('M24 21 L72 5 Q92 1 105 24 Q117 49 102 72 L54 94Z','#91D6C4')
 a+=path('M49 35 L99 17 Q117 41 102 72 L54 94Z',T)
 a+=path('M60 54 L109 34 Q112 57 101 73 L54 94Z',D)
 for x,y,d in [(32,28,53),(41,39,55),(49,50,52),(56,62,54),(52,78,54),(51,86,52)]:
  a+=path(f'M{x} {y}l{d} -20','none','#B0E3D5',1.45)
 a+=ellipse(40,58,32,40,'#FBFDFC',-17)
 cells=[('M11 51Q11 35 20 29L31 34L31 47L20 55Z','#3FA590'),('M22 27Q39 11 51 26L45 36L32 32Z','#9CDCCE'),('M53 26Q63 34 67 45L51 48L46 39Z','#6ABFAA'),('M10 54L19 58L21 72L15 72Q11 65 10 54Z','#70C8B7'),('M23 56L33 50L44 55L42 68L26 72Z','#50B29D'),('M34 35L44 39L48 50L45 53L34 48Z','#91D6C4'),('M48 54L67 48Q73 57 69 69L54 66L46 65Z','#279981'),('M17 76L31 74L37 92Q27 88 17 76Z','#319C8A'),('M34 74L45 68L54 70L54 90L41 94Z','#8DD5C3'),('M57 70L70 72Q68 84 57 89Z','#4FA993')]
 a+=''.join(path(d,c,c,.65) for d,c in cells)
 a+=ellipse(26,31,4,1.6,I,26)+ellipse(58,48,4,1.6,I,-11)+ellipse(34,82,4.2,1.6,I,67)
 a+=ellipse(86,29,6.5,2.1,I,-21)+ellipse(91,63,6.5,2.1,'#B3DEDE',-21)
 return a
def sieve():
 a=''
 for y,front,bg in [(61,'#5C758A','#D2DFE6'),(35,I,N)]:
  a+=path(f'M10 {y}v5l50 21 50 -21v-5Z',front)
  a+=path(f'M10 {y}l50 -21 50 21-50 21Z',bg)
  a+=path(f'M10 {y}l50 21 50 -21','none',W,1.3)
  for i in range(5):
   for j in range(5):
    a+=ellipse(60+(i-j)*9,y+(i+j-4)*3.68,3.1,1.46,W if y==35 else '#8AA5B4')
 a+=dot(37,16,5,T)+dot(65,26,5,'#79C6BA',W,1.6)+dot(82,13,4.6,N)
 a+=group('translate(53,8) rotate(45)',path('M-4 -4H4V4H-4Z',D))
 a+=group('translate(60,94) rotate(45)',path('M-5 -5H5V5H-5Z',T))
 return a
def hinge():
 # Two alternative settings of an articulating lever, deliberately mechanical.
 a=path('M19 30C12 39 12 68 23 79S48 92 65 81L72 68L60 54L73 40L64 24Q34 9 19 30Z','#D8E6ED')
 a+=path('M51 24Q31 21 24 43T32 78','none','#A1BBCB',8)
 a+=path('M64 14L67 31L55 40L43 33L45 17Z',N)
 a+=path('M39 42L51 47L49 65L34 61Z',T)
 a+=path('M71 40L96 18Q102 13 107 19L108 21Q111 25 105 30L80 51Z','#F2F7F9','#6C899A',1.9,'stroke-dasharray="4 4"')
 a+=path('M61 70Q80 68 77 45','none',I,3.4)
 a+=path('M98 86L72 52Q68 47 74 42Q80 37 84 42L109 75Q114 81 108 86Q102 91 98 86Z',T)
 a+=path('M86 53L101 73','none','#7ED1BD',2.4)
 a+=dot(77,46,9,I,W,2.5)+dot(77,46,3.45,W)
 a+=path('M19 79Q32 98 55 88L67 81','none',N,7)
 return a
def stop():
 a=path('M11 67H34M86 67H109','none',I,3.5)
 a+=path('M38 67L80 25','none',R,9)
 a+=path('M19 52V33H40','none','#C3D6DD',3.5)
 a+=path('M105 48V33H97','none','#C3D6DD',3.5)
 a+=dot(36,67,9,I,W,2.5)+dot(36,67,3.5,W)
 a+=dot(85,67,7,W,I,3.5)
 a+=path('M26 85H94','none','#93ADB9',3.3)
 a+=path('M36 85H84','none',N,3.3)
 return a
names=['biopsy','screen','state','stop']
icons=[fibre(),sieve(),hinge(),stop()]
for name,body in zip(names,icons):
 (out/(name+'.svg')).write_text(svg(body))
 f=out/(name+'.svg')
 subprocess.run(['inkscape',str(f),'--export-filename='+str(f.with_suffix('.pdf'))],check=True)
