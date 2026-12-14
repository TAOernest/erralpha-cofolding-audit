"""Validate three supplied ERRα models and render publication views of the H12 readouts.

Python 3.12. Tested with gemmi 0.7.5, PyMOL open-source 3.2.0a0, numpy 2.3.5.
Input is the supplied v1 ZIP or an extracted v1 directory. The original data are never written.
"""
import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path
import gemmi

MASTER = 'source_data_master.json'
JOINT = 'w2_s2b_joint_discrimination_results.json'
MANIFEST = 'pymol_render_manifest.json'
HASHES = {MASTER: "73b62ede03509e63b961f98885014ac04f2522c0a8495ff471b30e44aac6fdcc",
          JOINT: "a06c52d8f9b169ca83c212a3ca862c737c356058b3b58b61119a10c0fb800225",
          MANIFEST: "86ab7dcb1f2fe511054f6d97917de497a8d405ef31d4a644c33daea5a9404f59"}
REF = 'pdb_00003d24.cif'
NEGREF = 'pdb_00003k6p.cif'
MODELS = [
    ("ESRRA_TERN_NEG_5FB_3K6P", 0, "ESRRA_NEG_5FB_3K6P_model_0.cif"),
    ("ESRRA_BIN_NEG_5FB_3K6P", 4, "ESRRA_BIN_NEG_5FB_3K6P_model_4.cif"),
    ("ESRRA_BIN_ESRRA_W2B_05", 2, "ESRRA_BIN_ESRRA_W2B_05_model_2.cif"),
]


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def get_data(root, name):
    if root.is_file():
        with zipfile.ZipFile(root) as zf:
            keys = [p for p in zf.namelist() if Path(p).name == name]
            require(len(keys)==1, name)
            return zf.read(keys[0])
    paths = list(root.rglob(name))
    require(len(paths)==1, name)
    return paths[0].read_bytes()


def check(root):
    raw = {f:get_data(root,f) for f in HASHES}
    for f,h in HASHES.items():
        require(digest(raw[f])==h, "SHA-256 mismatch: "+f)
    master, joint, manifest = (json.loads(raw[f]) for f in (MASTER, JOINT, MANIFEST))
    require(master['stage_2b_md_executed'] is False, 'Study freeze')
    cases = master['figure_6_3d_case_studies_governance']['molstar_spotlight_structures']
    original = {Path(item['path']).name:item['sha256'] for item in manifest['verified_inputs']}
    report = dict(freeze_id='frz-5f7712ab5a3a',hashes=HASHES,models=[],sessions={},
                  source='boltz2_joint_harvest.pooled_job_records.<job>.seeds[<index>].phe495_phe510_min_A',
                  distance='Minimum heavy-atom separation of chain A Phe208 and Phe223, canonical offset +287',
                  gemmi=gemmi.__version__)
    for name,item in manifest['outputs'].items():
        if name.endswith('.pse'):
            h = digest(get_data(root,name))
            require(h==item['sha256'],name)
            report['sessions'][name]=h
    cif = {f:get_data(root,f) for f in ([REF,NEGREF]+[row[2] for row in MODELS])}
    for f,data in cif.items():
        require(digest(data)==original[f], f)
    report['alignment_reference']={REF:digest(cif[REF]),NEGREF:digest(cif[NEGREF])}
    for job, index, name in MODELS:
        record=joint['boltz2_joint_harvest']['pooled_job_records'][job]['seeds'][index]
        chash=digest(cif[name])
        require(record['cif_file']==name and chash.startswith(record['cif_sha256_prefix']), name)
        if 'BIN' in job:
            require(any(m['filename']==name and chash.startswith(m['sha256_prefix'])
                        for m in cases.values()), 'Master spotlight '+name)
        block=gemmi.cif.read_string(cif[name]).sole_block()
        st=gemmi.make_structure_from_block(block)
        require(len(st)==1 and len(st[0]['A'])==232,name)
        require(('C' in [c.name for c in st[0]])==('TERN' in job), 'Peptide state')
        def phe(resnum):
            r=st[0]['A'][str(resnum-287)][0]
            require(r.name=='PHE' and not r.seqid.icode.strip(),name)
            return [a for a in r if not a.element.is_hydrogen]
        x,y=phe(495),phe(510)
        minimum,a1,a2=min((a.pos.dist(b.pos),a.name,b.name) for a in x for b in y)
        d=record['phe495_phe510_min_A']
        require(round(minimum,3)==d, f"{name} distance")
        report['models'].append(dict(job=job,index=index,file=name,sha256=chash,
                Phe495=a1, Phe510=a2, minimum_A=d, verified_at_0_001_A=True))
    return report,manifest,cif


import numpy as np
from math import tan,radians

def settings(cmd, lightweight=False):
    pal={'pepnavy':'1F5A96','tintteal':'008B74','backbone':'C7D4DC','ligandcarbon':'B57D1B',
         'phenyl':'243D54','nitro':'2B70D9','oxyred':'AD2457','fluoro':'97628C','sulfur':'E8AD1B',
         'tintred':'C84B31','ref1':'77919D','ref2':'CA8F85'}
    for key,val in pal.items():
        cmd.set_color(key,[int(val[q:q+2],16)/255 for q in (0,2,4)])
    cfg=dict(max_threads=4,ambient=.36,direct=.48,reflect=.49,light_count=5,
             shininess=30,specular=.24,spec_reflect=.25,spec_power=25,ray_opaque_background=1,
             ray_shadows=1,ray_shadow_decay_factor=.22,ray_shadow_decay_range=6,ray_trace_mode=0,
             ray_trace_fog=.55,depth_cue=1,fog_start=.58,antialias=1,orthoscopic=1,field_of_view=20,
             cartoon_fancy_helices=0,cartoon_smooth_loops=1,cartoon_oval_length=1.23,
             cartoon_oval_width=.20,cartoon_loop_radius=.225,cartoon_sampling=20,cartoon_oval_quality=22,
             stick_radius=.19,stick_ball=1,stick_ball_ratio=1.30,stick_quality=22,valence=0,
             auto_zoom=0,dash_color='phenyl',dash_radius=.107,dash_length=.4,
             dash_gap=.3,cartoon_discrete_colors=1)
    if lightweight:
        cfg.update(antialias=0,cartoon_sampling=9,cartoon_oval_quality=10,stick_quality=9,light_count=3)
    for k,v in cfg.items():
        cmd.set(k,v)
    cmd.bg_color('white')
    return pal

def build(manifest,cif,report,quick=False):
    os.environ.setdefault('PYOPENGL_PLATFORM','osmesa')
    from pymol import cmd
    cmd.reinitialize()
    report['palette']=settings(cmd,quick)
    report['pymol']=cmd.get_version()[0]
    expected=manifest['pymol_render_measurements']['fig6a']['core_align_rmsd_to_3d24_A']
    report['core_align_rmsd_to_3D24_C_A']={}
    with tempfile.TemporaryDirectory() as tmp:
        for src,model in [(REF,'refactive'),(NEGREF,'refinverse')]+[(m[2],n) for m,n in zip(MODELS,['tern5','bin5','binw'])]:
            p=Path(tmp)/src
            p.write_bytes(cif[src])
            cmd.load(str(p),'xl')
            if model.startswith('ref'):
                ch='C' if model=='refactive' else 'A'
                cmd.create(model,'xl and chain '+ch+' and polymer.protein and alt ""+A')
                if ch=='C':
                    cmd.alter(model,'resi=str(int(resi)+96)')
                cmd.alter(model,'chain="A"')
            else:
                cmd.create(model,'xl')
                cmd.alter(model+' and chain A','resi=str(int(resi)+287)')
            cmd.delete('xl')
            cmd.sort()
            if model !='refactive':
                core=' and chain A and resi 297-492 and name CA'
                fit=cmd.align(model+core,'refactive'+core,cycles=0,transform=1)
                ident=dict(refinverse='ghost_3k6p',tern5='tmp_tern_cam',bin5='neg5fb_bin_m4',binw='w2b05_bin_m2')[model]
                require(round(fit[0],3)==expected[ident], model+' core')
                report['core_align_rmsd_to_3D24_C_A'][model]=round(fit[0],3)
    cmd.hide('everything')
    cmd.set_view(manifest['pymol_render_measurements']['fig5']['camera_view_18'])
    return cmd

def coords(cmd,sel):
    pts=cmd.get_coords(sel,state=1)
    require(pts is not None, sel)
    return pts

def cen(cmd,sel):
    return coords(cmd,sel).mean(axis=0)

def markpair(cmd,model,expected):
    a=model+' and chain A and resi 495 and name CB'
    b=model+' and chain A and resi 510 and name '+('CB' if model=='bin5' else 'CZ')
    d=cmd.distance('length_'+model,a,b)
    require(round(d,3)==expected,model+' Phe distance')
    cmd.hide('labels')
    return cen(cmd,a),cen(cmd,b)

def pose(cmd,model):
    cmd.hide('everything')
    cmd.delete('length_*')
    cmd.show('cartoon',model+' and chain A')
    cmd.color('backbone',model+' and chain A')
    cmd.set('cartoon_transparency',.76,model+' and chain A and resi 470-501')
    cmd.set('cartoon_transparency',.27,model+' and chain A and resi 288-469')
    cmd.set('cartoon_transparency',0.,model+' and chain A and resi 502-519')
    cmd.color('tintteal' if model=='tern5' else 'tintred',model+' and chain A and resi 502-519')
    cmd.show('cartoon',model+' and chain C')
    cmd.color('pepnavy',model+' and chain C')
    cmd.show('sticks',model+' and chain B')
    cmd.show('sticks',model+' and chain A and resi 495+510 and (sidechain or name CA)')
    cmd.set('stick_color','phenyl',model+' and chain A and resi 495+510')
    cmd.color('ligandcarbon',model+' and chain B')
    for elem,color in {'O':'oxyred','N':'nitro','S':'sulfur','F':'fluoro'}.items():
        cmd.color(color,model+' and chain B and elem '+elem)
    cmd.set('stick_radius',.27,model+' and chain A and resi 495+510')
    cmd.set('stick_radius',.24,model+' and chain B')
    a,b=markpair(cmd,model,3.839 if model=='tern5' else 11.528)
    anchors={'Phe495':a,'Phe510':b,'distance':(a+b)/2,
             'ligand':cen(cmd,model+' and chain B')}
    for k,region in [('H12','506-516'),('H12top','515-517'),('H12base','507-509')]:
        anchors[k]=cen(cmd,model+' and chain A and name CA and resi '+region)
    if model=='tern5':
        anchors['peptide']=cen(cmd,model+' and chain C and resi 10-16 and name CA')
    return anchors

def projection(p,v,ratio):
    v=np.asarray(v)
    x,y,z=(p-v[12:15])@v[:9].reshape(3,3)+v[9:12]
    h=-2*v[11]*tan(radians(10))
    return [round(.5+x/(h*ratio),5),round(.5-y/h,5)]

def camera(cmd,manifest,sets,ratio,rot=(9,32,0),padding=2):
    cmd.set_view(manifest['pymol_render_measurements']['fig5']['camera_view_18'])
    for axis,angle in zip('xyz',rot):
        cmd.turn(axis,angle)
    view=list(cmd.get_view())
    r=np.array(view[:9]).reshape(3,3)
    lm=coords(cmd,sets)
    p=lm@r
    c=(p.min(axis=0)+p.max(axis=0))/2
    center=c@np.linalg.inv(r)
    x,y,z=np.ptp(p,axis=0)
    h=max((x+padding*2)/ratio,y+padding*2)
    dist=h/(2*tan(radians(10)))
    view[9:12]=[0.,0.,float(-dist)]
    view[12:15]=center.tolist()
    view[15:17]=[float(dist-43),float(dist+51)]
    cmd.set_view(view)
    return list(cmd.get_view())

focus='((bin5 or tern5) and ((chain A and resi 495+502-519) or chain B or (chain C and resi 8-19)))'

def overlay(cmd):
    cmd.hide('everything')
    cmd.delete('length_*')
    cmd.color('backbone','refactive')
    cmd.show('cartoon','refactive and resi 288-501')
    cmd.set('cartoon_transparency',.32,'refactive and resi 288-469')
    cmd.set('cartoon_transparency',.75,'refactive and resi 470-501')
    anchors={}
    for obj,label,col in [('refactive','3D24','ref1'),('refinverse','3K6P','ref2')]:
        sel=obj+' and resi 502-519'
        cmd.show('cartoon',sel)
        cmd.color(col,sel)
        cmd.set('cartoon_transparency',.52,sel)
        anchors['ref_'+label]=cen(cmd,obj+' and resi 514-517 and name CA')
    for obj,label,col,d in [('bin5','5FB','tintred',11.528),('binw','W','tintteal',3.694)]:
        sel=obj+' and chain A and resi 502-519'
        cmd.color(col,obj)
        cmd.show('cartoon',sel)
        cmd.set('cartoon_transparency',.12,sel)
        residues=obj+' and chain A and resi 495+510'
        cmd.show('sticks',residues+' and (sidechain or name CA)')
        cmd.set('stick_color',col,residues)
        cmd.set('stick_radius',.215,residues)
        cmd.set('stick_radius',.19,obj+' and chain B')
        cmd.show('sticks',obj+' and chain B')
        cmd.color(col,obj+' and chain B and elem C')
        for elem,color in {'O':'oxyred','N':'nitro','S':'sulfur','F':'fluoro'}.items():
            cmd.color(color,obj+' and chain B and elem '+elem)
        a,b=markpair(cmd,obj,d)
        cmd.set('dash_color',col,'length_'+obj)
        anchors['Phe495_'+label]=a
        anchors['Phe510_'+label]=b
        anchors['distance_'+label]=(a+b)/2
        anchors['ligand_'+label]=cen(cmd,obj+' and chain B')
        anchors['H12_'+label]=cen(cmd,obj+' and chain A and resi 508-517 and name CA')
        anchors['tip_'+label]=cen(cmd,obj+' and chain A and resi 515-517 and name CA')
    return anchors

scope='(((bin5 or binw) and ((chain A and resi 495+502-519) or chain B)) or ((refinverse or refactive) and resi 502-519))'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, default=Path('assets'))
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--preview',action='store_true')
    opt=parser.parse_args()
    report,m,cif=check(opt.source)
    if opt.check_only:
        print(json.dumps(report,indent=2))
        return
    out=opt.out
    out.mkdir(parents=True,exist_ok=True)
    cmd=build(m,cif,report,opt.preview)
    report.update(views={}, preview=opt.preview,anchor_units='Fractions of canvas from top left. Orthographic projection, vertical field 20 degrees.')
    def write(key,v,a,w,h,info):
        path=out/(key+'.png')
        anchors={k:projection(x,v,w/h) for k,x in a.items()}
        require(all(0<x<1 and 0<y<1 for x,y in anchors.values()),'Anchor outside frame')
        cmd.png(str(path),width=w,height=h,dpi=700,ray=1)
        report['views'][key]=dict(anchors=anchors,view=v,px=[w,h],sha256=digest(path.read_bytes()),depiction=info)
        (out/'views.json').write_text(json.dumps(report,indent=2)+'\n')
        print(key, anchors, flush=True)
    v=camera(cmd,m,'(bin5 or tern5) and (chain A+B or (chain C and resi 8-20))',1.16,(-15,24,3),.6)
    for key,name,src in [('tern','tern5',0),('bin','bin5',1)]:
        a=pose(cmd,name)
        cmd.hide('cartoon','chain C and not resi 8-20')
        cmd.set('cartoon_transparency',.27,'chain A and resi 502-519')
        for r in [495,510]:
            a['ring'+str(r)]=cen(cmd,f'{name} and chain A and resi {r} and sidechain')
        write(key,v,a,*( (580,500) if opt.preview else (1624,1400) ),MODELS[src][2]+(' with peptide C 8-20' if src==0 else ''))
    a=overlay(cmd)
    cmd.set('stick_radius',.16,'bin5 and resi 495')
    cmd.set('cartoon_transparency',.25,'bin5 and chain A and resi 502-519')
    cmd.set('stick_transparency',.62,'bin5 and chain B')
    cmd.color('ligandcarbon','binw and chain B and elem C')
    for obj in ['refactive','refinverse']:
        cmd.cartoon('tube',obj+' and resi 502-519')
        cmd.set('cartoon_tube_radius',.22,obj)
        cmd.set('cartoon_transparency',.24,obj+' and resi 502-519')
    v=camera(cmd,m,scope,1.60,(5,54,4),3)
    write('overlay',v,a,*( (800,500) if opt.preview else (2560,1600) ),
        'Binary W2B_05 m2 and binary 5FB m4. H12 region on the 3D24 core. Crystal H12 regions shown as tubes.')

if __name__=='__main__':
    main()
