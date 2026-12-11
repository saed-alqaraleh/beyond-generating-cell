"""Independent candidate compatibility validation, using trusted KITTI360Pose pickles.
Pilot: all held-out queries against a deterministic subset of database cells.
Full: all held-out queries against all 4,308 cells. No model inference.
Planar grids: 16/31/61. Volume diagnostic: nested 16x16x5 and 31x31x9 grids.
Volume search is NOT a ground-surface or navigability model; no GT pose height is used.
Requires bgc_independent_source_audit.py in the same directory (trusted loader, palette,
scalar direction rule and nearest-neighbor tie handling). New enumeration is independent
of the historical held-out production implementation.
"""
import argparse, csv, hashlib, json, os, time, zipfile
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from bgc_independent_source_audit import load, sha, color, direction, nearest_tree, nearest_exact, grid

SCENES={'0003':(949,447),'0005':(3079,1199),'0009':(7477,2662)}
LOCKS={
 '0003':('b8b9fe91b98606339381c0a75e72fb00d7eaf0b3db893736ae38ab0b1998af0c','e1e710315a40fdfd8feb1beeef394026b532246548b4965c4b22b602123c8067'),
 '0005':('80eca6a99879fdf46667b9197465b719215cf521bc0d2eb4c6c0ad32bade7c32','286f2d643b716ca1d3f74999de3e58b023080e23d5644bc351c7e32daa22d8d6'),
 '0009':('439f5e5dabd8cd104120f99332b1bd1cf5f9945ee8cc51d24c8e7cdea1f2ea69','a3e63d2b97120ed08213237f6e4117974b20625dc3ab0f0f278877d4507b42cf')}
CONFIGS={'p16':(16,0),'p31':(31,0),'p61':(61,0),'v16z5':(16,5),'v31z9':(31,9)}
DIRECTIONS=('on-top','east','west','north','south')
VARIANTS=[f'{v}_{c}' for v in CONFIGS for c in ('color','no_color')]

def coords(n,nz):
    if not nz:return grid(n)
    a=np.linspace(0,1,n); z=np.linspace(0,1,nz)
    return np.stack(np.meshgrid(a,a,z,indexing='ij'),axis=-1).reshape(-1,3)

def qtokens(hints):
    return [(l,c,d) for l,c,d in hints],[(l,None,d) for l,c,d in hints]

def encode(hints):
    pair=[qtokens(h) for h in hints]
    tokens=list(dict.fromkeys(t for p in pair for h in p for t in h))
    idx={t:i for i,t in enumerate(tokens)}
    q=[np.array([[idx[t] for t in p[k]] for p in pair],dtype=np.int32) for k in (0,1)]
    return idx,q

def make_masks(objects,qs,idx):
    # One bit per common candidate position; union object witnesses per token.
    masks=np.zeros((len(idx),(len(qs)+7)//8),np.uint8)
    for label,col,points,tree in objects:
        off=qs-nearest_tree(points,tree,qs)
        ds=direction(off)
        for d in DIRECTIONS:
            keys=(idx.get((label,col,d)),idx.get((label,None,d)))
            if all(k is None for k in keys):continue
            bits=np.packbits(ds==d)
            for k in keys:
                if k is not None:masks[k]|=bits
    return masks

def eval_queries(masks,qids):
    present=masks.any(1)
    eligible=np.flatnonzero(present[qids].all(1)); result=np.zeros(len(qids),bool)
    for i in range(0,len(eligible),256):
        j=eligible[i:i+256]
        result[j]=np.bitwise_and.reduce(masks[qids[j]],axis=1).any(1)
    return result

def brute(objects,qs,hints,use_color):
    # Slow scalar reference, separate from mask implementation.
    for q in qs:
        witnesses=[]
        for l,c,p,_ in objects:
            witnesses.append((l,c,str(direction(q-nearest_exact(p,q)))))
        if all(any(l==ol and d==od and (not use_color or c==oc) for ol,oc,od in witnesses) for l,c,d in hints):return True
    return False

def selftest():
    rng=np.random.default_rng(123); hints=[[('road','gray','north'),('tree','green','west')],[('tree','gray','on-top')]*2,[('tree','green','east'),('road','gray','south')]]
    idx,qids=encode(hints)
    for dim in (2,3):
        objects=[]
        for l,c in [('road','gray'),('tree','green'),('tree','gray')]:
            p=rng.random((12,dim));objects.append((l,c,p,cKDTree(p)))
        qs=coords(8,3 if dim==3 else 0); m=make_masks(objects,qs,idx)
        for k in (0,1):assert eval_queries(m,qids[k]).tolist()==[brute(objects,qs,h,k==0) for h in hints]
    for a,b in [(coords(16,0),coords(31,0)),(coords(31,0),coords(61,0)),(coords(16,5),coords(31,9))]:
        assert cKDTree(b).query(a)[0].max()<1e-12
    print('Independent bitset/scalar and nested-grid tests: PASS',flush=True)

def atomic_json(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));os.replace(tmp,path)

def atomic_npz(path,**kw):
    tmp=path.with_suffix('.tmp');
    with tmp.open('wb') as f:np.savez_compressed(f,**kw)
    os.replace(tmp,path)

def paths(root,s):
    f=f'2013_05_28_drive_{s}_sync.pkl';return root/'cells'/f,root/'poses'/f

def run(a):
    out=a.out/a.mode;out.mkdir(parents=True,exist_ok=True); chunks=out/'chunks';chunks.mkdir(exist_ok=True)
    inputs={}; hints=[]; query_ids=[]; source=[]; scene_of=[]; occupied={}
    # Read query annotations only. No query coordinates enter compatibility scoring.
    for s,(n,nc) in SCENES.items():
        cp,pp=paths(a.root,s);h1,h2=sha(cp),sha(pp);assert (h1,h2)==LOCKS[s],f'{s}: data fingerprint differs from independent audit'
        inputs[s]={'cells_sha256':h1,'poses_sha256':h2};poses=load(pp);assert len(poses)==n
        occupied[s]=set(str(p.cell_id) for p in poses)
        for i,p in enumerate(poses):
            assert len(p.descriptions)==6
            h=[(str(d.object_label),str(d.object_color_text),str(d.direction)) for d in p.descriptions];assert all(t[2] in DIRECTIONS for t in h)
            hints.append(h);query_ids.append(f'{s}:{i}');source.append(str(p.cell_id));scene_of.append(s)
        del poses
    assert len(hints)==11505
    source=np.array(source);query_ids=np.array(query_ids);scene_of=np.array(scene_of);idx,qids=encode(hints)
    used_color={(l,c) for l,c,d in idx if c is not None};used_label={l for l,c,d in idx}
    manifest={'mode':a.mode,'pilot_cells_per_scene':a.pilot_cells,'seed':20261210,'chunk_size':a.chunk_size,'configs':{k:list(v) for k,v in CONFIGS.items()},'inputs':inputs,'query_count':len(hints),'script_sha256':sha(Path(__file__)),'helper_sha256':sha(Path(__file__).with_name('bgc_independent_source_audit.py')),'assignment':'independent witnesses at common position; no generator range filter','height_domain':'candidate normalized bounding volume; not a navigability model','query_id':'scene:original pickle index','numpy':np.__version__}
    mp=out/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Manifest mismatch; use a new output folder'
    else:atomic_json(mp,manifest)
    all_files=[];all_ids=[]; all_scenes=[];selected=[]
    for si,(s,(_,nc)) in enumerate(SCENES.items()):
        cp,_=paths(a.root,s);print('Loading candidate scene',s,flush=True);cells=load(cp);assert len(cells)==nc
        byid={str(c.id):c for c in cells};assert len(byid)==nc and occupied[s]<=set(byid)
        ids=sorted(byid)
        if a.mode=='pilot':
            rng=np.random.default_rng(20261210+si); occ=sorted(occupied[s]);k=min(a.pilot_cells//2,len(occ)); picked=set(rng.choice(occ,k,replace=False).tolist()); remainder=sorted(set(ids)-picked);picked.update(rng.choice(remainder,min(a.pilot_cells-k,len(remainder)),replace=False).tolist());ids=sorted(picked)
        for start in range(0,len(ids),a.chunk_size):
            batch=ids[start:start+a.chunk_size];path=chunks/f'{s}_{start:05d}.npz'; all_files.append(path);all_ids.extend(batch);all_scenes.extend([s]*len(batch))
            if path.exists():
                with np.load(path,allow_pickle=False) as f:assert f['ids'].tolist()==batch and all(f[v].shape==(len(batch),(len(hints)+7)//8) for v in VARIANTS)
                print('Resume',s,start,flush=True);continue
            result={v:[] for v in VARIANTS};t0=time.monotonic()
            for cid in batch:
                c=byid[cid];bb=np.asarray(c.bbox_w,float);assert np.allclose((bb[3:]-bb[:3])/c.cell_size,1,atol=1e-5),f'{cid}: non-cubic normalized bbox; stop and inspect domain'
                objs={2:[],3:[]}
                for o in c.objects:
                    p=np.asarray(o.xyz,float);assert p.ndim==2 and p.shape[1]==3 and len(p)>0 and np.isfinite(p).all(); l=str(o.label);col=color(o)
                    if (l,col) not in used_color and l not in used_label:continue
                    for dim in (2,3):
                        pp=np.ascontiguousarray(p[:,:dim]);objs[dim].append((l,col,pp,cKDTree(pp)))
                for v,(n,nz) in CONFIGS.items():
                    qs=coords(n,nz);m=make_masks(objs[3 if nz else 2],qs,idx)
                    for k,col in enumerate(('color','no_color')):result[f'{v}_{col}'].append(np.packbits(eval_queries(m,qids[k])))
                # A few scalar cross-checks are deliberately selected without results.
                if start==0 and cid==batch[0]:
                    qs=coords(16,0); mm=make_masks(objs[2],qs,idx)
                    rng=np.random.default_rng(20261210+si); chosen=list(rng.choice(len(hints),3,replace=False));local=np.flatnonzero(source==cid);chosen+=local[:2].tolist()
                    for k in (0,1):
                        got=eval_queries(mm,qids[k]);assert all(bool(got[j])==brute(objs[2],qs,hints[j],k==0) for j in chosen)
            atomic_npz(path,ids=np.array(batch),**{v:np.stack(x) for v,x in result.items()});print('Saved',s,start+len(batch),'/',len(ids),'seconds',round(time.monotonic()-t0,1),flush=True)
        del cells,byid
    assert len(set(all_ids))==len(all_ids)
    if a.mode=='full':assert len(all_ids)==4308
    candidates=np.array(all_ids); packed={v:[] for v in VARIANTS}
    for f in all_files:
        with np.load(f,allow_pickle=False) as z:
            for v in VARIANTS:packed[v].append(z[v])
    packed={v:np.concatenate(x,axis=0) for v,x in packed.items()}; pos={c:i for i,c in enumerate(candidates)}; loc=np.array([pos.get(c,-1) for c in source]); eligible=loc>=0; j=np.flatnonzero(eligible)
    summary={'mode':a.mode,'queries':len(hints),'candidates':len(candidates),'source_queries_in_sample':int(eligible.sum()),'conditions':{},'comparisons':{}}
    counts={};supports={}
    for v,x in packed.items():
        b=np.unpackbits(x,axis=1,count=len(hints)).astype(bool); counts[v]=b.sum(0); support=np.zeros(len(hints),bool);support[j]=b[loc[j],j];supports[v]=support
        summary['conditions'][v]={'median_sample_cardinality':float(np.median(counts[v])),'empty_sample':int((counts[v]==0).sum()),'unique_sample':int((counts[v]==1).sum()),'multiple_sample':int((counts[v]>1).sum()),'designated_support':int(support.sum()),'designated_denominator':int(eligible.sum())}
    for v in CONFIGS:
        assert not np.any(packed[f'{v}_color'] & ~packed[f'{v}_no_color']),f'color subset failed {v}'
    for a1,b1 in [('p16','p31'),('p31','p61'),('v16z5','v31z9')]:
        for col in ('color','no_color'):
            x,y=packed[f'{a1}_{col}'],packed[f'{b1}_{col}'];lost=int(np.unpackbits(x&~y,axis=1,count=len(hints)).sum());added=int(np.unpackbits(y&~x,axis=1,count=len(hints)).sum());summary['comparisons'][f'{a1}_to_{b1}_{col}']={'candidate_memberships_added':added,'candidate_memberships_lost':lost,'source_support_gain':int(supports[f'{b1}_{col}'].sum()-supports[f'{a1}_{col}'].sum())}
    # Nested coordinate grids can disagree at exact floating point boundaries; report rather than suppress.
    for a1,b1 in [('p16','v16z5'),('p31','v31z9')]:
        for col in ('color','no_color'):
            x,y=packed[f'{a1}_{col}'],packed[f'{b1}_{col}'];summary['comparisons'][f'{a1}_vs_{b1}_{col}']={'planar_only_pairs':int(np.unpackbits(x&~y,axis=1,count=len(hints)).sum()),'volume_only_pairs':int(np.unpackbits(y&~x,axis=1,count=len(hints)).sum())}
    summary['nested_membership_gate']=all(x.get('candidate_memberships_lost',0)==0 for x in summary['comparisons'].values())
    atomic_npz(out/'compatibility.npz',candidate_ids=candidates,candidate_scenes=np.array(all_scenes),query_ids=query_ids,query_scenes=scene_of,designated_ids=source,**packed)
    with (out/'per_query.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['query_id','scene','designated_id','designated_in_sample']+[k for v in VARIANTS for k in (v+'_cardinality',v+'_support')]);
        for i in range(len(hints)):w.writerow([query_ids[i],scene_of[i],source[i],int(eligible[i])]+[k for v in VARIANTS for k in (int(counts[v][i]),int(supports[v][i]) if eligible[i] else '')])
    atomic_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
    print('Completed. Pilot cardinalities are subset diagnostics, not full-universe estimates.' if manifest['mode']=='pilot' else 'Completed full universe. Review gates before use.',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--mode',choices=['pilot','full'],default='pilot');ap.add_argument('--pilot-cells',type=int,default=12);ap.add_argument('--chunk-size',type=int,default=8);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();selftest()
    if a.self_test:return
    if not a.root or not a.out:ap.error('--root and --out required')
    if a.pilot_cells<2 or a.chunk_size<1:ap.error('invalid pilot or chunk size')
    run(a)
if __name__=='__main__':main()
