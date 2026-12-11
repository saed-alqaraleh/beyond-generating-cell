"""Independent KITTI360Pose target/compatibility audit. CPU; trusted upstream pickles only.
Example: python bgc_independent_source_audit.py --root /path/to/KITTI360Pose --out /path/to/audit_results
No neural inference. Source-cell diagnostics only; not a corrected full-candidate evaluation.
"""
import argparse, csv, hashlib, json, pickle
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

PALETTE=np.array([[47.2579917,49.75368454,42.4153065],[136.32696657,136.95241796,126.02741229],[87.49822126,91.69058836,80.14558512],[213.91030679,216.25033052,207.24611073],[110.39218852,112.91977458,103.68638249],[27.47505158,28.43996795,25.16840296],[66.65951839,70.22342483,60.20395996],[171.00852191,170.05737735,155.00130334]])/255
NAMES=np.array(['dark-green','gray','gray-green','bright-gray','gray','black','green','beige'])
SCENES={'toronto':2087}
class Record: pass
class Loader(pickle.Unpickler):
    def find_class(self,module,name):
        if module.startswith('datapreparation.') and name in {'Object3d','Cell','Pose','DescriptionPoseCell','DescriptionBestCell'}: return Record
        return super().find_class(module,name)
def load(p):
    with p.open('rb') as f: return Loader(f).load()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def color(o): return str(NAMES[np.argmin(np.linalg.norm(np.asarray(o.rgb).mean(0)-PALETTE,axis=1))])
def direction(offset):
    a=np.asarray(offset); x,y=a[...,0],a[...,1]
    return np.where(np.hypot(x,y)<.05,'on-top',np.where(np.abs(x)>np.abs(y),np.where(x>=0,'east','west'),np.where(y>=0,'north','south')))
def nearest_exact(points,q):
    return points[np.argmin(np.linalg.norm(points-q,axis=1))]
def nearest_tree(points,tree,qs):
    if len(points)==1: return np.broadcast_to(points[0],qs.shape)
    ds,ids=tree.query(qs,k=2)
    chosen=ids[:,0].copy()
    # Upstream np.argmin uses the first original point for exact ties.
    for j in np.flatnonzero(np.isclose(ds[:,0],ds[:,1],rtol=1e-12,atol=1e-14)):
        chosen[j]=np.argmin(np.linalg.norm(points-qs[j],axis=1))
    return points[chosen]
def injective(rows):
    order=sorted(range(len(rows)),key=lambda i:len(rows[i]))
    def visit(k,used):
        if k==len(order): return True
        return any(visit(k+1,used|{int(j)}) for j in rows[order[k]] if int(j) not in used)
    return visit(0,set())
def feasible(dirs,dist,labels,colors,hints,use_color,unique=False,range_limit=False):
    # dirs, dist: grid-position x object. All hints must share a position.
    masks=[]
    for label,col,d in hints:
        m=(dirs==d)&(labels==label)[None,:]
        if use_color: m &= (colors==col)[None,:]
        if range_limit: m &= dist<=.5
        masks.append(m)
    witnesses=np.flatnonzero(np.logical_and.reduce([m.any(1) for m in masks]))
    if not unique:return bool(len(witnesses))
    return any(injective([np.flatnonzero(m[j]) for m in masks]) for j in witnesses)
def grid(n):
    a=np.linspace(0,1,n); return np.stack(np.meshgrid(a,a,indexing='ij'),axis=-1).reshape(-1,2)
def self_test():
    q=np.array([.5,.5,.5]); p=np.array([[.49,.5,.95],[.6,.5,.5]])
    assert direction(q[:2]-nearest_exact(p[:,:2],q[:2]))=='on-top'
    assert direction(q-nearest_exact(p,q))=='west'
    for n,expected in [(16,False),(31,True),(61,True)]:
        xy=grid(n); dist=np.linalg.norm(xy[:,None,:]-np.array([[.455,.5],[.545,.5]])[None,:,:],axis=2)
        assert bool((dist<.05).all(1).any())==expected
    assert not injective([[0],[0]]) and injective([[0,1],[0]])
    assert direction([.1,.1])=='north' and direction([.1,-.1])=='south'
    assert direction([.05,0])=='east'
    assert np.linalg.norm(np.array([.9,.9,.5])-np.array([.1,.1,.5]))>.5
    # Nearest tree must use original point order in ties.
    pp=np.array([[.1,.0],[-.1,.0]]); qq=np.array([[0.,0.]])
    assert np.array_equal(nearest_tree(pp,cKDTree(pp),qq)[0],pp[0])
    print('Independent synthetic checks: PASS')
def run_scene(root,s,out,grids):
    base=f'{s}.pkl'; cp=root/'cells'/base; qp=root/'poses'/base
    print('Reading',s,flush=True); cells=load(cp); poses=load(qp)
    assert len(cells)==685 and all(np.isclose(c.cell_size,30) for c in cells); assert len(poses)==SCENES[s],(s,len(poses),SCENES[s]); byid={c.id:c for c in cells}; assert len(byid)==len(cells)
    groups=defaultdict(list)
    for i,p in enumerate(poses): groups[p.cell_id].append((i,p))
    fields=['scene','query_index','cell_id','n_hints','n_unmatched','n_matched_label_mismatch','n_matched_color_mismatch','n_matched_direction_mismatch','n_matched_out_of_range','n_matched_best_offset_mismatch','n_stored_offset_direction_mismatch','n_nearest_2d_3d_direction_diff','n_matched','pose_transform_ok','pose_inside','duplicate_hint_triples']
    variants=['pose2d','pose3d','pose3d_range']+[f'grid{n}_2d' for n in grids]
    for v in variants:
        for col in ('color','no_color'):
            fields.extend([f'{v}_{col}_exist',f'{v}_{col}_injective'])
    rows=[]
    for cid,items in groups.items():
        c=byid[cid]; objs=c.objects; points=[np.asarray(o.xyz,dtype=float) for o in objs]
        assert all(x.ndim==2 and x.shape[1]==3 and len(x)>0 and np.isfinite(x).all() for x in points)
        labels=np.array([str(o.label) for o in objs]); colors=np.array([color(o) for o in objs]); ids={o.id:j for j,o in enumerate(objs)}; assert len(ids)==len(objs)
        trees=[cKDTree(x[:,:2]) for x in points]; cached={}
        for n in grids:
            xy=grid(n); off=np.stack([xy-nearest_tree(x[:,:2],t,xy) for x,t in zip(points,trees)],axis=1)
            cached[n]=(direction(off),np.linalg.norm(off,axis=2))
        for i,p in items:
            q=np.asarray(p.pose,dtype=float); ds=p.descriptions; assert len(ds)==6
            hints=[(str(d.object_label),str(d.object_color_text),str(d.direction)) for d in ds]
            r=dict(scene=s,query_index=i,cell_id=cid,n_hints=len(ds),n_unmatched=0,n_matched_label_mismatch=0,n_matched_color_mismatch=0,n_matched_direction_mismatch=0,n_matched_out_of_range=0,n_matched_best_offset_mismatch=0,n_stored_offset_direction_mismatch=0,n_nearest_2d_3d_direction_diff=0,n_matched=0,pose_transform_ok=int(np.allclose(q,(np.asarray(p.pose_w)-np.asarray(c.bbox_w)[:3])/c.cell_size,atol=1e-6)),pose_inside=int(np.all((q>=0)&(q<=1))),duplicate_hint_triples=len(hints)-len(set(hints)))
            off3=np.stack([q-nearest_exact(x,q) for x in points]); off2=np.stack([q[:2]-nearest_exact(x[:,:2],q[:2]) for x in points]); d3=direction(off3); d2=direction(off2)
            for d in ds:
                r['n_stored_offset_direction_mismatch']+=int(direction(d.offset_closest)!=d.direction)
                if not d.is_matched: r['n_unmatched']+=1; continue
                j=ids[d.object_id]; r['n_matched']+=1
                assert objs[j].instance_id==d.object_instance_id,(s,i,d.object_id)
                r['n_matched_label_mismatch']+=int(labels[j]!=d.object_label); r['n_matched_color_mismatch']+=int(colors[j]!=d.object_color_text); r['n_matched_direction_mismatch']+=int(d3[j]!=d.direction); r['n_matched_out_of_range']+=int(np.linalg.norm(off3[j])>.5)
                r['n_matched_best_offset_mismatch']+=int(not np.allclose(off3[j,:2],d.best_offset_closest,atol=1e-6)); r['n_nearest_2d_3d_direction_diff']+=int(d2[j]!=d3[j])
            matrices={'pose2d':(d2[None,:],np.linalg.norm(off2,axis=1)[None,:]),'pose3d':(d3[None,:],np.linalg.norm(off3,axis=1)[None,:]),'pose3d_range':(d3[None,:],np.linalg.norm(off3,axis=1)[None,:])}; matrices.update({f'grid{n}_2d':cached[n] for n in grids})
            for v,(dirs,dist) in matrices.items():
                for col in ('color','no_color'):
                    for mode in ('exist','injective'):
                        r[f'{v}_{col}_{mode}']=int(feasible(dirs,dist,labels,colors,hints,col=='color',mode=='injective',v=='pose3d_range'))
            rows.append(r)
    rows.sort(key=lambda x:x['query_index']); path=out/f'scene_{s}_query_audit.csv'
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    summary={'scene':s,'queries':len(rows),'cells':len(cells),'cells_sha256':sha(cp),'poses_sha256':sha(qp),'counts':{k:sum(r[k] for r in rows) for k in fields[3:]},'queries_with_unmatched':sum(r['n_unmatched']>0 for r in rows),'queries_with_matched_color_mismatch':sum(r['n_matched_color_mismatch']>0 for r in rows),'queries_with_matched_direction_mismatch':sum(r['n_matched_direction_mismatch']>0 for r in rows)}
    (out/f'scene_{s}_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True);return summary

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--scenes',nargs='+',default=['0000','0003','0005','0009'],choices=SCENES);ap.add_argument('--grids',nargs='+',type=int,default=[16,31]);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();self_test()
    if a.self_test:return
    if not a.root or not a.out:ap.error('--root and --out are required for real-data audit')
    if 16 not in a.grids or min(a.grids)<2:ap.error('include 16 in --grids; each grid must be >=2')
    a.out.mkdir(parents=True,exist_ok=True); summaries=[run_scene(a.root,s,a.out,a.grids) for s in a.scenes];(a.out/'summary.json').write_text(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
