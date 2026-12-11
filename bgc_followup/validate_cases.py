"""Run against trusted original KITTI360Pose pickles only; no model inference.
Exports all preselected cases, failed validations included. Point-cloud images are diagnostic,
not human judgments or proof of navigability. No original generation-cell cloud is reconstructed.
"""
import argparse,json,traceback,gc
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bgc_independent_source_audit import load,sha,color,direction,nearest_tree,nearest_exact,grid,injective,self_test
LOCKS={'0003':('b8b9fe91b98606339381c0a75e72fb00d7eaf0b3db893736ae38ab0b1998af0c','e1e710315a40fdfd8feb1beeef394026b532246548b4965c4b22b602123c8067'),'0005':('80eca6a99879fdf46667b9197465b719215cf521bc0d2eb4c6c0ad32bade7c32','286f2d643b716ca1d3f74999de3e58b023080e23d5644bc351c7e32daa22d8d6'),'0009':('439f5e5dabd8cd104120f99332b1bd1cf5f9945ee8cc51d24c8e7cdea1f2ea69','a3e63d2b97120ed08213237f6e4117974b20625dc3ab0f0f278877d4507b42cf')}
def geometry(c,qs):
 dim=qs.shape[1];pts=[np.asarray(o.xyz,float)[:,:dim] for o in c.objects];nearest=np.stack([nearest_tree(x,cKDTree(x),qs) for x in pts],axis=1);off=qs[:,None]-nearest;return nearest,direction(off),np.linalg.norm(off,axis=2)
def assignment(lists):
 order=sorted(range(len(lists)),key=lambda i:len(lists[i]));picked=[None]*len(lists)
 def walk(k,used):
  if k==len(order):return True
  j=order[k]
  for x in lists[j]:
   x=int(x)
   if x not in used:
    picked[j]=x
    if walk(k+1,used|{x}):return True
  return False
 return picked if walk(0,set()) else None
def witness(c,qs,hints,geom,use_color,strict=False):
 near,dirs,dist=geom; labels=np.array([str(o.label) for o in c.objects]);colors=np.array([color(o) for o in c.objects]);m=[]
 for l,col,d in hints:
  a=(dirs==d)&(labels==l)[None,:]
  if use_color:a&=(colors==col)[None,:]
  if strict:a&=dist<=.5
  m.append(a)
 for j in np.flatnonzero(np.logical_and.reduce([x.any(1) for x in m])):
  lists=[np.flatnonzero(x[j]) for x in m];idx=assignment(lists) if strict else [int(x[0]) for x in lists]
  if idx is None:continue
  result=[]
  for h,k in zip(hints,idx):
   o=c.objects[k];q=qs[j];p=np.asarray(o.xyz,float)[:,:len(q)];actual=nearest_exact(p,q);assert np.allclose(actual,near[j,k]);assert str(direction(q-actual))==h[2];assert str(o.label)==h[0] and (not use_color or color(o)==h[1]);assert not strict or np.linalg.norm(q-actual)<=.5+1e-12
   result.append(dict(hint=list(h),object_id=int(o.id),instance_id=int(o.instance_id),actual_label=str(o.label),actual_color=color(o),nearest_point=actual.tolist(),distance_m=float(np.linalg.norm(q-actual)*c.cell_size)))
  return dict(position=qs[j].tolist(),witnesses=result,distinct_objects=len(set(idx))==len(idx),range_satisfied=bool(all(x['distance_m']<=.5*c.cell_size+1e-8 for x in result)))
 return None
def plot(c,pose,w,out,title):
 fig,ax=plt.subplots(figsize=(7.2,6.4));size=float(c.cell_size)
 for o in c.objects:
  p=np.asarray(o.xyz,float);rgb=np.asarray(o.rgb,float);ix=np.linspace(0,len(p)-1,min(len(p),1400),dtype=int);rgb=rgb[ix];rgb=rgb/255 if rgb.max()>1.0001 else rgb;ax.scatter(p[ix,0]*size,p[ix,1]*size,c=np.clip(rgb,0,1),s=1.3,alpha=.65,linewidths=0,rasterized=True)
 if pose is not None:ax.scatter(pose[0]*size,pose[1]*size,marker='*',s=160,c='#ee3333',edgecolors='black',label='Recorded query pose',zorder=5)
 if w:
  q=np.asarray(w['position'])*size;ax.scatter(q[0],q[1],marker='X',s=120,c='#00c9e7',edgecolors='black',label='Sampled compatibility witness',zorder=6)
  for j,x in enumerate(w['witnesses']):
   p=np.array(x['nearest_point'])*size;ax.plot([q[0],p[0]],[q[1],p[1]],color='black',lw=.7,zorder=4);ax.scatter(p[0],p[1],s=24,facecolors='yellow',edgecolors='black',zorder=6);ax.annotate(f'{j+1}',p[:2],xytext=(4,4),textcoords='offset points',fontsize=9,bbox=dict(fc='white',ec='none',alpha=.8))
 ax.set(xlabel='Cell-local x (m)',ylabel='Cell-local y (m)',title=title,aspect='equal',xlim=(-.5,size+.5),ylim=(-.5,size+.5));ax.legend(loc='upper right',fontsize=8);fig.tight_layout();fig.savefig(out,dpi=180);plt.close(fig)
def inspect(case,p,source,alternative,dest):
 q=np.asarray(p.pose,float);assert str(p.cell_id)==case['designated_id'];assert np.allclose(q,(np.asarray(p.pose_w)-np.asarray(source.bbox_w)[:3])/source.cell_size,atol=1e-6);hints=[(str(d.object_label),str(d.object_color_text),str(d.direction)) for d in p.descriptions];assert len(hints)==6
 objects={o.id:o for o in source.objects};records=[]
 for d,h in zip(p.descriptions,hints):
  rr=dict(hint=list(h),original_instance_id=int(d.object_instance_id),matched=bool(d.is_matched),stored_offset=np.asarray(d.offset_closest).tolist(),stored_direction=str(direction(d.offset_closest)))
  assert rr['stored_direction']==h[2]
  if d.is_matched:
   o=objects[d.object_id];assert o.instance_id==d.object_instance_id;pt=nearest_exact(np.asarray(o.xyz,float),q);off=q-pt;assert np.allclose(off[:2],d.best_offset_closest,atol=1e-6);rr.update(designated_object_id=int(o.id),designated_label=str(o.label),designated_color=color(o),designated_direction=str(direction(off)),designated_nearest_xyz=pt.tolist());assert rr['designated_label']==h[0]
  records.append(rr)
 counts=[sum(not r['matched'] for r in records),sum(r['matched'] and r['designated_color']!=r['hint'][1] for r in records),sum(r['matched'] and r['designated_direction']!=r['hint'][2] for r in records)]
 assert counts==[case['expected_unmatched'],case['expected_color_mismatches'],case['expected_direction_mismatches']],(counts,case)
 qs=grid(61);g=geometry(source,qs);wc=witness(source,qs,hints,g,True);wn=witness(source,qs,hints,g,False);assert bool(wc)==bool(case['expected_source_color']) and bool(wn)==bool(case['expected_source_no_color']);out=dict(case=case,hints=records,recorded_pose_world=np.asarray(p.pose_w).tolist(),source_bbox=np.asarray(source.bbox_w).tolist(),source_color_witness=wc,source_no_color_witness=wn)
 plot(source,q,wn if wc is None else wc,dest/'designated.png',f"Designated {source.id} — {'color-aware witness' if wc else ('color-independent witness' if wn else 'no grid witness')}")
 if alternative is not None:
  assert str(alternative.id)==case['alternative_id'];dist=float(np.linalg.norm(np.asarray(source.bbox_w)[:2]-np.asarray(alternative.bbox_w)[:2]));assert abs(dist-case['center_distance_m'])<1e-5;ga=geometry(alternative,qs);wa=witness(alternative,qs,hints,ga,True);assert wa is not None
  # Independent, stricter sensitivity: distinct witnesses and <=15m full 3D distance.
  xyz=np.stack(np.meshgrid(np.linspace(0,1,31),np.linspace(0,1,31),np.linspace(0,1,9),indexing='ij'),axis=-1).reshape(-1,3);g3=geometry(alternative,xyz);ws=witness(alternative,xyz,hints,g3,True,strict=True);out.update(alternative_bbox=np.asarray(alternative.bbox_w).tolist(),alternative_color_witness=wa,alternative_3d_distinct_range_witness=ws);plot(alternative,None,wa,dest/'alternative.png',f'Alternative {alternative.id} — color-aware witness')
 return out
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path);p.add_argument('--out',type=Path);p.add_argument('--plan',type=Path,default=Path(__file__).with_name('case_plan.json'));p.add_argument('--scenes',nargs='+',default=list(LOCKS),choices=list(LOCKS));p.add_argument('--self-test',action='store_true');a=p.parse_args();self_test();assert assignment([[0,1],[0]])==[1,0] and assignment([[0],[0]]) is None
 if a.self_test:return
 if a.root is None or a.out is None:p.error('--root and --out required')
 plan=json.loads(a.plan.read_text());a.out.mkdir(parents=True,exist_ok=True);summary=[]
 for scene in a.scenes:
  f=f'2013_05_28_drive_{scene}_sync.pkl';cp=a.root/'cells'/f;pp=a.root/'poses'/f;assert (sha(cp),sha(pp))==LOCKS[scene],f'{scene}: raw hash mismatch';cases=[c for c in plan['cases'] if c['scene']==scene];poses=load(pp);cells=load(cp);wanted={x for c in cases for x in [c['designated_id'],c['alternative_id']] if x};byid={str(c.id):c for c in cells if str(c.id) in wanted};assert set(byid)==wanted;del cells;gc.collect()
  for case in cases:
   dest=a.out/case['case_id'];dest.mkdir(exist_ok=True)
   try:
    r=inspect(case,poses[case['query_index']],byid[case['designated_id']],byid[case['alternative_id']] if case['alternative_id'] else None,dest);r['status']='PASS';r['input_hashes']={'cells':LOCKS[scene][0],'poses':LOCKS[scene][1]}
   except Exception as e:r={'case':case,'status':'FAIL','error':str(e),'traceback':traceback.format_exc()}
   (dest/'record.json').write_text(json.dumps(r,indent=2));summary.append({'case_id':case['case_id'],'status':r['status'],'strict_alternative_3d':bool(r.get('alternative_3d_distinct_range_witness')) if case['alternative_id'] else None});print(summary[-1],flush=True)
  del poses,byid;gc.collect()
 (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print('COMPLETE',len(summary), 'pass',sum(x['status']=='PASS' for x in summary),flush=True)
if __name__=='__main__':main()
