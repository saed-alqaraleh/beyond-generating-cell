import sys,io,json,zipfile,subprocess,concurrent.futures,argparse
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from bgc_revised_matched_null import hits,rhat,ess,load,names,sha
ap=argparse.ArgumentParser();ap.add_argument("--evidence",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);args=ap.parse_args();base=args.evidence.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True);assert not any(out.iterdir()), "Output directory must be empty";subprocess.run(["g++","-O3","-std=c++17",str(Path(__file__).with_name("switch.cpp")),"-o",str(out/"switch")],check=True); configs=['p16','p31','p61','v16z5','v31z9']; runs=configs+['geo_p61']; n=11505;c=4308
with zipfile.ZipFile(base/'BGC_Full_Candidate_Validation_Results.zip') as z:a=dict(np.load(io.BytesIO(z.read('compatibility.npz')),allow_pickle=False));q=pd.read_csv(z.open('per_query.csv'))
v0,src,top,sc,cs,V,support,state,qids,ids,uids=load(base/'BGC_Full_Candidate_Validation_Results.zip',base/'full_frozen_rankings.npz')
cf=base/'candidate_cells.jsonl.bin';assert sha(cf)=='a8788a63fe8c159ceaee6d3829a349a89936e976d54eb7debeadfb10dc242614';cd=pd.read_json(cf,lines=True,dtype=False);assert cd.cell_id.tolist()==ids.tolist() and np.allclose(cd.cell_size,30);assert np.array_equal(cd.scene.str.extract(r'drive_(\d{4})_sync')[0].astype(int),cs)
xy=np.stack(cd.bbox_w)[:,:2]+np.asarray(cd.cell_size)[:,None]/2;assert np.isfinite(xy).all();sc_idx=np.searchsorted(np.unique(cs),cs).astype(np.uint8);geo=np.empty((n,c),np.uint8)
for i in range(0,n,128):
 d=xy[src[i:i+128],None,:]-xy[None,:,:];dist=np.hypot(d[:,:,0],d[:,:,1]);over=(abs(d[:,:,0])<30-1e-8)&(abs(d[:,:,1])<30-1e-8);geo[i:i+128]=sc_idx[None,:]*6+np.where(sc[i:i+128,None]==cs,np.where(over,0,np.select([dist<60,dist<150,dist<500],[1,2,3],default=4)),5)
plain=np.broadcast_to(sc_idx,(n,c));matrices={k:np.unpackbits(a[k+'_color'],axis=1,count=n).T.copy() for k in configs};masks={k:matrices[k].sum(1)>1 for k in configs};common=np.logical_and.reduce(list(masks.values()));print('common cohort',common.sum(),flush=True)
jobs=[];data={};descs=[];shfull=hits(top==src[:,None,None])
for j,k in enumerate(runs):
 kk='p61' if k.startswith('geo') else k;mask=masks[kk];v=matrices[kk][mask];s=src[mask];t=top[mask];g=(geo if k.startswith('geo') else plain)[mask].copy();nn=len(s);rr,cc=np.nonzero(v);keep=cc!=s[rr];rr=rr[keep];cc=cc[keep];gg=g[rr,cc];order=np.argsort(gg,kind='stable');rr=rr[order].astype('i4');cc=cc[order].astype('i4');gg=gg[order];G=18 if k.startswith('geo') else 3;starts=np.r_[0,np.cumsum(np.bincount(gg,minlength=G))].astype('i4');data[k]=(mask,v,s,t,g,rr,cc,gg,starts);print(k,nn,len(cc),np.diff(starts),flush=True)
 if k=='p61':continue
 inp=out/(k+'.bin')
 with inp.open('wb') as f:
  np.array([nn,c,len(cc),G],'i4').tofile(f)
  for ar in (v,g,s,rr,cc,starts):np.ascontiguousarray(ar).tofile(f)
 for ch in range(4):jobs.append((k,ch,j,inp))
for k in configs:
 v=matrices[k];h=hits(v[np.arange(n)[:,None,None],top])
 for name,mask in [('own',masks[k]),('common',common),('all',np.ones(n,bool))]:
  for i,comp in enumerate(names):descs.append(dict(config=k,cohort=name,n=int(mask.sum()),comparison=comp,compatible_pct=float(h[mask,i].mean()*100),source_pct=float(shfull[mask,i].mean()*100)))
pd.DataFrame(descs).to_csv(out/'descriptive.csv',index=False)
def run(job):
 k,ch,j,inp=job;dest=out/f'{k}_{ch}.raw';burn,thin=(640,64) if k.startswith('geo') else (160,16);E=len(data[k][6]);G=len(data[k][-1])-1
 if not dest.exists() or dest.stat().st_size!=250*E*4+32*G:
  tmp=dest.with_suffix('.tmp');subprocess.run([str(out/'switch'),str(inp),str(tmp),str(burn),str(thin),str(2026121101+j*100+ch)],check=True);tmp.replace(dest)
 print('generated',k,ch,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(run,jobs))
all_delta=[];all_mask=[];effects=[];diags=[];mobil=[]
for k in runs:
 mask,v,s,t,g,rr,cc,gg,starts=data[k];nn=len(s);E=len(cc);G=len(starts)-1;orig_degrees=np.bincount(cc,minlength=c);sh=hits(t==s[:,None,None]);sem=hits(v[np.arange(nn)[:,None,None],t]);counts=[];traces=[];overlaps=[];moves=[];accepted=[];proposed=[];pinned=v[np.arange(nn),s].astype(bool);pin_hits=(t==s[:,None,None])&pinned[:,None,None]
 for ch in range(4):
  if k=='p61':
   old=dict(np.load(base/'results'/f'chain_{ch}.npz',allow_pickle=False));prep=dict(np.load(base/'results/prepared_inputs.npz',allow_pickle=False));assert np.array_equal(prep['query_ids'],qids[mask]) and np.array_equal(prep['edge_rows'],rr) and np.array_equal(prep['original_edge_cols'],cc);cap=old['edge_cols'];ac=old['accepted'];pr=old['proposed']
  else:
   with (out/f'{k}_{ch}.raw').open('rb') as f:cap=np.fromfile(f,'i4',250*E).reshape(250,E);ac=np.fromfile(f,'u8',2*G).reshape(2,G);pr=np.fromfile(f,'u8',2*G).reshape(2,G);assert not f.read(1)
  ct=np.zeros((nn,9),np.int32);tr=[];ov=[];adj=np.zeros_like(v);seen=np.zeros(E,bool)
  for co in cap:
   assert np.all((co>=0)&(co<c));assert not np.any(co==s[rr]);assert np.array_equal(np.bincount(co,minlength=c),orig_degrees);assert np.array_equal(g[rr,co],gg);assert np.unique(rr.astype(np.int64)*c+co).size==E
   adj[rr,co]=1;hh=hits(adj[np.arange(nn)[:,None,None],t]|pin_hits);ct+=hh;tr.append(hh.sum(0));ov.append(v[rr,co].sum());seen|=adj[rr,cc]==0;adj[rr,co]=0
  if k=='p61':assert np.array_equal(ct,old['counts']) and np.array_equal(tr,old['traces'])
  counts.append(ct);traces.append(tr);overlaps.append(ov);moves.append(seen);accepted.append(ac);proposed.append(pr)
  if k!='p61':np.savez_compressed(out/f'{k}_{ch}.npz',edge_cols=cap,counts=ct,traces=tr,overlap=ov,accepted=ac,proposed=pr)
  print('verified',k,ch,flush=True)
 tr=np.array(traces);ov=np.array(overlaps);pr=np.array(proposed).sum((0,1));ac=np.array(accepted).sum((0,1));mov=np.logical_or.reduce(moves)
 for i in range(G):mobil.append(dict(config=k,stratum=i,edges=int(np.sum(gg==i)),acceptance=float(ac[i]/pr[i]) if pr[i] else None,edge_mobility=float(mov[gg==i].mean()) if np.any(gg==i) else None))
 prob=np.sum(counts,axis=0)/1000;delta=sem-prob;all_delta.append(delta);all_mask.append(mask)
 for i,name in enumerate(names+['overlap']):
  x=tr[:,:,i] if i<9 else ov;e=ess(x);diags.append(dict(config=k,series=name,rhat=rhat(x),ess=e,mcse_pp=float(100*x.std(ddof=1)/nn/np.sqrt(e)) if i<9 else None))
 for i,name in enumerate(names):effects.append(dict(config=k,comparison=name,n=nn,source_pct=100*sh[:,i].mean(),compatible_pct=100*sem[:,i].mean(),null_pct=100*prob[:,i].mean(),effect_pp=100*delta[:,i].mean()))
 np.savez_compressed(out/(k+'_prepared.npz'),query_ids=qids[mask],candidate_ids=ids,src=s,top10=t,edge_rows=rr,original_edge_cols=cc,edge_strata=gg,stratum_starts=starts,observed=sem,probabilities=prob,delta=delta)
B=10000;rng=np.random.default_rng(2026121100);boot=np.zeros((B,54));den=np.zeros((B,6));union=np.logical_or.reduce(all_mask);full_d=np.zeros((n,54));full_m=np.stack(all_mask,1).astype(int)
for j,(d,m) in enumerate(zip(all_delta,all_mask)):full_d[m,j*9:(j+1)*9]=d
for ss in np.unique(sc):
 ix=np.flatnonzero((sc==ss)&union);_,groups=np.unique(src[ix],return_inverse=True);ng=groups.max()+1;tot=np.stack([np.bincount(groups,weights=full_d[ix,i],minlength=ng) for i in range(54)],1);num=np.stack([np.bincount(groups,weights=full_m[ix,i],minlength=ng) for i in range(6)],1)
 for start in range(0,B,100):
  d=rng.integers(ng,size=(min(100,B-start),ng));boot[start:start+len(d)]+=tot[d].sum(1);den[start:start+len(d)]+=num[d].sum(1)
boot/=np.repeat(den,9,axis=1);point=np.array([x['effect_pp']/100 for x in effects]);dev=abs(boot-point);crit45=float(np.quantile(dev[:,:45].max(1),.95))*100;crit9=float(np.quantile(dev[:,45:].max(1),.95))*100;crit54=float(np.quantile(dev.max(1),.95))*100
for i,e in enumerate(effects):
 crit=crit45 if i<45 else crit9;e.update(lower_pp=e['effect_pp']-crit,upper_pp=e['effect_pp']+crit,joint_lower_pp=e['effect_pp']-crit54,joint_upper_pp=e['effect_pp']+crit54)
pd.DataFrame(effects).to_csv(out/'effects.csv',index=False);pd.DataFrame(diags).to_csv(out/'diagnostics.csv',index=False);pd.DataFrame(mobil).to_csv(out/'mobility.csv',index=False);np.savez_compressed(out/'bootstrap.npz',effects=boot,den=den)
(out/'summary.json').write_text(json.dumps(dict(critical45=crit45,critical9=crit9,critical54=crit54,common_n=int(common.sum()),union_n=int(union.sum()),max_rhat=max(x['rhat'] for x in diags),min_ess=min(x['ess'] for x in diags),input_hashes={f.name:sha(f) for f in [base/'BGC_Full_Candidate_Validation_Results.zip',base/'full_frozen_rankings.npz',cf]},all_captures_pass=True),indent=2));print(pd.DataFrame(effects).to_string(index=False));print('DONE',flush=True)
