import io,sys,json,subprocess,concurrent.futures,zipfile,argparse
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent.parent));from bgc_revised_matched_null import hits,rhat,ess,names
ap=argparse.ArgumentParser();ap.add_argument("--evidence",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);args=ap.parse_args();out=args.out.resolve();base=args.evidence.resolve();subprocess.run(["g++","-O3","-std=c++17",str(Path(__file__).with_name("switch_local.cpp")),"-o",str(out/"switch_local")],check=True)
with (out/'geo_p61.bin').open('rb') as f:
 n,c,E,G=np.fromfile(f,'i4',4);v=np.fromfile(f,'u1',n*c).reshape(n,c);g=np.fromfile(f,'u1',n*c).reshape(n,c);s=np.fromfile(f,'i4',n);rr=np.fromfile(f,'i4',E);cc=np.fromfile(f,'i4',E);starts=np.fromfile(f,'i4',G+1);assert not f.read(1)
prep=dict(np.load(out/'geo_p61_prepared.npz',allow_pickle=False));assert np.array_equal(prep['src'],s) and np.array_equal(prep['edge_rows'],rr) and np.array_equal(prep['original_edge_cols'],cc);t=prep['top10'];sem=prep['observed'];gg=g[rr,cc];cd=pd.read_json(base/'candidate_cells.jsonl.bin',lines=True,dtype=False);xy=np.stack(cd.bbox_w)[:,:2]+15;assert cd.cell_id.tolist()==prep['candidate_ids'].tolist();offsets=[0];ls=[]
for group in range(G):
 l,h=starts[group:group+2];typ=group%6;radius={0:120,1:120,2:300,3:1000}.get(typ);slots=np.arange(l,h,dtype='i4');centers=xy[s[rr[slots]]];cache={}
 for i in slots:
  if radius is None:ar=np.empty(0,'i4')
  else:
   srcid=s[rr[i]]
   if srcid not in cache:cache[srcid]=slots[np.linalg.norm(centers-xy[srcid],axis=1)<=radius]
   ar=cache[srcid];assert i in ar
  ls.append(ar);offsets.append(offsets[-1]+len(ar))
print('static proposal pairs',offsets[-1],flush=True)
with (out/'geo_local.bin').open('wb') as f:
 f.write((out/'geo_p61.bin').read_bytes());np.asarray(offsets,'i4').tofile(f);np.concatenate(ls).astype('i4').tofile(f)
def run(ch):
 dest=out/f'geo_local_{ch}.raw';subprocess.run([str(out/'switch_local'),str(out/'geo_local.bin'),str(dest),'640','64',str(2026121201+ch)],check=True);print('chain',ch,'complete',flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(run,range(4)))
counts=[];traces=[];overlaps=[];moves=[];acc=[];prop=[];pinned=v[np.arange(n),s].astype(bool);pin_hits=(t==s[:,None,None])&pinned[:,None,None];orig_deg=np.bincount(cc,minlength=c)
for ch in range(4):
 with (out/f'geo_local_{ch}.raw').open('rb') as f:cap=np.fromfile(f,'i4',250*E).reshape(250,E);ac=np.fromfile(f,'u8',2*G).reshape(2,G);pr=np.fromfile(f,'u8',2*G).reshape(2,G);assert not f.read(1)
 ct=np.zeros((n,9),np.int32);tr=[];ov=[];seen=np.zeros(E,bool);adj=np.zeros_like(v)
 for co in cap:
  assert np.all((co>=0)&(co<c)) and not np.any(co==s[rr]);assert np.array_equal(g[rr,co],gg) and np.array_equal(np.bincount(co,minlength=c),orig_deg);assert np.unique(rr.astype(np.int64)*c+co).size==E
  adj[rr,co]=1;hh=hits(adj[np.arange(n)[:,None,None],t]|pin_hits);ct+=hh;tr.append(hh.sum(0));ov.append(v[rr,co].sum());seen|=adj[rr,cc]==0;adj[rr,co]=0
 counts.append(ct);traces.append(tr);overlaps.append(ov);moves.append(seen);acc.append(ac);prop.append(pr);np.savez_compressed(out/f'geo_local_{ch}.npz',edge_cols=cap,counts=ct,traces=tr,overlap=ov,accepted=ac,proposed=pr);print('verified',ch,flush=True)
tr=np.array(traces);ov=np.array(overlaps);pr=np.array(prop).sum((0,1));ac=np.array(acc).sum((0,1));mov=np.logical_or.reduce(moves);diag=[];mob=[]
for i in range(G):mob.append(dict(stratum=i,edges=int(np.sum(gg==i)),acceptance=float(ac[i]/pr[i]) if pr[i] else None,edge_mobility=float(mov[gg==i].mean()) if np.any(gg==i) else None))
for i,name in enumerate(names+['overlap']):
 x=tr[:,:,i] if i<9 else ov;e=ess(x);diag.append(dict(series=name,rhat=rhat(x),ess=e,mcse_pp=float(100*x.std(ddof=1)/n/np.sqrt(e)) if i<9 else None))
pd.DataFrame(diag).to_csv(out/'geo_local_diagnostics.csv',index=False);pd.DataFrame(mob).to_csv(out/'geo_local_mobility.csv',index=False);prob=np.sum(counts,axis=0)/1000;delta=sem-prob;np.savez_compressed(out/'geo_local_prob.npz',null_probabilities=prob,delta=delta);print(pd.DataFrame(diag).to_string(index=False),flush=True)
# identical union cohort bootstrap random draws, including updated geographic null
configs=['p16','p31','p61','v16z5','v31z9','geo_p61'];full=np.zeros((11505,54));masks=np.zeros((11505,6),bool)
with np.load(base/'full_frozen_rankings.npz',allow_pickle=False) as z:r=dict(z)
qid=r['query_id'];lookup={x:i for i,x in enumerate(qid)};src=r['source_idx'];sc=np.array([int(x.split(':')[0]) for x in qid])
for j,k in enumerate(configs):
 a=dict(np.load(out/(k+'_prepared.npz'),allow_pickle=False));ix=np.array([lookup[x] for x in a['query_ids']]);masks[ix,j]=True;full[ix,j*9:j*9+9]=delta if j==5 else a['delta']
B=10000;rng=np.random.default_rng(2026121100);boot=np.zeros((B,54));den=np.zeros((B,6));union=masks.any(1)
for ss in np.unique(sc):
 ix=np.flatnonzero((sc==ss)&union);_,groups=np.unique(src[ix],return_inverse=True);ng=groups.max()+1;tot=np.stack([np.bincount(groups,weights=full[ix,i],minlength=ng) for i in range(54)],1);num=np.stack([np.bincount(groups,weights=masks[ix,i],minlength=ng) for i in range(6)],1)
 for start in range(0,B,100):
  d=rng.integers(ng,size=(min(100,B-start),ng));boot[start:start+len(d)]+=tot[d].sum(1);den[start:start+len(d)]+=num[d].sum(1)
boot/=np.repeat(den,9,axis=1);old=pd.read_csv(out/'effects.csv');oldboot=dict(np.load(out/'bootstrap.npz'));assert np.array_equal(boot[:,:45],oldboot['effects'][:,:45]);point=np.r_[old.effect_pp[:45]/100,delta.mean(0)];dev=abs(boot-point);crit9=float(np.quantile(dev[:,45:].max(1),.95))*100;crit54=float(np.quantile(dev.max(1),.95))*100
new=old.iloc[45:].copy();new['null_pct']=prob.mean(0)*100;new['effect_pp']=delta.mean(0)*100;new['lower_pp']=new.effect_pp-crit9;new['upper_pp']=new.effect_pp+crit9;new['joint_lower_pp']=new.effect_pp-crit54;new['joint_upper_pp']=new.effect_pp+crit54;new.to_csv(out/'geo_local_effects.csv',index=False);np.savez_compressed(out/'geo_local_bootstrap.npz',effects=boot,den=den);(out/'geo_local_summary.json').write_text(json.dumps(dict(critical9=crit9,critical54=crit54,all_capture_checks=True,max_rhat=max(x['rhat'] for x in diag),min_ess=min(x['ess'] for x in diag),gate=all(x['rhat']<1.01 and x['ess']>=400 for x in diag)),indent=2));print(new.to_string(index=False),flush=True)
