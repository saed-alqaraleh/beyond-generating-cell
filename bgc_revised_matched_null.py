"""Independent matched-null replay, CPU. Requires numpy/pandas/numba/scipy."""
import argparse,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import rankdata,norm
names=[f'{m}@{k}' for m in ('Text2Pos','Text2Loc','Text2Loc++') for k in (1,5,10)]
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hits(b):return np.stack([b[:,:,:k].any(2) for k in (1,5,10)],axis=2).reshape(len(b),9).astype(np.uint8)
def load(full,rankings):
 with zipfile.ZipFile(full) as z:
  assert z.testzip() is None
  a=dict(np.load(io.BytesIO(z.read('compatibility.npz')),allow_pickle=False));q=pd.read_csv(z.open('per_query.csv'))
 with np.load(rankings,allow_pickle=False) as z:r=dict(z)
 n=len(a['query_ids']);ids=a['candidate_ids'];c=len(ids);idx={x:i for i,x in enumerate(ids)};assert (n,c)==(11505,4308) and len(idx)==c
 src=np.array([idx[x] for x in a['designated_ids']],np.int32)
 assert np.array_equal(q.query_id,a['query_ids']) and np.array_equal(q.designated_id,a['designated_ids'])
 assert np.array_equal(r['query_id'],a['query_ids']) and np.array_equal(r['candidate_id'],ids) and np.array_equal(r['source_idx'],src)
 assert len(np.unique(r['query_uid']))==n and r['text_sha256'].shape==(n,)
 top=r['top10'];assert top.shape==(n,3,10) and np.all((top>=0)&(top<c)) and np.all(np.diff(np.sort(top,axis=2),axis=2)>0)
 v=np.unpackbits(a['p61_color'],axis=1,count=n).T.copy();V=v.sum(1);support=v[np.arange(n),src].astype(bool)
 assert np.array_equal(V,q.p61_color_cardinality) and np.array_equal(support,q.p61_color_support) and (V>1).sum()==5525 and support.sum()==6068
 sc=np.array([int(x) for x in a['query_scenes']]);cs=np.array([int(x) for x in a['candidate_scenes']]);assert np.array_equal(sc,r['query_scene']) and np.array_equal(cs[src],sc)
 state=np.where(V==0,4,np.where(V==1,np.where(support,0,2),np.where(support,1,3)))
 return v,src,top,sc,cs,V,support,state,a['query_ids'],ids,r['query_uid']
@njit
def switch(adj,rows,cols,src,steps):
 acc=0;E=len(rows)
 if E<2:return 0
 for _ in range(steps):
  i=np.random.randint(E);j=np.random.randint(E);r,s=rows[i],rows[j];a,b=cols[i],cols[j]
  if r==s or a==b or b==src[r] or a==src[s] or adj[r,b] or adj[s,a]:continue
  adj[r,a]=0;adj[s,b]=0;adj[r,b]=1;adj[s,a]=1;cols[i]=b;cols[j]=a;acc+=1
 return acc
@njit
def run_chain(v,src,top,rows,cols,starts,seed,draws,burn_mult,thin_mult):
 np.random.seed(seed);adj=v.copy();cols=cols.copy();n=len(src);E=len(cols);prob=np.zeros((n,9),np.int32);traces=np.zeros((draws,9),np.int32);overlap=np.zeros(draws,np.int32);captures=np.empty((draws,E),np.int32);accept=np.zeros((2,3),np.int64);proposed=np.zeros((2,3),np.int64)
 for j in range(3):
  l,h=starts[j],starts[j+1];steps=max(10000,burn_mult*(h-l));proposed[0,j]=steps;accept[0,j]=switch(adj,rows[l:h],cols[l:h],src,steps)
 for t in range(draws):
  for j in range(3):
   l,h=starts[j],starts[j+1];steps=max(1000,thin_mult*(h-l));proposed[1,j]+=steps;accept[1,j]+=switch(adj,rows[l:h],cols[l:h],src,steps)
  for i in range(n):
   for m in range(3):
    first=11
    for k in range(10):
     if adj[i,top[i,m,k]]:first=k+1;break
    for k in range(3):
     K=1 if k==0 else (5 if k==1 else 10)
     if first<=K:prob[i,3*m+k]+=1;traces[t,3*m+k]+=1
  for i in range(E):
   if v[rows[i],cols[i]]:overlap[t]+=1
  captures[t]=cols
 return prob,traces,overlap,captures,accept,proposed

def audit_captures(cap,rows,starts,src,cs,orig_cols,c):
 target=np.bincount(orig_cols,minlength=c)
 for cols in cap:
  assert not np.any(cols==src[rows]);assert np.unique(rows.astype(np.int64)*c+cols).size==len(cols);assert np.array_equal(np.bincount(cols,minlength=c),target)
  for j,s in enumerate(np.unique(cs)):assert np.all(cs[cols[starts[j]:starts[j+1]]]==s)
def rhat(x):
 h=x.shape[1]//2;x=np.concatenate([x[:,:h],x[:,-h:]],axis=0)
 def calc(a):
  z=norm.ppf((rankdata(a.ravel()).reshape(a.shape)-.375)/(a.size+.25));W=z.var(1,ddof=1).mean();B=h*z.mean(1).var(ddof=1);return float(np.sqrt(((h-1)/h*W+B/h)/W)) if W>0 else 1.
 return max(calc(x),calc(abs(x-np.median(x))))
def ess(x):
 h=x.shape[1]//2;y=np.concatenate([x[:,:h],x[:,-h:]],axis=0).astype(float);m,n=y.shape;W=y.var(1,ddof=1).mean();var=(n-1)/n*W+y.mean(1).var(ddof=1)
 if var==0:return float(m*n)
 z=y-y.mean(1,keepdims=True);rho=[1.]+[1-(W-(z[:,:n-t]*z[:,t:]).sum(1).mean()/n)/var for t in range(1,n)];pairs=[]
 for i in range(0,len(rho)-1,2):
  p=rho[i]+rho[i+1]
  if p<0:break
  pairs.append(min(p,pairs[-1]) if pairs else p)
 return float(min(m*n,m*n/max(1.,-1+2*sum(pairs))))
def bootstrap(delta,src,sc,seed=20260901,B=10000):
 rng=np.random.default_rng(seed);b=np.zeros((B,9));denom=np.zeros(B)
 for s in np.unique(sc):
  ix=np.flatnonzero(sc==s);_,g=np.unique(src[ix],return_inverse=True);ng=g.max()+1;cnt=np.bincount(g);totals=np.stack([np.bincount(g,weights=delta[ix,j]) for j in range(9)],axis=1)
  for start in range(0,B,100):
   end=min(B,start+100);draw=rng.integers(ng,size=(end-start,ng));b[start:end]+=totals[draw].sum(1);denom[start:end]+=cnt[draw].sum(1)
 b/=denom[:,None];return b,float(np.quantile(np.max(abs(b-delta.mean(0)),axis=1),.95))
def main():
 p=argparse.ArgumentParser();p.add_argument('--full',required=True);p.add_argument('--rankings',required=True);p.add_argument('--out',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--draws',type=int,default=250);p.add_argument('--burn-mult',type=int,default=160);p.add_argument('--thin-mult',type=int,default=16);args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
 v,src,top,sc,cs,V,support,state,qids,ids,uids=load(args.full,args.rankings);sh=hits(top==src[:,None,None]);sem=hits(v[np.arange(len(v))[:,None,None],top]);cats=[]
 for s in range(5):
  mask=state==s
  for j,name in enumerate(names):cats.append(dict(state=s,n=int(mask.sum()),comparison=name,source_hits=int(sh[mask,j].sum()),compatible_hits=int(sem[mask,j].sum())))
 pd.DataFrame(cats).to_csv(out/'five_state_retrieval.csv',index=False)
 mask=V>1;v=v[mask].copy();src=src[mask];top=top[mask];sc=sc[mask];support=support[mask];sh=sh[mask];sem=sem[mask];n,c=v.shape
 r,co=np.nonzero(v);keep=co!=src[r];r=r[keep];co=co[keep];order=np.argsort(cs[co],kind='stable');rows=r[order].astype(np.int32);cols=co[order].astype(np.int32);starts=np.r_[0,np.cumsum([np.sum(cs[cols]==s) for s in np.unique(cs)])].astype(np.int32)
 print('Ambiguous cohort',n,'supported',support.sum(),'free edges by scene',np.diff(starts),'observed hits',sh.sum(0),sem.sum(0),flush=True);print('Source clusters',len(np.unique(src)),flush=True)
 np.savez_compressed(out/'prepared_inputs.npz',query_ids=qids[mask],query_uids=uids[mask],candidate_ids=ids,src=src,query_scenes=sc,candidate_scenes=cs,top10=top,V=V[mask],support=support,valid_packed=np.packbits(v,axis=1),observed_source=sh,observed_compatible=sem,edge_rows=rows,original_edge_cols=cols,scene_starts=starts)
 traces=[];overlaps=[];probs=[];accs=[]
 for chain in range(4):
  cp=out/f'chain_{chain}.npz'
  if args.resume and cp.exists():
   with np.load(cp,allow_pickle=False) as saved:prob,tr,ov,cap,acc,prop=[saved[k] for k in ('counts','traces','overlap','edge_cols','accepted','proposed')]
   assert cap.shape==(args.draws,len(cols)) and prob.shape==(n,9)
   assert np.array_equal(prop[0],np.maximum(10000,args.burn_mult*np.diff(starts))) and np.array_equal(prop[1],args.draws*np.maximum(1000,args.thin_mult*np.diff(starts)))
  else:prob,tr,ov,cap,acc,prop=run_chain(v,src,top,rows,cols,starts,20260905+chain,args.draws,args.burn_mult,args.thin_mult)
  audit_captures(cap,rows,starts,src,cs,cols,c)
  np.savez_compressed(out/f'chain_{chain}.npz',counts=prob,traces=tr,overlap=ov,edge_cols=cap,accepted=acc,proposed=prop);print('Chain',chain,'PASS all captured constraints; acceptance',acc.sum()/prop.sum(),flush=True);traces.append(tr);overlaps.append(ov);probs.append(prob);accs.append({'accepted':acc.tolist(),'proposed':prop.tolist()})
 traces=np.stack(traces);overlaps=np.stack(overlaps);prob=np.stack(probs).sum(0)/(4*args.draws);delta=sem-prob;boot,crit=bootstrap(delta,src,sc);diag=[]
 for j,name in enumerate(names+['free_edge_overlap']):
  x=traces[:,:,j] if j<9 else overlaps;e=ess(x);diag.append(dict(series=name,rhat=rhat(x),ess=e,mcse_pp=float(100*x.std(ddof=1)/n/np.sqrt(e)) if j<9 else None))
 effects=[]
 for j,name in enumerate(names):
  e=delta[:,j].mean();effects.append(dict(comparison=name,n=n,source_hits=int(sh[:,j].sum()),compatible_hits=int(sem[:,j].sum()),source_pct=100*sh[:,j].mean(),compatible_pct=100*sem[:,j].mean(),null_pct=100*prob[:,j].mean(),effect_pp=100*e,lower_pp=100*(e-crit),upper_pp=100*(e+crit)))
 pd.DataFrame(effects).to_csv(out/'matched_null_results.csv',index=False);pd.DataFrame(diag).to_csv(out/'chain_diagnostics.csv',index=False);np.savez_compressed(out/'statistical_evidence.npz',null_probabilities=prob,bootstrap_effects=boot,chain_traces=traces,chain_overlaps=overlaps)
 summary=dict(protocol='p61_color, V>1, post-sensitivity reference; independent fixed-proposal switch implementation',input_sha256={k:sha(getattr(args,k)) for k in ['full','rankings']},script_sha256=sha(__file__),n=n,free_edges=len(rows),chains=4,draws_per_chain=args.draws,burn_multiplier=args.burn_mult,thin_multiplier=args.thin_mult,chain_seeds=[20260905+i for i in range(4)],bootstrap_seed=20260901,bootstrap_replicates=10000,cluster_count=len(np.unique(src)),simultaneous_critical_pp=100*crit,all_capture_invariants_pass=True,chain_acceptance=accs,effects=effects,diagnostics=diag)
 (out/'summary.json').write_text(json.dumps(summary,indent=2));print(pd.DataFrame(effects).to_string(index=False));print(pd.DataFrame(diag).to_string(index=False));print('Critical pp',100*crit,flush=True)
if __name__=='__main__':main()
