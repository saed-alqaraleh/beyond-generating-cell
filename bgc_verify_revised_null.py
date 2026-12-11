"""Independently verify stored null graphs and all rank-hit counts; no MCMC required."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',required=True);p.add_argument('--write-report',action='store_true');a=p.parse_args();d=Path(a.results)
 with np.load(d/'prepared_inputs.npz',allow_pickle=False) as f:x={k:f[k] for k in f.files}
 v=np.unpackbits(x['valid_packed'],axis=1,count=len(x['candidate_ids'])).astype(bool);n,c=v.shape;src=x['src'];top=x['top10'];cs=x['candidate_scenes'];qs=x['query_scenes'];r=x['edge_rows'];orig=x['original_edge_cols'];starts=x['scene_starts'];support=x['support'];q=np.arange(n)
 assert np.array_equal(v.sum(1),x['V']);assert np.array_equal(v[q,src],support)
 assert len(np.unique(x['query_ids']))==n and len(np.unique(x['query_uids']))==n
 def score(h):return np.stack((h[:,:,0],h[:,:,:5].any(2),h.any(2)),axis=2).reshape(n,9)
 sh=score(top==src[:,None,None]);sem=score(v[q[:,None,None],top]);assert np.array_equal(sh,x['observed_source']);assert np.array_equal(sem,x['observed_compatible'])
 coldeg=v.sum(0);row_scene=np.stack([v[:,cs==s].sum(1) for s in np.unique(cs)],axis=1)
 # Reconstruct free edge inventory from observed graph, independent of saved lists.
 rr,cc=np.nonzero(v);f=cc!=src[rr];assert np.array_equal(np.sort(rr[f]*c+cc[f]),np.sort(r.astype(np.int64)*c+orig))
 total=np.zeros((n,9),np.int64);alltr=[];allov=[];checks=0;max_chain=0
 for chain in range(4):
  with np.load(d/f'chain_{chain}.npz',allow_pickle=False) as f:y={k:f[k] for k in f.files}
  z=np.zeros((n,9),np.int64);tr=[];ov=[];g=np.zeros((n,c),bool)
  for cols in y['edge_cols']:
   g.fill(False);g[r,cols]=True;g[q[support],src[support]]=True
   # Count sparse graph entries directly, including pinned entries.
   gr=np.r_[r,q[support]];gc=np.r_[cols,src[support]]
   assert len(np.unique(gr.astype(np.int64)*c+gc))==len(gr)
   assert np.array_equal(g[q,src],support) and not np.any(cols==src[r])
   assert np.array_equal(np.bincount(gc,minlength=c),coldeg)
   assert np.array_equal(np.stack([np.bincount(gr[cs[gc]==scene],minlength=n) for scene in np.unique(cs)],axis=1),row_scene)
   h=score(g[q[:,None,None],top]);z+=h;tr.append(h.sum(0));ov.append(int(v[r,cols].sum()));checks+=n
  assert np.array_equal(z,y['counts']);assert np.array_equal(tr,y['traces']);assert np.array_equal(ov,y['overlap']);total+=z;alltr.append(tr);allov.append(ov)
  print('Independent replay chain',chain,'PASS',flush=True)
 with np.load(d/'statistical_evidence.npz',allow_pickle=False) as f:s={k:f[k] for k in f.files}
 assert np.array_equal(s['chain_traces'],alltr);assert np.array_equal(s['chain_overlaps'],allov);prob=total/(len(alltr)*len(alltr[0]));assert np.array_equal(prob,s['null_probabilities']);delta=sem-prob
 # Independently regenerate synchronized bootstrap using original archived seed and grouping.
 rng=np.random.default_rng(20260901);B=10000;boot=np.zeros((B,9));den=np.zeros(B)
 for scene in sorted(set(qs.tolist())):
  ix=np.flatnonzero(qs==scene);groups=np.unique(src[ix]);inds=[ix[src[ix]==g] for g in groups];counts=np.array([len(i) for i in inds]);sums=np.array([delta[i].sum(0) for i in inds]);ng=len(groups)
  for start in range(0,B,100):
   end=min(B,start+100);draw=rng.integers(ng,size=(end-start,ng));boot[start:end]+=sums[draw].sum(1);den[start:end]+=counts[draw].sum(1)
 boot/=den[:,None];assert np.allclose(boot,s['bootstrap_effects'],rtol=0,atol=1e-12);point=delta.mean(0);crit=np.quantile(np.max(abs(boot-point),axis=1),.95)
 tbl=pd.read_csv(d/'matched_null_results.csv');assert np.allclose(tbl.null_pct,100*prob.mean(0));assert np.allclose(tbl.effect_pp,100*point);assert np.allclose(tbl.lower_pp,100*(point-crit));assert np.allclose(tbl.upper_pp,100*(point+crit))
 report={'status':'PASS','realizations':len(alltr)*len(alltr[0]),'query_realization_checks':checks,'source_membership_mismatches':0,'row_scene_degree_mismatches':0,'column_degree_mismatches':0,'cardinality_mismatches':0,'observed_hits_and_all_null_counts_reproduced':True,'bootstrap_replicates_reproduced':B,'simultaneous_critical_pp':float(100*crit),'all_nine_lower_bounds_positive':bool(np.all(point-crit>0))}
 print(json.dumps(report,indent=2),flush=True)
 if a.write_report:(d/'independent_verification.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
