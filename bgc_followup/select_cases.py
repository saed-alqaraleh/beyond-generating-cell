"""Freeze diagnostic case identities before raw geometry inspection; no ranking changes."""
import io,zipfile,json,argparse
from pathlib import Path
import numpy as np,pandas as pd
ap=argparse.ArgumentParser();ap.add_argument("--evidence",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);args=ap.parse_args();p=args.evidence.resolve();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(p/'BGC_Full_Candidate_Validation_Results.zip') as z:a=dict(np.load(io.BytesIO(z.read('compatibility.npz')),allow_pickle=False))
with np.load(p/'full_frozen_rankings.npz',allow_pickle=False) as z:r=dict(z)
assert np.array_equal(a['query_ids'],r['query_id']) and np.array_equal(a['candidate_ids'],r['candidate_id'])
N=len(a['query_ids']);src=r['source_idx'];v=np.unpackbits(a['p61_color'],axis=1,count=N).T;vn=np.unpackbits(a['p61_no_color'],axis=1,count=N).T;sc=a['query_scenes'];cs=a['candidate_scenes'];top=r['top10'][:,2];cd=pd.read_json(p/'candidate_cells.jsonl.bin',lines=True,dtype=False);assert cd.cell_id.tolist()==a['candidate_ids'].tolist();xy=np.stack(cd.bbox_w)[:,:2]+15
rows=[];pop=[];rng=np.random.default_rng(2026121107)
with zipfile.ZipFile(p/'other_evidence/BGC_Independent_Audit_Results.zip') as z:
 for scene in ('0003','0005','0009'):
  ix=np.flatnonzero(sc==scene);d=pd.read_csv(z.open(f'scene_{scene}_query_audit.csv'));assert (scene+':'+d.query_index.astype(str)).tolist()==a['query_ids'][ix].tolist();assert d.cell_id.tolist()==a['designated_ids'][ix].tolist();source_has=v[ix,src[ix]].astype(bool);source_nocolor=vn[ix,src[ix]].astype(bool);diff=xy[top[ix]]-xy[src[ix],None];dist=np.linalg.norm(diff,axis=2);near=(abs(diff[:,:,0])<30-1e-8)&(abs(diff[:,:,1])<30-1e-8);same=cs[top[ix]]==scene;alt=(top[ix]!=src[ix,None])&v[ix[:,None],top[ix]].astype(bool)&same;categories={'color_only_loss':((d.n_matched_color_mismatch>0)&(d.n_unmatched==0)&(d.n_matched_direction_mismatch==0)).to_numpy()&~source_has&source_nocolor,'unmatched_reference':(d.n_unmatched>0).to_numpy()&~source_has,'retrieved_overlap_alternative':(~source_has)&(v[ix].sum(1)>1)&(alt&near).any(1),'retrieved_nonoverlap_60m_alternative':(~source_has)&(v[ix].sum(1)>1)&(alt&~near&(dist>=60)).any(1)}
  for category,eligible in categories.items():
   candidates=np.flatnonzero(eligible);pop.append(dict(scene=scene,category=category,eligible=len(candidates)));chosen=np.sort(rng.choice(candidates,min(2,len(candidates)),replace=False))
   for j in chosen:
    i=ix[j];rank=None;cand=None;dm=None
    if category.startswith('retrieved'):
     valid=alt[j]&(near[j] if 'overlap_alternative'==category.removeprefix('retrieved_') else (~near[j]&(dist[j]>=60)));k=int(np.flatnonzero(valid)[0]);rank=k+1;cand=str(a['candidate_ids'][top[i,k]]);dm=float(dist[j,k])
    rows.append(dict(case_id=f'{scene}_{category}_{j}',category=category,scene=scene,query_index=int(j),query_id=str(a['query_ids'][i]),designated_id=str(a['designated_ids'][i]),expected_source_color=int(source_has[j]),expected_source_no_color=int(source_nocolor[j]),expected_color_mismatches=int(d.n_matched_color_mismatch.iloc[j]),expected_unmatched=int(d.n_unmatched.iloc[j]),expected_direction_mismatches=int(d.n_matched_direction_mismatch.iloc[j]),alternative_id=cand,alternative_rank=rank,center_distance_m=dm))
(out/'case_plan.json').write_text(json.dumps({'seed':2026121107,'selection':'2 per scene and category, without replacement within category, no replacement of failed cases; alternatives are first qualifying Text2Loc++ top-ten retrieval','populations':pop,'cases':rows},indent=2));print(json.dumps(pop,indent=2));print('Selected',len(rows))
