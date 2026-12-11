#!/usr/bin/env python3
"""Replay frozen 54-contrast evidence from frozen compatibility and ranking records."""
import argparse,io,json,zipfile,hashlib
from pathlib import Path
import numpy as np,pandas as pd

def eq(a,b,label):
    if not np.array_equal(a,b): raise ValueError(label)
def hits(a):return np.stack([a[:,:,:k].any(2) for k in (1,5,10)],axis=2).reshape(len(a),9).astype(np.uint8)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);root=ap.parse_args().root;stat=root/'bgc_followup'
    with zipfile.ZipFile(root/'BGC_Full_Candidate_Validation_Results.zip') as z:
        assert z.testzip() is None;m=dict(np.load(io.BytesIO(z.read('compatibility.npz')),allow_pickle=False));q=pd.read_csv(z.open('per_query.csv'))
    with np.load(root/'full_frozen_rankings.npz',allow_pickle=False) as z:r=dict(z)
    qid=m['query_ids'];ids=m['candidate_ids'];n,c=len(qid),len(ids);idx={x:i for i,x in enumerate(ids)};src=np.array([idx[x] for x in m['designated_ids']],np.int32);top=r['top10'];sc=r['query_scene'];cs=np.array([int(x) for x in m['candidate_scenes']]);sg=np.searchsorted(np.unique(cs),cs).astype(np.uint8)
    assert (n,c)==(11505,4308) and len(set(qid))==n and len(idx)==c;eq(qid,r['query_id'],'queries');eq(ids,r['candidate_id'],'candidates');eq(src,r['source_idx'],'source');eq(qid,q.query_id,'CSV queries');eq(m['designated_ids'],q.designated_id,'CSV sources');eq(sc,np.array([int(x) for x in m['query_scenes']]),'scene');eq(cs[src],sc,'source scene');assert top.shape==(n,3,10) and np.all((top>=0)&(top<c)) and np.all(np.diff(np.sort(top,axis=2),axis=2)>0)
    print('model order',r['model'],flush=True)
    cf=root/'candidate_cells.jsonl.bin';assert hashlib.sha256(cf.read_bytes()).hexdigest()=='a8788a63fe8c159ceaee6d3829a349a89936e976d54eb7debeadfb10dc242614';cd=pd.read_json(cf,lines=True,dtype=False);eq(cd.cell_id,ids,'coordinate order');assert np.allclose(cd.cell_size,30);xy=np.stack(cd.bbox_w)[:,:2]+15;geo=np.empty((n,c),np.uint8)
    for i in range(0,n,128):
        d=xy[src[i:i+128],None,:]-xy[None,:,:];dist=np.hypot(d[:,:,0],d[:,:,1]);over=(abs(d[:,:,0])<30-1e-8)&(abs(d[:,:,1])<30-1e-8);geo[i:i+128]=sg[None,:]*6+np.where(sc[i:i+128,None]==cs,np.where(over,0,np.select([dist<60,dist<150,dist<500],[1,2,3],default=4)),5)
    configs=['p16','p31','p61','v16z5','v31z9'];mat={};results={};masks=[];full=np.zeros((n,54));ref=pd.concat([pd.read_csv(stat/'effects.csv').iloc[:45],pd.read_csv(stat/'geo_local_effects.csv')],ignore_index=True);sh=hits(top==src[:,None,None]);print('Input identity PASS',flush=True)
    for k in configs:
        v=np.unpackbits(m[k+'_color'],axis=1,count=n).T.copy();nc=np.unpackbits(m[k+'_no_color'],axis=1,count=n).T;assert not np.any(v>nc);mat[k]=v
        for suffix,b in [('color',v),('no_color',nc)]:eq(b.sum(1),q[k+'_'+suffix+'_cardinality'],'cardinality');eq(b[np.arange(n),src],q[k+'_'+suffix+'_support'],'support')
    for lo,hi in [('p16','p31'),('p31','p61'),('v16z5','v31z9')]:assert not np.any(mat[lo]>mat[hi])
    for j,k in enumerate(configs+['geo_p61']):
        ig=k=='geo_p61';v=mat['p61' if ig else k];mask=v.sum(1)>1;masks.append(mask);b=v[mask];s=src[mask];t=top[mask];nn=len(s);g=geo[mask] if ig else np.broadcast_to(sg,(nn,c));rr,cc=np.nonzero(b);sel=cc!=s[rr];rr=rr[sel];cc=cc[sel];gg=g[rr,cc];order=np.argsort(gg,kind='stable');rr=rr[order];cc=cc[order];gg=gg[order];G=18 if ig else 3;E=len(cc);deg=np.bincount(gg.astype(np.int64)*c+cc,minlength=G*c);pin=b[np.arange(nn),s].astype(bool);ph=(t==s[:,None,None])&pin[:,None,None];obs=hits(b[np.arange(nn)[:,None,None],t]);count=np.zeros((nn,9),np.int32);adj=np.zeros_like(b)
        with np.load(stat/(k+'_prepared.npz'),allow_pickle=False) as pp:
            for key,val in [('query_ids',qid[mask]),('src',s),('top10',t),('edge_rows',rr),('original_edge_cols',cc),('edge_strata',gg),('observed',obs)]:eq(pp[key],val,k+' '+key)
        for ch in range(4):
            path=(root/'results'/f'chain_{ch}.npz') if k=='p61' else stat/f'{"geo_local" if ig else k}_{ch}.npz'
            with np.load(path,allow_pickle=False) as z:
                cap=z['edge_cols'];assert cap.shape==(250,E);ct=np.zeros_like(count);trace=[];overlap=[]
                for co in cap:
                    assert np.all((co>=0)&(co<c)) and not np.any(co==s[rr]);eq(g[rr,co],gg,'row strata');eq(np.bincount(gg.astype(np.int64)*c+co,minlength=G*c),deg,'column strata');assert np.unique(rr.astype(np.int64)*c+co).size==E;adj[rr,co]=1;hh=hits(adj[np.arange(nn)[:,None,None],t]|ph);ct+=hh;trace.append(hh.sum(0));overlap.append(b[rr,co].sum());adj[rr,co]=0
                eq(ct,z['counts'],'null counts');eq(trace,z['traces'],'traces');eq(overlap,z['overlap'],'overlap');count+=ct
        prob=count/1000;delta=obs-prob;full[mask,9*j:9*j+9]=delta;rows=ref.iloc[9*j:9*j+9];assert np.allclose(rows.source_pct,100*sh[mask].mean(0)) and np.allclose(rows.compatible_pct,100*obs.mean(0)) and np.allclose(rows.null_pct,100*prob.mean(0)) and np.allclose(rows.effect_pp,100*delta.mean(0));results[k]={'n':nn,'free_edges':E,'graphs_checked':1000,'effects_pp':(100*delta.mean(0)).tolist()};print(k,'PASS 1000 graphs',flush=True)
    masks=np.stack(masks,1);union=masks.any(1);common=masks[:,:5].all(1);B=10000;rng=np.random.default_rng(2026121100);boot=np.zeros((B,54));den=np.zeros((B,6));clusters=0
    for ss in np.unique(sc):
        ix=np.flatnonzero((sc==ss)&union);_,groups=np.unique(src[ix],return_inverse=True);ng=groups.max()+1;clusters+=ng;tot=np.stack([np.bincount(groups,weights=full[ix,i],minlength=ng) for i in range(54)],1);num=np.stack([np.bincount(groups,weights=masks[ix,i],minlength=ng) for i in range(6)],1)
        for start in range(0,B,100):
            d=rng.integers(ng,size=(min(100,B-start),ng));boot[start:start+len(d)]+=tot[d].sum(1);den[start:start+len(d)]+=num[d].sum(1)
    boot/=np.repeat(den,9,axis=1);point=np.concatenate([full[masks[:,j],j*9:j*9+9].mean(0) for j in range(6)]);crit=float(np.quantile(abs(boot-point).max(1),.95))*100
    with np.load(stat/'geo_local_bootstrap.npz',allow_pickle=False) as zz:eq(boot,zz['effects'],'bootstrap values');eq(den,zz['den'],'bootstrap denominators')
    low=100*point-crit;high=100*point+crit;assert np.allclose(low,ref.joint_lower_pp,atol=1e-10) and np.allclose(high,ref.joint_upper_pp,atol=1e-10) and (low>0).all();report={'status':'PASS','graphs_checked':6000,'bootstrap_replicates':B,'comparisons':54,'union_queries':int(union.sum()),'clusters':int(clusters),'common_queries':int(common.sum()),'joint_critical_pp':crit,'minimum_joint_lower_pp':float(low.min()),'configurations':results,'scope':'Frozen numerical replay; not raw cloud enumeration or proof of global graph-space mixing.'};(root/'replay_v2_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
