"""Frozen Toronto replication of the designated-cell audit. No model inference.
Only run on the known, hash-verified official dataset pickles.
"""
import argparse, csv, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import scipy
import audit_core as a

EXPECTED={"poses":"bc3509b8148b2ad672d62b098d851cb7703c45a09fb11a6b42b6cd24a3182b51", "cells":"c9a6e27b3cc273463886cd7f95c0365b752c0fce73a5b75b7302e1dd72631b78"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--self-test',action='store_true');p.add_argument('--poses-only',type=Path)
    args=p.parse_args();a.self_test()
    if args.self_test:return
    qp=args.poses_only or args.root/'poses'/'toronto.pkl'
    if a.sha(qp)!=EXPECTED['poses']:raise ValueError('Pose SHA-256 mismatch')
    poses=a.load(qp); assert len(poses)==2087
    hints=[d for q in poses for d in q.descriptions];assert len(hints)==12522 and all(len(q.descriptions)==6 for q in poses)
    pre=dict(queries=len(poses),hints=len(hints),distinct_designated_cells=len(set(q.cell_id for q in poses)),unmatched_hints=sum(not d.is_matched for d in hints),unmatched_queries=sum(any(not d.is_matched for d in q.descriptions) for q in poses),stored_direction_mismatches=sum(a.direction(d.offset_closest)!=d.direction for d in hints),stored_color_mismatches=sum(str(a.NAMES[np.argmin(np.linalg.norm(np.asarray(d.object_color_rgb)-a.PALETTE,axis=1))])!=d.object_color_text for d in hints),matched_offset_direction_changes=sum(a.direction(d.best_offset_closest)!=d.direction for d in hints if d.is_matched),poses_sha256=EXPECTED['poses'])
    pre={k:int(v) if isinstance(v,np.integer) else v for k,v in pre.items()}; print(json.dumps(pre,indent=2),flush=True)
    if args.poses_only:return
    cp=args.root/'cells'/'toronto.pkl'
    if a.sha(cp)!=EXPECTED['cells']:raise ValueError('Cell SHA-256 mismatch')
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    env=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),input_sha256=EXPECTED,script_sha256=a.sha(Path(__file__)),core_sha256=a.sha(Path(a.__file__)),grids=[16,31,61],planned_scope='complete Toronto designated-cell replication; not an external matched-null experiment')
    (out/'manifest.json').write_text(json.dumps(env,indent=2));(out/'annotation_preflight.json').write_text(json.dumps(pre,indent=2))
    result=a.run_scene(args.root,'toronto',out,[16,31,61]);assert result['cells']==685
    rows=list(csv.DictReader((out/'scene_toronto_query_audit.csv').open())); assert len(rows)==2087
    assert [int(r['query_index']) for r in rows]==list(range(2087))
    assert all(r['cell_id']==q.cell_id for r,q in zip(rows,poses))
    combos={}
    for r in rows:
        flag=''.join(c for c,k in [('U','n_unmatched'),('C','n_matched_color_mismatch'),('D','n_matched_direction_mismatch')] if int(r[k])) or 'none'
        combos[flag]=combos.get(flag,0)+1
    results={'preflight':pre,'core':result,'disagreement_categories':combos,'paired':{}}
    for v in ['pose2d','pose3d','pose3d_range','grid16_2d','grid31_2d','grid61_2d']:
        for mode in ['exist','injective']:
            nc=np.array([int(r[v+'_no_color_'+mode]) for r in rows],bool);cc=np.array([int(r[v+'_color_'+mode]) for r in rows],bool)
            assert not (cc&~nc).any()
            loss=nc&~cc;co=np.array([int(r['n_matched_color_mismatch'])>0 and int(r['n_unmatched'])==0 and int(r['n_matched_direction_mismatch'])==0 for r in rows],bool)
            results['paired'][v+'_'+mode]={'no_color':int(nc.sum()),'color':int(cc.sum()),'loss':int(loss.sum()),'loss_pp':float(loss.mean()*100),'loss_color_only':int((loss&co).sum())}
    for color in ['color','no_color']:
        for mode in ['exist','injective']:
            for low,hi in [(16,31),(31,61)]:
                assert all(int(r[f'grid{low}_2d_{color}_{mode}'])<=int(r[f'grid{hi}_2d_{color}_{mode}']) for r in rows)
    (out/'summary.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
