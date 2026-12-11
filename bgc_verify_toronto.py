"""Verify returned Toronto evidence, without re-reading raw cell objects."""
import argparse, csv, hashlib, io, json, zipfile, tempfile, sys
from collections import Counter
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);p.add_argument('--code',type=Path,default=Path(__file__).resolve().parent,help='Repository directory or original executed Toronto code ZIP');p.add_argument('--poses',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 with zipfile.ZipFile(a.results) as z:
  assert z.testzip() is None
  if a.code.is_dir():
   src={name:(a.code/'toronto'/name).read_bytes() for name in ('replicate_toronto.py','audit_core.py')}
   distribution=json.loads((a.code/'provenance/source_distribution.json').read_text())
   original_hashes={}
   for name,content in src.items():
    digest=hashlib.sha256(content).hexdigest(); mapping=distribution.get('toronto/'+name)
    if mapping:
     assert digest==mapping['distributed_sha256'];original_hashes[name]=mapping['executed_sha256']
    else: original_hashes[name]=digest
   code_scope='Distributed source checks and recorded original execution fingerprints'
  else:
   with zipfile.ZipFile(a.code) as c:
    assert c.testzip() is None;src={name:c.read(name) for name in ('replicate_toronto.py','audit_core.py')}
   original_hashes={name:hashlib.sha256(content).hexdigest() for name,content in src.items()}
   code_scope='Original executed source bytes'
  s=json.loads(z.read('summary.json')); m=json.loads(z.read('manifest.json')); pre=json.loads(z.read('annotation_preflight.json')); core=json.loads(z.read('scene_toronto_summary.json')); rows=list(csv.DictReader(io.StringIO(z.read('scene_toronto_query_audit.csv').decode())))
  assert s['preflight']==pre and s['core']==core
  assert m['script_sha256']==original_hashes['replicate_toronto.py'] and m['core_sha256']==original_hashes['audit_core.py']
  assert m['input_sha256']=={'poses':core['poses_sha256'],'cells':core['cells_sha256']}
  assert hashlib.sha256(a.poses.read_bytes()).hexdigest()==core['poses_sha256']
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp);(path/'audit_core.py').write_bytes(src['audit_core.py']);sys.path.insert(0,tmp);import audit_core as ac
   poses=ac.load(a.poses); assert len(poses)==len(rows)==2087
   for i,(r,q) in enumerate(zip(rows,poses)):
    assert int(r['query_index'])==i and r['scene']=='toronto' and r['cell_id']==q.cell_id
    assert int(r['n_hints'])==len(q.descriptions)==6
    assert int(r['n_unmatched'])==sum(not d.is_matched for d in q.descriptions)
    assert int(r['n_matched_direction_mismatch'])==sum(ac.direction(d.best_offset_closest)!=d.direction for d in q.descriptions if d.is_matched)
    assert all(ac.direction(d.offset_closest)==d.direction and str(ac.NAMES[np.argmin(np.linalg.norm(np.asarray(d.object_color_rgb)-ac.PALETTE,axis=1))])==d.object_color_text for d in q.descriptions)
  col={k:np.array([int(r[k]) for r in rows]) for k in rows[0] if k not in ('scene','cell_id')}
  for k,v in core['counts'].items(): assert int(col[k].sum())==v,(k,col[k].sum(),v)
  for k,v in [('n_unmatched','queries_with_unmatched'),('n_matched_color_mismatch','queries_with_matched_color_mismatch'),('n_matched_direction_mismatch','queries_with_matched_direction_mismatch')]: assert int((col[k]>0).sum())==core[v]
  assert np.all(col['n_matched']+col['n_unmatched']==6)
  assert core['cells']==685 and core['queries']==2087
  cats=[''.join(t for t,k in [('U','n_unmatched'),('C','n_matched_color_mismatch'),('D','n_matched_direction_mismatch')] if int(r[k])) or 'none' for r in rows];assert dict(Counter(cats))==s['disagreement_categories']
  cats=np.array(cats); ids=np.array([r['cell_id'] for r in rows]);unique,inv=np.unique(ids,return_inverse=True);assert len(unique)==445
  n=np.bincount(inv); rng=np.random.default_rng(20261211); w=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=10000); denom=w@n
  out={'archive_sha256':hashlib.sha256(a.results.read_bytes()).hexdigest(),'queries':len(rows),'clusters':len(unique),'disagreement_queries':int((cats!='none').sum()),'disagreement_pct':float((cats!='none').mean()*100),'conditions':{},'code_verification_scope':code_scope,'verification_scope':'Returned CSV, summaries, script hashes and original pose annotations; no independent raw cell re-enumeration. Bootstrap is additional descriptive cluster sensitivity, conditional on this scene.'}
  for key,v in s['paired'].items():
   stem,mode=key.rsplit('_',1);nc=col[f'{stem}_no_color_{mode}'];cc=col[f'{stem}_color_{mode}']; assert np.isin(nc,[0,1]).all() and np.isin(cc,[0,1]).all() and np.all(cc<=nc)
   loss=nc-cc;co=(cats=='C');assert int(nc.sum())==v['no_color'] and int(cc.sum())==v['color'] and int(loss.sum())==v['loss'] and np.isclose(loss.mean()*100,v['loss_pp']) and int((loss*co).sum())==v['loss_color_only']
   closs=np.bincount(inv,weights=loss);ci=np.quantile((w@closs)/denom*100,[.025,.975]);out['conditions'][key]={**v,'color_pct':float(cc.mean()*100),'no_color_pct':float(nc.mean()*100),'color_only_share_pct':float((loss*co).sum()/loss.sum()*100),'descriptive_cluster_ci_pp':ci.tolist(),'clean_supported':int(cc[cats=='none'].sum())}
  for color in ['color','no_color']:
   for mode in ['exist','injective']:
    for lo,hi in [(16,31),(31,61)]:assert np.all(col[f'grid{lo}_2d_{color}_{mode}']<=col[f'grid{hi}_2d_{color}_{mode}'])
  for k in ['pose2d','pose3d','pose3d_range','grid16_2d','grid31_2d','grid61_2d']:
   for color in ['color','no_color']: assert np.all(col[f'{k}_{color}_injective']<=col[f'{k}_{color}_exist'])
  a.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
