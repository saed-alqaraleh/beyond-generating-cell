import zipfile,json,pandas as pd,numpy as np
import argparse, hashlib
from pathlib import Path
parser=argparse.ArgumentParser(description='Validate and analyze BGC query-level audit archive')
parser.add_argument('archive', type=Path)
p=parser.parse_args().archive
print('Input ZIP SHA-256:', hashlib.sha256(p.read_bytes()).hexdigest())
with zipfile.ZipFile(p) as z:
 assert z.testzip() is None
 ss=json.loads(z.read('summary.json')); dfs=[]
 for s in ss:
  scene=s['scene']; d=pd.read_csv(z.open(f'scene_{scene}_query_audit.csv'),dtype={'scene':str,'cell_id':str}); assert s==json.loads(z.read(f'scene_{scene}_summary.json'))
  assert len(d)==s['queries'] and d.query_index.tolist()==list(range(len(d))) and d.scene.eq(scene).all() and d.cell_id.notna().all() and not d.isna().any().any()
  assert all(d[k].sum()==v for k,v in s['counts'].items()); assert (d.n_hints==6).all() and (d.n_matched+d.n_unmatched==6).all()
  for v in ['unmatched','matched_color_mismatch','matched_direction_mismatch']: assert (d['n_'+v]>0).sum()==s['queries_with_'+v]
  dfs.append(d)
d=pd.concat(dfs,ignore_index=True); d['U']=d.n_unmatched.gt(0);d['C']=d.n_matched_color_mismatch.gt(0);d['D']=d.n_matched_direction_mismatch.gt(0);d['any']=d[['U','C','D']].any(axis=1);d['lostcolor']=d.pose3d_no_color_exist-d.pose3d_color_exist
variants=['pose2d','pose3d','pose3d_range','grid16_2d','grid31_2d'];
for v in variants:
 for c in ['color','no_color']:
  for m in ['exist','injective']: assert d[f'{v}_{c}_{m}'].isin([0,1]).all()
  assert (d[f'{v}_{c}_injective']<=d[f'{v}_{c}_exist']).all()
 for m in ['exist','injective']: assert (d[f'{v}_color_{m}']<=d[f'{v}_no_color_{m}']).all()
for c in ['color','no_color']:
 for m in ['exist','injective']:
  assert (d[f'pose3d_range_{c}_{m}']<=d[f'pose3d_{c}_{m}']).all()
  assert (d[f'grid16_2d_{c}_{m}']<=d[f'grid31_2d_{c}_{m}']).all()
# If all matched hints retained attributes at true pose, distinct assignment exists, except if reused original object ids; test.
print('ALL CHECKS PASS',len(d),d.groupby('scene').cell_id.nunique().to_dict());
for label,x in [('all',d),('heldout',d[d.scene!='0000']),('train',d[d.scene=='0000'])]:
 print('\n',label,len(x));print('sums',x.iloc[:,3:16].sum().to_dict()); print('affected',x[['U','C','D','any']].sum().to_dict()); print('overlap',x.groupby(['U','C','D']).size().to_dict()); print('any vs color',pd.crosstab(x['any'],x.pose3d_color_exist).to_dict());
 print('outcomes by flags',x.groupby(['U','C','D']).agg(n=('scene','size'),full=('pose3d_color_exist','sum'),no_color=('pose3d_no_color_exist','sum'),lostcolor=('lostcolor','sum')).to_string());
 for flag in ['U','C','D','any']:
  print(flag,x.groupby(flag).agg(n=('scene','size'),full=('pose3d_color_exist','sum'),no_color=('pose3d_no_color_exist','sum'),lostcolor=('lostcolor','sum')).to_string())
 print('pose/grid pairs')
 for c in ['color','no_color']:
  for a,b in [('pose2d','pose3d'),('grid16_2d','grid31_2d'),('pose3d','pose3d_range'),('pose3d','grid31_2d')]:
   aa=x[f'{a}_{c}_exist'];bb=x[f'{b}_{c}_exist'];print(c,a,b,'00,01,10,11',[( (aa==i)&(bb==j)).sum() for i,j in [(0,0),(0,1),(1,0),(1,1)]])
  print('injective',[(v,int((x[f'{v}_{c}_exist']-x[f'{v}_{c}_injective']).sum())) for v in variants]);
 print('3d rates',x[[f'{v}_{c}_{m}' for v in variants for c in ['color','no_color'] for m in ['exist','injective']]].sum().to_dict());
 print('clean bad',len(x[(~x['any']) & (x.pose3d_color_exist==0)]),'clean not injective',len(x[(~x['any']) & (x.pose3d_color_injective==0)]))
 print('n duplicate excess triples',x.duplicate_hint_triples.sum(),'queries',x.duplicate_hint_triples.gt(0).sum());
 print('scene',x.groupby('scene').agg(n=('scene','size'),any=('any','sum'),loss=('lostcolor','sum'),pose3d_color=('pose3d_color_exist','sum'),pose3d_no_color=('pose3d_no_color_exist','sum')).to_string())

# Exploratory cluster bootstrap: stratified by scene and resampling designated cells, retaining all queries in cluster.
from collections import defaultdict
metrics={'any':d['any'].astype(int),'appearance_only':(d.C&~d.U&~d.D).astype(int),'appearance_loss':d.lostcolor,'geometry_gain_color':d.pose3d_color_exist-d.pose2d_color_exist,'geometry_gain_no_color':d.pose3d_no_color_exist-d.pose2d_no_color_exist,'grid_gain_color':d.grid31_2d_color_exist-d.grid16_2d_color_exist,'grid_gain_no_color':d.grid31_2d_no_color_exist-d.grid16_2d_no_color_exist,'appearance_only_loss':d.lostcolor*(d.C&~d.U&~d.D).astype(int)}
a=pd.DataFrame(metrics);a['scene']=d.scene;a['cell_id']=d.cell_id;a['n']=1
rng=np.random.default_rng(20261210)
for name,xx in [('all',a),('heldout',a[a.scene!='0000']),('0000',a[a.scene=='0000'])]:
 cols=list(metrics)+['n']; point=xx[cols].sum().to_numpy(); B=np.zeros((10000,len(cols)),dtype=np.int64)
 for s,g in xx.groupby('scene'):
  v=g.groupby('cell_id')[cols].sum().to_numpy(); n=len(v)
  for start in range(0,10000,100):
   w=rng.multinomial(n,np.full(n,1/n),size=100); B[start:start+100]+=w@v
 print(name, 'clusters',xx.groupby(['scene','cell_id']).ngroups)
 for j,c in enumerate(cols[:-1]):
  denom=point[-1]; bdenom=B[:,-1]
  if c=='appearance_only_loss': denom=point[cols.index('appearance_loss')];bdenom=B[:,cols.index('appearance_loss')]
  print(c,round(100*point[j]/denom,3),np.round(100*np.quantile(B[:,j]/bdenom,[.025,.975]),3))
