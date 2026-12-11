"""Validate case plan using actual hash-locked pose annotation records, not point clouds."""
import json,sys,argparse
from pathlib import Path
import numpy as np,pandas as pd
from bgc_independent_source_audit import load,sha,direction
from validate_cases import LOCKS
ap=argparse.ArgumentParser();ap.add_argument('--evidence',type=Path,required=True);ap.add_argument('--poses',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True);base=args.evidence;plan=json.loads((base/'bgc_followup/case_plan.json').read_text());cd=pd.read_json(base/'candidate_cells.jsonl.bin',lines=True,dtype=False).set_index('cell_id');rows=[];summary=[]
for scene in LOCKS:
 path=args.poses/f'2013_05_28_drive_{scene}_sync.pkl';assert sha(path)==LOCKS[scene][1];poses=load(path);mismatch=0;hints=0
 for p in poses:
  assert len(p.descriptions)==6
  for d in p.descriptions:hints+=1;mismatch+=int(str(direction(d.offset_closest))!=d.direction)
 assert mismatch==0
 for case in [c for c in plan['cases'] if c['scene']==scene]:
  p=poses[case['query_index']];assert str(p.cell_id)==case['designated_id'];bb=np.array(cd.loc[p.cell_id,'bbox_w']);q=np.array(p.pose);assert np.allclose(q,(np.array(p.pose_w)-bb[:3])/cd.loc[p.cell_id,'cell_size'],atol=1e-6);assert sum(not d.is_matched for d in p.descriptions)==case['expected_unmatched'];h=[dict(label=str(d.object_label),color=str(d.object_color_text),direction=str(d.direction),matched=bool(d.is_matched),original_instance_id=int(d.object_instance_id),stored_offset=np.asarray(d.offset_closest).tolist(),designated_object_id=int(d.object_id) if d.is_matched else None) for d in p.descriptions];assert len(h)==6
  alt=case['alternative_id'];dist=None;over=None
  if alt:
   diff=bb[:2]-np.array(cd.loc[alt,'bbox_w'])[:2];dist=float(np.linalg.norm(diff));over=bool(np.all(abs(diff)<30-1e-8));assert abs(dist-case['center_distance_m'])<1e-6
  rows.append(dict(case=case,hints=h,recorded_pose_world=np.asarray(p.pose_w).tolist(),designated_bbox_min_xy=bb[:2].tolist(),alternative_center_distance_m=dist,alternative_positive_area_overlap=over))
 summary.append(dict(scene=scene,queries=len(poses),hints=hints,direction_mismatches=mismatch,pose_sha256=sha(path)))
(out/'pose_case_records.json').write_text(json.dumps(rows,indent=2));(out/'pose_verification.json').write_text(json.dumps(dict(status='PASS',scenes=summary,cases_verified=len(rows),scope='actual pose annotations and canonical coordinates only; raw cell object points not available locally'),indent=2));print(json.dumps(summary,indent=2));print('case identities, stored hints, unmatched counts, coordinate transforms:',len(rows),'PASS')
