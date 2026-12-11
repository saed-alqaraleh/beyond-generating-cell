from pathlib import Path
import csv,json,math
r=Path(__file__).resolve().parent.parent/'results'
a=list(csv.DictReader((r/'authoritative_54_effects.csv').open()))
assert len(a)==54 and len({(x['config'],x['comparison']) for x in a})==54
for x in a:
    assert math.isclose(float(x['compatible_pct'])-float(x['null_pct']),float(x['effect_pp']),abs_tol=1e-9)
    assert float(x['joint_lower_pp'])>0
q=json.loads((r/'replay_v2_report.json').read_text())
assert q['status']=='PASS' and q['graphs_checked']==6000 and q['bootstrap_replicates']==10000
assert math.isclose(min(float(x['joint_lower_pp']) for x in a),q['minimum_joint_lower_pp'],abs_tol=1e-9)
print('PASS: aggregate arithmetic and consistency with the saved replay report (not a graph replay).')
