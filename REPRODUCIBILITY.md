# Reproducibility guide

## Frozen numerical verification

Run `python replay_v2.py --root /path/to/evidence` after installing `requirements-replay.txt`. The associated evidence archive includes compatibility matrices, aligned rankings, all retained reference graphs and bootstrap arrays. Use `python scripts/check_aggregates.py` for the lightweight check and `python bgc_query_level_analysis.py /path/to/evidence/other_evidence/BGC_Independent_Audit_Results.zip` for the representation-audit table replay.

## Upstream data

Obtain the KITTI360Pose and Toronto processed point-cloud data from the upstream [Text2Pos](https://github.com/mako443/Text2Pos-CVPR2022) and [Text2Loc++](https://github.com/anslt/Text2LocPP) distributions under their respective terms. Each raw-data root contains `cells/` and `poses/` with the corresponding benchmark pickle files. Only trusted upstream pickle files should be loaded. Dataset fingerprints are recorded in the numerical evidence. No raw dataset or pretrained weights are included.

```bash
python -m pip install -r requirements-experiments.txt
python bgc_independent_source_audit.py --root /path/to/KITTI360Pose --out /path/to/audit
python candidate_validation/bgc_candidate_validation.py --root /path/to/KITTI360Pose --out /path/to/compatibility --mode full --chunk-size 8
python toronto/replicate_toronto.py --root /path/to/Toronto --out /path/to/toronto_audit
python bgc_followup/validate_cases.py --root /path/to/KITTI360Pose --plan /path/to/evidence/bgc_followup/case_plan.json --out /path/to/cases
```

To independently verify the Toronto audit tables and pose annotations (requires the authorized original Toronto pose pickle):

```bash
python bgc_verify_toronto.py --results /path/to/evidence/other_evidence/BGC_Toronto_External_Results.zip --poses /path/to/Toronto/poses/toronto.pkl --out /path/to/toronto_verification.json
```

## Statistical generation

The portable input adapter reads the verified aligned frozen rankings instead of the original inference bundles. The refined-planar sampler can be rerun using:

```bash
python bgc_revised_matched_null.py --full /path/to/evidence/BGC_Full_Candidate_Validation_Results.zip --rankings /path/to/evidence/full_frozen_rankings.npz --out /path/to/p61_run
```

The follow-up driver reuses the archived P61 reference captures, generates the remaining structural and initial geographic captures, and computes the corresponding bootstrap. The refined geographic driver then applies the local/global proposal mixture. These commands require an empty output directory for the first driver and a C++17 compiler:

```bash
python bgc_followup/run.py --evidence /path/to/evidence --out /path/to/new_run
python bgc_followup/rerun_geo.py --evidence /path/to/evidence --out /path/to/new_run
```

The original and refined geographic diagnostic results are distinguished in the evidence documentation. The numerical replay, not rerunning stochastic generation, is the reference verification of the reported contrasts. See `bgc_followup/PROTOCOL.md` and `bgc_followup/GEO_AMENDMENT.md` for the experimental design. The distribution source hashes and original execution hashes are distinguished in `provenance/source_distribution.json`.
