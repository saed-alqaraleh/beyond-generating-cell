# Point-cloud diagnostics

The fixed plan comprises 24 distinct KITTI360Pose descriptions: two seeded samples per scene (0003, 0005, 0009) and diagnostic category. The categories are color-only loss, unmatched references, overlapping retrieved alternatives, and nonoverlapping same-scene alternatives at least 60 m away. All selected cases are retained, including negative diagnostic outcomes.

The validation uses trusted upstream cell and pose files, verifies their fingerprints, reconstructs the six hints, and evaluates the finite-grid planar predicate and a stricter 3D alternative requiring six distinct object records and distances of at most 15 m. The diagnostic does not establish continuous feasibility or navigability. Run:

```bash
python bgc_followup/validate_cases.py --root /path/to/KITTI360Pose --plan /path/to/evidence/bgc_followup/case_plan.json --out /path/to/case_results
```

The `--scenes` option supports scene-by-scene execution.
