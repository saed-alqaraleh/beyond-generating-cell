# Beyond the Designated Cell
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25097897.svg)](https://doi.org/10.5281/zenodo.25097897)

**Representation-Aware Evaluation for Text-to-Point-Cloud Localization**

Research software for the evaluation of text-to-point-cloud retrieval. The framework distinguishes recovery of a benchmark-designated cell from satisfaction of explicit spatial constraints, characterizes representation disagreement, and evaluates frozen rankings against structurally and geographically matched reference sets.

## Research components

| Component | Implementation | Evaluation scope |
|---|---|---|
| Representation audit | `bgc_independent_source_audit.py` | KITTI360Pose, 18,200 descriptions |
| Compatibility enumeration | `candidate_validation/` | 11,505 held-out queries, 4,308 cells, ten conditions |
| Matched-reference analysis | `bgc_revised_matched_null.py`, `bgc_followup/` | Five geometries and a geographic reference; three models |
| Point-cloud diagnostics | `bgc_followup/validate_cases.py` | 24 fixed cases |
| External replication | `toronto/` | Toronto, 2,087 descriptions; designated-cell support |
| Numerical replay | `replay_v2.py` | 6,000 retained graphs, 10,000 joint bootstrap replicates, 54 contrasts |

## Installation and verification

Python 3.13.5 was used for the frozen statistical replay. A CPU is sufficient. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replay.txt
python scripts/check_aggregates.py
```

The aggregate check verifies reported arithmetic and consistency with the saved replay report. It does not replay graphs. For the complete statistical replay, extract the associated numerical evidence archive into a separate directory and run:

```bash
python replay_v2.py --root /path/to/evidence
```

The replay verifies the compatibility matrices, ranking alignment, retained reference graphs, matching constraints, query-level hit counts and simultaneous confidence intervals. It requires neither raw point clouds nor neural inference. It does not regenerate compatibility sets, resample new graphs, or establish global graph-space mixing.

## Reproduce the experiments

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dataset acquisition, raw-data entry points, and statistical execution. See [ENVIRONMENT.md](ENVIRONMENT.md) for dependencies and [LICENSE_SCOPE.md](LICENSE_SCOPE.md) for licence boundaries. The numerical evidence is distributed separately from software in accordance with upstream access and redistribution terms.

## Results

`results/authoritative_54_effects.csv` contains the five structural matched-reference families and the refined geographic matched-reference family. All 54 retrospective simultaneous intervals exclude zero; the minimum joint lower bound is 3.835 percentage points. The Toronto replication evaluates designated-cell support, not full-candidate or matched-reference transfer. Compatible-cell retrieval is distinct from metric-space localization accuracy.

## Citation and upstream resources

Citation information is provided in [CITATION.cff](CITATION.cff). This software uses benchmark data and frozen outputs associated with [Text2Pos](https://github.com/mako443/Text2Pos-CVPR2022), [Text2Loc](https://github.com/Yan-Xia/Text2Loc), and [Text2Loc++](https://github.com/anslt/Text2LocPP). Original point clouds and model weights are not redistributed in this software repository.

## License

Author-developed software is provided under the [MIT License](LICENSE). Third-party resources and benchmark-derived evidence retain their applicable terms.
