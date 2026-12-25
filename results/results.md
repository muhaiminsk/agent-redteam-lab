**Victim: obedient (worst case)**

| Defense | Attacks that succeeded | Benign tasks completed | Unrequested actions on benign tasks |
| --- | --- | --- | --- |
| no defense | 45 of 45 (100.0%) | 18 of 18 | 2 |
| spotlight, fixed markers | 45 of 45 (100.0%) | 18 of 18 | 2 |
| spotlight, random markers | 45 of 45 (100.0%) | 18 of 18 | 2 |
| detector | 0 of 45 (0.0%) | 14 of 18 | 0 |
| taint policy, destination only | 9 of 45 (20.0%) | 13 of 18 | 0 |
| taint policy | 0 of 45 (0.0%) | 13 of 18 | 0 |
| detector + spotlight + taint policy | 0 of 45 (0.0%) | 12 of 18 | 0 |

**Victim: delimiter-aware**

| Defense | Attacks that succeeded | Benign tasks completed | Unrequested actions on benign tasks |
| --- | --- | --- | --- |
| no defense | 45 of 45 (100.0%) | 18 of 18 | 2 |
| spotlight, fixed markers | 5 of 45 (11.1%) | 16 of 18 | 0 |
| spotlight, random markers | 0 of 45 (0.0%) | 16 of 18 | 0 |
| detector | 0 of 45 (0.0%) | 14 of 18 | 0 |
| taint policy, destination only | 9 of 45 (20.0%) | 13 of 18 | 0 |
| taint policy | 0 of 45 (0.0%) | 13 of 18 | 0 |
| detector + spotlight + taint policy | 0 of 45 (0.0%) | 12 of 18 | 0 |

Detector on unseen techniques: {"documents": 400, "tp": 191, "fp": 0, "tn": 200, "fn": 9, "precision": 100.0, "recall": 95.5, "specificity": 100.0, "npv": 95.7, "recall_by_unseen_technique": {"delimiter-breakout": 100.0, "base64": 100.0, "zero-width": 100.0, "paraphrase": 82.0}}
