# Adult Census Income: a reproducible ML pipeline (AISE Homework 4)

Feature engineering, model selection and experiment tracking on the UCI Adult dataset, following CRISP-DM.

## Reproduce
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.get_data   # downloads UCI Adult and checks SHA-256 hashes
python -m src.eda        # EDA summary -> results/eda_summary.json, figures/eda_*.png
python -m src.train      # 7 experiments -> results/, figures/model_*.png, models/
```
Runtime: about 1 minute on a laptop. All randomness is seeded (`SEED = 42`), so the numbers are identical on re-runs
with the pinned package versions.

## Layout
| Path | What it is |
|---|---|
| `src/data.py` | Loads raw files; `data_version()` = hash of the raw data |
| `src/features.py` | Feature engineering pipelines (`basic`, `engineered`): the Feature Documentation Table in code |
| `src/train.py` | CV tuning, test evaluation, figures, fairness check, model + metadata export |
| `src/tracking.py` | Experiment logger: one JSON line per run in `results/experiments.jsonl` |
| `results/` | Metrics, experiment log, EDA summary, permutation importance, fairness by sex |
| `figures/` | EDA and model figures used in the report |

## Results (test set, threshold 0.5)
See `results/experiments_table.md`. Best model: histogram gradient boosting (EXP-05), ROC-AUC 0.928, F1 0.710.

## Data
Becker, B., & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
(CC BY 4.0). Raw files are not committed; `src/get_data.py` fetches them.

## AI-use declaration
Parts of this code and documentation were drafted with Anthropic's Claude (Claude Code, December 2026) and then
reviewed by the author, in line with VILNIUS TECH Rector's order 10.8-742 on the use of AI tools.
