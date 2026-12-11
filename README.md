# Priced Fairness — reproducibility package

Code, processed user-level splits and per-run manifests for the manuscript

> **Priced Fairness: Budget-Derived Influence Prices and the Limits of Re-weighting in User-Level Differentially Private LoRA**

Shangqing Cai, Hebi Polytechnic.

## Contents

| Path | What it contains |
|---|---|
| `src/tierdp/` | Per-user accounting (Poisson-sampled Gaussian RDP, PLD cross-check), allocation and pricing, the DP-LoRA mechanism, data loading |
| `scripts/` | Experiment runners and analyses for E0–E7 and the paper figures |
| `tests/` | 111 unit tests for accounting, allocation and the mechanism |
| `data/processed/graded/` | Blog Authorship: four separation levels, 100 accounts each (50 per group), 80/10/10 within-account split |
| `data/processed/graded_enron/` | Enron: four separation levels, 100 senders each, at most 300 emails per sender |
| `data/processed/` | Default 100-account split and the domain (arts/technology) split |
| `results/e3/` | One JSON manifest per trained arm: configuration, per-user validation losses, accounting, timings, peak memory |
| `results/e4/` | Threshold summaries, rank ablation, seed robustness, Enron summary |
| `results/audit/` | Privacy audit: mechanism checks, canary and MIA results, noise-dose arms, untrained baseline |
| `docs/` | Experiment reports (E3–E6), theory notes, research plan |

The **raw corpora are not redistributed**. Both are public:

- **Blog Authorship Corpus** (Schler et al., 2006): place the XML distribution at `data/raw/blogs.zip`, then run `scripts/prepare_data.py`.
- **Enron Email Dataset** (Klimt and Yang, 2004): download the three parquet files of the public Hugging Face dataset `corbt/enron-emails` into `data/raw/enron/`, then run `scripts/prepare_enron.py --write`.

## Environment

Python 3.12, a CUDA GPU (16 GB was sufficient), and the dependencies in `pyproject.toml`:

```bash
python -m venv .venv
.venv/Scripts/pip install -e .
```

The experiments were run with PyTorch `2.13.0+cu126`, `transformers`, `peft`, `dp-accounting`, `scikit-learn`, `pandas`, `pyarrow`, `matplotlib`, `pytest`. Models are downloaded once and can then be used offline (`HF_HUB_OFFLINE=1`).

## Reproduction

All commands are run from the repository root.

| Step | Command | Approx. time |
|---|---|---|
| Unit tests | `pytest tests -q` | < 1 min |
| E0 accounting report | `python scripts/e0_accounting_report.py` | 1 min |
| E1 toy model | `python scripts/e1_toy.py` | 2 min |
| M2 smoke test | `python scripts/m2_smoke.py` | 5 min |
| Graded data | `python scripts/prepare_graded.py` | 1 min |
| Graded scan, seed 0 | `python scripts/run_graded.py --all` | 40 min |
| Noiseless arms | `python scripts/run_noiseless.py 0 300 900 1800` | 30 min |
| Graded scan, seed 1 | `python scripts/run_graded.py --all --seed 1` | 40 min |
| Seed analysis | `python scripts/e4_seed_analyze.py` | < 1 min |
| Enron data | `python scripts/prepare_enron.py --write` | 5 min |
| Enron scan | `python scripts/run_enron.py --all` | 70 min |
| Enron analysis | `python scripts/e4_enron_analyze.py` | < 1 min |
| Pythia (C=8, C=4) | `python scripts/run_model2.py` then `python scripts/run_model2_c4.py` | 50 min |
| Rank ablation | `python scripts/run_rank.py` | 60 min |
| Audit, mechanism | `python scripts/audit.py --mechanism` | 1 min |
| Audit, training arms | `python scripts/audit.py --train --dose` | 20 min |
| Audit, baseline + analysis | `python scripts/audit_null.py` then `python scripts/audit_analyze.py` | 3 min |
| Paper figures | `python scripts/paper_price_figure.py`, `python scripts/audit_figure.py`, `python scripts/e4_analyze2.py` | 2 min |

Timings are for one RTX 4080 SUPER. Each 1200-step arm takes about 5 minutes.

## Expected key results

| Quantity | Value |
|---|---|
| Price of parity, predicted vs measured | 2.046 vs 2.046 |
| Blog: noiseless gain (four levels) | 0.0060 – 0.0230 nats |
| Blog: DP net effect (seed 0) | −0.0074 to −0.0095 |
| Blog: pooled net effect (two seeds) | −0.0083 to −0.0102 |
| Enron: noiseless gain | 0.114 – 0.161 nats |
| Enron: DP net effect | −0.0247 to −0.0291 |
| Audit: canary exposure, DP vs no-DP | −0.05 vs +3.94 nats |
| Audit: per-account MIA AUC | 0.511 (DP), 0.629 (no DP), 0.504 (untrained) |

## Notes

- All seeds, hyperparameters and budgets are stored in each manifest under `config`.
- Per-user validation losses in the manifests are internal evaluation artifacts; they are not part of any published adapter.
- Reruns are deterministic in the seed but not bit-identical across GPU models and library versions; small differences in the third decimal of the losses are expected.

## License

No license has been chosen yet. Add one before making the repository public.
