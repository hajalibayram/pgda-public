# PGDA - Pivot-Point Group Disaggregation

This repository contains a PGDA implementation for exact-cardinality load-profile
group disaggregation.

## Project layout

- `pgda/` - PGDA models, selector, pipeline, and I/O helpers
- `scripts/` - evaluation and plotting scripts
- `data/toy_profiles/` - synthetic candidate profile database (fake data only)
- `data/toy_aggregates/` - synthetic aggregate bundle + ground truth (fake data only)
- `pgda_toy_tutorial.ipynb` - end-to-end tutorial notebook using the toy dataset

## Quick start

Run the PGDA smoke example:

```bash
./.venv/bin/python main.py
```

Run tests:

```bash
./.venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

## PGDA scripts

Core PGDA evaluation:

```bash
./.venv/bin/python scripts/evaluate_pgda.py \
  --mode simulate \
  --aggregate-dir data/toy_aggregates \
  --source-dir data/toy_profiles \
  --signal-mode total \
  --max-groups 4 \
  --output-dir outputs/pgda_comparison
```

Batch experiments across seeds/dates:

```bash
./.venv/bin/python scripts/run_evaluate_pgda_batch.py \
  --experiment-name toy_tutorial_batch \
  --dates 2024-01-01 \
  --runs 10 \
  --seed-start 1 \
  --output-root outputs/pgda_batch \
  -- --mode simulate --aggregate-dir data/toy_aggregates --source-dir data/toy_profiles --signal-mode total
```

Batch summary boxplots/tables:

```bash
./.venv/bin/python scripts/plot_pgda_batch_boxplots.py \
  --batch-dir outputs/pgda_batch/toy_tutorial_batch
```

Best/mean/worst qualitative cases (target vs PGDA, residual, ACF/PACF, top-member contribution):

```bash
./.venv/bin/python scripts/plot_pgda_qualitative_cases.py \
  --batch-csvs outputs/pgda_batch/toy_tutorial_batch/batch_boxplots/batch_group_metrics_raw.csv \
  --output-dir docs/figures/qualitative_cases_toy \
  --aggregate-dir data/toy_aggregates \
  --source-dir data/toy_profiles \
  --signal-mode total
```

Randomness sweep:

```bash
./.venv/bin/python scripts/run_pgda_randomness_sweep.py \
  --study-name toy_tutorial_sweep \
  --dates 2024-01-01 \
  --levels 10,50,90 \
  --runs 5 \
  --output-root outputs/pgda_randomness \
  -- --mode simulate --aggregate-dir data/toy_aggregates --source-dir data/toy_profiles --signal-mode total
```

Randomness sweep plots:

```bash
./.venv/bin/python scripts/plot_pgda_sweep_boxplots.py \
  --sweep-dir outputs/pgda_randomness/toy_tutorial_sweep
```

## Toy dataset

The toy dataset is fully synthetic and does not contain private or real customer
data. It only imitates plausible daily load-shape patterns for demonstration.

Use the tutorial notebook at repository root:

- `pgda_toy_tutorial.ipynb`
