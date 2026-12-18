# Scripts

Install dependencies with `python -m pip install -r requirements.txt`. Run `run_large_pool.py` from the repository root:

```bash
python scripts/run_large_pool.py \
  --curves /path/to/train_curves.parquet \
  --manifest /path/to/factors.json \
  --method average_linkage \
  --n-clusters 20 \
  --memory-budget-mib 2048 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31
```

The command writes `resource_preflight.json` at the output root, then uses a `<method>/k_<n>/` layout for ranked sets, assignments, arrays and receipts. Factor, daily missingness and exclusion audits remain explicit. The estimate covers major arrays, not peak process RSS. Outputs belong outside the repository or under an ignored directory.
