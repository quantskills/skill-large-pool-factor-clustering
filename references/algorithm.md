# Large-pool factor-clustering algorithm

## 1. Frozen universe and source modes

A JSON manifest is mandatory and defines the candidate universe before computation. Exactly one source is accepted:

- `--curves`: long-form Train curves with `date`, `factor`, `ic`, `layer_spread`, and optional `layer_N`;
- `--panel`: stock-level `date`, `ticker`, manifest factor columns, `forward_return`, and `return_end_date`.

Panel returns are usable only when `formation_date < return_end_date <= train_end`. Each date/factor curve uses finite signal-return pairs, Pearson IC, ten stable signal-sorted return layers, and top-minus-bottom spread. Raw panel values are never imputed.

## 2. Missingness and exclusion authorization

The runtime records panel coverage, finite stocks, usable pairs, curve coverage, missing fraction, imputed values, and every rejection reason. Curve imputation is disabled unless `--impute-missing` is explicit. If any manifest factor fails the Train audit, the run stops and writes audit tables unless `--allow-exclusions` was explicitly supplied.

No method may silently downsample factors, truncate dates, substitute another algorithm, or relax the declared Train range to fit resources.

## 3. Explicit method and resource preflight

The caller must provide one or more `--method` values or explicitly choose `--all-methods`. Available methods are Average-linkage, Complete-linkage, Ward, Spectral, and greedy K-Medoids.

For `N` usable factors, the major dense pairwise estimate is:

```text
pairwise_bytes = 8 * N^2
estimated_minimum_bytes(method)
  = curve_array_bytes + multiplier(method) * pairwise_bytes
```

The conservative multipliers are 2 for Average/Complete/K-Medoids, 1 for Ward, and 3 for Spectral. The estimate covers principal NumPy arrays, not Python, SciPy, BLAS, allocator overhead, or peak process RSS. A run is rejected before fitting when the estimate exceeds required `--memory-budget-mib`.

## 4. Outputs and layout

`resource_preflight.json` is written at the output root. Each successful method and K writes to:

```text
<output>/<method>/k_<K>/
```

Each directory contains a `ranked_factor_set.json`, assignments, method arrays, metadata, factor audit, source-mode audits, and SHA256 receipts. Runtime metadata records preprocessing seconds, fit seconds, curve bytes, pairwise bytes, multiplier, estimate, budget, and single-thread numerical-library policy.

## 5. Method boundaries

This Skill is an audited orchestration layer, not a claim that all included methods are streaming. Several methods remain quadratic in factor count, and the full Train curve array remains in memory. The preflight is a reproducible lower-bound gate rather than an operating-system memory guarantee.

## 6. Implementation map

| File | Responsibility |
|---|---|
| `scripts/run_large_pool.py` | Source, method, budget, and authorization CLI |
| `scripts/panel_methods.py` | Panel curves, audits, preflight, batch layout |
| `scripts/hierarchical_methods.py` | Declared clustering methods |
| `scripts/curve_runtime.py` | Curve audit, representatives, standard outputs |
| `tests/test_smoke.py` | Determinism, budget gate, explicit selection |
