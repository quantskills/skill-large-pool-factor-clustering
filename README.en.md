# Large-Pool Factor Clustering

[Simplified Chinese](README.md) | English

`skill-large-pool-factor-clustering` is a Train-only governance and batch-clustering entrypoint for larger factor universes. It freezes a manifest, audits panel or precomputed-curve coverage, requires explicit exclusion authorization, performs a declared-memory preflight, and writes each method/K result to an auditable layout.

## Scope

- Use for batch redundancy control, resource assessment, and method comparison across hundreds of candidates.
- This is an orchestration and governance layer; it does not make hierarchical, spectral, or medoid algorithms fully streaming.
- Never silently sample factors, truncate dates, exclude failures, or substitute methods to fit resources.
- Valid/OOS cannot influence preprocessing, budget bypass, method selection, tuning, or representatives.

## Pipeline

```mermaid
flowchart LR
 A[Frozen manifest] --> B{Source}
 B -->|panel| C[Mature returns and daily curves]
 B -->|curves| D[Read IC / spread curves]
 C --> E[Coverage and missingness audit]
 D --> E
 E --> F{Rejected factors}
 F -->|Not authorized| G[Write audits and fail]
 F -->|Authorized or none| H[Explicit methods + memory preflight]
 H --> I[Fit each method and K]
 I --> J[Real representatives]
 J --> K[method/k_K outputs and receipts]
```

## Source contracts

`--curves` accepts long-form `date`, `factor`, `ic`, `layer_spread`, and optional `layer_N`. `--panel` accepts `date`, `ticker`, every manifest factor column, `forward_return`, and `return_end_date`.

Panel returns are eligible only when:

```text
formation_date < return_end_date <= train_end
```

Each date/factor uses finite signal-return pairs for Pearson IC. Stable signal order creates ten equal-count return layers and top-minus-bottom spread. Raw panel values are never imputed. A JSON manifest is mandatory in both modes.

## Audit and exclusion authorization

The runtime records manifest order, daily stocks, finite signals, mature returns, usable pairs, date coverage, missing fractions, imputation counts, high-missing flags, and rejection reasons. Curve imputation requires `--impute-missing`. Any failed manifest factor stops the run and writes audit tables unless `--allow-exclusions` is explicit.

## Declared methods

The caller must repeat `--method` or explicitly use `--all-methods`.

| Method | Geometry | Main bound |
|---|---|---|
| Average-linkage | Mean correlation distance | Dense pairwise |
| Complete-linkage | Maximum correlation distance | Dense pairwise |
| Ward | Standardized Euclidean curves | Quadratic hierarchy |
| Spectral | RBF affinity | Distance, affinity, eigensolve |
| Greedy K-Medoids | Real medoids on correlation distance | Dense pairwise |

All methods are never launched implicitly.

## Resource preflight

Required `--memory-budget-mib` gates fitting:

```text
pairwise_bytes = 8 * N^2
estimated_minimum_bytes
  = curve_array_bytes + multiplier(method) * pairwise_bytes
```

Multipliers are 2 for Average/Complete/K-Medoids, 1 for Ward, and 3 for Spectral. `resource_preflight.json` records counts, byte estimates, budget, and pass/fail before fitting. The estimate covers major NumPy arrays, not Python/SciPy/BLAS overhead or peak RSS.

## Representatives, parameters, and outputs

Each successful method/K returns original factors using 80% robust Train quality plus 20% geometry-specific centrality; greedy K-Medoids retains actual BUILD medoids. Synthetic centers are not downstream factors.

Key parameters are source mode, manifest, method or all-methods, K, memory budget, exclusion authorization, imputation policy, high-missing threshold, minimum cross-section, spectral gamma, seed, and Train bounds.

Output layout:

```text
output/
├── resource_preflight.json
└── <method>/k_<K>/
    ├── ranked_factor_set.json
    ├── cluster_assignments.csv
    ├── factor_curve_audit.csv
    ├── method_metadata.json
    ├── audit_receipt.json
    └── method-specific arrays
```

Panel mode additionally preserves daily cross-section and factor coverage audits.

## Failure policy and limitations

Missing or inconsistent manifests, duplicate keys, invalid horizons, no mature returns, unauthorized exclusions, absent method selection, invalid/insufficient budget, invalid clustering parameters, and unsafe output directories are hard failures. Curves require `O(NT)`; several methods require `O(N²)`. The resource gate is a reproducible lower-bound estimate, not an OS-level guarantee.

See [algorithm details](references/algorithm.md).

## Research disclosure

Use public, user-provided, or authorized data and record provenance. Persist universe, time semantics, return horizon, exclusions, methods, K values, budget, seed, preprocessing, assumptions, limitations, and hashes. Outputs are for research and education only.

## Runnable implementation

```bash
python -m pip install -r requirements.txt
python scripts/run_large_pool.py \
  --curves /path/to/train_curves.parquet \
  --manifest /path/to/factors.json \
  --method average_linkage \
  --method greedy_kmedoids \
  --n-clusters 20 \
  --memory-budget-mib 2048 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31
python -m pytest -q
```

## Entrypoints and status

- `SKILL.md`: canonical instructions and QuantSkills frontmatter.
- `references/algorithm.md`: sources, exclusions, resource equations, and boundaries.
- `references/protocol.md`: temporal, input-audit, and output contract.
- Catalog `02.factor-selection`; workflow `factor-screening`; validation `runnable`; license `GPL-3.0-only`.

