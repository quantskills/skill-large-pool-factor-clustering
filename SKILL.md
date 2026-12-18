---
name: skill-large-pool-factor-clustering
description: Run resource-aware, train-only factor clustering with explicit missingness and scalability audits for
  large candidate pools. Use when an agent needs to cluster a factor pool too large for an unbounded dense workflow.
  Do not silently downsample candidates, truncate dates, or replace the declared method to make a run fit available
  resources.
quantSkills:
  schema_version: 2.0.0
  organization: quantskills
  organization_url: https://github.com/quantskills
  repository: skill-large-pool-factor-clustering
  repository_url: https://github.com/quantskills/skill-large-pool-factor-clustering
  project_type: skill
  license: GPL-3.0-only
  maintainer: X-Tech-group
  collection: factor-research
  catalog:
    category: '02'
    subcategory: 02.factor-selection
  workflow:
    primary_stage: factor-screening
    workflow_stages:
    - factor-screening
    - evaluation
  tags:
  - factor-selection
  - large-pool
  - clustering
  - audit
  requires: []
  summary_zh: 适用于 732/733 等大规模候选池的训练期聚类去冗余技能。
  summary_en: Train-only clustering and representative selection for large factor pools.
  status: active
  validation_level: runnable
  maintainer_type: community
  platforms:
  - cursor
  - claude-code
  - codex
  - hermes
  - openclaw
  interface:
    mode: hybrid
    envelope:
      name: quantskills-envelope
      version: 1.0.0
    inputs: []
    outputs:
    - profile: ranked-factor-set
      version: 1.0.0
    adapters: []
---
# Large-Pool Factor Clustering

Run resource-aware, train-only factor clustering with explicit missingness and scalability audits for large candidate pools.

## Use This Skill When

- Use when an agent needs to cluster a factor pool too large for an unbounded dense workflow.
- Do not silently downsample candidates, truncate dates, or replace the declared method to make a run fit available resources.
- Treat all outputs as quantitative research artifacts, not investment advice or production approval.

## Inputs

- Exactly one source: a long-form factor-curve CSV/Parquet via `--curves`, or a stock panel via `--panel`.
- A required JSON manifest. Panel mode also requires `date`, `ticker`, `forward_return`, and `return_end_date`.
- Explicit Train boundaries, method selection, cluster counts, exclusion policy, memory budget, seed, and an empty output directory.

Read `references/protocol.md` before preparing inputs or interpreting outputs. Read
`references/algorithm.md` before approving exclusions, interpreting panel curves, or setting a resource budget.

## Method Decisions

- Require explicit `--method` values or `--all-methods`; never launch all dense methods implicitly.
- Run a conservative major-array preflight against required `--memory-budget-mib` before fitting.
- Require explicit `--allow-exclusions` for audited factor exclusions; outputs use `<method>/k_<n>/`.

## Workflow

1. Validate the factor panel, candidate manifest, keys, finite values, and non-overlapping time boundaries.
2. Freeze candidate identifiers, parameters, preprocessing, seed, and failure policy before computation.
3. Fit preprocessing, similarities, distances, embeddings, or graphs on Train only.
4. Run the declared method and record convergence, outliers, exclusions, and assignments.
5. Select real candidate representatives with a deterministic score and tie-break.
6. Freeze the ranked factor set before any OOS access.
7. Use Valid only for a predeclared comparison; keep OOS diagnostic and non-confirmatory.

## Output Contract

- Emit a QuantSkills `quantskills-envelope` with profile `ranked-factor-set` version `1.0.0`.
- Preserve a resolved configuration, candidate outcomes, method diagnostics, date boundaries, seed, and input/output SHA256 receipts.
- Never silently drop failed factors, non-finite distances, outliers, disconnected nodes, or non-converged runs.

## Research Invariants

- Train may determine preprocessing, structure, clustering, and representatives.
- Valid may be used only by a comparison or selection rule declared before it is read.
- OOS data must not influence construction, tuning, selection, stopping, or method choice.
- Every selected representative must be a traceable member of the original candidate pool.
- Record data provenance, assumptions, limitations, and all deviations from the declared protocol.

## Research Disclosure

- Data source: use only public data, user-provided local data, or material the user has the right to use; record provenance.
- Assumptions: document time semantics, universe construction, factor direction, missing-value handling, and label availability.
- Parameters: persist every threshold, seed, split boundary, preprocessing option, and method setting.
- Limitations: disclose sample dependence, instability, approximation, missingness, and any untested operating regime.
- Risk boundary: outputs are research evidence only and are not investment advice, promised returns, or production approval.

## Runnable Implementation

Install dependencies with `python -m pip install -r requirements.txt` and run:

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

The CLI writes `ranked_factor_set.json` using the registered `ranked-factor-set` 1.0.0 profile together with method-specific audit artifacts. Generate synthetic smoke inputs from `examples/` and run `python -m pytest -q` before release.

## Optional qsh-form

```json qsh-form
{"version": 1, "task": {"placeholder": "Describe the Large-Pool Factor Clustering research task and attach the required local inputs", "required": true}, "fields": [], "prompt_template": "Handle this task: {{task}}. Attachments: {{#attachments}}"}
```

## References

- `references/algorithm.md`: source modes, exclusions, memory preflight, method bounds, and implementation map.
- `references/protocol.md`: input, temporal, output, and validation contract.
- `references/source_boundary.md`: source, licensing, privacy, and research boundaries.
