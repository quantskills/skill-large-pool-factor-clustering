# Protocol

## Temporal boundary

- Declare non-overlapping Train, Valid, and OOS or holdout ranges before computation.
- Estimate preprocessing, structure, parameters, representatives, and model state only from the ranges allowed by the declared workflow.
- Freeze the selection or model decision before sealed OOS or holdout access.

## Input audit

- Validate schema, primary keys, factor identifiers, date ordering, universe membership, finite values, and duplicate handling.
- Record the complete candidate manifest and SHA256 receipts before any filtering.
- Reject ambiguous time semantics rather than guessing whether a timestamp is an observation, availability, signal, or execution time.

## Method receipt

- Require explicit methods or `--all-methods`, a declared memory budget, and a passing pre-fit major-array estimate.
- Require explicit `--allow-exclusions` for audited factor exclusions; never downsample, truncate, or substitute methods silently.
- Preserve the resource-preflight hash and write successful outputs to a `<method>/k_<n>/` layout.
- Persist every resolved parameter, seed, software version, warning, failure, and deterministic tie-break.

## Output audit

- Emit the registered `ranked-factor-set` profile in a `quantskills-envelope` version `1.0.0`.
- Preserve local diagnostic artifacts needed to reproduce candidate outcomes and verify counts.
- Every candidate must have an explicit selected, excluded, outlier, or failed outcome where applicable.
- Hash the resolved configuration, main assignments or predictions, and final output envelope.

## Runnable evidence

The current `validation_level: runnable` requires install instructions, minimum dependencies, CLI help, synthetic input, pytest coverage, Profile validation, Registry `enforce` validation, and passing CI. Promotion to `verified` additionally requires attributable real-data evidence, independent no-lookahead review, research results, and documented limitations.

## Runnable contract

- Native local inputs are accepted through the documented CLI; the catalog interface is therefore `hybrid`.
- The primary structured output is `ranked_factor_set.json` using QuantSkills Envelope/Profile version 1.0.0.
- Method-specific CSV, JSON and NPY artifacts are audit evidence and do not replace the ranked-factor-set output.
- Run the synthetic fixture and pytest suite before release.
