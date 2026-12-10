# Gradient Boosting Regression

## Purpose

Regularized gradient boosting for dense numeric scalar regression. The model
uses fixed boosting rounds, depth-wise regression trees, native rounded gains,
and an immutable serving forest. It is an algorithm-local trainer and does not
claim upstream parity.

## Scope

Profiles A (native `f64`), B (checked A-to-`f32` serving) and C (strict `f32`)
are implemented. Classification, histograms, categorical or missing-value
routing, sampling, early stopping, exact-winner selection, device placement,
checkpointing, warm starts, and incremental learning are deferred.

## Ownership and state

The fitted model is immutable. Prediction needs no mutable model state; the
`StateModel` state is the most recent prediction. The caller owns the selected
row list and installs a candidate explicitly at its own boundary. A failed fit
or conversion drops only the candidate; the previously active model remains
usable.

## Input and admission

The caller supplies `Vector64`/`Vector` rows, a target slice, selected row
positions, and a spec. Fitting uses the complete selected set with no sampling.
The frozen admission order is shape, empty selection, caller row budget,
feature metadata, one index/width traversal, workspace/capacity, duplicate
diagnostics, non-finite values, target envelope, spec, then work preflight.
The first applicable typed failure wins before tree construction.

## Learning rule

The initial score is the checked compensated mean target:
`F0 = mean_T(y)`. The current gradient is `g = F - y`; the fitted tree partitions
on `g`, and each leaf stores a shrunk delta. For a leaf with gradient sum `G`,
row count `H`, L2 penalty `lambda`, and learning rate `eta`:

```text
term_X = G_X² / (H_X + lambda)                 // per parent/child side
net    = 0.5 * ((term_L + term_R) - term_P) - gamma
w      = -G / (H + lambda)
delta  = eta * w
```

`eta` is applied only to the leaf delta. It is never applied to `F0`, `g`, the
gain, `lambda`, or `gamma`, and never twice. Fixed rounds and depth/leaf limits
define the model; there is no early stopping or validation-based pruning.

**Least-subnormal `lambda` limitation.** Native `fl(H + lambda)` can round back
to `H` when `lambda` is the least subnormal. Production uses that native
denominator and native tie order; the independent exact oracle records the
discrepancy. This is an accepted P0 limitation, not a production correction.

## Split search and gain

Eligible rows are partitioned deterministically. For each node and feature, the
implementation gathers and stably sorts `(value, slot)` pairs in ascending
`(value, source row)` order, then evaluates prefix/suffix gradients in that
order. The left route uses `feature <= threshold`. Native rounded Profile A/C
gains are the delivered scorer; exact-winner selection is deferred. Ties use
the first feature order and the `<=` rule; no epsilon tie is introduced.

## Profiles

| Profile | Fit | Serving | Notes |
|---|---|---|---|
| A | `fit_f64` | `GradientBoosting64::predict` | native `f64` |
| B | `fit_f64` | `GradientBoosting64::to_serving_f32` | checked `f32` candidate |
| C | `fit_f32` | `GradientBoosting::predict` | strict `f32` |

Profile B narrows the initial score, every split threshold, and every leaf
delta with checked `f32` overflow and nonzero-to-zero underflow rejection. The
`2^40` score envelope applies to `F0` and deltas, not to thresholds: a valid
threshold `2^41` is accepted. B preserves tree topology and ordering but does
not promise identical serving routes or cross-profile equality.

## Serving and prediction

Traversal reuses the decision-tree `x <= threshold` rule and accumulates round
deltas in ascending round order without reassociation or FMA. Profile A checks
`|score| <= 2^400`; Profiles B/C check `|score| <= 2^40` after `F0` and after
each round addition. A violation returns
`ServingEnvelopeExceeded { profile, field, round, value }`. Scalar prediction is
the reference. `predict_batch` is ordered and all-or-nothing: the effective cap
is `min(caller_cap, model.max_predictions)`, an oversize request fails before
output allocation, and the first row failure returns no partial vector.

## Validation and artifact

The SXGB v1 artifact is little-endian and carries a trailing SHA-256 identifier
over the documented domain and preceding bytes. Export and import are
all-or-nothing. Import precedence is limits, header/counts/topology, `F0`, all
round leaf deltas, then thresholds; trailing bytes are checked during layout
scanning and the checksum last. A candidate is returned only after the complete
validation. Profile B/C restore reads the stored `f32` bits directly and does
not reconstruct an A value. The runnable regression example exercises data, fit,
artifact validation, and prediction.

## Failure and recovery

Fit, conversion, artifact import, and serving failures are typed. A failed fit
returns no candidate and leaves the active model unchanged. A failed B
conversion leaves the A source and the active serving model unchanged. Batch
prediction reports the first row failure with `evaluated_rows` and exposes no
later partial result. No silent clamp, fallback, or partial prefix is published.

## Budgets and resources

Work, workspace, retained bytes, total nodes, and prediction caps are declared
caller budgets. `DEFAULT_MAX_ROWS` (`2^20`) is the default row budget; `MAX_ROWS`
remains a deprecated alias. Defaults are conservative, and caller values above
the former hard ceilings are admitted (not rejected or clamped) for rows,
workspace, work, total nodes, and retained bytes, then enforced at their runtime
phases (`RowCapExceeded`, `Capacity`, `WorkBudgetExceeded`, node/retained caps).
`max_features` (`512`) and the artifact import/decoder caps remain hard,
including `MAX_DECODER_SCRATCH_BYTES`. Zero `max_work` is valid and fails at the
first work debit with `WorkBudgetExceeded`. Work is scheduled in weighted units
before the work it funds, so a one-unit-short budget returns
`WorkBudgetExceeded` with `phase`, `required`, and `remaining`, and no model.
Admission schedules the index/width traversal, duplicate build/sort, and fit row
buffers; the fit peak is `84n` f32 / `112n` f64 plus node storage. The default
cumulative-node budget is `2^20`; the hard ceiling is `2^24`.

## Determinism and ordering

For the same selected rows, values, targets, spec, and profile, the fit is
deterministic: reductions run in ascending source order, candidates in the
declared `(value, row)` order, and split ties use the first feature and `<=`
route. No hidden global RNG is used. Profile A and strict C are separate
numeric profiles; cross-profile bitwise equality is not claimed.

## Streaming behavior

This is a batch-fit model with immutable pointwise serving. There is no
streaming/online fit, incremental state update, warm start, partial resume, or
online tree mutation. `StateModel` stores only the most recent prediction; it
does not adapt the model. A newly eligible row requires a fresh whole-dataset
fit from caller-held data.

## Deferred capabilities

Classification, histograms, sampling, early stopping, exact-winner scorer,
partial checkpointing, warm starts, incremental updates, device execution,
and a durable model registry are deferred. The large single-batch capacity
work is a separate design record and is not claimed here.

## Tests and example

Targeted tests cover admission and precedence, duplicate diagnostics, budget
boundaries, Profile A/C controls, B conversion, serving/batch failures, artifact
round trips, SXGB rejection paths, and splitter regressions. Run:

```bash
cargo test --locked --test gradient_boosting_limits
cargo test --locked --test gradient_boosting
cargo test --locked --test gradient_boosting_charge
cargo test --locked --test gradient_boosting_oracle
cargo test --locked --test gradient_boosting_artifact
cargo test --locked --test gradient_boosting_temporal
cargo test --locked --test gradient_boosting_serving
run_dir=$(mktemp -d target/gradient-boosting-regression.XXXXXX)
cargo run --locked --example gradient_boosting_regression -- \
  examples/data/displacement_time_offset.csv "$run_dir/evidence"
cargo bench --locked --bench gradient_boosting --no-run
```

The example is the runnable data → fit → validate → predict workflow. Its
evidence directory must be absent or empty; `mktemp -d` gives a fresh parent.
The benchmark command is compile-only; timed execution and memory measurement
require their separate release gate.

## Observed-data evidence

The retrospective sunspots harness is a chronological validation workflow on a
caller-supplied pinned series. It records modeled feature/label availability,
expanding folds, profile outputs, controls, and failure evidence under the
caller's run directory. It is not a benchmark and does not claim prediction
superiority, vintage availability, or real-time delivery. Ownership and the
accepted evidence summary belong to #130; the harness is not a release timing
or large-row claim.

## Measured evidence

No release timing or memory measurement is claimed in this document. The P5
benchmark target is compile-reviewed under #131; any timed measurement must be
run and recorded behind the repository's separate benchmark gate with its
revision, toolchain, machine, and raw evidence.

**References:**

- [Design record](../../../../.kilo/plans/1796389439289-p5-gradient-boosting-design.md)
- [Implementation plan](../../../../.kilo/plans/1796389439289-p5-gradient-boosting-implementation-plan.md)
- [Model training contract](../../../../docs/DEVELOPMENT.md#model-training-and-valid-inference--mandatory)
- [Failure and recovery](../../../../docs/FAILURE_AND_RECOVERY.md)
- [Benchmark contract](../../../../docs/BENCHMARK.md)
- [Model-family index](../../README.md)
- Issue [#127](https://github.com/Skybrique/seqvex/issues/127) and implementation
  [#128](https://github.com/Skybrique/seqvex/issues/128),
  [#129](https://github.com/Skybrique/seqvex/issues/129),
  [#130](https://github.com/Skybrique/seqvex/issues/130),
  [#131](https://github.com/Skybrique/seqvex/issues/131).
