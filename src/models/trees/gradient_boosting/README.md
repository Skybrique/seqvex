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

Benchmark harness CLI behavior (release builds): legacy `timing` and `memory`
accept no options; `fit`, `mem-fit` and `replay` accept `--rows N --profile
A|C [--dry-run]`; `profile` additionally accepts `--fits K` (default 30); and
`profile-validate` runs the V2 sentinel path. Row counts require `N >= 8` and
`N + 512 <= 1048576` (enforced by the CLI check and mode configuration). The
legacy alias `--validate` is accepted identically to `--dry-run` for all five
pilot modes and is not a separate validation mode. Missing, unknown or malformed
arguments print usage and exit 2; unlike the stricter pilot CLI, repeated
option flags are accepted with the last value winning. Successful debug builds
ignore CLI arguments and emit `gb_debug_smoke ...`; on Linux they additionally
emit `gb_debug_smoke_clock ...`. Use a release bench build for the CLI. Dry runs
emit workload/guard/verify markers and no `gb_fit_window` or `gb_mem`
measurement lines. `profile`, `profile-validate` and `replay` are implemented
and synthetically tested but operationally deferred/unqualified. Full pilot CLI
and evidence rules are documented in the
[pilot README](../../../../benches/gb-scaling-pilot/README.md).

## Observed-data evidence

The retrospective sunspots harness is a chronological validation workflow on a
caller-supplied pinned series. It records modeled feature/label availability,
expanding folds, profile outputs, controls, and failure evidence under the
caller's run directory. It is not a benchmark and does not claim prediction
superiority, vintage availability, or real-time delivery. Ownership and the
accepted evidence summary belong to #130; the harness is not a release timing
or large-row claim.

## Measured evidence

No production learning-algorithm change, release timing guarantee, numerical
memory ceiling, asymptotic-complexity proof or Histogram Boosting design claim
is made. Separately authorized Seqvex #139 evidence accepted prefix-42 as
terminal diagnostic benchmark evidence: legacy compatibility cells 01-02,
periodic timing cells 03-26 (W1 A, W2 A and W2 C unstable under the methodology
instability rule; exploratory slopes are unsuitable for design decisions), and
periodic memory cells 27-42 (two identical repetitions per point; RSS
unavailable; W1-W4 fixture/start baselines 345911/1101623/4124472/8154936 bytes;
A/C incremental fit peaks 269895/209327, 811351/616431, 2887975/2174575 and
5641687/4239791 bytes; A-to-C reductions 22.44%-24.85%; per-training-row
incremental memory declines over W1-W4). The accepted evidence includes the
cell 29 pre-evidence invocation exception and disclosed cell 27/28
retrospective limitations, and records no measured cells 43-50. No further
benchmark execution is authorized; profiling, replay (cells 43-50),
host/attribution qualification and representative split-search attribution are
deferred/unqualified. Prefix-42 measurements remain attributed to the original
measured candidate (`harness f0eccccf21d5f1d1fb9679cfc39a5d372c2ff9c71839ec092b56fdab0d9e2729`,
executable `d7cf6a622812fadf12557fcefd5b42cdc63416f569215de32c997b64aa18fa4f`).
The repository delivery harness
`37c95543e977c592641c55c38a5b76249eb808e2dd4b986902bdcadb1f9c08ce`
differs from the archived measured harness only by rustfmt layout and two
equivalent `while let` sentinel-loop rewrites, and its rebuilt executable is
`282e6bb6e968d2d7fdd25e96b2d2bfe2315f4e874eda4c41877f0bd385b003fe`;
A/C `fit`/`mem-fit` dry-run outputs matched prior verification without claiming
binary identity or measured-mode equivalence. Accepted raw/consolidated
evidence and the local delivery clarification (`24f70c6f…`) and harness
correction (`6a2eed10…`, hunk clarification `c769f3f3…`) manifests live only in
ignored `target/` roots and are absent from a clean clone; see the pilot README
for detailed provenance and external-record prerequisites. The P5
representative benchmark target remains separate, and any new measurement
requires its own authorization, revision/toolchain/machine binding and raw
evidence.

**References:**

- Design `GB-REG-TD-0.10` and implementation plan `GB-REG-IP-0.2a`.
  See the [implementation and review record for #128](https://github.com/Skybrique/seqvex/issues/128).
- [Model training contract](../../../../docs/DEVELOPMENT.md#model-training-and-valid-inference--mandatory)
- [Failure and recovery](../../../../docs/FAILURE_AND_RECOVERY.md)
- [Benchmark contract](../../../../docs/BENCHMARK.md)
- [Model-family index](../../README.md)
- Issue [#127](https://github.com/Skybrique/seqvex/issues/127) and implementation
  [#128](https://github.com/Skybrique/seqvex/issues/128),
  [#129](https://github.com/Skybrique/seqvex/issues/129),
  [#130](https://github.com/Skybrique/seqvex/issues/130),
  [#131](https://github.com/Skybrique/seqvex/issues/131).
