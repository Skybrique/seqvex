# Decision Tree

> **Completeness:** this document covers the implemented standalone regression
> Decision Tree: caller-supplied `f32` inference, fit-produced A/C trees, checked
> B deployment, selected-row repeat multiplicity, validation, and held-out
> evidence. Classification and standalone persistence remain deferred. Every
> model must ingest data, fit/learn, validate and predict from the learned result
> under the
> [mandatory training-to-inference contract](../../../../docs/DEVELOPMENT.md#model-training-and-valid-inference--mandatory).

## Purpose

Run `cargo run --locked --example decision_tree_regression` from the repository root. The [example](../../../../examples/decision_tree_regression.rs) fits A and C, converts A for B serving and checks the installed prediction. A, C and the installed prediction must each equal 10 on this example. This checks a known case and does not measure generalization.

The Decision Tree model provides read-only traversal of a caller-supplied or
fit-produced regression tree, its reference prediction, a bounded micro-batch
prediction, and standalone fitting from borrowed selected-row indices. The
canonical public path is `models::trees::decision_tree`.

## Ownership and state

Nodes are immutable once constructed. Prediction needs no mutable model state
and no reusable scratch, so the model implements `StateModel` with a `&self`
contract and is freely shareable. Traversal is iterative with a step bound, so a
malformed graph cannot recurse without bound. The `StateModel::State` is the
most recent prediction, matching the other prediction-only models.

## Contract

The first task variant is **regression**; classification is deferred. A split
routes **left** when `feature <= threshold` and right otherwise. The existing
caller-supplied `f32` constructor validates the graph (empty/zero-dimension,
feature index, child range, finite threshold and leaf, cycle, shared child,
unreachable node), and traversal is iterative with a step bound. Because a
prediction returns a validated leaf value with no arithmetic, its output is
always finite. `predict_batch` preserves input order; the first element failure
makes the entire call return `Err` and no partial output vector is returned.

### Fitting and precision profiles

- **Profile A:** `fit_tree_f64(&[Vector64], &[f64], &[usize], &TreeFitConfig)`
  fits with native `f64` arithmetic and produces a public `DecisionTree64`
  serving type. `DecisionTree64` construction is crate-private; the fitted
  serving type is public.
- **Profile B:** `TreeFitResult64::to_serving_f32(policy)` checks thresholds and
  leaves while narrowing to the existing `DecisionTree`. The caller explicitly
  replaces its active serving model; conversion or replacement failure leaves
  the source A model and the active f32 model unchanged.
- **Profile C:** `fit_tree_f32(&[Vector], &[f32], &[usize], &TreeFitConfig)`
  performs all fitting arithmetic in strict `f32` and produces the existing
  `DecisionTree`.

The fitter borrows selected row indices; repeats are preserved and meaningful.
`TrainingSample::unit_counts()` remains sampler metadata and is not a fit input.
Reductions run in ascending source-row order, split candidates in
`(feature value, source row)` order, and the fitted tree is invariant to a
permutation of the selected multiset.

The caller determines which training rows are eligible. For temporal data,
include only observations whose features and targets were available at the
fitting cutoff. Fit preprocessing on eligible training data and exclude
held-out rows. Preserve feature order and compatible preprocessing when
serving. Repeated selected indices give observations additional multiplicity
in the objective. The fitter does not infer chronological eligibility,
prevent leakage or establish statistical validity from row order.

### Growth and numerical policy

For a node `S` containing `n_S` selected observations, let `ȳ_S` be its
mean target. Repeated row indices contribute with their full multiplicity.
The least-squares objective and ideal reduction for a parent `A` split
into children `L` and `R` are

```text
SSE(S) = Σ_{i∈S} (y_i − ȳ_S)²
Δ      = SSE(A) − SSE(L) − SSE(R)
```

The implementation uses endpoint-centered, Neumaier-compensated sums.
For a target anchor `c_S`, define

```text
P_S = Σ_{i∈S} (y_i − c_S)
Q_S = Σ_{i∈S} (y_i − c_S)²
T_S = P_S² / n_S
SSE(S) = Q_S − T_S
```

These identities hold in real arithmetic. Production evaluates them in
the applicable profile precision using the numerical policies below.
The parent anchor is the first target in ascending source-row order.
For a candidate feature, the left and right anchors are the first and
last targets in `(feature value, source row)` order respectively. The
leaf prediction is `c_A + P_A / n_A`.

Candidate thresholds use the lower observed feature value, with
`feature <= threshold` routed left. The confidence calculation uses
unit roundoff `u = 2^-53` for `f64` and `u = 2^-24` for `f32`:

```text
b_parent    = 16u · (Q_A + T_A)
b_candidate = 16u · (((Q_L + T_L) + Q_R) + T_R)
b_gain      = b_parent + b_candidate
gain        = SSE(A) − (SSE(L) + SSE(R))
lo          = gain − b_gain

b_L = 16u · (Q_L + T_L)
b_R = 16u · (Q_R + T_R)
```

The candidate bound scales the combined child expression once. The
separate child bounds check numerical validity. After finite-value checks
and applicable pure-node and stopping-limit decisions, a parent requiring
split evaluation fails with `NumericalFailure` when its computed SSE is
at most `b_parent`. A child SSE below its negative bound also causes
`NumericalFailure`.

Among otherwise eligible candidates, only a positive computed `lo`
qualifies. The greatest `lo` wins, with equal values resolved by lower
feature index and then lower threshold. When no candidate qualifies,
the node becomes a leaf.

Depth and leaf limits are successful stops; invalid config,
capacity, allocation, and work-budget breaches are typed errors. Defaults are
`min_samples_leaf=1`, `max_depth=16`, `max_leaves=1024`,
`max_workspace_bytes=8 MiB`, and `max_split_evaluations=10_000_000`. The
conservative requested-payload bounds for the pinned 2K layout are 156,176 bytes
(f32) and 180,776 bytes (f64), including reserved output nodes.

**Profile C overflow-only SSE fallback.** For each `p*p/n` term the fitter keeps
the landed `(p*p)/n` whenever `p*p` is finite and evaluates `p*(p/n)` only when
the square overflows. Profile A (`f64`) retains the original order. The landed
confidence grouping is unchanged: `b_parent` separately, the single combined
`b_candidate` sum scaled once, and separate `b_left`/`b_right` child checks; the
parent guard returns `NumericalFailure`, and selection/tie order is unchanged.

**Count rounding.** Row indices remain `usize`; each exact division count is
converted once directly from `u64` to the profile scalar with round-to-nearest,
ties-to-even, then checked finite and positive. Profile C declares precision
loss above `2^24` (no exact-`f32`-count claim); `f64` is exact through `2^53`.

**Budgets.** `max_workspace_bytes` and `max_split_evaluations` are caller
per-call budgets, not hard ceilings: a caller may raise them, and a breach is the
typed `Capacity`/`WorkBudgetExceeded` error with no candidate and the active
model unchanged.

## Micro-batch

Prediction may be micro-batched because each output depends only on its own
observation and the immutable tree. The batch must preserve input order and
must produce bitwise-identical results to repeated single-observation
prediction. No micro-batch path may silently change the traversal or output
order.

## Numerical envelope

Caller-supplied prediction uses the existing `f32` substrate. Construction
rejects non-finite thresholds and leaves, an out-of-range feature index,
out-of-range children, cycles, shared children, and unreachable nodes.
Prediction validates the feature dimension first, then feature finiteness, and
does not re-validate the output. Because prediction returns a validated leaf
directly, it performs no arithmetic and is always finite.

Profile A uses native `f64` throughout. Profile C uses only `f32` learning
arithmetic; it has no hidden `f64` promotion. Profile B narrows A to `f32` with
checked overflow/underflow and serves the converted tree, not A's partition on
all inputs. Cross-profile tree equality and universal accuracy are not claimed.

## Deferred capabilities

- Classification, probability estimates and standalone tree persistence remain deferred.
- For ensemble fitting use [regression bagging](../../ensemble/bagging/README.md). Its member selection policy is separate from tree fitting.
- A generic tree/arena/storage abstraction, public estimator trait, or
  micro-batch executor is out of scope.
- No optimization or production-readiness claim is made.

## Tests and benchmark

- `tests/decision_tree.rs` — public fit, serving, replacement, WALK24, and
  explicitly run 2K replay integration tests.
- `src/models/trees/decision_tree/fit/tests.rs` — library unit tests for the
  private candidate trace and scorer.
- `examples/decision_tree_regression.rs` — runnable A/C fit, B conversion,
  validation, explicit replacement, and prediction.
- `benches/decision_tree.rs` — existing `decision_tree` target with prediction
  control cases and a bounded fit case. Compile-only, bounded debug execution,
  and authorized release measurement are distinct.
- The locked all-target CI command executes `harness = false` benchmark
  binaries; the fit/prediction debug path is bounded.

### Rust acceptance replay evidence

- WALK24 fixed fold (row 7 ineligible, test `16..20`): fitted-tree C/A/B MAE
  `1.000000`, RMSE `1.224745`. The separate constant training-mean prediction
  (`20.066667`) records MAE `14.683333333333`, RMSE `15.436572734185`.
- Pinned 2K (fit rows `0..1536`, held-out `1536..2048`): A 521 leaves /
  `167,008` candidate boundaries; C 518 leaves / `166,976` boundaries; zero
  numerical failures. Production counted C `24` positive computed gains below
  confidence across `3` leaves; the independent reference oracle also found
  `24` missed positive reference candidates across `3` affected leaves, and A
  `0` across `0`. The separate constant training-mean prediction (`9.733636`)
  records MAE `6.791845`, RMSE `7.093493`; A and C fitted-tree MAE `0.029107`,
  RMSE `0.035452`.
- The independent reference audit identifies eligible leaves by stop reason
  (confidence-rule stops only; pure, depth-limit, and leaf-budget stops are
  excluded). It counts missed candidates from positive exact reference gains,
  separately from production positive-gain diagnostics, and applies the DR-0.5
  rounded margin verifier for traced split and leaf decisions. Integer-valued
  fixtures use exact integer gain arithmetic; non-integer fixtures use the
  direct child-sum form rather than subtracting rounded SSEs. The Profile A
  `x=[0,0,1,1]`, `y=[0,2^30,1,2^30+1]` fixture preserves its exact gain `1`
  and counts one missed candidate across one leaf.
- Baseline metrics are labeled separately from tree metrics. Improvement is
  descriptive, not a statistical/non-IID or production-readiness claim.

## Measured evidence (#24)

Two separate runs are recorded here and are not merged: a historical pre-sweep
baseline ([historical]) and the release batch-size sweep at the **associated
inspected revision** `b63136f5` ([new run]). The actual run-time revision,
compiler toolchain, and machine-contention status are **unverified**: the
supplied output contains no revision or toolchain evidence and no run-time
contention evidence.

### Historical baseline ([historical])

Release mode (`cargo bench --bench decision_tree`), median of 20 runs. Balanced
trees: depth 6 (127 nodes) at 8 features, depth 8 (511 nodes) at 32 features,
depth 10 (2047 nodes) at 128 and 256 features.

| features | depth | nodes | reference | streaming | micro-batch |
|---:|---:|---:|---:|---:|---:|
| 8 | 6 | 127 | 15.3 | 15.9 | 20.5 |
| 32 | 8 | 511 | 31.9 | 32.3 | 35.7 |
| 128 | 10 | 2047 | 79.5 | 78.1 | 83.7 |
| 256 | 10 | 2047 | 108.4 | 106.7 | 114.5 |

ns per observation. Reference and streaming allocate `0.000` allocations and `0`
bytes per observation; the bounded micro-batch allocates exactly one output
`Vec` per batch (amortized `1/batch_size` per observation). Streaming's measured
median is within 1.7 ns/obs of the direct reference (see table); the benchmark
applies no materiality test, so this is a reported measured difference, not a
statistical-equivalence claim. Micro-batch is not faster than single-observation
prediction. Construction builds the growing node `Vec` (11–16 heap allocations at
these tree sizes), separate from the allocation-free per-observation inference
and the per-batch output allocation. No optimization was implemented.

### Release batch-size sweep ([new run], associated inspected revision `b63136f5`)

Release run `cargo bench --bench decision_tree -j 2` at the **associated
inspected revision** `b63136f5b5aa19f03a4c34ab7b4c4b863195ed40` (branch
`rust-development`), `env os=linux arch=x86_64 profile=release parallelism=20`,
20 normalized measurement windows per cell, single machine (12th Gen Intel Core
i7-12700H, 20 logical CPUs). The actual run-time revision, compiler toolchain,
and machine-contention status are **unverified** (the supplied output contains no
revision or toolchain evidence and no run-time contention evidence). Step
budgets: 200000 / 200000 / 50000 / 20000 for 8 / 32 / 128 / 256 features.

Fixture limitation: the sweep repeats one deterministic observation to a
constant length (`128`) for every batch size, so it measures **repeated-input**
behavior, not input-distribution performance; the traversal workload is held
constant across `B`.

Control paths for this run, ns per observation (median):

| features | reference | streaming | micro-batch |
|---:|---:|---:|---:|
| 8 | 16.4 | 18.8 | 22.3 |
| 32 | 33.6 | 33.6 | 34.8 |
| 128 | 81.0 | 81.2 | 84.5 |
| 256 | 113.9 | 112.8 | 115.2 |

Initialization for this run: `1778.8` ns/init (`11` allocs, `8655` bytes) at 8
features; `5734.4` (`14`, `34127`) at 32; `21052.9` (`16`, `133967`) at 128;
`21105.5` (`16`, `133967`) at 256.

Micro-batch sweep, all 16 rows. `median`, `p95`, `IQR`, `obs/s`, `allocs/obs`,
and `bytes/obs` are the harness's measured values; `p95`/`IQR` describe
variability across the normalized measurement windows, **not** per-call or event
latency. `bytes/obs` is allocator-counted allocation/reallocation traffic, **not**
live/peak memory. The per-batch duration and traffic (`derived ns/batch`,
`derived bytes/batch`) are **harness-derived** from the unrounded median and
allocation values (approximately the displayed `median × B` and
`bytes/obs × B`; small differences are display rounding). `capacity` is the
output `Vec` capacity **observed during the precheck** (outside timing), and
`payload bytes` is the **calculated** logical payload `B × size_of::<f32>()`.

| features | B | median ns/obs | p95 | IQR | obs/s | allocs/obs | bytes/obs | capacity | payload bytes | derived ns/batch | derived bytes/batch |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 41.7 | 53.5 | 1.9 | 23981089 | 1.000 | 16.0 | 4 | 4 | 41.7 | 16.0 |
| 8 | 8 | 24.9 | 28.8 | 2.2 | 40163642 | 0.250 | 6.0 | 8 | 32 | 199.2 | 48.0 |
| 8 | 32 | 23.8 | 26.4 | 1.3 | 42090393 | 0.125 | 7.5 | 32 | 128 | 760.3 | 240.0 |
| 8 | 128 | 21.2 | 30.2 | 1.1 | 47176487 | 0.047 | 7.9 | 128 | 512 | 2713.2 | 1008.0 |
| 32 | 1 | 54.1 | 65.3 | 1.9 | 18479746 | 1.000 | 16.0 | 4 | 4 | 54.1 | 16.0 |
| 32 | 8 | 37.6 | 40.2 | 0.8 | 26594186 | 0.250 | 6.0 | 8 | 32 | 300.8 | 48.0 |
| 32 | 32 | 33.7 | 34.8 | 0.3 | 29653043 | 0.125 | 7.5 | 32 | 128 | 1079.1 | 240.0 |
| 32 | 128 | 31.8 | 32.2 | 0.5 | 31436933 | 0.047 | 7.9 | 128 | 512 | 4071.6 | 1008.0 |
| 128 | 1 | 104.8 | 110.1 | 3.5 | 9545797 | 1.000 | 16.0 | 4 | 4 | 104.8 | 16.0 |
| 128 | 8 | 84.4 | 86.3 | 1.5 | 11847454 | 0.250 | 6.0 | 8 | 32 | 675.3 | 48.0 |
| 128 | 32 | 83.0 | 86.2 | 1.1 | 12044361 | 0.125 | 7.5 | 32 | 128 | 2656.8 | 240.0 |
| 128 | 128 | 82.3 | 89.6 | 2.6 | 12143855 | 0.047 | 7.9 | 128 | 512 | 10540.3 | 1008.0 |
| 256 | 1 | 131.8 | 134.5 | 1.0 | 7589092 | 1.000 | 16.0 | 4 | 4 | 131.8 | 16.0 |
| 256 | 8 | 118.5 | 124.2 | 4.7 | 8436286 | 0.250 | 6.0 | 8 | 32 | 948.3 | 48.0 |
| 256 | 32 | 115.4 | 119.3 | 3.8 | 8665361 | 0.125 | 7.5 | 32 | 128 | 3692.9 | 240.0 |
| 256 | 128 | 109.9 | 117.2 | 1.2 | 9101509 | 0.047 | 7.9 | 128 | 512 | 14063.6 | 1008.0 |

Applying the harness materiality rule (`difference > 2·max(IQR)` AND
`difference > 5%·max(median)`):

- Against the direct reference, `micro-batch` is materially slower only at 8
  features (`+5.9` ns/obs; thresholds `3.8` and `1.1`) and is not materially
  different at 32, 128, or 256 features.
- `streaming` versus the direct reference: the difference is not material at 32,
  128, and 256 features. At 8 features, the materiality classification is
  unresolved at displayed precision: the reported difference (`+2.4` ns/obs)
  equals the reported `2·max(IQR)` threshold (`2.4` ns/obs).
- Within the repeated-input fixture, the per-observation median at `B = 128` is
  materially lower than at `B = 1` in all four configurations (differences
  ≈ `20.5`–`22.5` ns/obs against `2.4`–`7.0` ns/obs and `2.1`–`6.6` ns/obs
  thresholds). `allocs/obs` and allocator `bytes/obs` also fall with `B`
  (`1.000 → 0.047` and `16.0 → 7.9`). This run does not decompose traversal from
  per-batch output handling, so the cause of the per-observation reduction is not
  isolated here.

These comparative outcomes are single-run **directional** evidence; they are not
acceptance-grade comparative performance conclusions. The run does establish that
representative batch sizes were measured.

The reference path is retained; optimization and profiling are deferred. This
run does not establish a CPU profile, a bottleneck identification, a universal
speedup, or production readiness.

## Deferred decisions

- The numerical policy (`f32` substrate versus the `f64` statistics layer): the
  model uses the existing `f32` substrate because observations are already
  `Observation<Vector>`; a switch requires a measured requirement.
- Classification and standalone tree persistence remain separate work.
- No optimization or production-readiness claim is made.

## References

- [Model-family index](../../README.md)
- [OLS canonical document](../../linear/ols/README.md)
- [#24](https://github.com/Skybrique/seqvex/issues/24) owns Decision Tree
  regression delivery and evidence. The
  [design and plan approval record](https://github.com/Skybrique/seqvex/issues/24#issuecomment-7043183129)
  identifies technical design `DT-REG-DR-0.5`, implementation plan
  `DT-REG-IP-0.3` and the applicable clarifications.
