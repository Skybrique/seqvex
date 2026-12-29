> **Historical reference only.** Instructions, status, paths, decisions and measurements below apply to the recorded scope. Do not use this file to authorize current work or infer present capabilities. For current guidance see [Model catalogue](../../src/models/README.md) and the relevant issue and PR.

# Seqvex ML Vertical Slices

## Model completion boundary

This matrix records implemented components and historical execution evidence, not blanket acceptance of complete ML models. Every model must satisfy the [mandatory training-to-inference contract](../DEVELOPMENT.md#model-training-and-valid-inference--mandatory): actual data ingestion, training/learning, validation and predictions from the learned result. Fit-readiness, errors, numerical accuracy and task-quality evidence require Architect design and Planner plan. A prediction primitive or fixed-parameter recurrence is not a complete model; historical timing/oracle checks do not establish training.

KNN reference-data ingestion and RLS supervised updates are model-specific learning mechanisms that must be assessed against the actual code and end-to-end requirements; a named fit method or a parameter optimizer is not itself the completion criterion. Do not infer acceptance from construction or an initialized state. Any unresolved failure behavior must be raised with the maintainer.

> **This document describes the current vertical-slice development sequence and
> algorithm matrix. It is a development direction, not a fixed architecture or
> delivery commitment.**

The roadmap (`docs/ROADMAP.md`) identifies *what Seqvex is trying to learn*.
This document records *how each ML algorithm is brought into the framework* and
*what evidence each slice is expected to produce*.

It exists because the algorithm matrix is otherwise only visible on GitHub, and
each slice is an experiment about ownership, state, and execution strategy — not
merely an algorithm implementation.

## How to develop a slice

Every complete model begins with the approved data/training/validation contract
and an executable learned-result inference path. The sequence below describes
subsequent execution/performance work on those components; it cannot waive
training or the Architect/Planner gates.

```text
reference implementation
        ↓
streaming execution
        ↓
bounded micro-batch
        ↓
equivalence tests
        ↓
benchmark
        ↓
profile
        ↓
targeted optimization
```

1. **Reference implementation.** The simplest readable version, written for
   mathematical transparency. It is the semantic oracle for every later stage.
2. **Streaming execution.** Per-observation execution that preserves the
   framework's ordering, state, and failure semantics (`ARCHITECTURE.md` §5–6).
3. **Bounded micro-batch.** A bounded aggregation strategy, only where the
   algorithm's semantics permit it. It must not change observable results.
4. **Equivalence tests.** Prove the streaming and micro-batch paths agree with
   the reference, and that failures preserve committed state.
5. **Benchmark.** Measure honestly, in release mode, with repeated runs. Do not
   assume batching or a lower-level implementation is faster.
6. **Profile.** Only after correctness and the baseline benchmark.
7. **Targeted optimization.** Only if the profile identifies a material
   bottleneck. If no optimization is justified, leave the straightforward
   implementation in place and record that result.

The reference implementation must remain present and tested. A production or
optimized path must never replace or bypass the oracle (`ARCHITECTURE.md` §22).

## Algorithm matrix

Each slice is one engineering objective. The linked Issue is the unit of scope;
this matrix does not create or close Issues.

| Algorithm | Issue | Goal | State profile | Workspace / scratch | Execution strategy | Status |
|---|---|---|---|---|---|---|
| **Linear Regression** | #23 | Dense unweighted OLS fitting and learned-result prediction `ŷ = w · x + b` | None during prediction (immutable learned weights) | Transient fitting buffers; no prediction scratch | Batch fitting on explicit selected rows; streaming/grouped inference | OLS baseline accepted: fitting, diagnostics, artifact v1, checked serving and refit handover; preparation/ordering helpers and formal numerical certification explicitly deferred |
| **Decision Tree** | #24 | Standalone regression fitting and traversal from a trained tree | None (immutable at inference) | Transient selected-row scorer/partition scratch; no prediction scratch | Streaming per-observation traversal; independent observations may micro-batch | Regression A/B/C implemented with selected-row repeat multiplicity, WALK24 eligibility, pinned 2K A/C replay, and held-out metrics; classification, persistence, and bagging deferred |
| **K-Nearest Neighbors** | #25 | Brute-force distance + neighbor selection | Stored reference observations + `k` | Per-query distance scratch `O(N)`; neighbor set `O(k)` | Streaming per-query; independent queries may micro-batch | Reference-data ingestion and query paths implemented; full lifecycle acceptance not established; regression only |
| **GRU bounded micro-batch** | #34 | Bounded, ordered micro-batch over existing GRU semantics | Hidden state `h` per stream | Reference path only; do not touch the executor-owned workspace | Ordered fold; **not** independent; unchanged failure semantics | Recurrence/execution components implemented; training missing; historical bounded batch-size sweep recorded |
| **Recursive Least Squares** | #26 | Ordered online adaptation of `(w, P)` | Adaptive `w` and covariance `P` per stream | `d`-vectors and `d×d` rank-1 update scratch | Ordered, state-dependent; **not** independent | Supervised learning updates and execution paths implemented; fitted-readiness and full lifecycle acceptance require evidence; historical batch-size sweep recorded |
| **SGD Linear Regression** | #50 | Ordered single-observation squared-error learning and prediction from learned weights | Adaptive `w` per stream (immutable model config); A/B also carry caller-owned native-f64 state and an independently owned f32 serving snapshot | Transient delta/candidate vectors per update; no persistent model-owned workspace or scratch | Ordered, state-dependent; **not** independent | Implemented and reviewed (original validation 2026-10-17; original slice merged via PR #51; replacement #55 baseline measured/reviewed from an uncommitted cyclic-control correction on base 67d421c; profile continuation #71/#72): ordered learning, output-validating prediction, atomic failures, A/B/C precision profiles, three runnable examples, Check A/B and `SGD-QUALITY800` evidence, and a release benchmark baseline; historical documentation/integration gates remain separate |
| **Gradient Boosting Regression** | #127 | Bounded historical regression fitting and additive delta-tree prediction `ŷ = F0 + Σ delta_leaf` | None during inference (immutable learned trees); `StateModel` retains the latest prediction only, no online learning; A native `f64`, B checked `f32` snapshot, C strict `f32` | Transient selected-row fit workspace; scalar traversal needs no mutable model-owned prediction scratch; grouped prediction allocates its output vector | Batch fitting on historical selected rows; ordered scalar and grouped prediction (independent at inference) | P5 regression slice implemented and reviewed: bounded all-or-nothing fitting, A/B/C serving, checked A→B conversion, and model-local SXGB v1 artifact restore; local synthetic #131 release evidence, chronological quality evidence (#130), and main-CI status are recorded separately; full production suitability not established |

Two families emerge from the matrix and are the point of the exercise:

- **Ordered / stateful** — GRU, RLS and SGD learning updates. A micro-batch
  remains an ordered fold; observations are not independent and must not be
  parallelized as though they were. SGD prediction from frozen weights is
  independent, but its learning updates are not.
- **Independent at inference** — Linear Regression prediction, Decision Tree
  prediction, KNN query, and Gradient Boosting scalar and grouped prediction.
  Each observation is computed from immutable model data; grouped execution may
  batch work only where the observable order and outputs are preserved.

This spread of ordered/stateful learning and inference-independent prediction
supplies evidence about state, scratch, and ownership before any of those
choices is frozen.

## Micro-batch semantics

Bounded micro-batching is an optimization/capability, not the semantic
foundation (`ARCHITECTURE.md` §6.3). Across all slices:

- A micro-batch must produce the **same committed state and outputs** as the
  equivalent repeated single-observation streaming sequence, or the difference
  must be an explicitly documented and validated algorithmic change.
- Micro-batching must **not reorder observations** unless the algorithm is
  demonstrably order-independent and the resulting computation is unchanged.
- Whether a failed observation **stops** the batch or is skipped while the fold
  continues from the last valid state is a per-algorithm policy decision. It
  must be explicit, not assumed.
- A micro-batch is not automatically parallel. Independent algorithms may
  vectorize only if the observable result is preserved; stateful algorithms stay
  ordered.

`process_batch` (`src/foundation/state`) is the **reference ordered fold**
(unbounded, stop-on-first-failure). It is not a bounded micro-batch executor and
must not be re-documented as one. There is currently no generic micro-batch
executor, and none should be introduced until the slices below demonstrate a
recurring need.

## Ownership hypothesis (evidence, not decision)

The slices are expected to provide evidence about where mutable resources
belong. The current hypothesis, to be confirmed across slices rather than
assumed, is:

```text
trained / immutable parameters   → shared, possibly device-resident
per-stream state                 → owned by the execution session
per-stream scratch / workspace   → owned by the execution session
```

The GRU slice initially placed its reusable scratch in the model to reach
allocation-free stepping, forcing `&mut M` on the generic executor. That
arrangement was resolved: the workspace now belongs to the algorithm-local
`GruExecutor` (an execution context), `Gru` holds only immutable parameters and
configuration, and the generic executor borrows the model immutably (`&M`).
One immutable model may therefore drive several independent execution contexts,
each owning its own State and (for GRU) its own private workspace. Vertical
slices must not reintroduce model-owned scratch.

RLS is the first **stateful** slice to confirm the hypothesis rather than
contradict it: its adaptive `(w, P)` is per-stream execution state, the model
stays immutable and shareable, and no model-owned scratch is needed.

KNN adds the observation-backed case: its reference set is immutable, shareable
model data, and its distance/selection scratch stays local and transient, so it
also confirms the hypothesis rather than extending the GRU's model-owned
workspace arrangement.

## Critical architecture review requirement

Any work in a slice that could materially constrain, complicate, or prematurely
freeze hardware-aware execution, heterogeneous memory/device placement, device
residency, per-stream versus model-owned state/scratch, synchronization, or
low-level allocation/layout control requires **CRITICAL ARCHITECTURE REVIEW
before implementation** (`docs/DEVELOPMENT.md` §3).

Active examples are none at present: the former `StreamingExecutor<'m, M>`
holding `&'m mut M` and the model-owned GRU workspace were both removed by the
execution-ownership refactor. Treat any future model-owned state/scratch or
exclusive model borrow as a trigger for this review.

Stop and escalate rather than resolving such a question locally. In particular,
do not add a generic workspace, micro-batch executor, scheduler, or
storage/tensor abstraction to serve one slice.

## Measured evidence

### Linear Regression (#23)

**Current OLS baseline:** fitting, artifact v1, checked serving, refit handover,
temporal-selection tests and corrected fitting/resource evidence are implemented
and reviewed; see the [canonical OLS README](../../src/models/linear/ols/README.md).
Preparation/partition helpers, ordering/shuffle facilities and formal numerical
certification are explicitly deferred. OLS performs no implicit shuffle, and
ordered workflows retain their shuffle prohibition. These checkpoints establish
the declared baseline, not blanket production suitability or a performance
advantage over other libraries.

The `ols_fit` debug path is a bounded correctness smoke, not performance evidence. It does not establish production latency, allocation-cost share, a bottleneck or a profile comparison. The preserved release path is eligible for evidence under the required correctness, workload, run-condition and provenance requirements; a release build alone is not sufficient. Compilation is not runtime-equivalence evidence: distinguish executed release checks from deferred validation and preserve each historical result's revision/run attribution.

The OLS profile-measurement work under #46 is separate from the integrated debug-boundary correction. Its registered `ols_profiles` matrix distinguishes A fitting, C fitting, B conversion, checked serving and legacy hybrid fitting. Three separate sequential invocations of `cargo +1.85.1 bench --locked --bench ols_profiles` completed 41 unique timing rows each, with two full warm-up and twenty measured windows per row. Independent source review and runtime-evidence review passed. The profile-measurement package was accepted and integrated through [PR #79](https://github.com/Skybrique/seqvex/pull/79) as `49fdb909b19d305f95ca5b58a78a9fa61ed5ec82`; [post-merge verification](https://github.com/Skybrique/seqvex/issues/46#issuecomment-6491627096) confirmed the reviewed tree and all five CI checks. The captures used Rust/Cargo 1.85.1 on one Linux x86_64 WSL2 environment with the default optimized bench profile; power/thermal state and background contention were not controlled. Consult the canonical OLS README and the [public #46 evidence/review record](https://github.com/Skybrique/seqvex/issues/46#issuecomment-6489651780) for recorded conditions and limitations. The synthetic, fixed-order, counting-instrumented, window-normalized measurements establish workload completion, not a speedup, statistical/accuracy equivalence, request-level tails or production readiness. Allocation traffic, logical workspace and allocator-visible live/peak/retained bytes are distinct quantities. This package does not complete #46, #43 or #23.

**Historical prediction-component measurements (predating the fitter):**
reference and streaming prediction are allocation-free (`0.000` allocations and
`0` bytes per observation) and consume only immutable weights through `&self` —
the intended control case for the ownership hypothesis. The bounded micro-batch
adds exactly one output allocation per batch (amortized `1/batch_size` per
observation) and is **not** faster than single-observation prediction; at the
largest tested feature dimension it is materially slower (median +4.8 ns/obs,
≈ 16× the single-observation IQR). No optimization was justified. The
micro-batch is retained as a semantically-valid capability and as a pattern for
future independent algorithms, not as a performance claim.

### Decision Tree (#24)

The standalone regression milestone now covers ingested selected-row fitting,
validation, and learned-result prediction. Profiles A (native `f64` fit and
serving), B (checked `f64`→`f32` conversion into the existing `DecisionTree`
with explicit caller replacement), and C (strict `f32` fit into the existing
`DecisionTree`) share the reviewed scorer and confidence-gated growth rule.
The caller-supplied `f32` node API and traversal/error contracts are unchanged.
Classification, persistence, and bagging remain separate work.

Design evidence (DT-REG-DR-0.5) records WALK24 fixed-fold eligibility and a
pinned 2K A/C replay. The Rust integration replay records A 521 leaves /
167,008 candidate boundaries and C 518 leaves / 166,976 boundaries, zero
numerical failures. Production counted C `24` positive computed gains below
confidence across `3` leaves; the independent reference oracle also found `24`
missed positive reference candidates across `3` affected leaves, and A `0`
across `0`. On held-out rows `1536..2048`, A and C both record fitted-tree MAE
`0.029107` and RMSE `0.035452`; the separate constant training-mean prediction
(`9.733636`) records MAE `6.791845`, RMSE `7.093493`. WALK24 fitted-tree MAE is
`1.000000`, RMSE `1.224745`; the separate constant training-mean prediction
(`20.066667`) records MAE `14.683333333333`, RMSE `15.436572734185`. The independent reference audit identifies eligible leaves by stop reason
(confidence-rule stops only; pure, depth-limit, and leaf-budget stops excluded),
counts missed candidates from positive exact reference gains separately from
production positive-gain diagnostics, and applies the DR-0.5 rounded margin
verifier. Integer-valued fixtures use exact integer gain arithmetic; non-integer
fixtures use the direct child-sum form rather than subtracting rounded SSEs.
The Profile A `x=[0,0,1,1]`, `y=[0,2^30,1,2^30+1]` fixture preserves exact gain
`1` and one missed candidate across one leaf. Baseline metrics are labeled separately; improvement is descriptive,
not a statistical/non-IID claim. Conservative
requested-payload bounds for the pinned layout are 156,176 bytes (f32) and
180,776 bytes (f64), including reserved output nodes. Historical inference
measurements below predate training and remain descriptive.

**[historical]** Reference and streaming inference allocate nothing (`0.000`
allocations, `0` bytes per observation). The measured streaming median differed
from the direct reference by +0.6 ns/obs at a 127-node tree (15.9 vs 15.3 ns/obs)
and by -1.7 ns/obs at the largest tested 2047-node tree (106.7 vs 108.4 ns/obs);
the benchmark applies no materiality test, so these are reported measured
differences, not a statistical-equivalence claim. The bounded micro-batch adds
exactly one output `Vec` per batch (amortized `1/batch_size` per observation) and
is not faster than single-observation prediction; a first-element failure makes
the entire `predict_batch` call return `Err`, with no partial output vector
returned. Construction builds one growing node `Vec` (11, 14, and 16 heap
allocations at the measured tree sizes), distinct from the allocation-free
per-observation inference and the per-batch output allocation. No optimization
was implemented.

**[new run]** A release batch-size sweep at the **associated inspected revision**
`b63136f5` (`cargo bench --bench decision_tree -j 2`; `os=linux arch=x86_64
profile=release parallelism=20`; 20 normalized measurement windows; single
machine, 12th Gen Intel Core i7-12700H, 20 logical CPUs). The actual run-time
revision, compiler toolchain, and machine-contention status are **unverified**
(the supplied output contains no revision or toolchain evidence and no run-time
contention evidence). It recorded all 16 `B ∈ {1, 8, 32, 128}` rows across the
four tree configurations. The full table, together with the measured,
harness-derived, and calculated quantities separated, is in
`src/models/trees/decision_tree/README.md` ("Release batch-size sweep"). The fixture repeats
one deterministic observation, so it measures **repeated-input** behavior, not
input-distribution performance. Under the harness materiality rule
(`difference > 2·max(IQR)` AND `difference > 5%·max(median)`): micro-batch is
materially slower than the direct reference only at 8 features (+5.9 ns/obs);
streaming is not materially different at 32, 128, or 256 features, and at 8
features the materiality classification is unresolved at displayed precision
because the reported difference equals the reported `2·max(IQR)` threshold;
within the repeated-input fixture, per-observation cost at `B = 128` is
materially lower than at `B = 1` in all four configurations (≈ 20.5–22.5 ns/obs),
with `allocs/obs` and allocator `bytes/obs` falling from `1.000`/`16.0` to
`0.047`/`7.9`. The run does not decompose traversal from per-batch output
handling, so the cause of the per-observation reduction is not isolated here.
These comparative outcomes are single-run **directional** evidence, not
acceptance-grade comparative performance conclusions; the run establishes that
representative batch sizes were measured.

The reference path is retained; optimization and profiling are deferred. No CPU
profiling, bottleneck identification, universal speedup, or production readiness
is established by this run.

### K-Nearest Neighbors (#25)

Historical evidence covers regression queries over stored references. Actual
reference-data fitting and its end-to-end evidence must meet the mandatory
learning contract; classification remains a separate task. Unlike LR/DT prediction, the current **full-sort reference implementation** is
not allocation-free: each query materialises all `N` candidates in one
transient `O(N)` buffer (16 bytes per reference, so `bytes/query = 16·N`), the
scratch this slice's profile anticipates; a distance-scan-only control allocates
nothing. Streaming matches the direct reference (same `predict`). The scan
control localises the baseline cost: at `N = 262144, d = 8` the full-sort
selection dominates (9.80 ms/query vs a 1.48 ms scan), while at
`N = 8192, d = 256` distance computation dominates (1.14 ms vs 0.97 ms).
Latency is flat across `k ∈ {1, 8, 32, N}` at `N = 8192, d = 32` (~230 µs)
because selection is the sort, not `k`. Construction is `N + 1` allocations.
The bounded micro-batch preserves input order but is not allocation-free either:
it adds one output `Vec` that grows through reallocations, so the measured
allocator calls per observation are B-dependent — 2.000, 1.250, 1.125, and 1.047
for `B = 1, 8, 32, 128` (one output allocation at `B = 1`, with +1, +2, +4, +6
further output reallocations at `B = 8, 32, 128`); it is not faster than
single-query prediction (33.7 µs vs 49.4 µs at `B = 128`). This allocation
behaviour is a property of the current reference implementation, not an intrinsic
requirement of all KNN implementations. No optimization was implemented;
full-sort selection is the obvious future target but requires the existing
correctness evidence to remain and a measured decision, per the slice lifecycle.

### Recursive Least Squares (#26)

Canonical location: `src/models/linear/rls/`; the former `models::online`
compatibility re-export has been removed.

The first stateful model whose parameters change every observation. `Rls` holds
only immutable configuration (`D`, `λ`, `δ`) and implements `StateModel` with a
`&self` contract; the adaptive `(w, P)` lives entirely in `StateModel::State`,
owned by the execution session. No model-owned workspace is used.

Unlike linear regression, the reference is **not** allocation-free: the
value-returning contract produces a new `D×D` candidate `P'` every observation,
so the steady cost is 5 allocations/observation dominated by `P'`, and
bytes/observation scale with `D²` (`384` at `D = 8`, `266240` at `D = 256`).
Streaming and the foundation (unbounded) ordered fold are **not** faster than
the direct reference; the fold additionally costs one extra
allocation/observation because it consumes owned observations. These are
**historical** measurements of the foundation **unbounded** ordered fold, not
the RLS-local bounded API measured below.

**[new run]** A release batch-size sweep at the recorded run-time revision
`b63da4f` (clean worktree; rustc/cargo `1.97.1`;
Linux WSL2 x86_64; i7-12700H, 20 logical CPUs; `cargo bench --bench rls -j 2`)
executed the reviewed matrix `λ = 0.999`, `D ∈ {8, 32}`, `B ∈ {1, 8, 32, 128}`,
`outer = 128` (`work_per_call = OUTER`), comparing grouped
`StreamingExecutor::process_one` with
`Rls::process_batch_reference` and a separately labelled foundation-fold cloning
control. Full-horizon numerical validation passed **before** timing (`D = 8`
obs `209920`; `D = 32` obs `168960`). Within this capture, bounded-reference
per-observation cost does not change materially across `B` at either dimension;
grouped streaming and the bounded reference do not differ materially
(`D = 32, B = 1` is borderline/noisy); the foundation-fold control is clearly
measurable only at `D = 8, B = 128` (247.0 vs 227.3 ns/obs) and costs `6.000`
allocs/obs with additional allocator traffic of `+32` bytes/obs at `D = 8` and
`+128` bytes/obs at `D = 32`. No clearly measurable grouping benefit
is observed. The fixture is a fixed-target cyclic replay (period `2048`) on one
machine over 20 windows within the `D ∈ {8, 32}` `λ = 0.999` numerical envelope
(the full-horizon validator passed with no guard failure; larger `D` remain
subject to the `λ < 1` covariance-inflation envelope, and `D = 128` is deferred);
these are single-run directional outcomes, not acceptance-grade comparative
performance conclusions. The full table, the
separated measured/harness-derived/calculated quantities, and the provenance are
in `src/models/linear/rls/README.md` ("Release batch-size sweep").

The RLS-local bounded reference API (`Rls::process_batch_reference`) preserves
the same ordered transition semantics through direct `Rls::update` calls over
borrowed observations — not by calling the foundation fold. The `O(D²)`
candidate allocation is the RLS-specific evidence, reported rather than
optimized — a double-buffered `P` would raise an unresolved workspace-ownership
question.

The reference path is retained; optimization and profiling are deferred. No CPU
profiling, bottleneck identification, universal speedup, or production readiness
is established by this run, and the RLS production-readiness gates are
unchanged.

RLS also confirms the ownership rule: adaptive state belongs to the stream, not
the model. One immutable `&Rls` can now drive independent per-stream states both
through the foundation `process_one`/`process_stream` functions and through the
generic `StreamingExecutor`, which borrows the model immutably (`&M`) and owns
the per-stream State. The former `&mut M` limitation was removed by the
execution-ownership refactor.

#### Precision-profile delivery (candidate working tree)

The RLS package now exposes three declared precision paths under
`models::linear::rls`:

- **A:** `Rls64`/`RlsState64`/`RlsSample64` with native `f64` learning,
  retained coupled state and inference.
- **B:** the same A learner plus checked `Rls64::to_serving_f32` conversion into
  an independently owned `RlsServing32` weight-only snapshot. B does not retain
  covariance, resumable learner state or back-conversion.
- **C:** the existing strict-`f32` `Rls` surface, unchanged in arithmetic and
  legacy behavior except for additive `RlsState::admit` and the shared
  `RlsStateAdmissionError` compatibility reexport.

`RlsState64::admit` and `RlsState::admit` check zero dimension, square
covariance, weight length, finite weights/covariance entries and bitwise
symmetry in a fixed order. They do not certify positive semidefiniteness,
conditioning, provenance or future denominator positivity and do not repair
state. Legacy C fields remain public, so C admission is not a permanent
invariant. The denominator guard remains observation-local: with `P=diag(-1,1)`
and `λ=1`, `x=[0,1]` passes while `x=[1,0]` rejects.

Candidate working-tree evidence based on
`e027eb13454bf7d429184f37d1581f8c2da1cfbd` (uncommitted implementation) with
default Rust/Cargo `1.97.1` and MSRV `1.85.1` passed the named A/C same-order
scalar trajectory,
literal weighted-objective, `RLS-ORDER4`, `RLS-PERM30-A/C`, admission,
failure/prefix/continuation, conversion-boundary, native-f64 discriminator and
caller collector/handover tests in the existing `rls` target. The
`RLS-QUALITY800` example performed exactly 400 ordered updates and 400 frozen
held-out checked predictions per profile, with one B conversion:

| Profile | MAE | R² |
|---|---:|---:|
| A | `4.518996794317e-6` | `0.999999999973` |
| B | `4.525293214072e-6` | `0.999999999973` |
| C | `5.498211830854e-6` | `0.999999999961` |

These are bounded deterministic fixture results, not production readiness,
general accuracy, performance, persistence or statistical-validity claims. The
historical `f32` benchmark and R5 envelopes above remain legacy C evidence and
are not transferred to A/B. The mixed-precision Trump standardizer is not
relabelled strict C.

### SGD Linear Regression (#50)

Canonical location: `src/models/linear/sgd/`. `Sgd` is the strict-`f32` C
profile; its existing single-step behavior is preserved and additive grouped
methods are introduced. It holds only immutable configuration (`D`, fixed `η`)
and implements `StateModel` with a `&self` contract; the learned `w` lives in
per-stream `SgdState`, owned by the execution session. Each update creates
transient delta/candidate `f32` vectors; there is no persistent model-owned
workspace or RNG. Prediction validates output finiteness; updates compute a
local candidate and commit only on success. The caller supplies the intercept
feature and any preprocessing; the model performs no implicit scaling or
shuffling. `Sgd64` is the native-`f64` A learner; B reuses A's learner and
produces an independently owned, immutable `SgdServing32` snapshot through
checked conversion. B has no update/resume/transform/back-conversion path, and
all profiles expose one output-validating `predict`; there is no bare/checked
pair.

**Learning, API and test evidence.** `update` performs ordered
single-observation updates `w' = w + η·e·x`; `predict` computes `ŷ = wᵀx` from
the learned weights. The public bounded workflow adds `update_batch`/
`predict_batch` for A/C and `SgdServing32::predict_batch` for B, with
`SgdUpdateBatchError`/`SgdPredictionError` and their `f64` counterparts.
Group-length bounds are checked before row validation; `TooLarge` returns the
unchanged supplied state and no prediction vector; `Transition`/`At` report the
zero-based failing index, retain only the committed prefix and return no partial
vector. The historical 2026-10-17 record is preserved: the `sgd` test target had
**16 passing tests** on default Rust 1.97.1 and MSRV Rust 1.85.1. The current
target has **52 passing tests**, adding the public bounded-API controls plus
A/B/C every-step prediction/state controls, exact-rational trajectories,
native-f64 reduction/grouping and discrimination, conversion boundaries,
output/precedence failures, learned-state failures, continuation, execution
equivalence, A stream isolation, order/reproducibility and serving replacement to
the original hand-derived, grouping/reduction, gradient, validation, overflow,
atomicity, isolation and continuation coverage. `sgd_learn` has 2 embedded
tests, `sgd_regression` has 13 embedded tests (the current example target also
runs the 13 shared support tests, for 26), and `sgd_profiles` has 11. Focused
default and MSRV `sgd`, `linear_execution` and `sgd_profiles` tests passed; default and
MSRV doctests passed; default all-target build and Clippy passed; bench targets
compiled without running. The documentation build produced only the known
unrelated `Matrix`-link warning. `sgd_learn` is a supplied-`f32`
model demonstration whose generator computes in `f64`; it is not strict-C
generation evidence. `sgd_regression` is mixed-precision legacy because its
standardizer is `f64`; it is not relabelled strict C.

**Approximation evidence (Check B).** A frozen `D=4`, `N=64` fixture
(advance-before-draw generator, supplied `f32` values, `η=0.01`, 200 ordered
passes) is compared with an exact-rational least-squares oracle built from the
same `f32` values. Both sub-fixtures pass the unchanged criterion
`J_sgd − J* ≤ 1e-6·J_initial + 1e-3·J*`:

- noisy: `κ(X)=1.916249`, `J*=1.53865282598672883e-3`,
  gap `= 7.38227672922959696e-7`, allowed `= 7.03698321273655127e-6`;
- noiseless: `J*=3.37995574951686784e-15`,
  gap `= 9.00228264632184831e-12`, allowed `= 5.45352837212015964e-6`.

The noiseless `J*` is a small nonzero `f32` floor, not an exact-zero claim.

**`SGD-QUALITY800` profile evidence.** The deterministic in-memory fixture uses
`D=3`, 400 training rows, 400 held-out scoring rows, `η=0.01`, and 200 ordered
passes. A and C each perform 80,000 updates; B performs zero training updates and
one checked conversion; each profile makes 400 fixed scoring predictions. The
accepted design-time conditioning value is `κ≈1.44790 ≤ 10`. Recorded on default
Rust 1.97.1 and MSRV Rust 1.85.1:

| Profile | Updates | Conversions | Scores | MAE | R² |
|---|---:|---:|---:|---:|---:|
| A native `f64` | 80,000 | 0 | 400 | `3.871902798380e-15` | `1.000000000000000` |
| B checked `f32` serving | 0 | 1 | 400 | `4.409977633041e-8` | `0.999999999999997` |
| C strict `f32` | 80,000 | 0 | 400 | `2.736076712608e-6` | `0.999999999991000` |

These are deterministic-fixture results, not general accuracy, convergence,
performance or production-readiness claims. A/B use f64 data; `SGD-QUALITY800-C`
generates its features, targets and `η` in f32 and is the strict-C generation
evidence; B narrows A's serving features explicitly and is scored against A's
f64 targets. The fixture has no CSV/preprocessing dependency. The frozen run now
uses the public `update_batch`/`predict_batch` helpers; the counts, thresholds,
order and accepted values above are unchanged, and the separate behavioral
controls do not contribute to them.

**Executed examples.** The legacy `sgd_learn` and `sgd_regression` examples were
executed and independently reproduced before the test-only follow-up; the
follow-up changed only tests. `sgd_learn`
(1000 rows, 400 learned, 600 scored, regime change at row 500, `η=0.05`, 20
ordered passes) reports frozen and adaptive MAE/RMSE overall and before/after
the regime change, with expanding-target-mean and previous-target baselines on
identical rows. `sgd_regression` was run against the supplied 1001-row
`trump_approval.csv` (400 learned, 601 scored; `η=0.01`, 50 ordered passes;
`M_prefix=27.476190586`, `η·M_prefix=0.274761900`), with prefix-only frozen
standardization, predict-before-update adaptive scoring, and the example-level
`η·‖x‖² < 1` guard:

| Predictor | MAE | RMSE |
|---|---|---|
| SGD frozen | 0.626993 | 0.769404 |
| SGD adaptive | 0.424209 | 0.534328 |
| Expanding target mean | 1.496969 | 1.659610 |
| Previous target | 0.133948 | 0.208678 |
| Raw five-feature mean | 0.588404 | 0.731256 |

In this evaluation the **previous-target baseline performed best**. The target
aggregates the same polling series (nowcasting, partly circular), so this is
aggregate reconstruction from polling features, not political forecasting, not
a River benchmark reproduction, and not production readiness. Adaptive SGD beats
the expanding-mean and raw-feature-mean baselines but not the previous-target
baseline; results are reported as measured.

**Status.** The original SGD slice is merged through PR #51. The public bounded
delivery (#90/F26) adds `update_batch`/`predict_batch`, group errors and
public-path controls; it was delivered in PR #95 and its bounded behavior is
accepted. Broader linear-family acceptance remains open. The frozen `SGD-QUALITY800` results are unchanged. The
precision-profile continuation is tracked under
[#71](https://github.com/Skybrique/seqvex/issues/71)
(parent) and [#72](https://github.com/Skybrique/seqvex/issues/72) (implementation);
independent numerical and sequential/quality acceptance are
[#73](https://github.com/Skybrique/seqvex/issues/73) and
[#74](https://github.com/Skybrique/seqvex/issues/74). The replacement
performance/resource baseline was measured and reviewed from an uncommitted
cyclic-control correction on base
`67d421cc9afcacd3b3f11c401075e91ee411a11c`; current integration status is
tracked in [#55](https://github.com/Skybrique/seqvex/issues/55). Validation
evidence was recorded on 2026-10-17. Parent/workstream closure,
documentation/integration gates and production readiness remain separate. No
production-readiness or optimization claim is made.

#### Performance/resource baseline (#55)

Release benchmark: `cargo bench --locked --bench sgd`; target
`src/models/linear/sgd/benches/sgd.rs` (`[[bench]] name = "sgd"`,
`harness = false`). Debug smoke:
`cargo test --locked --bench sgd --all-features` (exits before the release
matrix). One optimized invocation (`debug_assertions=false`, 20 runs/cell,
Rust/Cargo 1.97.1) was recorded from the reviewed **uncommitted** cyclic-control
correction on base `67d421cc9afcacd3b3f11c401075e91ee411a11c`; the correction is
not part of that base commit. Current integration status is tracked in
[#55](https://github.com/Skybrique/seqvex/issues/55). The replacement raw log
(SHA-256 `1eeda215fda060e521e004befad1dc78d1d9bb561244472cd2b7c0b34fa7f5fc`)
supports the profile/runtime checks and measured output; the
[replacement execution handoff](https://github.com/Skybrique/seqvex/issues/55#issuecomment-6273196910)
records the command, exit status, toolchain and detailed environment, and the
[replacement evidence](https://github.com/Skybrique/seqvex/issues/55#issuecomment-6273278258)
reconciles the results. WSL2 Ubuntu 24.04, Linux 6.18.x, x86_64; 12th Gen Intel
Core i7-12700H; 20 logical CPUs.

Frozen workload: `D={2,8,32,128,512}`, steps `{400k,200k,100k,25k,5k}`,
`H=max(steps/10,1000)`, `H+20·steps` total calls (H untimed warm-up + 20·steps
timed; 8,040,000 for `D=2`), fixture 2048, seed `0x5eed55d000000001`,
`η=0.05`, 512-update warm-start, index `(512+k) mod 2048`.

| D | predict | update direct | update `process_one` | update executor |
|---|---|---|---|---|
| 2 | 4.7 (5.1) | 61.2 (63.2) | 60.1 (62.2) | 56.5 (57.8) |
| 8 | 7.1 (7.2) | 65.6 (70.6) | 67.7 (75.3) | 62.8 (70.4) |
| 32 | 15.8 (16.2) | 82.9 (86.9) | 81.6 (87.7) | 79.9 (85.8) |
| 128 | 97.5 (99.5) | 202.5 (230.3) | 205.2 (267.9) | 204.5 (212.8) |
| 512 | 372.6 (401.5) | 687.6 (796.2) | 693.4 (747.3) | 690.0 (755.7) |

Cells are ns/op, run-average median (p95) over 20 runs; update samples are
continued-state, prediction uses fixed warmed weights; percentiles are not
individual-operation tails. Prediction allocates 0; every update 2 allocs/op
(8D requested bytes); retained state 4D; initialization additional peak 4D;
update additional peak 8D; `live_after` delta 0 means equal retained heap size.
Allocator accounting is not RSS; the 12D total overlap is inferred, not directly
measured. The cyclic dot control uses fixed warmed weights, prebuilt
observations starting at `WARM_START`, and a continuing index; it is
descriptive only. `D=2` direct-vs-executor satisfies the harness's `clearly
measurable` rule; the other reported comparisons are not materially different;
this is a descriptive within-invocation materiality rule, not statistical
significance or a wrapper winner. Slopes are ≈0.819 (predict) and ≈0.430
(update-direct); subunit slopes do not contradict O(D) source work. A fixed-cost
contribution is a possible explanation; dominance was not measured. One
replacement invocation; no individual-operation tails, cold-start,
repeat-variance, cross-machine or instrumentation-bias magnitude. No
optimization, forecasting-quality or production-readiness claim.

See the [SGD README](https://github.com/Skybrique/seqvex/blob/e0cecd39e29800f4548a96fc87579eaaedf5b60b/src/models/linear/sgd/README.md#L605-L730) for full min/max/IQR,
throughput, storage/peak details, controls, historical note and provenance.
Evidence: [correction implementation/check handoff](https://github.com/Skybrique/seqvex/issues/55#issuecomment-6272984646),
[corrected source review](https://github.com/Skybrique/seqvex/issues/55#issuecomment-6273061283),
[replacement execution handoff](https://github.com/Skybrique/seqvex/issues/55#issuecomment-6273196910),
[replacement evidence](https://github.com/Skybrique/seqvex/issues/55#issuecomment-6273278258).
The original fixed-vector control is historical; see the README historical note
(which links the complete 67d421c tables) and the
[original reconciled evidence](https://github.com/Skybrique/seqvex/issues/55#issuecomment-6267271634).

### GRU production hot path (#17 / #18)

Measured evidence for the GRU production hot path. The GRU slice's matrix row
above is the bounded micro-batch work (#34), which is separate; this entry
records the production-path comparison.

**Compared paths and source version.** Historical measurements of the generic
reference `StreamingExecutor::process_one` (via the GRU's `StateModel`) against
the algorithm-local optimized `GruExecutor::process_one_optimized`. Both used
the same immutable `&Gru`, one deterministic observation per size, equivalent
zero initial hidden state, `work_per_call = 1`, and a 16-step bitwise
committed-state pre-check (`verify_paths_agree`) outside the timed region. The
benchmark source is `benches/gru.rs`, merged on `main` as commit `2346179`; the
runs were recorded on branch `issue-17-executor-ownership` (HEAD `f6ca217`).
These are **historical** measurements: they are recorded here from preserved
development records and were not reproduced for this entry.

**Provenance and methodology.** Linux x86_64; release `[profile.bench]`; Intel
Core i7-12700H; shared `benches/common` harness (counting allocator +
`Instant`). 20 measurement windows per run; warm-up `max(steps/10, 1000)`; step
counts 100,000 / 50,000 / 5,000 / 2,000 for 8×16 / 32×64 / 128×256 / 256×512.
The reported `parallelism=20` is the machine's available parallelism, not
benchmark threading; the benchmark executes single-threaded.

**Run A (`MEASURED EVIDENCE`, historical).** Each cell is median / IQR (ns)
— derived throughput (obs/s):

| size (steps) | ref `StreamingExecutor` | opt `GruExecutor` | opt allocs/obs |
|---|---|---|---|
| 8×16 (100k) | 786.8 / 12.0 — 1,270,932 | 483.3 / 16.7 — 2,069,093 | 0.000 (ref 20.000) |
| 32×64 (50k) | 5,934.8 / 221.9 — 168,498 | 5,401.9 / 238.6 — 185,119 | 0.000 |
| 128×256 (5k) | 96,243.6 / 2,033.8 — 10,390 | 95,333.5 / 1,003.6 — 10,489 | 0.000 |
| 256×512 (2k) | 432,477.3 / 5,963.5 — 2,312 | 429,823.5 / 8,836.8 — 2,327 | 0.000 |

The throughput figures are **derived** by the harness as `1e9 / median` from
its unrounded median before display formatting; they are retained as recorded,
and re-deriving from the displayed one-decimal median is subject to rounding.
Reference allocation count is recorded as 20.000 at 8×16 and stated for the
comparison as a whole; per-size reference allocation counts were not retained.

**Run B (`MEASURED EVIDENCE`, historical repeat).** An independent repeat of
the same comparison, medians only (ns):

| size | ref `StreamingExecutor` | opt `GruExecutor` |
|---|---|---|
| 8×16 | 858.4 | 520.2 |
| 32×64 | 6,014.5 | 5,536.0 |
| 128×256 | 107,396.1 | 106,612.6 |
| 256×512 | 483,218.0 | 475,052.6 |

Run B's dispersion was not retained; Run A's IQR and throughput must not be
attached to Run B's medians. The two runs are reported separately.

**Run C (`MEASURED EVIDENCE`, new release capture; supplies the previously
missing p95 and allocated bytes/observation).** A distinct release capture at
recorded run-time revision `6a38fec` (branch `rust-development`, clean working
tree, upstream `+0 -0`), command `cargo bench --bench gru -j 2`,
`[profile.bench]`; rustc/cargo `1.97.1` (LLVM `22.1.6`); Linux WSL2 x86_64;
Intel Core i7-12700H, 20 logical CPUs; 20 measurement windows. It is **not**
merged with Run A or Run B. It exercises the same per-step comparison and the
same `benches/gru.rs` per-step block; the benchmark source is unchanged between
`6a38fec` and the inspected revision `04e7d1e` (the only intervening commit is
documentation). Each cell is median / p95 / IQR (ns/obs) — derived obs/s —
allocs/obs — bytes/obs:

| size (steps) | ref `StreamingExecutor` | opt `GruExecutor` | ref allocs/obs; bytes/obs | opt allocs/obs; bytes/obs |
|---|---|---|---|---|
| 8×16 (100k) | 945.2 / 971.9 / 21.3 — 1,057,965 | 555.7 / 569.8 / 16.5 — 1,799,633 | 20.000; 1,280.0 | 0.000; 0.0 |
| 32×64 (50k) | 6,609.1 / 7,223.2 / 314.7 — 151,306 | 6,013.9 / 6,588.8 / 365.6 — 166,282 | 20.000; 5,120.0 | 0.000; 0.0 |
| 128×256 (5k) | 106,833.4 / 109,734.6 / 1,387.1 — 9,360 | 104,096.5 / 109,959.7 / 2,346.0 — 9,606 | 20.000; 20,480.0 | 0.000; 0.0 |
| 256×512 (2k) | 503,533.7 / 577,850.0 / 19,121.9 — 1,986 | 532,487.1 / 731,483.2 / 48,584.6 — 1,878 | 20.000; 40,960.0 | 0.000; 0.0 |

`allocs/obs` and `bytes/obs` are the harness's counting-allocator measurements;
`bytes/obs` is allocation/reallocation traffic, **not** live/peak memory. The
optimized path's `0.000`/`0.0` reflect its allocation-free steady state.
`p95`/`IQR` are variability across the 20 normalized measurement windows, not
per-call latency percentiles.

**Materiality (Run C; same rule).** 8×16 diff 389.5 ns (`2·max(IQR)` 42.6,
`5%·max(median)` 47.3) → **clearly measurable**; 32×64 diff 595.2 (731.2, 330.5)
→ **borderline/noisy**; 128×256 diff 2,736.9 (4,692.0, 5,341.7) → **not
materially different**; 256×512 diff 28,953.4 (97,169.2, 26,624.4) →
**borderline/noisy**. Unlike Run A (clearly measurable at both 8×16 and 32×64),
Run C shows a clearly measurable latency difference only at 8×16; **no universal
speedup** is claimed.

**Materiality (Run A; harness rule `difference > 2·max(IQR)` AND
`difference > 5%·max(median)`).** 8×16: difference 303.5 ns (2·IQR 33.4, 5%
39.3) → **clearly measurable** (~39%). 32×64: difference 532.9 ns (477.2,
296.7) → **clearly measurable** (~9%), with a narrow margin over the 2×IQR
proxy (~12%). 128×256: difference 910.1 ns (4,067.6, 4,812.2) → **not
materially different** (~0.9%). 256×512: difference 2,653.8 ns (17,673.6,
21,623.9) → **not materially different** (~0.6%) and additionally noisy across
runs. Allocation elimination (20 → 0 allocations/observation) is confirmed; the
latency benefit is clear only at small sizes. **No universal speedup is
claimed.**

**Startup (separate from steady state).** Startup figures are average ns/init
across the configured repetitions (`startup_reps()`); the measured closure
includes destruction of the value it constructs, so these are not median/IQR
timings and not pure construction latency. The retained record lists
allocations/init but not bytes/init, so bytes per initialization are omitted.

| size | `params-clone` | `params-clone+model-init` | `streaming-init` | `gru-executor-init` |
|---|---|---|---|---|
| 8×16 | 154.1 ns / 9 | 528.0 ns / 9 | 16.7 ns / 1 | 60.9 ns / 4 |
| 32×64 | 1,689.7 / 9 | 5,771.2 / 9 | 16.6 / 1 | 67.5 / 4 |
| 128×256 | 266,255.6 / 9 | 313,733.5 / 9 | 18.7 / 1 | 76.6 / 4 |
| 256×512 | 1,108,244.6 / 9 | 1,401,386.1 / 9 | 37.7 / 1 | 149.8 / 4 |

`Gru::new` adds no allocations (9 → 9): the 9 `params-clone` allocations are
the parameter tensors. `streaming-init` includes the caller's `Vector::zeros`
initial state (1 allocation); `gru-executor-init` includes the State and the
private workspace (4 allocations). All are setup, not per-observation.

**Consolidated trade-offs** (see the ownership hypothesis above and
[`src/models/recurrent/README.md`](../../src/models/recurrent/README.md) §9.2-§9.3).
The immutable `&Gru` is shared by independent execution contexts; each execution
owns one authoritative State; the GRU workspace is private to the `GruExecutor`
and lives for that execution. The workspace payload is a **calculated** `3 × H`
`f32` scratch — 192 / 768 / 3,072 / 6,144 bytes at `H` = 16 / 64 / 256 / 512 —
distinct from the State payload (`H × 4` = 64 / 256 / 1,024 / 2,048 bytes) and
from container/allocator overhead, which is not measured here. The dual
reference/optimized paths carry maintenance cost, and no automatic execution
selection is implemented (#21 is design-only). Sharing an immutable model is
not evidence of tested parallel execution.

**Limitations.** Run A and Run B are historical measurements, not reproduced for
this entry, from a single machine and 20 windows; the 256×512 result varies
across runs. Run A's corrected-comparison **p95** and **allocated
bytes/observation** were not retained; **Run C records both** for the corrected
comparison and is reported separately. `GruParameters::deterministic` is a
test/benchmark fixture, not production initialization (#20). Run C is a single
capture on a shared machine and is not merged with Run A or Run B. The
allocated-bytes/observation gap previously recorded for #18 is addressed by Run
C; whether #18 is complete is a separate decision. #17 remains open.

### GRU bounded micro-batch (#34)

**Compared paths and source version.** A release capture at recorded run-time
revision `6a38fec` (branch `rust-development`, clean working tree, upstream
`+0 -0`), command `cargo bench --bench gru -j 2`, `[profile.bench]` (release).
Toolchain rustc/cargo `1.97.1` (LLVM `22.1.6`); Linux
`6.18.40.1-microsoft-standard-WSL2` x86_64; Intel Core i7-12700H, 20 logical
CPUs. `parallelism=20` is available parallelism, not benchmark threading. 20
measurement windows per cell. Three paths process the **same** prepared ordered
prefix `obs[..B]` (smaller `B` are prefixes of larger `B`), each starting from
`Vector::zeros(H)` and carrying State across calls: `bounded grouped exec` (B ×
`StreamingExecutor::process_one`), `bounded ref batch` (one
`Gru::process_batch_reference(state, &obs[..B], B)`), and `foundation
process_batch` (a **labelled control** that consumes owned observations, so its
timed body includes `iter().cloned()`). The primary comparison is grouped vs
bounded reference batch; both borrow observations and use no workspace. Cross-path
bitwise prechecks (`precheck_calls = 4`) run outside timing and passed (the run
exited `0`). `(256,512)` is excluded from this block as the optional dimension
(the existing per-step block above still covers it).

**Methodology.** `common::measure(label, steps, work_per_call = B, …)` normalises
by `steps × B`, the actual observations processed; `steps = window_budget / B`
keeps the observation count equal across paths and `B` within a dimension
(8×16 / 32×64 / 128×256 budgets 8,192 / 2,048 / 256). Reported `ns/obs`
(median, p95, IQR), `obs/s`, `allocs/obs`, and `bytes/obs` are **measured**;
`ns/batch = ns/obs × B` and `batches/s` are **harness-derived** from the same
window (amortized batch-call duration, not an individual-call latency
percentile). `p95`/`IQR` describe variability across the normalized measurement
windows, not per-call latency. `bytes/obs` is allocator allocation/reallocation
traffic, not live/peak memory.

**Measured results** (`median ns/obs`; p95 / IQR; `obs/s`; `allocs/obs`;
`bytes/obs`; derived `ns/batch`):

| dim | B | path | ns/obs | p95 | IQR | obs/s | allocs/obs | bytes/obs | ns/batch |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8×16 | 1 | grouped | 899.1 | 1012.0 | 48.7 | 1112167 | 20.000 | 1280.0 | 899.1 |
| 8×16 | 1 | bounded-ref | 948.3 | 974.3 | 28.1 | 1054542 | 20.000 | 1280.0 | 948.3 |
| 8×16 | 1 | foundation | 975.0 | 1094.1 | 74.6 | 1025667 | 21.000 | 1312.0 | 975.0 |
| 8×16 | 8 | grouped | 958.6 | 1206.3 | 89.9 | 1043208 | 20.000 | 1280.0 | 7668.7 |
| 8×16 | 8 | bounded-ref | 995.2 | 1130.9 | 100.2 | 1004821 | 20.000 | 1280.0 | 7961.6 |
| 8×16 | 8 | foundation | 975.3 | 1040.1 | 55.5 | 1025372 | 21.000 | 1312.0 | 7802.0 |
| 8×16 | 32 | grouped | 984.5 | 1039.8 | 51.2 | 1015697 | 20.000 | 1280.0 | 31505.5 |
| 8×16 | 32 | bounded-ref | 955.5 | 982.9 | 22.2 | 1046553 | 20.000 | 1280.0 | 30576.6 |
| 8×16 | 32 | foundation | 1046.3 | 1101.6 | 24.0 | 955792 | 21.000 | 1312.0 | 33480.1 |
| 8×16 | 128 | grouped | 955.6 | 973.9 | 10.4 | 1046473 | 20.000 | 1280.0 | 122315.6 |
| 8×16 | 128 | bounded-ref | 1028.6 | 1410.7 | 76.7 | 972148 | 20.000 | 1280.0 | 131667.2 |
| 8×16 | 128 | foundation | 986.8 | 1003.9 | 49.2 | 1013410 | 21.000 | 1312.0 | 126306.2 |
| 32×64 | 1 | grouped | 6836.2 | 7171.8 | 564.6 | 146280 | 20.000 | 5120.0 | 6836.2 |
| 32×64 | 1 | bounded-ref | 6268.6 | 6445.1 | 226.2 | 159526 | 20.000 | 5120.0 | 6268.6 |
| 32×64 | 1 | foundation | 6192.5 | 6881.3 | 207.6 | 161485 | 21.000 | 5248.0 | 6192.5 |
| 32×64 | 8 | grouped | 6340.4 | 6582.6 | 143.0 | 157718 | 20.000 | 5120.0 | 50723.5 |
| 32×64 | 8 | bounded-ref | 6140.0 | 6642.2 | 244.0 | 162867 | 20.000 | 5120.0 | 49119.9 |
| 32×64 | 8 | foundation | 6348.6 | 6549.7 | 416.5 | 157514 | 21.000 | 5248.0 | 50789.1 |
| 32×64 | 32 | grouped | 6166.6 | 6363.8 | 103.5 | 162164 | 20.000 | 5120.0 | 197331.3 |
| 32×64 | 32 | bounded-ref | 6229.7 | 6606.9 | 298.9 | 160522 | 20.000 | 5120.0 | 199350.1 |
| 32×64 | 32 | foundation | 6160.2 | 6547.5 | 388.6 | 162332 | 21.000 | 5248.0 | 197126.6 |
| 32×64 | 128 | grouped | 6518.2 | 7409.1 | 793.6 | 153417 | 20.000 | 5120.0 | 834325.3 |
| 32×64 | 128 | bounded-ref | 6293.0 | 6695.8 | 273.6 | 158908 | 20.000 | 5120.0 | 805499.9 |
| 32×64 | 128 | foundation | 6475.8 | 6761.1 | 141.6 | 154422 | 21.000 | 5248.0 | 828899.9 |
| 128×256 | 1 | grouped | 108407.0 | 114628.1 | 7741.8 | 9224 | 20.000 | 20480.0 | 108407.0 |
| 128×256 | 1 | bounded-ref | 108035.9 | 112999.2 | 4373.8 | 9256 | 20.000 | 20480.0 | 108035.9 |
| 128×256 | 1 | foundation | 104586.3 | 110072.2 | 4634.8 | 9561 | 21.000 | 20992.0 | 104586.3 |
| 128×256 | 8 | grouped | 108277.4 | 115883.2 | 3739.8 | 9236 | 20.000 | 20480.0 | 866218.9 |
| 128×256 | 8 | bounded-ref | 104538.7 | 112510.6 | 4873.0 | 9566 | 20.000 | 20480.0 | 836309.5 |
| 128×256 | 8 | foundation | 109281.3 | 116963.3 | 5554.3 | 9151 | 21.000 | 20992.0 | 874250.2 |
| 128×256 | 32 | grouped | 108190.3 | 111623.9 | 4628.5 | 9243 | 20.000 | 20480.0 | 3462088.1 |
| 128×256 | 32 | bounded-ref | 106441.0 | 115118.8 | 1775.4 | 9395 | 20.000 | 20480.0 | 3406113.0 |
| 128×256 | 32 | foundation | 109931.3 | 114271.1 | 5432.4 | 9097 | 21.000 | 20992.0 | 3517800.5 |
| 128×256 | 128 | grouped | 111275.4 | 117372.6 | 9976.6 | 8987 | 20.000 | 20480.0 | 14243248.0 |
| 128×256 | 128 | bounded-ref | 110645.7 | 127501.6 | 8048.4 | 9038 | 20.000 | 20480.0 | 14162648.0 |
| 128×256 | 128 | foundation | 107568.0 | 111574.6 | 3758.6 | 9296 | 21.000 | 20992.0 | 13768698.0 |

**Materiality** (harness rule `difference > 2·max(IQR)` AND
`difference > 5%·max(median)`). Primary comparison grouped vs bounded reference
batch: **no clearly measurable difference at any (dimension, B)**; differences
are *not materially different* except **borderline/noisy** at 8×16 B=1
(49.2 ns against 2·IQR 97.4 and 5% 47.4), 8×16 B=128 (73.0 vs 153.4, 51.4), and
32×64 B=1 (567.6 vs 1,129.2, 341.8). No grouping benefit or slowdown is
established. Against the foundation control, the only clearly measurable case is
8×16 B=32 (bounded-ref 955.5 vs foundation 1,046.3; 90.8 vs 48.0 and 52.3). The
foundation control, which includes observation cloning, is slower under the
materiality rule at (8,16), B=32 in this capture. Allocation counts are
B-invariant: grouped and bounded-ref are `20.000` allocs/obs and the foundation
control `21.000`; the control's extra allocator traffic is the cloned
observation (`input_dim × 4` bytes/obs = 32 / 128 / 512 at input dimension
8 / 32 / 128).

**Limitations.** Single deterministic `Lcg` fixture (128 observations per
dimension, prefix `obs[..B]`); single machine; one capture with 20 windows and no
independent repeat; the machine is shared (editor/service processes present,
lightly loaded; the benchmark itself drove the load). These are single-run
**directional** outcomes, not acceptance-grade comparative performance
conclusions. No general speedup is claimed.

The reference path is retained; optimization and profiling are deferred. This
run does not establish a CPU profile, a bottleneck identification, or production
readiness.

### Gradient Boosting Regression (#127)

P5 adds bounded historical regression fitting over additive delta trees,
learned-result inference, checked Profile A→B conversion, and a model-local
SXGB v1 artifact. The learned model is immutable during inference; `StateModel`
retains only the latest prediction and performs no online learning. Profiles are
A (native `f64` fit and serving), B (checked `f64`→`f32` serving snapshot
derived from A, caller-controlled replacement, no `f64` serving state), and C
(strict `f32` fit).

Scalar prediction uses ordered `x <= threshold` traversal and
`acc = fl_T(acc + delta_leaf)` with no mutable model-owned prediction scratch.
Scalar and grouped prediction share that per-row order and agree bitwise;
grouped prediction allocates its result vector and is ordered and all-or-nothing
(the first failure returns no partial output).

Checked A→B conversion and SXGB v1 restoration are distinct. Conversion narrows
the initial score, thresholds and leaf deltas under the tree family's `Reject`
contract, preserves topology, and applies the applicable serving-envelope
checks (F0 and leaf deltas; thresholds are exempt); on failure it returns no
candidate and leaves A unchanged. Restoration validates the artifact header
(magic, version, profile), declared counts, pre-order topology, numerical values
and the `SHA-256` checksum before returning a candidate; the caller replaces the
active model only after success.

Fitting is all-or-nothing and bounded by caller-supplied row, feature, node,
retained-bytes, workspace-bytes and work limits.

Delivery is merged through [PR #133](https://github.com/Skybrique/seqvex/pull/133).
Numerical/oracle review of the rounded-gain reference is recorded under
[#129](https://github.com/Skybrique/seqvex/issues/129), and the retrospective
chronological Sunspots validation under
[#130](https://github.com/Skybrique/seqvex/issues/130). The accepted #131
reference-guard and release evidence is at
[#131 evidence](https://github.com/Skybrique/seqvex/issues/131#issuecomment-7653530565).

The #131 release captures are local, synthetic GB-W1 window-level measurements
from the reviewed pre-commit executable (one WSL2 host; three sequential timing
runs and one memory run). They establish workload completion and guard/reference
agreement, not a statistical distribution, request-level tails, cross-machine
behavior, or a speedup over other libraries. They are separate from the
chronological quality evidence in #130 and from main-CI build/test status; none
of these substitutes for another. Regression only: classification, a universal
artifact/serialization format, and production tuning are out of scope.

## Dependency applicability and component comparisons (measured experiment)

The reviewed dependency-applicability design and implementation plan retain `faer =0.24.4` in its existing configuration, all existing public interfaces, historical benchmark targets and the ten-file implementation scope. The applicability checks are not a solver-performance comparison or general numerical certification. The `paste` maintenance advisory and parallel-kernel applicability remain recorded limitations.

The current results are the fresh November 1, 2026 six-process capture set from published source `caf106c671f1af03ec87bd737c327ac8e24c8482`, tree `9c2bf2bff9c2e67efc610d63f12196be69e2b496`, with the historical pre-split benchmark sources `ingestion.rs` `976f2622…` and `storage.rs` `d2f96ecc…` at that capture revision (the current split roots have different identities), under the design `a47db7b2353b875a536783a347bb51d23adef8493ab2cc3ab30fd4652fde914d`. Three sequential ingestion processes and three sequential SGD-storage processes each completed their full matrices with Rust/Cargo 1.85.1, one pinned logical CPU and a 2 GiB virtual-memory limit; power/thermal state and background contention were uncontrolled. Earlier October 30 summaries and reviews remain historical; their original logs and derived tables were not recovered. These fresh captures are new measurements, not recovered originals.

Reusable `StringRecord` is the first bounded production ingestion proposal to consider: it improved the measured 256-record parsing and complete-ingestion cases and reduced allocation traffic using the existing csv dependency. CSV + Serde also improved those cases but has no clear advantage over `StringRecord` that would justify adoption solely for performance. The inspected `ByteRecord` implementation and `tinyvec` are not adopted for these measured consumers. No complete-workflow latency improvement or universal storage winner was established. Direct SGD construction and other alternatives helped some cells but regressed elsewhere, including dimension 128; allocation reduction alone does not establish faster execution, and the regression cause remains unestablished. The fresh storage screen reports 74 improvements and 15 regressions; f64 direct/reuse at dimension 128 are inconclusive under the screen despite higher medians. No four-mode ingestion API or production optimization is implemented. Experimental development dependencies were added for the comparison; no production dependency adoption occurred. The 256-record size is a fixture, not an automatic loader threshold.

Public records: [#46](https://github.com/Skybrique/seqvex/issues/46#issuecomment-6560378144), [#55](https://github.com/Skybrique/seqvex/issues/55#issuecomment-6560385104), [#43](https://github.com/Skybrique/seqvex/issues/43#issuecomment-6527236426). Fresh evidence has manifest SHA-256 `10fd5d3c6976ab05d5233b69233ab587d97accfff48bc1b6711040fb336983c6` and a 1,443,332-byte archive at `80b0ab14a0b9f6e58b67746448c5f7e0374b2433f527f5dc67c427af79c53a51`. Primary Linux and Windows-side copies were verified file-by-file; the off-machine archive was independently downloaded, fingerprint-checked and extracted, with all 17 manifest-listed files and the manifest verified. Raw logs are not publicly attached. Documentation-only successor hashes are distinct from the captured candidate; the old mutable handoff was not recovered and is not reconstructed here.

## Execution package reconciliation (LF-EXEC-D3)

The profile code is present at current main. The recorded run identities,
timings and quality results in this document remain historical/candidate
evidence unless a current-main rerun is separately recorded. The LF-EXEC-D3
execution package adds caller protocols for bounded admission, temporal
availability, serving freshness and publication; it does not rewrite the
historical numerical evidence or claim a new quality/performance result.

## Matrix growth rule

> **The matrix is not expanded without evidence.**

Do not add algorithms, labels, traits, or abstractions because they seem useful.
A new slice is justified by an actual Seqvex use case or by evidence from an
existing slice. Issue scope is the boundary; the absence of a convenient
abstraction is not a reason to create one.

## Relationship to other documentation

- `docs/ROADMAP.md` — phase-level direction.
- `docs/DEVELOPMENT.md` — the canonical development contract, including the
  CRITICAL ARCHITECTURE REVIEW guard (§3) and issue discipline (§24).
- `ARCHITECTURE.md` — system-wide architectural reasoning.
- `src/foundation/state/README.md` — state-transition and failure semantics.
- `src/execution/README.md` — execution modes and their semantics.
