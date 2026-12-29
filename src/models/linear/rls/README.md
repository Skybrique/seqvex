# Recursive Least Squares (RLS)

> **Learning and readiness:** RLS supervised updates ingest features/targets and adapt state. Complete model delivery must demonstrate data-driven learning before user-facing prediction, with approved readiness, numerical and quality criteria under the [mandatory training-to-inference contract](../../../../docs/DEVELOPMENT.md#model-training-and-valid-inference--mandatory). An initialized/reset prior is not evidence of a learned model. Streaming prediction/update examples must use an eligible learned history without future-label leakage. Do not invent a warm-up, retry or reset policy; raise unresolved cases to the maintainer.

## Purpose

Recursive least squares (RLS) with a forgetting factor — the ordered/stateful
member of the linear-model family. The canonical namespace is
`models::linear::rls`.

Run `cargo run --locked --example rls_learn` from the repository root. The [example](examples/rls_learn.rs) learns a prefix with supervised updates, then performs prequential evaluation. It predicts each subsequent observation with `predict_checked` before assimilating its target. Keep (w, P) together when continuing adaptation. Frozen prediction evaluates observations without updating the learned state.

Supply the feature vector in a consistent order for learning and prediction. RLS does not automatically add an intercept, scale features or impute missing values. To learn an intercept, include a constant feature such as `1.0` and account for it in the model dimension. Apply compatible preprocessing throughout the lifetime of the learned state. Feature scale affects conditioning, numerical behavior and the practical effect of the initial covariance scale.

## Location and compatibility

- Canonical: `seqvex::models::linear::rls` (`src/models/linear/rls/`).
- The former `seqvex::models::online::rls` and `seqvex::models::online`
  compatibility re-exports have been removed. Use the canonical path above.
  See [#26](https://github.com/Skybrique/seqvex/issues/26) for RLS scope and evidence.

For the three-profile RLS work, [#26](https://github.com/Skybrique/seqvex/issues/26) identifies the approved `RLS-P0-r1` technical design and the separate `seqvex-rls-three-profile-implementation-plan.md` implementation plan. The issue records their identities, review and approval. The underlying documents are local review records.

## Responsibility

- Legacy strict-`f32` surface — `Rls`, `RlsState`, `RlsSample`, `RlsError`,
  `RlsBatchError`, prediction, ordered update, and bounded
  `process_batch_reference`.
- Native-`f64` profile — `Rls64`, `RlsState64`, `RlsSample64`, `RlsError64`, and
  `RlsBatchError64`, with the same ordered recurrence and coupled commit.
- Checked `f32` serving — `RlsServing32` plus
  `Rls64::to_serving_f32`/`RlsServingConversionError`.
- External-state admission — shared `RlsStateAdmissionError`, with
  `RlsState64::admit` and legacy `RlsState::admit`.

## Relationship to Seqvex

RLS is the first slice whose model **state changes with every observation**, so
it is the strongest evidence so far about where adaptive state belongs:

- `Rls` holds only immutable configuration (`D`, `λ`, `δ`) and implements
  `StateModel` with a `&self` contract. It is shareable.
- The adaptive `(w, P)` lives entirely in `StateModel::State`, owned by the
  execution session (`StreamingExecutor`), not by the model.
- No model-owned workspace, cache, or scratch is used. The value-returning
  contract computes a candidate `(w', P')` and returns it.

This confirms, on a stateful model, the same finding linear regression made on a
stateless one: streaming does not require `&mut M`, and adaptive state is a
per-stream property.

That former limitation is resolved: the generic `StreamingExecutor` now borrows
the model immutably (`&Model`), so one immutable `Rls` can drive two executors
with independent States. One shared `&Rls` with independent states is also
expressible through the foundation `process_one`/`process_stream` functions,
which take `&M`, and the tests exercise that.

## Precision profiles

| Profile | Learning | Retained learner state | Inference |
|---|---|---|---|
| **A: native `f64`** | `Rls64::update` in `f64` | private `RlsState64 { w64, P64 }` | `Rls64::{predict,predict_checked}` in `f64` (ordinary prediction validates output) |
| **B: `f64` learning, `f32` serving** | same A learner | authoritative `RlsState64` | `Rls64::to_serving_f32` creates `RlsServing32`; checked `f32` prediction |
| **C: strict `f32`** | existing `Rls::update` in `f32` | public legacy `RlsState { w32, P32 }` | existing `Rls::{predict,predict_checked}` in `f32` (ordinary prediction validates output) |

B converts only weights. The serving snapshot has no covariance, configuration,
learner state, update path, resume path, or back-conversion. Conversion checks
the state dimension before any coefficient, then scans weights in increasing
index order. A non-finite source reports `SourceNonFinite`; a finite source that
rounds beyond `f32` reports `Overflow`; a nonzero source that rounds to zero
reports `Underflow`. Representable subnormals, signed zero, and finite values
rounding to `f32::MAX` are preserved without clamping. There is no
`AllowLoss` policy.

The snapshot is a selected serving version, not a live mirror. Continued `f64`
learning remains authoritative. Conversion and checked acceptance do not install
anything: replacement is explicit caller assignment after a nonempty checked
selection succeeds. A failed conversion or acceptance leaves the source weights,
the active snapshot, and in-flight work unchanged.

### External-state admission

`RlsState64::admit(weights, covariance)` and legacy
`RlsState::admit(weights, covariance)` return `RlsStateAdmissionError` after
checking, in order: zero dimension; square covariance; weight length; finite
weights at the first index; finite covariance entries at the first row-major
entry; bitwise covariance symmetry at the first row-major pair. Admission
establishes only those structural, finite-value, and exact-symmetry facts. It
does not establish positive semidefiniteness, conditioning, update provenance,
learned readiness, accuracy, or future denominator positivity, and it performs
no repair.

Legacy `RlsState` fields remain public for compatibility. A caller can bypass
admission or mutate a state after admission, so C admission describes that call,
not a permanent invariant, and legacy update/prediction gain no new check.
A private `RlsState64` can be created through `admit` or internally by learning.

### Fixed-model inference

No batch, streaming, or executor adapter is added for fixed inference. A caller
loops in input order over one committed `RlsState64`, one `RlsServing32`, or one
legacy `RlsState`. A grouped checked caller may discard its local output vector
and return the first error, producing no partial group; an empty group returns
empty. That all-or-error behavior is a documented and tested caller protocol,
not a library batch API or a transaction over outputs already published one at a
time. A model-version change requires a new state or snapshot and a new call.

## Equations

For feature `x_t`, target `y_t`, parameters `w_t`, covariance `P_t`, and
forgetting factor `λ`:

```text
ŷ_t = w_{t-1}ᵀ x_t
e_t = y_t − ŷ_t
v_t = P_{t-1} x_t
d_t = λ + x_tᵀ v_t
k_t = v_t / d_t
w_t = w_{t-1} + k_t e_t
P_t = (P_{t-1} − v_t v_tᵀ / d_t) / λ
```

The covariance step uses the transparent rank-one form: since `P` is symmetric,
`k_t x_tᵀ P_{t-1} = v_t v_tᵀ / d_t`. Initialization is `w_0 = 0`,
`P_0 = δI` (symmetric positive-definite by construction).

## Failure and atomicity

Validation order is deterministic: dimensions (`x`, then `w`, then `P`),
observation finiteness, the denominator `d` (finite and `> 0`), and finally
candidate finiteness. Failures are reported as explicit `RlsError` variants; the
reference never panics on trust-boundary input.

Atomicity is structural. `w'` and `P'` are computed as locals and returned as
one `RlsState` only after both validate, so a failed update leaves the committed
`(w, P)` bitwise unchanged and there is no path that commits one component
without the other. The tests assert bitwise state preservation after every
failure class, directly and through the executor.

The incoming `P` is assumed symmetric positive semidefinite. States produced by
`initial_state` and successful updates are bitwise symmetric. External states in
checked workflows enter through admission, which verifies dimensions, finite
entries, and bitwise symmetry but does not establish positive semidefiniteness.
The denominator guard rejects a non-finite or nonpositive `λ + xᵀPx` for the
current observation; it does not certify general symmetry or positive
semidefiniteness and may pass an indefinite `P` in an unexcited direction. With
`λ=1`, `P=diag(-1,1)`, and `x=[0,1]`, the update succeeds and `P` remains
indefinite; with `x=[1,0]`, the denominator is zero and the update rejects. No
silent covariance repair is performed.

## Checked prediction

`Rls::predict` now performs the output check; `Rls::predict_checked` is the
compatibility alias. Input validation, its error categories, and their
precedence are unchanged. A finite result is returned with identical `f32` bits;
a non-finite result is rejected with `RlsError::NonFiniteOutput`.

`NonFiniteOutput` is a public error variant. Downstream exhaustive matches over
`RlsError` require that arm. Ordinary and checked prediction share the same
validating behavior.

The guard checks only the output value. It does not establish general state
finiteness, covariance symmetry or positive-definiteness, accuracy, or
statistical validity. The supplied state is unchanged.

The A and B forms share the ordinary validating behavior. `Rls64::predict`
checks features, weights, covariance rows, then covariance columns before
feature finiteness and returns the ordered `f64` dot or `NonFiniteOutput`;
`Rls64::predict_checked` is the compatibility alias. `RlsServing32::predict`
checks feature length and finiteness, then evaluates the ordered `f32` dot and
rejects a non-finite output; its checked form is the alias. Neither path updates,
fixes a model version implicitly, or substitutes a default or stale prediction.

## Applicability and statistical contract

> Recorded by the R5 checkpoint from the completed D1–D4/R1–R4 evidence. This
> section states what RLS **assumes**, what the implementation **guarantees**,
> and what remains the caller's responsibility. It adds no API and changes no
> behaviour. Every quantitative statement is bounded by the
> [operating envelope](#operating-envelope); none is a universal guarantee.

RLS is an estimator defined by an optimisation objective, not a probabilistic
model. The contract keeps the identity that *defines* the algorithm separate
from the conditions under which its coefficients are *meaningful*. The general
failure semantics remain those of `docs/FAILURE_AND_RECOVERY.md`; this section
specialises them for RLS.

### Mathematical assumptions

The estimator is defined by the weighted least-squares objective

```text
J_t(w) = Σ_{j≤t} λ^{t−j} (y_j − wᵀ x_j)² + (λ^t / δ) ‖w‖²
```

whose minimiser solves `A_t w = b_t`, with

```text
A_t = Σ_{j≤t} λ^{t−j} x_j x_jᵀ + (λ^t / δ) I
b_t = Σ_{j≤t} λ^{t−j} y_j x_j .
```

`P_t` is the inverse-correlation matrix maintained by the recurrence: the
`A_t^{-1}`-equivalent whose residual `‖A_t P_t − I‖∞` is what the tests bound.
In exact arithmetic, `w_t` is the exact minimiser of `J_t`. This identity
requires no probabilistic assumption. The `f32` recurrence approximates that
result; tests compare it with the independently solved `f64` literal objective
within the stated tolerances. The recurrence is never used as its own oracle.

Enforced requirements: `D ≥ 1`; `0 < λ ≤ 1` finite; `δ > 0` finite; `x_t` and
`y_t` finite; consistent dimensions across `x`, `w`, and `P`.

### Statistical assumptions

These are assumptions about the **data-generating process**. They are required
to interpret `w_t` statistically, are **not** enforced or validated at runtime,
and must not be turned into API checks.

- **Exogeneity / conditional zero mean.** `E[y_t − x_tᵀ w* | x_t] = 0` (no
  omitted-variable bias, no feedback from `y` into `x`).
- **Persistent / sufficient excitation.** The directions whose coefficients are
  to be estimated are exercised often enough to dominate the prior and noise
  (see [Persistent excitation and identifiability](#persistent-excitation-and-identifiability)).
- **Identifiability.** No perfect collinearity; every estimated direction is
  supported by the data.
- **Stationary target for `λ = 1`.** If a single fixed `w*` is to be interpreted,
  the target must not change; otherwise the pooled objective is the wrong target.
- **Slowly varying target for `λ < 1`.** The drift rate must be compatible with
  the effective memory `≈ 1/(1−λ)`.
- **Bounded second moments** of the features and targets, where variance
  statements are made.
- **Noise independence** is *not* required for the numerical envelope (the
  covariance, denominator, and guards are noise-independent), but is required
  for the bias/variance interpretation above.

### Persistent excitation and identifiability

Three distinct notions must not be conflated:

1. **Mathematical identifiability.** A direction `u` is identifiable only if it
   is supported by the (windowed, `λ`-weighted) data Gram
   `G_t = Σ_{j≤t} λ^{t−j} x_j x_jᵀ`; if `uᵀ G_t u = 0`, the data contains no
   information about that direction.
2. **Finite-sample identifiability.** A weakly excited direction has small but
   non-zero `uᵀ G_t u`; the coefficient is determined but with high variance and
   slow convergence.
3. **Numerical conditioning.** A large condition number `κ(A_t)` means the
   *computation* is sensitive to rounding; it is not the same statement as
   statistical identifiability.

Consequences, stated without creating any threshold:

- An **exactly unexcited** direction cannot be reliably identified from data. Its
  weight is frozen (`P[·,e] == 0` gives zero gain), so `w_e` does not move; under
  `λ = 1` its `P_ee` stays at the ridge `δ`, and under `λ < 1` its `P_ee` inflates
  by `1/λ` per step and can eventually overflow. This is a data/regime property,
  and the implementation supplies no excitation diagnostic. The supported
  envelope and response to lost identifiability/overflow require explicit review;
  this observation does not authorize an assumed recovery or valid prediction.
- `λ = 1` keeps `A_t` formally invertible forever through `(λ^t/δ)I`, but a
  direction the data never excites is determined by the **ridge**, not by
  information — formal invertibility is not statistical identifiability.
- Large `κ` increases numerical sensitivity; conditioning is **not** dimension
  and **not** finite-sample identifiability.

Seqvex currently exposes **no** public condition-number or excitation
diagnostic, and R5 deliberately creates none (`condition_number()`,
`excitation_score()`, automatic warnings, normalisation, or automatic feature
scaling would all be new public surfaces requiring a future architecture
decision). Persistent excitation remains a user/data responsibility.

### Forgetting factor `λ` semantics

`λ=1`:

- the estimator is **pooled/ridge least squares** over all observations;
- its final objective is **permutation invariant** — the fitted `w_N` does not
  depend on observation order (the sequential trajectory still does);
- evaluating it sequentially remains meaningful, but interpreting a fixed `w*`
  requires a sufficiently stable target.

`0 < λ < 1`:

- the estimator is **exponentially recency-weighted**: observation `j` carries
  weight `λ^{t−j}` at time `t`;
- it is **order-sensitive** — order is semantically real;
- the effective memory and sample size scale as `≈ 1/(1−λ)`;
- it adapts to changing regimes at a rate governed by `λ`;
- excessive forgetting with missing excitation **amplifies covariance** in
  unexcited directions `≈ 1/λ` per step.

`λ` does **not** guarantee: consistency (for `λ<1` the objective never stops
changing), optimality, uncertainty quantification, an "optimal" value,
stationarity of the target, or that any particular `λ` is appropriate. RLS
exposes no auto-tuning and R5 recommends none.

### Initial covariance `δ` semantics

- `δ` sets the initial covariance `P_0 = δ I` and, equivalently, the ridge/prior
  weight `λ^t/δ` on `‖w‖²` in `J_t`.
- Larger `δ` ⇒ weaker prior ⇒ the first observations dominate sooner; smaller
  `δ` ⇒ stronger shrinkage of `w` toward `0`.
- `δ` interacts with feature scale. For a **uniform** feature rescaling
  `x → s·x`, the objective similarity is preserved by the matched prior
  `δ_s = δ / s²` (then `w(x̃; δ_s) = w(x; δ)/s` and predictions are invariant).
  This is a mathematical relation used to make scaling experiments exact; it is
  **not** an API transformation and the implementation applies no scaling.
- No specific `δ` is universally appropriate, and the implementation cannot infer
  or auto-select one. Choosing `δ` is a user hyperparameter decision.

### Numerical contract

A numerical guard is **not** a statistical guarantee.

- `RlsError::InvalidDenominator` (the denominator `d = λ + xᵀPx` is not finite
  and positive) is a **numerical guard**.
- `RlsError::NonFiniteCandidate` (the candidate `(w',P')` is not finite) is a
  **numerical guard**.
- A rejected update **preserves the previously committed state bitwise**.
- A guard **does not** prove the statistical model is invalid; it reports that
  the computed state lost positivity/finiteness.
- Absence of a guard **does not** prove numerical accuracy.
- A **statistical** failure (poor excitation, wrong model, drift too fast) is
  **not** automatically an implementation defect; it is a data/regime condition.

`P` is expected symmetric PSD on entry; symmetry is preserved exactly by the
update, and finiteness is checked on the candidate. The tested `f32` envelope is
summarised in [Operating envelope](#operating-envelope) and is deliberately not
converted into API limits.

### Sequential evaluation contract

RLS updates are ordered and state-dependent, so evaluation must be causal. The
required protocol for any honest sequential evaluation is:

1. compute `ŷ_t = w_{t−1}ᵀ x_t` from the **committed** state **before** consuming
   `y_t`;
2. form the prediction error `e_t = y_t − ŷ_t`;
3. update and commit `(w_t, P_t)` from `(x_t, y_t)`;
4. continue strictly in temporal order.

Conceptually **prohibited**: shuffling, sorting, resampling, using information before its declared availability, consuming `y_t` before the prediction for observation `t` is recorded in `LiveAdaptive`, and scoring an observation after fitting it on itself. `HistoricalReplay` explicitly permits ordered training without per-row predictions and makes no live-adaptation claim. A future-horizon label is permitted only after its declared availability time; future origin alone is not leakage. `λ=1` is order-invariant only for the final pooled fit; the *trajectory* and the prequential error remain temporal.

Additional semantics:

- **Warm-up.** Early estimates reflect the prior `P_0 = δI`; they should be
  discarded or flagged until the data dominates.
- **Reset.** `StreamingExecutor::reset` installs the caller-supplied state. It
  restores `w = 0, P = δI` only when the caller passes `initial_state()`; it is
  not automatic recovery. Reset discards retained history by explicit caller
  choice.
- **Continued learning.** Preserving `(w, P)` across a boundary continues the
  same estimator; this is the difference from reset.
- **Regime changes.** Evaluate pre-shift steady state, peak transient,
  convergence, and post-shift steady state separately, plus the prequential
  series; do not build regime labels from future data.
- **Delayed labels.** If `y_t` arrives late, the prediction at `t` may use only
  information available at `t`; the update, once `y_t` arrives, must preserve the
  original observation order. Buffering and matching labels to observations is a
  caller responsibility.
- **Workflow modes.** `HistoricalReplay` applies available labels in original
  order at the declared historical cutoff without requiring per-row predictions;
  it makes no live-adaptation claim. `LiveAdaptive` must calculate and record a
  prediction for observation `t` before applying `y_t`. “Recorded” means the
  local output, observation identity, selected/serving identity and cutoff are
  retained; it does not mean the sink acknowledged external publication.
- **Equal-time phase.** At time `t`, prediction phase `P(t)` precedes label-release
  phase `L(t)`. A `LatestEligible` prediction at cutoff `t` requires labels with
  availability strictly before `t` for preceding observations; labels released in
  `L(t)` are not required and cannot block `P(t)`. They become required for a
  later cutoff after they commit. Example: observation 1’s prediction is recorded
  earlier; its label and observation 2’s prediction both occur at `t=10`; `P(10)`
  uses S0/served 0, `L(10)` commits label 1, then S1/served 1 is installed for a
  later cutoff.
- **Pending admission.** Use ordinary capacity `C` plus one reserved head slot,
  never exceeding `C+1`. A full ordinary buffer refuses later work while returning
  its payload intact; the gap-filling head is admitted into the reserved slot.
  Inspect the head without consuming it; remove it only after a successful
  learning commit or explicit discard. A failed update retains the head and its
  charged capacity. Zero ordinary capacity permits only in-order/head work. If the
  source cannot deliver the gap event under backpressure, stop and report that
  limitation.
- **Missing prediction.** If a label arrives without a prediction record, do not
  apply it. Recalculate only from the original eligible feature snapshot and exact
  selected/serving state snapshot if retained; otherwise return
  `MissingPrediction`. Never fabricate a prediction from a later state.

### Bounded fixed-inference caller protocol

Check `rows.len() <= max_predictions` before prediction; pin one selected
`RlsServing32`/`Rls64` state for the group; collect checked outputs privately and
return them only after full success. Empty succeeds empty; zero admits only empty.
Calculation failure returns the first failing index and no partial output vector.
Returning a calculated vector is not external publication. External publication is
caller-owned and distinguishes full acknowledgement, definitely no write,
acknowledged-prefix/definitely-unwritten suffix, acknowledged-prefix/potentially-
written suffix and unclassified failure. All three acknowledgement-bearing
outcomes advance the acknowledged prefix; uncertain output requires reconciliation
or declared idempotency. No learning replay or newer-model recalculation is
permitted.

### B freshness

`RlsServing32` stores only converted weights. The caller maintains
`served_through`, `serving_identity` and the learning watermark
separately, and selects and enforces the freshness policy.
`FrozenSelected` and `LatestEligible` are caller-protocol concepts
illustrated by [`tests/support/linear_execution.rs`](../../../../tests/support/linear_execution.rs)
and [`examples/linear_execution.rs`](../../../../examples/linear_execution.rs);
they are not public RLS API types. The rules below describe that caller
protocol.

Every B workflow must explicitly select `FrozenSelected { serving_identity }` or
`LatestEligible`; omission is an error. `FrozenSelected` pins a snapshot and does
not claim latest state. `LatestEligible` requires `served_through ==
learning_watermark` for the eligible pre-prediction prefix; same-time `L(t)` labels
are excluded. Labels released later in the same phase are not required until a
later cutoff. Conversion may be deferred until just before the prediction phase,
but it cannot be skipped; one conversion of the latest committed state suffices
when no prediction observed an intermediate snapshot. `serving_identity` is opaque
and is not compared with a watermark. If conversion fails, the f64 progress remains
committed, the old snapshot remains intact, `served_through` is unchanged, and a
fresh-requiring prediction is blocked. Retrying conversion must not repeat the
update.

Streaming and grouped prediction are caller-owned compositions of the selected
single prediction; no public RLS group-prediction API is added. `process_stream`
is the ordinary strict path: it stops at the first model failure and retains the
committed prefix. Explicit `process_stream_continuing` instead reports model
failures to the caller and keeps later successes; it never auto-replays an
earlier failure.

This is a semantics description only. No evaluation framework is added.

### Failure taxonomy

The eleven categories below distinguish expected data/regime conditions, numerical
guards, and hard errors. Categories that have no `RlsError` representation are
**observational/statistical** and must not be promoted to new error variants.

| # | Category | Signal | Class | Intended action |
|---|---|---|---|---|
| 1 | Insufficient excitation | large `P`, slow/biased `w`, large prequential error | Expected data/regime | Monitor; adjust `λ`/design |
| 2 | Rank deficiency (exactly unexcited direction) | weight frozen; `λ<1` `P_ee` inflates | Expected data | Data responsibility; `λ<1` may eventually guard |
| 3 | Severe conditioning | large `κ(A_t)`; rising residual before prediction fails | Numerical (observation) | Rescale features; no auto-normalisation |
| 4 | Dynamic-range limitation | `λ=1`, large `N`, `P→0`; gradual error growth | Numerical (observation) | Bound horizon or use `λ<1` |
| 5 | Numerical cancellation | `P` loses relative accuracy at high disparity | Numerical (observation) | Feature-scale policy |
| 6 | Denominator failure | `RlsError::InvalidDenominator` | Numerical guard | Reject + preserve; investigate — not automatically a bug |
| 7 | Non-finite candidate / overflow | `RlsError::NonFiniteCandidate` | Numerical guard | Reject + preserve; reset if persistent |
| 8 | Invalid input | `RlsError::NonFiniteInput`, `RlsError::DimensionMismatch` (features) | Hard caller/API error | Reject input; caller fixes |
| 9 | Invalid parameter/state | `RlsError::ZeroDimension`, `InvalidForgettingFactor`, `InvalidInitialCovariance`, `DimensionMismatch` (state) | Hard config/API error | Reject; caller fixes |
| 10 | Genuine implementation defect | symmetry residual `≠ 0`; non-finite **committed** state; broken atomicity; wrong trajectory on validated input | Implementation defect | Escalate; code change required |
| 11 | Non-finite prediction output | `RlsError::NonFiniteOutput` (ordinary and checked prediction) | Numerical guard at the serving boundary | Reject output without substitution; supplied state is unchanged. Investigate operands, state and representability; the guard neither establishes state finiteness nor diagnoses the cause. |

`RlsError::DimensionMismatch` serves both input (#8) and state (#9); the
validation order decides the context. A genuine defect (#10) is tied only to
actual invariant violations, never to a statistical miss or a guard.

### Guarantee boundary

| Property | Type | Evidence | Guarantee? |
|---|---|---|---|
| `w_t` minimises `J_t` (up to `f32` error) | Mathematical | D1–D4 literal oracle | Yes (definition) |
| Atomic coupled `(w,P)` commit | Implementation | D1/D4 atomicity tests | Yes |
| Failed update preserves committed state bitwise | Implementation | D1/D4 | Yes |
| Ordered sequential/chunk semantics | Implementation | D4 | Yes |
| `λ=1` final-fit permutation invariance | Mathematical | D4 | Yes |
| `P` symmetry exactly `0.0` residual | Numerical | R1–R4 | Yes |
| Finite committed state or rejection | Numerical | R1–R4 | Yes |
| Numerical accuracy inside tested envelope | Numerical | R1–R4 | Within envelope only |
| Uniform scaling similarity with `δ_s = δ/s²` | Mathematical/Numerical | R3/R4 | Within tested envelope |
| Convergence under assumptions | Statistical | R2 | Only under [statistical assumptions](#statistical-assumptions) |
| Unbiasedness under exogeneity | Statistical | `DERIVED` | Conditional only |
| Variance decreasing with memory | Statistical | R2 direction | Directional only |
| Persistent excitation / identifiability | Statistical | R1/R2 | **Not guaranteed** — user/data |

### Operating envelope

Expressed in four categories; none is a universal statement.

**Demonstrated envelope** (passed the registered tolerances in the cited stage):

- D1–D4: `D ∈ {1,2,4}`, `N ≤ 100`, `λ ∈ {1,0.9,0.99}`, `δ ∈ {1,1e3}`.
- R1: `D ≤ 4`, fully excited, partial, weak, and correlated designs;
  `δ ∈ {1,1e3,1e6}`; runs to `N ≈ 10⁴`.
- R2: `D ∈ {2,4}`, `N ≈ 1400`, bounded noise `σ ≤ 0.2`, `λ ∈ {1,0.9,0.95,0.99}`.
- R3: `D ∈ {2,4}`, `N ≤ 1000`; uniform matched scaling to `s = 1e5`; disparity
  `≤ 10`; `ρ ≤ 0.99`.
- R4 committed: `D ≤ 16`, `N ≤ 1000` (Track A `N = 64·D`), realised `κ ≤ 1e3`,
  `λ ∈ {1,0.99,0.9}`, disparity `≤ 10`, dense/correlated designs.
- R4 release-only diagnostics: `D ≤ 64`, `N = 10⁴`, `λ = 0.999/0.9999`,
  `s = 1000` at `D = 16`.

**Known boundary / failure behaviour** (recorded, outside the well-conditioned
fully excited envelope):

- Feature-scale disparity around ratio `100` in tested `λ=1`, small-`D`
  configurations: the covariance residual exceeds the registered tolerance while
  predictions remain small, with **no guard**; ratio `1000` produced
  `InvalidDenominator` guards.
- Exactly unexcited direction under `λ < 1`: `P_ee` inflates `≈ 1/λ` per step and
  eventually overflows to `NonFiniteCandidate` at the step predicted from
  `δ` and `λ`.
- `λ = 1` over long `N`: `P → 0` and parameter error grows gradually (dynamic
  range), distinct from `λ < 1`, which plateaus after `≈ 1/(1−λ)`.
- Weak excitation: the peak `P` grows as the weak-axis scale falls
  (finite-horizon evidence only).

**Unresolved regions** (do not infer from the above):

- decision-grade performance behaviour of the persistent-excitation streaming
  workload;
- real non-stationary data, drift models, and delayed labels;
- longer horizons and larger `D` than the released diagnostics;
- the exact disparity boundary as a function of `D` at matched conditioning
  (the R4 Track-A κ-dial limitation);
- any representation decision.

**Theoretical/derived expectations** (not measured guarantees):

- `κ(A) ≈ (s_max/s_min)²` for scale disparity; direct-solve forward error
  `≈ κ·eps` (RLS is a recursion, not a direct solve);
- `λ<1` data weight saturates (`Σλ^j → 1/(1−λ)`), so error should plateau;
- `λ=1` is the pooled objective and permutation-invariant;
- `P`, the denominator, and the guard behaviour are **noise-independent**;
- `v_i v_j == v_j v_i` in IEEE `f32`, hence exact symmetry.

### `f32` versus `f64`

The historical R1–R4 evidence remains bounded legacy **C** evidence generated by
the strict-`f32` recurrence; its measured envelopes, tolerances, allocation
counts, and timings are not transferred to A or B. C remains native `f32`
through configuration, state, updates, admission, and inference. Test-side
`f64` oracles and metrics are outside that production path.

A is a separate native-`f64` learner, not a widened C trajectory and not a
precision selector. The native-f64 discriminator test uses
`(x=1,y=0)` then `(x=1+2⁻²⁴,y=2²⁴)` with `D=λ=δ=1`: A produces
`w≈5592405.444444`, while quantized C produces `5592405.5`; the gap is greater
than `0.05`. B may round to the same serving coefficient while its source `w/P`
remain distinct and authoritative.

No runtime precision switch, configurable scalar framework, automatic
normalisation, preconditioning, or universal accuracy claim is added. Persistence
and `AllowLoss` remain deferred. See
[Major deferred decisions](#major-deferred-decisions).

### User and data responsibilities

Seqvex RLS cannot guarantee and the caller/data pipeline must supply:

- persistent excitation of the directions to be estimated;
- exogeneity (or an explicit, acknowledged bias);
- stationarity for `λ=1` and a drift rate compatible with `λ<1`;
- a feature-scale policy, including any normalisation;
- a suitable `λ` and `δ`, including the bias/variance trade-off;
- temporal integrity (ordering, causal labels, no leakage);
- handling of invalid or missing observations, and any retry/reset policy;
- uncertainty quantification — RLS exposes none;
- noise/variance expectations — only monotone directions are established.

### Production readiness and the optimization gate

This contract does **not** declare RLS production-ready. Remaining gates:

- decision-grade performance profiling of a persistent-excitation streaming
  workload, tied to a defined workload/service level;
- architecture review of where an optimised `P` buffer would live;
- any future numerical-representation decision;
- final production API review;
- measured optimization only after the above.

Shared-model / multi-stream execution is no longer a gate: the executor now
borrows the model immutably (`&Model`).

**OPTIMIZATION REMAINS CLOSED.** `O(D²)` complexity, the existing allocations,
the existing benchmark, known `f32` boundaries, or a theoretical SIMD benefit are
**not** sufficient reasons to optimize. Optimization requires, in order:
(1) the correctness gate, (2) the statistical-applicability gate, (3) the
architecture checkpoint, (4) decision-grade profiling, (5) an identified
bottleneck, and (6) a measured benefit. No exception.

## Micro-batch

RLS updates are ordered and state-dependent, so a bounded micro-batch must be an
ordered sequential fold — independent or parallel updates are invalid.

`Rls::process_batch_reference` is the RLS-local bounded reference batching
contract. The caller supplies `max_batch`; an oversized batch is rejected
before any transition and the supplied `State` is returned unchanged and
unvalidated; an empty batch returns the supplied `State` unchanged;
observations are folded strictly in order with `Rls::update`, stopping at the
first failure and returning `RlsBatchError::Transition` with the failed index,
the underlying `RlsError`, and the last committed `(w, P)`. There is no
independent or parallel update and no whole-batch rollback.

The foundation `process_batch` is the **unbounded** reference ordered fold
(`src/foundation/state`); it is not a bounded micro-batch executor and is not
the RLS bounded path.

## Measured evidence (#26)

Three evidence sets are recorded here and are not merged: the historical
fixed-observation foundation-fold baseline ([historical]), the release
batch-size sweep of the RLS-local bounded reference API ([new run], revision
`b63da4f`), and the accepted update-cost attribution evidence set (two release
captures; benchmark file blob `e7d3c39ee5d4dfb7cf76e26b39b7d6a5a4c30408`).
Historical values below are unchanged.

**Provenance mapping (F15).** The `RLS-QUALITY800` quality run is a candidate
working-tree run based on `e027eb1…`; the batch-size sweep records run-time
revision `b63da4f…`. Neither is current-HEAD execution, and candidate-to-delivered
source mapping is not established locally. Present-tense claims that depend on
those runs remain historical until that mapping is recorded; missing identities
are unresolved, not assumed equal.

### Historical baseline ([historical])

`cargo bench --bench rls`, release, median of 20 runs. The benchmark uses `λ = 1`
because it replays a single fixed observation vector.

With `λ < 1`, older observations receive geometrically less weight (`λ^{t−i}`),
and the covariance can grow in directions the input never excites: the
information matrix `A_t = λ A_{t−1} + x_t x_tᵀ` decays by `λ` per step in any
unexcited direction, so `P_t = A_t^{−1}` grows without bound there. A repeated or
low-excitation input therefore produces covariance inflation. In finite precision
this ill-conditioning eventually yields non-finite values (overflow), at which
point the implementation's denominator/candidate finiteness guards reject the
update. Those guards are implementation-level numerical protections, not a
statement that `λ < 1` is invalid. The update path and its `O(D²)` work are
unchanged; the correctness tests cover `λ < 1` over varying, exciting inputs.

This historical table keeps the benchmark's original `bounded-fold` label for
the foundation **unbounded** ordered fold (`src/foundation/state::process_batch`,
consuming owned observations). It is **not** the RLS-local bounded reference API
`Rls::process_batch_reference`, which is measured separately below; historical
values are unchanged and are not attributed to the new API.

| features | path | ns/obs | allocs/obs | bytes/obs |
|---:|---|---:|---:|---:|
| 8 | reference | 231.9 | 5.000 | 384 |
| 8 | streaming | 227.4 | 5.000 | 384 |
| 8 | bounded-fold | 240.3 | 6.000 | 416 |
| 32 | reference | 2255.8 | 5.000 | 4608 |
| 32 | streaming | 2268.4 | 5.000 | 4608 |
| 32 | bounded-fold | 2269.1 | 6.000 | 4736 |
| 128 | reference | 34952.7 | 5.000 | 67584 |
| 128 | streaming | 34622.8 | 5.000 | 67584 |
| 128 | bounded-fold | 34836.9 | 6.000 | 68096 |
| 256 | reference | 139636.4 | 5.000 | 266240 |
| 256 | streaming | 139734.8 | 5.000 | 266240 |
| 256 | bounded-fold | 141066.1 | 6.000 | 267264 |

Findings, stated without overclaiming:

- The reference is **not** allocation-free, unlike linear regression. Every
  observation returns a new `D×D` candidate `P'`, so the value-returning
  `StateModel` contract costs a steady **5 allocations/observation** dominated by
  `P'`; bytes/observation scale with `D²` (`384` at `D = 8`, `266240` at
  `D = 256`). Committed state is `D + D²` scalars (`288` bytes at `D = 8`,
  `263168` bytes at `D = 256`).
- Streaming is **not faster** than the direct reference (differences are within
  run noise); it is the same generic `update` path driven through the executor.
  Lower latency was never claimed for the streaming wrapper.
- The foundation (unbounded) ordered fold is **not faster** either, and costs
  one extra allocation/observation because it consumes owned observations (the
  batch is cloned to feed it). These historical numbers describe the foundation
  fold; the bounded RLS micro-batch is `Rls::process_batch_reference`, retained
  as a semantically correct capability rather than a performance claim.
- Latency scales roughly with `D²` (`232 ns` at `D = 8` to `140 µs` at
  `D = 256`), consistent with the covariance update dominating.

These timings do not prove that covariance arithmetic dominates the complete
update; the `O(D²)` statement is a complexity interpretation, not a measured
component decomposition.

The measured `O(D²)` candidate allocation is the RLS-specific evidence. A future
double-buffered `P` could remove it, but **where the second buffer lives**
(model vs stream vs external) is the unresolved ownership question; a workspace
is deliberately not introduced here. Any such optimization requires CRITICAL
ARCHITECTURE REVIEW.

The 10,000-observation test checks weight and covariance finiteness after every
update. The scalar reference advances at every iteration. After the loop, the
final state is compared bitwise with that reference, and the final covariance is
checked for exact symmetry.

### Release batch-size sweep ([new run], recorded run-time revision `b63da4f`)

Release run `cargo bench --bench rls -j 2` at the recorded run-time revision
`b63da4f056c24b3475daf1adaf8ea1655060e827` (branch `rust-development`, clean
working tree), `env os=linux arch=x86_64 profile=release parallelism=20`, 20
normalized measurement windows per cell, single machine (12th Gen Intel Core
i7-12700H, 20 logical CPUs), rustc/cargo `1.97.1`, Linux
`6.18.40.1-microsoft-standard-WSL2`. The run-time revision, toolchain, and
working-tree status were captured in the run metadata (from `git rev-parse HEAD`
and the same-session `git status`), not inferred. `SEQVEX_EVIDENCE_ONLY` was
unset, so the full benchmark executed.

Full-horizon numerical validation passed **before** any timing: `D = 8`
obs `209920` (102 wrap crossings) and `D = 32` obs `168960` (82 wrap crossings).
The release validator aborts on the first failed update or non-finite state;
there was no reset, skip, retry, or shortened horizon. Matrix: `λ = 0.999`,
`D ∈ {8, 32}`, `B ∈ {1, 8, 32, 128}`, `outer = 128`
(`work_per_call = OUTER = 128`). `grouped` is
`StreamingExecutor::process_one`; `bounded-ref` is `Rls::process_batch_reference`;
`foundation-fold` is the foundation `process_batch` cloning control, labelled
separately.

Fixture limitation: one deterministic persistent-excitation observation is
replayed cyclically (period `2048`), so this is a fixed-target cyclic-replay
grouping-cost experiment, not input-distribution performance and not a claim of
statistical applicability. `ns/obs`, `p95`, `IQR`, `obs/s`, `allocs/obs`, and
`bytes/obs` are the harness's measured values; `p95`/`IQR` describe variability
across the normalized measurement windows, **not** individual-call or event
latency; `bytes/obs` is allocator allocation/reallocation traffic, **not**
live/peak memory. `derived ns/batch = median × B` is **harness-derived**.
Committed payload is the **calculated** `(D + D²) × 4` bytes.

**D = 8** (`outer_invocations/run` = 32, `timed_obs` = 4096):

| path | B | ns/obs | p95 | IQR | obs/s | allocs/obs | bytes/obs | derived ns/batch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grouped | – | 226.2 | 233.1 | 4.4 | 4420739 | 5.000 | 384.0 | – |
| bounded-ref | 1 | 228.4 | 242.3 | 3.6 | 4379147 | 5.000 | 384.0 | 228.4 |
| bounded-ref | 8 | 230.3 | 236.0 | 4.2 | 4341853 | 5.000 | 384.0 | 1842.5 |
| bounded-ref | 32 | 226.9 | 233.5 | 8.0 | 4407087 | 5.000 | 384.0 | 7261.0 |
| bounded-ref | 128 | 227.3 | 234.1 | 1.4 | 4399396 | 5.000 | 384.0 | 29094.9 |
| foundation-fold | 1 | 227.6 | 246.8 | 8.1 | 4393525 | 6.000 | 416.0 | 227.6 |
| foundation-fold | 8 | 238.5 | 368.3 | 12.9 | 4193057 | 6.000 | 416.0 | 1907.9 |
| foundation-fold | 32 | 239.1 | 253.1 | 8.3 | 4182003 | 6.000 | 416.0 | 7651.8 |
| foundation-fold | 128 | 247.0 | 252.7 | 5.6 | 4048371 | 6.000 | 416.0 | 31617.7 |

**D = 32** (`outer_invocations/run` = 16, `timed_obs` = 2048):

| path | B | ns/obs | p95 | IQR | obs/s | allocs/obs | bytes/obs | derived ns/batch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| grouped | – | 2330.0 | 2399.2 | 66.8 | 429181 | 5.000 | 4608.0 | – |
| bounded-ref | 1 | 2197.7 | 2273.1 | 89.2 | 455019 | 5.000 | 4608.0 | 2197.7 |
| bounded-ref | 8 | 2252.8 | 2279.0 | 25.4 | 443897 | 5.000 | 4608.0 | 18022.2 |
| bounded-ref | 32 | 2244.2 | 2285.0 | 39.0 | 445597 | 5.000 | 4608.0 | 71813.7 |
| bounded-ref | 128 | 2296.5 | 2404.9 | 77.0 | 435439 | 5.000 | 4608.0 | 293956.2 |
| foundation-fold | 1 | 2275.3 | 2882.4 | 212.3 | 439506 | 6.000 | 4736.0 | 2275.3 |
| foundation-fold | 8 | 2275.2 | 2298.4 | 19.8 | 439515 | 6.000 | 4736.0 | 18201.9 |
| foundation-fold | 32 | 2282.6 | 2366.2 | 49.3 | 438094 | 6.000 | 4736.0 | 73043.7 |
| foundation-fold | 128 | 2184.2 | 2281.6 | 101.4 | 457840 | 6.000 | 4736.0 | 279573.7 |

Applying the harness materiality rule (`difference > 2·max(IQR)` AND
`difference > 5%·max(median)` → clearly measurable; exactly one → borderline/noisy;
neither → not materially different):

- Bounded-reference per-observation cost does not differ materially across
  `B ∈ {1, 8, 32, 128}` at either dimension. Grouping the bounded reference does
  not change `allocs/obs` (`5.000`) or `bytes/obs` (`384.0` at `D = 8`, `4608.0`
  at `D = 32`).
- Grouped streaming and the bounded reference do not differ materially, except
  `D = 32, B = 1`, which is borderline/noisy (2330.0 vs 2197.7 ns/obs).
- The foundation-fold cloning control meets the materiality rule only at
  `D = 8, B = 128` (247.0 vs 227.3 ns/obs; clearly measurable). `D = 8, B = 32`
  is borderline/noisy (difference `12.2` ns/obs against `2·max(IQR)` `16.6` and
  `5%·max(median)` `11.96`). At `D = 32, B = 128` the difference is `112.3`
  ns/obs against `2·max(IQR)` `202.8` and `5%·max(median)` ≈ `114.8`: neither
  threshold is exceeded, so it is **not materially different** under the rule in
  this capture; this does not establish equivalence or absence of a useful
  improvement. The foundation-fold control records `6.000` allocations/obs
  versus `5.000` for the bounded reference, with additional allocator-counted
  traffic of `32` bytes/obs at `D = 8` and `128` bytes/obs at `D = 32`.
- No clearly measurable grouping benefit is observed in this capture.

Limitations: fixed-target cyclic replay (period `2048`); `λ = 0.999`; single
machine; one capture with 20 windows and no independent repeat; background
editor/service processes were present (load average ≈ `1` before the run, and
the benchmark itself drove load to ≈ `4`). The measured numerical envelope is
`D ∈ {8, 32}` under the `λ = 0.999` persistent-excitation design; the
full-horizon validator traversed the complete intended trajectory with no guard
failure, but larger `D` remain subject to the finite-precision `λ < 1`
covariance-inflation envelope described above (`D = 128` is deferred). These
comparative outcomes are single-run **directional** evidence, not
acceptance-grade comparative performance conclusions.

The same run re-executed the unchanged `λ = 1` control, the decision-grade A/B/C
workloads, and the Category B evidence decomposition; those are not the subject
of this record.

The reference path is retained; optimization and profiling are deferred. This
run does not establish a CPU profile, a bottleneck identification, a universal
speedup, or production readiness, and it does not alter the RLS
production-readiness gates.

### Update-cost attribution evidence set (accepted)

Source identity: the uncommitted benchmark working file
`src/models/linear/rls/benches/rls.rs` had Git blob hash
`e7d3c39ee5d4dfb7cf76e26b39b7d6a5a4c30408`. The base commit is
`a1858bf9eff870b952b163c0228f91aa345ff6ee`; it is the branch point, not the
identity of the modified working tree. The set contains two release captures.
Both use `SEQVEX_RLS_UPDATE_ONLY=1`, `SEQVEX_CAPTURE=1`/`2`, with
`SEQVEX_RLS_VALIDATE_ONLY`, `SEQVEX_EVIDENCE_ONLY` and
`SEQVEX_LEGACY_DIAGNOSTICS` unset, `λ = 0.999`, `δ = 10^4`, `D ∈ {8, 32}`,
`W = 1000` warm-up and `H = 10000` measured updates per window, 20 windows per
`(row, precision, D)`. The captures permuted candidate order. Both reported
`CATALOG expected=800 observed=800 status=ok` and
`RETAINED records_emitted=888 records_total=888`.

Ordinary reproduction (release):

```bash
env -u SEQVEX_RLS_VALIDATE_ONLY -u SEQVEX_EVIDENCE_ONLY -u SEQVEX_LEGACY_DIAGNOSTICS \
  SEQVEX_RLS_UPDATE_ONLY=1 SEQVEX_CAPTURE=1 cargo bench --bench rls --locked
env -u SEQVEX_RLS_VALIDATE_ONLY -u SEQVEX_EVIDENCE_ONLY -u SEQVEX_LEGACY_DIAGNOSTICS \
  SEQVEX_RLS_UPDATE_ONLY=1 SEQVEX_CAPTURE=2 cargo bench --bench rls --locked
```

For the accepted captures the procedure was: build once with
`cargo bench --bench rls --no-run --message-format=json --locked`, select the
single `rls` compiler-artifact executable from Cargo's JSON output, record its
SHA-256, and execute that exact binary with the same environment.

The earlier capture pair lacked retained raw-window and warm-up records; it is
retained only as incomplete evidence and is not used for these figures.

Production successful-update baseline (`S-C` f32, `S-A` f64), median `ns/update`
[IQR] over 20 windows; `allocation-requests/update` counts wrapper
`alloc`+`realloc` requests and `requested-bytes/update` is requested payload:

| row | D | capture 1 | capture 2 | alloc-req/update | requested bytes/update |
|---|---:|---:|---:|---:|---:|
| S-C f32 | 8 | 266.2 [4.9] | 269.7 [11.6] | 5.000 | 384.0 |
| S-A f64 | 8 | 281.3 [4.2] | 303.3 [3.7] | 5.000 | 768.0 |
| S-C f32 | 32 | 2239.6 [38.0] | 2322.9 [48.4] | 5.000 | 4608.0 |
| S-A f64 | 32 | 2735.6 [65.6] | 2551.3 [58.7] | 5.000 | 9216.0 |

The production requested-byte figures equal the source-derived
`(D² + 4D) × scalar_bytes`; committed requested payload equals
`(D² + D) × scalar_bytes` (288/4224 bytes f32, 576/8448 f64). These are
requested-payload counters, not allocator-resident or physical memory, and the
wrapper request count is not a unique-allocation or allocator-internal count.

Complete candidates measured at the same boundaries:

| row | D | capture 1 | capture 2 | alloc-req/update | requested bytes/update |
|---|---:|---:|---:|---:|---:|
| U-Fused f32 | 8 | 220.4 [11.1] | 228.2 [8.7] | 3.000 | 320.0 |
| U-Sym f32 | 8 | 303.0 [8.1] | 313.5 [4.0] | 6.000 | 640.0 |
| U-Fused f64 | 8 | 309.8 [4.9] | 333.8 [9.4] | 3.000 | 640.0 |
| U-Sym f64 | 8 | 401.8 [5.4] | 411.8 [20.7] | 6.000 | 1280.0 |
| U-Fused f32 | 32 | 2119.0 [27.4] | 2139.1 [29.6] | 3.000 | 4352.0 |
| U-Sym f32 | 32 | 2015.5 [62.3] | 1979.9 [35.9] | 6.000 | 8704.0 |
| U-Fused f64 | 32 | 3658.4 [110.5] | 3566.9 [67.4] | 3.000 | 8704.0 |
| U-Sym f64 | 32 | 3549.2 [55.4] | 3466.6 [58.7] | 6.000 | 17408.0 |

Under the harness materiality rule (`|Δmedian| > 2·max(IQR)` and
`|Δmedian| > 5%·max(median)`), every cell was clearly measurable in both
captures with consistent direction. The favorable complete-update results are
`U-Fused` at f32 `D = 8` and f32 `D = 32`, and `U-Sym` at f32 `D = 32`; these
support only the scoped investigations at those cells. `U-Fused` at f64
`D = 8` and `D = 32` and `U-Sym` at f32 `D = 8`, f64 `D = 8` and f64 `D = 32`
were materially slower and do not support those investigations. Production RLS
is unchanged; these results support only the scoped investigations described
above. Component controls are isolated hypotheses, not complete-update evidence;
their timings are not subtracted from production to attribute arithmetic or
allocation cost. `U-Sym` retains the documented extra `D²` buffer/copy, which
biases its complete-update comparison against the symmetric change.

Qualification and limitations: single machine (12th Gen Intel Core i7-12700H,
20 logical CPUs, WSL2, CPU governor unavailable), release profile, two
order-permuted captures, window medians over 20 windows. Between-capture median
drift was up to about 7.8% for production and 7.8% for candidates; no cell
changed materiality classification or direction. `p95`/`IQR` describe variability
across the 20 windows, not individual-update tail latency. These are directional,
single-machine results. They do not establish production readiness or a
universal speedup, do not prove an allocation-versus-arithmetic causal split,
and do not complete production profiling or bottleneck attribution; the existing
optimization gate remains open.

The harness enforces strict per-row failure behaviour: every measured update
must succeed, count and identity invariants are checked, unexpected failures stop
the affected row and suppress its successful-update summary, and no reset, skip,
retry, or old-state substitution is used. Historical and batch-sweep values above
are unchanged and were recorded under the pre-correction harness; they are
retained as historical evidence, not re-derived or superseded by these captures,
and their `O(D²)` statements are complexity observations rather than measured
component decompositions.

### Precision-profile quality evidence (`RLS-QUALITY800`)

Candidate working-tree run based on `e027eb13454bf7d429184f37d1581f8c2da1cfbd`
(uncommitted implementation), verified with default Rust/Cargo `1.97.1` and
MSRV `1.85.1`, via `cargo run --locked --example rls_profiles -j 1`. This is historical/candidate
evidence, not current-HEAD execution; the candidate tree identity is not
available locally, so equality with delivered content is unresolved (F15). The
fixture uses `D=2`, `λ=1`, `δ=1000`, exactly 400 ordered training updates,
one frozen A state, one
one-time B conversion, and exactly 400 checked scored rows per profile over
rows 400–799 with no refit or scoring update.

| Profile | Training updates | Scored calls | MAE | R² |
|---|---:|---:|---:|---:|
| A native `f64` | 400 | 400 | `4.518996794317e-6` | `0.999999999973` |
| B `f64` learn / `f32` serve | 400 (A) | 400 | `4.525293214072e-6` | `0.999999999973` |
| C strict `f32` | 400 | 400 | `5.498211830854e-6` | `0.999999999961` |

Declared limits were A `MAE≤1e-5`, `R²≥1−1e−9`; B/C `MAE≤1e-4`,
`R²≥1−1e−6`. These are bounded fixture results, not universal accuracy or
production-readiness claims. The prior `1/δ=1e-3` dominates the small A error;
B additionally includes feature and weight serving quantization, and C includes
native `f32` generation and recurrence.

## Major deferred decisions

- Shared-model / multi-stream execution (the former `&mut M` question) is now
  supported by the immutable-borrow executor; where an optimized `P`
  double-buffer would live, if optimization is ever justified, remains deferred
  and requires a workspace decision.
- Persistence/checkpoint identity and round-trip across profiles remain
  deferred; no serialized learner or serving format is introduced.
- `UnderflowPolicy`/`AllowLoss` for B conversion remains deferred. A nonzero
  coefficient that rounds to zero is rejected in this package.
- Full PSD certification, covariance repair, conditioning diagnostics,
  variable/adaptive forgetting, ridge extensions, and UD/square-root forms
  remain deferred. Admission is structural/finite/symmetric only.
- Numerical performance envelopes for A/B, optimized covariance buffers, and
  any production precision selection remain open. C's historical `f32` evidence
  is preserved as bounded legacy evidence.

## Examples

Learning uses `Rls::update` on one supervised observation at a time.
`Rls::process_batch_reference` groups ordered updates and returns the final
state. `StreamingExecutor::process_one` manages learning-state transitions;
checked prediction remains an explicit caller operation before the current
target is consumed.

- [`examples/rls_learn.rs`](examples/rls_learn.rs) — deterministic,
  self-contained synthetic regime-switch demonstration
  (`cargo run --example rls_learn`). It learns a prefix through public
  `update` calls and scores later rows with `predict_checked`; no external
  files or network.
- [`examples/rls_trump_approval.rs`](examples/rls_trump_approval.rs) —
  real-data validation on a caller-supplied CSV
  (`cargo run --example rls_trump_approval --all-features -- examples/data/trump_approval.csv`). Its `f64`
  standardizer is mixed-precision legacy preprocessing, **not strict C**.
- [`examples/rls_profiles.rs`](examples/rls_profiles.rs) —
  deterministic in-memory `RLS-QUALITY800` for A/B/C
  (`cargo run --example rls_profiles`). It performs exactly 400 ordered
  training updates per learner, freezes the states, converts A once into B's
  independent snapshot, and makes exactly 400 checked predictions per profile
  over rows 400–799 with no refit or scoring update. It also embeds caller
  collect/accept failure tests.

### Real-data example (`rls_trump_approval`)

The example reads a local CSV from the path supplied by the caller.
It performs no network access.

Input requirements:

- Requires exactly seven CSV columns, parsed by header name (order-independent):
  `ordinal_date`, `five_thirty_eight`, `gallup`, `ipsos`, `morning_consult`,
  `rasmussen`, `you_gov`. Missing, duplicate, and unexpected headers, missing
  fields, malformed values, and non-finite numeric values are rejected.
- Model inputs are the five polling features plus a generated intercept:
  `[gallup, ipsos, morning_consult, rasmussen, you_gov, 1.0]`. The target is
  `five_thirty_eight`. `ordinal_date` is metadata used for chronology and
  labels and is excluded from the model features.
- First 400 observations are the learning prefix; remaining rows are scored
  prequentially. Polling features are standardized with a **population**
  standard deviation computed from the first 400 rows only
  (`mean = Σx/N`, `variance = Σ(x−mean)²/N`, `scale = sqrt(variance)`).
  The transformation is frozen for the whole run. Scaling arithmetic is
  `f64`; model features are `f32`, with a finiteness re-check after conversion.
  Zero or non-finite scales and non-finite standardized values are rejected
  as preprocessing/conversion failures before submitting the affected feature
  vector to RLS.
- Configuration: `delta = 1000`, lambda cases `1.0` and `0.95`, each starting
  from its own `initial_state()`. For each scoring row the example calls
  `predict_checked` on the previously committed state, records the prediction,
  then commits the next state only after a successful `update`.
- Any parse, preprocessing, prediction, or update failure stops the run with
  row/date/call-kind context and a non-zero exit. There is no silent recovery,
  skipping, retry, or reset.
- Automated example tests use synthetic temporary CSVs by default and do not
  read the real dataset unless explicitly requested. The example also carries two
  opt-in `#[ignore]`d real-data tests:
  - `tests::bounded_reference_matches_repeated_updates_on_real_prefix` reuses the
    same reader and frozen prefix-only scaler on rows 1–400 and asserts bitwise
    equality of every weight and covariance entry between repeated `Rls::update`
    and bounded `Rls::process_batch_reference` (chunks of 50, `lambda = 1.0` and
    `0.95`) at the equal start and every 50-row boundary through row 400.
  - `tests::frozen_prediction_matches_between_single_and_grouped_on_real_holdout`
    reuses the same reader and scaler, prepares the held-out features once, learns
    one frozen state per lambda, and compares one-at-a-time with caller-bounded
    grouped checked predictions (limit 50) over the held-out rows in order. It
    checks each path against the expected CSV row/date sequence and compares every
    prediction with `to_bits()` for `lambda = 1.0` (no exponential forgetting) and
    `0.95`.

  These are evidence for the example-local caller composition in the existing
  mixed-precision `f64` scaler / `f32` RLS workflow. They are not independent
  numerical verification of the RLS kernel, A/B real-data coverage,
  `StreamingExecutor` coverage, publication evidence, performance evidence, or
  live feature/label-timing evidence. Real-data verification requires explicitly
  running the selected opt-in test against the supplied CSV.

The repository includes `examples/data/trump_approval.csv`. See the
[example dataset documentation](../../../../examples/data/README.md)
for its source, attribution, snapshot identity and reproduction instructions.

The evaluated decompressed snapshot contains 1001 data rows and has SHA-256
`aef188d04b606270e9590013282e2ede3f5f92edae1106d85d3defa483189cb0`.
The example checks header names, finiteness, strict chronology, and minimum row
count; it does not require that checksum or an exact 1001-row input.

The frozen-prediction test derives all counts and group sizes from the supplied
input. The pinned snapshot’s 1001 data rows, 601 held-out rows, and
twelve-full-plus-one-short grouping are fixture facts, not acceptance
requirements. If the supplied CSV does not match the documented snapshot
hash/provenance, report the run as supplied-CSV evidence with its observed hash
and counts, not as pinned-snapshot evidence.

### Recorded run on the supplied snapshot

On the observed 1001-row snapshot (400 learning rows, 601 scoring rows), over the
identical scoring rows:

| Predictor | MAE | RMSE |
|---|---|---|
| RLS `λ = 1.0` | 0.553289 | 0.687858 |
| RLS `λ = 0.95` | 0.286406 | 0.378739 |
| Expanding target mean | 1.496969 | 1.659610 |
| Previous target | 0.133948 | 0.208678 |
| Raw polling mean | 0.588404 | 0.731256 |

These reported evaluation results are bounded to that snapshot and protocol,
not general guarantees. In this evaluation, previous-target prediction
performed best. This reconstructs an aggregate approval estimate from polling
features; it is not political forecasting and not a reproduction of a River
model benchmark. Existing production-readiness and optimization gates remain
unchanged.

## Current tests / specification

- [`tests/rls.rs`](tests/rls.rs): integration target `rls`. The test
  modules under `tests/rls/` add A/B/C API/visibility, admission precedence,
  independent same-order scalar controls, literal weighted-objective checks for
  every nonempty named prefix, `RLS-ORDER4`, both orders of `RLS-PERM30-A/C`,
  B conversion/serving bounds, failure/prefix/continuation, native-f64
  discrimination, conversion boundaries, and caller collector/handover tests.
- [`profiles.rs`](profiles.rs): module-local private-state tests cover
  `SourceNonFinite`, malformed shapes, dimension-before-NaN precedence, and
  unchanged source/active bytes. They do not expose an invalid-state constructor.
- [`examples/rls_profiles.rs`](examples/rls_profiles.rs): embedded
  `RLS-QUALITY800` and caller-protocol tests.
- [`examples/rls_trump_approval.rs`](examples/rls_trump_approval.rs): embedded
  synthetic example tests, plus two opt-in `#[ignore]`d real-data tests:
  real-prefix single-row/bounded learning equivalence and frozen-prediction
  single-vs-grouped equivalence.

Run the embedded tests explicitly with
`cargo test --locked --example rls_profiles --all-features` and
`cargo test --locked --example rls_trump_approval --all-features`.
The default example test suite uses synthetic fixtures. Two additional
real-data equivalence tests are opt-in. By default, they read the repository
snapshot at `examples/data/trump_approval.csv`. Set `SEQVEX_TRUMP_CSV`
to use a different local CSV that satisfies the input requirements.

```sh
cargo test --locked --example rls_trump_approval --all-features -- \
  --ignored bounded_reference_matches_repeated_updates_on_real_prefix

cargo test --locked --example rls_trump_approval --all-features -- \
  --ignored frozen_prediction_matches_between_single_and_grouped_on_real_holdout
```

A missing CSV fails the selected opt-in test with a path-specific
diagnostic. The default test suite remains independent of the real-data
snapshot.
