# Regression bagging

`models::ensemble::bagging` provides one homogeneous Decision Tree bag and one
separate homogeneous OLS bag. Both use the same bagger-local sequential fit
orchestration and checked mean.

For M fitted members the prediction is the arithmetic mean, ŷ(x) = (1/M) Σₘ fₘ(x). See **Mean** for the checked evaluation. Choose one learner per bag. The [Decision Tree](../../trees/decision_tree/README.md) fits splits and leaf values. [OLS](../../linear/ols/README.md) fits coefficients by column-pivoted QR. Sampling determines each member’s training rows. The bag averages predictions, not coefficients.

The [mandatory training-to-inference contract](../../../../docs/DEVELOPMENT.md#model-training-and-valid-inference--mandatory) applies to regression bagging. Each member must learn from its selected training observations. Serving uses the fitted ensemble and its applicable checked conversion.

## Public API and configuration

```rust
use seqvex::models::ensemble::bagging::{
    BaggingLimits, BaggingSpec,
    DecisionTreeBag, DecisionTreeBag64, DecisionTreeBagError,
    OlsBag, OlsBag64, OlsBagError,
};
use seqvex::preprocessing::sampling::{SampleMethod, SampleUnit, SamplingMode};
```

Construct `BaggingSpec::new(members, mode, sample_size, base_seed, fold_id)`.
The specification controls ensemble size, sampling method and sample size,
and supplies the seed and fold identity used for member sampling. Use
`with_limits` for `BaggingLimits` and `with_support_cutoff` for an optional
declared support cutoff.

| Profile | Decision Tree | OLS |
|---|---|---|
| A | `DecisionTreeBag64::fit` | `OlsBag64::fit` |
| B | `DecisionTreeBag::fit_from_f64` | `OlsBag::fit_from_f64` |
| C | `DecisionTreeBag::fit_f32` | `OlsBag::fit_f32` |

Each fit receives feature rows, targets, sampling units, the bagging
specification and the applicable learner configuration. Decision Tree uses
`TreeFitConfig`. OLS uses `FitConfig64` for A/B and `FitConfig32` for C.
Profile B also requires an explicit learner-specific underflow policy.

Use `predict` for one observation or `predict_batch` for ordered observations
with an explicit prediction limit. Inspect `DecisionTreeBagError` or
`OlsBagError` for the applicable fitting, conversion and prediction failures.

## Profiles

| Profile | Fit | Serving |
|---|---|---|
| A | f64 | f64 |
| B | f64, checked conversion | f32 |
| C | strict f32 | f32 |

Profile B constructors require an explicit underflow policy. `Reject` is the
recommended deployment policy; `AllowLoss` is explicit.

## Sampling

- Tree A/B: identity, without-replacement, with-replacement, and sequential
  bootstrap through the shared f64 sampler.
- Tree C: identity and the integer methods through the shared f64 sampler;
  `Default` and explicit sequential bootstrap use the strict sampler with
  `SequentialLimits` derived from the caller's `BaggingLimits`
  (`max_units`/`max_support_spans`/`max_endpoint_scratch_bytes`/
  `max_expanded_rows_per_member`/`max_total_sequential_work`). When the draw
  count or a unit's covered span exceeds the compact `2^24` domain, that fit is
  dispatched to the internal wide sampler (`sample_training_sequential_wide`);
  compact replay is preserved.
- OLS: identity and explicit without-replacement only.
- Resampling is opt-in; shuffle is off by default.

The bagger runs its preflight before any member fit and before the member-vector
reservation: checked aggregate sequential work (the saturated M8
`TotalSequentialWorkExceeded { computed: u128, limit }` report is retained), then
the per-member expanded budget with an aggregate `usize`-overflow check, then a
fallible member-vector `try_reserve` (M9 `AllocationFailed { buffer, bytes }`),
then each member's sampler, then the member fit. A member-vector refusal wins
over the sampler (`WideCountUnsupported`) with zero draws and zero member fits.
Sampler errors are wrapped in `BaggingError::Sampling(..)`. A failed candidate is
never published. Expanded-row arithmetic is checked: equality at
`max_expanded_rows_per_member` passes, a representable over-limit result is
`ExpandedRowsExceeded`, and a checked-arithmetic overflow (per-member, or the
aggregate `members × per-member` `usize` overflow) is `ExpandedRowsOverflow`.
The member ceiling is `u32::MAX`; `fold_id` and `member` remain `u32`-width, and
their width failures precede the sampler.

Supply equally sized feature-row and target slices. Target `i` belongs to
feature row `i`. Use finite training values, a consistent feature dimension
and the same feature order and compatible preprocessing at fitting and
serving. All fitted members must agree on the serving feature dimension.

Construct sampling units from eligible training observations only. For
temporal data, respect feature and target availability at the fitting cutoff,
fit preprocessing on eligible training data and exclude held-out rows from
training units. Each member inherits its learner's assumptions. Bagging adds
no universal IID requirement and does not establish statistical validity or
prevent leakage.

The caller owns eligibility, cutoff, outcome provenance and held-out
membership. `support_cutoff: Option<i64>` validates declared support ends
when supplied. An end equal to the cutoff passes. A source range whose end
exceeds the input reports the first invalid row, `max(start, len)`, in
`SourceRowOutOfRange`.

Sequential bootstrap requires units from one sequence. See the shared
[sampling rules](../../../preprocessing/sampling/README.md) and
[randomness contract](../../../../docs/RANDOMNESS.md) for sampling semantics,
draw ownership and replay boundaries.

## Publication and prediction

A candidate is returned only after every member fits and every required
conversion succeeds. A failure reports the member and source error and leaves
the caller's active bag untouched. `retained_bytes()` returns the exact
validated logical serving-payload total established during construction.

Prediction is all-or-nothing. On success, outputs are returned in input order.
On failure, the first failing row stops evaluation, no predictions are
published, and the typed error carries the zero-based row index, member index
where applicable, and `evaluated_rows`. A combined-mean failure reports the
aggregation stage and no member index.

Both bag families are immutable in-memory serving models after fitting.
They support batch fitting and explicit refitting, scalar prediction and
ordered batch prediction. No streaming `StateModel` adapter, incremental
update, warm start, partial resume, checkpoint or durable restore format is
provided. Incorporating newly eligible training data requires a fresh fit
over the caller's chosen training set.

## Mean

The reviewed mean uses the two-component residual sequence, outward-rounded
residual intervals, single fused `div_up_pos`, exact-zero witness precedence,
and signed-zero rules. Accuracy targets are `2^-40` relative for f64, `2^-20`
for f32, and `2η` absolute for subnormal/zero results. Rust 1.85-compatible
adjacent-float helpers are local; the standard `next_up`/`next_down` methods are
not required.

## P9 seeds

`member_seed = BAGGING_MEMBER_DOMAIN ^ base_seed ^ ((fold_id << 32) | member_id)`
with `BAGGING_MEMBER_DOMAIN = 0x1060_0000_0000_0001`. Fold IDs use
`TimeFold::scheduled_id`; row folds use the full enumeration index. Replay is
same-executable; cross-release, cross-toolchain, and cross-precision equality
are not promised.

## Member order and sampler use

Members are fitted in ascending member index order. Each member starts a fresh
shared-sampler generator from its derived P9 seed, selects units before any
rows are expanded, and uses shuffle disabled. Repeats selected by the sampler
are passed to the fitter intact.

## Example

The [runnable example](../../../../examples/bagging_regression.rs) generates
24 rows with features `[index, index % 5]`. The target is `1.0` for rows
0–11 and `3.0` for rows 12–23. Four Decision Tree members sample with
replacement from training units 0–17. Rows 18–23 are held out.

`test_mae` is the mean absolute error over those six held-out rows.
`retained_bytes` reports the validated logical serving payload for this
build. The example checks a small constructed case and does not establish
generalization or a platform-independent memory guarantee.

`cargo run --locked --example bagging_regression` fits a Profile B candidate on
an ordered training split with explicit `TreeUnderflowPolicy::Reject`, publishes
it only after checked conversion, and predicts the fixed holdout:

```text
members=4 retained_bytes=416 holdout_rows=6 test_mae=0.000000
```

## Validation and records

[#106](https://github.com/Skybrique/seqvex/issues/106) identifies the approved design and plan as retained in review records. The following links describe the assessed scope.

- [E0-17 Tree C integer-mode sampling coverage](https://github.com/Skybrique/seqvex/issues/106#issuecomment-7221194449).
- [E0-27 S9b release evidence](https://github.com/Skybrique/seqvex/issues/106#s9b-release-evidence-e0-27),
  measured on the recorded x86-64 Linux workload and host. Those results are
  descriptive for that workload and executable, not a cross-platform or universal
  guarantee.
- [S10a acceptance under the revised numerical scope](https://github.com/Skybrique/seqvex/issues/106#issuecomment-7241327534),
  tied to `3989895` and landed at `fcd9d11`.

See the [S10b acceptance record](https://github.com/Skybrique/seqvex/issues/106#issuecomment-7249204209) for the accepted scope and verification evidence.
