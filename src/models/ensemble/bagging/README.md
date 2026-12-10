# Regression bagging

`models::ensemble::bagging` provides one homogeneous Decision Tree bag and one
separate homogeneous OLS bag. Both use the same bagger-local sequential fit
orchestration and checked mean.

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

The caller owns eligibility, cutoff, outcome provenance, preprocessing, and
held-out membership. `support_cutoff: Option<i64>` validates declared support
ends when supplied; an end equal to the cutoff passes. A source range whose end
exceeds the input reports the first invalid row, `max(start, len)`, in
`SourceRowOutOfRange`.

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

`cargo run --locked --example bagging_regression` fits a Profile B candidate on
an ordered training split with explicit `TreeUnderflowPolicy::Reject`, publishes
it only after checked conversion, and predicts the fixed holdout:

```text
members=4 retained_bytes=416 holdout_rows=6 test_mae=0.000000
```

## Current checkpoint

The pre-#103 slice delivers S0–S5 and the independent S7/S8/S9a work. Tree Profile C
sequential bootstrap uses the landed strict-`f32` sampler. Accepted evidence:

- [E0-17 Tree C integer-mode sampling coverage](https://github.com/Skybrique/seqvex/issues/106#issuecomment-7221194449).
- [E0-27 S9b release evidence](https://github.com/Skybrique/seqvex/issues/106#s9b-release-evidence-e0-27),
  measured on the recorded x86-64 Linux workload and host. Those results are
  descriptive for that workload and executable, not a cross-platform or universal
  guarantee.
- [S10a acceptance under the revised numerical scope](https://github.com/Skybrique/seqvex/issues/106#issuecomment-7241327534),
  tied to `3989895` and landed at `fcd9d11`.

See the [S10b acceptance record](https://github.com/Skybrique/seqvex/issues/106#issuecomment-7249204209) for the accepted scope and verification evidence.
