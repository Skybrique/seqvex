# Extra Trees Regression

Serial, dense-numeric, scalar squared-error regression with random feature
subsets and one random threshold per selected feature. This is an
algorithm-local trainer; it is not a generic tree trainer and it does not claim
upstream parity.

The [mandatory training-to-inference contract](../../../../docs/DEVELOPMENT.md#model-training-and-valid-inference--mandatory) applies to Extra Trees regression. Randomized fitting must produce a learned forest for inference. A reproducible example demonstrates its declared workflow without establishing predictive quality for other datasets or operating regimes.

## Learning rule

Run `cargo run --locked --example extra_trees_regression` from the repository root. The [example](../../../../examples/extra_trees_regression.rs) prints the row count, member count and finite A/B/C predictions. See [#118](https://github.com/Skybrique/seqvex/issues/118) for delivery and [#121](https://github.com/Skybrique/seqvex/issues/121) for observed-data validation. Finite predictions alone do not establish predictive quality.

The [teaching CSV](../../../../examples/data/displacement_time_offset.csv)
contains eight rows with `DisplacementMeters` as the single feature and
`TimeOffsetSeconds` as the target. The example uses
`ExtraTreesSpec::new(8, 1, 4, 1, 0x1180_0101, 0)`, validates the fitted
A and C forests and the checked B conversion, and predicts at `3.0`.
The output reports row and member counts and one prediction per profile.
The fixture is a workflow demonstration rather than an observed-data
validation dataset.

Every member starts from the same caller-supplied eligible rows, each used once.
There is **no bootstrap, row shuffle, weighting, missing-value routing,
categorical interpretation, or classification path**. A row-sampled variant
would need a separate learning and temporal-validity decision.

Supply equally sized feature-row and target slices with consistent feature
dimensions and finite values. Each target corresponds to the feature row
at the same index. The caller selects the training dataset before fitting.
For temporal data, respect feature and target availability at the fitting
cutoff, fit preprocessing only on eligible training data and exclude
held-out observations. Preserve feature order and compatible preprocessing
when serving. Randomized tree construction does not prevent leakage or
establish statistical validity.

At each non-stopped node:

1. The target pass computes the node's label purity, bit-identity flag and
   retained value, and the accumulator width.
2. The feature-extrema pass finds each feature's numeric `[lo, hi)` range.
   Constants do not participate and consume no draws; `-0` and `+0` compare
   equal and zero endpoints are canonicalised to `+0`.
3. `k` varying features are selected without replacement by partial
   Fisher-Yates. A remaining population of one is forced and makes no request.
4. Each selected feature gets **one** threshold draw. The stored threshold is in
   `[lo, hi)`; traversal sends `x <= threshold` left.

The caller supplies `seed` and `fold_id`. Fitting derives node-local seeds
from the base seed, fold identity, member index and node path. Generator
state is local to the fitting operation. Feature selection uses partial
Fisher–Yates followed by threshold draws in selected-feature order, subject
to the forced-selection and draw-limit rules documented here.

For the same executable and fixed dependencies, replay requires the same
input values and order, specification, seed, fold identity and precision
path. The example seed is illustrative. Callers may choose other supported
seeds. Cross-release, cross-toolchain, cross-platform and cross-precision
bitwise equality are not guaranteed.

Random candidate generation and exact scoring of the selected candidates
are separate operations. See the [randomness contract](../../../../docs/RANDOMNESS.md)
for generator ownership and replay boundaries.

The stop order is depth limit, too few rows for two minimum-sized children,
pure labels, then no varying feature. A leaf that stopped on depth or size has
no cached flag; its charged finalization pass accumulates every label and
tracks bit identity in the same walk, returning the first label's original bits
when all match. The cached pure-leaf fast path emits the retained bits and
skips the reduction; the charge is unchanged.

For a leaf containing `n` labels, the mathematical prediction is their
arithmetic mean, `Σ_i y_i / n`. The reduction uses compensated summation
in the applicable profile precision. Bit-identical labels preserve the
first label's original bits. Otherwise a corrected sum equal to zero
returns `+0`, and a nonzero corrected sum is divided by the leaf count.

## Public API and configuration

```rust
use seqvex::models::trees::extra_trees::{
    ExtraTrees, ExtraTrees64, ExtraTreesLimits, ExtraTreesSpec,
    ExtraTreesFitError, ExtraTreesConversionError,
    ExtraTreesModelError, ExtraTreesPredictError,
};
```

Construct `ExtraTreesSpec::new(members, features_per_split, max_depth,
min_leaf_rows, seed, fold_id)`.

| Parameter | Meaning |
|---|---|
| `members` | Number of regression trees |
| `features_per_split` | Requested number of varying features considered at a node |
| `max_depth` | Maximum tree depth |
| `min_leaf_rows` | Minimum observations required in each child |
| `seed` | Caller-supplied base seed for randomized fitting |
| `fold_id` | Caller-supplied fold identity used in seed derivation |

Use `with_limits` to supply `ExtraTreesLimits` and `with_max_predictions`
to configure the model's grouped-prediction limit. Fitting takes feature
rows, targets and the specification. See **Profiles** for the fitting and
conversion entry points. Use `validate`, `predict` and `predict_batch`
on the applicable serving type. Fitting, conversion, model validation
and prediction have distinct error types.

## Exact score

Let `n_L` and `n_R` be the child counts and `n = n_L + n_R`.
For the original profile label values `y_i`, the reduction in squared
error is

```text
N = n_R · Σ_{i∈L} y_i − n_L · Σ_{i∈R} y_i
g = N² / (n · n_L · n_R)
```

Every finite profile label can be represented exactly as `y_i = η · K_i`,
where `K_i` is a signed integer and `η` is the least positive subnormal
(`2^-149` for `f32` or `2^-1074` for `f64`). Define the integer sums
`K_L = Σ_{i∈L} K_i` and `K_R = Σ_{i∈R} K_i`. Equivalently,

```text
N_K = n_R · K_L − n_L · K_R
g   = η² · N_K² / (n · n_L · n_R)
```

The factor `η²` converts the integer-domain expression to squared target
units. The implementation accounts for this scale through integer and
exponent arithmetic and rounds the resulting gain once to the profile
width using nearest-even. It does not evaluate `η²` as a native
floating-point multiplication.

Let `M = n · n_L · n_R`, `η = 2^-E` and `D = M · 2^E`, where
`E = 149` for `f32` and `1074` for `f64`. Integer division gives
`N_K² = q · D + r`, with `0 ≤ r < D`. The exact gain in units of
the least positive subnormal is therefore `g / η = q + r / D`.
The scorer uses this quotient and remainder to round the gain to the
applicable profile width. A score of zero is
skipped uniformly, whether its exact gain is zero or merely rounds to zero. The
larger score wins; equal scores resolve to the smaller feature ID. There is no
floating-point fast path, no epsilon tie, and no fallback ceiling in this
delivery.

Profile C performs all threshold, split-statistic, leaf and aggregation
arithmetic in `f32`. The exact scorer uses integer limbs only; it never
materialises an `f64` value in Profile C. It runs on a profile-sized, reusable,
in-place scratch: **47 live limbs for C and 209 for A**, matching the approved
live-buffer table. Every buffer tracks an active prefix; label conversion,
signed accumulation, square, shift, low-bit extraction and rounding touch only
the active limbs. A narrow candidate following a wide one resets the active
lengths and overwrites/zeros the active ranges, so stale limbs cannot be read.

Two layouts exist. Through `2^20` rows the fit selects the landed one-limb
scorer (**47** C / **209** A live limbs, dynamic `score_charge(w_k)`). Above
`2^20` it selects the wide three-limb scorer once per fit (**47** C / **206** A,
with the `R`/`D` remainder and margin buffers widened to `6`/`20`): `m =
n·n_L·n_R` is formed as three limbs, the streamed Knuth Algorithm D divides
`A >> E` (including the two-correction and add-back paths), and the rounded
result is rejected as `ExactScoreRangeExceeded` only when it is non-finite for
the profile. Both layouts share the exact-score formula, split/tie order, and
draw/scan order; the selector replaces the old actual-row guard and adds no
scan, allocation, or charged work. Typed wide failures are
`ExactScoreRangeExceeded`, `ExactScratchOverflow`, and `ExactDivisorOverflow`
(from the internal `Range`/`Scratch`/`Divisor` outcomes), and
`ExtraTreesFitError` is `#[non_exhaustive]`.

## Profiles

| Profile | Fit | Serving | Notes |
|---|---|---|---|
| A | `ExtraTrees64::fit_f64` | `ExtraTrees64::predict` | native `f64` |
| B | `ExtraTrees64::fit_f64` | `ExtraTrees64::to_serving_f32` → `ExtraTrees` | fully checked `f32` candidate |
| C | `ExtraTrees::fit_f32` | `ExtraTrees::predict` | strict `f32` |

B conversion preserves node order and topology, rejects non-finite values and
pre-cast `|value| > f32::MAX`, preserves signed zero, and rejects nonzero
underflow under `TreeUnderflowPolicy::Reject`. A changed threshold can change a
serving route even when the topology is preserved; structural admission does
not promise route equivalence.

## Admission, serving and failure

- Fit and conversion return already-admitted candidates. The caller installs a
  candidate explicitly at its own boundary. A failed refit or conversion drops
  only the candidate; the previously installed forest and (for B) the borrowed
  A source remain usable.
- Scalar prediction is the reference. Batch prediction is ordered and
  all-or-nothing; it returns the first row/member/aggregation error with
  `evaluated_rows`, and exposes no later partial result.
- Empty batch input succeeds even with a zero cap. A nonempty request above
  `min(caller_cap, model_cap)` fails before output allocation or row work.
- Forest aggregation uses the reviewed checked mean in member order. A
  singleton returns its member output bit-for-bit; exact zero is `-0` only when
  every member output is `-0`. An uncertifiable reduction is a typed
  `MeanCancellation`/`MeanOverflow`, not a silently repaired value.

## Budgets

The fit is charged in weighted units (`2^30` by default). A limb-position step
includes fused per-position reads, arithmetic, and writes; repeated traversals
count separately. Admission is **one row-level unit per row**, before any member
draws or tree work; the root label magnitude is computed there and reused across
members. The candidate scan charges `n_node · (1 + 4W_node)`; the score charge
is the landed dynamic `score_charge(w_k)` through `2^20` rows, while the wide
scorer reserves the fixed **495** C / **4,786** A charge above `2^20`. Row count
is a caller budget (the H7 selector dispatches on total rows), while the
feature, member, depth, node, and forest ceilings and the caller row/feature caps
remain typed rejections rather than clamps. Work, logical-draw, raw-attempt, and
retained-byte limits are caller-configured budgets with no above-default
rejection; each is enforced at its own phase (`FitBudgetExhausted`,
`LogicalDrawBudgetExhausted`, `RawDrawBudgetExhausted`, `RetainedBytesExceeded`).
`row_visits` is reported separately as a shape
diagnostic. Preflights are performed before the work they fund, so a budget that
is one unit short returns `FitBudgetExhausted { required, remaining, .. }`,
produces no artifact, and leaves the active forest unchanged. RNG draws have
their own counters: logical requests are checked before raw attempts, and the
32-word per-request rejection cap wins when it and the raw budget meet.

The cap is a bound on charged work, not on row count or tree shape. With the
`4W` scan charge the A 32,768-row envelope shape is not covered (about `12,726`
rows at `W=18` and `9,224` at `W=24` for the stated shape); C remains below
`2^30`. A fit fails only when its actual `charged_work` exceeds its budget. The
0.10 `1+W` totals, `313`/`622` ledgers, and 99.67 % figure are historical.

The retained profile envelopes are `|y| <= 2^400` for A and `|y| <= 2^40` for C.
Features need only be finite. These are admission bounds, not accuracy
guarantees.

## State and durability

The fitted forest is an immutable in-memory serving artifact. This slice has no
durable format, restore boundary, checkpoint, warm start, partial resume, or
incremental learning. A newly eligible row can change extrema, feature
population, thresholds and ancestor partitions, so an explicit refit is a fresh
whole-dataset fit from caller-held data and the recorded seed.

## Validation status

The [technical-design approval](https://github.com/Skybrique/seqvex/issues/118#issuecomment-7335333813)
identifies `ET-REG-TD-0.11`, incorporating Amendment A1 rev 3. The
[implementation-plan authorization](https://github.com/Skybrique/seqvex/issues/119#issuecomment-7335336806)
identifies `ET-REG-IP-0.1 rev 3` and its bounded work correction.
The [integration reconciliation](https://github.com/Skybrique/seqvex/issues/118#issuecomment-7344498869)
records the landed implementation review against those revisions.

Crate tests cover the exact-score fixtures (`0.25` in both widths, `η`, least
normal, round-up/carry, `FU-1`, Case B′), the four-row `349`/`28` ledger, the
budget-`11`/`63`/`64`/`348` preflights and retry, the two-member `694`/`52` and
`693` boundary, envelope `408`/`4,148`, mixed-sign `464`/`4,364`, the narrow
f64 57-step trace / 76-step bound / 96 preflight, one-charge multi-member
admission, the 256/257 member boundary, structural ceiling rejections,
profile-scratch size and active-limb reuse (narrow after wide), both
depth-stopped leaf controls, RNG precedence, Profile B route change, late
conversion failure and ordered serving failures. Independent mathematical
evidence belongs to #120 and release measurements to #122. The #121
observed-data validation below is retrospective evidence on a revised historical
series under modeled availability; it is not a benchmark and does not claim
prediction superiority, vintage availability, or real-time delivery.

### Observed-data validation

The harness consumes a caller-supplied copy of the pinned Statsmodels annual
sunspots CSV: header `YEAR,SUNACTIVITY`, 309 rows, 1700–2008, 2,944 bytes,
SHA-256
`f67889b1d9002cd5227f0e0ef54e35b419cdd85a31279adef6f73fb41e5c0a9b`.
It refuses a file whose byte length, digest, header or year range differs, and
refuses to reuse a non-empty output directory. Reproduce the run with:

```bash
mkdir -p target/issue-121
run_dir=$(mktemp -d target/issue-121/sunspots.XXXXXX)
curl --fail --location --output "$run_dir/sunspots.csv" \
  https://raw.githubusercontent.com/statsmodels/statsmodels/1107ea567121b80f90562d6c72085eed7e882113/statsmodels/datasets/sunspots/sunspots.csv
cargo run --locked --example extra_trees_sunspots -- \
  "$run_dir/sunspots.csv" "$run_dir/results"
```

The harness writes evidence into the caller's output directory: `status.txt`
and `manifest.txt` (run state, command, toolchain, input digest and source
hash); `folds.csv`; per-fit/per-row records in `fit_bits.csv`, `metrics.csv`,
`comparisons.csv`, `ab_metrics.csv`, `ab_diffs.csv`, `control_bits.csv` and
`raw_predictions.csv`; seed-pooled `pooled.csv` and `pooled_summary.csv`; and
`controls.csv` with `failures.csv`.

At decision clock `d = 2(t − 1705)`, each row uses the four lags `y(t−2)`,
`y(t−3)`, `y(t−4)`, `y(t−5)`, modelled available at `d−1`; the label `y(t)` is
modelled available at `d+3`. Maturity is strict: a training row enters only when
`label_available_at < cutoff`, so each fold drops its boundary candidate, and
the equality-maturity control confirms that a label available exactly at the
cutoff is still excluded. Every test label matures before scoring clock 610.
Ten expanding chronological holdouts of 20 test years each cover 1809–2008
(fold 0: 1809–1828 through fold 9: 1989–2008).

Each seed is pooled over all 200 test years, then the median across the five
seeds is reported; every profile is scored against the same `f64` labels. MAE
and RMSE are in sunspot units.

| Method | A MAE | A RMSE | B MAE | B RMSE | C MAE | C RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Extra Trees | 21.904188 | 31.212451 | 21.904188 | 31.212451 | 21.904188 | 31.212451 |
| Training mean | 34.050874 | 43.456433 | 34.050873 | 43.456433 | 34.050874 | 43.456435 |
| Decision tree | 19.520035 | 27.918012 | 19.520035 | 27.918011 | 19.520035 | 27.918011 |
| Tree bag | 17.875928 | 25.972135 | 17.875928 | 25.972135 | 17.876703 | 25.971687 |

All 253 controls pass: 127 future-mutation and 126 equality-maturity checks.
`ab_diffs.csv` records zero route disagreements over 65,000 compared member
queries (the training-mean rows have no route); that total includes the
seed-invariant standalone decision tree's comparisons repeated once per seed.
`failures.csv` contains only its header. The five frozen bagging seeds reproduce
the same 32-member seed set in a different order in each fold, so the bag's
score range reflects member-order permutation rather than five independent
32-member draws and must not be read as a sampling range.

Tracked by [#121](https://github.com/Skybrique/seqvex/issues/121).
