//! Public budget-boundary integration tests for Extra Trees regression.
//!
//! The exact `row_visits = 28` ledger and the scripted threshold live in
//! crate-private tests. Here the four-row shape is exercised through the public
//! API: budget `11` fails at the threshold-independent extrema preflight,
//! budget `63` fails at the scan preflight, budget `64` fails at the score
//! preflight, and a seed that succeeds at `349` fails at `348` at the
//! right-leaf finalization.

use seqvex::foundation::numerical::Vector;
use seqvex::models::trees::extra_trees::{ExtraTrees, ExtraTreesFitError, ExtraTreesSpec};

fn four_rows() -> (Vec<Vector>, [f32; 4]) {
    let features = [0.0f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|value| Vector::from_slice(&[*value]))
        .collect();
    (features, [0.0, 0.0, 4.0, 4.0])
}

#[test]
fn budget_11_fails_at_the_extrema_preflight() {
    let (features, targets) = four_rows();
    let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
    spec.limits.max_work = 11;
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::FitBudgetExhausted {
            member: 0,
            path: 1,
            required: 4,
            remaining: 3,
        }
    );
}

#[test]
fn budget_0_fails_at_admission_and_preserves_the_script() {
    let (features, targets) = four_rows();
    let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
    spec.limits.max_work = 0;
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::FitBudgetExhausted {
            member: 0,
            path: 1,
            required: 4,
            remaining: 0,
        }
    );
}

#[test]
fn budget_63_fails_at_the_scan_preflight() {
    let (features, targets) = four_rows();
    let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
    spec.limits.max_work = 63;
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::FitBudgetExhausted {
            member: 0,
            path: 1,
            required: 52,
            remaining: 51,
        }
    );
}

#[test]
fn budget_64_fails_at_the_score_preflight() {
    let (features, targets) = four_rows();
    let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
    spec.limits.max_work = 64;
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::FitBudgetExhausted {
            member: 0,
            path: 1,
            required: 262,
            remaining: 0,
        }
    );
}

#[test]
fn a_two_by_two_seed_succeeds_at_349_and_fails_at_348() {
    let (features, targets) = four_rows();
    let mut found = None;
    for seed in 0..256u64 {
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, seed, 0);
        spec.limits.max_work = 349;
        if let Ok(model) = ExtraTrees::fit_f32(&features, &targets, &spec) {
            found = Some((seed, model));
            break;
        }
    }
    let (seed, model) =
        found.expect("a seed produces the two-by-two pure split within 256 attempts");
    model.validate().unwrap();
    assert_eq!(model.predict(&features[0]).unwrap(), 0.0);
    assert_eq!(model.predict(&features[3]).unwrap(), 4.0);

    let mut short = ExtraTreesSpec::new(1, 1, 2, 1, seed, 0);
    short.limits.max_work = 348;
    let error = ExtraTrees::fit_f32(&features, &targets, &short).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::FitBudgetExhausted {
            member: 0,
            path: 3,
            required: 3,
            remaining: 2,
        }
    );
}
