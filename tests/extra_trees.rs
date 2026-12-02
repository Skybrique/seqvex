//! Public Extra Trees regression integration tests.
//!
//! These assert only caller-observable outcomes: fit/validate/predict success,
//! batch ordering, typed errors, and that a failed refit leaves the installed
//! model usable. Charge-ledger details stay in crate-private tests.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::foundation::observation::Observation;
use seqvex::models::trees::decision_tree::TreeUnderflowPolicy;
use seqvex::models::trees::extra_trees::{
    ExtraTrees, ExtraTrees64, ExtraTreesFitError, ExtraTreesPredictError, ExtraTreesRowError,
    ExtraTreesSpec,
};

fn rows32() -> Vec<Vector> {
    [
        [0.0f32, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [3.0, 0.0],
        [3.0, 1.0],
    ]
    .iter()
    .map(|row| Vector::from_slice(row))
    .collect()
}

fn rows64() -> Vec<Vector64> {
    [
        [0.0f64, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [2.0, 0.0],
        [2.0, 1.0],
        [3.0, 0.0],
        [3.0, 1.0],
    ]
    .iter()
    .map(|row| Vector64::from_slice(row))
    .collect()
}

const TARGETS32: [f32; 8] = [0.0, 0.0, 1.0, 1.0, 4.0, 4.0, 9.0, 9.0];
const TARGETS64: [f64; 8] = [0.0, 0.0, 1.0, 1.0, 4.0, 4.0, 9.0, 9.0];

#[test]
fn profiles_a_b_c_fit_validate_and_predict() {
    let spec = ExtraTreesSpec::new(8, 2, 4, 1, 0x1180_0001, 0);
    let features32 = rows32();
    let features64 = rows64();

    let a = ExtraTrees64::fit_f64(&features64, &TARGETS64, &spec).unwrap();
    a.validate().unwrap();
    let b = a.to_serving_f32(TreeUnderflowPolicy::Reject).unwrap();
    b.validate().unwrap();
    let c = ExtraTrees::fit_f32(&features32, &TARGETS32, &spec).unwrap();
    c.validate().unwrap();

    for row in &features64 {
        assert!(a.predict(row).unwrap().is_finite());
    }
    for row in &features32 {
        assert!(b.predict(row).unwrap().is_finite());
        assert!(c.predict(row).unwrap().is_finite());
    }

    let batch: Vec<Observation<Vector>> =
        features32.iter().cloned().map(Observation::new).collect();
    let batched = c.predict_batch(&batch, 16).unwrap();
    for (index, row) in features32.iter().enumerate() {
        assert_eq!(batched[index].to_bits(), c.predict(row).unwrap().to_bits());
    }

    let batch64: Vec<Observation<Vector64>> =
        features64.iter().cloned().map(Observation::new).collect();
    let batched64 = a.predict_batch(&batch64, 16).unwrap();
    for (index, row) in features64.iter().enumerate() {
        assert_eq!(
            batched64[index].to_bits(),
            a.predict(row).unwrap().to_bits()
        );
    }
}

#[test]
fn failed_refit_leaves_the_installed_forest_usable() {
    let spec = ExtraTreesSpec::new(4, 2, 3, 1, 7, 0);
    let features = rows32();
    let model = ExtraTrees::fit_f32(&features, &TARGETS32, &spec).unwrap();
    let before: Vec<u32> = features
        .iter()
        .map(|row| model.predict(row).unwrap().to_bits())
        .collect();

    let mut failing = spec;
    failing.limits.max_work = 0;
    let error = ExtraTrees::fit_f32(&features, &TARGETS32, &failing).unwrap_err();
    assert!(matches!(
        error,
        ExtraTreesFitError::FitBudgetExhausted { .. }
    ));

    let after: Vec<u32> = features
        .iter()
        .map(|row| model.predict(row).unwrap().to_bits())
        .collect();
    assert_eq!(before, after);
}

#[test]
fn empty_batch_succeeds_and_a_nonempty_zero_cap_fails_first() {
    let spec = ExtraTreesSpec::new(2, 1, 2, 1, 11, 0);
    let features = rows32();
    let model = ExtraTrees::fit_f32(&features, &TARGETS32, &spec).unwrap();

    let empty: Vec<Observation<Vector>> = Vec::new();
    assert!(model.predict_batch(&empty, 0).unwrap().is_empty());

    let batch = vec![Observation::new(features[0].clone())];
    let error = model.predict_batch(&batch, 0).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesPredictError::BatchTooLarge {
            requested: 1,
            limit: 0,
            evaluated_rows: 0,
        }
    );
}

#[test]
fn row_validation_stops_at_the_first_bad_row() {
    let spec = ExtraTreesSpec::new(2, 1, 2, 1, 13, 0);
    let features = rows32();
    let model = ExtraTrees::fit_f32(&features, &TARGETS32, &spec).unwrap();

    let batch = vec![
        Observation::new(features[0].clone()),
        Observation::new(Vector::from_slice(&[0.0])),
        Observation::new(features[1].clone()),
    ];
    let error = model.predict_batch(&batch, 16).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesPredictError::RowValidation {
            row_index: 1,
            cause: ExtraTreesRowError::DimensionMismatch,
            evaluated_rows: 1,
        }
    );
}

#[test]
fn non_finite_feature_is_reported_before_member_work() {
    let spec = ExtraTreesSpec::new(1, 1, 1, 1, 17, 0);
    let features = rows32();
    let model = ExtraTrees::fit_f32(&features, &TARGETS32, &spec).unwrap();
    let row = Vector::from_slice(&[f32::NAN, 0.0]);
    let error = model.predict(&row).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesPredictError::RowValidation {
            row_index: 0,
            cause: ExtraTreesRowError::NonFiniteInput,
            evaluated_rows: 0,
        }
    );
}

#[test]
fn failed_refit_preserves_negative_zero_and_subnormal_leaf_bits() {
    let features = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])];
    let query = Vector::from_slice(&[0.5]);

    for targets in [[-0.0f32, -0.0], [f32::from_bits(1), f32::from_bits(1)]] {
        let spec = ExtraTreesSpec::new(1, 1, 0, 1, 0, 0);
        let model = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap();
        let before = model.predict(&query).unwrap().to_bits();
        assert_eq!(before, targets[0].to_bits());

        let mut failing = spec;
        failing.limits.max_work = 0;
        assert!(ExtraTrees::fit_f32(&features, &targets, &failing).is_err());
        assert_eq!(model.predict(&query).unwrap().to_bits(), before);
    }
}
