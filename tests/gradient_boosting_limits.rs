//! Public GB-2 limits, support, and leaf-envelope controls.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::trees::gradient_boosting::{
    GradientBoostingError, GradientBoostingSpec32, GradientBoostingSpec64, fit_f32, fit_f64,
};

fn spec64(rounds: usize) -> GradientBoostingSpec64 {
    let mut spec = GradientBoostingSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    spec
}

fn witness64() -> (Vec<Vector64>, Vec<f64>) {
    let l = 2.0_f64.powi(400);
    (
        (0..4)
            .map(|row| Vector64::from_slice(&[row as f64]))
            .collect(),
        vec![-l, l, l, l],
    )
}

#[test]
fn maximum_minimum_support_is_an_overflow_safe_root_leaf() {
    let features = vec![Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])];
    let targets = [0.0_f64, 2.0];
    let mut spec = GradientBoostingSpec64::new(1, 1, 2, usize::MAX, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    let model = fit_f64(&features, &targets, &[0, 1], &spec).unwrap();
    assert_eq!(model.rounds(), 1);
    assert_eq!(model.trees()[0].nodes().len(), 1);
}

#[test]
fn leaf_delta_envelope_rejects_an_out_of_limit_winning_leaf_for_a() {
    let (features, targets) = witness64();
    let mut spec = GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 1.0);
    spec.limits.max_work = 1 << 30;
    let error = fit_f64(&features, &targets, &[0, 1, 2, 3], &spec).unwrap_err();
    assert_eq!(error.round, 1);
    assert_eq!(error.completed_rounds, 0);
    assert!(matches!(
        error.cause,
        GradientBoostingError::NumericOverflow {
            phase: "leaf delta envelope"
        }
    ));
}

#[test]
fn leaf_delta_envelope_rejects_an_out_of_limit_winning_leaf_for_c() {
    let l = 2.0_f32.powi(40);
    let features: Vec<Vector> = (0..4)
        .map(|row| Vector::from_slice(&[row as f32]))
        .collect();
    let targets = [-l, l, l, l];
    let mut spec = GradientBoostingSpec32::new(1, 1, 2, 1, 0.0, 0.0, 1.0);
    spec.limits.max_work = 1 << 30;
    let error = fit_f32(&features, &targets, &[0, 1, 2, 3], &spec).unwrap_err();
    assert_eq!(error.round, 1);
    assert_eq!(error.completed_rounds, 0);
    assert!(matches!(
        error.cause,
        GradientBoostingError::NumericOverflow {
            phase: "leaf delta envelope"
        }
    ));
}

#[test]
fn row_cap_precedes_an_invalid_final_index() {
    let features = vec![Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])];
    let targets = [0.0_f64, 1.0];
    let mut spec = spec64(1);
    spec.limits.max_rows = 1;
    assert!(matches!(
        fit_f64(&features, &targets, &[0, 99], &spec)
            .unwrap_err()
            .cause,
        GradientBoostingError::RowCapExceeded { rows: 2, limit: 1 }
    ));
}

#[test]
fn index_error_precedes_ragged_width() {
    let features = vec![
        Vector64::from_slice(&[0.0]),
        Vector64::from_slice(&[0.0, 1.0]),
    ];
    let targets = [0.0_f64, 1.0];
    assert!(matches!(
        fit_f64(&features, &targets, &[1, 7], &spec64(1))
            .unwrap_err()
            .cause,
        GradientBoostingError::EligibleIndexOutOfRange { position: 1, .. }
    ));
}

#[test]
fn duplicate_precedes_non_finite_values() {
    let features = vec![Vector64::from_slice(&[f64::NAN])];
    let targets = [0.0_f64];
    assert!(matches!(
        fit_f64(&features, &targets, &[0, 0], &spec64(1))
            .unwrap_err()
            .cause,
        GradientBoostingError::DuplicateEligibleRow {
            row: 0,
            first_position: 0,
            duplicate_position: 1
        }
    ));
}

#[test]
fn feature_cap_is_typed() {
    let features = vec![Vector64::from_slice(&[0.0, 1.0])];
    let targets = [0.0_f64];
    let mut spec = spec64(1);
    spec.limits.max_features = 1;
    assert!(matches!(
        fit_f64(&features, &targets, &[0], &spec).unwrap_err().cause,
        GradientBoostingError::FeatureCapExceeded {
            features: 2,
            limit: 1
        }
    ));
}

#[test]
fn public_failure_preserves_the_active_model_and_refit_is_stable() {
    let features = vec![Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])];
    let targets = [0.0_f64, 1.0];
    let active = fit_f64(&features, &targets, &[0], &spec64(1)).unwrap();
    let mut failing = spec64(2);
    failing.limits.max_work = 0;
    assert!(fit_f64(&features, &targets, &[0], &failing).is_err());
    let refit = fit_f64(&features, &targets, &[0], &spec64(1)).unwrap();
    assert_eq!(active, refit);
}

#[test]
fn ragged_width_precedes_workspace_capacity() {
    let features = vec![
        Vector64::from_slice(&[0.0]),
        Vector64::from_slice(&[0.0, 1.0]),
    ];
    let targets = [0.0_f64, 1.0];
    let mut spec = spec64(1);
    spec.limits.max_workspace_bytes = 1;
    assert!(matches!(
        fit_f64(&features, &targets, &[1], &spec).unwrap_err().cause,
        GradientBoostingError::RaggedFeatures { position: 0, .. }
    ));
}

#[test]
fn duplicate_precedes_zero_work_budget() {
    let features = vec![Vector64::from_slice(&[0.0])];
    let targets = [0.0_f64];
    let mut spec = spec64(1);
    spec.limits.max_work = 0;
    assert!(matches!(
        fit_f64(&features, &targets, &[0, 0], &spec)
            .unwrap_err()
            .cause,
        GradientBoostingError::DuplicateEligibleRow { .. }
    ));
}
