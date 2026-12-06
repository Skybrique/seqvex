//! Public GB-2 work-budget controls.

use seqvex::foundation::numerical::Vector64;
use seqvex::models::trees::gradient_boosting::{
    GradientBoostingError, GradientBoostingFitError, GradientBoostingSpec64, fit_f64,
};

fn spec(max_work: u64) -> GradientBoostingSpec64 {
    let mut spec = GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = max_work;
    spec
}

fn fixture() -> (Vec<Vector64>, Vec<f64>) {
    (
        vec![Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])],
        vec![2.0, 2.0],
    )
}

fn assert_phase(error: GradientBoostingFitError, phase: &str) {
    assert_eq!(error.round, 1);
    assert_eq!(error.completed_rounds, 0);
    match error.cause {
        GradientBoostingError::WorkBudgetExceeded { phase: found, .. } => assert_eq!(found, phase),
        other => panic!("unexpected cause: {other:?}"),
    }
}

#[test]
fn constant_target_budget_boundaries_are_public() {
    let (features, targets) = fixture();

    let model = fit_f64(&features, &targets, &[0, 1], &spec(55)).unwrap();
    assert_eq!(model.rounds(), 1);
    assert_eq!(model.feature_dimension(), 1);
    assert!(model.retained_bytes() > 0);

    let error = fit_f64(&features, &targets, &[0, 1], &spec(54)).unwrap_err();
    assert_phase(error, "score");

    let error = fit_f64(&features, &targets, &[0, 1], &spec(46)).unwrap_err();
    assert_phase(error, "search");
}

#[test]
fn zero_work_fails_at_static_for_valid_input() {
    let (features, targets) = fixture();
    let error = fit_f64(&features, &targets, &[0, 1], &spec(0)).unwrap_err();
    assert_eq!(error.round, 0);
    assert_eq!(error.completed_rounds, 0);
    match error.cause {
        GradientBoostingError::WorkBudgetExceeded { phase, .. } => assert_eq!(phase, "static"),
        other => panic!("unexpected cause: {other:?}"),
    }
}
