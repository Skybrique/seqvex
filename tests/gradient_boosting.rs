//! Public GB-2 fit, limits, recovery, and sparse-slot controls.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::trees::gradient_boosting::{
    GradientBoosting, GradientBoosting64, GradientBoostingSpec32, GradientBoostingSpec64, fit_f32,
    fit_f64,
};

fn spec64(rounds: usize) -> GradientBoostingSpec64 {
    let mut spec = GradientBoostingSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    spec
}

fn spec32(rounds: usize) -> GradientBoostingSpec32 {
    let mut spec = GradientBoostingSpec32::new(rounds, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    spec
}

fn predict64(model: &GradientBoosting64, row: &Vector64) -> f64 {
    let mut score = model.initial_score();
    for tree in model.trees() {
        score += tree.predict(row).unwrap();
    }
    score
}

fn predict32(model: &GradientBoosting, row: &Vector) -> f32 {
    let mut score = model.initial_score();
    for tree in model.trees() {
        score += tree.predict(row).unwrap();
    }
    score
}

#[test]
fn sparse_two_row_slots_reorder_and_predict_in_source_order() {
    let mut features: Vec<Vector64> = (0..10).map(|_| Vector64::from_slice(&[0.0])).collect();
    features[2] = Vector64::from_slice(&[1.0]);
    features[9] = Vector64::from_slice(&[0.0]);
    let mut targets = vec![0.0_f64; 10];
    targets[2] = 2.0;

    let one = fit_f64(&features, &targets, &[2, 9], &spec64(1)).unwrap();
    assert_eq!(
        vec![predict64(&one, &features[2]), predict64(&one, &features[9])],
        vec![1.5, 0.5]
    );

    let two = fit_f64(&features, &targets, &[2, 9], &spec64(2)).unwrap();
    assert_eq!(
        vec![predict64(&two, &features[2]), predict64(&two, &features[9])],
        vec![1.75, 0.25]
    );
}

#[test]
fn profile_a_and_c_four_row_controls_match() {
    let features64: Vec<Vector64> = (0..4)
        .map(|row| Vector64::from_slice(&[row as f64]))
        .collect();
    let targets64 = [0.0_f64, 0.0, 2.0, 2.0];
    let model = fit_f64(&features64, &targets64, &[0, 1, 2, 3], &spec64(2)).unwrap();
    assert_eq!(
        features64
            .iter()
            .map(|row| predict64(&model, row))
            .collect::<Vec<_>>(),
        vec![0.25, 0.25, 1.75, 1.75]
    );

    let features32: Vec<Vector> = (0..4)
        .map(|row| Vector::from_slice(&[row as f32]))
        .collect();
    let targets32 = [0.0_f32, 0.0, 2.0, 2.0];
    let model = fit_f32(&features32, &targets32, &[0, 1, 2, 3], &spec32(2)).unwrap();
    assert_eq!(
        features32
            .iter()
            .map(|row| predict32(&model, row))
            .collect::<Vec<_>>(),
        vec![0.25, 0.25, 1.75, 1.75]
    );
}
