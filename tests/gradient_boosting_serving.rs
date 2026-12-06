//! Public GB-3 Profile A/C serving controls.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::foundation::observation::Observation;
use seqvex::foundation::state::{StateModel, process_one};
use seqvex::models::trees::decision_tree::{DecisionTreeNode, DecisionTreeNode64};
use seqvex::models::trees::gradient_boosting::{
    GradientBoosting, GradientBoosting64, GradientBoostingBatchPredictError, GradientBoostingError,
    GradientBoostingSpec32, GradientBoostingSpec64, ServingField, ServingProfile, fit_f32, fit_f64,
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

fn fixture64() -> (Vec<Vector64>, Vec<f64>) {
    (
        (0..4)
            .map(|row| Vector64::from_slice(&[row as f64]))
            .collect(),
        vec![0.0, 0.0, 2.0, 2.0],
    )
}

fn fixture32() -> (Vec<Vector>, Vec<f32>) {
    (
        (0..4)
            .map(|row| Vector::from_slice(&[row as f32]))
            .collect(),
        vec![0.0, 0.0, 2.0, 2.0],
    )
}

fn fit64(rounds: usize) -> (Vec<Vector64>, GradientBoosting64) {
    let (features, targets) = fixture64();
    let model = fit_f64(&features, &targets, &[0, 1, 2, 3], &spec64(rounds)).unwrap();
    (features, model)
}

fn fit32(rounds: usize) -> (Vec<Vector>, GradientBoosting) {
    let (features, targets) = fixture32();
    let model = fit_f32(&features, &targets, &[0, 1, 2, 3], &spec32(rounds)).unwrap();
    (features, model)
}

#[test]
fn c13_scalar_and_grouped_prediction_are_bitwise_equal() {
    let (features64, model64) = fit64(2);
    let batch64: Vec<Observation<Vector64>> =
        features64.iter().cloned().map(Observation::new).collect();
    let grouped64 = model64.predict_batch(&batch64, 16).unwrap();
    for (row, grouped) in features64.iter().zip(grouped64.iter()) {
        assert_eq!(model64.predict(row).unwrap().to_bits(), grouped.to_bits());
    }

    let (features32, model32) = fit32(2);
    let batch32: Vec<Observation<Vector>> =
        features32.iter().cloned().map(Observation::new).collect();
    let grouped32 = model32.predict_batch(&batch32, 16).unwrap();
    for (row, grouped) in features32.iter().zip(grouped32.iter()) {
        assert_eq!(model32.predict(row).unwrap().to_bits(), grouped.to_bits());
    }
}

#[test]
fn empty_batch_succeeds_with_zero_cap_and_the_effective_cap_is_the_minimum() {
    let (features, model) = fit64(2);

    let empty: Vec<Observation<Vector64>> = Vec::new();
    assert!(model.predict_batch(&empty, 0).unwrap().is_empty());

    let one: Vec<Observation<Vector64>> = features
        .iter()
        .take(1)
        .cloned()
        .map(Observation::new)
        .collect();
    assert_eq!(
        model.predict_batch(&one, 0).unwrap_err(),
        GradientBoostingBatchPredictError {
            evaluated_rows: 0,
            row: None,
            cause: GradientBoostingError::BatchTooLarge {
                requested: 1,
                limit: 0,
                evaluated_rows: 0,
            },
        }
    );

    let (features, targets) = fixture64();
    let mut capped = spec64(2);
    capped.max_predictions = 1;
    let capped_model = fit_f64(&features, &targets, &[0, 1, 2, 3], &capped).unwrap();
    let two: Vec<Observation<Vector64>> = features
        .iter()
        .take(2)
        .cloned()
        .map(Observation::new)
        .collect();
    assert_eq!(
        capped_model.predict_batch(&two, 16).unwrap_err(),
        GradientBoostingBatchPredictError {
            evaluated_rows: 0,
            row: None,
            cause: GradientBoostingError::BatchTooLarge {
                requested: 2,
                limit: 1,
                evaluated_rows: 0,
            },
        }
    );
}

#[test]
fn row_validation_checks_dimension_then_finiteness_and_stops_at_the_first_row() {
    let (features, model) = fit64(2);

    assert_eq!(
        model
            .predict(&Vector64::from_slice(&[f64::NAN, 0.0]))
            .unwrap_err(),
        GradientBoostingError::DimensionMismatch {
            expected: 1,
            actual: 2,
        }
    );

    let batch = vec![
        Observation::new(features[0].clone()),
        Observation::new(Vector64::from_slice(&[f64::NAN])),
        Observation::new(features[2].clone()),
    ];
    assert_eq!(
        model.predict_batch(&batch, 16).unwrap_err(),
        GradientBoostingBatchPredictError {
            evaluated_rows: 1,
            row: Some(1),
            cause: GradientBoostingError::NonFiniteInput { row: 1 },
        }
    );

    let shape_batch = vec![
        Observation::new(features[0].clone()),
        Observation::new(Vector64::from_slice(&[0.0, 1.0])),
    ];
    assert_eq!(
        model.predict_batch(&shape_batch, 16).unwrap_err(),
        GradientBoostingBatchPredictError {
            evaluated_rows: 1,
            row: Some(1),
            cause: GradientBoostingError::DimensionMismatch {
                expected: 1,
                actual: 2,
            },
        }
    );

    let nonfinite_wrong_dimension = Vector64::from_slice(&[f64::NAN, 0.0]);
    assert_eq!(
        model.predict(&nonfinite_wrong_dimension).unwrap_err(),
        GradientBoostingError::DimensionMismatch {
            expected: 1,
            actual: 2,
        }
    );
}

#[test]
fn state_model_state_is_the_last_prediction_and_update_is_pure() {
    let (features64, model64) = fit64(2);
    let observation = Observation::new(features64[2].clone());
    let predicted = model64.predict(&features64[2]).unwrap();
    let state = model64.update(&-123.0, &observation).unwrap();
    assert_eq!(state.to_bits(), predicted.to_bits());
    assert_eq!(
        process_one(&model64, &7.0, &observation).unwrap().to_bits(),
        predicted.to_bits()
    );
    assert_eq!(
        model64.predict(&features64[2]).unwrap().to_bits(),
        predicted.to_bits()
    );

    let (features32, model32) = fit32(2);
    let observation = Observation::new(features32[2].clone());
    let predicted = model32.predict(&features32[2]).unwrap();
    let state = model32.update(&-123.0, &observation).unwrap();
    assert_eq!(state.to_bits(), predicted.to_bits());
    assert_eq!(
        process_one(&model32, &7.0, &observation).unwrap().to_bits(),
        predicted.to_bits()
    );
    assert_eq!(
        model32.predict(&features32[2]).unwrap().to_bits(),
        predicted.to_bits()
    );
}

#[test]
fn profile_b_rejects_f0_above_the_score_envelope() {
    let features = vec![Vector64::from_slice(&[0.0]); 2];
    let targets = vec![2.0_f64.powi(41); 2];
    let model = fit_f64(&features, &targets, &[0, 1], &spec64(1)).unwrap();
    assert_eq!(model.initial_score(), 2.0_f64.powi(41));
    assert_eq!(
        model.to_serving_f32().unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::InitialScore,
            round: 0,
            value: 2.0_f64.powi(41),
        }
    );
}

#[test]
fn profile_b_accepts_a_threshold_above_the_score_envelope() {
    let threshold = 2.0_f64.powi(41);
    let features = vec![
        Vector64::from_slice(&[threshold]),
        Vector64::from_slice(&[threshold + 1.0]),
    ];
    let targets = vec![0.0, 2.0];
    let model = fit_f64(&features, &targets, &[0, 1], &spec64(1)).unwrap();
    match &model.trees()[0].nodes()[0] {
        DecisionTreeNode64::Split {
            threshold: stored, ..
        } => assert_eq!(stored.to_bits(), threshold.to_bits()),
        other => panic!("expected a fitted split, got {other:?}"),
    }

    let converted = model.to_serving_f32().unwrap();
    match &converted.trees()[0].nodes()[0] {
        DecisionTreeNode::Split {
            feature_index,
            threshold: narrowed,
            ..
        } => {
            assert_eq!(*feature_index, 0);
            assert_eq!(narrowed.to_bits(), (2.0_f32.powi(41)).to_bits());
        }
        other => panic!("expected a converted split, got {other:?}"),
    }
    assert_eq!(converted.feature_dimension(), model.feature_dimension());
    assert_eq!(converted.max_predictions(), model.max_predictions());
    assert_eq!(converted.rounds(), model.rounds());
}

#[test]
fn profile_b_route_change_matches_the_approved_rounding_fixture() {
    let (_, profile_a) = fit64(1);
    let profile_b = profile_a.to_serving_f32().unwrap();

    let a_nodes = profile_a.trees()[0].nodes();
    let b_nodes = profile_b.trees()[0].nodes();
    assert_eq!(a_nodes.len(), b_nodes.len());
    for (a_node, b_node) in a_nodes.iter().zip(b_nodes) {
        match (a_node, b_node) {
            (
                DecisionTreeNode64::Split {
                    feature_index: a_feature,
                    threshold: a_threshold,
                    left: a_left,
                    right: a_right,
                },
                DecisionTreeNode::Split {
                    feature_index: b_feature,
                    threshold: b_threshold,
                    left: b_left,
                    right: b_right,
                },
            ) => {
                assert_eq!(a_feature, b_feature);
                assert_eq!((*a_threshold as f32).to_bits(), b_threshold.to_bits());
                assert_eq!((a_left, a_right), (b_left, b_right));
            }
            (
                DecisionTreeNode64::Leaf { value: a_value },
                DecisionTreeNode::Leaf { value: b_value },
            ) => {
                assert_eq!((*a_value as f32).to_bits(), b_value.to_bits());
            }
            _ => panic!("conversion changed the tree topology"),
        }
    }

    let queried = 1.0_f64 + 2.0_f64.powi(-30);
    assert_eq!(queried as f32, 1.0);
    assert_eq!(
        profile_a
            .predict(&Vector64::from_slice(&[queried]))
            .unwrap(),
        1.5
    );
    assert_eq!(
        profile_b
            .predict(&Vector::from_slice(&[queried as f32]))
            .unwrap(),
        0.5
    );
    assert_eq!(
        profile_a.predict(&Vector64::from_slice(&[1.0])).unwrap(),
        0.5
    );
    assert_eq!(profile_b.predict(&Vector::from_slice(&[1.0])).unwrap(), 0.5);
}
