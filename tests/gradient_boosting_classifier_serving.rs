//! Public native classifier serving, threshold, grouped and StateModel controls.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::foundation::observation::Observation;
use seqvex::foundation::state::{StateModel, process_one};
use seqvex::models::trees::decision_tree::{DecisionTreeNode, DecisionTreeNode64};
use seqvex::models::trees::gradient_boosting::{
    GradientBoostingClassifier, GradientBoostingClassifier64,
    GradientBoostingClassifierBatchPredictError, GradientBoostingClassifierError,
    GradientBoostingClassifierSpec32, GradientBoostingClassifierSpec64, ServingField,
    ServingProfile, fit_classifier_f32, fit_classifier_f64,
};

fn spec64(rounds: usize) -> GradientBoostingClassifierSpec64 {
    GradientBoostingClassifierSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn spec32(rounds: usize) -> GradientBoostingClassifierSpec32 {
    GradientBoostingClassifierSpec32::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn literal64() -> (Vec<Vector64>, GradientBoostingClassifier64) {
    let features: Vec<Vector64> = [0.0_f64, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 1, 1];
    let model = fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &spec64(2)).unwrap();
    (features, model)
}

fn literal32() -> (Vec<Vector>, GradientBoostingClassifier) {
    let features: Vec<Vector> = [0.0_f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 1, 1];
    let model = fit_classifier_f32(&features, &labels, &[0, 1, 2, 3], &spec32(2)).unwrap();
    (features, model)
}

fn unbalanced64() -> (Vec<Vector64>, GradientBoostingClassifier64) {
    let features: Vec<Vector64> = [0.0_f64, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 0, 1];
    let spec = GradientBoostingClassifierSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.0, 0.5);
    let model = fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &spec).unwrap();
    (features, model)
}

fn unbalanced32() -> (Vec<Vector>, GradientBoostingClassifier) {
    let features: Vec<Vector> = [0.0_f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 0, 1];
    let spec = GradientBoostingClassifierSpec32::new(1, 1, 2, 1, 0.0, 0.0, 0.0, 0.5);
    let model = fit_classifier_f32(&features, &labels, &[0, 1, 2, 3], &spec).unwrap();
    (features, model)
}

fn obs64(features: &[Vector64]) -> Vec<Observation<Vector64>> {
    features.iter().cloned().map(Observation::new).collect()
}

fn obs32(features: &[Vector]) -> Vec<Observation<Vector>> {
    features.iter().cloned().map(Observation::new).collect()
}

#[test]
fn literal_serving_margins_probabilities_and_classes_match_independent_bits() {
    let (features, model) = literal64();
    assert_eq!(model.initial_score().to_bits(), 0.0_f64.to_bits());
    let margins = model.predict_margin_batch(&obs64(&features), 16).unwrap();
    let probabilities = model
        .predict_probability_batch(&obs64(&features), 16)
        .unwrap();
    let classes = model
        .predict_class_batch(
            &obs64(&features),
            16,
            GradientBoostingClassifier64::DEFAULT_THRESHOLD,
        )
        .unwrap();
    let expected_margins = [
        0xbffaf16ac6c59de6_u64,
        0xbffaf16ac6c59de6,
        0x3ffaf16ac6c59de6,
        0x3ffaf16ac6c59de6,
    ];
    let expected_probabilities = [
        0x3fc40aa203c08450_u64,
        0x3fc40aa203c08450,
        0x3feafd577f0fdeec,
        0x3feafd577f0fdeec,
    ];
    for index in 0..4 {
        assert_eq!(
            model.predict_margin(&features[index]).unwrap().to_bits(),
            expected_margins[index]
        );
        assert_eq!(margins[index].to_bits(), expected_margins[index]);
        assert_eq!(
            model
                .predict_probability(&features[index])
                .unwrap()
                .to_bits(),
            expected_probabilities[index]
        );
        assert_eq!(
            probabilities[index].to_bits(),
            expected_probabilities[index]
        );
        let expected_class = u8::from(index >= 2);
        assert_eq!(classes[index], expected_class);
        assert_eq!(
            model
                .predict_class(
                    &features[index],
                    GradientBoostingClassifier64::DEFAULT_THRESHOLD
                )
                .unwrap(),
            expected_class
        );
    }
    // Learned probabilities materially differ from the 0.5 initial prevalence.
    assert!((probabilities[0] - 0.5).abs() > 0.3);
    assert!((probabilities[3] - 0.5).abs() > 0.3);

    let (features, model) = literal32();
    assert_eq!(model.initial_score().to_bits(), 0.0_f32.to_bits());
    let margins = model.predict_margin_batch(&obs32(&features), 16).unwrap();
    let probabilities = model
        .predict_probability_batch(&obs32(&features), 16)
        .unwrap();
    let classes = model
        .predict_class_batch(
            &obs32(&features),
            16,
            GradientBoostingClassifier::DEFAULT_THRESHOLD,
        )
        .unwrap();
    let expected_margins = [0xbfd78b56_u32, 0xbfd78b56, 0x3fd78b56, 0x3fd78b56];
    let expected_probabilities = [0x3e205511_u32, 0x3e205511, 0x3f57eabc, 0x3f57eabc];
    for index in 0..4 {
        assert_eq!(
            model.predict_margin(&features[index]).unwrap().to_bits(),
            expected_margins[index]
        );
        assert_eq!(margins[index].to_bits(), expected_margins[index]);
        assert_eq!(
            model
                .predict_probability(&features[index])
                .unwrap()
                .to_bits(),
            expected_probabilities[index]
        );
        assert_eq!(
            probabilities[index].to_bits(),
            expected_probabilities[index]
        );
        let expected_class = u8::from(index >= 2);
        assert_eq!(classes[index], expected_class);
        assert_eq!(
            model
                .predict_class(
                    &features[index],
                    GradientBoostingClassifier::DEFAULT_THRESHOLD
                )
                .unwrap(),
            expected_class
        );
    }
}

#[test]
fn learned_split_traversal_uses_less_equal_at_threshold_predecessor_equality_successor() {
    let (_, model) = literal64();
    let below = Vector64::from_slice(&[f64::from_bits(1.0_f64.to_bits() - 1)]);
    let equal = Vector64::from_slice(&[1.0_f64]);
    let above = Vector64::from_slice(&[f64::from_bits(1.0_f64.to_bits() + 1)]);
    // The learned first split is `x <= 1.0 -> left (negative margin)`.
    for row in [&below, &equal] {
        assert!(model.predict_margin(row).unwrap() < 0.0);
        assert_eq!(model.predict_class(row, 0.5).unwrap(), 0);
    }
    assert!(model.predict_margin(&above).unwrap() > 0.0);
    assert_eq!(model.predict_class(&above, 0.5).unwrap(), 1);
    // Outside the training range on both sides keeps the same routing.
    assert!(
        model
            .predict_margin(&Vector64::from_slice(&[-5.0]))
            .unwrap()
            < 0.0
    );
    assert!(model.predict_margin(&Vector64::from_slice(&[9.0])).unwrap() > 0.0);

    let (_, model) = literal32();
    let below = Vector::from_slice(&[f32::from_bits(1.0_f32.to_bits() - 1)]);
    let equal = Vector::from_slice(&[1.0_f32]);
    let above = Vector::from_slice(&[f32::from_bits(1.0_f32.to_bits() + 1)]);
    for row in [&below, &equal] {
        assert!(model.predict_margin(row).unwrap() < 0.0);
        assert_eq!(model.predict_class(row, 0.5).unwrap(), 0);
    }
    assert!(model.predict_margin(&above).unwrap() > 0.0);
    assert_eq!(model.predict_class(&above, 0.5).unwrap(), 1);
}

#[test]
fn threshold_validation_domain_signed_zero_and_precedence() {
    let (features, model) = literal64();
    let row = &features[0];
    let invalid64 = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.25,
        -f64::from_bits(1),
        f64::from_bits(0x3ff0000000000001),
    ];
    for value in invalid64 {
        match model.predict_class(row, value).unwrap_err() {
            GradientBoostingClassifierError::InvalidThreshold { value: got } => {
                if value.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), value.to_bits());
                }
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
    let wrong_dim = Vector64::from_slice(&[f64::NAN, 0.0]);
    assert!(matches!(
        model.predict_class(&wrong_dim, f64::NAN).unwrap_err(),
        GradientBoostingClassifierError::InvalidThreshold { .. }
    ));
    for value in [0.0_f64, -0.0_f64, 0.5_f64, 1.0_f64] {
        assert!(model.predict_class(row, value).is_ok());
    }
    assert_eq!(model.predict_class(row, -0.0).unwrap(), 1);
    assert_eq!(model.predict_class(row, 1.0).unwrap(), 0);
    let probability = model.predict_probability(row).unwrap();
    assert_eq!(model.predict_class(row, probability).unwrap(), 1);
    assert_eq!(
        model
            .predict_class(row, f64::from_bits(probability.to_bits() + 1))
            .unwrap(),
        0
    );
    assert_eq!(
        model
            .predict_class(row, f64::from_bits(probability.to_bits() - 1))
            .unwrap(),
        1
    );

    let (features, model) = literal32();
    let row = &features[0];
    for value in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.25,
        -f32::from_bits(1),
        f32::from_bits(0x3f800001),
    ] {
        match model.predict_class(row, value).unwrap_err() {
            GradientBoostingClassifierError::InvalidThreshold { value: got } => {
                if value.is_nan() {
                    assert!(got.is_nan());
                } else {
                    assert_eq!(got.to_bits(), f64::from(value).to_bits());
                }
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }
    assert!(matches!(
        model
            .predict_class(&Vector::from_slice(&[f32::NAN, 0.0]), f32::NAN)
            .unwrap_err(),
        GradientBoostingClassifierError::InvalidThreshold { .. }
    ));
    for value in [0.0_f32, -0.0_f32, 0.5_f32, 1.0_f32] {
        assert!(model.predict_class(row, value).is_ok());
    }
    assert_eq!(model.predict_class(row, -0.0).unwrap(), 1);
    assert_eq!(model.predict_class(row, 1.0).unwrap(), 0);
}

#[test]
fn grouped_cap_empty_oversize_and_threshold_precedence() {
    let (features, model) = literal64();
    let batch = obs64(&features);
    let empty: Vec<Observation<Vector64>> = Vec::new();
    assert!(model.predict_margin_batch(&empty, 0).unwrap().is_empty());
    assert!(
        model
            .predict_probability_batch(&empty, 0)
            .unwrap()
            .is_empty()
    );
    assert!(
        model
            .predict_class_batch(&empty, 0, 0.5)
            .unwrap()
            .is_empty()
    );
    let invalid_empty = model.predict_class_batch(&empty, 0, f64::NAN).unwrap_err();
    assert_eq!(invalid_empty.evaluated_rows, 0);
    assert_eq!(invalid_empty.row, None);
    assert!(matches!(
        invalid_empty.cause,
        GradientBoostingClassifierError::InvalidThreshold { value } if value.is_nan()
    ));
    let oversize = model.predict_margin_batch(&batch[..1], 0).unwrap_err();
    assert_eq!(
        oversize,
        GradientBoostingClassifierBatchPredictError {
            evaluated_rows: 0,
            row: None,
            cause: GradientBoostingClassifierError::BatchTooLarge {
                requested: 1,
                limit: 0,
                evaluated_rows: 0,
            },
        }
    );
    let threshold_over_oversize = model.predict_class_batch(&batch[..2], 1, 2.0).unwrap_err();
    assert_eq!(threshold_over_oversize.evaluated_rows, 0);
    assert!(matches!(
        threshold_over_oversize.cause,
        GradientBoostingClassifierError::InvalidThreshold { .. }
    ));
    let invalid_row = vec![
        Observation::new(Vector64::from_slice(&[f64::NAN])),
        Observation::new(features[0].clone()),
    ];
    let threshold_over_row = model
        .predict_class_batch(&invalid_row, 16, f64::INFINITY)
        .unwrap_err();
    assert!(matches!(
        threshold_over_row.cause,
        GradientBoostingClassifierError::InvalidThreshold { .. }
    ));

    let mut capped = spec64(2);
    capped.max_predictions = 2;
    let capped_model =
        fit_classifier_f64(&features, &[0, 0, 1, 1], &[0, 1, 2, 3], &capped).unwrap();
    assert_eq!(capped_model.max_predictions(), 2);
    assert_eq!(
        capped_model
            .predict_margin_batch(&batch[..2], 16)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        capped_model
            .predict_margin_batch(&batch, 16)
            .unwrap_err()
            .cause,
        GradientBoostingClassifierError::BatchTooLarge {
            requested: 4,
            limit: 2,
            evaluated_rows: 0,
        }
    );
    // Caller cap binds when smaller than the model cap.
    assert_eq!(
        capped_model
            .predict_margin_batch(&batch[..2], 1)
            .unwrap_err()
            .cause,
        GradientBoostingClassifierError::BatchTooLarge {
            requested: 2,
            limit: 1,
            evaluated_rows: 0,
        }
    );
    // Model cap binds when caller is larger.
    let five_rows: Vec<Observation<Vector64>> = (0..5)
        .map(|x| Observation::new(Vector64::from_slice(&[x as f64])))
        .collect();
    assert_eq!(
        capped_model
            .predict_margin_batch(&five_rows, 16)
            .unwrap_err()
            .cause,
        GradientBoostingClassifierError::BatchTooLarge {
            requested: 5,
            limit: 2,
            evaluated_rows: 0,
        }
    );

    let (features, model) = literal32();
    let batch = obs32(&features);
    let empty: Vec<Observation<Vector>> = Vec::new();
    assert!(model.predict_margin_batch(&empty, 0).unwrap().is_empty());
    assert!(
        model
            .predict_class_batch(&empty, 0, 0.5)
            .unwrap()
            .is_empty()
    );
    assert!(model.predict_class_batch(&empty, 0, f32::NAN).is_err());
    assert_eq!(
        model.predict_margin_batch(&batch, 0).unwrap_err().cause,
        GradientBoostingClassifierError::BatchTooLarge {
            requested: 4,
            limit: 0,
            evaluated_rows: 0,
        }
    );
}

#[test]
fn grouped_progress_first_failure_and_state_model_equality() {
    let (features, model) = literal64();
    let batch = obs64(&features);
    let margin = model.predict_margin_batch(&batch, 16).unwrap();
    let probability = model.predict_probability_batch(&batch, 16).unwrap();
    let class = model
        .predict_class_batch(&batch, 16, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
        .unwrap();
    for (index, row) in features.iter().enumerate() {
        assert_eq!(
            margin[index].to_bits(),
            model.predict_margin(row).unwrap().to_bits()
        );
        assert_eq!(
            probability[index].to_bits(),
            model.predict_probability(row).unwrap().to_bits()
        );
        assert_eq!(
            class[index],
            model
                .predict_class(row, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
                .unwrap()
        );
        for prior in [0.0_f64, -0.0_f64, f64::NAN, f64::INFINITY, 42.0] {
            assert_eq!(
                model
                    .update(&prior, &Observation::new(row.clone()))
                    .unwrap()
                    .to_bits(),
                probability[index].to_bits()
            );
        }
    }
    let first = model
        .update(&-1.0, &Observation::new(features[2].clone()))
        .unwrap();
    let second = model
        .update(&77.0, &Observation::new(features[2].clone()))
        .unwrap();
    assert_eq!(first.to_bits(), second.to_bits());
    assert_eq!(
        process_one(&model, &0.0, &Observation::new(features[2].clone()))
            .unwrap()
            .to_bits(),
        probability[2].to_bits()
    );

    let bad = Observation::new(Vector64::from_slice(&[f64::NAN]));
    let progress = vec![
        Observation::new(features[0].clone()),
        bad.clone(),
        Observation::new(features[2].clone()),
    ];
    assert_eq!(
        model.predict_margin_batch(&progress, 16).unwrap_err(),
        GradientBoostingClassifierBatchPredictError {
            evaluated_rows: 1,
            row: Some(1),
            cause: GradientBoostingClassifierError::NonFiniteInput { row: 1 },
        }
    );
    let multi = vec![
        Observation::new(features[0].clone()),
        Observation::new(Vector64::from_slice(&[f64::INFINITY])),
        bad,
    ];
    let failure = model.predict_probability_batch(&multi, 16).unwrap_err();
    assert_eq!(failure.evaluated_rows, 1);
    assert_eq!(failure.row, Some(1));
    assert_eq!(
        failure.cause,
        GradientBoostingClassifierError::NonFiniteInput { row: 1 }
    );
    let wrong_dim = Observation::new(Vector64::from_slice(&[0.0, 0.0]));
    let dim = model
        .predict_margin_batch(&[Observation::new(features[0].clone()), wrong_dim], 16)
        .unwrap_err();
    assert_eq!(dim.evaluated_rows, 1);
    assert_eq!(dim.row, Some(1));
    assert_eq!(
        dim.cause,
        GradientBoostingClassifierError::DimensionMismatch {
            expected: 1,
            actual: 2,
        }
    );
    let prior = 3.25_f64;
    let error = model
        .update(&prior, &Observation::new(Vector64::from_slice(&[f64::NAN])))
        .unwrap_err();
    assert_eq!(
        error,
        model
            .predict_probability(&Vector64::from_slice(&[f64::NAN]))
            .unwrap_err()
    );
    assert_eq!(prior.to_bits(), 3.25_f64.to_bits());
    assert_eq!(
        model
            .update(&prior, &Observation::new(features[2].clone()))
            .unwrap()
            .to_bits(),
        probability[2].to_bits()
    );

    let (features, model) = literal32();
    let batch = obs32(&features);
    let probability = model.predict_probability_batch(&batch, 16).unwrap();
    let class = model
        .predict_class_batch(&batch, 16, GradientBoostingClassifier::DEFAULT_THRESHOLD)
        .unwrap();
    for (index, row) in features.iter().enumerate() {
        assert_eq!(
            model.predict_margin(row).unwrap().to_bits(),
            model.predict_margin_batch(&batch, 16).unwrap()[index].to_bits()
        );
        assert_eq!(
            model.predict_probability(row).unwrap().to_bits(),
            probability[index].to_bits()
        );
        assert_eq!(
            class[index],
            model
                .predict_class(row, GradientBoostingClassifier::DEFAULT_THRESHOLD)
                .unwrap()
        );
        assert_eq!(
            model
                .update(&123.0_f32, &Observation::new(row.clone()))
                .unwrap()
                .to_bits(),
            probability[index].to_bits()
        );
    }
    let bad = Observation::new(Vector::from_slice(&[f32::NAN]));
    let failure = model
        .predict_margin_batch(&[Observation::new(features[0].clone()), bad], 16)
        .unwrap_err();
    assert_eq!(failure.evaluated_rows, 1);
    assert_eq!(
        failure.cause,
        GradientBoostingClassifierError::NonFiniteInput { row: 1 }
    );
}

#[test]
fn model_profile_fields_and_immutability_remain_stable_during_serving() {
    let (features64, model64) = literal64();
    let snapshot64 = model64.clone();
    let (features32, model32) = literal32();
    let snapshot32 = model32.clone();
    let _ = model64.predict_probability(&features64[0]).unwrap();
    let _ = model64.predict_class(&features64[3], 0.5).unwrap();
    let _ = model64
        .predict_margin_batch(&obs64(&features64), 16)
        .unwrap();
    let _ = model64
        .update(&0.0, &Observation::new(features64[0].clone()))
        .unwrap();
    let _ = model32.predict_probability(&features32[0]).unwrap();
    let _ = model32.predict_class(&features32[3], 0.5).unwrap();
    let _ = model32
        .predict_margin_batch(&obs32(&features32), 16)
        .unwrap();
    let _ = model32
        .update(&0.0, &Observation::new(features32[0].clone()))
        .unwrap();
    assert_eq!(model64, snapshot64);
    assert_eq!(model32, snapshot32);
    assert_eq!(model64.feature_dimension(), 1);
    assert_eq!(model32.feature_dimension(), 1);
    assert_eq!(model64.rounds(), 2);
    assert_eq!(model32.rounds(), 2);
    assert_eq!(
        GradientBoostingClassifier64::DEFAULT_THRESHOLD.to_bits(),
        0.5_f64.to_bits()
    );
    assert_eq!(
        GradientBoostingClassifier::DEFAULT_THRESHOLD.to_bits(),
        0.5_f32.to_bits()
    );
    // Envelope diagnostic types are public and carry the objective profile.
    let _ = (
        ServingProfile::A,
        ServingProfile::C,
        ServingField::InitialScore,
        ServingField::Prediction,
    );
}

#[test]
fn unbalanced_public_fit_profile_a_nonzero_initial_score_serving_sensitivity() {
    let (features, model) = unbalanced64();
    assert_eq!(model.initial_score().to_bits(), 0xbff193ea7aad030a);
    assert_eq!(model.feature_dimension(), 1);
    assert_eq!(model.rounds(), 1);
    assert_eq!(model.trees().len(), 1);
    let nodes = model.trees()[0].nodes();
    assert_eq!(nodes.len(), 3);
    match &nodes[0] {
        DecisionTreeNode64::Split {
            feature_index,
            threshold,
            left,
            right,
        } => {
            assert_eq!(*feature_index, 0);
            assert_eq!(threshold.to_bits(), 2.0_f64.to_bits());
            assert_eq!((*left, *right), (1, 2));
        }
        other => panic!("unexpected root node: {other:?}"),
    }
    match &nodes[1] {
        DecisionTreeNode64::Leaf { value } => assert_eq!(value.to_bits(), 0xbfe5555555555557),
        other => panic!("unexpected left leaf: {other:?}"),
    }
    match &nodes[2] {
        DecisionTreeNode64::Leaf { value } => assert_eq!(value.to_bits(), 0x4000000000000000),
        other => panic!("unexpected right leaf: {other:?}"),
    }

    let expected_left_margin = 0xbffc3e952557adb6_u64;
    let expected_right_margin = 0x3fecd82b0aa5f9ec_u64;
    let expected_left_probability = 0x3fc2b466cf4c8823_u64;
    let expected_right_probability = 0x3fe6c26f0d3fb91c_u64;
    let expected_margins = [
        expected_left_margin,
        expected_left_margin,
        expected_left_margin,
        expected_right_margin,
    ];
    let expected_probabilities = [
        expected_left_probability,
        expected_left_probability,
        expected_left_probability,
        expected_right_probability,
    ];
    for (index, row) in features.iter().enumerate() {
        let margin = model.predict_margin(row).unwrap();
        assert_eq!(margin.to_bits(), expected_margins[index]);
        let probability = model.predict_probability(row).unwrap();
        assert_eq!(probability.to_bits(), expected_probabilities[index]);
        assert!(probability.is_finite());
        assert!((0.0_f64..=1.0).contains(&probability));
    }
    // Correct F0+delta bits must not equal 0+delta or F0+F0+delta counterfactuals.
    let omitted_left = 0xbfe5555555555557_u64;
    let omitted_right = 0x4000000000000000_u64;
    let double_left = 0xc006e93fd0025860_u64;
    let double_right = 0xbfc93ea7aad030a0_u64;
    let left_margin_bits = model.predict_margin(&features[0]).unwrap().to_bits();
    assert_eq!(left_margin_bits, expected_left_margin);
    assert_ne!(left_margin_bits, omitted_left);
    assert_ne!(left_margin_bits, double_left);
    let right_margin_bits = model.predict_margin(&features[3]).unwrap().to_bits();
    assert_eq!(right_margin_bits, expected_right_margin);
    assert_ne!(right_margin_bits, omitted_right);
    assert_ne!(right_margin_bits, double_right);

    let probe_left = Vector64::from_slice(&[-1.0]);
    let probe_right = Vector64::from_slice(&[5.5]);
    assert_eq!(
        model.predict_margin(&probe_left).unwrap().to_bits(),
        expected_left_margin
    );
    assert_eq!(
        model.predict_margin(&probe_right).unwrap().to_bits(),
        expected_right_margin
    );
    assert_eq!(
        model.predict_probability(&probe_left).unwrap().to_bits(),
        expected_left_probability
    );
    assert_eq!(
        model.predict_probability(&probe_right).unwrap().to_bits(),
        expected_right_probability
    );

    let default_threshold = GradientBoostingClassifier64::DEFAULT_THRESHOLD;
    assert_eq!(default_threshold.to_bits(), 0.5_f64.to_bits());
    let expected_default_classes = [0u8, 0, 0, 1];
    for (index, row) in features.iter().enumerate() {
        assert_eq!(
            model.predict_class(row, default_threshold).unwrap(),
            expected_default_classes[index]
        );
        let probability_bits = expected_probabilities[index];
        assert_eq!(
            model
                .predict_class(row, f64::from_bits(probability_bits))
                .unwrap(),
            1
        );
        assert_eq!(
            model
                .predict_class(row, f64::from_bits(probability_bits + 1))
                .unwrap(),
            0
        );
        assert_eq!(
            model
                .predict_class(row, f64::from_bits(probability_bits - 1))
                .unwrap(),
            1
        );
    }
    assert_eq!(model.predict_class(&features[0], 0.25).unwrap(), 0);
    assert_eq!(model.predict_class(&features[3], 0.25).unwrap(), 1);
    assert_eq!(model.predict_class(&features[0], 0.75).unwrap(), 0);
    assert_eq!(model.predict_class(&features[3], 0.75).unwrap(), 0);

    let batch_vectors = [
        features[3].clone(),
        features[0].clone(),
        features[2].clone(),
        features[3].clone(),
        probe_left.clone(),
    ];
    let batch: Vec<Observation<Vector64>> = batch_vectors
        .iter()
        .cloned()
        .map(Observation::new)
        .collect();
    let expected_group_margins = [
        expected_right_margin,
        expected_left_margin,
        expected_left_margin,
        expected_right_margin,
        expected_left_margin,
    ];
    let expected_group_probabilities = [
        expected_right_probability,
        expected_left_probability,
        expected_left_probability,
        expected_right_probability,
        expected_left_probability,
    ];
    let expected_group_classes = [1u8, 0, 0, 1, 0];
    let model_cap = model.max_predictions();
    assert!(model_cap >= batch.len());
    let grouped_margins = model.predict_margin_batch(&batch, model_cap).unwrap();
    let grouped_probabilities = model.predict_probability_batch(&batch, model_cap).unwrap();
    let grouped_classes = model
        .predict_class_batch(&batch, batch.len(), default_threshold)
        .unwrap();
    for (index, row) in batch_vectors.iter().enumerate() {
        assert_eq!(
            grouped_margins[index].to_bits(),
            expected_group_margins[index]
        );
        assert_eq!(
            grouped_probabilities[index].to_bits(),
            expected_group_probabilities[index]
        );
        assert_eq!(grouped_classes[index], expected_group_classes[index]);
        assert_eq!(
            grouped_margins[index].to_bits(),
            model.predict_margin(row).unwrap().to_bits()
        );
        assert_eq!(
            grouped_probabilities[index].to_bits(),
            model.predict_probability(row).unwrap().to_bits()
        );
        assert_eq!(
            grouped_classes[index],
            model.predict_class(row, default_threshold).unwrap()
        );
    }
    let grouped_classes_075 = model
        .predict_class_batch(&batch, batch.len(), 0.75)
        .unwrap();
    assert_eq!(grouped_classes_075, vec![0u8, 0, 0, 0, 0]);

    for (index, row) in features.iter().enumerate() {
        let observation = Observation::new(row.clone());
        for prior in [0.0_f64, 0.75_f64, 1.0_f64] {
            let updated = model.update(&prior, &observation).unwrap();
            assert_eq!(updated.to_bits(), expected_probabilities[index]);
            assert_eq!(
                updated.to_bits(),
                model.predict_probability(row).unwrap().to_bits()
            );
        }
    }
    assert_eq!(
        process_one(&model, &0.25_f64, &Observation::new(features[3].clone()))
            .unwrap()
            .to_bits(),
        expected_right_probability
    );

    let snapshot = model.clone();
    for _ in 0..2 {
        assert_eq!(
            model.predict_margin(&features[0]).unwrap().to_bits(),
            expected_left_margin
        );
        assert_eq!(
            model.predict_margin(&features[3]).unwrap().to_bits(),
            expected_right_margin
        );
        assert_eq!(
            model.predict_probability(&features[0]).unwrap().to_bits(),
            expected_left_probability
        );
        assert_eq!(
            model.predict_probability(&features[3]).unwrap().to_bits(),
            expected_right_probability
        );
        assert_eq!(
            model
                .predict_class_batch(&batch, batch.len(), default_threshold)
                .unwrap(),
            grouped_classes
        );
    }
    let prior = 0.5_f64;
    let bad_observation = Observation::new(Vector64::from_slice(&[f64::NAN]));
    let error = model.update(&prior, &bad_observation).unwrap_err();
    assert_eq!(
        error,
        GradientBoostingClassifierError::NonFiniteInput { row: 0 }
    );
    assert_eq!(
        model
            .predict_probability(&Vector64::from_slice(&[f64::NAN]))
            .unwrap_err(),
        GradientBoostingClassifierError::NonFiniteInput { row: 0 }
    );
    assert_eq!(prior.to_bits(), 0.5_f64.to_bits());
    assert_eq!(
        model
            .update(&prior, &Observation::new(features[3].clone()))
            .unwrap()
            .to_bits(),
        expected_right_probability
    );
    assert_eq!(model, snapshot);
}

#[test]
fn unbalanced_public_fit_profile_c_nonzero_initial_score_serving_sensitivity() {
    let (features, model) = unbalanced32();
    assert_eq!(model.initial_score().to_bits(), 0xbf8c9f54);
    assert_eq!(model.feature_dimension(), 1);
    assert_eq!(model.rounds(), 1);
    assert_eq!(model.trees().len(), 1);
    let nodes = model.trees()[0].nodes();
    assert_eq!(nodes.len(), 3);
    match &nodes[0] {
        DecisionTreeNode::Split {
            feature_index,
            threshold,
            left,
            right,
        } => {
            assert_eq!(*feature_index, 0);
            assert_eq!(threshold.to_bits(), 2.0_f32.to_bits());
            assert_eq!((*left, *right), (1, 2));
        }
        other => panic!("unexpected root node: {other:?}"),
    }
    match &nodes[1] {
        DecisionTreeNode::Leaf { value } => assert_eq!(value.to_bits(), 0xbf2aaaa9),
        other => panic!("unexpected left leaf: {other:?}"),
    }
    match &nodes[2] {
        DecisionTreeNode::Leaf { value } => assert_eq!(value.to_bits(), 0x40000000),
        other => panic!("unexpected right leaf: {other:?}"),
    }

    let expected_left_margin = 0xbfe1f4a8_u32;
    let expected_right_margin = 0x3f66c158_u32;
    let expected_left_probability = 0x3e15a338_u32;
    let expected_right_probability = 0x3f361378_u32;
    let expected_margins = [
        expected_left_margin,
        expected_left_margin,
        expected_left_margin,
        expected_right_margin,
    ];
    let expected_probabilities = [
        expected_left_probability,
        expected_left_probability,
        expected_left_probability,
        expected_right_probability,
    ];
    for (index, row) in features.iter().enumerate() {
        let margin = model.predict_margin(row).unwrap();
        assert_eq!(margin.to_bits(), expected_margins[index]);
        let probability = model.predict_probability(row).unwrap();
        assert_eq!(probability.to_bits(), expected_probabilities[index]);
        assert!(probability.is_finite());
        assert!((0.0_f32..=1.0).contains(&probability));
    }
    let omitted_left = 0xbf2aaaa9_u32;
    let omitted_right = 0x40000000_u32;
    let double_left = 0xc03749fe_u32;
    let double_right = 0xbe49f540_u32;
    let left_margin_bits = model.predict_margin(&features[0]).unwrap().to_bits();
    assert_eq!(left_margin_bits, expected_left_margin);
    assert_ne!(left_margin_bits, omitted_left);
    assert_ne!(left_margin_bits, double_left);
    let right_margin_bits = model.predict_margin(&features[3]).unwrap().to_bits();
    assert_eq!(right_margin_bits, expected_right_margin);
    assert_ne!(right_margin_bits, omitted_right);
    assert_ne!(right_margin_bits, double_right);

    let probe_left = Vector::from_slice(&[-1.0]);
    let probe_right = Vector::from_slice(&[5.5]);
    assert_eq!(
        model.predict_margin(&probe_left).unwrap().to_bits(),
        expected_left_margin
    );
    assert_eq!(
        model.predict_margin(&probe_right).unwrap().to_bits(),
        expected_right_margin
    );
    assert_eq!(
        model.predict_probability(&probe_left).unwrap().to_bits(),
        expected_left_probability
    );
    assert_eq!(
        model.predict_probability(&probe_right).unwrap().to_bits(),
        expected_right_probability
    );

    let default_threshold = GradientBoostingClassifier::DEFAULT_THRESHOLD;
    assert_eq!(default_threshold.to_bits(), 0.5_f32.to_bits());
    let expected_default_classes = [0u8, 0, 0, 1];
    for (index, row) in features.iter().enumerate() {
        assert_eq!(
            model.predict_class(row, default_threshold).unwrap(),
            expected_default_classes[index]
        );
        let probability_bits = expected_probabilities[index];
        assert_eq!(
            model
                .predict_class(row, f32::from_bits(probability_bits))
                .unwrap(),
            1
        );
        assert_eq!(
            model
                .predict_class(row, f32::from_bits(probability_bits + 1))
                .unwrap(),
            0
        );
        assert_eq!(
            model
                .predict_class(row, f32::from_bits(probability_bits - 1))
                .unwrap(),
            1
        );
    }
    assert_eq!(model.predict_class(&features[0], 0.25).unwrap(), 0);
    assert_eq!(model.predict_class(&features[3], 0.25).unwrap(), 1);
    assert_eq!(model.predict_class(&features[0], 0.75).unwrap(), 0);
    assert_eq!(model.predict_class(&features[3], 0.75).unwrap(), 0);

    let batch_vectors = [
        features[3].clone(),
        features[0].clone(),
        features[2].clone(),
        features[3].clone(),
        probe_left.clone(),
    ];
    let batch: Vec<Observation<Vector>> = batch_vectors
        .iter()
        .cloned()
        .map(Observation::new)
        .collect();
    let expected_group_margins = [
        expected_right_margin,
        expected_left_margin,
        expected_left_margin,
        expected_right_margin,
        expected_left_margin,
    ];
    let expected_group_probabilities = [
        expected_right_probability,
        expected_left_probability,
        expected_left_probability,
        expected_right_probability,
        expected_left_probability,
    ];
    let expected_group_classes = [1u8, 0, 0, 1, 0];
    let model_cap = model.max_predictions();
    assert!(model_cap >= batch.len());
    let grouped_margins = model.predict_margin_batch(&batch, model_cap).unwrap();
    let grouped_probabilities = model.predict_probability_batch(&batch, model_cap).unwrap();
    let grouped_classes = model
        .predict_class_batch(&batch, batch.len(), default_threshold)
        .unwrap();
    for (index, row) in batch_vectors.iter().enumerate() {
        assert_eq!(
            grouped_margins[index].to_bits(),
            expected_group_margins[index]
        );
        assert_eq!(
            grouped_probabilities[index].to_bits(),
            expected_group_probabilities[index]
        );
        assert_eq!(grouped_classes[index], expected_group_classes[index]);
        assert_eq!(
            grouped_margins[index].to_bits(),
            model.predict_margin(row).unwrap().to_bits()
        );
        assert_eq!(
            grouped_probabilities[index].to_bits(),
            model.predict_probability(row).unwrap().to_bits()
        );
        assert_eq!(
            grouped_classes[index],
            model.predict_class(row, default_threshold).unwrap()
        );
    }
    let grouped_classes_075 = model
        .predict_class_batch(&batch, batch.len(), 0.75)
        .unwrap();
    assert_eq!(grouped_classes_075, vec![0u8, 0, 0, 0, 0]);

    for (index, row) in features.iter().enumerate() {
        let observation = Observation::new(row.clone());
        for prior in [0.0_f32, 0.75_f32, 1.0_f32] {
            let updated = model.update(&prior, &observation).unwrap();
            assert_eq!(updated.to_bits(), expected_probabilities[index]);
            assert_eq!(
                updated.to_bits(),
                model.predict_probability(row).unwrap().to_bits()
            );
        }
    }
    assert_eq!(
        process_one(&model, &0.25_f32, &Observation::new(features[3].clone()))
            .unwrap()
            .to_bits(),
        expected_right_probability
    );

    let snapshot = model.clone();
    for _ in 0..2 {
        assert_eq!(
            model.predict_margin(&features[0]).unwrap().to_bits(),
            expected_left_margin
        );
        assert_eq!(
            model.predict_margin(&features[3]).unwrap().to_bits(),
            expected_right_margin
        );
        assert_eq!(
            model.predict_probability(&features[0]).unwrap().to_bits(),
            expected_left_probability
        );
        assert_eq!(
            model.predict_probability(&features[3]).unwrap().to_bits(),
            expected_right_probability
        );
        assert_eq!(
            model
                .predict_class_batch(&batch, batch.len(), default_threshold)
                .unwrap(),
            grouped_classes
        );
    }
    let prior = 0.5_f32;
    let bad_observation = Observation::new(Vector::from_slice(&[f32::NAN]));
    let error = model.update(&prior, &bad_observation).unwrap_err();
    assert_eq!(
        error,
        GradientBoostingClassifierError::NonFiniteInput { row: 0 }
    );
    assert_eq!(
        model
            .predict_probability(&Vector::from_slice(&[f32::NAN]))
            .unwrap_err(),
        GradientBoostingClassifierError::NonFiniteInput { row: 0 }
    );
    assert_eq!(prior.to_bits(), 0.5_f32.to_bits());
    assert_eq!(
        model
            .update(&prior, &Observation::new(features[3].clone()))
            .unwrap()
            .to_bits(),
        expected_right_probability
    );
    assert_eq!(model, snapshot);
}

#[test]
fn public_converted_profile_b_scalar_grouped_state_and_threshold_controls() {
    let (_features, source) = unbalanced64();
    let converted = source.to_serving_f32().unwrap();
    assert_eq!(converted.initial_score().to_bits(), 0xbf8c_9f54);
    assert_eq!(converted.feature_dimension(), 1);
    assert_eq!(converted.rounds(), 1);
    assert_eq!(converted.max_predictions(), source.max_predictions());

    let left_margin = 0xbfe1_f4aa_u32;
    let right_margin = 0x3f66_c158_u32;
    let left_probability = 0x3e15_a336_u32;
    let right_probability = 0x3f36_1378_u32;
    let scalar_rows = [-1.5_f32, 0.0, 2.0, 2.25, 3.0, 5.5];
    for value in scalar_rows {
        let row = Vector::from_slice(&[value]);
        let margin = converted.predict_margin(&row).unwrap();
        let probability = converted.predict_probability(&row).unwrap();
        if value <= 2.0 {
            assert_eq!(margin.to_bits(), left_margin);
            assert_eq!(probability.to_bits(), left_probability);
            assert_eq!(converted.predict_class(&row, 0.5).unwrap(), 0);
        } else {
            assert_eq!(margin.to_bits(), right_margin);
            assert_eq!(probability.to_bits(), right_probability);
            assert_eq!(converted.predict_class(&row, 0.5).unwrap(), 1);
        }
    }

    for (value, probability_bits, expected_above) in [
        (0.0_f32, left_probability, 0u8),
        (3.0_f32, right_probability, 0),
    ] {
        let row = Vector::from_slice(&[value]);
        let probability = converted.predict_probability(&row).unwrap();
        assert_eq!(probability.to_bits(), probability_bits);
        assert_eq!(converted.predict_class(&row, probability).unwrap(), 1);
        assert_eq!(
            converted
                .predict_class(&row, f32::from_bits(probability_bits - 1))
                .unwrap(),
            1
        );
        assert_eq!(
            converted
                .predict_class(&row, f32::from_bits(probability_bits + 1))
                .unwrap(),
            expected_above
        );
        assert_eq!(converted.predict_class(&row, 0.0).unwrap(), 1);
        assert_eq!(converted.predict_class(&row, -0.0).unwrap(), 1);
        assert_eq!(converted.predict_class(&row, 1.0).unwrap(), 0);
    }

    let nan_row = Vector::from_slice(&[f32::NAN]);
    assert_eq!(
        converted.predict_class(&nan_row, -0.25),
        Err(GradientBoostingClassifierError::InvalidThreshold {
            value: f64::from(-0.25_f32),
        })
    );
    assert_eq!(
        converted.predict_class(&nan_row, f32::from_bits(0x3f80_0001)),
        Err(GradientBoostingClassifierError::InvalidThreshold {
            value: f64::from(f32::from_bits(0x3f80_0001)),
        })
    );
    let threshold_error = converted
        .predict_class(&nan_row, f32::from_bits(0x7fc0_0000))
        .unwrap_err();
    assert!(matches!(
        threshold_error,
        GradientBoostingClassifierError::InvalidThreshold { value } if value.is_nan()
    ));
    assert_eq!(
        converted.predict_class(&nan_row, 0.5),
        Err(GradientBoostingClassifierError::NonFiniteInput { row: 0 })
    );

    let batch_inputs = [3.0_f32, 0.0, 2.0, 3.0, -1.5, 2.5];
    let observations: Vec<Observation<Vector>> = batch_inputs
        .iter()
        .map(|&x| Observation::new(Vector::from_slice(&[x])))
        .collect();
    let margins = converted.predict_margin_batch(&observations, 8).unwrap();
    let probabilities = converted
        .predict_probability_batch(&observations, 8)
        .unwrap();
    let classes_025 = converted
        .predict_class_batch(&observations, 8, 0.25)
        .unwrap();
    let classes_075 = converted
        .predict_class_batch(&observations, 8, 0.75)
        .unwrap();
    for (index, &value) in batch_inputs.iter().enumerate() {
        let row = Vector::from_slice(&[value]);
        assert_eq!(
            margins[index].to_bits(),
            converted.predict_margin(&row).unwrap().to_bits()
        );
        assert_eq!(
            probabilities[index].to_bits(),
            converted.predict_probability(&row).unwrap().to_bits()
        );
        assert_eq!(
            classes_025[index],
            converted.predict_class(&row, 0.25).unwrap()
        );
        assert_eq!(
            classes_075[index],
            converted.predict_class(&row, 0.75).unwrap()
        );
    }

    assert_eq!(
        converted.predict_class_batch(&observations, 2, 0.5),
        Err(GradientBoostingClassifierBatchPredictError {
            evaluated_rows: 0,
            row: None,
            cause: GradientBoostingClassifierError::BatchTooLarge {
                requested: 6,
                limit: 2,
                evaluated_rows: 0,
            },
        })
    );
    let bad_observations: Vec<Observation<Vector>> = vec![
        Observation::new(Vector::from_slice(&[0.0])),
        Observation::new(Vector::from_slice(&[1.0])),
        Observation::new(Vector::from_slice(&[f32::NAN])),
        Observation::new(Vector::from_slice(&[2.0])),
    ];
    let batch_failure = converted
        .predict_margin_batch(&bad_observations, 8)
        .unwrap_err();
    assert_eq!(batch_failure.evaluated_rows, 2);
    assert_eq!(batch_failure.row, Some(2));
    assert_eq!(
        batch_failure.cause,
        GradientBoostingClassifierError::NonFiniteInput { row: 2 }
    );
    let threshold_batch_failure = converted
        .predict_class_batch(&bad_observations, 8, f32::from_bits(0x7fc0_0000))
        .unwrap_err();
    assert_eq!(threshold_batch_failure.evaluated_rows, 0);
    assert_eq!(threshold_batch_failure.row, None);
    assert!(matches!(
        threshold_batch_failure.cause,
        GradientBoostingClassifierError::InvalidThreshold { value } if value.is_nan()
    ));
    let retry_probabilities = converted
        .predict_probability_batch(&observations, 8)
        .unwrap();
    assert_eq!(retry_probabilities, probabilities);

    let observation = Observation::new(Vector::from_slice(&[0.0]));
    let scalar_probability = converted.predict_probability(observation.value()).unwrap();
    for prior in [0.0_f32, 0.75, 1.0] {
        let state = converted.update(&prior, &observation).unwrap();
        assert_eq!(state.to_bits(), scalar_probability.to_bits());
    }
    let processed = process_one(&converted, &-3.5_f32, &observation).unwrap();
    assert_eq!(processed.to_bits(), scalar_probability.to_bits());
    let failed_observation = Observation::new(Vector::from_slice(&[f32::NAN]));
    assert_eq!(
        converted.update(&scalar_probability, &failed_observation),
        Err(GradientBoostingClassifierError::NonFiniteInput { row: 0 })
    );
    assert_eq!(
        converted
            .update(&scalar_probability, &observation)
            .unwrap()
            .to_bits(),
        scalar_probability.to_bits()
    );

    let snapshot = converted.clone();
    let _ = converted.predict_probability(observation.value()).unwrap();
    assert_eq!(converted, snapshot);
    assert_eq!(converted.initial_score().to_bits(), 0xbf8c_9f54);
}
