//! GB-3 Profile A/C serving controls on test-built models.

use crate::foundation::numerical::{Vector, Vector64};
use crate::foundation::observation::Observation;
use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};

use crate::models::trees::gradient_boosting::error::{
    ConversionField, GradientBoostingBatchPredictError, GradientBoostingError, ServingField,
    ServingProfile,
};
use crate::models::trees::gradient_boosting::fit::{GradientBoosting, GradientBoosting64};

#[test]
fn c30_a_envelope_failure_at_round_zero() {
    let limit = 2.0_f64.powi(400);
    let tree =
        DecisionTree64::from_validated_parts(1, vec![DecisionTreeNode64::Leaf { value: limit }]);
    let model = GradientBoosting64::from_parts_for_test(1, limit, 16, vec![tree]);
    assert_eq!(model.rounds(), 1);
    let row = Vector64::from_slice(&[0.0]);
    let error = model.predict(&row).unwrap_err();
    assert_eq!(
        error,
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::A,
            field: ServingField::Prediction,
            round: 0,
            value: limit * 2.0,
        }
    );
    let batch = [Observation::new(row)];
    assert_eq!(
        model.predict_batch(&batch, 16).unwrap_err(),
        GradientBoostingBatchPredictError {
            evaluated_rows: 0,
            row: Some(0),
            cause: error,
        }
    );
}

#[test]
fn later_round_envelope_reports_the_zero_based_round() {
    let limit = 2.0_f64.powi(400);
    let first =
        DecisionTree64::from_validated_parts(1, vec![DecisionTreeNode64::Leaf { value: 0.0 }]);
    let second =
        DecisionTree64::from_validated_parts(1, vec![DecisionTreeNode64::Leaf { value: limit }]);
    let model = GradientBoosting64::from_parts_for_test(1, limit, 16, vec![first, second]);
    assert_eq!(model.rounds(), 2);
    let error = model.predict(&Vector64::from_slice(&[0.0])).unwrap_err();
    assert_eq!(
        error,
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::A,
            field: ServingField::Prediction,
            round: 1,
            value: limit * 2.0,
        }
    );
}

#[test]
fn c_envelope_failure_at_round_zero() {
    let limit = 2.0_f32.powi(40);
    let tree = DecisionTree::from_validated_parts(1, vec![DecisionTreeNode::Leaf { value: limit }]);
    let model = GradientBoosting::from_parts_for_test(1, limit, 16, vec![tree]);
    assert_eq!(model.rounds(), 1);
    let error = model.predict(&Vector::from_slice(&[0.0])).unwrap_err();
    assert_eq!(
        error,
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::C,
            field: ServingField::Prediction,
            round: 0,
            value: f64::from(limit * 2.0),
        }
    );
}

#[test]
fn initial_score_envelope_is_reported_before_any_tree() {
    let limit = 2.0_f64.powi(400);
    let tree =
        DecisionTree64::from_validated_parts(1, vec![DecisionTreeNode64::Leaf { value: 0.0 }]);
    let model = GradientBoosting64::from_parts_for_test(1, limit * 2.0, 16, vec![tree]);
    let error = model.predict(&Vector64::from_slice(&[0.0])).unwrap_err();
    assert_eq!(
        error,
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::A,
            field: ServingField::InitialScore,
            round: 0,
            value: limit * 2.0,
        }
    );
}

fn cyclic_tree() -> DecisionTree64 {
    DecisionTree64::from_validated_parts(
        1,
        vec![
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 0.0,
                left: 1,
                right: 2,
            },
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 0.0,
                left: 0,
                right: 2,
            },
            DecisionTreeNode64::Leaf { value: 0.0 },
        ],
    )
}

#[test]
fn non_finite_f0_fails_before_tree_traversal() {
    let row = Vector64::from_slice(&[0.0]);
    let finite = GradientBoosting64::from_parts_for_test(1, 0.0, 16, vec![cyclic_tree()]);
    assert_eq!(
        finite.predict(&row).unwrap_err(),
        GradientBoostingError::MalformedTraversal
    );

    for f0 in [f64::NAN, f64::INFINITY] {
        let model = GradientBoosting64::from_parts_for_test(1, f0, 16, vec![cyclic_tree()]);
        let error = model.predict(&row).unwrap_err();
        assert_eq!(error, GradientBoostingError::NonFiniteOutput { round: 0 });
        let batch = [Observation::new(row.clone())];
        assert_eq!(
            model.predict_batch(&batch, 16).unwrap_err(),
            GradientBoostingBatchPredictError {
                evaluated_rows: 0,
                row: Some(0),
                cause: GradientBoostingError::NonFiniteOutput { round: 0 },
            }
        );
    }
}

#[test]
fn non_finite_after_tree_zero_reports_the_same_round_zero_error() {
    let tree =
        DecisionTree::from_validated_parts(1, vec![DecisionTreeNode::Leaf { value: f32::NAN }]);
    let model = GradientBoosting::from_parts_for_test(1, 0.0, 16, vec![tree]);
    assert_eq!(model.rounds(), 1);
    let error = model.predict(&Vector::from_slice(&[0.0])).unwrap_err();
    assert_eq!(error, GradientBoostingError::NonFiniteOutput { round: 0 });
}

#[test]
fn grouped_failure_after_a_successful_row_reports_progress() {
    let limit = 2.0_f64.powi(400);
    let tree = DecisionTree64::from_validated_parts(
        1,
        vec![
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 0.0,
                left: 1,
                right: 2,
            },
            DecisionTreeNode64::Leaf { value: 0.0 },
            DecisionTreeNode64::Leaf { value: limit },
        ],
    );
    let model = GradientBoosting64::from_parts_for_test(1, limit, 16, vec![tree]);
    let batch = [
        Observation::new(Vector64::from_slice(&[0.0])),
        Observation::new(Vector64::from_slice(&[1.0])),
    ];
    assert_eq!(
        model.predict_batch(&batch, 16).unwrap_err(),
        GradientBoostingBatchPredictError {
            evaluated_rows: 1,
            row: Some(1),
            cause: GradientBoostingError::ServingEnvelopeExceeded {
                profile: ServingProfile::A,
                field: ServingField::Prediction,
                round: 0,
                value: limit * 2.0,
            },
        }
    );
}

fn conversion_model(initial_score: f64, nodes: Vec<DecisionTreeNode64>) -> GradientBoosting64 {
    GradientBoosting64::from_parts_for_test(
        1,
        initial_score,
        16,
        vec![DecisionTree64::from_validated_parts(1, nodes)],
    )
}

#[test]
fn leaf_envelope_precedes_a_later_threshold_overflow() {
    let limit = 2.0_f64.powi(40);
    let model = conversion_model(
        0.0,
        vec![
            DecisionTreeNode64::Leaf { value: 3.0 * limit },
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 2.0_f64.powi(130),
                left: 2,
                right: 3,
            },
            DecisionTreeNode64::Leaf { value: 0.0 },
            DecisionTreeNode64::Leaf { value: 0.0 },
        ],
    );
    assert_eq!(
        model.to_serving_f32().unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::Leaf,
            round: 0,
            value: 3.0 * limit,
        }
    );
}

#[test]
fn threshold_overflow_precedes_a_later_leaf_envelope() {
    let limit = 2.0_f64.powi(40);
    let model = conversion_model(
        0.0,
        vec![
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 2.0_f64.powi(130),
                left: 1,
                right: 2,
            },
            DecisionTreeNode64::Leaf { value: 3.0 * limit },
            DecisionTreeNode64::Leaf { value: 0.0 },
        ],
    );
    assert_eq!(
        model.to_serving_f32().unwrap_err(),
        GradientBoostingError::ConversionOverflow {
            round: 0,
            node: Some(0),
            field: ConversionField::Threshold,
        }
    );
}

#[test]
fn initial_score_conversion_failures_precede_tree_nodes() {
    let cases = [
        (
            f64::NAN,
            GradientBoostingError::ConversionSourceNonFinite {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            },
        ),
        (
            f64::INFINITY,
            GradientBoostingError::ConversionSourceNonFinite {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            },
        ),
        (
            2.0_f64.powi(200),
            GradientBoostingError::ConversionOverflow {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            },
        ),
        (
            2.0_f64.powi(-200),
            GradientBoostingError::ConversionUnderflow {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            },
        ),
    ];
    for (initial_score, expected) in cases {
        let model = conversion_model(
            initial_score,
            vec![DecisionTreeNode64::Leaf {
                value: 2.0_f64.powi(400),
            }],
        );
        assert_eq!(model.to_serving_f32().unwrap_err(), expected);
    }
}

#[test]
fn leaf_and_threshold_narrowing_errors_are_typed() {
    let cases = [
        (
            vec![DecisionTreeNode64::Leaf {
                value: 2.0_f64.powi(200),
            }],
            GradientBoostingError::ConversionOverflow {
                round: 0,
                node: Some(0),
                field: ConversionField::Leaf,
            },
        ),
        (
            vec![DecisionTreeNode64::Leaf {
                value: 2.0_f64.powi(-200),
            }],
            GradientBoostingError::ConversionUnderflow {
                round: 0,
                node: Some(0),
                field: ConversionField::Leaf,
            },
        ),
        (
            vec![
                DecisionTreeNode64::Split {
                    feature_index: 0,
                    threshold: 2.0_f64.powi(130),
                    left: 1,
                    right: 2,
                },
                DecisionTreeNode64::Leaf { value: 0.0 },
                DecisionTreeNode64::Leaf { value: 0.0 },
            ],
            GradientBoostingError::ConversionOverflow {
                round: 0,
                node: Some(0),
                field: ConversionField::Threshold,
            },
        ),
        (
            vec![
                DecisionTreeNode64::Split {
                    feature_index: 0,
                    threshold: 2.0_f64.powi(-200),
                    left: 1,
                    right: 2,
                },
                DecisionTreeNode64::Leaf { value: 0.0 },
                DecisionTreeNode64::Leaf { value: 0.0 },
            ],
            GradientBoostingError::ConversionUnderflow {
                round: 0,
                node: Some(0),
                field: ConversionField::Threshold,
            },
        ),
    ];
    for (nodes, expected) in cases {
        let model = conversion_model(0.0, nodes);
        assert_eq!(model.to_serving_f32().unwrap_err(), expected);
    }
}

#[test]
fn f0_above_the_serving_score_envelope_is_rejected() {
    let limit = 2.0_f64.powi(41);
    let model = conversion_model(limit, vec![DecisionTreeNode64::Leaf { value: 0.0 }]);
    assert_eq!(
        model.to_serving_f32().unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::InitialScore,
            round: 0,
            value: limit,
        }
    );
}

#[test]
fn threshold_above_the_score_envelope_is_accepted() {
    let threshold = 2.0_f64.powi(41);
    let model = conversion_model(
        0.0,
        vec![
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold,
                left: 1,
                right: 2,
            },
            DecisionTreeNode64::Leaf { value: -0.0 },
            DecisionTreeNode64::Leaf { value: 1.0 },
        ],
    );
    let converted = model.to_serving_f32().unwrap();
    assert_eq!(converted.feature_dimension(), 1);
    assert_eq!(converted.max_predictions(), 16);
    assert_eq!(converted.rounds(), 1);
    assert!(converted.retained_bytes() > 0);
    match &converted.trees()[0].nodes()[0] {
        DecisionTreeNode::Split {
            feature_index,
            threshold: narrowed,
            left,
            right,
        } => {
            assert_eq!(*feature_index, 0);
            assert_eq!(narrowed.to_bits(), (2.0_f32.powi(41)).to_bits());
            assert_eq!((*left, *right), (1, 2));
        }
        other => panic!("expected a split, got {other:?}"),
    }
}

#[test]
fn signed_zero_is_preserved_in_f0_and_leaves() {
    let model = conversion_model(-0.0, vec![DecisionTreeNode64::Leaf { value: -0.0 }]);
    let converted = model.to_serving_f32().unwrap();
    assert_eq!(converted.initial_score().to_bits(), (-0.0f32).to_bits());
    match &converted.trees()[0].nodes()[0] {
        DecisionTreeNode::Leaf { value } => {
            assert_eq!(value.to_bits(), (-0.0f32).to_bits());
        }
        other => panic!("expected a leaf, got {other:?}"),
    }
}

#[test]
fn conversion_failure_leaves_the_source_model_intact() {
    let model = conversion_model(
        0.0,
        vec![DecisionTreeNode64::Leaf {
            value: 3.0 * 2.0_f64.powi(40),
        }],
    );
    let snapshot = model.clone();
    let before = model.predict(&Vector64::from_slice(&[0.0])).unwrap();
    assert!(model.to_serving_f32().is_err());
    assert_eq!(model, snapshot);
    assert_eq!(
        model
            .predict(&Vector64::from_slice(&[0.0]))
            .unwrap()
            .to_bits(),
        before.to_bits()
    );
}

#[test]
fn converted_profile_b_reports_b_at_the_f0_2_40_boundary() {
    let limit = 2.0_f64.powi(40);
    let tree = DecisionTree64::from_validated_parts(
        1,
        vec![
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 0.5,
                left: 1,
                right: 2,
            },
            DecisionTreeNode64::Leaf { value: limit },
            DecisionTreeNode64::Leaf { value: 0.0 },
        ],
    );
    let source = GradientBoosting64::from_parts_for_test(1, limit, 7, vec![tree]);
    let source_snapshot = source.clone();

    let converted = source
        .to_serving_f32()
        .expect("F0 and delta at 2^40 must convert");

    // f32 F0, cap, dimension, rounds, and pre-order topology are preserved.
    assert_eq!(
        converted.initial_score().to_bits(),
        (2.0_f32.powi(40)).to_bits()
    );
    assert_eq!(converted.max_predictions(), 7);
    assert_eq!(converted.feature_dimension(), 1);
    assert_eq!(converted.rounds(), 1);
    assert!(converted.retained_bytes() > 0);
    let nodes = converted.trees()[0].nodes();
    assert_eq!(nodes.len(), 3);
    match &nodes[0] {
        DecisionTreeNode::Split {
            feature_index,
            threshold,
            left,
            right,
        } => {
            assert_eq!(*feature_index, 0);
            assert_eq!(threshold.to_bits(), 0.5f32.to_bits());
            assert_eq!((*left, *right), (1, 2));
        }
        other => panic!("expected split, got {other:?}"),
    }
    assert!(matches!(
        &nodes[1],
        DecisionTreeNode::Leaf { value } if value.to_bits() == (2.0f32.powi(40)).to_bits()
    ));
    assert!(matches!(
        &nodes[2],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0.0f32.to_bits()
    ));

    // F0 + delta = 2^41 on the left leaf; Profile B must be reported.
    let expected = GradientBoostingError::ServingEnvelopeExceeded {
        profile: ServingProfile::B,
        field: ServingField::Prediction,
        round: 0,
        value: 2.0_f64.powi(41),
    };
    let left = Vector::from_slice(&[0.0]);
    assert_eq!(converted.predict(&left).unwrap_err(), expected.clone());

    // Grouped prediction evaluates the right-leaf row first, then reports row 1.
    let batch = [
        Observation::new(Vector::from_slice(&[1.0])),
        Observation::new(Vector::from_slice(&[0.0])),
    ];
    assert_eq!(
        converted.predict_batch(&batch, 16).unwrap_err(),
        GradientBoostingBatchPredictError {
            evaluated_rows: 1,
            row: Some(1),
            cause: expected,
        }
    );

    // Conversion leaves the source A model bitwise unchanged and still valid.
    assert_eq!(source, source_snapshot);
    assert_eq!(
        source.predict(&Vector64::from_slice(&[0.0])).unwrap(),
        2.0_f64.powi(41)
    );
}
