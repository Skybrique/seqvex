//! Public native classifier fitting, models, accessors and learning controls.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};
use seqvex::models::trees::gradient_boosting::{
    DEFAULT_MAX_PREDICTIONS, GradientBoostingClassifier, GradientBoostingClassifier64,
    GradientBoostingClassifierError, GradientBoostingClassifierSpec32,
    GradientBoostingClassifierSpec64, fit_classifier_f32, fit_classifier_f64,
};

fn spec64(rounds: usize) -> GradientBoostingClassifierSpec64 {
    GradientBoostingClassifierSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn spec32(rounds: usize) -> GradientBoostingClassifierSpec32 {
    GradientBoostingClassifierSpec32::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn features64() -> Vec<Vector64> {
    [0.0_f64, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect()
}

fn features32() -> Vec<Vector> {
    [0.0_f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector::from_slice(&[x]))
        .collect()
}

fn predict_tree64(tree: &DecisionTree64, row: &Vector64) -> f64 {
    let values = row.as_slice();
    let mut node = 0usize;
    loop {
        match &tree.nodes()[node] {
            DecisionTreeNode64::Leaf { value } => return *value,
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                node = if values[*feature_index] <= *threshold {
                    *left
                } else {
                    *right
                };
            }
        }
    }
}

fn predict_tree32(tree: &DecisionTree, row: &Vector) -> f32 {
    let values = row.as_slice();
    let mut node = 0usize;
    loop {
        match &tree.nodes()[node] {
            DecisionTreeNode::Leaf { value } => return *value,
            DecisionTreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                node = if values[*feature_index] <= *threshold {
                    *left
                } else {
                    *right
                };
            }
        }
    }
}

fn margins64(model: &GradientBoostingClassifier64, rows: &[Vector64]) -> Vec<f64> {
    rows.iter()
        .map(|row| {
            let mut margin = model.initial_score();
            for tree in model.trees() {
                margin += predict_tree64(tree, row);
            }
            margin
        })
        .collect()
}

fn margins32(model: &GradientBoostingClassifier, rows: &[Vector]) -> Vec<f32> {
    rows.iter()
        .map(|row| {
            let mut margin = model.initial_score();
            for tree in model.trees() {
                margin += predict_tree32(tree, row);
            }
            margin
        })
        .collect()
}

#[test]
fn public_import_and_one_round_native_fits_are_exact() {
    let features = features64();
    let features32 = features32();
    let labels = vec![0u8, 0, 1, 1];
    let eligible = [0usize, 1, 2, 3];

    let model = fit_classifier_f64(&features, &labels, &eligible, &spec64(1)).unwrap();
    assert_eq!(model.feature_dimension(), 1);
    assert_eq!(model.initial_score().to_bits(), 0.0_f64.to_bits());
    assert_eq!(model.rounds(), 1);
    assert_eq!(model.max_predictions(), DEFAULT_MAX_PREDICTIONS);
    assert_eq!(model.trees().len(), 1);
    assert!(model.retained_bytes() > 0);
    assert_eq!(
        model.trees()[0].nodes(),
        &[
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 1.0,
                left: 1,
                right: 2,
            },
            DecisionTreeNode64::Leaf { value: -1.0 },
            DecisionTreeNode64::Leaf { value: 1.0 },
        ][..]
    );
    let expected: Vec<u64> = [-1.0_f64, -1.0, 1.0, 1.0]
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let observed: Vec<u64> = margins64(&model, &features)
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(observed, expected);

    let model32 = fit_classifier_f32(&features32, &labels, &eligible, &spec32(1)).unwrap();
    assert_eq!(model32.feature_dimension(), 1);
    assert_eq!(model32.initial_score().to_bits(), 0.0_f32.to_bits());
    assert_eq!(model32.rounds(), 1);
    assert_eq!(model32.max_predictions(), DEFAULT_MAX_PREDICTIONS);
    assert_eq!(model32.trees().len(), 1);
    assert!(model32.retained_bytes() > 0);
    assert_eq!(
        model32.trees()[0].nodes(),
        &[
            DecisionTreeNode::Split {
                feature_index: 0,
                threshold: 1.0,
                left: 1,
                right: 2,
            },
            DecisionTreeNode::Leaf { value: -1.0 },
            DecisionTreeNode::Leaf { value: 1.0 },
        ][..]
    );
    let expected32: Vec<u32> = [-1.0_f32, -1.0, 1.0, 1.0]
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let observed32: Vec<u32> = margins32(&model32, &features32)
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(observed32, expected32);
}

#[test]
fn public_two_round_fits_learn_non_trivially_in_both_native_precisions() {
    let features = features64();
    let features32 = features32();
    let labels = vec![0u8, 0, 1, 1];
    let eligible = [0usize, 1, 2, 3];

    let model64 = fit_classifier_f64(&features, &labels, &eligible, &spec64(2)).unwrap();
    assert_eq!(model64.rounds(), 2);
    assert_eq!(model64.trees().len(), 2);
    assert_eq!(
        model64.trees()[1].nodes(),
        &[
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 1.0,
                left: 1,
                right: 2,
            },
            DecisionTreeNode64::Leaf {
                value: f64::from_bits(0xbfe5_e2d5_8d8b_3bcd),
            },
            DecisionTreeNode64::Leaf {
                value: f64::from_bits(0x3fe5_e2d5_8d8b_3bcd),
            },
        ][..]
    );
    let expected_margins64 = [
        0xbffa_f16a_c6c5_9de6_u64,
        0xbffa_f16a_c6c5_9de6,
        0x3ffa_f16a_c6c5_9de6,
        0x3ffa_f16a_c6c5_9de6,
    ];
    let margins64 = margins64(&model64, &features);
    assert_eq!(
        margins64
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected_margins64.to_vec()
    );
    assert!(margins64[0] < model64.initial_score());
    assert!(margins64[3] > model64.initial_score());

    let model32 = fit_classifier_f32(&features32, &labels, &eligible, &spec32(2)).unwrap();
    assert_eq!(model32.rounds(), 2);
    assert_eq!(
        model32.trees()[1].nodes(),
        &[
            DecisionTreeNode::Split {
                feature_index: 0,
                threshold: 1.0,
                left: 1,
                right: 2,
            },
            DecisionTreeNode::Leaf {
                value: f32::from_bits(0xbf2f_16ac),
            },
            DecisionTreeNode::Leaf {
                value: f32::from_bits(0x3f2f_16ac),
            },
        ][..]
    );
    let expected_margins32 = [0xbfd7_8b56_u32, 0xbfd7_8b56, 0x3fd7_8b56, 0x3fd7_8b56];
    assert_eq!(
        margins32(&model32, &features32)
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected_margins32.to_vec()
    );
}

#[test]
fn caller_inputs_are_preserved_and_whole_fit_replacement_is_caller_owned() {
    let features = features64();
    let labels = vec![0u8, 0, 1, 1];
    let eligible = vec![0usize, 1, 2, 3];
    let feature_snapshot = features.clone();
    let label_snapshot = labels.clone();
    let eligible_snapshot = eligible.clone();

    let active = fit_classifier_f64(&features, &labels, &eligible, &spec64(1)).unwrap();
    assert_eq!(features, feature_snapshot);
    assert_eq!(labels, label_snapshot);
    assert_eq!(eligible, eligible_snapshot);

    let active_snapshot = active.clone();
    let replacement = fit_classifier_f64(&features, &labels, &eligible, &spec64(2)).unwrap();
    assert_eq!(replacement.rounds(), 2);
    assert_eq!(active, active_snapshot);
    assert_eq!(features, feature_snapshot);
    assert_eq!(labels, label_snapshot);
    assert_eq!(eligible, eligible_snapshot);

    let mut active = replacement;
    let before_failure = active.clone();
    let mut invalid = labels.clone();
    invalid[1] = 2;
    let error = fit_classifier_f64(&features, &invalid, &eligible, &spec64(3)).unwrap_err();
    assert_eq!(error.round, 0);
    assert_eq!(error.completed_rounds, 0);
    assert_eq!(
        error.cause,
        GradientBoostingClassifierError::InvalidLabel { row: 1, value: 2 }
    );
    assert_eq!(active, before_failure);
    assert_eq!(active.rounds(), 2);

    active = fit_classifier_f64(&features, &labels, &eligible, &spec64(1)).unwrap();
    assert_eq!(active.rounds(), 1);
    assert_eq!(features, feature_snapshot);
    assert_eq!(labels, label_snapshot);
    assert_eq!(eligible, eligible_snapshot);
}

#[test]
fn two_round_serving_matches_independent_tree_reconstruction_and_probabilities() {
    let features64 = features64();
    let labels = vec![0u8, 0, 1, 1];
    let model64 = fit_classifier_f64(&features64, &labels, &[0, 1, 2, 3], &spec64(2)).unwrap();
    let reconstructed64 = margins64(&model64, &features64);
    let expected_probability64 = [
        0x3fc40aa203c08450_u64,
        0x3fc40aa203c08450,
        0x3feafd577f0fdeec,
        0x3feafd577f0fdeec,
    ];
    for (index, row) in features64.iter().enumerate() {
        let margin = model64.predict_margin(row).unwrap();
        assert_eq!(margin.to_bits(), reconstructed64[index].to_bits());
        let probability = model64.predict_probability(row).unwrap();
        assert_eq!(probability.to_bits(), expected_probability64[index]);
        assert_eq!(
            model64
                .predict_class(row, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
                .unwrap(),
            u8::from(index >= 2)
        );
    }

    let features32 = features32();
    let model32 = fit_classifier_f32(&features32, &labels, &[0, 1, 2, 3], &spec32(2)).unwrap();
    let reconstructed32 = margins32(&model32, &features32);
    let expected_probability32 = [0x3e205511_u32, 0x3e205511, 0x3f57eabc, 0x3f57eabc];
    for (index, row) in features32.iter().enumerate() {
        let margin = model32.predict_margin(row).unwrap();
        assert_eq!(margin.to_bits(), reconstructed32[index].to_bits());
        let probability = model32.predict_probability(row).unwrap();
        assert_eq!(probability.to_bits(), expected_probability32[index]);
        assert_eq!(
            model32
                .predict_class(row, GradientBoostingClassifier::DEFAULT_THRESHOLD)
                .unwrap(),
            u8::from(index >= 2)
        );
    }
}
