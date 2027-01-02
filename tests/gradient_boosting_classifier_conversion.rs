//! Public checked Profile A to Profile B conversion, independent serving and
//! source-preservation controls.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::foundation::observation::Observation;
use seqvex::foundation::state::{StateModel, process_one};
use seqvex::models::trees::decision_tree::{DecisionTreeNode, DecisionTreeNode64};
use seqvex::models::trees::gradient_boosting::{
    ConversionField, GradientBoostingClassifier, GradientBoostingClassifier64,
    GradientBoostingClassifierError, GradientBoostingClassifierSpec32,
    GradientBoostingClassifierSpec64, fit_classifier_f32, fit_classifier_f64,
};

fn unbalanced_spec64() -> GradientBoostingClassifierSpec64 {
    GradientBoostingClassifierSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn unbalanced_spec32() -> GradientBoostingClassifierSpec32 {
    GradientBoostingClassifierSpec32::new(1, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn multiround_spec64() -> GradientBoostingClassifierSpec64 {
    GradientBoostingClassifierSpec64::new(3, 2, 3, 2, 0.0, 1.0, 0.0, 0.5)
}

fn unbalanced_profile_a() -> GradientBoostingClassifier64 {
    let features: Vec<Vector64> = [0.0_f64, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 0, 1];
    fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &unbalanced_spec64()).unwrap()
}

fn unbalanced_profile_c() -> GradientBoostingClassifier {
    let features: Vec<Vector> = [0.0_f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 0, 1];
    fit_classifier_f32(&features, &labels, &[0, 1, 2, 3], &unbalanced_spec32()).unwrap()
}

fn model64_bits(model: &GradientBoostingClassifier64) -> Vec<u64> {
    let mut out = vec![
        model.initial_score().to_bits(),
        model.feature_dimension() as u64,
        model.rounds() as u64,
        model.max_predictions() as u64,
        model.retained_bytes() as u64,
    ];
    for tree in model.trees() {
        out.push(tree.feature_dimension() as u64);
        out.push(tree.nodes().len() as u64);
        for node in tree.nodes() {
            match node {
                DecisionTreeNode64::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    out.push(0);
                    out.push(*feature_index as u64);
                    out.push(threshold.to_bits());
                    out.push(*left as u64);
                    out.push(*right as u64);
                }
                DecisionTreeNode64::Leaf { value } => {
                    out.push(1);
                    out.push(value.to_bits());
                }
            }
        }
    }
    out
}

fn model32_bits(model: &GradientBoostingClassifier) -> Vec<u64> {
    let mut out = vec![
        u64::from(model.initial_score().to_bits()),
        model.feature_dimension() as u64,
        model.rounds() as u64,
        model.max_predictions() as u64,
        model.retained_bytes() as u64,
    ];
    for tree in model.trees() {
        out.push(tree.feature_dimension() as u64);
        out.push(tree.nodes().len() as u64);
        for node in tree.nodes() {
            match node {
                DecisionTreeNode::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    out.push(0);
                    out.push(*feature_index as u64);
                    out.push(u64::from(threshold.to_bits()));
                    out.push(*left as u64);
                    out.push(*right as u64);
                }
                DecisionTreeNode::Leaf { value } => {
                    out.push(1);
                    out.push(u64::from(value.to_bits()));
                }
            }
        }
    }
    out
}

fn expected_b_margin_from_source(source: &GradientBoostingClassifier64, row: &[f32]) -> f32 {
    let mut margin = source.initial_score() as f32;
    for tree in source.trees() {
        let mut index = 0usize;
        let mut steps = 0usize;
        let delta = loop {
            steps += 1;
            assert!(steps <= tree.nodes().len(), "traversal cycle in fixture");
            match &tree.nodes()[index] {
                DecisionTreeNode64::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    let narrowed_threshold = *threshold as f32;
                    index = if row[*feature_index] <= narrowed_threshold {
                        *left
                    } else {
                        *right
                    };
                }
                DecisionTreeNode64::Leaf { value } => break *value as f32,
            }
        };
        margin += delta;
    }
    margin
}

fn expected_b_probability_from_source(source: &GradientBoostingClassifier64, row: &[f32]) -> f32 {
    let margin = expected_b_margin_from_source(source, row);
    let z = libm::expf(-margin.abs());
    let den = 1.0_f32 + z;
    if margin >= 0.0 {
        1.0_f32 / den
    } else {
        z / den
    }
}

fn assert_converted_matches_source_structure(
    source: &GradientBoostingClassifier64,
    converted: &GradientBoostingClassifier,
) {
    assert_eq!(converted.feature_dimension(), source.feature_dimension());
    assert_eq!(converted.rounds(), source.rounds());
    assert_eq!(converted.max_predictions(), source.max_predictions());
    assert_eq!(
        converted.initial_score().to_bits(),
        (source.initial_score() as f32).to_bits()
    );
    for (source_tree, converted_tree) in source.trees().iter().zip(converted.trees()) {
        assert_eq!(
            converted_tree.feature_dimension(),
            source_tree.feature_dimension()
        );
        assert_eq!(converted_tree.nodes().len(), source_tree.nodes().len());
        for (source_node, converted_node) in source_tree.nodes().iter().zip(converted_tree.nodes())
        {
            match (source_node, converted_node) {
                (
                    DecisionTreeNode64::Split {
                        feature_index: source_feature,
                        threshold: source_threshold,
                        left: source_left,
                        right: source_right,
                    },
                    DecisionTreeNode::Split {
                        feature_index,
                        threshold,
                        left,
                        right,
                    },
                ) => {
                    assert_eq!(feature_index, source_feature);
                    assert_eq!(left, source_left);
                    assert_eq!(right, source_right);
                    assert_eq!(threshold.to_bits(), (*source_threshold as f32).to_bits());
                }
                (
                    DecisionTreeNode64::Leaf {
                        value: source_value,
                    },
                    DecisionTreeNode::Leaf { value },
                ) => {
                    assert_eq!(value.to_bits(), (*source_value as f32).to_bits());
                }
                _ => panic!("node kind changed during conversion"),
            }
        }
    }
}

#[test]
fn public_unbalanced_conversion_preserves_source_and_builds_independent_profile_b() {
    let source = unbalanced_profile_a();
    assert_eq!(source.initial_score().to_bits(), 0xbff193ea7aad030a);
    assert_eq!(source.feature_dimension(), 1);
    assert_eq!(source.rounds(), 1);
    let source_nodes = source.trees()[0].nodes();
    assert_eq!(source_nodes.len(), 3);
    match &source_nodes[0] {
        DecisionTreeNode64::Split {
            threshold,
            left,
            right,
            ..
        } => {
            assert_eq!(threshold.to_bits(), 2.0_f64.to_bits());
            assert_eq!((*left, *right), (1, 2));
        }
        other => panic!("unexpected source root: {other:?}"),
    }
    let source_before = model64_bits(&source);

    let converted = source.to_serving_f32().unwrap();
    assert_eq!(model64_bits(&source), source_before);
    assert_eq!(converted.initial_score().to_bits(), 0xbf8c_9f54);
    assert_eq!(converted.feature_dimension(), 1);
    assert_eq!(converted.rounds(), 1);
    assert_eq!(converted.max_predictions(), source.max_predictions());
    assert_eq!(converted.trees().len(), 1);
    let converted_nodes = converted.trees()[0].nodes();
    assert_eq!(converted_nodes.len(), 3);
    match &converted_nodes[0] {
        DecisionTreeNode::Split {
            feature_index,
            threshold,
            left,
            right,
        } => {
            assert_eq!(*feature_index, 0);
            assert_eq!(threshold.to_bits(), 0x4000_0000);
            assert_eq!((*left, *right), (1, 2));
        }
        other => panic!("unexpected converted root: {other:?}"),
    }
    match &converted_nodes[1] {
        DecisionTreeNode::Leaf { value } => {
            assert_eq!(value.to_bits(), 0xbf2a_aaab);
        }
        other => panic!("unexpected converted left leaf: {other:?}"),
    }
    match &converted_nodes[2] {
        DecisionTreeNode::Leaf { value } => {
            assert_eq!(value.to_bits(), 0x4000_0000);
        }
        other => panic!("unexpected converted right leaf: {other:?}"),
    }
    assert_converted_matches_source_structure(&source, &converted);

    let expected_left_margin = 0xbfe1_f4aa_u32;
    let expected_right_margin = 0x3f66_c158_u32;
    let expected_left_probability = 0x3e15_a336_u32;
    let expected_right_probability = 0x3f36_1378_u32;
    let probes = [-1.5_f32, 0.0, 1.0, 2.0, 2.25, 3.0, 5.5];
    for value in probes {
        let row = Vector::from_slice(&[value]);
        let expected_margin = expected_b_margin_from_source(&source, &[value]);
        let expected_margin_bits = if value <= 2.0 {
            expected_left_margin
        } else {
            expected_right_margin
        };
        assert_eq!(expected_margin.to_bits(), expected_margin_bits);
        let margin = converted.predict_margin(&row).unwrap();
        assert_eq!(margin.to_bits(), expected_margin_bits);
        let expected_probability = expected_b_probability_from_source(&source, &[value]);
        let expected_probability_bits = if value <= 2.0 {
            expected_left_probability
        } else {
            expected_right_probability
        };
        assert_eq!(expected_probability.to_bits(), expected_probability_bits);
        let probability = converted.predict_probability(&row).unwrap();
        assert_eq!(probability.to_bits(), expected_probability_bits);
        let expected_class = u8::from(probability >= 0.5_f32);
        assert_eq!(converted.predict_class(&row, 0.5).unwrap(), expected_class);
        assert_eq!(expected_class, u8::from(value > 2.0));
    }

    let right_probability = converted
        .predict_probability(&Vector::from_slice(&[3.0]))
        .unwrap();
    assert_eq!(right_probability.to_bits(), expected_right_probability);
    assert_eq!(
        converted
            .predict_class(&Vector::from_slice(&[3.0]), right_probability)
            .unwrap(),
        1
    );
    assert_eq!(
        converted
            .predict_class(
                &Vector::from_slice(&[3.0]),
                f32::from_bits(right_probability.to_bits() - 1)
            )
            .unwrap(),
        1
    );
    assert_eq!(
        converted
            .predict_class(
                &Vector::from_slice(&[3.0]),
                f32::from_bits(right_probability.to_bits() + 1)
            )
            .unwrap(),
        0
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
    let classes = converted
        .predict_class_batch(&observations, 8, 0.5)
        .unwrap();
    assert_eq!(margins.len(), batch_inputs.len());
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
        assert_eq!(classes[index], converted.predict_class(&row, 0.5).unwrap());
    }

    let observation = Observation::new(Vector::from_slice(&[0.0]));
    let scalar_probability = converted.predict_probability(observation.value()).unwrap();
    for prior in [0.0_f32, 0.75, 1.0] {
        let state = converted.update(&prior, &observation).unwrap();
        assert_eq!(state.to_bits(), scalar_probability.to_bits());
    }
    let processed = process_one(&converted, &0.25_f32, &observation).unwrap();
    assert_eq!(processed.to_bits(), scalar_probability.to_bits());

    let converted_again = source.to_serving_f32().unwrap();
    assert_eq!(model32_bits(&converted), model32_bits(&converted_again));
    assert_eq!(model64_bits(&source), source_before);

    // Profile C refit is a different computation and must not be substituted
    // for the checked conversion of Profile A.
    let profile_c = unbalanced_profile_c();
    assert_eq!(profile_c.initial_score().to_bits(), 0xbf8c_9f54);
    let profile_c_nodes = profile_c.trees()[0].nodes();
    match &profile_c_nodes[1] {
        DecisionTreeNode::Leaf { value } => {
            assert_eq!(value.to_bits(), 0xbf2a_aaa9);
        }
        other => panic!("unexpected Profile C left leaf: {other:?}"),
    }
    let profile_c_left_margin = profile_c
        .predict_margin(&Vector::from_slice(&[0.0]))
        .unwrap();
    assert_eq!(profile_c_left_margin.to_bits(), 0xbfe1_f4a8);
    let converted_left_margin = converted
        .predict_margin(&Vector::from_slice(&[0.0]))
        .unwrap();
    assert_eq!(converted_left_margin.to_bits(), 0xbfe1_f4aa);
    assert_ne!(
        converted_left_margin.to_bits(),
        profile_c_left_margin.to_bits()
    );
}

#[test]
fn public_balanced_multiround_conversion_preserves_topology_and_independent_serving() {
    let features: Vec<Vector64> = [0.0_f64, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 1, 1];
    let source =
        fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &multiround_spec64()).unwrap();
    assert_eq!(source.rounds(), 3);
    assert!(
        source.trees().iter().any(|tree| tree
            .nodes()
            .iter()
            .any(|node| matches!(node, DecisionTreeNode64::Split { .. }))),
        "fitted Profile A must learn a nontrivial split"
    );
    let source_before = model64_bits(&source);

    let converted = source.to_serving_f32().unwrap();
    assert_eq!(model64_bits(&source), source_before);
    assert_converted_matches_source_structure(&source, &converted);

    let mut representation_changed = false;
    for (source_tree, converted_tree) in source.trees().iter().zip(converted.trees()) {
        for (source_node, converted_node) in source_tree.nodes().iter().zip(converted_tree.nodes())
        {
            match (source_node, converted_node) {
                (
                    DecisionTreeNode64::Split {
                        threshold: source_threshold,
                        ..
                    },
                    DecisionTreeNode::Split { threshold, .. },
                ) => {
                    if f64::from(*threshold) != *source_threshold {
                        representation_changed = true;
                    }
                }
                (
                    DecisionTreeNode64::Leaf {
                        value: source_value,
                    },
                    DecisionTreeNode::Leaf { value },
                ) => {
                    if f64::from(*value) != *source_value {
                        representation_changed = true;
                    }
                }
                _ => panic!("node kind changed during conversion"),
            }
        }
    }
    assert!(
        representation_changed,
        "fixture must exhibit a legitimate f32 representation change"
    );

    let probes = [-1.0_f32, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.5];
    let mut saw_class_one = false;
    let mut saw_tree_contribution = false;
    for value in probes {
        let row = Vector::from_slice(&[value]);
        let expected_margin = expected_b_margin_from_source(&source, &[value]);
        let margin = converted.predict_margin(&row).unwrap();
        assert_eq!(margin.to_bits(), expected_margin.to_bits());
        if margin.to_bits() != converted.initial_score().to_bits() {
            saw_tree_contribution = true;
        }
        let expected_probability = expected_b_probability_from_source(&source, &[value]);
        let probability = converted.predict_probability(&row).unwrap();
        assert_eq!(probability.to_bits(), expected_probability.to_bits());
        assert_eq!(
            converted.predict_class(&row, 0.25).unwrap(),
            u8::from(probability >= 0.25_f32)
        );
        assert_eq!(
            converted.predict_class(&row, 0.75).unwrap(),
            u8::from(probability >= 0.75_f32)
        );
        let default_class = converted.predict_class(&row, 0.5).unwrap();
        assert_eq!(default_class, u8::from(probability >= 0.5_f32));
        if default_class == 1 {
            saw_class_one = true;
        }
    }
    assert!(
        saw_class_one,
        "converted model must classify positive probes"
    );
    assert!(
        saw_tree_contribution,
        "converted model must apply its trees"
    );
}

#[test]
fn public_fitted_large_threshold_fails_checked_conversion_without_mutating_source() {
    let features: Vec<Vector64> = [0.0_f64, 1.0e39, 2.0e39, 3.0e39]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 1, 1];
    let source =
        fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &unbalanced_spec64()).unwrap();
    assert_eq!(source.rounds(), 1);
    let nodes = source.trees()[0].nodes();
    match &nodes[0] {
        DecisionTreeNode64::Split {
            threshold,
            left,
            right,
            ..
        } => {
            assert_eq!(threshold.to_bits(), 1.0e39_f64.to_bits());
            assert_eq!((*left, *right), (1, 2));
        }
        other => panic!("expected learned split: {other:?}"),
    }
    let source_before = model64_bits(&source);
    let error = source.to_serving_f32().unwrap_err();
    assert_eq!(
        error,
        GradientBoostingClassifierError::ConversionOverflow {
            round: 0,
            node: Some(0),
            field: ConversionField::Threshold,
        }
    );
    assert_eq!(model64_bits(&source), source_before);
    let retry = source.to_serving_f32().unwrap_err();
    assert_eq!(retry, error);
    assert_eq!(model64_bits(&source), source_before);
}

#[test]
fn public_fitted_threshold_narrowing_to_zero_fails_checked_conversion() {
    let features: Vec<Vector64> = [0.0_f64, 1.0e-300, 1.0, 2.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 1, 1];
    let source =
        fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &unbalanced_spec64()).unwrap();
    let nodes = source.trees()[0].nodes();
    match &nodes[0] {
        DecisionTreeNode64::Split { threshold, .. } => {
            assert_eq!(threshold.to_bits(), 1.0e-300_f64.to_bits());
            assert_ne!(*threshold, 0.0);
        }
        other => panic!("expected learned split: {other:?}"),
    }
    let source_before = model64_bits(&source);
    let error = source.to_serving_f32().unwrap_err();
    assert_eq!(
        error,
        GradientBoostingClassifierError::ConversionUnderflow {
            round: 0,
            node: Some(0),
            field: ConversionField::Threshold,
        }
    );
    assert_eq!(model64_bits(&source), source_before);
    assert_eq!(source.to_serving_f32().unwrap_err(), error);
}

#[test]
fn public_rounding_sensitive_route_differs_between_profile_a_and_converted_b() {
    // Threshold narrowing only: the learning fixture selects an f64 threshold
    // that is below the probe but rounds up to the probe's exact f32 value.
    let source_threshold = f64::from_bits(0x3ff0_0000_1040_0000);
    let features: Vec<Vector64> = [0.0_f64, source_threshold, 2.0, 3.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 1, 1];
    let source =
        fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &unbalanced_spec64()).unwrap();
    let source_nodes = source.trees()[0].nodes();
    let (source_left, source_right) = match &source_nodes[0] {
        DecisionTreeNode64::Split {
            threshold,
            left,
            right,
            ..
        } => {
            assert_eq!(threshold.to_bits(), source_threshold.to_bits());
            (*left, *right)
        }
        other => panic!("expected split: {other:?}"),
    };
    let source_left_value = match &source_nodes[source_left] {
        DecisionTreeNode64::Leaf { value } => *value,
        other => panic!("expected left leaf: {other:?}"),
    };
    let source_right_value = match &source_nodes[source_right] {
        DecisionTreeNode64::Leaf { value } => *value,
        other => panic!("expected right leaf: {other:?}"),
    };
    let converted = source.to_serving_f32().unwrap();
    let converted_nodes = converted.trees()[0].nodes();
    let DecisionTreeNode::Split { threshold, .. } = &converted_nodes[0] else {
        panic!("expected converted split");
    };
    assert_eq!(threshold.to_bits(), 0x3f80_0001);
    let input_real = f64::from(f32::from_bits(0x3f80_0001));
    assert!(input_real > source_threshold);
    let profile_a_margin = source
        .predict_margin(&Vector64::from_slice(&[input_real]))
        .unwrap();
    assert_eq!(
        profile_a_margin.to_bits(),
        (source.initial_score() + source_right_value).to_bits()
    );
    let converted_margin = converted
        .predict_margin(&Vector::from_slice(&[f32::from_bits(0x3f80_0001)]))
        .unwrap();
    let converted_left = match &converted_nodes[1] {
        DecisionTreeNode::Leaf { value } => *value,
        other => panic!("expected converted left leaf: {other:?}"),
    };
    assert_eq!(converted_margin.to_bits(), converted_left.to_bits());
    assert_eq!(
        converted_left.to_bits(),
        (source_left_value as f32).to_bits()
    );
    assert_ne!(source_left_value.to_bits(), source_right_value.to_bits());
    assert_ne!(
        converted_margin.to_bits(),
        ((source.initial_score() + source_right_value) as f32).to_bits()
    );

    // Input narrowing only: the threshold is exact in f32, while the f64 probe
    // is above the threshold and rounds down to it.
    let exact_features: Vec<Vector64> = [0.0_f64, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let exact_source = fit_classifier_f64(
        &exact_features,
        &labels,
        &[0, 1, 2, 3],
        &unbalanced_spec64(),
    )
    .unwrap();
    let exact_nodes = exact_source.trees()[0].nodes();
    let (exact_left, exact_right) = match &exact_nodes[0] {
        DecisionTreeNode64::Split {
            threshold,
            left,
            right,
            ..
        } => {
            assert_eq!(threshold.to_bits(), 1.0_f64.to_bits());
            (*left, *right)
        }
        other => panic!("expected split: {other:?}"),
    };
    let exact_right_value = match &exact_nodes[exact_right] {
        DecisionTreeNode64::Leaf { value } => *value,
        other => panic!("expected right leaf: {other:?}"),
    };
    let input_real = f64::from_bits(0x3ff0_0000_0800_0000);
    assert!(input_real > 1.0);
    assert_eq!(input_real as f32, 1.0_f32);
    let exact_converted = exact_source.to_serving_f32().unwrap();
    let exact_converted_nodes = exact_converted.trees()[0].nodes();
    let exact_left_converted = match &exact_converted_nodes[exact_left] {
        DecisionTreeNode::Leaf { value } => *value,
        other => panic!("expected converted left leaf: {other:?}"),
    };
    let profile_a_margin = exact_source
        .predict_margin(&Vector64::from_slice(&[input_real]))
        .unwrap();
    assert_eq!(
        profile_a_margin.to_bits(),
        (exact_source.initial_score() + exact_right_value).to_bits()
    );
    let converted_margin = exact_converted
        .predict_margin(&Vector::from_slice(&[input_real as f32]))
        .unwrap();
    assert_eq!(converted_margin.to_bits(), exact_left_converted.to_bits());
}

#[test]
fn public_active_model_and_source_survive_failed_replacement_and_retry() {
    let valid_source = unbalanced_profile_a();
    let valid_source_bits = model64_bits(&valid_source);
    let active = valid_source.to_serving_f32().unwrap();
    let active_bits = model32_bits(&active);

    let failing_features: Vec<Vector64> = [0.0_f64, 1.0e39, 2.0e39, 3.0e39]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let labels = [0u8, 0, 1, 1];
    let failing_source = fit_classifier_f64(
        &failing_features,
        &labels,
        &[0, 1, 2, 3],
        &unbalanced_spec64(),
    )
    .unwrap();
    let failing_before = model64_bits(&failing_source);
    let error = failing_source.to_serving_f32().unwrap_err();
    assert_eq!(
        error,
        GradientBoostingClassifierError::ConversionOverflow {
            round: 0,
            node: Some(0),
            field: ConversionField::Threshold,
        }
    );
    assert_eq!(model64_bits(&failing_source), failing_before);
    assert_eq!(model32_bits(&active), active_bits);
    assert_eq!(model64_bits(&valid_source), valid_source_bits);
    let row = Vector::from_slice(&[0.0]);
    assert_eq!(active.predict_margin(&row).unwrap().to_bits(), 0xbfe1_f4aa);
    assert_eq!(active.predict_class(&row, 0.5).unwrap(), 0);

    let retried = valid_source.to_serving_f32().unwrap();
    assert_eq!(model32_bits(&retried), active_bits);
    assert_eq!(model32_bits(&active), active_bits);
    assert_eq!(model64_bits(&valid_source), valid_source_bits);
}
