//! Public repeatability, canonical eligibility ordering, prefix equality and isolation.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::trees::decision_tree::{DecisionTreeNode, DecisionTreeNode64};
use seqvex::models::trees::gradient_boosting::{
    GradientBoostingClassifierError, GradientBoostingClassifierSpec32,
    GradientBoostingClassifierSpec64, fit_classifier_f32, fit_classifier_f64,
};

fn spec64(rounds: usize) -> GradientBoostingClassifierSpec64 {
    GradientBoostingClassifierSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn spec32(rounds: usize) -> GradientBoostingClassifierSpec32 {
    GradientBoostingClassifierSpec32::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn literal64() -> Vec<Vector64> {
    [0.0_f64, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect()
}

fn literal32() -> Vec<Vector> {
    [0.0_f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector::from_slice(&[x]))
        .collect()
}

fn labels() -> Vec<u8> {
    vec![0, 0, 1, 1]
}

fn node_bits64(
    tree: &seqvex::models::trees::decision_tree::DecisionTree64,
) -> Vec<(u8, usize, u64, usize, usize)> {
    tree.nodes()
        .iter()
        .map(|node| match node {
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => (0, *feature_index, threshold.to_bits(), *left, *right),
            DecisionTreeNode64::Leaf { value } => (1, 0, value.to_bits(), 0, 0),
        })
        .collect()
}

fn node_bits32(
    tree: &seqvex::models::trees::decision_tree::DecisionTree,
) -> Vec<(u8, usize, u32, usize, usize)> {
    tree.nodes()
        .iter()
        .map(|node| match node {
            DecisionTreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => (0, *feature_index, threshold.to_bits(), *left, *right),
            DecisionTreeNode::Leaf { value } => (1, 0, value.to_bits(), 0, 0),
        })
        .collect()
}

#[test]
fn repeated_fits_and_eligible_permutations_are_bit_identical() {
    let features = literal64();
    let labels = labels();
    let baseline = fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &spec64(2)).unwrap();
    let repeat = fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &spec64(2)).unwrap();
    assert_eq!(baseline, repeat);
    for order in [[3usize, 2, 1, 0], [2, 0, 3, 1], [1, 3, 0, 2]] {
        let permuted = fit_classifier_f64(&features, &labels, &order, &spec64(2)).unwrap();
        assert_eq!(baseline, permuted);
        assert_eq!(
            baseline.initial_score().to_bits(),
            permuted.initial_score().to_bits()
        );
        assert_eq!(baseline.retained_bytes(), permuted.retained_bytes());
    }

    let features32 = literal32();
    let baseline32 = fit_classifier_f32(&features32, &labels, &[0, 1, 2, 3], &spec32(2)).unwrap();
    for order in [[3usize, 2, 1, 0], [2, 0, 3, 1], [1, 3, 0, 2]] {
        let permuted32 = fit_classifier_f32(&features32, &labels, &order, &spec32(2)).unwrap();
        assert_eq!(baseline32, permuted32);
        assert_eq!(
            baseline32.initial_score().to_bits(),
            permuted32.initial_score().to_bits()
        );
        assert_eq!(baseline32.retained_bytes(), permuted32.retained_bytes());
    }
}

#[test]
fn requested_rounds_extend_prefix_without_changing_earlier_trees_or_margins() {
    let features = literal64();
    let labels = labels();
    let eligible = [0usize, 1, 2, 3];
    let two = fit_classifier_f64(&features, &labels, &eligible, &spec64(2)).unwrap();
    let three = fit_classifier_f64(&features, &labels, &eligible, &spec64(3)).unwrap();
    assert_eq!(two.rounds(), 2);
    assert_eq!(three.rounds(), 3);
    assert_eq!(
        two.initial_score().to_bits(),
        three.initial_score().to_bits()
    );
    assert_eq!(node_bits64(&two.trees()[0]), node_bits64(&three.trees()[0]));
    assert_eq!(node_bits64(&two.trees()[1]), node_bits64(&three.trees()[1]));
    assert_ne!(two.rounds(), three.rounds());
    assert!(two.trees().len() < three.trees().len());
    assert!(three.retained_bytes() > 0 && two.retained_bytes() > 0);

    let features32 = literal32();
    let two32 = fit_classifier_f32(&features32, &labels, &eligible, &spec32(2)).unwrap();
    let three32 = fit_classifier_f32(&features32, &labels, &eligible, &spec32(3)).unwrap();
    assert_eq!(two32.rounds(), 2);
    assert_eq!(three32.rounds(), 3);
    assert_eq!(
        two32.initial_score().to_bits(),
        three32.initial_score().to_bits()
    );
    assert_eq!(
        node_bits32(&two32.trees()[0]),
        node_bits32(&three32.trees()[0])
    );
    assert_eq!(
        node_bits32(&two32.trees()[1]),
        node_bits32(&three32.trees()[1])
    );
    assert!(three32.retained_bytes() > 0 && two32.retained_bytes() > 0);
}

#[test]
fn incompatible_limits_and_work_return_typed_failures_without_truncation() {
    let features = literal64();
    let labels = labels();
    let eligible = [0usize, 1, 2, 3];

    let mut work = spec64(3);
    work.limits.max_work = 512;
    let error = fit_classifier_f64(&features, &labels, &eligible, &work).unwrap_err();
    assert_eq!(error.round, 3);
    assert_eq!(error.completed_rounds, 2);
    assert_eq!(
        error.cause,
        GradientBoostingClassifierError::WorkBudgetExceeded {
            phase: "derivatives",
            required: 64,
            remaining: 0,
        }
    );

    let mut nodes = spec64(3);
    nodes.limits.max_total_nodes = 6;
    let error = fit_classifier_f64(&features, &labels, &eligible, &nodes).unwrap_err();
    assert_eq!(error.round, 3);
    assert_eq!(error.completed_rounds, 2);
    assert_eq!(
        error.cause,
        GradientBoostingClassifierError::Capacity { limit: 6 }
    );

    let mut retained = spec64(3);
    retained.limits.max_retained_bytes = 1;
    let error = fit_classifier_f64(&features, &labels, &eligible, &retained).unwrap_err();
    assert_eq!(error.round, 1);
    assert_eq!(error.completed_rounds, 0);
    assert!(matches!(
        error.cause,
        GradientBoostingClassifierError::RetainedCapExceeded { .. }
    ));

    let features32 = literal32();
    let mut work32 = spec32(3);
    work32.limits.max_work = 512;
    let error = fit_classifier_f32(&features32, &labels, &eligible, &work32).unwrap_err();
    assert_eq!(error.round, 3);
    assert_eq!(error.completed_rounds, 2);
    assert_eq!(
        error.cause,
        GradientBoostingClassifierError::WorkBudgetExceeded {
            phase: "derivatives",
            required: 64,
            remaining: 0,
        }
    );
}

#[test]
fn independent_fits_do_not_leak_hidden_state() {
    let features = literal64();
    let labels = labels();
    let eligible = [0usize, 1, 2, 3];
    let first = fit_classifier_f64(&features, &labels, &eligible, &spec64(2)).unwrap();

    let other_features: Vec<Vector64> = [0.0_f64, 1.0, 2.0, 3.0, 4.0, 5.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect();
    let other_labels = vec![0u8, 0, 1, 1, 0, 0];
    let other_eligible = [0usize, 1, 2, 3, 4, 5];
    let other_spec = GradientBoostingClassifierSpec64::new(3, 2, 3, 1, 0.5, 0.1, 0.25, 0.5);
    let failed = fit_classifier_f64(&other_features, &other_labels, &[0, 1, 2, 2], &other_spec);
    assert!(failed.is_err());

    let repeated = fit_classifier_f64(&features, &labels, &eligible, &spec64(2)).unwrap();
    assert_eq!(first, repeated);
    let other =
        fit_classifier_f64(&other_features, &other_labels, &other_eligible, &other_spec).unwrap();
    assert_eq!(other.rounds(), 3);
    let repeated_after_other =
        fit_classifier_f64(&features, &labels, &eligible, &spec64(2)).unwrap();
    assert_eq!(first, repeated_after_other);
    assert_ne!(
        first.initial_score().to_bits(),
        other.initial_score().to_bits()
    );
}

#[test]
fn serving_outputs_are_deterministic_across_repeats_permutations_and_calls() {
    use seqvex::foundation::observation::Observation;
    use seqvex::foundation::state::StateModel;
    use seqvex::models::trees::gradient_boosting::{
        GradientBoostingClassifier, GradientBoostingClassifier64,
    };

    let features = literal64();
    let labels = labels();
    let baseline = fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &spec64(2)).unwrap();
    let permuted = fit_classifier_f64(&features, &labels, &[3, 1, 2, 0], &spec64(2)).unwrap();
    let batch: Vec<Observation<Vector64>> =
        features.iter().cloned().map(Observation::new).collect();
    let margins = baseline.predict_margin_batch(&batch, 16).unwrap();
    let probabilities = baseline.predict_probability_batch(&batch, 16).unwrap();
    let classes = baseline
        .predict_class_batch(&batch, 16, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
        .unwrap();
    for (index, row) in features.iter().enumerate() {
        assert_eq!(
            baseline.predict_margin(row).unwrap().to_bits(),
            permuted.predict_margin(row).unwrap().to_bits()
        );
        assert_eq!(
            baseline.predict_probability(row).unwrap().to_bits(),
            probabilities[index].to_bits()
        );
        let repeated_probability = baseline.predict_probability(row).unwrap();
        assert_eq!(
            repeated_probability.to_bits(),
            probabilities[index].to_bits()
        );
        assert_eq!(
            margins[index].to_bits(),
            baseline.predict_margin(row).unwrap().to_bits()
        );
        assert_eq!(
            classes[index],
            baseline
                .predict_class(row, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
                .unwrap()
        );
        assert_eq!(
            baseline
                .update(&(-7.0_f64), &Observation::new(row.clone()))
                .unwrap()
                .to_bits(),
            probabilities[index].to_bits()
        );
    }
    assert_eq!(baseline.predict_margin_batch(&batch, 16).unwrap(), margins);
    assert_eq!(
        baseline.predict_probability_batch(&batch, 16).unwrap(),
        probabilities
    );
    let split_left = baseline.predict_probability_batch(&batch[..2], 16).unwrap();
    let split_right = baseline.predict_probability_batch(&batch[2..], 16).unwrap();
    for index in 0..2 {
        assert_eq!(split_left[index].to_bits(), probabilities[index].to_bits());
        assert_eq!(
            split_right[index].to_bits(),
            probabilities[index + 2].to_bits()
        );
    }

    let features32 = literal32();
    let baseline32 = fit_classifier_f32(&features32, &labels, &[0, 1, 2, 3], &spec32(2)).unwrap();
    let permuted32 = fit_classifier_f32(&features32, &labels, &[3, 1, 2, 0], &spec32(2)).unwrap();
    let batch32: Vec<Observation<Vector>> =
        features32.iter().cloned().map(Observation::new).collect();
    let probabilities32 = baseline32.predict_probability_batch(&batch32, 16).unwrap();
    for (index, row) in features32.iter().enumerate() {
        assert_eq!(
            baseline32.predict_probability(row).unwrap().to_bits(),
            permuted32.predict_probability(row).unwrap().to_bits()
        );
        assert_eq!(
            baseline32.predict_probability(row).unwrap().to_bits(),
            probabilities32[index].to_bits()
        );
        assert_eq!(
            baseline32
                .update(&0.0_f32, &Observation::new(row.clone()))
                .unwrap()
                .to_bits(),
            probabilities32[index].to_bits()
        );
        assert_eq!(
            baseline32
                .predict_class(row, GradientBoostingClassifier::DEFAULT_THRESHOLD)
                .unwrap(),
            baseline32
                .predict_class_batch(&batch32, 16, GradientBoostingClassifier::DEFAULT_THRESHOLD)
                .unwrap()[index]
        );
    }
}

#[test]
fn converted_profile_b_repeated_conversion_and_serving_are_deterministic() {
    use seqvex::foundation::observation::Observation;
    use seqvex::foundation::state::StateModel;
    use seqvex::models::trees::gradient_boosting::GradientBoostingClassifier;

    let features = literal64();
    let unbalanced_labels = [0u8, 0, 0, 1];
    let source =
        fit_classifier_f64(&features, &unbalanced_labels, &[0, 1, 2, 3], &spec64(1)).unwrap();
    let permuted_source =
        fit_classifier_f64(&features, &unbalanced_labels, &[3, 1, 2, 0], &spec64(1)).unwrap();
    assert_eq!(
        node_bits64_trees(&source),
        node_bits64_trees(&permuted_source)
    );

    let source_before = source.clone();
    let first = source.to_serving_f32().unwrap();
    let second = source.to_serving_f32().unwrap();
    let permuted_conversion = permuted_source.to_serving_f32().unwrap();
    assert_eq!(first, source_before.to_serving_f32().unwrap());
    assert_eq!(node_bits32_trees(&first), node_bits32_trees(&second));
    assert_eq!(
        node_bits32_trees(&first),
        node_bits32_trees(&permuted_conversion)
    );
    assert_eq!(first.initial_score().to_bits(), 0xbf8c_9f54);
    assert_eq!(second.initial_score().to_bits(), 0xbf8c_9f54);
    assert_eq!(first.rounds(), 1);
    assert_eq!(first.feature_dimension(), 1);
    assert_eq!(first.max_predictions(), source.max_predictions());

    let probes = [-1.5_f32, 0.0, 1.0, 2.0, 2.5, 5.5];
    let semantics = |model: &GradientBoostingClassifier, value: f32| -> (u32, u32, u8, f32) {
        let row = Vector::from_slice(&[value]);
        let margin = model.predict_margin(&row).unwrap();
        let probability = model.predict_probability(&row).unwrap();
        let class = model.predict_class(&row, 0.5).unwrap();
        let state = model
            .update(&0.0_f32, &Observation::new(row.clone()))
            .unwrap();
        (margin.to_bits(), probability.to_bits(), class, state)
    };
    for value in probes {
        let baseline = semantics(&first, value);
        assert_eq!(semantics(&first, value), baseline);
        assert_eq!(semantics(&second, value), baseline);
        assert_eq!(semantics(&permuted_conversion, value), baseline);
        assert_eq!(
            semantics(&source_before.to_serving_f32().unwrap(), value),
            baseline
        );
    }
    assert_eq!(
        source.trees().iter().map(node_bits64).collect::<Vec<_>>(),
        source_before
            .trees()
            .iter()
            .map(node_bits64)
            .collect::<Vec<_>>()
    );
    assert_eq!(source.initial_score().to_bits(), 0xbff193ea7aad030a);
    assert_eq!(source.retained_bytes(), source_before.retained_bytes());
}

fn node_bits64_trees(
    model: &seqvex::models::trees::gradient_boosting::GradientBoostingClassifier64,
) -> Vec<u64> {
    let mut out = Vec::new();
    for tree in model.trees() {
        out.push(tree.feature_dimension() as u64);
        out.push(tree.nodes().len() as u64);
        for (tag, feature, threshold, left, right) in node_bits64(tree) {
            out.push(u64::from(tag));
            out.push(feature as u64);
            out.push(threshold);
            out.push(left as u64);
            out.push(right as u64);
        }
    }
    out
}

fn node_bits32_trees(
    model: &seqvex::models::trees::gradient_boosting::GradientBoostingClassifier,
) -> Vec<u64> {
    let mut out = Vec::new();
    for tree in model.trees() {
        out.push(tree.feature_dimension() as u64);
        out.push(tree.nodes().len() as u64);
        for (tag, feature, threshold, left, right) in node_bits32(tree) {
            out.push(u64::from(tag));
            out.push(feature as u64);
            out.push(u64::from(threshold));
            out.push(left as u64);
            out.push(right as u64);
        }
    }
    out
}
