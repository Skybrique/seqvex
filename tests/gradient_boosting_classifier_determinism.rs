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
