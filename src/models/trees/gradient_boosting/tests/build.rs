//! GB-2 tree growth, caps, and pre-order flatten controls.

use crate::foundation::numerical::Vector64;
use crate::models::trees::decision_tree::DecisionTreeNode64;

use crate::models::trees::gradient_boosting::build::checked_leaf_delta;
use crate::models::trees::gradient_boosting::error::GradientBoostingError;
use crate::models::trees::gradient_boosting::fit::{GradientBoosting64, fit_with_report_f64};
use crate::models::trees::gradient_boosting::spec::{
    GradientBoostingSpec32, GradientBoostingSpec64,
};

fn features() -> Vec<Vector64> {
    (0..4)
        .map(|row| Vector64::from_slice(&[row as f64]))
        .collect()
}

fn spec(depth: usize, leaves: usize, min_leaf: usize) -> GradientBoostingSpec64 {
    let mut spec = GradientBoostingSpec64::new(1, depth, leaves, min_leaf, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    spec
}

fn fit(targets: &[f64], spec: &GradientBoostingSpec64) -> GradientBoosting64 {
    fit_with_report_f64(&features(), targets, &[0, 1, 2, 3], spec)
        .unwrap()
        .0
}

#[test]
fn depth_zero_and_leaf_cap_one_are_root_leaves() {
    let targets = [0.0, 0.0, 2.0, 2.0];
    let root = fit(&targets, &spec(0, 2, 1));
    assert_eq!(root.trees()[0].nodes().len(), 1);

    let root = fit(&targets, &spec(2, 1, 1));
    assert_eq!(root.trees()[0].nodes().len(), 1);
}

#[test]
fn leaf_cap_two_stops_after_the_root_split() {
    let targets = [0.0, 1.0, 2.0, 3.0];
    let model = fit(&targets, &spec(2, 2, 1));
    let nodes = model.trees()[0].nodes();
    assert_eq!(nodes.len(), 3);
    assert!(matches!(
        nodes[0],
        DecisionTreeNode64::Split {
            left: 1,
            right: 2,
            ..
        }
    ));
}

#[test]
fn child_support_and_preorder_flatten_are_deterministic() {
    let targets = [0.0, 1.0, 2.0, 3.0];
    let model = fit(&targets, &spec(2, 4, 1));
    let nodes = model.trees()[0].nodes();
    assert_eq!(nodes.len(), 7);
    assert!(matches!(
        nodes[0],
        DecisionTreeNode64::Split { left: 1, .. }
    ));
    assert!(matches!(
        nodes[1],
        DecisionTreeNode64::Split { left: 2, .. }
    ));
    assert!(matches!(
        nodes[4],
        DecisionTreeNode64::Split { left: 5, .. }
    ));

    let root = fit(&targets, &spec(1, 2, 3));
    assert_eq!(root.trees()[0].nodes().len(), 1);
}

#[test]
fn total_node_cap_fails_before_commit() {
    let targets = [0.0, 0.0, 2.0, 2.0];
    let mut capped = spec(1, 2, 1);
    capped.limits.max_total_nodes = 2;
    let error = fit_with_report_f64(&features(), &targets, &[0, 1, 2, 3], &capped).unwrap_err();
    assert_eq!(error.round, 1);
    assert_eq!(error.completed_rounds, 0);
    assert!(matches!(
        error.cause,
        GradientBoostingError::Capacity { limit: 2 }
    ));
}

#[test]
fn stored_leaf_delta_endpoint_is_inclusive() {
    let l = 2.0_f64.powi(400);
    let mut spec = GradientBoostingSpec64::new(1, 0, 2, 1, 0.0, 0.0, 1.0);
    spec.limits.max_work = 1 << 30;
    assert_eq!(checked_leaf_delta(-l, 1, &spec).unwrap(), l);
    assert_eq!(checked_leaf_delta(l, 1, &spec).unwrap(), -l);
    assert!(matches!(
        checked_leaf_delta(-1.5 * l, 1, &spec),
        Err(GradientBoostingError::NumericOverflow {
            phase: "leaf delta envelope"
        })
    ));

    let l = 2.0_f32.powi(40);
    let mut spec = GradientBoostingSpec32::new(1, 0, 2, 1, 0.0, 0.0, 1.0);
    spec.limits.max_work = 1 << 30;
    assert_eq!(checked_leaf_delta(-l, 1, &spec).unwrap(), l);
    assert_eq!(checked_leaf_delta(l, 1, &spec).unwrap(), -l);
}

#[test]
fn exact_two_row_children_are_allowed() {
    let targets = [0.0, 0.0, 2.0, 2.0];
    let model = fit(&targets, &spec(1, 2, 2));
    let nodes = model.trees()[0].nodes();
    assert_eq!(nodes.len(), 3);
    assert!(matches!(
        nodes[0],
        DecisionTreeNode64::Split {
            left: 1,
            right: 2,
            ..
        }
    ));
}
