//! GB-2 scheduled work and memory controls.

use std::mem::size_of;

use crate::foundation::numerical::{Vector, Vector64};
use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};

use crate::models::trees::gradient_boosting::build::{self, BuildWorkspace};
use crate::models::trees::gradient_boosting::error::GradientBoostingError;
use crate::models::trees::gradient_boosting::fit::{FitReport, fit_with_report_f64};
use crate::models::trees::gradient_boosting::memory;
use crate::models::trees::gradient_boosting::spec::{
    GradientBoostingSpec32, GradientBoostingSpec64,
};
use crate::models::trees::gradient_boosting::work;

fn constant_spec(max_work: u64) -> GradientBoostingSpec64 {
    let mut spec = GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = max_work;
    spec
}

fn constant_fixture() -> (Vec<Vector64>, Vec<f64>) {
    (
        vec![Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])],
        vec![2.0, 2.0],
    )
}

fn balanced_features(rows: usize) -> Vec<Vector64> {
    (0..rows)
        .map(|row| {
            Vector64::from_slice(&[
                (row & 1) as f64,
                ((row >> 1) & 1) as f64,
                ((row >> 2) & 1) as f64,
                ((row >> 3) & 1) as f64,
            ])
        })
        .collect()
}

#[test]
fn admission_and_row_memory_are_the_approved_sizes() {
    assert_eq!(memory::admission_bytes(1), Some(24));
    assert_eq!(memory::fit_row_bytes::<f32>(1), Some(84));
    assert_eq!(memory::fit_row_bytes::<f64>(1), Some(112));
    assert_eq!(work::admission_sort_charge(1), 4);
    assert_eq!(work::admission_sort_charge(2), 8);
    assert_eq!(memory::admission_bytes(1024), Some(24 * 1024));
    assert_eq!(memory::fit_row_bytes::<f32>(1024), Some(84 * 1024));
    assert_eq!(memory::fit_row_bytes::<f64>(1024), Some(112 * 1024));
}

#[test]
fn static_charge_matches_the_worked_fixture() {
    assert_eq!(work::static_charge(1024, 4), Some(31_744));
    assert_eq!(work::static_charge(2, 1), Some(20));
    assert_eq!(work::static_charge(1, 1), Some(10));
}

#[test]
fn non_exact_mean_fixture_charges_zero_work_at_static() {
    let (features, targets) = constant_fixture();
    let error = fit_with_report_f64(&features, &targets, &[0, 1], &constant_spec(0)).unwrap_err();
    assert_eq!(error.round, 0);
    assert_eq!(error.completed_rounds, 0);
    assert!(matches!(
        error.cause,
        GradientBoostingError::WorkBudgetExceeded {
            phase: "static",
            ..
        }
    ));
}

#[test]
fn constant_target_55_succeeds_and_54_fails_at_score() {
    let (features, targets) = constant_fixture();
    let (_, report) =
        fit_with_report_f64(&features, &targets, &[0, 1], &constant_spec(55)).unwrap();
    assert_eq!(report.charged_work, 55);
    assert_eq!(report.rounds, 1);
    assert_eq!(report.nodes, 1);
    assert_eq!(report.leaves, 1);

    let error = fit_with_report_f64(&features, &targets, &[0, 1], &constant_spec(54)).unwrap_err();
    assert_eq!(error.round, 1);
    assert_eq!(error.completed_rounds, 0);
    assert!(matches!(
        error.cause,
        GradientBoostingError::WorkBudgetExceeded {
            phase: "score",
            required: 2,
            remaining: 1
        }
    ));
}

#[test]
fn constant_target_46_fails_at_search() {
    let (features, targets) = constant_fixture();
    let error = fit_with_report_f64(&features, &targets, &[0, 1], &constant_spec(46)).unwrap_err();
    assert_eq!(error.round, 1);
    assert_eq!(error.completed_rounds, 0);
    assert!(matches!(
        error.cause,
        GradientBoostingError::WorkBudgetExceeded {
            phase: "search",
            required: 26,
            remaining: 24
        }
    ));
}

#[test]
fn full_three_round_fixture_reproduces_the_approved_ledger() {
    let rows = 1024;
    let features = balanced_features(rows);
    let targets: Vec<f64> = features
        .iter()
        .map(|row| {
            let values = row.as_slice();
            8.0 * values[0] + 4.0 * values[1] + 2.0 * values[2] + values[3]
        })
        .collect();
    let mut spec = GradientBoostingSpec64::new(3, 3, 8, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    spec.limits.max_workspace_bytes = 128 << 20;
    spec.limits.max_retained_bytes = 64 << 20;
    let eligible: Vec<usize> = (0..rows).collect();
    let (_, report): (_, FitReport) =
        fit_with_report_f64(&features, &targets, &eligible, &spec).unwrap();
    assert_eq!(report.charged_work, 1_108_786);
    assert_eq!(report.rounds, 3);
    assert_eq!(report.nodes, 45);
    assert_eq!(report.leaves, 24);
    assert!(report.actual_admission_sort <= report.scheduled_admission_sort);
    assert_eq!(
        report.scheduled_admission_sort,
        work::admission_sort_charge(1024)
    );
    assert!(report.actual_node_sort <= report.scheduled_node_sort);
    assert_eq!(
        report.actual_candidate_work,
        report.actual_candidates * work::CANDIDATE_CHARGE
    );
    assert_eq!(
        report.scheduled_candidate_evaluations * work::CANDIDATE_CHARGE,
        report.scheduled_candidates
    );
    assert!(report.actual_candidates <= report.scheduled_candidate_evaluations);
    assert!(report.actual_candidate_work <= report.scheduled_candidates);
    assert_eq!(report.actual_candidates, 54);
    assert_eq!(report.actual_candidate_work, 54 * work::CANDIDATE_CHARGE);
    assert_eq!(report.scheduled_candidate_evaluations, 36_780);
    assert_eq!(report.scheduled_candidates, 588_480);
    assert_eq!(report.scheduled_flatten_visits, 2 * report.nodes as u64);
    assert_eq!(
        report.actual_flatten_visits,
        report.scheduled_flatten_visits
    );
    assert_eq!(report.actual_flatten_visits, 90);
}

#[test]
fn profile_c_memory_and_charge_helpers_are_native_f32() {
    assert_eq!(memory::fit_row_bytes::<f32>(1024), Some(84 * 1024));
    let spec = GradientBoostingSpec32::new(1, 1, 2, 1, 0.0, 0.0, 0.5);
    let features = vec![Vector::from_slice(&[0.0_f32]), Vector::from_slice(&[1.0])];
    let targets = [2.0_f32, 2.0];
    let (model, report) = crate::models::trees::gradient_boosting::fit::fit_with_report_f32(
        &features,
        &targets,
        &[0, 1],
        &spec,
    )
    .unwrap();
    assert_eq!(report.charged_work, 55);
    let expected = 4 * size_of::<usize>()
        + size_of::<Vec<DecisionTree>>()
        + model.tree_capacity() * size_of::<DecisionTree>()
        + model
            .trees()
            .iter()
            .map(|tree| tree.node_capacity() * size_of::<DecisionTreeNode>())
            .sum::<usize>();
    assert_eq!(model.retained_bytes(), expected);
}

#[test]
fn workspace_exact_cap_succeeds_and_one_below_fails() {
    let n = 4;
    let max_leaves = 2;
    let admission = memory::admission_bytes(n).unwrap();
    let row = memory::fit_row_bytes::<f64>(n).unwrap();
    let workspace = BuildWorkspace::<f64>::new(max_leaves).unwrap();
    let workspace_bytes = workspace.logical_bytes();
    assert_eq!(
        workspace_bytes,
        build::workspace_bytes::<f64>(max_leaves).unwrap()
    );
    let expected = admission.max(row + workspace_bytes);

    let features: Vec<Vector64> = (0..4)
        .map(|row| Vector64::from_slice(&[row as f64]))
        .collect();
    let targets = [0.0_f64, 0.0, 2.0, 2.0];
    let mut spec = GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_workspace_bytes = expected;
    fit_with_report_f64(&features, &targets, &[0, 1, 2, 3], &spec).unwrap();

    spec.limits.max_workspace_bytes = expected - 1;
    let error = fit_with_report_f64(&features, &targets, &[0, 1, 2, 3], &spec).unwrap_err();
    assert_eq!(error.round, 0);
    assert_eq!(error.completed_rounds, 0);
    assert!(matches!(
        error.cause,
        GradientBoostingError::Capacity { .. }
    ));
}

#[test]
fn retained_bytes_match_model_layout_and_cap_boundary() {
    let features: Vec<Vector64> = (0..4)
        .map(|row| Vector64::from_slice(&[row as f64]))
        .collect();
    let targets = [0.0_f64, 0.0, 2.0, 2.0];
    let mut spec = GradientBoostingSpec64::new(2, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    let (model, report) = fit_with_report_f64(&features, &targets, &[0, 1, 2, 3], &spec).unwrap();
    let expected = 4 * size_of::<usize>()
        + size_of::<Vec<DecisionTree64>>()
        + model.tree_capacity() * size_of::<DecisionTree64>()
        + model
            .trees()
            .iter()
            .map(|tree| tree.node_capacity() * size_of::<DecisionTreeNode64>())
            .sum::<usize>();
    assert_eq!(model.retained_bytes(), expected);
    assert_eq!(report.retained_bytes, expected);

    spec.limits.max_retained_bytes = expected;
    fit_with_report_f64(&features, &targets, &[0, 1, 2, 3], &spec).unwrap();

    spec.limits.max_retained_bytes = expected - 1;
    let error = fit_with_report_f64(&features, &targets, &[0, 1, 2, 3], &spec).unwrap_err();
    assert_eq!(error.round, 2);
    assert_eq!(error.completed_rounds, 1);
    assert!(matches!(
        error.cause,
        GradientBoostingError::RetainedCapExceeded { .. }
    ));
}
