//! Independent literal work-accounting table and exact budget boundaries.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::trees::decision_tree::{DecisionTreeNode, DecisionTreeNode64};
use seqvex::models::trees::gradient_boosting::{
    GradientBoostingClassifierError, GradientBoostingClassifierFitError,
    GradientBoostingClassifierSpec32, GradientBoostingClassifierSpec64, fit_classifier_f32,
    fit_classifier_f64,
};

fn spec64(rounds: usize, budget: u64) -> GradientBoostingClassifierSpec64 {
    let mut spec = GradientBoostingClassifierSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5);
    spec.limits.max_work = budget;
    spec
}

fn spec32(rounds: usize, budget: u64) -> GradientBoostingClassifierSpec32 {
    let mut spec = GradientBoostingClassifierSpec32::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5);
    spec.limits.max_work = budget;
    spec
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

fn budget_error(
    phase: &'static str,
    required: u64,
    remaining: u64,
) -> GradientBoostingClassifierError {
    GradientBoostingClassifierError::WorkBudgetExceeded {
        phase,
        required,
        remaining,
    }
}

#[test]
fn independent_literal_work_table_and_all_one_unit_short_boundaries() {
    let features64 = literal64();
    let features32 = literal32();
    let labels = labels();
    let eligible = [0usize, 1, 2, 3];

    let one_round_cases: [(u64, usize, usize, &'static str, u64, u64); 10] = [
        (0, 0, 0, "static", 60, 0),
        (59, 0, 0, "static", 60, 59),
        (60, 1, 0, "derivatives", 64, 0),
        (123, 1, 0, "derivatives", 64, 63),
        (247, 1, 0, "search", 124, 123),
        (259, 1, 0, "partition", 12, 11),
        (267, 1, 0, "leaf", 8, 7),
        (275, 1, 0, "leaf", 8, 7),
        (281, 1, 0, "flatten", 6, 5),
        (285, 1, 0, "score", 4, 3),
    ];
    for (budget, round, completed, phase, required, remaining) in one_round_cases {
        let error =
            fit_classifier_f64(&features64, &labels, &eligible, &spec64(1, budget)).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierFitError {
                round,
                completed_rounds: completed,
                cause: budget_error(phase, required, remaining),
            },
            "f64 one-round budget {budget}"
        );
    }
    let one = fit_classifier_f64(&features64, &labels, &eligible, &spec64(1, 286)).unwrap();
    assert_eq!(one.rounds(), 1);

    let two_round_cases: [(u64, usize, usize, &'static str, u64, u64); 4] = [
        (349, 2, 1, "derivatives", 64, 63),
        (485, 2, 1, "partition", 12, 11),
        (507, 2, 1, "flatten", 6, 5),
        (511, 2, 1, "score", 4, 3),
    ];
    for (budget, round, completed, phase, required, remaining) in two_round_cases {
        let error =
            fit_classifier_f64(&features64, &labels, &eligible, &spec64(2, budget)).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierFitError {
                round,
                completed_rounds: completed,
                cause: budget_error(phase, required, remaining),
            },
            "f64 two-round budget {budget}"
        );
    }
    let two = fit_classifier_f64(&features64, &labels, &eligible, &spec64(2, 512)).unwrap();
    assert_eq!(two.rounds(), 2);

    let one32 = fit_classifier_f32(&features32, &labels, &eligible, &spec32(1, 286)).unwrap();
    assert_eq!(one32.rounds(), 1);
    let two32 = fit_classifier_f32(&features32, &labels, &eligible, &spec32(2, 512)).unwrap();
    assert_eq!(two32.rounds(), 2);
    for (budget, rounds, round, completed, phase, required, remaining) in [
        (59u64, 1usize, 0usize, 0usize, "static", 60u64, 59u64),
        (285, 1, 1, 0, "score", 4, 3),
        (511, 2, 2, 1, "score", 4, 3),
    ] {
        assert_eq!(
            fit_classifier_f32(&features32, &labels, &eligible, &spec32(rounds, budget))
                .unwrap_err(),
            GradientBoostingClassifierFitError {
                round,
                completed_rounds: completed,
                cause: budget_error(phase, required, remaining),
            }
        );
    }
}

#[test]
fn no_double_static_debit_and_no_silent_early_stopping() {
    let features = literal64();
    let labels = labels();
    let eligible = [0usize, 1, 2, 3];

    let error = fit_classifier_f64(&features, &labels, &eligible, &spec64(1, 60)).unwrap_err();
    assert_eq!(
        error.cause,
        budget_error("derivatives", 64, 0),
        "static debited exactly once before round one derivatives"
    );

    let mut zero_contribution =
        GradientBoostingClassifierSpec64::new(3, 0, 1, 1, 0.0, 0.0, 0.0, 0.5);
    zero_contribution.limits.max_work = 306;
    let model = fit_classifier_f64(&features, &labels, &eligible, &zero_contribution).unwrap();
    assert_eq!(model.rounds(), 3);
    assert_eq!(model.trees().len(), 3);
    let mut saw_zero_leaf = false;
    for tree in model.trees() {
        assert_eq!(tree.nodes().len(), 1);
        match tree.nodes()[0] {
            DecisionTreeNode64::Leaf { value } => {
                if value == 0.0 {
                    saw_zero_leaf = true;
                }
            }
            DecisionTreeNode64::Split { .. } => panic!("depth-zero tree must be a leaf"),
        }
    }
    assert!(saw_zero_leaf);
    let mut one_less = GradientBoostingClassifierSpec64::new(3, 0, 1, 1, 0.0, 0.0, 0.0, 0.5);
    one_less.limits.max_work = 301;
    assert_eq!(
        fit_classifier_f64(&features, &labels, &eligible, &one_less)
            .unwrap_err()
            .cause,
        budget_error("flatten", 2, 1)
    );
}

#[test]
fn debit_phase_sequences_reach_every_planned_phase() {
    let features = literal64();
    let labels = labels();
    let eligible = [0usize, 1, 2, 3];

    for (budget, phase, required, remaining) in [
        (247u64, "search", 124u64, 123u64),
        (259, "partition", 12, 11),
        (267, "leaf", 8, 7),
        (275, "leaf", 8, 7),
        (281, "flatten", 6, 5),
        (285, "score", 4, 3),
    ] {
        let error =
            fit_classifier_f64(&features, &labels, &eligible, &spec64(1, budget)).unwrap_err();
        assert_eq!(error.cause, budget_error(phase, required, remaining));
    }

    let features32 = literal32();
    let model32 = fit_classifier_f32(&features32, &labels, &eligible, &spec32(1, 286)).unwrap();
    assert_eq!(model32.rounds(), 1);
    assert!(matches!(
        model32.trees()[0].nodes()[0],
        DecisionTreeNode::Split { .. }
    ));
}
