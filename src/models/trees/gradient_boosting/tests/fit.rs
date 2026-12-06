//! GB-2 fit commit and whole-fit recovery controls.

use crate::foundation::numerical::Vector64;
use crate::models::trees::decision_tree::{DecisionTree64, DecisionTreeNode64};

use crate::models::trees::gradient_boosting::error::GradientBoostingError;
use crate::models::trees::gradient_boosting::fit::{
    GradientBoosting64, fit_with_observer_f64, fit_with_report_f64,
};
use crate::models::trees::gradient_boosting::spec::GradientBoostingSpec64;

fn fixture() -> (Vec<Vector64>, Vec<f64>) {
    (
        (0..4)
            .map(|row| Vector64::from_slice(&[row as f64]))
            .collect(),
        vec![0.0, 0.0, 2.0, 2.0],
    )
}

fn spec(rounds: usize) -> GradientBoostingSpec64 {
    let mut spec = GradientBoostingSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    spec
}

fn predictions(model: &GradientBoosting64, features: &[Vector64]) -> Vec<f64> {
    features
        .iter()
        .map(|row| {
            let mut score = model.initial_score();
            for tree in model.trees() {
                score += tree.predict(row).unwrap();
            }
            score
        })
        .collect()
}

fn tree_bits_equal(left: &DecisionTree64, right: &DecisionTree64) -> bool {
    left.feature_dimension() == right.feature_dimension()
        && left.nodes().len() == right.nodes().len()
        && left
            .nodes()
            .iter()
            .zip(right.nodes())
            .all(|(left, right)| match (left, right) {
                (
                    DecisionTreeNode64::Leaf { value: left },
                    DecisionTreeNode64::Leaf { value: right },
                ) => left.to_bits() == right.to_bits(),
                (
                    DecisionTreeNode64::Split {
                        feature_index: left_feature,
                        threshold: left_threshold,
                        left: left_left,
                        right: left_right,
                    },
                    DecisionTreeNode64::Split {
                        feature_index: right_feature,
                        threshold: right_threshold,
                        left: right_left,
                        right: right_right,
                    },
                ) => {
                    left_feature == right_feature
                        && left_threshold.to_bits() == right_threshold.to_bits()
                        && left_left == right_left
                        && left_right == right_right
                }
                _ => false,
            })
}

fn model_bits_equal(left: &GradientBoosting64, right: &GradientBoosting64) -> bool {
    left.feature_dimension() == right.feature_dimension()
        && left.initial_score().to_bits() == right.initial_score().to_bits()
        && left.max_predictions() == right.max_predictions()
        && left.tree_capacity() == right.tree_capacity()
        && left.retained_bytes() == right.retained_bytes()
        && left.trees().len() == right.trees().len()
        && left
            .trees()
            .iter()
            .zip(right.trees())
            .all(|(left, right)| tree_bits_equal(left, right))
}

fn prediction_bits_equal(left: &[f64], right: &[f64]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

fn fail_round_two(round: usize) -> Result<(), GradientBoostingError> {
    if round == 2 {
        Err(GradientBoostingError::Interrupted {
            phase: "candidate scores",
        })
    } else {
        Ok(())
    }
}

#[test]
fn interruption_after_round_one_preserves_the_active_model() {
    let (features, targets) = fixture();
    let eligible = [0, 1, 2, 3];
    let (active, _) = fit_with_report_f64(&features, &targets, &eligible, &spec(1)).unwrap();
    let active_before = active.clone();
    assert_eq!(predictions(&active, &features), vec![0.5, 0.5, 1.5, 1.5]);

    let error = fit_with_observer_f64(&features, &targets, &eligible, &spec(2), fail_round_two)
        .unwrap_err();
    assert_eq!(error.round, 2);
    assert_eq!(error.completed_rounds, 1);
    assert!(matches!(
        error.cause,
        GradientBoostingError::Interrupted {
            phase: "candidate scores"
        }
    ));
    assert_eq!(active, active_before);
    assert!(model_bits_equal(&active, &active_before));
    assert!(prediction_bits_equal(
        &predictions(&active, &features),
        &[0.5, 0.5, 1.5, 1.5]
    ));
    assert_eq!(active.retained_bytes(), active_before.retained_bytes());
}

#[test]
fn full_refit_after_interruption_reproduces_the_two_round_model() {
    let (features, targets) = fixture();
    let eligible = [0, 1, 2, 3];
    let interrupted =
        fit_with_observer_f64(&features, &targets, &eligible, &spec(2), fail_round_two);
    assert!(interrupted.is_err());

    let (first, report) = fit_with_report_f64(&features, &targets, &eligible, &spec(2)).unwrap();
    let (second, _) = fit_with_report_f64(&features, &targets, &eligible, &spec(2)).unwrap();
    assert_eq!(first, second);
    assert!(model_bits_equal(&first, &second));
    assert_eq!(report.rounds, 2);
    assert!(prediction_bits_equal(
        &predictions(&first, &features),
        &[0.25, 0.25, 1.75, 1.75]
    ));
    assert!(matches!(
        interrupted.unwrap_err().cause,
        GradientBoostingError::Interrupted { .. }
    ));
}
