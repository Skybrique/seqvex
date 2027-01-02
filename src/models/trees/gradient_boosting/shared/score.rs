//! Objective-neutral raw-margin traversal and ordered accumulation (IP-SH6).
//!
//! This private component shares only the common bounded traversal and
//! ascending-round accumulation between regression and classifier serving.
//! Objective-specific input validation, error mapping, probability
//! transformation, class decisions and batch semantics remain with their
//! owners.

use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};

use super::super::error::ServingField;
use super::super::scoring::Scalar;

/// Neutral raw-margin failure vocabulary.
///
/// The objective maps these failures to its own public error type, preserving
/// the field, round and native diagnostic value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ScoreFailure<P: Scalar> {
    /// A stored tree violates the bounded traversal contract.
    MalformedTraversal,
    /// The stored initial score is not finite.
    NonFiniteInitial,
    /// The accumulated score after the zero-based `round` is not finite.
    NonFiniteRound {
        /// Zero-based tree index; the initial score is round 0.
        round: usize,
    },
    /// A finite value exceeds the profile serving envelope.
    Envelope {
        /// Offending field.
        field: ServingField,
        /// Zero-based tree index; the initial score is round 0.
        round: usize,
        /// Offending native value.
        value: P,
    },
}

/// Private bounded traversal view over one stored tree.
pub(crate) trait TreeView<P: Scalar> {
    /// Traverses from the root using `feature <= threshold` routing.
    ///
    /// Returns `None` for a malformed graph or an out-of-range feature/child
    /// reference instead of looping or panicking.
    fn leaf_delta(&self, row: &[P]) -> Option<P>;
}

impl TreeView<f64> for DecisionTree64 {
    fn leaf_delta(&self, row: &[f64]) -> Option<f64> {
        let nodes = self.nodes();
        let mut node = 0_usize;
        for _ in 0..=nodes.len() {
            match nodes.get(node)? {
                DecisionTreeNode64::Leaf { value } => return Some(*value),
                DecisionTreeNode64::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    let value = *row.get(*feature_index)?;
                    node = if value <= *threshold { *left } else { *right };
                }
            }
        }
        None
    }
}

impl TreeView<f32> for DecisionTree {
    fn leaf_delta(&self, row: &[f32]) -> Option<f32> {
        let nodes = self.nodes();
        let mut node = 0_usize;
        for _ in 0..=nodes.len() {
            match nodes.get(node)? {
                DecisionTreeNode::Leaf { value } => return Some(*value),
                DecisionTreeNode::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    let value = *row.get(*feature_index)?;
                    node = if value <= *threshold { *left } else { *right };
                }
            }
        }
        None
    }
}

/// Accumulates the ordered raw margin `initial + sum(leaf delta)`.
///
/// Preconditions owned by the caller: `row` is finite and has the model's
/// feature dimension. The initial score is validated finite and against
/// `limit` at round 0; each tree is traversed in ascending stored order, added
/// exactly once with native profile arithmetic, then checked finite and
/// against `limit` immediately. Traversal is bounded by the stored node count.
pub(crate) fn accumulate_margin<P: Scalar, T: TreeView<P>>(
    initial: P,
    trees: &[T],
    row: &[P],
    limit: P,
) -> Result<P, ScoreFailure<P>> {
    if !initial.is_finite() {
        return Err(ScoreFailure::NonFiniteInitial);
    }
    if initial.abs() > limit {
        return Err(ScoreFailure::Envelope {
            field: ServingField::InitialScore,
            round: 0,
            value: initial,
        });
    }
    let mut score = initial;
    for (round, tree) in trees.iter().enumerate() {
        let delta = tree
            .leaf_delta(row)
            .ok_or(ScoreFailure::MalformedTraversal)?;
        score = score.add(delta);
        if !score.is_finite() {
            return Err(ScoreFailure::NonFiniteRound { round });
        }
        if score.abs() > limit {
            return Err(ScoreFailure::Envelope {
                field: ServingField::Prediction,
                round,
                value: score,
            });
        }
    }
    Ok(score)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf64(value: f64) -> DecisionTree64 {
        DecisionTree64::from_validated_parts(1, vec![DecisionTreeNode64::Leaf { value }])
    }

    fn leaf32(value: f32) -> DecisionTree {
        DecisionTree::from_validated_parts(1, vec![DecisionTreeNode::Leaf { value }])
    }

    fn cyclic64() -> DecisionTree64 {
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

    fn cyclic32() -> DecisionTree {
        DecisionTree::from_validated_parts(
            1,
            vec![
                DecisionTreeNode::Split {
                    feature_index: 0,
                    threshold: 0.0,
                    left: 1,
                    right: 2,
                },
                DecisionTreeNode::Split {
                    feature_index: 0,
                    threshold: 0.0,
                    left: 0,
                    right: 2,
                },
                DecisionTreeNode::Leaf { value: 0.0 },
            ],
        )
    }

    #[test]
    fn ascending_accumulation_splits_on_order_for_both_profiles() {
        let big64 = 2.0_f64.powi(53);
        let trees64 = [leaf64(big64), leaf64(1.0), leaf64(1.0)];
        let ascending64 =
            accumulate_margin::<f64, DecisionTree64>(0.0, &trees64, &[0.0], 2.0_f64.powi(400))
                .unwrap();
        let reversed64 = accumulate_margin::<f64, DecisionTree64>(
            0.0,
            &trees64.iter().rev().cloned().collect::<Vec<_>>(),
            &[0.0],
            2.0_f64.powi(400),
        )
        .unwrap();
        assert_eq!(ascending64.to_bits(), big64.to_bits());
        assert_eq!(reversed64.to_bits(), (big64 + 2.0).to_bits());
        assert_ne!(ascending64.to_bits(), reversed64.to_bits());

        let big32 = 2.0_f32.powi(24);
        let trees32 = [leaf32(big32), leaf32(1.0), leaf32(1.0)];
        let ascending32 =
            accumulate_margin::<f32, DecisionTree>(0.0, &trees32, &[0.0], 2.0_f32.powi(40))
                .unwrap();
        let reversed32 = accumulate_margin::<f32, DecisionTree>(
            0.0,
            &trees32.iter().rev().cloned().collect::<Vec<_>>(),
            &[0.0],
            2.0_f32.powi(40),
        )
        .unwrap();
        assert_eq!(ascending32.to_bits(), big32.to_bits());
        assert_eq!(reversed32.to_bits(), (big32 + 2.0).to_bits());
        assert_ne!(ascending32.to_bits(), reversed32.to_bits());
    }

    #[test]
    fn routing_is_less_equal_for_both_profiles() {
        let tree64 = DecisionTree64::from_validated_parts(
            1,
            vec![
                DecisionTreeNode64::Split {
                    feature_index: 0,
                    threshold: 0.5,
                    left: 1,
                    right: 2,
                },
                DecisionTreeNode64::Leaf { value: -1.0 },
                DecisionTreeNode64::Leaf { value: 1.0 },
            ],
        );
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(
                0.0,
                std::slice::from_ref(&tree64),
                &[0.5],
                1e30
            )
            .unwrap()
            .to_bits(),
            (-1.0_f64).to_bits()
        );
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(0.0, &[tree64], &[0.5000001], 1e30)
                .unwrap()
                .to_bits(),
            1.0_f64.to_bits()
        );
        let tree32 = DecisionTree::from_validated_parts(
            1,
            vec![
                DecisionTreeNode::Split {
                    feature_index: 0,
                    threshold: 0.5,
                    left: 1,
                    right: 2,
                },
                DecisionTreeNode::Leaf { value: -1.0 },
                DecisionTreeNode::Leaf { value: 1.0 },
            ],
        );
        assert_eq!(
            accumulate_margin::<f32, DecisionTree>(
                0.0,
                std::slice::from_ref(&tree32),
                &[0.5],
                1e30
            )
            .unwrap()
            .to_bits(),
            (-1.0_f32).to_bits()
        );
        assert_eq!(
            accumulate_margin::<f32, DecisionTree>(0.0, &[tree32], &[0.5000001], 1e30)
                .unwrap()
                .to_bits(),
            1.0_f32.to_bits()
        );
    }

    #[test]
    fn neutral_failures_preserve_identity_round_field_and_value() {
        let row64 = [0.0_f64];
        let limit64 = 2.0_f64.powi(400);
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(f64::NAN, &[], &row64, limit64),
            Err(ScoreFailure::NonFiniteInitial)
        );
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(f64::INFINITY, &[], &row64, limit64),
            Err(ScoreFailure::NonFiniteInitial)
        );
        let big64 = 2.0_f64.powi(401);
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(big64, &[], &row64, limit64),
            Err(ScoreFailure::Envelope {
                field: ServingField::InitialScore,
                round: 0,
                value: big64
            })
        );
        let limit_value = limit64;
        let trees = [leaf64(limit_value)];
        let sum = limit_value + limit_value;
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(limit_value, &trees, &row64, limit64),
            Err(ScoreFailure::Envelope {
                field: ServingField::Prediction,
                round: 0,
                value: sum
            })
        );
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(0.0, &[cyclic64()], &row64, limit64),
            Err(ScoreFailure::MalformedTraversal)
        );
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(
                f64::MAX,
                &[leaf64(f64::MAX)],
                &row64,
                f64::MAX
            ),
            Err(ScoreFailure::NonFiniteRound { round: 0 })
        );

        let row32 = [0.0_f32];
        let limit32 = 2.0_f32.powi(40);
        assert_eq!(
            accumulate_margin::<f32, DecisionTree>(f32::NAN, &[], &row32, limit32),
            Err(ScoreFailure::NonFiniteInitial)
        );
        let big32 = 2.0_f32.powi(41);
        assert_eq!(
            accumulate_margin::<f32, DecisionTree>(big32, &[], &row32, limit32),
            Err(ScoreFailure::Envelope {
                field: ServingField::InitialScore,
                round: 0,
                value: big32
            })
        );
        let sum32 = limit32 + limit32;
        assert_eq!(
            accumulate_margin::<f32, DecisionTree>(limit32, &[leaf32(limit32)], &row32, limit32),
            Err(ScoreFailure::Envelope {
                field: ServingField::Prediction,
                round: 0,
                value: sum32
            })
        );
        assert_eq!(
            accumulate_margin::<f32, DecisionTree>(0.0, &[cyclic32()], &row32, limit32),
            Err(ScoreFailure::MalformedTraversal)
        );
        assert_eq!(
            accumulate_margin::<f32, DecisionTree>(f32::MAX, &[leaf32(f32::MAX)], &row32, f32::MAX),
            Err(ScoreFailure::NonFiniteRound { round: 0 })
        );
    }

    #[test]
    fn later_round_envelope_reports_zero_based_tree_index() {
        let limit = 2.0_f64.powi(400);
        let half = 2.0_f64.powi(399);
        let trees = [leaf64(half), leaf64(half), leaf64(half)];
        // half + half = limit (allowed, not > limit); third pushes to 1.5*limit.
        let third = half + half + half;
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(0.0, &trees, &[0.0], limit),
            Err(ScoreFailure::Envelope {
                field: ServingField::Prediction,
                round: 2,
                value: third
            })
        );
    }

    #[test]
    fn intermediate_envelope_failure_is_not_concealed_by_later_cancelling_tree() {
        let limit64 = 2.0_f64.powi(400);
        let exceed64 = 2.0_f64.powi(401);
        let trees64 = [leaf64(exceed64), leaf64(-exceed64)];
        assert_eq!(
            accumulate_margin::<f64, DecisionTree64>(0.0, &trees64, &[0.0], limit64),
            Err(ScoreFailure::Envelope {
                field: ServingField::Prediction,
                round: 0,
                value: exceed64
            })
        );

        let limit32 = 2.0_f32.powi(40);
        let exceed32 = 2.0_f32.powi(41);
        let trees32 = [leaf32(exceed32), leaf32(-exceed32)];
        assert_eq!(
            accumulate_margin::<f32, DecisionTree>(0.0, &trees32, &[0.0], limit32),
            Err(ScoreFailure::Envelope {
                field: ServingField::Prediction,
                round: 0,
                value: exceed32
            })
        );
    }
}
