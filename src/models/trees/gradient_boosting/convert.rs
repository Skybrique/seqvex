//! Checked Profile A to Profile B serving conversion.
//!
//! Conversion walks the source in round order and, within each tree, in stored
//! pre-order. Each value is narrowed with the tree family's `Reject` contract:
//! non-finite, pre-cast `f32` overflow, and nonzero-to-zero underflow fail
//! before advancing. A leaf's post-cast `2^40` envelope is checked before the
//! next node; thresholds are exempt from that score envelope.

use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};

use super::error::{
    ConversionField, GradientBoostingConversionError, GradientBoostingError, ServingField,
    ServingProfile,
};
use super::fit::{GradientBoosting, GradientBoosting64};
use super::spec::B_SERVING_MAX_ABS_LOG2;

fn narrow(
    value: f64,
    round: usize,
    node: Option<usize>,
    field: ConversionField,
) -> Result<f32, GradientBoostingError> {
    if !value.is_finite() {
        return Err(GradientBoostingError::ConversionSourceNonFinite { round, node, field });
    }
    if value.abs() > f32::MAX as f64 {
        return Err(GradientBoostingError::ConversionOverflow { round, node, field });
    }
    let narrowed = value as f32;
    if narrowed.is_infinite() {
        return Err(GradientBoostingError::ConversionOverflow { round, node, field });
    }
    if narrowed == 0.0 && value != 0.0 {
        return Err(GradientBoostingError::ConversionUnderflow { round, node, field });
    }
    Ok(narrowed)
}

fn convert_tree(
    tree: &DecisionTree64,
    round: usize,
    limit: f32,
) -> Result<DecisionTree, GradientBoostingError> {
    let mut nodes = Vec::new();
    nodes
        .try_reserve_exact(tree.nodes().len())
        .map_err(|_| GradientBoostingError::AllocationFailed)?;
    for (node_index, node) in tree.nodes().iter().enumerate() {
        let converted = match node {
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => DecisionTreeNode::Split {
                feature_index: *feature_index,
                threshold: narrow(
                    *threshold,
                    round,
                    Some(node_index),
                    ConversionField::Threshold,
                )?,
                left: *left,
                right: *right,
            },
            DecisionTreeNode64::Leaf { value } => {
                let delta = narrow(*value, round, Some(node_index), ConversionField::Leaf)?;
                if delta.abs() > limit {
                    return Err(GradientBoostingError::ServingEnvelopeExceeded {
                        profile: ServingProfile::B,
                        field: ServingField::Leaf,
                        round,
                        value: f64::from(delta),
                    });
                }
                DecisionTreeNode::Leaf { value: delta }
            }
        };
        nodes.push(converted);
    }
    Ok(DecisionTree::from_validated_parts(
        tree.feature_dimension(),
        nodes,
    ))
}

impl GradientBoosting64 {
    /// Checked Profile A to Profile B serving conversion.
    ///
    /// F0 is checked first, then each round and stored node in pre-order. Leaf
    /// deltas are narrowed and held to the `2^40` score envelope before the next
    /// node; thresholds are narrowed but exempt from that envelope. Underflow is
    /// always rejected. The source model is unchanged and no candidate is
    /// returned on failure.
    ///
    /// # Errors
    ///
    /// Returns a typed F0 or node narrowing failure, a leaf envelope failure, or
    /// an allocation failure.
    pub fn to_serving_f32(&self) -> Result<GradientBoosting, GradientBoostingConversionError> {
        let limit = 2.0_f32.powi(B_SERVING_MAX_ABS_LOG2);

        let initial_score = narrow(self.initial_score(), 0, None, ConversionField::InitialScore)?;
        if initial_score.abs() > limit {
            return Err(GradientBoostingError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::InitialScore,
                round: 0,
                value: f64::from(initial_score),
            });
        }

        let mut trees = Vec::new();
        trees
            .try_reserve_exact(self.trees().len())
            .map_err(|_| GradientBoostingError::AllocationFailed)?;
        for (round, tree) in self.trees().iter().enumerate() {
            trees.push(convert_tree(tree, round, limit)?);
        }

        GradientBoosting::from_serving_parts(
            self.feature_dimension(),
            initial_score,
            self.max_predictions(),
            trees,
        )
    }
}
