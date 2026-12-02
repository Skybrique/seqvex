//! Narrow, behaviour-preserving building blocks shared by the tree family.
//!
//! These helpers are deliberately small. They do not own candidate enumeration,
//! fitting policy, row admission, or model construction; those stay with each
//! trainer. The two consumers are the existing Decision Tree fitter and the
//! Extra Trees trainer.

use super::decision_tree::{
    DecisionTreeNode, DecisionTreeNode64, TreeServingConversionError, TreeServingField,
    TreeUnderflowPolicy,
};

/// Stable partition of an admitted row slice.
///
/// Rows for which `goes_left` returns `true` keep their relative order and move
/// to the front; the remaining rows keep their relative order behind them.
/// `scratch` is overwritten and must be at least as long as `rows`. The return
/// value is the number of left rows (the split boundary).
///
/// The count and placement loops are the two charged row passes; the final
/// `copy_from_slice` is a memory move that the winning-partition charge
/// includes but that is not a row visit.
pub(crate) fn stable_partition(
    rows: &mut [usize],
    scratch: &mut [usize],
    goes_left: impl Fn(usize) -> bool,
) -> usize {
    debug_assert!(scratch.len() >= rows.len());
    let scratch = &mut scratch[..rows.len()];

    let mut left_count = 0usize;
    for &row in rows.iter() {
        if goes_left(row) {
            left_count += 1;
        }
    }

    let mut left = 0usize;
    let mut right = left_count;
    for &row in rows.iter() {
        if goes_left(row) {
            scratch[left] = row;
            left += 1;
        } else {
            scratch[right] = row;
            right += 1;
        }
    }

    rows.copy_from_slice(scratch);
    left_count
}

/// Converts already-validated f64 serving nodes into f32 serving nodes.
///
/// The destination is appended to in source order; the caller owns its
/// capacity (Decision Tree uses `Vec::with_capacity`, Extra Trees uses a
/// fallible reservation). Node order is preserved, the threshold is checked
/// before the leaf value, and the failure is the first offender in node order.
pub(crate) fn convert_nodes_into(
    source: &[DecisionTreeNode64],
    destination: &mut Vec<DecisionTreeNode>,
    policy: TreeUnderflowPolicy,
) -> Result<(), TreeServingConversionError> {
    for (index, node) in source.iter().enumerate() {
        destination.push(match node {
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => DecisionTreeNode::Split {
                feature_index: *feature_index,
                threshold: narrow(*threshold, policy, index, TreeServingField::Threshold)?,
                left: *left,
                right: *right,
            },
            DecisionTreeNode64::Leaf { value } => DecisionTreeNode::Leaf {
                value: narrow(*value, policy, index, TreeServingField::Leaf)?,
            },
        });
    }
    Ok(())
}

/// Checked f64-to-f32 narrowing used only by [`convert_nodes_into`].
///
/// Kept private to this module. The pre-cast range rejection, post-cast finite
/// guard, and underflow policy reproduce the Decision Tree contract exactly.
fn narrow(
    value: f64,
    policy: TreeUnderflowPolicy,
    node: usize,
    field: TreeServingField,
) -> Result<f32, TreeServingConversionError> {
    if !value.is_finite() {
        return Err(TreeServingConversionError::SourceNonFinite { node, field });
    }
    if value.abs() > f32::MAX as f64 {
        return Err(TreeServingConversionError::Overflow { node, field });
    }
    let narrowed = value as f32;
    if narrowed.is_infinite() {
        return Err(TreeServingConversionError::Overflow { node, field });
    }
    if narrowed == 0.0 && value != 0.0 {
        return match policy {
            TreeUnderflowPolicy::Reject => {
                Err(TreeServingConversionError::Underflow { node, field })
            }
            TreeUnderflowPolicy::AllowLoss => Ok(if value.is_sign_negative() { -0.0 } else { 0.0 }),
        };
    }
    Ok(narrowed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_is_stable_and_preserves_multiplicity() {
        let mut rows = [3, 1, 4, 1, 5, 9, 2, 6];
        let mut scratch = [0usize; 8];
        let mid = stable_partition(&mut rows, &mut scratch, |row| row % 2 == 1);
        assert_eq!(mid, 5);
        assert_eq!(rows, [3, 1, 1, 5, 9, 4, 2, 6]);
    }

    #[test]
    fn conversion_preserves_order_and_error_precedence() {
        let source = [
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 1.5,
                left: 1,
                right: 2,
            },
            DecisionTreeNode64::Leaf { value: -0.0 },
            DecisionTreeNode64::Leaf { value: 2.0 },
        ];
        let mut destination = Vec::new();
        convert_nodes_into(&source, &mut destination, TreeUnderflowPolicy::Reject).unwrap();
        assert_eq!(destination.len(), 3);
        assert!(matches!(
            destination[1],
            DecisionTreeNode::Leaf { value } if value.to_bits() == (-0.0f32).to_bits()
        ));

        let overflow = [DecisionTreeNode64::Leaf {
            value: (f32::MAX as f64) * 2.0,
        }];
        let mut destination = Vec::new();
        assert!(matches!(
            convert_nodes_into(&overflow, &mut destination, TreeUnderflowPolicy::Reject),
            Err(TreeServingConversionError::Overflow {
                node: 0,
                field: TreeServingField::Leaf
            })
        ));
    }
}
