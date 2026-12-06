//! Iterative pre-order validation for restored SXGB trees.
//!
//! The validator never recurses on untrusted bytes. Each stack frame owns the
//! half-open node range that its subtree must cover, so a valid walk partitions
//! the node array exactly once and rejects cycles, shared children, and
//! unreachable trailing nodes without a visited set.

use crate::models::trees::decision_tree::{
    DecisionTreeError, DecisionTreeNode, DecisionTreeNode64,
};

use super::error::GradientBoostingError;
use super::spec::{MAX_DEPTH, MAX_LEAVES};

/// Value-free node shape used by the topological validator.
pub(super) enum NodeKind {
    Leaf,
    Split {
        feature: usize,
        left: usize,
        right: usize,
    },
}

pub(super) trait ArtifactNodeView {
    fn kind(&self) -> NodeKind;
}

impl ArtifactNodeView for DecisionTreeNode64 {
    fn kind(&self) -> NodeKind {
        match self {
            Self::Leaf { .. } => NodeKind::Leaf,
            Self::Split {
                feature_index,
                left,
                right,
                ..
            } => NodeKind::Split {
                feature: *feature_index,
                left: *left,
                right: *right,
            },
        }
    }
}

impl ArtifactNodeView for DecisionTreeNode {
    fn kind(&self) -> NodeKind {
        match self {
            Self::Leaf { .. } => NodeKind::Leaf,
            Self::Split {
                feature_index,
                left,
                right,
                ..
            } => NodeKind::Split {
                feature: *feature_index,
                left: *left,
                right: *right,
            },
        }
    }
}

type Frame = (usize, usize, usize);

/// Validates one stored tree as a contiguous pre-order binary tree.
///
/// A frame is `(index, end, depth)`: `index` is the root of a subtree that must
/// occupy `[index, end)`. A leaf must occupy exactly one slot. A split must have
/// `left == index + 1` and `left < right < end`, and its children partition
/// `[index + 1, end)`.
pub(super) fn validate_preorder<N: ArtifactNodeView>(
    nodes: &[N],
    dimension: usize,
) -> Result<(), GradientBoostingError> {
    if nodes.is_empty() {
        return Err(GradientBoostingError::TreeTopology(
            DecisionTreeError::EmptyTree,
        ));
    }
    if dimension == 0 {
        return Err(GradientBoostingError::TreeTopology(
            DecisionTreeError::ZeroDimension,
        ));
    }

    let len = nodes.len();
    let mut stack: Vec<Frame> = Vec::new();
    stack
        .try_reserve_exact(MAX_DEPTH + 3)
        .map_err(|_| GradientBoostingError::AllocationFailed)?;
    stack.push((0, len, 0));

    let mut leaves = 0usize;
    while let Some((index, end, depth)) = stack.pop() {
        if depth > MAX_DEPTH {
            return Err(GradientBoostingError::ArtifactDepthExceeded {
                depth,
                limit: MAX_DEPTH,
            });
        }
        if index >= end || end > len {
            return Err(GradientBoostingError::TreeTopology(
                DecisionTreeError::MalformedTraversal,
            ));
        }

        match nodes[index].kind() {
            NodeKind::Leaf => {
                if index + 1 != end {
                    return Err(GradientBoostingError::TreeTopology(
                        DecisionTreeError::MalformedTraversal,
                    ));
                }
                leaves += 1;
                if leaves > MAX_LEAVES {
                    return Err(GradientBoostingError::ArtifactLeafCapExceeded {
                        leaves,
                        limit: MAX_LEAVES,
                    });
                }
            }
            NodeKind::Split {
                feature,
                left,
                right,
            } => {
                if feature >= dimension {
                    return Err(GradientBoostingError::TreeTopology(
                        DecisionTreeError::FeatureIndexOutOfRange {
                            node: index,
                            feature_index: feature,
                            dimension,
                        },
                    ));
                }
                if left != index + 1 {
                    return Err(GradientBoostingError::TreeTopology(
                        DecisionTreeError::MalformedTraversal,
                    ));
                }
                if left >= len || right >= len {
                    let child = if left >= len { left } else { right };
                    return Err(GradientBoostingError::TreeTopology(
                        DecisionTreeError::ChildOutOfRange {
                            node: index,
                            child,
                            len,
                        },
                    ));
                }
                if left >= right || right >= end {
                    return Err(GradientBoostingError::TreeTopology(
                        DecisionTreeError::MalformedTraversal,
                    ));
                }
                if depth + 1 > MAX_DEPTH {
                    return Err(GradientBoostingError::ArtifactDepthExceeded {
                        depth: depth + 1,
                        limit: MAX_DEPTH,
                    });
                }
                stack.push((right, end, depth + 1));
                stack.push((left, right, depth + 1));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf() -> DecisionTreeNode {
        DecisionTreeNode::Leaf { value: 0.0 }
    }

    fn split(left: usize, right: usize) -> DecisionTreeNode {
        DecisionTreeNode::Split {
            feature_index: 0,
            threshold: 0.0,
            left,
            right,
        }
    }

    fn perfect(nodes: &mut Vec<DecisionTreeNode>, depth: usize) -> usize {
        let index = nodes.len();
        nodes.push(leaf());
        if depth == 0 {
            return index + 1;
        }
        let left = nodes.len();
        perfect(nodes, depth - 1);
        let right = nodes.len();
        let end = perfect(nodes, depth - 1);
        nodes[index] = split(left, right);
        end
    }

    #[test]
    fn preorder_partition_accepts_a_valid_tree() {
        let nodes = [split(1, 2), leaf(), leaf()];
        assert_eq!(validate_preorder(&nodes, 1), Ok(()));
    }

    #[test]
    fn out_of_range_child_is_typed() {
        let nodes = [split(1, 9), leaf(), leaf()];
        assert_eq!(
            validate_preorder(&nodes, 1),
            Err(GradientBoostingError::TreeTopology(
                DecisionTreeError::ChildOutOfRange {
                    node: 0,
                    child: 9,
                    len: 3,
                }
            ))
        );
    }

    #[test]
    fn non_preorder_child_is_rejected() {
        let nodes = [split(2, 1), leaf(), leaf()];
        assert_eq!(
            validate_preorder(&nodes, 1),
            Err(GradientBoostingError::TreeTopology(
                DecisionTreeError::MalformedTraversal
            ))
        );
    }

    #[test]
    fn depth_limit_is_typed() {
        // Right-deep chain of MAX_DEPTH + 1 splits; the deepest leaf is at
        // depth MAX_DEPTH + 1.
        let mut nodes = Vec::new();
        for _ in 0..=MAX_DEPTH {
            let left = nodes.len() + 1;
            let right = nodes.len() + 2;
            nodes.push(split(left, right));
            nodes.push(leaf());
        }
        nodes.push(leaf());
        assert!(matches!(
            validate_preorder(&nodes, 1),
            Err(GradientBoostingError::ArtifactDepthExceeded {
                limit: MAX_DEPTH,
                ..
            })
        ));
    }

    #[test]
    fn leaf_limit_is_typed() {
        // Perfect tree at depth 17 has 131,072 leaves (> MAX_LEAVES) and a
        // depth below the cap, so only the leaf cap fails.
        let mut nodes = Vec::new();
        perfect(&mut nodes, 17);
        assert!(matches!(
            validate_preorder(&nodes, 1),
            Err(GradientBoostingError::ArtifactLeafCapExceeded {
                limit: MAX_LEAVES,
                ..
            })
        ));
    }
}
