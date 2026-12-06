//! Tree-based model family.
//!
//! Holds the Decision Tree model at [`decision_tree`] and the Extra Trees
//! regression forest at [`extra_trees`].

pub mod decision_tree;
pub mod extra_trees;
pub mod gradient_boosting;
pub(crate) mod support;
