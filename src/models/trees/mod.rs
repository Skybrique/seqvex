//! Tree-based model family.
//!
//! Holds the [`decision_tree`] model, the [`extra_trees`] regression forest,
//! and the [`gradient_boosting`] regression model.

pub mod decision_tree;
pub mod extra_trees;
pub mod gradient_boosting;
pub(crate) mod support;
