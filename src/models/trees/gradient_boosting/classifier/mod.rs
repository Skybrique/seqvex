//! Private binary-classification implementation for gradient boosting.
//!
//! The classifier error contract, profile-local numerics, specification,
//! operational limits and `SXCB` metadata live here. Public metadata is
//! re-exported from the parent `gradient_boosting` module; model fitters,
//! serving, conversion and artifact operations are added by later packages.

mod admission;
mod build;
mod convert;
pub(crate) mod error;
pub(crate) mod fit;
mod memory;
mod numerics;
mod predict;
mod scoring;
pub(crate) mod spec;
mod work;

#[cfg(test)]
mod replay_tests;
