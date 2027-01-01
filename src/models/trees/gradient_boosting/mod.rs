//! Regularized gradient boosting for dense numeric scalar regression.
//!
//! GB-2 provides the public specification, limits, typed failures, native
//! objective/scoring controls, admission, scheduled work, deterministic
//! depth-wise fitting, and all-or-nothing Profile A/C fitters. GB-3 adds
//! Profile A/C serving, `StateModel`, checked A→B conversion, and the SXGB v1
//! artifact and candidate-only restore.
//!
//! The first slice uses native rounded gains only; exact winner selection is
//! deferred and is not implemented here.
//!
//! Binary-classification metadata (specification, limits, error identities and
//! `SXCB` v1 constants) plus native Profile A/C fitters and models are exposed;
//! classifier serving, conversion and artifact operations are not yet implemented.

mod admission;
mod artifact;
mod build;
mod classifier;
mod convert;
mod error;
mod fit;
mod memory;
mod predict;
mod row;
#[allow(dead_code)]
mod scoring;
mod shared;
mod spec;
mod validate;
mod work;

#[cfg(test)]
mod tests;

pub use artifact::{
    GradientBoostingArtifactLimits, SXGB_ARTIFACT_DOMAIN, SXGB_MAGIC, SXGB_VERSION,
};
pub use classifier::error::{
    GradientBoostingClassifierArtifactError, GradientBoostingClassifierBatchPredictError,
    GradientBoostingClassifierConversionError, GradientBoostingClassifierError,
    GradientBoostingClassifierFitError, GradientBoostingClassifierPredictError,
};
pub use classifier::fit::{
    GradientBoostingClassifier, GradientBoostingClassifier64, fit_classifier_f32,
    fit_classifier_f64,
};
pub use classifier::spec::{
    GradientBoostingClassifierArtifactLimits, GradientBoostingClassifierLimits,
    GradientBoostingClassifierSpec, GradientBoostingClassifierSpec32,
    GradientBoostingClassifierSpec64, SXCB_ARTIFACT_DOMAIN, SXCB_MAGIC, SXCB_VERSION,
};
pub use error::{
    ArtifactField, ConversionField, GradientBoostingArtifactError,
    GradientBoostingBatchPredictError, GradientBoostingConversionError, GradientBoostingError,
    GradientBoostingFitError, GradientBoostingPredictError, ServingField, ServingProfile,
};
pub use fit::{GradientBoosting, GradientBoosting64, fit_f32, fit_f64};
#[allow(deprecated)]
pub use spec::{
    A_TARGET_LIMIT_LOG2, B_SERVING_MAX_ABS_LOG2, DEFAULT_MAX_PREDICTIONS, DEFAULT_MAX_ROWS,
    DEFAULT_RETAINED_BYTES, DEFAULT_TOTAL_NODES, DEFAULT_WORK, DEFAULT_WORKSPACE_BYTES,
    GradientBoostingLimits, GradientBoostingSpec, GradientBoostingSpec32, GradientBoostingSpec64,
    MAX_DECODER_SCRATCH_BYTES, MAX_DEPTH, MAX_FEATURES, MAX_LEAVES, MAX_PREDICTIONS,
    MAX_RETAINED_BYTES, MAX_ROUNDS, MAX_ROWS, MAX_TOTAL_NODES, MAX_WORK, MAX_WORKSPACE_BYTES,
};
