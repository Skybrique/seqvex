//! Public error contracts for Extra Trees regression.

use std::fmt;

use crate::models::aggregate::MeanError;

use super::super::decision_tree::{DecisionTreeError, TreeServingConversionError};

/// Fit-time failure.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtraTreesFitError {
    /// Whole-array feature and target lengths differ.
    DataLengthMismatch { features: usize, targets: usize },
    /// No eligible training rows were supplied.
    EmptyTrainingRows,
    /// The first row has zero feature width.
    ZeroFeatures,
    /// A later row has a different width.
    RaggedFeatures {
        row: usize,
        expected: usize,
        actual: usize,
    },
    /// The row count exceeds the configured ceiling.
    RowLimitExceeded { rows: usize, limit: usize },
    /// The feature width exceeds the configured ceiling.
    FeatureLimitExceeded { features: usize, limit: usize },
    /// A configuration field is invalid.
    InvalidConfig { field: &'static str },
    /// A selected feature or target is not finite.
    NonFiniteTrainingValue { row: usize },
    /// A target exceeds the retained profile envelope.
    TargetEnvelopeExceeded { row: usize },
    /// Checked size arithmetic overflowed.
    SizeOverflow,
    /// A fallible allocation failed.
    AllocationFailed,
    /// A member exceeded its node ceiling.
    NodeLimitExceeded {
        member: usize,
        nodes: usize,
        limit: usize,
    },
    /// The forest exceeded its node ceiling.
    ForestNodeLimitExceeded { nodes: usize, limit: usize },
    /// The retained payload exceeded its ceiling.
    RetainedBytesExceeded { requested: usize, limit: usize },
    /// A preflight could not charge a unit in full.
    FitBudgetExhausted {
        member: usize,
        path: u64,
        required: u64,
        remaining: u64,
    },
    /// The logical-request budget was exhausted before a raw attempt.
    LogicalDrawBudgetExhausted { member: usize, path: u64 },
    /// No raw attempt remained for the request.
    RawDrawBudgetExhausted { member: usize, path: u64 },
    /// The 32-word per-request rejection cap was reached.
    DrawRejectionCapExceeded { member: usize, path: u64 },
    /// An exact score exceeded the representable exact range.
    ExactScoreRangeExceeded { member: usize, path: u64 },
    /// Exact scratch exceeded the reserved limb bound.
    ExactScratchOverflow { member: usize, path: u64 },
    /// Exact divisor construction exceeded the reserved limb bound.
    ExactDivisorOverflow { member: usize, path: u64 },
    /// The built forest failed structural admission.
    Model(ExtraTreesModelError),
}

impl fmt::Display for ExtraTreesFitError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DataLengthMismatch { features, targets } => {
                write!(formatter, "feature rows {features} != targets {targets}")
            }
            Self::EmptyTrainingRows => formatter.write_str("no eligible training rows"),
            Self::ZeroFeatures => formatter.write_str("feature width is zero"),
            Self::RaggedFeatures {
                row,
                expected,
                actual,
            } => write!(formatter, "row {row} width {actual} != expected {expected}"),
            Self::RowLimitExceeded { rows, limit } => {
                write!(formatter, "rows {rows} exceed limit {limit}")
            }
            Self::FeatureLimitExceeded { features, limit } => {
                write!(formatter, "features {features} exceed limit {limit}")
            }
            Self::InvalidConfig { field } => write!(formatter, "invalid config field {field}"),
            Self::NonFiniteTrainingValue { row } => {
                write!(formatter, "row {row} contains a non-finite value")
            }
            Self::TargetEnvelopeExceeded { row } => {
                write!(formatter, "row {row} target exceeds the profile envelope")
            }
            Self::SizeOverflow => formatter.write_str("size arithmetic overflowed"),
            Self::AllocationFailed => formatter.write_str("allocation failed"),
            Self::NodeLimitExceeded {
                member,
                nodes,
                limit,
            } => write!(
                formatter,
                "member {member} nodes {nodes} exceed limit {limit}"
            ),
            Self::ForestNodeLimitExceeded { nodes, limit } => {
                write!(formatter, "forest nodes {nodes} exceed limit {limit}")
            }
            Self::RetainedBytesExceeded { requested, limit } => {
                write!(formatter, "retained bytes {requested} exceed limit {limit}")
            }
            Self::FitBudgetExhausted {
                member,
                path,
                required,
                remaining,
            } => write!(
                formatter,
                "fit budget exhausted at member {member} path {path}: required {required}, remaining {remaining}"
            ),
            Self::LogicalDrawBudgetExhausted { member, path } => write!(
                formatter,
                "logical draw budget exhausted at member {member} path {path}"
            ),
            Self::RawDrawBudgetExhausted { member, path } => write!(
                formatter,
                "raw draw budget exhausted at member {member} path {path}"
            ),
            Self::DrawRejectionCapExceeded { member, path } => write!(
                formatter,
                "draw rejection cap exceeded at member {member} path {path}"
            ),
            Self::ExactScoreRangeExceeded { member, path } => write!(
                formatter,
                "exact score range exceeded at member {member} path {path}"
            ),
            Self::ExactScratchOverflow { member, path } => write!(
                formatter,
                "exact scratch overflow at member {member} path {path}"
            ),
            Self::ExactDivisorOverflow { member, path } => write!(
                formatter,
                "exact divisor overflow at member {member} path {path}"
            ),
            Self::Model(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for ExtraTreesFitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Model(source) => Some(source),
            _ => None,
        }
    }
}

/// Checked Profile B conversion failure.
#[derive(Debug, Clone, PartialEq)]
pub enum ExtraTreesConversionError {
    /// A member failed checked narrowing.
    MemberConversion {
        member: usize,
        source: TreeServingConversionError,
    },
    /// A fallible allocation failed.
    AllocationFailed,
    /// The converted forest would exceed the retained-byte ceiling.
    RetainedBytesExceeded { requested: usize, limit: usize },
    /// The converted forest failed structural admission.
    Model(ExtraTreesModelError),
}

impl fmt::Display for ExtraTreesConversionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MemberConversion { member, source } => {
                write!(formatter, "member {member} conversion failed: {source}")
            }
            Self::AllocationFailed => formatter.write_str("allocation failed"),
            Self::RetainedBytesExceeded { requested, limit } => {
                write!(formatter, "retained bytes {requested} exceed limit {limit}")
            }
            Self::Model(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for ExtraTreesConversionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::MemberConversion { source, .. } => Some(source),
            Self::Model(source) => Some(source),
            _ => None,
        }
    }
}

/// Model structural-admission failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExtraTreesModelError {
    /// The forest has no members.
    EmptyForest,
    /// The forest exceeds the hard member cap.
    MemberLimitExceeded { members: usize, limit: usize },
    /// The forest feature dimension is zero.
    ZeroDimension,
    /// A member failed the tree topology contract.
    Member {
        member: usize,
        source: DecisionTreeError,
    },
    /// A member has a different feature dimension.
    DimensionMismatch {
        member: usize,
        expected: usize,
        actual: usize,
    },
    /// Retained-byte accounting overflowed.
    RetainedBytesOverflow,
    /// The stored retained-byte total does not match the actual graph.
    RetainedBytesMismatch { expected: usize, actual: usize },
}

impl fmt::Display for ExtraTreesModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyForest => formatter.write_str("extra trees forest is empty"),
            Self::MemberLimitExceeded { members, limit } => {
                write!(
                    formatter,
                    "extra trees members {members} exceed limit {limit}"
                )
            }
            Self::ZeroDimension => formatter.write_str("extra trees feature dimension is zero"),
            Self::Member { member, source } => {
                write!(formatter, "member {member} topology failed: {source}")
            }
            Self::DimensionMismatch {
                member,
                expected,
                actual,
            } => write!(
                formatter,
                "member {member} dimension {actual} != expected {expected}"
            ),
            Self::RetainedBytesOverflow => {
                formatter.write_str("retained-byte accounting overflowed")
            }
            Self::RetainedBytesMismatch { expected, actual } => {
                write!(formatter, "retained bytes {actual} != expected {expected}")
            }
        }
    }
}

impl std::error::Error for ExtraTreesModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Member { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Per-row serving validation cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtraTreesRowError {
    DimensionMismatch,
    NonFiniteInput,
}

/// Member serving failure cause.
#[derive(Debug, Clone, PartialEq)]
pub enum ExtraTreesMemberCause {
    Predictor(DecisionTreeError),
    NonFiniteOutput,
}

/// Ordered, all-or-nothing serving failure.
#[derive(Debug, Clone, PartialEq)]
pub enum ExtraTreesPredictError {
    /// The request exceeds the caller or model batch cap.
    BatchTooLarge {
        requested: usize,
        limit: usize,
        evaluated_rows: usize,
    },
    /// Row validation failed before member evaluation.
    RowValidation {
        row_index: usize,
        cause: ExtraTreesRowError,
        evaluated_rows: usize,
    },
    /// A member failed or returned a non-finite value.
    MemberPredict {
        row_index: usize,
        member: usize,
        cause: ExtraTreesMemberCause,
        evaluated_rows: usize,
    },
    /// Forest aggregation failed.
    Aggregation {
        row_index: usize,
        cause: MeanError,
        evaluated_rows: usize,
    },
    /// Output reservation failed.
    AllocationFailed {
        requested: usize,
        evaluated_rows: usize,
    },
}

impl fmt::Display for ExtraTreesPredictError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BatchTooLarge {
                requested, limit, ..
            } => write!(formatter, "batch size {requested} exceeds limit {limit}"),
            Self::RowValidation { row_index, .. } => {
                write!(formatter, "row {row_index} validation failed")
            }
            Self::MemberPredict {
                row_index, member, ..
            } => write!(formatter, "member {member} failed at row {row_index}"),
            Self::Aggregation { row_index, .. } => {
                write!(formatter, "mean aggregation failed at row {row_index}")
            }
            Self::AllocationFailed { requested, .. } => {
                write!(formatter, "output allocation failed for {requested} rows")
            }
        }
    }
}

impl std::error::Error for ExtraTreesPredictError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::MemberPredict {
                cause: ExtraTreesMemberCause::Predictor(source),
                ..
            } => Some(source),
            Self::Aggregation { cause, .. } => Some(cause),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn et_public_error_mapping() {
        for (error, needle) in [
            (
                ExtraTreesFitError::ExactScoreRangeExceeded { member: 1, path: 2 },
                "exact score range exceeded",
            ),
            (
                ExtraTreesFitError::ExactScratchOverflow { member: 1, path: 2 },
                "exact scratch overflow",
            ),
            (
                ExtraTreesFitError::ExactDivisorOverflow { member: 1, path: 2 },
                "exact divisor overflow",
            ),
        ] {
            assert!(error.to_string().contains(needle), "display {error}");
            assert!(std::error::Error::source(&error).is_none());
        }
    }
}
