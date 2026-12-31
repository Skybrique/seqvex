//! Frozen binary-classification failure identities for gradient boosting.
//!
//! CG03 defines the complete approved classifier error vocabulary, its
//! progress wrappers, aliases and readable `Display`/`Error` behavior. No
//! classifier algorithm consumes these identities yet; later approved
//! packages add consumers and the parent-level public re-exports.

use std::fmt;

use crate::models::trees::decision_tree::DecisionTreeError;

use super::super::error::{ArtifactField, ConversionField, ServingField, ServingProfile};

/// Gradient-boosting binary-classification failure.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum GradientBoostingClassifierError {
    /// Number of feature rows differs from the number of labels.
    RowLabelMismatch {
        /// Feature row count.
        features: usize,
        /// Label count.
        labels: usize,
    },
    /// No eligible training rows were supplied.
    EmptyTrainingRows,
    /// The feature matrix has no rows from which to read a width.
    EmptyFeatures,
    /// Feature width is zero.
    ZeroFeatures,
    /// Feature width exceeds the configured limit.
    FeatureCapExceeded {
        /// Requested width.
        features: usize,
        /// Limit.
        limit: usize,
    },
    /// Eligible row count exceeds the configured limit.
    RowCapExceeded {
        /// Requested rows.
        rows: usize,
        /// Limit.
        limit: usize,
    },
    /// An eligible index is out of range.
    EligibleIndexOutOfRange {
        /// Original eligible position.
        position: usize,
        /// Requested row.
        row: usize,
        /// Available rows.
        len: usize,
    },
    /// A selected row has a different width.
    RaggedFeatures {
        /// Original eligible position.
        position: usize,
        /// Source row.
        row: usize,
        /// Expected width.
        expected: usize,
        /// Actual width.
        actual: usize,
    },
    /// An eligible row repeats.
    DuplicateEligibleRow {
        /// Duplicated source row.
        row: usize,
        /// First original position.
        first_position: usize,
        /// Duplicate original position.
        duplicate_position: usize,
    },
    /// A selected feature value is not finite.
    NonFiniteTrainingValue {
        /// Source row.
        row: usize,
        /// Feature index.
        feature: usize,
    },
    /// A selected label is not a hard binary label (`0` or `1`).
    InvalidLabel {
        /// Source row.
        row: usize,
        /// Observed label value.
        value: u8,
    },
    /// Selected labels contain only one class.
    SingleClassTraining {
        /// The only present class.
        present_class: u8,
        /// Selected row count.
        rows: usize,
    },
    /// A configured capacity limit was exceeded.
    Capacity {
        /// Limit.
        limit: usize,
    },
    /// An allocation reservation failed.
    AllocationFailed,
    /// A specification or limits field is invalid.
    InvalidSpec {
        /// Field name.
        field: &'static str,
    },
    /// A scheduled work debit cannot be met.
    WorkBudgetExceeded {
        /// Phase name.
        phase: &'static str,
        /// Required units.
        required: u64,
        /// Remaining units.
        remaining: u64,
    },
    /// A numeric operation overflowed, produced a non-finite
    /// result, or exceeded its supported numerical range.
    NumericOverflow {
        /// Phase name.
        phase: &'static str,
    },
    /// An applicable denominator is not finite and positive.
    UnsafeDenominator {
        /// Phase name.
        phase: &'static str,
    },
    /// A nonzero gradient rounded to a zero leaf weight.
    LeafWeightUnderflow {
        /// Leaf row count.
        rows: usize,
    },
    /// A nonzero leaf weight rounded to a zero delta.
    ShrinkageUnderflow {
        /// Leaf row count.
        rows: usize,
    },
    /// A private observer interrupted the fit after candidate scores were written.
    Interrupted {
        /// Phase name.
        phase: &'static str,
    },
    /// Prediction input has the wrong dimension.
    DimensionMismatch {
        /// Expected dimension.
        expected: usize,
        /// Actual dimension.
        actual: usize,
    },
    /// Prediction input is not finite.
    NonFiniteInput {
        /// Row index.
        row: usize,
    },
    /// A prediction intermediate is not finite.
    NonFiniteOutput {
        /// Round index.
        round: usize,
    },
    /// A finite value exceeds the profile serving envelope.
    ServingEnvelopeExceeded {
        /// Profile.
        profile: ServingProfile,
        /// Field.
        field: ServingField,
        /// Zero-based boosting round; zero for the initial score.
        round: usize,
        /// Offending value.
        value: f64,
    },
    /// A stored tree violates the traversal contract.
    MalformedTraversal,
    /// A classification threshold is not finite or is outside `[0, 1]`.
    InvalidThreshold {
        /// Offending threshold value.
        value: f64,
    },
    /// A grouped request exceeds the effective cap.
    BatchTooLarge {
        /// Requested rows.
        requested: usize,
        /// Effective cap.
        limit: usize,
        /// Fully evaluated rows.
        evaluated_rows: usize,
    },
    /// A conversion source value is not finite.
    ConversionSourceNonFinite {
        /// Zero-based boosting round; zero for the initial score.
        round: usize,
        /// Source node index; `None` for the initial score.
        node: Option<usize>,
        /// Failing field.
        field: ConversionField,
    },
    /// A conversion source value overflows `f32`.
    ConversionOverflow {
        /// Zero-based boosting round; zero for the initial score.
        round: usize,
        /// Source node index; `None` for the initial score.
        node: Option<usize>,
        /// Failing field.
        field: ConversionField,
    },
    /// A nonzero conversion source value narrows to zero under `Reject`.
    ConversionUnderflow {
        /// Zero-based boosting round; zero for the initial score.
        round: usize,
        /// Source node index; `None` for the initial score.
        node: Option<usize>,
        /// Failing field.
        field: ConversionField,
    },
    /// The encoded artifact exceeds its byte limit.
    EncodedCapExceeded {
        /// Bytes required.
        bytes: usize,
        /// Limit.
        limit: usize,
    },
    /// The model exceeds its applicable retained-byte limit.
    RetainedCapExceeded {
        /// Bytes required.
        bytes: usize,
        /// Limit.
        limit: usize,
    },
    /// Temporary decoder storage exceeds its limit.
    DecoderScratchExceeded {
        /// Bytes required.
        bytes: usize,
        /// Limit.
        limit: usize,
    },
    /// The artifact version is unsupported.
    UnsupportedVersion {
        /// Found version.
        found: u16,
        /// Supported version.
        supported: u16,
    },
    /// The stored artifact checksum does not match.
    ChecksumMismatch,
    /// Bytes remain after a complete artifact.
    TrailingBytes {
        /// Count.
        count: usize,
    },
    /// The artifact magic is not `SXCB`.
    InvalidArtifactMagic,
    /// The artifact objective is not binary classification.
    ArtifactObjectiveMismatch {
        /// Stored objective byte.
        found: u8,
    },
    /// The artifact profile does not match the requested importer.
    ArtifactProfileMismatch {
        /// Requested profile.
        expected: ServingProfile,
        /// Stored profile byte.
        found: u8,
    },
    /// The importer cannot be asked for this profile.
    ArtifactExpectedProfile {
        /// Requested profile.
        expected: ServingProfile,
    },
    /// The artifact flags are not zero.
    ArtifactFlags {
        /// Stored flags.
        flags: u8,
    },
    /// An artifact count is outside its accepted range.
    ArtifactCount {
        /// Field name.
        field: &'static str,
        /// Stored value.
        value: usize,
        /// Limit.
        limit: usize,
    },
    /// The artifact ended before a required field was read.
    ArtifactTruncated {
        /// Bytes required for the field.
        needed: usize,
        /// Bytes remaining.
        available: usize,
    },
    /// A stored node tag is neither split (`0`) nor leaf (`1`).
    ArtifactNodeTag {
        /// Zero-based round.
        round: usize,
        /// Zero-based node index within the round.
        node: usize,
        /// Stored tag.
        tag: u8,
    },
    /// A stored `F0`, leaf delta, or threshold is not finite.
    ArtifactNonFinite {
        /// Zero-based round; zero for the initial score.
        round: usize,
        /// Zero-based node index; `None` for the initial score.
        node: Option<usize>,
        /// Failing field.
        field: ArtifactField,
    },
    /// A stored tree exceeds the depth limit.
    ArtifactDepthExceeded {
        /// Observed depth.
        depth: usize,
        /// Limit.
        limit: usize,
    },
    /// A stored tree exceeds the leaf limit.
    ArtifactLeafCapExceeded {
        /// Observed leaves.
        leaves: usize,
        /// Limit.
        limit: usize,
    },
    /// A stored tree is malformed.
    InvalidTopology,
    /// The existing tree error contract rejected a fitted tree.
    TreeTopology(DecisionTreeError),
}

/// Prediction failure alias.
pub type GradientBoostingClassifierPredictError = GradientBoostingClassifierError;
/// Conversion failure alias.
pub type GradientBoostingClassifierConversionError = GradientBoostingClassifierError;
/// Artifact failure alias.
pub type GradientBoostingClassifierArtifactError = GradientBoostingClassifierError;

/// Classifier fit failure with round and completed-prefix context.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoostingClassifierFitError {
    /// One-based round that failed; zero for failures before the first round.
    pub round: usize,
    /// Rounds fully committed before the failure.
    pub completed_rounds: usize,
    /// Underlying cause.
    pub cause: GradientBoostingClassifierError,
}

/// Grouped classifier prediction failure with row-order progress.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoostingClassifierBatchPredictError {
    /// Rows successfully evaluated before the failure.
    pub evaluated_rows: usize,
    /// Zero-based first failing row; `None` when the failure precedes row evaluation.
    pub row: Option<usize>,
    /// First failure cause.
    pub cause: GradientBoostingClassifierError,
}

impl fmt::Display for GradientBoostingClassifierError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RowLabelMismatch { features, labels } => write!(
                formatter,
                "feature/label length mismatch: {features} features, {labels} labels"
            ),
            Self::EmptyTrainingRows => formatter.write_str("no eligible training rows"),
            Self::EmptyFeatures => formatter.write_str("feature matrix has no rows"),
            Self::ZeroFeatures => formatter.write_str("feature width must be positive"),
            Self::FeatureCapExceeded { features, limit } => {
                write!(formatter, "features {features} exceed limit {limit}")
            }
            Self::RowCapExceeded { rows, limit } => {
                write!(formatter, "eligible rows {rows} exceed limit {limit}")
            }
            Self::EligibleIndexOutOfRange { position, row, len } => write!(
                formatter,
                "eligible position {position} row {row} is outside {len} rows"
            ),
            Self::RaggedFeatures {
                position,
                row,
                expected,
                actual,
            } => write!(
                formatter,
                "eligible position {position} row {row} has width {actual}, expected {expected}"
            ),
            Self::DuplicateEligibleRow {
                row,
                first_position,
                duplicate_position,
            } => write!(
                formatter,
                "duplicate eligible row {row} at positions {first_position} and {duplicate_position}"
            ),
            Self::NonFiniteTrainingValue { row, feature } => {
                write!(
                    formatter,
                    "non-finite training feature at row {row} feature {feature}"
                )
            }
            Self::InvalidLabel { row, value } => write!(
                formatter,
                "invalid classification label {value} at row {row} (expected 0 or 1)"
            ),
            Self::SingleClassTraining {
                present_class,
                rows,
            } => write!(
                formatter,
                "single-class training: only class {present_class} present in {rows} rows"
            ),
            Self::Capacity { limit } => write!(formatter, "capacity limit {limit} exceeded"),
            Self::AllocationFailed => formatter.write_str("allocation failed"),
            Self::InvalidSpec { field } => {
                write!(
                    formatter,
                    "invalid gradient-boosting classifier spec: {field}"
                )
            }
            Self::WorkBudgetExceeded {
                phase,
                required,
                remaining,
            } => write!(
                formatter,
                "work budget exceeded in {phase}: required {required}, remaining {remaining}"
            ),
            Self::NumericOverflow { phase } => {
                write!(formatter, "numeric overflow or range violation in {phase}")
            }
            Self::UnsafeDenominator { phase } => write!(formatter, "unsafe denominator in {phase}"),
            Self::LeafWeightUnderflow { rows } => {
                write!(formatter, "leaf weight underflow at a leaf of {rows} rows")
            }
            Self::ShrinkageUnderflow { rows } => {
                write!(formatter, "shrinkage underflow at a leaf of {rows} rows")
            }
            Self::Interrupted { phase } => write!(formatter, "fit interrupted in {phase}"),
            Self::DimensionMismatch { expected, actual } => {
                write!(
                    formatter,
                    "dimension mismatch: expected {expected}, got {actual}"
                )
            }
            Self::NonFiniteInput { row } => {
                write!(formatter, "non-finite prediction input at row {row}")
            }
            Self::NonFiniteOutput { round } => {
                write!(formatter, "non-finite prediction output at round {round}")
            }
            Self::ServingEnvelopeExceeded {
                profile,
                field,
                round,
                value,
            } => write!(
                formatter,
                "serving envelope exceeded for {profile:?} {field:?} at round {round}: {value}"
            ),
            Self::MalformedTraversal => formatter.write_str("malformed tree traversal"),
            Self::InvalidThreshold { value } => {
                write!(formatter, "invalid classification threshold {value}")
            }
            Self::BatchTooLarge {
                requested,
                limit,
                evaluated_rows,
            } => write!(
                formatter,
                "batch of {requested} exceeds cap {limit} after {evaluated_rows} rows"
            ),
            Self::ConversionSourceNonFinite { round, node, field } => {
                write_conversion_failure(formatter, "non-finite source", *round, *node, *field)
            }
            Self::ConversionOverflow { round, node, field } => {
                write_conversion_failure(formatter, "overflow", *round, *node, *field)
            }
            Self::ConversionUnderflow { round, node, field } => {
                write_conversion_failure(formatter, "underflow", *round, *node, *field)
            }
            Self::EncodedCapExceeded { bytes, limit } => {
                write!(formatter, "encoded bytes {bytes} exceed limit {limit}")
            }
            Self::RetainedCapExceeded { bytes, limit } => {
                write!(formatter, "retained bytes {bytes} exceed limit {limit}")
            }
            Self::DecoderScratchExceeded { bytes, limit } => {
                write!(formatter, "decoder scratch {bytes} exceeds limit {limit}")
            }
            Self::UnsupportedVersion { found, supported } => write!(
                formatter,
                "unsupported artifact version {found}; supported {supported}"
            ),
            Self::ChecksumMismatch => formatter.write_str("artifact checksum mismatch"),
            Self::TrailingBytes { count } => {
                write!(formatter, "artifact has {count} trailing bytes")
            }
            Self::InvalidArtifactMagic => formatter.write_str("artifact magic is not SXCB"),
            Self::ArtifactObjectiveMismatch { found } => write!(
                formatter,
                "artifact objective {found} is not binary classification"
            ),
            Self::ArtifactProfileMismatch { expected, found } => write!(
                formatter,
                "artifact profile {found} does not match expected {expected:?}"
            ),
            Self::ArtifactExpectedProfile { expected } => {
                write!(formatter, "importer does not accept profile {expected:?}")
            }
            Self::ArtifactFlags { flags } => {
                write!(formatter, "artifact flags must be zero, got {flags}")
            }
            Self::ArtifactCount {
                field,
                value,
                limit,
            } => write!(
                formatter,
                "artifact field {field} value {value} is outside limit {limit}"
            ),
            Self::ArtifactTruncated { needed, available } => write!(
                formatter,
                "artifact truncated: need {needed} bytes, {available} available"
            ),
            Self::ArtifactNodeTag { round, node, tag } => write!(
                formatter,
                "artifact round {round} node {node} has invalid tag {tag}"
            ),
            Self::ArtifactNonFinite { round, node, field } => match node {
                Some(node) => write!(
                    formatter,
                    "artifact round {round} node {node} has non-finite {field:?}"
                ),
                None => write!(
                    formatter,
                    "artifact round {round} initial score is non-finite"
                ),
            },
            Self::ArtifactDepthExceeded { depth, limit } => {
                write!(
                    formatter,
                    "artifact tree depth {depth} exceeds limit {limit}"
                )
            }
            Self::ArtifactLeafCapExceeded { leaves, limit } => {
                write!(
                    formatter,
                    "artifact tree leaves {leaves} exceed limit {limit}"
                )
            }
            Self::InvalidTopology => formatter.write_str("invalid tree topology"),
            Self::TreeTopology(source) => write!(formatter, "invalid fitted tree: {source}"),
        }
    }
}

fn write_conversion_failure(
    formatter: &mut fmt::Formatter<'_>,
    kind: &str,
    round: usize,
    node: Option<usize>,
    field: ConversionField,
) -> fmt::Result {
    match node {
        Some(node) => write!(
            formatter,
            "A-to-B conversion {kind} at round {round} node {node} ({field:?})"
        ),
        None => write!(formatter, "A-to-B conversion {kind} at the initial score"),
    }
}

impl std::error::Error for GradientBoostingClassifierError {}

impl fmt::Display for GradientBoostingClassifierFitError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.round == 0 {
            write!(
                formatter,
                "gradient boosting classification failed before round 1 with {} completed rounds: {}",
                self.completed_rounds, self.cause
            )
        } else {
            write!(
                formatter,
                "gradient boosting classification failed at round {} after {} completed rounds: {}",
                self.round, self.completed_rounds, self.cause
            )
        }
    }
}

impl std::error::Error for GradientBoostingClassifierFitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.cause)
    }
}

impl fmt::Display for GradientBoostingClassifierBatchPredictError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.row {
            Some(row) => write!(
                formatter,
                "classification prediction failed at row {row} after {} evaluated rows: {}",
                self.evaluated_rows, self.cause
            ),
            None => write!(
                formatter,
                "classification prediction failed before any row after {} evaluated rows: {}",
                self.evaluated_rows, self.cause
            ),
        }
    }
}

impl std::error::Error for GradientBoostingClassifierBatchPredictError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.cause)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    use crate::models::trees::gradient_boosting::error::{
        ArtifactField, ConversionField, ServingField, ServingProfile,
    };

    #[test]
    fn aliases_are_type_identical_to_principal_error() {
        let predict: GradientBoostingClassifierPredictError =
            GradientBoostingClassifierError::AllocationFailed;
        let conversion: GradientBoostingClassifierConversionError = predict.clone();
        let artifact: GradientBoostingClassifierArtifactError = conversion.clone();
        let principal: GradientBoostingClassifierError = artifact;
        assert_eq!(principal, GradientBoostingClassifierError::AllocationFailed);
    }

    #[test]
    fn all_frozen_variants_render_exact_diagnostics() {
        let cases: Vec<(GradientBoostingClassifierError, &str)> = vec![
            (
                GradientBoostingClassifierError::RowLabelMismatch {
                    features: 4,
                    labels: 3,
                },
                "feature/label length mismatch: 4 features, 3 labels",
            ),
            (
                GradientBoostingClassifierError::EmptyTrainingRows,
                "no eligible training rows",
            ),
            (
                GradientBoostingClassifierError::EmptyFeatures,
                "feature matrix has no rows",
            ),
            (
                GradientBoostingClassifierError::ZeroFeatures,
                "feature width must be positive",
            ),
            (
                GradientBoostingClassifierError::FeatureCapExceeded {
                    features: 513,
                    limit: 512,
                },
                "features 513 exceed limit 512",
            ),
            (
                GradientBoostingClassifierError::RowCapExceeded { rows: 10, limit: 8 },
                "eligible rows 10 exceed limit 8",
            ),
            (
                GradientBoostingClassifierError::EligibleIndexOutOfRange {
                    position: 2,
                    row: 9,
                    len: 5,
                },
                "eligible position 2 row 9 is outside 5 rows",
            ),
            (
                GradientBoostingClassifierError::RaggedFeatures {
                    position: 3,
                    row: 4,
                    expected: 2,
                    actual: 3,
                },
                "eligible position 3 row 4 has width 3, expected 2",
            ),
            (
                GradientBoostingClassifierError::DuplicateEligibleRow {
                    row: 7,
                    first_position: 1,
                    duplicate_position: 4,
                },
                "duplicate eligible row 7 at positions 1 and 4",
            ),
            (
                GradientBoostingClassifierError::NonFiniteTrainingValue { row: 2, feature: 1 },
                "non-finite training feature at row 2 feature 1",
            ),
            (
                GradientBoostingClassifierError::InvalidLabel { row: 5, value: 2 },
                "invalid classification label 2 at row 5 (expected 0 or 1)",
            ),
            (
                GradientBoostingClassifierError::SingleClassTraining {
                    present_class: 1,
                    rows: 9,
                },
                "single-class training: only class 1 present in 9 rows",
            ),
            (
                GradientBoostingClassifierError::Capacity { limit: 1024 },
                "capacity limit 1024 exceeded",
            ),
            (
                GradientBoostingClassifierError::AllocationFailed,
                "allocation failed",
            ),
            (
                GradientBoostingClassifierError::InvalidSpec { field: "rounds" },
                "invalid gradient-boosting classifier spec: rounds",
            ),
            (
                GradientBoostingClassifierError::WorkBudgetExceeded {
                    phase: "static",
                    required: 120,
                    remaining: 100,
                },
                "work budget exceeded in static: required 120, remaining 100",
            ),
            (
                GradientBoostingClassifierError::NumericOverflow {
                    phase: "initial score",
                },
                "numeric overflow or range violation in initial score",
            ),
            (
                GradientBoostingClassifierError::UnsafeDenominator {
                    phase: "leaf denominator",
                },
                "unsafe denominator in leaf denominator",
            ),
            (
                GradientBoostingClassifierError::LeafWeightUnderflow { rows: 4 },
                "leaf weight underflow at a leaf of 4 rows",
            ),
            (
                GradientBoostingClassifierError::ShrinkageUnderflow { rows: 4 },
                "shrinkage underflow at a leaf of 4 rows",
            ),
            (
                GradientBoostingClassifierError::Interrupted {
                    phase: "candidate scores",
                },
                "fit interrupted in candidate scores",
            ),
            (
                GradientBoostingClassifierError::DimensionMismatch {
                    expected: 3,
                    actual: 2,
                },
                "dimension mismatch: expected 3, got 2",
            ),
            (
                GradientBoostingClassifierError::NonFiniteInput { row: 0 },
                "non-finite prediction input at row 0",
            ),
            (
                GradientBoostingClassifierError::NonFiniteOutput { round: 2 },
                "non-finite prediction output at round 2",
            ),
            (
                GradientBoostingClassifierError::ServingEnvelopeExceeded {
                    profile: ServingProfile::B,
                    field: ServingField::Prediction,
                    round: 2,
                    value: 2.5,
                },
                "serving envelope exceeded for B Prediction at round 2: 2.5",
            ),
            (
                GradientBoostingClassifierError::MalformedTraversal,
                "malformed tree traversal",
            ),
            (
                GradientBoostingClassifierError::InvalidThreshold { value: -0.25 },
                "invalid classification threshold -0.25",
            ),
            (
                GradientBoostingClassifierError::BatchTooLarge {
                    requested: 7,
                    limit: 4,
                    evaluated_rows: 0,
                },
                "batch of 7 exceeds cap 4 after 0 rows",
            ),
            (
                GradientBoostingClassifierError::ConversionSourceNonFinite {
                    round: 1,
                    node: Some(3),
                    field: ConversionField::Leaf,
                },
                "A-to-B conversion non-finite source at round 1 node 3 (Leaf)",
            ),
            (
                GradientBoostingClassifierError::ConversionOverflow {
                    round: 0,
                    node: None,
                    field: ConversionField::InitialScore,
                },
                "A-to-B conversion overflow at the initial score",
            ),
            (
                GradientBoostingClassifierError::ConversionUnderflow {
                    round: 2,
                    node: Some(0),
                    field: ConversionField::Threshold,
                },
                "A-to-B conversion underflow at round 2 node 0 (Threshold)",
            ),
            (
                GradientBoostingClassifierError::EncodedCapExceeded {
                    bytes: 70,
                    limit: 64,
                },
                "encoded bytes 70 exceed limit 64",
            ),
            (
                GradientBoostingClassifierError::RetainedCapExceeded {
                    bytes: 70,
                    limit: 64,
                },
                "retained bytes 70 exceed limit 64",
            ),
            (
                GradientBoostingClassifierError::DecoderScratchExceeded {
                    bytes: 140,
                    limit: 128,
                },
                "decoder scratch 140 exceeds limit 128",
            ),
            (
                GradientBoostingClassifierError::UnsupportedVersion {
                    found: 2,
                    supported: 1,
                },
                "unsupported artifact version 2; supported 1",
            ),
            (
                GradientBoostingClassifierError::ChecksumMismatch,
                "artifact checksum mismatch",
            ),
            (
                GradientBoostingClassifierError::TrailingBytes { count: 1 },
                "artifact has 1 trailing bytes",
            ),
            (
                GradientBoostingClassifierError::InvalidArtifactMagic,
                "artifact magic is not SXCB",
            ),
            (
                GradientBoostingClassifierError::ArtifactObjectiveMismatch { found: 0 },
                "artifact objective 0 is not binary classification",
            ),
            (
                GradientBoostingClassifierError::ArtifactProfileMismatch {
                    expected: ServingProfile::C,
                    found: 2,
                },
                "artifact profile 2 does not match expected C",
            ),
            (
                GradientBoostingClassifierError::ArtifactExpectedProfile {
                    expected: ServingProfile::A,
                },
                "importer does not accept profile A",
            ),
            (
                GradientBoostingClassifierError::ArtifactFlags { flags: 1 },
                "artifact flags must be zero, got 1",
            ),
            (
                GradientBoostingClassifierError::ArtifactCount {
                    field: "total_nodes",
                    value: 9,
                    limit: 8,
                },
                "artifact field total_nodes value 9 is outside limit 8",
            ),
            (
                GradientBoostingClassifierError::ArtifactTruncated {
                    needed: 32,
                    available: 8,
                },
                "artifact truncated: need 32 bytes, 8 available",
            ),
            (
                GradientBoostingClassifierError::ArtifactNodeTag {
                    round: 1,
                    node: 2,
                    tag: 9,
                },
                "artifact round 1 node 2 has invalid tag 9",
            ),
            (
                GradientBoostingClassifierError::ArtifactNonFinite {
                    round: 1,
                    node: Some(3),
                    field: ArtifactField::Leaf,
                },
                "artifact round 1 node 3 has non-finite Leaf",
            ),
            (
                GradientBoostingClassifierError::ArtifactNonFinite {
                    round: 0,
                    node: None,
                    field: ArtifactField::InitialScore,
                },
                "artifact round 0 initial score is non-finite",
            ),
            (
                GradientBoostingClassifierError::ArtifactDepthExceeded { depth: 5, limit: 4 },
                "artifact tree depth 5 exceeds limit 4",
            ),
            (
                GradientBoostingClassifierError::ArtifactLeafCapExceeded {
                    leaves: 9,
                    limit: 8,
                },
                "artifact tree leaves 9 exceed limit 8",
            ),
            (
                GradientBoostingClassifierError::InvalidTopology,
                "invalid tree topology",
            ),
            (
                GradientBoostingClassifierError::TreeTopology(DecisionTreeError::EmptyTree),
                "invalid fitted tree: decision tree has no nodes",
            ),
        ];

        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn classification_label_failures_are_distinct_from_training_rows() {
        let invalid = GradientBoostingClassifierError::InvalidLabel { row: 4, value: 255 };
        match invalid {
            GradientBoostingClassifierError::InvalidLabel { row, value } => {
                assert_eq!((row, value), (4, 255));
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        let single = GradientBoostingClassifierError::SingleClassTraining {
            present_class: 0,
            rows: 6,
        };
        match single {
            GradientBoostingClassifierError::SingleClassTraining {
                present_class,
                rows,
            } => assert_eq!((present_class, rows), (0, 6)),
            other => panic!("unexpected variant: {other:?}"),
        }

        let non_finite =
            GradientBoostingClassifierError::NonFiniteTrainingValue { row: 1, feature: 3 };
        match non_finite {
            GradientBoostingClassifierError::NonFiniteTrainingValue { row, feature } => {
                assert_eq!((row, feature), (1, 3));
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        assert_ne!(invalid.to_string(), single.to_string());
        assert!(!invalid.to_string().contains("target"));
        assert!(invalid.to_string().contains("label 255"));
        assert!(single.to_string().contains("single-class"));
    }

    #[test]
    fn resource_work_and_numerical_failures_remain_distinct() {
        let capacity = GradientBoostingClassifierError::Capacity { limit: 32 };
        let allocation = GradientBoostingClassifierError::AllocationFailed;
        let work = GradientBoostingClassifierError::WorkBudgetExceeded {
            phase: "partition",
            required: 30,
            remaining: 12,
        };
        let overflow = GradientBoostingClassifierError::NumericOverflow {
            phase: "parent gain term",
        };
        let unsafe_denominator = GradientBoostingClassifierError::UnsafeDenominator {
            phase: "right gain denominator",
        };
        let leaf = GradientBoostingClassifierError::LeafWeightUnderflow { rows: 2 };
        let shrink = GradientBoostingClassifierError::ShrinkageUnderflow { rows: 2 };
        let interrupted = GradientBoostingClassifierError::Interrupted {
            phase: "candidate scores",
        };

        let rendered = [
            capacity.to_string(),
            allocation.to_string(),
            work.to_string(),
            overflow.to_string(),
            unsafe_denominator.to_string(),
            leaf.to_string(),
            shrink.to_string(),
            interrupted.to_string(),
        ];
        for (i, left) in rendered.iter().enumerate() {
            for right in rendered.iter().skip(i + 1) {
                assert_ne!(left, right);
            }
        }
        assert_eq!(
            work.to_string(),
            "work budget exceeded in partition: required 30, remaining 12"
        );
        assert_eq!(
            overflow.to_string(),
            "numeric overflow or range violation in parent gain term"
        );
        assert_eq!(
            unsafe_denominator.to_string(),
            "unsafe denominator in right gain denominator"
        );
        assert_ne!(leaf.to_string(), shrink.to_string());
    }

    #[test]
    fn approved_numeric_work_and_denominator_phases_are_preserved() {
        let numeric_phases = [
            "workspace bytes",
            "static work charge",
            "initial score",
            "tree node capacity",
            "derivative charge",
            "derivative",
            "search reserve",
            "parent statistics",
            "parent gain term",
            "left gain term",
            "right gain term",
            "split gain",
            "partition charge",
            "leaf charge",
            "leaf statistics",
            "leaf weight",
            "shrinkage",
            "leaf delta envelope",
            "candidate score",
            "node count",
            "retained bytes",
            "work debit",
            "probability",
            "encoded bytes",
            "export node count",
            "export retained bytes",
            "export decoder scratch",
        ];
        for phase in numeric_phases {
            let error = GradientBoostingClassifierError::NumericOverflow { phase };
            match error {
                GradientBoostingClassifierError::NumericOverflow { phase: stored } => {
                    assert_eq!(stored, phase);
                }
                other => panic!("unexpected variant: {other:?}"),
            }
            assert!(error.to_string().contains(phase));
        }

        let work_phases = [
            "static",
            "derivatives",
            "search",
            "partition",
            "leaf",
            "flatten",
            "score",
        ];
        for phase in work_phases {
            let error = GradientBoostingClassifierError::WorkBudgetExceeded {
                phase,
                required: 11,
                remaining: 7,
            };
            match error {
                GradientBoostingClassifierError::WorkBudgetExceeded {
                    phase: stored,
                    required,
                    remaining,
                } => assert_eq!((stored, required, remaining), (phase, 11, 7)),
                other => panic!("unexpected variant: {other:?}"),
            }
            assert!(error.to_string().contains(phase));
        }

        let denominator_phases = [
            "parent gain denominator",
            "left gain denominator",
            "right gain denominator",
            "leaf denominator",
        ];
        for phase in denominator_phases {
            let error = GradientBoostingClassifierError::UnsafeDenominator { phase };
            match error {
                GradientBoostingClassifierError::UnsafeDenominator { phase: stored } => {
                    assert_eq!(stored, phase);
                }
                other => panic!("unexpected variant: {other:?}"),
            }
            assert!(error.to_string().contains(phase));
        }
    }

    #[test]
    fn invalid_spec_fields_are_preserved() {
        let fields = [
            "rounds",
            "max_depth",
            "max_leaves",
            "min_samples_leaf",
            "min_child_curvature",
            "lambda",
            "gamma",
            "learning_rate",
            "max_predictions",
            "limits.max_rows",
            "limits.max_features",
            "limits.max_total_nodes",
            "limits.max_retained_bytes",
            "limits.max_workspace_bytes",
            "limits.max_encoded_bytes",
            "limits.max_decoder_scratch_bytes",
        ];
        for field in fields {
            let error = GradientBoostingClassifierError::InvalidSpec { field };
            match error {
                GradientBoostingClassifierError::InvalidSpec { field: stored } => {
                    assert_eq!(stored, field);
                }
                other => panic!("unexpected variant: {other:?}"),
            }
            assert_eq!(
                error.to_string(),
                format!("invalid gradient-boosting classifier spec: {field}")
            );
        }
    }

    #[test]
    fn fit_progress_and_error_chaining_are_frozen() {
        let pre_round = GradientBoostingClassifierFitError {
            round: 0,
            completed_rounds: 0,
            cause: GradientBoostingClassifierError::AllocationFailed,
        };
        assert_eq!(
            pre_round.to_string(),
            "gradient boosting classification failed before round 1 with 0 completed rounds: allocation failed"
        );
        assert!(!pre_round.to_string().contains("at round 0"));
        assert_eq!(
            Error::source(&pre_round)
                .and_then(|source| source.downcast_ref::<GradientBoostingClassifierError>()),
            Some(&pre_round.cause)
        );

        let first_round = GradientBoostingClassifierFitError {
            round: 1,
            completed_rounds: 0,
            cause: GradientBoostingClassifierError::NumericOverflow {
                phase: "derivative",
            },
        };
        assert_eq!(
            first_round.to_string(),
            "gradient boosting classification failed at round 1 after 0 completed rounds: numeric overflow or range violation in derivative"
        );
        assert_eq!(
            Error::source(&first_round)
                .and_then(|source| source.downcast_ref::<GradientBoostingClassifierError>()),
            Some(&first_round.cause)
        );

        let later_round = GradientBoostingClassifierFitError {
            round: 2,
            completed_rounds: 1,
            cause: GradientBoostingClassifierError::InvalidLabel { row: 0, value: 7 },
        };
        assert_eq!(
            later_round.to_string(),
            "gradient boosting classification failed at round 2 after 1 completed rounds: invalid classification label 7 at row 0 (expected 0 or 1)"
        );
        assert_eq!(
            Error::source(&later_round)
                .and_then(|source| source.downcast_ref::<GradientBoostingClassifierError>()),
            Some(&later_round.cause)
        );
    }

    #[test]
    fn batch_progress_distinguishes_none_from_row_zero_and_chains_cause() {
        let before_rows = GradientBoostingClassifierBatchPredictError {
            evaluated_rows: 0,
            row: None,
            cause: GradientBoostingClassifierError::AllocationFailed,
        };
        assert_eq!(
            before_rows.to_string(),
            "classification prediction failed before any row after 0 evaluated rows: allocation failed"
        );
        assert_eq!(
            Error::source(&before_rows)
                .and_then(|source| source.downcast_ref::<GradientBoostingClassifierError>()),
            Some(&before_rows.cause)
        );

        let first_row = GradientBoostingClassifierBatchPredictError {
            evaluated_rows: 0,
            row: Some(0),
            cause: GradientBoostingClassifierError::NonFiniteInput { row: 0 },
        };
        assert_eq!(
            first_row.to_string(),
            "classification prediction failed at row 0 after 0 evaluated rows: non-finite prediction input at row 0"
        );
        assert_ne!(first_row.to_string(), before_rows.to_string());
        assert_eq!(first_row.row, Some(0));
        assert_eq!(before_rows.row, None);
        assert_eq!(
            Error::source(&first_row)
                .and_then(|source| source.downcast_ref::<GradientBoostingClassifierError>()),
            Some(&first_row.cause)
        );

        let later_row = GradientBoostingClassifierBatchPredictError {
            evaluated_rows: 3,
            row: Some(3),
            cause: GradientBoostingClassifierError::DimensionMismatch {
                expected: 4,
                actual: 2,
            },
        };
        assert_eq!(
            later_row.to_string(),
            "classification prediction failed at row 3 after 3 evaluated rows: dimension mismatch: expected 4, got 2"
        );
        assert_eq!(
            Error::source(&later_row)
                .and_then(|source| source.downcast_ref::<GradientBoostingClassifierError>()),
            Some(&later_row.cause)
        );

        let too_large = GradientBoostingClassifierBatchPredictError {
            evaluated_rows: 0,
            row: None,
            cause: GradientBoostingClassifierError::BatchTooLarge {
                requested: 7,
                limit: 4,
                evaluated_rows: 0,
            },
        };
        match &too_large.cause {
            GradientBoostingClassifierError::BatchTooLarge {
                requested,
                limit,
                evaluated_rows,
            } => assert_eq!((*requested, *limit, *evaluated_rows), (7, 4, 0)),
            other => panic!("unexpected variant: {other:?}"),
        }
        assert_eq!(
            too_large.to_string(),
            "classification prediction failed before any row after 0 evaluated rows: batch of 7 exceeds cap 4 after 0 rows"
        );
    }

    #[test]
    fn shared_value_enums_are_used_without_conversion() {
        for profile in [ServingProfile::A, ServingProfile::B, ServingProfile::C] {
            for field in [
                ServingField::InitialScore,
                ServingField::Leaf,
                ServingField::Prediction,
            ] {
                let error = GradientBoostingClassifierError::ServingEnvelopeExceeded {
                    profile,
                    field,
                    round: 1,
                    value: 2.0,
                };
                match error {
                    GradientBoostingClassifierError::ServingEnvelopeExceeded {
                        profile: stored_profile,
                        field: stored_field,
                        round,
                        value,
                    } => {
                        assert_eq!(stored_profile, profile);
                        assert_eq!(stored_field, field);
                        assert_eq!(round, 1);
                        assert_eq!(value, 2.0);
                    }
                    other => panic!("unexpected variant: {other:?}"),
                }
            }
        }

        for field in [
            ConversionField::InitialScore,
            ConversionField::Threshold,
            ConversionField::Leaf,
        ] {
            for node in [None, Some(2)] {
                let error = GradientBoostingClassifierError::ConversionOverflow {
                    round: 1,
                    node,
                    field,
                };
                match error {
                    GradientBoostingClassifierError::ConversionOverflow {
                        round,
                        node: stored_node,
                        field: stored_field,
                    } => {
                        assert_eq!(round, 1);
                        assert_eq!(stored_node, node);
                        assert_eq!(stored_field, field);
                    }
                    other => panic!("unexpected variant: {other:?}"),
                }
            }
        }

        for expected in [ServingProfile::A, ServingProfile::B, ServingProfile::C] {
            let mismatch =
                GradientBoostingClassifierError::ArtifactProfileMismatch { expected, found: 1 };
            match mismatch {
                GradientBoostingClassifierError::ArtifactProfileMismatch {
                    expected: stored_expected,
                    found,
                } => {
                    assert_eq!(stored_expected, expected);
                    assert_eq!(found, 1);
                }
                other => panic!("unexpected variant: {other:?}"),
            }
            let unsupported = GradientBoostingClassifierError::ArtifactExpectedProfile { expected };
            match unsupported {
                GradientBoostingClassifierError::ArtifactExpectedProfile {
                    expected: stored_expected,
                } => assert_eq!(stored_expected, expected),
                other => panic!("unexpected variant: {other:?}"),
            }
        }

        for field in [
            ArtifactField::InitialScore,
            ArtifactField::Leaf,
            ArtifactField::Threshold,
        ] {
            for node in [None, Some(4)] {
                let error = GradientBoostingClassifierError::ArtifactNonFinite {
                    round: 2,
                    node,
                    field,
                };
                match error {
                    GradientBoostingClassifierError::ArtifactNonFinite {
                        round,
                        node: stored_node,
                        field: stored_field,
                    } => {
                        assert_eq!(round, 2);
                        assert_eq!(stored_node, node);
                        assert_eq!(stored_field, field);
                    }
                    other => panic!("unexpected variant: {other:?}"),
                }
            }
        }
    }

    #[test]
    fn numerical_payload_bits_preserve_signed_zero_and_nonfinite() {
        fn threshold_bits(value: f64) -> u64 {
            match (GradientBoostingClassifierError::InvalidThreshold { value }) {
                GradientBoostingClassifierError::InvalidThreshold { value } => value.to_bits(),
                other => panic!("unexpected variant: {other:?}"),
            }
        }

        assert_eq!(threshold_bits(0.0), 0.0_f64.to_bits());
        assert_eq!(threshold_bits(1.0), 1.0_f64.to_bits());
        assert_eq!(threshold_bits(-0.0), (-0.0_f64).to_bits());
        assert_eq!(threshold_bits(f64::INFINITY), f64::INFINITY.to_bits());
        assert_eq!(
            threshold_bits(f64::NEG_INFINITY),
            f64::NEG_INFINITY.to_bits()
        );

        let nan_bits = 0x7ff8_0000_0000_1234_u64;
        let nan = f64::from_bits(nan_bits);
        assert!(nan.is_nan());
        match (GradientBoostingClassifierError::InvalidThreshold { value: nan }) {
            GradientBoostingClassifierError::InvalidThreshold { value } => {
                assert!(value.is_nan());
                assert_eq!(value.to_bits(), nan_bits);
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        let signed_zero = GradientBoostingClassifierError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::Prediction,
            round: 0,
            value: -0.0,
        };
        match signed_zero {
            GradientBoostingClassifierError::ServingEnvelopeExceeded { value, .. } => {
                assert_eq!(value.to_bits(), (-0.0_f64).to_bits());
            }
            other => panic!("unexpected variant: {other:?}"),
        }

        assert_eq!(
            GradientBoostingClassifierError::InvalidThreshold { value: -0.0 }.to_string(),
            "invalid classification threshold -0"
        );
        assert_eq!(
            GradientBoostingClassifierError::InvalidThreshold {
                value: f64::INFINITY
            }
            .to_string(),
            "invalid classification threshold inf"
        );
        assert_eq!(
            GradientBoostingClassifierError::InvalidThreshold { value: nan }.to_string(),
            "invalid classification threshold NaN"
        );
    }

    #[test]
    fn tree_topology_delegation_is_distinct_from_exact_text_check() {
        let source = DecisionTreeError::DimensionMismatch {
            expected: 3,
            actual: 1,
        };
        let error = GradientBoostingClassifierError::TreeTopology(source);
        // Delegation check: wrapper embeds the existing DecisionTreeError rendering.
        assert_eq!(error.to_string(), format!("invalid fitted tree: {source}"));
        // Independent exact-text check for a representative existing tree error.
        assert_eq!(
            GradientBoostingClassifierError::TreeTopology(DecisionTreeError::EmptyTree).to_string(),
            "invalid fitted tree: decision tree has no nodes"
        );
        // Existing regression convention: the principal error does not override source().
        assert!(Error::source(&error).is_none());
    }

    #[test]
    fn invalid_artifact_magic_identifies_sxcb() {
        let error = GradientBoostingClassifierError::InvalidArtifactMagic;
        assert_eq!(error.to_string(), "artifact magic is not SXCB");
        assert!(!error.to_string().contains("SXGB"));
    }
}
