//! Typed gradient-boosting failures.
//!
//! GB-1 defines one non-exhaustive error enum and public aliases for the
//! fit/predict/conversion/artifact surfaces. Later GB tasks add conversions or
//! artifact constructors without changing the aliases.

use std::fmt;

/// Precision profile used by serving-envelope failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServingProfile {
    /// Native `f64`.
    A,
    /// Checked `f64`-fit to `f32`-serving.
    B,
    /// Strict `f32`.
    C,
}

/// Field that exceeded a serving envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServingField {
    /// Initial score `F0`.
    InitialScore,
    /// Stored leaf delta.
    Leaf,
    /// Accumulated prediction.
    Prediction,
}

/// Field that failed checked A→B serving conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConversionField {
    /// Initial score `F0`.
    InitialScore,
    /// Split threshold (exempt from the score envelope).
    Threshold,
    /// Leaf delta.
    Leaf,
}

/// Stored artifact value that failed validity checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactField {
    /// Initial score `F0`.
    InitialScore,
    /// Leaf delta.
    Leaf,
    /// Split threshold.
    Threshold,
}

/// Gradient-boosting failure.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum GradientBoostingError {
    /// A specification field is invalid.
    InvalidSpec {
        /// Field name.
        field: &'static str,
    },
    /// No eligible training rows were supplied.
    EmptyTrainingRows,
    /// The feature matrix has no rows from which to read a width.
    EmptyFeatures,
    /// Feature and target lengths differ.
    RowTargetMismatch {
        /// Feature row count.
        features: usize,
        /// Target count.
        targets: usize,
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
    /// An eligible row repeats.
    DuplicateEligibleRow {
        /// Duplicated source row.
        row: usize,
        /// First original position.
        first_position: usize,
        /// Duplicate original position.
        duplicate_position: usize,
    },
    /// The eligible row count exceeds the configured limit.
    RowCapExceeded {
        /// Requested rows.
        rows: usize,
        /// Limit.
        limit: usize,
    },
    /// The feature width exceeds the configured limit.
    FeatureCapExceeded {
        /// Requested features.
        features: usize,
        /// Limit.
        limit: usize,
    },
    /// Feature width is zero.
    ZeroFeatures,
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
    /// A selected feature or target is not finite.
    NonFiniteTrainingValue {
        /// Source row.
        row: usize,
    },
    /// A target is outside the profile envelope.
    TargetEnvelopeExceeded {
        /// Source row.
        row: usize,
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
    /// A configured capacity limit was exceeded.
    Capacity {
        /// Limit.
        limit: usize,
    },
    /// An allocation reservation failed.
    AllocationFailed,
    /// A numeric intermediate is not finite.
    NumericOverflow {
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
    /// A stored tree violates the traversal contract.
    MalformedTraversal,
    /// A grouped request exceeds the effective cap.
    BatchTooLarge {
        /// Requested rows.
        requested: usize,
        /// Effective cap.
        limit: usize,
        /// Fully evaluated rows.
        evaluated_rows: usize,
    },
    /// The encoded artifact exceeds its byte limit.
    EncodedCapExceeded {
        /// Bytes required.
        bytes: usize,
        /// Limit.
        limit: usize,
    },
    /// The decoded model exceeds its retained-byte limit.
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
    /// The artifact magic is not `SXGB`.
    InvalidArtifactMagic,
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
    TreeTopology(crate::models::trees::decision_tree::DecisionTreeError),
    /// A private observer interrupted the fit after candidate scores were written.
    Interrupted {
        /// Phase name.
        phase: &'static str,
    },
}

/// Prediction failure alias.
pub type GradientBoostingPredictError = GradientBoostingError;
/// Conversion failure alias.
pub type GradientBoostingConversionError = GradientBoostingError;
/// Artifact failure alias.
pub type GradientBoostingArtifactError = GradientBoostingError;

/// Grouped prediction failure with row-order progress.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoostingBatchPredictError {
    /// Rows successfully evaluated before the failure.
    pub evaluated_rows: usize,
    /// Zero-based first failing row; `None` when the failure precedes row evaluation.
    pub row: Option<usize>,
    /// First failure cause.
    pub cause: GradientBoostingError,
}

impl fmt::Display for GradientBoostingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec { field } => {
                write!(formatter, "invalid gradient-boosting spec: {field}")
            }
            Self::EmptyTrainingRows => formatter.write_str("no eligible training rows"),
            Self::EmptyFeatures => formatter.write_str("feature matrix has no rows"),
            Self::RowTargetMismatch { features, targets } => write!(
                formatter,
                "feature/target length mismatch: {features} features, {targets} targets"
            ),
            Self::EligibleIndexOutOfRange { position, row, len } => write!(
                formatter,
                "eligible position {position} row {row} is outside {len} rows"
            ),
            Self::DuplicateEligibleRow {
                row,
                first_position,
                duplicate_position,
            } => write!(
                formatter,
                "duplicate eligible row {row} at positions {first_position} and {duplicate_position}"
            ),
            Self::RowCapExceeded { rows, limit } => {
                write!(formatter, "eligible rows {rows} exceed limit {limit}")
            }
            Self::FeatureCapExceeded { features, limit } => {
                write!(formatter, "features {features} exceed limit {limit}")
            }
            Self::ZeroFeatures => formatter.write_str("feature width must be positive"),
            Self::RaggedFeatures {
                position,
                row,
                expected,
                actual,
            } => write!(
                formatter,
                "eligible position {position} row {row} has width {actual}, expected {expected}"
            ),
            Self::NonFiniteTrainingValue { row } => {
                write!(formatter, "non-finite training value at row {row}")
            }
            Self::TargetEnvelopeExceeded { row } => {
                write!(formatter, "target envelope exceeded at row {row}")
            }
            Self::WorkBudgetExceeded {
                phase,
                required,
                remaining,
            } => write!(
                formatter,
                "work budget exceeded in {phase}: required {required}, remaining {remaining}"
            ),
            Self::Capacity { limit } => write!(formatter, "capacity limit {limit} exceeded"),
            Self::AllocationFailed => formatter.write_str("allocation failed"),
            Self::NumericOverflow { phase } => {
                write!(formatter, "non-finite numeric result in {phase}")
            }
            Self::LeafWeightUnderflow { rows } => {
                write!(formatter, "leaf weight underflow at a leaf of {rows} rows")
            }
            Self::ShrinkageUnderflow { rows } => {
                write!(formatter, "shrinkage underflow at a leaf of {rows} rows")
            }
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
            Self::ConversionSourceNonFinite { round, node, field } => {
                write_conversion_failure(formatter, "non-finite source", *round, *node, *field)
            }
            Self::ConversionOverflow { round, node, field } => {
                write_conversion_failure(formatter, "overflow", *round, *node, *field)
            }
            Self::ConversionUnderflow { round, node, field } => {
                write_conversion_failure(formatter, "underflow", *round, *node, *field)
            }
            Self::MalformedTraversal => formatter.write_str("malformed tree traversal"),
            Self::BatchTooLarge {
                requested,
                limit,
                evaluated_rows,
            } => write!(
                formatter,
                "batch of {requested} exceeds cap {limit} after {evaluated_rows} rows"
            ),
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
            Self::InvalidArtifactMagic => formatter.write_str("artifact magic is not SXGB"),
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
            Self::Interrupted { phase } => write!(formatter, "fit interrupted in {phase}"),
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

impl std::error::Error for GradientBoostingError {}

impl fmt::Display for GradientBoostingBatchPredictError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.row {
            Some(row) => write!(
                formatter,
                "prediction failed at row {row} after {} evaluated rows: {}",
                self.evaluated_rows, self.cause
            ),
            None => write!(
                formatter,
                "prediction failed before any row after {} evaluated rows: {}",
                self.evaluated_rows, self.cause
            ),
        }
    }
}

impl std::error::Error for GradientBoostingBatchPredictError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.cause)
    }
}

/// Fit failure with round and completed-prefix context.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoostingFitError {
    /// One-based round that failed.
    pub round: usize,
    /// Rounds fully prepared/committed before the failure.
    pub completed_rounds: usize,
    /// Underlying cause.
    pub cause: GradientBoostingError,
}

impl fmt::Display for GradientBoostingFitError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "gradient boosting failed at round {} after {} completed rounds: {}",
            self.round, self.completed_rounds, self.cause
        )
    }
}

impl std::error::Error for GradientBoostingFitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.cause)
    }
}
