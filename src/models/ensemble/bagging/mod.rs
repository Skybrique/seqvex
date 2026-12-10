//! Reusable regression bagging for Decision Tree and OLS.

use std::fmt;

use crate::foundation::numerical::{Vector, Vector64};
use crate::foundation::observation::Observation;
use crate::preprocessing::sampling::{
    SampleMethod, SampleUnit, SamplingError, SamplingMode, SamplingSpec, SequentialLimits,
    TrainingSample, sample_training, sample_training_sequential_f32,
    sample_training_sequential_wide,
};

mod decision_tree;
mod ols;

pub use crate::models::aggregate::MeanError;
pub use decision_tree::{DecisionTreeBag, DecisionTreeBag64, DecisionTreeBagError};
pub use ols::{OlsBag, OlsBag64, OlsBagError};

/// Domain separator for bagging member seeds.
pub const BAGGING_MEMBER_DOMAIN: u64 = 0x1060_0000_0000_0001;

const DEFAULT_MAX_MEMBERS: usize = 64;
const MAX_MEMBERS_CEILING: usize = u32::MAX as usize;
const DEFAULT_MAX_EXPANDED_ROWS: usize = 1_000_000;
const MAX_EXPANDED_ROWS_CEILING: usize = usize::MAX;
const DEFAULT_MAX_UNITS: usize = 65_536;
const MAX_UNITS_CEILING: usize = 1_048_576;
const DEFAULT_MAX_SUPPORT_SPANS: usize = 1_000_000;
const MAX_SUPPORT_SPANS_CEILING: usize = 16_777_216;
const DEFAULT_MAX_ENDPOINT_SCRATCH: usize = 16 * 1024 * 1024;
const MAX_ENDPOINT_SCRATCH_CEILING: usize = 256 * 1024 * 1024;
const DEFAULT_MAX_SEQUENTIAL_WORK: u64 = 1_000_000_000;
const MAX_SEQUENTIAL_WORK_CEILING: u64 = 1_000_000_000_000;
const DEFAULT_MAX_PREDICTIONS: usize = 65_536;
const MAX_PREDICTIONS_CEILING: usize = 1_048_576;
const DEFAULT_MAX_RETAINED_BYTES: usize = 64 * 1024 * 1024;
const MAX_RETAINED_BYTES_CEILING: usize = 1024 * 1024 * 1024;

/// Bag-level resource limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaggingLimits {
    pub max_members: usize,
    pub max_expanded_rows_per_member: usize,
    pub max_units: usize,
    pub max_support_spans: usize,
    pub max_endpoint_scratch_bytes: usize,
    pub max_total_sequential_work: u64,
    pub max_predictions: usize,
    pub max_retained_bytes: usize,
}

impl Default for BaggingLimits {
    fn default() -> Self {
        Self {
            max_members: DEFAULT_MAX_MEMBERS,
            max_expanded_rows_per_member: DEFAULT_MAX_EXPANDED_ROWS,
            max_units: DEFAULT_MAX_UNITS,
            max_support_spans: DEFAULT_MAX_SUPPORT_SPANS,
            max_endpoint_scratch_bytes: DEFAULT_MAX_ENDPOINT_SCRATCH,
            max_total_sequential_work: DEFAULT_MAX_SEQUENTIAL_WORK,
            max_predictions: DEFAULT_MAX_PREDICTIONS,
            max_retained_bytes: DEFAULT_MAX_RETAINED_BYTES,
        }
    }
}

impl BaggingLimits {
    /// Validates defaults/ceilings.
    pub fn validate(&self) -> Result<(), BaggingError> {
        self.check_nonzero("max_members", self.max_members, MAX_MEMBERS_CEILING)?;
        self.check_nonzero(
            "max_expanded_rows_per_member",
            self.max_expanded_rows_per_member,
            MAX_EXPANDED_ROWS_CEILING,
        )?;
        self.check_nonzero("max_units", self.max_units, MAX_UNITS_CEILING)?;
        self.check_nonzero(
            "max_support_spans",
            self.max_support_spans,
            MAX_SUPPORT_SPANS_CEILING,
        )?;
        self.check_nonzero(
            "max_endpoint_scratch_bytes",
            self.max_endpoint_scratch_bytes,
            MAX_ENDPOINT_SCRATCH_CEILING,
        )?;
        self.check_nonzero(
            "max_predictions",
            self.max_predictions,
            MAX_PREDICTIONS_CEILING,
        )?;
        self.check_nonzero(
            "max_retained_bytes",
            self.max_retained_bytes,
            MAX_RETAINED_BYTES_CEILING,
        )?;
        if self.max_total_sequential_work == 0
            || self.max_total_sequential_work > MAX_SEQUENTIAL_WORK_CEILING
        {
            return Err(BaggingError::InvalidLimits {
                field: "max_total_sequential_work",
                value: self.max_total_sequential_work as usize,
                limit: MAX_SEQUENTIAL_WORK_CEILING as usize,
            });
        }
        Ok(())
    }

    fn check_nonzero(
        &self,
        field: &'static str,
        value: usize,
        limit: usize,
    ) -> Result<(), BaggingError> {
        if value == 0 || value > limit {
            return Err(BaggingError::InvalidLimits {
                field,
                value,
                limit,
            });
        }
        Ok(())
    }
}

/// A bag fit request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaggingSpec {
    members: usize,
    mode: SamplingMode,
    sample_size: usize,
    base_seed: u64,
    fold_id: usize,
    support_cutoff: Option<i64>,
    limits: BaggingLimits,
}

impl BaggingSpec {
    /// Creates a spec; validation happens during fit.
    pub fn new(
        members: usize,
        mode: SamplingMode,
        sample_size: usize,
        base_seed: u64,
        fold_id: usize,
    ) -> Self {
        Self {
            members,
            mode,
            sample_size,
            base_seed,
            fold_id,
            support_cutoff: None,
            limits: BaggingLimits::default(),
        }
    }

    #[must_use]
    pub fn with_limits(mut self, limits: BaggingLimits) -> Self {
        self.limits = limits;
        self
    }

    #[must_use]
    pub fn with_support_cutoff(mut self, cutoff: Option<i64>) -> Self {
        self.support_cutoff = cutoff;
        self
    }

    pub fn members(&self) -> usize {
        self.members
    }

    pub fn mode(&self) -> SamplingMode {
        self.mode
    }

    pub fn sample_size(&self) -> usize {
        self.sample_size
    }

    pub fn limits(&self) -> &BaggingLimits {
        &self.limits
    }

    /// Derived member seed for replay/audit.
    pub fn member_seed(&self, member: usize) -> u64 {
        let packed = ((self.fold_id as u64) << 32) | member as u64;
        BAGGING_MEMBER_DOMAIN ^ self.base_seed ^ packed
    }
}

/// Shared bagging failure.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum BaggingError {
    InvalidLimits {
        field: &'static str,
        value: usize,
        limit: usize,
    },
    ZeroMembers,
    TooManyMembers {
        members: usize,
        limit: usize,
    },
    FoldIdTooLarge {
        fold_id: usize,
        limit: usize,
    },
    MemberIdTooLarge {
        member: usize,
        limit: usize,
    },
    UnsupportedMode {
        mode: SamplingMode,
    },
    MultipleSequences {
        first: u32,
        next: u32,
    },
    DataLengthMismatch {
        features: usize,
        targets: usize,
    },
    InvalidUnitRange {
        unit: usize,
        span: Option<usize>,
        start: usize,
        end: usize,
    },
    SourceRowOutOfRange {
        unit: usize,
        row: usize,
        len: usize,
    },
    SupportBeyondCutoff {
        unit: usize,
        span: usize,
        end: i64,
        cutoff: i64,
    },
    UnitLimitExceeded {
        units: usize,
        limit: usize,
    },
    SupportSpanLimitExceeded {
        spans: usize,
        limit: usize,
    },
    EndpointScratchExceeded {
        bytes: usize,
        limit: usize,
    },
    ExpandedRowsExceeded {
        rows: usize,
        limit: usize,
    },
    ExpandedRowsOverflow,
    TotalSequentialWorkExceeded {
        computed: u128,
        limit: u64,
    },
    Sampling(SamplingError),
    MemberDimensionMismatch {
        member: usize,
        expected: usize,
        actual: usize,
    },
    RetainedBytesExceeded {
        requested: usize,
        limit: usize,
    },
    RetainedBytesOverflow,
    /// A member-buffer reservation was refused by the allocator.
    AllocationFailed {
        buffer: &'static str,
        bytes: usize,
    },
    Mean(MeanError),
}

impl fmt::Display for BaggingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimits {
                field,
                value,
                limit,
            } => {
                write!(
                    formatter,
                    "invalid limit {field}={value}; supported (0, {limit}]"
                )
            }
            Self::ZeroMembers => formatter.write_str("bag requires at least one member"),
            Self::TooManyMembers { members, limit } => {
                write!(formatter, "member count {members} exceeds limit {limit}")
            }
            Self::FoldIdTooLarge { fold_id, limit } => {
                write!(formatter, "fold id {fold_id} exceeds {limit}")
            }
            Self::MemberIdTooLarge { member, limit } => {
                write!(formatter, "member id {member} exceeds {limit}")
            }
            Self::UnsupportedMode { mode } => {
                write!(
                    formatter,
                    "sampling mode {mode:?} is unsupported for this bag"
                )
            }
            Self::MultipleSequences { first, next } => {
                write!(
                    formatter,
                    "sequential sampling requires one sequence; saw {first} then {next}"
                )
            }
            Self::DataLengthMismatch { features, targets } => {
                write!(
                    formatter,
                    "feature rows {features} do not match targets {targets}"
                )
            }
            Self::InvalidUnitRange {
                unit,
                span,
                start,
                end,
            } => {
                write!(
                    formatter,
                    "unit {unit} span {span:?} has invalid range {start}..{end}"
                )
            }
            Self::SourceRowOutOfRange { unit, row, len } => {
                write!(
                    formatter,
                    "unit {unit} row {row} is out of range for {len} source rows"
                )
            }
            Self::SupportBeyondCutoff {
                unit,
                span,
                end,
                cutoff,
            } => {
                write!(
                    formatter,
                    "unit {unit} span {span} ends at {end}, beyond cutoff {cutoff}"
                )
            }
            Self::UnitLimitExceeded { units, limit } => {
                write!(formatter, "unit count {units} exceeds limit {limit}")
            }
            Self::SupportSpanLimitExceeded { spans, limit } => {
                write!(
                    formatter,
                    "support span count {spans} exceeds limit {limit}"
                )
            }
            Self::EndpointScratchExceeded { bytes, limit } => {
                write!(formatter, "endpoint scratch {bytes} exceeds limit {limit}")
            }
            Self::ExpandedRowsExceeded { rows, limit } => {
                write!(formatter, "expanded rows {rows} exceed limit {limit}")
            }
            Self::ExpandedRowsOverflow => formatter.write_str("expanded-row accounting overflowed"),
            Self::TotalSequentialWorkExceeded { computed, limit } => {
                write!(
                    formatter,
                    "sequential work {computed} exceeds limit {limit}"
                )
            }
            Self::Sampling(error) => write!(formatter, "sampling failed: {error}"),
            Self::MemberDimensionMismatch {
                member,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "member {member} dimension {actual} != {expected}"
                )
            }
            Self::RetainedBytesExceeded { requested, limit } => {
                write!(formatter, "retained bytes {requested} exceed limit {limit}")
            }
            Self::RetainedBytesOverflow => {
                formatter.write_str("retained-byte accounting overflowed")
            }
            Self::AllocationFailed { buffer, bytes } => {
                write!(formatter, "allocation of {bytes} bytes for {buffer} failed")
            }
            Self::Mean(error) => write!(formatter, "bag mean failed: {error}"),
        }
    }
}

impl std::error::Error for BaggingError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Sampling(error) => Some(error),
            Self::Mean(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SamplingError> for BaggingError {
    fn from(error: SamplingError) -> Self {
        Self::Sampling(error)
    }
}

impl From<MeanError> for BaggingError {
    fn from(error: MeanError) -> Self {
        Self::Mean(error)
    }
}

/// Prediction-side row validation cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowError {
    DimensionMismatch,
    NonFiniteInput,
}

/// Whether a member returned an error or a non-finite `Ok` value.
#[derive(Debug, Clone, PartialEq)]
pub enum MemberPredictCause<PE> {
    Predictor(PE),
    NonFiniteOutput,
}

/// Aggregation stage for batch publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggregationStage {
    Mean,
}

/// All-or-nothing prediction failure.
#[derive(Debug, Clone, PartialEq)]
pub enum PredictionError<PE> {
    BatchTooLarge {
        requested: usize,
        limit: usize,
        evaluated_rows: usize,
    },
    RowValidation {
        row_index: usize,
        cause: RowError,
        evaluated_rows: usize,
    },
    MemberPredict {
        row_index: usize,
        member_index: usize,
        cause: MemberPredictCause<PE>,
        evaluated_rows: usize,
    },
    Aggregation {
        row_index: usize,
        stage: AggregationStage,
        cause: MeanError,
        evaluated_rows: usize,
    },
}

impl<PE: fmt::Debug> fmt::Display for PredictionError<PE> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BatchTooLarge {
                requested, limit, ..
            } => {
                write!(formatter, "batch size {requested} exceeds limit {limit}")
            }
            Self::RowValidation { row_index, .. } => {
                write!(formatter, "row {row_index} validation failed")
            }
            Self::MemberPredict {
                row_index,
                member_index,
                ..
            } => {
                write!(formatter, "member {member_index} failed at row {row_index}")
            }
            Self::Aggregation { row_index, .. } => {
                write!(formatter, "mean aggregation failed at row {row_index}")
            }
        }
    }
}

impl<PE: std::error::Error + 'static> std::error::Error for PredictionError<PE> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::MemberPredict {
                cause: MemberPredictCause::Predictor(source),
                ..
            } => Some(source),
            Self::Aggregation { cause, .. } => Some(cause),
            Self::BatchTooLarge { .. }
            | Self::RowValidation { .. }
            | Self::MemberPredict {
                cause: MemberPredictCause::NonFiniteOutput,
                ..
            } => None,
        }
    }
}

pub(crate) fn checked_logical_bytes(
    element_count: usize,
    element_size: usize,
    scalar_bytes: usize,
) -> Option<usize> {
    element_count
        .checked_mul(element_size)?
        .checked_add(scalar_bytes)
}

pub(crate) fn add_retained(total: usize, member: usize) -> Option<usize> {
    total.checked_add(member)
}

fn mode_is_sequential(mode: SamplingMode) -> bool {
    matches!(
        mode,
        SamplingMode::Default | SamplingMode::Method(SampleMethod::SequentialBootstrap)
    )
}

fn unit_row_count(unit: &SampleUnit) -> Result<usize, BaggingError> {
    unit.rows.iter().try_fold(0usize, |total, range| {
        total
            .checked_add(range.end - range.start)
            .ok_or(BaggingError::ExpandedRowsOverflow)
    })
}

fn expanded_rows_bound(units: &[SampleUnit], spec: &BaggingSpec) -> Result<usize, BaggingError> {
    if matches!(spec.mode, SamplingMode::Disabled) {
        units.iter().try_fold(0usize, |total, unit| {
            total
                .checked_add(unit_row_count(unit)?)
                .ok_or(BaggingError::ExpandedRowsOverflow)
        })
    } else if spec.sample_size == 0 {
        Ok(0)
    } else {
        let widest = units.iter().try_fold(0usize, |widest, unit| {
            Ok::<usize, BaggingError>(widest.max(unit_row_count(unit)?))
        })?;
        spec.sample_size
            .checked_mul(widest)
            .ok_or(BaggingError::ExpandedRowsOverflow)
    }
}

fn check_seed_width(members: usize, fold_id: usize) -> Result<(), BaggingError> {
    if fold_id > u32::MAX as usize {
        return Err(BaggingError::FoldIdTooLarge {
            fold_id,
            limit: u32::MAX as usize,
        });
    }
    if members > u32::MAX as usize {
        return Err(BaggingError::MemberIdTooLarge {
            member: members,
            limit: u32::MAX as usize,
        });
    }
    Ok(())
}

fn validate_units(
    units: &[SampleUnit],
    features: usize,
    targets: usize,
    spec: &BaggingSpec,
    tree_profile: bool,
) -> Result<(), BaggingError> {
    spec.limits.validate()?;
    if spec.members == 0 {
        return Err(BaggingError::ZeroMembers);
    }
    if spec.members > spec.limits.max_members {
        return Err(BaggingError::TooManyMembers {
            members: spec.members,
            limit: spec.limits.max_members,
        });
    }
    check_seed_width(spec.members, spec.fold_id)?;
    if features != targets {
        return Err(BaggingError::DataLengthMismatch { features, targets });
    }
    match spec.mode {
        SamplingMode::Disabled => {}
        SamplingMode::Default | SamplingMode::Method(SampleMethod::SequentialBootstrap) => {
            if !tree_profile {
                return Err(BaggingError::UnsupportedMode { mode: spec.mode });
            }
        }
        SamplingMode::Method(SampleMethod::WithoutReplacement) => {}
        SamplingMode::Method(SampleMethod::WithReplacement) => {
            if !tree_profile {
                return Err(BaggingError::UnsupportedMode { mode: spec.mode });
            }
        }
    }

    let units_len = units.len();
    if units_len > spec.limits.max_units {
        return Err(BaggingError::UnitLimitExceeded {
            units: units_len,
            limit: spec.limits.max_units,
        });
    }
    let spans = units.iter().map(|unit| unit.outcomes.len()).sum::<usize>();
    if spans > spec.limits.max_support_spans {
        return Err(BaggingError::SupportSpanLimitExceeded {
            spans,
            limit: spec.limits.max_support_spans,
        });
    }
    let scratch = 64usize
        .checked_mul(spans)
        .and_then(|value| value.checked_add(64usize.checked_mul(units_len)?))
        .and_then(|value| value.checked_add(256))
        .ok_or(BaggingError::RetainedBytesOverflow)?;
    if scratch > spec.limits.max_endpoint_scratch_bytes {
        return Err(BaggingError::EndpointScratchExceeded {
            bytes: scratch,
            limit: spec.limits.max_endpoint_scratch_bytes,
        });
    }
    if mode_is_sequential(spec.mode) {
        let work = (spec.members as u128)
            .saturating_mul(spec.sample_size as u128)
            .saturating_mul(units_len as u128)
            .saturating_mul((2usize.saturating_mul(spans)) as u128);
        if work > spec.limits.max_total_sequential_work as u128 {
            return Err(BaggingError::TotalSequentialWorkExceeded {
                computed: work,
                limit: spec.limits.max_total_sequential_work,
            });
        }
    }

    for (unit_index, unit) in units.iter().enumerate() {
        if unit.rows.is_empty() {
            return Err(BaggingError::InvalidUnitRange {
                unit: unit_index,
                span: None,
                start: 0,
                end: 0,
            });
        }
        for (span_index, range) in unit.rows.iter().enumerate() {
            if range.start >= range.end {
                return Err(BaggingError::InvalidUnitRange {
                    unit: unit_index,
                    span: Some(span_index),
                    start: range.start,
                    end: range.end,
                });
            }
            if range.end > features {
                return Err(BaggingError::SourceRowOutOfRange {
                    unit: unit_index,
                    row: range.start.max(features),
                    len: features,
                });
            }
        }
        if let Some(cutoff) = spec.support_cutoff {
            for (span_index, outcome) in unit.outcomes.iter().enumerate() {
                if outcome.end > cutoff {
                    return Err(BaggingError::SupportBeyondCutoff {
                        unit: unit_index,
                        span: span_index,
                        end: outcome.end,
                        cutoff,
                    });
                }
            }
        }
        if mode_is_sequential(spec.mode) {
            if let Some(first) = units.first() {
                if unit.sequence != first.sequence {
                    return Err(BaggingError::MultipleSequences {
                        first: first.sequence,
                        next: unit.sequence,
                    });
                }
            }
        }
    }

    let expanded = expanded_rows_bound(units, spec)?;
    if expanded > spec.limits.max_expanded_rows_per_member {
        return Err(BaggingError::ExpandedRowsExceeded {
            rows: expanded,
            limit: spec.limits.max_expanded_rows_per_member,
        });
    }
    // Aggregate expanded rows are checked only for `usize` overflow; the
    // per-member budget is the sole expanded-row budget.
    spec.members
        .checked_mul(expanded)
        .ok_or(BaggingError::ExpandedRowsOverflow)?;
    Ok(())
}

fn sequential_limits(limits: &BaggingLimits) -> SequentialLimits {
    SequentialLimits {
        max_units: limits.max_units,
        max_support_spans: limits.max_support_spans,
        max_endpoint_scratch_bytes: limits.max_endpoint_scratch_bytes,
        max_expanded_rows: limits.max_expanded_rows_per_member,
        max_work_cells: limits.max_total_sequential_work,
    }
}

fn sample_member(
    units: &[SampleUnit],
    spec: &BaggingSpec,
    member: usize,
    strict_sequential: bool,
) -> Result<TrainingSample, BaggingError> {
    let sampling = SamplingSpec::new(spec.mode, spec.sample_size, spec.member_seed(member));
    if strict_sequential && mode_is_sequential(spec.mode) {
        let limits = sequential_limits(&spec.limits);
        let compact_max = 1u128 << 24;
        let max_unit_cover = units
            .iter()
            .map(|unit| {
                unit.outcomes
                    .iter()
                    .map(|outcome| (outcome.end - outcome.start) as u128)
                    .sum::<u128>()
            })
            .max()
            .unwrap_or(0);
        if spec.sample_size as u128 > compact_max || max_unit_cover > compact_max {
            sample_training_sequential_wide(units, sampling, &limits)
                .map_err(BaggingError::Sampling)
        } else {
            sample_training_sequential_f32(units, sampling, &limits).map_err(BaggingError::Sampling)
        }
    } else {
        sample_training(units, sampling).map_err(BaggingError::Sampling)
    }
}

fn row_is_finite_64(row: &Vector64) -> bool {
    row.as_slice().iter().all(|value| value.is_finite())
}

fn row_is_finite_32(row: &Vector) -> bool {
    row.as_slice().iter().all(|value| value.is_finite())
}

fn validate_row_64(row: &Vector64, expected: usize) -> Result<(), RowError> {
    if row.len() != expected {
        return Err(RowError::DimensionMismatch);
    }
    if !row_is_finite_64(row) {
        return Err(RowError::NonFiniteInput);
    }
    Ok(())
}

fn validate_row_32(row: &Vector, expected: usize) -> Result<(), RowError> {
    if row.len() != expected {
        return Err(RowError::DimensionMismatch);
    }
    if !row_is_finite_32(row) {
        return Err(RowError::NonFiniteInput);
    }
    Ok(())
}

fn retain_tree64(
    total: &mut usize,
    model: &crate::models::trees::decision_tree::DecisionTree64,
) -> Result<(), BaggingError> {
    let bytes = checked_logical_bytes(
        model.nodes().len(),
        std::mem::size_of::<crate::models::trees::decision_tree::DecisionTreeNode64>(),
        std::mem::size_of::<usize>(),
    )
    .ok_or(BaggingError::RetainedBytesOverflow)?;
    *total = add_retained(*total, bytes).ok_or(BaggingError::RetainedBytesOverflow)?;
    Ok(())
}

fn retain_tree32(
    total: &mut usize,
    model: &crate::models::trees::decision_tree::DecisionTree,
) -> Result<(), BaggingError> {
    let bytes = checked_logical_bytes(
        model.nodes().len(),
        std::mem::size_of::<crate::models::trees::decision_tree::DecisionTreeNode>(),
        std::mem::size_of::<usize>(),
    )
    .ok_or(BaggingError::RetainedBytesOverflow)?;
    *total = add_retained(*total, bytes).ok_or(BaggingError::RetainedBytesOverflow)?;
    Ok(())
}

fn retain_ols64(
    total: &mut usize,
    model: &crate::models::linear::ols::LinearRegression64,
) -> Result<(), BaggingError> {
    let bytes = checked_logical_bytes(
        model.weights().len(),
        std::mem::size_of::<f64>(),
        std::mem::size_of::<f64>(),
    )
    .ok_or(BaggingError::RetainedBytesOverflow)?;
    *total = add_retained(*total, bytes).ok_or(BaggingError::RetainedBytesOverflow)?;
    Ok(())
}

fn retain_ols32(
    total: &mut usize,
    model: &crate::models::linear::ols::LinearRegression,
) -> Result<(), BaggingError> {
    let bytes = checked_logical_bytes(
        model.weights().len(),
        std::mem::size_of::<f32>(),
        std::mem::size_of::<f32>(),
    )
    .ok_or(BaggingError::RetainedBytesOverflow)?;
    *total = add_retained(*total, bytes).ok_or(BaggingError::RetainedBytesOverflow)?;
    Ok(())
}

pub(crate) struct Candidate<M> {
    pub members: Vec<M>,
    pub feature_dimension: usize,
    pub retained_bytes: usize,
}

#[cfg(test)]
thread_local! {
    static REALIZED_TOTALS: std::cell::Cell<(usize, u64)> =
        const { std::cell::Cell::new((0, 0)) };
}

#[cfg(test)]
fn reset_realized_totals() {
    REALIZED_TOTALS.with(|cell| cell.set((0, 0)));
}

#[cfg(test)]
fn realized_totals() -> (usize, u64) {
    REALIZED_TOTALS.with(std::cell::Cell::get)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_candidate<M, E>(
    units: &[SampleUnit],
    spec: &BaggingSpec,
    strict_sequential: bool,
    mut map_sampling: impl FnMut(BaggingError) -> E,
    mut fit_member: impl FnMut(usize, &[usize]) -> Result<(M, usize), E>,
    dimension: impl Fn(&M) -> usize,
    mismatch: impl Fn(usize, usize, usize) -> E,
    retained_exceeded: impl Fn(usize, usize) -> E,
) -> Result<Candidate<M>, E> {
    let mut members = Vec::new();
    if members.try_reserve_exact(spec.members).is_err() {
        return Err(map_sampling(BaggingError::AllocationFailed {
            buffer: "bagging_members",
            bytes: spec.members.saturating_mul(std::mem::size_of::<M>()),
        }));
    }
    let mut retained_bytes = 0usize;
    let mut feature_dimension = None;
    for member in 0..spec.members {
        let sample =
            sample_member(units, spec, member, strict_sequential).map_err(&mut map_sampling)?;
        #[cfg(test)]
        REALIZED_TOTALS.with(|cell| {
            let (rows, draws) = cell.get();
            let member_draws: u64 = sample.unit_counts().iter().map(|&count| count as u64).sum();
            cell.set((rows + sample.len(), draws + member_draws));
        });
        let (model, bytes) = fit_member(member, sample.row_indices())?;
        let actual = dimension(&model);
        if let Some(expected) = feature_dimension {
            if actual != expected {
                return Err(mismatch(member, expected, actual));
            }
        } else {
            feature_dimension = Some(actual);
        }
        retained_bytes = add_retained(retained_bytes, bytes)
            .ok_or_else(|| map_sampling(BaggingError::RetainedBytesOverflow))?;
        members.push(model);
    }
    if retained_bytes > spec.limits.max_retained_bytes {
        return Err(retained_exceeded(
            retained_bytes,
            spec.limits.max_retained_bytes,
        ));
    }
    Ok(Candidate {
        members,
        feature_dimension: feature_dimension.unwrap_or(0),
        retained_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_batch<R, O, PE>(
    batch: &[Observation<R>],
    max_predictions: usize,
    configured_max: usize,
    members: usize,
    mut validate: impl FnMut(usize, &R) -> Result<(), RowError>,
    mut predict: impl FnMut(usize, usize, &R) -> Result<O, PE>,
    is_finite: impl Fn(&O) -> bool,
    mut mean: impl FnMut(&[O]) -> Result<O, MeanError>,
) -> Result<Vec<O>, PredictionError<PE>> {
    let limit = max_predictions.min(configured_max);
    if batch.len() > limit {
        return Err(PredictionError::BatchTooLarge {
            requested: batch.len(),
            limit,
            evaluated_rows: 0,
        });
    }
    let mut outputs = Vec::with_capacity(batch.len());
    for (row_index, observation) in batch.iter().enumerate() {
        let row = observation.value();
        validate(row_index, row).map_err(|cause| PredictionError::RowValidation {
            row_index,
            cause,
            evaluated_rows: row_index,
        })?;
        let mut predictions = Vec::with_capacity(members);
        for member_index in 0..members {
            let value = predict(row_index, member_index, row).map_err(|source| {
                PredictionError::MemberPredict {
                    row_index,
                    member_index,
                    cause: MemberPredictCause::Predictor(source),
                    evaluated_rows: row_index,
                }
            })?;
            if !is_finite(&value) {
                return Err(PredictionError::MemberPredict {
                    row_index,
                    member_index,
                    cause: MemberPredictCause::NonFiniteOutput,
                    evaluated_rows: row_index,
                });
            }
            predictions.push(value);
        }
        let value = mean(&predictions).map_err(|cause| PredictionError::Aggregation {
            row_index,
            stage: AggregationStage::Mean,
            cause,
            evaluated_rows: row_index,
        })?;
        outputs.push(value);
    }
    Ok(outputs)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::single_range_in_vec_init)]

    use super::*;
    use crate::preprocessing::sampling::{OutcomeInterval, SampleMethod, SampleUnit};

    fn unit(index: usize) -> SampleUnit {
        SampleUnit {
            rows: vec![index..index + 1],
            outcomes: vec![OutcomeInterval {
                start: index as i64,
                end: index as i64 + 1,
            }],
            sequence: 0,
        }
    }

    fn units(count: usize) -> Vec<SampleUnit> {
        (0..count).map(unit).collect()
    }

    #[test]
    fn retained_size_arithmetic_is_checked() {
        assert_eq!(checked_logical_bytes(1, 8, 8), Some(16));
        assert_eq!(checked_logical_bytes(usize::MAX, 2, 0), None);
        assert_eq!(add_retained(usize::MAX, 1), None);
    }

    #[test]
    fn work_boundary_passes_at_500_and_rejects_at_501() {
        let units = units(1_000);
        let pass = BaggingSpec::new(
            1,
            SamplingMode::Method(SampleMethod::SequentialBootstrap),
            500,
            7,
            0,
        );
        assert!(validate_units(&units, 1_000, 1_000, &pass, true).is_ok());

        let reject = BaggingSpec::new(
            1,
            SamplingMode::Method(SampleMethod::SequentialBootstrap),
            501,
            7,
            0,
        );
        assert!(matches!(
            validate_units(&units, 1_000, 1_000, &reject, true),
            Err(BaggingError::TotalSequentialWorkExceeded { .. })
        ));
    }

    #[test]
    fn cutoff_equality_passes_and_later_end_rejects() {
        let units = units(1);
        let pass =
            BaggingSpec::new(1, SamplingMode::Disabled, 0, 1, 0).with_support_cutoff(Some(1));
        assert!(validate_units(&units, 1, 1, &pass, true).is_ok());

        let reject =
            BaggingSpec::new(1, SamplingMode::Disabled, 0, 1, 0).with_support_cutoff(Some(0));
        assert!(matches!(
            validate_units(&units, 1, 1, &reject, true),
            Err(BaggingError::SupportBeyondCutoff {
                end: 1,
                cutoff: 0,
                ..
            })
        ));
    }

    #[test]
    fn expanded_rows_boundary_passes_at_limit_and_rejects_above() {
        let fragmented = SampleUnit {
            rows: vec![0..1, 2..3],
            outcomes: Vec::new(),
            sequence: 0,
        };
        let sampled = BaggingSpec::new(
            1,
            SamplingMode::Method(SampleMethod::WithReplacement),
            2,
            7,
            0,
        );
        let sampled_at = sampled.with_limits(BaggingLimits {
            max_expanded_rows_per_member: 4,
            ..BaggingLimits::default()
        });
        assert!(validate_units(std::slice::from_ref(&fragmented), 4, 4, &sampled_at, true).is_ok());

        let sampled_over = sampled.with_limits(BaggingLimits {
            max_expanded_rows_per_member: 3,
            ..BaggingLimits::default()
        });
        assert!(matches!(
            validate_units(std::slice::from_ref(&fragmented), 4, 4, &sampled_over, true),
            Err(BaggingError::ExpandedRowsExceeded { rows: 4, limit: 3 })
        ));

        let identity = BaggingSpec::new(1, SamplingMode::Disabled, 0, 7, 0);
        let identity_at = identity.with_limits(BaggingLimits {
            max_expanded_rows_per_member: 4,
            ..BaggingLimits::default()
        });
        assert!(
            validate_units(
                &[fragmented.clone(), fragmented.clone()],
                4,
                4,
                &identity_at,
                true
            )
            .is_ok()
        );

        let identity_over = identity.with_limits(BaggingLimits {
            max_expanded_rows_per_member: 3,
            ..BaggingLimits::default()
        });
        assert!(matches!(
            validate_units(
                &[fragmented.clone(), fragmented],
                4,
                4,
                &identity_over,
                true
            ),
            Err(BaggingError::ExpandedRowsExceeded { rows: 4, limit: 3 })
        ));
    }

    #[test]
    fn expanded_row_arithmetic_overflow_is_typed() {
        let huge = SampleUnit {
            rows: vec![0..usize::MAX],
            outcomes: Vec::new(),
            sequence: 0,
        };
        let identity = BaggingSpec::new(1, SamplingMode::Disabled, 0, 7, 0);
        assert!(matches!(
            validate_units(
                &[huge.clone(), huge],
                usize::MAX,
                usize::MAX,
                &identity,
                true
            ),
            Err(BaggingError::ExpandedRowsOverflow)
        ));

        let wide = SampleUnit {
            rows: vec![0..2],
            outcomes: Vec::new(),
            sequence: 0,
        };
        let sampled = BaggingSpec::new(
            1,
            SamplingMode::Method(SampleMethod::WithReplacement),
            usize::MAX,
            7,
            0,
        );
        assert!(matches!(
            validate_units(&[wide], 2, 2, &sampled, true),
            Err(BaggingError::ExpandedRowsOverflow)
        ));
    }

    #[test]
    fn zero_draws_defer_expanded_rows_to_the_sampler() {
        // Two ranges whose lengths overflow when summed for one unit.
        let overflowing = SampleUnit {
            rows: vec![0..usize::MAX, 0..usize::MAX],
            outcomes: Vec::new(),
            sequence: 0,
        };
        let units = [overflowing];

        let none = BaggingSpec::new(
            1,
            SamplingMode::Method(SampleMethod::WithReplacement),
            0,
            7,
            0,
        );
        assert!(matches!(expanded_rows_bound(&units, &none), Ok(0)));

        let one = BaggingSpec::new(
            1,
            SamplingMode::Method(SampleMethod::WithReplacement),
            1,
            7,
            0,
        );
        assert!(matches!(
            expanded_rows_bound(&units, &one),
            Err(BaggingError::ExpandedRowsOverflow)
        ));

        let identity = BaggingSpec::new(1, SamplingMode::Disabled, 0, 7, 0);
        assert!(matches!(
            expanded_rows_bound(&units, &identity),
            Err(BaggingError::ExpandedRowsOverflow)
        ));
    }

    #[test]
    #[allow(clippy::reversed_empty_ranges)] // A reversed range is the malformed fixture.
    fn source_row_error_reports_first_invalid_row() {
        let spec = BaggingSpec::new(1, SamplingMode::Disabled, 0, 7, 0);
        let straddling = SampleUnit {
            rows: vec![3..5],
            outcomes: Vec::new(),
            sequence: 0,
        };
        assert!(matches!(
            validate_units(&[straddling], 4, 4, &spec, true),
            Err(BaggingError::SourceRowOutOfRange {
                unit: 0,
                row: 4,
                len: 4
            })
        ));

        let past_end = SampleUnit {
            rows: vec![6..8],
            outcomes: Vec::new(),
            sequence: 0,
        };
        assert!(matches!(
            validate_units(&[past_end], 4, 4, &spec, true),
            Err(BaggingError::SourceRowOutOfRange {
                unit: 0,
                row: 6,
                len: 4
            })
        ));

        let last_row = SampleUnit {
            rows: vec![3..4],
            outcomes: Vec::new(),
            sequence: 0,
        };
        assert!(validate_units(&[last_row], 4, 4, &spec, true).is_ok());

        let reversed = SampleUnit {
            rows: vec![5..3],
            outcomes: Vec::new(),
            sequence: 0,
        };
        assert!(matches!(
            validate_units(&[reversed], 4, 4, &spec, true),
            Err(BaggingError::InvalidUnitRange {
                unit: 0,
                span: Some(0),
                start: 5,
                end: 3
            })
        ));
    }

    #[test]
    fn strict_sampling_raised_budget_fits_one_member() {
        let units = units(1);
        let spec = BaggingSpec::new(1, SamplingMode::Default, 1_000_001, 7, 0).with_limits(
            BaggingLimits {
                max_expanded_rows_per_member: 1_000_001,
                ..BaggingLimits::default()
            },
        );
        assert!(validate_units(&units, 1, 1, &spec, true).is_ok());

        let mut fits = 0;
        let candidate = assemble_candidate::<(), BaggingError>(
            &units,
            &spec,
            true,
            |error| error,
            |_, _| {
                fits += 1;
                Ok(((), 0))
            },
            |_| 0,
            |member, _, _| BaggingError::MemberIdTooLarge { member, limit: 0 },
            |requested, limit| BaggingError::RetainedBytesExceeded { requested, limit },
        )
        .expect("raised per-member budget admits the 1,000,001-row draw");
        assert_eq!(candidate.members.len(), 1);
        assert_eq!(fits, 1);
    }

    #[test]
    fn strict_sampling_zero_sample_fits_no_member() {
        let units = units(1);
        let spec = BaggingSpec::new(1, SamplingMode::Default, 0, 7, 0);
        assert!(validate_units(&units, 1, 1, &spec, true).is_ok());

        let mut fits = 0;
        let error = match assemble_candidate::<(), BaggingError>(
            &units,
            &spec,
            true,
            |error| error,
            |_, _| {
                fits += 1;
                Ok(((), 0))
            },
            |_| 0,
            |member, _, _| BaggingError::MemberIdTooLarge { member, limit: 0 },
            |requested, limit| BaggingError::RetainedBytesExceeded { requested, limit },
        ) {
            Ok(_) => panic!("zero-sample must fit no member"),
            Err(error) => error,
        };
        assert_eq!(fits, 0, "a nested zero-sample failure fits no member");
        assert!(matches!(
            error,
            BaggingError::Sampling(SamplingError::ZeroSampleSize)
        ));
    }

    #[test]
    fn seed_width_precedence() {
        assert!(matches!(
            check_seed_width(1, u32::MAX as usize + 1),
            Err(BaggingError::FoldIdTooLarge { .. })
        ));
        assert!(matches!(
            check_seed_width(u32::MAX as usize + 1, 0),
            Err(BaggingError::MemberIdTooLarge { .. })
        ));
        assert!(check_seed_width(u32::MAX as usize, u32::MAX as usize).is_ok());
    }

    #[test]
    fn too_many_members_at_seed_boundary() {
        let units = units(1);
        let spec = BaggingSpec::new(u32::MAX as usize + 1, SamplingMode::Disabled, 1, 0, 0)
            .with_limits(BaggingLimits {
                max_members: u32::MAX as usize,
                ..BaggingLimits::default()
            });
        assert!(matches!(
            validate_units(&units, 1, 1, &spec, true),
            Err(BaggingError::TooManyMembers { .. })
        ));
    }

    #[test]
    fn member_reservation_precedes_wide_count() {
        let units = units(1);
        let mut spec = BaggingSpec::new(1, SamplingMode::Default, 1usize << 53, 7, 0);
        // A reservation of 2^40 eight-byte members cannot succeed, so the M9
        // refusal must win before the sampler can report WideCountUnsupported.
        spec.members = 1usize << 40;
        reset_realized_totals();
        let mut fits = 0;
        let error = match assemble_candidate::<[u8; 8], BaggingError>(
            &units,
            &spec,
            true,
            |error| error,
            |_, _| {
                fits += 1;
                Ok(([0u8; 8], 0))
            },
            |_| 0,
            |member, _, _| BaggingError::MemberIdTooLarge { member, limit: 0 },
            |requested, limit| BaggingError::RetainedBytesExceeded { requested, limit },
        ) {
            Ok(_) => panic!("reservation refusal must produce no candidate"),
            Err(error) => error,
        };
        assert_eq!(fits, 0, "reservation refusal performs zero member fits");
        assert_eq!(
            realized_totals(),
            (0, 0),
            "reservation refusal performs zero draws before the wide-count error"
        );
        assert!(
            matches!(error, BaggingError::AllocationFailed { .. }),
            "expected AllocationFailed, got {error:?}"
        );
    }

    #[test]
    fn bagging_data_precedes_mode() {
        let units = units(3);
        let spec = BaggingSpec::new(1, SamplingMode::Default, 1, 0, 0);
        assert!(matches!(
            validate_units(&units, 1, 2, &spec, false),
            Err(BaggingError::DataLengthMismatch { .. })
        ));
    }

    #[test]
    fn bagging_mode_precedes_units() {
        let units = units(3);
        let spec = BaggingSpec::new(1, SamplingMode::Default, 1, 0, 0).with_limits(BaggingLimits {
            max_units: 1,
            ..BaggingLimits::default()
        });
        assert!(matches!(
            validate_units(&units, 3, 3, &spec, false),
            Err(BaggingError::UnsupportedMode { .. })
        ));
    }

    #[test]
    fn bagging_units_precedes_spans() {
        let units = units(3);
        let spec =
            BaggingSpec::new(1, SamplingMode::Disabled, 1, 0, 0).with_limits(BaggingLimits {
                max_units: 1,
                max_support_spans: 1,
                ..BaggingLimits::default()
            });
        assert!(matches!(
            validate_units(&units, 3, 3, &spec, true),
            Err(BaggingError::UnitLimitExceeded { .. })
        ));
    }

    #[test]
    fn bagging_spans_precedes_scratch() {
        let units = units(3);
        let spec =
            BaggingSpec::new(1, SamplingMode::Disabled, 1, 0, 0).with_limits(BaggingLimits {
                max_support_spans: 1,
                max_endpoint_scratch_bytes: 1,
                ..BaggingLimits::default()
            });
        assert!(matches!(
            validate_units(&units, 3, 3, &spec, true),
            Err(BaggingError::SupportSpanLimitExceeded { .. })
        ));
    }

    #[test]
    fn bagging_scratch_precedes_work() {
        let units = units(3);
        let spec = BaggingSpec::new(1, SamplingMode::Default, 1, 0, 0).with_limits(BaggingLimits {
            max_endpoint_scratch_bytes: 1,
            max_total_sequential_work: 1,
            ..BaggingLimits::default()
        });
        assert!(matches!(
            validate_units(&units, 3, 3, &spec, true),
            Err(BaggingError::EndpointScratchExceeded { .. })
        ));
    }

    #[test]
    fn bagging_work_precedes_unit_range() {
        let units = units(3);
        let spec = BaggingSpec::new(1, SamplingMode::Default, 1, 0, 0).with_limits(BaggingLimits {
            max_total_sequential_work: 1,
            ..BaggingLimits::default()
        });
        assert!(matches!(
            validate_units(&units, 3, 3, &spec, true),
            Err(BaggingError::TotalSequentialWorkExceeded { .. })
        ));
    }

    #[test]
    fn bagging_unit_range_precedes_expanded() {
        let mut units = units(3);
        units[0].rows = vec![0..0];
        let spec =
            BaggingSpec::new(1, SamplingMode::Disabled, 1, 0, 0).with_limits(BaggingLimits {
                max_expanded_rows_per_member: 1,
                ..BaggingLimits::default()
            });
        assert!(matches!(
            validate_units(&units, 3, 3, &spec, true),
            Err(BaggingError::InvalidUnitRange { .. })
        ));
    }

    #[test]
    fn bagging_work_precedes_expanded() {
        let units = units(3);
        let spec = BaggingSpec::new(1, SamplingMode::Default, 2, 0, 0).with_limits(BaggingLimits {
            max_total_sequential_work: 1,
            max_expanded_rows_per_member: 1,
            ..BaggingLimits::default()
        });
        assert!(matches!(
            validate_units(&units, 3, 3, &spec, true),
            Err(BaggingError::TotalSequentialWorkExceeded { .. })
        ));
    }

    #[test]
    fn strict_member_receives_expanded_whole_unit_rows() {
        let units = vec![
            SampleUnit {
                rows: vec![0..1, 2..3],
                outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
                sequence: 0,
            },
            SampleUnit {
                rows: vec![3..4],
                outcomes: vec![OutcomeInterval { start: 1, end: 2 }],
                sequence: 0,
            },
            SampleUnit {
                rows: vec![4..5],
                outcomes: vec![OutcomeInterval { start: 2, end: 3 }],
                sequence: 0,
            },
            SampleUnit {
                rows: vec![5..6],
                outcomes: vec![OutcomeInterval { start: 3, end: 4 }],
                sequence: 0,
            },
        ];
        let spec = BaggingSpec::new(1, SamplingMode::Default, 5, 0, 0);
        assert!(validate_units(&units, 6, 6, &spec, true).is_ok());

        let mut recorded = Vec::new();
        assemble_candidate::<(), BaggingError>(
            &units,
            &spec,
            true,
            |error| error,
            |_, rows| {
                recorded.push(rows.to_vec());
                Ok(((), 0))
            },
            |_| 0,
            |member, _, _| BaggingError::MemberIdTooLarge { member, limit: 0 },
            |requested, limit| BaggingError::RetainedBytesExceeded { requested, limit },
        )
        .unwrap();

        assert_eq!(recorded, vec![vec![0, 2, 0, 2, 4, 4, 5]]);
    }

    #[test]
    fn production_batch_scripted_nonfinite_and_mean_failures() {
        let batch: Vec<Observation<usize>> = (0..5).map(Observation::new).collect();

        let mut calls = Vec::new();
        let err = publish_batch::<usize, f64, ()>(
            &batch,
            8,
            8,
            2,
            |_, _| Ok(()),
            |row, member, _| {
                calls.push((row, member));
                if row == 3 && member == 1 {
                    Ok(f64::INFINITY)
                } else {
                    Ok(1.0)
                }
            },
            |value: &f64| value.is_finite(),
            crate::models::aggregate::mean_f64,
        )
        .unwrap_err();
        match err {
            PredictionError::MemberPredict {
                row_index,
                member_index,
                cause: MemberPredictCause::NonFiniteOutput,
                evaluated_rows,
            } => {
                assert_eq!(row_index, 3);
                assert_eq!(member_index, 1);
                assert_eq!(evaluated_rows, 3);
            }
            other => panic!("unexpected production batch result: {other:?}"),
        }
        assert_eq!(
            calls,
            vec![
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (2, 0),
                (2, 1),
                (3, 0),
                (3, 1)
            ]
        );
        assert!(calls.iter().all(|(row, _)| *row < 4));

        let vector = [2f64.powi(60), 1.0, 2f64.powi(-60), -2f64.powi(60), -1.0];
        let mut calls = Vec::new();
        let err = publish_batch::<usize, f64, ()>(
            &batch,
            8,
            8,
            5,
            |_, _| Ok(()),
            |row, member, _| {
                calls.push((row, member));
                if row == 3 {
                    Ok(vector[member])
                } else {
                    Ok(1.0)
                }
            },
            |value: &f64| value.is_finite(),
            crate::models::aggregate::mean_f64,
        )
        .unwrap_err();
        match err {
            PredictionError::Aggregation {
                row_index,
                stage: AggregationStage::Mean,
                cause: MeanError::MeanCancellation,
                evaluated_rows,
            } => {
                assert_eq!(row_index, 3);
                assert_eq!(evaluated_rows, 3);
            }
            other => panic!("unexpected production batch result: {other:?}"),
        }
        assert_eq!(calls.len(), 20);
        assert!(calls.iter().any(|&(row, member)| row == 3 && member == 4));
        assert!(calls.iter().all(|(row, _)| *row < 4));
    }

    #[test]
    fn production_batch_stops_on_typed_predictor_error() {
        use crate::models::linear::ols::RegressionError;

        #[derive(Debug, PartialEq)]
        enum Event {
            Validate(usize),
            Predict(usize, usize),
            Mean(Vec<f64>),
        }

        let batch: Vec<Observation<usize>> = (0..5).map(Observation::new).collect();

        let events = std::cell::RefCell::new(Vec::new());

        let err = publish_batch::<usize, f64, RegressionError>(
            &batch,
            8,
            8,
            2,
            |row, _| {
                events.borrow_mut().push(Event::Validate(row));
                Ok(())
            },
            |row, member, _| {
                events.borrow_mut().push(Event::Predict(row, member));
                if row == 3 && member == 1 {
                    Err(RegressionError::NonFiniteOutput { observation: None })
                } else {
                    Ok((row + 1) as f64)
                }
            },
            |value: &f64| value.is_finite(),
            |predictions| {
                events.borrow_mut().push(Event::Mean(predictions.to_vec()));
                crate::models::aggregate::mean_f64(predictions)
            },
        )
        .unwrap_err();

        assert_eq!(
            err,
            PredictionError::MemberPredict {
                row_index: 3,
                member_index: 1,
                cause: MemberPredictCause::Predictor(RegressionError::NonFiniteOutput {
                    observation: None,
                }),
                evaluated_rows: 3,
            }
        );
        assert_eq!(
            events.into_inner(),
            vec![
                Event::Validate(0),
                Event::Predict(0, 0),
                Event::Predict(0, 1),
                Event::Mean(vec![1.0, 1.0]),
                Event::Validate(1),
                Event::Predict(1, 0),
                Event::Predict(1, 1),
                Event::Mean(vec![2.0, 2.0]),
                Event::Validate(2),
                Event::Predict(2, 0),
                Event::Predict(2, 1),
                Event::Mean(vec![3.0, 3.0]),
                Event::Validate(3),
                Event::Predict(3, 0),
                Event::Predict(3, 1),
            ]
        );
    }

    #[test]
    fn bag_aggregate_work_over_expanded_overflow() {
        let units = units(3);
        let spec = BaggingSpec::new(1, SamplingMode::Default, 2, 0, 0).with_limits(BaggingLimits {
            max_total_sequential_work: 1,
            max_expanded_rows_per_member: 1,
            ..BaggingLimits::default()
        });
        assert!(matches!(
            validate_units(&units, 3, 3, &spec, true),
            Err(BaggingError::TotalSequentialWorkExceeded {
                computed: 36,
                limit: 1,
            })
        ));
    }

    #[test]
    fn bag_work_integer_overflow() {
        // Saturate the checked work product above `u128::MAX` with a bounded unit set:
        // members(u32::MAX) * sample_size(usize::MAX) * 65,536 units * 131,072 spans > 2^128.
        let n = 65_536usize;
        let units: Vec<SampleUnit> = (0..n)
            .map(|_| SampleUnit {
                rows: vec![0..1],
                outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
                sequence: 0,
            })
            .collect();
        let spec = BaggingSpec::new(u32::MAX as usize, SamplingMode::Default, usize::MAX, 0, 0)
            .with_limits(BaggingLimits {
                max_members: u32::MAX as usize,
                max_units: n,
                max_support_spans: n,
                max_endpoint_scratch_bytes: 16 * 1024 * 1024,
                max_total_sequential_work: 1_000_000_000_000,
                ..BaggingLimits::default()
            });
        assert!(matches!(
            validate_units(&units, 2, 2, &spec, true),
            Err(BaggingError::TotalSequentialWorkExceeded { computed, limit })
                if computed == u128::MAX && limit == 1_000_000_000_000
        ));
    }

    #[test]
    fn bag_per_member_expanded_over_aggregate_overflow() {
        let units = units(3);
        let spec =
            BaggingSpec::new(1, SamplingMode::Disabled, 0, 0, 0).with_limits(BaggingLimits {
                max_expanded_rows_per_member: 2,
                ..BaggingLimits::default()
            });
        assert!(matches!(
            validate_units(&units, 3, 3, &spec, true),
            Err(BaggingError::ExpandedRowsExceeded { rows: 3, limit: 2 })
        ));
    }

    #[test]
    fn bag_member_id_width_seam() {
        let member = u32::MAX as usize + 1;
        assert_eq!(
            check_seed_width(member, 0),
            Err(BaggingError::MemberIdTooLarge {
                member,
                limit: u32::MAX as usize,
            })
        );
    }

    #[test]
    fn bagging_aggregate_realized_diagnostics() {
        // Observe realized expanded rows, draws, and work at the assembly seam on a
        // small successful fit; compare with preflight bounds and verify a model
        // returns.
        let units = units(3);
        let spec = BaggingSpec::new(2, SamplingMode::Default, 3, 7, 0).with_limits(BaggingLimits {
            max_expanded_rows_per_member: 16,
            ..BaggingLimits::default()
        });
        let bound = expanded_rows_bound(&units, &spec).expect("preflight bound");
        let spans: usize = units.iter().map(|unit| unit.outcomes.len()).sum();
        let preflight_work = (spec.members as u128)
            .saturating_mul(spec.sample_size as u128)
            .saturating_mul(units.len() as u128)
            .saturating_mul((2 * spans) as u128);
        reset_realized_totals();
        let mut fits = 0;
        let candidate = assemble_candidate::<(), BaggingError>(
            &units,
            &spec,
            true,
            |error| error,
            |_, _| {
                fits += 1;
                Ok(((), 0))
            },
            |_| 0,
            |member, _, _| BaggingError::MemberIdTooLarge { member, limit: 0 },
            |requested, limit| BaggingError::RetainedBytesExceeded { requested, limit },
        )
        .expect("small successful fit");

        let (rows, draws) = realized_totals();
        assert!(
            rows <= bound * spec.members,
            "realized expanded rows within the per-member preflight bound"
        );
        assert!(
            draws <= spec.members as u64 * spec.sample_size as u64 * units.len() as u64,
            "realized draws within the preflight draw bound"
        );
        let realized_work = (draws as u128) * (2 * spans) as u128;
        assert!(
            realized_work <= preflight_work,
            "realized work within the preflight work bound"
        );
        assert!(
            realized_work <= spec.limits.max_total_sequential_work as u128,
            "realized work within the sequential work budget"
        );
        assert_eq!(candidate.members.len(), spec.members);
        assert_eq!(fits, spec.members);
    }

    #[test]
    fn bagging_member_vec_precedes_fit() {
        // A 2^40 member-vector reservation cannot succeed; the M9 refusal must win
        // before any member fit (or sampler draw).
        let units = units(1);
        let mut spec = BaggingSpec::new(1, SamplingMode::Disabled, 0, 7, 0);
        spec.members = 1usize << 40;
        reset_realized_totals();
        let mut fits = 0;
        let error = match assemble_candidate::<[u8; 8], BaggingError>(
            &units,
            &spec,
            false,
            |error| error,
            |_, _| {
                fits += 1;
                Ok(([0u8; 8], 0))
            },
            |_| 0,
            |member, _, _| BaggingError::MemberIdTooLarge { member, limit: 0 },
            |requested, limit| BaggingError::RetainedBytesExceeded { requested, limit },
        ) {
            Ok(_) => panic!("reservation refusal must produce no candidate"),
            Err(error) => error,
        };
        assert_eq!(fits, 0, "reservation refusal performs zero member fits");
        assert_eq!(
            realized_totals(),
            (0, 0),
            "reservation refusal performs zero draws"
        );
        assert!(
            matches!(
                error,
                BaggingError::AllocationFailed {
                    buffer: "bagging_members",
                    ..
                }
            ),
            "expected member-vector AllocationFailed, got {error:?}"
        );
    }
}
