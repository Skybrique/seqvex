//! Extra Trees regression: serial, dense-numeric, scalar squared-error forest.
//!
//! The learning rule is an algorithm-local randomized trainer with narrow reuse
//! of the Decision Tree serving types and three shared mechanics (stable
//! partition, checked conversion, checked mean). Every member starts from the
//! same eligible rows, each once; there is no bootstrap, shuffle, weighting,
//! missing-value routing, or classification path.
//!
//! Profiles:
//! - **A** [`ExtraTrees64`] fits and serves native `f64`.
//! - **B** learns through A and serves a fully checked `f32` candidate produced
//!   by [`ExtraTrees64::to_serving_f32`].
//! - **C** [`ExtraTrees`] fits and serves strict `f32`, including threshold and
//!   split-statistic arithmetic.
//!
//! Prediction is pointwise, ordered, and all-or-nothing for a batch. A failed
//! fit or conversion produces no candidate; the caller installs a candidate
//! explicitly, so a previously installed forest stays usable.

mod error;
mod exact;
mod fit;

use std::mem::size_of;

use crate::foundation::numerical::{Vector, Vector64};
use crate::foundation::observation::Observation;
use crate::models::aggregate;

use super::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeError, DecisionTreeNode, DecisionTreeNode64,
    TreeUnderflowPolicy,
};
use super::support;

pub use error::{
    ExtraTreesConversionError, ExtraTreesFitError, ExtraTreesMemberCause, ExtraTreesModelError,
    ExtraTreesPredictError, ExtraTreesRowError,
};
pub(crate) use fit::FitReport;

/// Maximum member count supported by the stack prediction buffers.
pub const MAX_MEMBERS: usize = 256;
/// Default eligible training-row budget (H7 caller budget).
pub const DEFAULT_MAX_ROWS: usize = 1 << 20;
/// Deprecated alias for [`DEFAULT_MAX_ROWS`]; row count is a caller budget.
#[deprecated(note = "use DEFAULT_MAX_ROWS; row count is a caller budget")]
pub const MAX_ROWS: usize = DEFAULT_MAX_ROWS;
/// Default and maximum feature width.
pub const MAX_FEATURES: usize = 512;
/// Default maximum tree depth.
pub const MAX_DEPTH: usize = 32;
/// Default per-member node ceiling.
pub const MAX_NODES_PER_MEMBER: usize = 1 << 18;
/// Default forest node ceiling.
pub const MAX_FOREST_NODES: usize = 1 << 20;
/// Default weighted work ceiling (`2^30`).
pub const DEFAULT_WORK_LIMIT: u64 = 1 << 30;
/// Default logical draw-request ceiling.
pub const DEFAULT_LOGICAL_DRAWS: u64 = 1 << 24;
/// Default raw draw-attempt ceiling.
pub const DEFAULT_RAW_ATTEMPTS: u64 = 1 << 27;
/// Default retained-byte ceiling.
pub const DEFAULT_RETAINED_BYTES: usize = 64 * 1024 * 1024;
/// Default bounded-batch prediction cap.
pub const DEFAULT_MAX_PREDICTIONS: usize = 65_536;

/// Resource ceilings for one fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtraTreesLimits {
    pub max_rows: usize,
    pub max_features: usize,
    pub max_members: usize,
    pub max_depth: usize,
    pub max_nodes_per_member: usize,
    pub max_forest_nodes: usize,
    pub max_work: u64,
    pub max_logical_draws: u64,
    pub max_raw_attempts: u64,
    pub max_retained_bytes: usize,
}

impl Default for ExtraTreesLimits {
    fn default() -> Self {
        Self {
            max_rows: DEFAULT_MAX_ROWS,
            max_features: MAX_FEATURES,
            max_members: MAX_MEMBERS,
            max_depth: MAX_DEPTH,
            max_nodes_per_member: MAX_NODES_PER_MEMBER,
            max_forest_nodes: MAX_FOREST_NODES,
            max_work: DEFAULT_WORK_LIMIT,
            max_logical_draws: DEFAULT_LOGICAL_DRAWS,
            max_raw_attempts: DEFAULT_RAW_ATTEMPTS,
            max_retained_bytes: DEFAULT_RETAINED_BYTES,
        }
    }
}

/// Fit configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtraTreesSpec {
    /// Number of independent members.
    pub members: usize,
    /// Features proposed per node (`k`), clamped to the varying population.
    pub features_per_split: usize,
    /// Maximum root-to-leaf depth; `0` produces one leaf per member.
    pub max_depth: usize,
    /// Minimum rows on each side of a split and in a leaf.
    pub min_leaf_rows: usize,
    /// Caller seed mixed into every node stream.
    pub seed: u64,
    /// Splitter fold identity; use `0` outside evaluation.
    pub fold_id: u16,
    /// Model-level batch prediction cap.
    pub max_predictions: usize,
    /// Resource ceilings.
    pub limits: ExtraTreesLimits,
}

impl ExtraTreesSpec {
    /// Creates a spec with default limits.
    pub fn new(
        members: usize,
        features_per_split: usize,
        max_depth: usize,
        min_leaf_rows: usize,
        seed: u64,
        fold_id: u16,
    ) -> Self {
        Self {
            members,
            features_per_split,
            max_depth,
            min_leaf_rows,
            seed,
            fold_id,
            max_predictions: DEFAULT_MAX_PREDICTIONS,
            limits: ExtraTreesLimits::default(),
        }
    }

    #[must_use]
    pub fn with_limits(mut self, limits: ExtraTreesLimits) -> Self {
        self.limits = limits;
        self
    }

    #[must_use]
    pub fn with_max_predictions(mut self, max_predictions: usize) -> Self {
        self.max_predictions = max_predictions;
        self
    }
}

/// Native-`f64` Extra Trees forest (Profile A).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtraTrees64 {
    members: Vec<DecisionTree64>,
    feature_dimension: usize,
    retained_bytes: usize,
    retained_limit: usize,
    max_predictions: usize,
    report: FitReport,
}

impl ExtraTrees64 {
    /// Fits Profile A from native `f64` features and targets.
    ///
    /// Every member uses every supplied row once; there is no bootstrap,
    /// shuffle, weighting, or missing-value routing. The returned candidate is
    /// already structurally admitted; [`Self::validate`] rechecks it.
    ///
    /// # Errors
    ///
    /// Returns [`ExtraTreesFitError`] for invalid input or configuration,
    /// non-finite or out-of-envelope values, a deterministic budget failure, or
    /// a failed structural admission. A failed fit returns no candidate.
    pub fn fit_f64(
        features: &[Vector64],
        targets: &[f64],
        spec: &ExtraTreesSpec,
    ) -> Result<Self, ExtraTreesFitError> {
        let output = fit::train::<f64, Vector64>(features, targets, spec)?;
        let model = Self {
            members: output.members,
            feature_dimension: output.feature_dimension,
            retained_bytes: output.retained_bytes,
            retained_limit: spec.limits.max_retained_bytes,
            max_predictions: spec.max_predictions,
            report: output.report,
        };
        model.validate().map_err(ExtraTreesFitError::Model)?;
        Ok(model)
    }

    /// Immutable fitted members in member-ID order.
    pub fn members(&self) -> &[DecisionTree64] {
        &self.members
    }

    pub fn feature_dimension(&self) -> usize {
        self.feature_dimension
    }

    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    #[allow(dead_code)]
    pub(crate) fn report(&self) -> &FitReport {
        &self.report
    }

    /// Rechecks structural admission of the whole forest.
    pub fn validate(&self) -> Result<(), ExtraTreesModelError> {
        if self.members.is_empty() {
            return Err(ExtraTreesModelError::EmptyForest);
        }
        if self.members.len() > MAX_MEMBERS {
            return Err(ExtraTreesModelError::MemberLimitExceeded {
                members: self.members.len(),
                limit: MAX_MEMBERS,
            });
        }
        if self.feature_dimension == 0 {
            return Err(ExtraTreesModelError::ZeroDimension);
        }
        let mut nodes = 0usize;
        for (member, model) in self.members.iter().enumerate() {
            if model.feature_dimension() != self.feature_dimension {
                return Err(ExtraTreesModelError::DimensionMismatch {
                    member,
                    expected: self.feature_dimension,
                    actual: model.feature_dimension(),
                });
            }
            nodes += model.nodes().len();
            validate_nodes_64(model.nodes(), self.feature_dimension)
                .map_err(|source| ExtraTreesModelError::Member { member, source })?;
        }
        let expected =
            fit::retained_bytes(nodes, self.members.len(), size_of::<DecisionTreeNode64>())
                .ok_or(ExtraTreesModelError::RetainedBytesOverflow)?;
        if expected != self.retained_bytes {
            return Err(ExtraTreesModelError::RetainedBytesMismatch {
                expected,
                actual: self.retained_bytes,
            });
        }
        Ok(())
    }

    /// Ordered scalar prediction over the frozen forest.
    ///
    /// The feature dimension is checked first, then feature finiteness, then
    /// every member is visited in ascending ID order and the checked mean is
    /// taken in that order. Prediction never mutates the model.
    ///
    /// # Errors
    ///
    /// Returns [`ExtraTreesPredictError`] with row `0` for row validation,
    /// member failure, or aggregation failure.
    pub fn predict(&self, row: &Vector64) -> Result<f64, ExtraTreesPredictError> {
        let mut predictions = [0.0f64; MAX_MEMBERS];
        let mut markers = [0u8; MAX_MEMBERS];
        predict_f64_into(
            &self.members,
            self.feature_dimension,
            row,
            0,
            0,
            &mut predictions,
            &mut markers,
        )
    }

    /// Ordered, all-or-nothing bounded batch prediction.
    ///
    /// The effective cap is `min(max_predictions, model cap)`. An empty batch
    /// succeeds even with a zero cap. Each row is validated and evaluated in
    /// order; a failure returns the first row/member/aggregation error and no
    /// partially published result. `evaluated_rows` counts fully calculated
    /// prior rows.
    ///
    /// # Errors
    ///
    /// Returns [`ExtraTreesPredictError::BatchTooLarge`] before allocation for
    /// an oversize request, and the corresponding typed failure otherwise.
    pub fn predict_batch(
        &self,
        batch: &[Observation<Vector64>],
        max_predictions: usize,
    ) -> Result<Vec<f64>, ExtraTreesPredictError> {
        let limit = max_predictions.min(self.max_predictions);
        if batch.len() > limit {
            return Err(ExtraTreesPredictError::BatchTooLarge {
                requested: batch.len(),
                limit,
                evaluated_rows: 0,
            });
        }
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(batch.len()).map_err(|_| {
            ExtraTreesPredictError::AllocationFailed {
                requested: batch.len(),
                evaluated_rows: 0,
            }
        })?;
        let mut predictions = [0.0f64; MAX_MEMBERS];
        let mut markers = [0u8; MAX_MEMBERS];
        for (row_index, observation) in batch.iter().enumerate() {
            let value = predict_f64_into(
                &self.members,
                self.feature_dimension,
                observation.value(),
                row_index,
                row_index,
                &mut predictions,
                &mut markers,
            )?;
            outputs.push(value);
        }
        Ok(outputs)
    }

    /// Profile B: checked conversion to the `f32` serving forest.
    ///
    /// Nodes are converted in member and node order. Non-finite values, a
    /// pre-cast value above `f32::MAX`, and (under
    /// [`TreeUnderflowPolicy::Reject`]) nonzero underflow are rejected. Finite
    /// subnormals and signed zeros are preserved. The converted forest is
    /// revalidated before return; a late member failure leaves this `A` source
    /// unchanged and produces no `B` candidate.
    ///
    /// # Errors
    ///
    /// Returns [`ExtraTreesConversionError`] for a member conversion failure,
    /// allocation failure, retained-byte overflow, or failed admission.
    pub fn to_serving_f32(
        &self,
        policy: TreeUnderflowPolicy,
    ) -> Result<ExtraTrees, ExtraTreesConversionError> {
        self.validate().map_err(ExtraTreesConversionError::Model)?;
        let mut members = Vec::new();
        members
            .try_reserve_exact(self.members.len())
            .map_err(|_| ExtraTreesConversionError::AllocationFailed)?;
        let mut total_nodes = 0usize;
        for (member, model) in self.members.iter().enumerate() {
            let mut nodes = Vec::new();
            nodes
                .try_reserve_exact(model.nodes().len())
                .map_err(|_| ExtraTreesConversionError::AllocationFailed)?;
            support::convert_nodes_into(model.nodes(), &mut nodes, policy)
                .map_err(|source| ExtraTreesConversionError::MemberConversion { member, source })?;
            total_nodes += nodes.len();
            members.push(DecisionTree::from_validated_parts(
                self.feature_dimension,
                nodes,
            ));
        }
        let retained =
            fit::retained_bytes(total_nodes, members.len(), size_of::<DecisionTreeNode>()).ok_or(
                ExtraTreesConversionError::RetainedBytesExceeded {
                    requested: usize::MAX,
                    limit: self.retained_limit,
                },
            )?;
        if retained > self.retained_limit {
            return Err(ExtraTreesConversionError::RetainedBytesExceeded {
                requested: retained,
                limit: self.retained_limit,
            });
        }
        let converted = ExtraTrees {
            members,
            feature_dimension: self.feature_dimension,
            retained_bytes: retained,
            retained_limit: self.retained_limit,
            max_predictions: self.max_predictions,
            report: self.report,
        };
        converted
            .validate()
            .map_err(ExtraTreesConversionError::Model)?;
        Ok(converted)
    }
}

/// `f32`-serving Extra Trees forest (Profiles B and C).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtraTrees {
    members: Vec<DecisionTree>,
    feature_dimension: usize,
    retained_bytes: usize,
    retained_limit: usize,
    max_predictions: usize,
    report: FitReport,
}

impl ExtraTrees {
    /// Fits Profile C in strict `f32`.
    ///
    /// Threshold arithmetic, split statistics, leaf values and aggregation stay
    /// in `f32`; the exact scorer uses integer limbs only. The learning rule is
    /// otherwise identical to Profile A.
    ///
    /// # Errors
    ///
    /// Returns [`ExtraTreesFitError`] under the same conditions as
    /// [`ExtraTrees64::fit_f64`], with the `2^40` target envelope.
    pub fn fit_f32(
        features: &[Vector],
        targets: &[f32],
        spec: &ExtraTreesSpec,
    ) -> Result<Self, ExtraTreesFitError> {
        let output = fit::train::<f32, Vector>(features, targets, spec)?;
        let model = Self {
            members: output.members,
            feature_dimension: output.feature_dimension,
            retained_bytes: output.retained_bytes,
            retained_limit: spec.limits.max_retained_bytes,
            max_predictions: spec.max_predictions,
            report: output.report,
        };
        model.validate().map_err(ExtraTreesFitError::Model)?;
        Ok(model)
    }

    /// Immutable fitted members in member-ID order.
    pub fn members(&self) -> &[DecisionTree] {
        &self.members
    }

    pub fn feature_dimension(&self) -> usize {
        self.feature_dimension
    }

    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    #[allow(dead_code)]
    pub(crate) fn report(&self) -> &FitReport {
        &self.report
    }

    /// Rechecks structural admission of the whole forest.
    pub fn validate(&self) -> Result<(), ExtraTreesModelError> {
        if self.members.is_empty() {
            return Err(ExtraTreesModelError::EmptyForest);
        }
        if self.members.len() > MAX_MEMBERS {
            return Err(ExtraTreesModelError::MemberLimitExceeded {
                members: self.members.len(),
                limit: MAX_MEMBERS,
            });
        }
        if self.feature_dimension == 0 {
            return Err(ExtraTreesModelError::ZeroDimension);
        }
        let mut nodes = 0usize;
        for (member, model) in self.members.iter().enumerate() {
            if model.feature_dimension() != self.feature_dimension {
                return Err(ExtraTreesModelError::DimensionMismatch {
                    member,
                    expected: self.feature_dimension,
                    actual: model.feature_dimension(),
                });
            }
            nodes += model.nodes().len();
            validate_nodes_32(model.nodes(), self.feature_dimension)
                .map_err(|source| ExtraTreesModelError::Member { member, source })?;
        }
        let expected =
            fit::retained_bytes(nodes, self.members.len(), size_of::<DecisionTreeNode>())
                .ok_or(ExtraTreesModelError::RetainedBytesOverflow)?;
        if expected != self.retained_bytes {
            return Err(ExtraTreesModelError::RetainedBytesMismatch {
                expected,
                actual: self.retained_bytes,
            });
        }
        Ok(())
    }

    /// Ordered scalar prediction over the frozen forest.
    ///
    /// # Errors
    ///
    /// Returns [`ExtraTreesPredictError`] with row `0` for row validation,
    /// member failure, or aggregation failure.
    pub fn predict(&self, row: &Vector) -> Result<f32, ExtraTreesPredictError> {
        let mut predictions = [0.0f32; MAX_MEMBERS];
        let mut markers = [0u8; MAX_MEMBERS];
        predict_f32_into(
            &self.members,
            self.feature_dimension,
            row,
            0,
            0,
            &mut predictions,
            &mut markers,
        )
    }

    /// Ordered, all-or-nothing bounded batch prediction.
    ///
    /// # Errors
    ///
    /// Returns [`ExtraTreesPredictError::BatchTooLarge`] before allocation for
    /// an oversize request, and the corresponding typed failure otherwise.
    pub fn predict_batch(
        &self,
        batch: &[Observation<Vector>],
        max_predictions: usize,
    ) -> Result<Vec<f32>, ExtraTreesPredictError> {
        let limit = max_predictions.min(self.max_predictions);
        if batch.len() > limit {
            return Err(ExtraTreesPredictError::BatchTooLarge {
                requested: batch.len(),
                limit,
                evaluated_rows: 0,
            });
        }
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut outputs = Vec::new();
        outputs.try_reserve_exact(batch.len()).map_err(|_| {
            ExtraTreesPredictError::AllocationFailed {
                requested: batch.len(),
                evaluated_rows: 0,
            }
        })?;
        let mut predictions = [0.0f32; MAX_MEMBERS];
        let mut markers = [0u8; MAX_MEMBERS];
        for (row_index, observation) in batch.iter().enumerate() {
            let value = predict_f32_into(
                &self.members,
                self.feature_dimension,
                observation.value(),
                row_index,
                row_index,
                &mut predictions,
                &mut markers,
            )?;
            outputs.push(value);
        }
        Ok(outputs)
    }
}

fn validate_row_64(
    row: &Vector64,
    dimension: usize,
    row_index: usize,
    evaluated_rows: usize,
) -> Result<(), ExtraTreesPredictError> {
    if row.len() != dimension {
        return Err(ExtraTreesPredictError::RowValidation {
            row_index,
            cause: ExtraTreesRowError::DimensionMismatch,
            evaluated_rows,
        });
    }
    if !row.as_slice().iter().all(|value| value.is_finite()) {
        return Err(ExtraTreesPredictError::RowValidation {
            row_index,
            cause: ExtraTreesRowError::NonFiniteInput,
            evaluated_rows,
        });
    }
    Ok(())
}

fn validate_row_32(
    row: &Vector,
    dimension: usize,
    row_index: usize,
    evaluated_rows: usize,
) -> Result<(), ExtraTreesPredictError> {
    if row.len() != dimension {
        return Err(ExtraTreesPredictError::RowValidation {
            row_index,
            cause: ExtraTreesRowError::DimensionMismatch,
            evaluated_rows,
        });
    }
    if !row.as_slice().iter().all(|value| value.is_finite()) {
        return Err(ExtraTreesPredictError::RowValidation {
            row_index,
            cause: ExtraTreesRowError::NonFiniteInput,
            evaluated_rows,
        });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn predict_f64_into(
    members: &[DecisionTree64],
    dimension: usize,
    row: &Vector64,
    row_index: usize,
    evaluated_rows: usize,
    predictions: &mut [f64],
    markers: &mut [u8],
) -> Result<f64, ExtraTreesPredictError> {
    validate_row_64(row, dimension, row_index, evaluated_rows)?;
    for (member, model) in members.iter().enumerate() {
        let value = model
            .predict(row)
            .map_err(|source| ExtraTreesPredictError::MemberPredict {
                row_index,
                member,
                cause: ExtraTreesMemberCause::Predictor(source),
                evaluated_rows,
            })?;
        if !value.is_finite() {
            return Err(ExtraTreesPredictError::MemberPredict {
                row_index,
                member,
                cause: ExtraTreesMemberCause::NonFiniteOutput,
                evaluated_rows,
            });
        }
        predictions[member] = value;
    }
    aggregate::mean_f64_with(&predictions[..members.len()], &mut markers[..members.len()]).map_err(
        |cause| ExtraTreesPredictError::Aggregation {
            row_index,
            cause,
            evaluated_rows,
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn predict_f32_into(
    members: &[DecisionTree],
    dimension: usize,
    row: &Vector,
    row_index: usize,
    evaluated_rows: usize,
    predictions: &mut [f32],
    markers: &mut [u8],
) -> Result<f32, ExtraTreesPredictError> {
    validate_row_32(row, dimension, row_index, evaluated_rows)?;
    for (member, model) in members.iter().enumerate() {
        let value = model
            .predict(row)
            .map_err(|source| ExtraTreesPredictError::MemberPredict {
                row_index,
                member,
                cause: ExtraTreesMemberCause::Predictor(source),
                evaluated_rows,
            })?;
        if !value.is_finite() {
            return Err(ExtraTreesPredictError::MemberPredict {
                row_index,
                member,
                cause: ExtraTreesMemberCause::NonFiniteOutput,
                evaluated_rows,
            });
        }
        predictions[member] = value;
    }
    aggregate::mean_f32_with(&predictions[..members.len()], &mut markers[..members.len()]).map_err(
        |cause| ExtraTreesPredictError::Aggregation {
            row_index,
            cause,
            evaluated_rows,
        },
    )
}

fn validate_nodes_64(
    nodes: &[DecisionTreeNode64],
    dimension: usize,
) -> Result<(), DecisionTreeError> {
    if nodes.is_empty() {
        return Err(DecisionTreeError::EmptyTree);
    }
    let end = check_node_64(nodes, 0, dimension)?;
    if end == nodes.len() {
        Ok(())
    } else {
        Err(DecisionTreeError::UnreachableNode { node: end })
    }
}

fn check_node_64(
    nodes: &[DecisionTreeNode64],
    index: usize,
    dimension: usize,
) -> Result<usize, DecisionTreeError> {
    match &nodes[index] {
        DecisionTreeNode64::Leaf { value } => {
            if value.is_finite() {
                Ok(index + 1)
            } else {
                Err(DecisionTreeError::NonFiniteLeaf { node: index })
            }
        }
        DecisionTreeNode64::Split {
            feature_index,
            threshold,
            left,
            right,
        } => {
            if !threshold.is_finite() {
                return Err(DecisionTreeError::NonFiniteThreshold { node: index });
            }
            if *feature_index >= dimension {
                return Err(DecisionTreeError::FeatureIndexOutOfRange {
                    node: index,
                    feature_index: *feature_index,
                    dimension,
                });
            }
            if *left != index + 1 {
                return Err(DecisionTreeError::MalformedTraversal);
            }
            if *left >= nodes.len() || *right >= nodes.len() {
                let child = if *left >= nodes.len() { *left } else { *right };
                return Err(DecisionTreeError::ChildOutOfRange {
                    node: index,
                    child,
                    len: nodes.len(),
                });
            }
            let left_end = check_node_64(nodes, *left, dimension)?;
            if *right != left_end {
                return Err(DecisionTreeError::MalformedTraversal);
            }
            check_node_64(nodes, *right, dimension)
        }
    }
}

fn validate_nodes_32(
    nodes: &[DecisionTreeNode],
    dimension: usize,
) -> Result<(), DecisionTreeError> {
    if nodes.is_empty() {
        return Err(DecisionTreeError::EmptyTree);
    }
    let end = check_node_32(nodes, 0, dimension)?;
    if end == nodes.len() {
        Ok(())
    } else {
        Err(DecisionTreeError::UnreachableNode { node: end })
    }
}

fn check_node_32(
    nodes: &[DecisionTreeNode],
    index: usize,
    dimension: usize,
) -> Result<usize, DecisionTreeError> {
    match &nodes[index] {
        DecisionTreeNode::Leaf { value } => {
            if value.is_finite() {
                Ok(index + 1)
            } else {
                Err(DecisionTreeError::NonFiniteLeaf { node: index })
            }
        }
        DecisionTreeNode::Split {
            feature_index,
            threshold,
            left,
            right,
        } => {
            if !threshold.is_finite() {
                return Err(DecisionTreeError::NonFiniteThreshold { node: index });
            }
            if *feature_index >= dimension {
                return Err(DecisionTreeError::FeatureIndexOutOfRange {
                    node: index,
                    feature_index: *feature_index,
                    dimension,
                });
            }
            if *left != index + 1 {
                return Err(DecisionTreeError::MalformedTraversal);
            }
            if *left >= nodes.len() || *right >= nodes.len() {
                let child = if *left >= nodes.len() { *left } else { *right };
                return Err(DecisionTreeError::ChildOutOfRange {
                    node: index,
                    child,
                    len: nodes.len(),
                });
            }
            let left_end = check_node_32(nodes, *left, dimension)?;
            if *right != left_end {
                return Err(DecisionTreeError::MalformedTraversal);
            }
            check_node_32(nodes, *right, dimension)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::mem::size_of;

    use crate::foundation::numerical::{Vector, Vector64};
    use crate::foundation::observation::Observation;

    use super::super::decision_tree::{
        DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
        TreeServingConversionError, TreeServingField, TreeUnderflowPolicy,
    };
    use super::fit;
    use super::{
        DEFAULT_RETAINED_BYTES, ExtraTrees, ExtraTrees64, ExtraTreesConversionError,
        ExtraTreesModelError, ExtraTreesPredictError, ExtraTreesRowError, ExtraTreesSpec,
        FitReport, MAX_MEMBERS,
    };

    fn report() -> FitReport {
        FitReport {
            charged_work: 0,
            row_visits: 0,
            work_budget: 1 << 30,
            members: 0,
            nodes: 0,
            leaves: 0,
        }
    }

    #[test]
    fn profile_b_route_change_preserves_topology() {
        let features = vec![
            Vector64::from_slice(&[1.0]),
            Vector64::from_slice(&[1.0 + 2f64.powi(-24)]),
        ];
        let targets = [0.0f64, 10.0];
        let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
        spec.limits.max_work = 1 << 20;
        let mut script = VecDeque::from(vec![1u64 << 52]);
        let output =
            fit::train_scripted::<f64, Vector64>(&features, &targets, &spec, &mut script).unwrap();
        let a = ExtraTrees64 {
            members: output.members,
            feature_dimension: output.feature_dimension,
            retained_bytes: output.retained_bytes,
            retained_limit: spec.limits.max_retained_bytes,
            max_predictions: spec.max_predictions,
            report: output.report,
        };
        a.validate().unwrap();
        assert_eq!(a.report().members, 1);

        let upper = Vector64::from_slice(&[1.0 + 2f64.powi(-24)]);
        assert_eq!(a.predict(&upper).unwrap(), 10.0);

        let b = a.to_serving_f32(TreeUnderflowPolicy::Reject).unwrap();
        b.validate().unwrap();
        assert_eq!(b.report().members, 1);
        let upper32 = Vector::from_slice(&[(1.0 + 2f64.powi(-24)) as f32]);
        assert_eq!(b.predict(&upper32).unwrap(), 0.0);

        // Representable probes predict identically across the checked conversion.
        let low64 = Vector64::from_slice(&[1.0]);
        let high64 = Vector64::from_slice(&[1.0 + 2f64.powi(-23)]);
        let low32 = Vector::from_slice(&[1.0]);
        let high32 = Vector::from_slice(&[(1.0 + 2f64.powi(-23)) as f32]);
        assert_eq!(
            a.predict(&low64).unwrap() as f32,
            b.predict(&low32).unwrap()
        );
        assert_eq!(
            a.predict(&high64).unwrap() as f32,
            b.predict(&high32).unwrap()
        );
        assert_eq!(a.members()[0].nodes().len(), b.members()[0].nodes().len());
    }

    #[test]
    fn late_member_conversion_failure_preserves_the_source() {
        let member0 = DecisionTree64::from_validated_parts(
            1,
            vec![
                DecisionTreeNode64::Split {
                    feature_index: 0,
                    threshold: 0.5,
                    left: 1,
                    right: 2,
                },
                DecisionTreeNode64::Leaf { value: 0.0 },
                DecisionTreeNode64::Leaf { value: 1.0 },
            ],
        );
        let member1 = DecisionTree64::from_validated_parts(
            1,
            vec![
                DecisionTreeNode64::Split {
                    feature_index: 0,
                    threshold: 2f64.powi(200),
                    left: 1,
                    right: 2,
                },
                DecisionTreeNode64::Leaf { value: 0.0 },
                DecisionTreeNode64::Leaf { value: 1.0 },
            ],
        );
        let retained = fit::retained_bytes(6, 2, size_of::<DecisionTreeNode64>()).unwrap();
        let a = ExtraTrees64 {
            members: vec![member0, member1],
            feature_dimension: 1,
            retained_bytes: retained,
            retained_limit: DEFAULT_RETAINED_BYTES,
            max_predictions: 16,
            report: report(),
        };
        a.validate().unwrap();

        let error = a.to_serving_f32(TreeUnderflowPolicy::Reject).unwrap_err();
        assert_eq!(
            error,
            ExtraTreesConversionError::MemberConversion {
                member: 1,
                source: TreeServingConversionError::Overflow {
                    node: 0,
                    field: TreeServingField::Threshold,
                },
            }
        );

        let value = a.predict(&Vector64::from_slice(&[1.0])).unwrap();
        assert_eq!(value, 0.5);
    }

    #[test]
    fn validators_enforce_the_member_cap_and_block_conversion() {
        let leaf64 =
            DecisionTree64::from_validated_parts(1, vec![DecisionTreeNode64::Leaf { value: 0.0 }]);
        let members64 = vec![leaf64; MAX_MEMBERS + 1];
        let retained64 = fit::retained_bytes(
            MAX_MEMBERS + 1,
            MAX_MEMBERS + 1,
            size_of::<DecisionTreeNode64>(),
        )
        .unwrap();
        let a = ExtraTrees64 {
            members: members64,
            feature_dimension: 1,
            retained_bytes: retained64,
            retained_limit: DEFAULT_RETAINED_BYTES,
            max_predictions: 16,
            report: report(),
        };
        assert_eq!(
            a.validate(),
            Err(ExtraTreesModelError::MemberLimitExceeded {
                members: MAX_MEMBERS + 1,
                limit: MAX_MEMBERS,
            })
        );
        assert_eq!(
            a.to_serving_f32(TreeUnderflowPolicy::Reject),
            Err(ExtraTreesConversionError::Model(
                ExtraTreesModelError::MemberLimitExceeded {
                    members: MAX_MEMBERS + 1,
                    limit: MAX_MEMBERS,
                }
            ))
        );

        let leaf32 = DecisionTree::new(1, vec![DecisionTreeNode::Leaf { value: 0.0 }]).unwrap();
        let members32 = vec![leaf32; MAX_MEMBERS + 1];
        let retained32 = fit::retained_bytes(
            MAX_MEMBERS + 1,
            MAX_MEMBERS + 1,
            size_of::<DecisionTreeNode>(),
        )
        .unwrap();
        let b = ExtraTrees {
            members: members32,
            feature_dimension: 1,
            retained_bytes: retained32,
            retained_limit: DEFAULT_RETAINED_BYTES,
            max_predictions: 16,
            report: report(),
        };
        assert_eq!(
            b.validate(),
            Err(ExtraTreesModelError::MemberLimitExceeded {
                members: MAX_MEMBERS + 1,
                limit: MAX_MEMBERS,
            })
        );
    }

    #[test]
    fn batch_counts_and_row_validation_are_ordered() {
        let features = vec![
            Vector64::from_slice(&[0.0]),
            Vector64::from_slice(&[1.0]),
            Vector64::from_slice(&[2.0]),
            Vector64::from_slice(&[3.0]),
        ];
        let targets = [0.0f64, 0.0, 4.0, 4.0];
        let spec = ExtraTreesSpec::new(2, 1, 2, 1, 7, 0);
        let model = ExtraTrees64::fit_f64(&features, &targets, &spec).unwrap();
        model.validate().unwrap();

        let empty: Vec<Observation<Vector64>> = Vec::new();
        assert!(model.predict_batch(&empty, 0).unwrap().is_empty());

        let batch = vec![
            Observation::new(Vector64::from_slice(&[0.0])),
            Observation::new(Vector64::from_slice(&[0.0, 1.0])),
            Observation::new(Vector64::from_slice(&[3.0])),
        ];
        let error = model.predict_batch(&batch, 16).unwrap_err();
        assert_eq!(
            error,
            ExtraTreesPredictError::RowValidation {
                row_index: 1,
                cause: ExtraTreesRowError::DimensionMismatch,
                evaluated_rows: 1,
            }
        );
    }
}
