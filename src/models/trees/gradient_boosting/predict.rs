//! Ordered Profile A/C serving arithmetic and [`StateModel`] adapters.
//!
//! The decision-tree traversal is reused as landed (`x <= threshold` goes
//! left). Gradient-boosting accumulation stays local and uses the profile's
//! native precision, ascending round order, and no reassociation or FMA.

use crate::foundation::numerical::{Vector, Vector64};
use crate::foundation::observation::Observation;
use crate::foundation::state::StateModel;
use crate::models::trees::decision_tree::{DecisionTree, DecisionTree64};

use super::error::{GradientBoostingBatchPredictError, GradientBoostingError, ServingProfile};
use super::fit::{GradientBoosting, GradientBoosting64};
use super::scoring::Scalar;
use super::shared::score::{ScoreFailure, accumulate_margin};
use super::spec::{A_TARGET_LIMIT_LOG2, B_SERVING_MAX_ABS_LOG2};

fn a_limit() -> f64 {
    2.0_f64.powi(A_TARGET_LIMIT_LOG2)
}

fn c_limit() -> f32 {
    2.0_f32.powi(B_SERVING_MAX_ABS_LOG2)
}

fn map_score_failure<P: Scalar>(
    failure: ScoreFailure<P>,
    profile: ServingProfile,
) -> GradientBoostingError {
    match failure {
        ScoreFailure::MalformedTraversal => GradientBoostingError::MalformedTraversal,
        ScoreFailure::NonFiniteInitial => GradientBoostingError::NonFiniteOutput { round: 0 },
        ScoreFailure::NonFiniteRound { round } => GradientBoostingError::NonFiniteOutput { round },
        ScoreFailure::Envelope {
            field,
            round,
            value,
        } => GradientBoostingError::ServingEnvelopeExceeded {
            profile,
            field,
            round,
            value: value.to_f64(),
        },
    }
}

impl GradientBoosting64 {
    /// Ordered Profile A prediction for one observation.
    ///
    /// # Errors
    ///
    /// Returns a typed dimension, non-finite input, malformed traversal,
    /// non-finite output, or serving-envelope failure. The model is immutable.
    pub fn predict(&self, row: &Vector64) -> Result<f64, GradientBoostingError> {
        self.predict_row(row, 0)
    }

    /// Ordered, all-or-nothing grouped Profile A prediction.
    ///
    /// The effective cap is `min(caller_cap, model.max_predictions)` and is
    /// applied before allocation. An empty batch succeeds with a zero cap.
    /// Rows are evaluated in input order; the first failure returns no partial
    /// vector.
    ///
    /// # Errors
    ///
    /// Returns [`GradientBoostingBatchPredictError`] before allocation for an
    /// oversize request, and the first row's typed failure with progress
    /// otherwise.
    pub fn predict_batch(
        &self,
        batch: &[Observation<Vector64>],
        max_predictions: usize,
    ) -> Result<Vec<f64>, GradientBoostingBatchPredictError> {
        let limit = max_predictions.min(self.max_predictions());
        if batch.len() > limit {
            return Err(GradientBoostingBatchPredictError {
                evaluated_rows: 0,
                row: None,
                cause: GradientBoostingError::BatchTooLarge {
                    requested: batch.len(),
                    limit,
                    evaluated_rows: 0,
                },
            });
        }
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(batch.len())
            .map_err(|_| GradientBoostingBatchPredictError {
                evaluated_rows: 0,
                row: None,
                cause: GradientBoostingError::AllocationFailed,
            })?;
        for (row_index, observation) in batch.iter().enumerate() {
            match self.predict_row(observation.value(), row_index) {
                Ok(value) => outputs.push(value),
                Err(cause) => {
                    return Err(GradientBoostingBatchPredictError {
                        evaluated_rows: row_index,
                        row: Some(row_index),
                        cause,
                    });
                }
            }
        }
        Ok(outputs)
    }

    fn predict_row(&self, row: &Vector64, row_index: usize) -> Result<f64, GradientBoostingError> {
        if row.len() != self.feature_dimension() {
            return Err(GradientBoostingError::DimensionMismatch {
                expected: self.feature_dimension(),
                actual: row.len(),
            });
        }
        if !row.as_slice().iter().all(|value| value.is_finite()) {
            return Err(GradientBoostingError::NonFiniteInput { row: row_index });
        }
        let slice = row.as_slice();
        accumulate_margin::<f64, DecisionTree64>(
            self.initial_score(),
            self.trees(),
            slice,
            a_limit(),
        )
        .map_err(|failure| map_score_failure(failure, ServingProfile::A))
    }
}

impl GradientBoosting {
    /// Ordered Profile C prediction for one observation.
    ///
    /// # Errors
    ///
    /// Returns a typed dimension, non-finite input, malformed traversal,
    /// non-finite output, or serving-envelope failure. The model is immutable.
    pub fn predict(&self, row: &Vector) -> Result<f32, GradientBoostingError> {
        self.predict_row(row, 0)
    }

    /// Ordered, all-or-nothing grouped Profile C prediction.
    ///
    /// The effective cap is `min(caller_cap, model.max_predictions)` and is
    /// applied before allocation. An empty batch succeeds with a zero cap.
    /// Rows are evaluated in input order; the first failure returns no partial
    /// vector.
    ///
    /// # Errors
    ///
    /// Returns [`GradientBoostingBatchPredictError`] before allocation for an
    /// oversize request, and the first row's typed failure with progress
    /// otherwise.
    pub fn predict_batch(
        &self,
        batch: &[Observation<Vector>],
        max_predictions: usize,
    ) -> Result<Vec<f32>, GradientBoostingBatchPredictError> {
        let limit = max_predictions.min(self.max_predictions());
        if batch.len() > limit {
            return Err(GradientBoostingBatchPredictError {
                evaluated_rows: 0,
                row: None,
                cause: GradientBoostingError::BatchTooLarge {
                    requested: batch.len(),
                    limit,
                    evaluated_rows: 0,
                },
            });
        }
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(batch.len())
            .map_err(|_| GradientBoostingBatchPredictError {
                evaluated_rows: 0,
                row: None,
                cause: GradientBoostingError::AllocationFailed,
            })?;
        for (row_index, observation) in batch.iter().enumerate() {
            match self.predict_row(observation.value(), row_index) {
                Ok(value) => outputs.push(value),
                Err(cause) => {
                    return Err(GradientBoostingBatchPredictError {
                        evaluated_rows: row_index,
                        row: Some(row_index),
                        cause,
                    });
                }
            }
        }
        Ok(outputs)
    }

    fn predict_row(&self, row: &Vector, row_index: usize) -> Result<f32, GradientBoostingError> {
        if row.len() != self.feature_dimension() {
            return Err(GradientBoostingError::DimensionMismatch {
                expected: self.feature_dimension(),
                actual: row.len(),
            });
        }
        if !row.as_slice().iter().all(|value| value.is_finite()) {
            return Err(GradientBoostingError::NonFiniteInput { row: row_index });
        }
        let slice = row.as_slice();
        accumulate_margin::<f32, DecisionTree>(self.initial_score(), self.trees(), slice, c_limit())
            .map_err(|failure| map_score_failure(failure, self.serving_profile()))
    }
}

impl StateModel for GradientBoosting64 {
    /// The most recent prediction.
    type State = f64;
    /// A single dense observation.
    type Observation = Observation<Vector64>;
    /// Gradient-boosting serving failure.
    type Error = GradientBoostingError;

    fn update(
        &self,
        _state: &Self::State,
        observation: &Self::Observation,
    ) -> Result<Self::State, Self::Error> {
        self.predict(observation.value())
    }
}

impl StateModel for GradientBoosting {
    /// The most recent prediction.
    type State = f32;
    /// A single dense observation.
    type Observation = Observation<Vector>;
    /// Gradient-boosting serving failure.
    type Error = GradientBoostingError;

    fn update(
        &self,
        _state: &Self::State,
        observation: &Self::Observation,
    ) -> Result<Self::State, Self::Error> {
        self.predict(observation.value())
    }
}
