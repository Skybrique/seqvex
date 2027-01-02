//! Native gradient-boosting binary-classification serving.
//!
//! Both fitted classifier models serve immutable scalar margins,
//! positive-class probabilities, explicit-threshold classes, ordered grouped
//! outputs and `StateModel` probabilities. Raw-margin traversal and ordered
//! accumulation are delegated to the private objective-neutral
//! [`super::super::shared::score`] component (IP-SH6); classification owns
//! row validation, objective error mapping, the stable probability transform
//! and threshold decisions.

use crate::foundation::numerical::{Vector, Vector64};
use crate::foundation::observation::Observation;
use crate::foundation::state::StateModel;
use crate::models::trees::decision_tree::{DecisionTree, DecisionTree64};

use super::super::error::ServingProfile;
use super::super::shared::score::{ScoreFailure, TreeView, accumulate_margin};
use super::error::{
    GradientBoostingClassifierBatchPredictError as BatchError,
    GradientBoostingClassifierError as ClassifierError,
};
use super::fit::{GradientBoostingClassifier, GradientBoostingClassifier64};
use super::numerics::ClassificationScalar;

fn map_score_failure<P: ClassificationScalar>(
    failure: ScoreFailure<P>,
    profile: ServingProfile,
) -> ClassifierError {
    match failure {
        ScoreFailure::MalformedTraversal => ClassifierError::MalformedTraversal,
        ScoreFailure::NonFiniteInitial => ClassifierError::NonFiniteOutput { round: 0 },
        ScoreFailure::NonFiniteRound { round } => ClassifierError::NonFiniteOutput { round },
        ScoreFailure::Envelope {
            field,
            round,
            value,
        } => ClassifierError::ServingEnvelopeExceeded {
            profile,
            field,
            round,
            value: value.to_f64(),
        },
    }
}

fn validate_row<P: ClassificationScalar>(
    expected: usize,
    values: &[P],
    row_index: usize,
) -> Result<(), ClassifierError> {
    if values.len() != expected {
        return Err(ClassifierError::DimensionMismatch {
            expected,
            actual: values.len(),
        });
    }
    if !values.iter().all(|value| value.is_finite()) {
        return Err(ClassifierError::NonFiniteInput { row: row_index });
    }
    Ok(())
}

fn accumulate_classifier_margin<P: ClassificationScalar, T: TreeView<P>>(
    initial: P,
    trees: &[T],
    values: &[P],
    profile: ServingProfile,
) -> Result<P, ClassifierError> {
    accumulate_margin::<P, T>(initial, trees, values, P::target_limit_profile())
        .map_err(|failure| map_score_failure(failure, profile))
}

/// Stable logistic probability for the positive class (`y = 1`).
///
/// `z = exp(-|F|)`, `den = 1 + z`; for `F >= 0` the result is `1 / den` and
/// otherwise `z / den`. The represented result must be finite and within
/// `[0, 1]`; valid saturation to exactly `1` or underflow to exactly `0` is
/// preserved and never clipped.
fn stable_probability<P: ClassificationScalar>(margin: P) -> Result<P, ClassifierError> {
    if !margin.is_finite() {
        return Err(ClassifierError::NumericOverflow {
            phase: "probability",
        });
    }
    let zero = P::zero();
    let one = P::one();
    let z = margin.abs().neg().exp_profile();
    let den = one.add(z);
    let probability = if margin >= zero {
        one.div(den)
    } else {
        z.div(den)
    };
    if !probability.is_finite() || probability < zero || probability > one {
        return Err(ClassifierError::NumericOverflow {
            phase: "probability",
        });
    }
    Ok(probability)
}

fn validate_threshold_f64(value: f64) -> Result<f64, ClassifierError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(ClassifierError::InvalidThreshold { value })
    }
}

fn validate_threshold_f32(value: f32) -> Result<f32, ClassifierError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(ClassifierError::InvalidThreshold {
            value: f64::from(value),
        })
    }
}

fn class_from_probability<P: PartialOrd>(probability: P, threshold: P) -> u8 {
    u8::from(probability >= threshold)
}

#[cfg(test)]
thread_local! {
    static RESERVATION_FAILURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
struct ReservationFailureGuard;

#[cfg(test)]
impl Drop for ReservationFailureGuard {
    fn drop(&mut self) {
        RESERVATION_FAILURE.with(|flag| flag.set(false));
    }
}

#[cfg(test)]
fn arm_reservation_failure() -> ReservationFailureGuard {
    RESERVATION_FAILURE.with(|flag| flag.set(true));
    ReservationFailureGuard
}

#[cfg(test)]
fn consume_reservation_failure() -> bool {
    RESERVATION_FAILURE.with(|flag| {
        let armed = flag.get();
        if armed {
            flag.set(false);
        }
        armed
    })
}

fn reserve_output<T>(output: &mut Vec<T>, len: usize) -> Result<(), ClassifierError> {
    #[cfg(test)]
    if consume_reservation_failure() {
        return Err(ClassifierError::AllocationFailed);
    }
    output
        .try_reserve_exact(len)
        .map_err(|_| ClassifierError::AllocationFailed)
}

fn batched<U>(
    len: usize,
    limit: usize,
    mut evaluate: impl FnMut(usize) -> Result<U, ClassifierError>,
) -> Result<Vec<U>, BatchError> {
    if len > limit {
        return Err(BatchError {
            evaluated_rows: 0,
            row: None,
            cause: ClassifierError::BatchTooLarge {
                requested: len,
                limit,
                evaluated_rows: 0,
            },
        });
    }
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut outputs = Vec::new();
    reserve_output(&mut outputs, len).map_err(|cause| BatchError {
        evaluated_rows: 0,
        row: None,
        cause,
    })?;
    for index in 0..len {
        match evaluate(index) {
            Ok(value) => outputs.push(value),
            Err(cause) => {
                return Err(BatchError {
                    evaluated_rows: index,
                    row: Some(index),
                    cause,
                });
            }
        }
    }
    Ok(outputs)
}

impl GradientBoostingClassifier64 {
    /// Default positive-class probability threshold (`0.5`).
    pub const DEFAULT_THRESHOLD: f64 = 0.5;

    fn predict_margin_row(&self, row: &Vector64, row_index: usize) -> Result<f64, ClassifierError> {
        let values = row.as_slice();
        validate_row::<f64>(self.feature_dimension(), values, row_index)?;
        accumulate_classifier_margin::<f64, DecisionTree64>(
            self.initial_score(),
            self.trees(),
            values,
            ServingProfile::A,
        )
    }

    /// Ordered native Profile A raw margin `F` for one observation.
    ///
    /// The returned margin is the stored initial score followed by one native
    /// `f64` addition per tree in ascending stored round order.
    ///
    /// # Errors
    ///
    /// Returns [`ClassifierError::DimensionMismatch`] first, then
    /// [`ClassifierError::NonFiniteInput`], malformed traversal, non-finite
    /// output or serving-envelope failures. The model is immutable.
    pub fn predict_margin(&self, row: &Vector64) -> Result<f64, ClassifierError> {
        self.predict_margin_row(row, 0)
    }

    /// Positive-class (`y = 1`) probability for one observation.
    ///
    /// Computes the stable native-`f64` logistic transform of the raw margin
    /// without clipping; saturation to `1` and underflow to `0` are valid
    /// represented results.
    ///
    /// # Errors
    ///
    /// Returns every [`predict_margin`](Self::predict_margin) failure, or
    /// [`ClassifierError::NumericOverflow`] with phase `"probability"` if the
    /// transformed probability is not finite or outside `[0, 1]`.
    pub fn predict_probability(&self, row: &Vector64) -> Result<f64, ClassifierError> {
        let margin = self.predict_margin_row(row, 0)?;
        stable_probability::<f64>(margin)
    }

    /// Predicts class `1` iff the returned represented probability is `>=`
    /// `threshold`, otherwise class `0`.
    ///
    /// The threshold is validated first and must be finite and in `[0, 1]`;
    /// positive and negative zero are accepted as zero. Equality is positive,
    /// and saturation/rounding follow the returned probability, which can
    /// differ from the raw-margin sign at the rounding boundary. The default
    /// policy is [`Self::DEFAULT_THRESHOLD`].
    ///
    /// # Errors
    ///
    /// Returns [`ClassifierError::InvalidThreshold`] before any row or model
    /// evaluation, then every [`predict_probability`](Self::predict_probability)
    /// failure.
    pub fn predict_class(&self, row: &Vector64, threshold: f64) -> Result<u8, ClassifierError> {
        let threshold = validate_threshold_f64(threshold)?;
        let probability = self.predict_probability(row)?;
        Ok(class_from_probability(probability, threshold))
    }

    /// Ordered, all-or-nothing grouped Profile A raw margins.
    ///
    /// The effective cap is `min(max_predictions, model max_predictions)` and
    /// is validated before allocation. An empty batch succeeds even when the
    /// effective cap is zero. Rows are evaluated in input order with the same
    /// scalar arithmetic; the first failure drops all partial outputs.
    ///
    /// # Errors
    ///
    /// Returns [`crate::models::trees::gradient_boosting::GradientBoostingClassifierBatchPredictError`] with zero
    /// progress for an oversize request or output reservation failure, or the
    /// first row's scalar failure with its grouped index.
    pub fn predict_margin_batch(
        &self,
        batch: &[Observation<Vector64>],
        max_predictions: usize,
    ) -> Result<Vec<f64>, BatchError> {
        let limit = max_predictions.min(self.max_predictions());
        batched(batch.len(), limit, |index| {
            self.predict_margin_row(batch[index].value(), index)
        })
    }

    /// Ordered, all-or-nothing grouped Profile A positive-class
    /// probabilities.
    ///
    /// # Errors
    ///
    /// Returns [`crate::models::trees::gradient_boosting::GradientBoostingClassifierBatchPredictError`] with the same
    /// cap, allocation and first-row progress contract as
    /// [`predict_margin_batch`](Self::predict_margin_batch).
    pub fn predict_probability_batch(
        &self,
        batch: &[Observation<Vector64>],
        max_predictions: usize,
    ) -> Result<Vec<f64>, BatchError> {
        let limit = max_predictions.min(self.max_predictions());
        batched(batch.len(), limit, |index| {
            let margin = self.predict_margin_row(batch[index].value(), index)?;
            stable_probability::<f64>(margin)
        })
    }

    /// Ordered, all-or-nothing grouped class decisions for one explicit
    /// threshold.
    ///
    /// The threshold is validated before cap, empty-batch or row handling.
    /// Each decision uses the same represented probability and `>=` rule as
    /// [`predict_class`](Self::predict_class).
    ///
    /// # Errors
    ///
    /// Returns [`crate::models::trees::gradient_boosting::GradientBoostingClassifierBatchPredictError`] carrying an
    /// [`ClassifierError::InvalidThreshold`] cause with zero progress for an
    /// invalid threshold, or the same cap, allocation and first-row progress
    /// contract as [`predict_margin_batch`](Self::predict_margin_batch).
    pub fn predict_class_batch(
        &self,
        batch: &[Observation<Vector64>],
        max_predictions: usize,
        threshold: f64,
    ) -> Result<Vec<u8>, BatchError> {
        let threshold = validate_threshold_f64(threshold).map_err(|cause| BatchError {
            evaluated_rows: 0,
            row: None,
            cause,
        })?;
        let limit = max_predictions.min(self.max_predictions());
        batched(batch.len(), limit, |index| {
            let margin = self.predict_margin_row(batch[index].value(), index)?;
            let probability = stable_probability::<f64>(margin)?;
            Ok(class_from_probability(probability, threshold))
        })
    }
}

impl GradientBoostingClassifier {
    /// Default positive-class probability threshold (`0.5`).
    pub const DEFAULT_THRESHOLD: f32 = 0.5;

    fn predict_margin_row(&self, row: &Vector, row_index: usize) -> Result<f32, ClassifierError> {
        let values = row.as_slice();
        validate_row::<f32>(self.feature_dimension(), values, row_index)?;
        accumulate_classifier_margin::<f32, DecisionTree>(
            self.initial_score(),
            self.trees(),
            values,
            self.serving_profile(),
        )
    }

    /// Ordered native Profile C raw margin `F` for one observation.
    ///
    /// The returned margin is the stored initial score followed by one native
    /// `f32` addition per tree in ascending stored round order; no `f64`
    /// widening occurs in the accumulation.
    ///
    /// # Errors
    ///
    /// Returns [`ClassifierError::DimensionMismatch`] first, then
    /// [`ClassifierError::NonFiniteInput`], malformed traversal, non-finite
    /// output or serving-envelope failures. The model is immutable.
    pub fn predict_margin(&self, row: &Vector) -> Result<f32, ClassifierError> {
        self.predict_margin_row(row, 0)
    }

    /// Positive-class (`y = 1`) probability for one observation.
    ///
    /// Computes the stable native-`f32` logistic transform through the pinned
    /// profile-local exponential without clipping; saturation to `1` and
    /// underflow to `0` are valid represented results.
    ///
    /// # Errors
    ///
    /// Returns every [`predict_margin`](Self::predict_margin) failure, or
    /// [`ClassifierError::NumericOverflow`] with phase `"probability"` if the
    /// transformed probability is not finite or outside `[0, 1]`.
    pub fn predict_probability(&self, row: &Vector) -> Result<f32, ClassifierError> {
        let margin = self.predict_margin_row(row, 0)?;
        stable_probability::<f32>(margin)
    }

    /// Predicts class `1` iff the returned represented probability is `>=`
    /// `threshold`, otherwise class `0`.
    ///
    /// The threshold is validated first and must be finite and in `[0, 1]`;
    /// positive and negative zero are accepted as zero. Equality is positive,
    /// and saturation/rounding follow the returned probability, which can
    /// differ from the raw-margin sign at the rounding boundary. The default
    /// policy is [`Self::DEFAULT_THRESHOLD`].
    ///
    /// # Errors
    ///
    /// Returns [`ClassifierError::InvalidThreshold`] before any row or model
    /// evaluation, then every [`predict_probability`](Self::predict_probability)
    /// failure.
    pub fn predict_class(&self, row: &Vector, threshold: f32) -> Result<u8, ClassifierError> {
        let threshold = validate_threshold_f32(threshold)?;
        let probability = self.predict_probability(row)?;
        Ok(class_from_probability(probability, threshold))
    }

    /// Ordered, all-or-nothing grouped Profile C raw margins.
    ///
    /// The effective cap is `min(max_predictions, model max_predictions)` and
    /// is validated before allocation. An empty batch succeeds even when the
    /// effective cap is zero. Rows are evaluated in input order with the same
    /// native `f32` scalar arithmetic; the first failure drops all partial
    /// outputs.
    ///
    /// # Errors
    ///
    /// Returns [`crate::models::trees::gradient_boosting::GradientBoostingClassifierBatchPredictError`] with zero
    /// progress for an oversize request or output reservation failure, or the
    /// first row's scalar failure with its grouped index.
    pub fn predict_margin_batch(
        &self,
        batch: &[Observation<Vector>],
        max_predictions: usize,
    ) -> Result<Vec<f32>, BatchError> {
        let limit = max_predictions.min(self.max_predictions());
        batched(batch.len(), limit, |index| {
            self.predict_margin_row(batch[index].value(), index)
        })
    }

    /// Ordered, all-or-nothing grouped Profile C positive-class
    /// probabilities.
    ///
    /// # Errors
    ///
    /// Returns [`crate::models::trees::gradient_boosting::GradientBoostingClassifierBatchPredictError`] with the same
    /// cap, allocation and first-row progress contract as
    /// [`predict_margin_batch`](Self::predict_margin_batch).
    pub fn predict_probability_batch(
        &self,
        batch: &[Observation<Vector>],
        max_predictions: usize,
    ) -> Result<Vec<f32>, BatchError> {
        let limit = max_predictions.min(self.max_predictions());
        batched(batch.len(), limit, |index| {
            let margin = self.predict_margin_row(batch[index].value(), index)?;
            stable_probability::<f32>(margin)
        })
    }

    /// Ordered, all-or-nothing grouped class decisions for one explicit
    /// threshold.
    ///
    /// The threshold is validated before cap, empty-batch or row handling.
    /// Each decision uses the same represented probability and `>=` rule as
    /// [`predict_class`](Self::predict_class).
    ///
    /// # Errors
    ///
    /// Returns [`crate::models::trees::gradient_boosting::GradientBoostingClassifierBatchPredictError`] carrying an
    /// [`ClassifierError::InvalidThreshold`] cause with zero progress for an
    /// invalid threshold, or the same cap, allocation and first-row progress
    /// contract as [`predict_margin_batch`](Self::predict_margin_batch).
    pub fn predict_class_batch(
        &self,
        batch: &[Observation<Vector>],
        max_predictions: usize,
        threshold: f32,
    ) -> Result<Vec<u8>, BatchError> {
        let threshold = validate_threshold_f32(threshold).map_err(|cause| BatchError {
            evaluated_rows: 0,
            row: None,
            cause,
        })?;
        let limit = max_predictions.min(self.max_predictions());
        batched(batch.len(), limit, |index| {
            let margin = self.predict_margin_row(batch[index].value(), index)?;
            let probability = stable_probability::<f32>(margin)?;
            Ok(class_from_probability(probability, threshold))
        })
    }
}

impl StateModel for GradientBoostingClassifier64 {
    /// The most recent positive-class probability.
    type State = f64;
    /// A single dense observation.
    type Observation = Observation<Vector64>;
    /// Classifier serving failure.
    type Error = ClassifierError;

    fn update(
        &self,
        _state: &Self::State,
        observation: &Self::Observation,
    ) -> Result<Self::State, Self::Error> {
        self.predict_probability(observation.value())
    }
}

impl StateModel for GradientBoostingClassifier {
    /// The most recent positive-class probability.
    type State = f32;
    /// A single dense observation.
    type Observation = Observation<Vector>;
    /// Classifier serving failure.
    type Error = ClassifierError;

    fn update(
        &self,
        _state: &Self::State,
        observation: &Self::Observation,
    ) -> Result<Self::State, Self::Error> {
        self.predict_probability(observation.value())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::trees::decision_tree::{
        DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
    };
    use crate::models::trees::gradient_boosting::classifier::spec::{
        GradientBoostingClassifierSpec32, GradientBoostingClassifierSpec64,
    };
    use crate::models::trees::gradient_boosting::fit_classifier_f32;
    use crate::models::trees::gradient_boosting::fit_classifier_f64;

    fn literal64() -> (Vec<Vector64>, GradientBoostingClassifier64) {
        let features: Vec<Vector64> = (0..4)
            .map(|row| Vector64::from_slice(&[row as f64]))
            .collect();
        let labels = [0u8, 0, 1, 1];
        let spec = GradientBoostingClassifierSpec64::new(2, 1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let model = fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &spec).unwrap();
        (features, model)
    }

    fn literal32() -> (Vec<Vector>, GradientBoostingClassifier) {
        let features: Vec<Vector> = (0..4)
            .map(|row| Vector::from_slice(&[row as f32]))
            .collect();
        let labels = [0u8, 0, 1, 1];
        let spec = GradientBoostingClassifierSpec32::new(2, 1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let model = fit_classifier_f32(&features, &labels, &[0, 1, 2, 3], &spec).unwrap();
        (features, model)
    }

    fn model32_with_initial(initial: f32, trees: Vec<DecisionTree>) -> GradientBoostingClassifier {
        GradientBoostingClassifier::from_serving_parts(1, initial, ServingProfile::C, 16, trees, 0)
    }

    fn leaf64(value: f64) -> DecisionTree64 {
        DecisionTree64::from_validated_parts(1, vec![DecisionTreeNode64::Leaf { value }])
    }

    fn cyclic64() -> DecisionTree64 {
        DecisionTree64::from_validated_parts(
            1,
            vec![
                DecisionTreeNode64::Split {
                    feature_index: 0,
                    threshold: 0.0,
                    left: 1,
                    right: 2,
                },
                DecisionTreeNode64::Split {
                    feature_index: 0,
                    threshold: 0.0,
                    left: 0,
                    right: 2,
                },
                DecisionTreeNode64::Leaf { value: 0.0 },
            ],
        )
    }

    #[test]
    fn literal_scalar_margin_probability_and_class_match_independent_bits() {
        let (features, model) = literal64();
        for (index, row) in features.iter().enumerate() {
            let margin = model.predict_margin(row).unwrap();
            let probability = model.predict_probability(row).unwrap();
            let class = model
                .predict_class(row, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
                .unwrap();
            if index < 2 {
                assert_eq!(margin.to_bits(), 0xbffaf16ac6c59de6);
                assert_eq!(probability.to_bits(), 0x3fc40aa203c08450);
                assert_eq!(class, 0);
            } else {
                assert_eq!(margin.to_bits(), 0x3ffaf16ac6c59de6);
                assert_eq!(probability.to_bits(), 0x3feafd577f0fdeec);
                assert_eq!(class, 1);
            }
        }

        let (features, model) = literal32();
        for (index, row) in features.iter().enumerate() {
            let margin = model.predict_margin(row).unwrap();
            let probability = model.predict_probability(row).unwrap();
            let class = model
                .predict_class(row, GradientBoostingClassifier::DEFAULT_THRESHOLD)
                .unwrap();
            if index < 2 {
                assert_eq!(margin.to_bits(), 0xbfd78b56);
                assert_eq!(probability.to_bits(), 0x3e205511);
                assert_eq!(class, 0);
            } else {
                assert_eq!(margin.to_bits(), 0x3fd78b56);
                assert_eq!(probability.to_bits(), 0x3f57eabc);
                assert_eq!(class, 1);
            }
        }
    }

    #[test]
    fn threshold_validation_precedes_row_evaluation_for_both_profiles() {
        let (features, model) = literal64();
        let row = &features[0];
        let invalid = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -0.25,
            -f64::from_bits(1),
            f64::from_bits(0x3ff0000000000001),
        ];
        for value in invalid {
            let error = model.predict_class(row, value).unwrap_err();
            match error {
                ClassifierError::InvalidThreshold { value: got } => {
                    if value.is_nan() {
                        assert!(got.is_nan());
                    } else {
                        assert_eq!(got.to_bits(), value.to_bits());
                    }
                }
                other => panic!("unexpected error: {other:?}"),
            }
        }
        // Invalid threshold wins over an invalid row.
        let bad_row = Vector64::from_slice(&[0.0, 0.0]);
        assert!(matches!(
            model.predict_class(&bad_row, f64::NAN).unwrap_err(),
            ClassifierError::InvalidThreshold { .. }
        ));

        let (features, model) = literal32();
        let row = &features[0];
        let invalid = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.25,
            -f32::from_bits(1),
            f32::from_bits(0x3f800001),
        ];
        for value in invalid {
            let error = model.predict_class(row, value).unwrap_err();
            match error {
                ClassifierError::InvalidThreshold { value: got } => {
                    if value.is_nan() {
                        assert!(got.is_nan());
                    } else {
                        assert_eq!(got.to_bits(), f64::from(value).to_bits());
                    }
                }
                other => panic!("unexpected error: {other:?}"),
            }
        }
        let bad_row = Vector::from_slice(&[0.0, 0.0]);
        assert!(matches!(
            model.predict_class(&bad_row, f32::NAN).unwrap_err(),
            ClassifierError::InvalidThreshold { .. }
        ));
    }

    #[test]
    fn signed_zero_and_unit_thresholds_are_accepted() {
        let (features, model) = literal64();
        let row = &features[0];
        for threshold in [0.0_f64, -0.0_f64, 1.0_f64, 0.5_f64] {
            assert!(model.predict_class(row, threshold).is_ok());
        }
        // Probability of row 0 is positive; -0.0 threshold classifies 1.
        assert_eq!(model.predict_class(row, -0.0).unwrap(), 1);
        assert_eq!(model.predict_class(row, 1.0).unwrap(), 0);
        assert_eq!(model.predict_class(&features[3], 1.0).unwrap(), 0);

        let (features, model) = literal32();
        let row = &features[0];
        for threshold in [0.0_f32, -0.0_f32, 1.0_f32, 0.5_f32] {
            assert!(model.predict_class(row, threshold).is_ok());
        }
        assert_eq!(model.predict_class(row, -0.0).unwrap(), 1);
        assert_eq!(model.predict_class(row, 1.0).unwrap(), 0);
        assert_eq!(model.predict_class(&features[3], 1.0).unwrap(), 0);
    }

    #[test]
    fn rounded_probability_differs_from_raw_margin_sign_at_threshold_half() {
        let model32 = model32_with_initial(-2.0_f32.powi(-26), Vec::new());
        let row32 = Vector::from_slice(&[0.0_f32]);
        let margin32 = model32.predict_margin(&row32).unwrap();
        assert_eq!(margin32.to_bits(), 0xb2800000);
        assert!(margin32 < 0.0);
        let probability32 = model32.predict_probability(&row32).unwrap();
        assert_eq!(probability32.to_bits(), 0x3f000000);
        assert_eq!(probability32, 0.5);
        assert_eq!(model32.predict_class(&row32, 0.5).unwrap(), 1);

        let margin64 = accumulate_classifier_margin::<f64, DecisionTree64>(
            -2.0_f64.powi(-55),
            &[],
            &[0.0_f64],
            ServingProfile::A,
        )
        .unwrap();
        assert_eq!(margin64.to_bits(), 0xbc80000000000000);
        assert!(margin64 < 0.0);
        let probability64 = stable_probability::<f64>(margin64).unwrap();
        assert_eq!(probability64.to_bits(), 0x3fe0000000000000);
        assert_eq!(class_from_probability(probability64, 0.5_f64), 1);
    }

    #[test]
    fn saturation_and_valid_underflow_preserve_represented_probability() {
        let row = Vector::from_slice(&[0.0_f32]);
        let sat = model32_with_initial(20.0, Vec::new());
        assert_eq!(sat.predict_probability(&row).unwrap().to_bits(), 0x3f800000);
        assert_eq!(sat.predict_class(&row, 1.0).unwrap(), 1);
        assert_eq!(sat.predict_class(&row, 0.5).unwrap(), 1);

        let under = model32_with_initial(-120.0, Vec::new());
        assert_eq!(
            under.predict_probability(&row).unwrap().to_bits(),
            0x00000000
        );
        assert_eq!(under.predict_class(&row, 0.0).unwrap(), 1);
        assert_eq!(under.predict_class(&row, f32::from_bits(1)).unwrap(), 0);

        assert_eq!(
            stable_probability::<f64>(40.0).unwrap().to_bits(),
            0x3ff0000000000000
        );
        // Large positive margins overflow a naive exp(F)/(1+exp(F)) form; the
        // stable form must still saturate to exactly 1.
        assert_eq!(
            stable_probability::<f64>(800.0).unwrap().to_bits(),
            0x3ff0000000000000
        );
        let sat32_extreme = model32_with_initial(120.0, Vec::new());
        assert_eq!(
            sat32_extreme.predict_probability(&row).unwrap().to_bits(),
            0x3f800000
        );
        assert_eq!(sat32_extreme.predict_class(&row, 1.0).unwrap(), 1);
        let zero64 = stable_probability::<f64>(-800.0).unwrap();
        assert_eq!(zero64.to_bits(), 0x0000000000000000);
        assert_eq!(class_from_probability(zero64, 0.0_f64), 1);
        assert_eq!(class_from_probability(zero64, f64::from_bits(1)), 0);
    }

    #[test]
    fn threshold_equality_and_adjacent_representable_values_are_positive() {
        let (features, model) = literal64();
        let probability = model.predict_probability(&features[0]).unwrap();
        let bits = probability.to_bits();
        let predecessor = if probability == 0.0 {
            0.0_f64
        } else {
            f64::from_bits(bits - 1)
        };
        let successor = if probability == 1.0 {
            1.0_f64
        } else {
            f64::from_bits(bits + 1)
        };
        assert_eq!(model.predict_class(&features[0], predecessor).unwrap(), 1);
        assert_eq!(model.predict_class(&features[0], probability).unwrap(), 1);
        assert_eq!(model.predict_class(&features[0], successor).unwrap(), 0);

        let (features, model) = literal32();
        let probability = model.predict_probability(&features[0]).unwrap();
        let bits = probability.to_bits();
        let predecessor = if probability == 0.0 {
            0.0_f32
        } else {
            f32::from_bits(bits - 1)
        };
        let successor = if probability == 1.0 {
            1.0_f32
        } else {
            f32::from_bits(bits + 1)
        };
        assert_eq!(model.predict_class(&features[0], predecessor).unwrap(), 1);
        assert_eq!(model.predict_class(&features[0], probability).unwrap(), 1);
        assert_eq!(model.predict_class(&features[0], successor).unwrap(), 0);
    }

    #[test]
    fn dimension_then_nonfinite_input_precedes_traversal_for_both_profiles() {
        let (_, model) = literal64();
        assert_eq!(
            model
                .predict_margin(&Vector64::from_slice(&[f64::NAN, 0.0]))
                .unwrap_err(),
            ClassifierError::DimensionMismatch {
                expected: 1,
                actual: 2
            }
        );
        assert_eq!(
            model
                .predict_margin(&Vector64::from_slice(&[f64::NAN]))
                .unwrap_err(),
            ClassifierError::NonFiniteInput { row: 0 }
        );
        assert_eq!(
            model
                .predict_probability(&Vector64::from_slice(&[f64::INFINITY]))
                .unwrap_err(),
            ClassifierError::NonFiniteInput { row: 0 }
        );

        let (_, model) = literal32();
        assert_eq!(
            model
                .predict_margin(&Vector::from_slice(&[f32::NAN, 0.0]))
                .unwrap_err(),
            ClassifierError::DimensionMismatch {
                expected: 1,
                actual: 2
            }
        );
        assert_eq!(
            model
                .predict_margin(&Vector::from_slice(&[f32::NAN]))
                .unwrap_err(),
            ClassifierError::NonFiniteInput { row: 0 }
        );
    }

    #[test]
    fn margin_helper_maps_initial_round_and_envelope_failures_for_both_profiles() {
        let row64 = [0.0_f64];
        assert_eq!(
            accumulate_classifier_margin::<f64, DecisionTree64>(
                f64::NAN,
                &[],
                &row64,
                ServingProfile::A
            )
            .unwrap_err(),
            ClassifierError::NonFiniteOutput { round: 0 }
        );
        let initial64 = 2.0_f64.powi(401);
        assert_eq!(
            accumulate_classifier_margin::<f64, DecisionTree64>(
                initial64,
                &[],
                &row64,
                ServingProfile::A
            )
            .unwrap_err(),
            ClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::A,
                field: crate::models::trees::gradient_boosting::ServingField::InitialScore,
                round: 0,
                value: initial64
            }
        );
        let prediction64 = 2.0_f64.powi(401);
        let trees64 = [leaf64(prediction64)];
        assert_eq!(
            accumulate_classifier_margin::<f64, DecisionTree64>(
                0.0,
                &trees64,
                &row64,
                ServingProfile::A
            )
            .unwrap_err(),
            ClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::A,
                field: crate::models::trees::gradient_boosting::ServingField::Prediction,
                round: 0,
                value: prediction64
            }
        );
        assert_eq!(
            accumulate_classifier_margin::<f64, DecisionTree64>(
                0.0,
                &[cyclic64()],
                &row64,
                ServingProfile::A
            )
            .unwrap_err(),
            ClassifierError::MalformedTraversal
        );

        let row32 = [0.0_f32];
        let initial32 = 2.0_f32.powi(41);
        assert_eq!(
            accumulate_classifier_margin::<f32, DecisionTree>(
                initial32,
                &[],
                &row32,
                ServingProfile::C
            )
            .unwrap_err(),
            ClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::C,
                field: crate::models::trees::gradient_boosting::ServingField::InitialScore,
                round: 0,
                value: f64::from(initial32)
            }
        );
        let prediction32 = 2.0_f32.powi(41);
        let leaf32 = DecisionTree::from_validated_parts(
            1,
            vec![DecisionTreeNode::Leaf {
                value: prediction32,
            }],
        );
        assert_eq!(
            accumulate_classifier_margin::<f32, DecisionTree>(
                0.0,
                &[leaf32],
                &row32,
                ServingProfile::C
            )
            .unwrap_err(),
            ClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::C,
                field: crate::models::trees::gradient_boosting::ServingField::Prediction,
                round: 0,
                value: f64::from(prediction32)
            }
        );
        let cyclic32 = DecisionTree::from_validated_parts(
            1,
            vec![
                DecisionTreeNode::Split {
                    feature_index: 0,
                    threshold: 0.0,
                    left: 1,
                    right: 2,
                },
                DecisionTreeNode::Split {
                    feature_index: 0,
                    threshold: 0.0,
                    left: 0,
                    right: 2,
                },
                DecisionTreeNode::Leaf { value: 0.0 },
            ],
        );
        assert_eq!(
            accumulate_classifier_margin::<f32, DecisionTree>(
                0.0,
                &[cyclic32],
                &row32,
                ServingProfile::C
            )
            .unwrap_err(),
            ClassifierError::MalformedTraversal
        );

        assert_eq!(
            map_score_failure::<f64>(ScoreFailure::NonFiniteRound { round: 3 }, ServingProfile::A),
            ClassifierError::NonFiniteOutput { round: 3 }
        );
        assert_eq!(
            map_score_failure::<f32>(ScoreFailure::NonFiniteRound { round: 2 }, ServingProfile::C),
            ClassifierError::NonFiniteOutput { round: 2 }
        );
    }

    fn obs64(features: &[Vector64]) -> Vec<Observation<Vector64>> {
        features.iter().cloned().map(Observation::new).collect()
    }

    fn obs32(features: &[Vector]) -> Vec<Observation<Vector>> {
        features.iter().cloned().map(Observation::new).collect()
    }

    fn capped64(max_predictions: usize) -> (Vec<Vector64>, GradientBoostingClassifier64) {
        let features: Vec<Vector64> = (0..4)
            .map(|row| Vector64::from_slice(&[row as f64]))
            .collect();
        let labels = [0u8, 0, 1, 1];
        let mut spec = GradientBoostingClassifierSpec64::new(2, 1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        spec.max_predictions = max_predictions;
        let model = fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &spec).unwrap();
        (features, model)
    }

    #[test]
    fn grouped_scalar_and_statemodel_are_bitwise_equal_for_both_profiles() {
        let (features, model) = literal64();
        let snapshot = model.clone();
        let batch = obs64(&features);
        let margins = model.predict_margin_batch(&batch, 16).unwrap();
        let probabilities = model.predict_probability_batch(&batch, 16).unwrap();
        let classes = model
            .predict_class_batch(&batch, 16, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
            .unwrap();
        for (index, row) in features.iter().enumerate() {
            assert_eq!(
                margins[index].to_bits(),
                model.predict_margin(row).unwrap().to_bits()
            );
            assert_eq!(
                probabilities[index].to_bits(),
                model.predict_probability(row).unwrap().to_bits()
            );
            assert_eq!(
                classes[index],
                model
                    .predict_class(row, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
                    .unwrap()
            );
            for prior in [
                0.0_f64,
                -0.0_f64,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                7.5,
            ] {
                let state = model
                    .update(&prior, &Observation::new(row.clone()))
                    .unwrap();
                assert_eq!(state.to_bits(), probabilities[index].to_bits());
            }
        }
        assert_eq!(model.predict_margin_batch(&batch, 16).unwrap(), margins);
        assert_eq!(
            model.predict_probability_batch(&batch, 16).unwrap(),
            probabilities
        );
        assert_eq!(model.predict_class_batch(&batch, 16, 0.25).unwrap()[0], 0);
        assert_eq!(model.predict_class_batch(&batch, 16, 0.25).unwrap()[2], 1);
        assert_eq!(model.predict_class_batch(&batch, 16, 0.75).unwrap()[2], 1);
        assert_eq!(model, snapshot);

        let (features, model) = literal32();
        let snapshot = model.clone();
        let batch = obs32(&features);
        let margins = model.predict_margin_batch(&batch, 16).unwrap();
        let probabilities = model.predict_probability_batch(&batch, 16).unwrap();
        let classes = model
            .predict_class_batch(&batch, 16, GradientBoostingClassifier::DEFAULT_THRESHOLD)
            .unwrap();
        for (index, row) in features.iter().enumerate() {
            assert_eq!(
                margins[index].to_bits(),
                model.predict_margin(row).unwrap().to_bits()
            );
            assert_eq!(
                probabilities[index].to_bits(),
                model.predict_probability(row).unwrap().to_bits()
            );
            assert_eq!(
                classes[index],
                model
                    .predict_class(row, GradientBoostingClassifier::DEFAULT_THRESHOLD)
                    .unwrap()
            );
            for prior in [
                0.0_f32,
                -0.0_f32,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                7.5,
            ] {
                let state = model
                    .update(&prior, &Observation::new(row.clone()))
                    .unwrap();
                assert_eq!(state.to_bits(), probabilities[index].to_bits());
            }
        }
        assert_eq!(model.predict_class_batch(&batch, 16, 0.25).unwrap()[0], 0);
        assert_eq!(model.predict_class_batch(&batch, 16, 0.25).unwrap()[2], 1);
        assert_eq!(model.predict_class_batch(&batch, 16, 0.75).unwrap()[2], 1);
        assert_eq!(model, snapshot);
    }

    #[test]
    fn grouped_cap_empty_oversize_and_threshold_precedence() {
        let (features, model) = literal64();
        let batch = obs64(&features);
        let empty: Vec<Observation<Vector64>> = Vec::new();
        assert!(model.predict_margin_batch(&empty, 0).unwrap().is_empty());
        assert!(
            model
                .predict_probability_batch(&empty, 0)
                .unwrap()
                .is_empty()
        );
        assert!(
            model
                .predict_class_batch(&empty, 0, 0.5)
                .unwrap()
                .is_empty()
        );
        let invalid_threshold = model.predict_class_batch(&empty, 0, f64::NAN).unwrap_err();
        assert_eq!(invalid_threshold.evaluated_rows, 0);
        assert_eq!(invalid_threshold.row, None);
        assert!(matches!(
            invalid_threshold.cause,
            ClassifierError::InvalidThreshold { value } if value.is_nan()
        ));
        let oversize = model.predict_margin_batch(&batch[..1], 0).unwrap_err();
        assert_eq!(
            oversize,
            BatchError {
                evaluated_rows: 0,
                row: None,
                cause: ClassifierError::BatchTooLarge {
                    requested: 1,
                    limit: 0,
                    evaluated_rows: 0
                }
            }
        );
        // Invalid threshold precedes oversize.
        let threshold_over_oversize = model.predict_class_batch(&batch[..2], 1, 1.5).unwrap_err();
        assert_eq!(threshold_over_oversize.evaluated_rows, 0);
        assert!(matches!(
            threshold_over_oversize.cause,
            ClassifierError::InvalidThreshold { .. }
        ));
        // Invalid threshold precedes invalid row.
        let bad = vec![
            Observation::new(Vector64::from_slice(&[f64::NAN])),
            Observation::new(Vector64::from_slice(&[0.0])),
        ];
        let threshold_over_row = model
            .predict_class_batch(&bad, 16, f64::INFINITY)
            .unwrap_err();
        assert!(matches!(
            threshold_over_row.cause,
            ClassifierError::InvalidThreshold { .. }
        ));
        // Caller cap smaller than model cap.
        let caller_capped = model.predict_margin_batch(&batch[..2], 1).unwrap_err();
        assert_eq!(
            caller_capped.cause,
            ClassifierError::BatchTooLarge {
                requested: 2,
                limit: 1,
                evaluated_rows: 0
            }
        );
        // Equal caps allow exact-length request.
        assert_eq!(model.predict_margin_batch(&batch[..1], 1).unwrap().len(), 1);

        // Model cap smaller than caller cap.
        let (features, capped) = capped64(1);
        let batch = obs64(&features);
        assert_eq!(capped.max_predictions(), 1);
        let row_capped = capped.predict_margin_batch(&batch[..2], 16).unwrap_err();
        assert_eq!(
            row_capped.cause,
            ClassifierError::BatchTooLarge {
                requested: 2,
                limit: 1,
                evaluated_rows: 0
            }
        );
        assert_eq!(
            capped.predict_margin_batch(&batch[..1], 16).unwrap().len(),
            1
        );

        let model32 = model32_with_initial(0.5, Vec::new());
        let row32 = vec![Observation::new(Vector::from_slice(&[0.0_f32]))];
        let empty32: Vec<Observation<Vector>> = Vec::new();
        assert!(
            model32
                .predict_margin_batch(&empty32, 0)
                .unwrap()
                .is_empty()
        );
        assert!(model32.predict_class_batch(&empty32, 0, f32::NAN).is_err());
        assert_eq!(
            model32.predict_margin_batch(&row32, 0).unwrap_err().cause,
            ClassifierError::BatchTooLarge {
                requested: 1,
                limit: 0,
                evaluated_rows: 0
            }
        );
        let capped32 = GradientBoostingClassifier::from_serving_parts(
            1,
            0.0,
            ServingProfile::C,
            1,
            Vec::new(),
            0,
        );
        assert_eq!(capped32.predict_margin_batch(&row32, 16).unwrap().len(), 1);
        assert_eq!(
            capped32
                .predict_margin_batch(&[row32[0].clone(), row32[0].clone()], 16)
                .unwrap_err()
                .cause,
            ClassifierError::BatchTooLarge {
                requested: 2,
                limit: 1,
                evaluated_rows: 0
            }
        );
    }

    #[test]
    fn grouped_progress_first_failure_and_partial_discard() {
        let (features, model) = literal64();
        let bad = Observation::new(Vector64::from_slice(&[f64::NAN]));
        let wrong_dim = Observation::new(Vector64::from_slice(&[0.0, 0.0]));
        let batch = vec![
            Observation::new(features[0].clone()),
            bad.clone(),
            Observation::new(features[2].clone()),
        ];
        let failure = model.predict_margin_batch(&batch, 16).unwrap_err();
        assert_eq!(
            failure,
            BatchError {
                evaluated_rows: 1,
                row: Some(1),
                cause: ClassifierError::NonFiniteInput { row: 1 }
            }
        );
        let failure = model.predict_probability_batch(&batch, 16).unwrap_err();
        assert_eq!(failure.evaluated_rows, 1);
        assert_eq!(failure.cause, ClassifierError::NonFiniteInput { row: 1 });
        let failure = model.predict_class_batch(&batch, 16, 0.5).unwrap_err();
        assert_eq!(failure.evaluated_rows, 1);
        assert_eq!(failure.cause, ClassifierError::NonFiniteInput { row: 1 });

        // Multiple invalid rows preserve the first failure.
        let multi = vec![
            Observation::new(features[0].clone()),
            Observation::new(features[1].clone()),
            Observation::new(Vector64::from_slice(&[f64::INFINITY])),
            bad.clone(),
        ];
        let failure = model.predict_margin_batch(&multi, 16).unwrap_err();
        assert_eq!(failure.evaluated_rows, 2);
        assert_eq!(failure.row, Some(2));
        assert_eq!(failure.cause, ClassifierError::NonFiniteInput { row: 2 });

        // Row 0 and later-row dimension failures report their grouped index.
        let first_dim = model
            .predict_margin_batch(
                &[wrong_dim.clone(), Observation::new(features[0].clone())],
                16,
            )
            .unwrap_err();
        assert_eq!(
            first_dim,
            BatchError {
                evaluated_rows: 0,
                row: Some(0),
                cause: ClassifierError::DimensionMismatch {
                    expected: 1,
                    actual: 2
                }
            }
        );
        let later_dim = model
            .predict_margin_batch(&[Observation::new(features[0].clone()), wrong_dim], 16)
            .unwrap_err();
        assert_eq!(later_dim.evaluated_rows, 1);
        assert_eq!(later_dim.row, Some(1));
        assert_eq!(
            later_dim.cause,
            ClassifierError::DimensionMismatch {
                expected: 1,
                actual: 2
            }
        );

        let (features, model) = literal32();
        let bad = Observation::new(Vector::from_slice(&[f32::NAN]));
        let batch = vec![
            Observation::new(features[0].clone()),
            Observation::new(features[1].clone()),
            bad,
        ];
        let failure = model.predict_margin_batch(&batch, 16).unwrap_err();
        assert_eq!(failure.evaluated_rows, 2);
        assert_eq!(failure.row, Some(2));
        assert_eq!(failure.cause, ClassifierError::NonFiniteInput { row: 2 });
        let failure = model.predict_class_batch(&batch, 16, 0.5).unwrap_err();
        assert_eq!(failure.evaluated_rows, 2);
        assert_eq!(failure.cause, ClassifierError::NonFiniteInput { row: 2 });
    }

    #[test]
    fn grouped_allocation_failure_is_zero_progress_and_retryable() {
        let (features, model) = literal64();
        let snapshot = model.clone();
        let batch = obs64(&features);
        let expected_margin = model.predict_margin_batch(&batch, 16).unwrap();
        let expected_probability = model.predict_probability_batch(&batch, 16).unwrap();
        let expected_class = model.predict_class_batch(&batch, 16, 0.5).unwrap();
        {
            let _guard = arm_reservation_failure();
            let failure = model.predict_margin_batch(&batch, 16).unwrap_err();
            assert_eq!(
                failure,
                BatchError {
                    evaluated_rows: 0,
                    row: None,
                    cause: ClassifierError::AllocationFailed
                }
            );
        }
        assert_eq!(
            model.predict_margin_batch(&batch, 16).unwrap(),
            expected_margin
        );
        {
            let _guard = arm_reservation_failure();
            let failure = model.predict_probability_batch(&batch, 16).unwrap_err();
            assert_eq!(failure.evaluated_rows, 0);
            assert_eq!(failure.row, None);
            assert_eq!(failure.cause, ClassifierError::AllocationFailed);
        }
        {
            let _guard = arm_reservation_failure();
            let failure = model.predict_class_batch(&batch, 16, 0.5).unwrap_err();
            assert_eq!(failure.evaluated_rows, 0);
            assert_eq!(failure.row, None);
            assert_eq!(failure.cause, ClassifierError::AllocationFailed);
        }
        assert_eq!(
            model.predict_probability_batch(&batch, 16).unwrap(),
            expected_probability
        );
        assert_eq!(
            model.predict_class_batch(&batch, 16, 0.5).unwrap(),
            expected_class
        );
        // Scalar serving allocates nothing and is unaffected by the armed guard.
        {
            let _guard = arm_reservation_failure();
            assert_eq!(
                model.predict_margin(&features[0]).unwrap().to_bits(),
                expected_margin[0].to_bits()
            );
        }
        // Oversize rejection and empty requests occur before reservation, so an
        // armed reservation failure must not change those outcomes.
        {
            let _guard = arm_reservation_failure();
            assert_eq!(
                model.predict_margin_batch(&batch[..2], 1).unwrap_err(),
                BatchError {
                    evaluated_rows: 0,
                    row: None,
                    cause: ClassifierError::BatchTooLarge {
                        requested: 2,
                        limit: 1,
                        evaluated_rows: 0
                    }
                }
            );
        }
        {
            let _guard = arm_reservation_failure();
            let empty: Vec<Observation<Vector64>> = Vec::new();
            assert!(model.predict_margin_batch(&empty, 0).unwrap().is_empty());
        }
        assert_eq!(model, snapshot);

        let model32 = model32_with_initial(0.5, Vec::new());
        let batch32 = vec![
            Observation::new(Vector::from_slice(&[0.0_f32])),
            Observation::new(Vector::from_slice(&[1.0_f32])),
        ];
        {
            let _guard = arm_reservation_failure();
            let failure = model32.predict_margin_batch(&batch32, 16).unwrap_err();
            assert_eq!(failure.evaluated_rows, 0);
            assert_eq!(failure.cause, ClassifierError::AllocationFailed);
        }
        assert_eq!(model32.predict_margin_batch(&batch32, 16).unwrap().len(), 2);
    }

    #[test]
    fn state_model_ignores_prior_state_and_preserves_failures_and_model() {
        let (features, model) = literal64();
        let snapshot = model.clone();
        let observation = Observation::new(features[2].clone());
        let expected = model.predict_probability(&features[2]).unwrap();
        for prior in [
            0.0_f64,
            -0.0_f64,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -9.0,
            291.0,
        ] {
            let local_prior = prior;
            let state = model.update(&local_prior, &observation).unwrap();
            assert_eq!(state.to_bits(), expected.to_bits());
            assert_eq!(local_prior.to_bits(), prior.to_bits());
        }
        let first = model.update(&0.0, &observation).unwrap();
        let second = model.update(&123.0, &observation).unwrap();
        assert_eq!(first.to_bits(), second.to_bits());
        assert_eq!(first.to_bits(), expected.to_bits());

        let bad = Observation::new(Vector64::from_slice(&[f64::NAN]));
        let prior = 4.5_f64;
        let error = model.update(&prior, &bad).unwrap_err();
        assert_eq!(error, model.predict_probability(bad.value()).unwrap_err());
        assert_eq!(prior.to_bits(), 4.5_f64.to_bits());
        assert_eq!(
            model.update(&prior, &observation).unwrap().to_bits(),
            expected.to_bits()
        );
        assert_eq!(model, snapshot);

        let (features, model) = literal32();
        let snapshot = model.clone();
        let observation = Observation::new(features[2].clone());
        let expected = model.predict_probability(&features[2]).unwrap();
        for prior in [
            0.0_f32,
            -0.0_f32,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -9.0,
            291.0,
        ] {
            assert_eq!(
                model.update(&prior, &observation).unwrap().to_bits(),
                expected.to_bits()
            );
        }
        let bad = Observation::new(Vector::from_slice(&[f32::NAN]));
        let prior = 4.5_f32;
        let error = model.update(&prior, &bad).unwrap_err();
        assert_eq!(error, model.predict_probability(bad.value()).unwrap_err());
        assert_eq!(prior.to_bits(), 4.5_f32.to_bits());
        assert_eq!(model, snapshot);
    }

    #[test]
    fn classifier_margin_uses_ascending_native_accumulation() {
        let big64 = 2.0_f64.powi(53);
        let trees64 = vec![leaf64(big64), leaf64(1.0), leaf64(1.0)];
        let ascending64 = accumulate_classifier_margin::<f64, DecisionTree64>(
            0.0,
            &trees64,
            &[0.0_f64],
            ServingProfile::A,
        )
        .unwrap();
        let reversed64: Vec<DecisionTree64> = trees64.iter().rev().cloned().collect();
        let reversed_result = accumulate_classifier_margin::<f64, DecisionTree64>(
            0.0,
            &reversed64,
            &[0.0_f64],
            ServingProfile::A,
        )
        .unwrap();
        assert_eq!(ascending64.to_bits(), big64.to_bits());
        assert_eq!(reversed_result.to_bits(), (big64 + 2.0).to_bits());
        assert_ne!(ascending64.to_bits(), reversed_result.to_bits());

        let leaf32 = |value: f32| {
            DecisionTree::from_validated_parts(1, vec![DecisionTreeNode::Leaf { value }])
        };
        let big32 = 2.0_f32.powi(24);
        let trees32 = vec![leaf32(big32), leaf32(1.0), leaf32(1.0)];
        let ascending32 = accumulate_classifier_margin::<f32, DecisionTree>(
            0.0,
            &trees32,
            &[0.0_f32],
            ServingProfile::C,
        )
        .unwrap();
        let reversed32: Vec<DecisionTree> = trees32.iter().rev().cloned().collect();
        let reversed32_result = accumulate_classifier_margin::<f32, DecisionTree>(
            0.0,
            &reversed32,
            &[0.0_f32],
            ServingProfile::C,
        )
        .unwrap();
        assert_eq!(ascending32.to_bits(), big32.to_bits());
        assert_eq!(reversed32_result.to_bits(), (big32 + 2.0).to_bits());
        assert_ne!(ascending32.to_bits(), reversed32_result.to_bits());
    }

    #[test]
    fn intermediate_envelope_failure_reports_earliest_round_without_containment() {
        let row64 = [0.0_f64];
        let limit64 = 2.0_f64.powi(400);
        let exceed64 = 2.0_f64.powi(401);
        let trees64 = [leaf64(exceed64), leaf64(-exceed64)];
        assert_eq!(
            accumulate_classifier_margin::<f64, DecisionTree64>(
                0.0,
                &trees64,
                &row64,
                ServingProfile::A
            ),
            Err(ClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::A,
                field: crate::models::trees::gradient_boosting::ServingField::Prediction,
                round: 0,
                value: exceed64
            })
        );
        let _ = limit64;

        let row32 = [0.0_f32];
        let exceed32 = 2.0_f32.powi(41);
        let leaf32 = |value: f32| {
            DecisionTree::from_validated_parts(1, vec![DecisionTreeNode::Leaf { value }])
        };
        let trees32 = [leaf32(exceed32), leaf32(-exceed32)];
        assert_eq!(
            accumulate_classifier_margin::<f32, DecisionTree>(
                0.0,
                &trees32,
                &row32,
                ServingProfile::C
            ),
            Err(ClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::C,
                field: crate::models::trees::gradient_boosting::ServingField::Prediction,
                round: 0,
                value: f64::from(exceed32)
            })
        );
    }

    #[test]
    fn profile_c_negative_tail_minus_100_preserves_positive_subnormal_probability() {
        // Existing crate-private Profile C fixture drives the actual public
        // probability path: z = expf(-abs(F)), den = fl32(1 + z), p = fl32(z / den).
        let model32 = model32_with_initial(-100.0_f32, Vec::new());
        let row32 = Vector::from_slice(&[0.0_f32]);
        let probability = model32.predict_probability(&row32).unwrap();
        assert_eq!(probability.to_bits(), 0x0000001b);
        assert!(probability.is_finite());
        assert!(probability > 0.0);
        assert!(probability.is_subnormal());
        assert!(!probability.is_normal());
        assert_eq!(probability.to_bits() & 0x007f_ffff, 0x0000_001b);
        assert_eq!((probability.to_bits() >> 23) & 0xff, 0);
        assert_eq!(probability, 27.0_f32 * f32::from_bits(1));
        // Unstable 1/(1+expf(100)) overflows to 0, flushing subnormals yields 0,
        // and positive floors change the bits; exact 0x0000001b and threshold
        // equality preserve this legitimate positive subnormal.
        assert_eq!(model32.predict_class(&row32, 0.0).unwrap(), 1);
        assert_eq!(model32.predict_class(&row32, -0.0).unwrap(), 1);
        assert_eq!(model32.predict_class(&row32, probability).unwrap(), 1);
        assert_eq!(
            model32
                .predict_class(&row32, f32::from_bits(0x0000001c))
                .unwrap(),
            0
        );
        assert_eq!(
            model32
                .predict_class(&row32, f32::from_bits(0x0000001a))
                .unwrap(),
            1
        );
        assert_eq!(
            stable_probability::<f32>(-100.0).unwrap().to_bits(),
            0x0000001b
        );
    }

    #[test]
    fn profile_a_negative_tail_minus_100_is_positive_normal_probability() {
        // Profile A has no public constructed-model path for arbitrary margins;
        // this is a helper-level control through shared raw-margin accumulation
        // and production stable_probability/class_from_probability.
        let margin = accumulate_classifier_margin::<f64, DecisionTree64>(
            -100.0_f64,
            &[],
            &[0.0_f64],
            ServingProfile::A,
        )
        .unwrap();
        assert_eq!(margin.to_bits(), (-100.0_f64).to_bits());
        let probability = stable_probability::<f64>(margin).unwrap();
        assert_eq!(probability.to_bits(), 0x36ea8c1f14e2af5d);
        assert!(probability.is_finite());
        assert!(probability > 0.0);
        assert!(probability.is_normal());
        assert!(!probability.is_subnormal());
        assert!(probability > f64::MIN_POSITIVE);
        assert_eq!(
            stable_probability::<f64>(-100.0).unwrap().to_bits(),
            0x36ea8c1f14e2af5d
        );
        assert_eq!(class_from_probability(probability, 0.0_f64), 1);
        assert_eq!(class_from_probability(probability, -0.0_f64), 1);
        assert_eq!(class_from_probability(probability, probability), 1);
        let successor = f64::from_bits(probability.to_bits() + 1);
        assert!(successor.is_finite() && successor <= 1.0);
        assert_eq!(class_from_probability(probability, successor), 0);
        let predecessor = f64::from_bits(probability.to_bits() - 1);
        assert!(predecessor >= 0.0);
        assert_eq!(class_from_probability(probability, predecessor), 1);
    }

    #[test]
    fn profile_a_saturated_probability_equality_selects_class_one() {
        let probability = stable_probability::<f64>(800.0).unwrap();
        assert_eq!(probability.to_bits(), 0x3ff0000000000000);
        assert_eq!(probability, 1.0_f64);
        assert_eq!(class_from_probability(probability, 1.0_f64), 1);
        assert_eq!(class_from_probability(probability, 0.5_f64), 1);
        assert_eq!(class_from_probability(probability, 0.0_f64), 1);
        assert_eq!(
            stable_probability::<f64>(40.0).unwrap().to_bits(),
            0x3ff0000000000000
        );
    }
}
