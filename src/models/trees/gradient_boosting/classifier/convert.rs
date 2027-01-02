//! Checked Profile A to Profile B serving conversion (IP-13).
//!
//! An immutable fitted Profile A classifier (`f64` state) is converted into an
//! independent Profile B serving snapshot (`f32` state) without refitting,
//! recomputing parameters, changing tree structure or mutating the source.
//!
//! Conversion order is fixed: the initial score is validated and narrowed
//! first, then the candidate tree slots are reserved, then each round in
//! ascending order, and within each tree each stored node in pre-order. Every
//! value is narrowed to `f32` with round-to-nearest-even through the shared
//! policy-neutral foundation helper after the classifier-local finite pre-cast
//! range guard. Non-finite sources, finite sources outside the finite `f32`
//! range, and finite nonzero sources that narrow to signed zero are rejected.
//! Signed zero bit patterns and representable nonzero subnormals are accepted.
//! Initial-score and leaf values are held to the Profile B `2^40` score
//! envelope immediately after narrowing; split thresholds are narrowed with the
//! same failure policy but are exempt from that score envelope.
//!
//! A failed conversion returns the exact typed error, drops any partially
//! constructed candidate storage and leaves the source unchanged. A successful
//! conversion returns a complete independent Profile B model through the
//! crate-private serving constructor.

use std::mem::size_of;

use crate::foundation::numerical::narrowing::{Narrowing, NarrowingError, narrow_f64};
use crate::models::trees::decision_tree::{DecisionTree, DecisionTreeNode, DecisionTreeNode64};

use super::super::error::{ConversionField, ServingField, ServingProfile};
use super::super::spec::B_SERVING_MAX_ABS_LOG2;
use super::error::{GradientBoostingClassifierConversionError, GradientBoostingClassifierError};
use super::fit::{GradientBoostingClassifier, GradientBoostingClassifier64};
use super::memory;

fn serving_envelope_limit() -> f32 {
    2.0_f32.powi(B_SERVING_MAX_ABS_LOG2)
}

fn narrow_conversion_value(
    value: f64,
    round: usize,
    node: Option<usize>,
    field: ConversionField,
) -> Result<f32, GradientBoostingClassifierError> {
    if !value.is_finite() {
        return Err(GradientBoostingClassifierError::ConversionSourceNonFinite {
            round,
            node,
            field,
        });
    }
    if value.abs() > f64::from(f32::MAX) {
        return Err(GradientBoostingClassifierError::ConversionOverflow { round, node, field });
    }
    match narrow_f64(value) {
        Ok(Narrowing::Value(converted)) => Ok(converted),
        Ok(Narrowing::Underflow(_)) => {
            Err(GradientBoostingClassifierError::ConversionUnderflow { round, node, field })
        }
        Err(NarrowingError::SourceNonFinite) => {
            Err(GradientBoostingClassifierError::ConversionSourceNonFinite { round, node, field })
        }
        Err(NarrowingError::Overflow) => {
            Err(GradientBoostingClassifierError::ConversionOverflow { round, node, field })
        }
    }
}

fn check_score_envelope(
    value: f32,
    field: ServingField,
    round: usize,
) -> Result<(), GradientBoostingClassifierError> {
    if value.abs() > serving_envelope_limit() {
        return Err(GradientBoostingClassifierError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field,
            round,
            value: f64::from(value),
        });
    }
    Ok(())
}

fn convert_initial_score(initial_score: f64) -> Result<f32, GradientBoostingClassifierError> {
    let converted = narrow_conversion_value(initial_score, 0, None, ConversionField::InitialScore)?;
    check_score_envelope(converted, ServingField::InitialScore, 0)?;
    Ok(converted)
}

#[cfg(test)]
mod test_hooks {
    use std::cell::Cell;

    thread_local! {
        static FAIL_AT_RESERVATION: Cell<Option<usize>> = const { Cell::new(None) };
    }

    pub(super) struct FailAtReservationGuard;

    impl Drop for FailAtReservationGuard {
        fn drop(&mut self) {
            FAIL_AT_RESERVATION.with(|slot| slot.set(None));
        }
    }

    pub(super) fn arm_fail_at(reservation: usize) -> FailAtReservationGuard {
        FAIL_AT_RESERVATION.with(|slot| slot.set(Some(reservation)));
        FailAtReservationGuard
    }

    pub(super) fn take_failure(reservation: usize) -> bool {
        FAIL_AT_RESERVATION.with(|slot| match slot.get() {
            Some(target) if target == reservation => {
                slot.set(None);
                true
            }
            _ => false,
        })
    }
}

fn reserve_capacity<T>(
    target: &mut Vec<T>,
    additional: usize,
    reservation: usize,
) -> Result<(), GradientBoostingClassifierError> {
    #[cfg(test)]
    {
        if test_hooks::take_failure(reservation) {
            return Err(GradientBoostingClassifierError::AllocationFailed);
        }
    }
    #[cfg(not(test))]
    let _ = reservation;
    target
        .try_reserve_exact(additional)
        .map_err(|_| GradientBoostingClassifierError::AllocationFailed)?;
    Ok(())
}

fn convert_node(
    node: &DecisionTreeNode64,
    round: usize,
    node_index: usize,
) -> Result<DecisionTreeNode, GradientBoostingClassifierError> {
    match node {
        DecisionTreeNode64::Split {
            feature_index,
            threshold,
            left,
            right,
        } => {
            let threshold = narrow_conversion_value(
                *threshold,
                round,
                Some(node_index),
                ConversionField::Threshold,
            )?;
            Ok(DecisionTreeNode::Split {
                feature_index: *feature_index,
                threshold,
                left: *left,
                right: *right,
            })
        }
        DecisionTreeNode64::Leaf { value } => {
            let delta =
                narrow_conversion_value(*value, round, Some(node_index), ConversionField::Leaf)?;
            check_score_envelope(delta, ServingField::Leaf, round)?;
            Ok(DecisionTreeNode::Leaf { value: delta })
        }
    }
}

fn convert_tree_nodes(
    feature_dimension: usize,
    source_nodes: &[DecisionTreeNode64],
    round: usize,
) -> Result<DecisionTree, GradientBoostingClassifierError> {
    let mut nodes: Vec<DecisionTreeNode> = Vec::new();
    reserve_capacity(&mut nodes, source_nodes.len(), 1 + round)?;
    for (node_index, node) in source_nodes.iter().enumerate() {
        nodes.push(convert_node(node, round, node_index)?);
    }
    Ok(DecisionTree::from_validated_parts(feature_dimension, nodes))
}

fn candidate_retained_bytes(trees: &[DecisionTree], tree_slot_capacity: usize) -> Option<usize> {
    memory::retained_bytes_for_model(
        size_of::<GradientBoostingClassifier>(),
        tree_slot_capacity,
        size_of::<DecisionTree>(),
        trees.iter().map(DecisionTree::node_capacity),
        size_of::<DecisionTreeNode>(),
    )
}

fn convert_source<'a, I>(
    feature_dimension: usize,
    initial_score: f64,
    max_predictions: usize,
    trees: I,
) -> Result<GradientBoostingClassifier, GradientBoostingClassifierError>
where
    I: ExactSizeIterator<Item = (usize, &'a [DecisionTreeNode64])>,
{
    let initial_score = convert_initial_score(initial_score)?;
    let mut converted_trees: Vec<DecisionTree> = Vec::new();
    reserve_capacity(&mut converted_trees, trees.len(), 0)?;
    for (round, (tree_dimension, source_nodes)) in trees.enumerate() {
        converted_trees.push(convert_tree_nodes(tree_dimension, source_nodes, round)?);
    }
    let retained_bytes = candidate_retained_bytes(&converted_trees, converted_trees.capacity())
        .ok_or(GradientBoostingClassifierError::NumericOverflow {
            phase: "retained bytes",
        })?;
    Ok(GradientBoostingClassifier::from_serving_parts(
        feature_dimension,
        initial_score,
        ServingProfile::B,
        max_predictions,
        converted_trees,
        retained_bytes,
    ))
}

impl GradientBoostingClassifier64 {
    /// Checked conversion of a fitted Profile A classifier into Profile B.
    ///
    /// The returned model stores the narrowed `f32` initial score, split
    /// thresholds and already-shrunk leaf deltas in the same dimension, tree
    /// order, node order, topology and persisted `max_predictions` as the
    /// source. Parameters are not recomputed, the trees are not refitted, the
    /// learning rate is not applied again and thresholds are not adjusted to
    /// match Profile A predictions. Conversion performs no training and does
    /// not retain a hidden `f64` backing model: it borrows the source through
    /// `&self` and returns an independent Profile B candidate.
    ///
    /// Narrowing uses IEEE round-to-nearest-even to `f32`. Signed zero bit
    /// patterns and representable nonzero subnormals are preserved. Non-finite
    /// source values, finite values outside the finite `f32` range (including
    /// finite sources that would round back to `f32::MAX`), and finite nonzero
    /// values that narrow to zero are rejected with the exact contextual field,
    /// round and node. Initial-score and leaf values are additionally held to
    /// the Profile B `2^40` score envelope immediately after narrowing, using
    /// the represented `f32` value; split thresholds are exempt from that score
    /// envelope but not from narrowing failures. Errors are reported in
    /// conversion order: initial score, candidate slot allocation, rounds in
    /// ascending order, stored nodes in pre-order, then candidate retained-byte
    /// accounting.
    ///
    /// The source model is never mutated and remains usable after success,
    /// failure or repeated conversion. A failed conversion drops all partial
    /// candidate storage and returns no model; a subsequent retry is
    /// independent.
    ///
    /// # Errors
    ///
    /// Returns a typed narrowing, score-envelope, allocation or retained-byte
    /// accounting failure.
    pub fn to_serving_f32(
        &self,
    ) -> Result<GradientBoostingClassifier, GradientBoostingClassifierConversionError> {
        convert_source(
            self.feature_dimension(),
            self.initial_score(),
            self.max_predictions(),
            self.trees()
                .iter()
                .map(|tree| (tree.feature_dimension(), tree.nodes())),
        )
    }
}

#[cfg(test)]
mod tests {
    //! Conversion controls.
    //!
    //! Valid models are produced by genuine Profile A fitting or by the private
    //! conversion kernel with structurally valid test trees. Malformed source
    //! states (non-finite or out-of-range stored values, multi-fault trees and
    //! allocation failures) cannot be assembled through the public API because
    //! fitting rejects non-finite training values and model fields are private;
    //! those controls exercise the actual internal conversion kernel directly.
    //! Allocation-failure injection is synthetic and `cfg(test)`-only, bounded to
    //! one reservation per armed thread-local guard; it leaves the production
    //! `try_reserve_exact` path in place when not armed.

    use super::*;
    use crate::foundation::numerical::{Vector, Vector64};
    use crate::foundation::observation::Observation;
    use crate::foundation::state::{StateModel, process_one};
    use crate::models::trees::gradient_boosting::classifier::spec::GradientBoostingClassifierSpec64;
    use crate::models::trees::gradient_boosting::fit_classifier_f64;

    use crate::models::trees::gradient_boosting::classifier::error::{
        GradientBoostingClassifierBatchPredictError, GradientBoostingClassifierError,
    };

    fn leaf(value: f64) -> DecisionTreeNode64 {
        DecisionTreeNode64::Leaf { value }
    }

    fn split(threshold: f64, left: usize, right: usize) -> DecisionTreeNode64 {
        DecisionTreeNode64::Split {
            feature_index: 0,
            threshold,
            left,
            right,
        }
    }

    fn one_leaf(value: f64) -> Vec<DecisionTreeNode64> {
        vec![leaf(value)]
    }

    fn convert(
        initial_score: f64,
        trees: &[Vec<DecisionTreeNode64>],
    ) -> Result<GradientBoostingClassifier, GradientBoostingClassifierConversionError> {
        convert_with_cap(initial_score, trees, 8)
    }

    fn convert_with_cap(
        initial_score: f64,
        trees: &[Vec<DecisionTreeNode64>],
        max_predictions: usize,
    ) -> Result<GradientBoostingClassifier, GradientBoostingClassifierConversionError> {
        convert_source(
            1,
            initial_score,
            max_predictions,
            trees.iter().map(|nodes| (1usize, nodes.as_slice())),
        )
    }

    fn narrow_threshold(value: f64) -> Result<f32, GradientBoostingClassifierError> {
        narrow_conversion_value(value, 0, None, ConversionField::Threshold)
    }

    fn f32_bits(value: f32) -> u32 {
        value.to_bits()
    }

    fn node32_bits(node: &DecisionTreeNode) -> (u64, Vec<u64>) {
        match node {
            DecisionTreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => (
                0u64,
                vec![
                    *feature_index as u64,
                    u64::from(f32_bits(*threshold)),
                    *left as u64,
                    *right as u64,
                ],
            ),
            DecisionTreeNode::Leaf { value } => (1u64, vec![u64::from(f32_bits(*value))]),
        }
    }

    fn model32_bits(model: &GradientBoostingClassifier) -> Vec<u64> {
        let profile_tag = match model.serving_profile() {
            ServingProfile::A => 0u64,
            ServingProfile::B => 1u64,
            ServingProfile::C => 2u64,
        };
        let mut out = vec![
            profile_tag,
            u64::from(f32_bits(model.initial_score())),
            model.feature_dimension() as u64,
            model.rounds() as u64,
            model.max_predictions() as u64,
            model.retained_bytes() as u64,
        ];
        for tree in model.trees() {
            out.push(tree.feature_dimension() as u64);
            out.push(tree.nodes().len() as u64);
            for node in tree.nodes() {
                let (tag, fields) = node32_bits(node);
                out.push(tag);
                out.extend(fields);
            }
        }
        out
    }

    fn model64_bits(model: &GradientBoostingClassifier64) -> Vec<u64> {
        let mut out = vec![
            model.initial_score().to_bits(),
            model.feature_dimension() as u64,
            model.rounds() as u64,
            model.max_predictions() as u64,
            model.retained_bytes() as u64,
        ];
        for tree in model.trees() {
            out.push(tree.feature_dimension() as u64);
            out.push(tree.nodes().len() as u64);
            for node in tree.nodes() {
                match node {
                    DecisionTreeNode64::Split {
                        feature_index,
                        threshold,
                        left,
                        right,
                    } => {
                        out.push(0);
                        out.push(*feature_index as u64);
                        out.push(threshold.to_bits());
                        out.push(*left as u64);
                        out.push(*right as u64);
                    }
                    DecisionTreeNode64::Leaf { value } => {
                        out.push(1);
                        out.push(value.to_bits());
                    }
                }
            }
        }
        out
    }

    fn fit_unbalanced_profile_a() -> GradientBoostingClassifier64 {
        let features: Vec<Vector64> = [0.0_f64, 1.0, 2.0, 3.0]
            .iter()
            .map(|&x| Vector64::from_slice(&[x]))
            .collect();
        let labels = [0u8, 0, 0, 1];
        let spec = GradientBoostingClassifierSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        fit_classifier_f64(&features, &labels, &[0, 1, 2, 3], &spec).unwrap()
    }

    fn expected_f32_probability(margin: f32) -> f32 {
        let z = libm::expf(-margin.abs());
        let den = 1.0_f32 + z;
        if margin >= 0.0 {
            1.0_f32 / den
        } else {
            z / den
        }
    }

    #[test]
    fn scalar_narrowing_preserves_signed_zero_and_nearest_even_rounding() {
        let cases: &[(f64, u32)] = &[
            (0.0, 0x0000_0000),
            (-0.0, 0x8000_0000),
            (1.5, 0x3fc0_0000),
            (1.1, 0x3f8c_cccd),
            (f64::from_bits(0x3ff0_0000_1000_0000), 0x3f80_0000),
            (f64::from_bits(0x3ff0_0000_0fff_ffff), 0x3f80_0000),
            (f64::from_bits(0x3ff0_0000_1000_0001), 0x3f80_0001),
            (f64::from_bits(0x3ff0_0000_3000_0000), 0x3f80_0002),
            (f64::from_bits(0x3ff0_0000_2fff_ffff), 0x3f80_0001),
            (f64::from_bits(0x3ff0_0000_3000_0001), 0x3f80_0002),
            (-f64::from_bits(0x3ff0_0000_3000_0000), 0xbf80_0002),
            (-f64::from_bits(0x3ff0_0000_1000_0000), 0xbf80_0000),
        ];
        for (source, expected_bits) in cases {
            let converted = narrow_threshold(*source).unwrap();
            assert_eq!(
                converted.to_bits(),
                *expected_bits,
                "source bits 0x{:016x}",
                source.to_bits()
            );
        }
    }

    #[test]
    fn scalar_narrowing_accepts_subnormals_and_rejects_nonzero_underflow() {
        let min_normal = f64::from(f32::MIN_POSITIVE);
        let max_subnormal = f64::from(f32::from_bits(0x007f_ffff));
        let min_subnormal = f64::from(f32::from_bits(0x0000_0001));
        assert_eq!(narrow_threshold(min_normal).unwrap().to_bits(), 0x0080_0000);
        assert_eq!(
            narrow_threshold(max_subnormal).unwrap().to_bits(),
            0x007f_ffff
        );
        assert_eq!(
            narrow_threshold(min_subnormal).unwrap().to_bits(),
            0x0000_0001
        );
        assert_eq!(
            narrow_threshold(-min_normal).unwrap().to_bits(),
            0x8080_0000
        );
        assert_eq!(
            narrow_threshold(-min_subnormal).unwrap().to_bits(),
            0x8000_0001
        );

        let half_min_subnormal_bits = 0x3690_0000_0000_0000u64;
        let half = f64::from_bits(half_min_subnormal_bits);
        assert_eq!(
            narrow_threshold(half),
            Err(GradientBoostingClassifierError::ConversionUnderflow {
                round: 0,
                node: None,
                field: ConversionField::Threshold,
            })
        );
        assert_eq!(
            narrow_threshold(f64::from_bits(half_min_subnormal_bits - 1)),
            Err(GradientBoostingClassifierError::ConversionUnderflow {
                round: 0,
                node: None,
                field: ConversionField::Threshold,
            })
        );
        assert_eq!(
            narrow_threshold(f64::from_bits(half_min_subnormal_bits + 1))
                .unwrap()
                .to_bits(),
            0x0000_0001
        );
        assert_eq!(
            narrow_threshold(-f64::from_bits(half_min_subnormal_bits)),
            Err(GradientBoostingClassifierError::ConversionUnderflow {
                round: 0,
                node: None,
                field: ConversionField::Threshold,
            })
        );
        assert_eq!(
            narrow_threshold(f64::from_bits(
                0x8000_0000_0000_0000 | (half_min_subnormal_bits + 1)
            ))
            .unwrap()
            .to_bits(),
            0x8000_0001
        );

        for tiny in [1.0e-300_f64, -1.0e-300_f64] {
            assert_eq!(
                narrow_threshold(tiny),
                Err(GradientBoostingClassifierError::ConversionUnderflow {
                    round: 0,
                    node: None,
                    field: ConversionField::Threshold,
                })
            );
        }
        assert_eq!(
            narrow_threshold(f64::from_bits(0x0000_0000_0000_0001)),
            Err(GradientBoostingClassifierError::ConversionUnderflow {
                round: 0,
                node: None,
                field: ConversionField::Threshold,
            })
        );
        assert_eq!(
            narrow_threshold(f64::from_bits(0x8000_0000_0000_0001)),
            Err(GradientBoostingClassifierError::ConversionUnderflow {
                round: 0,
                node: None,
                field: ConversionField::Threshold,
            })
        );

        let model = convert(0.0, &[one_leaf(f64::from(f32::from_bits(0x0000_0001)))]).unwrap();
        assert_eq!(
            model32_bits(&model),
            vec![1, 0, 1, 1, 8, model.retained_bytes() as u64, 1, 1, 1, 1]
        );
    }

    #[test]
    fn scalar_narrowing_enforces_finite_pre_cast_range_boundary() {
        let max = f64::from(f32::MAX);
        let predecessor = f64::from_bits(max.to_bits() - 1);
        let successor = f64::from_bits(max.to_bits() + 1);
        let negative_max = -max;
        let negative_predecessor = f64::from_bits(negative_max.to_bits() - 1);
        let negative_successor = f64::from_bits(negative_max.to_bits() + 1);
        assert_eq!(narrow_threshold(max).unwrap(), f32::MAX);
        assert_eq!(narrow_threshold(predecessor).unwrap(), f32::MAX);
        assert_eq!(narrow_threshold(negative_max).unwrap(), -f32::MAX);
        assert_eq!(narrow_threshold(negative_predecessor).unwrap(), -f32::MAX);
        // An ordinary cast of the successor rounds back to finite f32::MAX,
        // but the finite pre-cast range guard still rejects it.
        assert!((successor as f32).is_finite());
        assert_eq!(successor as f32, f32::MAX);
        assert_eq!(
            narrow_threshold(successor),
            Err(GradientBoostingClassifierError::ConversionOverflow {
                round: 0,
                node: None,
                field: ConversionField::Threshold,
            })
        );
        assert_eq!(
            narrow_threshold(negative_successor),
            Err(GradientBoostingClassifierError::ConversionOverflow {
                round: 0,
                node: None,
                field: ConversionField::Threshold,
            })
        );
        for source in [f64::MAX, f64::MIN, 1.0e39_f64, -1.0e39_f64] {
            assert_eq!(
                narrow_threshold(source),
                Err(GradientBoostingClassifierError::ConversionOverflow {
                    round: 0,
                    node: None,
                    field: ConversionField::Threshold,
                })
            );
        }
    }

    #[test]
    fn scalar_narrowing_classifies_non_finite_sources() {
        for source in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                narrow_threshold(source),
                Err(GradientBoostingClassifierError::ConversionSourceNonFinite {
                    round: 0,
                    node: None,
                    field: ConversionField::Threshold,
                })
            );
        }
    }

    #[test]
    fn conversion_error_context_reports_field_round_and_node() {
        let valid_leaf_tree = one_leaf(0.5);
        let error = convert(f64::NAN, std::slice::from_ref(&valid_leaf_tree)).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            }
        );
        let error = convert(f64::INFINITY, std::slice::from_ref(&valid_leaf_tree)).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            }
        );
        let error = convert(f64::MAX, std::slice::from_ref(&valid_leaf_tree)).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionOverflow {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            }
        );
        let error = convert(1.0e-300, std::slice::from_ref(&valid_leaf_tree)).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionUnderflow {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            }
        );

        let root_threshold_nan = vec![split(f64::NAN, 1, 2), leaf(0.0), leaf(0.0)];
        let error = convert(0.0, &[root_threshold_nan]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 0,
                node: Some(0),
                field: ConversionField::Threshold,
            }
        );

        let non_root_threshold_overflow = vec![
            split(0.5, 1, 4),
            split(f64::MAX, 2, 3),
            leaf(0.0),
            leaf(0.0),
            leaf(0.0),
        ];
        let error = convert(0.0, &[non_root_threshold_overflow]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionOverflow {
                round: 0,
                node: Some(1),
                field: ConversionField::Threshold,
            }
        );

        let later_round_threshold_nan = vec![
            one_leaf(0.25),
            vec![split(f64::NEG_INFINITY, 1, 2), leaf(0.0), leaf(0.0)],
        ];
        let error = convert(0.0, &later_round_threshold_nan).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 1,
                node: Some(0),
                field: ConversionField::Threshold,
            }
        );

        let non_root_leaf_nonfinite = vec![split(0.5, 1, 2), leaf(f64::NAN), leaf(0.5)];
        let error = convert(0.0, &[non_root_leaf_nonfinite]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 0,
                node: Some(1),
                field: ConversionField::Leaf,
            }
        );

        let non_root_leaf_overflow = vec![split(0.5, 1, 2), leaf(f64::MAX), leaf(0.5)];
        let error = convert(0.0, &[non_root_leaf_overflow]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionOverflow {
                round: 0,
                node: Some(1),
                field: ConversionField::Leaf,
            }
        );

        let later_round_leaf_underflow = vec![
            one_leaf(0.25),
            vec![split(0.5, 1, 2), leaf(1.0e-300), leaf(0.5)],
        ];
        let error = convert(0.0, &later_round_leaf_underflow).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionUnderflow {
                round: 1,
                node: Some(1),
                field: ConversionField::Leaf,
            }
        );
    }

    #[test]
    fn initial_score_and_leaf_score_envelopes_use_represented_f32() {
        let limit_bits = 0x5380_0000u32;
        let below_bits = 0x537f_ffffu32;
        let above_bits = 0x5380_0001u32;
        let limit = f64::from(f32::from_bits(limit_bits));
        let below = f64::from(f32::from_bits(below_bits));
        let above = f64::from(f32::from_bits(above_bits));

        let model = convert(limit, &[one_leaf(0.0)]).unwrap();
        assert_eq!(f32_bits(model.initial_score()), limit_bits);
        let model = convert(-limit, &[one_leaf(0.0)]).unwrap();
        assert_eq!(f32_bits(model.initial_score()), 0xd380_0000);
        let model = convert(below, &[one_leaf(0.0)]).unwrap();
        assert_eq!(f32_bits(model.initial_score()), below_bits);

        let error = convert(above, &[one_leaf(0.0)]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::InitialScore,
                round: 0,
                value: above,
            }
        );
        let error = convert(-above, &[one_leaf(0.0)]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::InitialScore,
                round: 0,
                value: -above,
            }
        );

        // Rounds to exactly 2^40 despite the finite source being slightly above.
        let midpoint_bits = 0x4270_0000_1000_0000u64;
        let midpoint = f64::from_bits(midpoint_bits);
        assert!(midpoint > limit);
        assert_eq!(midpoint as f32, f32::from_bits(limit_bits));
        let model = convert(midpoint, &[one_leaf(0.0)]).unwrap();
        assert_eq!(f32_bits(model.initial_score()), limit_bits);
        let model = convert(-midpoint, &[one_leaf(0.0)]).unwrap();
        assert_eq!(f32_bits(model.initial_score()), 0xd380_0000);
        let model = convert(f64::from_bits(midpoint_bits - 1), &[one_leaf(0.0)]).unwrap();
        assert_eq!(f32_bits(model.initial_score()), limit_bits);
        let error = convert(f64::from_bits(midpoint_bits + 1), &[one_leaf(0.0)]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::InitialScore,
                round: 0,
                value: f64::from(f32::from_bits(above_bits)),
            }
        );
        let error = convert(-f64::from_bits(midpoint_bits + 1), &[one_leaf(0.0)]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::InitialScore,
                round: 0,
                value: -f64::from(f32::from_bits(above_bits)),
            }
        );

        let model = convert(0.0, &[one_leaf(limit)]).unwrap();
        let DecisionTreeNode::Leaf { value } = model.trees()[0].nodes()[0] else {
            panic!("expected leaf");
        };
        assert_eq!(f32_bits(value), limit_bits);
        let error = convert(0.0, &[one_leaf(above)]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::Leaf,
                round: 0,
                value: above,
            }
        );

        let later_round_leaf = vec![
            one_leaf(0.0),
            vec![split(0.5, 1, 2), leaf(above), leaf(0.5)],
        ];
        let error = convert(0.0, &later_round_leaf).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::Leaf,
                round: 1,
                value: above,
            }
        );
        let nested_leaf_envelope = vec![split(0.5, 1, 2), leaf(above), leaf(0.5)];
        let error = convert(0.0, &[nested_leaf_envelope]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::Leaf,
                round: 0,
                value: above,
            }
        );
    }

    #[test]
    fn split_threshold_is_exempt_from_score_envelope_but_still_narrowed() {
        let above = f64::from(f32::from_bits(0x5380_0001));
        let model = convert(0.0, &[vec![split(above, 1, 2), leaf(-1.0), leaf(1.0)]]).unwrap();
        let DecisionTreeNode::Split { threshold, .. } = model.trees()[0].nodes()[0] else {
            panic!("expected split");
        };
        assert_eq!(f32_bits(threshold), 0x5380_0001);

        let max = f64::from(f32::MAX);
        let model = convert(0.0, &[vec![split(max, 1, 2), leaf(-1.0), leaf(1.0)]]).unwrap();
        let DecisionTreeNode::Split { threshold, .. } = model.trees()[0].nodes()[0] else {
            panic!("expected split");
        };
        assert_eq!(f32_bits(threshold), 0x7f7f_ffff);
        let model = convert(0.0, &[vec![split(-max, 1, 2), leaf(-1.0), leaf(1.0)]]).unwrap();
        let DecisionTreeNode::Split { threshold, .. } = model.trees()[0].nodes()[0] else {
            panic!("expected split");
        };
        assert_eq!(f32_bits(threshold), 0xff7f_ffff);

        let successor = f64::from_bits(max.to_bits() + 1);
        let error =
            convert(0.0, &[vec![split(successor, 1, 2), leaf(-1.0), leaf(1.0)]]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionOverflow {
                round: 0,
                node: Some(0),
                field: ConversionField::Threshold,
            }
        );
        let error =
            convert(0.0, &[vec![split(f64::NAN, 1, 2), leaf(-1.0), leaf(1.0)]]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 0,
                node: Some(0),
                field: ConversionField::Threshold,
            }
        );
        let error =
            convert(0.0, &[vec![split(1.0e-300, 1, 2), leaf(-1.0), leaf(1.0)]]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionUnderflow {
                round: 0,
                node: Some(0),
                field: ConversionField::Threshold,
            }
        );

        // The same value in F0 and leaf contexts is envelope-rejected.
        let error = convert(max, &[one_leaf(0.0)]).unwrap_err();
        assert!(matches!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::InitialScore,
                round: 0,
                ..
            }
        ));
        let error = convert(0.0, &[one_leaf(max)]).unwrap_err();
        assert!(matches!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::Leaf,
                round: 0,
                ..
            }
        ));
    }

    #[test]
    fn conversion_reports_first_failure_in_approved_order() {
        // Invalid F0 defeats invalid first node.
        let error = convert(
            f64::NAN,
            &[vec![split(f64::INFINITY, 1, 2), leaf(f64::NAN), leaf(0.0)]],
        )
        .unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            }
        );

        // Invalid F0 defeats candidate allocation failure.
        {
            let _guard = test_hooks::arm_fail_at(0);
            let error = convert(f64::NAN, &[one_leaf(0.0)]).unwrap_err();
            assert_eq!(
                error,
                GradientBoostingClassifierError::ConversionSourceNonFinite {
                    round: 0,
                    node: None,
                    field: ConversionField::InitialScore,
                }
            );
        }

        // Earlier threshold failure defeats later leaf failure.
        let error = convert(
            0.0,
            &[vec![split(f64::NAN, 1, 2), leaf(f64::NAN), leaf(f64::MAX)]],
        )
        .unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 0,
                node: Some(0),
                field: ConversionField::Threshold,
            }
        );

        // Earlier leaf envelope failure defeats a later numerical failure.
        let above = f64::from(f32::from_bits(0x5380_0001));
        let error =
            convert(0.0, &[vec![split(0.5, 1, 2), leaf(above), leaf(f64::NAN)]]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::Leaf,
                round: 0,
                value: above,
            }
        );

        // Earlier round failure defeats a later round failure.
        let error = convert(0.0, &[one_leaf(f64::NAN), one_leaf(f64::NAN)]).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 0,
                node: Some(0),
                field: ConversionField::Leaf,
            }
        );

        // Allocation failure occurs before inspecting otherwise invalid nodes.
        {
            let _guard = test_hooks::arm_fail_at(0);
            let error = convert(0.0, &[one_leaf(f64::NAN)]).unwrap_err();
            assert_eq!(error, GradientBoostingClassifierError::AllocationFailed);
        }
        {
            let _guard = test_hooks::arm_fail_at(1);
            let error = convert(0.0, &[one_leaf(f64::NAN)]).unwrap_err();
            assert_eq!(error, GradientBoostingClassifierError::AllocationFailed);
        }
        {
            let _guard = test_hooks::arm_fail_at(2);
            let error = convert(0.0, &[one_leaf(0.0), one_leaf(f64::NAN)]).unwrap_err();
            assert_eq!(error, GradientBoostingClassifierError::AllocationFailed);
        }

        // Non-finite versus finite range overflow at the same field.
        assert_eq!(
            convert(f64::NAN, &[one_leaf(0.0)]).unwrap_err(),
            GradientBoostingClassifierError::ConversionSourceNonFinite {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            }
        );
        assert_eq!(
            convert(f64::MAX, &[one_leaf(0.0)]).unwrap_err(),
            GradientBoostingClassifierError::ConversionOverflow {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            }
        );

        // Pre-cast overflow versus post-cast score envelope.
        let successor = f64::from_bits(f64::from(f32::MAX).to_bits() + 1);
        assert_eq!(
            convert(successor, &[one_leaf(0.0)]).unwrap_err(),
            GradientBoostingClassifierError::ConversionOverflow {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            }
        );
        let finite_in_range_above_envelope = 2.0_f64.powi(45);
        assert_eq!(
            convert(finite_in_range_above_envelope, &[one_leaf(0.0)]).unwrap_err(),
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::InitialScore,
                round: 0,
                value: f64::from(finite_in_range_above_envelope as f32),
            }
        );

        // Underflow is classified before any envelope comparison.
        assert_eq!(
            convert(-1.0e-300, &[one_leaf(0.0)]).unwrap_err(),
            GradientBoostingClassifierError::ConversionUnderflow {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            }
        );
        assert_eq!(
            convert(0.0, &[one_leaf(-1.0e-300)]).unwrap_err(),
            GradientBoostingClassifierError::ConversionUnderflow {
                round: 0,
                node: Some(0),
                field: ConversionField::Leaf,
            }
        );
    }

    #[test]
    fn synthetic_allocation_failure_is_typed_and_retryable() {
        {
            let _guard = test_hooks::arm_fail_at(0);
            assert_eq!(
                convert(0.0, &[one_leaf(0.5)]).unwrap_err(),
                GradientBoostingClassifierError::AllocationFailed
            );
        }
        let model = convert(0.0, &[one_leaf(0.5)]).unwrap();
        assert_eq!(f32_bits(model.initial_score()), 0);
        assert_eq!(model.rounds(), 1);

        {
            let _guard = test_hooks::arm_fail_at(1);
            assert_eq!(
                convert(0.0, &[one_leaf(0.5)]).unwrap_err(),
                GradientBoostingClassifierError::AllocationFailed
            );
        }
        assert!(convert(0.0, &[one_leaf(0.5)]).is_ok());
    }

    #[test]
    fn retained_bytes_use_actual_capacities_not_lengths() {
        let mut nodes = Vec::with_capacity(7);
        nodes.push(DecisionTreeNode::Leaf { value: 0.5 });
        let tree = DecisionTree::from_validated_parts(1, nodes);
        assert_eq!(tree.nodes().len(), 1);
        assert_eq!(tree.node_capacity(), 7);
        let expected = size_of::<GradientBoostingClassifier>()
            + 5 * size_of::<DecisionTree>()
            + 7 * size_of::<DecisionTreeNode>();
        let length_only = size_of::<GradientBoostingClassifier>()
            + size_of::<DecisionTree>()
            + size_of::<DecisionTreeNode>();
        assert_eq!(candidate_retained_bytes(&[tree], 5), Some(expected));
        assert_ne!(expected, length_only);

        let model = convert(0.0, &[one_leaf(0.5), one_leaf(-0.25)]).unwrap();
        let mut slot_probe: Vec<DecisionTree> = Vec::new();
        slot_probe.try_reserve_exact(2).unwrap();
        let tree_slot_capacity = slot_probe.capacity();
        assert!(tree_slot_capacity >= 2);
        let node_capacities: usize = model.trees().iter().map(DecisionTree::node_capacity).sum();
        let expected = size_of::<GradientBoostingClassifier>()
            + tree_slot_capacity * size_of::<DecisionTree>()
            + node_capacities * size_of::<DecisionTreeNode>();
        assert_eq!(model.retained_bytes(), expected);
        let length_formula = size_of::<GradientBoostingClassifier>()
            + 2 * size_of::<DecisionTree>()
            + 2 * size_of::<DecisionTreeNode>();
        assert_eq!(model.retained_bytes(), length_formula);

        assert_eq!(
            memory::retained_bytes_for_model(
                usize::MAX,
                1,
                size_of::<DecisionTree>(),
                [0usize],
                size_of::<DecisionTreeNode>()
            ),
            None
        );
    }

    #[test]
    fn conversion_preserves_source_structure_and_profile_b_identity() {
        let source = fit_unbalanced_profile_a();
        let source_before = model64_bits(&source);
        let source_predictions_before = [
            source
                .predict_margin(&Vector64::from_slice(&[-1.0]))
                .unwrap(),
            source
                .predict_margin(&Vector64::from_slice(&[2.5]))
                .unwrap(),
        ];

        let converted = source.to_serving_f32().unwrap();
        assert_eq!(model64_bits(&source), source_before);
        assert_eq!(converted.serving_profile(), ServingProfile::B);
        assert_eq!(converted.feature_dimension(), source.feature_dimension());
        assert_eq!(converted.rounds(), source.rounds());
        assert_eq!(converted.max_predictions(), source.max_predictions());
        assert_eq!(converted.rounds(), 1);
        assert_eq!(f32_bits(converted.initial_score()), 0xbf8c_9f54);
        assert_eq!(converted.trees().len(), source.trees().len());
        for (round, (source_tree, converted_tree)) in source
            .trees()
            .iter()
            .zip(converted.trees().iter())
            .enumerate()
        {
            assert_eq!(round, 0);
            assert_eq!(
                converted_tree.feature_dimension(),
                source_tree.feature_dimension()
            );
            assert_eq!(converted_tree.nodes().len(), source_tree.nodes().len());
            for (source_node, converted_node) in source_tree
                .nodes()
                .iter()
                .zip(converted_tree.nodes().iter())
            {
                match (source_node, converted_node) {
                    (
                        DecisionTreeNode64::Split {
                            feature_index: source_feature,
                            threshold: source_threshold,
                            left: source_left,
                            right: source_right,
                        },
                        DecisionTreeNode::Split {
                            feature_index,
                            threshold,
                            left,
                            right,
                        },
                    ) => {
                        assert_eq!(feature_index, source_feature);
                        assert_eq!(left, source_left);
                        assert_eq!(right, source_right);
                        assert_eq!(threshold.to_bits(), (*source_threshold as f32).to_bits());
                    }
                    (
                        DecisionTreeNode64::Leaf {
                            value: source_value,
                        },
                        DecisionTreeNode::Leaf { value },
                    ) => {
                        assert_eq!(value.to_bits(), (*source_value as f32).to_bits());
                    }
                    _ => panic!("node kind changed during conversion"),
                }
            }
        }
        assert_eq!(f32_bits(converted.initial_score()), 0xbf8c_9f54);
        let DecisionTreeNode::Split {
            threshold: root_threshold,
            ..
        } = converted.trees()[0].nodes()[0]
        else {
            panic!("expected split");
        };
        assert_eq!(f32_bits(root_threshold), 0x4000_0000);
        let DecisionTreeNode::Leaf { value: left_delta } = converted.trees()[0].nodes()[1] else {
            panic!("expected left leaf");
        };
        let DecisionTreeNode::Leaf { value: right_delta } = converted.trees()[0].nodes()[2] else {
            panic!("expected right leaf");
        };
        assert_eq!(f32_bits(left_delta), 0xbf2a_aaab);
        assert_eq!(f32_bits(right_delta), 0x4000_0000);

        let mut slot_probe: Vec<DecisionTree> = Vec::new();
        slot_probe.try_reserve_exact(converted.rounds()).unwrap();
        let node_capacities: usize = converted
            .trees()
            .iter()
            .map(DecisionTree::node_capacity)
            .sum();
        let expected_retained = size_of::<GradientBoostingClassifier>()
            + slot_probe.capacity() * size_of::<DecisionTree>()
            + node_capacities * size_of::<DecisionTreeNode>();
        assert_eq!(converted.retained_bytes(), expected_retained);
        assert_ne!(source.retained_bytes(), converted.retained_bytes());

        let converted_again = source.to_serving_f32().unwrap();
        assert_eq!(model32_bits(&converted), model32_bits(&converted_again));
        assert_eq!(
            source
                .predict_margin(&Vector64::from_slice(&[-1.0]))
                .unwrap(),
            source_predictions_before[0]
        );
        assert_eq!(
            source
                .predict_margin(&Vector64::from_slice(&[2.5]))
                .unwrap(),
            source_predictions_before[1]
        );
    }

    #[test]
    fn converted_model_routes_with_narrowed_thresholds_and_boundaries() {
        let tree = vec![
            split(1.0, 1, 4),
            split(0.0, 2, 3),
            leaf(-2.0),
            leaf(-0.5),
            leaf(2.0),
        ];
        let model = convert(0.25, &[tree, one_leaf(0.5)]).unwrap();
        let cases: &[(f32, f32)] = &[
            (-1.0, (0.25_f32 + -2.0) + 0.5),
            (0.0, (0.25_f32 + -2.0) + 0.5),
            (0.5, (0.25_f32 + -0.5) + 0.5),
            (1.0, (0.25_f32 + -0.5) + 0.5),
            (1.5, (0.25_f32 + 2.0) + 0.5),
        ];
        for (input, expected) in cases {
            let margin = model
                .predict_margin(&Vector::from_slice(&[*input]))
                .unwrap();
            assert_eq!(margin.to_bits(), expected.to_bits());
        }

        let signed_zero_tree = vec![split(-0.0, 1, 2), leaf(-1.0), leaf(1.0)];
        let signed_zero_model = convert(0.0, &[signed_zero_tree]).unwrap();
        for (input, expected_bits) in [
            (-1.0_f32, 0xbf80_0000u32),
            (-0.0_f32, 0xbf80_0000),
            (0.0_f32, 0xbf80_0000),
            (f32::from_bits(0x0000_0001), 0x3f80_0000),
        ] {
            let margin = signed_zero_model
                .predict_margin(&Vector::from_slice(&[input]))
                .unwrap();
            assert_eq!(margin.to_bits(), expected_bits);
        }

        let boundary_tree = vec![split(2.0, 1, 2), leaf(-1.0), leaf(1.0)];
        let boundary_model = convert(0.0, &[boundary_tree]).unwrap();
        for (input_bits, expected_bits) in [
            (0x3fff_ffffu32, 0xbf80_0000u32),
            (0x4000_0000, 0xbf80_0000),
            (0x4000_0001, 0x3f80_0000),
        ] {
            let margin = boundary_model
                .predict_margin(&Vector::from_slice(&[f32::from_bits(input_bits)]))
                .unwrap();
            assert_eq!(margin.to_bits(), expected_bits);
        }

        let negative_threshold_tree = vec![split(-2.0, 1, 2), leaf(-0.75), leaf(0.75)];
        let negative_threshold_model = convert(0.0, &[negative_threshold_tree]).unwrap();
        for (input, expected_bits) in [
            (-2.5_f32, 0xbf40_0000u32),
            (-2.0_f32, 0xbf40_0000),
            (-1.5_f32, 0x3f40_0000),
        ] {
            let margin = negative_threshold_model
                .predict_margin(&Vector::from_slice(&[input]))
                .unwrap();
            assert_eq!(margin.to_bits(), expected_bits);
        }
    }

    #[test]
    fn converted_route_boundary_separates_threshold_and_input_narrowing() {
        // Threshold narrowing only: the f64 source threshold is below the input
        // but rounds up to the input's exact f32 value.
        let source_threshold = f64::from_bits(0x3ff0_0000_1040_0000);
        let input_real = f64::from(f32::from_bits(0x3f80_0001));
        assert!(input_real > source_threshold);
        let input_f32 = f32::from_bits(0x3f80_0001);
        let model = convert(
            0.0,
            &[vec![split(source_threshold, 1, 2), leaf(-1.0), leaf(1.0)]],
        )
        .unwrap();
        let DecisionTreeNode::Split { threshold, .. } = model.trees()[0].nodes()[0] else {
            panic!("expected split");
        };
        assert_eq!(threshold.to_bits(), 0x3f80_0001);
        let source_route_left = input_real <= source_threshold;
        assert!(!source_route_left);
        let b_margin = model
            .predict_margin(&Vector::from_slice(&[input_f32]))
            .unwrap();
        assert_eq!(b_margin.to_bits(), 0xbf80_0000);

        // Input narrowing only: the threshold is exact in f32, while the f64
        // input is above the threshold and rounds down to it.
        let exact_threshold = 1.0_f64;
        let source_input = f64::from_bits(0x3ff0_0000_0800_0000);
        assert!(source_input > exact_threshold);
        assert_eq!(source_input as f32, 1.0_f32);
        let model = convert(
            0.0,
            &[vec![split(exact_threshold, 1, 2), leaf(-1.0), leaf(1.0)]],
        )
        .unwrap();
        let source_route_left = source_input <= exact_threshold;
        assert!(!source_route_left);
        let b_margin = model
            .predict_margin(&Vector::from_slice(&[source_input as f32]))
            .unwrap();
        assert_eq!(b_margin.to_bits(), 0xbf80_0000);
    }

    #[test]
    fn converted_model_accumulates_margins_in_sequential_f32_order() {
        let big = 16_777_216.0_f64; // 2^24
        let sequential_rounding =
            convert(0.0, &[one_leaf(big), one_leaf(1.0), one_leaf(1.0)]).unwrap();
        let margin = sequential_rounding
            .predict_margin(&Vector::from_slice(&[0.0]))
            .unwrap();
        let mut independent = 0.0_f32;
        independent += big as f32;
        independent += 1.0_f32;
        independent += 1.0_f32;
        assert_eq!(margin.to_bits(), independent.to_bits());
        assert_eq!(margin.to_bits(), 0x4b80_0000);
        let widened = (big + 1.0 + 1.0) as f32;
        assert_eq!(widened.to_bits(), 0x4b80_0001);
        assert_ne!(margin.to_bits(), widened.to_bits());

        let reordered = convert(0.0, &[one_leaf(1.0), one_leaf(1.0), one_leaf(big)]).unwrap();
        let margin = reordered
            .predict_margin(&Vector::from_slice(&[0.0]))
            .unwrap();
        assert_eq!(margin.to_bits(), 0x4b80_0001);
        let mut independent = 0.0_f32;
        independent += 1.0_f32;
        independent += 1.0_f32;
        independent += big as f32;
        assert_eq!(margin.to_bits(), independent.to_bits());
    }

    #[test]
    fn converted_probability_and_class_controls_match_independent_f32_reference() {
        let model = convert(0.25, &[one_leaf(1.25)]).unwrap();
        let row = Vector::from_slice(&[0.0]);
        let margin = model.predict_margin(&row).unwrap();
        assert_eq!(margin, 1.5_f32);
        let probability = model.predict_probability(&row).unwrap();
        let expected_probability = expected_f32_probability(margin);
        assert_eq!(probability.to_bits(), expected_probability.to_bits());
        let reference = 1.0_f64 / (1.0 + libm::exp(-f64::from(margin)));
        assert!((f64::from(probability) - reference).abs() < 1.0e-6);

        let equality = f32::from_bits(probability.to_bits());
        assert_eq!(model.predict_class(&row, equality).unwrap(), 1);
        assert_eq!(
            model
                .predict_class(&row, f32::from_bits(probability.to_bits() - 1))
                .unwrap(),
            1
        );
        assert_eq!(
            model
                .predict_class(&row, f32::from_bits(probability.to_bits() + 1))
                .unwrap(),
            0
        );
        assert_eq!(model.predict_class(&row, 0.0).unwrap(), 1);
        assert_eq!(model.predict_class(&row, -0.0).unwrap(), 1);
        assert_eq!(model.predict_class(&row, 1.0).unwrap(), 0);
        assert_eq!(
            model.predict_class(&row, f32::from_bits(0x3f80_0001)),
            Err(GradientBoostingClassifierError::InvalidThreshold {
                value: f64::from(f32::from_bits(0x3f80_0001)),
            })
        );
        assert_eq!(
            model.predict_class(&row, -0.25),
            Err(GradientBoostingClassifierError::InvalidThreshold {
                value: f64::from(-0.25_f32),
            })
        );
        assert_eq!(
            model.predict_class(&Vector::from_slice(&[f32::NAN]), -0.25),
            Err(GradientBoostingClassifierError::InvalidThreshold {
                value: f64::from(-0.25_f32),
            })
        );
        let error = model
            .predict_class(&row, f32::from_bits(0x7fc0_0000))
            .unwrap_err();
        assert!(matches!(
            error,
            GradientBoostingClassifierError::InvalidThreshold { value } if value.is_nan()
        ));

        let positive_saturated = convert(2.0_f64.powi(40), &[one_leaf(0.0)]).unwrap();
        let probability = positive_saturated.predict_probability(&row).unwrap();
        assert_eq!(probability.to_bits(), 0x3f80_0000);
        assert_eq!(positive_saturated.predict_class(&row, 1.0).unwrap(), 1);
        let negative_saturated = convert(-2.0_f64.powi(40), &[one_leaf(0.0)]).unwrap();
        let probability = negative_saturated.predict_probability(&row).unwrap();
        assert_eq!(probability.to_bits(), 0x0000_0000);
        assert_eq!(negative_saturated.predict_class(&row, 0.0).unwrap(), 1);
    }

    #[test]
    fn converted_grouped_serving_matches_scalar_order_cap_and_progress() {
        let model = convert_with_cap(0.25, &[one_leaf(1.25)], 8).unwrap();
        let rows = [-0.5_f32, 1.5, -0.5, 2.0, 0.0];
        let observations: Vec<Observation<Vector>> = rows
            .iter()
            .map(|&x| Observation::new(Vector::from_slice(&[x])))
            .collect();
        let margins = model.predict_margin_batch(&observations, 8).unwrap();
        let probabilities = model.predict_probability_batch(&observations, 8).unwrap();
        let classes = model.predict_class_batch(&observations, 8, 0.5).unwrap();
        assert_eq!(margins.len(), rows.len());
        for (index, row) in rows.iter().enumerate() {
            let vector = Vector::from_slice(&[*row]);
            assert_eq!(
                margins[index].to_bits(),
                model.predict_margin(&vector).unwrap().to_bits()
            );
            assert_eq!(
                probabilities[index].to_bits(),
                model.predict_probability(&vector).unwrap().to_bits()
            );
            assert_eq!(classes[index], model.predict_class(&vector, 0.5).unwrap());
        }

        assert_eq!(
            model.predict_margin_batch(&observations, 2),
            Err(GradientBoostingClassifierBatchPredictError {
                evaluated_rows: 0,
                row: None,
                cause: GradientBoostingClassifierError::BatchTooLarge {
                    requested: 5,
                    limit: 2,
                    evaluated_rows: 0,
                },
            })
        );
        let nine: Vec<Observation<Vector>> = (0..9)
            .map(|_| Observation::new(Vector::from_slice(&[0.0])))
            .collect();
        assert_eq!(
            model.predict_margin_batch(&nine, 16),
            Err(GradientBoostingClassifierBatchPredictError {
                evaluated_rows: 0,
                row: None,
                cause: GradientBoostingClassifierError::BatchTooLarge {
                    requested: 9,
                    limit: 8,
                    evaluated_rows: 0,
                },
            })
        );
        assert_eq!(
            model.predict_margin_batch(&[], 0).unwrap(),
            Vec::<f32>::new()
        );
        assert_eq!(
            model.predict_class_batch(&[], 0, 0.5).unwrap(),
            Vec::<u8>::new()
        );

        let bad_observations: Vec<Observation<Vector>> = vec![
            Observation::new(Vector::from_slice(&[0.0])),
            Observation::new(Vector::from_slice(&[1.0])),
            Observation::new(Vector::from_slice(&[f32::NAN])),
            Observation::new(Vector::from_slice(&[2.0])),
        ];
        assert_eq!(
            model.predict_margin_batch(&bad_observations, 8),
            Err(GradientBoostingClassifierBatchPredictError {
                evaluated_rows: 2,
                row: Some(2),
                cause: GradientBoostingClassifierError::NonFiniteInput { row: 2 },
            })
        );
        assert_eq!(
            model.predict_probability_batch(&bad_observations, 8),
            Err(GradientBoostingClassifierBatchPredictError {
                evaluated_rows: 2,
                row: Some(2),
                cause: GradientBoostingClassifierError::NonFiniteInput { row: 2 },
            })
        );
        let first_row_bad: Vec<Observation<Vector>> = vec![
            Observation::new(Vector::from_slice(&[f32::NAN])),
            Observation::new(Vector::from_slice(&[1.0])),
        ];
        assert_eq!(
            model.predict_margin_batch(&first_row_bad, 8),
            Err(GradientBoostingClassifierBatchPredictError {
                evaluated_rows: 0,
                row: Some(0),
                cause: GradientBoostingClassifierError::NonFiniteInput { row: 0 },
            })
        );
        let class_error = model
            .predict_class_batch(&bad_observations, 8, 0.5)
            .unwrap_err();
        assert_eq!(class_error.evaluated_rows, 2);
        assert_eq!(class_error.row, Some(2));
        assert_eq!(
            class_error.cause,
            GradientBoostingClassifierError::NonFiniteInput { row: 2 }
        );
        let invalid_threshold_error = model
            .predict_class_batch(&bad_observations, 8, f32::from_bits(0x7fc0_0000))
            .unwrap_err();
        assert_eq!(invalid_threshold_error.evaluated_rows, 0);
        assert_eq!(invalid_threshold_error.row, None);
        assert!(matches!(
            invalid_threshold_error.cause,
            GradientBoostingClassifierError::InvalidThreshold { value } if value.is_nan()
        ));

        let retry = model.predict_probability_batch(&observations, 8).unwrap();
        assert_eq!(retry, probabilities);
    }

    #[test]
    fn converted_state_model_equals_scalar_and_recovers_after_failure() {
        let model = convert(0.25, &[one_leaf(1.25)]).unwrap();
        let before = model32_bits(&model);
        let observation = Observation::new(Vector::from_slice(&[0.5]));
        let scalar = model.predict_probability(observation.value()).unwrap();
        for prior in [0.0_f32, 0.75, -1.0] {
            let state = model.update(&prior, &observation).unwrap();
            assert_eq!(state.to_bits(), scalar.to_bits());
        }
        let processed = process_one(&model, &0.25_f32, &observation).unwrap();
        assert_eq!(processed.to_bits(), scalar.to_bits());
        let second = Observation::new(Vector::from_slice(&[1.5]));
        let updated = model.update(&scalar, &second).unwrap();
        assert_eq!(
            updated.to_bits(),
            model.predict_probability(second.value()).unwrap().to_bits()
        );

        let failed = Observation::new(Vector::from_slice(&[f32::NAN]));
        let prior = 0.5_f32;
        assert_eq!(
            model.update(&prior, &failed),
            Err(GradientBoostingClassifierError::NonFiniteInput { row: 0 })
        );
        assert_eq!(prior.to_bits(), 0.5_f32.to_bits());
        assert_eq!(model32_bits(&model), before);
        assert_eq!(
            model.update(&prior, &observation).unwrap().to_bits(),
            scalar.to_bits()
        );
    }

    #[test]
    fn converted_prediction_envelope_reports_profile_b_and_keeps_conversion_boundary() {
        let limit = 2.0_f64.powi(40);
        let model = convert(limit, &[one_leaf(limit)]).unwrap();
        let row = Vector::from_slice(&[0.0]);
        let expected_prediction = f64::from(f32::from_bits(0x5400_0000));
        let error = model.predict_margin(&row).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::Prediction,
                round: 0,
                value: expected_prediction,
            }
        );

        let negative_model = convert(-limit, &[one_leaf(-limit)]).unwrap();
        let error = negative_model.predict_margin(&row).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::Prediction,
                round: 0,
                value: -expected_prediction,
            }
        );

        let rounded_down = convert(limit, &[one_leaf(-1.0)]).unwrap();
        let margin = rounded_down.predict_margin(&row).unwrap();
        assert_eq!(margin.to_bits(), 0x5380_0000);
        assert_eq!(
            rounded_down.predict_probability(&row).unwrap().to_bits(),
            0x3f80_0000
        );
        assert_eq!(rounded_down.predict_class(&row, 1.0).unwrap(), 1);
    }
}
