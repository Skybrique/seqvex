//! Binary-classification eligible-row admission (design §5.1 steps 1–9).
//!
//! Admission validates global metadata, selected-row values/labels and the
//! checked workspace preflight, then returns ascending unique source-row slots
//! with exact class counts. It performs no fit allocation, workspace
//! construction, static work debit or tree construction.

use super::super::row::FeatureRow;
use super::super::shared::admission::{self as shared_admission};
use super::super::spec::MAX_FEATURES;
use super::error::GradientBoostingClassifierError;
use super::memory::{self, ClassifierMemoryScalar};
use super::spec::GradientBoostingClassifierSpec;
use super::work;

/// Successful classifier admission result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AdmittedClassifier {
    pub(crate) dimension: usize,
    pub(crate) slots: Vec<usize>,
    pub(crate) actual_admission_sort: u64,
    pub(crate) scheduled_admission_sort: u64,
    pub(crate) n1: usize,
    pub(crate) n0: usize,
}

fn map_unique_failure(failure: shared_admission::UniqueFailure) -> GradientBoostingClassifierError {
    match failure {
        shared_admission::UniqueFailure::AllocationFailed => {
            GradientBoostingClassifierError::AllocationFailed
        }
        shared_admission::UniqueFailure::Duplicate {
            row,
            first_position,
            duplicate_position,
        } => GradientBoostingClassifierError::DuplicateEligibleRow {
            row,
            first_position,
            duplicate_position,
        },
    }
}

/// Narrows the exact wide heapsort comparison count to the approved `u64`
/// result field without truncation, wrapping or saturation.
///
/// The approved admission bound establishes `actual <= scheduled`; where the
/// scheduled charge is representable, actual comparisons are representable.
/// This defensive check maps an unrepresentable actual count through the same
/// step-10 `"static work charge"` arithmetic identity as the scheduled count.
fn checked_actual_admission_sort(count: u128) -> Result<u64, GradientBoostingClassifierError> {
    u64::try_from(count).map_err(|_| GradientBoostingClassifierError::NumericOverflow {
        phase: "static work charge",
    })
}

/// Admits unique eligible rows for binary classification.
///
/// This function implements design §5.1 steps 1–9 only. After all admission
/// validation succeeds, the checked scheduled admission count is computed and
/// the exact wide actual comparison count is narrowed with checked conversion.
/// Either arithmetic failure is the same step-10 `"static work charge"`
/// identity that `static_charge_class` would report, so no earlier admission
/// failure is displaced.
// Future consumer: IP-11 fit orchestration (admission before static debit); reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn admit_classifier<P: ClassifierMemoryScalar, R: FeatureRow<P>>(
    features: &[R],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec<P>,
) -> Result<AdmittedClassifier, GradientBoostingClassifierError> {
    if features.len() != labels.len() {
        return Err(GradientBoostingClassifierError::RowLabelMismatch {
            features: features.len(),
            labels: labels.len(),
        });
    }
    if eligible_rows.is_empty() {
        return Err(GradientBoostingClassifierError::EmptyTrainingRows);
    }

    let rows = eligible_rows.len();
    if rows > spec.limits.max_rows {
        return Err(GradientBoostingClassifierError::RowCapExceeded {
            rows,
            limit: spec.limits.max_rows,
        });
    }

    let first = features
        .first()
        .ok_or(GradientBoostingClassifierError::EmptyFeatures)?;
    let dimension = first.width();
    if dimension == 0 {
        return Err(GradientBoostingClassifierError::ZeroFeatures);
    }
    let feature_limit = spec.limits.max_features.min(MAX_FEATURES);
    if dimension > feature_limit {
        return Err(GradientBoostingClassifierError::FeatureCapExceeded {
            features: dimension,
            limit: feature_limit,
        });
    }

    let scan =
        shared_admission::scan_index_width(eligible_rows, features.len(), dimension, |row| {
            features[row].width()
        });
    if let Some(failure) = scan.index_error {
        return Err(GradientBoostingClassifierError::EligibleIndexOutOfRange {
            position: failure.position,
            row: failure.row,
            len: failure.len,
        });
    }
    if let Some(failure) = scan.width_error {
        return Err(GradientBoostingClassifierError::RaggedFeatures {
            position: failure.position,
            row: failure.row,
            expected: failure.expected,
            actual: failure.actual,
        });
    }

    let peak = memory::fit_workspace_peak_bytes::<P>(rows, spec.max_leaves).ok_or(
        GradientBoostingClassifierError::NumericOverflow {
            phase: "workspace bytes",
        },
    )?;
    if peak > spec.limits.max_workspace_bytes {
        return Err(GradientBoostingClassifierError::Capacity {
            limit: spec.limits.max_workspace_bytes,
        });
    }

    let unique = shared_admission::unique_sorted_rows(eligible_rows).map_err(map_unique_failure)?;
    let actual_sort = unique.actual_sort;
    let slots = unique.slots;

    let mut n0 = 0usize;
    let mut n1 = 0usize;
    for &row in &slots {
        for feature in 0..dimension {
            if !features[row].feature(feature).is_finite() {
                return Err(GradientBoostingClassifierError::NonFiniteTrainingValue {
                    row,
                    feature,
                });
            }
        }
        let value = labels[row];
        match value {
            0 => n0 += 1,
            1 => n1 += 1,
            other => {
                return Err(GradientBoostingClassifierError::InvalidLabel { row, value: other });
            }
        }
    }
    if n1 == 0 || n0 == 0 {
        let present_class = if n1 == 0 { 0 } else { 1 };
        return Err(GradientBoostingClassifierError::SingleClassTraining {
            present_class,
            rows: slots.len(),
        });
    }

    spec.validate()?;
    let scheduled_admission_sort = work::checked_admission_sort_charge(rows, "static work charge")?;
    let actual_admission_sort = checked_actual_admission_sort(actual_sort)?;

    Ok(AdmittedClassifier {
        dimension,
        slots,
        actual_admission_sort,
        scheduled_admission_sort,
        n1,
        n0,
    })
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use crate::foundation::numerical::{Vector, Vector64};
    use crate::models::trees::decision_tree::{DecisionTreeNode, DecisionTreeNode64};
    use crate::models::trees::gradient_boosting::classifier::spec::{
        GradientBoostingClassifierSpec32, GradientBoostingClassifierSpec64,
    };
    use crate::models::trees::gradient_boosting::scoring::CompensatedSum;
    use crate::models::trees::gradient_boosting::shared::workspace::{ArenaNode, LeafRange, Task};
    use crate::models::trees::gradient_boosting::spec::{MAX_DEPTH, MAX_FEATURES, MAX_LEAVES};

    use super::*;

    fn spec64() -> GradientBoostingClassifierSpec64 {
        GradientBoostingClassifierSpec64::new(2, 2, 4, 1, 0.0, 0.0, 0.0, 0.5)
    }

    fn spec32() -> GradientBoostingClassifierSpec32 {
        GradientBoostingClassifierSpec32::new(2, 2, 4, 1, 0.0, 0.0, 0.0, 0.5)
    }

    fn rows64(rows: usize, dim: usize) -> Vec<Vector64> {
        (0..rows)
            .map(|row| {
                let values: Vec<f64> = (0..dim).map(|col| (row + col) as f64 * 0.25).collect();
                Vector64::from_slice(&values)
            })
            .collect()
    }

    fn rows32(rows: usize, dim: usize) -> Vec<Vector> {
        (0..rows)
            .map(|row| {
                let values: Vec<f32> = (0..dim).map(|col| (row + col) as f32 * 0.25).collect();
                Vector::from_slice(&values)
            })
            .collect()
    }

    fn balanced_labels(rows: usize) -> Vec<u8> {
        (0..rows).map(|row| (row % 2) as u8).collect()
    }

    fn independent_row_f64(n: usize) -> Option<usize> {
        let per_row = 4 * size_of::<f64>()
            + 4 * size_of::<CompensatedSum<f64>>()
            + 3 * size_of::<usize>()
            + 2 * size_of::<(f64, usize)>();
        n.checked_mul(per_row)
    }

    fn independent_row_f32(n: usize) -> Option<usize> {
        let per_row = 4 * size_of::<f32>()
            + 4 * size_of::<CompensatedSum<f32>>()
            + 3 * size_of::<usize>()
            + 2 * size_of::<(f32, usize)>();
        n.checked_mul(per_row)
    }

    fn independent_workspace_f64(max_leaves: usize) -> Option<usize> {
        let n = max_leaves.checked_mul(2)?.checked_sub(1)?;
        let mut bytes = n.checked_mul(size_of::<ArenaNode<f64>>())?;
        bytes = bytes.checked_add(n.checked_mul(size_of::<Task>())?)?;
        bytes = bytes.checked_add(max_leaves.checked_mul(size_of::<LeafRange<f64>>())?)?;
        bytes = bytes.checked_add(n.checked_mul(2 * size_of::<usize>())?)?;
        bytes = bytes.checked_add(n.checked_mul(size_of::<(usize, usize)>())?)?;
        bytes = bytes.checked_add(n.checked_mul(size_of::<bool>())?)?;
        bytes.checked_add(n.checked_mul(size_of::<DecisionTreeNode64>())?)
    }

    fn independent_workspace_f32(max_leaves: usize) -> Option<usize> {
        let n = max_leaves.checked_mul(2)?.checked_sub(1)?;
        let mut bytes = n.checked_mul(size_of::<ArenaNode<f32>>())?;
        bytes = bytes.checked_add(n.checked_mul(size_of::<Task>())?)?;
        bytes = bytes.checked_add(max_leaves.checked_mul(size_of::<LeafRange<f32>>())?)?;
        bytes = bytes.checked_add(n.checked_mul(2 * size_of::<usize>())?)?;
        bytes = bytes.checked_add(n.checked_mul(size_of::<(usize, usize)>())?)?;
        bytes = bytes.checked_add(n.checked_mul(size_of::<bool>())?)?;
        bytes.checked_add(n.checked_mul(size_of::<DecisionTreeNode>())?)
    }

    fn independent_peak_f64(n: usize, max_leaves: usize) -> Option<usize> {
        let admission = n.checked_mul(3 * size_of::<usize>())?;
        let fit_phase =
            independent_row_f64(n)?.checked_add(independent_workspace_f64(max_leaves)?)?;
        Some(admission.max(fit_phase))
    }

    fn independent_peak_f32(n: usize, max_leaves: usize) -> Option<usize> {
        let admission = n.checked_mul(3 * size_of::<usize>())?;
        let fit_phase =
            independent_row_f32(n)?.checked_add(independent_workspace_f32(max_leaves)?)?;
        Some(admission.max(fit_phase))
    }

    #[test]
    fn successful_admission_sorts_slots_and_counts_selected_classes() {
        let features = rows64(4, 2);
        let labels = vec![0_u8, 1, 0, 1];
        let admitted = admit_classifier(&features, &labels, &[0, 1, 2, 3], &spec64()).unwrap();
        assert_eq!(admitted.dimension, 2);
        assert_eq!(admitted.slots, vec![0, 1, 2, 3]);
        assert_eq!(admitted.actual_admission_sort, 7);
        assert_eq!(admitted.scheduled_admission_sort, 24);
        assert_eq!((admitted.n1, admitted.n0), (2, 2));
        assert_eq!(admitted.n0 + admitted.n1, admitted.slots.len());

        let permuted = admit_classifier(&features, &labels, &[3, 0, 2, 1], &spec64()).unwrap();
        assert_eq!(permuted.slots, vec![0, 1, 2, 3]);
        assert_eq!((permuted.n1, permuted.n0), (2, 2));
        assert_eq!(permuted.scheduled_admission_sort, 24);
        let repeat = admit_classifier(&features, &labels, &[3, 0, 2, 1], &spec64()).unwrap();
        assert_eq!(permuted.actual_admission_sort, repeat.actual_admission_sort);
        assert!(permuted.actual_admission_sort <= permuted.scheduled_admission_sort);

        let imbalanced =
            admit_classifier(&features, &[1, 1, 1, 0], &[0, 1, 2, 3], &spec64()).unwrap();
        assert_eq!((imbalanced.n1, imbalanced.n0), (3, 1));

        let sparse_features = rows64(7, 1);
        let sparse_labels = vec![0_u8, 1, 0, 1, 0, 1, 1];
        let sparse =
            admit_classifier(&sparse_features, &sparse_labels, &[6, 2, 4], &spec64()).unwrap();
        assert_eq!(sparse.dimension, 1);
        assert_eq!(sparse.slots, vec![2, 4, 6]);
        assert_eq!((sparse.n1, sparse.n0), (1, 2));
        assert_eq!(sparse.scheduled_admission_sort, 18);
        assert!(sparse.actual_admission_sort <= 18);
    }

    #[test]
    fn native_f32_admission_preserves_counts_and_sort_controls() {
        let features = rows32(2, 1);
        let spec = spec32();
        let admitted = admit_classifier(&features, &[1_u8, 0], &[1, 0], &spec).unwrap();
        assert_eq!(admitted.dimension, 1);
        assert_eq!(admitted.slots, vec![0, 1]);
        assert_eq!(admitted.actual_admission_sort, 1);
        assert_eq!(admitted.scheduled_admission_sort, 8);
        assert_eq!((admitted.n1, admitted.n0), (1, 1));

        let bad = vec![Vector::from_slice(&[f32::NAN]), Vector::from_slice(&[0.0])];
        assert_eq!(
            admit_classifier(&bad, &[0_u8, 1], &[0, 1], &spec),
            Err(GradientBoostingClassifierError::NonFiniteTrainingValue { row: 0, feature: 0 })
        );
    }

    #[test]
    fn single_feature_maximum_features_and_raised_caller_limits_admit() {
        let one = rows64(2, 1);
        let mut single_spec = spec64();
        single_spec.limits.max_features = 1;
        single_spec.limits.max_rows = 2;
        let admitted = admit_classifier(&one, &[0_u8, 1], &[0, 1], &single_spec).unwrap();
        assert_eq!(admitted.dimension, 1);
        assert_eq!(admitted.slots, vec![0, 1]);

        let wide = rows64(2, MAX_FEATURES);
        let mut wide_spec = spec64();
        wide_spec.limits.max_features = MAX_FEATURES;
        wide_spec.limits.max_rows = 2;
        wide_spec.limits.max_work = u64::MAX;
        let wide_admitted = admit_classifier(&wide, &[1_u8, 0], &[1, 0], &wide_spec).unwrap();
        assert_eq!(wide_admitted.dimension, MAX_FEATURES);
        assert_eq!(wide_admitted.slots, vec![0, 1]);
        assert_eq!(wide_admitted.scheduled_admission_sort, 8);
    }

    #[test]
    fn zero_and_maximum_work_budgets_do_not_affect_admission() {
        let features = rows64(2, 1);
        let mut zero = spec64();
        zero.limits.max_work = 0;
        let admitted_zero = admit_classifier(&features, &[0_u8, 1], &[0, 1], &zero).unwrap();
        assert_eq!((admitted_zero.n1, admitted_zero.n0), (1, 1));

        let mut maximum = spec64();
        maximum.limits.max_work = u64::MAX;
        let admitted_max = admit_classifier(&features, &[0_u8, 1], &[0, 1], &maximum).unwrap();
        assert_eq!(admitted_zero, admitted_max);
    }

    #[test]
    fn unselected_rows_are_not_inspected_beyond_first_row_width() {
        let features = vec![
            Vector64::from_slice(&[f64::NAN, f64::INFINITY]),
            Vector64::from_slice(&[0.0, 1.0]),
            Vector64::from_slice(&[0.0, 1.0, 2.0]),
            Vector64::from_slice(&[f64::NAN]),
            Vector64::from_slice(&[2.0, 3.0]),
        ];
        let labels = vec![255_u8, 0, 255, 2, 1];
        let admitted = admit_classifier(&features, &labels, &[1, 4], &spec64()).unwrap();
        assert_eq!(admitted.dimension, 2);
        assert_eq!(admitted.slots, vec![1, 4]);
        assert_eq!((admitted.n1, admitted.n0), (1, 1));
    }

    #[test]
    fn selected_invalid_values_follow_source_row_and_feature_order() {
        let mut features = vec![
            Vector64::from_slice(&[1.0, f64::NAN]),
            Vector64::from_slice(&[0.0, 0.0]),
            Vector64::from_slice(&[2.0, 2.0]),
        ];
        // Caller order places row 2 before row 0; selected rows are processed
        // in ascending source-row order, so row 0 wins.
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1, 1], &[2, 0], &spec64()),
            Err(GradientBoostingClassifierError::NonFiniteTrainingValue { row: 0, feature: 1 })
        );

        // Earliest invalid feature wins inside a row.
        features[0] = Vector64::from_slice(&[f64::NAN, f64::INFINITY]);
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1, 1], &[0, 1], &spec64()),
            Err(GradientBoostingClassifierError::NonFiniteTrainingValue { row: 0, feature: 0 })
        );

        // Feature failure precedes label failure in the same row.
        assert_eq!(
            admit_classifier(&features, &[2_u8, 1, 1], &[0, 1], &spec64()),
            Err(GradientBoostingClassifierError::NonFiniteTrainingValue { row: 0, feature: 0 })
        );

        // Earlier selected row's invalid label precedes a later row's
        // non-finite feature even when caller order is reversed.
        let label_row = vec![
            Vector64::from_slice(&[0.0]),
            Vector64::from_slice(&[1.0]),
            Vector64::from_slice(&[f64::NAN]),
        ];
        assert_eq!(
            admit_classifier(&label_row, &[2_u8, 1, 0], &[2, 0], &spec64()),
            Err(GradientBoostingClassifierError::InvalidLabel { row: 0, value: 2 })
        );

        // Invalid labels 2 and 255 are rejected at their ascending rows.
        let finite = rows64(2, 1);
        assert_eq!(
            admit_classifier(&finite, &[2_u8, 1], &[0, 1], &spec64()),
            Err(GradientBoostingClassifierError::InvalidLabel { row: 0, value: 2 })
        );
        assert_eq!(
            admit_classifier(&finite, &[0_u8, 255], &[0, 1], &spec64()),
            Err(GradientBoostingClassifierError::InvalidLabel { row: 1, value: 255 })
        );

        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad = vec![Vector64::from_slice(&[value])];
            assert_eq!(
                admit_classifier(&bad, &[0_u8], &[0], &spec64()),
                Err(GradientBoostingClassifierError::NonFiniteTrainingValue { row: 0, feature: 0 })
            );
        }
    }

    #[test]
    fn shape_empty_row_cap_and_metadata_precedence_is_exact() {
        let rows = rows64(2, 1);
        assert_eq!(
            admit_classifier(&rows, &[0_u8], &[], &spec64()),
            Err(GradientBoostingClassifierError::RowLabelMismatch {
                features: 2,
                labels: 1,
            })
        );
        assert_eq!(
            admit_classifier::<f64, Vector64>(&[], &[0_u8], &[], &spec64()),
            Err(GradientBoostingClassifierError::RowLabelMismatch {
                features: 0,
                labels: 1,
            })
        );

        let mut capped = spec64();
        capped.limits.max_rows = 1;
        assert_eq!(
            admit_classifier(&rows, &[0_u8, 1], &[], &capped),
            Err(GradientBoostingClassifierError::EmptyTrainingRows)
        );

        // Row cap precedes metadata errors (empty features / zero width).
        let mut zero_rows_cap = spec64();
        zero_rows_cap.limits.max_rows = 0;
        assert_eq!(
            admit_classifier::<f64, Vector64>(&[], &[], &[0], &zero_rows_cap),
            Err(GradientBoostingClassifierError::RowCapExceeded { rows: 1, limit: 0 })
        );
        let zero_width = vec![Vector64::from_slice(&[]), Vector64::from_slice(&[])];
        assert_eq!(
            admit_classifier(&zero_width, &[0_u8, 1], &[0, 1], &capped),
            Err(GradientBoostingClassifierError::RowCapExceeded { rows: 2, limit: 1 })
        );

        assert_eq!(
            admit_classifier::<f64, Vector64>(&[], &[], &[0], &spec64()),
            Err(GradientBoostingClassifierError::EmptyFeatures)
        );
        let zero_width_one = vec![Vector64::from_slice(&[])];
        assert_eq!(
            admit_classifier(&zero_width_one, &[0_u8], &[0], &spec64()),
            Err(GradientBoostingClassifierError::ZeroFeatures)
        );

        let hard = rows64(2, MAX_FEATURES + 1);
        assert_eq!(
            admit_classifier(&hard, &[0_u8, 1], &[0, 1], &spec64()),
            Err(GradientBoostingClassifierError::FeatureCapExceeded {
                features: MAX_FEATURES + 1,
                limit: MAX_FEATURES,
            })
        );
        let caller_capped = rows64(2, 3);
        let mut narrow = spec64();
        narrow.limits.max_features = 2;
        assert_eq!(
            admit_classifier(&caller_capped, &[0_u8, 1], &[0, 1], &narrow),
            Err(GradientBoostingClassifierError::FeatureCapExceeded {
                features: 3,
                limit: 2,
            })
        );
        let mut raised_but_hard = spec64();
        raised_but_hard.limits.max_features = MAX_FEATURES + 100;
        assert_eq!(
            admit_classifier(&hard, &[0_u8, 1], &[0, 1], &raised_but_hard),
            Err(GradientBoostingClassifierError::FeatureCapExceeded {
                features: MAX_FEATURES + 1,
                limit: MAX_FEATURES,
            })
        );
    }

    #[test]
    fn index_and_width_scan_report_caller_positions_and_index_precedence() {
        let features = vec![
            Vector64::from_slice(&[0.0, 0.0]),
            Vector64::from_slice(&[0.0, 1.0, 2.0]),
            Vector64::from_slice(&[0.0, 0.0]),
        ];
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1, 0], &[1, 9, 7], &spec64()),
            Err(GradientBoostingClassifierError::EligibleIndexOutOfRange {
                position: 1,
                row: 9,
                len: 3,
            })
        );
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1, 0], &[1, 0], &spec64()),
            Err(GradientBoostingClassifierError::RaggedFeatures {
                position: 0,
                row: 1,
                expected: 2,
                actual: 3,
            })
        );
        let more_ragged = vec![
            Vector64::from_slice(&[0.0, 0.0]),
            Vector64::from_slice(&[0.0, 1.0]),
            Vector64::from_slice(&[0.0, 1.0, 2.0]),
        ];
        assert_eq!(
            admit_classifier(&more_ragged, &[0_u8, 1, 0], &[2, 1], &spec64()),
            Err(GradientBoostingClassifierError::RaggedFeatures {
                position: 0,
                row: 2,
                expected: 2,
                actual: 3,
            })
        );
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1, 0], &[9, 8], &spec64()),
            Err(GradientBoostingClassifierError::EligibleIndexOutOfRange {
                position: 0,
                row: 9,
                len: 3,
            })
        );

        // Width failure precedes workspace preflight failure.
        let mut tiny = spec64();
        tiny.limits.max_workspace_bytes = 1;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1, 0], &[1, 0], &tiny),
            Err(GradientBoostingClassifierError::RaggedFeatures {
                position: 0,
                row: 1,
                expected: 2,
                actual: 3,
            })
        );
    }

    #[test]
    fn workspace_preflight_precedes_duplicate_value_and_spec_failures() {
        let features = rows64(2, 1);
        let mut tiny = spec64();
        tiny.limits.max_workspace_bytes = 1;
        tiny.rounds = 0;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 0], &tiny),
            Err(GradientBoostingClassifierError::Capacity { limit: 1 })
        );

        let mut overflowing = spec64();
        overflowing.max_leaves = usize::MAX;
        overflowing.rounds = 0;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 0], &overflowing),
            Err(GradientBoostingClassifierError::NumericOverflow {
                phase: "workspace bytes",
            })
        );

        let mut zero_leaves = spec64();
        zero_leaves.max_leaves = 0;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &zero_leaves),
            Err(GradientBoostingClassifierError::NumericOverflow {
                phase: "workspace bytes",
            })
        );

        // Representable max_leaves just over the hard cap reaches spec
        // validation and reports InvalidSpec, not a workspace phase.
        let mut oversized_leaves = spec64();
        oversized_leaves.max_leaves = MAX_LEAVES + 1;
        oversized_leaves.limits.max_workspace_bytes = usize::MAX;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &oversized_leaves),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "max_leaves",
            })
        );
    }

    #[test]
    fn duplicate_diagnostics_are_deterministic_across_orders() {
        let features = rows64(10, 1);
        let labels = [0_u8; 10];
        assert_eq!(
            admit_classifier(&features, &labels, &[2, 9, 2, 9], &spec64()),
            Err(GradientBoostingClassifierError::DuplicateEligibleRow {
                row: 2,
                first_position: 0,
                duplicate_position: 2,
            })
        );
        assert_eq!(
            admit_classifier(&features, &labels, &[4, 4, 4], &spec64()),
            Err(GradientBoostingClassifierError::DuplicateEligibleRow {
                row: 4,
                first_position: 0,
                duplicate_position: 1,
            })
        );
        assert_eq!(
            admit_classifier(&features, &labels, &[9, 8, 9, 8, 7, 7], &spec64()),
            Err(GradientBoostingClassifierError::DuplicateEligibleRow {
                row: 7,
                first_position: 4,
                duplicate_position: 5,
            })
        );
        assert_eq!(
            admit_classifier(&features, &labels, &[5, 3, 5, 3], &spec64()),
            Err(GradientBoostingClassifierError::DuplicateEligibleRow {
                row: 3,
                first_position: 1,
                duplicate_position: 3,
            })
        );

        // Duplicate precedes selected-value and specification failures.
        let bad = vec![
            Vector64::from_slice(&[f64::NAN]),
            Vector64::from_slice(&[0.0]),
        ];
        assert_eq!(
            admit_classifier(&bad, &[255_u8, 0], &[0, 0], &spec64()),
            Err(GradientBoostingClassifierError::DuplicateEligibleRow {
                row: 0,
                first_position: 0,
                duplicate_position: 1,
            })
        );
        let mut invalid_spec = spec64();
        invalid_spec.rounds = 0;
        assert_eq!(
            admit_classifier(&features, &labels, &[0, 0], &invalid_spec),
            Err(GradientBoostingClassifierError::DuplicateEligibleRow {
                row: 0,
                first_position: 0,
                duplicate_position: 1,
            })
        );

        for order in [vec![0, 1, 2, 3], vec![3, 2, 1, 0], vec![2, 0, 3, 1]] {
            let rows = rows64(4, 1);
            let labels = balanced_labels(4);
            let admitted = admit_classifier(&rows, &labels, &order, &spec64()).unwrap();
            assert_eq!(admitted.slots, vec![0, 1, 2, 3]);
            assert_eq!(admitted.scheduled_admission_sort, 24);
            let repeat = admit_classifier(&rows, &labels, &order, &spec64()).unwrap();
            assert_eq!(admitted.actual_admission_sort, repeat.actual_admission_sort);
            if order == [0, 1, 2, 3] {
                assert_eq!(admitted.actual_admission_sort, 7);
            }
        }
    }

    #[test]
    fn invalid_labels_single_class_and_spec_validation_order() {
        let features = rows64(2, 1);
        assert_eq!(
            admit_classifier(&features, &[0_u8, 0], &[0, 1], &spec64()),
            Err(GradientBoostingClassifierError::SingleClassTraining {
                present_class: 0,
                rows: 2,
            })
        );
        assert_eq!(
            admit_classifier(&features, &[1_u8, 1], &[0, 1], &spec64()),
            Err(GradientBoostingClassifierError::SingleClassTraining {
                present_class: 1,
                rows: 2,
            })
        );
        let mut invalid_rounds = spec64();
        invalid_rounds.rounds = 0;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 0], &[0, 1], &invalid_rounds),
            Err(GradientBoostingClassifierError::SingleClassTraining {
                present_class: 0,
                rows: 2,
            })
        );
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &invalid_rounds),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "rounds" })
        );

        let mut multiple = spec64();
        multiple.rounds = 0;
        multiple.max_depth = MAX_DEPTH + 1;
        multiple.min_samples_leaf = 0;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &multiple),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "rounds" })
        );
        multiple.rounds = 1;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &multiple),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "max_depth" })
        );
        multiple.max_depth = 1;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &multiple),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "min_samples_leaf",
            })
        );
        multiple.min_samples_leaf = 1;
        multiple.learning_rate = 1.5;
        multiple.max_predictions = 0;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &multiple),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "learning_rate",
            })
        );
        multiple.learning_rate = 0.5;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &multiple),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "max_predictions",
            })
        );
        multiple.max_predictions = 1;
        multiple.limits.max_total_nodes = 0;
        multiple.limits.max_retained_bytes = 0;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &multiple),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_total_nodes",
            })
        );
        multiple.limits.max_total_nodes = 1;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &multiple),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_retained_bytes",
            })
        );
        // A zero row limit is an admission row-cap failure because step 3
        // precedes specification validation.
        let mut zero_rows = spec64();
        zero_rows.limits.max_rows = 0;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &zero_rows),
            Err(GradientBoostingClassifierError::RowCapExceeded { rows: 2, limit: 0 })
        );
    }

    #[test]
    fn workspace_cap_exact_and_one_below_match_independent_peak() {
        let features64 = rows64(2, 1);
        let expected64 = independent_peak_f64(2, 4).unwrap();
        let mut exact = spec64();
        exact.limits.max_workspace_bytes = expected64;
        assert!(admit_classifier(&features64, &[0_u8, 1], &[0, 1], &exact).is_ok());
        let mut below = spec64();
        below.limits.max_workspace_bytes = expected64 - 1;
        assert_eq!(
            admit_classifier(&features64, &[0_u8, 1], &[0, 1], &below),
            Err(GradientBoostingClassifierError::Capacity {
                limit: expected64 - 1,
            })
        );

        let features32 = rows32(2, 1);
        let expected32 = independent_peak_f32(2, 4).unwrap();
        let mut exact32 = spec32();
        exact32.limits.max_workspace_bytes = expected32;
        assert!(admit_classifier(&features32, &[1_u8, 0], &[0, 1], &exact32).is_ok());
        let mut below32 = spec32();
        below32.limits.max_workspace_bytes = expected32 - 1;
        assert_eq!(
            admit_classifier(&features32, &[1_u8, 0], &[0, 1], &below32),
            Err(GradientBoostingClassifierError::Capacity {
                limit: expected32 - 1,
            })
        );

        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            assert_eq!(size_of::<f64>(), 8);
            assert_eq!(size_of::<f32>(), 4);
            assert_eq!(size_of::<CompensatedSum<f64>>(), 16);
            assert_eq!(size_of::<CompensatedSum<f32>>(), 8);
            assert_eq!(size_of::<ArenaNode<f64>>(), 40);
            assert_eq!(size_of::<ArenaNode<f32>>(), 32);
            assert_eq!(size_of::<Task>(), 32);
            assert_eq!(size_of::<LeafRange<f64>>(), 24);
            assert_eq!(size_of::<LeafRange<f32>>(), 24);
            assert_eq!(size_of::<DecisionTreeNode64>(), 40);
            assert_eq!(size_of::<DecisionTreeNode>(), 32);
            assert_eq!(independent_row_f64(4), Some(608));
            assert_eq!(independent_row_f32(4), Some(416));
            assert_eq!(independent_workspace_f64(4), Some(1111));
            assert_eq!(independent_workspace_f32(4), Some(999));
            assert_eq!(expected64, 1415);
            assert_eq!(expected32, 1207);
        }
    }

    #[test]
    fn maximum_supported_leaves_preflight_is_arithmetic_only() {
        let features64 = rows64(2, 1);
        let expected64 = independent_peak_f64(2, MAX_LEAVES).unwrap();
        let mut spec = spec64();
        spec.max_leaves = MAX_LEAVES;
        spec.limits.max_workspace_bytes = expected64;
        assert!(admit_classifier(&features64, &[0_u8, 1], &[0, 1], &spec).is_ok());
        spec.limits.max_workspace_bytes = expected64 - 1;
        assert_eq!(
            admit_classifier(&features64, &[0_u8, 1], &[0, 1], &spec),
            Err(GradientBoostingClassifierError::Capacity {
                limit: expected64 - 1,
            })
        );

        let features32 = rows32(2, 1);
        let expected32 = independent_peak_f32(2, MAX_LEAVES).unwrap();
        let mut spec = spec32();
        spec.max_leaves = MAX_LEAVES;
        spec.limits.max_workspace_bytes = expected32;
        assert!(admit_classifier(&features32, &[1_u8, 0], &[0, 1], &spec).is_ok());
        spec.limits.max_workspace_bytes = expected32 - 1;
        assert_eq!(
            admit_classifier(&features32, &[1_u8, 0], &[0, 1], &spec),
            Err(GradientBoostingClassifierError::Capacity {
                limit: expected32 - 1,
            })
        );

        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            assert_eq!(expected64, 20_578_463);
            assert_eq!(expected32, 18_481_231);
        }
    }

    #[test]
    fn extreme_limits_and_memory_overflow_remain_typed() {
        let features = rows64(2, 1);
        let mut extreme = spec64();
        extreme.limits.max_rows = usize::MAX;
        extreme.limits.max_features = MAX_FEATURES;
        extreme.limits.max_workspace_bytes = usize::MAX;
        extreme.limits.max_work = u64::MAX;
        assert!(admit_classifier(&features, &[0_u8, 1], &[0, 1], &extreme).is_ok());

        let mut overflow_leaves = spec64();
        overflow_leaves.max_leaves = usize::MAX;
        overflow_leaves.limits.max_workspace_bytes = usize::MAX;
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &overflow_leaves),
            Err(GradientBoostingClassifierError::NumericOverflow {
                phase: "workspace bytes",
            })
        );
        assert_eq!(
            admit_classifier(&features, &[0_u8, 1], &[0, 1], &spec64())
                .unwrap()
                .n1,
            1
        );
    }

    #[test]
    fn failure_is_atomic_preserves_inputs_and_retry_matches_clean_call() {
        let features = rows64(3, 2);
        let features_before: Vec<Vec<f64>> =
            features.iter().map(|row| row.as_slice().to_vec()).collect();
        let mut labels = vec![0_u8, 255, 1];
        let labels_before = labels.clone();
        let eligible = vec![0usize, 1, 2];
        let eligible_before = eligible.clone();
        assert_eq!(
            admit_classifier(&features, &labels, &eligible, &spec64()),
            Err(GradientBoostingClassifierError::InvalidLabel { row: 1, value: 255 })
        );
        assert_eq!(labels, labels_before);
        assert_eq!(eligible, eligible_before);
        let after: Vec<Vec<f64>> = features.iter().map(|row| row.as_slice().to_vec()).collect();
        assert_eq!(after, features_before);

        labels[1] = 0;
        let retried = admit_classifier(&features, &labels, &eligible, &spec64()).unwrap();
        let clean = admit_classifier(&features, &labels, &eligible, &spec64()).unwrap();
        assert_eq!(retried, clean);
        assert_eq!((retried.n1, retried.n0), (1, 2));
        assert_eq!(retried.slots, vec![0, 1, 2]);

        // Duplicate retry after correcting the eligible set.
        let duplicate = admit_classifier(&features, &labels, &[0, 0, 1], &spec64()).unwrap_err();
        assert!(matches!(
            duplicate,
            GradientBoostingClassifierError::DuplicateEligibleRow { row: 0, .. }
        ));
        let corrected = admit_classifier(&features, &labels, &[0, 1, 2], &spec64()).unwrap();
        assert_eq!(corrected, clean);
    }

    #[test]
    fn checked_actual_admission_sort_narrowing_bounds() {
        assert_eq!(checked_actual_admission_sort(0), Ok(0));
        assert_eq!(checked_actual_admission_sort(1), Ok(1));
        assert_eq!(
            checked_actual_admission_sort(u64::MAX as u128 - 1),
            Ok(u64::MAX - 1)
        );
        assert_eq!(
            checked_actual_admission_sort(u64::MAX as u128),
            Ok(u64::MAX)
        );
        assert_eq!(
            checked_actual_admission_sort(u64::MAX as u128 + 1),
            Err(GradientBoostingClassifierError::NumericOverflow {
                phase: "static work charge",
            })
        );
        assert_eq!(
            checked_actual_admission_sort(u128::MAX),
            Err(GradientBoostingClassifierError::NumericOverflow {
                phase: "static work charge",
            })
        );
        assert_ne!(
            checked_actual_admission_sort(u64::MAX as u128 + 1),
            Ok(u64::MAX)
        );
    }

    #[test]
    fn arithmetic_only_workspace_and_scheduled_witnesses() {
        #[cfg(target_pointer_width = "64")]
        {
            let n = 160000000000000000_usize;
            assert_eq!(
                2u128 * n as u128 * 58u128 + 2u128 * n as u128,
                18880000000000000000
            );
            assert!(2u128 * n as u128 * 58u128 + 2u128 * n as u128 > u64::MAX as u128);
            assert_eq!(
                work::checked_admission_sort_charge(n, "static work charge"),
                Err(GradientBoostingClassifierError::NumericOverflow {
                    phase: "static work charge",
                })
            );
            assert_eq!(
                memory::fit_workspace_peak_bytes::<f32>(n, 1),
                independent_peak_f32(n, 1)
            );
            assert!(memory::fit_workspace_peak_bytes::<f32>(n, 1).is_some());

            let n2 = 170000000000000000_usize;
            let extraction_witness = 18718539247696576517_u128;
            assert_eq!(
                2u128 * (57u128 * n2 as u128 - (1u128 << 58) + 2u128) - (n2 as u128 - 1) / 2u128,
                extraction_witness
            );
            assert!(extraction_witness > u64::MAX as u128);
            assert_eq!(
                work::checked_admission_sort_charge(n2, "static work charge"),
                Err(GradientBoostingClassifierError::NumericOverflow {
                    phase: "static work charge",
                })
            );
            assert_eq!(
                memory::fit_workspace_peak_bytes::<f32>(n2, 1),
                independent_peak_f32(n2, 1)
            );
            assert!(memory::fit_workspace_peak_bytes::<f32>(n2, 1).is_some());
            assert_eq!(
                checked_actual_admission_sort(extraction_witness),
                Err(GradientBoostingClassifierError::NumericOverflow {
                    phase: "static work charge",
                })
            );
        }

        #[cfg(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))]
        {
            let n = 160000000000000000_usize;
            assert_eq!(
                memory::fit_row_bytes_classifier::<f32>(n),
                Some(16640000000000000000)
            );
            assert_eq!(memory::workspace_bytes_classifier::<f32>(1), Some(153));
            assert_eq!(
                memory::fit_workspace_peak_bytes::<f32>(n, 1),
                Some(16640000000000000153)
            );

            let n2 = 170000000000000000_usize;
            assert_eq!(
                memory::fit_row_bytes_classifier::<f32>(n2),
                Some(17680000000000000000)
            );
            assert_eq!(
                memory::fit_workspace_peak_bytes::<f32>(n2, 1),
                Some(17680000000000000153)
            );
        }
    }
}
