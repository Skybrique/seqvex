//! Unique eligible-row admission and dense slot construction.

use super::build::{self, Profile};
use super::error::GradientBoostingError;
use super::memory;
use super::row::FeatureRow;
use super::shared::admission::{self as shared_admission};
#[cfg(test)]
use super::shared::admission::{DuplicateEntry, entry_less};
use super::spec::{GradientBoostingSpec, MAX_FEATURES};

pub(crate) struct Admitted {
    pub(crate) dimension: usize,
    pub(crate) slots: Vec<usize>,
    pub(crate) actual_admission_sort: u64,
    pub(crate) scheduled_admission_sort: u64,
}

fn map_unique_failure(failure: shared_admission::UniqueFailure) -> GradientBoostingError {
    match failure {
        shared_admission::UniqueFailure::AllocationFailed => {
            GradientBoostingError::AllocationFailed
        }
        shared_admission::UniqueFailure::Duplicate {
            row,
            first_position,
            duplicate_position,
        } => GradientBoostingError::DuplicateEligibleRow {
            row,
            first_position,
            duplicate_position,
        },
    }
}

pub(crate) fn admit<P: Profile, R: FeatureRow<P>>(
    features: &[R],
    targets: &[P],
    eligible_rows: &[usize],
    spec: &GradientBoostingSpec<P>,
    node_size: usize,
) -> Result<Admitted, GradientBoostingError> {
    if features.len() != targets.len() {
        return Err(GradientBoostingError::RowTargetMismatch {
            features: features.len(),
            targets: targets.len(),
        });
    }
    if eligible_rows.is_empty() {
        return Err(GradientBoostingError::EmptyTrainingRows);
    }

    let rows = eligible_rows.len();
    if rows > spec.limits.max_rows {
        return Err(GradientBoostingError::RowCapExceeded {
            rows,
            limit: spec.limits.max_rows,
        });
    }

    let first = features
        .first()
        .ok_or(GradientBoostingError::EmptyFeatures)?;
    let dimension = first.width();
    if dimension == 0 {
        return Err(GradientBoostingError::ZeroFeatures);
    }
    if dimension > MAX_FEATURES || dimension > spec.limits.max_features {
        return Err(GradientBoostingError::FeatureCapExceeded {
            features: dimension,
            limit: spec.limits.max_features.min(MAX_FEATURES),
        });
    }

    let scan =
        shared_admission::scan_index_width(eligible_rows, features.len(), dimension, |row| {
            features[row].width()
        });
    if let Some(failure) = scan.index_error {
        return Err(GradientBoostingError::EligibleIndexOutOfRange {
            position: failure.position,
            row: failure.row,
            len: failure.len,
        });
    }
    if let Some(failure) = scan.width_error {
        return Err(GradientBoostingError::RaggedFeatures {
            position: failure.position,
            row: failure.row,
            expected: failure.expected,
            actual: failure.actual,
        });
    }

    let node_workspace = build::workspace_bytes::<P>(spec.max_leaves).ok_or(
        GradientBoostingError::NumericOverflow {
            phase: "workspace bytes",
        },
    )?;
    let fit_workspace = memory::fit_row_bytes::<P>(rows)
        .and_then(|bytes| bytes.checked_add(node_workspace))
        .ok_or(GradientBoostingError::NumericOverflow {
            phase: "workspace bytes",
        })?;
    let workspace = memory::admission_bytes(rows)
        .map_or(fit_workspace, |admission| admission.max(fit_workspace));
    let _ = node_size;
    if workspace > spec.limits.max_workspace_bytes {
        return Err(GradientBoostingError::Capacity {
            limit: spec.limits.max_workspace_bytes,
        });
    }

    let (unique, scheduled_admission_sort) =
        shared_admission::unique_sorted_rows_with_hook(eligible_rows, || {
            crate::models::trees::gradient_boosting::work::admission_sort_charge(rows)
        })
        .map_err(map_unique_failure)?;
    let actual_sort = unique.actual_sort;
    let slots = unique.slots;

    let mut envelope_row = None;
    for &row in &slots {
        for feature in 0..dimension {
            if !features[row].feature(feature).is_finite() {
                return Err(GradientBoostingError::NonFiniteTrainingValue { row });
            }
        }
        let target = targets[row];
        if !target.is_finite() {
            return Err(GradientBoostingError::NonFiniteTrainingValue { row });
        }
        if target.abs() > P::target_limit() {
            envelope_row.get_or_insert(row);
        }
    }
    if let Some(row) = envelope_row {
        return Err(GradientBoostingError::TargetEnvelopeExceeded { row });
    }

    spec.validate()?;

    // Preserve regression behavior for every representable comparison count.
    // An unrepresentable exact count maps through the existing static-work
    // charge overflow boundary after all admission validation.
    let actual_admission_sort =
        u64::try_from(actual_sort).map_err(|_| GradientBoostingError::NumericOverflow {
            phase: "static work charge",
        })?;

    Ok(Admitted {
        dimension,
        slots,
        actual_admission_sort,
        scheduled_admission_sort,
    })
}

#[cfg(test)]
mod tests {
    use crate::foundation::numerical::{Vector, Vector64};

    use super::*;
    use crate::models::trees::gradient_boosting::spec::{
        GradientBoostingSpec32, GradientBoostingSpec64,
    };

    fn spec64() -> GradientBoostingSpec64 {
        GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.5)
    }

    #[test]
    fn sparse_rows_use_sized_slots_and_preserve_source_order() {
        let features: Vec<Vector64> = (0..10)
            .map(|row| Vector64::from_slice(&[row as f64]))
            .collect();
        let targets = [0.0_f64; 10];
        let admitted = admit(&features, &targets, &[2, 9], &spec64(), 32).unwrap();
        assert_eq!(admitted.dimension, 1);
        assert_eq!(admitted.slots, vec![2, 9]);
        assert_eq!(admitted.scheduled_admission_sort, 8);
        assert!(admitted.actual_admission_sort <= admitted.scheduled_admission_sort);
    }

    #[test]
    fn row_cap_precedes_index_scan() {
        let features = vec![Vector64::from_slice(&[0.0])];
        let targets = [0.0_f64];
        let mut spec = spec64();
        spec.limits.max_rows = 1;
        let eligible = vec![0, 99];
        assert!(matches!(
            admit(&features, &targets, &eligible, &spec, 32),
            Err(GradientBoostingError::RowCapExceeded { rows: 2, limit: 1 })
        ));
    }

    #[test]
    fn index_error_precedes_width_mismatch_and_finishes_scan() {
        let features = vec![
            Vector64::from_slice(&[0.0]),
            Vector64::from_slice(&[0.0, 1.0]),
        ];
        let targets = [0.0_f64, 1.0];
        assert!(matches!(
            admit(&features, &targets, &[1, 7], &spec64(), 32),
            Err(GradientBoostingError::EligibleIndexOutOfRange { position: 1, .. })
        ));
        assert!(matches!(
            admit(&features, &targets, &[1], &spec64(), 32),
            Err(GradientBoostingError::RaggedFeatures { position: 0, .. })
        ));
    }

    #[test]
    fn duplicate_reports_lowest_row_and_smallest_positions() {
        let features: Vec<Vector64> = (0..10).map(|_| Vector64::from_slice(&[0.0])).collect();
        let targets = [0.0_f64; 10];
        assert!(matches!(
            admit(&features, &targets, &[2, 9, 2, 9], &spec64(), 32),
            Err(GradientBoostingError::DuplicateEligibleRow {
                row: 2,
                first_position: 0,
                duplicate_position: 2,
            })
        ));
    }

    #[test]
    fn duplicate_entry_ordering_is_preserved_for_wide_rows() {
        let a = DuplicateEntry {
            row: 1usize << 32,
            position: 1,
        };
        let b = DuplicateEntry {
            row: 1usize << 32,
            position: 2,
        };
        assert!(entry_less(a, b));
        assert!(!entry_less(b, a));
        assert_eq!(
            std::mem::size_of::<DuplicateEntry>(),
            2 * std::mem::size_of::<usize>()
        );
    }

    #[test]
    fn non_finite_value_precedes_a_prior_or_same_row_envelope_error() {
        let huge = 2.0_f64.powi(401);
        let features = vec![
            Vector64::from_slice(&[0.0]),
            Vector64::from_slice(&[f64::NAN]),
        ];
        let targets = [huge, 0.0];
        assert!(matches!(
            admit(&features, &targets, &[0, 1], &spec64(), 32),
            Err(GradientBoostingError::NonFiniteTrainingValue { row: 1 })
        ));

        let features = vec![Vector64::from_slice(&[f64::NAN])];
        let targets = [huge];
        assert!(matches!(
            admit(&features, &targets, &[0], &spec64(), 32),
            Err(GradientBoostingError::NonFiniteTrainingValue { row: 0 })
        ));
    }

    #[test]
    fn f32_specs_are_admitted_without_f64_promotion() {
        let features = vec![Vector::from_slice(&[0.0_f32])];
        let targets = [0.0_f32];
        let spec = GradientBoostingSpec32::new(1, 1, 2, 1, 0.0, 0.0, 0.5);
        let admitted = admit(&features, &targets, &[0], &spec, 24).unwrap();
        assert_eq!(admitted.slots, vec![0]);
        assert_eq!(admitted.scheduled_admission_sort, 4);
        assert_eq!(admitted.actual_admission_sort, 0);
    }
}
