//! Unique eligible-row admission and dense slot construction.

use super::build::{self, Profile};
use super::error::GradientBoostingError;
use super::memory;
use super::row::FeatureRow;
use super::spec::{GradientBoostingSpec, MAX_FEATURES, MAX_ROWS};

#[derive(Debug, Clone, Copy)]
struct DuplicateEntry {
    row: u32,
    position: u32,
}

pub(crate) struct Admitted {
    pub(crate) dimension: usize,
    pub(crate) slots: Vec<usize>,
    pub(crate) actual_admission_sort: u64,
    pub(crate) scheduled_admission_sort: u64,
}

fn encode_row(value: usize) -> Result<u32, GradientBoostingError> {
    u32::try_from(value).map_err(|_| GradientBoostingError::NumericOverflow {
        phase: "eligible index encoding",
    })
}

fn encode_position(value: usize) -> Result<u32, GradientBoostingError> {
    u32::try_from(value).map_err(|_| GradientBoostingError::NumericOverflow {
        phase: "eligible position encoding",
    })
}

fn entry_less(left: DuplicateEntry, right: DuplicateEntry) -> bool {
    (left.row, left.position) < (right.row, right.position)
}

fn sift_down(entries: &mut [DuplicateEntry], mut root: usize, end: usize, comparisons: &mut u64) {
    loop {
        let mut selected = root;
        let child = 2 * root + 1;
        if child < end {
            *comparisons += 1;
            if entry_less(entries[selected], entries[child]) {
                selected = child;
            }
        }
        if child + 1 < end {
            *comparisons += 1;
            if entry_less(entries[selected], entries[child + 1]) {
                selected = child + 1;
            }
        }
        if selected == root {
            break;
        }
        entries.swap(root, selected);
        root = selected;
    }
}

fn heapsort(entries: &mut [DuplicateEntry]) -> u64 {
    let n = entries.len();
    let mut comparisons = 0u64;
    if n < 2 {
        return comparisons;
    }
    for root in (0..n / 2).rev() {
        sift_down(entries, root, n, &mut comparisons);
    }
    for end in (1..n).rev() {
        entries.swap(0, end);
        sift_down(entries, 0, end, &mut comparisons);
    }
    comparisons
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
    if rows > MAX_ROWS || rows > spec.limits.max_rows {
        return Err(GradientBoostingError::RowCapExceeded {
            rows,
            limit: spec.limits.max_rows.min(MAX_ROWS),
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

    let mut index_error = None;
    let mut width_error = None;
    for (position, &row) in eligible_rows.iter().enumerate() {
        if row >= features.len() {
            index_error.get_or_insert(GradientBoostingError::EligibleIndexOutOfRange {
                position,
                row,
                len: features.len(),
            });
            continue;
        }
        let actual = features[row].width();
        if actual != dimension {
            width_error.get_or_insert(GradientBoostingError::RaggedFeatures {
                position,
                row,
                expected: dimension,
                actual,
            });
        }
    }
    if let Some(error) = index_error {
        return Err(error);
    }
    if let Some(error) = width_error {
        return Err(error);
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

    let mut entries = Vec::new();
    entries
        .try_reserve_exact(rows)
        .map_err(|_| GradientBoostingError::AllocationFailed)?;
    for (position, &row) in eligible_rows.iter().enumerate() {
        entries.push(DuplicateEntry {
            row: encode_row(row)?,
            position: encode_position(position)?,
        });
    }
    let actual_admission_sort = heapsort(&mut entries);
    let scheduled_admission_sort =
        crate::models::trees::gradient_boosting::work::admission_sort_charge(rows);

    let mut slots = Vec::new();
    slots
        .try_reserve_exact(rows)
        .map_err(|_| GradientBoostingError::AllocationFailed)?;
    let mut previous: Option<DuplicateEntry> = None;
    for &entry in &entries {
        if let Some(prior) = previous {
            if prior.row == entry.row {
                return Err(GradientBoostingError::DuplicateEligibleRow {
                    row: prior.row as usize,
                    first_position: prior.position as usize,
                    duplicate_position: entry.position as usize,
                });
            }
        }
        slots.push(entry.row as usize);
        previous = Some(entry);
    }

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
    fn checked_index_encoding_never_wraps_a_wide_row() {
        assert!(matches!(
            encode_row(1usize << 32),
            Err(GradientBoostingError::NumericOverflow {
                phase: "eligible index encoding"
            })
        ));
        assert!(matches!(
            encode_position(1usize << 32),
            Err(GradientBoostingError::NumericOverflow {
                phase: "eligible position encoding"
            })
        ));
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
