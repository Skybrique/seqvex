//! Public admission, limit, precedence, capacity and workspace controls.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::trees::gradient_boosting::{
    GradientBoostingClassifierError, GradientBoostingClassifierFitError,
    GradientBoostingClassifierLimits, GradientBoostingClassifierSpec32,
    GradientBoostingClassifierSpec64, fit_classifier_f32, fit_classifier_f64,
};

fn spec64(rounds: usize) -> GradientBoostingClassifierSpec64 {
    GradientBoostingClassifierSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn spec32(rounds: usize) -> GradientBoostingClassifierSpec32 {
    GradientBoostingClassifierSpec32::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn literal64() -> Vec<Vector64> {
    [0.0_f64, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector64::from_slice(&[x]))
        .collect()
}

fn literal32() -> Vec<Vector> {
    [0.0_f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|&x| Vector::from_slice(&[x]))
        .collect()
}

fn balanced_labels() -> Vec<u8> {
    vec![0, 0, 1, 1]
}

fn error64(
    features: &[Vector64],
    labels: &[u8],
    eligible: &[usize],
    spec: &GradientBoostingClassifierSpec64,
) -> GradientBoostingClassifierFitError {
    fit_classifier_f64(features, labels, eligible, spec).unwrap_err()
}

#[test]
fn full_selected_set_supports_non_contiguous_rows_and_sentinel_unselected_data() {
    let mut features: Vec<Vector64> = (0..20)
        .map(|row| vector64(if row % 2 == 0 { 0.0 } else { 1.0 }))
        .collect();
    features[0] = Vector64::from_slice(&[f64::NAN]);
    features[1] = Vector64::from_slice(&[f64::INFINITY]);
    let mut labels = vec![255u8; 20];
    let eligible: Vec<usize> = vec![19, 2, 5, 4, 17, 8, 11, 14, 7, 10, 13, 16];
    for (index, &row) in eligible.iter().enumerate() {
        labels[row] = (index % 2) as u8;
    }

    let mut spec = GradientBoostingClassifierSpec64::new(2, 2, 3, 1, 0.0, 0.0, 0.0, 0.5);
    spec.limits.max_rows = 8;
    assert_eq!(
        error64(&features, &labels, &eligible, &spec).cause,
        GradientBoostingClassifierError::RowCapExceeded { rows: 12, limit: 8 }
    );

    spec.limits.max_rows = 12;
    let model = fit_classifier_f64(&features, &labels, &eligible, &spec).unwrap();
    assert_eq!(model.feature_dimension(), 1);
    assert_eq!(model.initial_score().to_bits(), 0.0_f64.to_bits());
    assert_eq!(model.rounds(), 2);
    assert_eq!(model.trees().len(), 2);
    assert!(model.retained_bytes() > 0);
}

fn vector64(value: f64) -> Vector64 {
    Vector64::from_slice(&[value])
}

#[test]
fn admission_shape_metadata_index_width_duplicate_and_value_precedence() {
    let features = literal64();
    let labels = balanced_labels();
    let eligible = [0usize, 1, 2, 3];

    assert_eq!(
        error64(&features, &[0, 0, 1], &eligible, &spec64(1)).cause,
        GradientBoostingClassifierError::RowLabelMismatch {
            features: 4,
            labels: 3,
        }
    );
    assert_eq!(
        error64(&features, &labels, &[], &spec64(1)).cause,
        GradientBoostingClassifierError::EmptyTrainingRows
    );
    assert_eq!(
        error64(&[], &[], &[0], &spec64(1)).cause,
        GradientBoostingClassifierError::EmptyFeatures
    );
    let empty_rows: Vec<Vector64> = vec![Vector64::from_slice(&[])];
    assert_eq!(
        error64(&empty_rows, &[0], &[0], &spec64(1)).cause,
        GradientBoostingClassifierError::ZeroFeatures
    );

    let mut row_cap = spec64(1);
    row_cap.limits.max_rows = 3;
    assert_eq!(
        error64(&features, &labels, &eligible, &row_cap).cause,
        GradientBoostingClassifierError::RowCapExceeded { rows: 4, limit: 3 }
    );

    let mut feature_cap = spec64(1);
    feature_cap.limits.max_features = 0;
    let feature_error =
        fit_classifier_f64(&features, &labels, &eligible, &feature_cap).unwrap_err();
    assert_eq!(
        feature_error.cause,
        GradientBoostingClassifierError::FeatureCapExceeded {
            features: 1,
            limit: 0,
        }
    );

    let mut ragged = features.clone();
    ragged[1] = Vector64::from_slice(&[1.0, 2.0]);
    assert_eq!(
        error64(&ragged, &labels, &eligible, &spec64(1)).cause,
        GradientBoostingClassifierError::RaggedFeatures {
            position: 1,
            row: 1,
            expected: 1,
            actual: 2,
        }
    );
    assert_eq!(
        error64(&features, &labels, &[0, 1, 4], &spec64(1)).cause,
        GradientBoostingClassifierError::EligibleIndexOutOfRange {
            position: 2,
            row: 4,
            len: 4,
        }
    );
    assert_eq!(
        error64(&ragged, &labels, &[0, 1, 4], &spec64(1)).cause,
        GradientBoostingClassifierError::EligibleIndexOutOfRange {
            position: 2,
            row: 4,
            len: 4,
        }
    );

    assert_eq!(
        error64(&features, &labels, &[2, 3, 2, 3], &spec64(1)).cause,
        GradientBoostingClassifierError::DuplicateEligibleRow {
            row: 2,
            first_position: 0,
            duplicate_position: 2,
        }
    );

    let mut bad_values = features.clone();
    bad_values[0] = Vector64::from_slice(&[f64::NAN]);
    let mut bad_labels = labels.clone();
    bad_labels[0] = 2;
    assert_eq!(
        error64(&bad_values, &bad_labels, &eligible, &spec64(1)).cause,
        GradientBoostingClassifierError::NonFiniteTrainingValue { row: 0, feature: 0 }
    );
    assert_eq!(
        error64(&features, &bad_labels, &eligible, &spec64(1)).cause,
        GradientBoostingClassifierError::InvalidLabel { row: 0, value: 2 }
    );

    let single_zero = vec![0u8, 0, 0, 0];
    assert_eq!(
        error64(&features, &single_zero, &eligible, &spec64(1)).cause,
        GradientBoostingClassifierError::SingleClassTraining {
            present_class: 0,
            rows: 4,
        }
    );
    let single_one = vec![1u8, 1, 1, 1];
    assert_eq!(
        error64(&features, &single_one, &eligible, &spec64(1)).cause,
        GradientBoostingClassifierError::SingleClassTraining {
            present_class: 1,
            rows: 4,
        }
    );

    let mut invalid_spec = spec64(1);
    invalid_spec.rounds = 0;
    assert_eq!(
        error64(&features, &single_zero, &eligible, &invalid_spec).cause,
        GradientBoostingClassifierError::SingleClassTraining {
            present_class: 0,
            rows: 4,
        }
    );
    assert_eq!(
        error64(&features, &labels, &eligible, &invalid_spec).cause,
        GradientBoostingClassifierError::InvalidSpec { field: "rounds" }
    );
    assert_eq!(
        error64(&features, &labels, &[0, 0], &invalid_spec).cause,
        GradientBoostingClassifierError::DuplicateEligibleRow {
            row: 0,
            first_position: 0,
            duplicate_position: 1,
        }
    );
    assert_eq!(
        error64(&features, &labels, &[0, 0, 0], &spec64(1)).cause,
        GradientBoostingClassifierError::DuplicateEligibleRow {
            row: 0,
            first_position: 0,
            duplicate_position: 1,
        }
    );

    let mut workspace_preflight = spec64(1);
    workspace_preflight.limits.max_workspace_bytes = 0;
    assert_eq!(
        error64(&features, &labels, &[0, 0], &workspace_preflight).cause,
        GradientBoostingClassifierError::Capacity { limit: 0 }
    );
}

#[test]
fn duplicate_and_out_of_range_field_diagnostics_are_typed_and_stable() {
    let features = literal64();
    let labels = balanced_labels();
    assert_eq!(
        error64(&features, &labels, &[1, 3, 3, 1], &spec64(1)),
        GradientBoostingClassifierFitError {
            round: 0,
            completed_rounds: 0,
            cause: GradientBoostingClassifierError::DuplicateEligibleRow {
                row: 1,
                first_position: 0,
                duplicate_position: 3,
            },
        }
    );
    assert_eq!(
        error64(&features, &labels, &[0, 4], &spec64(1)),
        GradientBoostingClassifierFitError {
            round: 0,
            completed_rounds: 0,
            cause: GradientBoostingClassifierError::EligibleIndexOutOfRange {
                position: 1,
                row: 4,
                len: 4,
            },
        }
    );
}

#[test]
fn caller_raised_limits_and_workspace_retained_node_boundaries_are_exact() {
    let features = literal64();
    let features32 = literal32();
    let labels = balanced_labels();
    let eligible = [0usize, 1, 2, 3];

    let mut capped = spec64(1);
    capped.limits.max_rows = 3;
    assert_eq!(
        error64(&features, &labels, &eligible, &capped).cause,
        GradientBoostingClassifierError::RowCapExceeded { rows: 4, limit: 3 }
    );
    let mut raised = spec64(1);
    raised.limits.max_rows = 4;
    assert!(fit_classifier_f64(&features, &labels, &eligible, &raised).is_ok());
    let mut capped32 = spec32(1);
    capped32.limits.max_rows = 3;
    assert_eq!(
        fit_classifier_f32(&features32, &labels, &eligible, &capped32)
            .unwrap_err()
            .cause,
        GradientBoostingClassifierError::RowCapExceeded { rows: 4, limit: 3 }
    );
    let mut raised32 = spec32(1);
    raised32.limits.max_rows = 4;
    assert!(fit_classifier_f32(&features32, &labels, &eligible, &raised32).is_ok());

    let mut low = 1usize;
    let mut high = GradientBoostingClassifierLimits::default().max_workspace_bytes;
    while low < high {
        let middle = low + (high - low) / 2;
        let mut probe = spec64(1);
        probe.limits.max_workspace_bytes = middle;
        if fit_classifier_f64(&features, &labels, &eligible, &probe).is_ok() {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    let peak64 = low;
    let mut below = spec64(1);
    below.limits.max_workspace_bytes = peak64 - 1;
    assert_eq!(
        error64(&features, &labels, &eligible, &below),
        GradientBoostingClassifierFitError {
            round: 0,
            completed_rounds: 0,
            cause: GradientBoostingClassifierError::Capacity { limit: peak64 - 1 },
        }
    );
    let mut exact = spec64(1);
    exact.limits.max_workspace_bytes = peak64;
    assert!(fit_classifier_f64(&features, &labels, &eligible, &exact).is_ok());

    let mut low32 = 1usize;
    let mut high32 = GradientBoostingClassifierLimits::default().max_workspace_bytes;
    while low32 < high32 {
        let middle = low32 + (high32 - low32) / 2;
        let mut probe = spec32(1);
        probe.limits.max_workspace_bytes = middle;
        if fit_classifier_f32(&features32, &labels, &eligible, &probe).is_ok() {
            high32 = middle;
        } else {
            low32 = middle + 1;
        }
    }
    let peak32 = low32;
    let mut below32 = spec32(1);
    below32.limits.max_workspace_bytes = peak32 - 1;
    assert_eq!(
        fit_classifier_f32(&features32, &labels, &eligible, &below32)
            .unwrap_err()
            .cause,
        GradientBoostingClassifierError::Capacity { limit: peak32 - 1 }
    );
    let mut exact32 = spec32(1);
    exact32.limits.max_workspace_bytes = peak32;
    assert!(fit_classifier_f32(&features32, &labels, &eligible, &exact32).is_ok());

    let mut low_retained = 1usize;
    let mut high_retained = GradientBoostingClassifierLimits::default().max_retained_bytes;
    while low_retained < high_retained {
        let middle = low_retained + (high_retained - low_retained) / 2;
        let mut probe = spec64(1);
        probe.limits.max_retained_bytes = middle;
        if fit_classifier_f64(&features, &labels, &eligible, &probe).is_ok() {
            high_retained = middle;
        } else {
            low_retained = middle + 1;
        }
    }
    let retained = low_retained;
    let mut retained_below = spec64(1);
    retained_below.limits.max_retained_bytes = retained - 1;
    assert_eq!(
        error64(&features, &labels, &eligible, &retained_below),
        GradientBoostingClassifierFitError {
            round: 1,
            completed_rounds: 0,
            cause: GradientBoostingClassifierError::RetainedCapExceeded {
                bytes: retained,
                limit: retained - 1,
            },
        }
    );
    let mut retained_exact = spec64(1);
    retained_exact.limits.max_retained_bytes = retained;
    let model = fit_classifier_f64(&features, &labels, &eligible, &retained_exact).unwrap();
    assert_eq!(model.retained_bytes(), retained);

    let mut nodes_below = spec64(1);
    nodes_below.limits.max_total_nodes = 2;
    assert_eq!(
        error64(&features, &labels, &eligible, &nodes_below),
        GradientBoostingClassifierFitError {
            round: 1,
            completed_rounds: 0,
            cause: GradientBoostingClassifierError::Capacity { limit: 2 },
        }
    );
    let mut nodes_exact = spec64(1);
    nodes_exact.limits.max_total_nodes = 3;
    assert!(fit_classifier_f64(&features, &labels, &eligible, &nodes_exact).is_ok());
}

#[test]
fn competing_failures_preserve_precedence_and_progress() {
    let features = literal64();
    let labels = balanced_labels();
    let eligible = [0usize, 1, 2, 3];

    let mut low_work_and_invalid = spec64(1);
    low_work_and_invalid.limits.max_work = 0;
    assert_eq!(
        error64(&features, &labels, &[0, 4], &low_work_and_invalid).cause,
        GradientBoostingClassifierError::EligibleIndexOutOfRange {
            position: 1,
            row: 4,
            len: 4,
        }
    );
    assert_eq!(
        error64(&features, &labels, &eligible, &low_work_and_invalid),
        GradientBoostingClassifierFitError {
            round: 0,
            completed_rounds: 0,
            cause: GradientBoostingClassifierError::WorkBudgetExceeded {
                phase: "static",
                required: 60,
                remaining: 0,
            },
        }
    );

    let mut two_round_short = spec64(2);
    two_round_short.limits.max_work = 286;
    assert_eq!(
        error64(&features, &labels, &eligible, &two_round_short),
        GradientBoostingClassifierFitError {
            round: 2,
            completed_rounds: 1,
            cause: GradientBoostingClassifierError::WorkBudgetExceeded {
                phase: "derivatives",
                required: 64,
                remaining: 0,
            },
        }
    );

    let mut both_caps = spec64(1);
    both_caps.limits.max_total_nodes = 2;
    both_caps.limits.max_retained_bytes = 1;
    assert_eq!(
        error64(&features, &labels, &eligible, &both_caps),
        GradientBoostingClassifierFitError {
            round: 1,
            completed_rounds: 0,
            cause: GradientBoostingClassifierError::Capacity { limit: 2 },
        }
    );

    let mut two_round_nodes = spec64(2);
    two_round_nodes.limits.max_total_nodes = 5;
    let error = error64(&features, &labels, &eligible, &two_round_nodes);
    assert_eq!(error.round, 2);
    assert_eq!(error.completed_rounds, 1);
    assert_eq!(
        error.cause,
        GradientBoostingClassifierError::Capacity { limit: 5 }
    );
}
