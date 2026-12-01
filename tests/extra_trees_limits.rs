//! Public structural-limit tests for Extra Trees regression.
//!
//! These verify the hard ceilings are rejected with the approved typed errors
//! and that the 256-member boundary still fits and predicts.

use seqvex::foundation::numerical::Vector;
use seqvex::models::trees::extra_trees::{
    DEFAULT_LOGICAL_DRAWS, DEFAULT_RAW_ATTEMPTS, DEFAULT_RETAINED_BYTES, DEFAULT_WORK_LIMIT,
    ExtraTrees, ExtraTreesFitError, ExtraTreesSpec, MAX_DEPTH, MAX_FEATURES, MAX_FOREST_NODES,
    MAX_MEMBERS, MAX_NODES_PER_MEMBER, MAX_ROWS,
};

fn four_rows() -> (Vec<Vector>, [f32; 4]) {
    let features = [0.0f32, 1.0, 2.0, 3.0]
        .iter()
        .map(|value| Vector::from_slice(&[*value]))
        .collect();
    (features, [0.0, 0.0, 4.0, 4.0])
}

fn expect_invalid(spec: &ExtraTreesSpec, field: &'static str) {
    let (features, targets) = four_rows();
    let error = ExtraTrees::fit_f32(&features, &targets, spec).unwrap_err();
    assert_eq!(error, ExtraTreesFitError::InvalidConfig { field });
}

#[test]
fn member_cap_boundary_fits_and_predicts() {
    let (features, targets) = four_rows();
    let spec = ExtraTreesSpec::new(MAX_MEMBERS, 1, 1, 1, 0x1180_0001, 0);
    let model = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap();
    model.validate().unwrap();
    assert_eq!(model.members().len(), MAX_MEMBERS);
    assert!(model.predict(&features[0]).unwrap().is_finite());
}

#[test]
fn member_cap_rejects_257_through_the_hard_limit_and_the_validator() {
    let (features, targets) = four_rows();
    let spec = ExtraTreesSpec::new(MAX_MEMBERS + 1, 1, 1, 1, 0, 0);
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::InvalidConfig { field: "members" }
    );

    let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
    spec.limits.max_members = MAX_MEMBERS + 1;
    expect_invalid(&spec, "limits.max_members");
}

#[test]
fn structural_limits_are_rejected() {
    let base = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);

    let mut spec = base;
    spec.limits.max_rows = MAX_ROWS + 1;
    expect_invalid(&spec, "limits.max_rows");

    let mut spec = base;
    spec.limits.max_features = MAX_FEATURES + 1;
    expect_invalid(&spec, "limits.max_features");

    let mut spec = base;
    spec.max_depth = MAX_DEPTH + 1;
    expect_invalid(&spec, "max_depth");

    let mut spec = base;
    spec.limits.max_depth = MAX_DEPTH + 1;
    expect_invalid(&spec, "limits.max_depth");

    let mut spec = base;
    spec.limits.max_nodes_per_member = MAX_NODES_PER_MEMBER + 1;
    expect_invalid(&spec, "limits.max_nodes_per_member");

    let mut spec = base;
    spec.limits.max_forest_nodes = MAX_FOREST_NODES + 1;
    expect_invalid(&spec, "limits.max_forest_nodes");

    let mut spec = base;
    spec.limits.max_work = DEFAULT_WORK_LIMIT + 1;
    expect_invalid(&spec, "limits.max_work");

    let mut spec = base;
    spec.limits.max_logical_draws = DEFAULT_LOGICAL_DRAWS + 1;
    expect_invalid(&spec, "limits.max_logical_draws");

    let mut spec = base;
    spec.limits.max_raw_attempts = DEFAULT_RAW_ATTEMPTS + 1;
    expect_invalid(&spec, "limits.max_raw_attempts");

    let mut spec = base;
    spec.limits.max_retained_bytes = DEFAULT_RETAINED_BYTES + 1;
    expect_invalid(&spec, "limits.max_retained_bytes");
}

#[test]
fn actual_row_count_is_checked_against_the_effective_limit() {
    let (features, targets) = four_rows();
    let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
    spec.limits.max_rows = 2;
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::RowLimitExceeded { rows: 4, limit: 2 }
    );
}

#[test]
fn actual_feature_dimension_is_rejected() {
    let features = vec![Vector::from_slice(&vec![0.0f32; MAX_FEATURES + 1])];
    let targets = [0.0f32];
    let spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::FeatureLimitExceeded {
            features: MAX_FEATURES + 1,
            limit: MAX_FEATURES,
        }
    );
}

#[test]
fn node_ceilings_fail_with_typed_errors() {
    let (features, targets) = four_rows();

    let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
    spec.limits.max_nodes_per_member = 1;
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::NodeLimitExceeded {
            member: 0,
            nodes: 2,
            limit: 1,
        }
    );

    let mut spec = ExtraTreesSpec::new(2, 1, 1, 1, 0, 0);
    spec.limits.max_forest_nodes = 1;
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::ForestNodeLimitExceeded { nodes: 3, limit: 1 }
    );
}
