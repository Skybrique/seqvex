//! Public structural-limit tests for Extra Trees regression.
//!
//! These verify the hard ceilings are rejected with the approved typed errors
//! and that the 256-member boundary still fits and predicts.

use seqvex::foundation::numerical::Vector;
use seqvex::models::trees::extra_trees::{
    DEFAULT_MAX_ROWS, ExtraTrees, ExtraTreesFitError, ExtraTreesLimits, ExtraTreesSpec, MAX_DEPTH,
    MAX_FEATURES, MAX_FOREST_NODES, MAX_MEMBERS, MAX_NODES_PER_MEMBER,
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
fn public_hard_feature_precedes_row_cap() {
    // Two real `Vector` rows of width `MAX_FEATURES + 1`. The hard feature
    // guard must win whether or not the caller row cap also rejects.
    let features = vec![
        Vector::from_slice(&vec![0.0f32; MAX_FEATURES + 1]),
        Vector::from_slice(&vec![1.0f32; MAX_FEATURES + 1]),
    ];
    let targets = [0.0f32, 1.0];
    let expected = ExtraTreesFitError::FeatureLimitExceeded {
        features: MAX_FEATURES + 1,
        limit: MAX_FEATURES,
    };

    let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
    spec.limits.max_rows = 1;
    assert_eq!(
        ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err(),
        expected
    );

    spec.limits.max_rows = 2;
    assert_eq!(
        ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err(),
        expected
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

#[allow(deprecated)]
#[test]
fn et_max_rows_alias_compat() {
    // M1/H7: `MAX_ROWS` is a deprecated alias for `DEFAULT_MAX_ROWS` (a caller budget).
    let alias = seqvex::models::trees::extra_trees::MAX_ROWS;
    assert_eq!(alias, DEFAULT_MAX_ROWS);
    assert_eq!(ExtraTreesLimits::default().max_rows, DEFAULT_MAX_ROWS);
    let (features, targets) = four_rows();

    // `DEFAULT_MAX_ROWS + 1` is accepted as a configured caller budget.
    let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
    spec.limits.max_rows = DEFAULT_MAX_ROWS + 1;
    let model =
        ExtraTrees::fit_f32(&features, &targets, &spec).expect("raised caller budget admits");
    assert!(model.predict(&features[0]).unwrap().is_finite());

    // The caller budget is enforced.
    spec.limits.max_rows = 3;
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::RowLimitExceeded { rows: 4, limit: 3 }
    );
}

#[test]
fn et_zero_max_rows_row_limit() {
    let (features, targets) = four_rows();
    let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
    spec.limits.max_rows = 0;
    let error = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();
    assert_eq!(
        error,
        ExtraTreesFitError::RowLimitExceeded { rows: 4, limit: 0 }
    );
}

#[test]
fn et_feature_limit_catchall() {
    let features = vec![
        Vector::from_slice(&vec![0.0f32; MAX_FEATURES + 1]),
        Vector::from_slice(&vec![1.0f32; MAX_FEATURES + 1]),
    ];
    let targets = [0.0f32, 1.0];
    let spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
    let original = ExtraTrees::fit_f32(&features, &targets, &spec).unwrap_err();

    fn downstream(error: ExtraTreesFitError) -> Result<(), ExtraTreesFitError> {
        match error {
            ExtraTreesFitError::FeatureLimitExceeded { features, limit } => {
                Err(ExtraTreesFitError::FeatureLimitExceeded { features, limit })
            }
            other => Err(other),
        }
    }

    match downstream(original).unwrap_err() {
        ExtraTreesFitError::FeatureLimitExceeded { features, limit } => {
            assert_eq!(features, MAX_FEATURES + 1);
            assert_eq!(limit, MAX_FEATURES);
        }
        other => panic!("catch-all returned {other:?}"),
    }
}
