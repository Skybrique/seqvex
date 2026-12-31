//! Public classifier specification, limits, metadata and diagnostic controls.

use seqvex::models::trees::gradient_boosting::{
    ArtifactField, ConversionField, DEFAULT_MAX_PREDICTIONS, DEFAULT_MAX_ROWS,
    DEFAULT_RETAINED_BYTES, DEFAULT_TOTAL_NODES, DEFAULT_WORK, DEFAULT_WORKSPACE_BYTES,
    GradientBoostingArtifactLimits, GradientBoostingClassifierArtifactError,
    GradientBoostingClassifierArtifactLimits, GradientBoostingClassifierBatchPredictError,
    GradientBoostingClassifierConversionError, GradientBoostingClassifierError,
    GradientBoostingClassifierFitError, GradientBoostingClassifierLimits,
    GradientBoostingClassifierPredictError, GradientBoostingClassifierSpec,
    GradientBoostingClassifierSpec32, GradientBoostingClassifierSpec64, GradientBoostingError,
    GradientBoostingSpec64, MAX_DECODER_SCRATCH_BYTES, MAX_DEPTH, MAX_FEATURES, MAX_LEAVES,
    MAX_PREDICTIONS, MAX_RETAINED_BYTES, MAX_ROUNDS, MAX_TOTAL_NODES, SXCB_ARTIFACT_DOMAIN,
    SXCB_MAGIC, SXCB_VERSION, ServingField, ServingProfile,
};

fn valid64() -> GradientBoostingClassifierSpec64 {
    GradientBoostingClassifierSpec64::new(2, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn valid32() -> GradientBoostingClassifierSpec32 {
    GradientBoostingClassifierSpec32::new(2, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
}

fn invalid64(spec: &GradientBoostingClassifierSpec64, field: &'static str) {
    assert_eq!(
        spec.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec { field })
    );
}

fn invalid32(spec: &GradientBoostingClassifierSpec32, field: &'static str) {
    assert_eq!(
        spec.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec { field })
    );
}

#[test]
fn public_spec_aliases_and_constructor() {
    let spec = GradientBoostingClassifierSpec64::new(3, 2, 4, 2, 0.25, 1.5, 0.5, 0.125);
    assert_eq!(spec.rounds, 3);
    assert_eq!(spec.max_depth, 2);
    assert_eq!(spec.max_leaves, 4);
    assert_eq!(spec.min_samples_leaf, 2);
    assert_eq!(spec.min_child_curvature.to_bits(), 0.25_f64.to_bits());
    assert_eq!(spec.lambda.to_bits(), 1.5_f64.to_bits());
    assert_eq!(spec.gamma.to_bits(), 0.5_f64.to_bits());
    assert_eq!(spec.learning_rate.to_bits(), 0.125_f64.to_bits());
    assert_eq!(spec.max_predictions, DEFAULT_MAX_PREDICTIONS);
    assert_eq!(spec.limits, GradientBoostingClassifierLimits::default());
    assert_eq!(spec.validate(), Ok(()));

    let generic: GradientBoostingClassifierSpec<f64> =
        GradientBoostingClassifierSpec::<f64>::new(3, 2, 4, 2, 0.25, 1.5, 0.5, 0.125);
    assert_eq!(generic, spec);

    let spec = GradientBoostingClassifierSpec32::new(3, 2, 4, 2, 0.25, 1.5, 0.5, 0.125);
    assert_eq!(spec.rounds, 3);
    assert_eq!(spec.min_child_curvature.to_bits(), 0.25_f32.to_bits());
    assert_eq!(spec.lambda.to_bits(), 1.5_f32.to_bits());
    assert_eq!(spec.gamma.to_bits(), 0.5_f32.to_bits());
    assert_eq!(spec.learning_rate.to_bits(), 0.125_f32.to_bits());
    assert_eq!(spec.max_predictions, DEFAULT_MAX_PREDICTIONS);
    assert_eq!(spec.limits, GradientBoostingClassifierLimits::default());
    assert_eq!(spec.validate(), Ok(()));
}

#[test]
fn public_defaults_and_constants() {
    let limits = GradientBoostingClassifierLimits::default();
    assert_eq!(limits.max_rows, DEFAULT_MAX_ROWS);
    assert_eq!(limits.max_features, MAX_FEATURES);
    assert_eq!(limits.max_total_nodes, DEFAULT_TOTAL_NODES);
    assert_eq!(limits.max_retained_bytes, DEFAULT_RETAINED_BYTES);
    assert_eq!(limits.max_workspace_bytes, DEFAULT_WORKSPACE_BYTES);
    assert_eq!(limits.max_work, DEFAULT_WORK);
    assert_eq!(limits.validate(), Ok(()));

    assert_eq!(DEFAULT_MAX_ROWS, 1 << 20);
    assert_eq!(MAX_FEATURES, 512);
    assert_eq!(MAX_ROUNDS, 4096);
    assert_eq!(MAX_DEPTH, 32);
    assert_eq!(MAX_LEAVES, 65_536);
    assert_eq!(MAX_PREDICTIONS, 1 << 20);
    assert_eq!(DEFAULT_MAX_PREDICTIONS, 65_536);
    assert_eq!(MAX_RETAINED_BYTES, 1 << 30);
    assert_eq!(MAX_DECODER_SCRATCH_BYTES, 512 << 20);
    assert_eq!(MAX_TOTAL_NODES, 1 << 24);
    assert_eq!(DEFAULT_RETAINED_BYTES, 64 << 20);
    assert_eq!(DEFAULT_WORKSPACE_BYTES, 128 << 20);
    assert_eq!(DEFAULT_TOTAL_NODES, 1 << 20);
    assert_eq!(DEFAULT_WORK, 1 << 30);

    let artifact = GradientBoostingClassifierArtifactLimits::default();
    assert_eq!(artifact.max_encoded_bytes, 64 << 20);
    assert_eq!(artifact.max_retained_bytes, 64 << 20);
    assert_eq!(artifact.max_decoder_scratch_bytes, 128 << 20);
    assert_eq!(artifact.max_total_nodes, 1 << 20);
    assert_eq!(artifact.validate(), Ok(()));

    assert_eq!(SXCB_MAGIC, *b"SXCB");
    assert_eq!(SXCB_VERSION, 1);
    assert_eq!(SXCB_ARTIFACT_DOMAIN, b"sxcb.artifact.v1\0");
}

#[test]
fn public_error_identities_aliases_and_shared_enums() {
    let principal = GradientBoostingClassifierError::NumericOverflow {
        phase: "initial score",
    };
    let predict: GradientBoostingClassifierPredictError = principal.clone();
    let conversion: GradientBoostingClassifierConversionError = predict.clone();
    let artifact: GradientBoostingClassifierArtifactError = conversion.clone();
    assert_eq!(artifact, principal);

    let shared = GradientBoostingClassifierError::ServingEnvelopeExceeded {
        profile: ServingProfile::B,
        field: ServingField::Prediction,
        round: 2,
        value: 2.5,
    };
    assert_eq!(
        shared.to_string(),
        "serving envelope exceeded for B Prediction at round 2: 2.5"
    );
    let conversion_error = GradientBoostingClassifierError::ConversionSourceNonFinite {
        round: 1,
        node: Some(3),
        field: ConversionField::Leaf,
    };
    assert_eq!(
        conversion_error.to_string(),
        "A-to-B conversion non-finite source at round 1 node 3 (Leaf)"
    );
    let artifact_error = GradientBoostingClassifierError::ArtifactNonFinite {
        round: 0,
        node: None,
        field: ArtifactField::InitialScore,
    };
    assert_eq!(
        artifact_error.to_string(),
        "artifact round 0 initial score is non-finite"
    );

    let fit = GradientBoostingClassifierFitError {
        round: 2,
        completed_rounds: 1,
        cause: principal.clone(),
    };
    assert_eq!(fit.round, 2);
    assert_eq!(fit.completed_rounds, 1);
    assert_eq!(fit.cause, principal);
    assert_eq!(
        fit.to_string(),
        "gradient boosting classification failed at round 2 after 1 completed rounds: numeric overflow or range violation in initial score"
    );

    let batch = GradientBoostingClassifierBatchPredictError {
        evaluated_rows: 3,
        row: Some(3),
        cause: GradientBoostingClassifierError::MalformedTraversal,
    };
    assert_eq!(batch.evaluated_rows, 3);
    assert_eq!(batch.row, Some(3));
    assert_eq!(
        batch.cause,
        GradientBoostingClassifierError::MalformedTraversal
    );
    assert_eq!(
        batch.to_string(),
        "classification prediction failed at row 3 after 3 evaluated rows: malformed tree traversal"
    );
}

#[test]
fn public_spec_boundaries() {
    let mut spec = valid64();
    spec.rounds = 0;
    invalid64(&spec, "rounds");
    let mut spec = valid64();
    spec.rounds = 1;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.rounds = MAX_ROUNDS;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.rounds = MAX_ROUNDS + 1;
    invalid64(&spec, "rounds");

    let mut spec = valid64();
    spec.max_depth = 0;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.max_depth = MAX_DEPTH;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.max_depth = MAX_DEPTH + 1;
    invalid64(&spec, "max_depth");

    let mut spec = valid64();
    spec.max_leaves = 0;
    invalid64(&spec, "max_leaves");
    let mut spec = valid64();
    spec.max_leaves = 1;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.max_leaves = MAX_LEAVES;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.max_leaves = MAX_LEAVES + 1;
    invalid64(&spec, "max_leaves");

    let mut spec = valid64();
    spec.min_samples_leaf = 0;
    invalid64(&spec, "min_samples_leaf");
    let mut spec = valid64();
    spec.min_samples_leaf = 1;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.min_samples_leaf = usize::MAX;
    assert_eq!(spec.validate(), Ok(()));

    let mut spec = valid64();
    spec.min_child_curvature = -1.0;
    invalid64(&spec, "min_child_curvature");
    let mut spec = valid64();
    spec.min_child_curvature = -0.0;
    assert_eq!(spec.validate(), Ok(()));
    assert_eq!(spec.min_child_curvature.to_bits(), (-0.0_f64).to_bits());
    let mut spec = valid64();
    spec.min_child_curvature = 0.0;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.min_child_curvature = 1e30;
    assert_eq!(spec.validate(), Ok(()));
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut spec = valid64();
        spec.min_child_curvature = bad;
        invalid64(&spec, "min_child_curvature");
    }

    let limit64 = 2.0_f64.powi(400);
    let mut spec = valid64();
    spec.lambda = -1.0;
    invalid64(&spec, "lambda");
    let mut spec = valid64();
    spec.lambda = -0.0;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.lambda = 0.0;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.lambda = limit64;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.lambda = 2.0_f64.powi(401);
    invalid64(&spec, "lambda");
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut spec = valid64();
        spec.lambda = bad;
        invalid64(&spec, "lambda");
    }

    let mut spec = valid64();
    spec.gamma = -1.0;
    invalid64(&spec, "gamma");
    let mut spec = valid64();
    spec.gamma = 0.0;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.gamma = limit64;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.gamma = 2.0_f64.powi(401);
    invalid64(&spec, "gamma");
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut spec = valid64();
        spec.gamma = bad;
        invalid64(&spec, "gamma");
    }

    for bad in [0.0, -0.0, -1.0, 1.0 + f64::EPSILON, f64::NAN, f64::INFINITY] {
        let mut spec = valid64();
        spec.learning_rate = bad;
        invalid64(&spec, "learning_rate");
    }
    let mut spec = valid64();
    spec.learning_rate = f64::MIN_POSITIVE;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.learning_rate = f64::from_bits(1);
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.learning_rate = 1.0;
    assert_eq!(spec.validate(), Ok(()));

    let mut spec = valid64();
    spec.max_predictions = 0;
    invalid64(&spec, "max_predictions");
    let mut spec = valid64();
    spec.max_predictions = 1;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.max_predictions = MAX_PREDICTIONS;
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid64();
    spec.max_predictions = MAX_PREDICTIONS + 1;
    invalid64(&spec, "max_predictions");

    let mut spec = valid32();
    spec.lambda = 2.0_f32.powi(40);
    assert_eq!(spec.validate(), Ok(()));
    let mut spec = valid32();
    spec.lambda = 2.0_f32.powi(41);
    invalid32(&spec, "lambda");
    let mut spec = valid32();
    spec.min_child_curvature = f32::NAN;
    invalid32(&spec, "min_child_curvature");
    let mut spec = valid32();
    spec.learning_rate = 1.0_f32 + f32::EPSILON;
    invalid32(&spec, "learning_rate");
    let mut spec = valid32();
    spec.learning_rate = f32::from_bits(1);
    assert_eq!(spec.validate(), Ok(()));
}

#[test]
fn public_validation_precedence() {
    let mut spec = valid64();
    spec.rounds = 0;
    spec.max_depth = MAX_DEPTH + 1;
    spec.lambda = -1.0;
    invalid64(&spec, "rounds");

    let mut spec = valid64();
    spec.max_depth = MAX_DEPTH + 1;
    spec.max_leaves = 0;
    invalid64(&spec, "max_depth");

    let mut spec = valid64();
    spec.max_leaves = 0;
    spec.min_samples_leaf = 0;
    invalid64(&spec, "max_leaves");

    let mut spec = valid64();
    spec.min_samples_leaf = 0;
    spec.min_child_curvature = -1.0;
    invalid64(&spec, "min_samples_leaf");

    let mut spec = valid64();
    spec.min_child_curvature = -1.0;
    spec.lambda = -1.0;
    invalid64(&spec, "min_child_curvature");

    let mut spec = valid64();
    spec.lambda = -1.0;
    spec.gamma = -1.0;
    invalid64(&spec, "lambda");

    let mut spec = valid64();
    spec.gamma = -1.0;
    spec.learning_rate = 0.0;
    invalid64(&spec, "gamma");

    let mut spec = valid64();
    spec.learning_rate = 0.0;
    spec.max_predictions = 0;
    invalid64(&spec, "learning_rate");

    let mut spec = valid64();
    spec.max_predictions = 0;
    spec.limits.max_rows = 0;
    invalid64(&spec, "max_predictions");

    let mut spec = valid64();
    spec.limits.max_rows = 0;
    spec.limits.max_features = 0;
    invalid64(&spec, "limits.max_rows");

    let mut spec = valid64();
    spec.limits.max_features = 0;
    spec.limits.max_total_nodes = 0;
    invalid64(&spec, "limits.max_features");

    let mut spec = valid64();
    spec.limits.max_total_nodes = 0;
    spec.limits.max_retained_bytes = 0;
    invalid64(&spec, "limits.max_total_nodes");

    let mut spec = valid64();
    spec.limits.max_retained_bytes = 0;
    spec.limits.max_workspace_bytes = 0;
    invalid64(&spec, "limits.max_retained_bytes");

    let mut spec = valid64();
    spec.limits.max_workspace_bytes = 0;
    invalid64(&spec, "limits.max_workspace_bytes");
}

#[test]
fn public_operational_limit_boundaries() {
    let limits = GradientBoostingClassifierLimits {
        max_rows: 0,
        ..Default::default()
    };
    assert_eq!(
        limits.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_rows"
        })
    );
    let limits = GradientBoostingClassifierLimits {
        max_features: 0,
        ..Default::default()
    };
    assert_eq!(
        limits.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_features"
        })
    );
    let limits = GradientBoostingClassifierLimits {
        max_features: MAX_FEATURES + 1,
        ..Default::default()
    };
    assert_eq!(
        limits.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_features"
        })
    );
    let limits = GradientBoostingClassifierLimits {
        max_total_nodes: 0,
        ..Default::default()
    };
    assert_eq!(
        limits.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_total_nodes"
        })
    );
    let limits = GradientBoostingClassifierLimits {
        max_retained_bytes: 0,
        ..Default::default()
    };
    assert_eq!(
        limits.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_retained_bytes"
        })
    );
    let limits = GradientBoostingClassifierLimits {
        max_workspace_bytes: 0,
        ..Default::default()
    };
    assert_eq!(
        limits.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_workspace_bytes"
        })
    );

    let raised = GradientBoostingClassifierLimits {
        max_rows: usize::MAX,
        max_features: MAX_FEATURES,
        max_total_nodes: usize::MAX,
        max_retained_bytes: usize::MAX,
        max_workspace_bytes: usize::MAX,
        max_work: 0,
    };
    assert_eq!(raised.validate(), Ok(()));
    let mut max_work = raised;
    max_work.max_work = u64::MAX;
    assert_eq!(max_work.validate(), Ok(()));

    let mut spec = valid64();
    spec.limits = raised;
    assert_eq!(spec.validate(), Ok(()));
}

#[test]
fn public_artifact_limit_boundaries() {
    let defaults = GradientBoostingClassifierArtifactLimits::default();
    assert_eq!(defaults.validate(), Ok(()));

    let ceilings = GradientBoostingClassifierArtifactLimits {
        max_encoded_bytes: MAX_RETAINED_BYTES,
        max_retained_bytes: MAX_RETAINED_BYTES,
        max_decoder_scratch_bytes: MAX_DECODER_SCRATCH_BYTES,
        max_total_nodes: MAX_TOTAL_NODES,
    };
    assert_eq!(ceilings.validate(), Ok(()));

    let mut over = ceilings;
    over.max_encoded_bytes = MAX_RETAINED_BYTES + 1;
    assert_eq!(
        over.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_encoded_bytes"
        })
    );
    let mut over = ceilings;
    over.max_retained_bytes = MAX_RETAINED_BYTES + 1;
    assert_eq!(
        over.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_retained_bytes"
        })
    );
    let mut over = ceilings;
    over.max_decoder_scratch_bytes = MAX_DECODER_SCRATCH_BYTES + 1;
    assert_eq!(
        over.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_decoder_scratch_bytes"
        })
    );
    let mut over = ceilings;
    over.max_total_nodes = MAX_TOTAL_NODES + 1;
    assert_eq!(
        over.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_total_nodes"
        })
    );

    let zero = GradientBoostingClassifierArtifactLimits {
        max_encoded_bytes: 0,
        max_retained_bytes: 0,
        max_decoder_scratch_bytes: 0,
        max_total_nodes: 0,
    };
    assert_eq!(
        zero.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_encoded_bytes"
        })
    );
    let encoded = GradientBoostingClassifierArtifactLimits {
        max_encoded_bytes: 1,
        ..zero
    };
    assert_eq!(
        encoded.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_retained_bytes"
        })
    );
    let retained = GradientBoostingClassifierArtifactLimits {
        max_encoded_bytes: 1,
        max_retained_bytes: 1,
        ..zero
    };
    assert_eq!(
        retained.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_decoder_scratch_bytes"
        })
    );
    let scratch = GradientBoostingClassifierArtifactLimits {
        max_encoded_bytes: 1,
        max_retained_bytes: 1,
        max_decoder_scratch_bytes: 1,
        ..zero
    };
    assert_eq!(
        scratch.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_total_nodes"
        })
    );

    let operational = GradientBoostingClassifierLimits {
        max_rows: usize::MAX,
        max_features: MAX_FEATURES,
        max_total_nodes: usize::MAX,
        max_retained_bytes: usize::MAX,
        max_workspace_bytes: usize::MAX,
        max_work: 0,
    };
    assert_eq!(operational.validate(), Ok(()));
    let mut artifact_over = defaults;
    artifact_over.max_retained_bytes = MAX_RETAINED_BYTES + 1;
    assert_eq!(
        artifact_over.validate(),
        Err(GradientBoostingClassifierError::InvalidSpec {
            field: "limits.max_retained_bytes"
        })
    );
}

#[test]
fn public_diagnostic_corrections() {
    for phase in [
        "initial score",
        "derivative",
        "encoded bytes",
        "workspace bytes",
        "work debit",
    ] {
        let error = GradientBoostingClassifierError::NumericOverflow { phase };
        assert_eq!(
            error.to_string(),
            format!("numeric overflow or range violation in {phase}")
        );
        assert!(!error.to_string().contains("non-finite numeric result"));
    }
    let retained = GradientBoostingClassifierError::RetainedCapExceeded {
        bytes: 70,
        limit: 64,
    };
    assert_eq!(retained.to_string(), "retained bytes 70 exceed limit 64");

    let fit = GradientBoostingClassifierFitError {
        round: 1,
        completed_rounds: 0,
        cause: GradientBoostingClassifierError::NumericOverflow {
            phase: "derivative",
        },
    };
    assert_eq!(
        fit.to_string(),
        "gradient boosting classification failed at round 1 after 0 completed rounds: numeric overflow or range violation in derivative"
    );

    let regression = GradientBoostingError::NumericOverflow {
        phase: "leaf weight",
    };
    assert_eq!(
        regression.to_string(),
        "non-finite numeric result in leaf weight"
    );

    let regression_spec = GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.5);
    assert_eq!(regression_spec.validate(), Ok(()));
    let regression_artifact = GradientBoostingArtifactLimits::default();
    assert_eq!(regression_artifact.validate(), Ok(()));
}
