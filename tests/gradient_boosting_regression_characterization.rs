//! Public regression characterization for gradient boosting (P0 / IP-01 / CG01).
//!
//! Frozen expectations captured from the approved B1 baseline:
//! - commit `f1d3dc730e75d358f04fa930fb0ba34a97f746aa`
//! - tree `9c3d3b6f2ef412e47cf9d21695a7e5a4bb3929d9`
//! - toolchain `rustc 1.97.1 (8bab26f4f 2026-07-14)`, target `x86_64-unknown-linux-gnu`
//! - default features (crate declares none)
//!
//! Fixtures are embedded as constants below. Historical, unreproduced fixture
//! metadata reported before correction:
//! - F64_PRIMARY: `f642724908e9048643091753235daa1e3ec6cb9e4e209b221e3868667839693e`
//! - F32_PRIMARY: `116475f59c7c67538c0ef8cd9e54a2c384677028f3fbf300d22074f153004e17`
//! - F64_NEG_ZERO: `71ad3be5ce94cce99672ff92885fb4b08496cf52da088d8db271a78770f61671`
//!
//! Those identities are superseded by the documented replacement encoding
//! `gb-bc-fixture-v2` (`FIXTURE_ENCODING_MAGIC` and
//! `fixture_identities_are_reproducible_v2`); the replacement does not claim to
//! reproduce the unrecoverable old encoding.
//!
//! In-memory retained/model byte expectations freeze the recorded
//! `x86_64-unknown-linux-gnu` target's pointer width, `usize`, alignment, Rust
//! enum representation and capacity contract. SXGB v1 encoded lengths, encoded
//! widths, little-endian byte order and complete digests are fixed wire-format
//! identities independent of Rust memory layout.
//!
//! Expected floating-point values are frozen bit patterns (`to_bits`); they are
//! not recomputed with production helpers during assertion. Artifact bytes are
//! frozen by length and SHA-256.

use sha2::{Digest, Sha256};

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::foundation::observation::Observation;
use seqvex::foundation::state::StateModel;
use seqvex::models::trees::decision_tree::{
    DecisionTreeError, DecisionTreeNode, DecisionTreeNode64,
};
use seqvex::models::trees::gradient_boosting::{
    A_TARGET_LIMIT_LOG2, ArtifactField, B_SERVING_MAX_ABS_LOG2, ConversionField,
    DEFAULT_MAX_PREDICTIONS, DEFAULT_MAX_ROWS, DEFAULT_RETAINED_BYTES, DEFAULT_TOTAL_NODES,
    DEFAULT_WORK, DEFAULT_WORKSPACE_BYTES, GradientBoosting, GradientBoosting64,
    GradientBoostingArtifactLimits, GradientBoostingBatchPredictError, GradientBoostingError,
    GradientBoostingFitError, GradientBoostingLimits, GradientBoostingSpec32,
    GradientBoostingSpec64, MAX_DECODER_SCRATCH_BYTES, MAX_DEPTH, MAX_FEATURES, MAX_LEAVES,
    MAX_PREDICTIONS, MAX_RETAINED_BYTES, MAX_ROUNDS, MAX_TOTAL_NODES, MAX_WORK,
    MAX_WORKSPACE_BYTES, SXGB_ARTIFACT_DOMAIN, SXGB_MAGIC, SXGB_VERSION, ServingField,
    ServingProfile, fit_f32, fit_f64,
};

fn f64_primary_features() -> Vec<Vector64> {
    vec![
        Vector64::from_slice(&[0.0, 0.0]),
        Vector64::from_slice(&[0.0, 1.0]),
        Vector64::from_slice(&[1.0, 0.0]),
        Vector64::from_slice(&[1.0, 1.0]),
    ]
}

fn f64_primary_targets() -> [f64; 4] {
    [0.0, 1.0, 2.0, 4.0]
}

fn f64_primary_spec() -> GradientBoostingSpec64 {
    GradientBoostingSpec64::new(2, 2, 4, 1, 1.0, 0.0, 0.5)
}

fn f32_primary_features() -> Vec<Vector> {
    vec![
        Vector::from_slice(&[0.0_f32, 0.0]),
        Vector::from_slice(&[0.0_f32, 1.0]),
        Vector::from_slice(&[1.0_f32, 0.0]),
        Vector::from_slice(&[1.0_f32, 1.0]),
    ]
}

fn f32_primary_targets() -> [f32; 4] {
    [0.0, 1.0, 2.0, 4.0]
}

fn f32_primary_spec() -> GradientBoostingSpec32 {
    GradientBoostingSpec32::new(2, 2, 4, 1, 1.0, 0.0, 0.5)
}

fn f64_neg_zero_features() -> Vec<Vector64> {
    vec![Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])]
}

fn f64_neg_zero_spec() -> GradientBoostingSpec64 {
    GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.5)
}

fn art_limits() -> GradientBoostingArtifactLimits {
    GradientBoostingArtifactLimits {
        max_encoded_bytes: 1 << 20,
        max_retained_bytes: 1 << 20,
        max_decoder_scratch_bytes: 1 << 20,
        max_total_nodes: 1 << 20,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn assert_tree64_bits_equal(
    actual: &[DecisionTreeNode64],
    expected: &[DecisionTreeNode64],
    label: &str,
) {
    assert_eq!(actual.len(), expected.len(), "{label} node count");
    for (index, (actual_node, expected_node)) in actual.iter().zip(expected).enumerate() {
        match (actual_node, expected_node) {
            (
                DecisionTreeNode64::Split {
                    feature_index: actual_feature,
                    threshold: actual_threshold,
                    left: actual_left,
                    right: actual_right,
                },
                DecisionTreeNode64::Split {
                    feature_index: expected_feature,
                    threshold: expected_threshold,
                    left: expected_left,
                    right: expected_right,
                },
            ) => {
                assert_eq!(
                    actual_feature, expected_feature,
                    "{label} node {index} feature index"
                );
                assert_eq!(
                    actual_threshold.to_bits(),
                    expected_threshold.to_bits(),
                    "{label} node {index} threshold bits"
                );
                assert_eq!(
                    actual_left, expected_left,
                    "{label} node {index} left child"
                );
                assert_eq!(
                    actual_right, expected_right,
                    "{label} node {index} right child"
                );
            }
            (
                DecisionTreeNode64::Leaf {
                    value: actual_value,
                },
                DecisionTreeNode64::Leaf {
                    value: expected_value,
                },
            ) => {
                assert_eq!(
                    actual_value.to_bits(),
                    expected_value.to_bits(),
                    "{label} node {index} leaf bits"
                );
            }
            _ => panic!("{label} node {index} variant mismatch"),
        }
    }
}

// Fixed-width little-endian fixture identity v2 bytes:
// magic(17) | name_len u32 | name ASCII | precision u8 (0=f64,1=f32) |
// feature_rows u32 | feature_dimension u32 | target_count u32 |
// feature scalars row-major (8-byte f64 bits or 4-byte f32 bits) |
// target scalars (same width) | eligible_count u32 |
// eligible indices (u64 each) | rounds/max_depth/max_leaves/min_samples_leaf
// (u64 each) | lambda/gamma/learning_rate (scalar width each) |
// max_predictions (u64) | limits max_rows/max_features/max_total_nodes/
// max_retained_bytes/max_workspace_bytes/max_work (u64 each).
const FIXTURE_ENCODING_MAGIC: &[u8] = b"gb-bc-fixture-v2\0";

fn push_u32(buffer: &mut Vec<u8>, value: u32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(buffer: &mut Vec<u8>, value: u64) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn encode_fixture_f64(
    name: &str,
    features: &[Vector64],
    targets: &[f64],
    eligible: &[usize],
    spec: &GradientBoostingSpec64,
) -> Vec<u8> {
    let dimension = features.first().map_or(0, |row| row.as_slice().len());
    assert!(
        features.iter().all(|row| row.as_slice().len() == dimension),
        "fixture features must be rectangular"
    );
    let mut buffer = Vec::new();
    buffer.extend_from_slice(FIXTURE_ENCODING_MAGIC);
    push_u32(&mut buffer, name.len() as u32);
    buffer.extend_from_slice(name.as_bytes());
    buffer.push(0);
    push_u32(&mut buffer, features.len() as u32);
    push_u32(&mut buffer, dimension as u32);
    push_u32(&mut buffer, targets.len() as u32);
    for row in features {
        for &value in row.as_slice() {
            buffer.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    for &value in targets {
        buffer.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    push_u32(&mut buffer, eligible.len() as u32);
    for &index in eligible {
        push_u64(&mut buffer, index as u64);
    }
    push_u64(&mut buffer, spec.rounds as u64);
    push_u64(&mut buffer, spec.max_depth as u64);
    push_u64(&mut buffer, spec.max_leaves as u64);
    push_u64(&mut buffer, spec.min_samples_leaf as u64);
    buffer.extend_from_slice(&spec.lambda.to_bits().to_le_bytes());
    buffer.extend_from_slice(&spec.gamma.to_bits().to_le_bytes());
    buffer.extend_from_slice(&spec.learning_rate.to_bits().to_le_bytes());
    push_u64(&mut buffer, spec.max_predictions as u64);
    push_u64(&mut buffer, spec.limits.max_rows as u64);
    push_u64(&mut buffer, spec.limits.max_features as u64);
    push_u64(&mut buffer, spec.limits.max_total_nodes as u64);
    push_u64(&mut buffer, spec.limits.max_retained_bytes as u64);
    push_u64(&mut buffer, spec.limits.max_workspace_bytes as u64);
    push_u64(&mut buffer, spec.limits.max_work);
    buffer
}

fn encode_fixture_f32(
    name: &str,
    features: &[Vector],
    targets: &[f32],
    eligible: &[usize],
    spec: &GradientBoostingSpec32,
) -> Vec<u8> {
    let dimension = features.first().map_or(0, |row| row.as_slice().len());
    assert!(
        features.iter().all(|row| row.as_slice().len() == dimension),
        "fixture features must be rectangular"
    );
    let mut buffer = Vec::new();
    buffer.extend_from_slice(FIXTURE_ENCODING_MAGIC);
    push_u32(&mut buffer, name.len() as u32);
    buffer.extend_from_slice(name.as_bytes());
    buffer.push(1);
    push_u32(&mut buffer, features.len() as u32);
    push_u32(&mut buffer, dimension as u32);
    push_u32(&mut buffer, targets.len() as u32);
    for row in features {
        for &value in row.as_slice() {
            buffer.extend_from_slice(&value.to_bits().to_le_bytes());
        }
    }
    for &value in targets {
        buffer.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    push_u32(&mut buffer, eligible.len() as u32);
    for &index in eligible {
        push_u64(&mut buffer, index as u64);
    }
    push_u64(&mut buffer, spec.rounds as u64);
    push_u64(&mut buffer, spec.max_depth as u64);
    push_u64(&mut buffer, spec.max_leaves as u64);
    push_u64(&mut buffer, spec.min_samples_leaf as u64);
    buffer.extend_from_slice(&spec.lambda.to_bits().to_le_bytes());
    buffer.extend_from_slice(&spec.gamma.to_bits().to_le_bytes());
    buffer.extend_from_slice(&spec.learning_rate.to_bits().to_le_bytes());
    push_u64(&mut buffer, spec.max_predictions as u64);
    push_u64(&mut buffer, spec.limits.max_rows as u64);
    push_u64(&mut buffer, spec.limits.max_features as u64);
    push_u64(&mut buffer, spec.limits.max_total_nodes as u64);
    push_u64(&mut buffer, spec.limits.max_retained_bytes as u64);
    push_u64(&mut buffer, spec.limits.max_workspace_bytes as u64);
    push_u64(&mut buffer, spec.limits.max_work);
    buffer
}

fn fit_f64_primary() -> GradientBoosting64 {
    fit_f64(
        &f64_primary_features(),
        &f64_primary_targets(),
        &[0, 1, 2, 3],
        &f64_primary_spec(),
    )
    .expect("F64_PRIMARY fits at baseline")
}

fn fit_f32_primary() -> GradientBoosting {
    fit_f32(
        &f32_primary_features(),
        &f32_primary_targets(),
        &[0, 1, 2, 3],
        &f32_primary_spec(),
    )
    .expect("F32_PRIMARY fits at baseline")
}

fn expect_fit_error(
    result: Result<impl core::fmt::Debug, GradientBoostingFitError>,
    round: usize,
    completed_rounds: usize,
    cause: GradientBoostingError,
) {
    let error = result.expect_err("expected a fit error");
    assert_eq!(error.round, round, "failing round mismatch");
    assert_eq!(
        error.completed_rounds, completed_rounds,
        "completed rounds mismatch"
    );
    assert_eq!(error.cause, cause, "cause mismatch");
}

#[test]
fn fixture_identities_are_reproducible_v2() {
    // Encoding v2 is fixed-width little-endian and binds the actual fixture
    // inputs: name, precision, row/feature/target counts, feature bit patterns,
    // target bit patterns (preserving signed zero), eligible order, spec fields,
    // max_predictions and all default limits. Query probes are inference inputs,
    // not fixture rows, and are intentionally excluded from fixture identity.
    let f64_bytes = encode_fixture_f64(
        "F64_PRIMARY",
        &f64_primary_features(),
        &f64_primary_targets(),
        &[0, 1, 2, 3],
        &f64_primary_spec(),
    );
    assert_eq!(f64_bytes.len(), 289);
    assert_eq!(
        sha256_hex(&f64_bytes),
        "e4989807bea19ca5b14117279642df3e89ec0edaff034a0fb3e772bdf8b43822"
    );
    let f32_bytes = encode_fixture_f32(
        "F32_PRIMARY",
        &f32_primary_features(),
        &f32_primary_targets(),
        &[0, 1, 2, 3],
        &f32_primary_spec(),
    );
    assert_eq!(f32_bytes.len(), 229);
    assert_eq!(
        sha256_hex(&f32_bytes),
        "fd4049c8924cd4a31f1460537cc050260cddd726982edbba180dbc441799585b"
    );
    let neg_zero_bytes = encode_fixture_f64(
        "F64_NEG_ZERO",
        &f64_neg_zero_features(),
        &[-0.0, -0.0],
        &[0, 1],
        &f64_neg_zero_spec(),
    );
    assert_eq!(neg_zero_bytes.len(), 210);
    assert_eq!(
        sha256_hex(&neg_zero_bytes),
        "dcc52ec48b61c71550e7a56b805e5928928e3e75347cac866b4da3cc94a66d5f"
    );
}

#[test]
fn f64_primary_model_structure_is_frozen() {
    let model = fit_f64_primary();
    assert_eq!(model.feature_dimension(), 2);
    assert_eq!(model.initial_score().to_bits(), 0x3ffc_0000_0000_0000);
    assert_eq!(model.rounds(), 2);
    assert_eq!(model.max_predictions(), 65_536);
    assert_eq!(model.retained_bytes(), 600);

    let trees = model.trees();
    assert_eq!(trees.len(), 2);
    assert_eq!(trees[0].feature_dimension(), 2);
    assert_eq!(trees[1].feature_dimension(), 2);
    assert_eq!(trees[0].nodes().len(), 5);
    assert_eq!(trees[1].nodes().len(), 7);

    // Round 1 tree topology and stored values.
    let r1 = trees[0].nodes();
    assert!(matches!(
        r1[0],
        DecisionTreeNode64::Split {
            feature_index: 0,
            threshold,
            left: 1,
            right: 2,
        } if threshold.to_bits() == 0x0000_0000_0000_0000
    ));
    assert!(matches!(
        r1[1],
        DecisionTreeNode64::Leaf { value } if value.to_bits() == 0xbfda_aaaa_aaaa_aaab
    ));
    assert!(matches!(
        r1[2],
        DecisionTreeNode64::Split {
            feature_index: 1,
            threshold,
            left: 3,
            right: 4,
        } if threshold.to_bits() == 0x0000_0000_0000_0000
    ));
    assert!(matches!(
        r1[3],
        DecisionTreeNode64::Leaf { value } if value.to_bits() == 0x3fb0_0000_0000_0000
    ));
    assert!(matches!(
        r1[4],
        DecisionTreeNode64::Leaf { value } if value.to_bits() == 0x3fe2_0000_0000_0000
    ));

    // Round 2 tree topology and stored values.
    let r2 = trees[1].nodes();
    assert!(matches!(
        r2[0],
        DecisionTreeNode64::Split {
            feature_index: 0,
            threshold,
            left: 1,
            right: 4,
        } if threshold.to_bits() == 0x0000_0000_0000_0000
    ));
    assert!(matches!(
        r2[1],
        DecisionTreeNode64::Split {
            feature_index: 1,
            threshold,
            left: 2,
            right: 3,
        } if threshold.to_bits() == 0x0000_0000_0000_0000
    ));
    assert!(matches!(
        r2[2],
        DecisionTreeNode64::Leaf { value } if value.to_bits() == 0xbfd5_5555_5555_5555
    ));
    assert!(matches!(
        r2[3],
        DecisionTreeNode64::Leaf { value } if value.to_bits() == 0xbfb5_5555_5555_5554
    ));
    assert!(matches!(
        r2[4],
        DecisionTreeNode64::Split {
            feature_index: 1,
            threshold,
            left: 5,
            right: 6,
        } if threshold.to_bits() == 0x0000_0000_0000_0000
    ));
    assert!(matches!(
        r2[5],
        DecisionTreeNode64::Leaf { value } if value.to_bits() == 0x3fa8_0000_0000_0000
    ));
    assert!(matches!(
        r2[6],
        DecisionTreeNode64::Leaf { value } if value.to_bits() == 0x3fdb_0000_0000_0000
    ));
}

#[test]
fn f64_primary_predictions_state_and_grouped_are_frozen() {
    let features = f64_primary_features();
    let model = fit_f64_primary();

    let expected_training = [
        0x3ff0_0000_0000_0000_u64,
        0x3ff4_0000_0000_0000,
        0x3ffd_c000_0000_0000,
        0x4005_e000_0000_0000,
    ];
    for (index, row) in features.iter().enumerate() {
        let prediction = model.predict(row).expect("training row prediction");
        assert_eq!(
            prediction.to_bits(),
            expected_training[index],
            "training row {index} prediction bits"
        );
        // StateModel update returns the most recent prediction and is pure.
        let state = model
            .update(&0.0_f64, &Observation::new(row.clone()))
            .expect("StateModel update");
        assert_eq!(
            state.to_bits(),
            expected_training[index],
            "training row {index} state bits"
        );
    }

    let probes = [
        ([0.5, 0.5], 0x4005_e000_0000_0000_u64),
        ([0.0, 0.5], 0x3ff4_0000_0000_0000),
        ([2.0, -1.0], 0x3ffd_c000_0000_0000),
    ];
    for (values, expected) in probes {
        let row = Vector64::from_slice(&values);
        assert_eq!(
            model.predict(&row).expect("probe prediction").to_bits(),
            expected
        );
    }

    let batch: Vec<Observation<Vector64>> =
        features.iter().cloned().map(Observation::new).collect();
    let grouped = model.predict_batch(&batch, 16).expect("grouped prediction");
    assert_eq!(grouped.len(), 4);
    for (index, prediction) in grouped.iter().enumerate() {
        assert_eq!(
            prediction.to_bits(),
            expected_training[index],
            "grouped row {index} prediction bits"
        );
    }
}

#[test]
fn f32_primary_structure_and_predictions_are_frozen() {
    let features = f32_primary_features();
    let model = fit_f32_primary();
    assert_eq!(model.feature_dimension(), 2);
    assert_eq!(model.initial_score().to_bits(), 0x3fe0_0000);
    assert_eq!(model.rounds(), 2);
    assert_eq!(model.max_predictions(), 65_536);
    assert_eq!(model.retained_bytes(), 504);

    let trees = model.trees();
    assert_eq!(trees.len(), 2);
    assert_eq!(trees[0].nodes().len(), 5);
    assert_eq!(trees[1].nodes().len(), 7);
    let r1 = trees[0].nodes();
    assert!(matches!(
        r1[0],
        DecisionTreeNode::Split {
            feature_index: 0,
            threshold,
            left: 1,
            right: 2,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r1[1],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0xbed5_5555
    ));
    assert!(matches!(
        r1[2],
        DecisionTreeNode::Split {
            feature_index: 1,
            threshold,
            left: 3,
            right: 4,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r1[3],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0x3d80_0000
    ));
    assert!(matches!(
        r1[4],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0x3f10_0000
    ));
    let r2 = trees[1].nodes();
    assert!(matches!(
        r2[0],
        DecisionTreeNode::Split {
            feature_index: 0,
            threshold,
            left: 1,
            right: 4,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r2[1],
        DecisionTreeNode::Split {
            feature_index: 1,
            threshold,
            left: 2,
            right: 3,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r2[2],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0xbeaa_aaab
    ));
    assert!(matches!(
        r2[3],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0xbdaa_aaac
    ));
    assert!(matches!(
        r2[4],
        DecisionTreeNode::Split {
            feature_index: 1,
            threshold,
            left: 5,
            right: 6,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r2[5],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0x3d40_0000
    ));
    assert!(matches!(
        r2[6],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0x3ed8_0000
    ));

    let expected_training = [0x3f80_0000_u32, 0x3fa0_0000, 0x3fee_0000, 0x402f_0000];
    for (index, row) in features.iter().enumerate() {
        let prediction = model.predict(row).expect("training row prediction");
        assert_eq!(
            prediction.to_bits(),
            expected_training[index],
            "F32 training row {index} prediction bits"
        );
        let state = model
            .update(&0.0_f32, &Observation::new(row.clone()))
            .expect("F32 StateModel update");
        assert_eq!(state.to_bits(), expected_training[index]);
    }

    let probes = [
        ([0.5_f32, 0.5], 0x402f_0000_u32),
        ([0.0_f32, 0.5], 0x3fa0_0000),
        ([2.0_f32, -1.0], 0x3fee_0000),
    ];
    for (index, (values, expected)) in probes.iter().enumerate() {
        let row = Vector::from_slice(values);
        assert_eq!(
            model.predict(&row).expect("F32 probe prediction").to_bits(),
            *expected,
            "F32 probe {index} prediction bits"
        );
    }

    // Grouped inference preserves input order across reordered training rows
    // and additional probes, with independently frozen native f32 bits.
    let mut batch = Vec::new();
    let mut grouped_expected = Vec::new();
    for index in [2usize, 0, 3, 1] {
        batch.push(Observation::new(features[index].clone()));
        grouped_expected.push(expected_training[index]);
    }
    for (values, expected) in &probes {
        batch.push(Observation::new(Vector::from_slice(values)));
        grouped_expected.push(*expected);
    }
    let grouped = model
        .predict_batch(&batch, 16)
        .expect("F32 grouped prediction");
    assert_eq!(grouped.len(), grouped_expected.len());
    for (index, (prediction, expected)) in grouped.iter().zip(grouped_expected.iter()).enumerate() {
        assert_eq!(
            prediction.to_bits(),
            *expected,
            "F32 grouped row {index} prediction bits"
        );
    }
    let empty: Vec<Observation<Vector>> = Vec::new();
    assert!(
        model
            .predict_batch(&empty, 0)
            .expect("empty F32 grouped request")
            .is_empty()
    );
    let error = model
        .predict_batch(&batch, 3)
        .expect_err("F32 batch cap rejection");
    assert_eq!(
        error,
        GradientBoostingBatchPredictError {
            evaluated_rows: 0,
            row: None,
            cause: GradientBoostingError::BatchTooLarge {
                requested: 7,
                limit: 3,
                evaluated_rows: 0,
            },
        }
    );
}

#[test]
fn f64_negative_zero_preserves_signed_zero() {
    let model = fit_f64(
        &f64_neg_zero_features(),
        &[-0.0_f64, -0.0],
        &[0, 1],
        &f64_neg_zero_spec(),
    )
    .expect("F64_NEG_ZERO fits");
    assert_eq!(model.initial_score().to_bits(), 0x8000_0000_0000_0000);
    assert_eq!(model.rounds(), 1);
    let tree = &model.trees()[0];
    assert_eq!(tree.nodes().len(), 1);
    assert!(matches!(
        tree.nodes()[0],
        DecisionTreeNode64::Leaf { value } if value.to_bits() == 0x8000_0000_0000_0000
    ));
    for row in f64_neg_zero_features() {
        assert_eq!(
            model
                .predict(&row)
                .expect("negative-zero prediction")
                .to_bits(),
            0x8000_0000_0000_0000
        );
    }
}

#[test]
fn profile_b_conversion_is_frozen_and_preserves_source() {
    let source = fit_f64_primary();
    let source_before = source.clone();
    let converted = source.to_serving_f32().expect("A-to-B conversion");

    assert_eq!(converted.feature_dimension(), 2);
    assert_eq!(converted.initial_score().to_bits(), 0x3fe0_0000);
    assert_eq!(converted.rounds(), 2);
    assert_eq!(converted.max_predictions(), 65_536);
    assert_eq!(converted.retained_bytes(), 504);

    let trees = converted.trees();
    assert_eq!(trees.len(), 2);
    assert_eq!(trees[0].feature_dimension(), 2);
    assert_eq!(trees[1].feature_dimension(), 2);
    let r1 = trees[0].nodes();
    assert_eq!(r1.len(), 5);
    assert!(matches!(
        r1[0],
        DecisionTreeNode::Split {
            feature_index: 0,
            threshold,
            left: 1,
            right: 2,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r1[1],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0xbed5_5555
    ));
    assert!(matches!(
        r1[2],
        DecisionTreeNode::Split {
            feature_index: 1,
            threshold,
            left: 3,
            right: 4,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r1[3],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0x3d80_0000
    ));
    assert!(matches!(
        r1[4],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0x3f10_0000
    ));
    let r2 = trees[1].nodes();
    assert_eq!(r2.len(), 7);
    assert!(matches!(
        r2[0],
        DecisionTreeNode::Split {
            feature_index: 0,
            threshold,
            left: 1,
            right: 4,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r2[1],
        DecisionTreeNode::Split {
            feature_index: 1,
            threshold,
            left: 2,
            right: 3,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r2[2],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0xbeaa_aaab
    ));
    // Profile B narrows this leaf to a different last bit than native Profile C
    // (`0xbdaa_aaab` vs `0xbdaa_aaac`); A-to-B narrowing must not be replaced by C.
    assert!(matches!(
        r2[3],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0xbdaa_aaab
    ));
    assert!(matches!(
        r2[4],
        DecisionTreeNode::Split {
            feature_index: 1,
            threshold,
            left: 5,
            right: 6,
        } if threshold.to_bits() == 0x0000_0000
    ));
    assert!(matches!(
        r2[5],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0x3d40_0000
    ));
    assert!(matches!(
        r2[6],
        DecisionTreeNode::Leaf { value } if value.to_bits() == 0x3ed8_0000
    ));

    let b_features: Vec<Vector> = f64_primary_features()
        .iter()
        .map(|row| {
            Vector::from_slice(
                &row.as_slice()
                    .iter()
                    .map(|value| *value as f32)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let expected = [0x3f80_0000_u32, 0x3fa0_0000, 0x3fee_0000, 0x402f_0000];
    for (index, row) in b_features.iter().enumerate() {
        assert_eq!(
            converted
                .predict(row)
                .expect("Profile B prediction")
                .to_bits(),
            expected[index],
            "Profile B row {index} prediction bits"
        );
    }
    let batch: Vec<Observation<Vector>> =
        b_features.iter().cloned().map(Observation::new).collect();
    let grouped = converted
        .predict_batch(&batch, 16)
        .expect("Profile B grouped");
    for (index, value) in grouped.iter().enumerate() {
        assert_eq!(
            value.to_bits(),
            expected[index],
            "Profile B grouped row {index}"
        );
    }

    // Source Profile A model is bitwise unchanged by conversion.
    assert_eq!(source, source_before);
    assert_eq!(source.retained_bytes(), 600);
    assert_eq!(
        source.initial_score().to_bits(),
        source_before.initial_score().to_bits()
    );
    assert_eq!(source.initial_score().to_bits(), 0x3ffc_0000_0000_0000);
    assert_eq!(source.trees().len(), source_before.trees().len());
    for (index, (actual_tree, expected_tree)) in
        source.trees().iter().zip(source_before.trees()).enumerate()
    {
        assert_eq!(
            actual_tree.feature_dimension(),
            expected_tree.feature_dimension(),
            "source tree {index} feature dimension"
        );
        assert_tree64_bits_equal(
            actual_tree.nodes(),
            expected_tree.nodes(),
            &format!("source tree {index}"),
        );
    }
    assert_eq!(
        source
            .predict(&Vector64::from_slice(&[0.0, 0.0]))
            .unwrap()
            .to_bits(),
        0x3ff0_0000_0000_0000
    );
}

#[test]
fn profile_b_conversion_failures_are_frozen() {
    let const_features = vec![Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])];
    let mut spec = GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;

    let high =
        fit_f64(&const_features, &[2.0_f64.powi(41); 2], &[0, 1], &spec).expect("high F0 model");
    assert_eq!(high.initial_score().to_bits(), 0x4280_0000_0000_0000);
    assert_eq!(
        high.to_serving_f32().unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::InitialScore,
            round: 0,
            value: 2.0_f64.powi(41),
        }
    );
    // Failed conversion leaves the source intact and serving.
    assert_eq!(high.initial_score().to_bits(), 0x4280_0000_0000_0000);
    assert_eq!(
        high.predict(&Vector64::from_slice(&[0.0]))
            .unwrap()
            .to_bits(),
        0x4280_0000_0000_0000
    );

    let tiny =
        fit_f64(&const_features, &[2.0_f64.powi(-200); 2], &[0, 1], &spec).expect("tiny F0 model");
    assert_eq!(tiny.initial_score().to_bits(), 0x3370_0000_0000_0000);
    assert_eq!(
        tiny.to_serving_f32().unwrap_err(),
        GradientBoostingError::ConversionUnderflow {
            round: 0,
            node: None,
            field: ConversionField::InitialScore,
        }
    );
}

#[test]
fn artifact_sxgb_identity_length_sha_and_roundtrip_are_frozen() {
    assert_eq!(SXGB_MAGIC, *b"SXGB");
    assert_eq!(SXGB_VERSION, 1);
    assert_eq!(SXGB_ARTIFACT_DOMAIN, b"sxgb.artifact.v1\0");

    let model = fit_f64_primary();
    let bytes = model.export_to().expect("Profile A export");
    assert_eq!(bytes.len(), 236);
    assert_eq!(
        sha256_hex(&bytes),
        "69b526fb6b8e93bf283530ee04a3b7eb6687835bcab527e0fa518cb3f6c27cd8"
    );
    assert_eq!(&bytes[0..4], b"SXGB");
    assert_eq!(u16::from_le_bytes([bytes[4], bytes[5]]), 1);
    assert_eq!(bytes[6], 0, "Profile A artifact domain byte");

    let restored = GradientBoosting64::import_from(&bytes, art_limits()).expect("Profile A import");
    assert_eq!(restored, model);
    assert_eq!(restored.initial_score().to_bits(), 0x3ffc_0000_0000_0000);
    let features = f64_primary_features();
    let expected = [
        0x3ff0_0000_0000_0000_u64,
        0x3ff4_0000_0000_0000,
        0x3ffd_c000_0000_0000,
        0x4005_e000_0000_0000,
    ];
    for (index, row) in features.iter().enumerate() {
        assert_eq!(
            restored
                .predict(row)
                .expect("restored prediction")
                .to_bits(),
            expected[index]
        );
    }

    // Profile B export length/SHA and round-trip.
    let b_model = model.to_serving_f32().expect("convert to B");
    let b_bytes = b_model.export_to().expect("Profile B export");
    assert_eq!(b_bytes.len(), 184);
    assert_eq!(
        sha256_hex(&b_bytes),
        "e5df268a20774a2100e23a12e0f1d993f0d2bab276018f7635610d7685b08203"
    );
    assert_eq!(b_bytes[6], 1, "Profile B stored domain byte");
    let b_restored =
        GradientBoosting::import_from(&b_bytes, ServingProfile::B, art_limits()).expect("B import");
    assert_eq!(b_restored, b_model);

    // Profile C export length/SHA and round-trip.
    let c_model = fit_f32_primary();
    let c_bytes = c_model.export_to().expect("Profile C export");
    assert_eq!(c_bytes.len(), 184);
    assert_eq!(
        sha256_hex(&c_bytes),
        "ba0745545559a4014aa7cbf96e85c0fe98c63d65a9c64b73f40b5d89cb5402c2"
    );
    assert_eq!(c_bytes[6], 2, "Profile C stored domain byte");
    let c_restored =
        GradientBoosting::import_from(&c_bytes, ServingProfile::C, art_limits()).expect("C import");
    assert_eq!(c_restored, c_model);
}

#[test]
fn artifact_malformed_errors_are_frozen() {
    let mut spec = GradientBoostingSpec64::new(1, 0, 1, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    let model = fit_f64(
        &[Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])],
        &[2.0, 2.0],
        &[0, 1],
        &spec,
    )
    .expect("root leaf model");
    let base = model.export_to().expect("root leaf export");
    assert_eq!(base.len(), 73);
    assert_eq!(
        sha256_hex(&base),
        "7499c3f3e594ad7154b44b55b905c5485d15475192ce9ab490a3ae6b8cae471e"
    );

    let mut magic = base.clone();
    magic[0] ^= 1;
    assert_eq!(
        GradientBoosting64::import_from(&magic, art_limits()).unwrap_err(),
        GradientBoostingError::InvalidArtifactMagic
    );

    let mut version = base.clone();
    version[4..6].copy_from_slice(&2_u16.to_le_bytes());
    assert_eq!(
        GradientBoosting64::import_from(&version, art_limits()).unwrap_err(),
        GradientBoostingError::UnsupportedVersion {
            found: 2,
            supported: 1
        }
    );

    let mut flags = base.clone();
    flags[7] = 1;
    assert_eq!(
        GradientBoosting64::import_from(&flags, art_limits()).unwrap_err(),
        GradientBoostingError::ArtifactFlags { flags: 1 }
    );

    let mut tag = base.clone();
    tag[32] = 9;
    assert_eq!(
        GradientBoosting64::import_from(&tag, art_limits()).unwrap_err(),
        GradientBoostingError::ArtifactNodeTag {
            round: 0,
            node: 0,
            tag: 9
        }
    );

    assert_eq!(
        GradientBoosting64::import_from(&base[..20], art_limits()).unwrap_err(),
        GradientBoostingError::ArtifactTruncated {
            needed: 32,
            available: 20
        }
    );

    let mut checksum = base.clone();
    let last = checksum.len() - 1;
    checksum[last] ^= 1;
    assert_eq!(
        GradientBoosting64::import_from(&checksum, art_limits()).unwrap_err(),
        GradientBoostingError::ChecksumMismatch
    );

    let mut trailing = base[..base.len() - 32].to_vec();
    trailing.push(0xAA);
    let mut hasher = Sha256::new();
    hasher.update(SXGB_ARTIFACT_DOMAIN);
    hasher.update(&trailing);
    trailing.extend_from_slice(hasher.finalize().as_slice());
    assert_eq!(
        GradientBoosting64::import_from(&trailing, art_limits()).unwrap_err(),
        GradientBoostingError::TrailingBytes { count: 1 }
    );

    // Artifact envelope checks use the stored profile and ArtifactField.
    let mut bad_f0 = base.clone();
    bad_f0[20..28].copy_from_slice(&f64::NAN.to_le_bytes());
    assert_eq!(
        GradientBoosting64::import_from(&bad_f0, art_limits()).unwrap_err(),
        GradientBoostingError::ArtifactNonFinite {
            round: 0,
            node: None,
            field: ArtifactField::InitialScore,
        }
    );
}

#[test]
fn admission_and_capacity_failures_are_frozen() {
    let features = f64_primary_features();
    let targets = f64_primary_targets();
    let spec = f64_primary_spec();

    expect_fit_error(
        fit_f64(&features, &[0.0, 1.0, 2.0], &[0, 1, 2, 3], &spec),
        0,
        0,
        GradientBoostingError::RowTargetMismatch {
            features: 4,
            targets: 3,
        },
    );
    expect_fit_error(
        fit_f64(&features, &targets, &[], &spec),
        0,
        0,
        GradientBoostingError::EmptyTrainingRows,
    );
    let mut rowcap_spec = spec;
    rowcap_spec.limits.max_rows = 3;
    expect_fit_error(
        fit_f64(&features, &targets, &[0, 1, 2, 3], &rowcap_spec),
        0,
        0,
        GradientBoostingError::RowCapExceeded { rows: 4, limit: 3 },
    );
    let empty_features: Vec<Vector64> = Vec::new();
    expect_fit_error(
        fit_f64(&empty_features, &[], &[0], &spec),
        0,
        0,
        GradientBoostingError::EmptyFeatures,
    );
    expect_fit_error(
        fit_f64(&[Vector64::from_slice(&[])], &[0.0], &[0], &spec),
        0,
        0,
        GradientBoostingError::ZeroFeatures,
    );
    let mut featcap_spec = spec;
    featcap_spec.limits.max_features = 1;
    expect_fit_error(
        fit_f64(&features, &targets, &[0, 1, 2, 3], &featcap_spec),
        0,
        0,
        GradientBoostingError::FeatureCapExceeded {
            features: 2,
            limit: 1,
        },
    );
    expect_fit_error(
        fit_f64(&features, &targets, &[0, 1, 2, 9], &spec),
        0,
        0,
        GradientBoostingError::EligibleIndexOutOfRange {
            position: 3,
            row: 9,
            len: 4,
        },
    );
    let ragged = vec![
        Vector64::from_slice(&[0.0, 0.0]),
        Vector64::from_slice(&[0.0]),
    ];
    expect_fit_error(
        fit_f64(&ragged, &[0.0, 1.0], &[0, 1], &spec),
        0,
        0,
        GradientBoostingError::RaggedFeatures {
            position: 1,
            row: 1,
            expected: 2,
            actual: 1,
        },
    );
    let duplicate = vec![Vector64::from_slice(&[0.0, 0.0])];
    expect_fit_error(
        fit_f64(&duplicate, &[0.0], &[0, 0], &spec),
        0,
        0,
        GradientBoostingError::DuplicateEligibleRow {
            row: 0,
            first_position: 0,
            duplicate_position: 1,
        },
    );
    expect_fit_error(
        fit_f64(
            &[Vector64::from_slice(&[f64::NAN, 0.0])],
            &[0.0],
            &[0],
            &spec,
        ),
        0,
        0,
        GradientBoostingError::NonFiniteTrainingValue { row: 0 },
    );
    expect_fit_error(
        fit_f64(
            &features,
            &[0.0, 1.0, f64::INFINITY, 4.0],
            &[0, 1, 2, 3],
            &spec,
        ),
        0,
        0,
        GradientBoostingError::NonFiniteTrainingValue { row: 2 },
    );
    expect_fit_error(
        fit_f64(
            &[Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])],
            &[0.0, 2.0_f64.powi(401)],
            &[0, 1],
            &spec,
        ),
        0,
        0,
        GradientBoostingError::TargetEnvelopeExceeded { row: 1 },
    );
    let mut invalid_spec = spec;
    invalid_spec.rounds = 0;
    expect_fit_error(
        fit_f64(&features, &targets, &[0, 1, 2, 3], &invalid_spec),
        0,
        0,
        GradientBoostingError::InvalidSpec { field: "rounds" },
    );
    let mut work_spec = spec;
    work_spec.limits.max_work = 0;
    expect_fit_error(
        fit_f64(&features, &targets, &[0, 1, 2, 3], &work_spec),
        0,
        0,
        GradientBoostingError::WorkBudgetExceeded {
            phase: "static",
            required: 52,
            remaining: 0,
        },
    );
    let mut ws_spec = spec;
    ws_spec.limits.max_workspace_bytes = 1;
    expect_fit_error(
        fit_f64(&features, &targets, &[0, 1, 2, 3], &ws_spec),
        0,
        0,
        GradientBoostingError::Capacity { limit: 1 },
    );
    let mut ret_spec = spec;
    ret_spec.limits.max_retained_bytes = 1;
    let error = fit_f64(&features, &targets, &[0, 1, 2, 3], &ret_spec).unwrap_err();
    assert_eq!(error.round, 1);
    assert_eq!(error.completed_rounds, 0);
    assert_eq!(
        error.cause,
        GradientBoostingError::RetainedCapExceeded {
            bytes: 320,
            limit: 1,
        }
    );

    // Display strings for representative structured failures.
    assert_eq!(
        GradientBoostingError::EmptyTrainingRows.to_string(),
        "no eligible training rows"
    );
    assert_eq!(
        GradientBoostingError::RetainedCapExceeded {
            bytes: 320,
            limit: 1,
        }
        .to_string(),
        "retained bytes 320 exceed limit 1"
    );
    assert_eq!(
        GradientBoostingFitError {
            round: 0,
            completed_rounds: 0,
            cause: GradientBoostingError::EmptyTrainingRows,
        }
        .to_string(),
        "gradient boosting failed at round 0 after 0 completed rounds: no eligible training rows"
    );
}

#[test]
fn prediction_failures_are_frozen() {
    let model = fit_f64_primary();
    assert_eq!(
        model.predict(&Vector64::from_slice(&[0.0])).unwrap_err(),
        GradientBoostingError::DimensionMismatch {
            expected: 2,
            actual: 1,
        }
    );
    assert_eq!(
        model
            .predict(&Vector64::from_slice(&[f64::NAN, 0.0]))
            .unwrap_err(),
        GradientBoostingError::NonFiniteInput { row: 0 }
    );
    let one = [Observation::new(Vector64::from_slice(&[0.0, 0.0]))];
    assert_eq!(
        model.predict_batch(&one, 0).unwrap_err(),
        GradientBoostingBatchPredictError {
            evaluated_rows: 0,
            row: None,
            cause: GradientBoostingError::BatchTooLarge {
                requested: 1,
                limit: 0,
                evaluated_rows: 0,
            },
        }
    );
}

#[test]
fn public_constants_and_defaults_are_frozen() {
    assert_eq!(DEFAULT_MAX_ROWS, 1 << 20);
    assert_eq!(MAX_FEATURES, 512);
    assert_eq!(MAX_ROUNDS, 4096);
    assert_eq!(MAX_DEPTH, 32);
    assert_eq!(MAX_LEAVES, 65_536);
    assert_eq!(MAX_TOTAL_NODES, 1 << 24);
    assert_eq!(MAX_PREDICTIONS, 1 << 20);
    assert_eq!(MAX_RETAINED_BYTES, 1 << 30);
    assert_eq!(MAX_WORKSPACE_BYTES, 512 << 20);
    assert_eq!(MAX_DECODER_SCRATCH_BYTES, 512 << 20);
    assert_eq!(MAX_WORK, 1 << 32);
    assert_eq!(DEFAULT_RETAINED_BYTES, 64 << 20);
    assert_eq!(DEFAULT_WORKSPACE_BYTES, 128 << 20);
    assert_eq!(DEFAULT_WORK, 1 << 30);
    assert_eq!(DEFAULT_TOTAL_NODES, 1 << 20);
    assert_eq!(DEFAULT_MAX_PREDICTIONS, 65_536);
    assert_eq!(A_TARGET_LIMIT_LOG2, 400);
    assert_eq!(B_SERVING_MAX_ABS_LOG2, 40);

    let limits = GradientBoostingLimits::default();
    assert_eq!(limits.max_rows, DEFAULT_MAX_ROWS);
    assert_eq!(limits.max_features, MAX_FEATURES);
    assert_eq!(limits.max_total_nodes, DEFAULT_TOTAL_NODES);
    assert_eq!(limits.max_retained_bytes, DEFAULT_RETAINED_BYTES);
    assert_eq!(limits.max_workspace_bytes, DEFAULT_WORKSPACE_BYTES);
    assert_eq!(limits.max_work, DEFAULT_WORK);
    assert_eq!(limits.validate(), Ok(()));

    let artifact = GradientBoostingArtifactLimits::default();
    assert_eq!(artifact.max_encoded_bytes, 64 << 20);
    assert_eq!(artifact.max_encoded_bytes, DEFAULT_RETAINED_BYTES);
    assert_eq!(artifact.max_retained_bytes, 64 << 20);
    assert_eq!(artifact.max_retained_bytes, DEFAULT_RETAINED_BYTES);
    assert_eq!(artifact.max_decoder_scratch_bytes, 128 << 20);
    assert_eq!(artifact.max_decoder_scratch_bytes, DEFAULT_WORKSPACE_BYTES);
    assert_eq!(artifact.max_total_nodes, 1 << 20);
    assert_eq!(artifact.max_total_nodes, DEFAULT_TOTAL_NODES);
    assert_eq!(artifact.validate(), Ok(()));

    let spec = f64_primary_spec();
    assert_eq!(spec.rounds, 2);
    assert_eq!(spec.max_depth, 2);
    assert_eq!(spec.max_leaves, 4);
    assert_eq!(spec.min_samples_leaf, 1);
    assert_eq!(spec.lambda.to_bits(), 1.0_f64.to_bits());
    assert_eq!(spec.gamma.to_bits(), 0.0_f64.to_bits());
    assert_eq!(spec.learning_rate.to_bits(), 0.5_f64.to_bits());
    assert_eq!(spec.max_predictions, DEFAULT_MAX_PREDICTIONS);
    assert_eq!(spec.validate(), Ok(()));
}

#[test]
fn public_error_rendering_is_frozen() {
    // Rendering controls only: these construct error values directly to freeze
    // exact Display text; they do not establish production reachability.
    // Production failure triggers and structured fields are covered by
    // admission_and_capacity_failures_are_frozen, profile_b_conversion_failures_are_frozen,
    // prediction_failures_are_frozen, artifact_malformed_errors_are_frozen and the
    // existing regression suites. Every current GradientBoostingError variant is
    // represented; TreeTopology uses one DecisionTreeError representative to
    // freeze delegation to DecisionTreeError. Exhaustive rendering of underlying
    // Decision Tree errors is outside this characterization suite.
    let cases: Vec<(GradientBoostingError, &str)> = vec![
        (
            GradientBoostingError::InvalidSpec { field: "rounds" },
            "invalid gradient-boosting spec: rounds",
        ),
        (
            GradientBoostingError::EmptyTrainingRows,
            "no eligible training rows",
        ),
        (
            GradientBoostingError::EmptyFeatures,
            "feature matrix has no rows",
        ),
        (
            GradientBoostingError::RowTargetMismatch {
                features: 4,
                targets: 3,
            },
            "feature/target length mismatch: 4 features, 3 targets",
        ),
        (
            GradientBoostingError::EligibleIndexOutOfRange {
                position: 3,
                row: 9,
                len: 4,
            },
            "eligible position 3 row 9 is outside 4 rows",
        ),
        (
            GradientBoostingError::DuplicateEligibleRow {
                row: 0,
                first_position: 0,
                duplicate_position: 1,
            },
            "duplicate eligible row 0 at positions 0 and 1",
        ),
        (
            GradientBoostingError::RowCapExceeded { rows: 4, limit: 3 },
            "eligible rows 4 exceed limit 3",
        ),
        (
            GradientBoostingError::FeatureCapExceeded {
                features: 2,
                limit: 1,
            },
            "features 2 exceed limit 1",
        ),
        (
            GradientBoostingError::ZeroFeatures,
            "feature width must be positive",
        ),
        (
            GradientBoostingError::RaggedFeatures {
                position: 1,
                row: 1,
                expected: 2,
                actual: 1,
            },
            "eligible position 1 row 1 has width 1, expected 2",
        ),
        (
            GradientBoostingError::NonFiniteTrainingValue { row: 2 },
            "non-finite training value at row 2",
        ),
        (
            GradientBoostingError::TargetEnvelopeExceeded { row: 1 },
            "target envelope exceeded at row 1",
        ),
        (
            GradientBoostingError::WorkBudgetExceeded {
                phase: "score",
                required: 2,
                remaining: 1,
            },
            "work budget exceeded in score: required 2, remaining 1",
        ),
        (
            GradientBoostingError::Capacity { limit: 1558 },
            "capacity limit 1558 exceeded",
        ),
        (GradientBoostingError::AllocationFailed, "allocation failed"),
        (
            GradientBoostingError::NumericOverflow {
                phase: "leaf weight",
            },
            "non-finite numeric result in leaf weight",
        ),
        (
            GradientBoostingError::LeafWeightUnderflow { rows: 1 },
            "leaf weight underflow at a leaf of 1 rows",
        ),
        (
            GradientBoostingError::ShrinkageUnderflow { rows: 1 },
            "shrinkage underflow at a leaf of 1 rows",
        ),
        (
            GradientBoostingError::DimensionMismatch {
                expected: 2,
                actual: 1,
            },
            "dimension mismatch: expected 2, got 1",
        ),
        (
            GradientBoostingError::NonFiniteInput { row: 0 },
            "non-finite prediction input at row 0",
        ),
        (
            GradientBoostingError::NonFiniteOutput { round: 1 },
            "non-finite prediction output at round 1",
        ),
        (
            GradientBoostingError::ServingEnvelopeExceeded {
                profile: ServingProfile::B,
                field: ServingField::InitialScore,
                round: 0,
                value: 2.5,
            },
            "serving envelope exceeded for B InitialScore at round 0: 2.5",
        ),
        (
            GradientBoostingError::ConversionSourceNonFinite {
                round: 1,
                node: Some(3),
                field: ConversionField::Leaf,
            },
            "A-to-B conversion non-finite source at round 1 node 3 (Leaf)",
        ),
        (
            GradientBoostingError::ConversionSourceNonFinite {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            },
            "A-to-B conversion non-finite source at the initial score",
        ),
        (
            GradientBoostingError::ConversionOverflow {
                round: 1,
                node: Some(2),
                field: ConversionField::Threshold,
            },
            "A-to-B conversion overflow at round 1 node 2 (Threshold)",
        ),
        (
            GradientBoostingError::ConversionOverflow {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            },
            "A-to-B conversion overflow at the initial score",
        ),
        (
            GradientBoostingError::ConversionUnderflow {
                round: 1,
                node: Some(1),
                field: ConversionField::Leaf,
            },
            "A-to-B conversion underflow at round 1 node 1 (Leaf)",
        ),
        (
            GradientBoostingError::ConversionUnderflow {
                round: 0,
                node: None,
                field: ConversionField::InitialScore,
            },
            "A-to-B conversion underflow at the initial score",
        ),
        (
            GradientBoostingError::MalformedTraversal,
            "malformed tree traversal",
        ),
        (
            GradientBoostingError::BatchTooLarge {
                requested: 7,
                limit: 3,
                evaluated_rows: 0,
            },
            "batch of 7 exceeds cap 3 after 0 rows",
        ),
        (
            GradientBoostingError::EncodedCapExceeded {
                bytes: 73,
                limit: 72,
            },
            "encoded bytes 73 exceed limit 72",
        ),
        (
            GradientBoostingError::RetainedCapExceeded {
                bytes: 320,
                limit: 1,
            },
            "retained bytes 320 exceed limit 1",
        ),
        (
            GradientBoostingError::DecoderScratchExceeded {
                bytes: 64,
                limit: 1,
            },
            "decoder scratch 64 exceeds limit 1",
        ),
        (
            GradientBoostingError::UnsupportedVersion {
                found: 2,
                supported: 1,
            },
            "unsupported artifact version 2; supported 1",
        ),
        (
            GradientBoostingError::ChecksumMismatch,
            "artifact checksum mismatch",
        ),
        (
            GradientBoostingError::TrailingBytes { count: 1 },
            "artifact has 1 trailing bytes",
        ),
        (
            GradientBoostingError::InvalidArtifactMagic,
            "artifact magic is not SXGB",
        ),
        (
            GradientBoostingError::ArtifactProfileMismatch {
                expected: ServingProfile::B,
                found: 0,
            },
            "artifact profile 0 does not match expected B",
        ),
        (
            GradientBoostingError::ArtifactExpectedProfile {
                expected: ServingProfile::A,
            },
            "importer does not accept profile A",
        ),
        (
            GradientBoostingError::ArtifactFlags { flags: 1 },
            "artifact flags must be zero, got 1",
        ),
        (
            GradientBoostingError::ArtifactCount {
                field: "node_count",
                value: 0,
                limit: 1,
            },
            "artifact field node_count value 0 is outside limit 1",
        ),
        (
            GradientBoostingError::ArtifactTruncated {
                needed: 32,
                available: 20,
            },
            "artifact truncated: need 32 bytes, 20 available",
        ),
        (
            GradientBoostingError::ArtifactNodeTag {
                round: 0,
                node: 0,
                tag: 9,
            },
            "artifact round 0 node 0 has invalid tag 9",
        ),
        (
            GradientBoostingError::ArtifactNonFinite {
                round: 0,
                node: None,
                field: ArtifactField::InitialScore,
            },
            "artifact round 0 initial score is non-finite",
        ),
        (
            GradientBoostingError::ArtifactNonFinite {
                round: 1,
                node: Some(3),
                field: ArtifactField::Leaf,
            },
            "artifact round 1 node 3 has non-finite Leaf",
        ),
        (
            GradientBoostingError::ArtifactDepthExceeded {
                depth: 33,
                limit: 32,
            },
            "artifact tree depth 33 exceeds limit 32",
        ),
        (
            GradientBoostingError::ArtifactLeafCapExceeded {
                leaves: 2,
                limit: 1,
            },
            "artifact tree leaves 2 exceed limit 1",
        ),
        (
            GradientBoostingError::InvalidTopology,
            "invalid tree topology",
        ),
        (
            GradientBoostingError::TreeTopology(DecisionTreeError::MalformedTraversal),
            "invalid fitted tree: validated tree traversal failed to terminate at a leaf",
        ),
        (
            GradientBoostingError::Interrupted {
                phase: "candidate scores",
            },
            "fit interrupted in candidate scores",
        ),
    ];
    for (error, expected) in cases {
        assert_eq!(error.to_string(), expected, "Display for {error:?}");
    }

    assert_eq!(
        GradientBoostingBatchPredictError {
            evaluated_rows: 1,
            row: Some(1),
            cause: GradientBoostingError::NonFiniteInput { row: 1 },
        }
        .to_string(),
        "prediction failed at row 1 after 1 evaluated rows: non-finite prediction input at row 1"
    );
    assert_eq!(
        GradientBoostingBatchPredictError {
            evaluated_rows: 0,
            row: None,
            cause: GradientBoostingError::BatchTooLarge {
                requested: 1,
                limit: 0,
                evaluated_rows: 0,
            },
        }
        .to_string(),
        "prediction failed before any row after 0 evaluated rows: batch of 1 exceeds cap 0 after 0 rows"
    );
    assert_eq!(
        GradientBoostingFitError {
            round: 2,
            completed_rounds: 1,
            cause: GradientBoostingError::Interrupted {
                phase: "candidate scores",
            },
        }
        .to_string(),
        "gradient boosting failed at round 2 after 1 completed rounds: fit interrupted in candidate scores"
    );
}
