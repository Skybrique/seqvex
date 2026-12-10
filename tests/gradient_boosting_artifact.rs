//! Public GB-3 SXGB v1 artifact and restore controls.

use sha2::{Digest, Sha256};

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::foundation::observation::Observation;
use seqvex::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeError, DecisionTreeNode, DecisionTreeNode64,
};
use seqvex::models::trees::gradient_boosting::{
    ArtifactField, GradientBoosting, GradientBoosting64, GradientBoostingArtifactLimits,
    GradientBoostingError, GradientBoostingSpec32, GradientBoostingSpec64,
    MAX_DECODER_SCRATCH_BYTES, MAX_RETAINED_BYTES, MAX_TOTAL_NODES, SXGB_ARTIFACT_DOMAIN,
    SXGB_MAGIC, SXGB_VERSION, ServingField, ServingProfile, fit_f32, fit_f64,
};

fn limits() -> GradientBoostingArtifactLimits {
    GradientBoostingArtifactLimits {
        max_encoded_bytes: 1 << 20,
        max_retained_bytes: 1 << 20,
        max_decoder_scratch_bytes: 1 << 20,
        max_total_nodes: 1 << 20,
    }
}

fn features64() -> Vec<Vector64> {
    (0..4)
        .map(|row| Vector64::from_slice(&[row as f64]))
        .collect()
}

fn features32() -> Vec<Vector> {
    (0..4)
        .map(|row| Vector::from_slice(&[row as f32]))
        .collect()
}

fn fit64(rounds: usize) -> GradientBoosting64 {
    let mut spec = GradientBoostingSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    fit_f64(&features64(), &[0.0, 0.0, 2.0, 2.0], &[0, 1, 2, 3], &spec).unwrap()
}

fn fit32(rounds: usize) -> GradientBoosting {
    let mut spec = GradientBoostingSpec32::new(rounds, 1, 2, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    fit_f32(&features32(), &[0.0, 0.0, 2.0, 2.0], &[0, 1, 2, 3], &spec).unwrap()
}

fn root_leaf_a() -> GradientBoosting64 {
    let mut spec = GradientBoostingSpec64::new(1, 0, 1, 1, 0.0, 0.0, 0.5);
    spec.limits.max_work = 1 << 30;
    fit_f64(
        &[Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])],
        &[2.0, 2.0],
        &[0, 1],
        &spec,
    )
    .unwrap()
}

fn assert_trees64_bits(left: &[DecisionTree64], right: &[DecisionTree64]) {
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().zip(right) {
        assert_eq!(a.nodes().len(), b.nodes().len());
        for (na, nb) in a.nodes().iter().zip(b.nodes()) {
            match (na, nb) {
                (
                    DecisionTreeNode64::Split {
                        feature_index: fa,
                        threshold: ta,
                        left: la,
                        right: ra,
                    },
                    DecisionTreeNode64::Split {
                        feature_index: fb,
                        threshold: tb,
                        left: lb,
                        right: rb,
                    },
                ) => {
                    assert_eq!((fa, la, ra), (fb, lb, rb));
                    assert_eq!(ta.to_bits(), tb.to_bits());
                }
                (DecisionTreeNode64::Leaf { value: a }, DecisionTreeNode64::Leaf { value: b }) => {
                    assert_eq!(a.to_bits(), b.to_bits())
                }
                _ => panic!("topology changed"),
            }
        }
    }
}

fn assert_trees32_bits(left: &[DecisionTree], right: &[DecisionTree]) {
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().zip(right) {
        assert_eq!(a.nodes().len(), b.nodes().len());
        for (na, nb) in a.nodes().iter().zip(b.nodes()) {
            match (na, nb) {
                (
                    DecisionTreeNode::Split {
                        feature_index: fa,
                        threshold: ta,
                        left: la,
                        right: ra,
                    },
                    DecisionTreeNode::Split {
                        feature_index: fb,
                        threshold: tb,
                        left: lb,
                        right: rb,
                    },
                ) => {
                    assert_eq!((fa, la, ra), (fb, lb, rb));
                    assert_eq!(ta.to_bits(), tb.to_bits());
                }
                (DecisionTreeNode::Leaf { value: a }, DecisionTreeNode::Leaf { value: b }) => {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
                _ => panic!("topology changed"),
            }
        }
    }
}

fn assert_a_serving_bits(left: &GradientBoosting64, right: &GradientBoosting64) {
    let rows = features64();
    assert_eq!(
        left.initial_score().to_bits(),
        right.initial_score().to_bits()
    );
    assert_eq!(left.max_predictions(), right.max_predictions());
    assert_trees64_bits(left.trees(), right.trees());
    for row in &rows {
        assert_eq!(
            left.predict(row).unwrap().to_bits(),
            right.predict(row).unwrap().to_bits()
        );
    }
    let batch: Vec<Observation<Vector64>> = rows.iter().cloned().map(Observation::new).collect();
    let a = left.predict_batch(&batch, 16).unwrap();
    let b = right.predict_batch(&batch, 16).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

fn assert_f32_serving_bits(left: &GradientBoosting, right: &GradientBoosting) {
    let rows = features32();
    assert_eq!(
        left.initial_score().to_bits(),
        right.initial_score().to_bits()
    );
    assert_eq!(left.max_predictions(), right.max_predictions());
    assert_trees32_bits(left.trees(), right.trees());
    for row in &rows {
        assert_eq!(
            left.predict(row).unwrap().to_bits(),
            right.predict(row).unwrap().to_bits()
        );
    }
    let batch: Vec<Observation<Vector>> = rows.iter().cloned().map(Observation::new).collect();
    let a = left.predict_batch(&batch, 16).unwrap();
    let b = right.predict_batch(&batch, 16).unwrap();
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.to_bits(), y.to_bits());
    }
}

#[derive(Clone, Copy)]
enum Node64 {
    Split {
        feature: u32,
        threshold: f64,
        left: u32,
        right: u32,
    },
    Leaf {
        value: f64,
    },
}

#[derive(Clone, Copy)]
enum Node32 {
    Split {
        feature: u32,
        threshold: f32,
        left: u32,
        right: u32,
    },
    Leaf {
        value: f32,
    },
}

fn finish(mut body: Vec<u8>) -> Vec<u8> {
    let mut hasher = Sha256::new();
    hasher.update(SXGB_ARTIFACT_DOMAIN);
    hasher.update(&body);
    body.extend_from_slice(hasher.finalize().as_slice());
    body
}

fn body_a(f0: f64, dimension: u32, cap: u32, rounds: &[Vec<Node64>]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&SXGB_MAGIC);
    body.extend_from_slice(&SXGB_VERSION.to_le_bytes());
    body.push(0);
    body.push(0);
    body.extend_from_slice(&dimension.to_le_bytes());
    body.extend_from_slice(&(rounds.len() as u32).to_le_bytes());
    body.extend_from_slice(&cap.to_le_bytes());
    body.extend_from_slice(&f0.to_le_bytes());
    for nodes in rounds {
        body.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
        for node in nodes {
            match node {
                Node64::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    body.push(0);
                    body.extend_from_slice(&feature.to_le_bytes());
                    body.extend_from_slice(&threshold.to_le_bytes());
                    body.extend_from_slice(&left.to_le_bytes());
                    body.extend_from_slice(&right.to_le_bytes());
                }
                Node64::Leaf { value } => {
                    body.push(1);
                    body.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
    }
    body
}

fn artifact_a(f0: f64, dimension: u32, cap: u32, rounds: &[Vec<Node64>]) -> Vec<u8> {
    finish(body_a(f0, dimension, cap, rounds))
}

fn body_f32(profile: u8, f0: f32, dimension: u32, cap: u32, rounds: &[Vec<Node32>]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&SXGB_MAGIC);
    body.extend_from_slice(&SXGB_VERSION.to_le_bytes());
    body.push(profile);
    body.push(0);
    body.extend_from_slice(&dimension.to_le_bytes());
    body.extend_from_slice(&(rounds.len() as u32).to_le_bytes());
    body.extend_from_slice(&cap.to_le_bytes());
    body.extend_from_slice(&f0.to_le_bytes());
    for nodes in rounds {
        body.extend_from_slice(&(nodes.len() as u32).to_le_bytes());
        for node in nodes {
            match node {
                Node32::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    body.push(0);
                    body.extend_from_slice(&feature.to_le_bytes());
                    body.extend_from_slice(&threshold.to_le_bytes());
                    body.extend_from_slice(&left.to_le_bytes());
                    body.extend_from_slice(&right.to_le_bytes());
                }
                Node32::Leaf { value } => {
                    body.push(1);
                    body.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
    }
    body
}

fn artifact_f32(profile: u8, f0: f32, dimension: u32, cap: u32, rounds: &[Vec<Node32>]) -> Vec<u8> {
    finish(body_f32(profile, f0, dimension, cap, rounds))
}

#[test]
fn a_root_leaf_export_is_73_bytes_and_the_encoded_cap_is_exact() {
    let model = root_leaf_a();
    let bytes = model.export_to().unwrap();
    assert_eq!(bytes.len(), 73);

    let mut exact = limits();
    exact.max_encoded_bytes = 73;
    GradientBoosting64::import_from(&bytes, exact).unwrap();

    let mut below = limits();
    below.max_encoded_bytes = 72;
    assert_eq!(
        GradientBoosting64::import_from(&bytes, below).unwrap_err(),
        GradientBoostingError::EncodedCapExceeded {
            bytes: 73,
            limit: 72,
        }
    );

    let mut estimate = limits();
    estimate.max_encoded_bytes = 85;
    GradientBoosting64::import_from(&bytes, estimate).unwrap();
}

#[test]
fn a_round_trip_is_bitwise() {
    let model = fit64(2);
    let bytes = model.export_to().unwrap();
    let restored = GradientBoosting64::import_from(&bytes, limits()).unwrap();
    assert_a_serving_bits(&model, &restored);
}

#[test]
fn gb_artifact_roundtrip_after_raised_limits() {
    let model = fit64(2);
    let probes = [Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])];
    let before: Vec<f64> = probes
        .iter()
        .map(|probe| model.predict(probe).unwrap())
        .collect();
    let bytes = model.export_to().unwrap();
    let hard = GradientBoostingArtifactLimits {
        max_total_nodes: MAX_TOTAL_NODES,
        max_retained_bytes: MAX_RETAINED_BYTES,
        max_decoder_scratch_bytes: MAX_DECODER_SCRATCH_BYTES,
        ..limits()
    };
    let restored = GradientBoosting64::import_from(&bytes, hard).unwrap();
    let after: Vec<f64> = probes
        .iter()
        .map(|probe| restored.predict(probe).unwrap())
        .collect();
    assert_eq!(
        before, after,
        "hard-cap round trip must preserve predictions"
    );
    assert_a_serving_bits(&model, &restored);
}

#[test]
fn b_round_trip_is_bitwise_and_writes_profile_b() {
    let model = fit64(2).to_serving_f32().unwrap();
    let bytes = model.export_to().unwrap();
    assert_eq!(bytes[6], 1);
    let restored = GradientBoosting::import_from(&bytes, ServingProfile::B, limits()).unwrap();
    assert_f32_serving_bits(&model, &restored);
}

#[test]
fn c_round_trip_is_bitwise_and_writes_profile_c() {
    let model = fit32(2);
    let bytes = model.export_to().unwrap();
    assert_eq!(bytes[6], 2);
    let restored = GradientBoosting::import_from(&bytes, ServingProfile::C, limits()).unwrap();
    assert_f32_serving_bits(&model, &restored);
}

#[test]
fn b_and_c_identity_is_restored_from_the_stored_profile_and_bits() {
    let boundary = 2.0_f32.powi(40);
    let b_bytes = artifact_f32(
        1,
        boundary,
        1,
        16,
        &[vec![Node32::Leaf { value: boundary }]],
    );
    let b = GradientBoosting::import_from(&b_bytes, ServingProfile::B, limits()).unwrap();
    assert_eq!(b.max_predictions(), 16);
    assert_eq!(
        b.predict(&Vector::from_slice(&[0.0])).unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::Prediction,
            round: 0,
            value: 2.0_f64.powi(41),
        }
    );

    let c_bytes = artifact_f32(
        2,
        boundary,
        1,
        16,
        &[vec![Node32::Leaf { value: boundary }]],
    );
    let c = GradientBoosting::import_from(&c_bytes, ServingProfile::C, limits()).unwrap();
    assert_eq!(c.max_predictions(), 16);
    assert_eq!(
        c.predict(&Vector::from_slice(&[0.0])).unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::C,
            field: ServingField::Prediction,
            round: 0,
            value: 2.0_f64.powi(41),
        }
    );

    assert_eq!(
        GradientBoosting::import_from(&b_bytes, ServingProfile::C, limits()).unwrap_err(),
        GradientBoostingError::ArtifactProfileMismatch {
            expected: ServingProfile::C,
            found: 1,
        }
    );
}

#[test]
fn signed_zero_survives_a_and_b_c_round_trips() {
    let a_bytes = artifact_a(-0.0, 1, 16, &[vec![Node64::Leaf { value: -0.0 }]]);
    let a = GradientBoosting64::import_from(&a_bytes, limits()).unwrap();
    assert_eq!(a.initial_score().to_bits(), (-0.0_f64).to_bits());
    assert!(matches!(
        a.trees()[0].nodes()[0],
        DecisionTreeNode64::Leaf { value } if value.to_bits() == (-0.0_f64).to_bits()
    ));
    assert_eq!(
        a.predict(&Vector64::from_slice(&[0.0])).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    let reimported = GradientBoosting64::import_from(&a.export_to().unwrap(), limits()).unwrap();
    assert_eq!(
        a.initial_score().to_bits(),
        reimported.initial_score().to_bits()
    );

    for (profile, byte) in [(ServingProfile::B, 1), (ServingProfile::C, 2)] {
        let bytes = artifact_f32(byte, -0.0, 1, 16, &[vec![Node32::Leaf { value: -0.0 }]]);
        let model = GradientBoosting::import_from(&bytes, profile, limits()).unwrap();
        assert_eq!(model.initial_score().to_bits(), (-0.0_f32).to_bits());
        assert_eq!(
            model
                .predict(&Vector::from_slice(&[0.0]))
                .unwrap()
                .to_bits(),
            (-0.0_f32).to_bits()
        );
        let again =
            GradientBoosting::import_from(&model.export_to().unwrap(), profile, limits()).unwrap();
        assert_eq!(
            model.initial_score().to_bits(),
            again.initial_score().to_bits()
        );
    }
}

#[test]
fn restore_envelopes_use_the_stored_profile_and_thresholds_are_exempt() {
    let high = 2.0_f32.powi(41);
    assert_eq!(
        GradientBoosting::import_from(
            &artifact_f32(1, high, 1, 16, &[vec![Node32::Leaf { value: 0.0 }]]),
            ServingProfile::B,
            limits(),
        )
        .unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::InitialScore,
            round: 0,
            value: 2.0_f64.powi(41),
        }
    );
    assert_eq!(
        GradientBoosting::import_from(
            &artifact_f32(1, 0.0, 1, 16, &[vec![Node32::Leaf { value: high }]]),
            ServingProfile::B,
            limits(),
        )
        .unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::Leaf,
            round: 0,
            value: 2.0_f64.powi(41),
        }
    );
    assert_eq!(
        GradientBoosting64::import_from(
            &artifact_a(
                2.0_f64.powi(401),
                1,
                16,
                &[vec![Node64::Leaf { value: 0.0 }]]
            ),
            limits(),
        )
        .unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::A,
            field: ServingField::InitialScore,
            round: 0,
            value: 2.0_f64.powi(401),
        }
    );

    let bytes = artifact_f32(
        1,
        0.0,
        1,
        16,
        &[vec![
            Node32::Split {
                feature: 0,
                threshold: high,
                left: 1,
                right: 2,
            },
            Node32::Leaf { value: 0.0 },
            Node32::Leaf { value: 1.0 },
        ]],
    );
    let model = GradientBoosting::import_from(&bytes, ServingProfile::B, limits()).unwrap();
    assert!(matches!(
        model.trees()[0].nodes()[0],
        DecisionTreeNode::Split { threshold, .. } if threshold.to_bits() == high.to_bits()
    ));
    assert_eq!(model.predict(&Vector::from_slice(&[0.0])).unwrap(), 0.0_f32);

    for (field, bytes) in [
        (
            ArtifactField::InitialScore,
            artifact_f32(1, f32::NAN, 1, 16, &[vec![Node32::Leaf { value: 0.0 }]]),
        ),
        (
            ArtifactField::Leaf,
            artifact_f32(1, 0.0, 1, 16, &[vec![Node32::Leaf { value: f32::NAN }]]),
        ),
        (
            ArtifactField::Threshold,
            artifact_f32(
                1,
                0.0,
                1,
                16,
                &[vec![
                    Node32::Split {
                        feature: 0,
                        threshold: f32::INFINITY,
                        left: 1,
                        right: 2,
                    },
                    Node32::Leaf { value: 0.0 },
                    Node32::Leaf { value: 0.0 },
                ]],
            ),
        ),
    ] {
        assert!(matches!(
            GradientBoosting::import_from(&bytes, ServingProfile::B, limits()).unwrap_err(),
            GradientBoostingError::ArtifactNonFinite { field: actual, .. } if actual == field
        ));
    }
}

#[test]
fn out_of_range_child_is_typed_at_the_restore_boundary() {
    let bytes = artifact_a(
        0.0,
        1,
        16,
        &[vec![
            Node64::Split {
                feature: 0,
                threshold: 0.0,
                left: 1,
                right: 9,
            },
            Node64::Leaf { value: 0.0 },
            Node64::Leaf { value: 1.0 },
        ]],
    );
    assert_eq!(
        GradientBoosting64::import_from(&bytes, limits()).unwrap_err(),
        GradientBoostingError::TreeTopology(DecisionTreeError::ChildOutOfRange {
            node: 0,
            child: 9,
            len: 3,
        })
    );

    let non_preorder = artifact_a(
        0.0,
        1,
        16,
        &[vec![
            Node64::Split {
                feature: 0,
                threshold: 0.0,
                left: 2,
                right: 1,
            },
            Node64::Leaf { value: 0.0 },
            Node64::Leaf { value: 1.0 },
        ]],
    );
    assert_eq!(
        GradientBoosting64::import_from(&non_preorder, limits()).unwrap_err(),
        GradientBoostingError::TreeTopology(DecisionTreeError::MalformedTraversal)
    );
}

#[test]
fn corrupt_headers_and_nodes_are_typed() {
    let bytes = root_leaf_a().export_to().unwrap();

    let mut magic = bytes.clone();
    magic[0] ^= 1;
    assert_eq!(
        GradientBoosting64::import_from(&magic, limits()).unwrap_err(),
        GradientBoostingError::InvalidArtifactMagic
    );

    let mut version = bytes.clone();
    version[4..6].copy_from_slice(&2_u16.to_le_bytes());
    assert_eq!(
        GradientBoosting64::import_from(&version, limits()).unwrap_err(),
        GradientBoostingError::UnsupportedVersion {
            found: 2,
            supported: 1,
        }
    );

    let mut profile = bytes.clone();
    profile[6] = 2;
    assert_eq!(
        GradientBoosting64::import_from(&profile, limits()).unwrap_err(),
        GradientBoostingError::ArtifactProfileMismatch {
            expected: ServingProfile::A,
            found: 2,
        }
    );

    let mut flags = bytes.clone();
    flags[7] = 1;
    assert_eq!(
        GradientBoosting64::import_from(&flags, limits()).unwrap_err(),
        GradientBoostingError::ArtifactFlags { flags: 1 }
    );

    let mut dimension = bytes.clone();
    dimension[8..12].copy_from_slice(&0_u32.to_le_bytes());
    assert!(matches!(
        GradientBoosting64::import_from(&dimension, limits()).unwrap_err(),
        GradientBoostingError::ArtifactCount {
            field: "feature_dimension",
            value: 0,
            ..
        }
    ));

    let mut rounds = bytes.clone();
    rounds[12..16].copy_from_slice(&0_u32.to_le_bytes());
    assert!(matches!(
        GradientBoosting64::import_from(&rounds, limits()).unwrap_err(),
        GradientBoostingError::ArtifactCount {
            field: "rounds",
            value: 0,
            ..
        }
    ));

    let mut cap = bytes.clone();
    cap[16..20].copy_from_slice(&0_u32.to_le_bytes());
    assert!(matches!(
        GradientBoosting64::import_from(&cap, limits()).unwrap_err(),
        GradientBoostingError::ArtifactCount {
            field: "max_predictions",
            value: 0,
            ..
        }
    ));

    let mut tag = bytes.clone();
    tag[32] = 9;
    assert_eq!(
        GradientBoosting64::import_from(&tag, limits()).unwrap_err(),
        GradientBoostingError::ArtifactNodeTag {
            round: 0,
            node: 0,
            tag: 9,
        }
    );

    assert_eq!(
        GradientBoosting64::import_from(&bytes[..20], limits()).unwrap_err(),
        GradientBoostingError::ArtifactTruncated {
            needed: 32,
            available: 20,
        }
    );
    assert!(matches!(
        GradientBoosting64::import_from(&bytes[..64], limits()).unwrap_err(),
        GradientBoostingError::ArtifactTruncated { .. }
    ));
}

#[test]
fn trailing_bytes_and_checksum_mismatch_are_typed() {
    let mut body = body_a(0.0, 1, 16, &[vec![Node64::Leaf { value: 0.0 }]]);
    body.push(0xAA);
    assert_eq!(
        GradientBoosting64::import_from(&finish(body), limits()).unwrap_err(),
        GradientBoostingError::TrailingBytes { count: 1 }
    );

    let mut bytes = root_leaf_a().export_to().unwrap();
    bytes[33] ^= 1;
    assert_eq!(
        GradientBoosting64::import_from(&bytes, limits()).unwrap_err(),
        GradientBoostingError::ChecksumMismatch
    );
}

#[test]
fn encoded_retained_scratch_and_node_caps_are_independent() {
    let bytes = fit64(2).export_to().unwrap();
    let model = GradientBoosting64::import_from(&bytes, limits()).unwrap();
    let retained = model.retained_bytes();

    let mut encoded = limits();
    encoded.max_encoded_bytes = bytes.len() - 1;
    assert_eq!(
        GradientBoosting64::import_from(&bytes, encoded).unwrap_err(),
        GradientBoostingError::EncodedCapExceeded {
            bytes: bytes.len(),
            limit: bytes.len() - 1,
        }
    );

    let mut exact = limits();
    exact.max_retained_bytes = retained;
    GradientBoosting64::import_from(&bytes, exact).unwrap();
    let mut below = limits();
    below.max_retained_bytes = retained - 1;
    assert!(matches!(
        GradientBoosting64::import_from(&bytes, below).unwrap_err(),
        GradientBoostingError::RetainedCapExceeded { limit, .. } if limit == retained - 1
    ));

    let mut scratch = limits();
    scratch.max_decoder_scratch_bytes = 1;
    assert!(matches!(
        GradientBoosting64::import_from(&bytes, scratch).unwrap_err(),
        GradientBoostingError::DecoderScratchExceeded { limit: 1, .. }
    ));

    let small = artifact_a(
        0.0,
        1,
        16,
        &[vec![
            Node64::Split {
                feature: 0,
                threshold: 0.0,
                left: 1,
                right: 2,
            },
            Node64::Leaf { value: 0.0 },
            Node64::Leaf { value: 1.0 },
        ]],
    );
    let mut nodes = limits();
    nodes.max_total_nodes = 1;
    assert_eq!(
        GradientBoosting64::import_from(&small, nodes).unwrap_err(),
        GradientBoostingError::ArtifactCount {
            field: "node_count",
            value: 3,
            limit: 1,
        }
    );
}

#[test]
fn gb_artifact_import_node_cap() {
    let small = artifact_a(
        0.0,
        1,
        16,
        &[vec![
            Node64::Split {
                feature: 0,
                threshold: 0.0,
                left: 1,
                right: 2,
            },
            Node64::Leaf { value: 0.0 },
            Node64::Leaf { value: 1.0 },
        ]],
    );
    let mut caps = limits();
    caps.max_total_nodes = 1;
    assert_eq!(
        GradientBoosting64::import_from(&small, caps).unwrap_err(),
        GradientBoostingError::ArtifactCount {
            field: "node_count",
            value: 3,
            limit: 1,
        }
    );
}

#[test]
fn gb_artifact_import_encoded_cap() {
    let bytes = fit64(2).export_to().unwrap();
    let mut caps = limits();
    caps.max_encoded_bytes = bytes.len() - 1;
    assert_eq!(
        GradientBoosting64::import_from(&bytes, caps).unwrap_err(),
        GradientBoostingError::EncodedCapExceeded {
            bytes: bytes.len(),
            limit: bytes.len() - 1,
        }
    );
}

#[test]
fn gb_artifact_import_retained_cap() {
    let bytes = fit64(2).export_to().unwrap();
    let retained = GradientBoosting64::import_from(&bytes, limits())
        .unwrap()
        .retained_bytes();
    let mut caps = limits();
    caps.max_retained_bytes = retained - 1;
    assert!(matches!(
        GradientBoosting64::import_from(&bytes, caps).unwrap_err(),
        GradientBoostingError::RetainedCapExceeded { limit, .. } if limit == retained - 1
    ));
}

#[test]
fn gb_artifact_import_decoder_scratch_cap() {
    let bytes = fit64(2).export_to().unwrap();
    let mut caps = limits();
    caps.max_decoder_scratch_bytes = 1;
    assert!(matches!(
        GradientBoosting64::import_from(&bytes, caps).unwrap_err(),
        GradientBoostingError::DecoderScratchExceeded { limit: 1, .. }
    ));
}

#[test]
fn gb_artifact_decoder_scratch_hard_cap() {
    let caps = GradientBoostingArtifactLimits {
        max_decoder_scratch_bytes: MAX_DECODER_SCRATCH_BYTES + 1,
        ..limits()
    };
    assert_eq!(
        caps.validate().unwrap_err(),
        GradientBoostingError::InvalidSpec {
            field: "limits.max_decoder_scratch_bytes",
        }
    );
}

#[test]
fn failed_restore_returns_no_candidate_and_preserves_the_active_model() {
    let active = fit64(2);
    let before: Vec<u64> = features64()
        .iter()
        .map(|row| active.predict(row).unwrap().to_bits())
        .collect();

    let bytes = root_leaf_a().export_to().unwrap();
    assert!(GradientBoosting64::import_from(&bytes[..72], limits()).is_err());

    let after: Vec<u64> = features64()
        .iter()
        .map(|row| active.predict(row).unwrap().to_bits())
        .collect();
    assert_eq!(before, after);
}

#[test]
fn profile_mismatch_and_invalid_expected_profile_are_typed() {
    let a_bytes = root_leaf_a().export_to().unwrap();
    assert_eq!(
        GradientBoosting::import_from(&a_bytes, ServingProfile::B, limits()).unwrap_err(),
        GradientBoostingError::ArtifactProfileMismatch {
            expected: ServingProfile::B,
            found: 0,
        }
    );

    let c_bytes = fit32(1).export_to().unwrap();
    assert_eq!(
        GradientBoosting::import_from(&c_bytes, ServingProfile::B, limits()).unwrap_err(),
        GradientBoostingError::ArtifactProfileMismatch {
            expected: ServingProfile::B,
            found: 2,
        }
    );
    assert_eq!(
        GradientBoosting64::import_from(&c_bytes, limits()).unwrap_err(),
        GradientBoostingError::ArtifactProfileMismatch {
            expected: ServingProfile::A,
            found: 2,
        }
    );
    assert_eq!(
        GradientBoosting::import_from(&c_bytes, ServingProfile::A, limits()).unwrap_err(),
        GradientBoostingError::ArtifactExpectedProfile {
            expected: ServingProfile::A,
        }
    );
}

#[test]
fn later_tree_malformed_topology_wins_over_invalid_f0() {
    let bytes = artifact_a(
        2.0_f64.powi(401),
        1,
        16,
        &[
            vec![Node64::Leaf { value: 0.0 }],
            vec![
                Node64::Split {
                    feature: 0,
                    threshold: 0.0,
                    left: 1,
                    right: 9,
                },
                Node64::Leaf { value: 0.0 },
                Node64::Leaf { value: 1.0 },
            ],
        ],
    );
    assert_eq!(
        GradientBoosting64::import_from(&bytes, limits()).unwrap_err(),
        GradientBoostingError::TreeTopology(DecisionTreeError::ChildOutOfRange {
            node: 0,
            child: 9,
            len: 3,
        })
    );
}

#[test]
fn invalid_f0_wins_over_invalid_leaf_and_threshold_on_valid_topology() {
    let high = 2.0_f32.powi(41);
    let bytes = artifact_f32(
        1,
        high,
        1,
        16,
        &[vec![
            Node32::Split {
                feature: 0,
                threshold: f32::INFINITY,
                left: 1,
                right: 2,
            },
            Node32::Leaf { value: high },
            Node32::Leaf { value: 0.0 },
        ]],
    );
    assert_eq!(
        GradientBoosting::import_from(&bytes, ServingProfile::B, limits()).unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::InitialScore,
            round: 0,
            value: 2.0_f64.powi(41),
        }
    );
}

#[test]
fn later_round_delta_wins_over_earlier_invalid_threshold() {
    let high = 2.0_f32.powi(41);
    let bytes = artifact_f32(
        1,
        0.0,
        1,
        16,
        &[
            vec![
                Node32::Split {
                    feature: 0,
                    threshold: f32::INFINITY,
                    left: 1,
                    right: 2,
                },
                Node32::Leaf { value: 0.0 },
                Node32::Leaf { value: 1.0 },
            ],
            vec![
                Node32::Split {
                    feature: 0,
                    threshold: 0.5,
                    left: 1,
                    right: 2,
                },
                Node32::Leaf { value: 0.0 },
                Node32::Leaf { value: high },
            ],
        ],
    );
    assert_eq!(
        GradientBoosting::import_from(&bytes, ServingProfile::B, limits()).unwrap_err(),
        GradientBoostingError::ServingEnvelopeExceeded {
            profile: ServingProfile::B,
            field: ServingField::Leaf,
            round: 1,
            value: 2.0_f64.powi(41),
        }
    );
}
