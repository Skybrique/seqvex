//! Internal regression characterization for gradient boosting (P0 / IP-01 / CG01).
//!
//! Frozen expectations captured from the approved B1 baseline:
//! - commit `f1d3dc730e75d358f04fa930fb0ba34a97f746aa`
//! - tree `9c3d3b6f2ef412e47cf9d21695a7e5a4bb3929d9`
//! - toolchain `rustc 1.97.1 (8bab26f4f 2026-07-14)`, target `x86_64-unknown-linux-gnu`
//!
//! Fixtures F64_PRIMARY (`[[0,0],[0,1],[1,0],[1,1]]`, targets
//! `[0,1,2,4]`, spec `(2,2,4,1,1.0,0.0,0.5)`), F32_PRIMARY (same values in
//! strict `f32`) and F64_NEG_ZERO (`[[0],[1]]`, targets `[-0.0,-0.0]`, spec
//! `(1,1,2,1,0.0,0.0,0.5)`). Historical, unreproduced fixture metadata
//! reported before correction: `f6427249…` (F64), `116475f5…` (F32) and
//! `71ad3be5…` (NEG_ZERO). Those hashes are superseded by the documented
//! replacement encoding `gb-bc-fixture-v2` in `fixture_identities_are_reproducible_v2`
//! and the public characterization file; the replacement does not claim to
//! reproduce the historical encoding.
//!
//! In-memory sizes and retained-byte expectations below freeze the recorded
//! `x86_64-unknown-linux-gnu` target's pointer width, `usize`, alignment, Rust
//! enum representation and capacity contract. They are not asserted to be
//! layout-independent. SXGB encoded lengths and digests are fixed-width
//! little-endian wire-format identities independent of Rust memory layout.
//!
//! All expected values are frozen constants. They are not derived through the
//! production work/memory helpers under test.

use sha2::{Digest, Sha256};

use crate::foundation::numerical::{Vector, Vector64};
use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};
use crate::models::trees::gradient_boosting::admission;
use crate::models::trees::gradient_boosting::build::{self, BuildWorkspace, NodeTrace};
use crate::models::trees::gradient_boosting::error::GradientBoostingError;
use crate::models::trees::gradient_boosting::fit::{
    FitReport, GradientBoosting, GradientBoosting64, RoundWinner, fit_impl, fit_with_observer_f64,
    fit_with_report_f32, fit_with_report_f64, fit_with_trace_f32, fit_with_trace_f64,
};
use crate::models::trees::gradient_boosting::memory;
use crate::models::trees::gradient_boosting::scoring::{gain_term, leaf_delta, split_gain};
use crate::models::trees::gradient_boosting::spec::{
    GradientBoostingSpec32, GradientBoostingSpec64,
};
use crate::models::trees::gradient_boosting::work::{self, WorkLedger};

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

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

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

fn f64_features() -> Vec<Vector64> {
    vec![
        Vector64::from_slice(&[0.0, 0.0]),
        Vector64::from_slice(&[0.0, 1.0]),
        Vector64::from_slice(&[1.0, 0.0]),
        Vector64::from_slice(&[1.0, 1.0]),
    ]
}

fn f64_spec(rounds: usize) -> GradientBoostingSpec64 {
    GradientBoostingSpec64::new(rounds, 2, 4, 1, 1.0, 0.0, 0.5)
}

fn f32_features() -> Vec<Vector> {
    vec![
        Vector::from_slice(&[0.0_f32, 0.0]),
        Vector::from_slice(&[0.0_f32, 1.0]),
        Vector::from_slice(&[1.0_f32, 0.0]),
        Vector::from_slice(&[1.0_f32, 1.0]),
    ]
}

fn f32_spec(rounds: usize) -> GradientBoostingSpec32 {
    GradientBoostingSpec32::new(rounds, 2, 4, 1, 1.0, 0.0, 0.5)
}

fn f64_neg_zero_features() -> Vec<Vector64> {
    vec![Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])]
}

fn f64_neg_zero_spec() -> GradientBoostingSpec64 {
    GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.5)
}

/// Frozen expectation for one split candidate. Bit widths are carried as `u64`
/// so f64 and f32 expectations share one shape.
struct ExpectedCandidate {
    feature: usize,
    threshold_bits: u64,
    boundary: usize,
    left_rows: &'static [usize],
    right_rows: &'static [usize],
    gain_bits: u64,
}

fn candidate(
    feature: usize,
    threshold_bits: u64,
    boundary: usize,
    left_rows: &'static [usize],
    right_rows: &'static [usize],
    gain_bits: u64,
) -> ExpectedCandidate {
    ExpectedCandidate {
        feature,
        threshold_bits,
        boundary,
        left_rows,
        right_rows,
        gain_bits,
    }
}

#[derive(Clone, Copy)]
enum FrozenNode {
    Split {
        feature: usize,
        threshold_bits: u64,
        left: usize,
        right: usize,
    },
    Leaf {
        bits: u64,
    },
}

const F64_PRIMARY_TREE1: [FrozenNode; 5] = [
    FrozenNode::Split {
        feature: 0,
        threshold_bits: 0,
        left: 1,
        right: 2,
    },
    FrozenNode::Leaf {
        bits: 0xbfda_aaaa_aaaa_aaab,
    },
    FrozenNode::Split {
        feature: 1,
        threshold_bits: 0,
        left: 3,
        right: 4,
    },
    FrozenNode::Leaf {
        bits: 0x3fb0_0000_0000_0000,
    },
    FrozenNode::Leaf {
        bits: 0x3fe2_0000_0000_0000,
    },
];

const F64_PRIMARY_TREE2: [FrozenNode; 7] = [
    FrozenNode::Split {
        feature: 0,
        threshold_bits: 0,
        left: 1,
        right: 4,
    },
    FrozenNode::Split {
        feature: 1,
        threshold_bits: 0,
        left: 2,
        right: 3,
    },
    FrozenNode::Leaf {
        bits: 0xbfd5_5555_5555_5555,
    },
    FrozenNode::Leaf {
        bits: 0xbfb5_5555_5555_5554,
    },
    FrozenNode::Split {
        feature: 1,
        threshold_bits: 0,
        left: 5,
        right: 6,
    },
    FrozenNode::Leaf {
        bits: 0x3fa8_0000_0000_0000,
    },
    FrozenNode::Leaf {
        bits: 0x3fdb_0000_0000_0000,
    },
];

const F32_PRIMARY_TREE1: [FrozenNode; 5] = [
    FrozenNode::Split {
        feature: 0,
        threshold_bits: 0,
        left: 1,
        right: 2,
    },
    FrozenNode::Leaf { bits: 0xbed5_5555 },
    FrozenNode::Split {
        feature: 1,
        threshold_bits: 0,
        left: 3,
        right: 4,
    },
    FrozenNode::Leaf { bits: 0x3d80_0000 },
    FrozenNode::Leaf { bits: 0x3f10_0000 },
];

const F32_PRIMARY_TREE2: [FrozenNode; 7] = [
    FrozenNode::Split {
        feature: 0,
        threshold_bits: 0,
        left: 1,
        right: 4,
    },
    FrozenNode::Split {
        feature: 1,
        threshold_bits: 0,
        left: 2,
        right: 3,
    },
    FrozenNode::Leaf { bits: 0xbeaa_aaab },
    FrozenNode::Leaf { bits: 0xbdaa_aaac },
    FrozenNode::Split {
        feature: 1,
        threshold_bits: 0,
        left: 5,
        right: 6,
    },
    FrozenNode::Leaf { bits: 0x3d40_0000 },
    FrozenNode::Leaf { bits: 0x3ed8_0000 },
];

fn assert_tree64(tree: &DecisionTree64, expected: &[FrozenNode], label: &str) {
    assert_eq!(tree.nodes().len(), expected.len(), "{label} node count");
    for (index, (node, expected_node)) in tree.nodes().iter().zip(expected).enumerate() {
        match (node, expected_node) {
            (
                DecisionTreeNode64::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                },
                FrozenNode::Split {
                    feature,
                    threshold_bits,
                    left: expected_left,
                    right: expected_right,
                },
            ) => {
                assert_eq!(
                    *feature_index, *feature,
                    "{label} node {index} feature index"
                );
                assert_eq!(
                    threshold.to_bits(),
                    *threshold_bits,
                    "{label} node {index} threshold bits"
                );
                assert_eq!(*left, *expected_left, "{label} node {index} left child");
                assert_eq!(*right, *expected_right, "{label} node {index} right child");
            }
            (DecisionTreeNode64::Leaf { value }, FrozenNode::Leaf { bits }) => {
                assert_eq!(value.to_bits(), *bits, "{label} node {index} leaf bits");
            }
            _ => panic!("{label} node {index} variant mismatch"),
        }
    }
}

fn assert_tree32(tree: &DecisionTree, expected: &[FrozenNode], label: &str) {
    assert_eq!(tree.nodes().len(), expected.len(), "{label} node count");
    for (index, (node, expected_node)) in tree.nodes().iter().zip(expected).enumerate() {
        match (node, expected_node) {
            (
                DecisionTreeNode::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                },
                FrozenNode::Split {
                    feature,
                    threshold_bits,
                    left: expected_left,
                    right: expected_right,
                },
            ) => {
                assert_eq!(
                    *feature_index, *feature,
                    "{label} node {index} feature index"
                );
                assert_eq!(
                    u64::from(threshold.to_bits()),
                    *threshold_bits,
                    "{label} node {index} threshold bits"
                );
                assert_eq!(*left, *expected_left, "{label} node {index} left child");
                assert_eq!(*right, *expected_right, "{label} node {index} right child");
            }
            (DecisionTreeNode::Leaf { value }, FrozenNode::Leaf { bits }) => {
                assert_eq!(
                    u64::from(value.to_bits()),
                    *bits,
                    "{label} node {index} leaf bits"
                );
            }
            _ => panic!("{label} node {index} variant mismatch"),
        }
    }
}

fn assert_primary_f64_predictions(model: &GradientBoosting64, label: &str) {
    let features = f64_features();
    let expected = [
        0x3ff0_0000_0000_0000,
        0x3ff4_0000_0000_0000,
        0x3ffd_c000_0000_0000,
        0x4005_e000_0000_0000,
    ];
    for (index, (row, expected_bits)) in features.iter().zip(expected).enumerate() {
        assert_eq!(
            model
                .predict(row)
                .expect("F64_PRIMARY prediction")
                .to_bits(),
            expected_bits,
            "{label} row {index} prediction bits"
        );
    }
    let probes = [
        ([0.5_f64, 0.5], 0x4005_e000_0000_0000),
        ([0.0_f64, 0.5], 0x3ff4_0000_0000_0000),
        ([2.0_f64, -1.0], 0x3ffd_c000_0000_0000),
    ];
    for (index, (values, expected_bits)) in probes.into_iter().enumerate() {
        let row = Vector64::from_slice(&values);
        assert_eq!(
            model
                .predict(&row)
                .expect("F64_PRIMARY probe prediction")
                .to_bits(),
            expected_bits,
            "{label} probe {index} prediction bits"
        );
    }
}

fn assert_primary_f32_predictions(model: &GradientBoosting, label: &str) {
    let features = f32_features();
    let expected = [0x3f80_0000, 0x3fa0_0000, 0x3fee_0000, 0x402f_0000];
    for (index, (row, expected_bits)) in features.iter().zip(expected).enumerate() {
        assert_eq!(
            model
                .predict(row)
                .expect("F32_PRIMARY prediction")
                .to_bits(),
            expected_bits,
            "{label} row {index} prediction bits"
        );
    }
    let probes = [
        ([0.5_f32, 0.5], 0x402f_0000),
        ([0.0_f32, 0.5], 0x3fa0_0000),
        ([2.0_f32, -1.0], 0x3fee_0000),
    ];
    for (index, (values, expected_bits)) in probes.into_iter().enumerate() {
        let row = Vector::from_slice(&values);
        assert_eq!(
            model
                .predict(&row)
                .expect("F32_PRIMARY probe prediction")
                .to_bits(),
            expected_bits,
            "{label} probe {index} prediction bits"
        );
    }
}

fn assert_primary_f64_model(model: &GradientBoosting64, label: &str) {
    assert_eq!(model.feature_dimension(), 2, "{label} feature dimension");
    assert_eq!(
        model.initial_score().to_bits(),
        0x3ffc_0000_0000_0000,
        "{label} initial score bits"
    );
    assert_eq!(model.rounds(), 2, "{label} rounds");
    assert_eq!(model.max_predictions(), 65_536, "{label} max predictions");
    assert_eq!(model.retained_bytes(), 600, "{label} retained bytes");
    let trees = model.trees();
    assert_eq!(trees.len(), 2, "{label} tree count");
    assert_eq!(trees[0].feature_dimension(), 2, "{label} tree 1 dimension");
    assert_eq!(trees[1].feature_dimension(), 2, "{label} tree 2 dimension");
    assert_tree64(&trees[0], &F64_PRIMARY_TREE1, "F64_PRIMARY tree 1");
    assert_tree64(&trees[1], &F64_PRIMARY_TREE2, "F64_PRIMARY tree 2");
    assert_primary_f64_predictions(model, label);
    let bytes = model.export_to().expect("F64_PRIMARY export");
    assert_eq!(bytes.len(), 236, "{label} Profile A artifact length");
    assert_eq!(
        sha256_hex(&bytes),
        "69b526fb6b8e93bf283530ee04a3b7eb6687835bcab527e0fa518cb3f6c27cd8",
        "{label} Profile A artifact SHA-256"
    );
}

fn assert_primary_f32_model(model: &GradientBoosting, label: &str) {
    assert_eq!(model.feature_dimension(), 2, "{label} feature dimension");
    assert_eq!(
        model.initial_score().to_bits(),
        0x3fe0_0000,
        "{label} initial score bits"
    );
    assert_eq!(model.rounds(), 2, "{label} rounds");
    assert_eq!(model.max_predictions(), 65_536, "{label} max predictions");
    assert_eq!(model.retained_bytes(), 504, "{label} retained bytes");
    let trees = model.trees();
    assert_eq!(trees.len(), 2, "{label} tree count");
    assert_eq!(trees[0].feature_dimension(), 2, "{label} tree 1 dimension");
    assert_eq!(trees[1].feature_dimension(), 2, "{label} tree 2 dimension");
    assert_tree32(&trees[0], &F32_PRIMARY_TREE1, "F32_PRIMARY tree 1");
    assert_tree32(&trees[1], &F32_PRIMARY_TREE2, "F32_PRIMARY tree 2");
    assert_primary_f32_predictions(model, label);
    let bytes = model.export_to().expect("F32_PRIMARY export");
    assert_eq!(bytes.len(), 184, "{label} Profile C artifact length");
    assert_eq!(
        sha256_hex(&bytes),
        "ba0745545559a4014aa7cbf96e85c0fe98c63d65a9c64b73f40b5d89cb5402c2",
        "{label} Profile C artifact SHA-256"
    );
}

fn assert_primary_f64_report(report: &FitReport) {
    assert_eq!(report.charged_work, 629);
    assert_eq!(report.row_visits, 68);
    assert_eq!(report.work_budget, 1_073_741_824);
    assert_eq!(report.rounds, 2);
    assert_eq!(report.nodes, 12);
    assert_eq!(report.leaves, 7);
    assert_eq!(report.retained_bytes, 600);
    assert_eq!(report.actual_candidates, 8);
    assert_eq!(report.actual_candidate_work, 128);
    assert_eq!(report.scheduled_candidates, 320);
    assert_eq!(report.scheduled_candidate_evaluations, 20);
    assert_eq!(report.actual_admission_sort, 7);
    assert_eq!(report.scheduled_admission_sort, 24);
    assert_eq!(report.actual_node_sort, 26);
    assert_eq!(report.scheduled_node_sort, 48);
    assert_eq!(report.actual_flatten_visits, 24);
    assert_eq!(report.scheduled_flatten_visits, 24);
    assert_eq!(report.round_winners.len(), 2);
    let winner = |index: usize| -> &RoundWinner {
        report.round_winners[index]
            .as_ref()
            .expect("round winner present")
    };
    let w1 = winner(0);
    assert_eq!(w1.round, 1);
    assert_eq!(w1.feature, 0);
    assert_eq!(w1.threshold.to_bits(), 0);
    assert_eq!(w1.gain.to_bits(), 0x4000_aaaa_aaaa_aaab);
    let w2 = winner(1);
    assert_eq!(w2.round, 2);
    assert_eq!(w2.feature, 0);
    assert_eq!(w2.threshold.to_bits(), 0);
    assert_eq!(w2.gain.to_bits(), 0x3ff0_b684_bda1_2f68);
}

fn assert_primary_f32_report(report: &FitReport) {
    assert_eq!(report.charged_work, 629);
    assert_eq!(report.row_visits, 68);
    assert_eq!(report.work_budget, 1_073_741_824);
    assert_eq!(report.rounds, 2);
    assert_eq!(report.nodes, 12);
    assert_eq!(report.leaves, 7);
    assert_eq!(report.retained_bytes, 504);
    assert_eq!(report.actual_candidates, 8);
    assert_eq!(report.actual_candidate_work, 128);
    assert_eq!(report.scheduled_candidates, 320);
    assert_eq!(report.scheduled_candidate_evaluations, 20);
    assert_eq!(report.actual_admission_sort, 7);
    assert_eq!(report.scheduled_admission_sort, 24);
    assert_eq!(report.actual_node_sort, 26);
    assert_eq!(report.scheduled_node_sort, 48);
    assert_eq!(report.actual_flatten_visits, 24);
    assert_eq!(report.scheduled_flatten_visits, 24);
    assert_eq!(report.round_winners.len(), 2);
    let w1 = report.round_winners[0].as_ref().expect("round 1 winner");
    assert_eq!(w1.round, 1);
    assert_eq!(w1.feature, 0);
    assert_eq!(w1.threshold.to_bits(), 0);
    assert_eq!(w1.gain.to_bits(), 0x4000_aaaa_a000_0000);
    let w2 = report.round_winners[1].as_ref().expect("round 2 winner");
    assert_eq!(w2.round, 2);
    assert_eq!(w2.feature, 0);
    assert_eq!(w2.threshold.to_bits(), 0);
    assert_eq!(w2.gain.to_bits(), 0x3ff0_b684_c000_0000);
}

fn assert_active_f64_model(active: &GradientBoosting64, label: &str) {
    assert_eq!(active.feature_dimension(), 2, "{label} feature dimension");
    assert_eq!(
        active.initial_score().to_bits(),
        0x3ffc_0000_0000_0000,
        "{label} initial score bits"
    );
    assert_eq!(active.rounds(), 1, "{label} rounds");
    assert_eq!(active.max_predictions(), 65_536, "{label} max predictions");
    assert_eq!(active.retained_bytes(), 288, "{label} retained bytes");
    let trees = active.trees();
    assert_eq!(trees.len(), 1, "{label} tree count");
    assert_eq!(trees[0].feature_dimension(), 2, "{label} tree dimension");
    assert_tree64(&trees[0], &F64_PRIMARY_TREE1, "active F64 tree");
    let rows = f64_features();
    let expected = [
        (rows[0].clone(), 0x3ff5_5555_5555_5555_u64),
        (rows[1].clone(), 0x3ff5_5555_5555_5555),
        (rows[2].clone(), 0x3ffd_0000_0000_0000),
        (rows[3].clone(), 0x4002_8000_0000_0000),
        (Vector64::from_slice(&[0.5, 0.5]), 0x4002_8000_0000_0000),
        (Vector64::from_slice(&[0.0, 0.5]), 0x3ff5_5555_5555_5555),
        (Vector64::from_slice(&[2.0, -1.0]), 0x3ffd_0000_0000_0000),
    ];
    for (index, (row, expected_bits)) in expected.into_iter().enumerate() {
        assert_eq!(
            active
                .predict(&row)
                .expect("active F64 model prediction")
                .to_bits(),
            expected_bits,
            "{label} prediction {index} bits"
        );
    }
}

fn assert_active_f32_model(active: &GradientBoosting, label: &str) {
    assert_eq!(active.feature_dimension(), 2, "{label} feature dimension");
    assert_eq!(
        active.initial_score().to_bits(),
        0x3fe0_0000,
        "{label} initial score bits"
    );
    assert_eq!(active.rounds(), 1, "{label} rounds");
    assert_eq!(active.max_predictions(), 65_536, "{label} max predictions");
    assert_eq!(active.retained_bytes(), 248, "{label} retained bytes");
    let trees = active.trees();
    assert_eq!(trees.len(), 1, "{label} tree count");
    assert_eq!(trees[0].feature_dimension(), 2, "{label} tree dimension");
    assert_tree32(&trees[0], &F32_PRIMARY_TREE1, "active F32 tree");
    let rows = f32_features();
    let expected = [
        (rows[0].clone(), 0x3faa_aaab_u32),
        (rows[1].clone(), 0x3faa_aaab),
        (rows[2].clone(), 0x3fe8_0000),
        (rows[3].clone(), 0x4014_0000),
        (Vector::from_slice(&[0.5_f32, 0.5]), 0x4014_0000),
        (Vector::from_slice(&[0.0_f32, 0.5]), 0x3faa_aaab),
        (Vector::from_slice(&[2.0_f32, -1.0]), 0x3fe8_0000),
    ];
    for (index, (row, expected_bits)) in expected.into_iter().enumerate() {
        assert_eq!(
            active
                .predict(&row)
                .expect("active F32 model prediction")
                .to_bits(),
            expected_bits,
            "{label} prediction {index} bits"
        );
    }
}

#[test]
fn fixture_identities_are_reproducible_v2() {
    let f64_bytes = encode_fixture_f64(
        "F64_PRIMARY",
        &f64_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f64_spec(2),
    );
    assert_eq!(f64_bytes.len(), 289);
    assert_eq!(
        sha256_hex(&f64_bytes),
        "e4989807bea19ca5b14117279642df3e89ec0edaff034a0fb3e772bdf8b43822"
    );
    let f32_bytes = encode_fixture_f32(
        "F32_PRIMARY",
        &f32_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f32_spec(2),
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
fn f64_primary_fit_report_is_frozen() {
    let (model, report) = fit_with_report_f64(
        &f64_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f64_spec(2),
    )
    .expect("F64_PRIMARY report");
    assert_primary_f64_model(&model, "F64_PRIMARY report fit");
    assert_primary_f64_report(&report);
}

#[test]
fn f32_primary_fit_report_is_frozen() {
    let (model, report) = fit_with_report_f32(
        &f32_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f32_spec(2),
    )
    .expect("F32_PRIMARY report");
    assert_primary_f32_model(&model, "F32_PRIMARY report fit");
    assert_primary_f32_report(&report);
}

fn assert_trace64(
    trace: &NodeTrace<f64>,
    round: usize,
    node: usize,
    rows: &[usize],
    grads: &[u64],
) {
    assert_eq!(trace.round, round, "trace round");
    assert_eq!(trace.node, node, "trace node");
    assert_eq!(trace.rows, rows, "trace rows at round {round} node {node}");
    let actual_grads: Vec<u64> = trace
        .gradients
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        actual_grads, grads,
        "trace gradient bits at round {round} node {node}"
    );
}

fn assert_candidate64(trace: &NodeTrace<f64>, index: usize, expected: &ExpectedCandidate) {
    let candidate = &trace.candidates[index];
    assert_eq!(candidate.feature, expected.feature, "candidate feature");
    assert_eq!(
        candidate.threshold.to_bits(),
        expected.threshold_bits,
        "candidate threshold bits"
    );
    assert_eq!(candidate.boundary, expected.boundary, "candidate boundary");
    assert_eq!(
        candidate.left_count,
        expected.left_rows.len(),
        "candidate left count"
    );
    assert_eq!(
        candidate.right_count,
        expected.right_rows.len(),
        "candidate right count"
    );
    assert_eq!(
        candidate.left_rows, expected.left_rows,
        "candidate left rows"
    );
    assert_eq!(
        candidate.right_rows, expected.right_rows,
        "candidate right rows"
    );
    assert_eq!(
        candidate.gain.to_bits(),
        expected.gain_bits,
        "candidate gain bits"
    );
}

fn assert_winner_membership64(trace: &NodeTrace<f64>) {
    if let Some((feature, threshold, gain)) = trace.winner {
        assert!(
            trace.candidates.iter().any(|candidate| {
                candidate.feature == feature
                    && candidate.threshold.to_bits() == threshold.to_bits()
                    && candidate.gain.to_bits() == gain.to_bits()
            }),
            "trace winner must identify a recorded candidate"
        );
    } else {
        assert!(
            trace
                .candidates
                .iter()
                .all(|candidate| candidate.gain <= 0.0),
            "an unselected trace may not contain a positive candidate"
        );
    }
}

#[test]
fn f64_primary_internal_traces_are_frozen() {
    let traces = fit_with_trace_f64(
        &f64_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f64_spec(2),
    )
    .expect("F64_PRIMARY trace")
    .2;
    assert_eq!(traces.len(), 6);

    // Round 1 root.
    assert_trace64(
        &traces[0],
        1,
        0,
        &[0, 1, 2, 3],
        &[
            0x3ffc_0000_0000_0000,
            0x3fe8_0000_0000_0000,
            0xbfd0_0000_0000_0000,
            0xc002_0000_0000_0000,
        ],
    );
    assert_eq!(traces[0].candidates.len(), 2);
    assert_candidate64(
        &traces[0],
        0,
        &candidate(0, 0, 2, &[0, 1], &[2, 3], 0x4000_aaaa_aaaa_aaab),
    );
    assert_candidate64(
        &traces[0],
        1,
        &candidate(1, 0, 2, &[0, 2], &[1, 3], 0x3fe8_0000_0000_0000),
    );
    let winner = traces[0].winner.expect("round 1 root winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (0, 0, 0x4000_aaaa_aaaa_aaab)
    );
    assert_winner_membership64(&traces[0]);

    // Round 1 left child: losing candidate, no winner.
    assert_trace64(
        &traces[1],
        1,
        1,
        &[0, 1],
        &[0x3ffc_0000_0000_0000, 0x3fe8_0000_0000_0000],
    );
    assert_eq!(traces[1].candidates.len(), 1);
    assert_candidate64(
        &traces[1],
        0,
        &candidate(1, 0, 1, &[0], &[1], 0xbfc1_5555_5555_5558),
    );
    assert!(traces[1].winner.is_none());
    assert_winner_membership64(&traces[1]);

    // Round 1 right child split.
    assert_trace64(
        &traces[2],
        1,
        2,
        &[2, 3],
        &[0xbfd0_0000_0000_0000, 0xc002_0000_0000_0000],
    );
    assert_eq!(traces[2].candidates.len(), 1);
    assert_candidate64(
        &traces[2],
        0,
        &candidate(1, 0, 1, &[2], &[3], 0x3fce_aaaa_aaaa_aaa8),
    );
    let winner = traces[2].winner.expect("round 1 right winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (1, 0, 0x3fce_aaaa_aaaa_aaa8)
    );
    assert_winner_membership64(&traces[2]);

    // Round 2 root reuses canonical source order.
    assert_trace64(
        &traces[3],
        2,
        0,
        &[0, 1, 2, 3],
        &[
            0x3ff5_5555_5555_5555,
            0x3fd5_5555_5555_5554,
            0xbfc8_0000_0000_0000,
            0xbffb_0000_0000_0000,
        ],
    );
    assert_eq!(traces[3].candidates.len(), 2);
    assert_candidate64(
        &traces[3],
        0,
        &candidate(0, 0, 2, &[0, 1], &[2, 3], 0x3ff0_b684_bda1_2f68),
    );
    assert_candidate64(
        &traces[3],
        1,
        &candidate(1, 0, 2, &[0, 2], &[1, 3], 0x3fe0_a4bd_a12f_684c),
    );
    let winner = traces[3].winner.expect("round 2 root winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (0, 0, 0x3ff0_b684_bda1_2f68)
    );
    assert_winner_membership64(&traces[3]);

    // Round 2 left child.
    assert_trace64(
        &traces[4],
        2,
        1,
        &[0, 1],
        &[0x3ff5_5555_5555_5555, 0x3fd5_5555_5555_5554],
    );
    assert_eq!(traces[4].candidates.len(), 1);
    assert_candidate64(
        &traces[4],
        0,
        &candidate(1, 0, 1, &[0], &[1], 0x3f82_f684_bda1_2fa0),
    );
    let winner = traces[4].winner.expect("round 2 left winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (1, 0, 0x3f82_f684_bda1_2fa0)
    );
    assert_winner_membership64(&traces[4]);

    // Round 2 right child.
    assert_trace64(
        &traces[5],
        2,
        2,
        &[2, 3],
        &[0xbfc8_0000_0000_0000, 0xbffb_0000_0000_0000],
    );
    assert_eq!(traces[5].candidates.len(), 1);
    assert_candidate64(
        &traces[5],
        0,
        &candidate(1, 0, 1, &[2], &[3], 0x3fc1_4000_0000_0000),
    );
    let winner = traces[5].winner.expect("round 2 right winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (1, 0, 0x3fc1_4000_0000_0000)
    );
    assert_winner_membership64(&traces[5]);
}

fn assert_trace32(
    trace: &NodeTrace<f32>,
    round: usize,
    node: usize,
    rows: &[usize],
    grads: &[u32],
) {
    assert_eq!(trace.round, round, "trace round");
    assert_eq!(trace.node, node, "trace node");
    assert_eq!(trace.rows, rows, "trace rows at round {round} node {node}");
    let actual_grads: Vec<u32> = trace
        .gradients
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        actual_grads, grads,
        "trace gradient bits at round {round} node {node}"
    );
}

fn assert_candidate32(trace: &NodeTrace<f32>, index: usize, expected: &ExpectedCandidate) {
    let candidate = &trace.candidates[index];
    assert_eq!(candidate.feature, expected.feature, "candidate feature");
    assert_eq!(
        u64::from(candidate.threshold.to_bits()),
        expected.threshold_bits,
        "candidate threshold bits"
    );
    assert_eq!(candidate.boundary, expected.boundary, "candidate boundary");
    assert_eq!(
        candidate.left_count,
        expected.left_rows.len(),
        "candidate left count"
    );
    assert_eq!(
        candidate.right_count,
        expected.right_rows.len(),
        "candidate right count"
    );
    assert_eq!(
        candidate.left_rows, expected.left_rows,
        "candidate left rows"
    );
    assert_eq!(
        candidate.right_rows, expected.right_rows,
        "candidate right rows"
    );
    assert_eq!(
        u64::from(candidate.gain.to_bits()),
        expected.gain_bits,
        "candidate gain bits"
    );
}

fn assert_winner_membership32(trace: &NodeTrace<f32>) {
    if let Some((feature, threshold, gain)) = trace.winner {
        assert!(
            trace.candidates.iter().any(|candidate| {
                candidate.feature == feature
                    && candidate.threshold.to_bits() == threshold.to_bits()
                    && candidate.gain.to_bits() == gain.to_bits()
            }),
            "trace winner must identify a recorded candidate"
        );
    } else {
        assert!(
            trace
                .candidates
                .iter()
                .all(|candidate| candidate.gain <= 0.0_f32),
            "an unselected trace may not contain a positive candidate"
        );
    }
}

#[test]
fn f32_primary_internal_traces_are_frozen() {
    let traces = fit_with_trace_f32(
        &f32_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f32_spec(2),
    )
    .expect("F32_PRIMARY trace")
    .2;
    assert_eq!(traces.len(), 6);

    assert_trace32(
        &traces[0],
        1,
        0,
        &[0, 1, 2, 3],
        &[0x3fe0_0000, 0x3f40_0000, 0xbe80_0000, 0xc010_0000],
    );
    assert_eq!(traces[0].candidates.len(), 2);
    assert_candidate32(
        &traces[0],
        0,
        &candidate(0, 0, 2, &[0, 1], &[2, 3], 0x4005_5555),
    );
    assert_candidate32(
        &traces[0],
        1,
        &candidate(1, 0, 2, &[0, 2], &[1, 3], 0x3f40_0000),
    );
    let winner = traces[0].winner.expect("f32 round 1 root winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (0, 0, 0x4005_5555)
    );
    assert_winner_membership32(&traces[0]);

    assert_trace32(&traces[1], 1, 1, &[0, 1], &[0x3fe0_0000, 0x3f40_0000]);
    assert_eq!(traces[1].candidates.len(), 1);
    assert_candidate32(&traces[1], 0, &candidate(1, 0, 1, &[0], &[1], 0xbe0a_aaa8));
    assert!(traces[1].winner.is_none());
    assert_winner_membership32(&traces[1]);

    assert_trace32(&traces[2], 1, 2, &[2, 3], &[0xbe80_0000, 0xc010_0000]);
    assert_eq!(traces[2].candidates.len(), 1);
    assert_candidate32(&traces[2], 0, &candidate(1, 0, 1, &[2], &[3], 0x3e75_5558));
    let winner = traces[2].winner.expect("f32 round 1 right winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (1, 0, 0x3e75_5558)
    );
    assert_winner_membership32(&traces[2]);

    assert_trace32(
        &traces[3],
        2,
        0,
        &[0, 1, 2, 3],
        &[0x3faa_aaab, 0x3eaa_aaac, 0xbe40_0000, 0xbfd8_0000],
    );
    assert_eq!(traces[3].candidates.len(), 2);
    assert_candidate32(
        &traces[3],
        0,
        &candidate(0, 0, 2, &[0, 1], &[2, 3], 0x3f85_b426),
    );
    assert_candidate32(
        &traces[3],
        1,
        &candidate(1, 0, 2, &[0, 2], &[1, 3], 0x3f05_25ed),
    );
    let winner = traces[3].winner.expect("f32 round 2 root winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (0, 0, 0x3f85_b426)
    );
    assert_winner_membership32(&traces[3]);

    assert_trace32(&traces[4], 2, 1, &[0, 1], &[0x3faa_aaab, 0x3eaa_aaac]);
    assert_eq!(traces[4].candidates.len(), 1);
    assert_candidate32(&traces[4], 0, &candidate(1, 0, 1, &[0], &[1], 0x3c17_b420));
    let winner = traces[4].winner.expect("f32 round 2 left winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (1, 0, 0x3c17_b420)
    );
    assert_winner_membership32(&traces[4]);

    assert_trace32(&traces[5], 2, 2, &[2, 3], &[0xbe40_0000, 0xbfd8_0000]);
    assert_eq!(traces[5].candidates.len(), 1);
    assert_candidate32(&traces[5], 0, &candidate(1, 0, 1, &[2], &[3], 0x3e0a_0000));
    let winner = traces[5].winner.expect("f32 round 2 right winner");
    assert_eq!(
        (winner.0, winner.1.to_bits(), winner.2.to_bits()),
        (1, 0, 0x3e0a_0000)
    );
    assert_winner_membership32(&traces[5]);
}

#[test]
fn memory_workspace_and_capacity_are_frozen() {
    assert_eq!(memory::admission_bytes(1), Some(24));
    assert_eq!(memory::admission_bytes(4), Some(96));
    assert_eq!(memory::fit_row_bytes::<f32>(1), Some(84));
    assert_eq!(memory::fit_row_bytes::<f64>(1), Some(112));
    assert_eq!(memory::fit_row_bytes::<f32>(4), Some(336));
    assert_eq!(memory::fit_row_bytes::<f64>(4), Some(448));

    for (leaves, bytes64, bytes32) in [(1usize, 169usize, 153usize), (2, 483, 435), (4, 1111, 999)]
    {
        assert_eq!(
            build::workspace_bytes::<f64>(leaves),
            Some(bytes64),
            "f64 workspace bytes at {leaves} leaves"
        );
        assert_eq!(
            build::workspace_bytes::<f32>(leaves),
            Some(bytes32),
            "f32 workspace bytes at {leaves} leaves"
        );
        let ws64 = BuildWorkspace::<f64>::new(leaves).expect("f64 workspace");
        let ws32 = BuildWorkspace::<f32>::new(leaves).expect("f32 workspace");
        assert_eq!(ws64.logical_bytes(), bytes64, "f64 logical bytes");
        assert_eq!(ws32.logical_bytes(), bytes32, "f32 logical bytes");
    }

    // Node capacity overflow is None, distinct from allocation failure.
    assert_eq!(build::workspace_bytes::<f64>(usize::MAX), None);

    // Logical workspace boundaries for F64_PRIMARY and F32_PRIMARY (max_leaves=4).
    // admission_bytes(4)=96; f64 fit_row_bytes(4)=448; f64 workspace_bytes(4)=1111;
    // max(96, 448 + 1111) = 1559. f32 fit_row_bytes(4)=336; f32 workspace_bytes(4)=999;
    // max(96, 336 + 999) = 1335. These are logical admission-accounting values for the
    // recorded x86_64-unknown-linux-gnu layout, not peak allocator or RSS measurements.
    for limit in [1559usize, 1560] {
        let mut spec = f64_spec(2);
        spec.limits.max_workspace_bytes = limit;
        let (model, report) =
            fit_with_report_f64(&f64_features(), &[0.0, 1.0, 2.0, 4.0], &[0, 1, 2, 3], &spec)
                .expect("f64 workspace cap at or above exact succeeds");
        assert_primary_f64_model(&model, "f64 workspace boundary success");
        assert_primary_f64_report(&report);
    }
    let mut spec64 = f64_spec(2);
    spec64.limits.max_workspace_bytes = 1558;
    let error = fit_with_report_f64(
        &f64_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &spec64,
    )
    .unwrap_err();
    assert_eq!(error.round, 0);
    assert_eq!(error.completed_rounds, 0);
    assert_eq!(error.cause, GradientBoostingError::Capacity { limit: 1558 });

    for limit in [1335usize, 1336] {
        let mut spec = f32_spec(2);
        spec.limits.max_workspace_bytes = limit;
        let (model, report) =
            fit_with_report_f32(&f32_features(), &[0.0, 1.0, 2.0, 4.0], &[0, 1, 2, 3], &spec)
                .expect("f32 workspace cap at or above exact succeeds");
        assert_primary_f32_model(&model, "f32 workspace boundary success");
        assert_primary_f32_report(&report);
    }
    let mut spec32 = f32_spec(2);
    spec32.limits.max_workspace_bytes = 1334;
    let error = fit_with_report_f32(
        &f32_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &spec32,
    )
    .unwrap_err();
    assert_eq!(error.round, 0);
    assert_eq!(error.completed_rounds, 0);
    assert_eq!(error.cause, GradientBoostingError::Capacity { limit: 1334 });
}

#[test]
fn work_charges_and_ledger_are_frozen() {
    assert_eq!(work::CANDIDATE_CHARGE, 16);
    assert_eq!(work::ceil_log2(1), 0);
    assert_eq!(work::ceil_log2(2), 1);
    assert_eq!(work::ceil_log2(4), 2);
    assert_eq!(work::ceil_log2(5), 3);
    assert_eq!(work::sort_charge(2), 2);
    assert_eq!(work::sort_charge(4), 8);
    assert_eq!(work::admission_sort_charge(1), 4);
    assert_eq!(work::admission_sort_charge(2), 8);
    assert_eq!(work::admission_sort_charge(4), 24);
    assert_eq!(work::static_charge(2, 2), Some(22));
    assert_eq!(work::static_charge(4, 2), Some(52));
    assert_eq!(work::search_reserve(2, 4), Some(140));
    assert_eq!(work::partition_charge(4), Some(12));
    assert_eq!(work::leaf_charge(4), Some(5));
    assert_eq!(work::flatten_charge(5), Some(10));
    assert_eq!(work::flatten_charge(7), Some(14));

    // Debit success, row visits, failed debit does not consume budget.
    let mut ledger = WorkLedger::new(10);
    ledger.debit(5, "first").expect("first debit succeeds");
    assert_eq!(ledger.charged(), 5);
    assert_eq!(ledger.budget(), 10);
    assert_eq!(ledger.row_visits(), 0);
    let error = ledger.debit(6, "second").unwrap_err();
    assert_eq!(
        error,
        GradientBoostingError::WorkBudgetExceeded {
            phase: "second",
            required: 6,
            remaining: 5,
        }
    );
    assert_eq!(ledger.charged(), 5, "failed debit must not consume");
    ledger.add_row_visits(3);
    assert_eq!(ledger.row_visits(), 3);
}

#[test]
fn admission_slots_and_sort_counts_are_frozen() {
    let admitted = admission::admit::<f64, Vector64>(
        &f64_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f64_spec(2),
        32,
    )
    .expect("admission");
    assert_eq!(admitted.dimension, 2);
    assert_eq!(admitted.slots, vec![0, 1, 2, 3]);
    assert_eq!(admitted.actual_admission_sort, 7);
    assert_eq!(admitted.scheduled_admission_sort, 24);
}

#[test]
fn f64_interruption_atomicity_and_retry_are_frozen() {
    fn fail_round_two(round: usize) -> Result<(), GradientBoostingError> {
        if round == 2 {
            Err(GradientBoostingError::Interrupted {
                phase: "candidate scores",
            })
        } else {
            Ok(())
        }
    }

    // Caller-owned active one-round model is fully characterized before failure.
    let (active, _) = fit_with_report_f64(
        &f64_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f64_spec(1),
    )
    .expect("one-round active model");
    assert_active_f64_model(&active, "active F64 before interruption");
    let active_before = active.clone();

    // The hook's phase string is supplied by the test hook. The production
    // hook sits after candidate tree construction and candidate-score
    // accumulation and before the round is committed: round 1 is committed,
    // round 2 is not, and this fresh fit is not resumable or checkpointed.
    let error = fit_with_observer_f64(
        &f64_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f64_spec(2),
        fail_round_two,
    )
    .unwrap_err();
    assert_eq!(error.round, 2);
    assert_eq!(error.completed_rounds, 1);
    assert_eq!(
        error.cause,
        GradientBoostingError::Interrupted {
            phase: "candidate scores"
        }
    );
    assert_eq!(active, active_before);
    assert_active_f64_model(&active, "active F64 after interruption");

    // Clean retry is a fresh full fit and must reproduce the complete frozen
    // learned model, report and artifact, not merely a matching first row.
    let (retry, retry_report) = fit_with_report_f64(
        &f64_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f64_spec(2),
    )
    .expect("clean retry");
    assert_primary_f64_model(&retry, "F64_PRIMARY clean retry");
    assert_primary_f64_report(&retry_report);
}

#[test]
fn f32_interruption_atomicity_and_retry_are_frozen() {
    fn fail_round_two(round: usize) -> Result<(), GradientBoostingError> {
        if round == 2 {
            Err(GradientBoostingError::Interrupted {
                phase: "candidate scores",
            })
        } else {
            Ok(())
        }
    }

    // Caller-owned active one-round f32 model is fully characterized before
    // attempting to construct/install a replacement two-round candidate.
    let (active, _) = fit_with_report_f32(
        &f32_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f32_spec(1),
    )
    .expect("one-round active f32 model");
    assert_active_f32_model(&active, "active F32 before interruption");
    let active_before = active.clone();

    // IP-A1: no dedicated f32 observer wrapper; use the existing generic path.
    // The phase string is supplied by the test hook. The hook executes at the
    // existing post-candidate-scoring, pre-round-commit boundary: round 1 is
    // committed, round 2 is not, no successful candidate is returned, and this
    // is not resumable training or checkpoint recovery.
    let result = fit_impl::<f32, Vector>(
        &f32_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f32_spec(2),
        Some(fail_round_two),
    );
    let error = match result {
        Ok(_) => panic!("expected interruption to fail the fit"),
        Err(error) => error,
    };
    assert_eq!(error.round, 2);
    assert_eq!(error.completed_rounds, 1);
    assert_eq!(
        error.cause,
        GradientBoostingError::Interrupted {
            phase: "candidate scores"
        }
    );
    assert_eq!(active, active_before);
    assert_active_f32_model(&active, "active F32 after interruption");

    // Clean retry is a fresh full fit and must reproduce the complete frozen
    // f32 learned model, report and Profile C artifact.
    let (retry, report) = fit_with_report_f32(
        &f32_features(),
        &[0.0, 1.0, 2.0, 4.0],
        &[0, 1, 2, 3],
        &f32_spec(2),
    )
    .expect("clean f32 retry");
    assert_primary_f32_model(&retry, "F32_PRIMARY clean retry");
    assert_primary_f32_report(&report);
}

#[test]
fn negative_zero_fit_report_is_frozen() {
    let features = [Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])];
    let spec = GradientBoostingSpec64::new(1, 1, 2, 1, 0.0, 0.0, 0.5);
    let (model, report) =
        fit_with_report_f64(&features, &[-0.0, -0.0], &[0, 1], &spec).expect("neg-zero fit");
    assert_eq!(model.initial_score().to_bits(), 0x8000_0000_0000_0000);
    assert_eq!(report.charged_work, 55);
    assert_eq!(report.row_visits, 8);
    assert_eq!(report.work_budget, 1_073_741_824);
    assert_eq!(report.rounds, 1);
    assert_eq!(report.nodes, 1);
    assert_eq!(report.leaves, 1);
    assert_eq!(report.retained_bytes, 128);
    assert_eq!(report.actual_candidates, 1);
    assert_eq!(report.actual_candidate_work, 16);
    assert_eq!(report.scheduled_candidates, 16);
    assert_eq!(report.scheduled_candidate_evaluations, 1);
    assert_eq!(report.actual_admission_sort, 1);
    assert_eq!(report.scheduled_admission_sort, 8);
    assert_eq!(report.actual_node_sort, 1);
    assert_eq!(report.scheduled_node_sort, 2);
    assert_eq!(report.actual_flatten_visits, 2);
    assert_eq!(report.scheduled_flatten_visits, 2);
    assert!(report.round_winners[0].is_none());
}

#[test]
fn numerical_protection_controls_are_frozen() {
    // Profile C finite gain bits and conditional overflow fallback (2^70 / 2^30).
    assert_eq!(
        gain_term::<f32>(3.5, 3, 0.0).unwrap().to_bits(),
        0x4082_aaab
    );
    let recovered = gain_term::<f32>(2.0_f32.powi(70), 1usize << 30, 0.0).unwrap();
    assert_eq!(recovered.to_bits(), 2.0_f32.powi(110).to_bits());

    // 3.5 / 3 overlap control with the gamma one ulp below the gain term.
    let net = split_gain::<f32>(-3.5, 3.5, 0.0, 3, 3, 6, 0.0, f32::from_bits(0x4082_aaaa)).unwrap();
    assert_eq!(net.to_bits(), 0x3500_0000);

    // Native gain underflow is a valid zero.
    let tiny = 2.0_f32.powi(-80);
    assert_eq!(
        split_gain(tiny, -tiny, 0.0, 1, 1, 2, 0.0, 0.0)
            .unwrap()
            .to_bits(),
        0x0000_0000
    );

    // The direct leaf_delta controls below characterize the isolated
    // numerical failure contract; they do not establish that these isolated
    // inputs are publicly admissible training configurations.
    //
    // Leaf-weight underflow: a nonzero gradient whose represented weight
    // -G / (count + lambda) rounds to signed zero is typed independently.
    let gradient32 = f32::from_bits(1);
    let lambda32 = 2.0_f32.powi(40);
    let denominator32 = 1.0_f32 + lambda32;
    assert!(gradient32.is_finite() && gradient32 != 0.0);
    assert!(denominator32.is_finite() && denominator32 > 0.0);
    assert_eq!(denominator32.to_bits(), lambda32.to_bits());
    assert_eq!((-gradient32 / denominator32).to_bits(), 0x8000_0000);
    assert_eq!(
        leaf_delta(gradient32, 1, lambda32, 0.5).unwrap_err(),
        GradientBoostingError::LeafWeightUnderflow { rows: 1 }
    );
    let gradient64 = f64::from_bits(1);
    let lambda64 = 2.0_f64.powi(400);
    let denominator64 = 1.0_f64 + lambda64;
    assert!(gradient64.is_finite() && gradient64 != 0.0);
    assert!(denominator64.is_finite() && denominator64 > 0.0);
    assert_eq!(denominator64.to_bits(), lambda64.to_bits());
    assert_eq!(
        (-gradient64 / denominator64).to_bits(),
        0x8000_0000_0000_0000
    );
    assert_eq!(
        leaf_delta(gradient64, 1, lambda64, 0.5).unwrap_err(),
        GradientBoostingError::LeafWeightUnderflow { rows: 1 }
    );

    // Shrinkage underflow: the weight is finite and nonzero, and multiplying
    // by the learning rate rounds the delta to zero. Distinct from the
    // leaf-weight-underflow branch above.
    let weight32 = -f32::MIN_POSITIVE;
    assert!(weight32.is_finite() && weight32 != 0.0);
    let delta32 = f32::from_bits(1) * weight32;
    assert_eq!(delta32.to_bits(), 0x8000_0000);
    assert_eq!(
        leaf_delta(f32::MIN_POSITIVE, 1, 0.0, f32::from_bits(1)).unwrap_err(),
        GradientBoostingError::ShrinkageUnderflow { rows: 1 }
    );
    let weight64 = -f64::MIN_POSITIVE;
    assert!(weight64.is_finite() && weight64 != 0.0);
    let delta64 = f64::from_bits(1) * weight64;
    assert_eq!(delta64.to_bits(), 0x8000_0000_0000_0000);
    assert_eq!(
        leaf_delta(f64::MIN_POSITIVE, 1, 0.0, f64::from_bits(1)).unwrap_err(),
        GradientBoostingError::ShrinkageUnderflow { rows: 1 }
    );

    // Neighboring successful controls ensure neither underflow branch is
    // overly broad: the smallest subnormal gradient with lambda = 0 survives.
    let recovered32 = leaf_delta(f32::from_bits(1), 1, 0.0, 1.0).unwrap();
    assert_eq!(recovered32.to_bits(), 0x8000_0001);
    let recovered64 = leaf_delta(f64::from_bits(1), 1, 0.0, 1.0).unwrap();
    assert_eq!(recovered64.to_bits(), 0x8000_0000_0000_0001);

    // Least-subnormal lambda witness: 1 + 2^-149 rounds back to 1 in f32.
    let denominator = 1.0_f32 + f32::from_bits(1);
    assert_eq!(denominator.to_bits(), 1.0_f32.to_bits());
    assert_eq!((1.0_f32 / denominator).to_bits(), 1.0_f32.to_bits());

    // Signed-zero leaf delta uses unary negation.
    assert_eq!(
        leaf_delta(0.0_f64, 1, 0.0, 1.0).unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        leaf_delta(-0.0_f64, 1, 0.0, 1.0).unwrap().to_bits(),
        0.0_f64.to_bits()
    );
}
