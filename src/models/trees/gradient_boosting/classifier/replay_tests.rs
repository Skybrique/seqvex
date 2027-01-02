//! cfg(test) repeated-process replay harness (IP-11, P5 / IP-A2).
//!
//! Fixture `GB-BC-REPLAY-0.2-1` is deterministic and canonical. The parent test
//! executes the full transcript three times in-process and three times in fresh
//! child processes, comparing raw transcript bytes and SHA-256. Process and
//! executable metadata are emitted outside the canonical payload.

use std::env;
use std::process::Command;

use sha2::{Digest, Sha256};

use crate::foundation::numerical::{Vector, Vector64};
use crate::foundation::observation::Observation;
use crate::foundation::state::StateModel;
use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};

use super::super::error::{ServingField, ServingProfile};
use super::build::{
    ClassifierCandidateTrace, ClassifierFeatureTrace, ClassifierLeafTrace, ClassifierNodeTrace,
};
use super::error::{GradientBoostingClassifierBatchPredictError, GradientBoostingClassifierError};
use super::fit::{
    AuditFitTrace, AuditRoundRecord, AuditStageSnapshot, FitReport, GradientBoostingClassifier,
    GradientBoostingClassifier64, RoundWinner, fit_classifier_f32, fit_classifier_f64,
    fit_with_audit_trace_f32, fit_with_audit_trace_f64,
};
use super::spec::{GradientBoostingClassifierSpec32, GradientBoostingClassifierSpec64};
use super::work::WorkDebitRecord;

const FIXTURE_ID: &str = "GB-BC-REPLAY-0.2-1";
const FIXTURE_SHA256: &str = "a90ccc337c85c2416880745b063e61358cd438309e3f5e0837c4726b92992c3d";
const CHILD_TEST_NAME: &str =
    "models::trees::gradient_boosting::classifier::replay_tests::replay_child_probe";
const PARENT_TEST_NAME: &str = "models::trees::gradient_boosting::classifier::replay_tests::gradient_boosting_classifier_replay_in_process_and_fresh_processes";

const CG08_TRAINING_TRANSCRIPT_BYTES: usize = 9860;
const CG08_TRAINING_TRANSCRIPT_SHA256: &str =
    "de8f1e5dc4562690e8d749293fc4a156fd6b2760b83747fdfcce1090ac7d5840";
const SERVING_EXTENSION_VERSION: &str = "GB-BC-REPLAY-0.2-1-SERVING-1";
const CG09_EXTENDED_TRANSCRIPT_BYTES: usize = 13237;
const CG09_EXTENDED_TRANSCRIPT_SHA256: &str =
    "9de08a2e8d322a075c1f92d59afe7c2f9a2e600162f2db10a6c0de44705f813b";
const CG09_SERVING_EXTENSION_BYTES: usize = 3377;
const CG09_SERVING_EXTENSION_SHA256: &str =
    "953c88fb3daf80bf9ff4c2bd4b19604101b2752e434291a6866f93b93279b70a";
const SERVING_EXTENSION_MAGIC: &[u8] = b"GB-BC-REPLAY-SERVING-EXTENSION\0";
const SERVING_PROBE_ROWS: [[f64; 3]; 2] = [[0.5, 1.0, 2.0], [2.0, 0.5, 0.5]];

const FEATURES: [[f64; 3]; 12] = [
    [0.0, 1.0, 0.5],
    [0.0, 0.0, 1.5],
    [1.0, 1.0, 0.5],
    [1.0, 0.0, 1.5],
    [2.0, 1.0, 0.5],
    [2.0, 0.0, 1.5],
    [0.0, 1.0, 2.5],
    [1.0, 0.0, 0.5],
    [2.0, 1.0, 1.5],
    [0.0, 0.0, 2.5],
    [1.0, 1.0, 1.5],
    [2.0, 0.0, 2.5],
];
const LABELS: [u8; 12] = [0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0];

fn push_u8(out: &mut Vec<u8>, value: u8) {
    out.push(value);
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    push_u32(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
}

fn push_phase(out: &mut Vec<u8>, phase: &str) {
    push_bytes(out, phase.as_bytes());
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn features64() -> Vec<Vector64> {
    FEATURES
        .iter()
        .map(|row| Vector64::from_slice(row))
        .collect()
}

fn features32() -> Vec<Vector> {
    FEATURES
        .iter()
        .map(|row| Vector::from_slice(&row.map(|value| value as f32)))
        .collect()
}

fn eligible() -> Vec<usize> {
    (0..FEATURES.len()).collect()
}

fn spec64(rounds: usize) -> GradientBoostingClassifierSpec64 {
    GradientBoostingClassifierSpec64::new(rounds, 2, 3, 2, 0.0, 1.0, 0.0, 0.5)
}

fn spec32(rounds: usize) -> GradientBoostingClassifierSpec32 {
    GradientBoostingClassifierSpec32::new(rounds, 2, 3, 2, 0.0, 1.0, 0.0, 0.5)
}

fn fixture_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(FIXTURE_ID.as_bytes());
    out.push(0);
    push_u32(&mut out, FEATURES.len() as u32);
    push_u32(&mut out, FEATURES[0].len() as u32);
    for row in FEATURES {
        for value in row {
            push_u64(&mut out, value.to_bits());
        }
    }
    out.extend_from_slice(&LABELS);
    let indices = eligible();
    push_u32(&mut out, indices.len() as u32);
    for index in indices {
        push_u64(&mut out, index as u64);
    }
    let spec = spec64(3);
    push_u64(&mut out, spec.rounds as u64);
    push_u64(&mut out, spec.max_depth as u64);
    push_u64(&mut out, spec.max_leaves as u64);
    push_u64(&mut out, spec.min_samples_leaf as u64);
    push_u64(&mut out, spec.min_child_curvature.to_bits());
    push_u64(&mut out, spec.lambda.to_bits());
    push_u64(&mut out, spec.gamma.to_bits());
    push_u64(&mut out, spec.learning_rate.to_bits());
    push_u64(&mut out, spec.max_predictions as u64);
    push_u64(&mut out, spec.limits.max_rows as u64);
    push_u64(&mut out, spec.limits.max_features as u64);
    push_u64(&mut out, spec.limits.max_total_nodes as u64);
    push_u64(&mut out, spec.limits.max_retained_bytes as u64);
    push_u64(&mut out, spec.limits.max_workspace_bytes as u64);
    push_u64(&mut out, spec.limits.max_work);
    out
}

trait ReplayBits: Copy {
    fn push_native(self, out: &mut Vec<u8>);
}

impl ReplayBits for f64 {
    fn push_native(self, out: &mut Vec<u8>) {
        push_u64(out, self.to_bits());
    }
}

impl ReplayBits for f32 {
    fn push_native(self, out: &mut Vec<u8>) {
        push_u32(out, self.to_bits());
    }
}

fn encode_option<T: ReplayBits>(out: &mut Vec<u8>, value: Option<T>) {
    match value {
        None => push_u8(out, 0),
        Some(value) => {
            push_u8(out, 1);
            value.push_native(out);
        }
    }
}

fn encode_winner<P: ReplayBits>(out: &mut Vec<u8>, winner: Option<(usize, P, P)>) {
    match winner {
        None => push_u8(out, 0),
        Some((feature, threshold, gain)) => {
            push_u8(out, 1);
            push_u64(out, feature as u64);
            threshold.push_native(out);
            gain.push_native(out);
        }
    }
}

fn encode_tree64(out: &mut Vec<u8>, tree: &DecisionTree64) {
    push_u64(out, tree.feature_dimension() as u64);
    push_u64(out, tree.nodes().len() as u64);
    for node in tree.nodes() {
        match node {
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                push_u8(out, 0);
                push_u64(out, *feature_index as u64);
                push_u64(out, threshold.to_bits());
                push_u64(out, *left as u64);
                push_u64(out, *right as u64);
            }
            DecisionTreeNode64::Leaf { value } => {
                push_u8(out, 1);
                push_u64(out, value.to_bits());
            }
        }
    }
}

fn encode_tree32(out: &mut Vec<u8>, tree: &DecisionTree) {
    push_u64(out, tree.feature_dimension() as u64);
    push_u64(out, tree.nodes().len() as u64);
    for node in tree.nodes() {
        match node {
            DecisionTreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                push_u8(out, 0);
                push_u64(out, *feature_index as u64);
                push_u32(out, threshold.to_bits());
                push_u64(out, *left as u64);
                push_u64(out, *right as u64);
            }
            DecisionTreeNode::Leaf { value } => {
                push_u8(out, 1);
                push_u32(out, value.to_bits());
            }
        }
    }
}

fn encode_report(out: &mut Vec<u8>, report: &FitReport) {
    push_u64(out, report.charged_work);
    push_u64(out, report.row_visits);
    push_u64(out, report.work_budget);
    push_u64(out, report.rounds as u64);
    push_u64(out, report.nodes as u64);
    push_u64(out, report.leaves as u64);
    push_u64(out, report.retained_bytes as u64);
    push_u64(out, report.actual_candidates);
    push_u64(out, report.actual_candidate_work);
    push_u64(out, report.scheduled_candidates);
    push_u64(out, report.scheduled_candidate_evaluations);
    push_u64(out, report.actual_admission_sort);
    push_u64(out, report.scheduled_admission_sort);
    push_u64(out, report.actual_node_sort);
    push_u64(out, report.scheduled_node_sort);
    push_u64(out, report.actual_flatten_visits);
    push_u64(out, report.scheduled_flatten_visits);
    push_u64(out, report.round_winners.len() as u64);
    for winner in &report.round_winners {
        match winner {
            None => push_u8(out, 0),
            Some(RoundWinner {
                round,
                feature,
                threshold,
                gain,
            }) => {
                push_u8(out, 1);
                push_u64(out, *round as u64);
                push_u64(out, *feature as u64);
                push_u64(out, threshold.to_bits());
                push_u64(out, gain.to_bits());
            }
        }
    }
}

fn encode_debits(out: &mut Vec<u8>, debits: &[WorkDebitRecord]) {
    push_u64(out, debits.len() as u64);
    for debit in debits {
        push_phase(out, debit.phase);
        push_u64(out, debit.amount);
        push_u64(out, debit.required);
        push_u64(out, debit.remaining);
        push_u8(out, if debit.failed { 1 } else { 0 });
    }
}

fn encode_candidate_trace<P: ReplayBits>(out: &mut Vec<u8>, trace: &ClassifierCandidateTrace<P>) {
    push_u64(out, trace.feature as u64);
    push_u64(out, trace.boundary as u64);
    trace.threshold.push_native(out);
    push_u64(out, trace.left_count as u64);
    push_u64(out, trace.right_count as u64);
    trace.left_gradient.push_native(out);
    trace.left_curvature.push_native(out);
    trace.right_gradient.push_native(out);
    trace.right_curvature.push_native(out);
    push_u8(out, if trace.structural_eligible { 1 } else { 0 });
    push_u8(out, if trace.curvature_eligible { 1 } else { 0 });
    encode_option(out, trace.left_denominator);
    encode_option(out, trace.left_term);
    encode_option(out, trace.right_denominator);
    encode_option(out, trace.right_term);
    encode_option(out, trace.net_gain);
}

fn encode_feature_trace<P: ReplayBits>(out: &mut Vec<u8>, trace: &ClassifierFeatureTrace<P>) {
    push_u64(out, trace.feature as u64);
    push_u64(out, trace.sorted_values.len() as u64);
    for value in &trace.sorted_values {
        value.push_native(out);
    }
    push_u64(out, trace.sorted_slots.len() as u64);
    for slot in &trace.sorted_slots {
        push_u64(out, *slot as u64);
    }
    push_u64(out, trace.actual_comparisons);
}

fn encode_leaf_trace<P: ReplayBits>(out: &mut Vec<u8>, trace: &ClassifierLeafTrace<P>) {
    encode_option(out, trace.gradient);
    encode_option(out, trace.curvature);
    encode_option(out, trace.denominator);
    encode_option(out, trace.delta);
}

fn encode_node_trace<P: ReplayBits>(out: &mut Vec<u8>, trace: &ClassifierNodeTrace<P>) {
    push_u64(out, trace.round as u64);
    push_u64(out, trace.node as u64);
    push_u64(out, trace.depth as u64);
    push_u64(out, trace.slots.len() as u64);
    for slot in &trace.slots {
        push_u64(out, *slot as u64);
    }
    push_u64(out, trace.rows.len() as u64);
    for row in &trace.rows {
        push_u64(out, *row as u64);
    }
    push_u64(out, trace.gradients.len() as u64);
    for value in &trace.gradients {
        value.push_native(out);
    }
    push_u64(out, trace.curvatures.len() as u64);
    for value in &trace.curvatures {
        value.push_native(out);
    }
    encode_option(out, trace.parent_gradient);
    encode_option(out, trace.parent_curvature);
    encode_option(out, trace.parent_denominator);
    encode_option(out, trace.parent_term);
    push_u64(out, trace.features.len() as u64);
    for feature in &trace.features {
        encode_feature_trace(out, feature);
    }
    push_u64(out, trace.candidates.len() as u64);
    for candidate in &trace.candidates {
        encode_candidate_trace(out, candidate);
    }
    match &trace.leaf {
        None => push_u8(out, 0),
        Some(leaf) => {
            push_u8(out, 1);
            encode_leaf_trace(out, leaf);
        }
    }
    encode_winner(out, trace.winner);
    push_u64(out, trace.actual_candidates);
    push_u64(out, trace.actual_sort_comparisons);
    push_u64(out, trace.scheduled_node_sort);
    push_u64(out, trace.scheduled_candidate_evaluations);
    push_u64(out, trace.scheduled_candidate_charge);
}

fn trace_digest<P: ReplayBits>(traces: &[ClassifierNodeTrace<P>]) -> [u8; 32] {
    let mut bytes = Vec::new();
    push_u64(&mut bytes, traces.len() as u64);
    for trace in traces {
        encode_node_trace(&mut bytes, trace);
    }
    sha256(&bytes)
}

fn encode_round_header<P: ReplayBits + super::build::ClassifierBuildScalar>(
    out: &mut Vec<u8>,
    record: &AuditRoundRecord<P>,
) {
    push_u64(out, record.round as u64);
    encode_winner(out, record.winner);
    push_u64(out, record.nodes as u64);
    push_u64(out, record.leaf_count as u64);
}

fn encode_round_tail<P: ReplayBits + super::build::ClassifierBuildScalar>(
    out: &mut Vec<u8>,
    record: &AuditRoundRecord<P>,
) {
    push_u64(out, record.leaves.len() as u64);
    for (start, end, delta) in &record.leaves {
        push_u64(out, *start as u64);
        push_u64(out, *end as u64);
        delta.push_native(out);
    }
    push_u64(out, record.slot_order.len() as u64);
    for slot in &record.slot_order {
        push_u64(out, *slot as u64);
    }
    push_u64(out, record.node_traces.len() as u64);
    out.extend_from_slice(&trace_digest(&record.node_traces));
    push_u64(out, record.committed_margins.len() as u64);
    for margin in &record.committed_margins {
        margin.push_native(out);
    }
    push_u64(out, record.actual_candidates);
    push_u64(out, record.scheduled_candidates);
    push_u64(out, record.scheduled_candidate_evaluations);
    push_u64(out, record.actual_node_sort);
    push_u64(out, record.scheduled_node_sort);
    push_u64(out, record.actual_flatten_visits);
    push_u64(out, record.scheduled_flatten_visits);
}

fn encode_snapshot_tail<P: ReplayBits + super::build::ClassifierBuildScalar>(
    out: &mut Vec<u8>,
    snapshot: &AuditStageSnapshot<P>,
) {
    push_u64(out, snapshot.round as u64);
    push_u64(out, snapshot.completed_rounds as u64);
    push_u64(out, snapshot.nodes as u64);
    push_u64(out, snapshot.leaf_count as u64);
    push_u64(out, snapshot.leaves.len() as u64);
    for (start, end, delta) in &snapshot.leaves {
        push_u64(out, *start as u64);
        push_u64(out, *end as u64);
        delta.push_native(out);
    }
    push_u64(out, snapshot.slot_order.len() as u64);
    for slot in &snapshot.slot_order {
        push_u64(out, *slot as u64);
    }
    push_u64(out, snapshot.current_margins.len() as u64);
    for margin in &snapshot.current_margins {
        margin.push_native(out);
    }
    push_u64(out, snapshot.candidate_margins.len() as u64);
    for margin in &snapshot.candidate_margins {
        margin.push_native(out);
    }
}

fn interruption_hook(round: usize) -> Result<(), GradientBoostingClassifierError> {
    if round == 2 {
        Err(GradientBoostingClassifierError::Interrupted {
            phase: "replay interruption",
        })
    } else {
        Ok(())
    }
}

fn encode_invalid_label_failure(
    out: &mut Vec<u8>,
    error: &super::error::GradientBoostingClassifierFitError,
) {
    match &error.cause {
        GradientBoostingClassifierError::InvalidLabel { row, value } => {
            assert_eq!(error.round, 0);
            assert_eq!(error.completed_rounds, 0);
            assert_eq!(*row, 3);
            assert_eq!(*value, 2);
            push_u8(out, 1);
            push_u64(out, *row as u64);
            push_u64(out, *value as u64);
        }
        other => panic!("unexpected invalid-label failure: {other:?}"),
    }
}

fn encode_single_class_failure(
    out: &mut Vec<u8>,
    error: &super::error::GradientBoostingClassifierFitError,
) {
    match &error.cause {
        GradientBoostingClassifierError::SingleClassTraining {
            present_class,
            rows,
        } => {
            assert_eq!(error.round, 0);
            assert_eq!(error.completed_rounds, 0);
            assert_eq!(*present_class, 0);
            assert_eq!(*rows, 12);
            push_u8(out, 1);
            push_u64(out, *present_class as u64);
            push_u64(out, *rows as u64);
        }
        other => panic!("unexpected single-class failure: {other:?}"),
    }
}

fn encode_work_failure(
    out: &mut Vec<u8>,
    error: &super::error::GradientBoostingClassifierFitError,
) {
    match &error.cause {
        GradientBoostingClassifierError::WorkBudgetExceeded {
            phase,
            required,
            remaining,
        } => {
            assert_eq!(error.round, 0);
            assert_eq!(error.completed_rounds, 0);
            assert_eq!(*phase, "static");
            assert_eq!(*required, 228);
            assert_eq!(*remaining, 0);
            push_u8(out, 1);
            push_phase(out, phase);
            push_u64(out, *required);
            push_u64(out, *remaining);
        }
        other => panic!("unexpected work failure: {other:?}"),
    }
}

fn encode_interruption_failure(
    out: &mut Vec<u8>,
    error: &super::error::GradientBoostingClassifierFitError,
) {
    match &error.cause {
        GradientBoostingClassifierError::Interrupted { phase } => {
            assert_eq!(error.round, 2);
            assert_eq!(error.completed_rounds, 1);
            assert_eq!(*phase, "replay interruption");
            push_u8(out, 1);
            push_u64(out, error.round as u64);
            push_u64(out, error.completed_rounds as u64);
            push_phase(out, phase);
        }
        other => panic!("unexpected interruption failure: {other:?}"),
    }
}

fn encode_work_ledger_error(
    out: &mut Vec<u8>,
    error: &super::error::GradientBoostingClassifierFitError,
) {
    match &error.cause {
        GradientBoostingClassifierError::WorkBudgetExceeded {
            phase,
            required,
            remaining,
        } => {
            assert_eq!(error.round, 3);
            assert_eq!(error.completed_rounds, 2);
            assert_eq!(*phase, "derivatives");
            assert_eq!(*required, 192);
            assert_eq!(*remaining, 0);
            push_u8(out, 1);
            push_phase(out, phase);
            push_u64(out, *required);
            push_u64(out, *remaining);
        }
        other => panic!("unexpected prefix budget failure: {other:?}"),
    }
}

fn encode_audit_rounds64(out: &mut Vec<u8>, trace: &AuditFitTrace<f64>) {
    push_u64(out, trace.rounds.len() as u64);
    for record in &trace.rounds {
        encode_round_header(out, record);
        encode_tree64(out, &record.tree);
        encode_round_tail(out, record);
    }
}

fn encode_audit_rounds32(out: &mut Vec<u8>, trace: &AuditFitTrace<f32>) {
    push_u64(out, trace.rounds.len() as u64);
    for record in &trace.rounds {
        encode_round_header(out, record);
        encode_tree32(out, &record.tree);
        encode_round_tail(out, record);
    }
}

fn encode_trace_common<P: ReplayBits + super::build::ClassifierBuildScalar>(
    out: &mut Vec<u8>,
    trace: &AuditFitTrace<P>,
) {
    match trace.initial_score {
        None => push_u8(out, 0),
        Some(score) => {
            push_u8(out, 1);
            score.push_native(out);
        }
    }
    push_u64(out, trace.work_budget);
    push_u64(out, trace.charged_work);
    push_u64(out, trace.row_visits);
    push_u64(out, trace.actual_admission_sort);
    push_u64(out, trace.scheduled_admission_sort);
    push_u64(out, trace.completed_rounds as u64);
    encode_debits(out, &trace.work_debits);
    push_u64(out, trace.traces.len() as u64);
    out.extend_from_slice(&trace_digest(&trace.traces));
}

fn encode_prefix_digest64(
    trees: &[DecisionTree64],
    trace: &AuditFitTrace<f64>,
    rounds: usize,
) -> [u8; 32] {
    let mut bytes = Vec::new();
    push_u64(&mut bytes, rounds as u64);
    for tree in &trees[..rounds] {
        encode_tree64(&mut bytes, tree);
    }
    for record in &trace.rounds[..rounds] {
        push_u64(&mut bytes, record.committed_margins.len() as u64);
        for margin in &record.committed_margins {
            push_u64(&mut bytes, margin.to_bits());
        }
    }
    sha256(&bytes)
}

fn encode_prefix_digest32(
    trees: &[DecisionTree],
    trace: &AuditFitTrace<f32>,
    rounds: usize,
) -> [u8; 32] {
    let mut bytes = Vec::new();
    push_u64(&mut bytes, rounds as u64);
    for tree in &trees[..rounds] {
        encode_tree32(&mut bytes, tree);
    }
    for record in &trace.rounds[..rounds] {
        push_u64(&mut bytes, record.committed_margins.len() as u64);
        for margin in &record.committed_margins {
            push_u32(&mut bytes, margin.to_bits());
        }
    }
    sha256(&bytes)
}

fn append_profile64(out: &mut Vec<u8>) -> [u8; 32] {
    push_u8(out, 0);
    let features = features64();
    let labels = LABELS.to_vec();
    let eligible = eligible();
    let spec = spec64(3);
    let (result, trace) = fit_with_audit_trace_f64(&features, &labels, &eligible, &spec, None);
    let model = result.expect("f64 fixture fit");

    push_u64(out, model.initial_score().to_bits());
    push_u64(out, model.feature_dimension() as u64);
    push_u64(out, model.rounds() as u64);
    push_u64(out, model.max_predictions() as u64);
    push_u64(out, model.retained_bytes() as u64);
    push_u64(out, model.trees().len() as u64);
    for tree in model.trees() {
        encode_tree64(out, tree);
    }
    encode_report(out, trace.report.as_ref().expect("fit report"));
    encode_trace_common(out, &trace);
    encode_audit_rounds64(out, &trace);
    push_u8(out, if trace.staged_round.is_none() { 0 } else { 1 });

    let (prefix_result, prefix_trace) =
        fit_with_audit_trace_f64(&features, &labels, &eligible, &spec64(2), None);
    let prefix_model = prefix_result.expect("f64 prefix fit");
    let prefix_digest = encode_prefix_digest64(prefix_model.trees(), &prefix_trace, 2);
    let full_digest = encode_prefix_digest64(model.trees(), &trace, 2);
    push_u8(out, if prefix_digest == full_digest { 1 } else { 0 });
    out.extend_from_slice(&prefix_digest);

    let mut incompatible = spec64(3);
    incompatible.limits.max_work = prefix_trace.charged_work;
    let error = fit_with_audit_trace_f64(&features, &labels, &eligible, &incompatible, None)
        .0
        .expect_err("prefix budget failure");
    encode_work_ledger_error(out, &error);

    let mut invalid_labels = labels.clone();
    invalid_labels[3] = 2;
    let error = fit_with_audit_trace_f64(&features, &invalid_labels, &eligible, &spec, None)
        .0
        .expect_err("invalid label");
    encode_invalid_label_failure(out, &error);

    let single_labels = vec![0u8; LABELS.len()];
    let error = fit_with_audit_trace_f64(&features, &single_labels, &eligible, &spec, None)
        .0
        .expect_err("single class");
    encode_single_class_failure(out, &error);

    let mut no_work = spec64(3);
    no_work.limits.max_work = 0;
    let error = fit_with_audit_trace_f64(&features, &labels, &eligible, &no_work, None)
        .0
        .expect_err("insufficient work");
    encode_work_failure(out, &error);

    let (interrupted, interrupted_trace) = fit_with_audit_trace_f64(
        &features,
        &labels,
        &eligible,
        &spec,
        Some(interruption_hook),
    );
    let error = interrupted.expect_err("interruption");
    encode_interruption_failure(out, &error);
    match &interrupted_trace.staged_round {
        Some(snapshot) => {
            push_u8(out, 1);
            push_u64(out, snapshot.round as u64);
            push_u64(out, snapshot.completed_rounds as u64);
            encode_tree64(out, &snapshot.tree);
            encode_snapshot_tail(out, snapshot);
        }
        None => push_u8(out, 0),
    }
    let mut interruption_tail = Vec::new();
    encode_interruption_tail(&mut interruption_tail, &interrupted_trace);
    out.extend_from_slice(&interruption_tail);

    sha256(out)
}

fn encode_interruption_tail<P: ReplayBits + super::build::ClassifierBuildScalar>(
    out: &mut Vec<u8>,
    trace: &AuditFitTrace<P>,
) {
    push_u64(out, trace.completed_rounds as u64);
    push_u64(out, trace.rounds.len() as u64);
    push_u64(out, trace.work_debits.len() as u64);
    for debit in &trace.work_debits {
        push_phase(out, debit.phase);
        push_u64(out, debit.amount);
        push_u64(out, debit.required);
        push_u64(out, debit.remaining);
        push_u8(out, if debit.failed { 1 } else { 0 });
    }
}

fn append_profile32(out: &mut Vec<u8>) -> [u8; 32] {
    push_u8(out, 1);
    let features = features32();
    let labels = LABELS.to_vec();
    let eligible = eligible();
    let spec = spec32(3);
    let (result, trace) = fit_with_audit_trace_f32(&features, &labels, &eligible, &spec, None);
    let model = result.expect("f32 fixture fit");

    push_u32(out, model.initial_score().to_bits());
    push_u64(out, model.feature_dimension() as u64);
    push_u64(out, model.rounds() as u64);
    push_u64(out, model.max_predictions() as u64);
    push_u64(out, model.retained_bytes() as u64);
    push_u64(out, model.trees().len() as u64);
    for tree in model.trees() {
        encode_tree32(out, tree);
    }
    encode_report(out, trace.report.as_ref().expect("fit report"));
    encode_trace_common(out, &trace);
    encode_audit_rounds32(out, &trace);
    push_u8(out, if trace.staged_round.is_none() { 0 } else { 1 });

    let (prefix_result, prefix_trace) =
        fit_with_audit_trace_f32(&features, &labels, &eligible, &spec32(2), None);
    let prefix_model = prefix_result.expect("f32 prefix fit");
    let prefix_digest = encode_prefix_digest32(prefix_model.trees(), &prefix_trace, 2);
    let full_digest = encode_prefix_digest32(model.trees(), &trace, 2);
    push_u8(out, if prefix_digest == full_digest { 1 } else { 0 });
    out.extend_from_slice(&prefix_digest);

    let mut incompatible = spec32(3);
    incompatible.limits.max_work = prefix_trace.charged_work;
    let error = fit_with_audit_trace_f32(&features, &labels, &eligible, &incompatible, None)
        .0
        .expect_err("prefix budget failure");
    encode_work_ledger_error(out, &error);

    let mut invalid_labels = labels.clone();
    invalid_labels[3] = 2;
    let error = fit_with_audit_trace_f32(&features, &invalid_labels, &eligible, &spec, None)
        .0
        .expect_err("invalid label");
    encode_invalid_label_failure(out, &error);

    let single_labels = vec![0u8; LABELS.len()];
    let error = fit_with_audit_trace_f32(&features, &single_labels, &eligible, &spec, None)
        .0
        .expect_err("single class");
    encode_single_class_failure(out, &error);

    let mut no_work = spec32(3);
    no_work.limits.max_work = 0;
    let error = fit_with_audit_trace_f32(&features, &labels, &eligible, &no_work, None)
        .0
        .expect_err("insufficient work");
    encode_work_failure(out, &error);

    let (interrupted, interrupted_trace) = fit_with_audit_trace_f32(
        &features,
        &labels,
        &eligible,
        &spec,
        Some(interruption_hook),
    );
    let error = interrupted.expect_err("interruption");
    encode_interruption_failure(out, &error);
    match &interrupted_trace.staged_round {
        Some(snapshot) => {
            push_u8(out, 1);
            push_u64(out, snapshot.round as u64);
            push_u64(out, snapshot.completed_rounds as u64);
            encode_tree32(out, &snapshot.tree);
            encode_snapshot_tail(out, snapshot);
        }
        None => push_u8(out, 0),
    }
    let mut interruption_tail = Vec::new();
    encode_interruption_tail(&mut interruption_tail, &interrupted_trace);
    out.extend_from_slice(&interruption_tail);
    sha256(out)
}

fn build_canonical_transcript() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GB-BC-REPLAY-TRANSCRIPT-0.2\0");
    push_bytes(&mut out, FIXTURE_ID.as_bytes());
    let fixture = fixture_bytes();
    let fixture_digest = sha256(&fixture);
    assert_eq!(hex(&fixture_digest), FIXTURE_SHA256);
    out.extend_from_slice(&fixture_digest);
    append_profile64(&mut out);
    append_profile32(&mut out);
    out
}

fn encode_profile_tag(profile: ServingProfile) -> u8 {
    match profile {
        ServingProfile::A => 0,
        ServingProfile::B => 1,
        ServingProfile::C => 2,
    }
}

fn encode_field_tag(field: ServingField) -> u8 {
    match field {
        ServingField::InitialScore => 0,
        ServingField::Leaf => 1,
        ServingField::Prediction => 2,
    }
}

fn encode_classifier_error(out: &mut Vec<u8>, error: &GradientBoostingClassifierError) {
    match error {
        GradientBoostingClassifierError::DimensionMismatch { expected, actual } => {
            push_u8(out, 1);
            push_u64(out, *expected as u64);
            push_u64(out, *actual as u64);
        }
        GradientBoostingClassifierError::NonFiniteInput { row } => {
            push_u8(out, 2);
            push_u64(out, *row as u64);
        }
        GradientBoostingClassifierError::NonFiniteOutput { round } => {
            push_u8(out, 3);
            push_u64(out, *round as u64);
        }
        GradientBoostingClassifierError::ServingEnvelopeExceeded {
            profile,
            field,
            round,
            value,
        } => {
            push_u8(out, 4);
            push_u8(out, encode_profile_tag(*profile));
            push_u8(out, encode_field_tag(*field));
            push_u64(out, *round as u64);
            push_u64(out, value.to_bits());
        }
        GradientBoostingClassifierError::MalformedTraversal => push_u8(out, 5),
        GradientBoostingClassifierError::InvalidThreshold { value } => {
            push_u8(out, 6);
            if value.is_nan() {
                push_u8(out, 0);
            } else {
                push_u8(out, 1);
                push_u64(out, value.to_bits());
            }
        }
        GradientBoostingClassifierError::NumericOverflow { phase } => {
            push_u8(out, 7);
            push_phase(out, phase);
        }
        GradientBoostingClassifierError::BatchTooLarge {
            requested,
            limit,
            evaluated_rows,
        } => {
            push_u8(out, 8);
            push_u64(out, *requested as u64);
            push_u64(out, *limit as u64);
            push_u64(out, *evaluated_rows as u64);
        }
        GradientBoostingClassifierError::AllocationFailed => push_u8(out, 9),
        other => panic!("unexpected classifier serving error: {other:?}"),
    }
}

fn encode_batch_error(out: &mut Vec<u8>, error: &GradientBoostingClassifierBatchPredictError) {
    push_u64(out, error.evaluated_rows as u64);
    match error.row {
        None => push_u8(out, 0),
        Some(row) => {
            push_u8(out, 1);
            push_u64(out, row as u64);
        }
    }
    encode_classifier_error(out, &error.cause);
}

fn model_digest64(model: &GradientBoostingClassifier64) -> [u8; 32] {
    let mut bytes = Vec::new();
    push_u64(&mut bytes, model.initial_score().to_bits());
    push_u64(&mut bytes, model.feature_dimension() as u64);
    push_u64(&mut bytes, model.rounds() as u64);
    push_u64(&mut bytes, model.max_predictions() as u64);
    push_u64(&mut bytes, model.retained_bytes() as u64);
    for tree in model.trees() {
        encode_tree64(&mut bytes, tree);
    }
    sha256(&bytes)
}

fn model_digest32(model: &GradientBoostingClassifier) -> [u8; 32] {
    let mut bytes = Vec::new();
    push_u32(&mut bytes, model.initial_score().to_bits());
    push_u64(&mut bytes, model.feature_dimension() as u64);
    push_u64(&mut bytes, model.rounds() as u64);
    push_u64(&mut bytes, model.max_predictions() as u64);
    push_u64(&mut bytes, model.retained_bytes() as u64);
    for tree in model.trees() {
        encode_tree32(&mut bytes, tree);
    }
    sha256(&bytes)
}

fn serving_probe_rows64() -> Vec<Vector64> {
    let mut rows = features64();
    for row in SERVING_PROBE_ROWS {
        rows.push(Vector64::from_slice(&row));
    }
    rows
}

fn serving_probe_rows32() -> Vec<Vector> {
    let mut rows = features32();
    for row in SERVING_PROBE_ROWS {
        let native = row.map(|value| value as f32);
        rows.push(Vector::from_slice(&native));
    }
    rows
}

fn append_serving_profile64(out: &mut Vec<u8>) {
    push_u8(out, 0);
    let features = features64();
    let labels = LABELS.to_vec();
    let eligible = eligible();
    let spec = spec64(3);
    let model = fit_classifier_f64(&features, &labels, &eligible, &spec).expect("f64 replay model");
    let rows = serving_probe_rows64();
    // Confirm probe rows are not training rows.
    for probe in SERVING_PROBE_ROWS {
        let probe = Vector64::from_slice(&probe);
        assert!(!features.contains(&probe));
    }
    push_u64(out, rows.len() as u64);
    for row in &rows {
        push_u64(out, row.len() as u64);
        for value in row.as_slice() {
            push_u64(out, value.to_bits());
        }
    }
    let digest_before = model_digest64(&model);
    for row in &rows {
        let margin = model.predict_margin(row).unwrap();
        let probability = model.predict_probability(row).unwrap();
        let class = model
            .predict_class(row, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
            .unwrap();
        push_u64(out, margin.to_bits());
        push_u64(out, probability.to_bits());
        push_u8(out, class);
        for threshold in [0.0_f64, 0.25, 0.5, 0.75, 1.0, -0.0] {
            push_u8(out, model.predict_class(row, threshold).unwrap());
        }
        let bits = probability.to_bits();
        let predecessor = if probability == 0.0 {
            0.0_f64
        } else {
            f64::from_bits(bits - 1)
        };
        let successor = if probability == 1.0 {
            1.0_f64
        } else {
            f64::from_bits(bits + 1)
        };
        push_u64(out, predecessor.to_bits());
        push_u64(out, probability.to_bits());
        push_u64(out, successor.to_bits());
        push_u8(out, model.predict_class(row, predecessor).unwrap());
        push_u8(out, model.predict_class(row, probability).unwrap());
        push_u8(out, model.predict_class(row, successor).unwrap());
        let state0 = model
            .update(&0.0_f64, &Observation::new(row.clone()))
            .unwrap();
        let state1 = model
            .update(&f64::NAN, &Observation::new(row.clone()))
            .unwrap();
        assert_eq!(state0.to_bits(), probability.to_bits());
        assert_eq!(state1.to_bits(), probability.to_bits());
        push_u64(out, state0.to_bits());
    }
    let batch: Vec<Observation<Vector64>> = rows.iter().cloned().map(Observation::new).collect();
    let grouped_margin = model.predict_margin_batch(&batch, rows.len()).unwrap();
    let grouped_probability = model.predict_probability_batch(&batch, rows.len()).unwrap();
    let grouped_class = model
        .predict_class_batch(
            &batch,
            rows.len(),
            GradientBoostingClassifier64::DEFAULT_THRESHOLD,
        )
        .unwrap();
    push_u64(out, grouped_margin.len() as u64);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            grouped_margin[index].to_bits(),
            model.predict_margin(row).unwrap().to_bits()
        );
        assert_eq!(
            grouped_probability[index].to_bits(),
            model.predict_probability(row).unwrap().to_bits()
        );
        assert_eq!(
            grouped_class[index],
            model
                .predict_class(row, GradientBoostingClassifier64::DEFAULT_THRESHOLD)
                .unwrap()
        );
        push_u64(out, grouped_margin[index].to_bits());
        push_u64(out, grouped_probability[index].to_bits());
        push_u8(out, grouped_class[index]);
    }
    // Threshold validation failures.
    for value in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.25,
        1.25,
        -f64::from_bits(1),
        f64::from_bits(0x3ff0000000000001),
    ] {
        let error = model.predict_class(&rows[0], value).unwrap_err();
        encode_classifier_error(out, &error);
    }
    // Scalar dimension and non-finite input failures.
    let dimension_error = model
        .predict_margin(&Vector64::from_slice(&[0.0, 1.0]))
        .unwrap_err();
    encode_classifier_error(out, &dimension_error);
    let non_finite = model
        .predict_margin(&Vector64::from_slice(&[0.0, f64::NAN, 0.0]))
        .unwrap_err();
    encode_classifier_error(out, &non_finite);
    // Empty requests succeed even with cap zero.
    let empty: Vec<Observation<Vector64>> = Vec::new();
    push_u64(
        out,
        model.predict_margin_batch(&empty, 0).unwrap().len() as u64,
    );
    push_u64(
        out,
        model.predict_probability_batch(&empty, 0).unwrap().len() as u64,
    );
    push_u64(
        out,
        model.predict_class_batch(&empty, 0, 0.5).unwrap().len() as u64,
    );
    // Invalid threshold precedes empty, oversize and invalid-row handling.
    encode_batch_error(
        out,
        &model.predict_class_batch(&empty, 0, f64::NAN).unwrap_err(),
    );
    encode_batch_error(
        out,
        &model.predict_class_batch(&batch, 0, f64::NAN).unwrap_err(),
    );
    let bad_row = Observation::new(Vector64::from_slice(&[0.0, f64::NAN, 0.0]));
    let threshold_over_row = model
        .predict_class_batch(
            &[Observation::new(rows[0].clone()), bad_row.clone()],
            64,
            f64::INFINITY,
        )
        .unwrap_err();
    encode_batch_error(out, &threshold_over_row);
    // Oversize: caller cap smaller than model cap.
    encode_batch_error(out, &model.predict_margin_batch(&batch, 4).unwrap_err());
    // Model cap smaller than caller cap.
    let mut capped_spec = spec64(3);
    capped_spec.max_predictions = 4;
    let capped = fit_classifier_f64(&features, &labels, &eligible, &capped_spec)
        .expect("f64 capped replay model");
    let capped_batch: Vec<Observation<Vector64>> =
        rows[..5].iter().cloned().map(Observation::new).collect();
    encode_batch_error(
        out,
        &capped.predict_margin_batch(&capped_batch, 16).unwrap_err(),
    );
    // Later-row progress and first-failure preservation.
    let progress = vec![
        Observation::new(rows[0].clone()),
        Observation::new(rows[1].clone()),
        bad_row.clone(),
        Observation::new(rows[3].clone()),
    ];
    encode_batch_error(out, &model.predict_margin_batch(&progress, 64).unwrap_err());
    encode_batch_error(
        out,
        &model.predict_probability_batch(&progress, 64).unwrap_err(),
    );
    encode_batch_error(
        out,
        &model.predict_class_batch(&progress, 64, 0.5).unwrap_err(),
    );
    let inf_row = Observation::new(Vector64::from_slice(&[f64::INFINITY, 0.0, 0.0]));
    let multi_invalid = vec![Observation::new(rows[0].clone()), inf_row, bad_row];
    encode_batch_error(
        out,
        &model.predict_margin_batch(&multi_invalid, 64).unwrap_err(),
    );
    let wrong_dim = Observation::new(Vector64::from_slice(&[0.0, 1.0]));
    let dim_later = vec![Observation::new(rows[0].clone()), wrong_dim];
    encode_batch_error(
        out,
        &model.predict_margin_batch(&dim_later, 64).unwrap_err(),
    );
    // Immutable model evidence.
    let digest_after = model_digest64(&model);
    assert_eq!(digest_before, digest_after);
    out.extend_from_slice(&digest_before);
    out.extend_from_slice(&digest_after);
}

fn append_serving_profile32(out: &mut Vec<u8>) {
    push_u8(out, 1);
    let features = features32();
    let labels = LABELS.to_vec();
    let eligible = eligible();
    let spec = spec32(3);
    let model = fit_classifier_f32(&features, &labels, &eligible, &spec).expect("f32 replay model");
    let rows = serving_probe_rows32();
    for probe in SERVING_PROBE_ROWS {
        let native: Vec<f32> = probe.iter().map(|value| *value as f32).collect();
        let probe = Vector::from_slice(&native);
        assert!(!features.contains(&probe));
    }
    push_u64(out, rows.len() as u64);
    for row in &rows {
        push_u64(out, row.len() as u64);
        for value in row.as_slice() {
            push_u32(out, value.to_bits());
        }
    }
    let digest_before = model_digest32(&model);
    for row in &rows {
        let margin = model.predict_margin(row).unwrap();
        let probability = model.predict_probability(row).unwrap();
        let class = model
            .predict_class(row, GradientBoostingClassifier::DEFAULT_THRESHOLD)
            .unwrap();
        push_u32(out, margin.to_bits());
        push_u32(out, probability.to_bits());
        push_u8(out, class);
        for threshold in [0.0_f32, 0.25, 0.5, 0.75, 1.0, -0.0] {
            push_u8(out, model.predict_class(row, threshold).unwrap());
        }
        let bits = probability.to_bits();
        let predecessor = if probability == 0.0 {
            0.0_f32
        } else {
            f32::from_bits(bits - 1)
        };
        let successor = if probability == 1.0 {
            1.0_f32
        } else {
            f32::from_bits(bits + 1)
        };
        push_u32(out, predecessor.to_bits());
        push_u32(out, probability.to_bits());
        push_u32(out, successor.to_bits());
        push_u8(out, model.predict_class(row, predecessor).unwrap());
        push_u8(out, model.predict_class(row, probability).unwrap());
        push_u8(out, model.predict_class(row, successor).unwrap());
        let state0 = model
            .update(&0.0_f32, &Observation::new(row.clone()))
            .unwrap();
        let state1 = model
            .update(&f32::NAN, &Observation::new(row.clone()))
            .unwrap();
        assert_eq!(state0.to_bits(), probability.to_bits());
        assert_eq!(state1.to_bits(), probability.to_bits());
        push_u32(out, state0.to_bits());
    }
    let batch: Vec<Observation<Vector>> = rows.iter().cloned().map(Observation::new).collect();
    let grouped_margin = model.predict_margin_batch(&batch, rows.len()).unwrap();
    let grouped_probability = model.predict_probability_batch(&batch, rows.len()).unwrap();
    let grouped_class = model
        .predict_class_batch(
            &batch,
            rows.len(),
            GradientBoostingClassifier::DEFAULT_THRESHOLD,
        )
        .unwrap();
    push_u64(out, grouped_margin.len() as u64);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            grouped_margin[index].to_bits(),
            model.predict_margin(row).unwrap().to_bits()
        );
        assert_eq!(
            grouped_probability[index].to_bits(),
            model.predict_probability(row).unwrap().to_bits()
        );
        assert_eq!(
            grouped_class[index],
            model
                .predict_class(row, GradientBoostingClassifier::DEFAULT_THRESHOLD)
                .unwrap()
        );
        push_u32(out, grouped_margin[index].to_bits());
        push_u32(out, grouped_probability[index].to_bits());
        push_u8(out, grouped_class[index]);
    }
    for value in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.25_f32,
        1.25_f32,
        -f32::from_bits(1),
        f32::from_bits(0x3f800001),
    ] {
        let error = model.predict_class(&rows[0], value).unwrap_err();
        encode_classifier_error(out, &error);
    }
    let dimension_error = model
        .predict_margin(&Vector::from_slice(&[0.0, 1.0]))
        .unwrap_err();
    encode_classifier_error(out, &dimension_error);
    let non_finite = model
        .predict_margin(&Vector::from_slice(&[0.0, f32::NAN, 0.0]))
        .unwrap_err();
    encode_classifier_error(out, &non_finite);
    let empty: Vec<Observation<Vector>> = Vec::new();
    push_u64(
        out,
        model.predict_margin_batch(&empty, 0).unwrap().len() as u64,
    );
    push_u64(
        out,
        model.predict_probability_batch(&empty, 0).unwrap().len() as u64,
    );
    push_u64(
        out,
        model.predict_class_batch(&empty, 0, 0.5).unwrap().len() as u64,
    );
    encode_batch_error(
        out,
        &model.predict_class_batch(&empty, 0, f32::NAN).unwrap_err(),
    );
    encode_batch_error(
        out,
        &model.predict_class_batch(&batch, 0, f32::NAN).unwrap_err(),
    );
    let bad_row = Observation::new(Vector::from_slice(&[0.0, f32::NAN, 0.0]));
    let threshold_over_row = model
        .predict_class_batch(
            &[Observation::new(rows[0].clone()), bad_row.clone()],
            64,
            f32::INFINITY,
        )
        .unwrap_err();
    encode_batch_error(out, &threshold_over_row);
    encode_batch_error(out, &model.predict_margin_batch(&batch, 4).unwrap_err());
    let mut capped_spec = spec32(3);
    capped_spec.max_predictions = 4;
    let capped = fit_classifier_f32(&features, &labels, &eligible, &capped_spec)
        .expect("f32 capped replay model");
    let capped_batch: Vec<Observation<Vector>> =
        rows[..5].iter().cloned().map(Observation::new).collect();
    encode_batch_error(
        out,
        &capped.predict_margin_batch(&capped_batch, 16).unwrap_err(),
    );
    let progress = vec![
        Observation::new(rows[0].clone()),
        Observation::new(rows[1].clone()),
        bad_row.clone(),
        Observation::new(rows[3].clone()),
    ];
    encode_batch_error(out, &model.predict_margin_batch(&progress, 64).unwrap_err());
    encode_batch_error(
        out,
        &model.predict_probability_batch(&progress, 64).unwrap_err(),
    );
    encode_batch_error(
        out,
        &model.predict_class_batch(&progress, 64, 0.5).unwrap_err(),
    );
    let inf_row = Observation::new(Vector::from_slice(&[f32::INFINITY, 0.0, 0.0]));
    let multi_invalid = vec![Observation::new(rows[0].clone()), inf_row, bad_row];
    encode_batch_error(
        out,
        &model.predict_margin_batch(&multi_invalid, 64).unwrap_err(),
    );
    let wrong_dim = Observation::new(Vector::from_slice(&[0.0, 1.0]));
    let dim_later = vec![Observation::new(rows[0].clone()), wrong_dim];
    encode_batch_error(
        out,
        &model.predict_margin_batch(&dim_later, 64).unwrap_err(),
    );
    let digest_after = model_digest32(&model);
    assert_eq!(digest_before, digest_after);
    out.extend_from_slice(&digest_before);
    out.extend_from_slice(&digest_after);
}

fn build_serving_extension() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(SERVING_EXTENSION_MAGIC);
    push_bytes(&mut out, SERVING_EXTENSION_VERSION.as_bytes());
    push_bytes(&mut out, FIXTURE_ID.as_bytes());
    out.extend_from_slice(&sha256(&fixture_bytes()));
    append_serving_profile64(&mut out);
    append_serving_profile32(&mut out);
    out
}

fn build_extended_transcript() -> Vec<u8> {
    let training = build_canonical_transcript();
    assert_eq!(training.len(), CG08_TRAINING_TRANSCRIPT_BYTES);
    assert_eq!(hex(&sha256(&training)), CG08_TRAINING_TRANSCRIPT_SHA256);
    let extension = build_serving_extension();
    let mut out = training;
    out.extend_from_slice(&extension);
    out
}

fn serving_extension_metadata(transcript: &[u8]) -> (usize, String) {
    assert!(transcript.len() > CG08_TRAINING_TRANSCRIPT_BYTES);
    let extension = &transcript[CG08_TRAINING_TRANSCRIPT_BYTES..];
    (extension.len(), hex(&sha256(extension)))
}

fn executable_metadata() -> (String, String) {
    let path = env::current_exe().expect("current executable");
    let bytes = std::fs::read(&path).expect("read current executable");
    (path.display().to_string(), hex(&sha256(&bytes)))
}

fn parse_child_output(stdout: &str) -> Vec<u8> {
    assert!(
        stdout.contains("running 1 test"),
        "child selected zero/multiple tests"
    );
    assert!(
        stdout.contains("test result: ok. 1 passed; 0 failed; 0 ignored;"),
        "child test result must be exactly one passing test"
    );
    assert!(
        stdout.lines().any(|line| {
            line.starts_with("test ") && line.contains(CHILD_TEST_NAME) && line.ends_with("... ok")
        }),
        "child did not execute the exact intended test"
    );
    let begin = "GB_BC_REPLAY_TRANSCRIPT_BEGIN";
    let end = "GB_BC_REPLAY_TRANSCRIPT_END";
    let mut starts = 0usize;
    let mut ends = 0usize;
    let mut in_frame = false;
    let mut hex_data = String::new();
    let mut metadata = Vec::new();
    for line in stdout.lines() {
        if line == begin {
            starts += 1;
            assert_eq!(starts, 1, "duplicate transcript begin frame");
            in_frame = true;
            continue;
        }
        if line == end {
            ends += 1;
            assert_eq!(ends, 1, "duplicate transcript end frame");
            in_frame = false;
            continue;
        }
        if let Some(rest) = line.strip_prefix("GB_BC_REPLAY_HEX ") {
            assert!(in_frame, "hex data outside transcript frame");
            assert!(!rest.is_empty(), "empty transcript hex line");
            assert!(
                rest.len() % 2 == 0 && rest.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "malformed transcript hex"
            );
            hex_data.push_str(rest);
        } else if let Some(rest) = line.strip_prefix("GB_BC_REPLAY_META ") {
            metadata.push(rest.to_string());
        }
    }
    assert_eq!(starts, 1, "missing transcript begin frame");
    assert_eq!(ends, 1, "missing transcript end frame");
    assert!(!hex_data.is_empty(), "empty transcript payload");
    assert_eq!(hex_data.len() % 2, 0, "truncated transcript hex");
    let transcript = decode_hex(&hex_data);
    assert!(!transcript.is_empty(), "empty canonical transcript");
    let digest = hex(&sha256(&transcript));
    let mut fixture_id = None;
    let mut fixture_sha = None;
    let mut transcript_sha = None;
    let mut child_exe = None;
    let mut child_exe_sha = None;
    let mut training_bytes = None;
    let mut training_sha = None;
    let mut serving_version = None;
    let mut serving_bytes = None;
    let mut serving_sha = None;
    for entry in metadata {
        if let Some(value) = entry.strip_prefix("fixture_id=") {
            fixture_id = Some(value.to_string());
        } else if let Some(value) = entry.strip_prefix("fixture_sha256=") {
            fixture_sha = Some(value.to_string());
        } else if let Some(value) = entry.strip_prefix("transcript_sha256=") {
            transcript_sha = Some(value.to_string());
        } else if let Some(value) = entry.strip_prefix("executable_path=") {
            child_exe = Some(value.to_string());
        } else if let Some(value) = entry.strip_prefix("executable_sha256=") {
            child_exe_sha = Some(value.to_string());
        } else if let Some(value) = entry.strip_prefix("training_projection_bytes=") {
            training_bytes = Some(value.to_string());
        } else if let Some(value) = entry.strip_prefix("training_projection_sha256=") {
            training_sha = Some(value.to_string());
        } else if let Some(value) = entry.strip_prefix("serving_extension_version=") {
            serving_version = Some(value.to_string());
        } else if let Some(value) = entry.strip_prefix("serving_extension_bytes=") {
            serving_bytes = Some(value.to_string());
        } else if let Some(value) = entry.strip_prefix("serving_extension_sha256=") {
            serving_sha = Some(value.to_string());
        }
    }
    assert_eq!(fixture_id.as_deref(), Some(FIXTURE_ID));
    assert_eq!(fixture_sha.as_deref(), Some(FIXTURE_SHA256));
    assert_eq!(transcript_sha.as_deref(), Some(digest.as_str()));
    let (parent_exe, parent_sha) = executable_metadata();
    assert_eq!(child_exe.as_deref(), Some(parent_exe.as_str()));
    assert_eq!(child_exe_sha.as_deref(), Some(parent_sha.as_str()));
    assert_eq!(
        training_bytes
            .as_deref()
            .and_then(|value| value.parse::<usize>().ok()),
        Some(CG08_TRAINING_TRANSCRIPT_BYTES),
        "missing training projection identity"
    );
    assert_eq!(
        training_sha.as_deref(),
        Some(CG08_TRAINING_TRANSCRIPT_SHA256),
        "missing training projection identity"
    );
    assert!(
        transcript.len() > CG08_TRAINING_TRANSCRIPT_BYTES,
        "missing serving extension payload"
    );
    let training = &transcript[..CG08_TRAINING_TRANSCRIPT_BYTES];
    assert_eq!(
        hex(&sha256(training)),
        CG08_TRAINING_TRANSCRIPT_SHA256,
        "training projection digest mismatch"
    );
    let extension = &transcript[CG08_TRAINING_TRANSCRIPT_BYTES..];
    assert!(
        extension.starts_with(SERVING_EXTENSION_MAGIC),
        "invalid serving extension framing"
    );
    let rest = &extension[SERVING_EXTENSION_MAGIC.len()..];
    assert!(rest.len() >= 4, "truncated serving extension version");
    let version_len = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
    assert!(
        rest.len() >= 4 + version_len,
        "truncated serving extension version"
    );
    assert_eq!(
        &rest[4..4 + version_len],
        SERVING_EXTENSION_VERSION.as_bytes(),
        "invalid serving extension version"
    );
    assert_eq!(
        serving_version.as_deref(),
        Some(SERVING_EXTENSION_VERSION),
        "missing serving extension identity"
    );
    assert_eq!(
        serving_bytes
            .as_deref()
            .and_then(|value| value.parse::<usize>().ok()),
        Some(extension.len()),
        "serving extension length mismatch"
    );
    let extension_digest = hex(&sha256(extension));
    assert_eq!(
        serving_sha.as_deref(),
        Some(extension_digest.as_str()),
        "serving extension digest mismatch"
    );
    assert_eq!(
        extension.len(),
        CG09_SERVING_EXTENSION_BYTES,
        "serving extension length mismatch"
    );
    assert_eq!(
        extension_digest, CG09_SERVING_EXTENSION_SHA256,
        "serving extension digest mismatch"
    );
    assert_eq!(
        transcript.len(),
        CG09_EXTENDED_TRANSCRIPT_BYTES,
        "extended transcript length mismatch"
    );
    assert_eq!(
        digest, CG09_EXTENDED_TRANSCRIPT_SHA256,
        "extended transcript digest mismatch"
    );
    transcript
}

fn decode_hex(text: &str) -> Vec<u8> {
    assert!(text.len() % 2 == 0);
    (0..text.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&text[index..index + 2], 16).expect("valid hex"))
        .collect()
}

#[test]
fn gradient_boosting_classifier_replay_in_process_and_fresh_processes() {
    assert!(
        env::var("SEQVEX_GB_REPLAY_CHILD").is_err(),
        "parent replay harness must not run recursively in child mode"
    );
    let fixture_digest = hex(&sha256(&fixture_bytes()));
    assert_eq!(fixture_digest, FIXTURE_SHA256);
    let fixture = fixture_bytes();
    println!("GB_BC_REPLAY_PARENT_META fixture_id={FIXTURE_ID}");
    println!("GB_BC_REPLAY_PARENT_META fixture_sha256={fixture_digest}");
    println!("GB_BC_REPLAY_PARENT_META fixture_bytes={}", fixture.len());
    let training = build_canonical_transcript();
    assert_eq!(training.len(), CG08_TRAINING_TRANSCRIPT_BYTES);
    assert_eq!(hex(&sha256(&training)), CG08_TRAINING_TRANSCRIPT_SHA256);
    println!(
        "GB_BC_REPLAY_PARENT_META training_projection_bytes={}",
        training.len()
    );
    println!(
        "GB_BC_REPLAY_PARENT_META training_projection_sha256={}",
        hex(&sha256(&training))
    );
    let (parent_exe, parent_sha) = executable_metadata();
    println!("GB_BC_REPLAY_PARENT_META executable_path={parent_exe}");
    println!("GB_BC_REPLAY_PARENT_META executable_sha256={parent_sha}");

    let mut transcripts = Vec::new();
    let mut digests = Vec::new();
    for repetition in 1..=3 {
        let transcript = build_extended_transcript();
        let digest = hex(&sha256(&transcript));
        assert!(!transcript.is_empty());
        transcripts.push(transcript);
        digests.push(digest.clone());
        println!(
            "GB_BC_REPLAY_PARENT_META in_process_run={repetition} bytes={} sha256={digest}",
            transcripts.last().unwrap().len()
        );
    }
    assert_eq!(transcripts[0], transcripts[1]);
    assert_eq!(transcripts[0], transcripts[2]);
    assert_eq!(digests[0], digests[1]);
    assert_eq!(digests[0], digests[2]);
    let (extension_bytes, extension_sha) = serving_extension_metadata(&transcripts[0]);
    assert_eq!(transcripts[0].len(), CG09_EXTENDED_TRANSCRIPT_BYTES);
    assert_eq!(digests[0], CG09_EXTENDED_TRANSCRIPT_SHA256);
    assert_eq!(extension_bytes, CG09_SERVING_EXTENSION_BYTES);
    assert_eq!(extension_sha, CG09_SERVING_EXTENSION_SHA256);
    println!("GB_BC_REPLAY_PARENT_META serving_extension_version={SERVING_EXTENSION_VERSION}");
    println!("GB_BC_REPLAY_PARENT_META serving_extension_bytes={extension_bytes}");
    println!("GB_BC_REPLAY_PARENT_META serving_extension_sha256={extension_sha}");

    for invocation in 1..=3 {
        let output = Command::new(&parent_exe)
            .arg("--exact")
            .arg(CHILD_TEST_NAME)
            .arg("--ignored")
            .arg("--nocapture")
            .env("SEQVEX_GB_REPLAY_CHILD", "1")
            .output()
            .expect("spawn fresh replay child");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        println!(
            "GB_BC_REPLAY_PARENT_META child_invocation={invocation} exit={} stdout_len={} stderr_len={}",
            output.status,
            output.stdout.len(),
            output.stderr.len()
        );
        assert!(
            output.status.success(),
            "child invocation {invocation} failed: {stdout}\n{stderr}"
        );
        let transcript = parse_child_output(&stdout);
        let digest = hex(&sha256(&transcript));
        println!(
            "GB_BC_REPLAY_PARENT_META child_invocation={invocation} bytes={} sha256={digest}",
            transcript.len()
        );
        assert_eq!(
            transcript, transcripts[0],
            "child {invocation} transcript mismatch"
        );
        assert_eq!(digest, digests[0], "child {invocation} digest mismatch");
        transcripts.push(transcript);
        digests.push(digest);
    }
    assert_eq!(transcripts.len(), 6);
    assert!(digests.windows(2).all(|pair| pair[0] == pair[1]));
    println!(
        "GB_BC_REPLAY_PARENT_META comparisons=6 transcript_bytes={} transcript_sha256={} parent_test={}",
        transcripts[0].len(),
        digests[0],
        PARENT_TEST_NAME
    );
}

#[test]
#[ignore = "invoked as fresh-process replay child"]
fn replay_child_probe() {
    assert_eq!(
        env::var("SEQVEX_GB_REPLAY_CHILD").as_deref(),
        Ok("1"),
        "replay_child_probe requires SEQVEX_GB_REPLAY_CHILD=1"
    );
    let first = build_extended_transcript();
    let second = build_extended_transcript();
    assert_eq!(first, second);
    let fixture_digest = hex(&sha256(&fixture_bytes()));
    assert_eq!(fixture_digest, FIXTURE_SHA256);
    assert!(first.len() > CG08_TRAINING_TRANSCRIPT_BYTES);
    let training = &first[..CG08_TRAINING_TRANSCRIPT_BYTES];
    let training_sha = hex(&sha256(training));
    assert_eq!(training_sha, CG08_TRAINING_TRANSCRIPT_SHA256);
    let (extension_bytes, extension_sha) = serving_extension_metadata(&first);
    let (path, exe_sha) = executable_metadata();
    let transcript_sha = hex(&sha256(&first));
    let mut output = String::new();
    output.push_str(&format!("GB_BC_REPLAY_META fixture_id={FIXTURE_ID}\n"));
    output.push_str(&format!(
        "GB_BC_REPLAY_META fixture_sha256={fixture_digest}\n"
    ));
    output.push_str(&format!("GB_BC_REPLAY_META executable_path={path}\n"));
    output.push_str(&format!("GB_BC_REPLAY_META executable_sha256={exe_sha}\n"));
    output.push_str(&format!(
        "GB_BC_REPLAY_META transcript_sha256={transcript_sha}\n"
    ));
    output.push_str(&format!(
        "GB_BC_REPLAY_META training_projection_bytes={CG08_TRAINING_TRANSCRIPT_BYTES}\n"
    ));
    output.push_str(&format!(
        "GB_BC_REPLAY_META training_projection_sha256={training_sha}\n"
    ));
    output.push_str(&format!(
        "GB_BC_REPLAY_META serving_extension_version={SERVING_EXTENSION_VERSION}\n"
    ));
    output.push_str(&format!(
        "GB_BC_REPLAY_META serving_extension_bytes={extension_bytes}\n"
    ));
    output.push_str(&format!(
        "GB_BC_REPLAY_META serving_extension_sha256={extension_sha}\n"
    ));
    output.push_str("GB_BC_REPLAY_META internal_repetitions=2\n");
    output.push_str("GB_BC_REPLAY_TRANSCRIPT_BEGIN\n");
    let hex_data = hex(&first);
    for chunk in hex_data.as_bytes().chunks(96) {
        output.push_str("GB_BC_REPLAY_HEX ");
        output.push_str(std::str::from_utf8(chunk).expect("ascii hex"));
        output.push('\n');
    }
    output.push_str("GB_BC_REPLAY_TRANSCRIPT_END\n");
    print!("{output}");
    println!("GB_BC_REPLAY_META internal_repetition_match=true");
}

fn synthetic_child_stdout(frame: &str, metadata: &[(&str, &str)]) -> String {
    let mut output = String::new();
    output.push_str("running 1 test\n");
    output.push_str("test models::trees::gradient_boosting::classifier::replay_tests::replay_child_probe ... ok\n");
    output.push_str("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n");
    for (key, value) in metadata {
        output.push_str(&format!("GB_BC_REPLAY_META {key}={value}\n"));
    }
    output.push_str(frame);
    output
}

fn valid_synthetic_frame() -> (String, String) {
    let transcript = vec![1u8, 2, 3, 4];
    let digest = hex(&sha256(&transcript));
    let frame =
        "GB_BC_REPLAY_TRANSCRIPT_BEGIN\nGB_BC_REPLAY_HEX 01020304\nGB_BC_REPLAY_TRANSCRIPT_END\n"
            .to_string();
    (frame, digest)
}

#[test]
#[should_panic(expected = "child selected zero/multiple tests")]
fn replay_parser_rejects_zero_selected_tests() {
    let (frame, digest) = valid_synthetic_frame();
    let stdout = synthetic_child_stdout(&frame, &[("transcript_sha256", digest.as_str())])
        .replace("running 1 test", "running 0 tests");
    parse_child_output(&stdout);
}

#[test]
#[should_panic(expected = "empty transcript payload")]
fn replay_parser_rejects_empty_transcript() {
    let stdout = synthetic_child_stdout(
        "GB_BC_REPLAY_TRANSCRIPT_BEGIN\nGB_BC_REPLAY_TRANSCRIPT_END\n",
        &[],
    );
    parse_child_output(&stdout);
}

#[test]
#[should_panic(expected = "malformed transcript hex")]
fn replay_parser_rejects_malformed_transcript_hex() {
    let stdout = synthetic_child_stdout(
        "GB_BC_REPLAY_TRANSCRIPT_BEGIN\nGB_BC_REPLAY_HEX ABC\nGB_BC_REPLAY_TRANSCRIPT_END\n",
        &[],
    );
    parse_child_output(&stdout);
}

#[test]
#[should_panic(expected = "missing transcript end frame")]
fn replay_parser_rejects_truncated_frame() {
    let stdout = synthetic_child_stdout(
        "GB_BC_REPLAY_TRANSCRIPT_BEGIN\nGB_BC_REPLAY_HEX 01020304\n",
        &[],
    );
    parse_child_output(&stdout);
}

#[test]
#[should_panic(expected = "duplicate transcript begin frame")]
fn replay_parser_rejects_duplicate_frame() {
    let stdout = synthetic_child_stdout(
        "GB_BC_REPLAY_TRANSCRIPT_BEGIN\nGB_BC_REPLAY_TRANSCRIPT_BEGIN\nGB_BC_REPLAY_HEX 01\nGB_BC_REPLAY_TRANSCRIPT_END\n",
        &[],
    );
    parse_child_output(&stdout);
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn replay_parser_rejects_fixture_identity_mismatch() {
    let (frame, digest) = valid_synthetic_frame();
    let stdout = synthetic_child_stdout(
        &frame,
        &[
            ("fixture_id", "GB-BC-REPLAY-0.2-1"),
            (
                "fixture_sha256",
                "0000000000000000000000000000000000000000000000000000000000000000",
            ),
            ("transcript_sha256", digest.as_str()),
        ],
    );
    parse_child_output(&stdout);
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn replay_parser_rejects_executable_identity_mismatch() {
    let (frame, digest) = valid_synthetic_frame();
    let stdout = synthetic_child_stdout(
        &frame,
        &[
            ("fixture_id", FIXTURE_ID),
            ("fixture_sha256", FIXTURE_SHA256),
            ("transcript_sha256", digest.as_str()),
            ("executable_path", "/nonexistent/different/executable"),
            (
                "executable_sha256",
                "0000000000000000000000000000000000000000000000000000000000000000",
            ),
        ],
    );
    parse_child_output(&stdout);
}

fn frame_from_bytes(bytes: &[u8]) -> String {
    let mut frame = String::from("GB_BC_REPLAY_TRANSCRIPT_BEGIN\n");
    let hex_data = hex(bytes);
    for chunk in hex_data.as_bytes().chunks(96) {
        frame.push_str("GB_BC_REPLAY_HEX ");
        frame.push_str(std::str::from_utf8(chunk).expect("ascii hex"));
        frame.push('\n');
    }
    frame.push_str("GB_BC_REPLAY_TRANSCRIPT_END\n");
    frame
}

fn synthetic_child_stdout_owned(frame: &str, metadata: &[(String, String)]) -> String {
    let mut output = String::new();
    output.push_str("running 1 test\n");
    output.push_str("test models::trees::gradient_boosting::classifier::replay_tests::replay_child_probe ... ok\n");
    output.push_str("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n");
    for (key, value) in metadata {
        output.push_str(&format!("GB_BC_REPLAY_META {key}={value}\n"));
    }
    output.push_str(frame);
    output
}

fn full_replay_metadata(transcript: &[u8]) -> Vec<(String, String)> {
    let (path, exe_sha) = executable_metadata();
    let training = &transcript[..transcript.len().min(CG08_TRAINING_TRANSCRIPT_BYTES)];
    let (extension_bytes, extension_sha) = if transcript.len() >= CG08_TRAINING_TRANSCRIPT_BYTES {
        let extension = &transcript[CG08_TRAINING_TRANSCRIPT_BYTES..];
        (extension.len(), hex(&sha256(extension)))
    } else {
        (0, hex(&sha256(&[])))
    };
    vec![
        ("fixture_id".to_string(), FIXTURE_ID.to_string()),
        ("fixture_sha256".to_string(), FIXTURE_SHA256.to_string()),
        ("transcript_sha256".to_string(), hex(&sha256(transcript))),
        ("executable_path".to_string(), path),
        ("executable_sha256".to_string(), exe_sha),
        (
            "training_projection_bytes".to_string(),
            CG08_TRAINING_TRANSCRIPT_BYTES.to_string(),
        ),
        (
            "training_projection_sha256".to_string(),
            hex(&sha256(training)),
        ),
        (
            "serving_extension_version".to_string(),
            SERVING_EXTENSION_VERSION.to_string(),
        ),
        (
            "serving_extension_bytes".to_string(),
            extension_bytes.to_string(),
        ),
        ("serving_extension_sha256".to_string(), extension_sha),
    ]
}

#[test]
#[should_panic(expected = "missing serving extension payload")]
fn replay_parser_rejects_stale_training_only_transcript() {
    let training = build_canonical_transcript();
    assert_eq!(training.len(), CG08_TRAINING_TRANSCRIPT_BYTES);
    let frame = frame_from_bytes(&training);
    let metadata = full_replay_metadata(&training);
    let stdout = synthetic_child_stdout_owned(&frame, &metadata);
    parse_child_output(&stdout);
}

#[test]
#[should_panic(expected = "training projection digest mismatch")]
fn replay_parser_rejects_training_projection_mismatch() {
    let mut extended = build_extended_transcript();
    extended[0] ^= 0xff;
    let frame = frame_from_bytes(&extended);
    let mut metadata = full_replay_metadata(&extended);
    // Ensure the metadata's training projection field refers to the canonical
    // constant, isolating the corrupted payload prefix as the failure.
    for entry in &mut metadata {
        if entry.0 == "training_projection_sha256" {
            entry.1 = CG08_TRAINING_TRANSCRIPT_SHA256.to_string();
        }
    }
    let stdout = synthetic_child_stdout_owned(&frame, &metadata);
    parse_child_output(&stdout);
}

#[test]
#[should_panic(expected = "missing serving extension identity")]
fn replay_parser_rejects_missing_serving_extension_metadata() {
    let extended = build_extended_transcript();
    let frame = frame_from_bytes(&extended);
    let (path, exe_sha) = executable_metadata();
    let training = &extended[..CG08_TRAINING_TRANSCRIPT_BYTES];
    let metadata = vec![
        ("fixture_id".to_string(), FIXTURE_ID.to_string()),
        ("fixture_sha256".to_string(), FIXTURE_SHA256.to_string()),
        ("transcript_sha256".to_string(), hex(&sha256(&extended))),
        ("executable_path".to_string(), path),
        ("executable_sha256".to_string(), exe_sha),
        (
            "training_projection_bytes".to_string(),
            CG08_TRAINING_TRANSCRIPT_BYTES.to_string(),
        ),
        (
            "training_projection_sha256".to_string(),
            hex(&sha256(training)),
        ),
    ];
    let stdout = synthetic_child_stdout_owned(&frame, &metadata);
    parse_child_output(&stdout);
}

#[test]
#[should_panic(expected = "serving extension digest mismatch")]
fn replay_parser_rejects_serving_extension_digest_mismatch() {
    let extended = build_extended_transcript();
    let frame = frame_from_bytes(&extended);
    let mut metadata = full_replay_metadata(&extended);
    for entry in &mut metadata {
        if entry.0 == "serving_extension_sha256" {
            entry.1 = "0".repeat(64);
        }
    }
    let stdout = synthetic_child_stdout_owned(&frame, &metadata);
    parse_child_output(&stdout);
}
#[test]
fn extended_serving_transcript_is_frozen_and_preserves_training_projection() {
    let training = build_canonical_transcript();
    assert_eq!(training.len(), CG08_TRAINING_TRANSCRIPT_BYTES);
    assert_eq!(hex(&sha256(&training)), CG08_TRAINING_TRANSCRIPT_SHA256);
    let extended = build_extended_transcript();
    assert_eq!(extended.len(), CG09_EXTENDED_TRANSCRIPT_BYTES);
    assert_eq!(hex(&sha256(&extended)), CG09_EXTENDED_TRANSCRIPT_SHA256);
    assert_eq!(&extended[..CG08_TRAINING_TRANSCRIPT_BYTES], &training[..]);
    let (bytes, sha) = serving_extension_metadata(&extended);
    assert_eq!(bytes, CG09_SERVING_EXTENSION_BYTES);
    assert_eq!(sha, CG09_SERVING_EXTENSION_SHA256);
}
