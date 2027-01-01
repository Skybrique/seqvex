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
use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};

use super::build::{
    ClassifierCandidateTrace, ClassifierFeatureTrace, ClassifierLeafTrace, ClassifierNodeTrace,
};
use super::error::GradientBoostingClassifierError;
use super::fit::{
    AuditFitTrace, AuditRoundRecord, AuditStageSnapshot, FitReport, RoundWinner,
    fit_with_audit_trace_f32, fit_with_audit_trace_f64,
};
use super::spec::{GradientBoostingClassifierSpec32, GradientBoostingClassifierSpec64};
use super::work::WorkDebitRecord;

const FIXTURE_ID: &str = "GB-BC-REPLAY-0.2-1";
const FIXTURE_SHA256: &str = "a90ccc337c85c2416880745b063e61358cd438309e3f5e0837c4726b92992c3d";
const CHILD_TEST_NAME: &str =
    "models::trees::gradient_boosting::classifier::replay_tests::replay_child_probe";
const PARENT_TEST_NAME: &str = "models::trees::gradient_boosting::classifier::replay_tests::gradient_boosting_classifier_replay_in_process_and_fresh_processes";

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
        }
    }
    assert_eq!(fixture_id.as_deref(), Some(FIXTURE_ID));
    assert_eq!(fixture_sha.as_deref(), Some(FIXTURE_SHA256));
    assert_eq!(transcript_sha.as_deref(), Some(digest.as_str()));
    let (parent_exe, parent_sha) = executable_metadata();
    assert_eq!(child_exe.as_deref(), Some(parent_exe.as_str()));
    assert_eq!(child_exe_sha.as_deref(), Some(parent_sha.as_str()));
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
    let (parent_exe, parent_sha) = executable_metadata();
    println!("GB_BC_REPLAY_PARENT_META executable_path={parent_exe}");
    println!("GB_BC_REPLAY_PARENT_META executable_sha256={parent_sha}");

    let mut transcripts = Vec::new();
    let mut digests = Vec::new();
    for repetition in 1..=3 {
        let transcript = build_canonical_transcript();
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
    let first = build_canonical_transcript();
    let second = build_canonical_transcript();
    assert_eq!(first, second);
    let fixture_digest = hex(&sha256(&fixture_bytes()));
    assert_eq!(fixture_digest, FIXTURE_SHA256);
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
