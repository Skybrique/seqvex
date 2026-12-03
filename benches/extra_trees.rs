//! #122 Extra Trees benchmark: ET-W1 compute evidence.
//!
//! Release: `extra_trees timing` or `extra_trees memory` (explicit argument
//! required). The debug test profile runs a guard-only smoke with bounded
//! fixtures and never records timing or memory evidence.
//!
//! The fixture is deterministic and periodic. It is compute evidence, not
//! statistical/regime, IID/non-IID, time-series, or prediction-quality evidence.
//!
//! Timing windows read allocation totals outside the clock. Peak/retained fields
//! are absolute tracked live bytes (or explicitly named deltas) and include the
//! resident fixtures. `retained_bytes()` is logical node-plus-descriptor payload
//! and is kept separate from the process-wide allocator measurement.

use std::fmt::Write as _;
use std::hint::black_box;
use std::mem::size_of;
use std::time::Instant;

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::foundation::observation::Observation;
use seqvex::models::trees::decision_tree::{
    DecisionTreeNode, DecisionTreeNode64, TreeUnderflowPolicy,
};
use seqvex::models::trees::extra_trees::{ExtraTrees, ExtraTrees64, ExtraTreesSpec};
use sha2::{Digest, Sha256};

#[allow(dead_code)]
mod common;

const SEED: u64 = 0x1220_0000_0000_0001;
const SEED_DEC: u64 = 1_306_043_891_937_443_841;
const FOLD_ID: u16 = 0;
const FEATURES: usize = 8;
const FIT_WINDOWS: usize = 3;
const CONV_WINDOWS: usize = 5;
const PRED_WINDOWS: usize = 20;
const WARM_UPS: usize = 2;
const FIXTURE_F32_SHA256: &str = "e98e9317debf4b90a12e8163d25166feadbd1f951071e51f33e2317d20bfd6bb";
const FIXTURE_F64_SHA256: &str = "8705db09829e1b6b5043a96e83bdcddce97491102b69ed141bbb8fd2fee8dbc3";
const COEFFS: [f32; FEATURES] = [10.0, 5.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625];

#[derive(Clone, Copy)]
struct Config {
    total_rows: usize,
    train_rows: usize,
    probe_rows: usize,
    members: usize,
    k: usize,
    depth: usize,
    min_leaf: usize,
    group: usize,
}

const RELEASE: Config = Config {
    total_rows: 2_048,
    train_rows: 1_536,
    probe_rows: 512,
    members: 8,
    k: 4,
    depth: 8,
    min_leaf: 1,
    group: 32,
};

const DEBUG: Config = Config {
    total_rows: 128,
    train_rows: 96,
    probe_rows: 32,
    members: 2,
    k: 2,
    depth: 4,
    min_leaf: 1,
    group: 32,
};

struct Fixture {
    config: Config,
    train64: Vec<Vector64>,
    train32: Vec<Vector>,
    train_y64: Vec<f64>,
    train_y32: Vec<f32>,
    probe64: Vec<Observation<Vector64>>,
    probe32: Vec<Observation<Vector>>,
    probe_y32: Vec<f32>,
    f32_hash: String,
    f64_hash: String,
}

impl Fixture {
    fn new(config: Config) -> Self {
        assert_eq!(
            config.train_rows + config.probe_rows,
            config.total_rows,
            "fixture split must cover the row count"
        );

        let mut train64 = Vec::with_capacity(config.train_rows);
        let mut train32 = Vec::with_capacity(config.train_rows);
        let mut train_y64 = Vec::with_capacity(config.train_rows);
        let mut train_y32 = Vec::with_capacity(config.train_rows);
        let mut probe64 = Vec::with_capacity(config.probe_rows);
        let mut probe32 = Vec::with_capacity(config.probe_rows);
        let mut probe_y32 = Vec::with_capacity(config.probe_rows);

        for index in 0..config.total_rows {
            let row = feature_row(index);
            let target = target(&row);
            if index < config.train_rows {
                let mut row64 = [0.0_f64; FEATURES];
                for (wide, narrow) in row64.iter_mut().zip(row) {
                    *wide = f64::from(narrow);
                }
                train64.push(Vector64::from_slice(&row64));
                train32.push(Vector::from_slice(&row));
                train_y32.push(target);
                train_y64.push(f64::from(target));
            } else {
                let mut row64 = [0.0_f64; FEATURES];
                for (wide, narrow) in row64.iter_mut().zip(row) {
                    *wide = f64::from(narrow);
                }
                probe64.push(Observation::new(Vector64::from_slice(&row64)));
                probe32.push(Observation::new(Vector::from_slice(&row)));
                probe_y32.push(target);
            }
        }

        let mut fixture = Self {
            config,
            train64,
            train32,
            train_y64,
            train_y32,
            probe64,
            probe32,
            probe_y32,
            f32_hash: String::new(),
            f64_hash: String::new(),
        };
        fixture.f32_hash = hash_fixture(&fixture, false);
        fixture.f64_hash = hash_fixture(&fixture, true);
        fixture
    }
}

fn feature_row(index: usize) -> [f32; FEATURES] {
    let mut row = [0.0_f32; FEATURES];
    for (feature, value) in row.iter_mut().enumerate() {
        let raw = ((index * 131 + feature * 977) % 1009) as f32;
        *value = raw / 1008.0_f32;
    }
    row
}

fn target(row: &[f32; FEATURES]) -> f32 {
    let mut acc = 0.0_f32;
    for (coefficient, value) in COEFFS.iter().zip(row) {
        let product = *coefficient * *value;
        acc += product;
    }
    acc
}

fn hash_fixture(fixture: &Fixture, wide: bool) -> String {
    let mut hasher = Sha256::new();
    if wide {
        hasher.update(b"seqvex-et-w1-fixture-f64-v1\0");
    } else {
        hasher.update(b"seqvex-et-w1-fixture-v1\0");
    }
    hasher.update(SEED.to_le_bytes());
    hasher.update((fixture.config.train_rows as u64).to_le_bytes());
    hasher.update((fixture.config.probe_rows as u64).to_le_bytes());
    hasher.update((FEATURES as u64).to_le_bytes());

    if wide {
        for row in &fixture.train64 {
            for value in row.as_slice() {
                hasher.update(value.to_le_bytes());
            }
        }
        for value in &fixture.train_y64 {
            hasher.update(value.to_le_bytes());
        }
        for observation in &fixture.probe64 {
            for value in observation.value().as_slice() {
                hasher.update(value.to_le_bytes());
            }
        }
        for value in &fixture.probe_y32 {
            hasher.update(f64::from(*value).to_le_bytes());
        }
    } else {
        for row in &fixture.train32 {
            for value in row.as_slice() {
                hasher.update(value.to_le_bytes());
            }
        }
        for value in &fixture.train_y32 {
            hasher.update(value.to_le_bytes());
        }
        for observation in &fixture.probe32 {
            for value in observation.value().as_slice() {
                hasher.update(value.to_le_bytes());
            }
        }
        for value in &fixture.probe_y32 {
            hasher.update(value.to_le_bytes());
        }
    }

    to_hex(hasher.finalize().as_ref())
}

fn to_hex(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut output, "{byte:02x}").expect("hex formatting");
    }
    output
}

fn spec(config: &Config) -> ExtraTreesSpec {
    ExtraTreesSpec::new(
        config.members,
        config.k,
        config.depth,
        config.min_leaf,
        SEED,
        FOLD_ID,
    )
}

fn fit_a(fixture: &Fixture, spec: &ExtraTreesSpec) -> ExtraTrees64 {
    ExtraTrees64::fit_f64(&fixture.train64, &fixture.train_y64, spec).expect("Extra Trees A fit")
}

fn fit_c(fixture: &Fixture, spec: &ExtraTreesSpec) -> ExtraTrees {
    ExtraTrees::fit_f32(&fixture.train32, &fixture.train_y32, spec).expect("Extra Trees C fit")
}

fn node_counts_64(model: &ExtraTrees64) -> (usize, usize, usize) {
    let mut nodes = 0;
    let mut splits = 0;
    let mut leaves = 0;
    for member in model.members() {
        nodes += member.nodes().len();
        for node in member.nodes() {
            match node {
                DecisionTreeNode64::Split { .. } => splits += 1,
                DecisionTreeNode64::Leaf { .. } => leaves += 1,
            }
        }
    }
    (nodes, splits, leaves)
}

fn node_counts_32(model: &ExtraTrees) -> (usize, usize, usize) {
    let mut nodes = 0;
    let mut splits = 0;
    let mut leaves = 0;
    for member in model.members() {
        nodes += member.nodes().len();
        for node in member.nodes() {
            match node {
                DecisionTreeNode::Split { .. } => splits += 1,
                DecisionTreeNode::Leaf { .. } => leaves += 1,
            }
        }
    }
    (nodes, splits, leaves)
}

fn retained_expected_64(nodes: usize, members: usize) -> usize {
    nodes * size_of::<DecisionTreeNode64>() + members * 3 * size_of::<usize>()
}

fn retained_expected_32(nodes: usize, members: usize) -> usize {
    nodes * size_of::<DecisionTreeNode>() + members * 3 * size_of::<usize>()
}

#[derive(Debug, PartialEq, Eq)]
enum NodeBits {
    Split {
        feature_index: usize,
        threshold_bits: u64,
        left: usize,
        right: usize,
    },
    Leaf {
        value_bits: u64,
    },
}

fn snapshot_a_nodes(model: &ExtraTrees64) -> Vec<Vec<NodeBits>> {
    model
        .members()
        .iter()
        .map(|member| {
            member
                .nodes()
                .iter()
                .map(|node| match node {
                    DecisionTreeNode64::Split {
                        feature_index,
                        threshold,
                        left,
                        right,
                    } => NodeBits::Split {
                        feature_index: *feature_index,
                        threshold_bits: threshold.to_bits(),
                        left: *left,
                        right: *right,
                    },
                    DecisionTreeNode64::Leaf { value } => NodeBits::Leaf {
                        value_bits: value.to_bits(),
                    },
                })
                .collect()
        })
        .collect()
}

fn assert_fixture(fixture: &Fixture, exact_hashes: bool) {
    assert_eq!(fixture.train64.len(), fixture.config.train_rows);
    assert_eq!(fixture.train32.len(), fixture.config.train_rows);
    assert_eq!(fixture.probe64.len(), fixture.config.probe_rows);
    assert_eq!(fixture.probe32.len(), fixture.config.probe_rows);
    assert_eq!(fixture.probe_y32.len(), fixture.config.probe_rows);
    assert!(fixture.train64.iter().all(|row| {
        row.len() == FEATURES && row.as_slice().iter().all(|value| value.is_finite())
    }));
    assert!(fixture.train32.iter().all(|row| {
        row.len() == FEATURES && row.as_slice().iter().all(|value| value.is_finite())
    }));
    assert!(fixture.train_y64.iter().all(|value| value.is_finite()));
    assert!(fixture.train_y32.iter().all(|value| value.is_finite()));

    if exact_hashes {
        assert_eq!(
            fixture.f32_hash, FIXTURE_F32_SHA256,
            "release fixture f32 hash mismatch"
        );
        assert_eq!(
            fixture.f64_hash, FIXTURE_F64_SHA256,
            "release fixture f64 hash mismatch"
        );
        println!(
            "et_guard name=fixture_hashes status=pass fixture_f32_sha256={} fixture_f64_sha256={}",
            fixture.f32_hash, fixture.f64_hash
        );
    } else {
        println!(
            "et_guard name=fixture status=pass rows={}",
            fixture.config.total_rows
        );
    }
}

fn assert_fit_a(model: &ExtraTrees64, members: usize) {
    model.validate().expect("A validate");
    assert_eq!(model.feature_dimension(), FEATURES);
    assert_eq!(model.members().len(), members);
    assert!(
        model
            .members()
            .iter()
            .all(|member| !member.nodes().is_empty())
    );
    let (nodes, splits, leaves) = node_counts_64(model);
    assert!(splits > 0, "A forest must contain at least one split");
    assert!(leaves > 0, "A forest must contain at least one leaf");
    let expected = retained_expected_64(nodes, model.members().len());
    assert_eq!(model.retained_bytes(), expected, "A retained bytes");
    println!(
        "et_guard name=fit_a status=pass members={} nodes={nodes} splits={splits} leaves={leaves} retained_reported={} retained_expected={expected}",
        model.members().len(),
        model.retained_bytes()
    );
}

fn assert_fit_c(model: &ExtraTrees, members: usize) {
    model.validate().expect("C validate");
    assert_eq!(model.feature_dimension(), FEATURES);
    assert_eq!(model.members().len(), members);
    assert!(
        model
            .members()
            .iter()
            .all(|member| !member.nodes().is_empty())
    );
    let (nodes, splits, leaves) = node_counts_32(model);
    assert!(splits > 0, "C forest must contain at least one split");
    assert!(leaves > 0, "C forest must contain at least one leaf");
    let expected = retained_expected_32(nodes, model.members().len());
    assert_eq!(model.retained_bytes(), expected, "C retained bytes");
    println!(
        "et_guard name=fit_c status=pass members={} nodes={nodes} splits={splits} leaves={leaves} retained_reported={} retained_expected={expected}",
        model.members().len(),
        model.retained_bytes()
    );
}

fn assert_b_conversion(source: &ExtraTrees64, converted: &ExtraTrees) {
    converted.validate().expect("B validate");
    assert_eq!(source.feature_dimension(), converted.feature_dimension());
    assert_eq!(source.members().len(), converted.members().len());
    for (member, (source_member, converted_member)) in
        source.members().iter().zip(converted.members()).enumerate()
    {
        assert_eq!(
            source_member.nodes().len(),
            converted_member.nodes().len(),
            "member {member} node count"
        );
        for (index, (source_node, converted_node)) in source_member
            .nodes()
            .iter()
            .zip(converted_member.nodes())
            .enumerate()
        {
            match (source_node, converted_node) {
                (
                    DecisionTreeNode64::Split {
                        feature_index: source_feature,
                        threshold: source_threshold,
                        left: source_left,
                        right: source_right,
                    },
                    DecisionTreeNode::Split {
                        feature_index: converted_feature,
                        threshold: converted_threshold,
                        left: converted_left,
                        right: converted_right,
                    },
                ) => {
                    assert_eq!(
                        source_feature, converted_feature,
                        "member {member} node {index}"
                    );
                    assert_eq!(source_left, converted_left, "member {member} node {index}");
                    assert_eq!(
                        source_right, converted_right,
                        "member {member} node {index}"
                    );
                    assert_eq!(
                        (*source_threshold as f32).to_bits(),
                        converted_threshold.to_bits(),
                        "member {member} node {index} threshold"
                    );
                }
                (
                    DecisionTreeNode64::Leaf {
                        value: source_value,
                    },
                    DecisionTreeNode::Leaf {
                        value: converted_value,
                    },
                ) => {
                    assert_eq!(
                        (*source_value as f32).to_bits(),
                        converted_value.to_bits(),
                        "member {member} node {index} leaf"
                    );
                }
                _ => panic!("member {member} node {index} variant changed during conversion"),
            }
        }
    }
    let (nodes, _, _) = node_counts_32(converted);
    let expected = retained_expected_32(nodes, converted.members().len());
    assert_eq!(converted.retained_bytes(), expected, "B retained bytes");
    println!(
        "et_guard name=b_conversion status=pass members={} nodes={nodes} retained_reported={} retained_expected={expected}",
        converted.members().len(),
        converted.retained_bytes()
    );
}

fn scalar_a(model: &ExtraTrees64, probes: &[Observation<Vector64>]) -> Vec<f64> {
    probes
        .iter()
        .map(|observation| {
            model
                .predict(observation.value())
                .expect("A scalar prediction")
        })
        .collect()
}

fn scalar_32(model: &ExtraTrees, probes: &[Observation<Vector>]) -> Vec<f32> {
    probes
        .iter()
        .map(|observation| {
            model
                .predict(observation.value())
                .expect("f32 scalar prediction")
        })
        .collect()
}

fn assert_serving_a(model: &ExtraTrees64, probes: &[Observation<Vector64>], group: usize) {
    let scalar = scalar_a(model, probes);
    assert!(scalar.iter().all(|value| value.is_finite()));
    let scalar_bits: Vec<u64> = scalar.iter().map(|value| value.to_bits()).collect();
    let repeated_bits: Vec<u64> = scalar_a(model, probes)
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        scalar_bits, repeated_bits,
        "A scalar prediction determinism"
    );

    let mut grouped_bits = Vec::with_capacity(probes.len());
    let mut offset = 0;
    for chunk in probes.chunks(group) {
        let values = model
            .predict_batch(chunk, chunk.len())
            .expect("A grouped prediction");
        assert_eq!(values.len(), chunk.len(), "A grouped length");
        for (index, value) in values.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                scalar_bits[offset + index],
                "A scalar/grouped row {}",
                offset + index
            );
        }
        grouped_bits.extend(values.iter().map(|value| value.to_bits()));
        offset += chunk.len();
    }
    assert_eq!(offset, probes.len());
    assert_eq!(scalar_bits, grouped_bits, "A grouped repeat");
    println!(
        "et_guard name=serving_a status=pass probes={} group={group}",
        probes.len()
    );
}

fn assert_serving_32(
    model: &ExtraTrees,
    probes: &[Observation<Vector>],
    group: usize,
    label: &str,
) {
    let scalar = scalar_32(model, probes);
    assert!(scalar.iter().all(|value| value.is_finite()));
    let scalar_bits: Vec<u32> = scalar.iter().map(|value| value.to_bits()).collect();
    let repeated_bits: Vec<u32> = scalar_32(model, probes)
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        scalar_bits, repeated_bits,
        "{label} scalar prediction determinism"
    );

    let mut grouped_bits = Vec::with_capacity(probes.len());
    let mut offset = 0;
    for chunk in probes.chunks(group) {
        let values = model
            .predict_batch(chunk, chunk.len())
            .expect("f32 grouped prediction");
        assert_eq!(values.len(), chunk.len(), "{label} grouped length");
        for (index, value) in values.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                scalar_bits[offset + index],
                "{label} scalar/grouped row {}",
                offset + index
            );
        }
        grouped_bits.extend(values.iter().map(|value| value.to_bits()));
        offset += chunk.len();
    }
    assert_eq!(offset, probes.len());
    assert_eq!(scalar_bits, grouped_bits, "{label} grouped repeat");
    println!(
        "et_guard name=serving_{} status=pass probes={} group={group}",
        label.to_ascii_lowercase(),
        probes.len()
    );
}

fn record_prediction_differences(
    fixture: &Fixture,
    a: &ExtraTrees64,
    b: &ExtraTrees,
    c: &ExtraTrees,
) {
    let a_values = scalar_a(a, &fixture.probe64);
    let b_values = scalar_32(b, &fixture.probe32);
    let c_values = scalar_32(c, &fixture.probe32);

    let ab_bits = a_values
        .iter()
        .zip(&b_values)
        .filter(|(a_value, b_value)| (**a_value as f32).to_bits() != b_value.to_bits())
        .count();
    let ab_max = a_values
        .iter()
        .zip(&b_values)
        .map(|(a_value, b_value)| (*a_value - f64::from(*b_value)).abs())
        .fold(0.0_f64, f64::max);
    println!("et_guard name=ab_difference status=pass bit_diff={ab_bits} max_abs={ab_max:.9}");

    let ac_bits = a_values
        .iter()
        .zip(&c_values)
        .filter(|(a_value, c_value)| (**a_value as f32).to_bits() != c_value.to_bits())
        .count();
    let ac_max = a_values
        .iter()
        .zip(&c_values)
        .map(|(a_value, c_value)| (*a_value - f64::from(*c_value)).abs())
        .fold(0.0_f64, f64::max);
    println!("et_guard name=ac_difference status=pass bit_diff={ac_bits} max_abs={ac_max:.9}");
}

fn run_guards(
    fixture: &Fixture,
    a: &ExtraTrees64,
    b: &ExtraTrees,
    c: &ExtraTrees,
    exact_hashes: bool,
) {
    assert_fixture(fixture, exact_hashes);
    assert_fit_a(a, fixture.config.members);
    assert_fit_c(c, fixture.config.members);
    assert_b_conversion(a, b);

    let before_nodes = snapshot_a_nodes(a);
    let before_predictions: Vec<u64> = scalar_a(a, &fixture.probe64)
        .iter()
        .map(|value| value.to_bits())
        .collect();
    let converted = a
        .to_serving_f32(TreeUnderflowPolicy::Reject)
        .expect("guard conversion");
    assert_eq!(
        before_nodes,
        snapshot_a_nodes(a),
        "live A node bits changed during conversion"
    );
    let after_predictions: Vec<u64> = scalar_a(a, &fixture.probe64)
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        before_predictions, after_predictions,
        "live A predictions changed during conversion"
    );
    assert_b_conversion(a, &converted);
    drop(converted);
    println!("et_guard name=live_a_snapshot status=pass");

    assert_serving_a(a, &fixture.probe64, fixture.config.group);
    assert_serving_32(b, &fixture.probe32, fixture.config.group, "B");
    assert_serving_32(c, &fixture.probe32, fixture.config.group, "C");
    record_prediction_differences(fixture, a, b, c);
    println!("et_guard name=guards status=pass");
}

fn print_workload(fixture: &Fixture) {
    println!(
        "et_workload workload=ET-W1 evidence_class=compute fixture_kind=periodic-synthetic seed_hex=0x{SEED:016x} seed_dec={SEED_DEC} fixture_f32_sha256={} fixture_f64_sha256={} node_size_a_bytes={} node_size_bc_bytes={} descriptor_bytes={}",
        fixture.f32_hash,
        fixture.f64_hash,
        size_of::<DecisionTreeNode64>(),
        size_of::<DecisionTreeNode>(),
        3 * size_of::<usize>(),
    );
}

fn measure_fit<T>(
    profile: &str,
    rows: usize,
    members: usize,
    node_size: usize,
    mut fit: impl FnMut() -> T,
    mut stats: impl FnMut(&T) -> (usize, usize),
) {
    for _ in 0..WARM_UPS {
        drop(black_box(fit()));
    }
    for window in 0..FIT_WINDOWS {
        let (start_requests, start_bytes) = common::allocation_totals();
        let start = Instant::now();
        let model = fit();
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        let (end_requests, end_bytes) = common::allocation_totals();
        let (nodes, retained_reported) = stats(&model);
        let retained_expected = nodes * node_size + members * 3 * size_of::<usize>();
        drop(black_box(model));
        println!(
            "et_fit_window key=fit:{profile}:{window} profile={profile} window={window} elapsed_ns={elapsed_ns} calls=1 rows={rows} members={members} nodes={nodes} retained_reported={retained_reported} retained_expected={retained_expected} alloc_requests_delta={} alloc_requested_bytes_delta={}",
            end_requests
                .checked_sub(start_requests)
                .expect("allocation request totals must be monotonic"),
            end_bytes
                .checked_sub(start_bytes)
                .expect("allocated byte totals must be monotonic"),
        );
    }
}

fn measure_conversion(source: &ExtraTrees64) {
    for _ in 0..WARM_UPS {
        drop(black_box(
            source
                .to_serving_f32(TreeUnderflowPolicy::Reject)
                .expect("conversion warm-up"),
        ));
    }
    let (source_nodes, _, _) = node_counts_64(source);
    let source_retained = source.retained_bytes();
    for window in 0..CONV_WINDOWS {
        let (start_requests, start_bytes) = common::allocation_totals();
        let start = Instant::now();
        let converted = source
            .to_serving_f32(TreeUnderflowPolicy::Reject)
            .expect("conversion window");
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        let (end_requests, end_bytes) = common::allocation_totals();
        let (target_nodes, _, _) = node_counts_32(&converted);
        let target_retained = converted.retained_bytes();
        drop(black_box(converted));
        println!(
            "et_convert_window key=convert:{window} source=A target=B window={window} elapsed_ns={elapsed_ns} calls=1 rows=0 source_nodes={source_nodes} target_nodes={target_nodes} source_retained={source_retained} target_retained={target_retained} alloc_requests_delta={} alloc_requested_bytes_delta={}",
            end_requests
                .checked_sub(start_requests)
                .expect("allocation request totals must be monotonic"),
            end_bytes
                .checked_sub(start_bytes)
                .expect("allocated byte totals must be monotonic"),
        );
    }
}

fn measure_predict(
    profile: &str,
    mode: &str,
    batch: usize,
    rows: usize,
    calls: usize,
    mut body: impl FnMut(),
) {
    for _ in 0..WARM_UPS {
        body();
    }
    for window in 0..PRED_WINDOWS {
        let (start_requests, start_bytes) = common::allocation_totals();
        let start = Instant::now();
        body();
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        let (end_requests, end_bytes) = common::allocation_totals();
        println!(
            "et_predict_window key=predict:{profile}:{mode}:{window} profile={profile} mode={mode} batch={batch} window={window} elapsed_ns={elapsed_ns} calls={calls} rows={rows} alloc_requests_delta={} alloc_requested_bytes_delta={}",
            end_requests
                .checked_sub(start_requests)
                .expect("allocation request totals must be monotonic"),
            end_bytes
                .checked_sub(start_bytes)
                .expect("allocated byte totals must be monotonic"),
        );
    }
}

fn run_timing() {
    let fixture = Fixture::new(RELEASE);
    let spec = spec(&RELEASE);
    let a = fit_a(&fixture, &spec);
    let b = a
        .to_serving_f32(TreeUnderflowPolicy::Reject)
        .expect("B conversion");
    let c = fit_c(&fixture, &spec);
    run_guards(&fixture, &a, &b, &c, true);
    print_workload(&fixture);

    let rows = fixture.config.train_rows;
    let members = fixture.config.members;
    measure_fit(
        "A",
        rows,
        members,
        size_of::<DecisionTreeNode64>(),
        || fit_a(&fixture, &spec),
        |model| {
            let (nodes, _, _) = node_counts_64(model);
            (nodes, model.retained_bytes())
        },
    );
    measure_fit(
        "C",
        rows,
        members,
        size_of::<DecisionTreeNode>(),
        || fit_c(&fixture, &spec),
        |model| {
            let (nodes, _, _) = node_counts_32(model);
            (nodes, model.retained_bytes())
        },
    );
    measure_conversion(&a);

    let probes = fixture.probe64.len();
    measure_predict("A", "scalar", 1, probes, probes, || {
        for observation in &fixture.probe64 {
            black_box(a.predict(observation.value()).expect("A scalar"));
        }
    });
    let group_calls = probes.div_ceil(fixture.config.group);
    measure_predict(
        "A",
        "group",
        fixture.config.group,
        probes,
        group_calls,
        || {
            for chunk in fixture.probe64.chunks(fixture.config.group) {
                black_box(a.predict_batch(chunk, chunk.len()).expect("A grouped"));
            }
        },
    );
    let probes32 = fixture.probe32.len();
    measure_predict("B", "scalar", 1, probes32, probes32, || {
        for observation in &fixture.probe32 {
            black_box(b.predict(observation.value()).expect("B scalar"));
        }
    });
    measure_predict(
        "B",
        "group",
        fixture.config.group,
        probes32,
        probes32.div_ceil(fixture.config.group),
        || {
            for chunk in fixture.probe32.chunks(fixture.config.group) {
                black_box(b.predict_batch(chunk, chunk.len()).expect("B grouped"));
            }
        },
    );
    measure_predict("C", "scalar", 1, probes32, probes32, || {
        for observation in &fixture.probe32 {
            black_box(c.predict(observation.value()).expect("C scalar"));
        }
    });
    measure_predict(
        "C",
        "group",
        fixture.config.group,
        probes32,
        probes32.div_ceil(fixture.config.group),
        || {
            for chunk in fixture.probe32.chunks(fixture.config.group) {
                black_box(c.predict_batch(chunk, chunk.len()).expect("C grouped"));
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn print_memory_line(
    case: &str,
    profile: &str,
    empty_baseline: u64,
    fixture_baseline: u64,
    start_live: u64,
    peak_abs: u64,
    retained_after_old_drop: u64,
    logical_retained: usize,
    nodes: usize,
    members: usize,
) {
    println!(
        "et_mem case={case} profile={profile} empty_baseline_live={empty_baseline} fixture_baseline_live={fixture_baseline} start_live={start_live} peak_abs={peak_abs} peak_fit_delta={} peak_replacement_delta={} retained_after_old_drop_abs={retained_after_old_drop} post_release_delta={} logical_retained_bytes={logical_retained} nodes={nodes} members={members} node_size_a_bytes={} node_size_bc_bytes={} descriptor_bytes={}",
        peak_abs.saturating_sub(fixture_baseline),
        peak_abs.saturating_sub(start_live),
        retained_after_old_drop.saturating_sub(fixture_baseline),
        size_of::<DecisionTreeNode64>(),
        size_of::<DecisionTreeNode>(),
        3 * size_of::<usize>(),
    );
}

fn run_memory() {
    let empty_baseline = common::live_bytes();
    let fixture = Fixture::new(RELEASE);
    let spec = spec(&RELEASE);

    {
        let a = fit_a(&fixture, &spec);
        let b = a
            .to_serving_f32(TreeUnderflowPolicy::Reject)
            .expect("guard B");
        let c = fit_c(&fixture, &spec);
        run_guards(&fixture, &a, &b, &c, true);
    }
    let fixture_baseline = common::live_bytes();
    print_workload(&fixture);

    let members = fixture.config.members;

    // A isolated fit.
    common::reset_peak();
    let start_live = common::live_bytes();
    let a = fit_a(&fixture, &spec);
    let peak_abs = common::peak_bytes();
    let (nodes, _, _) = node_counts_64(&a);
    let retained = a.retained_bytes();
    drop(a);
    let after_drop = common::live_bytes();
    print_memory_line(
        "a_isolated_fit",
        "A",
        empty_baseline,
        fixture_baseline,
        start_live,
        peak_abs,
        after_drop,
        retained,
        nodes,
        members,
    );

    // A refit replacement with the old A live.
    let mut active_a = fit_a(&fixture, &spec);
    common::reset_peak();
    let start_live = common::live_bytes();
    let candidate_a = fit_a(&fixture, &spec);
    let peak_abs = common::peak_bytes();
    let old_a = std::mem::replace(&mut active_a, candidate_a);
    drop(old_a);
    let after_drop = common::live_bytes();
    let (nodes, _, _) = node_counts_64(&active_a);
    let retained = active_a.retained_bytes();
    drop(active_a);
    print_memory_line(
        "a_refit_replacement",
        "A",
        empty_baseline,
        fixture_baseline,
        start_live,
        peak_abs,
        after_drop,
        retained,
        nodes,
        members,
    );

    // C isolated fit.
    common::reset_peak();
    let start_live = common::live_bytes();
    let c = fit_c(&fixture, &spec);
    let peak_abs = common::peak_bytes();
    let (nodes, _, _) = node_counts_32(&c);
    let retained = c.retained_bytes();
    drop(c);
    let after_drop = common::live_bytes();
    print_memory_line(
        "c_isolated_fit",
        "C",
        empty_baseline,
        fixture_baseline,
        start_live,
        peak_abs,
        after_drop,
        retained,
        nodes,
        members,
    );

    // C refit replacement with the old C live.
    let mut active_c = fit_c(&fixture, &spec);
    common::reset_peak();
    let start_live = common::live_bytes();
    let candidate_c = fit_c(&fixture, &spec);
    let peak_abs = common::peak_bytes();
    let old_c = std::mem::replace(&mut active_c, candidate_c);
    drop(old_c);
    let after_drop = common::live_bytes();
    let (nodes, _, _) = node_counts_32(&active_c);
    let retained = active_c.retained_bytes();
    drop(active_c);
    print_memory_line(
        "c_refit_replacement",
        "C",
        empty_baseline,
        fixture_baseline,
        start_live,
        peak_abs,
        after_drop,
        retained,
        nodes,
        members,
    );

    // B replacement: old B lives through candidate A fit and A-to-B conversion.
    let a_source = fit_a(&fixture, &spec);
    let old_b = a_source
        .to_serving_f32(TreeUnderflowPolicy::Reject)
        .expect("old B");
    drop(a_source);
    let start_live = common::live_bytes();

    common::reset_peak();
    let candidate_a = fit_a(&fixture, &spec);
    let peak_fit_with_old_b = common::peak_bytes();

    common::reset_peak();
    let candidate_b = candidate_a
        .to_serving_f32(TreeUnderflowPolicy::Reject)
        .expect("candidate B");
    let peak_conversion_with_old_b_and_a = common::peak_bytes();

    drop(old_b);
    let live_after_old_b_drop = common::live_bytes();
    drop(candidate_a);
    let final_b_only = common::live_bytes();
    let (nodes, _, _) = node_counts_32(&candidate_b);
    let retained = candidate_b.retained_bytes();
    drop(candidate_b);

    let replacement_peak = peak_fit_with_old_b.max(peak_conversion_with_old_b_and_a);
    println!(
        "et_mem case=b_replacement profile=B empty_baseline_live={empty_baseline} fixture_baseline_live={fixture_baseline} start_live={start_live} peak_fit_with_old_b_abs={peak_fit_with_old_b} peak_conversion_with_old_b_and_a_abs={peak_conversion_with_old_b_and_a} replacement_peak_abs={replacement_peak} peak_replacement_delta={} live_after_old_b_drop_abs={live_after_old_b_drop} final_b_only_abs={final_b_only} final_b_only_delta={} logical_retained_bytes={retained} nodes={nodes} members={members} node_size_a_bytes={} node_size_bc_bytes={} descriptor_bytes={}",
        replacement_peak.saturating_sub(start_live),
        final_b_only.saturating_sub(fixture_baseline),
        size_of::<DecisionTreeNode64>(),
        size_of::<DecisionTreeNode>(),
        3 * size_of::<usize>(),
    );

    drop(fixture);
    let all_drop = common::live_bytes();
    println!(
        "et_mem case=all_drop empty_baseline_live={empty_baseline} all_drop_abs={all_drop} all_drop_delta={}",
        all_drop.saturating_sub(empty_baseline)
    );
}

fn run_debug_smoke() {
    let fixture = Fixture::new(DEBUG);
    let spec = spec(&DEBUG);
    let a = fit_a(&fixture, &spec);
    let b = a
        .to_serving_f32(TreeUnderflowPolicy::Reject)
        .expect("debug B");
    let c = fit_c(&fixture, &spec);
    run_guards(&fixture, &a, &b, &c, false);
    println!(
        "et_debug_smoke rows={} train={} probes={} features={} members={} k={} depth={} min_leaf={} group={}",
        fixture.config.total_rows,
        fixture.config.train_rows,
        fixture.config.probe_rows,
        FEATURES,
        fixture.config.members,
        fixture.config.k,
        fixture.config.depth,
        fixture.config.min_leaf,
        fixture.config.group,
    );
}

fn usage() -> ! {
    eprintln!("usage: extra_trees timing|memory");
    std::process::exit(2);
}

fn main() {
    if cfg!(debug_assertions) {
        run_debug_smoke();
        return;
    }

    let mut args = std::env::args().skip(1);
    let mode = args.next();
    if args.next().is_some() {
        usage();
    }
    match mode.as_deref() {
        Some("timing") => run_timing(),
        Some("memory") => run_memory(),
        _ => usage(),
    }
}
