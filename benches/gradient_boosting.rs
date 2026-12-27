//! #131 Gradient boosting benchmark: GB-W1 compute and memory evidence.
//!
//! Release: `gradient_boosting timing` or `gradient_boosting memory` (explicit
//! argument required). The debug test profile runs a guard-only smoke with
//! bounded fixtures and never records timing or memory evidence.
//!
//! Proposed fixture, because the approved T3.5 records leave GB workload values
//! open: release 2,048 rows (1,536 train / 512 probe), 8 features, 50 rounds,
//! depth 5, 32 leaves, minimum leaf 4, lambda 1.0, gamma 0.0, learning rate
//! 0.1, group 32. It fits the default limits with margin: 2,048 <= 2^20 rows,
//! 8 <= 512 features, 50 <= 4,096 rounds, depth 5 <= 32, 32 <= 65,536 leaves,
//! at most 50 * 63 = 3,150 cumulative nodes <= 2^20, roughly 0.1 MiB logical
//! retained <= 64 MiB, 512 <= 65,536 predictions, and the 1<<30 work budget is
//! far above the T3.4 50/5/32 fit on 283 rows; it is the same 2048/1536/512/8
//! shape as the #122 Extra Trees fixture, so the comparison remains comparable.
//! Timed execution remains separately authorized.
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
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};
use seqvex::models::trees::gradient_boosting::{
    GradientBoosting, GradientBoosting64, GradientBoostingSpec32, GradientBoostingSpec64, fit_f32,
    fit_f64,
};
use sha2::{Digest, Sha256};

#[allow(dead_code)]
mod common;

const SEED: u64 = 0x1350_0000_0000_0001;
const SEED_DEC: u64 = 1_391_612_284_857_483_265;
const FEATURES: usize = 8;
const FIT_WINDOWS: usize = 3;
const CONV_WINDOWS: usize = 5;
const PRED_WINDOWS: usize = 20;
const WARM_UPS: usize = 2;
const FIXTURE_F32_SHA256: &str = "f815ccc2cd8542edddd19a1d057fb1dea03fd0fcf80925916003d23c5bd30260";
const FIXTURE_F64_SHA256: &str = "1c4357e1e1aadc7c4799d6d8cb118b0bd810787dbe3beb647325517926a60f8b";
const COEFFS: [f32; FEATURES] = [10.0, 5.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625];

// Pilot (W1-W4) scaling controls. The original `timing`/`memory` modes keep
// their 1<<30 budget; only the pilot modes use the declared 4 GiB-scale budget.
const PILOT_MAX_WORK: u64 = 4_294_967_296;
const PILOT_PROBE_ROWS: usize = 512;
const DEFAULT_PROFILE_FITS: usize = 30;
const MAX_PILOT_ROWS: usize = 1 << 20;

fn pilot_rows_valid(rows: usize) -> bool {
    rows >= 2 * RELEASE.min_samples_leaf
        && rows
            .checked_add(PILOT_PROBE_ROWS)
            .is_some_and(|total| total <= MAX_PILOT_ROWS)
}

#[derive(Clone, Copy)]
struct Config {
    total_rows: usize,
    train_rows: usize,
    probe_rows: usize,
    rounds: usize,
    max_depth: usize,
    max_leaves: usize,
    min_samples_leaf: usize,
    lambda: f64,
    gamma: f64,
    learning_rate: f64,
    group: usize,
}

const RELEASE: Config = Config {
    total_rows: 2_048,
    train_rows: 1_536,
    probe_rows: 512,
    rounds: 50,
    max_depth: 5,
    max_leaves: 32,
    min_samples_leaf: 4,
    lambda: 1.0,
    gamma: 0.0,
    learning_rate: 0.1,
    group: 32,
};

const DEBUG: Config = Config {
    total_rows: 128,
    train_rows: 96,
    probe_rows: 32,
    rounds: 4,
    max_depth: 3,
    max_leaves: 8,
    min_samples_leaf: 4,
    lambda: 1.0,
    gamma: 0.0,
    learning_rate: 0.1,
    group: 32,
};

struct Fixture {
    config: Config,
    eligible: Vec<usize>,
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
            eligible: (0..config.train_rows).collect(),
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
    let config = &fixture.config;
    let mut hasher = Sha256::new();
    if wide {
        hasher.update(b"seqvex-gb-t35-fixture-f64-v1\0");
    } else {
        hasher.update(b"seqvex-gb-t35-fixture-v1\0");
    }
    hasher.update(SEED.to_le_bytes());
    for value in [
        config.total_rows,
        config.train_rows,
        config.probe_rows,
        FEATURES,
        config.rounds,
        config.max_depth,
        config.max_leaves,
        config.min_samples_leaf,
        config.group,
    ] {
        hasher.update((value as u64).to_le_bytes());
    }
    hasher.update(config.lambda.to_bits().to_le_bytes());
    hasher.update(config.gamma.to_bits().to_le_bytes());
    hasher.update(config.learning_rate.to_bits().to_le_bytes());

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

fn spec64(config: &Config) -> GradientBoostingSpec64 {
    let mut spec = GradientBoostingSpec64::new(
        config.rounds,
        config.max_depth,
        config.max_leaves,
        config.min_samples_leaf,
        config.lambda,
        config.gamma,
        config.learning_rate,
    );
    spec.max_predictions = config.probe_rows;
    spec.limits.max_work = 1 << 30;
    spec
}

fn spec32(config: &Config) -> GradientBoostingSpec32 {
    let mut spec = GradientBoostingSpec32::new(
        config.rounds,
        config.max_depth,
        config.max_leaves,
        config.min_samples_leaf,
        config.lambda as f32,
        config.gamma as f32,
        config.learning_rate as f32,
    );
    spec.max_predictions = config.probe_rows;
    spec.limits.max_work = 1 << 30;
    spec
}

fn fit_a(fixture: &Fixture, spec: &GradientBoostingSpec64) -> GradientBoosting64 {
    fit_f64(
        &fixture.train64,
        &fixture.train_y64,
        &fixture.eligible,
        spec,
    )
    .expect("gradient boosting A fit")
}

fn fit_c(fixture: &Fixture, spec: &GradientBoostingSpec32) -> GradientBoosting {
    fit_f32(
        &fixture.train32,
        &fixture.train_y32,
        &fixture.eligible,
        spec,
    )
    .expect("gradient boosting C fit")
}

fn node_counts_64(model: &GradientBoosting64) -> (usize, usize, usize) {
    let mut nodes = 0;
    let mut splits = 0;
    let mut leaves = 0;
    for tree in model.trees() {
        nodes += tree.nodes().len();
        for node in tree.nodes() {
            match node {
                DecisionTreeNode64::Split { .. } => splits += 1,
                DecisionTreeNode64::Leaf { .. } => leaves += 1,
            }
        }
    }
    (nodes, splits, leaves)
}

fn node_counts_32(model: &GradientBoosting) -> (usize, usize, usize) {
    let mut nodes = 0;
    let mut splits = 0;
    let mut leaves = 0;
    for tree in model.trees() {
        nodes += tree.nodes().len();
        for node in tree.nodes() {
            match node {
                DecisionTreeNode::Split { .. } => splits += 1,
                DecisionTreeNode::Leaf { .. } => leaves += 1,
            }
        }
    }
    (nodes, splits, leaves)
}

fn retained_lower_64(nodes: usize, trees: usize) -> usize {
    size_of::<GradientBoosting64>()
        + trees * size_of::<DecisionTree64>()
        + nodes * size_of::<DecisionTreeNode64>()
}

fn retained_lower_32(nodes: usize, trees: usize) -> usize {
    size_of::<GradientBoosting>()
        + trees * size_of::<DecisionTree>()
        + nodes * size_of::<DecisionTreeNode>()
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

fn snapshot_a_nodes(model: &GradientBoosting64) -> Vec<Vec<NodeBits>> {
    model
        .trees()
        .iter()
        .map(|tree| {
            tree.nodes()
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

#[derive(Debug, PartialEq, Eq)]
struct AState {
    f0_bits: u64,
    nodes: Vec<Vec<NodeBits>>,
    predictions: Vec<u64>,
}

fn snapshot_a(model: &GradientBoosting64, probes: &[Observation<Vector64>]) -> AState {
    AState {
        f0_bits: model.initial_score().to_bits(),
        nodes: snapshot_a_nodes(model),
        predictions: scalar_a(model, probes)
            .iter()
            .map(|value| value.to_bits())
            .collect(),
    }
}

fn reference_predict_f32(model: &GradientBoosting64, probe: &Vector) -> f32 {
    let features = probe.as_slice();
    let mut acc = model.initial_score() as f32;
    for tree in model.trees() {
        let nodes = tree.nodes();
        let mut index = 0;
        loop {
            match &nodes[index] {
                DecisionTreeNode64::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    index = if features[*feature_index] <= (*threshold as f32) {
                        *left
                    } else {
                        *right
                    };
                }
                DecisionTreeNode64::Leaf { value } => {
                    acc += *value as f32;
                    break;
                }
            }
        }
    }
    acc
}

fn assert_profile_b_reference(
    fixture: &Fixture,
    a: &GradientBoosting64,
    b: &GradientBoosting,
    before: &AState,
) {
    assert_eq!(
        before.f0_bits,
        a.initial_score().to_bits(),
        "live A F0 bits changed during conversion"
    );
    assert_eq!(
        before.nodes,
        snapshot_a_nodes(a),
        "live A node bits changed during conversion"
    );
    let after_predictions: Vec<u64> = scalar_a(a, &fixture.probe64)
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        before.predictions, after_predictions,
        "live A predictions changed during conversion"
    );
    assert_eq!(
        b.initial_score().to_bits(),
        (a.initial_score() as f32).to_bits(),
        "B F0 bits are not the rounded A F0"
    );
    for (index, probe) in fixture.probe32.iter().enumerate() {
        let expected = reference_predict_f32(a, probe.value());
        assert!(
            expected.is_finite(),
            "reference prediction {index} is non-finite"
        );
        let actual = b.predict(probe.value()).expect("B scalar prediction");
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "profile B reference mismatch at probe {index}: expected {:#010x}, actual {:#010x}",
            expected.to_bits(),
            actual.to_bits()
        );
    }
    println!(
        "gb_guard name=profile_b_reference status=pass probes={} f0_bits=0x{:08x}",
        fixture.probe32.len(),
        b.initial_score().to_bits()
    );
}

fn validate_tree_64(tree: &DecisionTree64, dimension: usize) {
    let nodes = tree.nodes();
    assert!(!nodes.is_empty(), "empty A tree");
    for (index, node) in nodes.iter().enumerate() {
        match node {
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                assert!(*feature_index < dimension, "A feature index");
                assert!(*left < nodes.len() && *right < nodes.len(), "A child range");
                assert_eq!(*left, index + 1, "A pre-order left");
                assert!(*right > *left, "A right after left");
                assert!(threshold.is_finite(), "A finite threshold");
            }
            DecisionTreeNode64::Leaf { value } => {
                assert!(value.is_finite(), "A finite leaf");
            }
        }
    }
}

fn validate_tree_32(tree: &DecisionTree, dimension: usize) {
    let nodes = tree.nodes();
    assert!(!nodes.is_empty(), "empty C tree");
    for (index, node) in nodes.iter().enumerate() {
        match node {
            DecisionTreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                assert!(*feature_index < dimension, "C feature index");
                assert!(*left < nodes.len() && *right < nodes.len(), "C child range");
                assert_eq!(*left, index + 1, "C pre-order left");
                assert!(*right > *left, "C right after left");
                assert!(threshold.is_finite(), "C finite threshold");
            }
            DecisionTreeNode::Leaf { value } => {
                assert!(value.is_finite(), "C finite leaf");
            }
        }
    }
}

fn assert_fixture(fixture: &Fixture, exact_hashes: bool) {
    assert_eq!(fixture.train64.len(), fixture.config.train_rows);
    assert_eq!(fixture.train32.len(), fixture.config.train_rows);
    assert_eq!(fixture.probe64.len(), fixture.config.probe_rows);
    assert_eq!(fixture.probe32.len(), fixture.config.probe_rows);
    assert_eq!(fixture.probe_y32.len(), fixture.config.probe_rows);
    assert_eq!(fixture.eligible.len(), fixture.config.train_rows);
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
            "gb_guard name=fixture_hashes status=pass fixture_f32_sha256={} fixture_f64_sha256={}",
            fixture.f32_hash, fixture.f64_hash
        );
    } else {
        println!(
            "gb_guard name=fixture status=pass rows={}",
            fixture.config.total_rows
        );
    }
}

fn assert_fit_a(model: &GradientBoosting64, config: &Config) {
    assert_eq!(model.feature_dimension(), FEATURES);
    assert_eq!(model.rounds(), config.rounds);
    assert_eq!(model.trees().len(), config.rounds);
    assert_eq!(model.max_predictions(), config.probe_rows);
    assert!(model.initial_score().is_finite(), "A finite F0");
    for tree in model.trees() {
        validate_tree_64(tree, FEATURES);
    }
    let (nodes, splits, leaves) = node_counts_64(model);
    assert!(splits > 0, "A model must contain at least one split");
    assert!(leaves > 0, "A model must contain at least one leaf");
    let lower = retained_lower_64(nodes, model.trees().len());
    let reported = model.retained_bytes();
    assert!(reported > 0, "A retained bytes");
    assert!(
        reported >= lower,
        "A retained bytes {reported} below logical lower bound {lower}"
    );
    println!(
        "gb_guard name=fit_a status=pass rounds={} nodes={nodes} splits={splits} leaves={leaves} retained_reported={reported} retained_lower={lower}",
        model.rounds()
    );
}

fn assert_fit_c(model: &GradientBoosting, config: &Config) {
    assert_eq!(model.feature_dimension(), FEATURES);
    assert_eq!(model.rounds(), config.rounds);
    assert_eq!(model.trees().len(), config.rounds);
    assert_eq!(model.max_predictions(), config.probe_rows);
    assert!(model.initial_score().is_finite(), "C finite F0");
    for tree in model.trees() {
        validate_tree_32(tree, FEATURES);
    }
    let (nodes, splits, leaves) = node_counts_32(model);
    assert!(splits > 0, "C model must contain at least one split");
    assert!(leaves > 0, "C model must contain at least one leaf");
    let lower = retained_lower_32(nodes, model.trees().len());
    let reported = model.retained_bytes();
    assert!(reported > 0, "C retained bytes");
    assert!(
        reported >= lower,
        "C retained bytes {reported} below logical lower bound {lower}"
    );
    println!(
        "gb_guard name=fit_c status=pass rounds={} nodes={nodes} splits={splits} leaves={leaves} retained_reported={reported} retained_lower={lower}",
        model.rounds()
    );
}

fn assert_b_conversion(source: &GradientBoosting64, converted: &GradientBoosting) {
    assert_eq!(source.feature_dimension(), converted.feature_dimension());
    assert_eq!(source.rounds(), converted.rounds());
    assert_eq!(source.trees().len(), converted.trees().len());
    assert_eq!(source.max_predictions(), converted.max_predictions());
    for (round, (source_tree, converted_tree)) in
        source.trees().iter().zip(converted.trees()).enumerate()
    {
        assert_eq!(
            source_tree.nodes().len(),
            converted_tree.nodes().len(),
            "round {round} node count"
        );
        for (index, (source_node, converted_node)) in source_tree
            .nodes()
            .iter()
            .zip(converted_tree.nodes())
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
                        "round {round} node {index}"
                    );
                    assert_eq!(source_left, converted_left, "round {round} node {index}");
                    assert_eq!(source_right, converted_right, "round {round} node {index}");
                    assert_eq!(
                        (*source_threshold as f32).to_bits(),
                        converted_threshold.to_bits(),
                        "round {round} node {index} threshold"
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
                        "round {round} node {index} leaf"
                    );
                }
                _ => panic!("round {round} node {index} variant changed during conversion"),
            }
        }
    }
    let (nodes, _, _) = node_counts_32(converted);
    let lower = retained_lower_32(nodes, converted.trees().len());
    let reported = converted.retained_bytes();
    assert!(reported > 0, "B retained bytes");
    assert!(
        reported >= lower,
        "B retained bytes {reported} below logical lower bound {lower}"
    );
    println!(
        "gb_guard name=b_conversion status=pass rounds={} nodes={nodes} retained_reported={reported} retained_lower={lower}",
        converted.rounds()
    );
}

fn scalar_a(model: &GradientBoosting64, probes: &[Observation<Vector64>]) -> Vec<f64> {
    probes
        .iter()
        .map(|observation| {
            model
                .predict(observation.value())
                .expect("A scalar prediction")
        })
        .collect()
}

fn scalar_32(model: &GradientBoosting, probes: &[Observation<Vector>]) -> Vec<f32> {
    probes
        .iter()
        .map(|observation| {
            model
                .predict(observation.value())
                .expect("f32 scalar prediction")
        })
        .collect()
}

fn assert_serving_a(model: &GradientBoosting64, probes: &[Observation<Vector64>], group: usize) {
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
        "gb_guard name=serving_a status=pass probes={} group={group}",
        probes.len()
    );
}

fn assert_serving_32(
    model: &GradientBoosting,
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
        "gb_guard name=serving_{} status=pass probes={} group={group}",
        label.to_ascii_lowercase(),
        probes.len()
    );
}

fn record_prediction_differences(
    fixture: &Fixture,
    a: &GradientBoosting64,
    b: &GradientBoosting,
    c: &GradientBoosting,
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
    println!("gb_guard name=ab_difference status=pass bit_diff={ab_bits} max_abs={ab_max:.9}");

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
    println!("gb_guard name=ac_difference status=pass bit_diff={ac_bits} max_abs={ac_max:.9}");
}

fn run_guards(
    fixture: &Fixture,
    a: &GradientBoosting64,
    b: &GradientBoosting,
    c: &GradientBoosting,
) {
    assert_fit_c(c, &fixture.config);

    assert_serving_a(a, &fixture.probe64, fixture.config.group);
    assert_serving_32(b, &fixture.probe32, fixture.config.group, "B");
    assert_serving_32(c, &fixture.probe32, fixture.config.group, "C");
    record_prediction_differences(fixture, a, b, c);
    println!("gb_guard name=guards status=pass");
}

fn print_workload(fixture: &Fixture, spec: &GradientBoostingSpec64, workload: &str) {
    let config = &fixture.config;
    println!(
        "gb_workload workload={workload} evidence_class=compute fixture_kind=periodic-synthetic seed_hex=0x{SEED:016x} seed_dec={SEED_DEC} fixture_f32_sha256={} fixture_f64_sha256={} rows={} train={} probe={} features={} rounds={} max_depth={} max_leaves={} min_samples_leaf={} lambda={:?} gamma={:?} learning_rate={:?} group={} max_predictions={} max_rows={} max_features={} max_total_nodes={} max_retained_bytes={} max_workspace_bytes={} max_work={} node_size_a_bytes={} node_size_bc_bytes={} tree_descriptor_a_bytes={} tree_descriptor_bc_bytes={} model_fixed_a_bytes={} model_fixed_bc_bytes={}",
        fixture.f32_hash,
        fixture.f64_hash,
        config.total_rows,
        config.train_rows,
        config.probe_rows,
        FEATURES,
        config.rounds,
        config.max_depth,
        config.max_leaves,
        config.min_samples_leaf,
        config.lambda,
        config.gamma,
        config.learning_rate,
        config.group,
        spec.max_predictions,
        spec.limits.max_rows,
        spec.limits.max_features,
        spec.limits.max_total_nodes,
        spec.limits.max_retained_bytes,
        spec.limits.max_workspace_bytes,
        spec.limits.max_work,
        size_of::<DecisionTreeNode64>(),
        size_of::<DecisionTreeNode>(),
        size_of::<DecisionTree64>(),
        size_of::<DecisionTree>(),
        size_of::<GradientBoosting64>(),
        size_of::<GradientBoosting>(),
    );
}

#[allow(clippy::too_many_arguments)]
fn measure_fit<T>(
    profile: &str,
    rows: usize,
    rounds: usize,
    node_size: usize,
    tree_size: usize,
    model_size: usize,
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
        let retained_lower = model_size + tree_size * rounds + node_size * nodes;
        drop(black_box(model));
        println!(
            "gb_fit_window key=fit:{profile}:{window} profile={profile} window={window} elapsed_ns={elapsed_ns} calls=1 rows={rows} rounds={rounds} nodes={nodes} retained_reported={retained_reported} retained_lower={retained_lower} alloc_requests_delta={} alloc_requested_bytes_delta={}",
            end_requests
                .checked_sub(start_requests)
                .expect("allocation request totals must be monotonic"),
            end_bytes
                .checked_sub(start_bytes)
                .expect("allocated byte totals must be monotonic"),
        );
    }
}

fn measure_conversion(source: &GradientBoosting64) {
    for _ in 0..WARM_UPS {
        drop(black_box(
            source.to_serving_f32().expect("conversion warm-up"),
        ));
    }
    let (source_nodes, _, _) = node_counts_64(source);
    let source_retained = source.retained_bytes();
    for window in 0..CONV_WINDOWS {
        let (start_requests, start_bytes) = common::allocation_totals();
        let start = Instant::now();
        let converted = source.to_serving_f32().expect("conversion window");
        let elapsed_ns = start.elapsed().as_nanos() as u64;
        let (end_requests, end_bytes) = common::allocation_totals();
        let (target_nodes, _, _) = node_counts_32(&converted);
        let target_retained = converted.retained_bytes();
        drop(black_box(converted));
        println!(
            "gb_convert_window key=convert:{window} source=A target=B window={window} elapsed_ns={elapsed_ns} calls=1 rows=0 source_nodes={source_nodes} target_nodes={target_nodes} source_retained={source_retained} target_retained={target_retained} alloc_requests_delta={} alloc_requested_bytes_delta={}",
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
            "gb_predict_window key=predict:{profile}:{mode}:{window} profile={profile} mode={mode} batch={batch} window={window} elapsed_ns={elapsed_ns} calls={calls} rows={rows} alloc_requests_delta={} alloc_requested_bytes_delta={}",
            end_requests
                .checked_sub(start_requests)
                .expect("allocation request totals must be monotonic"),
            end_bytes
                .checked_sub(start_bytes)
                .expect("allocated byte totals must be monotonic"),
        );
    }
}

fn build_guarded_models(
    fixture: &Fixture,
    spec64: &GradientBoostingSpec64,
    spec32: &GradientBoostingSpec32,
    exact_hashes: bool,
) -> (GradientBoosting64, GradientBoosting, GradientBoosting) {
    assert_fixture(fixture, exact_hashes);
    let a = fit_a(fixture, spec64);
    assert_fit_a(&a, &fixture.config);
    let before = snapshot_a(&a, &fixture.probe64);
    let b = a.to_serving_f32().expect("B conversion");
    assert_b_conversion(&a, &b);
    assert_profile_b_reference(fixture, &a, &b, &before);
    drop(before);
    let c = fit_c(fixture, spec32);
    (a, b, c)
}

fn run_timing() {
    let fixture = Fixture::new(RELEASE);
    let spec64 = spec64(&RELEASE);
    let spec32 = spec32(&RELEASE);
    let (a, b, c) = build_guarded_models(&fixture, &spec64, &spec32, true);
    run_guards(&fixture, &a, &b, &c);
    print_workload(&fixture, &spec64, "GB-W1");

    let rows = fixture.config.train_rows;
    let rounds = fixture.config.rounds;
    measure_fit(
        "A",
        rows,
        rounds,
        size_of::<DecisionTreeNode64>(),
        size_of::<DecisionTree64>(),
        size_of::<GradientBoosting64>(),
        || fit_a(&fixture, &spec64),
        |model| {
            let (nodes, _, _) = node_counts_64(model);
            (nodes, model.retained_bytes())
        },
    );
    measure_fit(
        "C",
        rows,
        rounds,
        size_of::<DecisionTreeNode>(),
        size_of::<DecisionTree>(),
        size_of::<GradientBoosting>(),
        || fit_c(&fixture, &spec32),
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
) {
    println!(
        "gb_mem case={case} profile={profile} empty_baseline_live={empty_baseline} fixture_baseline_live={fixture_baseline} start_live={start_live} peak_abs={peak_abs} peak_fit_delta={} peak_replacement_delta={} retained_after_old_drop_abs={retained_after_old_drop} post_release_delta={} logical_retained_bytes={logical_retained} nodes={nodes} node_size_a_bytes={} node_size_bc_bytes={} tree_descriptor_a_bytes={} tree_descriptor_bc_bytes={} model_fixed_a_bytes={} model_fixed_bc_bytes={}",
        peak_abs.saturating_sub(fixture_baseline),
        peak_abs.saturating_sub(start_live),
        retained_after_old_drop.saturating_sub(fixture_baseline),
        size_of::<DecisionTreeNode64>(),
        size_of::<DecisionTreeNode>(),
        size_of::<DecisionTree64>(),
        size_of::<DecisionTree>(),
        size_of::<GradientBoosting64>(),
        size_of::<GradientBoosting>(),
    );
}

fn run_memory() {
    let empty_baseline = common::live_bytes();
    let fixture = Fixture::new(RELEASE);
    let spec64 = spec64(&RELEASE);
    let spec32 = spec32(&RELEASE);

    {
        let (a, b, c) = build_guarded_models(&fixture, &spec64, &spec32, true);
        run_guards(&fixture, &a, &b, &c);
    }
    let fixture_baseline = common::live_bytes();
    print_workload(&fixture, &spec64, "GB-W1");

    // A isolated fit.
    common::reset_peak();
    let start_live = common::live_bytes();
    let a = fit_a(&fixture, &spec64);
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
    );

    // A refit replacement with the old A live.
    let mut active_a = fit_a(&fixture, &spec64);
    common::reset_peak();
    let start_live = common::live_bytes();
    let candidate_a = fit_a(&fixture, &spec64);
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
    );

    // C isolated fit.
    common::reset_peak();
    let start_live = common::live_bytes();
    let c = fit_c(&fixture, &spec32);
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
    );

    // C refit replacement with the old C live.
    let mut active_c = fit_c(&fixture, &spec32);
    common::reset_peak();
    let start_live = common::live_bytes();
    let candidate_c = fit_c(&fixture, &spec32);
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
    );

    // B replacement: old B lives through candidate A fit and A-to-B conversion.
    let a_source = fit_a(&fixture, &spec64);
    let old_b = a_source.to_serving_f32().expect("old B");
    drop(a_source);
    let start_live = common::live_bytes();

    common::reset_peak();
    let candidate_a = fit_a(&fixture, &spec64);
    let peak_fit_with_old_b = common::peak_bytes();

    common::reset_peak();
    let candidate_b = candidate_a.to_serving_f32().expect("candidate B");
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
        "gb_mem case=b_replacement profile=B empty_baseline_live={empty_baseline} fixture_baseline_live={fixture_baseline} start_live={start_live} peak_fit_with_old_b_abs={peak_fit_with_old_b} peak_conversion_with_old_b_and_a_abs={peak_conversion_with_old_b_and_a} replacement_peak_abs={replacement_peak} peak_replacement_delta={} live_after_old_b_drop_abs={live_after_old_b_drop} final_b_only_abs={final_b_only} final_b_only_delta={} logical_retained_bytes={retained} nodes={nodes} node_size_a_bytes={} node_size_bc_bytes={} tree_descriptor_a_bytes={} tree_descriptor_bc_bytes={} model_fixed_a_bytes={} model_fixed_bc_bytes={}",
        replacement_peak.saturating_sub(start_live),
        final_b_only.saturating_sub(fixture_baseline),
        size_of::<DecisionTreeNode64>(),
        size_of::<DecisionTreeNode>(),
        size_of::<DecisionTree64>(),
        size_of::<DecisionTree>(),
        size_of::<GradientBoosting64>(),
        size_of::<GradientBoosting>(),
    );

    drop(fixture);
    let all_drop = common::live_bytes();
    println!(
        "gb_mem case=all_drop empty_baseline_live={empty_baseline} all_drop_abs={all_drop} all_drop_delta={}",
        all_drop.saturating_sub(empty_baseline)
    );
}

fn config_for_rows(rows: usize) -> Config {
    let probe_rows = PILOT_PROBE_ROWS;
    let total_rows = rows.checked_add(probe_rows).expect("pilot row overflow");
    assert!(
        rows >= 2 * RELEASE.min_samples_leaf,
        "pilot rows below 2*min_samples_leaf"
    );
    assert!(
        total_rows <= MAX_PILOT_ROWS,
        "pilot total rows exceed MAX_PILOT_ROWS"
    );
    Config {
        total_rows,
        train_rows: rows,
        probe_rows,
        ..RELEASE
    }
}

fn pilot_spec64(config: &Config) -> GradientBoostingSpec64 {
    let mut spec = spec64(config);
    spec.limits.max_work = PILOT_MAX_WORK;
    spec
}

fn pilot_spec32(config: &Config) -> GradientBoostingSpec32 {
    let mut spec = spec32(config);
    spec.limits.max_work = PILOT_MAX_WORK;
    spec
}

fn snapshot_c_nodes(model: &GradientBoosting) -> Vec<Vec<NodeBits>> {
    model
        .trees()
        .iter()
        .map(|tree| {
            tree.nodes()
                .iter()
                .map(|node| match node {
                    DecisionTreeNode::Split {
                        feature_index,
                        threshold,
                        left,
                        right,
                    } => NodeBits::Split {
                        feature_index: *feature_index,
                        threshold_bits: u64::from(threshold.to_bits()),
                        left: *left,
                        right: *right,
                    },
                    DecisionTreeNode::Leaf { value } => NodeBits::Leaf {
                        value_bits: u64::from(value.to_bits()),
                    },
                })
                .collect()
        })
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
struct CState {
    f0_bits: u64,
    nodes: Vec<Vec<NodeBits>>,
    predictions: Vec<u32>,
}

fn snapshot_c(model: &GradientBoosting, probes: &[Observation<Vector>]) -> CState {
    CState {
        f0_bits: u64::from(model.initial_score().to_bits()),
        nodes: snapshot_c_nodes(model),
        predictions: scalar_32(model, probes)
            .iter()
            .map(|value| value.to_bits())
            .collect(),
    }
}

fn pilot_point_name(rows: usize) -> &'static str {
    match rows {
        1_536 => "W1",
        6_144 => "W2",
        24_576 => "W3",
        49_152 => "W4",
        _ => "custom",
    }
}

fn pilot_workload_label(rows: usize) -> &'static str {
    match rows {
        1_536 => "GB-W1",
        6_144 => "GB-W2",
        24_576 => "GB-W3",
        49_152 => "GB-W4",
        _ => "GB-custom",
    }
}

fn run_fit(rows: usize, profile: char, dry_run: bool) {
    let config = config_for_rows(rows);
    let fixture = Fixture::new(config);
    let fixture_check = Fixture::new(config);
    assert_eq!(
        fixture.f32_hash, fixture_check.f32_hash,
        "fixture determinism f32"
    );
    assert_eq!(
        fixture.f64_hash, fixture_check.f64_hash,
        "fixture determinism f64"
    );
    drop(fixture_check);
    assert_fixture(&fixture, rows == RELEASE.train_rows);
    let spec64 = pilot_spec64(&config);
    let spec32 = pilot_spec32(&config);
    let workload_label = pilot_workload_label(rows);
    print_workload(&fixture, &spec64, workload_label);
    let config_matches_release = rows == RELEASE.train_rows;
    println!(
        "gb_verify mode=fit point={} workload={workload_label} rows={} train={rows} probe={} profile={profile} max_work={PILOT_MAX_WORK} config_matches_release={config_matches_release} fixture_f32_sha256={} fixture_f64_sha256={} dry_run={dry_run}",
        pilot_point_name(rows),
        config.total_rows,
        config.probe_rows,
        fixture.f32_hash,
        fixture.f64_hash
    );
    if dry_run {
        return;
    }
    match profile {
        'A' => {
            let model = fit_a(&fixture, &spec64);
            assert_fit_a(&model, &fixture.config);
            assert_serving_a(&model, &fixture.probe64, fixture.config.group);
            drop(model);
            measure_fit(
                "A",
                rows,
                config.rounds,
                size_of::<DecisionTreeNode64>(),
                size_of::<DecisionTree64>(),
                size_of::<GradientBoosting64>(),
                || fit_a(&fixture, &spec64),
                |model| {
                    let (nodes, _, _) = node_counts_64(model);
                    (nodes, model.retained_bytes())
                },
            );
        }
        'C' => {
            let model = fit_c(&fixture, &spec32);
            assert_fit_c(&model, &fixture.config);
            assert_serving_32(&model, &fixture.probe32, fixture.config.group, "C");
            drop(model);
            measure_fit(
                "C",
                rows,
                config.rounds,
                size_of::<DecisionTreeNode>(),
                size_of::<DecisionTree>(),
                size_of::<GradientBoosting>(),
                || fit_c(&fixture, &spec32),
                |model| {
                    let (nodes, _, _) = node_counts_32(model);
                    (nodes, model.retained_bytes())
                },
            );
        }
        _ => unreachable!(),
    }
}

fn run_mem_fit(rows: usize, profile: char, dry_run: bool) {
    let empty_baseline = common::live_bytes();
    let config = config_for_rows(rows);
    let fixture = Fixture::new(config);
    assert_fixture(&fixture, rows == RELEASE.train_rows);
    let spec64 = pilot_spec64(&config);
    let spec32 = pilot_spec32(&config);
    let workload_label = pilot_workload_label(rows);
    print_workload(&fixture, &spec64, workload_label);
    let config_matches_release = rows == RELEASE.train_rows;
    println!(
        "gb_verify mode=mem-fit point={} workload={workload_label} rows={} train={rows} probe={} profile={profile} max_work={PILOT_MAX_WORK} config_matches_release={config_matches_release} dry_run={dry_run}",
        pilot_point_name(rows),
        config.total_rows,
        config.probe_rows
    );
    if dry_run {
        return;
    }

    match profile {
        'A' => {
            let guard = fit_a(&fixture, &spec64);
            assert_fit_a(&guard, &fixture.config);
            assert_serving_a(&guard, &fixture.probe64, fixture.config.group);
            drop(guard);
        }
        'C' => {
            let guard = fit_c(&fixture, &spec32);
            assert_fit_c(&guard, &fixture.config);
            assert_serving_32(&guard, &fixture.probe32, fixture.config.group, "C");
            drop(guard);
        }
        _ => unreachable!(),
    }

    let fixture_baseline = common::live_bytes();
    common::reset_peak();
    let start_live = common::live_bytes();
    let (peak_abs, nodes, retained) = match profile {
        'A' => {
            let model = fit_a(&fixture, &spec64);
            let peak = common::peak_bytes();
            let (nodes, _, _) = node_counts_64(&model);
            let retained = model.retained_bytes();
            drop(model);
            (peak, nodes, retained)
        }
        'C' => {
            let model = fit_c(&fixture, &spec32);
            let peak = common::peak_bytes();
            let (nodes, _, _) = node_counts_32(&model);
            let retained = model.retained_bytes();
            drop(model);
            (peak, nodes, retained)
        }
        _ => unreachable!(),
    };
    let after_drop = common::live_bytes();
    let profile_str = profile.to_string();
    let case = if profile == 'A' {
        "a_isolated_fit"
    } else {
        "c_isolated_fit"
    };
    print_memory_line(
        case,
        &profile_str,
        empty_baseline,
        fixture_baseline,
        start_live,
        peak_abs,
        after_drop,
        retained,
        nodes,
    );

    let (per_row, node_size) = if profile == 'A' {
        (112usize, size_of::<DecisionTreeNode64>())
    } else {
        (84usize, size_of::<DecisionTreeNode>())
    };
    let workspace = per_row * rows;
    let node_storage = nodes * node_size;
    println!(
        "gb_workspace_estimate profile={profile} rows={rows} per_row_bytes={per_row} workspace_estimate_bytes={workspace} node_size_bytes={node_size} node_storage_estimate_bytes={node_storage} logical_estimate_bytes={} logical_retained_bytes={retained}",
        workspace + node_storage
    );
}

#[cfg(target_os = "linux")]
fn mono_ns() -> Result<u64, String> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid initialized timespec pointer; CLOCK_MONOTONIC is a
    // valid clock id; clock_gettime writes a valid timespec on rc == 0.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 {
        return Err(format!("clock_gettime(CLOCK_MONOTONIC) failed rc={rc}"));
    }
    if ts.tv_sec < 0 || ts.tv_nsec < 0 || ts.tv_nsec >= 1_000_000_000 {
        return Err("clock_gettime returned invalid timespec".to_string());
    }
    let sec = u64::try_from(ts.tv_sec).map_err(|_| "timespec sec out of range".to_string())?;
    let nsec = u64::try_from(ts.tv_nsec).map_err(|_| "timespec nsec out of range".to_string())?;
    sec.checked_mul(1_000_000_000)
        .and_then(|base| base.checked_add(nsec))
        .ok_or_else(|| "monotonic nanoseconds overflow".to_string())
}

#[cfg(not(target_os = "linux"))]
fn mono_ns() -> Result<u64, String> {
    Err("absolute CLOCK_MONOTONIC profiling clock is Linux-only".to_string())
}

#[cfg(target_os = "linux")]
fn current_tid() -> Result<u64, String> {
    // SAFETY: SYS_gettid takes no pointer arguments, cannot fault, and returns
    // the calling thread's kernel id (> 0 on success).
    let raw = unsafe { libc::syscall(libc::SYS_gettid) };
    if raw <= 0 {
        return Err(format!("gettid failed value={raw}"));
    }
    u64::try_from(raw).map_err(|_| "gettid out of range".to_string())
}

#[cfg(not(target_os = "linux"))]
fn current_tid() -> Result<u64, String> {
    Err("fit TID profiling marker is Linux-only".to_string())
}

fn require_mono_ns() -> u64 {
    match mono_ns() {
        Ok(value) => value,
        Err(err) => {
            eprintln!("profile requires Linux CLOCK_MONOTONIC: {err}");
            std::process::exit(1);
        }
    }
}

fn require_current_tid() -> u64 {
    match current_tid() {
        Ok(value) => value,
        Err(err) => {
            eprintln!("profile requires Linux thread id: {err}");
            std::process::exit(1);
        }
    }
}

fn flush_stdout() {
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
}

const V2_LONG_CONTROL_NS: u64 = 200_000_000;

// V2 validation-only long-control sentinels. Reachable only through the
// benchmark-only `profile-validate` mode; never called by release profile runs.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn gb_profile_v2_sentinel_positive(duration_ns: u64) -> u64 {
    let start = match mono_ns() {
        Ok(value) => value,
        Err(_) => return 0,
    };
    let deadline = start.saturating_add(duration_ns);
    let mut acc = 0x9e3779b97f4a7c15_u64;
    while let Ok(now) = mono_ns() {
        if now >= deadline {
            break;
        }
        acc = black_box(
            acc.wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407),
        );
    }
    black_box(acc)
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn gb_profile_v2_sentinel_negative(duration_ns: u64) -> u64 {
    let start = match mono_ns() {
        Ok(value) => value,
        Err(_) => return 0,
    };
    let deadline = start.saturating_add(duration_ns);
    let mut acc = 0xd1b54a32d192ed03_u64;
    while let Ok(now) = mono_ns() {
        if now >= deadline {
            break;
        }
        acc = black_box(
            acc.wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493),
        );
    }
    black_box(acc)
}

fn run_profile(rows: usize, profile: char, fits: usize, dry_run: bool) {
    let process_start = Instant::now();
    let process_start_mono_ns = require_mono_ns();
    let pid = u64::from(std::process::id());
    let tid = require_current_tid();
    let config = config_for_rows(rows);
    let fixture = Fixture::new(config);
    assert_fixture(&fixture, rows == RELEASE.train_rows);
    let spec64 = pilot_spec64(&config);
    let spec32 = pilot_spec32(&config);
    let workload_label = pilot_workload_label(rows);
    print_workload(&fixture, &spec64, workload_label);
    let config_matches_release = rows == RELEASE.train_rows;
    println!(
        "gb_verify mode=profile point={} workload={workload_label} rows={} train={rows} probe={} profile={profile} fits={fits} max_work={PILOT_MAX_WORK} config_matches_release={config_matches_release} dry_run={dry_run}",
        pilot_point_name(rows),
        config.total_rows,
        config.probe_rows
    );
    if dry_run {
        println!("gb_profile_begin rows={rows} profile={profile} fits=0 dry_run=1 clock_ns=0");
        println!("gb_profile_end rows={rows} profile={profile} fits=0 dry_run=1 clock_ns=0");
        return;
    }
    let setup_done = require_mono_ns();
    println!(
        "gb_profile_window name=setup rows={rows} profile={profile} begin_mono_ns={process_start_mono_ns} end_mono_ns={setup_done}"
    );
    println!("gb_profile_phase name=setup_done rows={rows} profile={profile} mono_ns={setup_done}");
    flush_stdout();

    let guard_begin = require_mono_ns();
    match profile {
        'A' => {
            let guard = fit_a(&fixture, &spec64);
            assert_fit_a(&guard, &fixture.config);
            assert_serving_a(&guard, &fixture.probe64, fixture.config.group);
            drop(guard);
        }
        'C' => {
            let guard = fit_c(&fixture, &spec32);
            assert_fit_c(&guard, &fixture.config);
            assert_serving_32(&guard, &fixture.probe32, fixture.config.group, "C");
            drop(guard);
        }
        _ => unreachable!(),
    }
    let guards_done = require_mono_ns();
    println!(
        "gb_profile_window name=guard rows={rows} profile={profile} begin_mono_ns={guard_begin} end_mono_ns={guards_done}"
    );
    println!(
        "gb_profile_phase name=guards_done rows={rows} profile={profile} mono_ns={guards_done}"
    );
    flush_stdout();

    let warmup_begin = require_mono_ns();
    for _ in 0..WARM_UPS {
        match profile {
            'A' => drop(black_box(fit_a(&fixture, &spec64))),
            'C' => drop(black_box(fit_c(&fixture, &spec32))),
            _ => unreachable!(),
        }
    }
    let warmups_done = require_mono_ns();
    println!(
        "gb_profile_window name=warmup rows={rows} profile={profile} begin_mono_ns={warmup_begin} end_mono_ns={warmups_done}"
    );
    println!(
        "gb_profile_phase name=warmups_done rows={rows} profile={profile} mono_ns={warmups_done}"
    );

    let begin_rel = process_start.elapsed().as_nanos();
    let begin_abs = require_mono_ns();
    println!(
        "gb_profile_begin rows={rows} profile={profile} fits={fits} clock_ns={begin_rel} pid={pid} tid={tid} process_start_mono_ns={process_start_mono_ns} mono_ns={begin_abs}"
    );
    flush_stdout();
    for fit_index in 0..fits {
        let fit_begin_rel = process_start.elapsed().as_nanos();
        println!(
            "gb_profile_fit_begin rows={rows} profile={profile} fit={fit_index} pid={pid} tid={tid} clock_ns={fit_begin_rel}"
        );
        flush_stdout();
        let t_begin = require_mono_ns();
        match profile {
            'A' => {
                let model = fit_a(&fixture, &spec64);
                let t_end = require_mono_ns();
                let fit_end_rel = process_start.elapsed().as_nanos();
                println!(
                    "gb_profile_fit_end rows={rows} profile={profile} fit={fit_index} pid={pid} tid={tid} clock_ns={fit_end_rel} mono_begin_ns={t_begin} mono_end_ns={t_end}"
                );
                flush_stdout();
                let drop_begin = require_mono_ns();
                drop(black_box(model));
                let drop_end = require_mono_ns();
                println!(
                    "gb_profile_window name=drop rows={rows} profile={profile} fit={fit_index} begin_mono_ns={drop_begin} end_mono_ns={drop_end}"
                );
                flush_stdout();
            }
            'C' => {
                let model = fit_c(&fixture, &spec32);
                let t_end = require_mono_ns();
                let fit_end_rel = process_start.elapsed().as_nanos();
                println!(
                    "gb_profile_fit_end rows={rows} profile={profile} fit={fit_index} pid={pid} tid={tid} clock_ns={fit_end_rel} mono_begin_ns={t_begin} mono_end_ns={t_end}"
                );
                flush_stdout();
                let drop_begin = require_mono_ns();
                drop(black_box(model));
                let drop_end = require_mono_ns();
                println!(
                    "gb_profile_window name=drop rows={rows} profile={profile} fit={fit_index} begin_mono_ns={drop_begin} end_mono_ns={drop_end}"
                );
                flush_stdout();
            }
            _ => unreachable!(),
        }
    }
    let end_abs = require_mono_ns();
    let end_rel = process_start.elapsed().as_nanos();
    println!(
        "gb_profile_end rows={rows} profile={profile} fits={fits} clock_ns={end_rel} pid={pid} tid={tid} mono_ns={end_abs}"
    );
    flush_stdout();
}

fn run_profile_validate(rows: usize, profile: char, dry_run: bool) {
    let process_start = Instant::now();
    let process_start_mono_ns = require_mono_ns();
    let pid = u64::from(std::process::id());
    let tid = require_current_tid();
    let config = config_for_rows(rows);
    let fixture = Fixture::new(config);
    assert_fixture(&fixture, rows == RELEASE.train_rows);
    let spec64 = pilot_spec64(&config);
    let spec32 = pilot_spec32(&config);
    let workload_label = pilot_workload_label(rows);
    print_workload(&fixture, &spec64, workload_label);
    let config_matches_release = rows == RELEASE.train_rows;
    println!(
        "gb_verify mode=profile-validate point={} workload={workload_label} rows={} train={rows} probe={} profile={profile} fits=1 max_work={PILOT_MAX_WORK} config_matches_release={config_matches_release} dry_run={dry_run}",
        pilot_point_name(rows),
        config.total_rows,
        config.probe_rows
    );
    if dry_run {
        println!("gb_profile_begin rows={rows} profile={profile} fits=0 dry_run=1 clock_ns=0");
        println!("gb_profile_end rows={rows} profile={profile} fits=0 dry_run=1 clock_ns=0");
        return;
    }
    let setup_done = require_mono_ns();
    println!(
        "gb_profile_window name=setup rows={rows} profile={profile} begin_mono_ns={process_start_mono_ns} end_mono_ns={setup_done}"
    );
    println!("gb_profile_phase name=setup_done rows={rows} profile={profile} mono_ns={setup_done}");
    flush_stdout();

    let guard_begin = require_mono_ns();
    match profile {
        'A' => {
            let guard = fit_a(&fixture, &spec64);
            assert_fit_a(&guard, &fixture.config);
            assert_serving_a(&guard, &fixture.probe64, fixture.config.group);
            drop(guard);
        }
        'C' => {
            let guard = fit_c(&fixture, &spec32);
            assert_fit_c(&guard, &fixture.config);
            assert_serving_32(&guard, &fixture.probe32, fixture.config.group, "C");
            drop(guard);
        }
        _ => unreachable!(),
    }
    let guards_done = require_mono_ns();
    println!(
        "gb_profile_window name=guard rows={rows} profile={profile} begin_mono_ns={guard_begin} end_mono_ns={guards_done}"
    );
    println!(
        "gb_profile_phase name=guards_done rows={rows} profile={profile} mono_ns={guards_done}"
    );
    flush_stdout();

    let warmup_begin = require_mono_ns();
    for _ in 0..WARM_UPS {
        match profile {
            'A' => drop(black_box(fit_a(&fixture, &spec64))),
            'C' => drop(black_box(fit_c(&fixture, &spec32))),
            _ => unreachable!(),
        }
    }
    let warmups_done = require_mono_ns();
    println!(
        "gb_profile_window name=warmup rows={rows} profile={profile} begin_mono_ns={warmup_begin} end_mono_ns={warmups_done}"
    );
    println!(
        "gb_profile_phase name=warmups_done rows={rows} profile={profile} mono_ns={warmups_done}"
    );

    let begin_rel = process_start.elapsed().as_nanos();
    let begin_abs = require_mono_ns();
    println!(
        "gb_profile_begin rows={rows} profile={profile} fits=1 clock_ns={begin_rel} pid={pid} tid={tid} process_start_mono_ns={process_start_mono_ns} mono_ns={begin_abs}"
    );
    flush_stdout();
    let fit_begin_rel = process_start.elapsed().as_nanos();
    println!(
        "gb_profile_fit_begin rows={rows} profile={profile} fit=0 pid={pid} tid={tid} clock_ns={fit_begin_rel}"
    );
    flush_stdout();
    let t_begin = require_mono_ns();
    let positive_value = gb_profile_v2_sentinel_positive(V2_LONG_CONTROL_NS);
    black_box(positive_value);
    let t_end = require_mono_ns();
    let fit_end_rel = process_start.elapsed().as_nanos();
    println!(
        "gb_profile_fit_end rows={rows} profile={profile} fit=0 pid={pid} tid={tid} clock_ns={fit_end_rel} mono_begin_ns={t_begin} mono_end_ns={t_end}"
    );
    flush_stdout();
    let negative_begin = require_mono_ns();
    let negative_value = gb_profile_v2_sentinel_negative(V2_LONG_CONTROL_NS);
    black_box(negative_value);
    let negative_end = require_mono_ns();
    println!(
        "gb_profile_window name=v2_negative rows={rows} profile={profile} begin_mono_ns={negative_begin} end_mono_ns={negative_end}"
    );
    flush_stdout();
    let end_abs = require_mono_ns();
    let end_rel = process_start.elapsed().as_nanos();
    println!(
        "gb_profile_end rows={rows} profile={profile} fits=1 clock_ns={end_rel} pid={pid} tid={tid} mono_ns={end_abs}"
    );
    flush_stdout();
}

fn run_replay(rows: usize, profile: char, dry_run: bool) {
    let config = config_for_rows(rows);
    let fixture = Fixture::new(config);
    assert_fixture(&fixture, rows == RELEASE.train_rows);
    let spec64 = pilot_spec64(&config);
    let spec32 = pilot_spec32(&config);
    let workload_label = pilot_workload_label(rows);
    print_workload(&fixture, &spec64, workload_label);
    let config_matches_release = rows == RELEASE.train_rows;
    println!(
        "gb_verify mode=replay point={} workload={workload_label} rows={} train={rows} probe={} profile={profile} max_work={PILOT_MAX_WORK} config_matches_release={config_matches_release} dry_run={dry_run}",
        pilot_point_name(rows),
        config.total_rows,
        config.probe_rows
    );
    if dry_run {
        return;
    }
    match profile {
        'A' => {
            let first = fit_a(&fixture, &spec64);
            let second = fit_a(&fixture, &spec64);
            assert_eq!(
                snapshot_a(&first, &fixture.probe64),
                snapshot_a(&second, &fixture.probe64),
                "A replay bitwise mismatch"
            );
            drop(first);
            drop(second);
            println!(
                "gb_replay profile=A point={} rows={rows} status=pass",
                pilot_point_name(rows)
            );
        }
        'C' => {
            let first = fit_c(&fixture, &spec32);
            let second = fit_c(&fixture, &spec32);
            assert_eq!(
                snapshot_c(&first, &fixture.probe32),
                snapshot_c(&second, &fixture.probe32),
                "C replay bitwise mismatch"
            );
            drop(first);
            drop(second);
            println!(
                "gb_replay profile=C point={} rows={rows} status=pass",
                pilot_point_name(rows)
            );
        }
        _ => unreachable!(),
    }
}

fn run_debug_smoke() {
    let fixture = Fixture::new(DEBUG);
    let spec64 = spec64(&DEBUG);
    let spec32 = spec32(&DEBUG);
    let (a, b, c) = build_guarded_models(&fixture, &spec64, &spec32, false);
    run_guards(&fixture, &a, &b, &c);
    println!(
        "gb_debug_smoke rows={} train={} probes={} features={} rounds={} max_depth={} max_leaves={} min_leaf={} group={}",
        fixture.config.total_rows,
        fixture.config.train_rows,
        fixture.config.probe_rows,
        FEATURES,
        fixture.config.rounds,
        fixture.config.max_depth,
        fixture.config.max_leaves,
        fixture.config.min_samples_leaf,
        fixture.config.group,
    );
    #[cfg(target_os = "linux")]
    {
        let t0 = mono_ns().expect("debug smoke CLOCK_MONOTONIC t0");
        let t1 = mono_ns().expect("debug smoke CLOCK_MONOTONIC t1");
        let pid = u64::from(std::process::id());
        let tid = current_tid().expect("debug smoke gettid");
        assert!(t1 >= t0, "debug smoke CLOCK_MONOTONIC moved backwards");
        assert!(pid > 0 && tid > 0, "debug smoke invalid pid/tid");
        println!("gb_debug_smoke_clock mono_ns={t1} pid={pid} tid={tid}");
    }
}

fn usage() -> ! {
    eprintln!(
        "usage: gradient_boosting timing|memory\n       gradient_boosting fit|mem-fit|replay --rows <N> --profile <A|C> [--dry-run]\n       gradient_boosting profile --rows <N> --profile <A|C> [--fits <K>] [--dry-run]\n       gradient_boosting profile-validate --rows <N> --profile <A|C> [--dry-run]"
    );
    std::process::exit(2);
}

fn main() {
    if cfg!(debug_assertions) {
        // Guard-only smoke; runs before argument parsing and is not pilot CLI coverage.
        run_debug_smoke();
        return;
    }

    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(mode) = args.first().map(String::as_str) else {
        usage();
    };
    match mode {
        "timing" | "memory" => {
            if args.len() != 1 {
                usage();
            }
            if mode == "timing" {
                run_timing();
            } else {
                run_memory();
            }
        }
        "fit" | "mem-fit" | "profile" | "profile-validate" | "replay" => {
            let mut rows: Option<usize> = None;
            let mut profile: Option<char> = None;
            let mut fits: usize = DEFAULT_PROFILE_FITS;
            let mut fits_seen = false;
            let mut dry_run = false;
            let mut index = 1;
            while index < args.len() {
                match args[index].as_str() {
                    "--rows" => {
                        index += 1;
                        let value = args.get(index).unwrap_or_else(|| usage());
                        let parsed: usize = value.parse().unwrap_or_else(|_| usage());
                        if !pilot_rows_valid(parsed) {
                            usage();
                        }
                        rows = Some(parsed);
                    }
                    "--profile" => {
                        index += 1;
                        let value = args
                            .get(index)
                            .map(String::as_str)
                            .unwrap_or_else(|| usage());
                        profile = Some(match value {
                            "A" | "a" => 'A',
                            "C" | "c" => 'C',
                            _ => usage(),
                        });
                    }
                    "--fits" => {
                        index += 1;
                        let value = args.get(index).unwrap_or_else(|| usage());
                        fits = value.parse().unwrap_or_else(|_| usage());
                        fits_seen = true;
                        if fits == 0 {
                            usage();
                        }
                    }
                    "--dry-run" | "--validate" => dry_run = true,
                    _ => usage(),
                }
                index += 1;
            }
            if fits_seen && mode != "profile" {
                usage();
            }
            let rows = rows.unwrap_or_else(|| usage());
            let profile = profile.unwrap_or_else(|| usage());
            match mode {
                "fit" => run_fit(rows, profile, dry_run),
                "mem-fit" => run_mem_fit(rows, profile, dry_run),
                "profile" => run_profile(rows, profile, fits, dry_run),
                "profile-validate" => run_profile_validate(rows, profile, dry_run),
                "replay" => run_replay(rows, profile, dry_run),
                _ => unreachable!(),
            }
        }
        _ => usage(),
    }
}
