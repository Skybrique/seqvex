//! #130 observed-data validation: gradient boosting on the pinned sunspots series.
//!
//! Run with explicit input and evidence paths:
//! `cargo run --locked --example gradient_boosting_sunspots -- target/issue-121/sunspots.csv target/issue-128`
//!
//! This is a chronological observed-data validation harness. It does not claim
//! prediction superiority or benchmark anything.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use csv::{ReaderBuilder, WriterBuilder};
use sha2::{Digest, Sha256};

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::ensemble::bagging::{BaggingSpec, DecisionTreeBag, DecisionTreeBag64};
use seqvex::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64, TreeFitConfig,
    TreeUnderflowPolicy, fit_tree_f32, fit_tree_f64,
};
use seqvex::models::trees::extra_trees::{ExtraTrees, ExtraTrees64, ExtraTreesSpec};
use seqvex::models::trees::gradient_boosting::{
    GradientBoosting, GradientBoosting64, GradientBoostingSpec32, GradientBoostingSpec64, fit_f32,
    fit_f64,
};
use seqvex::preprocessing::sampling::{SampleMethod, SampleUnit, SamplingMode};
use seqvex::preprocessing::split::{
    ExclusionCounts, TimeCoverage, TimeFold, TimeFoldOutcome, TimeRow, TimeWindowSpec,
    UnusableReason, expanding_time,
};

const CSV_SHA256: &str = "f67889b1d9002cd5227f0e0ef54e35b419cdd85a31279adef6f73fb41e5c0a9b";
const CSV_BYTES: usize = 2944;
const CSV_HEADER: [&str; 2] = ["YEAR", "SUNACTIVITY"];
const FIRST_YEAR: u16 = 1700;
const LAST_YEAR: u16 = 2008;
const ROW_COUNT: usize = 309;
const FIRST_DECISION_YEAR: u16 = 1705;
const COVERAGE_END: i64 = 608;
const TRAIN_DURATION: u64 = 208;
const TEST_DURATION: u64 = 40;
const STEP: u64 = 40;
const GAP: u64 = 0;
const SCHEDULE_CAP: usize = 10;
const SCORING_CLOCK: i64 = 610;
const MEMBERS: usize = 32;
const DEPTH: usize = 5;
const MIN_LEAF: usize = 4;
const ET_K: usize = 2;
const SEEDS: [u64; 5] = [
    0x1180_0001,
    0x1180_0002,
    0x1180_0003,
    0x1180_0004,
    0x1180_0005,
];
const GB_ROUNDS: usize = 50;
const GB_DEPTH: usize = 5;
const GB_LEAVES: usize = 32;
const GB_MIN_LEAF: usize = 4;
const GB_LAMBDA: f64 = 1.0;
const GB_GAMMA: f64 = 0.0;
const GB_LEARNING_RATE: f64 = 0.1;

#[derive(Debug)]
struct Failure {
    stage: &'static str,
    detail: Box<str>,
    fold: Option<usize>,
    seed: Option<u64>,
    method: Option<&'static str>,
    profile: Option<&'static str>,
    progress: Box<str>,
}

impl Failure {
    fn new(stage: &'static str, detail: impl Into<String>) -> Self {
        Self {
            stage,
            detail: detail.into().into_boxed_str(),
            fold: None,
            seed: None,
            method: None,
            profile: None,
            progress: String::new().into_boxed_str(),
        }
    }

    fn with_context(
        mut self,
        fold: Option<usize>,
        seed: Option<u64>,
        method: Option<&'static str>,
        profile: Option<&'static str>,
        progress: impl Into<String>,
    ) -> Self {
        self.fold = self.fold.or(fold);
        self.seed = self.seed.or(seed);
        self.method = self.method.or(method);
        self.profile = self.profile.or(profile);
        if self.progress.is_empty() {
            self.progress = progress.into().into_boxed_str();
        }
        self
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.stage, self.detail)
    }
}

impl std::error::Error for Failure {}

type R<T> = Result<T, Failure>;

fn fail<T>(stage: &'static str, detail: impl fmt::Display) -> R<T> {
    Err(Failure::new(stage, detail.to_string()))
}

#[derive(Clone)]
struct Dataset {
    years: Vec<u16>,
    y64: Vec<f64>,
    y32: Vec<f32>,
}

impl Dataset {
    fn index(year: u16) -> usize {
        (year - FIRST_YEAR) as usize
    }

    fn value64(&self, year: u16) -> f64 {
        self.y64[Self::index(year)]
    }

    fn value32(&self, year: u16) -> f32 {
        self.y32[Self::index(year)]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Profile {
    A,
    B,
    C,
}

impl Profile {
    const ALL: [Profile; 3] = [Profile::A, Profile::B, Profile::C];

    fn name(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Method {
    GradientBoosting,
    ExtraTrees,
    Mean,
    DecisionTree,
    Bag,
}

impl Method {
    const ALL: [Method; 5] = [
        Method::GradientBoosting,
        Method::ExtraTrees,
        Method::Mean,
        Method::DecisionTree,
        Method::Bag,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::GradientBoosting => "gradient_boosting",
            Self::ExtraTrees => "extra_trees",
            Self::Mean => "mean",
            Self::DecisionTree => "decision_tree",
            Self::Bag => "bag",
        }
    }
}

#[derive(Clone, Debug, Default)]
struct AbRoute {
    applicable: bool,
    compared_member_queries: usize,
    route_disagreements: usize,
    split_decisions: usize,
    distinct_affected_splits: BTreeSet<(usize, usize)>,
    first_year: Option<u16>,
    first_split: Option<usize>,
}

#[derive(Clone, Debug)]
struct MethodResult {
    method: Method,
    seed: u64,
    seed_invariant: bool,
    pred_a: Vec<f64>,
    pred_b: Vec<f32>,
    pred_c: Vec<f32>,
    bits_a: String,
    bits_b: String,
    bits_c: String,
    nodes_a: usize,
    nodes_b: usize,
    nodes_c: usize,
    route: AbRoute,
}

#[derive(Clone, Debug)]
struct FoldReport {
    fold_id: usize,
    test_years: Vec<u16>,
    test_ticks: Vec<i64>,
    labels64: Vec<f64>,
    eligible_bits: String,
    results: Vec<MethodResult>,
}

struct DeterministicModels {
    mean64: f64,
    mean32_b: f32,
    mean32_c: f32,
    tree64: DecisionTree64,
    tree32_b: DecisionTree,
    tree32_c: DecisionTree,
}

struct GbModels {
    pred_a: Vec<f64>,
    pred_b: Vec<f32>,
    pred_c: Vec<f32>,
    bits_a: String,
    bits_b: String,
    bits_c: String,
    nodes_a: usize,
    nodes_b: usize,
    nodes_c: usize,
    route: AbRoute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScoringClockError {
    LabelNotMature {
        year: u16,
        label_available_at: i64,
        clock: i64,
    },
}

fn check_scoring_clock(test_years: &[u16]) -> Result<(), ScoringClockError> {
    for &year in test_years {
        let label_available_at = 2 * (year as i64 - FIRST_DECISION_YEAR as i64) + 3;
        if label_available_at >= SCORING_CLOCK {
            return Err(ScoringClockError::LabelNotMature {
                year,
                label_available_at,
                clock: SCORING_CLOCK,
            });
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    if arguments.len() != 3 {
        eprintln!("usage: gradient_boosting_sunspots <pinned-sunspots.csv> <evidence-dir>");
        return ExitCode::FAILURE;
    }
    let input = PathBuf::from(&arguments[1]);
    let evidence = PathBuf::from(&arguments[2]);
    if let Err(error) = ensure_fresh_output(&evidence) {
        eprintln!("gradient_boosting_sunspots: {error}");
        return ExitCode::FAILURE;
    }
    let command = arguments.join(" ");
    let run_id = new_run_id(&evidence);
    let started = unix_now();
    match run(&input, &evidence, &arguments, &command, &run_id, started) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = append_failure(&evidence, &error);
            let _ = write_status(
                &evidence,
                StatusKind::Incomplete,
                &run_id,
                started,
                &command,
                "failed",
                None,
                Some(&error),
            );
            eprintln!("gradient_boosting_sunspots: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(
    input: &Path,
    evidence: &Path,
    arguments: &[String],
    command: &str,
    run_id: &str,
    started: u64,
) -> R<()> {
    write_status(
        evidence,
        StatusKind::Running,
        run_id,
        started,
        command,
        "starting",
        Some(0),
        None,
    )?;
    write_failures_header(evidence)?;

    let dataset =
        load_dataset(input).map_err(|error| error.with_context(None, None, None, None, "input"))?;
    let time_rows = build_time_rows(&dataset, None)
        .map_err(|error| error.with_context(None, None, None, None, "metadata"))?;
    let folds = schedule(&time_rows)
        .map_err(|error| error.with_context(None, None, None, None, "schedule"))?;
    check_schedule(&folds)
        .map_err(|error| error.with_context(None, None, None, None, "schedule"))?;
    write_folds(evidence, &folds)?;
    write_status(
        evidence,
        StatusKind::Running,
        run_id,
        started,
        command,
        &format!("scheduled {} folds", folds.len()),
        Some(0),
        None,
    )?;

    let mut reports = Vec::with_capacity(folds.len());
    for (index, fold) in folds.iter().enumerate() {
        let report = evaluate_fold(&dataset, fold, &SEEDS).map_err(|error| {
            error.with_context(
                Some(fold.scheduled_id()),
                None,
                None,
                None,
                format!("fold {}/{}", index + 1, folds.len()),
            )
        })?;
        reports.push(report);
        write_status(
            evidence,
            StatusKind::Running,
            run_id,
            started,
            command,
            &format!("completed fold {}/{}", index + 1, folds.len()),
            Some(index + 1),
            None,
        )?;
    }
    if reports.len() != SCHEDULE_CAP {
        return fail(
            "schedule",
            format!("expected 10 reports, got {}", reports.len()),
        );
    }
    validate_reports(&reports)?;
    let controls = run_controls(&dataset, &folds, &reports)
        .map_err(|error| error.with_context(None, None, None, None, "controls"))?;
    write_evidence(
        evidence, input, arguments, run_id, &dataset, &folds, &reports, &controls,
    )?;
    write_status(
        evidence,
        StatusKind::Complete,
        run_id,
        started,
        command,
        "all folds and controls complete",
        Some(folds.len()),
        None,
    )
}

#[derive(Clone, Copy)]
enum StatusKind {
    Running,
    Complete,
    Incomplete,
}

impl StatusKind {
    fn name(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Complete => "complete",
            Self::Incomplete => "incomplete",
        }
    }
}

fn ensure_fresh_output(path: &Path) -> R<()> {
    if path.exists() {
        if !path.is_dir() {
            return fail(
                "output",
                format!("{} exists and is not a directory", path.display()),
            );
        }
        let mut entries = fs::read_dir(path)
            .map_err(|error| Failure::new("output", format!("{}: {error}", path.display())))?;
        if entries.next().is_some() {
            return fail(
                "output",
                format!(
                    "refusing to reuse non-empty output directory {}",
                    path.display()
                ),
            );
        }
    } else {
        fs::create_dir_all(path)
            .map_err(|error| Failure::new("output", format!("{}: {error}", path.display())))?;
    }
    Ok(())
}

fn new_run_id(path: &Path) -> String {
    let name = path
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| "run".to_string());
    format!("{:010}-{name}", unix_now())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

#[allow(clippy::too_many_arguments)]
fn write_status(
    directory: &Path,
    kind: StatusKind,
    run_id: &str,
    started: u64,
    command: &str,
    progress: &str,
    completed_folds: Option<usize>,
    failure: Option<&Failure>,
) -> R<()> {
    let mut text = format!(
        "run_id: {run_id}\nstatus: {}\nstarted_unix: {started}\nupdated_unix: {}\ncommand: {command}\nprogress: {progress}\nfolds_complete: {}\n",
        kind.name(),
        unix_now(),
        completed_folds.unwrap_or(0),
    );
    if let Some(error) = failure {
        text.push_str(&format!(
            "failure_stage: {}\nfailure_detail: {}\nfailure_fold: {}\nfailure_seed: {}\nfailure_method: {}\nfailure_profile: {}\nfailure_progress: {}\n",
            error.stage,
            error.detail,
            error.fold.map(|value| value.to_string()).unwrap_or_default(),
            error.seed.map(|value| value.to_string()).unwrap_or_default(),
            error.method.unwrap_or(""),
            error.profile.unwrap_or(""),
            error.progress,
        ));
    }
    fs::write(directory.join("status.txt"), text)
        .map_err(|error| Failure::new("status", format!("{error}")))
}

fn write_failures_header(directory: &Path) -> R<()> {
    let path = directory.join("failures.csv");
    let needs_header = fs::metadata(&path)
        .map(|metadata| metadata.len() == 0)
        .unwrap_or(true);
    if needs_header {
        fs::write(&path, "stage,detail,fold,seed,method,profile,progress\n")
            .map_err(|error| Failure::new("evidence", format!("{}: {error}", path.display())))?;
    }
    Ok(())
}

fn write_folds(directory: &Path, folds: &[TimeFold]) -> R<()> {
    write_table(
        &directory.join("folds.csv"),
        &[
            "fold",
            "cutoff",
            "train_ranges",
            "train_candidates",
            "train_feature_unavailable",
            "train_label_unavailable",
            "train_eligible",
            "test_range",
            "test_candidates",
            "test_feature_unavailable",
            "test_eligible",
            "first_test_year",
            "last_test_year",
            "outcome",
        ],
        &fold_rows(folds),
    )
}

fn fold_rows(folds: &[TimeFold]) -> Vec<Vec<String>> {
    folds
        .iter()
        .map(|fold| {
            let counts = fold.exclusion_counts();
            let test = fold.test_range();
            let first_year = FIRST_DECISION_YEAR + test.start as u16;
            let last_year = FIRST_DECISION_YEAR + (test.end - 1) as u16;
            vec![
                fold.scheduled_id().to_string(),
                fold.cutoff().to_string(),
                format!("{:?}", fold.train_ranges()),
                counts.train_candidates.to_string(),
                counts.train_feature_unavailable.to_string(),
                counts.train_label_unavailable.to_string(),
                counts.train_eligible.to_string(),
                format!("{test:?}"),
                counts.test_candidates.to_string(),
                counts.test_feature_unavailable.to_string(),
                counts.test_eligible.to_string(),
                first_year.to_string(),
                last_year.to_string(),
                format!("{:?}", fold.outcome()),
            ]
        })
        .collect()
}

fn load_dataset(path: &Path) -> R<Dataset> {
    let bytes = fs::read(path)
        .map_err(|error| Failure::new("input", format!("{}: {error}", path.display())))?;
    if bytes.len() != CSV_BYTES {
        return fail(
            "input",
            format!("expected {CSV_BYTES} bytes, found {}", bytes.len()),
        );
    }
    let digest = sha256_hex(&bytes);
    if digest != CSV_SHA256 {
        return fail(
            "input",
            format!("expected SHA-256 {CSV_SHA256}, found {digest}"),
        );
    }

    let mut reader = ReaderBuilder::new()
        .has_headers(true)
        .from_reader(bytes.as_slice());
    let headers = reader
        .headers()
        .map_err(|error| Failure::new("csv", format!("header: {error}")))?;
    let actual_header: Vec<&str> = headers.iter().collect();
    if actual_header != CSV_HEADER {
        return fail(
            "csv",
            format!("expected header {CSV_HEADER:?}, found {actual_header:?}"),
        );
    }

    let mut years = Vec::with_capacity(ROW_COUNT);
    let mut y64 = Vec::with_capacity(ROW_COUNT);
    let mut y32 = Vec::with_capacity(ROW_COUNT);
    for (index, record) in reader.records().enumerate() {
        let record =
            record.map_err(|error| Failure::new("csv", format!("row {index}: {error}")))?;
        if record.len() != 2 {
            return fail(
                "csv",
                format!("row {index}: expected 2 fields, found {}", record.len()),
            );
        }
        let year_text = record.get(0).expect("record has two fields");
        let value_text = record.get(1).expect("record has two fields");
        let year: u16 = year_text
            .parse()
            .map_err(|error| Failure::new("csv", format!("row {index} YEAR: {error}")))?;
        let expected_year = FIRST_YEAR + index as u16;
        if year != expected_year {
            return fail(
                "csv",
                format!("row {index}: expected YEAR {expected_year}, found {year}"),
            );
        }
        let value64: f64 = value_text
            .parse()
            .map_err(|error| Failure::new("csv", format!("row {index} SUNACTIVITY: {error}")))?;
        let value32: f32 = value_text.parse().map_err(|error| {
            Failure::new("csv", format!("row {index} SUNACTIVITY f32: {error}"))
        })?;
        if !value64.is_finite() {
            return fail("csv", format!("row {index}: non-finite f64 value"));
        }
        if !value32.is_finite() {
            return fail("csv", format!("row {index}: non-finite f32 value"));
        }
        years.push(year);
        y64.push(value64);
        y32.push(value32);
    }
    if years.len() != ROW_COUNT {
        return fail(
            "csv",
            format!("expected {ROW_COUNT} data rows, found {}", years.len()),
        );
    }
    if years.first() != Some(&FIRST_YEAR) || years.last() != Some(&LAST_YEAR) {
        return fail("csv", "year range is not 1700..=2008");
    }
    Ok(Dataset { years, y64, y32 })
}

fn build_time_rows(dataset: &Dataset, maturity_1808: Option<i64>) -> R<Vec<TimeRow>> {
    let _ = dataset;
    let mut rows = Vec::with_capacity(304);
    for year in FIRST_DECISION_YEAR..=LAST_YEAR {
        let decision = 2 * (year as i64 - FIRST_DECISION_YEAR as i64);
        let mut label_available = decision + 3;
        if year == 1808 {
            if let Some(value) = maturity_1808 {
                label_available = value;
            }
        }
        let mut features_available = i64::MIN;
        for lag in 2..=5 {
            let lag_year = year as i64 - lag;
            let maturity = if lag_year == 1808 {
                maturity_1808.unwrap_or(2 * (1808 - FIRST_DECISION_YEAR as i64) + 3)
            } else {
                2 * (lag_year - FIRST_DECISION_YEAR as i64) + 3
            };
            features_available = features_available.max(maturity);
        }
        if features_available >= decision {
            return fail(
                "metadata",
                format!("year {year} features available at {features_available} >= {decision}"),
            );
        }
        rows.push(TimeRow {
            decision_at: decision,
            features_available_at: features_available,
            label_available_at: Some(label_available),
        });
    }
    Ok(rows)
}

fn schedule(rows: &[TimeRow]) -> R<Vec<TimeFold>> {
    let coverage = TimeCoverage::new(0, COVERAGE_END, 0);
    let spec = TimeWindowSpec::new(TRAIN_DURATION, TEST_DURATION, STEP, GAP, SCHEDULE_CAP);
    let folds = expanding_time(rows.len(), rows, coverage, spec)
        .map_err(|error| Failure::new("schedule", format!("{error:?}")))?;
    let folds: Vec<TimeFold> = folds.collect();
    if folds.len() != SCHEDULE_CAP {
        return fail(
            "schedule",
            format!("expected {SCHEDULE_CAP} folds, found {}", folds.len()),
        );
    }
    Ok(folds)
}

fn check_schedule(folds: &[TimeFold]) -> R<()> {
    for (index, fold) in folds.iter().enumerate() {
        let expected_cutoff = TRAIN_DURATION as i64 + (STEP * index as u64) as i64;
        let train_end = 103 + 20 * index;
        let test_start = 104 + 20 * index;
        let test_end = 124 + 20 * index;
        if fold.scheduled_id() != index {
            return fail("schedule", format!("fold {index}: scheduled id mismatch"));
        }
        if fold.cutoff() != expected_cutoff {
            return fail(
                "schedule",
                format!(
                    "fold {index}: cutoff {} != {expected_cutoff}",
                    fold.cutoff()
                ),
            );
        }
        let expected_train: Vec<std::ops::Range<usize>> = std::iter::once(0..train_end).collect();
        if fold.train_ranges() != expected_train.as_slice() {
            return fail(
                "schedule",
                format!("fold {index}: train ranges {:?}", fold.train_ranges()),
            );
        }
        if fold.test_range() != (test_start..test_end) {
            return fail(
                "schedule",
                format!("fold {index}: test range {:?}", fold.test_range()),
            );
        }
        let expected_counts = ExclusionCounts {
            train_candidates: 104 + 20 * index,
            train_feature_unavailable: 0,
            train_label_unavailable: 1,
            train_eligible: 103 + 20 * index,
            test_candidates: 20,
            test_feature_unavailable: 0,
            test_eligible: 20,
        };
        if fold.exclusion_counts() != expected_counts {
            return fail(
                "schedule",
                format!("fold {index}: counts {:?}", fold.exclusion_counts()),
            );
        }
        if fold.outcome() != TimeFoldOutcome::Usable {
            return fail("schedule", format!("fold {index}: not usable"));
        }
        let first_test_year = FIRST_DECISION_YEAR + test_start as u16;
        let last_test_year = FIRST_DECISION_YEAR + (test_end - 1) as u16;
        if first_test_year != 1809 + 20 * index as u16 || last_test_year != 1828 + 20 * index as u16
        {
            return fail("schedule", format!("fold {index}: test year mapping"));
        }
    }
    Ok(())
}
fn evaluate_fold(dataset: &Dataset, fold: &TimeFold, seeds: &[u64]) -> R<FoldReport> {
    let train_indices: Vec<usize> = fold
        .train_ranges()
        .iter()
        .flat_map(|range| range.clone())
        .collect();
    let test_indices: Vec<usize> = fold.test_range().collect();
    let train_years: Vec<u16> = train_indices
        .iter()
        .map(|&index| FIRST_DECISION_YEAR + index as u16)
        .collect();
    let test_years: Vec<u16> = test_indices
        .iter()
        .map(|&index| FIRST_DECISION_YEAR + index as u16)
        .collect();
    let test_ticks: Vec<i64> = test_indices.iter().map(|&index| 2 * index as i64).collect();

    check_scoring_clock(&test_years)
        .map_err(|error| Failure::new("scoring", format!("{error:?}")))?;

    let train_features64 = features64(dataset, &train_years);
    let train_targets64 = targets64(dataset, &train_years);
    let train_features32 = features32(dataset, &train_years);
    let train_targets32 = targets32(dataset, &train_years);
    let test_features64 = features64(dataset, &test_years);
    let test_labels64 = targets64(dataset, &test_years);
    let test_features32 = features32(dataset, &test_years);
    let test_features32_b = narrow_rows(&test_features64)?;

    let config = TreeFitConfig {
        min_samples_leaf: MIN_LEAF,
        max_depth: DEPTH,
        max_leaves: 64,
        ..TreeFitConfig::default()
    };
    let deterministic = fit_deterministic(
        &train_features64,
        &train_targets64,
        &train_features32,
        &train_targets32,
        &config,
    )
    .map_err(|error| {
        error.with_context(
            Some(fold.scheduled_id()),
            None,
            Some("deterministic"),
            None,
            "deterministic fit",
        )
    })?;

    let dt_pred_a = predict_tree64(&deterministic.tree64, &test_features64)?;
    let dt_pred_b = predict_tree32(&deterministic.tree32_b, &test_features32_b)?;
    let dt_pred_c = predict_tree32(&deterministic.tree32_c, &test_features32)?;
    let dt_bits_a = tree_bits64(deterministic.tree64.nodes());
    let dt_bits_b = tree_bits32(deterministic.tree32_b.nodes());
    let dt_bits_c = tree_bits32(deterministic.tree32_c.nodes());
    let dt_route = route_stats(
        std::slice::from_ref(&deterministic.tree64),
        std::slice::from_ref(&deterministic.tree32_b),
        &test_features64,
        &test_features32_b,
        &test_years,
    )?;
    let mean_pred_a = vec![deterministic.mean64; test_years.len()];
    let mean_pred_b = vec![deterministic.mean32_b; test_years.len()];
    let mean_pred_c = vec![deterministic.mean32_c; test_years.len()];

    let gb = fit_gb(
        &train_features64,
        &train_targets64,
        &train_features32,
        &train_targets32,
        &test_features64,
        &test_features32_b,
        &test_features32,
        &test_years,
    )
    .map_err(|error| {
        error.with_context(
            Some(fold.scheduled_id()),
            None,
            Some("gradient_boosting"),
            None,
            "gb fit",
        )
    })?;

    let mut results = Vec::with_capacity(Method::ALL.len() * seeds.len());
    for method in Method::ALL {
        for &seed in seeds {
            let result = match method {
                Method::GradientBoosting => MethodResult {
                    method,
                    seed,
                    seed_invariant: true,
                    pred_a: gb.pred_a.clone(),
                    pred_b: gb.pred_b.clone(),
                    pred_c: gb.pred_c.clone(),
                    bits_a: gb.bits_a.clone(),
                    bits_b: gb.bits_b.clone(),
                    bits_c: gb.bits_c.clone(),
                    nodes_a: gb.nodes_a,
                    nodes_b: gb.nodes_b,
                    nodes_c: gb.nodes_c,
                    route: gb.route.clone(),
                },
                Method::ExtraTrees => fit_extra_trees(
                    fold,
                    seed,
                    &train_features64,
                    &train_targets64,
                    &train_features32,
                    &train_targets32,
                    &test_features64,
                    &test_features32_b,
                    &test_features32,
                    &test_years,
                )
                .map_err(|error| {
                    error.with_context(
                        Some(fold.scheduled_id()),
                        Some(seed),
                        Some("extra_trees"),
                        None,
                        "fit",
                    )
                })?,
                Method::Bag => fit_bag(
                    fold,
                    seed,
                    &train_features64,
                    &train_targets64,
                    &train_features32,
                    &train_targets32,
                    &test_features64,
                    &test_features32_b,
                    &test_features32,
                    &test_years,
                    &config,
                )
                .map_err(|error| {
                    error.with_context(
                        Some(fold.scheduled_id()),
                        Some(seed),
                        Some("bag"),
                        None,
                        "fit",
                    )
                })?,
                Method::DecisionTree => MethodResult {
                    method,
                    seed,
                    seed_invariant: true,
                    pred_a: dt_pred_a.clone(),
                    pred_b: dt_pred_b.clone(),
                    pred_c: dt_pred_c.clone(),
                    bits_a: dt_bits_a.clone(),
                    bits_b: dt_bits_b.clone(),
                    bits_c: dt_bits_c.clone(),
                    nodes_a: deterministic.tree64.nodes().len(),
                    nodes_b: deterministic.tree32_b.nodes().len(),
                    nodes_c: deterministic.tree32_c.nodes().len(),
                    route: dt_route.clone(),
                },
                Method::Mean => MethodResult {
                    method,
                    seed,
                    seed_invariant: true,
                    pred_a: mean_pred_a.clone(),
                    pred_b: mean_pred_b.clone(),
                    pred_c: mean_pred_c.clone(),
                    bits_a: format!("mean:{:016x}", deterministic.mean64.to_bits()),
                    bits_b: format!("mean:{:08x}", deterministic.mean32_b.to_bits()),
                    bits_c: format!("mean:{:08x}", deterministic.mean32_c.to_bits()),
                    nodes_a: 0,
                    nodes_b: 0,
                    nodes_c: 0,
                    route: AbRoute::default(),
                },
            };
            results.push(result);
        }
    }

    let eligible_bits = eligible_bits(dataset, &train_years);
    Ok(FoldReport {
        fold_id: fold.scheduled_id(),
        test_years,
        test_ticks,
        labels64: test_labels64,
        eligible_bits,
        results,
    })
}

fn fit_deterministic(
    features64: &[Vector64],
    targets64: &[f64],
    features32: &[Vector],
    targets32: &[f32],
    config: &TreeFitConfig,
) -> R<DeterministicModels> {
    let rows: Vec<usize> = (0..features64.len()).collect();
    let mean64 = mean64(targets64)?;
    let mean32_b = narrow_checked(mean64)?;
    let mean32_c = mean32(targets32)?;
    let result64 = fit_tree_f64(features64, targets64, &rows, config)
        .map_err(|error| Failure::new("decision_tree_fit_a", format!("{error:?}")))?;
    let tree64 = result64.predictor();
    let tree32_b = result64
        .to_serving_f32(TreeUnderflowPolicy::Reject)
        .map_err(|error| Failure::new("decision_tree_convert_b", format!("{error:?}")))?;
    let result32 = fit_tree_f32(features32, targets32, &rows, config)
        .map_err(|error| Failure::new("decision_tree_fit_c", format!("{error:?}")))?;
    let tree32_c = result32.into_predictor();
    Ok(DeterministicModels {
        mean64,
        mean32_b,
        mean32_c,
        tree64,
        tree32_b,
        tree32_c,
    })
}

#[allow(clippy::too_many_arguments)]
fn fit_gb(
    train64: &[Vector64],
    targets64: &[f64],
    train32: &[Vector],
    targets32: &[f32],
    test64: &[Vector64],
    test32_b: &[Vector],
    test32_c: &[Vector],
    test_years: &[u16],
) -> R<GbModels> {
    let rows: Vec<usize> = (0..train64.len()).collect();
    let mut spec64 = GradientBoostingSpec64::new(
        GB_ROUNDS,
        GB_DEPTH,
        GB_LEAVES,
        GB_MIN_LEAF,
        GB_LAMBDA,
        GB_GAMMA,
        GB_LEARNING_RATE,
    );
    spec64.limits.max_work = 1 << 30;
    let model_a = fit_f64(train64, targets64, &rows, &spec64)
        .map_err(|error| Failure::new("gb_fit_a", format!("{error:?}")))?;
    let model_b = model_a
        .to_serving_f32()
        .map_err(|error| Failure::new("gb_convert_b", format!("{error:?}")))?;
    let mut spec32 = GradientBoostingSpec32::new(
        GB_ROUNDS,
        GB_DEPTH,
        GB_LEAVES,
        GB_MIN_LEAF,
        GB_LAMBDA as f32,
        GB_GAMMA as f32,
        GB_LEARNING_RATE as f32,
    );
    spec32.limits.max_work = 1 << 30;
    let model_c = fit_f32(train32, targets32, &rows, &spec32)
        .map_err(|error| Failure::new("gb_fit_c", format!("{error:?}")))?;

    let pred_a = test64
        .iter()
        .map(|row| {
            model_a
                .predict(row)
                .map_err(|error| Failure::new("gb_predict_a", format!("{error:?}")))
        })
        .collect::<R<Vec<_>>>()?;
    let pred_b = test32_b
        .iter()
        .map(|row| {
            model_b
                .predict(row)
                .map_err(|error| Failure::new("gb_predict_b", format!("{error:?}")))
        })
        .collect::<R<Vec<_>>>()?;
    let pred_c = test32_c
        .iter()
        .map(|row| {
            model_c
                .predict(row)
                .map_err(|error| Failure::new("gb_predict_c", format!("{error:?}")))
        })
        .collect::<R<Vec<_>>>()?;
    let route = route_stats(
        model_a.trees(),
        model_b.trees(),
        test64,
        test32_b,
        test_years,
    )?;
    Ok(GbModels {
        pred_a,
        pred_b,
        pred_c,
        bits_a: gb_bits64(&model_a),
        bits_b: gb_bits32(&model_b),
        bits_c: gb_bits32(&model_c),
        nodes_a: node_count64(model_a.trees()),
        nodes_b: node_count32(model_b.trees()),
        nodes_c: node_count32(model_c.trees()),
        route,
    })
}

fn gb_bits64(model: &GradientBoosting64) -> String {
    format!(
        "gb64:f0={:016x};cap={};n={};{}",
        model.initial_score().to_bits(),
        model.max_predictions(),
        node_count64(model.trees()),
        forest_bits64(model.trees())
    )
}

fn gb_bits32(model: &GradientBoosting) -> String {
    format!(
        "gb32:f0={:08x};cap={};n={};{}",
        model.initial_score().to_bits(),
        model.max_predictions(),
        node_count32(model.trees()),
        forest_bits32(model.trees())
    )
}

#[allow(clippy::too_many_arguments)]
fn fit_extra_trees(
    fold: &TimeFold,
    seed: u64,
    train64: &[Vector64],
    targets64: &[f64],
    train32: &[Vector],
    targets32: &[f32],
    test64: &[Vector64],
    test32_b: &[Vector],
    test32_c: &[Vector],
    test_years: &[u16],
) -> R<MethodResult> {
    let spec = ExtraTreesSpec::new(
        MEMBERS,
        ET_K,
        DEPTH,
        MIN_LEAF,
        seed,
        fold.scheduled_id() as u16,
    );
    let a = ExtraTrees64::fit_f64(train64, targets64, &spec)
        .map_err(|error| Failure::new("extra_trees_fit_a", format!("{error:?}")))?;
    a.validate()
        .map_err(|error| Failure::new("extra_trees_validate_a", format!("{error:?}")))?;
    let b = a
        .to_serving_f32(TreeUnderflowPolicy::Reject)
        .map_err(|error| Failure::new("extra_trees_convert_b", format!("{error:?}")))?;
    b.validate()
        .map_err(|error| Failure::new("extra_trees_validate_b", format!("{error:?}")))?;
    let c = ExtraTrees::fit_f32(train32, targets32, &spec)
        .map_err(|error| Failure::new("extra_trees_fit_c", format!("{error:?}")))?;
    c.validate()
        .map_err(|error| Failure::new("extra_trees_validate_c", format!("{error:?}")))?;
    check_forest_narrowing(a.members(), b.members())?;
    let pred_a = predict_extra64(&a, test64)?;
    let pred_b = predict_extra32(&b, test32_b)?;
    let pred_c = predict_extra32(&c, test32_c)?;
    let route = route_stats(a.members(), b.members(), test64, test32_b, test_years)?;
    Ok(MethodResult {
        method: Method::ExtraTrees,
        seed,
        seed_invariant: false,
        pred_a,
        pred_b,
        pred_c,
        bits_a: forest_bits64(a.members()),
        bits_b: forest_bits32(b.members()),
        bits_c: forest_bits32(c.members()),
        nodes_a: node_count64(a.members()),
        nodes_b: node_count32(b.members()),
        nodes_c: node_count32(c.members()),
        route,
    })
}

#[allow(clippy::too_many_arguments)]
fn fit_bag(
    fold: &TimeFold,
    seed: u64,
    train64: &[Vector64],
    targets64: &[f64],
    train32: &[Vector],
    targets32: &[f32],
    test64: &[Vector64],
    test32_b: &[Vector],
    test32_c: &[Vector],
    test_years: &[u16],
    config: &TreeFitConfig,
) -> R<MethodResult> {
    let units: Vec<SampleUnit> = (0..train64.len())
        .map(|index| SampleUnit {
            rows: std::iter::once(index..index + 1).collect(),
            outcomes: Vec::new(),
            sequence: 0,
        })
        .collect();
    let spec = BaggingSpec::new(
        MEMBERS,
        SamplingMode::Method(SampleMethod::WithReplacement),
        train64.len(),
        seed,
        fold.scheduled_id(),
    );
    let a = DecisionTreeBag64::fit(train64, targets64, &units, &spec, config)
        .map_err(|error| Failure::new("bag_fit_a", format!("{error:?}")))?;
    let b = DecisionTreeBag::fit_from_f64(
        train64,
        targets64,
        &units,
        &spec,
        config,
        TreeUnderflowPolicy::Reject,
    )
    .map_err(|error| Failure::new("bag_convert_b", format!("{error:?}")))?;
    let c = DecisionTreeBag::fit_f32(train32, targets32, &units, &spec, config)
        .map_err(|error| Failure::new("bag_fit_c", format!("{error:?}")))?;
    check_forest_narrowing(a.members(), b.members())?;
    let pred_a = predict_bag64(&a, test64)?;
    let pred_b = predict_bag32(&b, test32_b)?;
    let pred_c = predict_bag32(&c, test32_c)?;
    let route = route_stats(a.members(), b.members(), test64, test32_b, test_years)?;
    Ok(MethodResult {
        method: Method::Bag,
        seed,
        seed_invariant: false,
        pred_a,
        pred_b,
        pred_c,
        bits_a: forest_bits64(a.members()),
        bits_b: forest_bits32(b.members()),
        bits_c: forest_bits32(c.members()),
        nodes_a: node_count64(a.members()),
        nodes_b: node_count32(b.members()),
        nodes_c: node_count32(c.members()),
        route,
    })
}

fn features64(dataset: &Dataset, years: &[u16]) -> Vec<Vector64> {
    years
        .iter()
        .map(|&year| {
            Vector64::from_slice(&[
                dataset.value64(year - 2),
                dataset.value64(year - 3),
                dataset.value64(year - 4),
                dataset.value64(year - 5),
            ])
        })
        .collect()
}

fn features32(dataset: &Dataset, years: &[u16]) -> Vec<Vector> {
    years
        .iter()
        .map(|&year| {
            Vector::from_slice(&[
                dataset.value32(year - 2),
                dataset.value32(year - 3),
                dataset.value32(year - 4),
                dataset.value32(year - 5),
            ])
        })
        .collect()
}

fn targets64(dataset: &Dataset, years: &[u16]) -> Vec<f64> {
    years.iter().map(|&year| dataset.value64(year)).collect()
}

fn targets32(dataset: &Dataset, years: &[u16]) -> Vec<f32> {
    years.iter().map(|&year| dataset.value32(year)).collect()
}

fn narrow_rows(rows: &[Vector64]) -> R<Vec<Vector>> {
    rows.iter()
        .map(|row| {
            let mut values = Vec::with_capacity(row.as_slice().len());
            for &value in row.as_slice() {
                values.push(narrow_checked(value)?);
            }
            Ok(Vector::from_slice(&values))
        })
        .collect()
}

fn narrow_checked(value: f64) -> R<f32> {
    if !value.is_finite() {
        return fail("narrow", "non-finite value");
    }
    if value.abs() > f32::MAX as f64 {
        return fail("narrow", "value overflows f32");
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() {
        return fail("narrow", "narrowed value is not finite");
    }
    if value != 0.0 && narrowed == 0.0 {
        return fail("narrow", "nonzero value underflows to zero");
    }
    Ok(narrowed)
}

fn mean64(values: &[f64]) -> R<f64> {
    if values.is_empty() {
        return fail("mean", "empty input");
    }
    let mut sum = 0.0_f64;
    for &value in values {
        if !value.is_finite() {
            return fail("mean", "non-finite input");
        }
        sum += value;
        if !sum.is_finite() {
            return fail("mean", "non-finite accumulation");
        }
    }
    let mean = sum / values.len() as f64;
    if !mean.is_finite() {
        return fail("mean", "non-finite result");
    }
    Ok(mean)
}

fn mean32(values: &[f32]) -> R<f32> {
    if values.is_empty() {
        return fail("mean", "empty input");
    }
    let mut sum = 0.0_f32;
    for &value in values {
        if !value.is_finite() {
            return fail("mean", "non-finite input");
        }
        sum += value;
        if !sum.is_finite() {
            return fail("mean", "non-finite accumulation");
        }
    }
    let mean = sum / values.len() as f32;
    if !mean.is_finite() {
        return fail("mean", "non-finite result");
    }
    Ok(mean)
}
fn predict_tree64(tree: &DecisionTree64, rows: &[Vector64]) -> R<Vec<f64>> {
    rows.iter()
        .map(|row| {
            tree.predict(row)
                .map_err(|error| Failure::new("predict_tree64", format!("{error:?}")))
        })
        .collect()
}

fn predict_tree32(tree: &DecisionTree, rows: &[Vector]) -> R<Vec<f32>> {
    rows.iter()
        .map(|row| {
            tree.predict(row)
                .map_err(|error| Failure::new("predict_tree32", format!("{error:?}")))
        })
        .collect()
}

fn predict_extra64(model: &ExtraTrees64, rows: &[Vector64]) -> R<Vec<f64>> {
    rows.iter()
        .map(|row| {
            model
                .predict(row)
                .map_err(|error| Failure::new("predict_extra64", format!("{error:?}")))
        })
        .collect()
}

fn predict_extra32(model: &ExtraTrees, rows: &[Vector]) -> R<Vec<f32>> {
    rows.iter()
        .map(|row| {
            model
                .predict(row)
                .map_err(|error| Failure::new("predict_extra32", format!("{error:?}")))
        })
        .collect()
}

fn predict_bag64(model: &DecisionTreeBag64, rows: &[Vector64]) -> R<Vec<f64>> {
    rows.iter()
        .map(|row| {
            model
                .predict(row)
                .map_err(|error| Failure::new("predict_bag64", format!("{error:?}")))
        })
        .collect()
}

fn predict_bag32(model: &DecisionTreeBag, rows: &[Vector]) -> R<Vec<f32>> {
    rows.iter()
        .map(|row| {
            model
                .predict(row)
                .map_err(|error| Failure::new("predict_bag32", format!("{error:?}")))
        })
        .collect()
}

fn check_forest_narrowing(a: &[DecisionTree64], b: &[DecisionTree]) -> R<()> {
    if a.len() != b.len() {
        return fail("narrowing", "member count mismatch");
    }
    for (member_index, (model_a, model_b)) in a.iter().zip(b.iter()).enumerate() {
        if model_a.nodes().len() != model_b.nodes().len() {
            return fail(
                "narrowing",
                format!("member {member_index}: node count mismatch"),
            );
        }
        for (node_index, (node_a, node_b)) in model_a
            .nodes()
            .iter()
            .zip(model_b.nodes().iter())
            .enumerate()
        {
            match (node_a, node_b) {
                (
                    DecisionTreeNode64::Split {
                        feature_index: feature_a,
                        threshold: threshold_a,
                        left: left_a,
                        right: right_a,
                    },
                    DecisionTreeNode::Split {
                        feature_index: feature_b,
                        threshold: threshold_b,
                        left: left_b,
                        right: right_b,
                    },
                ) => {
                    if feature_a != feature_b || left_a != left_b || right_a != right_b {
                        return fail(
                            "narrowing",
                            format!(
                                "member {member_index} node {node_index}: split topology mismatch"
                            ),
                        );
                    }
                    let expected = narrow_checked(*threshold_a)?;
                    if expected.to_bits() != threshold_b.to_bits() {
                        return fail(
                            "narrowing",
                            format!(
                                "member {member_index} node {node_index}: threshold bits mismatch"
                            ),
                        );
                    }
                }
                (
                    DecisionTreeNode64::Leaf { value: value_a },
                    DecisionTreeNode::Leaf { value: value_b },
                ) => {
                    let expected = narrow_checked(*value_a)?;
                    if expected.to_bits() != value_b.to_bits() {
                        return fail(
                            "narrowing",
                            format!("member {member_index} node {node_index}: leaf bits mismatch"),
                        );
                    }
                }
                _ => {
                    return fail(
                        "narrowing",
                        format!("member {member_index} node {node_index}: node kind mismatch"),
                    );
                }
            }
        }
    }
    Ok(())
}

fn tree_bits64(nodes: &[DecisionTreeNode64]) -> String {
    nodes
        .iter()
        .enumerate()
        .map(|(index, node)| match node {
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => format!(
                "{index}:S:{feature_index}:{:016x}:{left}:{right}",
                threshold.to_bits()
            ),
            DecisionTreeNode64::Leaf { value } => {
                format!("{index}:L:{:016x}", value.to_bits())
            }
        })
        .collect::<Vec<_>>()
        .join("|")
}

fn tree_bits32(nodes: &[DecisionTreeNode]) -> String {
    nodes
        .iter()
        .enumerate()
        .map(|(index, node)| match node {
            DecisionTreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => format!(
                "{index}:S:{feature_index}:{:08x}:{left}:{right}",
                threshold.to_bits()
            ),
            DecisionTreeNode::Leaf { value } => format!("{index}:L:{:08x}", value.to_bits()),
        })
        .collect::<Vec<_>>()
        .join("|")
}

fn forest_bits64(members: &[DecisionTree64]) -> String {
    members
        .iter()
        .enumerate()
        .map(|(index, member)| format!("M{index}:{}", tree_bits64(member.nodes())))
        .collect::<Vec<_>>()
        .join(";")
}

fn forest_bits32(members: &[DecisionTree]) -> String {
    members
        .iter()
        .enumerate()
        .map(|(index, member)| format!("M{index}:{}", tree_bits32(member.nodes())))
        .collect::<Vec<_>>()
        .join(";")
}

fn node_count64(members: &[DecisionTree64]) -> usize {
    members.iter().map(|member| member.nodes().len()).sum()
}

fn node_count32(members: &[DecisionTree]) -> usize {
    members.iter().map(|member| member.nodes().len()).sum()
}

struct RouteOne {
    split_decisions: usize,
    first_difference: Option<usize>,
}

fn route_stats(
    a: &[DecisionTree64],
    b: &[DecisionTree],
    rows64: &[Vector64],
    rows32: &[Vector],
    years: &[u16],
) -> R<AbRoute> {
    if a.len() != b.len() || rows64.len() != rows32.len() || rows64.len() != years.len() {
        return fail("route", "shape mismatch");
    }
    let mut stats = AbRoute {
        applicable: true,
        ..AbRoute::default()
    };
    for (row_index, (row64, row32)) in rows64.iter().zip(rows32.iter()).enumerate() {
        for (member_index, (model_a, model_b)) in a.iter().zip(b.iter()).enumerate() {
            stats.compared_member_queries += 1;
            let result = route_one(
                model_a.nodes(),
                model_b.nodes(),
                row64.as_slice(),
                row32.as_slice(),
            )?;
            stats.split_decisions += result.split_decisions;
            if let Some(split) = result.first_difference {
                stats.route_disagreements += 1;
                stats.distinct_affected_splits.insert((member_index, split));
                if stats.first_year.is_none() {
                    stats.first_year = Some(years[row_index]);
                    stats.first_split = Some(split);
                }
            }
        }
    }
    Ok(stats)
}

fn route_one(
    a: &[DecisionTreeNode64],
    b: &[DecisionTreeNode],
    row64: &[f64],
    row32: &[f32],
) -> R<RouteOne> {
    if a.len() != b.len() {
        return fail("route", "node count mismatch");
    }
    let mut index_a = 0usize;
    let mut index_b = 0usize;
    let mut split_decisions = 0usize;
    for _ in 0..=a.len() + b.len() {
        let node_a = a
            .get(index_a)
            .ok_or_else(|| Failure::new("route", "A traversal out of bounds"))?;
        let node_b = b
            .get(index_b)
            .ok_or_else(|| Failure::new("route", "B traversal out of bounds"))?;
        match (node_a, node_b) {
            (
                DecisionTreeNode64::Split {
                    feature_index: feature_a,
                    threshold: threshold_a,
                    left: left_a,
                    right: right_a,
                },
                DecisionTreeNode::Split {
                    feature_index: feature_b,
                    threshold: threshold_b,
                    left: left_b,
                    right: right_b,
                },
            ) => {
                if feature_a != feature_b {
                    return fail("route", "split feature mismatch");
                }
                split_decisions += 1;
                let left64 = row64[*feature_a] <= *threshold_a;
                let left32 = row32[*feature_b] <= *threshold_b;
                if left64 != left32 {
                    return Ok(RouteOne {
                        split_decisions,
                        first_difference: Some(index_a),
                    });
                }
                let next_a = if left64 { *left_a } else { *right_a };
                let next_b = if left32 { *left_b } else { *right_b };
                if next_a != next_b {
                    return Ok(RouteOne {
                        split_decisions,
                        first_difference: None,
                    });
                }
                index_a = next_a;
                index_b = next_b;
            }
            (DecisionTreeNode64::Leaf { .. }, DecisionTreeNode::Leaf { .. }) => {
                return Ok(RouteOne {
                    split_decisions,
                    first_difference: None,
                });
            }
            _ => return fail("route", "node kind mismatch"),
        }
    }
    fail("route", "malformed traversal")
}

fn tree_sums(values: &[f64], labels: &[f64]) -> (f64, f64, usize) {
    let mut absolute = 0.0;
    let mut squared = 0.0;
    for (value, label) in values.iter().zip(labels.iter()) {
        let error = value - label;
        absolute += error.abs();
        squared += error * error;
    }
    (absolute, squared, values.len())
}

fn metrics_from_sums(sums: (f64, f64, usize)) -> (f64, f64) {
    let (absolute, squared, count) = sums;
    let count = count as f64;
    (absolute / count, (squared / count).sqrt())
}

fn profile_values(result: &MethodResult, profile: Profile) -> Vec<f64> {
    match profile {
        Profile::A => result.pred_a.clone(),
        Profile::B => result.pred_b.iter().map(|&value| value as f64).collect(),
        Profile::C => result.pred_c.iter().map(|&value| value as f64).collect(),
    }
}

fn prediction_bits64(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn prediction_bits32(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn profile_sums(report: &FoldReport, result: &MethodResult, profile: Profile) -> (f64, f64, usize) {
    tree_sums(&profile_values(result, profile), &report.labels64)
}

fn wins_ties(extra: &[f64], comparator: &[f64], labels: &[f64], squared: bool) -> (usize, usize) {
    let mut wins = 0;
    let mut ties = 0;
    for index in 0..labels.len() {
        let extra_error = if squared {
            (extra[index] - labels[index]).powi(2)
        } else {
            (extra[index] - labels[index]).abs()
        };
        let comparator_error = if squared {
            (comparator[index] - labels[index]).powi(2)
        } else {
            (comparator[index] - labels[index]).abs()
        };
        if extra_error < comparator_error {
            wins += 1;
        } else if extra_error == comparator_error {
            ties += 1;
        }
    }
    (wins, ties)
}

fn find_result(report: &FoldReport, method: Method, seed: u64) -> Option<&MethodResult> {
    report
        .results
        .iter()
        .find(|result| result.method == method && result.seed == seed)
}

fn percentile_nearest_rank(sorted: &[f64], quantile: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let rank = ((quantile * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1]
}

fn eligible_bits(dataset: &Dataset, years: &[u16]) -> String {
    years
        .iter()
        .map(|&year| {
            let f64_features = [
                dataset.value64(year - 2),
                dataset.value64(year - 3),
                dataset.value64(year - 4),
                dataset.value64(year - 5),
            ];
            let f32_features = [
                dataset.value32(year - 2),
                dataset.value32(year - 3),
                dataset.value32(year - 4),
                dataset.value32(year - 5),
            ];
            format!(
                "{year}:F64[{:016x},{:016x},{:016x},{:016x}]:F32[{:08x},{:08x},{:08x},{:08x}]:Y64[{:016x}]:Y32[{:08x}]",
                f64_features[0].to_bits(),
                f64_features[1].to_bits(),
                f64_features[2].to_bits(),
                f64_features[3].to_bits(),
                f32_features[0].to_bits(),
                f32_features[1].to_bits(),
                f32_features[2].to_bits(),
                f32_features[3].to_bits(),
                dataset.value64(year).to_bits(),
                dataset.value32(year).to_bits(),
            )
        })
        .collect::<Vec<_>>()
        .join("|")
}

fn mutate_future(dataset: &Dataset) -> Dataset {
    let mut mutated = dataset.clone();
    for year in 1808..=LAST_YEAR {
        if year == 1809 {
            continue;
        }
        let index = Dataset::index(year);
        mutated.y64[index] += 1000.0;
        mutated.y32[index] += 1000.0;
    }
    mutated
}

fn mutate_1808(dataset: &Dataset) -> Dataset {
    let mut mutated = dataset.clone();
    let index = Dataset::index(1808);
    mutated.y64[index] += 500.0;
    mutated.y32[index] += 500.0;
    mutated
}

struct ControlEvidence {
    rows: Vec<Vec<String>>,
    bit_rows: Vec<Vec<String>>,
}

#[derive(PartialEq, Eq)]
struct Snapshot {
    eligible: String,
    rows: Vec<(String, String, String)>,
}

fn snapshot(report: &FoldReport) -> Snapshot {
    let mut rows = Vec::new();
    for result in &report.results {
        for profile in Profile::ALL {
            let (bits, prediction) = match profile {
                Profile::A => (
                    result.bits_a.clone(),
                    format!("{:016x}", result.pred_a[0].to_bits()),
                ),
                Profile::B => (
                    result.bits_b.clone(),
                    format!("{:08x}", result.pred_b[0].to_bits()),
                ),
                Profile::C => (
                    result.bits_c.clone(),
                    format!("{:08x}", result.pred_c[0].to_bits()),
                ),
            };
            rows.push((
                format!(
                    "{}_{}_{}",
                    result.method.name(),
                    result.seed,
                    profile.name()
                ),
                bits,
                prediction,
            ));
        }
    }
    Snapshot {
        eligible: report.eligible_bits.clone(),
        rows,
    }
}

fn run_controls(
    dataset: &Dataset,
    folds: &[TimeFold],
    reports: &[FoldReport],
) -> R<ControlEvidence> {
    let baseline = snapshot(&reports[0]);
    let mut rows = Vec::new();
    let mut bit_rows = Vec::new();

    let mutated = mutate_future(dataset);
    let changed: Vec<usize> = (0..ROW_COUNT)
        .filter(|&index| {
            dataset.y64[index].to_bits() != mutated.y64[index].to_bits()
                || dataset.y32[index].to_bits() != mutated.y32[index].to_bits()
        })
        .collect();
    let mut expected_changed = vec![Dataset::index(1808)];
    expected_changed.extend((1810..=LAST_YEAR).map(Dataset::index));
    check_control(
        &mut rows,
        "future_mutation",
        "changed_raw_indices",
        &format!("{expected_changed:?}"),
        &format!("{changed:?}"),
        changed == expected_changed,
    )?;
    for year in [1804, 1805, 1806, 1807, 1809] {
        let index = Dataset::index(year);
        let unchanged = dataset.y64[index].to_bits() == mutated.y64[index].to_bits()
            && dataset.y32[index].to_bits() == mutated.y32[index].to_bits();
        check_control(
            &mut rows,
            "future_mutation",
            &format!("preserved_raw_{year}"),
            "unchanged",
            if unchanged { "unchanged" } else { "changed" },
            unchanged,
        )?;
    }
    let mutated_rows = build_time_rows(&mutated, None)?;
    let mutated_folds = schedule(&mutated_rows)?;
    let mutated_report = evaluate_fold(&mutated, &mutated_folds[0], &SEEDS)?;
    let mutated_snapshot = snapshot(&mutated_report);
    check_control(
        &mut rows,
        "future_mutation",
        "eligible_bits_equal",
        &sha256_hex(baseline.eligible.as_bytes()),
        &sha256_hex(mutated_snapshot.eligible.as_bytes()),
        baseline.eligible == mutated_snapshot.eligible,
    )?;
    compare_snapshots(
        &mut rows,
        &mut bit_rows,
        "future_mutation",
        &baseline,
        &mutated_snapshot,
    )?;

    let equality_rows = build_time_rows(dataset, Some(208))?;
    let equality_folds = schedule(&equality_rows)?;
    let equality_fold = &equality_folds[0];
    check_control(
        &mut rows,
        "equality_maturity",
        "fold0_train_eligible",
        "103",
        &equality_fold.exclusion_counts().train_eligible.to_string(),
        equality_fold.exclusion_counts().train_eligible == 103,
    )?;
    check_control(
        &mut rows,
        "equality_maturity",
        "fold0_late_label_excluded",
        "1",
        &equality_fold
            .exclusion_counts()
            .train_label_unavailable
            .to_string(),
        equality_fold.exclusion_counts().train_label_unavailable == 1,
    )?;
    let equality_train_indices: Vec<usize> = equality_fold
        .train_ranges()
        .iter()
        .flat_map(|range| range.clone())
        .collect();
    check_control(
        &mut rows,
        "equality_maturity",
        "1808_not_eligible",
        "absent",
        if equality_train_indices.contains(&103) {
            "present"
        } else {
            "absent"
        },
        !equality_train_indices.contains(&103),
    )?;
    let index_1810 = usize::from(1810 - FIRST_DECISION_YEAR);
    check_control(
        &mut rows,
        "equality_maturity",
        "features_available_1810",
        "208",
        &equality_rows[index_1810].features_available_at.to_string(),
        equality_rows[index_1810].features_available_at == 208,
    )?;
    let index_1808 = usize::from(1808 - FIRST_DECISION_YEAR);
    check_control(
        &mut rows,
        "equality_maturity",
        "label_available_1808",
        "208",
        &equality_rows[index_1808]
            .label_available_at
            .expect("label present")
            .to_string(),
        equality_rows[index_1808].label_available_at == Some(208),
    )?;

    let equality_baseline = snapshot(&evaluate_fold(dataset, equality_fold, &SEEDS)?);
    let equality_mutated_dataset = mutate_1808(dataset);
    let equality_mutated = snapshot(&evaluate_fold(
        &equality_mutated_dataset,
        equality_fold,
        &SEEDS,
    )?);
    let raw_changed = dataset.y64[Dataset::index(1808)].to_bits()
        != equality_mutated_dataset.y64[Dataset::index(1808)].to_bits()
        || dataset.y32[Dataset::index(1808)].to_bits()
            != equality_mutated_dataset.y32[Dataset::index(1808)].to_bits();
    check_control(
        &mut rows,
        "equality_maturity",
        "raw_1808_changed_between_copies",
        "changed",
        if raw_changed { "changed" } else { "unchanged" },
        raw_changed,
    )?;
    compare_snapshots(
        &mut rows,
        &mut bit_rows,
        "equality_maturity",
        &equality_baseline,
        &equality_mutated,
    )?;

    let late_counts: Vec<usize> = folds
        .iter()
        .map(|fold| fold.exclusion_counts().train_label_unavailable)
        .collect();
    check_control(
        &mut rows,
        "delayed_label_exclusion",
        "all_fold_counts",
        "[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]",
        &format!("{late_counts:?}"),
        late_counts == vec![1; SCHEDULE_CAP],
    )?;
    let fold0_train: Vec<usize> = folds[0]
        .train_ranges()
        .iter()
        .flat_map(|range| range.clone())
        .collect();
    let year_1808_index = usize::from(1808 - FIRST_DECISION_YEAR);
    check_control(
        &mut rows,
        "delayed_label_exclusion",
        "1808_absent",
        "absent",
        if fold0_train.contains(&year_1808_index) {
            "present"
        } else {
            "absent"
        },
        !fold0_train.contains(&year_1808_index),
    )?;

    let mut unavailable_rows = build_time_rows(dataset, None)?;
    let unavailable_index = usize::from(1809 - FIRST_DECISION_YEAR);
    unavailable_rows[unavailable_index].features_available_at =
        unavailable_rows[unavailable_index].decision_at;
    let unavailable_folds = schedule(&unavailable_rows)?;
    let unavailable_fold = &unavailable_folds[0];
    let expected_outcome = TimeFoldOutcome::Unusable(UnusableReason::UnavailableTestFeature {
        row: unavailable_index,
        decision_at: unavailable_rows[unavailable_index].decision_at,
        features_available_at: unavailable_rows[unavailable_index].features_available_at,
    });
    check_control(
        &mut rows,
        "feature_availability",
        "fold0_outcome",
        &format!("{expected_outcome:?}"),
        &format!("{:?}", unavailable_fold.outcome()),
        unavailable_fold.outcome() == expected_outcome,
    )?;
    check_control(
        &mut rows,
        "feature_availability",
        "fold0_test_feature_unavailable",
        "1",
        &unavailable_fold
            .exclusion_counts()
            .test_feature_unavailable
            .to_string(),
        unavailable_fold.exclusion_counts().test_feature_unavailable == 1,
    )?;
    check_control(
        &mut rows,
        "feature_availability",
        "fold0_test_eligible",
        "19",
        &unavailable_fold
            .exclusion_counts()
            .test_eligible
            .to_string(),
        unavailable_fold.exclusion_counts().test_eligible == 19,
    )?;

    let observed_test_years: Vec<u16> = reports
        .iter()
        .flat_map(|report| report.test_years.iter().copied())
        .collect();
    let observed_clock = check_scoring_clock(&observed_test_years);
    check_control(
        &mut rows,
        "scoring_clock",
        "observed_years_mature",
        "ok",
        if observed_clock.is_ok() {
            "ok"
        } else {
            "error"
        },
        observed_clock.is_ok(),
    )?;
    let clock_error = check_scoring_clock(&[2009]).expect_err("2009 must be immature");
    let expected_clock_error = ScoringClockError::LabelNotMature {
        year: 2009,
        label_available_at: 611,
        clock: 610,
    };
    check_control(
        &mut rows,
        "scoring_clock",
        "2009_typed",
        &format!("{expected_clock_error:?}"),
        &format!("{clock_error:?}"),
        clock_error == expected_clock_error,
    )?;

    let replay = evaluate_fold(dataset, &folds[0], &SEEDS)?;
    let base_gb = find_result(&reports[0], Method::GradientBoosting, SEEDS[0])
        .ok_or_else(|| Failure::new("control", "missing GB baseline"))?;
    let replay_gb = find_result(&replay, Method::GradientBoosting, SEEDS[0])
        .ok_or_else(|| Failure::new("control", "missing GB replay"))?;
    check_control(
        &mut rows,
        "replay",
        "a_model_bits",
        "equal",
        if base_gb.bits_a == replay_gb.bits_a {
            "equal"
        } else {
            "different"
        },
        base_gb.bits_a == replay_gb.bits_a,
    )?;
    check_control(
        &mut rows,
        "replay",
        "b_model_bits",
        "equal",
        if base_gb.bits_b == replay_gb.bits_b {
            "equal"
        } else {
            "different"
        },
        base_gb.bits_b == replay_gb.bits_b,
    )?;
    check_control(
        &mut rows,
        "replay",
        "c_model_bits",
        "equal",
        if base_gb.bits_c == replay_gb.bits_c {
            "equal"
        } else {
            "different"
        },
        base_gb.bits_c == replay_gb.bits_c,
    )?;
    check_control(
        &mut rows,
        "replay",
        "a_prediction_bits",
        "equal",
        if prediction_bits64(&base_gb.pred_a) == prediction_bits64(&replay_gb.pred_a) {
            "equal"
        } else {
            "different"
        },
        prediction_bits64(&base_gb.pred_a) == prediction_bits64(&replay_gb.pred_a),
    )?;
    check_control(
        &mut rows,
        "replay",
        "b_prediction_bits",
        "equal",
        if prediction_bits32(&base_gb.pred_b) == prediction_bits32(&replay_gb.pred_b) {
            "equal"
        } else {
            "different"
        },
        prediction_bits32(&base_gb.pred_b) == prediction_bits32(&replay_gb.pred_b),
    )?;
    check_control(
        &mut rows,
        "replay",
        "c_prediction_bits",
        "equal",
        if prediction_bits32(&base_gb.pred_c) == prediction_bits32(&replay_gb.pred_c) {
            "equal"
        } else {
            "different"
        },
        prediction_bits32(&base_gb.pred_c) == prediction_bits32(&replay_gb.pred_c),
    )?;

    Ok(ControlEvidence { rows, bit_rows })
}

fn compare_snapshots(
    rows: &mut Vec<Vec<String>>,
    bit_rows: &mut Vec<Vec<String>>,
    control: &str,
    baseline: &Snapshot,
    candidate: &Snapshot,
) -> R<()> {
    if baseline.rows.len() != candidate.rows.len() {
        return fail("control", format!("{control}: snapshot row count mismatch"));
    }
    for (base, other) in baseline.rows.iter().zip(candidate.rows.iter()) {
        let model_equal = base.1 == other.1;
        let prediction_equal = base.2 == other.2;
        bit_rows.push(vec![
            control.to_string(),
            base.0.clone(),
            sha256_hex(baseline.eligible.as_bytes()),
            sha256_hex(base.1.as_bytes()),
            sha256_hex(other.1.as_bytes()),
            base.2.clone(),
            other.2.clone(),
            model_equal.to_string(),
            prediction_equal.to_string(),
        ]);
        check_control(
            rows,
            control,
            &format!("{}_model_bits", base.0),
            "equal",
            if model_equal { "equal" } else { "different" },
            model_equal,
        )?;
        check_control(
            rows,
            control,
            &format!("{}_1809_prediction_bits", base.0),
            "equal",
            if prediction_equal {
                "equal"
            } else {
                "different"
            },
            prediction_equal,
        )?;
    }
    Ok(())
}

fn check_control(
    rows: &mut Vec<Vec<String>>,
    control: &str,
    check: &str,
    expected: &str,
    actual: &str,
    pass: bool,
) -> R<()> {
    rows.push(vec![
        control.to_string(),
        check.to_string(),
        expected.to_string(),
        actual.to_string(),
        pass.to_string(),
    ]);
    if pass {
        Ok(())
    } else {
        fail(
            "control",
            format!("{control}/{check}: expected {expected}, found {actual}"),
        )
    }
}
fn validate_reports(reports: &[FoldReport]) -> R<()> {
    if reports.len() != SCHEDULE_CAP {
        return fail(
            "acceptance",
            format!("expected {SCHEDULE_CAP} reports, got {}", reports.len()),
        );
    }
    let mut total_years = 0usize;
    for report in reports {
        if report.test_years.len() != 20 {
            return fail(
                "acceptance",
                format!(
                    "fold {} has {} test years",
                    report.fold_id,
                    report.test_years.len()
                ),
            );
        }
        total_years += report.test_years.len();
        for &label in &report.labels64 {
            if !label.is_finite() {
                return fail(
                    "acceptance",
                    format!("fold {} has a non-finite label", report.fold_id),
                );
            }
        }
        for method in Method::ALL {
            for &seed in &SEEDS {
                let result = find_result(report, method, seed).ok_or_else(|| {
                    Failure::new(
                        "acceptance",
                        format!("fold {} missing {}/{}", report.fold_id, method.name(), seed),
                    )
                })?;
                let rows = report.test_years.len();
                if result.pred_a.len() != rows
                    || result.pred_b.len() != rows
                    || result.pred_c.len() != rows
                {
                    return fail(
                        "acceptance",
                        format!(
                            "fold {} {}/{} prediction length mismatch",
                            report.fold_id,
                            method.name(),
                            seed
                        ),
                    );
                }
                if result.pred_a.iter().any(|value| !value.is_finite())
                    || result.pred_b.iter().any(|value| !value.is_finite())
                    || result.pred_c.iter().any(|value| !value.is_finite())
                {
                    return fail(
                        "acceptance",
                        format!(
                            "fold {} {}/{} non-finite prediction",
                            report.fold_id,
                            method.name(),
                            seed
                        ),
                    );
                }
                for profile in Profile::ALL {
                    let (mae, rmse) = metrics_from_sums(profile_sums(report, result, profile));
                    if !mae.is_finite() || !rmse.is_finite() {
                        return fail(
                            "acceptance",
                            format!(
                                "fold {} {}/{} {} metric non-finite",
                                report.fold_id,
                                method.name(),
                                seed,
                                profile.name()
                            ),
                        );
                    }
                }
            }
        }
    }
    if total_years != 200 {
        return fail(
            "acceptance",
            format!("expected 200 holdout years, got {total_years}"),
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_evidence(
    directory: &Path,
    input: &Path,
    arguments: &[String],
    run_id: &str,
    dataset: &Dataset,
    folds: &[TimeFold],
    reports: &[FoldReport],
    controls: &ControlEvidence,
) -> R<()> {
    fs::create_dir_all(directory)
        .map_err(|error| Failure::new("evidence", format!("{}: {error}", directory.display())))?;

    let mut fit_rows = Vec::new();
    let mut raw_rows = Vec::new();
    let mut metric_rows = Vec::new();
    let mut comparison_rows = Vec::new();
    let mut ab_metric_rows = Vec::new();
    let mut ab_diff_rows = Vec::new();
    let mut pooled_rows = Vec::new();
    let mut pooled_summary_rows = Vec::new();

    for report in reports {
        for result in &report.results {
            for profile in Profile::ALL {
                let (bits, nodes) = match profile {
                    Profile::A => (&result.bits_a, result.nodes_a),
                    Profile::B => (&result.bits_b, result.nodes_b),
                    Profile::C => (&result.bits_c, result.nodes_c),
                };
                fit_rows.push(vec![
                    report.fold_id.to_string(),
                    result.seed.to_string(),
                    profile.name().to_string(),
                    result.method.name().to_string(),
                    result.seed_invariant.to_string(),
                    nodes.to_string(),
                    sha256_hex(bits.as_bytes()),
                ]);
                let sums = profile_sums(report, result, profile);
                let (mae, rmse) = metrics_from_sums(sums);
                metric_rows.push(vec![
                    report.fold_id.to_string(),
                    result.seed.to_string(),
                    profile.name().to_string(),
                    result.method.name().to_string(),
                    result.seed_invariant.to_string(),
                    sums.2.to_string(),
                    format!("{mae:.12e}"),
                    format!("{rmse:.12e}"),
                ]);
                for (row_index, &year) in report.test_years.iter().enumerate() {
                    let (prediction, label, prediction_bits, label_bits) = match profile {
                        Profile::A => (
                            result.pred_a[row_index],
                            report.labels64[row_index],
                            format!("{:016x}", result.pred_a[row_index].to_bits()),
                            format!("{:016x}", report.labels64[row_index].to_bits()),
                        ),
                        Profile::B => (
                            result.pred_b[row_index] as f64,
                            report.labels64[row_index],
                            format!("{:08x}", result.pred_b[row_index].to_bits()),
                            format!("{:016x}", report.labels64[row_index].to_bits()),
                        ),
                        Profile::C => (
                            result.pred_c[row_index] as f64,
                            report.labels64[row_index],
                            format!("{:08x}", result.pred_c[row_index].to_bits()),
                            format!("{:016x}", report.labels64[row_index].to_bits()),
                        ),
                    };
                    let error = prediction - label;
                    raw_rows.push(vec![
                        report.fold_id.to_string(),
                        result.seed.to_string(),
                        profile.name().to_string(),
                        result.method.name().to_string(),
                        result.seed_invariant.to_string(),
                        year.to_string(),
                        report.test_ticks[row_index].to_string(),
                        format!("{prediction:.12e}"),
                        prediction_bits,
                        format!("{label:.12e}"),
                        label_bits,
                        format!("{error:.12e}"),
                        format!("{:.12e}", error.abs()),
                        format!("{:.12e}", error * error),
                    ]);
                }
            }

            if result.method != Method::GradientBoosting {
                let gb = find_result(report, Method::GradientBoosting, result.seed)
                    .ok_or_else(|| Failure::new("evidence", "missing gradient boosting result"))?;
                for profile in Profile::ALL {
                    let gb_sums = profile_sums(report, gb, profile);
                    let comparator_sums = profile_sums(report, result, profile);
                    let (gb_mae, gb_rmse) = metrics_from_sums(gb_sums);
                    let (comparator_mae, comparator_rmse) = metrics_from_sums(comparator_sums);
                    let gb_values = profile_values(gb, profile);
                    let comparator_values = profile_values(result, profile);
                    let labels = report.labels64.clone();
                    let (mae_wins, mae_ties) =
                        wins_ties(&gb_values, &comparator_values, &labels, false);
                    let (rmse_wins, rmse_ties) =
                        wins_ties(&gb_values, &comparator_values, &labels, true);
                    comparison_rows.push(vec![
                        report.fold_id.to_string(),
                        result.seed.to_string(),
                        profile.name().to_string(),
                        result.method.name().to_string(),
                        format!("{gb_mae:.12e}"),
                        format!("{comparator_mae:.12e}"),
                        format!("{:.12e}", gb_mae - comparator_mae),
                        format!("{gb_rmse:.12e}"),
                        format!("{comparator_rmse:.12e}"),
                        format!("{:.12e}", gb_rmse - comparator_rmse),
                        mae_wins.to_string(),
                        mae_ties.to_string(),
                        rmse_wins.to_string(),
                        rmse_ties.to_string(),
                    ]);
                }
            }

            let (a_mae, a_rmse) = metrics_from_sums(profile_sums(report, result, Profile::A));
            let (b_mae, b_rmse) = metrics_from_sums(profile_sums(report, result, Profile::B));
            ab_metric_rows.push(vec![
                report.fold_id.to_string(),
                result.seed.to_string(),
                result.method.name().to_string(),
                format!("{a_mae:.12e}"),
                format!("{b_mae:.12e}"),
                format!("{:.12e}", b_mae - a_mae),
                format!("{a_rmse:.12e}"),
                format!("{b_rmse:.12e}"),
                format!("{:.12e}", b_rmse - a_rmse),
            ]);

            let diffs: Vec<f64> = result
                .pred_b
                .iter()
                .zip(result.pred_a.iter())
                .map(|(&b, &a)| (b as f64 - a).abs())
                .collect();
            let mut sorted = diffs.clone();
            sorted.sort_by(f64::total_cmp);
            let max_abs = sorted.last().copied().unwrap_or(f64::NAN);
            ab_diff_rows.push(vec![
                report.fold_id.to_string(),
                result.seed.to_string(),
                result.method.name().to_string(),
                result.route.applicable.to_string(),
                diffs.len().to_string(),
                format!("{:.12e}", percentile_nearest_rank(&sorted, 0.50)),
                format!("{:.12e}", percentile_nearest_rank(&sorted, 0.95)),
                format!("{:.12e}", percentile_nearest_rank(&sorted, 0.99)),
                format!("{max_abs:.12e}"),
                result.route.compared_member_queries.to_string(),
                result.route.route_disagreements.to_string(),
                result.route.split_decisions.to_string(),
                result.route.distinct_affected_splits.len().to_string(),
                result
                    .route
                    .first_year
                    .map(|year| year.to_string())
                    .unwrap_or_default(),
                result
                    .route
                    .first_split
                    .map(|split| split.to_string())
                    .unwrap_or_default(),
            ]);
        }
    }

    for seed in SEEDS {
        for profile in Profile::ALL {
            for method in Method::ALL {
                let mut absolute = 0.0;
                let mut squared = 0.0;
                let mut count = 0usize;
                for report in reports {
                    let result = find_result(report, method, seed)
                        .ok_or_else(|| Failure::new("pooled", "missing result"))?;
                    let sums = profile_sums(report, result, profile);
                    absolute += sums.0;
                    squared += sums.1;
                    count += sums.2;
                }
                let mae = absolute / count as f64;
                let rmse = (squared / count as f64).sqrt();
                pooled_rows.push(vec![
                    seed.to_string(),
                    profile.name().to_string(),
                    method.name().to_string(),
                    count.to_string(),
                    format!("{absolute:.12e}"),
                    format!("{squared:.12e}"),
                    format!("{mae:.12e}"),
                    format!("{rmse:.12e}"),
                    "true".to_string(),
                ]);
            }
        }
    }

    for profile in Profile::ALL {
        for method in Method::ALL {
            let selected: Vec<&Vec<String>> = pooled_rows
                .iter()
                .filter(|row| row[1] == profile.name() && row[2] == method.name())
                .collect();
            let mut maes: Vec<f64> = selected
                .iter()
                .map(|row| row[6].parse::<f64>().expect("mae"))
                .collect();
            let mut rmses: Vec<f64> = selected
                .iter()
                .map(|row| row[7].parse::<f64>().expect("rmse"))
                .collect();
            maes.sort_by(f64::total_cmp);
            rmses.sort_by(f64::total_cmp);
            pooled_summary_rows.push(vec![
                profile.name().to_string(),
                method.name().to_string(),
                maes.len().to_string(),
                format!("{:.12e}", maes[maes.len() / 2]),
                format!("{:.12e}", maes[0]),
                format!("{:.12e}", maes[maes.len() - 1]),
                format!("{:.12e}", rmses[rmses.len() / 2]),
                format!("{:.12e}", rmses[0]),
                format!("{:.12e}", rmses[rmses.len() - 1]),
            ]);
        }
    }

    write_table(
        &directory.join("fit_bits.csv"),
        &[
            "fold",
            "seed",
            "profile",
            "method",
            "seed_invariant",
            "nodes",
            "bits_sha256",
        ],
        &fit_rows,
    )?;
    write_table(
        &directory.join("metrics.csv"),
        &[
            "fold",
            "seed",
            "profile",
            "method",
            "seed_invariant",
            "rows",
            "mae",
            "rmse",
        ],
        &metric_rows,
    )?;
    write_table(
        &directory.join("comparisons.csv"),
        &[
            "fold",
            "seed",
            "profile",
            "comparator",
            "gb_mae",
            "comparator_mae",
            "delta_mae",
            "gb_rmse",
            "comparator_rmse",
            "delta_rmse",
            "gb_mae_wins",
            "gb_mae_ties",
            "gb_rmse_wins",
            "gb_rmse_ties",
        ],
        &comparison_rows,
    )?;
    write_table(
        &directory.join("ab_metrics.csv"),
        &[
            "fold",
            "seed",
            "method",
            "mae_a",
            "mae_b",
            "delta_mae_b_minus_a",
            "rmse_a",
            "rmse_b",
            "delta_rmse_b_minus_a",
        ],
        &ab_metric_rows,
    )?;
    write_table(
        &directory.join("ab_diffs.csv"),
        &[
            "fold",
            "seed",
            "method",
            "route_applicable",
            "rows",
            "p50_abs_diff",
            "p95_abs_diff",
            "p99_abs_diff",
            "max_abs_diff",
            "compared_member_queries",
            "route_disagreements",
            "split_decisions",
            "distinct_affected_splits",
            "first_disagreement_year",
            "first_disagreement_split",
        ],
        &ab_diff_rows,
    )?;
    write_table(
        &directory.join("raw_predictions.csv"),
        &[
            "fold",
            "seed",
            "profile",
            "method",
            "seed_invariant",
            "year",
            "tick",
            "prediction",
            "prediction_bits",
            "target",
            "target_bits",
            "error",
            "abs_error",
            "squared_error",
        ],
        &raw_rows,
    )?;
    write_table(
        &directory.join("pooled.csv"),
        &[
            "seed",
            "profile",
            "method",
            "rows",
            "sum_abs_error",
            "sum_squared_error",
            "mae",
            "rmse",
            "seed_complete",
        ],
        &pooled_rows,
    )?;
    write_table(
        &directory.join("pooled_summary.csv"),
        &[
            "profile",
            "method",
            "seeds",
            "mae_median",
            "mae_min",
            "mae_max",
            "rmse_median",
            "rmse_min",
            "rmse_max",
        ],
        &pooled_summary_rows,
    )?;
    write_table(
        &directory.join("controls.csv"),
        &["control", "check", "expected", "actual", "pass"],
        &controls.rows,
    )?;
    write_table(
        &directory.join("control_bits.csv"),
        &[
            "control",
            "result_profile",
            "eligible_sha256",
            "model_sha256",
            "candidate_model_sha256",
            "prediction_bits",
            "candidate_prediction_bits",
            "model_equal",
            "prediction_equal",
        ],
        &controls.bit_rows,
    )?;

    fs::write(
        directory.join("manifest.txt"),
        manifest_text(
            input,
            arguments,
            run_id,
            dataset,
            folds,
            reports,
            &controls.rows,
        ),
    )
    .map_err(|error| Failure::new("evidence", format!("manifest: {error}")))?;
    Ok(())
}

fn write_table(path: &Path, header: &[&str], rows: &[Vec<String>]) -> R<()> {
    let mut writer = WriterBuilder::new()
        .from_path(path)
        .map_err(|error| Failure::new("evidence", format!("{}: {error}", path.display())))?;
    writer
        .write_record(header)
        .map_err(|error| Failure::new("evidence", format!("{}: {error}", path.display())))?;
    for row in rows {
        writer
            .write_record(row)
            .map_err(|error| Failure::new("evidence", format!("{}: {error}", path.display())))?;
    }
    writer
        .flush()
        .map_err(|error| Failure::new("evidence", format!("{}: {error}", path.display())))
}

fn append_failure(directory: &Path, failure: &Failure) -> R<()> {
    let path = directory.join("failures.csv");
    let needs_header = fs::metadata(&path)
        .map(|metadata| metadata.len() == 0)
        .unwrap_or(true);
    let file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|error| Failure::new("evidence", format!("{}: {error}", path.display())))?;
    let mut writer = WriterBuilder::new().has_headers(false).from_writer(file);
    if needs_header {
        writer
            .write_record([
                "stage", "detail", "fold", "seed", "method", "profile", "progress",
            ])
            .map_err(|error| Failure::new("evidence", format!("failures header: {error}")))?;
    }
    let fold = failure
        .fold
        .map(|value| value.to_string())
        .unwrap_or_default();
    let seed = failure
        .seed
        .map(|value| value.to_string())
        .unwrap_or_default();
    writer
        .write_record([
            failure.stage,
            failure.detail.as_ref(),
            fold.as_str(),
            seed.as_str(),
            failure.method.unwrap_or(""),
            failure.profile.unwrap_or(""),
            failure.progress.as_ref(),
        ])
        .map_err(|error| Failure::new("evidence", format!("failures row: {error}")))?;
    writer
        .flush()
        .map_err(|error| Failure::new("evidence", format!("failures flush: {error}")))
}

fn manifest_text(
    input: &Path,
    arguments: &[String],
    run_id: &str,
    dataset: &Dataset,
    folds: &[TimeFold],
    reports: &[FoldReport],
    controls: &[Vec<String>],
) -> String {
    let command = arguments.join(" ");
    let cwd = std::env::current_dir()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|error| format!("<error: {error}>"));
    let git_head = command_output("git", &["rev-parse", "HEAD"]);
    let git_branch = command_output("git", &["rev-parse", "--abbrev-ref", "HEAD"]);
    let git_status = command_output("git", &["status", "--porcelain"]);
    let rustc = command_output("rustc", &["-Vv"]);
    let cargo = command_output("cargo", &["-V"]);
    let source_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/gradient_boosting_sunspots.rs");
    let source_sha = fs::read(&source_path)
        .map(|bytes| sha256_hex(&bytes))
        .unwrap_or_else(|error| format!("<error: {error}>"));
    let lock_sha = fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.lock"))
        .map(|bytes| sha256_hex(&bytes))
        .unwrap_or_else(|error| format!("<error: {error}>"));
    let csv_bytes = fs::read(input).map(|bytes| bytes.len()).unwrap_or_default();
    let csv_sha = fs::read(input)
        .map(|bytes| sha256_hex(&bytes))
        .unwrap_or_default();
    let passed_controls = controls.iter().filter(|row| row[4] == "true").count();
    format!(
        "run_id: {run_id}\nrun_status: see status.txt\ncommand: {command}\ncwd: {cwd}\ngit_head: {git_head}\ngit_branch: {git_branch}\ngit_status:\n{git_status}\nrustc:\n{rustc}\ncargo: {cargo}\nsource: {}\nsource_sha256: {source_sha}\nCargo.lock_sha256: {lock_sha}\ninput: {}\ninput_bytes: {csv_bytes}\ninput_sha256: {csv_sha}\nheader: YEAR,SUNACTIVITY\nrows: {}\nyears: 1700..=2008\nwarmup: 1700..=1704\ndecision_formula: d=2*(year-1705)\nlags: y(t-2),y(t-3),y(t-4),y(t-5)\nfeatures_available_at: max lag maturity\ndefault_features_available_at: d-1\nlabel_available_at: d+3\ncoverage: [0,608)\nanchor: 0\nspec: (208,40,40,0,10)\nscoring_clock: {SCORING_CLOCK}\nprofiles: gb_A=f64, gb_B=checked-A-to-B+f32-serving, gb_C=direct-f32; comparator_A=f64, comparator_B=checked-f32, comparator_C=direct-f32\ncommon_scoring_targets: f64 labels64 for GB A/B/C and comparators\ngb_config: rounds={GB_ROUNDS},max_depth={GB_DEPTH},max_leaves={GB_LEAVES},min_samples_leaf={GB_MIN_LEAF},lambda={GB_LAMBDA},gamma={GB_GAMMA},learning_rate={GB_LEARNING_RATE}\ncomparators: mean,decision_tree,bag,extra_trees\nmembers: {MEMBERS}\ndepth: {DEPTH}\nmin_leaf: {MIN_LEAF}\nextra_trees_k: {ET_K}\nseeds: {:?}\nseed_note: delivered XOR P9 with these five frozen seeds gives the same 32-member seed set in different orders in each fold; seeds and sampler unchanged\nfolds: {}\nreports: {}\nraw_rows: {}\ncontrols: {} total, {passed_controls} passed\n",
        source_path.display(),
        input.display(),
        dataset.years.len(),
        SEEDS,
        folds.len(),
        reports.len(),
        reports.len() * Method::ALL.len() * SEEDS.len() * Profile::ALL.len() * 20,
        controls.len(),
    )
}

fn command_output(command: &str, arguments: &[&str]) -> String {
    std::process::Command::new(command)
        .args(arguments)
        .output()
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .unwrap_or_else(|error| format!("<error: {error}>"))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    format!("{digest:x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf64(value: f64) -> DecisionTreeNode64 {
        DecisionTreeNode64::Leaf { value }
    }

    fn leaf32(value: f32) -> DecisionTreeNode {
        DecisionTreeNode::Leaf { value }
    }

    fn split64(left: usize, right: usize) -> DecisionTreeNode64 {
        DecisionTreeNode64::Split {
            feature_index: 0,
            threshold: 0.5,
            left,
            right,
        }
    }

    fn split32(threshold: f32, left: usize, right: usize) -> DecisionTreeNode {
        DecisionTreeNode::Split {
            feature_index: 0,
            threshold,
            left,
            right,
        }
    }

    #[test]
    fn crafted_route_branch_flip_is_counted_at_actual_split() {
        let a = vec![split64(1, 2), leaf64(1.0), leaf64(2.0)];
        let b = vec![split32(0.25, 2, 1), leaf32(3.0), leaf32(4.0)];
        let result = route_one(&a, &b, &[0.4], &[0.4]).expect("route comparison");
        assert_eq!(result.split_decisions, 1);
        assert_eq!(result.first_difference, Some(0));
    }

    #[test]
    fn crafted_route_same_branch_child_divergence_does_not_error() {
        let a = vec![split64(1, 2), leaf64(1.0), leaf64(2.0)];
        let b = vec![split32(0.5, 2, 1), leaf32(3.0), leaf32(4.0)];
        let result = route_one(&a, &b, &[0.4], &[0.4]).expect("route comparison");
        assert_eq!(result.split_decisions, 1);
        assert_eq!(result.first_difference, None);
    }
}
