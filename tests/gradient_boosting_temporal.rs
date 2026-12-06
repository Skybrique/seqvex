//! GB-3 T3.4 chronological controls on synthetic time-order data.
//!
//! These tests use the same #121 fold geometry and availability rules as the
//! observed-data harness, but a synthetic series so they run without the
//! external CSV. They exercise the splitter contract and deterministic GB
//! A/B/C replay.

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::trees::decision_tree::{DecisionTreeNode, DecisionTreeNode64};
use seqvex::models::trees::gradient_boosting::{
    GradientBoosting, GradientBoosting64, GradientBoostingSpec32, GradientBoostingSpec64, fit_f32,
    fit_f64,
};
use seqvex::preprocessing::split::{
    ExclusionCounts, TimeCoverage, TimeFold, TimeFoldOutcome, TimeRow, TimeWindowSpec,
    UnusableReason, expanding_time,
};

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
const GB_ROUNDS: usize = 5;
const GB_DEPTH: usize = 2;
const GB_LEAVES: usize = 4;
const GB_MIN_LEAF: usize = 4;

fn build_time_rows(maturity_1808: Option<i64>) -> Vec<TimeRow> {
    let mut rows = Vec::with_capacity(304);
    for year in FIRST_DECISION_YEAR..=LAST_YEAR {
        let decision = 2 * (year as i64 - FIRST_DECISION_YEAR as i64);
        let label_available = if year == 1808 {
            maturity_1808.unwrap_or(decision + 3)
        } else {
            decision + 3
        };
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
        assert!(features_available < decision);
        rows.push(TimeRow {
            decision_at: decision,
            features_available_at: features_available,
            label_available_at: Some(label_available),
        });
    }
    rows
}

fn schedule(rows: &[TimeRow]) -> Vec<TimeFold> {
    let coverage = TimeCoverage::new(0, COVERAGE_END, 0);
    let spec = TimeWindowSpec::new(TRAIN_DURATION, TEST_DURATION, STEP, GAP, SCHEDULE_CAP);
    expanding_time(rows.len(), rows, coverage, spec)
        .expect("valid #121 schedule")
        .collect()
}

fn check_schedule(folds: &[TimeFold]) {
    assert_eq!(folds.len(), SCHEDULE_CAP);
    for (index, fold) in folds.iter().enumerate() {
        let expected_cutoff = TRAIN_DURATION as i64 + (STEP * index as u64) as i64;
        let train_end = 103 + 20 * index;
        let test_start = 104 + 20 * index;
        let test_end = 124 + 20 * index;
        assert_eq!(fold.scheduled_id(), index);
        assert_eq!(fold.cutoff(), expected_cutoff);
        let expected_train: Vec<std::ops::Range<usize>> = std::iter::once(0..train_end).collect();
        assert_eq!(fold.train_ranges(), expected_train.as_slice());
        assert_eq!(fold.test_range(), test_start..test_end);
        assert_eq!(
            fold.exclusion_counts(),
            ExclusionCounts {
                train_candidates: 104 + 20 * index,
                train_feature_unavailable: 0,
                train_label_unavailable: 1,
                train_eligible: 103 + 20 * index,
                test_candidates: 20,
                test_feature_unavailable: 0,
                test_eligible: 20,
            }
        );
        assert_eq!(fold.outcome(), TimeFoldOutcome::Usable);
    }
}

fn total_test_years(folds: &[TimeFold]) -> usize {
    folds.iter().map(|fold| fold.test_range().len()).sum()
}

struct Dataset {
    y64: Vec<f64>,
    y32: Vec<f32>,
}

impl Dataset {
    fn synthetic() -> Self {
        let mut y64 = Vec::with_capacity(ROW_COUNT);
        let mut y32 = Vec::with_capacity(ROW_COUNT);
        for year in FIRST_YEAR..=LAST_YEAR {
            let value = ((year as f64) * 0.37).sin() * 80.0 + 100.0;
            y64.push(value);
            y32.push(value as f32);
        }
        Self { y64, y32 }
    }

    fn index(year: u16) -> usize {
        (year - FIRST_YEAR) as usize
    }

    fn value64(&self, year: u16) -> f64 {
        self.y64[Self::index(year)]
    }

    fn value32(&self, year: u16) -> f32 {
        self.y32[Self::index(year)]
    }

    fn mutate_future(&self) -> Self {
        let mut mutated = Self {
            y64: self.y64.clone(),
            y32: self.y32.clone(),
        };
        for year in 1808..=LAST_YEAR {
            if year == 1809 {
                continue;
            }
            let index = Self::index(year);
            mutated.y64[index] += 1000.0;
            mutated.y32[index] += 1000.0;
        }
        mutated
    }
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

fn years_for(indices: &[usize]) -> Vec<u16> {
    indices
        .iter()
        .map(|&index| FIRST_DECISION_YEAR + index as u16)
        .collect()
}

fn indices_for(fold: &TimeFold, training: bool) -> Vec<usize> {
    if training {
        fold.train_ranges()
            .iter()
            .flat_map(|range| range.clone())
            .collect()
    } else {
        fold.test_range().collect()
    }
}

fn gb_bits64(model: &GradientBoosting64) -> String {
    let mut bits = format!("{:016x}", model.initial_score().to_bits());
    for tree in model.trees() {
        for node in tree.nodes() {
            match node {
                DecisionTreeNode64::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => bits.push_str(&format!(
                    "S{feature_index}:{:016x}:{left}:{right}",
                    threshold.to_bits()
                )),
                DecisionTreeNode64::Leaf { value } => {
                    bits.push_str(&format!("L{:016x}", value.to_bits()));
                }
            }
        }
    }
    bits
}

fn gb_bits32(model: &GradientBoosting) -> String {
    let mut bits = format!("{:08x}", model.initial_score().to_bits());
    for tree in model.trees() {
        for node in tree.nodes() {
            match node {
                DecisionTreeNode::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => bits.push_str(&format!(
                    "S{feature_index}:{:08x}:{left}:{right}",
                    threshold.to_bits()
                )),
                DecisionTreeNode::Leaf { value } => {
                    bits.push_str(&format!("L{:08x}", value.to_bits()));
                }
            }
        }
    }
    bits
}

struct GbOutput {
    bits_a: String,
    bits_b: String,
    bits_c: String,
    pred_a: Vec<f64>,
    pred_b: Vec<f32>,
    pred_c: Vec<f32>,
}

fn fit_gb(dataset: &Dataset, train: &[usize], test: &[usize]) -> GbOutput {
    let train_years = years_for(train);
    let test_years = years_for(test);
    let train_features64 = features64(dataset, &train_years);
    let train_targets64 = targets64(dataset, &train_years);
    let train_features32 = features32(dataset, &train_years);
    let train_targets32 = targets32(dataset, &train_years);
    let test_features64 = features64(dataset, &test_years);
    let test_features32 = features32(dataset, &test_years);

    let rows: Vec<usize> = (0..train.len()).collect();
    let mut spec64 =
        GradientBoostingSpec64::new(GB_ROUNDS, GB_DEPTH, GB_LEAVES, GB_MIN_LEAF, 0.0, 0.0, 0.5);
    spec64.limits.max_work = 1 << 30;
    let a = fit_f64(&train_features64, &train_targets64, &rows, &spec64).unwrap();
    let b = a.to_serving_f32().unwrap();
    let mut spec32 =
        GradientBoostingSpec32::new(GB_ROUNDS, GB_DEPTH, GB_LEAVES, GB_MIN_LEAF, 0.0, 0.0, 0.5);
    spec32.limits.max_work = 1 << 30;
    let c = fit_f32(&train_features32, &train_targets32, &rows, &spec32).unwrap();

    let pred_a = test_features64
        .iter()
        .map(|row| a.predict(row).unwrap())
        .collect();
    let pred_b = test_features32
        .iter()
        .map(|row| b.predict(row).unwrap())
        .collect();
    let pred_c = test_features32
        .iter()
        .map(|row| c.predict(row).unwrap())
        .collect();
    GbOutput {
        bits_a: gb_bits64(&a),
        bits_b: gb_bits32(&b),
        bits_c: gb_bits32(&c),
        pred_a,
        pred_b,
        pred_c,
    }
}

fn prediction_bits64(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn prediction_bits32(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScoringClockError {
    LabelNotMature {
        year: u16,
        label_available_at: i64,
        clock: i64,
    },
}

fn check_scoring_clock(years: &[u16]) -> Result<(), ScoringClockError> {
    for &year in years {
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

#[test]
fn schedule_reproduces_121_geometry_and_all_holdout_years() {
    let rows = build_time_rows(None);
    let folds = schedule(&rows);
    check_schedule(&folds);
    assert_eq!(total_test_years(&folds), 200);
    assert_eq!(folds[0].test_range(), 104..124, "fold 0 covers 1809..=1828");
    assert_eq!(folds[9].test_range(), 284..304);
}

#[test]
fn delayed_label_and_equality_maturity_use_strict_cutoff() {
    let rows = build_time_rows(None);
    let folds = schedule(&rows);
    check_schedule(&folds);
    let fold0 = &folds[0];
    assert_eq!(fold0.exclusion_counts().train_label_unavailable, 1);
    let train0 = indices_for(fold0, true);
    assert!(!train0.contains(&usize::from(1808 - FIRST_DECISION_YEAR)));

    let equality_rows = build_time_rows(Some(208));
    let equality_folds = schedule(&equality_rows);
    let equality_fold = &equality_folds[0];
    assert_eq!(equality_fold.exclusion_counts().train_eligible, 103);
    assert_eq!(equality_fold.exclusion_counts().train_label_unavailable, 1);
    let equality_train = indices_for(equality_fold, true);
    assert!(!equality_train.contains(&usize::from(1808 - FIRST_DECISION_YEAR)));
    assert_eq!(
        equality_rows[usize::from(1810 - FIRST_DECISION_YEAR)].features_available_at,
        208
    );
    assert_eq!(
        equality_rows[usize::from(1808 - FIRST_DECISION_YEAR)].label_available_at,
        Some(208)
    );
}

#[test]
fn feature_unavailability_at_decision_time_is_typed() {
    let mut rows = build_time_rows(None);
    let test_index = usize::from(1809 - FIRST_DECISION_YEAR);
    rows[test_index].features_available_at = rows[test_index].decision_at;
    let folds = schedule(&rows);
    let fold0 = &folds[0];
    assert_eq!(
        fold0.outcome(),
        TimeFoldOutcome::Unusable(UnusableReason::UnavailableTestFeature {
            row: test_index,
            decision_at: rows[test_index].decision_at,
            features_available_at: rows[test_index].features_available_at,
        })
    );
    assert_eq!(fold0.exclusion_counts().test_feature_unavailable, 1);
    assert_eq!(fold0.exclusion_counts().test_eligible, 19);

    let mut train_rows = build_time_rows(None);
    train_rows[0].features_available_at = train_rows[0].decision_at;
    let train_folds = schedule(&train_rows);
    let train_fold0 = &train_folds[0];
    assert_eq!(train_fold0.exclusion_counts().train_feature_unavailable, 1);
    assert_eq!(train_fold0.exclusion_counts().train_eligible, 102);
    assert_eq!(train_fold0.outcome(), TimeFoldOutcome::Usable);
}

#[test]
fn scoring_clock_failure_is_typed() {
    assert_eq!(check_scoring_clock(&[2008]), Ok(()));
    assert_eq!(
        check_scoring_clock(&[2009]),
        Err(ScoringClockError::LabelNotMature {
            year: 2009,
            label_available_at: 611,
            clock: 610,
        })
    );
    let rows = build_time_rows(None);
    let folds = schedule(&rows);
    let test_years: Vec<u16> = folds
        .iter()
        .flat_map(|fold| fold.test_range())
        .map(|index| FIRST_DECISION_YEAR + index as u16)
        .collect();
    assert_eq!(test_years.len(), 200);
    assert_eq!(check_scoring_clock(&test_years), Ok(()));
}

#[test]
fn gb_a_c_replay_is_bitwise_and_b_is_deterministic() {
    let dataset = Dataset::synthetic();
    let rows = build_time_rows(None);
    let folds = schedule(&rows);
    let fold0 = &folds[0];
    let train = indices_for(fold0, true);
    let test = indices_for(fold0, false);

    let first = fit_gb(&dataset, &train, &test);
    let second = fit_gb(&dataset, &train, &test);
    assert_eq!(first.bits_a, second.bits_a);
    assert_eq!(first.bits_b, second.bits_b);
    assert_eq!(first.bits_c, second.bits_c);
    assert_eq!(
        prediction_bits64(&first.pred_a),
        prediction_bits64(&second.pred_a)
    );
    assert_eq!(
        prediction_bits32(&first.pred_b),
        prediction_bits32(&second.pred_b)
    );
    assert_eq!(
        prediction_bits32(&first.pred_c),
        prediction_bits32(&second.pred_c)
    );
    assert_eq!(first.pred_a.len(), 20);
    assert_eq!(first.pred_b.len(), 20);
    assert_eq!(first.pred_c.len(), 20);
    assert!(first.pred_a.iter().all(|value| value.is_finite()));
    assert!(first.pred_b.iter().all(|value| value.is_finite()));
    assert!(first.pred_c.iter().all(|value| value.is_finite()));
}

#[test]
fn future_mutation_preserves_earlier_ranges_model_and_first_prediction() {
    let dataset = Dataset::synthetic();
    let rows = build_time_rows(None);
    let folds = schedule(&rows);
    let fold0 = &folds[0];
    let train = indices_for(fold0, true);
    let test = indices_for(fold0, false);
    let baseline = fit_gb(&dataset, &train, &test);

    let mutated = dataset.mutate_future();
    let mutated_rows = build_time_rows(None);
    let mutated_folds = schedule(&mutated_rows);
    let mutated_fold0 = &mutated_folds[0];
    assert_eq!(fold0.train_ranges(), mutated_fold0.train_ranges());
    assert_eq!(fold0.test_range(), mutated_fold0.test_range());
    assert_eq!(fold0.exclusion_counts(), mutated_fold0.exclusion_counts());

    let changed = (0..ROW_COUNT)
        .filter(|&index| {
            dataset.y64[index].to_bits() != mutated.y64[index].to_bits()
                || dataset.y32[index].to_bits() != mutated.y32[index].to_bits()
        })
        .collect::<Vec<_>>();
    assert!(changed.contains(&Dataset::index(1808)));
    assert!(!changed.contains(&Dataset::index(1809)));
    assert!(changed.contains(&Dataset::index(1810)));

    // Training rows (1705..=1807) and the first test row's lags (1804..=1807)
    // are unchanged, so the model bits and the 1809 prediction are bitwise
    // identical. Later test rows may see mutated lags, so they are not claimed.
    let after = fit_gb(&mutated, &train, &test);
    assert_eq!(baseline.bits_a, after.bits_a);
    assert_eq!(baseline.bits_b, after.bits_b);
    assert_eq!(baseline.bits_c, after.bits_c);
    assert_eq!(baseline.pred_a[0].to_bits(), after.pred_a[0].to_bits());
    assert_eq!(baseline.pred_b[0].to_bits(), after.pred_b[0].to_bits());
    assert_eq!(baseline.pred_c[0].to_bits(), after.pred_c[0].to_bits());
}
