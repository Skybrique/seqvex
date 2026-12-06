//! All-or-nothing Profile A/C gradient-boosting fitting.

use std::mem::size_of;

use crate::foundation::numerical::{Vector, Vector64};
use crate::models::trees::decision_tree::{DecisionTree, DecisionTree64};

use super::admission;
use super::build::{self, BuildWorkspace, Profile};
use super::error::{GradientBoostingError, GradientBoostingFitError, ServingProfile};
use super::row::FeatureRow;
use super::scoring::{CompensatedSum, Scalar};
use super::spec::{GradientBoostingSpec, GradientBoostingSpec32, GradientBoostingSpec64};
use super::work::{self, WorkLedger};

/// Crate-private selected root candidate for one round.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RoundWinner {
    pub(crate) round: usize,
    pub(crate) feature: usize,
    pub(crate) threshold: f64,
    pub(crate) gain: f64,
}

/// Crate-private fit diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FitReport {
    pub(crate) charged_work: u64,
    pub(crate) row_visits: u64,
    pub(crate) work_budget: u64,
    pub(crate) rounds: usize,
    pub(crate) nodes: usize,
    pub(crate) leaves: usize,
    pub(crate) retained_bytes: usize,
    pub(crate) actual_candidates: u64,
    pub(crate) actual_candidate_work: u64,
    pub(crate) scheduled_candidates: u64,
    pub(crate) scheduled_candidate_evaluations: u64,
    pub(crate) actual_admission_sort: u64,
    pub(crate) scheduled_admission_sort: u64,
    pub(crate) actual_node_sort: u64,
    pub(crate) scheduled_node_sort: u64,
    pub(crate) actual_flatten_visits: u64,
    pub(crate) scheduled_flatten_visits: u64,
    pub(crate) round_winners: Vec<Option<RoundWinner>>,
}

pub(crate) type RoundHook = fn(usize) -> Result<(), GradientBoostingError>;

pub(crate) struct FitOutput<Tree, P> {
    pub(crate) feature_dimension: usize,
    pub(crate) initial_score: P,
    pub(crate) max_predictions: usize,
    pub(crate) trees: Vec<Tree>,
    pub(crate) retained_bytes: usize,
    #[allow(dead_code)]
    pub(crate) report: FitReport,
    #[cfg(test)]
    pub(crate) traces: Vec<build::NodeTrace<P>>,
}

/// Native `f64` fitted gradient-boosting model.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoosting64 {
    feature_dimension: usize,
    initial_score: f64,
    max_predictions: usize,
    trees: Vec<DecisionTree64>,
    retained_bytes: usize,
}

/// Strict `f32` fitted gradient-boosting model.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoosting {
    feature_dimension: usize,
    initial_score: f32,
    profile: ServingProfile,
    max_predictions: usize,
    trees: Vec<DecisionTree>,
    retained_bytes: usize,
}

impl GradientBoosting64 {
    fn from_parts(output: FitOutput<DecisionTree64, f64>) -> Self {
        Self {
            feature_dimension: output.feature_dimension,
            initial_score: output.initial_score,
            max_predictions: output.max_predictions,
            trees: output.trees,
            retained_bytes: output.retained_bytes,
        }
    }

    pub(crate) fn from_artifact_parts(
        feature_dimension: usize,
        initial_score: f64,
        max_predictions: usize,
        trees: Vec<DecisionTree64>,
        retained_bytes: usize,
    ) -> Self {
        Self {
            feature_dimension,
            initial_score,
            max_predictions,
            trees,
            retained_bytes,
        }
    }

    pub fn feature_dimension(&self) -> usize {
        self.feature_dimension
    }

    pub fn initial_score(&self) -> f64 {
        self.initial_score
    }

    pub fn rounds(&self) -> usize {
        self.trees.len()
    }

    pub fn max_predictions(&self) -> usize {
        self.max_predictions
    }

    pub fn trees(&self) -> &[DecisionTree64] {
        &self.trees
    }

    #[allow(dead_code)]
    pub(crate) fn tree_capacity(&self) -> usize {
        self.trees.capacity()
    }

    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }
}

impl GradientBoosting {
    fn from_parts(output: FitOutput<DecisionTree, f32>) -> Self {
        Self {
            feature_dimension: output.feature_dimension,
            initial_score: output.initial_score,
            profile: ServingProfile::C,
            max_predictions: output.max_predictions,
            trees: output.trees,
            retained_bytes: output.retained_bytes,
        }
    }

    pub(crate) fn from_serving_parts(
        feature_dimension: usize,
        initial_score: f32,
        max_predictions: usize,
        trees: Vec<DecisionTree>,
    ) -> Result<Self, GradientBoostingError> {
        let tree_capacity = trees.capacity();
        let retained_bytes = retained_bytes_for::<f32>(&trees, tree_capacity, None).ok_or(
            GradientBoostingError::NumericOverflow {
                phase: "retained bytes",
            },
        )?;
        Ok(Self {
            feature_dimension,
            initial_score,
            profile: ServingProfile::B,
            max_predictions,
            trees,
            retained_bytes,
        })
    }

    pub(super) fn serving_profile(&self) -> ServingProfile {
        self.profile
    }

    pub(crate) fn from_artifact_parts(
        feature_dimension: usize,
        initial_score: f32,
        profile: ServingProfile,
        max_predictions: usize,
        trees: Vec<DecisionTree>,
        retained_bytes: usize,
    ) -> Self {
        Self {
            feature_dimension,
            initial_score,
            profile,
            max_predictions,
            trees,
            retained_bytes,
        }
    }

    pub fn feature_dimension(&self) -> usize {
        self.feature_dimension
    }

    pub fn initial_score(&self) -> f32 {
        self.initial_score
    }

    pub fn rounds(&self) -> usize {
        self.trees.len()
    }

    pub fn max_predictions(&self) -> usize {
        self.max_predictions
    }

    pub fn trees(&self) -> &[DecisionTree] {
        &self.trees
    }

    #[allow(dead_code)]
    pub(crate) fn tree_capacity(&self) -> usize {
        self.trees.capacity()
    }

    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }
}

#[cfg(test)]
impl GradientBoosting64 {
    pub(crate) fn from_parts_for_test(
        feature_dimension: usize,
        initial_score: f64,
        max_predictions: usize,
        trees: Vec<DecisionTree64>,
    ) -> Self {
        Self {
            feature_dimension,
            initial_score,
            max_predictions,
            trees,
            retained_bytes: 0,
        }
    }
}

#[cfg(test)]
impl GradientBoosting {
    pub(crate) fn from_parts_for_test(
        feature_dimension: usize,
        initial_score: f32,
        max_predictions: usize,
        trees: Vec<DecisionTree>,
    ) -> Self {
        Self {
            feature_dimension,
            initial_score,
            profile: ServingProfile::C,
            max_predictions,
            trees,
            retained_bytes: 0,
        }
    }
}

pub fn fit_f64(
    features: &[Vector64],
    targets: &[f64],
    eligible_rows: &[usize],
    spec: &GradientBoostingSpec64,
) -> Result<GradientBoosting64, GradientBoostingFitError> {
    fit_impl::<f64, Vector64>(features, targets, eligible_rows, spec, None)
        .map(GradientBoosting64::from_parts)
}

pub fn fit_f32(
    features: &[Vector],
    targets: &[f32],
    eligible_rows: &[usize],
    spec: &GradientBoostingSpec32,
) -> Result<GradientBoosting, GradientBoostingFitError> {
    fit_impl::<f32, Vector>(features, targets, eligible_rows, spec, None)
        .map(GradientBoosting::from_parts)
}

#[cfg(test)]
pub(crate) fn fit_with_report_f64(
    features: &[Vector64],
    targets: &[f64],
    eligible_rows: &[usize],
    spec: &GradientBoostingSpec64,
) -> Result<(GradientBoosting64, FitReport), GradientBoostingFitError> {
    let output = fit_impl::<f64, Vector64>(features, targets, eligible_rows, spec, None)?;
    let report = output.report.clone();
    Ok((GradientBoosting64::from_parts(output), report))
}

#[cfg(test)]
pub(crate) fn fit_with_report_f32(
    features: &[Vector],
    targets: &[f32],
    eligible_rows: &[usize],
    spec: &GradientBoostingSpec32,
) -> Result<(GradientBoosting, FitReport), GradientBoostingFitError> {
    let output = fit_impl::<f32, Vector>(features, targets, eligible_rows, spec, None)?;
    let report = output.report.clone();
    Ok((GradientBoosting::from_parts(output), report))
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn fit_with_trace_f64(
    features: &[Vector64],
    targets: &[f64],
    eligible_rows: &[usize],
    spec: &GradientBoostingSpec64,
) -> Result<(GradientBoosting64, FitReport, Vec<build::NodeTrace<f64>>), GradientBoostingFitError> {
    let mut output = fit_impl::<f64, Vector64>(features, targets, eligible_rows, spec, None)?;
    let report = output.report.clone();
    let traces = std::mem::take(&mut output.traces);
    Ok((GradientBoosting64::from_parts(output), report, traces))
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn fit_with_trace_f32(
    features: &[Vector],
    targets: &[f32],
    eligible_rows: &[usize],
    spec: &GradientBoostingSpec32,
) -> Result<(GradientBoosting, FitReport, Vec<build::NodeTrace<f32>>), GradientBoostingFitError> {
    let mut output = fit_impl::<f32, Vector>(features, targets, eligible_rows, spec, None)?;
    let report = output.report.clone();
    let traces = std::mem::take(&mut output.traces);
    Ok((GradientBoosting::from_parts(output), report, traces))
}

#[cfg(test)]
pub(crate) fn fit_with_observer_f64(
    features: &[Vector64],
    targets: &[f64],
    eligible_rows: &[usize],
    spec: &GradientBoostingSpec64,
    hook: RoundHook,
) -> Result<(GradientBoosting64, FitReport), GradientBoostingFitError> {
    let output = fit_impl::<f64, Vector64>(features, targets, eligible_rows, spec, Some(hook))?;
    let report = output.report.clone();
    Ok((GradientBoosting64::from_parts(output), report))
}

pub(crate) fn fit_impl<P: Profile, R: FeatureRow<P>>(
    features: &[R],
    targets: &[P],
    eligible_rows: &[usize],
    spec: &GradientBoostingSpec<P>,
    hook: Option<RoundHook>,
) -> Result<FitOutput<P::Tree, P>, GradientBoostingFitError> {
    let admitted = admission::admit(features, targets, eligible_rows, spec, P::node_size())
        .map_err(|cause| fit_error(0, 0, cause))?;
    let rows = admitted.slots.len();
    let dimension = admitted.dimension;

    let mut ledger = WorkLedger::new(spec.limits.max_work);
    let static_charge = work::static_charge(rows, dimension).ok_or_else(|| {
        fit_error(
            0,
            0,
            GradientBoostingError::NumericOverflow {
                phase: "static work charge",
            },
        )
    })?;
    ledger
        .debit(static_charge, "static")
        .map_err(|cause| fit_error(0, 0, cause))?;

    let initial_score =
        checked_mean_f0_slots(targets, &admitted.slots).map_err(|cause| fit_error(0, 0, cause))?;

    let mut slot_order = zeroed_vec(rows, 0usize)?;
    let mut partition_scratch = zeroed_vec(rows, 0usize)?;
    let mut gradients = zeroed_vec(rows, P::zero())?;
    let mut f_current = zeroed_vec(rows, initial_score)?;
    let mut f_candidate = zeroed_vec(rows, P::zero())?;
    let mut gather = zeroed_vec(rows, (P::zero(), 0usize))?;
    let mut sort_scratch = zeroed_vec(rows, (P::zero(), 0usize))?;
    let mut prefix = zeroed_vec(rows, CompensatedSum::new())?;
    let mut suffix = zeroed_vec(rows, CompensatedSum::new())?;

    let mut workspace =
        BuildWorkspace::<P>::new(spec.max_leaves).map_err(|cause| fit_error(0, 0, cause))?;
    if workspace.logical_bytes() > spec.limits.max_workspace_bytes {
        return Err(fit_error(
            0,
            0,
            GradientBoostingError::Capacity {
                limit: spec.limits.max_workspace_bytes,
            },
        ));
    }

    let mut trees = Vec::new();
    trees
        .try_reserve_exact(spec.rounds)
        .map_err(|_| fit_error(0, 0, GradientBoostingError::AllocationFailed))?;
    let tree_capacity = trees.capacity();

    let mut completed_rounds = 0usize;
    let mut nodes_total = 0usize;
    let mut leaves_total = 0usize;
    let mut retained_bytes = 0usize;
    let mut actual_candidates = 0u64;
    let mut actual_candidate_work = 0u64;
    let mut scheduled_candidates = 0u64;
    let mut scheduled_candidate_evaluations = 0u64;
    let mut actual_node_sort = 0u64;
    let mut scheduled_node_sort = 0u64;
    let mut actual_flatten_visits = 0u64;
    let mut scheduled_flatten_visits = 0u64;
    let mut round_winners = Vec::with_capacity(spec.rounds);
    #[cfg(test)]
    let mut traces = Vec::new();

    for round in 1..=spec.rounds {
        ledger
            .debit(rows as u64, "g")
            .map_err(|cause| fit_error(round, completed_rounds, cause))?;
        ledger.add_row_visits(rows);
        for slot in 0..rows {
            slot_order[slot] = slot;
            let gradient = f_current[slot].sub(targets[admitted.slots[slot]]);
            if !gradient.is_finite() {
                return Err(fit_error(
                    round,
                    completed_rounds,
                    GradientBoostingError::NumericOverflow { phase: "gradient" },
                ));
            }
            gradients[slot] = gradient;
        }

        #[cfg(test)]
        workspace.begin_round(round);
        let built = build::build_tree::<P, R>(
            features,
            &admitted.slots,
            &gradients,
            spec,
            &mut slot_order,
            &mut partition_scratch,
            &mut gather,
            &mut sort_scratch,
            &mut prefix,
            &mut suffix,
            &mut workspace,
            &mut ledger,
        )
        .map_err(|cause| fit_error(round, completed_rounds, cause))?;
        #[cfg(test)]
        traces.extend(workspace.take_trace());

        ledger
            .debit(rows as u64, "score")
            .map_err(|cause| fit_error(round, completed_rounds, cause))?;
        ledger.add_row_visits(rows);
        for leaf in workspace.leaves() {
            for &slot in &slot_order[leaf.start..leaf.end] {
                let candidate = f_current[slot].add(leaf.delta);
                if !candidate.is_finite() || candidate.abs() > P::target_limit() {
                    return Err(fit_error(
                        round,
                        completed_rounds,
                        GradientBoostingError::NumericOverflow {
                            phase: "candidate score",
                        },
                    ));
                }
                f_candidate[slot] = candidate;
            }
        }

        if let Some(hook) = hook {
            hook(round).map_err(|cause| fit_error(round, completed_rounds, cause))?;
        }

        let next_nodes = nodes_total.checked_add(built.nodes).ok_or_else(|| {
            fit_error(
                round,
                completed_rounds,
                GradientBoostingError::NumericOverflow {
                    phase: "node count",
                },
            )
        })?;
        if next_nodes > spec.limits.max_total_nodes {
            return Err(fit_error(
                round,
                completed_rounds,
                GradientBoostingError::Capacity {
                    limit: spec.limits.max_total_nodes,
                },
            ));
        }
        let next_retained = retained_bytes_for::<P>(&trees, tree_capacity, Some(&built.tree))
            .ok_or_else(|| {
                fit_error(
                    round,
                    completed_rounds,
                    GradientBoostingError::NumericOverflow {
                        phase: "retained bytes",
                    },
                )
            })?;
        if next_retained > spec.limits.max_retained_bytes {
            return Err(fit_error(
                round,
                completed_rounds,
                GradientBoostingError::RetainedCapExceeded {
                    bytes: next_retained,
                    limit: spec.limits.max_retained_bytes,
                },
            ));
        }

        round_winners.push(built.winner.map(|(feature, threshold, gain)| RoundWinner {
            round,
            feature,
            threshold: threshold.to_f64(),
            gain: gain.to_f64(),
        }));
        trees.push(built.tree);
        nodes_total = next_nodes;
        leaves_total = leaves_total.saturating_add(built.leaf_count);
        actual_candidates = actual_candidates.saturating_add(built.actual_candidates);
        actual_candidate_work = actual_candidate_work.saturating_add(
            built
                .actual_candidates
                .saturating_mul(work::CANDIDATE_CHARGE),
        );
        scheduled_candidates = scheduled_candidates.saturating_add(built.scheduled_candidates);
        scheduled_candidate_evaluations =
            scheduled_candidate_evaluations.saturating_add(built.scheduled_candidate_evaluations);
        actual_node_sort = actual_node_sort.saturating_add(built.actual_node_sort);
        scheduled_node_sort = scheduled_node_sort.saturating_add(built.scheduled_node_sort);
        actual_flatten_visits = actual_flatten_visits.saturating_add(built.actual_flatten_visits);
        scheduled_flatten_visits =
            scheduled_flatten_visits.saturating_add(built.scheduled_flatten_visits);
        retained_bytes = next_retained;
        std::mem::swap(&mut f_current, &mut f_candidate);
        completed_rounds = round;
    }

    let report = FitReport {
        charged_work: ledger.charged(),
        row_visits: ledger.row_visits(),
        work_budget: ledger.budget(),
        rounds: completed_rounds,
        nodes: nodes_total,
        leaves: leaves_total,
        retained_bytes,
        actual_candidates,
        actual_candidate_work,
        scheduled_candidates,
        scheduled_candidate_evaluations,
        actual_admission_sort: admitted.actual_admission_sort,
        scheduled_admission_sort: admitted.scheduled_admission_sort,
        actual_node_sort,
        scheduled_node_sort,
        actual_flatten_visits,
        scheduled_flatten_visits,
        round_winners,
    };
    Ok(FitOutput {
        feature_dimension: dimension,
        initial_score,
        max_predictions: spec.max_predictions,
        trees,
        retained_bytes,
        report,
        #[cfg(test)]
        traces,
    })
}

fn model_fixed_bytes<P: Profile>() -> usize {
    P::MODEL_FIXED_BYTES
}

pub(super) fn retained_bytes_for<P: Profile>(
    trees: &[P::Tree],
    tree_capacity: usize,
    next: Option<&P::Tree>,
) -> Option<usize> {
    let mut bytes =
        model_fixed_bytes::<P>().checked_add(tree_capacity.checked_mul(size_of::<P::Tree>())?)?;
    for tree in trees {
        bytes = bytes.checked_add(P::node_capacity(tree).checked_mul(P::node_size())?)?;
    }
    if let Some(tree) = next {
        bytes = bytes.checked_add(P::node_capacity(tree).checked_mul(P::node_size())?)?;
    }
    Some(bytes)
}

fn zeroed_vec<T: Clone>(length: usize, value: T) -> Result<Vec<T>, GradientBoostingFitError> {
    let mut vector = Vec::new();
    vector
        .try_reserve_exact(length)
        .map_err(|_| GradientBoostingError::AllocationFailed)
        .map_err(|cause| fit_error(0, 0, cause))?;
    vector.resize(length, value);
    Ok(vector)
}

fn checked_mean_f0_slots<T: Scalar>(
    targets: &[T],
    slots: &[usize],
) -> Result<T, GradientBoostingError> {
    checked_mean_pairs(slots.iter().map(|&row| (row, targets[row])), slots.len())
}

#[allow(dead_code)]
pub(crate) fn checked_mean_f0<T: Scalar>(targets: &[T]) -> Result<T, GradientBoostingError> {
    checked_mean_pairs(targets.iter().copied().enumerate(), targets.len())
}

fn checked_mean_pairs<T: Scalar>(
    pairs: impl Iterator<Item = (usize, T)>,
    count: usize,
) -> Result<T, GradientBoostingError> {
    if count == 0 {
        return Err(GradientBoostingError::EmptyTrainingRows);
    }

    let mut sum = CompensatedSum::new();
    let mut all_zero = true;
    let mut all_negative_zero = true;
    for (row, target) in pairs {
        if !target.is_finite() {
            return Err(GradientBoostingError::NonFiniteTrainingValue { row });
        }
        sum.add(target);
        if target != T::zero() {
            all_zero = false;
        }
        if !(target == T::zero() && target.is_sign_negative()) {
            all_negative_zero = false;
        }
    }

    if all_zero {
        return Ok(if all_negative_zero {
            T::neg_zero()
        } else {
            T::zero()
        });
    }

    let total = sum.finish();
    if !total.is_finite() {
        return Err(GradientBoostingError::NumericOverflow { phase: "F0 sum" });
    }
    let mean = total.div(T::from_usize(count));
    if !mean.is_finite() {
        return Err(GradientBoostingError::NumericOverflow { phase: "F0 mean" });
    }
    Ok(mean)
}

fn fit_error(
    round: usize,
    completed_rounds: usize,
    cause: GradientBoostingError,
) -> GradientBoostingFitError {
    GradientBoostingFitError {
        round,
        completed_rounds,
        cause,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_uses_the_checked_compensated_path() {
        assert_eq!(checked_mean_f0(&[0.0_f64, 0.0, 2.0, 2.0]).unwrap(), 1.0);
        assert_eq!(
            checked_mean_f0(&[1.0_f32, 1.0, 2.0]).unwrap().to_bits(),
            0x3FAA_AAAB
        );
    }

    #[test]
    fn empty_and_non_finite_are_typed() {
        assert_eq!(
            checked_mean_f0::<f64>(&[]),
            Err(GradientBoostingError::EmptyTrainingRows)
        );
        assert_eq!(
            checked_mean_f0(&[1.0_f64, f64::NAN]),
            Err(GradientBoostingError::NonFiniteTrainingValue { row: 1 })
        );
    }

    #[test]
    fn negative_zero_is_preserved_only_for_all_negative_zero() {
        let value = checked_mean_f0(&[-0.0_f64, -0.0]).unwrap();
        assert!(value.is_sign_negative() && value == 0.0);
        let value = checked_mean_f0(&[-0.0_f64, 0.0]).unwrap();
        assert!(value == 0.0 && !value.is_sign_negative());
    }

    #[test]
    fn all_negative_zero_targets_keep_the_next_score_negative_zero() {
        use crate::models::trees::gradient_boosting::scoring::{Scalar, leaf_delta};

        let f0 = checked_mean_f0(&[-0.0_f64, -0.0]).unwrap();
        let gradient = f0.sub(-0.0_f64);
        assert_eq!(gradient.to_bits(), 0.0_f64.to_bits());
        let delta = leaf_delta(gradient, 2, 0.0, 0.5).unwrap();
        assert_eq!(delta.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(f0.add(delta).to_bits(), (-0.0_f64).to_bits());

        let f0 = checked_mean_f0(&[-0.0_f32, -0.0]).unwrap();
        let gradient = f0.sub(-0.0_f32);
        assert_eq!(gradient.to_bits(), 0.0_f32.to_bits());
        let delta = leaf_delta(gradient, 2, 0.0, 0.5).unwrap();
        assert_eq!(delta.to_bits(), (-0.0_f32).to_bits());
        assert_eq!(f0.add(delta).to_bits(), (-0.0_f32).to_bits());
    }
}
