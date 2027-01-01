//! All-or-nothing native gradient-boosting binary-classification fitting (IP-11).
//!
//! The fitter reuses classifier admission, objective-specific mathematics,
//! checked work accounting, the shared structural workspace and the variable
//! curvature tree builder. Each round stages candidate scores and commits the
//! tree, margins and progress only after every validation succeeds.

#[cfg(test)]
use std::cell::Cell;
use std::mem::size_of;

use crate::foundation::numerical::{Vector, Vector64};
use crate::models::trees::decision_tree::{DecisionTree, DecisionTree64};

use super::super::error::ServingProfile;
use super::super::row::FeatureRow;
use super::super::scoring::CompensatedSum;
use super::super::shared::workspace::TreeWorkspace;
use super::admission::admit_classifier;
use super::build::{self, ClassifierBuildScalar, ClassifierBuildWorkspace};
use super::error::{GradientBoostingClassifierError, GradientBoostingClassifierFitError};
use super::memory::{self, ClassifierMemoryScalar};
use super::numerics;
use super::spec::{
    GradientBoostingClassifierSpec, GradientBoostingClassifierSpec32,
    GradientBoostingClassifierSpec64,
};
use super::work::{self, ClassifierWorkLedger};

/// Native `f64` fitted binary-classification gradient-boosting model (Profile A).
///
/// Instances are immutable fitted candidates produced by
/// [`fit_classifier_f64`]. No training rows, gradients, Hessians or temporary
/// margins are retained.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoostingClassifier64 {
    feature_dimension: usize,
    initial_score: f64,
    max_predictions: usize,
    trees: Vec<DecisionTree64>,
    retained_bytes: usize,
}

/// Native `f32` fitted binary-classification gradient-boosting model
/// (Profile C from [`fit_classifier_f32`]; Profile B conversion is deferred).
///
/// Instances are immutable fitted candidates. No training state is retained.
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoostingClassifier {
    feature_dimension: usize,
    initial_score: f32,
    profile: ServingProfile,
    max_predictions: usize,
    trees: Vec<DecisionTree>,
    retained_bytes: usize,
}

impl GradientBoostingClassifier64 {
    fn from_parts(output: FitOutput<DecisionTree64, f64>) -> Self {
        Self {
            feature_dimension: output.feature_dimension,
            initial_score: output.initial_score,
            max_predictions: output.max_predictions,
            trees: output.trees,
            retained_bytes: output.retained_bytes,
        }
    }

    /// Number of dense numeric features the model expects.
    pub fn feature_dimension(&self) -> usize {
        self.feature_dimension
    }

    /// Empirical log-odds initial raw score `F0`.
    pub fn initial_score(&self) -> f64 {
        self.initial_score
    }

    /// Number of committed boosting rounds (fitted trees).
    pub fn rounds(&self) -> usize {
        self.trees.len()
    }

    /// Persisted grouped-prediction cap.
    pub fn max_predictions(&self) -> usize {
        self.max_predictions
    }

    /// Fitted trees in ascending round order.
    pub fn trees(&self) -> &[DecisionTree64] {
        &self.trees
    }

    /// Accounted retained bytes for this model, including vector and node
    /// capacities.
    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }
}

impl GradientBoostingClassifier {
    /// Builds a serving model from already retained and validated parts.
    ///
    /// Crate-private so profiles B/C cannot be constructed unchecked through
    /// the public API. `retained_bytes` must already include the tree slot
    /// capacity and every tree's node capacity.
    pub(crate) fn from_serving_parts(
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

    /// Number of dense numeric features the model expects.
    pub fn feature_dimension(&self) -> usize {
        self.feature_dimension
    }

    /// Empirical log-odds initial raw score `F0`.
    pub fn initial_score(&self) -> f32 {
        self.initial_score
    }

    /// Number of committed boosting rounds (fitted trees).
    pub fn rounds(&self) -> usize {
        self.trees.len()
    }

    /// Persisted grouped-prediction cap.
    pub fn max_predictions(&self) -> usize {
        self.max_predictions
    }

    /// Fitted trees in ascending round order.
    pub fn trees(&self) -> &[DecisionTree] {
        &self.trees
    }

    /// Accounted retained bytes for this model, including vector and node
    /// capacities.
    pub fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    #[cfg(test)]
    pub(crate) fn serving_profile(&self) -> ServingProfile {
        self.profile
    }
}

/// Private fit-completion bytes and capacity ownership for one native profile.
trait ClassifierFitScalar: ClassifierBuildScalar + ClassifierMemoryScalar {
    const MODEL_FIXED_BYTES: usize;

    fn tree_size() -> usize;
    fn node_capacity(tree: &Self::Tree) -> usize;
}

impl ClassifierFitScalar for f64 {
    const MODEL_FIXED_BYTES: usize = size_of::<GradientBoostingClassifier64>();

    fn tree_size() -> usize {
        size_of::<DecisionTree64>()
    }

    fn node_capacity(tree: &DecisionTree64) -> usize {
        tree.node_capacity()
    }
}

impl ClassifierFitScalar for f32 {
    const MODEL_FIXED_BYTES: usize = size_of::<GradientBoostingClassifier>();

    fn tree_size() -> usize {
        size_of::<DecisionTree>()
    }

    fn node_capacity(tree: &DecisionTree) -> usize {
        tree.node_capacity()
    }
}

/// Fitted candidate payload before public model assembly.
struct FitOutput<Tree, P> {
    feature_dimension: usize,
    initial_score: P,
    max_predictions: usize,
    trees: Vec<Tree>,
    retained_bytes: usize,
    #[cfg(test)]
    report: FitReport,
    #[cfg(test)]
    traces: Vec<build::ClassifierNodeTrace<P>>,
}

/// Diagnostics-only selected root candidate for one completed round.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RoundWinner {
    pub(crate) round: usize,
    pub(crate) feature: usize,
    pub(crate) threshold: f64,
    pub(crate) gain: f64,
}

/// Diagnostics-only fit accounting mirroring the regression report surface.
#[cfg(test)]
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

/// Test-only interruption hook invoked after candidate scores are staged and
/// before node/retained capacity checks and commit.
#[cfg(test)]
pub(crate) type RoundHook = fn(usize) -> Result<(), GradientBoostingClassifierError>;

/// Per-round audit record for committed rounds (cfg(test) only).
#[cfg(test)]
pub(crate) struct AuditRoundRecord<P: ClassifierBuildScalar> {
    pub(crate) round: usize,
    pub(crate) winner: Option<(usize, P, P)>,
    pub(crate) nodes: usize,
    pub(crate) leaf_count: usize,
    pub(crate) tree: P::Tree,
    pub(crate) leaves: Vec<(usize, usize, P)>,
    pub(crate) slot_order: Vec<usize>,
    pub(crate) node_traces: Vec<build::ClassifierNodeTrace<P>>,
    pub(crate) committed_margins: Vec<P>,
    pub(crate) actual_candidates: u64,
    pub(crate) scheduled_candidates: u64,
    pub(crate) scheduled_candidate_evaluations: u64,
    pub(crate) actual_node_sort: u64,
    pub(crate) scheduled_node_sort: u64,
    pub(crate) actual_flatten_visits: u64,
    pub(crate) scheduled_flatten_visits: u64,
}

/// Staged candidate observation captured after candidate scoring and before
/// interruption/capacity/commit checks (cfg(test) only).
///
/// The snapshot is never installed into a returned model and is cleared only
/// after a successful commit.
#[cfg(test)]
pub(crate) struct AuditStageSnapshot<P: ClassifierBuildScalar> {
    pub(crate) round: usize,
    pub(crate) completed_rounds: usize,
    pub(crate) tree: P::Tree,
    pub(crate) leaves: Vec<(usize, usize, P)>,
    pub(crate) slot_order: Vec<usize>,
    pub(crate) current_margins: Vec<P>,
    pub(crate) candidate_margins: Vec<P>,
    pub(crate) nodes: usize,
    pub(crate) leaf_count: usize,
}

/// Diagnostics-only fit observation trace (cfg(test) only).
#[cfg(test)]
pub(crate) struct AuditFitTrace<P: ClassifierBuildScalar> {
    pub(crate) initial_score: Option<P>,
    pub(crate) work_budget: u64,
    pub(crate) charged_work: u64,
    pub(crate) row_visits: u64,
    pub(crate) actual_admission_sort: u64,
    pub(crate) scheduled_admission_sort: u64,
    pub(crate) completed_rounds: usize,
    pub(crate) work_debits: Vec<work::WorkDebitRecord>,
    pub(crate) rounds: Vec<AuditRoundRecord<P>>,
    pub(crate) traces: Vec<build::ClassifierNodeTrace<P>>,
    pub(crate) staged_round: Option<AuditStageSnapshot<P>>,
    pub(crate) report: Option<FitReport>,
}

#[cfg(test)]
impl<P: ClassifierBuildScalar> AuditFitTrace<P> {
    fn new(work_budget: u64) -> Self {
        Self {
            initial_score: None,
            work_budget,
            charged_work: 0,
            row_visits: 0,
            actual_admission_sort: 0,
            scheduled_admission_sort: 0,
            completed_rounds: 0,
            work_debits: Vec::new(),
            rounds: Vec::new(),
            traces: Vec::new(),
            staged_round: None,
            report: None,
        }
    }
}

#[cfg(test)]
thread_local! {
    static FAIL_RESERVATION_AT: Cell<usize> = const { Cell::new(0) };
    static FORCE_CANDIDATE_SCORE_FAILURE_AT_ROUND: Cell<usize> = const { Cell::new(0) };
}

/// Deterministically fails candidate-score validation on `round` (cfg(test)
/// control only) and returns an RAII guard restoring the default state.
#[cfg(test)]
fn arm_candidate_score_failure(round: usize) -> CandidateFailureGuard {
    FORCE_CANDIDATE_SCORE_FAILURE_AT_ROUND.with(|flag| flag.set(round));
    CandidateFailureGuard
}

#[cfg(test)]
struct CandidateFailureGuard;

#[cfg(test)]
impl Drop for CandidateFailureGuard {
    fn drop(&mut self) {
        FORCE_CANDIDATE_SCORE_FAILURE_AT_ROUND.with(|flag| flag.set(0));
    }
}

#[cfg(test)]
struct ReservationFailureGuard;

#[cfg(test)]
impl Drop for ReservationFailureGuard {
    fn drop(&mut self) {
        FAIL_RESERVATION_AT.with(|flag| flag.set(0));
    }
}

/// Deterministically fails the `position`-th subsequent fit reservation when
/// `position` is nonzero; used only by cfg(test) allocation-failure controls.
#[cfg(test)]
fn arm_reservation_failure(position: usize) -> ReservationFailureGuard {
    FAIL_RESERVATION_AT.with(|flag| flag.set(position));
    ReservationFailureGuard
}

fn reserve_exact<T>(
    vector: &mut Vec<T>,
    additional: usize,
) -> Result<(), GradientBoostingClassifierError> {
    #[cfg(test)]
    {
        let fail = FAIL_RESERVATION_AT.with(|flag| {
            let remaining = flag.get();
            if remaining == 0 {
                false
            } else {
                let next = remaining - 1;
                flag.set(next);
                next == 0
            }
        });
        if fail {
            return Err(GradientBoostingClassifierError::AllocationFailed);
        }
    }
    vector
        .try_reserve_exact(additional)
        .map_err(|_| GradientBoostingClassifierError::AllocationFailed)
}

fn zeroed_vec<T: Clone>(
    length: usize,
    value: T,
) -> Result<Vec<T>, GradientBoostingClassifierFitError> {
    let mut vector = Vec::new();
    reserve_exact(&mut vector, length).map_err(|cause| fit_error(0, 0, cause))?;
    vector.resize(length, value);
    Ok(vector)
}

fn checked_candidate_score<P: numerics::ClassificationScalar>(
    current: P,
    delta: P,
) -> Result<P, GradientBoostingClassifierError> {
    let candidate = current.add(delta);
    if !candidate.is_finite() || candidate.abs() > P::target_limit_profile() {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "candidate score",
        });
    }
    Ok(candidate)
}

fn fit_error(
    round: usize,
    completed_rounds: usize,
    cause: GradientBoostingClassifierError,
) -> GradientBoostingClassifierFitError {
    GradientBoostingClassifierFitError {
        round,
        completed_rounds,
        cause,
    }
}

/// Native `f64` classifier fitter (Profile A).
///
/// `labels[row]` must be a hard binary label (`0` or `1`) for every selected
/// `eligible_rows` entry; labels and feature widths/values of unselected rows
/// are not inspected beyond global length and first-row metadata checks.
/// Admission validates the complete selected set and both classes must be
/// present. All `spec.rounds` rounds are always fitted with shrinking applied
/// once per leaf; there is no early stopping.
///
/// The fit is all-or-nothing in native `f64`: failure returns no model, leaves
/// every caller input unmodified, and does not affect a caller-owned active
/// model. A success returns an immutable candidate whose trees, `F0` and
/// retained-byte accounting are complete; the caller replaces any active model
/// only after inspecting `Ok`.
pub fn fit_classifier_f64(
    features: &[Vector64],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec64,
) -> Result<GradientBoostingClassifier64, GradientBoostingClassifierFitError> {
    #[cfg(not(test))]
    let output = fit_impl::<f64, Vector64>(features, labels, eligible_rows, spec)?;
    #[cfg(test)]
    let output = fit_impl::<f64, Vector64>(features, labels, eligible_rows, spec, None, None)?;
    Ok(GradientBoostingClassifier64::from_parts(output))
}

/// Native `f32` classifier fitter (Profile C).
///
/// Selection, hard binary labels (`0` or `1`), fixed rounds and all-or-nothing
/// whole-fit failure semantics match [`fit_classifier_f64`]. Arithmetic is
/// strictly native `f32` end to end through profile-local `libm` functions,
/// without widening to `f64`. A success returns an immutable Profile C
/// candidate (the Profile B/C serving distinction is retained internally).
pub fn fit_classifier_f32(
    features: &[Vector],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec32,
) -> Result<GradientBoostingClassifier, GradientBoostingClassifierFitError> {
    #[cfg(not(test))]
    let output = fit_impl::<f32, Vector>(features, labels, eligible_rows, spec)?;
    #[cfg(test)]
    let output = fit_impl::<f32, Vector>(features, labels, eligible_rows, spec, None, None)?;
    Ok(GradientBoostingClassifier::from_serving_parts(
        output.feature_dimension,
        output.initial_score,
        ServingProfile::C,
        output.max_predictions,
        output.trees,
        output.retained_bytes,
    ))
}

#[cfg(test)]
pub(crate) fn fit_with_report_f64(
    features: &[Vector64],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec64,
) -> Result<(GradientBoostingClassifier64, FitReport), GradientBoostingClassifierFitError> {
    let output = fit_impl::<f64, Vector64>(features, labels, eligible_rows, spec, None, None)?;
    let report = output.report.clone();
    Ok((GradientBoostingClassifier64::from_parts(output), report))
}

#[cfg(test)]
pub(crate) fn fit_with_report_f32(
    features: &[Vector],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec32,
) -> Result<(GradientBoostingClassifier, FitReport), GradientBoostingClassifierFitError> {
    let output = fit_impl::<f32, Vector>(features, labels, eligible_rows, spec, None, None)?;
    let report = output.report.clone();
    let model = GradientBoostingClassifier::from_serving_parts(
        output.feature_dimension,
        output.initial_score,
        ServingProfile::C,
        output.max_predictions,
        output.trees,
        output.retained_bytes,
    );
    Ok((model, report))
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn fit_with_trace_f64(
    features: &[Vector64],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec64,
) -> Result<
    (
        GradientBoostingClassifier64,
        FitReport,
        Vec<build::ClassifierNodeTrace<f64>>,
    ),
    GradientBoostingClassifierFitError,
> {
    let mut output = fit_impl::<f64, Vector64>(features, labels, eligible_rows, spec, None, None)?;
    let report = output.report.clone();
    let traces = std::mem::take(&mut output.traces);
    Ok((
        GradientBoostingClassifier64::from_parts(output),
        report,
        traces,
    ))
}

#[cfg(test)]
#[allow(clippy::type_complexity)]
pub(crate) fn fit_with_trace_f32(
    features: &[Vector],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec32,
) -> Result<
    (
        GradientBoostingClassifier,
        FitReport,
        Vec<build::ClassifierNodeTrace<f32>>,
    ),
    GradientBoostingClassifierFitError,
> {
    let mut output = fit_impl::<f32, Vector>(features, labels, eligible_rows, spec, None, None)?;
    let report = output.report.clone();
    let traces = std::mem::take(&mut output.traces);
    let model = GradientBoostingClassifier::from_serving_parts(
        output.feature_dimension,
        output.initial_score,
        ServingProfile::C,
        output.max_predictions,
        output.trees,
        output.retained_bytes,
    );
    Ok((model, report, traces))
}

#[cfg(test)]
pub(crate) fn fit_with_observer_f64(
    features: &[Vector64],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec64,
    hook: RoundHook,
) -> Result<(GradientBoostingClassifier64, FitReport), GradientBoostingClassifierFitError> {
    let output =
        fit_impl::<f64, Vector64>(features, labels, eligible_rows, spec, Some(hook), None)?;
    let report = output.report.clone();
    Ok((GradientBoostingClassifier64::from_parts(output), report))
}

#[cfg(test)]
pub(crate) fn fit_with_observer_f32(
    features: &[Vector],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec32,
    hook: RoundHook,
) -> Result<(GradientBoostingClassifier, FitReport), GradientBoostingClassifierFitError> {
    let output = fit_impl::<f32, Vector>(features, labels, eligible_rows, spec, Some(hook), None)?;
    let report = output.report.clone();
    let model = GradientBoostingClassifier::from_serving_parts(
        output.feature_dimension,
        output.initial_score,
        ServingProfile::C,
        output.max_predictions,
        output.trees,
        output.retained_bytes,
    );
    Ok((model, report))
}

#[cfg(test)]
pub(crate) fn fit_with_audit_trace_f64(
    features: &[Vector64],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec64,
    hook: Option<RoundHook>,
) -> (
    Result<GradientBoostingClassifier64, GradientBoostingClassifierFitError>,
    AuditFitTrace<f64>,
) {
    let mut trace = AuditFitTrace::new(spec.limits.max_work);
    let result = fit_impl::<f64, Vector64>(
        features,
        labels,
        eligible_rows,
        spec,
        hook,
        Some(&mut trace),
    )
    .map(GradientBoostingClassifier64::from_parts);
    (result, trace)
}

#[cfg(test)]
pub(crate) fn fit_with_audit_trace_f32(
    features: &[Vector],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec32,
    hook: Option<RoundHook>,
) -> (
    Result<GradientBoostingClassifier, GradientBoostingClassifierFitError>,
    AuditFitTrace<f32>,
) {
    let mut trace = AuditFitTrace::new(spec.limits.max_work);
    let result = fit_impl::<f32, Vector>(
        features,
        labels,
        eligible_rows,
        spec,
        hook,
        Some(&mut trace),
    )
    .map(|output| {
        GradientBoostingClassifier::from_serving_parts(
            output.feature_dimension,
            output.initial_score,
            ServingProfile::C,
            output.max_predictions,
            output.trees,
            output.retained_bytes,
        )
    });
    (result, trace)
}

#[allow(clippy::too_many_arguments)]
fn fit_impl<P, R>(
    features: &[R],
    labels: &[u8],
    eligible_rows: &[usize],
    spec: &GradientBoostingClassifierSpec<P>,
    #[cfg(test)] hook: Option<RoundHook>,
    #[cfg(test)] mut audit: Option<&mut AuditFitTrace<P>>,
) -> Result<FitOutput<P::Tree, P>, GradientBoostingClassifierFitError>
where
    P: ClassifierFitScalar,
    R: FeatureRow<P>,
    P::Tree: Clone,
{
    let admitted = admit_classifier::<P, R>(features, labels, eligible_rows, spec)
        .map_err(|cause| fit_error(0, 0, cause))?;
    let rows = admitted.slots.len();
    let dimension = admitted.dimension;

    let mut ledger = ClassifierWorkLedger::new(spec.limits.max_work);
    #[cfg(test)]
    if let Some(trace) = audit.as_deref_mut() {
        trace.actual_admission_sort = admitted.actual_admission_sort;
        trace.scheduled_admission_sort = admitted.scheduled_admission_sort;
    }

    #[cfg(test)]
    let mut traces: Vec<build::ClassifierNodeTrace<P>> = Vec::new();
    let mut completed_rounds = 0usize;

    let result = (|| -> Result<FitOutput<P::Tree, P>, GradientBoostingClassifierFitError> {
        let static_charge =
            work::static_charge_class(rows, dimension).map_err(|cause| fit_error(0, 0, cause))?;
        ledger
            .debit(static_charge, "static")
            .map_err(|cause| fit_error(0, 0, cause))?;

        let initial_score = numerics::empirical_logodds::<P>(admitted.n1, admitted.n0)
            .map_err(|cause| fit_error(0, 0, cause))?;
        #[cfg(test)]
        if let Some(trace) = audit.as_deref_mut() {
            trace.initial_score = Some(initial_score);
        }

        let mut slot_order = zeroed_vec(rows, 0usize)?;
        let mut partition_scratch = zeroed_vec(rows, 0usize)?;
        let mut gradients = zeroed_vec(rows, P::zero())?;
        let mut curvatures = zeroed_vec(rows, P::zero())?;
        let mut f_current = zeroed_vec(rows, initial_score)?;
        let mut f_candidate = zeroed_vec(rows, P::zero())?;
        let mut gather = zeroed_vec(rows, (P::zero(), 0usize))?;
        let mut sort_scratch = zeroed_vec(rows, (P::zero(), 0usize))?;
        let mut g_prefix = zeroed_vec(rows, CompensatedSum::<P>::new())?;
        let mut g_suffix = zeroed_vec(rows, CompensatedSum::<P>::new())?;
        let mut h_prefix = zeroed_vec(rows, CompensatedSum::<P>::new())?;
        let mut h_suffix = zeroed_vec(rows, CompensatedSum::<P>::new())?;

        let structural = TreeWorkspace::<P>::new(spec.max_leaves)
            .map_err(|error| fit_error(0, 0, memory::map_workspace_error(error)))?;
        let logical_bytes = structural
            .logical_bytes(P::decision_node_size())
            .ok_or_else(|| {
                fit_error(
                    0,
                    0,
                    GradientBoostingClassifierError::NumericOverflow {
                        phase: "workspace bytes",
                    },
                )
            })?;
        if logical_bytes > spec.limits.max_workspace_bytes {
            return Err(fit_error(
                0,
                0,
                GradientBoostingClassifierError::Capacity {
                    limit: spec.limits.max_workspace_bytes,
                },
            ));
        }
        let mut workspace = ClassifierBuildWorkspace::from_workspace(structural);

        let mut trees: Vec<P::Tree> = Vec::new();
        reserve_exact(&mut trees, spec.rounds).map_err(|cause| fit_error(0, 0, cause))?;
        let tree_capacity = trees.capacity();

        let mut nodes_total = 0usize;
        let mut retained_bytes = 0usize;
        #[cfg(test)]
        let mut leaves_total = 0usize;
        #[cfg(test)]
        let mut actual_candidates = 0u64;
        #[cfg(test)]
        let mut actual_candidate_work = 0u64;
        #[cfg(test)]
        let mut scheduled_candidates = 0u64;
        #[cfg(test)]
        let mut scheduled_candidate_evaluations = 0u64;
        #[cfg(test)]
        let mut actual_node_sort = 0u64;
        #[cfg(test)]
        let mut scheduled_node_sort = 0u64;
        #[cfg(test)]
        let mut actual_flatten_visits = 0u64;
        #[cfg(test)]
        let mut scheduled_flatten_visits = 0u64;
        #[cfg(test)]
        let mut round_winners = Vec::with_capacity(spec.rounds);

        for round in 1..=spec.rounds {
            for (slot, entry) in slot_order.iter_mut().enumerate() {
                *entry = slot;
            }

            let derivative = work::derivative_charge(rows)
                .map_err(|cause| fit_error(round, completed_rounds, cause))?;
            ledger
                .debit(derivative, "derivatives")
                .map_err(|cause| fit_error(round, completed_rounds, cause))?;
            ledger.add_row_visits(rows);
            for slot in 0..rows {
                let row = admitted.slots[slot];
                let state = numerics::evaluate_stable::<P>(f_current[slot], labels[row] == 1)
                    .map_err(|cause| fit_error(round, completed_rounds, cause))?;
                gradients[slot] = state.g;
                curvatures[slot] = state.h;
            }

            #[cfg(test)]
            workspace.begin_round(round);
            let built = match build::build_classifier_tree::<P, R>(
                features,
                &admitted.slots,
                &gradients,
                &curvatures,
                spec,
                &mut slot_order,
                &mut partition_scratch,
                &mut gather,
                &mut sort_scratch,
                &mut g_prefix,
                &mut g_suffix,
                &mut h_prefix,
                &mut h_suffix,
                &mut workspace,
                &mut ledger,
            ) {
                Ok(built) => built,
                Err(cause) => {
                    #[cfg(test)]
                    traces.extend(workspace.take_trace());
                    return Err(fit_error(round, completed_rounds, cause));
                }
            };
            #[cfg(test)]
            let round_traces = workspace.take_trace();
            #[cfg(test)]
            traces.extend(round_traces.iter().cloned());

            let score = work::score_charge(rows)
                .map_err(|cause| fit_error(round, completed_rounds, cause))?;
            ledger
                .debit(score, "score")
                .map_err(|cause| fit_error(round, completed_rounds, cause))?;
            ledger.add_row_visits(rows);
            #[cfg(test)]
            let mut scored = vec![false; rows];
            #[cfg(test)]
            let forced_candidate_failure = FORCE_CANDIDATE_SCORE_FAILURE_AT_ROUND.with(|flag| {
                let target = flag.get();
                if target == round {
                    flag.set(0);
                    true
                } else {
                    false
                }
            });
            #[cfg(not(test))]
            let forced_candidate_failure = false;
            for leaf in workspace.leaves() {
                for &slot in &slot_order[leaf.start..leaf.end] {
                    let candidate = if forced_candidate_failure {
                        Err(GradientBoostingClassifierError::NumericOverflow {
                            phase: "candidate score",
                        })
                    } else {
                        checked_candidate_score::<P>(f_current[slot], leaf.delta)
                    }
                    .map_err(|cause| fit_error(round, completed_rounds, cause))?;
                    f_candidate[slot] = candidate;
                    #[cfg(test)]
                    {
                        assert!(!scored[slot], "candidate slot assigned twice");
                        scored[slot] = true;
                    }
                }
            }
            #[cfg(test)]
            {
                assert!(
                    scored.iter().all(|&assigned| assigned),
                    "candidate slot not assigned"
                );
            }

            #[cfg(test)]
            let staged_leaves: Vec<(usize, usize, P)> = workspace
                .leaves()
                .iter()
                .map(|leaf| (leaf.start, leaf.end, leaf.delta))
                .collect();
            #[cfg(test)]
            if let Some(trace) = audit.as_deref_mut() {
                trace.staged_round = Some(AuditStageSnapshot {
                    round,
                    completed_rounds,
                    tree: built.tree.clone(),
                    leaves: staged_leaves.clone(),
                    slot_order: slot_order.clone(),
                    current_margins: f_current.clone(),
                    candidate_margins: f_candidate.clone(),
                    nodes: built.nodes,
                    leaf_count: built.leaf_count,
                });
            }

            #[cfg(test)]
            if let Some(hook) = hook {
                hook(round).map_err(|cause| fit_error(round, completed_rounds, cause))?;
            }

            let next_nodes = nodes_total.checked_add(built.nodes).ok_or_else(|| {
                fit_error(
                    round,
                    completed_rounds,
                    GradientBoostingClassifierError::NumericOverflow {
                        phase: "node count",
                    },
                )
            })?;
            if next_nodes > spec.limits.max_total_nodes {
                return Err(fit_error(
                    round,
                    completed_rounds,
                    GradientBoostingClassifierError::Capacity {
                        limit: spec.limits.max_total_nodes,
                    },
                ));
            }

            let next_retained = memory::retained_bytes_for_model(
                P::MODEL_FIXED_BYTES,
                tree_capacity,
                P::tree_size(),
                trees
                    .iter()
                    .map(|tree| P::node_capacity(tree))
                    .chain(std::iter::once(P::node_capacity(&built.tree))),
                P::decision_node_size(),
            )
            .ok_or_else(|| {
                fit_error(
                    round,
                    completed_rounds,
                    GradientBoostingClassifierError::NumericOverflow {
                        phase: "retained bytes",
                    },
                )
            })?;
            if next_retained > spec.limits.max_retained_bytes {
                return Err(fit_error(
                    round,
                    completed_rounds,
                    GradientBoostingClassifierError::RetainedCapExceeded {
                        bytes: next_retained,
                        limit: spec.limits.max_retained_bytes,
                    },
                ));
            }

            #[cfg(test)]
            let committed_audit = (
                built.tree.clone(),
                built.winner,
                built.nodes,
                built.leaf_count,
                built.actual_candidates,
                built.scheduled_candidates,
                built.scheduled_candidate_evaluations,
                built.actual_node_sort,
                built.scheduled_node_sort,
                built.actual_flatten_visits,
                built.scheduled_flatten_visits,
            );
            trees.push(built.tree);
            nodes_total = next_nodes;
            retained_bytes = next_retained;
            std::mem::swap(&mut f_current, &mut f_candidate);
            completed_rounds = round;
            #[cfg(test)]
            {
                leaves_total = leaves_total.saturating_add(committed_audit.3);
                actual_candidates = actual_candidates.saturating_add(committed_audit.4);
                actual_candidate_work = actual_candidate_work
                    .saturating_add(committed_audit.4.saturating_mul(work::CANDIDATE_CHARGE));
                scheduled_candidates = scheduled_candidates.saturating_add(committed_audit.5);
                scheduled_candidate_evaluations =
                    scheduled_candidate_evaluations.saturating_add(committed_audit.6);
                actual_node_sort = actual_node_sort.saturating_add(committed_audit.7);
                scheduled_node_sort = scheduled_node_sort.saturating_add(committed_audit.8);
                actual_flatten_visits = actual_flatten_visits.saturating_add(committed_audit.9);
                scheduled_flatten_visits =
                    scheduled_flatten_visits.saturating_add(committed_audit.10);
                round_winners.push(committed_audit.1.map(|(feature, threshold, gain)| {
                    RoundWinner {
                        round,
                        feature,
                        threshold: threshold.to_f64(),
                        gain: gain.to_f64(),
                    }
                }));
                if let Some(trace) = audit.as_deref_mut() {
                    trace.rounds.push(AuditRoundRecord {
                        round,
                        winner: committed_audit.1,
                        nodes: committed_audit.2,
                        leaf_count: committed_audit.3,
                        tree: committed_audit.0,
                        leaves: staged_leaves,
                        slot_order: slot_order.clone(),
                        node_traces: round_traces,
                        committed_margins: f_current.clone(),
                        actual_candidates: committed_audit.4,
                        scheduled_candidates: committed_audit.5,
                        scheduled_candidate_evaluations: committed_audit.6,
                        actual_node_sort: committed_audit.7,
                        scheduled_node_sort: committed_audit.8,
                        actual_flatten_visits: committed_audit.9,
                        scheduled_flatten_visits: committed_audit.10,
                    });
                    trace.staged_round = None;
                }
            }
        }

        #[cfg(test)]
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
            #[cfg(test)]
            report,
            #[cfg(test)]
            traces: Vec::new(),
        })
    })();

    #[cfg(test)]
    if let Some(trace) = audit {
        trace.work_debits = ledger.take_debit_trace();
        trace.completed_rounds = completed_rounds;
        trace.charged_work = ledger.charged();
        trace.row_visits = ledger.row_visits();
        trace.traces = traces.clone();
        trace.report = result.as_ref().ok().map(|output| output.report.clone());
    }

    match result {
        #[cfg(test)]
        Ok(mut output) => {
            output.traces = traces;
            Ok(output)
        }
        #[cfg(not(test))]
        Ok(output) => Ok(output),
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;

    use crate::models::trees::decision_tree::{
        DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
    };

    use super::super::super::scoring::Scalar;
    use super::super::super::shared::workspace::{TreeWorkspace, WorkspaceError};
    use super::super::error::GradientBoostingClassifierError as ClassifierError;
    use super::*;

    fn spec64(rounds: usize) -> GradientBoostingClassifierSpec64 {
        GradientBoostingClassifierSpec64::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
    }

    fn spec32(rounds: usize) -> GradientBoostingClassifierSpec32 {
        GradientBoostingClassifierSpec32::new(rounds, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
    }

    fn literal64() -> Vec<Vector64> {
        [0.0_f64, 1.0, 2.0, 3.0]
            .iter()
            .map(|&x| Vector64::from_slice(&[x]))
            .collect()
    }

    fn literal32() -> Vec<Vector> {
        [0.0_f32, 1.0, 2.0, 3.0]
            .iter()
            .map(|&x| Vector::from_slice(&[x]))
            .collect()
    }

    fn labels4() -> Vec<u8> {
        vec![0, 0, 1, 1]
    }

    fn manual_neumaier<P: Scalar>(values: &[P]) -> P {
        let mut sum = P::zero();
        let mut compensation = P::zero();
        for &value in values {
            let total = sum.add(value);
            if sum.abs() >= value.abs() {
                compensation = compensation.add(sum.sub(total).add(value));
            } else {
                compensation = compensation.add(value.sub(total).add(sum));
            }
            sum = total;
        }
        sum.add(compensation)
    }

    fn tree64_node_bits(tree: &DecisionTree64) -> Vec<(u8, usize, u64, usize, usize)> {
        tree.nodes()
            .iter()
            .map(|node| match node {
                DecisionTreeNode64::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => (0, *feature_index, threshold.to_bits(), *left, *right),
                DecisionTreeNode64::Leaf { value } => (1, 0, value.to_bits(), 0, 0),
            })
            .collect()
    }

    fn tree32_node_bits(tree: &DecisionTree) -> Vec<(u8, usize, u32, usize, usize)> {
        tree.nodes()
            .iter()
            .map(|node| match node {
                DecisionTreeNode::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => (0, *feature_index, threshold.to_bits(), *left, *right),
                DecisionTreeNode::Leaf { value } => (1, 0, value.to_bits(), 0, 0),
            })
            .collect()
    }

    fn hook_interrupt_round_one(round: usize) -> Result<(), ClassifierError> {
        if round == 1 {
            Err(ClassifierError::Interrupted {
                phase: "test hook one",
            })
        } else {
            Ok(())
        }
    }

    fn hook_interrupt_round_two(round: usize) -> Result<(), ClassifierError> {
        if round == 2 {
            Err(ClassifierError::Interrupted {
                phase: "test hook two",
            })
        } else {
            Ok(())
        }
    }

    fn hook_ok(_round: usize) -> Result<(), ClassifierError> {
        Ok(())
    }

    #[test]
    fn literal_reports_and_integrated_tree_bits_reconcile() {
        let features = literal64();
        let labels = labels4();
        let eligible = [0, 1, 2, 3];

        let (one, report1) =
            fit_with_report_f64(&features, &labels, &eligible, &spec64(1)).unwrap();
        assert_eq!(one.feature_dimension(), 1);
        assert_eq!(one.initial_score().to_bits(), 0.0_f64.to_bits());
        assert_eq!(one.rounds(), 1);
        assert_eq!(report1.charged_work, 286);
        assert_eq!(report1.row_visits, 24);
        assert_eq!(report1.rounds, 1);
        assert_eq!(report1.nodes, 3);
        assert_eq!(report1.leaves, 2);
        assert_eq!(report1.actual_candidates, 3);
        assert_eq!(report1.actual_candidate_work, 72);
        assert_eq!(report1.scheduled_candidates, 72);
        assert_eq!(report1.scheduled_candidate_evaluations, 3);
        assert_eq!(report1.actual_admission_sort, 7);
        assert_eq!(report1.scheduled_admission_sort, 24);
        assert_eq!(report1.actual_node_sort, 4);
        assert_eq!(report1.scheduled_node_sort, 8);
        assert_eq!(report1.actual_flatten_visits, 6);
        assert_eq!(report1.scheduled_flatten_visits, 6);
        assert_eq!(report1.retained_bytes, one.retained_bytes());
        assert_eq!(report1.round_winners.len(), 1);
        let winner = report1.round_winners[0].unwrap();
        assert_eq!(winner.round, 1);
        assert_eq!(winner.feature, 0);
        assert_eq!(winner.threshold.to_bits(), 1.0_f64.to_bits());
        assert_eq!(winner.gain.to_bits(), 2.0_f64.to_bits());
        assert_eq!(
            tree64_node_bits(&one.trees()[0]),
            vec![
                (0, 0, 1.0_f64.to_bits(), 1, 2),
                (1, 0, (-1.0_f64).to_bits(), 0, 0),
                (1, 0, 1.0_f64.to_bits(), 0, 0),
            ]
        );

        let (two, report2) =
            fit_with_report_f64(&features, &labels, &eligible, &spec64(2)).unwrap();
        assert_eq!(report2.charged_work, 512);
        assert_eq!(report2.row_visits, 48);
        assert_eq!(report2.rounds, 2);
        assert_eq!(report2.nodes, 6);
        assert_eq!(report2.leaves, 4);
        assert_eq!(report2.actual_candidates, 6);
        assert_eq!(report2.actual_candidate_work, 144);
        assert_eq!(report2.scheduled_candidates, 144);
        assert_eq!(report2.scheduled_candidate_evaluations, 6);
        assert_eq!(report2.actual_node_sort, 8);
        assert_eq!(report2.scheduled_node_sort, 16);
        assert_eq!(report2.actual_flatten_visits, 12);
        assert_eq!(report2.scheduled_flatten_visits, 12);
        assert_eq!(report2.round_winners.len(), 2);
        assert_eq!(
            tree64_node_bits(&two.trees()[1]),
            vec![
                (0, 0, 1.0_f64.to_bits(), 1, 2),
                (1, 0, 0xbfe5_e2d5_8d8b_3bcd, 0, 0),
                (1, 0, 0x3fe5_e2d5_8d8b_3bcd, 0, 0),
            ]
        );
        assert_eq!(report2.retained_bytes, two.retained_bytes());

        let features32 = literal32();
        let (one32, report32) =
            fit_with_report_f32(&features32, &labels, &eligible, &spec32(1)).unwrap();
        assert_eq!(one32.initial_score().to_bits(), 0.0_f32.to_bits());
        assert_eq!(one32.serving_profile(), ServingProfile::C);
        assert_eq!(report32.charged_work, 286);
        assert_eq!(
            tree32_node_bits(&one32.trees()[0]),
            vec![
                (0, 0, 1.0_f32.to_bits(), 1, 2),
                (1, 0, (-1.0_f32).to_bits(), 0, 0),
                (1, 0, 1.0_f32.to_bits(), 0, 0),
            ]
        );
        let (two32, report2_32) =
            fit_with_report_f32(&features32, &labels, &eligible, &spec32(2)).unwrap();
        assert_eq!(report2_32.charged_work, 512);
        assert_eq!(
            tree32_node_bits(&two32.trees()[1]),
            vec![
                (0, 0, 1.0_f32.to_bits(), 1, 2),
                (1, 0, 0xbf2f_16ac, 0, 0),
                (1, 0, 0x3f2f_16ac, 0, 0),
            ]
        );
    }

    #[test]
    fn integrated_derivatives_gains_and_margins_match_independent_derivation() {
        let features = literal64();
        let labels = labels4();
        let eligible = [0, 1, 2, 3];

        let (result64, trace64) =
            fit_with_audit_trace_f64(&features, &labels, &eligible, &spec64(2), None);
        result64.unwrap();
        assert_eq!(trace64.initial_score.unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(trace64.completed_rounds, 2);
        assert_eq!(trace64.rounds.len(), 2);
        assert_eq!(trace64.rounds[1].nodes, 3);
        assert_eq!(trace64.rounds[1].leaf_count, 2);
        assert_eq!(trace64.rounds[1].leaves.len(), 2);
        assert_eq!(trace64.rounds[1].actual_candidates, 3);
        assert_eq!(trace64.rounds[1].scheduled_candidates, 72);
        assert_eq!(trace64.rounds[1].scheduled_candidate_evaluations, 3);
        assert_eq!(trace64.rounds[1].actual_node_sort, 4);
        assert_eq!(trace64.rounds[1].scheduled_node_sort, 8);
        assert_eq!(trace64.rounds[1].actual_flatten_visits, 6);
        assert_eq!(trace64.rounds[1].scheduled_flatten_visits, 6);
        assert_eq!(trace64.rounds[1].tree.nodes().len(), 3);
        assert_eq!(trace64.rounds[1].tree.nodes().len(), 3);
        assert!(trace64.staged_round.is_none());
        let debits = &trace64.work_debits;
        assert_eq!(
            debits.iter().map(|d| d.phase).collect::<Vec<_>>(),
            vec![
                "static",
                "derivatives",
                "search",
                "partition",
                "leaf",
                "leaf",
                "flatten",
                "score",
                "derivatives",
                "search",
                "partition",
                "leaf",
                "leaf",
                "flatten",
                "score",
            ]
        );
        assert_eq!(
            debits.iter().map(|d| d.amount).collect::<Vec<_>>(),
            vec![60, 64, 124, 12, 8, 8, 6, 4, 64, 124, 12, 8, 8, 6, 4]
        );
        assert!(debits.iter().all(|d| !d.failed && d.required == d.amount));
        assert_eq!(trace64.charged_work, 512);
        assert_eq!(trace64.row_visits, 48);
        assert_eq!(trace64.work_budget, spec64(2).limits.max_work);

        let round1 = &trace64.rounds[0];
        let root1 = &round1.node_traces[0];
        assert_eq!(root1.slots, vec![0, 1, 2, 3]);
        assert_eq!(
            root1
                .gradients
                .iter()
                .map(|g| g.to_bits())
                .collect::<Vec<_>>(),
            vec![
                0.5_f64.to_bits(),
                0.5_f64.to_bits(),
                (-0.5_f64).to_bits(),
                (-0.5_f64).to_bits(),
            ]
        );
        assert!(
            root1
                .curvatures
                .iter()
                .all(|h| h.to_bits() == 0.25_f64.to_bits())
        );
        assert_eq!(
            root1.winner.map(|(f, t, g)| (f, t.to_bits(), g.to_bits())),
            Some((0, 1.0_f64.to_bits(), 2.0_f64.to_bits()))
        );
        assert_eq!(
            round1
                .committed_margins
                .iter()
                .map(|m| m.to_bits())
                .collect::<Vec<_>>(),
            vec![
                (-1.0_f64).to_bits(),
                (-1.0_f64).to_bits(),
                1.0_f64.to_bits(),
                1.0_f64.to_bits(),
            ]
        );

        let round2 = &trace64.rounds[1];
        let root2 = &round2.node_traces[0];
        assert_eq!(
            root2
                .gradients
                .iter()
                .map(|g| g.to_bits())
                .collect::<Vec<_>>(),
            vec![
                0x3fd1_3656_1454_ba86,
                0x3fd1_3656_1454_ba86,
                0xbfd1_3656_1454_ba86,
                0xbfd1_3656_1454_ba86,
            ]
        );
        assert!(
            root2
                .curvatures
                .iter()
                .all(|h| h.to_bits() == 0x3fc9_2a94_6fa3_4395)
        );
        assert_eq!(root2.parent_gradient.unwrap().to_bits(), 0);
        assert_eq!(
            root2.parent_curvature.unwrap().to_bits(),
            0x3fe9_2a94_6fa3_4395
        );
        assert_eq!(root2.candidates.len(), 3);
        let candidate1 = &root2.candidates[1];
        assert_eq!(
            candidate1.left_term.unwrap().to_bits(),
            0x3fe7_8b56_362c_ef36
        );
        assert_eq!(
            candidate1.right_term.unwrap().to_bits(),
            0x3fe7_8b56_362c_ef36
        );
        assert_eq!(
            candidate1.net_gain.unwrap().to_bits(),
            0x3fe7_8b56_362c_ef36
        );
        assert_eq!(
            root2.winner.map(|(f, t, g)| (f, t.to_bits(), g.to_bits())),
            Some((0, 1.0_f64.to_bits(), 0x3fe7_8b56_362c_ef36))
        );
        assert_eq!(
            round2
                .committed_margins
                .iter()
                .map(|m| m.to_bits())
                .collect::<Vec<_>>(),
            vec![
                0xbffa_f16a_c6c5_9de6,
                0xbffa_f16a_c6c5_9de6,
                0x3ffa_f16a_c6c5_9de6,
                0x3ffa_f16a_c6c5_9de6,
            ]
        );

        let features32 = literal32();
        let (result32, trace32) =
            fit_with_audit_trace_f32(&features32, &labels, &eligible, &spec32(2), None);
        let model32 = result32.unwrap();
        assert_eq!(trace32.initial_score.unwrap().to_bits(), 0_u32);
        let round2_32 = &trace32.rounds[1];
        let root2_32 = &round2_32.node_traces[0];
        assert_eq!(
            root2_32
                .gradients
                .iter()
                .map(|g| g.to_bits())
                .collect::<Vec<_>>(),
            vec![0x3e89_b2b1, 0x3e89_b2b1, 0xbe89_b2b1, 0xbe89_b2b1]
        );
        assert!(
            root2_32
                .curvatures
                .iter()
                .all(|h| h.to_bits() == 0x3e49_54a5)
        );
        assert_ne!(
            root2_32.curvatures[0].to_bits(),
            0x3e49_54a4,
            "integrated h=fl(z/fl(den*den)) differs from CG07 T02 fl(a*b)"
        );
        assert_eq!(root2_32.parent_curvature.unwrap().to_bits(), 0x3f49_54a5);
        let candidate1_32 = &root2_32.candidates[1];
        assert_eq!(candidate1_32.left_term.unwrap().to_bits(), 0x3f3c_5ab2);
        assert_eq!(candidate1_32.right_term.unwrap().to_bits(), 0x3f3c_5ab2);
        assert_eq!(candidate1_32.net_gain.unwrap().to_bits(), 0x3f3c_5ab2);
        assert_eq!(
            round2_32
                .committed_margins
                .iter()
                .map(|m| m.to_bits())
                .collect::<Vec<_>>(),
            vec![0xbfd7_8b56, 0xbfd7_8b56, 0x3fd7_8b56, 0x3fd7_8b56]
        );
        assert_eq!(
            tree32_node_bits(&model32.trees()[1]),
            vec![
                (0, 0, 1.0_f32.to_bits(), 1, 2),
                (1, 0, 0xbf2f_16ac, 0, 0),
                (1, 0, 0x3f2f_16ac, 0, 0),
            ]
        );
    }

    #[test]
    fn adversarial_round_start_resets_nonidentity_partition_to_canonical_order() {
        let features = vec![
            Vector64::from_slice(&[9.0]),
            Vector64::from_slice(&[0.0]),
            Vector64::from_slice(&[9.0]),
            Vector64::from_slice(&[9.0]),
            Vector64::from_slice(&[3.0]),
            Vector64::from_slice(&[1.0]),
            Vector64::from_slice(&[2.0]),
        ];
        let labels = vec![255, 0, 255, 255, 1, 0, 1];
        let eligible_permuted = [6, 1, 5, 4];
        let spec = GradientBoostingClassifierSpec64::new(2, 1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let (result, trace) =
            fit_with_audit_trace_f64(&features, &labels, &eligible_permuted, &spec, None);
        let model = result.unwrap();
        assert_eq!(model.initial_score().to_bits(), 0.0_f64.to_bits());

        assert_eq!(trace.rounds[0].slot_order, vec![0, 2, 1, 3]);
        assert_ne!(trace.rounds[0].slot_order, vec![0, 1, 2, 3]);
        assert_eq!(trace.rounds[0].node_traces[0].rows, vec![1, 4, 5, 6]);
        assert_eq!(trace.rounds[0].node_traces[0].slots, vec![0, 1, 2, 3]);

        let round2_root = &trace.rounds[1].node_traces[0];
        assert_eq!(round2_root.slots, vec![0, 1, 2, 3]);
        assert_eq!(round2_root.rows, vec![1, 4, 5, 6]);
        let expected_gradient_bits = [
            0x3fd1_3656_1454_ba86_u64,
            0xbfd1_3656_1454_ba86,
            0x3fd1_3656_1454_ba86,
            0xbfd1_3656_1454_ba86,
        ];
        let observed: Vec<u64> = round2_root.gradients.iter().map(|g| g.to_bits()).collect();
        let expected: Vec<f64> = expected_gradient_bits
            .iter()
            .map(|&bits| f64::from_bits(bits))
            .collect();
        assert_eq!(observed, expected_gradient_bits.to_vec());
        assert_eq!(
            round2_root.parent_gradient.unwrap().to_bits(),
            manual_neumaier(&expected).to_bits()
        );
        let expected_curvatures = vec![f64::from_bits(0x3fc9_2a94_6fa3_4395); 4];
        assert_eq!(
            round2_root.parent_curvature.unwrap().to_bits(),
            manual_neumaier(&expected_curvatures).to_bits()
        );
        assert_eq!(
            round2_root
                .winner
                .map(|(f, t, g)| (f, t.to_bits(), g.to_bits())),
            Some((0, 1.0_f64.to_bits(), 0x3fe7_8b56_362c_ef36))
        );
        assert_eq!(
            trace.rounds[1]
                .committed_margins
                .iter()
                .map(|m| m.to_bits())
                .collect::<Vec<_>>(),
            vec![
                0xbffa_f16a_c6c5_9de6,
                0x3ffa_f16a_c6c5_9de6,
                0xbffa_f16a_c6c5_9de6,
                0x3ffa_f16a_c6c5_9de6,
            ]
        );
    }

    #[test]
    fn staged_snapshot_covers_every_slot_once_and_preserves_prior_margins() {
        let features = literal64();
        let labels = labels4();
        let eligible = [0, 1, 2, 3];
        let (result, trace) = fit_with_audit_trace_f64(
            &features,
            &labels,
            &eligible,
            &spec64(2),
            Some(hook_interrupt_round_two),
        );
        let error = result.unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierFitError {
                round: 2,
                completed_rounds: 1,
                cause: ClassifierError::Interrupted {
                    phase: "test hook two",
                },
            }
        );
        assert_eq!(trace.completed_rounds, 1);
        assert_eq!(trace.rounds.len(), 1);
        assert_eq!(trace.work_debits.last().unwrap().phase, "score");
        assert_eq!(
            trace
                .work_debits
                .iter()
                .filter(|d| d.phase == "score")
                .count(),
            2
        );
        assert_eq!(
            trace
                .work_debits
                .iter()
                .filter(|d| d.phase == "static")
                .count(),
            1
        );

        let staged = trace.staged_round.as_ref().expect("staged snapshot");
        assert_eq!(staged.round, 2);
        assert_eq!(staged.completed_rounds, 1);
        assert_eq!(
            staged
                .current_margins
                .iter()
                .map(|m| m.to_bits())
                .collect::<Vec<_>>(),
            trace.rounds[0]
                .committed_margins
                .iter()
                .map(|m| m.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(
            staged
                .current_margins
                .iter()
                .zip(&staged.candidate_margins)
                .all(|(current, candidate)| current.to_bits() != candidate.to_bits())
        );
        let mut covered = vec![0usize; staged.current_margins.len()];
        for (start, end, delta) in &staged.leaves {
            for position in *start..*end {
                let slot = staged.slot_order[position];
                covered[slot] += 1;
                let expected = staged.current_margins[slot].add(*delta);
                assert_eq!(staged.candidate_margins[slot].to_bits(), expected.to_bits());
            }
        }
        assert!(covered.iter().all(|&count| count == 1));
        let mut tree_leaves = 0usize;
        for node in staged.tree.nodes() {
            if let DecisionTreeNode64::Leaf { value } = node {
                tree_leaves += 1;
                assert!(value.is_finite());
            }
        }
        assert_eq!(tree_leaves, staged.leaf_count);
        assert_eq!(staged.nodes, staged.tree.nodes().len());
        assert_eq!(staged.leaf_count, 2);
    }

    #[test]
    fn hook_order_and_failure_precedence_are_frozen() {
        let features = literal64();
        let labels = labels4();
        let eligible = [0, 1, 2, 3];

        let (result1, trace1) = fit_with_audit_trace_f64(
            &features,
            &labels,
            &eligible,
            &spec64(1),
            Some(hook_interrupt_round_one),
        );
        let error1 = result1.unwrap_err();
        assert_eq!(error1.round, 1);
        assert_eq!(error1.completed_rounds, 0);
        assert!(matches!(
            error1.cause,
            ClassifierError::Interrupted {
                phase: "test hook one"
            }
        ));
        assert_eq!(trace1.completed_rounds, 0);
        assert!(trace1.rounds.is_empty());
        assert_eq!(trace1.charged_work, 286);
        let staged1 = trace1.staged_round.as_ref().expect("round one staged");
        assert_eq!(staged1.round, 1);
        assert_eq!(staged1.completed_rounds, 0);
        assert!(staged1.current_margins.iter().all(|m| m.to_bits() == 0));

        let mut interruption_vs_nodes = spec64(1);
        interruption_vs_nodes.limits.max_total_nodes = 2;
        let (result, trace) = fit_with_audit_trace_f64(
            &features,
            &labels,
            &eligible,
            &interruption_vs_nodes,
            Some(hook_interrupt_round_one),
        );
        assert!(matches!(
            result.unwrap_err().cause,
            ClassifierError::Interrupted { .. }
        ));
        assert!(trace.staged_round.is_some());

        let mut interruption_vs_retained = spec64(1);
        interruption_vs_retained.limits.max_retained_bytes = 1;
        let (result, _) = fit_with_audit_trace_f64(
            &features,
            &labels,
            &eligible,
            &interruption_vs_retained,
            Some(hook_interrupt_round_one),
        );
        assert!(matches!(
            result.unwrap_err().cause,
            ClassifierError::Interrupted { .. }
        ));

        let (result, trace) = fit_with_audit_trace_f64(
            &features,
            &labels,
            &eligible,
            &interruption_vs_nodes,
            Some(hook_ok),
        );
        assert_eq!(
            result.unwrap_err().cause,
            ClassifierError::Capacity { limit: 2 }
        );
        assert!(trace.staged_round.is_some());

        let mut node_vs_retained = spec64(1);
        node_vs_retained.limits.max_total_nodes = 2;
        node_vs_retained.limits.max_retained_bytes = 1;
        let (result, _) = fit_with_audit_trace_f64(
            &features,
            &labels,
            &eligible,
            &node_vs_retained,
            Some(hook_ok),
        );
        assert_eq!(
            result.unwrap_err().cause,
            ClassifierError::Capacity { limit: 2 }
        );

        let guard = arm_candidate_score_failure(1);
        let (result, trace) = fit_with_audit_trace_f64(
            &features,
            &labels,
            &eligible,
            &interruption_vs_nodes,
            Some(hook_interrupt_round_one),
        );
        drop(guard);
        let error = result.unwrap_err();
        assert_eq!(error.round, 1);
        assert_eq!(error.completed_rounds, 0);
        assert_eq!(
            error.cause,
            ClassifierError::NumericOverflow {
                phase: "candidate score"
            }
        );
        assert!(trace.staged_round.is_none());
        assert!(trace.rounds.is_empty());
        assert_eq!(trace.work_debits.last().unwrap().phase, "score");

        let guard = arm_candidate_score_failure(2);
        let (result, trace) =
            fit_with_audit_trace_f64(&features, &labels, &eligible, &spec64(2), None);
        drop(guard);
        let error = result.unwrap_err();
        assert_eq!(error.round, 2);
        assert_eq!(error.completed_rounds, 1);
        assert_eq!(
            error.cause,
            ClassifierError::NumericOverflow {
                phase: "candidate score"
            }
        );
        assert!(trace.staged_round.is_none());
        assert_eq!(trace.rounds.len(), 1);
    }

    #[test]
    fn candidate_score_helper_validates_native_finite_and_envelope() {
        assert_eq!(
            checked_candidate_score::<f64>(0.0, -1.0).unwrap().to_bits(),
            (-1.0_f64).to_bits()
        );
        assert_eq!(
            checked_candidate_score::<f32>(0.0, 1.0).unwrap().to_bits(),
            1.0_f32.to_bits()
        );
        for (current, delta) in [
            (f64::INFINITY, 0.0_f64),
            (f64::NAN, 1.0_f64),
            (
                f64::from_bits(0x6ff0_0000_0000_0000),
                f64::from_bits(0x6ff0_0000_0000_0000),
            ),
        ] {
            assert_eq!(
                checked_candidate_score::<f64>(current, delta),
                Err(ClassifierError::NumericOverflow {
                    phase: "candidate score"
                })
            );
        }
        for (current, delta) in [
            (f32::INFINITY, 0.0_f32),
            (f32::NAN, 1.0_f32),
            (f32::from_bits(0x7f7f_ffff), f32::from_bits(0x7f7f_ffff)),
        ] {
            assert_eq!(
                checked_candidate_score::<f32>(current, delta),
                Err(ClassifierError::NumericOverflow {
                    phase: "candidate score"
                })
            );
        }
        assert_eq!(
            checked_candidate_score::<f32>(f32::from_bits(0x7f7f_ffff), 0.0),
            Err(ClassifierError::NumericOverflow {
                phase: "candidate score"
            })
        );
        assert_eq!(
            checked_candidate_score::<f32>(<f32 as Scalar>::target_limit(), 0.0),
            Ok(<f32 as Scalar>::target_limit())
        );
        assert_eq!(
            checked_candidate_score::<f64>(<f64 as Scalar>::target_limit(), 0.0),
            Ok(<f64 as Scalar>::target_limit())
        );
    }

    #[test]
    fn retained_node_workspace_and_allocation_boundaries_are_exact() {
        let features = literal64();
        let labels = labels4();
        let eligible = [0, 1, 2, 3];

        let one = fit_with_report_f64(&features, &labels, &eligible, &spec64(1))
            .unwrap()
            .0;
        let expected_one = size_of::<GradientBoostingClassifier64>()
            + one.trees.capacity() * size_of::<DecisionTree64>()
            + one
                .trees
                .iter()
                .map(|tree| tree.node_capacity() * size_of::<DecisionTreeNode64>())
                .sum::<usize>();
        assert_eq!(one.retained_bytes(), expected_one);
        let two = fit_with_report_f64(&features, &labels, &eligible, &spec64(2))
            .unwrap()
            .0;
        let expected_two = size_of::<GradientBoostingClassifier64>()
            + two.trees.capacity() * size_of::<DecisionTree64>()
            + two
                .trees
                .iter()
                .map(|tree| tree.node_capacity() * size_of::<DecisionTreeNode64>())
                .sum::<usize>();
        assert_eq!(two.retained_bytes(), expected_two);
        assert!(expected_two > expected_one);

        let features32 = literal32();
        let one32 = fit_with_report_f32(&features32, &labels, &eligible, &spec32(1))
            .unwrap()
            .0;
        let expected_one32 = size_of::<GradientBoostingClassifier>()
            + one32.trees.capacity() * size_of::<DecisionTree>()
            + one32
                .trees
                .iter()
                .map(|tree| tree.node_capacity() * size_of::<DecisionTreeNode>())
                .sum::<usize>();
        assert_eq!(one32.retained_bytes(), expected_one32);

        let mut retained_short = spec64(1);
        retained_short.limits.max_retained_bytes = expected_one - 1;
        let error =
            fit_with_report_f64(&features, &labels, &eligible, &retained_short).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierFitError {
                round: 1,
                completed_rounds: 0,
                cause: ClassifierError::RetainedCapExceeded {
                    bytes: expected_one,
                    limit: expected_one - 1,
                },
            }
        );
        let mut retained_exact = spec64(1);
        retained_exact.limits.max_retained_bytes = expected_one;
        assert!(fit_with_report_f64(&features, &labels, &eligible, &retained_exact).is_ok());

        let mut retained_two_short = spec64(2);
        retained_two_short.limits.max_retained_bytes = expected_two - 1;
        let error =
            fit_with_report_f64(&features, &labels, &eligible, &retained_two_short).unwrap_err();
        assert_eq!(error.round, 2);
        assert_eq!(error.completed_rounds, 1);
        assert_eq!(
            error.cause,
            ClassifierError::RetainedCapExceeded {
                bytes: expected_two,
                limit: expected_two - 1,
            }
        );
        let mut retained_two_exact = spec64(2);
        retained_two_exact.limits.max_retained_bytes = expected_two;
        assert!(fit_with_report_f64(&features, &labels, &eligible, &retained_two_exact).is_ok());

        let mut nodes_short = spec64(1);
        nodes_short.limits.max_total_nodes = 2;
        assert_eq!(
            fit_with_report_f64(&features, &labels, &eligible, &nodes_short)
                .unwrap_err()
                .cause,
            ClassifierError::Capacity { limit: 2 }
        );
        let mut nodes_exact = spec64(1);
        nodes_exact.limits.max_total_nodes = 3;
        assert!(fit_with_report_f64(&features, &labels, &eligible, &nodes_exact).is_ok());

        let mut nodes_two_short = spec64(2);
        nodes_two_short.limits.max_total_nodes = 5;
        let error =
            fit_with_report_f64(&features, &labels, &eligible, &nodes_two_short).unwrap_err();
        assert_eq!(error.round, 2);
        assert_eq!(error.completed_rounds, 1);
        assert_eq!(error.cause, ClassifierError::Capacity { limit: 5 });
        let mut nodes_two_exact = spec64(2);
        nodes_two_exact.limits.max_total_nodes = 6;
        assert!(fit_with_report_f64(&features, &labels, &eligible, &nodes_two_exact).is_ok());

        let peak = memory::fit_workspace_peak_bytes::<f64>(4, 2).unwrap();
        let mut workspace_short = spec64(1);
        workspace_short.limits.max_workspace_bytes = peak - 1;
        let error =
            fit_with_report_f64(&features, &labels, &eligible, &workspace_short).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierFitError {
                round: 0,
                completed_rounds: 0,
                cause: ClassifierError::Capacity { limit: peak - 1 },
            }
        );
        let mut workspace_exact = spec64(1);
        workspace_exact.limits.max_workspace_bytes = peak;
        assert!(fit_with_report_f64(&features, &labels, &eligible, &workspace_exact).is_ok());

        let baseline = fit_with_report_f64(&features, &labels, &eligible, &spec64(1))
            .unwrap()
            .0;
        for position in 1..=13 {
            let guard = arm_reservation_failure(position);
            let error = fit_with_report_f64(&features, &labels, &eligible, &spec64(1)).unwrap_err();
            drop(guard);
            assert_eq!(
                error,
                GradientBoostingClassifierFitError {
                    round: 0,
                    completed_rounds: 0,
                    cause: ClassifierError::AllocationFailed,
                },
                "reservation position {position}"
            );
            let retried = fit_with_report_f64(&features, &labels, &eligible, &spec64(1))
                .unwrap()
                .0;
            assert_eq!(retried, baseline, "retry after position {position}");
        }
    }

    #[test]
    fn workspace_error_mapping_preserves_node_capacity_versus_allocation() {
        assert_eq!(
            memory::map_workspace_error(WorkspaceError::NodeCapacityOverflow),
            ClassifierError::NumericOverflow {
                phase: "tree node capacity"
            }
        );
        assert_eq!(
            memory::map_workspace_error(WorkspaceError::AllocationFailed),
            ClassifierError::AllocationFailed
        );
        assert_eq!(
            TreeWorkspace::<f64>::new(usize::MAX).err(),
            Some(WorkspaceError::NodeCapacityOverflow)
        );
        assert_eq!(
            TreeWorkspace::<f64>::new(usize::MAX / 4).err(),
            Some(WorkspaceError::AllocationFailed)
        );
    }

    #[test]
    fn prefix_replay_is_independent_of_requested_rounds_and_hidden_state() {
        let features = literal64();
        let labels = labels4();
        let eligible = [0, 1, 2, 3];

        let (result2, trace2) =
            fit_with_audit_trace_f64(&features, &labels, &eligible, &spec64(2), None);
        let model2 = result2.unwrap();
        let (result3, trace3) =
            fit_with_audit_trace_f64(&features, &labels, &eligible, &spec64(3), None);
        let model3 = result3.unwrap();
        assert_eq!(model2.rounds(), 2);
        assert_eq!(model3.rounds(), 3);
        assert_eq!(
            model2.initial_score().to_bits(),
            model3.initial_score().to_bits()
        );
        assert_eq!(
            tree64_node_bits(&model2.trees()[0]),
            tree64_node_bits(&model3.trees()[0])
        );
        assert_eq!(
            tree64_node_bits(&model2.trees()[1]),
            tree64_node_bits(&model3.trees()[1])
        );
        assert_eq!(trace2.work_debits.len(), 15);
        assert_eq!(trace3.work_debits.len(), 22);
        assert_eq!(
            &trace3.work_debits[..trace2.work_debits.len()],
            &trace2.work_debits[..]
        );
        for index in 0..2 {
            assert_eq!(trace2.rounds[index].round, trace3.rounds[index].round);
            assert_eq!(trace2.rounds[index].winner, trace3.rounds[index].winner);
            assert_eq!(
                trace2.rounds[index]
                    .committed_margins
                    .iter()
                    .map(|m| m.to_bits())
                    .collect::<Vec<_>>(),
                trace3.rounds[index]
                    .committed_margins
                    .iter()
                    .map(|m| m.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                trace2.rounds[index].node_traces.len(),
                trace3.rounds[index].node_traces.len()
            );
            for (a, b) in trace2.rounds[index]
                .node_traces
                .iter()
                .zip(&trace3.rounds[index].node_traces)
            {
                assert_eq!(a.slots, b.slots);
                assert_eq!(a.rows, b.rows);
                assert_eq!(
                    a.gradients.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    b.gradients.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(
                    a.curvatures.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    b.curvatures.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
            }
        }
        assert_eq!(trace2.charged_work, 512);
        assert_eq!(trace3.charged_work, 512 + 226);

        let mut incompatible = spec64(3);
        incompatible.limits.max_work = 512;
        let error = fit_with_report_f64(&features, &labels, &eligible, &incompatible).unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierFitError {
                round: 3,
                completed_rounds: 2,
                cause: ClassifierError::WorkBudgetExceeded {
                    phase: "derivatives",
                    required: 64,
                    remaining: 0,
                },
            }
        );

        let other_features = vec![Vector64::from_slice(&[0.0]); 1];
        let other_labels = vec![0];
        let other_rows = [0];
        let _ = fit_with_report_f64(
            &other_features,
            &other_labels,
            &other_rows,
            &GradientBoostingClassifierSpec64::new(1, 1, 1, 1, 0.0, 0.0, 0.0, 0.5),
        );
        let (repeated_result, repeated_trace) =
            fit_with_audit_trace_f64(&features, &labels, &eligible, &spec64(2), None);
        let repeated = repeated_result.unwrap();
        assert_eq!(repeated, model2);
        assert_eq!(repeated_trace.work_debits, trace2.work_debits);
        assert_eq!(repeated_trace.charged_work, trace2.charged_work);
    }

    #[test]
    fn strict_native_f32_fit_uses_profile_local_arithmetic() {
        let features = vec![
            Vector::from_slice(&[0.0]),
            Vector::from_slice(&[1.0]),
            Vector::from_slice(&[2.0]),
            Vector::from_slice(&[3.0]),
            Vector::from_slice(&[4.0]),
            Vector::from_slice(&[5.0]),
            Vector::from_slice(&[6.0]),
            Vector::from_slice(&[7.0]),
            Vector::from_slice(&[8.0]),
            Vector::from_slice(&[9.0]),
        ];
        let labels = vec![0, 0, 0, 1, 1, 1, 1, 1, 1, 1];
        let eligible: Vec<usize> = (0..10).collect();
        let spec = GradientBoostingClassifierSpec32::new(1, 2, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let (result, trace) = fit_with_audit_trace_f32(&features, &labels, &eligible, &spec, None);
        let model = result.unwrap();
        assert_eq!(model.initial_score().to_bits(), 0x3f58_e884);
        assert_eq!(
            trace.initial_score.unwrap().to_bits(),
            model.initial_score().to_bits()
        );
        let root = &trace.rounds[0].node_traces[0];
        let expected_gradients = vec![
            0x3f33_3333_u32,
            0x3f33_3333,
            0x3f33_3333,
            0xbe99_9999,
            0xbe99_9999,
            0xbe99_9999,
            0xbe99_9999,
            0xbe99_9999,
            0xbe99_9999,
            0xbe99_9999,
        ];
        assert_eq!(
            root.gradients
                .iter()
                .map(|g| g.to_bits())
                .collect::<Vec<_>>(),
            expected_gradients
        );
        assert!(root.curvatures.iter().all(|h| h.to_bits() == 0x3e57_0a3d));
        let widened_f64_f0 = f64::from_bits(0x3feb_1d10_670a_ae99);
        assert_eq!((widened_f64_f0 as f32).to_bits(), 0x3f58_e883);
        assert_ne!(model.initial_score().to_bits(), 0x3f58_e883);
        assert!(model.initial_score().is_finite());
        assert_eq!(trace.rounds[0].tree.feature_dimension(), 1);
        assert_eq!(trace.rounds[0].tree.nodes().len(), 3);
        assert_eq!(trace.rounds[0].leaves.len(), 2);
    }
    #[test]
    fn trace_and_observer_adapters_reconcile_with_audit_trace() {
        let features = literal64();
        let labels = labels4();
        let eligible = [0, 1, 2, 3];
        let (model, report, traces) =
            fit_with_trace_f64(&features, &labels, &eligible, &spec64(2)).unwrap();
        assert_eq!(model.rounds(), 2);
        assert_eq!(report.charged_work, 512);
        assert_eq!(traces.len(), 6);
        assert_eq!(traces[0].round, 1);
        assert_eq!(traces[2].round, 1);
        assert_eq!(traces[3].round, 2);
        assert_eq!(traces[5].round, 2);

        let (model32, report32, traces32) =
            fit_with_trace_f32(&features32(), &labels, &eligible, &spec32(2)).unwrap();
        assert_eq!(model32.rounds(), 2);
        assert_eq!(report32.charged_work, 512);
        assert_eq!(traces32.len(), 6);

        let (observed, observed_report) =
            fit_with_observer_f64(&features, &labels, &eligible, &spec64(1), hook_ok).unwrap();
        assert_eq!(observed.rounds(), 1);
        assert_eq!(observed_report.charged_work, 286);

        let (observed32, observed_report32) =
            fit_with_observer_f32(&features32(), &labels, &eligible, &spec32(1), hook_ok).unwrap();
        assert_eq!(observed32.rounds(), 1);
        assert_eq!(observed_report32.charged_work, 286);

        let (result, audit) = fit_with_audit_trace_f64(
            &features,
            &labels,
            &eligible,
            &spec64(1),
            Some(hook_interrupt_round_one),
        );
        assert!(result.is_err());
        assert_eq!(audit.traces.len(), 3);
        assert!(audit.traces.iter().all(|trace| trace.round == 1));
        assert!(audit.rounds.is_empty());
    }

    fn features32() -> Vec<Vector> {
        literal32()
    }
    #[test]
    fn empirical_initial_score_extremes_are_finite_or_explicit_positive_zero() {
        for (n1, n0) in [
            (1usize, 1usize),
            (usize::MAX, 1),
            (1, usize::MAX),
            (usize::MAX, usize::MAX - 1),
        ] {
            let score64 = numerics::empirical_logodds::<f64>(n1, n0).unwrap();
            assert!(score64.is_finite());
            assert!(score64.abs() <= <f64 as Scalar>::target_limit());
            let score32 = numerics::empirical_logodds::<f32>(n1, n0).unwrap();
            assert!(score32.is_finite());
            assert!(score32.abs() <= <f32 as Scalar>::target_limit());
        }
        assert_eq!(
            numerics::empirical_logodds::<f64>(3, 3).unwrap().to_bits(),
            0.0_f64.to_bits()
        );
        assert_eq!(
            numerics::empirical_logodds::<f32>(3, 3).unwrap().to_bits(),
            0.0_f32.to_bits()
        );
    }
}
