//! Extra Trees regression trainer: admission, preflights, exact scoring and
//! deterministic budget failures.
//!
//! The trainer is serial and algorithm-local. It reads every eligible row once
//! per member (no bootstrap, shuffle, or weighting), reuses the immutable
//! Decision Tree serving types, and keeps all randomized/numeric policy here.

use std::collections::VecDeque;
use std::fmt;
use std::num::NonZeroU64;

use super::super::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};
use super::super::support;
use super::error::ExtraTreesFitError;
use super::exact::{self, ProfileParams};
use super::{
    DEFAULT_MAX_ROWS, ExtraTreesSpec, MAX_DEPTH, MAX_FEATURES, MAX_FOREST_NODES, MAX_MEMBERS,
    MAX_NODES_PER_MEMBER,
};
use crate::foundation::numerical::random::{CappedDrawError, RandomGenerator};
use crate::foundation::numerical::{Vector, Vector64};

/// Crate-private fit diagnostics. Not part of the public API in this slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FitReport {
    pub charged_work: u64,
    pub row_visits: u64,
    pub work_budget: u64,
    pub members: usize,
    pub nodes: usize,
    pub leaves: usize,
}

/// Raw draw consumption for the D6 tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DrawCounters {
    pub logical: u64,
    pub raw: u64,
}

/// Trainer output before the public model wrapper is constructed.
#[derive(Debug)]
pub(super) struct TrainOutput<T> {
    pub members: Vec<T>,
    pub feature_dimension: usize,
    pub retained_bytes: usize,
    pub report: FitReport,
    #[allow(dead_code)]
    pub draw: DrawCounters,
}

/// One feature row readable at a requested width.
pub(super) trait FeatureRow<T: Copy> {
    fn width(&self) -> usize;
    fn feature(&self, index: usize) -> T;
}

impl FeatureRow<f32> for Vector {
    fn width(&self) -> usize {
        self.len()
    }
    fn feature(&self, index: usize) -> f32 {
        self.as_slice()[index]
    }
}

impl FeatureRow<f64> for Vector64 {
    fn width(&self) -> usize {
        self.len()
    }
    fn feature(&self, index: usize) -> f64 {
        self.as_slice()[index]
    }
}

/// Width-local arithmetic and exact-scoring profile.
pub(super) trait Profile:
    Copy + PartialOrd + PartialEq + fmt::Debug + Default + 'static
{
    type Node: Clone + fmt::Debug;
    type Tree;
    type Scratch;
    const PARAMS: ProfileParams;
    const TARGET_LIMIT_LOG2: i32;

    fn zero() -> Self;
    fn from_usize(value: usize) -> Self;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div(self, rhs: Self) -> Self;
    fn abs(self) -> Self;
    fn is_finite(self) -> bool;
    fn bits(self) -> u64;
    fn next_down(self) -> Self;
    fn from_grid(index: u64, precision: u32) -> Self;
    fn new_scratch() -> Self::Scratch;
    fn exact_reset(scratch: &mut Self::Scratch);
    fn exact_add_left(scratch: &mut Self::Scratch, value: Self);
    fn exact_add_right(scratch: &mut Self::Scratch, value: Self);
    fn exact_score(scratch: &mut Self::Scratch, n_left: usize, n_right: usize) -> Option<u64>;
    fn unit_bit_len(self) -> u32;
    fn within_target_limit(self) -> bool;
    fn make_split(feature: usize, threshold: Self, left: usize, right: usize) -> Self::Node;
    fn make_leaf(value: Self) -> Self::Node;
    fn finish_tree(dimension: usize, nodes: Vec<Self::Node>) -> Self::Tree;
    type WideScratch;
    fn new_wide_scratch() -> Self::WideScratch;
    fn wide_reset(scratch: &mut Self::WideScratch);
    fn wide_add_left(scratch: &mut Self::WideScratch, value: Self);
    fn wide_add_right(scratch: &mut Self::WideScratch, value: Self);
    fn wide_score(
        scratch: &mut Self::WideScratch,
        n_left: usize,
        n_right: usize,
    ) -> exact::ScoreOutcome;
    const WIDE_SCORE_CHARGE: u64;
}

impl Profile for f32 {
    type Node = DecisionTreeNode;
    type Tree = DecisionTree;
    type Scratch = exact::Scratch32;
    const PARAMS: ProfileParams = ProfileParams {
        e: 149,
        precision: 24,
        frac_bits: 23,
        bits: 32,
    };
    const TARGET_LIMIT_LOG2: i32 = 40;

    fn zero() -> Self {
        0.0
    }
    fn from_usize(value: usize) -> Self {
        value as f32
    }
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    fn abs(self) -> Self {
        f32::abs(self)
    }
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    fn bits(self) -> u64 {
        self.to_bits() as u64
    }
    fn next_down(self) -> Self {
        if self.is_nan() || self == f32::NEG_INFINITY {
            return self;
        }
        if self == 0.0 {
            return -f32::from_bits(1);
        }
        let bits = self.to_bits();
        if self > 0.0 {
            f32::from_bits(bits - 1)
        } else {
            f32::from_bits(bits + 1)
        }
    }
    fn from_grid(index: u64, precision: u32) -> Self {
        (index as f32) * 2f32.powi(-(precision as i32))
    }
    fn new_scratch() -> Self::Scratch {
        exact::Scratch32::new()
    }
    fn exact_reset(scratch: &mut Self::Scratch) {
        scratch.reset();
    }
    fn exact_add_left(scratch: &mut Self::Scratch, value: Self) {
        exact::add_left32(scratch, value);
    }
    fn exact_add_right(scratch: &mut Self::Scratch, value: Self) {
        exact::add_right32(scratch, value);
    }
    fn exact_score(scratch: &mut Self::Scratch, n_left: usize, n_right: usize) -> Option<u64> {
        exact::score32(scratch, n_left, n_right)
    }
    fn unit_bit_len(self) -> u32 {
        exact::unit_bit_len_f32(self)
    }
    fn within_target_limit(self) -> bool {
        self.abs() <= 2f32.powi(Self::TARGET_LIMIT_LOG2)
    }
    fn make_split(feature: usize, threshold: Self, left: usize, right: usize) -> Self::Node {
        DecisionTreeNode::Split {
            feature_index: feature,
            threshold,
            left,
            right,
        }
    }
    fn make_leaf(value: Self) -> Self::Node {
        DecisionTreeNode::Leaf { value }
    }
    fn finish_tree(dimension: usize, nodes: Vec<Self::Node>) -> Self::Tree {
        DecisionTree::from_validated_parts(dimension, nodes)
    }
    type WideScratch = exact::Scratch32Wide;
    fn new_wide_scratch() -> Self::WideScratch {
        exact::Scratch32Wide::new()
    }
    fn wide_reset(scratch: &mut Self::WideScratch) {
        scratch.reset();
    }
    fn wide_add_left(scratch: &mut Self::WideScratch, value: Self) {
        exact::add_left32(scratch, value);
    }
    fn wide_add_right(scratch: &mut Self::WideScratch, value: Self) {
        exact::add_right32(scratch, value);
    }
    fn wide_score(
        scratch: &mut Self::WideScratch,
        n_left: usize,
        n_right: usize,
    ) -> exact::ScoreOutcome {
        exact::score_wide32(scratch, n_left, n_right)
    }
    const WIDE_SCORE_CHARGE: u64 = 495;
}

impl Profile for f64 {
    type Node = DecisionTreeNode64;
    type Tree = DecisionTree64;
    type Scratch = exact::Scratch64;
    const PARAMS: ProfileParams = ProfileParams {
        e: 1074,
        precision: 53,
        frac_bits: 52,
        bits: 64,
    };
    const TARGET_LIMIT_LOG2: i32 = 400;

    fn zero() -> Self {
        0.0
    }
    fn from_usize(value: usize) -> Self {
        value as f64
    }
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
    fn next_down(self) -> Self {
        if self.is_nan() || self == f64::NEG_INFINITY {
            return self;
        }
        if self == 0.0 {
            return -f64::from_bits(1);
        }
        let bits = self.to_bits();
        if self > 0.0 {
            f64::from_bits(bits - 1)
        } else {
            f64::from_bits(bits + 1)
        }
    }
    fn from_grid(index: u64, precision: u32) -> Self {
        (index as f64) * 2f64.powi(-(precision as i32))
    }
    fn new_scratch() -> Self::Scratch {
        exact::Scratch64::new()
    }
    fn exact_reset(scratch: &mut Self::Scratch) {
        scratch.reset();
    }
    fn exact_add_left(scratch: &mut Self::Scratch, value: Self) {
        exact::add_left64(scratch, value);
    }
    fn exact_add_right(scratch: &mut Self::Scratch, value: Self) {
        exact::add_right64(scratch, value);
    }
    fn exact_score(scratch: &mut Self::Scratch, n_left: usize, n_right: usize) -> Option<u64> {
        exact::score64(scratch, n_left, n_right)
    }
    fn unit_bit_len(self) -> u32 {
        exact::unit_bit_len_f64(self)
    }
    fn within_target_limit(self) -> bool {
        self.abs() <= 2f64.powi(Self::TARGET_LIMIT_LOG2)
    }
    fn make_split(feature: usize, threshold: Self, left: usize, right: usize) -> Self::Node {
        DecisionTreeNode64::Split {
            feature_index: feature,
            threshold,
            left,
            right,
        }
    }
    fn make_leaf(value: Self) -> Self::Node {
        DecisionTreeNode64::Leaf { value }
    }
    fn finish_tree(dimension: usize, nodes: Vec<Self::Node>) -> Self::Tree {
        DecisionTree64::from_validated_parts(dimension, nodes)
    }
    type WideScratch = exact::Scratch64Wide;
    fn new_wide_scratch() -> Self::WideScratch {
        exact::Scratch64Wide::new()
    }
    fn wide_reset(scratch: &mut Self::WideScratch) {
        scratch.reset();
    }
    fn wide_add_left(scratch: &mut Self::WideScratch, value: Self) {
        exact::add_left64(scratch, value);
    }
    fn wide_add_right(scratch: &mut Self::WideScratch, value: Self) {
        exact::add_right64(scratch, value);
    }
    fn wide_score(
        scratch: &mut Self::WideScratch,
        n_left: usize,
        n_right: usize,
    ) -> exact::ScoreOutcome {
        exact::score_wide64(scratch, n_left, n_right)
    }
    const WIDE_SCORE_CHARGE: u64 = 4_786;
}

#[derive(Clone, Copy)]
struct NodeTask {
    start: usize,
    end: usize,
    depth: usize,
    parent: usize,
    side: u8,
    path: u64,
}

const NO_PARENT: usize = usize::MAX;
const SIDE_LEFT: u8 = 0;
const SIDE_RIGHT: u8 = 1;
const ROOT_PATH: u64 = 1;

enum BuiltNode<V> {
    Split {
        feature: usize,
        threshold: V,
        left: usize,
        right: usize,
    },
    Leaf {
        value: V,
    },
}

fn connect_parent<V>(nodes: &mut [BuiltNode<V>], task: NodeTask, child: usize) {
    if task.parent == NO_PARENT {
        return;
    }
    match &mut nodes[task.parent] {
        BuiltNode::Split { left, right, .. } => {
            if task.side == SIDE_LEFT {
                *left = child;
            } else {
                *right = child;
            }
        }
        BuiltNode::Leaf { .. } => unreachable!("a leaf cannot own a child"),
    }
}

struct DrawState<'a> {
    base_seed: u64,
    fold_id: u16,
    max_logical: u64,
    max_raw: u64,
    logical_used: u64,
    raw_used: u64,
    node_seed: u64,
    generator: Option<RandomGenerator>,
    script: Option<&'a mut VecDeque<u64>>,
}

impl<'a> DrawState<'a> {
    fn new(spec: &ExtraTreesSpec, script: Option<&'a mut VecDeque<u64>>) -> Self {
        Self {
            base_seed: spec.seed,
            fold_id: spec.fold_id,
            max_logical: spec.limits.max_logical_draws,
            max_raw: spec.limits.max_raw_attempts,
            logical_used: 0,
            raw_used: 0,
            node_seed: 0,
            generator: None,
            script,
        }
    }

    fn begin_node(&mut self, member: usize, path: u64) {
        self.node_seed = derive_node_seed(self.base_seed, self.fold_id, member as u64, path);
        self.generator = None;
    }

    fn draw(&mut self, bound: u64, member: usize, path: u64) -> Result<u64, ExtraTreesFitError> {
        if self.logical_used >= self.max_logical {
            return Err(ExtraTreesFitError::LogicalDrawBudgetExhausted { member, path });
        }
        self.logical_used += 1;

        if let Some(script) = self.script.as_deref_mut() {
            let value = script
                .pop_front()
                .ok_or(ExtraTreesFitError::RawDrawBudgetExhausted { member, path })?;
            debug_assert!(value < bound, "scripted draw must be in range");
            self.raw_used += 1;
            return Ok(value % bound);
        }

        let remaining = self.max_raw.saturating_sub(self.raw_used);
        if remaining == 0 {
            return Err(ExtraTreesFitError::RawDrawBudgetExhausted { member, path });
        }
        let allowed = remaining.min(32) as u32;
        let generator = match self.generator {
            Some(ref mut generator) => generator,
            None => {
                self.generator = Some(RandomGenerator::from_seed(self.node_seed));
                self.generator.as_mut().expect("just inserted")
            }
        };
        let upper = NonZeroU64::new(bound).expect("draw bounds are non-zero");
        match generator.draw_u64_below_capped(upper, allowed) {
            Ok(draw) => {
                self.raw_used += u64::from(draw.attempts);
                Ok(draw.index)
            }
            Err(CappedDrawError::RejectionCapExceeded) => {
                Err(ExtraTreesFitError::DrawRejectionCapExceeded { member, path })
            }
            Err(CappedDrawError::AttemptsUnavailable) => {
                Err(ExtraTreesFitError::RawDrawBudgetExhausted { member, path })
            }
        }
    }
}

fn derive_node_seed(base_seed: u64, fold_id: u16, member: u64, path: u64) -> u64 {
    let packed = ((fold_id as u64) << 41) | (member << 33) | path;
    let mut z = base_seed ^ 0x4554_2d52_4547_0001 ^ packed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn charge(
    report: &mut FitReport,
    amount: u64,
    member: usize,
    path: u64,
) -> Result<(), ExtraTreesFitError> {
    let charged = report
        .charged_work
        .checked_add(amount)
        .ok_or(ExtraTreesFitError::SizeOverflow)?;
    if charged > report.work_budget {
        return Err(ExtraTreesFitError::FitBudgetExhausted {
            member,
            path,
            required: amount,
            remaining: report.work_budget - report.charged_work,
        });
    }
    report.charged_work = charged;
    Ok(())
}

fn push_fallible<T>(vector: &mut Vec<T>, value: T) -> Result<(), ExtraTreesFitError> {
    vector
        .try_reserve(1)
        .map_err(|_| ExtraTreesFitError::AllocationFailed)?;
    vector.push(value);
    Ok(())
}

fn zeroed_vec<T: Clone>(length: usize, value: T) -> Result<Vec<T>, ExtraTreesFitError> {
    #[cfg(test)]
    if FAIL_NEXT_ALLOC.with(|flag| flag.replace(false)) {
        return Err(ExtraTreesFitError::AllocationFailed);
    }
    let mut vector = Vec::new();
    vector
        .try_reserve_exact(length)
        .map_err(|_| ExtraTreesFitError::AllocationFailed)?;
    vector.resize(length, value);
    Ok(vector)
}

fn score_charge(w_k: u32) -> u64 {
    let w_n = u64::from(w_k) + 1;
    let w_a = 2 * w_n;
    42 * u64::from(w_k) + w_n + 4 * w_n * w_n + 8 * w_a + 4
}

fn threshold_for<P: Profile>(lo: P, hi: P, draw: u64) -> P {
    if draw == 0 {
        return lo;
    }
    let u = P::from_grid(draw, P::PARAMS.precision);
    let one_minus = P::from_usize(1).sub(u);
    let span = hi.sub(lo);
    let candidate = if lo >= P::zero() {
        hi.sub(one_minus.mul(span))
    } else if hi <= P::zero() {
        lo.add(u.mul(span))
    } else {
        lo.mul(one_minus).add(hi.mul(u))
    };
    let candidate = if candidate < lo {
        lo
    } else if candidate >= hi {
        hi.next_down()
    } else {
        candidate
    };
    if candidate == P::zero() {
        P::zero()
    } else {
        candidate
    }
}

fn leaf_value_unflagged<P: Profile>(targets: &[P], rows: &[usize]) -> P {
    let first = targets[rows[0]];
    let mut identical = true;
    let mut sum = P::zero();
    let mut comp = P::zero();
    for &row in rows {
        let label = targets[row];
        if label.bits() != first.bits() {
            identical = false;
        }
        let total = sum.add(label);
        if sum.abs() >= label.abs() {
            comp = comp.add(sum.sub(total).add(label));
        } else {
            comp = comp.add(label.sub(total).add(sum));
        }
        sum = total;
    }
    if identical {
        first
    } else {
        finish_reduce::<P>(sum, comp, rows.len())
    }
}

fn finish_reduce<P: Profile>(sum: P, comp: P, count: usize) -> P {
    let corrected = sum.add(comp);
    if corrected == P::zero() {
        P::zero()
    } else {
        corrected.div(P::from_usize(count))
    }
}

fn validate_input<P: Profile, R: FeatureRow<P>>(
    features: &[R],
    targets: &[P],
    spec: &ExtraTreesSpec,
) -> Result<usize, ExtraTreesFitError> {
    if features.len() != targets.len() {
        return Err(ExtraTreesFitError::DataLengthMismatch {
            features: features.len(),
            targets: targets.len(),
        });
    }
    if features.is_empty() {
        return Err(ExtraTreesFitError::EmptyTrainingRows);
    }
    let dimension = features[0].width();
    if dimension == 0 {
        return Err(ExtraTreesFitError::ZeroFeatures);
    }
    for (row, feature_row) in features.iter().enumerate() {
        if feature_row.width() != dimension {
            return Err(ExtraTreesFitError::RaggedFeatures {
                row,
                expected: dimension,
                actual: feature_row.width(),
            });
        }
    }

    // Row count is a caller budget (H7 dispatches by total rows); the feature
    // and structural ceilings below remain hard.
    if spec.limits.max_features > MAX_FEATURES {
        return Err(ExtraTreesFitError::InvalidConfig {
            field: "limits.max_features",
        });
    }
    if spec.limits.max_members > MAX_MEMBERS {
        return Err(ExtraTreesFitError::InvalidConfig {
            field: "limits.max_members",
        });
    }
    if spec.limits.max_depth > MAX_DEPTH {
        return Err(ExtraTreesFitError::InvalidConfig {
            field: "limits.max_depth",
        });
    }
    if spec.limits.max_nodes_per_member > MAX_NODES_PER_MEMBER {
        return Err(ExtraTreesFitError::InvalidConfig {
            field: "limits.max_nodes_per_member",
        });
    }
    if spec.limits.max_forest_nodes > MAX_FOREST_NODES {
        return Err(ExtraTreesFitError::InvalidConfig {
            field: "limits.max_forest_nodes",
        });
    }
    // Work, logical-draw, raw-attempt, and retained-byte limits are caller
    // budgets, not above-default configuration rejections; each is enforced at
    // its own runtime phase (see DRAW/charge/retention checks below).

    if dimension > MAX_FEATURES {
        return Err(ExtraTreesFitError::FeatureLimitExceeded {
            features: dimension,
            limit: MAX_FEATURES,
        });
    }
    if features.len() > spec.limits.max_rows {
        return Err(ExtraTreesFitError::RowLimitExceeded {
            rows: features.len(),
            limit: spec.limits.max_rows,
        });
    }
    if dimension > spec.limits.max_features {
        return Err(ExtraTreesFitError::FeatureLimitExceeded {
            features: dimension,
            limit: spec.limits.max_features,
        });
    }
    if spec.members == 0 || spec.members > MAX_MEMBERS || spec.members > spec.limits.max_members {
        return Err(ExtraTreesFitError::InvalidConfig { field: "members" });
    }
    if spec.features_per_split == 0 || spec.features_per_split > dimension {
        return Err(ExtraTreesFitError::InvalidConfig {
            field: "features_per_split",
        });
    }
    if spec.max_depth > MAX_DEPTH || spec.max_depth > spec.limits.max_depth {
        return Err(ExtraTreesFitError::InvalidConfig { field: "max_depth" });
    }
    if spec.min_leaf_rows == 0 {
        return Err(ExtraTreesFitError::InvalidConfig {
            field: "min_leaf_rows",
        });
    }

    Ok(dimension)
}

pub(super) fn retained_bytes(node_count: usize, members: usize, node_size: usize) -> Option<usize> {
    let descriptors = members.checked_mul(3 * std::mem::size_of::<usize>())?;
    node_count.checked_mul(node_size)?.checked_add(descriptors)
}

pub(super) fn train<P: Profile, R: FeatureRow<P>>(
    features: &[R],
    targets: &[P],
    spec: &ExtraTreesSpec,
) -> Result<TrainOutput<P::Tree>, ExtraTreesFitError> {
    train_with_script(features, targets, spec, None)
}

#[cfg(test)]
pub(super) fn train_scripted<P: Profile, R: FeatureRow<P>>(
    features: &[R],
    targets: &[P],
    spec: &ExtraTreesSpec,
    script: &mut VecDeque<u64>,
) -> Result<TrainOutput<P::Tree>, ExtraTreesFitError> {
    train_with_script(features, targets, spec, Some(script))
}

trait ExactScorer<P: Profile> {
    type Scratch;
    fn new_scratch() -> Self::Scratch;
    fn reset(scratch: &mut Self::Scratch);
    fn add_left(scratch: &mut Self::Scratch, value: P);
    fn add_right(scratch: &mut Self::Scratch, value: P);
    fn score(scratch: &mut Self::Scratch, n_left: usize, n_right: usize) -> exact::ScoreOutcome;
    fn score_charge(w_k: u32) -> u64;
}

struct Legacy<P: Profile>(std::marker::PhantomData<P>);
impl<P: Profile> ExactScorer<P> for Legacy<P> {
    type Scratch = P::Scratch;
    fn new_scratch() -> Self::Scratch {
        P::new_scratch()
    }
    fn reset(scratch: &mut Self::Scratch) {
        P::exact_reset(scratch);
    }
    fn add_left(scratch: &mut Self::Scratch, value: P) {
        P::exact_add_left(scratch, value);
    }
    fn add_right(scratch: &mut Self::Scratch, value: P) {
        P::exact_add_right(scratch, value);
    }
    fn score(scratch: &mut Self::Scratch, n_left: usize, n_right: usize) -> exact::ScoreOutcome {
        match P::exact_score(scratch, n_left, n_right) {
            Some(bits) => exact::ScoreOutcome::Value(bits),
            None => exact::ScoreOutcome::Omit,
        }
    }
    fn score_charge(w_k: u32) -> u64 {
        score_charge(w_k)
    }
}

struct Wide<P: Profile>(std::marker::PhantomData<P>);
impl<P: Profile> ExactScorer<P> for Wide<P> {
    type Scratch = P::WideScratch;
    fn new_scratch() -> Self::Scratch {
        P::new_wide_scratch()
    }
    fn reset(scratch: &mut Self::Scratch) {
        P::wide_reset(scratch);
    }
    fn add_left(scratch: &mut Self::Scratch, value: P) {
        P::wide_add_left(scratch, value);
    }
    fn add_right(scratch: &mut Self::Scratch, value: P) {
        P::wide_add_right(scratch, value);
    }
    fn score(scratch: &mut Self::Scratch, n_left: usize, n_right: usize) -> exact::ScoreOutcome {
        P::wide_score(scratch, n_left, n_right)
    }
    fn score_charge(_w_k: u32) -> u64 {
        P::WIDE_SCORE_CHARGE
    }
}

// Test-only observation of the scorer-selection point. Thread-local so
// concurrently running tests cannot cross-contaminate the count. Production
// builds never compile this.
#[cfg(test)]
thread_local! {
    static SELECTOR_OBSERVATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn reset_selector_observations() {
    SELECTOR_OBSERVATIONS.with(|count| count.set(0));
}

#[cfg(test)]
fn selector_observations() -> usize {
    SELECTOR_OBSERVATIONS.with(std::cell::Cell::get)
}

// Test-only per-call allocation fault injection for the buffer reservations that
// precede the admission charge and the value/envelope scan.
#[cfg(test)]
thread_local! {
    static FAIL_NEXT_ALLOC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn train_with_script<P: Profile, R: FeatureRow<P>>(
    features: &[R],
    targets: &[P],
    spec: &ExtraTreesSpec,
    script: Option<&mut VecDeque<u64>>,
) -> Result<TrainOutput<P::Tree>, ExtraTreesFitError> {
    let dimension = validate_input::<P, R>(features, targets, spec)?;
    #[cfg(test)]
    SELECTOR_OBSERVATIONS.with(|count| count.set(count.get() + 1));
    if features.len() <= DEFAULT_MAX_ROWS {
        train_validated::<P, R, Legacy<P>>(features, targets, spec, script, dimension)
    } else {
        train_validated::<P, R, Wide<P>>(features, targets, spec, script, dimension)
    }
}

fn train_validated<P: Profile, R: FeatureRow<P>, S: ExactScorer<P>>(
    features: &[R],
    targets: &[P],
    spec: &ExtraTreesSpec,
    script: Option<&mut VecDeque<u64>>,
    dimension: usize,
) -> Result<TrainOutput<P::Tree>, ExtraTreesFitError> {
    let row_count = features.len();
    let mut report = FitReport {
        charged_work: 0,
        row_visits: 0,
        work_budget: spec.limits.max_work,
        members: spec.members,
        nodes: 0,
        leaves: 0,
    };
    let mut draw = DrawState::new(spec, script);
    let mut members = Vec::new();
    members
        .try_reserve_exact(spec.members)
        .map_err(|_| ExtraTreesFitError::AllocationFailed)?;
    let mut rows = zeroed_vec(row_count, 0usize)?;
    let mut scratch = zeroed_vec(row_count, 0usize)?;
    let mut lo = zeroed_vec(dimension, P::zero())?;
    let mut hi = zeroed_vec(dimension, P::zero())?;
    let mut varying = Vec::new();
    varying
        .try_reserve_exact(dimension)
        .map_err(|_| ExtraTreesFitError::AllocationFailed)?;
    let mut pool = Vec::new();
    pool.try_reserve_exact(dimension)
        .map_err(|_| ExtraTreesFitError::AllocationFailed)?;
    let mut selected = Vec::new();
    selected
        .try_reserve_exact(spec.features_per_split.min(dimension))
        .map_err(|_| ExtraTreesFitError::AllocationFailed)?;
    let mut total_nodes = 0usize;
    let mut exact_scratch = S::new_scratch();

    // One charged value/envelope admission pass per fit, before any member
    // draws or tree work. The root label magnitude is reused by every member's
    // root target pass.
    charge(&mut report, row_count as u64, 0, ROOT_PATH)?;
    report.row_visits += row_count as u64;
    let mut root_max_unit_bits = 0u32;
    for (row, feature_row) in features.iter().enumerate() {
        for feature in 0..dimension {
            if !feature_row.feature(feature).is_finite() {
                return Err(ExtraTreesFitError::NonFiniteTrainingValue { row });
            }
        }
        let label = targets[row];
        if !label.is_finite() {
            return Err(ExtraTreesFitError::NonFiniteTrainingValue { row });
        }
        if !label.within_target_limit() {
            return Err(ExtraTreesFitError::TargetEnvelopeExceeded { row });
        }
        root_max_unit_bits = root_max_unit_bits.max(label.unit_bit_len());
    }

    for member in 0..spec.members {
        for (index, slot) in rows.iter_mut().enumerate() {
            *slot = index;
        }

        let mut nodes: Vec<BuiltNode<P>> = Vec::new();
        let mut pending: Vec<NodeTask> = Vec::new();
        push_fallible(
            &mut pending,
            NodeTask {
                start: 0,
                end: row_count,
                depth: 0,
                parent: NO_PARENT,
                side: SIDE_LEFT,
                path: ROOT_PATH,
            },
        )?;
        let mut member_leaves = 0usize;

        while let Some(task) = pending.pop() {
            let node_index = nodes.len();
            if node_index >= spec.limits.max_nodes_per_member {
                return Err(ExtraTreesFitError::NodeLimitExceeded {
                    member,
                    nodes: node_index + 1,
                    limit: spec.limits.max_nodes_per_member,
                });
            }
            let count = task.end - task.start;
            let node_rows = &rows[task.start..task.end];

            if task.depth >= spec.max_depth || count < 2 * spec.min_leaf_rows {
                charge(&mut report, count as u64 + 1, member, task.path)?;
                report.row_visits += count as u64;
                let value = leaf_value_unflagged::<P>(targets, node_rows);
                push_fallible(&mut nodes, BuiltNode::Leaf { value })?;
                member_leaves += 1;
                connect_parent(&mut nodes, task, node_index);
                continue;
            }

            charge(&mut report, count as u64, member, task.path)?;
            report.row_visits += count as u64;
            let first_bits = targets[node_rows[0]].bits();
            let mut pure = true;
            let root_units_known = task.parent == NO_PARENT;
            let mut max_unit_bits = if root_units_known {
                root_max_unit_bits
            } else {
                0
            };
            for &row in node_rows {
                let label = targets[row];
                if label.bits() != first_bits {
                    pure = false;
                }
                if !root_units_known {
                    max_unit_bits = max_unit_bits.max(label.unit_bit_len());
                }
            }
            let count_bits = usize::BITS - count.leading_zeros();
            let w_k = (max_unit_bits + count_bits + 1).div_ceil(64).max(1);

            if pure {
                charge(&mut report, count as u64 + 1, member, task.path)?;
                let value = targets[node_rows[0]];
                push_fallible(&mut nodes, BuiltNode::Leaf { value })?;
                member_leaves += 1;
                connect_parent(&mut nodes, task, node_index);
                continue;
            }

            charge(
                &mut report,
                (count as u64) * (dimension as u64),
                member,
                task.path,
            )?;
            report.row_visits += count as u64;
            varying.clear();
            for feature in 0..dimension {
                let first = features[node_rows[0]].feature(feature);
                let mut min = first;
                let mut max = first;
                for &row in node_rows.iter().skip(1) {
                    let value = features[row].feature(feature);
                    if value < min {
                        min = value;
                    }
                    if value > max {
                        max = value;
                    }
                }
                if min == P::zero() {
                    min = P::zero();
                }
                if max == P::zero() {
                    max = P::zero();
                }
                lo[feature] = min;
                hi[feature] = max;
                if min < max {
                    varying.push(feature);
                }
            }

            if varying.is_empty() {
                charge(&mut report, count as u64 + 1, member, task.path)?;
                report.row_visits += count as u64;
                let value = finish_reduce_node::<P>(targets, node_rows);
                push_fallible(&mut nodes, BuiltNode::Leaf { value })?;
                member_leaves += 1;
                connect_parent(&mut nodes, task, node_index);
                continue;
            }

            let population = varying.len();
            let select_count = spec.features_per_split.min(population);
            pool.clear();
            pool.extend_from_slice(&varying);
            draw.begin_node(member, task.path);
            selected.clear();
            for index in 0..select_count {
                let remaining = population - index;
                let chosen = if remaining == 1 {
                    index
                } else {
                    index + draw.draw(remaining as u64, member, task.path)? as usize
                };
                pool.swap(index, chosen);
                selected.push(pool[index]);
            }

            let candidate_score_charge = S::score_charge(w_k);
            let scan_charge = (count as u64) * (1 + 4 * u64::from(w_k));
            let mut best: Option<(u64, usize, P)> = None;
            for &feature in &selected {
                let draw_index = draw.draw(1u64 << P::PARAMS.precision, member, task.path)?;
                let threshold = threshold_for::<P>(lo[feature], hi[feature], draw_index);

                charge(&mut report, scan_charge, member, task.path)?;
                report.row_visits += count as u64;
                S::reset(&mut exact_scratch);
                let mut left_count = 0usize;
                for &row in node_rows {
                    let label = targets[row];
                    if features[row].feature(feature) <= threshold {
                        left_count += 1;
                        S::add_left(&mut exact_scratch, label);
                    } else {
                        S::add_right(&mut exact_scratch, label);
                    }
                }
                let right_count = count - left_count;
                if left_count < spec.min_leaf_rows || right_count < spec.min_leaf_rows {
                    continue;
                }

                charge(&mut report, candidate_score_charge, member, task.path)?;
                match S::score(&mut exact_scratch, left_count, right_count) {
                    exact::ScoreOutcome::Value(score) => {
                        if score > 0
                            && best.as_ref().is_none_or(|(current, current_feature, _)| {
                                score > *current
                                    || (score == *current && feature < *current_feature)
                            })
                        {
                            best = Some((score, feature, threshold));
                        }
                    }
                    exact::ScoreOutcome::Omit => {}
                    exact::ScoreOutcome::Range => {
                        return Err(ExtraTreesFitError::ExactScoreRangeExceeded {
                            member,
                            path: task.path,
                        });
                    }
                    exact::ScoreOutcome::Scratch => {
                        return Err(ExtraTreesFitError::ExactScratchOverflow {
                            member,
                            path: task.path,
                        });
                    }
                    exact::ScoreOutcome::Divisor => {
                        return Err(ExtraTreesFitError::ExactDivisorOverflow {
                            member,
                            path: task.path,
                        });
                    }
                }
            }

            if let Some((_, feature, threshold)) = best {
                charge(&mut report, 3 * count as u64, member, task.path)?;
                report.row_visits += 2 * count as u64;
                let split = support::stable_partition(
                    &mut rows[task.start..task.end],
                    &mut scratch[..count],
                    |row| features[row].feature(feature) <= threshold,
                );
                let mid = task.start + split;
                charge(&mut report, 1, member, task.path)?;
                push_fallible(
                    &mut nodes,
                    BuiltNode::Split {
                        feature,
                        threshold,
                        left: NO_PARENT,
                        right: NO_PARENT,
                    },
                )?;
                connect_parent(&mut nodes, task, node_index);
                push_fallible(
                    &mut pending,
                    NodeTask {
                        start: mid,
                        end: task.end,
                        depth: task.depth + 1,
                        parent: node_index,
                        side: SIDE_RIGHT,
                        path: task.path * 2 + 1,
                    },
                )?;
                push_fallible(
                    &mut pending,
                    NodeTask {
                        start: task.start,
                        end: mid,
                        depth: task.depth + 1,
                        parent: node_index,
                        side: SIDE_LEFT,
                        path: task.path * 2,
                    },
                )?;
            } else {
                charge(&mut report, count as u64 + 1, member, task.path)?;
                report.row_visits += count as u64;
                let value = finish_reduce_node::<P>(targets, node_rows);
                push_fallible(&mut nodes, BuiltNode::Leaf { value })?;
                member_leaves += 1;
                connect_parent(&mut nodes, task, node_index);
            }
        }

        total_nodes += nodes.len();
        if total_nodes > spec.limits.max_forest_nodes {
            return Err(ExtraTreesFitError::ForestNodeLimitExceeded {
                nodes: total_nodes,
                limit: spec.limits.max_forest_nodes,
            });
        }
        let mut converted = Vec::new();
        converted
            .try_reserve_exact(nodes.len())
            .map_err(|_| ExtraTreesFitError::AllocationFailed)?;
        for node in nodes {
            converted.push(match node {
                BuiltNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => P::make_split(feature, threshold, left, right),
                BuiltNode::Leaf { value } => P::make_leaf(value),
            });
        }
        let tree = P::finish_tree(dimension, converted);
        members.push(tree);
        report.leaves += member_leaves;
    }

    report.nodes = total_nodes;
    let retained = retained_bytes(total_nodes, spec.members, std::mem::size_of::<P::Node>())
        .ok_or(ExtraTreesFitError::SizeOverflow)?;
    if retained > spec.limits.max_retained_bytes {
        return Err(ExtraTreesFitError::RetainedBytesExceeded {
            requested: retained,
            limit: spec.limits.max_retained_bytes,
        });
    }

    Ok(TrainOutput {
        members,
        feature_dimension: dimension,
        retained_bytes: retained,
        report,
        draw: DrawCounters {
            logical: draw.logical_used,
            raw: draw.raw_used,
        },
    })
}

fn finish_reduce_node<P: Profile>(targets: &[P], rows: &[usize]) -> P {
    let mut sum = P::zero();
    let mut comp = P::zero();
    for &row in rows {
        let label = targets[row];
        let total = sum.add(label);
        if sum.abs() >= label.abs() {
            comp = comp.add(sum.sub(total).add(label));
        } else {
            comp = comp.add(label.sub(total).add(sum));
        }
        sum = total;
    }
    finish_reduce::<P>(sum, comp, rows.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::numerical::Vector;

    fn rows_x(values: &[f32]) -> Vec<Vector> {
        values
            .iter()
            .map(|value| Vector::from_slice(&[*value]))
            .collect()
    }

    fn four_row() -> (Vec<Vector>, [f32; 4]) {
        (rows_x(&[0.0, 1.0, 2.0, 3.0]), [0.0, 0.0, 4.0, 4.0])
    }

    #[test]
    fn wide_score_charge_is_fixed() {
        assert_eq!(<f32 as Profile>::WIDE_SCORE_CHARGE, 495);
        assert_eq!(<f64 as Profile>::WIDE_SCORE_CHARGE, 4_786);
    }

    #[test]
    fn et_legacy_charge_wk4() {
        assert_eq!(super::score_charge(4), 357);
    }

    #[test]
    fn et_legacy_charge_wk24() {
        assert_eq!(super::score_charge(24), 3_937);
    }

    #[test]
    fn et_shape_precedes_row_cap() {
        let ragged = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[0.0, 1.0])];
        let targets = vec![0.0_f32, 1.0];
        let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
        spec.limits.max_rows = 1;
        assert!(matches!(
            validate_input::<f32, Vector>(&ragged, &targets, &spec),
            Err(ExtraTreesFitError::RaggedFeatures {
                row: 1,
                expected: 1,
                actual: 2,
            })
        ));

        // Matching widths reach the caller row cap instead.
        let uniform = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])];
        assert!(matches!(
            validate_input::<f32, Vector>(&uniform, &targets, &spec),
            Err(ExtraTreesFitError::RowLimitExceeded { rows: 2, limit: 1 })
        ));
    }

    static RANGE_SCORER_CALLS: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    struct RangeScorer;
    impl ExactScorer<f32> for RangeScorer {
        type Scratch = ();
        fn new_scratch() {}
        fn reset(_: &mut ()) {}
        fn add_left(_: &mut (), _: f32) {}
        fn add_right(_: &mut (), _: f32) {}
        fn score(_: &mut (), _: usize, _: usize) -> exact::ScoreOutcome {
            RANGE_SCORER_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            exact::ScoreOutcome::Range
        }
        fn score_charge(_: u32) -> u64 {
            1
        }
    }

    #[test]
    fn et_admission_scan_precedes_member_score() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0x132, 0);
        spec.limits.max_work = u64::MAX;
        let dimension = validate_input::<f32, _>(&features, &targets, &spec).unwrap();

        let mut bad = targets;
        bad[0] = f32::NAN;
        RANGE_SCORER_CALLS.store(0, std::sync::atomic::Ordering::SeqCst);
        let error =
            train_validated::<f32, Vector, RangeScorer>(&features, &bad, &spec, None, dimension)
                .unwrap_err();
        assert!(
            matches!(error, ExtraTreesFitError::NonFiniteTrainingValue { row: 0 }),
            "got {error:?}"
        );
        assert_eq!(
            RANGE_SCORER_CALLS.load(std::sync::atomic::Ordering::SeqCst),
            0
        );

        RANGE_SCORER_CALLS.store(0, std::sync::atomic::Ordering::SeqCst);
        let error = train_validated::<f32, Vector, RangeScorer>(
            &features, &targets, &spec, None, dimension,
        )
        .unwrap_err();
        assert!(
            matches!(error, ExtraTreesFitError::ExactScoreRangeExceeded { .. }),
            "got {error:?}"
        );
        assert!(RANGE_SCORER_CALLS.load(std::sync::atomic::Ordering::SeqCst) > 0);
    }

    #[test]
    fn et_option_c_catchall() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0x132, 0);
        spec.limits.max_work = u64::MAX;
        let dimension = validate_input::<f32, _>(&features, &targets, &spec).unwrap();
        let original = train_validated::<f32, Vector, RangeScorer>(
            &features, &targets, &spec, None, dimension,
        )
        .unwrap_err();
        let (member, path) = match &original {
            ExtraTreesFitError::ExactScoreRangeExceeded { member, path } => (*member, *path),
            other => panic!("expected ExactScoreRangeExceeded, got {other:?}"),
        };

        // Downstream consumer of the non-exhaustive public error: an explicit arm
        // plus the required `other => Err(other)` catch-all.
        fn downstream(error: ExtraTreesFitError) -> Result<(), ExtraTreesFitError> {
            match error {
                ExtraTreesFitError::FeatureLimitExceeded { features, limit } => {
                    Err(ExtraTreesFitError::FeatureLimitExceeded { features, limit })
                }
                other => Err(other),
            }
        }

        let propagated = downstream(original).unwrap_err();
        match propagated {
            ExtraTreesFitError::ExactScoreRangeExceeded {
                member: propagated_member,
                path: propagated_path,
            } => {
                assert_eq!(propagated_member, member);
                assert_eq!(propagated_path, path);
            }
            other => panic!("catch-all returned {other:?}"),
        }
    }

    #[test]
    fn et_zero_budget_precedence() {
        let (features, targets) = four_row();

        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 0;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        assert!(matches!(
            error,
            ExtraTreesFitError::FitBudgetExhausted { .. }
        ));

        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_logical_draws = 0;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        assert!(matches!(
            error,
            ExtraTreesFitError::LogicalDrawBudgetExhausted { .. }
        ));

        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_raw_attempts = 0;
        let mut script = VecDeque::new();
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        assert!(matches!(
            error,
            ExtraTreesFitError::RawDrawBudgetExhausted { .. }
        ));

        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_retained_bytes = 0;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        assert!(matches!(
            error,
            ExtraTreesFitError::RetainedBytesExceeded { .. }
        ));
    }

    #[test]
    fn wide_fit_path_predicts() {
        let (features, targets) = four_row();
        let spec = ExtraTreesSpec::new(1, 1, 1, 1, 0x132, 0);
        let dimension = validate_input::<f32, _>(&features, &targets, &spec).unwrap();
        let out = train_validated::<f32, _, Wide<f32>>(&features, &targets, &spec, None, dimension)
            .expect("forced-wide fit");
        assert_eq!(out.members.len(), 1);
    }

    #[test]
    fn forced_wide_four_row_582() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 582;
        let dimension = validate_input::<f32, _>(&features, &targets, &spec).unwrap();
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let out = train_validated::<f32, _, Wide<f32>>(
            &features,
            &targets,
            &spec,
            Some(&mut script),
            dimension,
        )
        .expect("forced-wide 582 fits");
        assert_eq!(out.report.charged_work, 582);

        let mut script = VecDeque::from(vec![1u64 << 23]);
        spec.limits.max_work = 349;
        let error = train_validated::<f32, _, Wide<f32>>(
            &features,
            &targets,
            &spec,
            Some(&mut script),
            dimension,
        )
        .unwrap_err();
        assert_eq!(
            error,
            ExtraTreesFitError::FitBudgetExhausted {
                member: 0,
                path: 1,
                required: 495,
                remaining: 285,
            }
        );
    }

    #[test]
    fn et_selector_no_extra_pass() {
        let (features, targets) = four_row();
        let mut legacy_spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        legacy_spec.limits.max_work = 349;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let legacy =
            train_scripted::<f32, Vector>(&features, &targets, &legacy_spec, &mut script).unwrap();
        assert_eq!(legacy.report.charged_work, 349);
        assert_eq!(legacy.report.row_visits, 28);

        let mut wide_spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        wide_spec.limits.max_work = 582;
        let dimension = validate_input::<f32, _>(&features, &targets, &wide_spec).unwrap();
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let wide = train_validated::<f32, _, Wide<f32>>(
            &features,
            &targets,
            &wide_spec,
            Some(&mut script),
            dimension,
        )
        .unwrap();
        assert_eq!(wide.report.charged_work, 582);
        assert_eq!(
            wide.report.row_visits, 28,
            "selector adds no scan; only the score charge differs"
        );
    }

    #[test]
    fn four_row_ledger_is_349_with_28_row_visits() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 349;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let output =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap();
        assert_eq!(output.draw, DrawCounters { logical: 1, raw: 1 });
        let model = super::super::ExtraTrees {
            members: output.members,
            feature_dimension: output.feature_dimension,
            retained_bytes: output.retained_bytes,
            retained_limit: spec.limits.max_retained_bytes,
            max_predictions: spec.max_predictions,
            report: output.report,
        };
        assert_eq!(model.report().charged_work, 349);
        assert_eq!(model.report().row_visits, 28);
        assert_eq!(model.members().len(), 1);
        let tree = &model.members()[0];
        assert_eq!(tree.predict(&Vector::from_slice(&[0.0])).unwrap(), 0.0);
        assert_eq!(tree.predict(&Vector::from_slice(&[3.0])).unwrap(), 4.0);
        let split = tree.nodes().first().unwrap();
        assert!(matches!(
            split,
            DecisionTreeNode::Split {
                feature_index: 0,
                threshold,
                ..
            } if threshold.to_bits() == 1.5f32.to_bits()
        ));
    }

    #[test]
    fn budget_11_fails_at_the_extrema_preflight() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 11;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        assert_eq!(
            error,
            ExtraTreesFitError::FitBudgetExhausted {
                member: 0,
                path: 1,
                required: 4,
                remaining: 3,
            }
        );
        assert_eq!(script.len(), 1, "extrema fails before the threshold draw");
    }

    #[test]
    fn budget_63_fails_at_the_scan_preflight() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 63;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        assert_eq!(
            error,
            ExtraTreesFitError::FitBudgetExhausted {
                member: 0,
                path: 1,
                required: 52,
                remaining: 51,
            }
        );
        assert!(
            script.is_empty(),
            "the threshold draw is consumed before the scan charge"
        );
    }

    #[test]
    fn budget_64_fails_at_the_score_preflight_after_64_charged_units() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 64;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        // Admission/target/extrema (12) + scan (52) = 64 charged units; the
        // failed score preflight adds zero and requires the full 262.
        assert_eq!(
            error,
            ExtraTreesFitError::FitBudgetExhausted {
                member: 0,
                path: 1,
                required: 262,
                remaining: 0,
            }
        );
        assert!(
            script.is_empty(),
            "the threshold draw is consumed before the score charge"
        );
    }

    #[test]
    fn budget_348_fails_at_the_right_leaf_finalization() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 348;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        assert_eq!(
            error,
            ExtraTreesFitError::FitBudgetExhausted {
                member: 0,
                path: 3,
                required: 3,
                remaining: 2,
            }
        );
    }

    #[test]
    fn retry_at_349_reproduces_the_fitted_bits() {
        let (features, targets) = four_row();
        let mut exact = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        exact.limits.max_work = 349;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let first =
            train_scripted::<f32, Vector>(&features, &targets, &exact, &mut script).unwrap();
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let second =
            train_scripted::<f32, Vector>(&features, &targets, &exact, &mut script).unwrap();
        assert_eq!(first.members, second.members);
        assert_eq!(first.report, second.report);
        assert_eq!(first.draw, second.draw);
    }

    #[test]
    fn admission_is_charged_once_for_multiple_members() {
        let (features, targets) = four_row();
        let mut exact = ExtraTreesSpec::new(2, 1, 2, 1, 0, 0);
        exact.limits.max_work = 694;
        let mut script = VecDeque::from(vec![1u64 << 23, 1u64 << 23]);
        let output =
            train_scripted::<f32, Vector>(&features, &targets, &exact, &mut script).unwrap();
        assert_eq!(output.report.charged_work, 694);
        assert_eq!(output.report.row_visits, 52);
        assert_eq!(output.draw, DrawCounters { logical: 2, raw: 2 });
        assert_eq!(output.members.len(), 2);

        let mut short = exact;
        short.limits.max_work = 693;
        let mut script = VecDeque::from(vec![1u64 << 23, 1u64 << 23]);
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &short, &mut script).unwrap_err();
        assert_eq!(
            error,
            ExtraTreesFitError::FitBudgetExhausted {
                member: 1,
                path: 3,
                required: 3,
                remaining: 2,
            }
        );
    }

    #[test]
    fn envelope_predecessor_ledgers_match_4w() {
        let features = rows_x(&[0.0, 1.0]);
        let envelope = 2f32.powi(40);
        let predecessor = f32::from_bits(envelope.to_bits() - 1);
        let targets = [envelope, predecessor];
        let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
        spec.limits.max_work = 408;
        let mut script = VecDeque::from(vec![0]);
        let output =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap();
        assert_eq!(output.report.charged_work, 408);
        assert_eq!(output.report.row_visits, 14);
        assert_eq!(
            output.members[0]
                .predict(&Vector::from_slice(&[0.0]))
                .unwrap()
                .to_bits(),
            envelope.to_bits()
        );
        assert_eq!(
            output.members[0]
                .predict(&Vector::from_slice(&[1.0]))
                .unwrap()
                .to_bits(),
            predecessor.to_bits()
        );

        let features64 = vec![Vector64::from_slice(&[0.0]), Vector64::from_slice(&[1.0])];
        let envelope64 = 2f64.powi(400);
        let predecessor64 = f64::from_bits(envelope64.to_bits() - 1);
        let targets64 = [envelope64, predecessor64];
        let mut spec64 = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
        spec64.limits.max_work = 4_148;
        let mut script64 = VecDeque::from(vec![0]);
        let output64 =
            train_scripted::<f64, Vector64>(&features64, &targets64, &spec64, &mut script64)
                .unwrap();
        assert_eq!(output64.report.charged_work, 4_148);
        assert_eq!(output64.report.row_visits, 14);
        assert_eq!(
            output64.members[0]
                .predict(&Vector64::from_slice(&[0.0]))
                .unwrap()
                .to_bits(),
            envelope64.to_bits()
        );
        assert_eq!(
            output64.members[0]
                .predict(&Vector64::from_slice(&[1.0]))
                .unwrap()
                .to_bits(),
            predecessor64.to_bits()
        );
    }

    #[test]
    fn mixed_sign_cancellation_ledgers_match_4w() {
        let features = rows_x(&[0.0, 0.0, 1.0, 1.0]);
        let envelope = 2f32.powi(40);
        let targets = [envelope, -envelope, envelope, 0.0];
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 464;
        let mut script = VecDeque::from(vec![0]);
        let output =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap();
        assert_eq!(output.report.charged_work, 464);
        assert_eq!(output.report.row_visits, 36);
        assert_eq!(
            output.members[0]
                .predict(&Vector::from_slice(&[0.0]))
                .unwrap()
                .to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(
            output.members[0]
                .predict(&Vector::from_slice(&[1.0]))
                .unwrap()
                .to_bits(),
            (envelope / 2.0).to_bits()
        );

        let features64 = vec![
            Vector64::from_slice(&[0.0]),
            Vector64::from_slice(&[0.0]),
            Vector64::from_slice(&[1.0]),
            Vector64::from_slice(&[1.0]),
        ];
        let envelope64 = 2f64.powi(400);
        let targets64 = [envelope64, -envelope64, envelope64, 0.0];
        let mut spec64 = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec64.limits.max_work = 4_364;
        let mut script64 = VecDeque::from(vec![0]);
        let output64 =
            train_scripted::<f64, Vector64>(&features64, &targets64, &spec64, &mut script64)
                .unwrap();
        assert_eq!(output64.report.charged_work, 4_364);
        assert_eq!(output64.report.row_visits, 36);
        assert_eq!(
            output64.members[0]
                .predict(&Vector64::from_slice(&[0.0]))
                .unwrap()
                .to_bits(),
            0.0f64.to_bits()
        );
        assert_eq!(
            output64.members[0]
                .predict(&Vector64::from_slice(&[1.0]))
                .unwrap()
                .to_bits(),
            (envelope64 / 2.0).to_bits()
        );
    }

    #[test]
    fn f64_w1_aggregate_score_bound_is_76_against_96() {
        let l = 2u64;
        let f = 17u64;
        let fixture_trace = 1u64 + 5 + 17 + 17 + 17;
        let bound = 5 * l + (l * l + 5 * l) + 2 * f + (f + 1);
        assert_eq!(fixture_trace, 57);
        assert_eq!(bound, 76);
        assert_eq!(super::score_charge(1), 96);
        assert!(bound <= super::score_charge(1));
        assert_ne!(fixture_trace, bound);
    }

    #[test]
    fn depth_zero_leaf_preserves_negative_zero() {
        let features = rows_x(&[0.0, 0.0]);
        let targets = [-0.0f32, -0.0];
        let spec = ExtraTreesSpec::new(1, 1, 0, 1, 0, 0);
        let mut script = VecDeque::new();
        let output =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap();
        assert_eq!(output.report.charged_work, 5);
        assert_eq!(output.report.row_visits, 4);
        let prediction = output.members[0]
            .predict(&Vector::from_slice(&[0.0]))
            .unwrap();
        assert_eq!(prediction.to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn depth_zero_leaf_value_is_the_reduction() {
        let features = rows_x(&[0.0, 1.0, 2.0, 3.0]);
        let targets = [4.0f32, 4.0, 1.0, 3.0];
        let spec = ExtraTreesSpec::new(1, 1, 0, 1, 0, 0);
        let mut script = VecDeque::new();
        let output =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap();
        assert_eq!(output.report.charged_work, 9);
        assert_eq!(output.report.row_visits, 8);
        let prediction = output.members[0]
            .predict(&Vector::from_slice(&[0.0]))
            .unwrap();
        assert_eq!(prediction.to_bits(), 3.0f32.to_bits());
    }

    #[test]
    fn logical_draw_exhaustion_precedes_raw_exhaustion() {
        let features: Vec<Vector> = [[0.0f32, 0.0], [1.0, 1.0], [2.0, 0.0], [3.0, 1.0]]
            .iter()
            .map(|row| Vector::from_slice(row))
            .collect();
        let targets = [0.0f32, 1.0, 2.0, 3.0];
        let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
        spec.limits.max_logical_draws = 0;
        spec.limits.max_raw_attempts = 0;
        let mut script = VecDeque::new();
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        assert_eq!(
            error,
            ExtraTreesFitError::LogicalDrawBudgetExhausted { member: 0, path: 1 }
        );
    }

    #[test]
    fn preflight_failure_consumes_no_draws() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 0;
        let mut script = VecDeque::from(vec![1u64 << 23]);
        let error =
            train_scripted::<f32, Vector>(&features, &targets, &spec, &mut script).unwrap_err();
        assert!(matches!(
            error,
            ExtraTreesFitError::FitBudgetExhausted { required: 4, .. }
        ));
        assert_eq!(script.len(), 1, "no threshold draw may be consumed");
    }

    // Synthetic `FeatureRow` reporting width `MAX_FEATURES + 1` without holding
    // real feature values. The width check rejects before any feature value is
    // read, so this exercises the hard-feature precedence without a ~2 GiB set
    // of concrete `Vector` rows.
    #[derive(Clone, Copy)]
    struct WideFeatureRow;

    impl FeatureRow<f32> for WideFeatureRow {
        fn width(&self) -> usize {
            MAX_FEATURES + 1
        }
        fn feature(&self, _index: usize) -> f32 {
            0.0
        }
    }

    fn wide_synthetic_fixture() -> (Vec<WideFeatureRow>, Vec<f32>) {
        let rows = DEFAULT_MAX_ROWS + 1;
        (vec![WideFeatureRow; rows], vec![0.0f32; rows])
    }

    #[test]
    fn et_hard_feature_precedes_row_cap() {
        let (features, targets) = wide_synthetic_fixture();
        assert_eq!(features.len(), DEFAULT_MAX_ROWS + 1);
        let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
        // Row cap exceeded as well; the hard feature guard must win.
        spec.limits.max_rows = DEFAULT_MAX_ROWS;

        reset_selector_observations();
        let error = train::<f32, WideFeatureRow>(&features, &targets, &spec).unwrap_err();
        assert_eq!(
            error,
            ExtraTreesFitError::FeatureLimitExceeded {
                features: MAX_FEATURES + 1,
                limit: MAX_FEATURES,
            }
        );
        assert_eq!(
            selector_observations(),
            0,
            "hard feature rejection precedes scorer selection"
        );
    }

    #[test]
    fn et_hard_feature_alone_with_raised_rows() {
        let (features, targets) = wide_synthetic_fixture();
        assert_eq!(features.len(), DEFAULT_MAX_ROWS + 1);
        let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
        // Row count admitted; only the hard feature guard can reject.
        spec.limits.max_rows = DEFAULT_MAX_ROWS + 1;

        reset_selector_observations();
        let error = train::<f32, WideFeatureRow>(&features, &targets, &spec).unwrap_err();
        assert_eq!(
            error,
            ExtraTreesFitError::FeatureLimitExceeded {
                features: MAX_FEATURES + 1,
                limit: MAX_FEATURES,
            }
        );
        assert_eq!(
            selector_observations(),
            0,
            "hard feature rejection precedes scorer selection"
        );
    }

    #[test]
    fn et_label_envelope_c() {
        let (features, mut targets) = four_row();
        let limit = 2f32.powi(40);
        targets[0] = f32::from_bits(limit.to_bits() + 1);
        assert!(targets[0].is_finite());
        let spec = ExtraTreesSpec::new(1, 1, 1, 1, 0, 0);
        let error = train::<f32, Vector>(&features, &targets, &spec).unwrap_err();
        assert_eq!(error, ExtraTreesFitError::TargetEnvelopeExceeded { row: 0 });
    }

    #[test]
    fn et_admission_charge_precedes_nonfinite() {
        let (features, mut targets) = four_row();
        targets[0] = f32::NAN;
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 0;
        let error = train::<f32, Vector>(&features, &targets, &spec).unwrap_err();
        assert!(
            matches!(error, ExtraTreesFitError::FitBudgetExhausted { .. }),
            "got {error:?}"
        );
    }

    #[test]
    fn et_allocation_precedes_charge() {
        let (features, mut targets) = four_row();
        targets[0] = f32::NAN;
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = 0;
        FAIL_NEXT_ALLOC.with(|flag| flag.set(true));
        let error = train::<f32, Vector>(&features, &targets, &spec).unwrap_err();
        assert_eq!(error, ExtraTreesFitError::AllocationFailed);
    }

    #[test]
    fn et_divisor_overflow_seam() {
        let (features, targets) = four_row();
        let mut spec = ExtraTreesSpec::new(1, 1, 2, 1, 0, 0);
        spec.limits.max_work = u64::MAX;
        let dimension = validate_input::<f32, _>(&features, &targets, &spec).unwrap();
        exact::FORCE_DIVISOR_OVERFLOW.with(|flag| flag.set(true));
        let error =
            train_validated::<f32, _, Wide<f32>>(&features, &targets, &spec, None, dimension)
                .unwrap_err();
        assert!(
            matches!(error, ExtraTreesFitError::ExactDivisorOverflow { .. }),
            "got {error:?}"
        );
    }
}
