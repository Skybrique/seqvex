//! Private variable-curvature classifier tree construction (IP-10).
//!
//! The builder receives admitted statistics, scratch and a preflighted
//! structural workspace. It constructs one deterministic breadth-first tree
//! and returns only the built tree plus accounting/observation records.

use std::fmt;

use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};
use crate::models::trees::support;

use super::super::row::FeatureRow;
use super::super::scoring::CompensatedSum;
use super::super::shared::sort::{distinct_boundary, stable_sort_gather};
use super::super::shared::workspace::{ArenaNode, LeafRange, Task, TreeWorkspace};
use super::error::GradientBoostingClassifierError;
use super::numerics::ClassificationScalar;
use super::scoring;
use super::spec::GradientBoostingClassifierSpec;
use super::work::{self, ClassifierWorkLedger};

/// Mapping from a native classifier scalar to its persisted Decision Tree types.
pub(crate) trait ClassifierBuildScalar: ClassificationScalar {
    /// Built node type.
    type Node: Clone + fmt::Debug;
    /// Built tree type.
    type Tree;

    /// Constructs a split node.
    fn make_split(feature: usize, threshold: Self, left: usize, right: usize) -> Self::Node;
    /// Constructs a leaf node.
    fn make_leaf(delta: Self) -> Self::Node;
    /// Wraps validated nodes into the applicable tree type.
    fn make_tree(dimension: usize, nodes: Vec<Self::Node>) -> Self::Tree;
}

impl ClassifierBuildScalar for f64 {
    type Node = DecisionTreeNode64;
    type Tree = DecisionTree64;

    fn make_split(feature: usize, threshold: Self, left: usize, right: usize) -> Self::Node {
        DecisionTreeNode64::Split {
            feature_index: feature,
            threshold,
            left,
            right,
        }
    }

    fn make_leaf(delta: Self) -> Self::Node {
        DecisionTreeNode64::Leaf { value: delta }
    }

    fn make_tree(dimension: usize, nodes: Vec<Self::Node>) -> Self::Tree {
        DecisionTree64::from_validated_parts(dimension, nodes)
    }
}

impl ClassifierBuildScalar for f32 {
    type Node = DecisionTreeNode;
    type Tree = DecisionTree;

    fn make_split(feature: usize, threshold: Self, left: usize, right: usize) -> Self::Node {
        DecisionTreeNode::Split {
            feature_index: feature,
            threshold,
            left,
            right,
        }
    }

    fn make_leaf(delta: Self) -> Self::Node {
        DecisionTreeNode::Leaf { value: delta }
    }

    fn make_tree(dimension: usize, nodes: Vec<Self::Node>) -> Self::Tree {
        DecisionTree::from_validated_parts(dimension, nodes)
    }
}

/// Deterministic classifier tree build result.
pub(crate) struct BuiltClassifierTree<P: ClassifierBuildScalar> {
    pub(crate) tree: P::Tree,
    pub(crate) nodes: usize,
    // Diagnostic accounting consumed by cfg(test) fit reports and audit traces.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) leaf_count: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) actual_candidates: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) scheduled_candidates: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) scheduled_candidate_evaluations: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) actual_node_sort: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) scheduled_node_sort: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) actual_flatten_visits: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) scheduled_flatten_visits: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) winner: Option<(usize, P, P)>,
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ClassifierFeatureTrace<P> {
    pub(crate) feature: usize,
    pub(crate) sorted_values: Vec<P>,
    pub(crate) sorted_slots: Vec<usize>,
    pub(crate) actual_comparisons: u64,
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ClassifierCandidateTrace<P> {
    pub(crate) feature: usize,
    pub(crate) boundary: usize,
    pub(crate) threshold: P,
    pub(crate) left_count: usize,
    pub(crate) right_count: usize,
    pub(crate) left_gradient: P,
    pub(crate) left_curvature: P,
    pub(crate) right_gradient: P,
    pub(crate) right_curvature: P,
    pub(crate) structural_eligible: bool,
    pub(crate) curvature_eligible: bool,
    pub(crate) left_denominator: Option<P>,
    pub(crate) left_term: Option<P>,
    pub(crate) right_denominator: Option<P>,
    pub(crate) right_term: Option<P>,
    pub(crate) net_gain: Option<P>,
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ClassifierLeafTrace<P> {
    pub(crate) gradient: Option<P>,
    pub(crate) curvature: Option<P>,
    pub(crate) denominator: Option<P>,
    pub(crate) delta: Option<P>,
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ClassifierNodeTrace<P> {
    pub(crate) round: usize,
    pub(crate) node: usize,
    pub(crate) depth: usize,
    pub(crate) slots: Vec<usize>,
    pub(crate) rows: Vec<usize>,
    pub(crate) gradients: Vec<P>,
    pub(crate) curvatures: Vec<P>,
    pub(crate) parent_gradient: Option<P>,
    pub(crate) parent_curvature: Option<P>,
    pub(crate) parent_denominator: Option<P>,
    pub(crate) parent_term: Option<P>,
    pub(crate) features: Vec<ClassifierFeatureTrace<P>>,
    pub(crate) candidates: Vec<ClassifierCandidateTrace<P>>,
    pub(crate) leaf: Option<ClassifierLeafTrace<P>>,
    pub(crate) winner: Option<(usize, P, P)>,
    pub(crate) actual_candidates: u64,
    pub(crate) actual_sort_comparisons: u64,
    pub(crate) scheduled_node_sort: u64,
    pub(crate) scheduled_candidate_evaluations: u64,
    pub(crate) scheduled_candidate_charge: u64,
}

/// Classifier construction workspace wrapping the shared structural workspace.
pub(crate) struct ClassifierBuildWorkspace<P: ClassifierBuildScalar> {
    inner: TreeWorkspace<P>,
    #[cfg(test)]
    trace: Vec<ClassifierNodeTrace<P>>,
    #[cfg(test)]
    round: usize,
}

impl<P: ClassifierBuildScalar> ClassifierBuildWorkspace<P> {
    /// Wraps a caller-preflighted structural workspace without construction.
    pub(crate) fn from_workspace(inner: TreeWorkspace<P>) -> Self {
        Self {
            inner,
            #[cfg(test)]
            trace: Vec::new(),
            #[cfg(test)]
            round: 0,
        }
    }

    fn clear(&mut self) {
        self.inner.clear();
        #[cfg(test)]
        self.trace.clear();
    }

    /// Sets the cfg(test) round context for subsequent traces.
    #[cfg(test)]
    pub(crate) fn begin_round(&mut self, round: usize) {
        self.round = round;
        self.trace.clear();
    }

    /// Takes accumulated cfg(test) node traces.
    #[cfg(test)]
    pub(crate) fn take_trace(&mut self) -> Vec<ClassifierNodeTrace<P>> {
        std::mem::take(&mut self.trace)
    }

    /// Current leaf ranges in canonical slot order positions.
    pub(crate) fn leaves(&self) -> &[LeafRange<P>] {
        self.inner.leaves()
    }
}

#[derive(Debug, Clone, Copy)]
struct NodeWinner<P> {
    feature: usize,
    threshold: P,
    gain: P,
    boundary: usize,
}

struct NodeSearchOutcome<P> {
    winner: Option<NodeWinner<P>>,
    actual_candidates: u64,
    actual_node_sort: u64,
    scheduled_node_sort: u64,
    scheduled_candidate_evaluations: u64,
    scheduled_candidate_charge: u64,
}

#[allow(clippy::too_many_arguments)]
fn search_node<P: ClassifierBuildScalar, R: FeatureRow<P>>(
    features: &[R],
    eligible_slots: &[usize],
    gradients: &[P],
    curvatures: &[P],
    spec: &GradientBoostingClassifierSpec<P>,
    dimension: usize,
    task: Task,
    slot_order: &[usize],
    gather: &mut [(P, usize)],
    sort_scratch: &mut [(P, usize)],
    g_prefix: &mut [CompensatedSum<P>],
    g_suffix: &mut [CompensatedSum<P>],
    h_prefix: &mut [CompensatedSum<P>],
    h_suffix: &mut [CompensatedSum<P>],
    ledger: &mut ClassifierWorkLedger,
    #[cfg(test)] trace: &mut ClassifierNodeTrace<P>,
) -> Result<NodeSearchOutcome<P>, GradientBoostingClassifierError> {
    let count = task.end - task.start;
    let reserve = work::search_reserve_class(dimension, count)?;
    ledger.debit(reserve, "search")?;
    ledger.add_row_visits(count);

    let sort_charge = work::checked_sort_charge(count, "search reserve")?;
    let scheduled_node_sort = (dimension as u64).saturating_mul(sort_charge);
    let node_candidate_evaluations =
        (dimension as u64).saturating_mul(count.saturating_sub(1) as u64);
    let node_candidate_charge = node_candidate_evaluations.saturating_mul(work::CANDIDATE_CHARGE);
    #[cfg(test)]
    {
        trace.scheduled_node_sort = scheduled_node_sort;
        trace.scheduled_candidate_evaluations = node_candidate_evaluations;
        trace.scheduled_candidate_charge = node_candidate_charge;
    }

    let node_order = &slot_order[task.start..task.end];
    let mut parent_gradient_sum = CompensatedSum::new();
    let mut parent_curvature_sum = CompensatedSum::new();
    for &slot in node_order {
        parent_gradient_sum.add(gradients[slot]);
        parent_curvature_sum.add(curvatures[slot]);
    }
    let parent_gradient = parent_gradient_sum.finish();
    let parent_curvature = parent_curvature_sum.finish();
    #[cfg(test)]
    {
        trace.parent_gradient = Some(parent_gradient);
        trace.parent_curvature = Some(parent_curvature);
    }
    if !parent_gradient.is_finite() || !parent_curvature.is_finite() {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "parent statistics",
        });
    }
    let parent_denominator =
        scoring::validate_denominator(parent_curvature, spec.lambda, "parent gain denominator")?;
    #[cfg(test)]
    {
        trace.parent_denominator = Some(parent_denominator);
    }
    let parent_term =
        scoring::classification_gain_term(parent_gradient, parent_denominator, "parent gain term")?;
    #[cfg(test)]
    {
        trace.parent_term = Some(parent_term);
    }

    let mut actual_candidates = 0u64;
    let mut actual_node_sort = 0u64;
    let mut winner: Option<NodeWinner<P>> = None;

    for feature in 0..dimension {
        for (index, &slot) in node_order.iter().enumerate() {
            gather[index] = (features[eligible_slots[slot]].feature(feature), slot);
        }
        let comparisons = stable_sort_gather(&mut gather[..count], &mut sort_scratch[..count]);
        actual_node_sort = actual_node_sort.saturating_add(comparisons);
        #[cfg(test)]
        {
            trace.features.push(ClassifierFeatureTrace {
                feature,
                sorted_values: gather[..count].iter().map(|&(value, _)| value).collect(),
                sorted_slots: gather[..count].iter().map(|&(_, slot)| slot).collect(),
                actual_comparisons: comparisons,
            });
        }

        g_prefix[0] = CompensatedSum::new();
        for index in 0..count.saturating_sub(1) {
            let mut value = g_prefix[index];
            value.add(gradients[gather[index].1]);
            g_prefix[index + 1] = value;
        }
        h_prefix[0] = CompensatedSum::new();
        for index in 0..count.saturating_sub(1) {
            let mut value = h_prefix[index];
            value.add(curvatures[gather[index].1]);
            h_prefix[index + 1] = value;
        }
        let mut gradient_right = CompensatedSum::new();
        for index in (0..count).rev() {
            gradient_right.add(gradients[gather[index].1]);
            g_suffix[index] = gradient_right;
        }
        let mut curvature_right = CompensatedSum::new();
        for index in (0..count).rev() {
            curvature_right.add(curvatures[gather[index].1]);
            h_suffix[index] = curvature_right;
        }

        for boundary in 1..count {
            if !distinct_boundary(gather[boundary - 1].0, gather[boundary].0) {
                continue;
            }
            let left_count = boundary;
            let right_count = count - boundary;
            let threshold = gather[boundary - 1].0;
            let left_gradient = g_prefix[boundary].finish();
            let left_curvature = h_prefix[boundary].finish();
            let right_gradient = g_suffix[boundary].finish();
            let right_curvature = h_suffix[boundary].finish();

            let structural_eligible =
                work::candidate_eligible(left_count, right_count, spec.min_samples_leaf);
            let curvature_eligible = left_curvature >= spec.min_child_curvature
                && right_curvature >= spec.min_child_curvature;
            if !structural_eligible || !curvature_eligible {
                #[cfg(test)]
                trace.candidates.push(ClassifierCandidateTrace {
                    feature,
                    boundary,
                    threshold,
                    left_count,
                    right_count,
                    left_gradient,
                    left_curvature,
                    right_gradient,
                    right_curvature,
                    structural_eligible,
                    curvature_eligible,
                    left_denominator: None,
                    left_term: None,
                    right_denominator: None,
                    right_term: None,
                    net_gain: None,
                });
                continue;
            }

            actual_candidates = actual_candidates.saturating_add(1);
            let gain_result = scoring::split_gain_cached(
                left_gradient,
                left_curvature,
                right_gradient,
                right_curvature,
                spec.lambda,
                spec.gamma,
                parent_term,
            );
            match gain_result {
                Ok(split) => {
                    #[cfg(test)]
                    {
                        let left_denominator = scoring::validate_denominator(
                            left_curvature,
                            spec.lambda,
                            "left gain denominator",
                        )
                        .ok();
                        let right_denominator = scoring::validate_denominator(
                            right_curvature,
                            spec.lambda,
                            "right gain denominator",
                        )
                        .ok();
                        trace.candidates.push(ClassifierCandidateTrace {
                            feature,
                            boundary,
                            threshold,
                            left_count,
                            right_count,
                            left_gradient,
                            left_curvature,
                            right_gradient,
                            right_curvature,
                            structural_eligible,
                            curvature_eligible,
                            left_denominator,
                            left_term: Some(split.left_term),
                            right_denominator,
                            right_term: Some(split.right_term),
                            net_gain: Some(split.gain),
                        });
                    }
                    if split.gain.is_finite()
                        && split.gain > P::zero()
                        && winner
                            .as_ref()
                            .is_none_or(|current| split.gain > current.gain)
                    {
                        winner = Some(NodeWinner {
                            feature,
                            threshold,
                            gain: split.gain,
                            boundary,
                        });
                    }
                }
                Err(error) => {
                    #[cfg(test)]
                    {
                        trace.candidates.push(ClassifierCandidateTrace {
                            feature,
                            boundary,
                            threshold,
                            left_count,
                            right_count,
                            left_gradient,
                            left_curvature,
                            right_gradient,
                            right_curvature,
                            structural_eligible,
                            curvature_eligible,
                            left_denominator: None,
                            left_term: None,
                            right_denominator: None,
                            right_term: None,
                            net_gain: None,
                        });
                        trace.actual_candidates = actual_candidates;
                        trace.actual_sort_comparisons = actual_node_sort;
                        trace.winner =
                            winner.map(|found| (found.feature, found.threshold, found.gain));
                    }
                    return Err(error);
                }
            }
        }
    }

    #[cfg(test)]
    {
        trace.winner = winner.map(|winner| (winner.feature, winner.threshold, winner.gain));
        trace.actual_candidates = actual_candidates;
        trace.actual_sort_comparisons = actual_node_sort;
    }
    Ok(NodeSearchOutcome {
        winner,
        actual_candidates,
        actual_node_sort,
        scheduled_node_sort,
        scheduled_candidate_evaluations: node_candidate_evaluations,
        scheduled_candidate_charge: node_candidate_charge,
    })
}

#[allow(clippy::too_many_arguments)]
fn finalize_leaf<P: ClassifierBuildScalar>(
    arena: &mut [ArenaNode<P>],
    leaves: &mut Vec<LeafRange<P>>,
    node: usize,
    start: usize,
    end: usize,
    node_order: &[usize],
    gradients: &[P],
    curvatures: &[P],
    spec: &GradientBoostingClassifierSpec<P>,
    count: usize,
    ledger: &mut ClassifierWorkLedger,
    #[cfg(test)] trace: &mut ClassifierNodeTrace<P>,
) -> Result<P, GradientBoostingClassifierError> {
    #[cfg(test)]
    let mut leaf_trace = ClassifierLeafTrace {
        gradient: None,
        curvature: None,
        denominator: None,
        delta: None,
    };
    let charge = match work::leaf_charge_class(count) {
        Ok(charge) => charge,
        Err(error) => {
            #[cfg(test)]
            {
                trace.leaf = Some(leaf_trace);
            }
            return Err(error);
        }
    };
    match ledger.debit(charge, "leaf") {
        Ok(()) => {}
        Err(error) => {
            #[cfg(test)]
            {
                trace.leaf = Some(leaf_trace);
            }
            return Err(error);
        }
    }
    ledger.add_row_visits(count);

    let mut gradient_sum = CompensatedSum::new();
    let mut curvature_sum = CompensatedSum::new();
    for &slot in node_order {
        gradient_sum.add(gradients[slot]);
        curvature_sum.add(curvatures[slot]);
    }
    let gradient = gradient_sum.finish();
    let curvature = curvature_sum.finish();
    #[cfg(test)]
    {
        leaf_trace.gradient = Some(gradient);
        leaf_trace.curvature = Some(curvature);
    }
    if !gradient.is_finite() || !curvature.is_finite() {
        #[cfg(test)]
        {
            trace.leaf = Some(leaf_trace);
        }
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "leaf statistics",
        });
    }
    let denominator =
        match scoring::validate_denominator(curvature, spec.lambda, "leaf denominator") {
            Ok(denominator) => denominator,
            Err(error) => {
                #[cfg(test)]
                {
                    trace.leaf = Some(leaf_trace);
                }
                return Err(error);
            }
        };
    #[cfg(test)]
    {
        leaf_trace.denominator = Some(denominator);
    }
    let delta = match scoring::leaf_delta(
        gradient,
        denominator,
        spec.learning_rate,
        count,
        P::target_limit(),
    ) {
        Ok(delta) => delta,
        Err(error) => {
            #[cfg(test)]
            {
                trace.leaf = Some(leaf_trace);
            }
            return Err(error);
        }
    };
    #[cfg(test)]
    {
        leaf_trace.delta = Some(delta);
        trace.leaf = Some(leaf_trace);
    }
    arena[node] = ArenaNode::Leaf { delta };
    leaves.push(LeafRange { start, end, delta });
    Ok(delta)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_classifier_tree<P: ClassifierBuildScalar, R: FeatureRow<P>>(
    features: &[R],
    eligible_slots: &[usize],
    gradients: &[P],
    curvatures: &[P],
    spec: &GradientBoostingClassifierSpec<P>,
    slot_order: &mut [usize],
    partition_scratch: &mut [usize],
    gather: &mut [(P, usize)],
    sort_scratch: &mut [(P, usize)],
    g_prefix: &mut [CompensatedSum<P>],
    g_suffix: &mut [CompensatedSum<P>],
    h_prefix: &mut [CompensatedSum<P>],
    h_suffix: &mut [CompensatedSum<P>],
    workspace: &mut ClassifierBuildWorkspace<P>,
    ledger: &mut ClassifierWorkLedger,
) -> Result<BuiltClassifierTree<P>, GradientBoostingClassifierError> {
    workspace.clear();
    let rows = slot_order.len();
    let dimension = features.first().map_or(0, FeatureRow::width);

    workspace.inner.arena.push(ArenaNode::Placeholder);
    workspace.inner.queue.push(Task {
        node: 0,
        start: 0,
        end: rows,
        depth: 0,
    });

    let mut leaf_count = 1usize;
    let mut actual_candidates = 0u64;
    let mut scheduled_candidates = 0u64;
    let mut scheduled_candidate_evaluations = 0u64;
    let mut actual_node_sort = 0u64;
    let mut scheduled_node_sort = 0u64;
    let mut root_winner: Option<(usize, P, P)> = None;
    let mut head = 0usize;

    while head < workspace.inner.queue.len() {
        let task = workspace.inner.queue[head];
        head += 1;
        let count = task.end - task.start;
        let can_search = work::can_search(
            task.depth,
            leaf_count,
            count,
            spec.max_depth,
            spec.max_leaves,
            spec.min_samples_leaf,
        );

        #[cfg(test)]
        let mut node_trace = {
            let node_slots = &slot_order[task.start..task.end];
            ClassifierNodeTrace {
                round: workspace.round,
                node: task.node,
                depth: task.depth,
                slots: node_slots.to_vec(),
                rows: node_slots
                    .iter()
                    .map(|&slot| eligible_slots[slot])
                    .collect(),
                gradients: node_slots.iter().map(|&slot| gradients[slot]).collect(),
                curvatures: node_slots.iter().map(|&slot| curvatures[slot]).collect(),
                parent_gradient: None,
                parent_curvature: None,
                parent_denominator: None,
                parent_term: None,
                features: Vec::new(),
                candidates: Vec::new(),
                leaf: None,
                winner: None,
                actual_candidates: 0,
                actual_sort_comparisons: 0,
                scheduled_node_sort: 0,
                scheduled_candidate_evaluations: 0,
                scheduled_candidate_charge: 0,
            }
        };

        let mut winner: Option<NodeWinner<P>> = None;
        if can_search {
            #[cfg(test)]
            let outcome = search_node::<P, R>(
                features,
                eligible_slots,
                gradients,
                curvatures,
                spec,
                dimension,
                task,
                slot_order,
                gather,
                sort_scratch,
                g_prefix,
                g_suffix,
                h_prefix,
                h_suffix,
                ledger,
                &mut node_trace,
            );
            #[cfg(not(test))]
            let outcome = search_node::<P, R>(
                features,
                eligible_slots,
                gradients,
                curvatures,
                spec,
                dimension,
                task,
                slot_order,
                gather,
                sort_scratch,
                g_prefix,
                g_suffix,
                h_prefix,
                h_suffix,
                ledger,
            );
            match outcome {
                Ok(found) => {
                    actual_candidates = actual_candidates.saturating_add(found.actual_candidates);
                    actual_node_sort = actual_node_sort.saturating_add(found.actual_node_sort);
                    scheduled_node_sort =
                        scheduled_node_sort.saturating_add(found.scheduled_node_sort);
                    scheduled_candidate_evaluations = scheduled_candidate_evaluations
                        .saturating_add(found.scheduled_candidate_evaluations);
                    scheduled_candidates =
                        scheduled_candidates.saturating_add(found.scheduled_candidate_charge);
                    winner = found.winner;
                }
                Err(error) => {
                    #[cfg(test)]
                    workspace.trace.push(node_trace);
                    return Err(error);
                }
            }
        }

        if task.node == 0 {
            root_winner = winner.map(|found| (found.feature, found.threshold, found.gain));
        }

        if let Some(found) = winner {
            let charge = match work::checked_partition_charge(count) {
                Ok(charge) => charge,
                Err(error) => {
                    #[cfg(test)]
                    workspace.trace.push(node_trace);
                    return Err(error);
                }
            };
            match ledger.debit(charge, "partition") {
                Ok(()) => {}
                Err(error) => {
                    #[cfg(test)]
                    workspace.trace.push(node_trace);
                    return Err(error);
                }
            }
            ledger.add_row_visits(count.saturating_mul(2));
            let left_count = support::stable_partition(
                &mut slot_order[task.start..task.end],
                &mut partition_scratch[..count],
                |slot| features[eligible_slots[slot]].feature(found.feature) <= found.threshold,
            );
            if left_count != found.boundary || left_count == 0 || left_count == count {
                #[cfg(test)]
                workspace.trace.push(node_trace);
                return Err(GradientBoostingClassifierError::InvalidTopology);
            }
            let mid = task.start + left_count;

            let left_node = workspace.inner.arena.len();
            workspace.inner.arena.push(ArenaNode::Placeholder);
            let right_node = workspace.inner.arena.len();
            workspace.inner.arena.push(ArenaNode::Placeholder);
            workspace.inner.arena[task.node] = ArenaNode::Split {
                feature: found.feature,
                threshold: found.threshold,
                left: left_node,
                right: right_node,
            };
            leaf_count += 1;

            workspace.inner.queue.push(Task {
                node: left_node,
                start: task.start,
                end: mid,
                depth: task.depth + 1,
            });
            workspace.inner.queue.push(Task {
                node: right_node,
                start: mid,
                end: task.end,
                depth: task.depth + 1,
            });
            #[cfg(test)]
            workspace.trace.push(node_trace);
        } else {
            let node_order = &slot_order[task.start..task.end];
            #[cfg(test)]
            let leaf_result = finalize_leaf::<P>(
                &mut workspace.inner.arena,
                &mut workspace.inner.leaves,
                task.node,
                task.start,
                task.end,
                node_order,
                gradients,
                curvatures,
                spec,
                count,
                ledger,
                &mut node_trace,
            );
            #[cfg(not(test))]
            let leaf_result = finalize_leaf::<P>(
                &mut workspace.inner.arena,
                &mut workspace.inner.leaves,
                task.node,
                task.start,
                task.end,
                node_order,
                gradients,
                curvatures,
                spec,
                count,
                ledger,
            );
            match leaf_result {
                Ok(_) => {
                    #[cfg(test)]
                    workspace.trace.push(node_trace);
                }
                Err(error) => {
                    #[cfg(test)]
                    workspace.trace.push(node_trace);
                    return Err(error);
                }
            }
        }
    }

    let node_count = workspace.inner.arena.len();
    let flatten_charge = work::checked_flatten_charge(node_count)?;
    ledger.debit(flatten_charge, "flatten")?;

    let mut actual_flatten_visits = 0u64;
    let mut leaves_seen = 0usize;
    let mut deepest = 0usize;
    workspace.inner.visited.resize(node_count, false);
    workspace.inner.final_index.resize(node_count, 0usize);
    workspace.inner.stack.push((0usize, 0usize));
    while let Some((index, depth)) = workspace.inner.stack.pop() {
        if index >= node_count || workspace.inner.visited[index] {
            return Err(GradientBoostingClassifierError::InvalidTopology);
        }
        workspace.inner.visited[index] = true;
        actual_flatten_visits += 1;
        deepest = deepest.max(depth);
        workspace.inner.final_index[index] = workspace.inner.order.len();
        workspace.inner.order.push(index);
        match workspace.inner.arena[index] {
            ArenaNode::Leaf { delta } => {
                if !delta.is_finite() || delta.abs() > P::target_limit() {
                    return Err(GradientBoostingClassifierError::NumericOverflow {
                        phase: "leaf delta envelope",
                    });
                }
                leaves_seen += 1;
            }
            ArenaNode::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                if !threshold.is_finite()
                    || feature >= dimension
                    || left >= node_count
                    || right >= node_count
                {
                    return Err(GradientBoostingClassifierError::InvalidTopology);
                }
                workspace.inner.stack.push((right, depth + 1));
                workspace.inner.stack.push((left, depth + 1));
            }
            ArenaNode::Placeholder => return Err(GradientBoostingClassifierError::InvalidTopology),
        }
    }
    if workspace.inner.order.len() != node_count
        || leaves_seen > spec.max_leaves
        || deepest > spec.max_depth
    {
        return Err(GradientBoostingClassifierError::InvalidTopology);
    }

    let mut final_nodes = Vec::new();
    final_nodes
        .try_reserve_exact(node_count)
        .map_err(|_| GradientBoostingClassifierError::AllocationFailed)?;
    for &old in &workspace.inner.order {
        actual_flatten_visits += 1;
        final_nodes.push(match workspace.inner.arena[old] {
            ArenaNode::Leaf { delta } => P::make_leaf(delta),
            ArenaNode::Split {
                feature,
                threshold,
                left,
                right,
            } => P::make_split(
                feature,
                threshold,
                workspace.inner.final_index[left],
                workspace.inner.final_index[right],
            ),
            ArenaNode::Placeholder => return Err(GradientBoostingClassifierError::InvalidTopology),
        });
    }

    let tree = P::make_tree(dimension, final_nodes);
    if workspace.inner.leaves.len() != leaf_count {
        return Err(GradientBoostingClassifierError::InvalidTopology);
    }
    Ok(BuiltClassifierTree {
        tree,
        nodes: node_count,
        leaf_count,
        actual_candidates,
        scheduled_candidates,
        scheduled_candidate_evaluations,
        actual_node_sort,
        scheduled_node_sort,
        actual_flatten_visits,
        scheduled_flatten_visits: 2 * node_count as u64,
        winner: root_winner,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::numerical::{Vector, Vector64};
    use crate::models::trees::decision_tree::{DecisionTreeNode, DecisionTreeNode64};

    use super::super::error::GradientBoostingClassifierError as ErrKind;
    use super::super::numerics::evaluate_stable;
    use super::super::spec::{GradientBoostingClassifierSpec32, GradientBoostingClassifierSpec64};
    use super::super::work::{ClassifierWorkLedger, WorkDebitRecord};

    #[allow(clippy::too_many_arguments)]
    fn spec64(
        max_depth: usize,
        max_leaves: usize,
        min_samples_leaf: usize,
        min_child_curvature: f64,
        lambda: f64,
        gamma: f64,
        learning_rate: f64,
    ) -> GradientBoostingClassifierSpec64 {
        GradientBoostingClassifierSpec64::new(
            1,
            max_depth,
            max_leaves,
            min_samples_leaf,
            min_child_curvature,
            lambda,
            gamma,
            learning_rate,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn spec32(
        max_depth: usize,
        max_leaves: usize,
        min_samples_leaf: usize,
        min_child_curvature: f32,
        lambda: f32,
        gamma: f32,
        learning_rate: f32,
    ) -> GradientBoostingClassifierSpec32 {
        GradientBoostingClassifierSpec32::new(
            1,
            max_depth,
            max_leaves,
            min_samples_leaf,
            min_child_curvature,
            lambda,
            gamma,
            learning_rate,
        )
    }

    fn vectors64(column: &[f64]) -> Vec<Vector64> {
        column.iter().map(|&x| Vector64::from_slice(&[x])).collect()
    }

    fn vectors32(column: &[f32]) -> Vec<Vector> {
        column.iter().map(|&x| Vector::from_slice(&[x])).collect()
    }

    fn vectors64_two_columns(column0: &[f64], column1: &[f64]) -> Vec<Vector64> {
        column0
            .iter()
            .zip(column1.iter())
            .map(|(&a, &b)| Vector64::from_slice(&[a, b]))
            .collect()
    }

    struct Scratch<P: ClassifierBuildScalar> {
        slot_order: Vec<usize>,
        partition: Vec<usize>,
        gather: Vec<(P, usize)>,
        sort: Vec<(P, usize)>,
        g_prefix: Vec<CompensatedSum<P>>,
        g_suffix: Vec<CompensatedSum<P>>,
        h_prefix: Vec<CompensatedSum<P>>,
        h_suffix: Vec<CompensatedSum<P>>,
    }

    impl<P: ClassifierBuildScalar> Scratch<P> {
        fn new(rows: usize) -> Self {
            Self {
                slot_order: (0..rows).collect(),
                partition: vec![0usize; rows],
                gather: vec![(P::zero(), 0usize); rows],
                sort: vec![(P::zero(), 0usize); rows],
                g_prefix: (0..rows).map(|_| CompensatedSum::new()).collect(),
                g_suffix: (0..rows).map(|_| CompensatedSum::new()).collect(),
                h_prefix: (0..rows).map(|_| CompensatedSum::new()).collect(),
                h_suffix: (0..rows).map(|_| CompensatedSum::new()).collect(),
            }
        }

        fn reset_order(&mut self) {
            for (index, slot) in self.slot_order.iter_mut().enumerate() {
                *slot = index;
            }
        }
    }

    struct RunResult<P: ClassifierBuildScalar> {
        result: Result<BuiltClassifierTree<P>, GradientBoostingClassifierError>,
        trace: Vec<ClassifierNodeTrace<P>>,
        charged: u64,
        row_visits: u64,
        debit_trace: Vec<WorkDebitRecord>,
        leaves: Vec<(usize, usize, P)>,
        slot_order: Vec<usize>,
    }

    #[allow(clippy::too_many_arguments)]
    fn run_in_workspace<P: ClassifierBuildScalar, R: FeatureRow<P>>(
        features: &[R],
        eligible_slots: &[usize],
        gradients: &[P],
        curvatures: &[P],
        spec: &GradientBoostingClassifierSpec<P>,
        scratch: &mut Scratch<P>,
        workspace: &mut ClassifierBuildWorkspace<P>,
        ledger: &mut ClassifierWorkLedger,
    ) -> Result<BuiltClassifierTree<P>, GradientBoostingClassifierError> {
        build_classifier_tree(
            features,
            eligible_slots,
            gradients,
            curvatures,
            spec,
            &mut scratch.slot_order,
            &mut scratch.partition,
            &mut scratch.gather,
            &mut scratch.sort,
            &mut scratch.g_prefix,
            &mut scratch.g_suffix,
            &mut scratch.h_prefix,
            &mut scratch.h_suffix,
            workspace,
            ledger,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_build<P: ClassifierBuildScalar, R: FeatureRow<P>>(
        features: &[R],
        eligible_slots: &[usize],
        gradients: &[P],
        curvatures: &[P],
        spec: &GradientBoostingClassifierSpec<P>,
        budget: u64,
        round: usize,
    ) -> RunResult<P> {
        let rows = eligible_slots.len();
        let mut scratch = Scratch::new(rows);
        let inner = TreeWorkspace::<P>::new(spec.max_leaves).expect("workspace allocation");
        let mut workspace = ClassifierBuildWorkspace::from_workspace(inner);
        workspace.begin_round(round);
        let mut ledger = ClassifierWorkLedger::new(budget);
        let result = run_in_workspace(
            features,
            eligible_slots,
            gradients,
            curvatures,
            spec,
            &mut scratch,
            &mut workspace,
            &mut ledger,
        );
        let trace = workspace.take_trace();
        let leaves = workspace
            .leaves()
            .iter()
            .map(|leaf| (leaf.start, leaf.end, leaf.delta))
            .collect();
        let charged = ledger.charged();
        let row_visits = ledger.row_visits();
        let debit_trace = ledger.take_debit_trace();
        RunResult {
            result,
            trace,
            charged,
            row_visits,
            debit_trace,
            leaves,
            slot_order: scratch.slot_order.clone(),
        }
    }

    fn error_of<P: ClassifierBuildScalar>(
        result: Result<BuiltClassifierTree<P>, GradientBoostingClassifierError>,
    ) -> GradientBoostingClassifierError {
        result.err().expect("build should fail")
    }

    fn built_of<P: ClassifierBuildScalar>(
        result: Result<BuiltClassifierTree<P>, GradientBoostingClassifierError>,
    ) -> BuiltClassifierTree<P> {
        result.expect("build should succeed")
    }

    fn assert_numeric_overflow(error: GradientBoostingClassifierError, phase: &'static str) {
        match error {
            ErrKind::NumericOverflow { phase: actual } => assert_eq!(actual, phase),
            other => panic!("expected NumericOverflow({phase}), got {other:?}"),
        }
    }

    fn assert_unsafe_denominator(error: GradientBoostingClassifierError, phase: &'static str) {
        match error {
            ErrKind::UnsafeDenominator { phase: actual } => assert_eq!(actual, phase),
            other => panic!("expected UnsafeDenominator({phase}), got {other:?}"),
        }
    }

    fn assert_budget_error(
        error: GradientBoostingClassifierError,
        phase: &'static str,
        required: u64,
        remaining: u64,
    ) {
        match error {
            ErrKind::WorkBudgetExceeded {
                phase: actual_phase,
                required: actual_required,
                remaining: actual_remaining,
            } => {
                assert_eq!(actual_phase, phase);
                assert_eq!(actual_required, required);
                assert_eq!(actual_remaining, remaining);
            }
            other => panic!("expected WorkBudgetExceeded({phase}), got {other:?}"),
        }
    }

    fn assert_leaf_weight_underflow(error: GradientBoostingClassifierError, rows: usize) {
        match error {
            ErrKind::LeafWeightUnderflow { rows: actual } => assert_eq!(actual, rows),
            other => panic!("expected LeafWeightUnderflow({rows}), got {other:?}"),
        }
    }

    fn assert_shrinkage_underflow(error: GradientBoostingClassifierError, rows: usize) {
        match error {
            ErrKind::ShrinkageUnderflow { rows: actual } => assert_eq!(actual, rows),
            other => panic!("expected ShrinkageUnderflow({rows}), got {other:?}"),
        }
    }

    fn t01_fixture() -> (
        Vec<Vector64>,
        Vec<f64>,
        Vec<f64>,
        GradientBoostingClassifierSpec64,
    ) {
        (
            vectors64(&[0.0, 1.0, 2.0, 3.0]),
            vec![0.5, 0.5, -0.5, -0.5],
            vec![0.25, 0.25, 0.25, 0.25],
            spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5),
        )
    }

    #[test]
    fn t01_literal_one_round_fixture_matches_independent_values() {
        let (features, gradients, curvatures, spec) = t01_fixture();
        let run = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            u64::MAX,
            7,
        );
        let built = built_of(run.result);
        assert_eq!(built.nodes, 3);
        assert_eq!(built.leaf_count, 2);
        assert_eq!(built.winner, Some((0, 1.0, 2.0)));
        assert_eq!(built.actual_candidates, 3);
        assert_eq!(built.scheduled_candidate_evaluations, 3);
        assert_eq!(built.scheduled_candidates, 72);
        assert_eq!(built.actual_node_sort, 4);
        assert_eq!(built.scheduled_node_sort, 8);
        assert_eq!(built.actual_flatten_visits, 6);
        assert_eq!(built.scheduled_flatten_visits, 6);

        let nodes = built.tree.nodes();
        assert_eq!(nodes.len(), 3);
        match &nodes[0] {
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                assert_eq!(*feature_index, 0);
                assert_eq!(threshold.to_bits(), 1.0_f64.to_bits());
                assert_eq!((*left, *right), (1, 2));
            }
            other => panic!("expected root split, got {other:?}"),
        }
        match &nodes[1] {
            DecisionTreeNode64::Leaf { value } => {
                assert_eq!(value.to_bits(), (-1.0_f64).to_bits());
            }
            other => panic!("expected left leaf, got {other:?}"),
        }
        match &nodes[2] {
            DecisionTreeNode64::Leaf { value } => {
                assert_eq!(value.to_bits(), 1.0_f64.to_bits());
            }
            other => panic!("expected right leaf, got {other:?}"),
        }
        assert_eq!(run.charged, 158);
        assert_eq!(run.row_visits, 16);
        let phases: Vec<(&'static str, u64, u64, bool)> = run
            .debit_trace
            .iter()
            .map(|record| (record.phase, record.amount, record.remaining, record.failed))
            .collect();
        assert_eq!(
            phases,
            vec![
                ("search", 124, u64::MAX - 124, false),
                ("partition", 12, u64::MAX - 136, false),
                ("leaf", 8, u64::MAX - 144, false),
                ("leaf", 8, u64::MAX - 152, false),
                ("flatten", 6, u64::MAX - 158, false),
            ]
        );
        assert_eq!(run.leaves, vec![(0, 2, -1.0_f64), (2, 4, 1.0_f64)]);
        assert_eq!(run.slot_order, vec![0, 1, 2, 3]);
    }

    #[test]
    fn t02_literal_second_round_matches_profile_local_references() {
        let inv_e64 = 1.0_f64 / std::f64::consts::E;
        let a64 = 1.0_f64 / (1.0 + std::f64::consts::E);
        let b64 = std::f64::consts::E / (1.0 + std::f64::consts::E);
        let ab64 = a64 * b64;
        assert_eq!(std::f64::consts::E.to_bits(), 0x4005_bf0a_8b14_5769);
        assert_eq!(inv_e64.to_bits(), 0x3fd7_8b56_362c_ef38);
        assert_eq!(a64.to_bits(), 0x3fd1_3656_1454_ba86);
        assert_eq!(b64.to_bits(), 0x3fe7_64d4_f5d5_a2bd);
        assert_eq!(ab64.to_bits(), 0x3fc9_2a94_6fa3_4394);
        let features64 = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let gradients64 = vec![a64, a64, -a64, -a64];
        let curvatures64 = vec![ab64; 4];
        let spec = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let run64 = run_build(
            &features64,
            &[0, 1, 2, 3],
            &gradients64,
            &curvatures64,
            &spec,
            u64::MAX,
            0,
        );
        let built64 = built_of(run64.result);
        assert_eq!(built64.nodes, 3);
        assert_eq!(built64.leaf_count, 2);
        assert_eq!(built64.winner.map(|w| (w.0, w.1)), Some((0, 1.0)));
        let gain64 = built64.winner.map(|w| w.2).unwrap();
        assert_eq!(gain64.to_bits(), 0x3fe7_8b56_362c_ef37);
        let expected_gain64 = 2.0 * inv_e64;
        assert_eq!(expected_gain64.to_bits(), 0x3fe7_8b56_362c_ef38);
        assert_ne!(gain64.to_bits(), expected_gain64.to_bits());
        assert_eq!(gain64.to_bits().abs_diff(expected_gain64.to_bits()), 1);
        assert!((gain64 - expected_gain64).abs() <= 1.0e-12 * expected_gain64.abs());
        match &built64.tree.nodes()[0] {
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                assert_eq!(*feature_index, 0);
                assert_eq!(threshold.to_bits(), 0x3ff0_0000_0000_0000);
                assert_eq!((*left, *right), (1, 2));
            }
            other => panic!("expected root split, got {other:?}"),
        }
        let root64 = &run64.trace[0];
        assert_eq!(root64.parent_gradient.unwrap().to_bits(), 0x0);
        assert_eq!(
            root64.parent_curvature.unwrap().to_bits(),
            0x3fe9_2a94_6fa3_4394
        );
        assert_eq!(
            root64.parent_denominator.unwrap().to_bits(),
            0x3fe9_2a94_6fa3_4394
        );
        assert_eq!(root64.parent_term.unwrap().to_bits(), 0x0);
        assert_eq!(root64.candidates.len(), 3);
        let c0_64 = &root64.candidates[0];
        assert_eq!(c0_64.boundary, 1);
        assert_eq!(c0_64.threshold.to_bits(), 0x0);
        assert_eq!(c0_64.left_gradient.to_bits(), 0x3fd1_3656_1454_ba86);
        assert_eq!(c0_64.left_curvature.to_bits(), 0x3fc9_2a94_6fa3_4394);
        assert_eq!(
            c0_64.left_denominator.unwrap().to_bits(),
            0x3fc9_2a94_6fa3_4394
        );
        assert_eq!(c0_64.left_term.unwrap().to_bits(), 0x3fd7_8b56_362c_ef37);
        assert_eq!(c0_64.right_gradient.to_bits(), 0xbfd1_3656_1454_ba86);
        assert_eq!(c0_64.right_curvature.to_bits(), 0x3fe2_dfef_53ba_72af);
        assert_eq!(
            c0_64.right_denominator.unwrap().to_bits(),
            0x3fe2_dfef_53ba_72af
        );
        assert_eq!(c0_64.right_term.unwrap().to_bits(), 0x3fbf_6472_f2e6_9449);
        assert_eq!(c0_64.net_gain.unwrap().to_bits(), 0x3fcf_6472_f2e6_9449);
        let c1_64 = &root64.candidates[1];
        assert_eq!(c1_64.boundary, 2);
        assert_eq!(c1_64.threshold.to_bits(), 0x3ff0_0000_0000_0000);
        assert_eq!(c1_64.left_gradient.to_bits(), 0x3fe1_3656_1454_ba86);
        assert_eq!(c1_64.left_curvature.to_bits(), 0x3fd9_2a94_6fa3_4394);
        assert_eq!(
            c1_64.left_denominator.unwrap().to_bits(),
            0x3fd9_2a94_6fa3_4394
        );
        assert_eq!(c1_64.left_term.unwrap().to_bits(), 0x3fe7_8b56_362c_ef37);
        assert_eq!(c1_64.right_gradient.to_bits(), 0xbfe1_3656_1454_ba86);
        assert_eq!(c1_64.right_curvature.to_bits(), 0x3fd9_2a94_6fa3_4394);
        assert_eq!(
            c1_64.right_denominator.unwrap().to_bits(),
            0x3fd9_2a94_6fa3_4394
        );
        assert_eq!(c1_64.right_term.unwrap().to_bits(), 0x3fe7_8b56_362c_ef37);
        assert_eq!(c1_64.net_gain.unwrap().to_bits(), 0x3fe7_8b56_362c_ef37);
        let c2_64 = &root64.candidates[2];
        assert_eq!(c2_64.boundary, 3);
        assert_eq!(c2_64.threshold.to_bits(), 0x4000_0000_0000_0000);
        assert_eq!(c2_64.left_gradient.to_bits(), 0x3fd1_3656_1454_ba86);
        assert_eq!(c2_64.left_curvature.to_bits(), 0x3fe2_dfef_53ba_72af);
        assert_eq!(
            c2_64.left_denominator.unwrap().to_bits(),
            0x3fe2_dfef_53ba_72af
        );
        assert_eq!(c2_64.left_term.unwrap().to_bits(), 0x3fbf_6472_f2e6_9449);
        assert_eq!(c2_64.right_gradient.to_bits(), 0xbfd1_3656_1454_ba86);
        assert_eq!(c2_64.right_curvature.to_bits(), 0x3fc9_2a94_6fa3_4394);
        assert_eq!(
            c2_64.right_denominator.unwrap().to_bits(),
            0x3fc9_2a94_6fa3_4394
        );
        assert_eq!(c2_64.right_term.unwrap().to_bits(), 0x3fd7_8b56_362c_ef37);
        assert_eq!(c2_64.net_gain.unwrap().to_bits(), 0x3fcf_6472_f2e6_9449);
        let left_delta64 = match &built64.tree.nodes()[1] {
            DecisionTreeNode64::Leaf { value } => *value,
            other => panic!("expected leaf, got {other:?}"),
        };
        let right_delta64 = match &built64.tree.nodes()[2] {
            DecisionTreeNode64::Leaf { value } => *value,
            other => panic!("expected leaf, got {other:?}"),
        };
        assert_eq!(left_delta64.to_bits(), 0xbfe5_e2d5_8d8b_3bce);
        assert_eq!(right_delta64.to_bits(), 0x3fe5_e2d5_8d8b_3bce);
        let expected_delta64 = (1.0 + inv_e64) / 2.0;
        assert_eq!(expected_delta64.to_bits(), 0x3fe5_e2d5_8d8b_3bce);
        assert!(left_delta64 < 0.0 && right_delta64 > 0.0);
        assert!((left_delta64 + expected_delta64).abs() <= 1.0e-12 * expected_delta64);
        assert!((right_delta64 - expected_delta64).abs() <= 1.0e-12 * expected_delta64);

        let inv_e32 = 1.0_f32 / std::f32::consts::E;
        let a32 = 1.0_f32 / (1.0 + std::f32::consts::E);
        let b32 = std::f32::consts::E / (1.0 + std::f32::consts::E);
        let ab32 = a32 * b32;
        assert_eq!(std::f32::consts::E.to_bits(), 0x402d_f854);
        assert_eq!(inv_e32.to_bits(), 0x3ebc_5ab2);
        assert_eq!(a32.to_bits(), 0x3e89_b2b1);
        assert_eq!(b32.to_bits(), 0x3f3b_26a8);
        assert_eq!(ab32.to_bits(), 0x3e49_54a4);
        assert_ne!(ab32.to_bits(), 0x3e49_54a3);
        let features32 = vectors32(&[0.0, 1.0, 2.0, 3.0]);
        let gradients32 = vec![a32, a32, -a32, -a32];
        let curvatures32 = vec![ab32; 4];
        let spec32 = spec32(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let run32 = run_build(
            &features32,
            &[0, 1, 2, 3],
            &gradients32,
            &curvatures32,
            &spec32,
            u64::MAX,
            0,
        );
        let built32 = built_of(run32.result);
        assert_eq!(built32.nodes, 3);
        assert_eq!(built32.leaf_count, 2);
        assert_eq!(built32.winner.map(|w| (w.0, w.1)), Some((0, 1.0_f32)));
        let gain32 = built32.winner.map(|w| w.2).unwrap();
        assert_eq!(gain32.to_bits(), 0x3f3c_5ab2);
        let expected_gain32 = 2.0_f32 * inv_e32;
        assert_eq!(expected_gain32.to_bits(), 0x3f3c_5ab2);
        assert!((gain32 - expected_gain32).abs() <= 2.0e-6 * expected_gain32.abs().max(1.0));
        match &built32.tree.nodes()[0] {
            DecisionTreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                assert_eq!(*feature_index, 0);
                assert_eq!(threshold.to_bits(), 0x3f80_0000);
                assert_eq!((*left, *right), (1, 2));
            }
            other => panic!("expected root split, got {other:?}"),
        }
        let root32 = &run32.trace[0];
        assert_eq!(root32.parent_gradient.unwrap().to_bits(), 0x0);
        assert_eq!(root32.parent_curvature.unwrap().to_bits(), 0x3f49_54a4);
        assert_eq!(root32.parent_denominator.unwrap().to_bits(), 0x3f49_54a4);
        assert_eq!(root32.parent_term.unwrap().to_bits(), 0x0);
        assert_eq!(root32.candidates.len(), 3);
        let c0_32 = &root32.candidates[0];
        assert_eq!(c0_32.boundary, 1);
        assert_eq!(c0_32.left_gradient.to_bits(), 0x3e89_b2b1);
        assert_eq!(c0_32.left_curvature.to_bits(), 0x3e49_54a4);
        assert_eq!(c0_32.left_denominator.unwrap().to_bits(), 0x3e49_54a4);
        assert_eq!(c0_32.left_term.unwrap().to_bits(), 0x3ebc_5ab2);
        assert_eq!(c0_32.right_gradient.to_bits(), 0xbe89_b2b1);
        assert_eq!(c0_32.right_curvature.to_bits(), 0x3f16_ff7b);
        assert_eq!(c0_32.right_denominator.unwrap().to_bits(), 0x3f16_ff7b);
        assert_eq!(c0_32.right_term.unwrap().to_bits(), 0x3dfb_2399);
        assert_eq!(c0_32.net_gain.unwrap().to_bits(), 0x3e7b_2398);
        let c1_32 = &root32.candidates[1];
        assert_eq!(c1_32.boundary, 2);
        assert_eq!(c1_32.threshold.to_bits(), 0x3f80_0000);
        assert_eq!(c1_32.left_gradient.to_bits(), 0x3f09_b2b1);
        assert_eq!(c1_32.left_curvature.to_bits(), 0x3ec9_54a4);
        assert_eq!(c1_32.left_denominator.unwrap().to_bits(), 0x3ec9_54a4);
        assert_eq!(c1_32.left_term.unwrap().to_bits(), 0x3f3c_5ab2);
        assert_eq!(c1_32.right_gradient.to_bits(), 0xbf09_b2b1);
        assert_eq!(c1_32.right_curvature.to_bits(), 0x3ec9_54a4);
        assert_eq!(c1_32.right_denominator.unwrap().to_bits(), 0x3ec9_54a4);
        assert_eq!(c1_32.right_term.unwrap().to_bits(), 0x3f3c_5ab2);
        assert_eq!(c1_32.net_gain.unwrap().to_bits(), 0x3f3c_5ab2);
        let c2_32 = &root32.candidates[2];
        assert_eq!(c2_32.boundary, 3);
        assert_eq!(c2_32.left_gradient.to_bits(), 0x3e89_b2b1);
        assert_eq!(c2_32.left_curvature.to_bits(), 0x3f16_ff7b);
        assert_eq!(c2_32.left_denominator.unwrap().to_bits(), 0x3f16_ff7b);
        assert_eq!(c2_32.left_term.unwrap().to_bits(), 0x3dfb_2399);
        assert_eq!(c2_32.right_gradient.to_bits(), 0xbe89_b2b1);
        assert_eq!(c2_32.right_curvature.to_bits(), 0x3e49_54a4);
        assert_eq!(c2_32.right_denominator.unwrap().to_bits(), 0x3e49_54a4);
        assert_eq!(c2_32.right_term.unwrap().to_bits(), 0x3ebc_5ab2);
        assert_eq!(c2_32.net_gain.unwrap().to_bits(), 0x3e7b_2398);
        let expected_delta32 = (1.0_f32 + inv_e32) / 2.0;
        assert_eq!(expected_delta32.to_bits(), 0x3f2f_16ac);
        let left_delta32 = match &built32.tree.nodes()[1] {
            DecisionTreeNode::Leaf { value } => *value,
            other => panic!("expected leaf, got {other:?}"),
        };
        let right_delta32 = match &built32.tree.nodes()[2] {
            DecisionTreeNode::Leaf { value } => *value,
            other => panic!("expected leaf, got {other:?}"),
        };
        assert_eq!(left_delta32.to_bits(), 0xbf2f_16ac);
        assert_eq!(right_delta32.to_bits(), 0x3f2f_16ac);
        assert!(left_delta32 < 0.0 && right_delta32 > 0.0);
        assert!(
            (left_delta32 + expected_delta32).abs() <= 2.0e-6 * expected_delta32.abs().max(0.5)
        );
        assert!(
            (right_delta32 - expected_delta32).abs() <= 2.0e-6 * expected_delta32.abs().max(0.5)
        );
    }

    #[test]
    fn t03_variable_hessian_discriminates_count_and_constant_curvature() {
        let state = evaluate_stable::<f32>(20.0, true).unwrap();
        assert!(state.h > 0.0 && state.h < 0.25);
        assert_eq!(state.h.to_bits(), state.z.to_bits());
        let features = vectors32(&[0.0]);
        let gradients = vec![state.g];
        let curvatures = vec![state.h];
        let spec = spec32(0, 1, 1, 0.0, 0.0, 0.0, 1.0);
        let run = run_build(&features, &[0], &gradients, &curvatures, &spec, u64::MAX, 0);
        let built = built_of(run.result);
        let delta = match &built.tree.nodes()[0] {
            DecisionTreeNode::Leaf { value } => *value,
            other => panic!("expected root leaf, got {other:?}"),
        };
        assert_eq!(delta.to_bits(), 1.0_f32.to_bits());
        let count_hessian_delta = -state.g / 1.0_f32;
        let constant_hessian_delta = -state.g / 0.25_f32;
        assert!(count_hessian_delta < 1.0e-6 && count_hessian_delta > 0.0);
        assert!(constant_hessian_delta < 1.0e-6 && constant_hessian_delta > 0.0);
        assert_ne!(delta.to_bits(), count_hessian_delta.to_bits());
        assert_ne!(delta.to_bits(), constant_hessian_delta.to_bits());
        assert_eq!(run.trace.len(), 1);
        let leaf = run.trace[0].leaf.as_ref().expect("leaf trace");
        assert_eq!(leaf.curvature.unwrap().to_bits(), state.h.to_bits());
        assert_eq!(leaf.delta.unwrap().to_bits(), 1.0_f32.to_bits());
    }

    #[test]
    fn t04_strict_native_f32_differs_from_f64_widened_narrowing() {
        let features = vectors32(&[0.0, 1.0]);
        let gradients = vec![3.5_f32, -3.5_f32];
        let curvatures = vec![2.0_f32, 2.0_f32];
        let spec = spec32(1, 2, 1, 0.0, 1.0, 0.0, 0.5);
        let run = run_build(
            &features,
            &[0, 1],
            &gradients,
            &curvatures,
            &spec,
            u64::MAX,
            0,
        );
        let built = built_of(run.result);
        let root = &run.trace[0];
        let candidate = &root.candidates[0];
        assert!(candidate.structural_eligible && candidate.curvature_eligible);
        assert_eq!(
            candidate.left_term.unwrap().to_bits(),
            0x4082_aaaa,
            "left term must use native f32 division-first arithmetic"
        );
        assert_eq!(candidate.right_term.unwrap().to_bits(), 0x4082_aaaa);
        assert_eq!(candidate.net_gain.unwrap().to_bits(), 0x4082_aaaa);
        let widened = ((3.5_f64 * 3.5_f64) / 3.0_f64) as f32;
        assert_eq!(widened.to_bits(), 0x4082_aaab);
        assert_ne!(candidate.net_gain.unwrap().to_bits(), widened.to_bits());
        assert_eq!(built.winner.map(|w| (w.0, w.1)), Some((0, 0.0)));
        assert_eq!(built.winner.unwrap().2.to_bits(), 0x4082_aaaa);
        assert_eq!(
            candidate.left_denominator.unwrap().to_bits(),
            3.0_f32.to_bits()
        );
        assert_eq!(
            candidate.right_denominator.unwrap().to_bits(),
            3.0_f32.to_bits()
        );
        assert_eq!(
            root.parent_denominator.unwrap().to_bits(),
            5.0_f32.to_bits()
        );
    }

    #[test]
    fn t05_compensated_parent_prefix_suffix_and_leaf_accumulation() {
        let features = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let gradients = vec![1.0e16_f64, 1.0, 1.0, -1.0e16_f64];
        let curvatures = vec![0.25_f64; 4];
        let spec = spec64(1, 2, 1, 0.0, 1.0, 0.0, 0.5);
        let run = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            u64::MAX,
            0,
        );
        let _built = built_of(run.result);
        let mut naive_parent = 0.0_f64;
        for value in gradients.iter() {
            naive_parent += *value;
        }
        assert_eq!(naive_parent.to_bits(), 0.0_f64.to_bits());
        let root = &run.trace[0];
        assert_eq!(
            root.parent_gradient.unwrap().to_bits(),
            2.0_f64.to_bits(),
            "parent G must use compensated accumulation"
        );
        assert_eq!(root.parent_curvature.unwrap().to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            root.parent_denominator.unwrap().to_bits(),
            2.0_f64.to_bits()
        );
        assert_eq!(root.parent_term.unwrap().to_bits(), 2.0_f64.to_bits());

        let boundary2 = root
            .candidates
            .iter()
            .find(|candidate| candidate.feature == 0 && candidate.boundary == 2)
            .expect("boundary 2 candidate");
        assert_eq!(boundary2.left_gradient.to_bits(), 1.0e16_f64.to_bits());
        assert_eq!(
            boundary2.right_gradient.to_bits(),
            (-1.0e16_f64).to_bits(),
            "right suffix must be accumulated independently"
        );
        let parent_minus_prefix = 2.0_f64 - boundary2.left_gradient;
        assert_eq!(
            parent_minus_prefix.to_bits(),
            (-9999999999999998.0_f64).to_bits()
        );
        assert_ne!(
            boundary2.right_gradient.to_bits(),
            parent_minus_prefix.to_bits(),
            "parent-minus-prefix differs from the independently accumulated suffix"
        );

        let leaf_features = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let leaf_spec = spec64(0, 1, 1, 0.0, 1.0, 0.0, 0.5);
        let leaf_run = run_build(
            &leaf_features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &leaf_spec,
            u64::MAX,
            0,
        );
        let leaf_built = built_of(leaf_run.result);
        let leaf = leaf_run.trace[0].leaf.as_ref().expect("leaf trace");
        assert_eq!(leaf.gradient.unwrap().to_bits(), 2.0_f64.to_bits());
        assert_eq!(leaf.curvature.unwrap().to_bits(), 1.0_f64.to_bits());
        assert_eq!(leaf.denominator.unwrap().to_bits(), 2.0_f64.to_bits());
        assert_eq!(leaf.delta.unwrap().to_bits(), (-0.5_f64).to_bits());
        match &leaf_built.tree.nodes()[0] {
            DecisionTreeNode64::Leaf { value } => {
                assert_eq!(value.to_bits(), (-0.5_f64).to_bits());
            }
            other => panic!("expected leaf, got {other:?}"),
        }
    }

    #[test]
    fn t06_sample_and_curvature_constraints_are_independent_and_overflow_safe() {
        let features = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let gradients = vec![1.0, 1.0, -1.0, -1.0];

        let spec = spec64(1, 2, 2, 0.25, 0.0, 0.0, 0.5);
        let run = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &[0.25; 4],
            &spec,
            u64::MAX,
            0,
        );
        let built = built_of(run.result);
        assert_eq!(built.winner.map(|w| (w.0, w.1)), Some((0, 1.0)));
        assert_eq!(built.actual_candidates, 1);
        assert_eq!(run.trace[0].candidates.len(), 3);
        let c1 = &run.trace[0].candidates[0];
        let c2 = &run.trace[0].candidates[1];
        let c3 = &run.trace[0].candidates[2];
        assert!(!c1.structural_eligible && !c3.structural_eligible);
        assert!(c2.structural_eligible && c2.curvature_eligible);
        assert!(c1.net_gain.is_none() && c3.net_gain.is_none());

        let ineligible_curvature = spec64(1, 2, 2, 0.25, 0.0, 0.0, 0.5);
        let run_curv = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &[0.1; 4],
            &ineligible_curvature,
            u64::MAX,
            0,
        );
        let built_curv = built_of(run_curv.result);
        assert_eq!(built_curv.nodes, 1);
        assert_eq!(built_curv.leaf_count, 1);
        assert_eq!(built_curv.actual_candidates, 0);
        assert_eq!(built_curv.winner, None);
        assert!(
            run_curv.trace[0]
                .candidates
                .iter()
                .all(|candidate| !candidate.curvature_eligible)
        );

        let sample_skip = spec64(1, 2, 2, 0.1, 0.0, 0.0, 0.5);
        let run_sample = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &[0.1; 4],
            &sample_skip,
            u64::MAX,
            0,
        );
        let built_sample = built_of(run_sample.result);
        assert_eq!(built_sample.winner.map(|w| (w.0, w.1)), Some((0, 1.0)));
        assert_eq!(built_sample.actual_candidates, 1);
        let first = &run_sample.trace[0].candidates[0];
        assert!(!first.structural_eligible && first.curvature_eligible);
        assert!(first.left_denominator.is_none() && first.left_term.is_none());
        let second = &run_sample.trace[0].candidates[1];
        assert!(second.structural_eligible && second.curvature_eligible);
        assert!(second.net_gain.is_some());

        let both_ineligible = spec64(1, 2, 2, 0.25, 0.0, 0.0, 0.5);
        let run_both = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &[0.1; 4],
            &both_ineligible,
            u64::MAX,
            0,
        );
        let built_both = built_of(run_both.result);
        assert_eq!(built_both.nodes, 1);
        assert_eq!(built_both.actual_candidates, 0);
        assert_eq!(run_both.trace[0].candidates.len(), 3);
        assert!(
            run_both.trace[0].candidates.iter().all(|candidate| {
                !candidate.structural_eligible || !candidate.curvature_eligible
            })
        );

        let equality = spec64(1, 2, 2, 0.5, 0.0, 0.0, 0.5);
        let run_eq = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &[0.25; 4],
            &equality,
            u64::MAX,
            0,
        );
        let built_eq = built_of(run_eq.result);
        assert_eq!(built_eq.winner.map(|w| (w.0, w.1)), Some((0, 1.0)));
        let below = f64::from_bits(0.5_f64.to_bits() - 1);
        let above = f64::from_bits(0.5_f64.to_bits() + 1);
        assert!(equal_curv(&features, &gradients, &[0.25; 4], below));
        assert!(!equal_curv(&features, &gradients, &[0.25; 4], above));

        let short_by_one = spec64(1, 2, 3, 0.0, 0.0, 0.0, 0.5);
        let run_short = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &[0.25; 4],
            &short_by_one,
            u64::MAX,
            0,
        );
        let built_short = built_of(run_short.result);
        assert_eq!(built_short.nodes, 1);
        assert_eq!(built_short.actual_candidates, 0);

        for min_samples in [usize::MAX, usize::MAX / 2 + 1] {
            let huge = spec64(1, 2, min_samples, 0.0, 0.0, 0.0, 0.5);
            let run_huge = run_build(
                &features,
                &[0, 1, 2, 3],
                &gradients,
                &[0.25; 4],
                &huge,
                u64::MAX,
                0,
            );
            let built_huge = built_of(run_huge.result);
            assert_eq!(built_huge.nodes, 1);
            assert_eq!(built_huge.actual_candidates, 0);
            assert_eq!(built_huge.leaf_count, 1);
        }
    }

    fn equal_curv(
        features: &[Vector64],
        gradients: &[f64],
        curvatures: &[f64],
        min_child_curvature: f64,
    ) -> bool {
        let spec = spec64(1, 2, 2, min_child_curvature, 0.0, 0.0, 0.5);
        let run = run_build(
            features,
            &[0, 1, 2, 3],
            gradients,
            curvatures,
            &spec,
            u64::MAX,
            0,
        );
        built_of(run.result).winner.is_some()
    }

    #[test]
    fn t07_zero_curvature_and_denominator_handling_and_precedence() {
        let features = vectors64(&[0.0, 1.0]);
        let gradients = vec![1.0, -1.0];

        let zero_lambda = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let run = run_build(
            &features,
            &[0, 1],
            &gradients,
            &[0.0, 0.0],
            &zero_lambda,
            u64::MAX,
            0,
        );
        let error = error_of(run.result);
        assert_unsafe_denominator(error, "parent gain denominator");
        assert_eq!(run.charged, 56);
        assert_eq!(run.row_visits, 2);
        let root = &run.trace[0];
        assert_eq!(root.parent_gradient.unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(root.parent_curvature.unwrap().to_bits(), 0.0_f64.to_bits());
        assert!(root.parent_denominator.is_none() && root.parent_term.is_none());
        assert!(root.features.is_empty() && root.candidates.is_empty());

        let regularized = spec64(1, 2, 1, 0.0, 1.0, 0.0, 0.5);
        let run_reg = run_build(
            &features,
            &[0, 1],
            &gradients,
            &[0.0, 0.0],
            &regularized,
            u64::MAX,
            0,
        );
        let built_reg = built_of(run_reg.result);
        assert_eq!(built_reg.nodes, 3);
        assert_eq!(
            built_reg.winner.map(|w| (w.0, w.1, w.2)),
            Some((0, 0.0, 1.0))
        );
        let left = match &built_reg.tree.nodes()[1] {
            DecisionTreeNode64::Leaf { value } => *value,
            other => panic!("expected leaf, got {other:?}"),
        };
        assert_eq!(left.to_bits(), (-0.5_f64).to_bits());

        let positive_min = spec64(1, 2, 1, 0.25, 1.0, 0.0, 0.5);
        let run_pos = run_build(
            &features,
            &[0, 1],
            &gradients,
            &[0.0, 0.0],
            &positive_min,
            u64::MAX,
            0,
        );
        let built_pos = built_of(run_pos.result);
        assert_eq!(built_pos.nodes, 1);
        assert_eq!(built_pos.actual_candidates, 0);
        assert!(
            run_pos.trace[0]
                .candidates
                .iter()
                .all(|candidate| !candidate.curvature_eligible)
        );

        let positive_min_zero_lambda = spec64(1, 2, 1, 0.25, 0.0, 0.0, 0.5);
        let run_pos_zero = run_build(
            &features,
            &[0, 1],
            &gradients,
            &[0.0, 0.0],
            &positive_min_zero_lambda,
            u64::MAX,
            0,
        );
        assert_unsafe_denominator(error_of(run_pos_zero.result), "parent gain denominator");

        let three_features = vectors64(&[0.0, 1.0, 2.0]);
        let three_gradients = vec![1.0, -1.0, 1.0];
        let three_curvatures = vec![0.0, 0.25, 0.25];
        let unsafe_child = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let run_unsafe = run_build(
            &three_features,
            &[0, 1, 2],
            &three_gradients,
            &three_curvatures,
            &unsafe_child,
            u64::MAX,
            0,
        );
        assert_unsafe_denominator(error_of(run_unsafe.result), "left gain denominator");
        assert_eq!(run_unsafe.charged, 91);
        assert_eq!(run_unsafe.row_visits, 3);
        let candidate = &run_unsafe.trace[0].candidates[0];
        assert!(candidate.structural_eligible && candidate.curvature_eligible);
        assert!(
            candidate.left_denominator.is_none()
                && candidate.left_term.is_none()
                && candidate.net_gain.is_none()
        );

        let skip_unsafe = spec64(1, 2, 2, 0.0, 0.0, 0.0, 0.5);
        let four_features = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let four_gradients = vec![1.0, -1.0, 1.0, 1.0];
        let four_curvatures = vec![0.0, 0.25, 0.25, 0.25];
        let run_skip = run_build(
            &four_features,
            &[0, 1, 2, 3],
            &four_gradients,
            &four_curvatures,
            &skip_unsafe,
            u64::MAX,
            0,
        );
        let built_skip = built_of(run_skip.result);
        assert_eq!(built_skip.actual_candidates, 1);
        let skipped = &run_skip.trace[0].candidates[0];
        assert!(!skipped.structural_eligible && skipped.curvature_eligible);
        assert!(skipped.left_denominator.is_none());
    }

    #[test]
    fn t08_stable_duplicate_boundaries_preserve_equal_groups_and_order() {
        let spec = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let gradients = vec![0.5, 0.5, -0.5, -0.5];
        let curvatures = vec![0.25; 4];

        let all_equal = vectors64(&[1.0, 1.0, 1.0, 1.0]);
        let run = run_build(
            &all_equal,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            u64::MAX,
            0,
        );
        let built = built_of(run.result);
        assert_eq!(built.nodes, 1);
        assert_eq!(built.actual_candidates, 0);
        assert!(run.trace[0].candidates.is_empty());
        assert_eq!(run.slot_order, vec![0, 1, 2, 3]);

        let repeated = vectors64(&[0.0, 0.0, 1.0, 1.0]);
        let run_rep = run_build(
            &repeated,
            &[0, 1, 2, 3],
            &[1.0, 1.0, -1.0, -1.0],
            &curvatures,
            &spec,
            u64::MAX,
            0,
        );
        let built_rep = built_of(run_rep.result);
        assert_eq!(built_rep.actual_candidates, 1);
        assert_eq!(run_rep.trace[0].candidates.len(), 1);
        let candidate = &run_rep.trace[0].candidates[0];
        assert_eq!(candidate.threshold.to_bits(), 0.0_f64.to_bits());
        assert_eq!((candidate.left_count, candidate.right_count), (2, 2));
        assert_eq!(built_rep.winner.map(|w| (w.0, w.1)), Some((0, 0.0)));

        for column in [[-0.0_f64, 0.0_f64], [0.0_f64, -0.0_f64]] {
            let signed = vectors64(&column);
            let run_signed = run_build(
                &signed,
                &[0, 1],
                &[1.0, -1.0],
                &[0.25, 0.25],
                &spec,
                u64::MAX,
                0,
            );
            let built_signed = built_of(run_signed.result);
            assert_eq!(built_signed.nodes, 1);
            assert_eq!(built_signed.actual_candidates, 0);
            assert!(run_signed.trace[0].candidates.is_empty());
        }

        let one = 1.0_f64;
        let next = f64::from_bits(one.to_bits() + 1);
        let adjacent = vectors64(&[one, next]);
        let run_adj = run_build(
            &adjacent,
            &[0, 1],
            &[1.0, -1.0],
            &[0.25, 0.25],
            &spec,
            u64::MAX,
            0,
        );
        let built_adj = built_of(run_adj.result);
        assert_eq!(built_adj.nodes, 3);
        assert_eq!(built_adj.winner.map(|w| (w.0, w.1)), Some((0, one)));
        assert_eq!(run_adj.slot_order, vec![0, 1]);
        match &built_adj.tree.nodes()[0] {
            DecisionTreeNode64::Split {
                threshold,
                left,
                right,
                ..
            } => {
                assert_eq!(threshold.to_bits(), one.to_bits());
                assert_eq!((*left, *right), (1, 2));
            }
            other => panic!("expected split, got {other:?}"),
        }

        let extremes = vectors64(&[f64::MIN, f64::MAX]);
        let run_ext = run_build(
            &extremes,
            &[0, 1],
            &[1.0, -1.0],
            &[0.25, 0.25],
            &spec,
            u64::MAX,
            0,
        );
        let built_ext = built_of(run_ext.result);
        assert_eq!(built_ext.winner.map(|w| (w.0, w.1)), Some((0, f64::MIN)));
        assert_eq!(run_ext.slot_order, vec![0, 1]);

        let scrambled = vectors64(&[3.0, 1.0, 0.0, 2.0]);
        let run_scr = run_build(
            &scrambled,
            &[0, 1, 2, 3],
            &[1.0, 1.0, -1.0, -1.0],
            &curvatures,
            &spec,
            u64::MAX,
            0,
        );
        let built_scr = built_of(run_scr.result);
        assert_eq!(built_scr.winner.map(|w| (w.0, w.1)), Some((0, 0.0)));
        assert_eq!(run_scr.slot_order, vec![2, 0, 1, 3]);
        let feature = &run_scr.trace[0].features[0];
        assert_eq!(feature.sorted_values, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(feature.sorted_slots, vec![2, 1, 3, 0]);

        let two_columns = vectors64_two_columns(&[0.0, 1.0, 0.0, 1.0], &[5.0, 5.0, 4.0, 4.0]);
        let no_winner_spec = spec64(1, 2, 1, 0.0, 0.0, 100.0, 0.5);
        let run_cols = run_build(
            &two_columns,
            &[0, 1, 2, 3],
            &[1.0, 1.0, -1.0, -1.0],
            &curvatures,
            &no_winner_spec,
            u64::MAX,
            0,
        );
        let built_cols = built_of(run_cols.result);
        assert_eq!(built_cols.nodes, 1);
        assert_eq!(built_cols.actual_candidates, 2);
        assert_eq!(run_cols.trace[0].features.len(), 2);
        assert_eq!(run_cols.trace[0].features[0].sorted_slots, vec![0, 2, 1, 3]);
        assert_eq!(run_cols.trace[0].features[1].sorted_slots, vec![2, 3, 0, 1]);
        assert_eq!(
            run_cols.trace[0].features[0].sorted_values,
            vec![0.0, 0.0, 1.0, 1.0]
        );
        assert_eq!(
            run_cols.trace[0].features[1].sorted_values,
            vec![4.0, 4.0, 5.0, 5.0]
        );
        assert_eq!(run_cols.slot_order, vec![0, 1, 2, 3]);
    }

    #[test]
    fn t09_deterministic_ties_zero_gains_and_tiny_positive_gain() {
        let spec = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);

        let equal_features = vectors64_two_columns(&[0.0, 1.0], &[0.0, 1.0]);
        let run_feat = run_build(
            &equal_features,
            &[0, 1],
            &[1.0, -1.0],
            &[0.25, 0.25],
            &spec,
            u64::MAX,
            0,
        );
        let built_feat = built_of(run_feat.result);
        assert_eq!(built_feat.winner.map(|w| (w.0, w.1)), Some((0, 0.0)));
        assert_eq!(built_feat.winner.unwrap().2.to_bits(), 4.0_f64.to_bits());
        assert_eq!(run_feat.trace[0].candidates.len(), 2);
        assert_eq!(
            run_feat.trace[0].candidates[0].net_gain.unwrap().to_bits(),
            run_feat.trace[0].candidates[1].net_gain.unwrap().to_bits()
        );

        let three = vectors64(&[0.0, 1.0, 2.0]);
        let tied = vec![1.0, 0.0, -1.0];
        let run_tied = run_build(
            &three,
            &[0, 1, 2],
            &tied,
            &[0.25, 0.25, 0.25],
            &spec,
            u64::MAX,
            0,
        );
        let built_tied = built_of(run_tied.result);
        assert_eq!(built_tied.winner.map(|w| (w.0, w.1)), Some((0, 0.0)));
        assert_eq!(built_tied.winner.unwrap().2.to_bits(), 3.0_f64.to_bits());
        assert_eq!(
            run_tied.trace[0].candidates[0].net_gain.unwrap().to_bits(),
            run_tied.trace[0].candidates[1].net_gain.unwrap().to_bits()
        );

        let later_greater = vec![0.0, 1.0, -1.0];
        let run_later = run_build(
            &three,
            &[0, 1, 2],
            &later_greater,
            &[0.25, 0.25, 0.25],
            &spec,
            u64::MAX,
            0,
        );
        let built_later = built_of(run_later.result);
        assert_eq!(built_later.winner.map(|w| (w.0, w.1)), Some((0, 1.0)));
        assert_eq!(built_later.winner.unwrap().2.to_bits(), 3.0_f64.to_bits());

        let two = vectors64(&[0.0, 1.0]);
        let zero_gamma = spec64(1, 2, 1, 0.0, 0.0, 4.0, 0.5);
        let run_zero = run_build(
            &two,
            &[0, 1],
            &[1.0, -1.0],
            &[0.25, 0.25],
            &zero_gamma,
            u64::MAX,
            0,
        );
        let built_zero = built_of(run_zero.result);
        assert_eq!(built_zero.nodes, 1);
        assert_eq!(built_zero.winner, None);
        assert_eq!(
            run_zero.trace[0].candidates[0].net_gain.unwrap().to_bits(),
            0.0_f64.to_bits()
        );

        let negative_gamma = spec64(
            1,
            2,
            1,
            0.0,
            0.0,
            f64::from_bits(4.0_f64.to_bits() + 1),
            0.5,
        );
        let run_neg = run_build(
            &two,
            &[0, 1],
            &[1.0, -1.0],
            &[0.25, 0.25],
            &negative_gamma,
            u64::MAX,
            0,
        );
        let built_neg = built_of(run_neg.result);
        assert_eq!(built_neg.nodes, 1);
        assert_eq!(built_neg.winner, None);
        assert!(run_neg.trace[0].candidates[0].net_gain.unwrap() < 0.0);

        let tiny_gamma = f64::from_bits(4.0_f64.to_bits() - 1);
        let tiny_spec = spec64(1, 2, 1, 0.0, 0.0, tiny_gamma, 0.5);
        let run_tiny = run_build(
            &two,
            &[0, 1],
            &[1.0, -1.0],
            &[0.25, 0.25],
            &tiny_spec,
            u64::MAX,
            0,
        );
        let built_tiny = built_of(run_tiny.result);
        let tiny_gain = built_tiny.winner.expect("tiny positive gain is eligible").2;
        let expected_tiny = 4.0_f64 - tiny_gamma;
        assert!(tiny_gain > 0.0);
        assert_eq!(tiny_gain.to_bits(), expected_tiny.to_bits());
        assert_eq!(built_tiny.nodes, 3);
    }

    #[test]
    fn t10_gamma_boundaries_cached_parent_and_pinned_operation_order() {
        let features = vectors64(&[0.0, 1.0]);
        let gradients = vec![2.0, 1.0];
        let curvatures = vec![0.5, 0.5];
        let spec = spec64(1, 2, 1, 0.0, 0.0, 0.25, 0.5);
        let run = run_build(
            &features,
            &[0, 1],
            &gradients,
            &curvatures,
            &spec,
            u64::MAX,
            0,
        );
        let built = built_of(run.result);
        let root = &run.trace[0];
        assert_eq!(
            root.parent_denominator.unwrap().to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(root.parent_term.unwrap().to_bits(), 9.0_f64.to_bits());
        let candidate = &root.candidates[0];
        assert_eq!(
            candidate.left_denominator.unwrap().to_bits(),
            0.5_f64.to_bits()
        );
        assert_eq!(candidate.left_term.unwrap().to_bits(), 8.0_f64.to_bits());
        assert_eq!(
            candidate.right_denominator.unwrap().to_bits(),
            0.5_f64.to_bits()
        );
        assert_eq!(candidate.right_term.unwrap().to_bits(), 2.0_f64.to_bits());
        assert_eq!(candidate.net_gain.unwrap().to_bits(), 0.25_f64.to_bits());
        let expected = (((8.0_f64 + 2.0) - 9.0) * 0.5) - 0.25;
        assert_eq!(candidate.net_gain.unwrap().to_bits(), expected.to_bits());
        assert_eq!(built.winner.map(|w| (w.0, w.1, w.2)), Some((0, 0.0, 0.25)));

        for (gamma, expect_split) in [
            (0.5_f64, false),
            (f64::from_bits(0.5_f64.to_bits() - 1), true),
            (f64::from_bits(0.5_f64.to_bits() + 1), false),
        ] {
            let boundary_spec = spec64(1, 2, 1, 0.0, 0.0, gamma, 0.5);
            let boundary_run = run_build(
                &features,
                &[0, 1],
                &gradients,
                &curvatures,
                &boundary_spec,
                u64::MAX,
                0,
            );
            let boundary_built = built_of(boundary_run.result);
            assert_eq!(boundary_built.winner.is_some(), expect_split);
        }

        let features32 = vectors32(&[0.0, 1.0]);
        let gradients32 = vec![3.5_f32, -3.5_f32];
        let curvatures32 = vec![2.0_f32, 2.0_f32];
        let gamma32 = f32::from_bits(0x4082_aaa9);
        let spec32 = spec32(1, 2, 1, 0.0, 1.0, gamma32, 0.5);
        let run32 = run_build(
            &features32,
            &[0, 1],
            &gradients32,
            &curvatures32,
            &spec32,
            u64::MAX,
            0,
        );
        let built32 = built_of(run32.result);
        let root32 = &run32.trace[0];
        let candidate32 = &root32.candidates[0];
        assert_eq!(root32.parent_term.unwrap().to_bits(), 0.0_f32.to_bits());
        assert_eq!(candidate32.left_term.unwrap().to_bits(), 0x4082_aaaa);
        assert_eq!(candidate32.right_term.unwrap().to_bits(), 0x4082_aaaa);
        let left = f32::from_bits(0x4082_aaaa);
        let expected32 = ((left + left) - 0.0_f32) * 0.5_f32 - gamma32;
        assert_eq!(expected32.to_bits(), 0x3500_0000);
        assert_eq!(
            candidate32.net_gain.unwrap().to_bits(),
            expected32.to_bits()
        );
        assert_eq!(built32.winner.unwrap().2.to_bits(), expected32.to_bits());
        let alternative = ((left + left) - gamma32) * 0.5_f32;
        assert_ne!(alternative.to_bits(), expected32.to_bits());
    }

    #[test]
    fn t11_extreme_derivative_margins_and_computed_hessian_above_quarter() {
        let features32 = vectors32(&[0.0]);
        for margin in [
            -380.0_f32, -60.0_f32, -20.0_f32, 20.0_f32, 60.0_f32, 380.0_f32,
        ] {
            for positive in [false, true] {
                let state = evaluate_stable::<f32>(margin, positive).unwrap();
                assert!(state.h.is_finite() && state.h >= 0.0);
                assert!(state.g.is_finite());
                let spec = spec32(0, 1, 1, 0.0, 0.0, 0.0, 1.0);
                let run = run_build(
                    &features32,
                    &[0],
                    &[state.g],
                    &[state.h],
                    &spec,
                    u64::MAX,
                    0,
                );
                if state.h == 0.0 {
                    assert!(margin.abs() == 380.0_f32);
                    assert_unsafe_denominator(error_of(run.result), "leaf denominator");
                    assert_eq!(
                        run.trace[0]
                            .leaf
                            .as_ref()
                            .unwrap()
                            .curvature
                            .unwrap()
                            .to_bits(),
                        0.0_f32.to_bits()
                    );
                    continue;
                }
                let huge_tail =
                    (margin == 60.0_f32 && !positive) || (margin == -60.0_f32 && positive);
                if huge_tail {
                    assert_numeric_overflow(error_of(run.result), "leaf delta envelope");
                    let tiny_eta = f32::from_bits(0x0d80_0000);
                    let tiny_spec = spec32(0, 1, 1, 0.0, 0.0, 0.0, tiny_eta);
                    let tiny_run = run_build(
                        &features32,
                        &[0],
                        &[state.g],
                        &[state.h],
                        &tiny_spec,
                        u64::MAX,
                        0,
                    );
                    let tiny_built = built_of(tiny_run.result);
                    let expected = tiny_eta * ((-state.g) / state.h);
                    let leaf = tiny_run.trace[0].leaf.as_ref().unwrap();
                    assert_eq!(leaf.curvature.unwrap().to_bits(), state.h.to_bits());
                    assert_eq!(leaf.delta.unwrap().to_bits(), expected.to_bits());
                    match &tiny_built.tree.nodes()[0] {
                        DecisionTreeNode::Leaf { value } => {
                            assert_eq!(value.to_bits(), expected.to_bits());
                        }
                        other => panic!("expected leaf, got {other:?}"),
                    }
                    continue;
                }
                let built = built_of(run.result);
                let expected = (-state.g) / state.h;
                let leaf = run.trace[0].leaf.as_ref().unwrap();
                assert_eq!(leaf.curvature.unwrap().to_bits(), state.h.to_bits());
                assert_eq!(leaf.delta.unwrap().to_bits(), expected.to_bits());
                match &built.tree.nodes()[0] {
                    DecisionTreeNode::Leaf { value } => {
                        assert_eq!(value.to_bits(), expected.to_bits());
                    }
                    other => panic!("expected leaf, got {other:?}"),
                }
                if (margin.abs() == 20.0_f32 || margin.abs() == 60.0_f32)
                    && margin > 0.0
                    && positive
                {
                    assert_eq!(expected.to_bits(), 1.0_f32.to_bits());
                }
                if (margin.abs() == 20.0_f32 || margin.abs() == 60.0_f32)
                    && margin < 0.0
                    && !positive
                {
                    assert_eq!(expected.to_bits(), (-1.0_f32).to_bits());
                }
            }
        }

        let features64 = vectors64(&[0.0]);
        for margin in [
            -380.0_f64, -60.0_f64, -20.0_f64, 20.0_f64, 60.0_f64, 380.0_f64,
        ] {
            for positive in [false, true] {
                let state = evaluate_stable::<f64>(margin, positive).unwrap();
                assert!(state.h > 0.0 && state.h.is_finite());
                assert!(state.g.is_finite());
                let spec = spec64(0, 1, 1, 0.0, 0.0, 0.0, 1.0);
                let run = run_build(
                    &features64,
                    &[0],
                    &[state.g],
                    &[state.h],
                    &spec,
                    u64::MAX,
                    0,
                );
                let huge_tail =
                    (margin == 380.0_f64 && !positive) || (margin == -380.0_f64 && positive);
                if huge_tail {
                    assert_numeric_overflow(error_of(run.result), "leaf delta envelope");
                    let scaled_eta = 2.0_f64.powi(-200);
                    let scaled_spec = spec64(0, 1, 1, 0.0, 0.0, 0.0, scaled_eta);
                    let scaled_run = run_build(
                        &features64,
                        &[0],
                        &[state.g],
                        &[state.h],
                        &scaled_spec,
                        u64::MAX,
                        0,
                    );
                    let scaled_built = built_of(scaled_run.result);
                    let expected = scaled_eta * ((-state.g) / state.h);
                    let leaf = scaled_run.trace[0].leaf.as_ref().unwrap();
                    assert_eq!(leaf.curvature.unwrap().to_bits(), state.h.to_bits());
                    assert_eq!(leaf.delta.unwrap().to_bits(), expected.to_bits());
                    match &scaled_built.tree.nodes()[0] {
                        DecisionTreeNode64::Leaf { value } => {
                            assert_eq!(value.to_bits(), expected.to_bits());
                        }
                        other => panic!("expected leaf, got {other:?}"),
                    }
                    continue;
                }
                let built = built_of(run.result);
                let expected = (-state.g) / state.h;
                let leaf = run.trace[0].leaf.as_ref().unwrap();
                assert_eq!(leaf.curvature.unwrap().to_bits(), state.h.to_bits());
                assert_eq!(leaf.delta.unwrap().to_bits(), expected.to_bits());
                match &built.tree.nodes()[0] {
                    DecisionTreeNode64::Leaf { value } => {
                        assert_eq!(value.to_bits(), expected.to_bits());
                    }
                    other => panic!("expected leaf, got {other:?}"),
                }
                if (margin.abs() == 60.0_f64 || margin.abs() == 380.0_f64)
                    && margin > 0.0
                    && positive
                {
                    assert_eq!(expected.to_bits(), 1.0_f64.to_bits());
                }
                if (margin.abs() == 60.0_f64 || margin.abs() == 380.0_f64)
                    && margin < 0.0
                    && !positive
                {
                    assert_eq!(expected.to_bits(), (-1.0_f64).to_bits());
                }
            }
        }

        let above_quarter_margin = f32::from_bits(0x3421_0fb0);
        let above_state = evaluate_stable::<f32>(above_quarter_margin, false).unwrap();
        assert_eq!(above_state.h.to_bits(), 0x3e80_0001);
        assert!(above_state.h > 0.25_f32);
        let above_spec = spec32(0, 1, 1, 0.25, 0.0, 0.0, 0.5);
        let above_run = run_build(
            &features32,
            &[0],
            &[above_state.g],
            &[above_state.h],
            &above_spec,
            u64::MAX,
            0,
        );
        let above_built = built_of(above_run.result);
        let expected_delta = 0.5_f32 * ((-above_state.g) / above_state.h);
        let leaf = above_run.trace[0].leaf.as_ref().unwrap();
        assert_eq!(leaf.curvature.unwrap().to_bits(), 0x3e80_0001);
        assert_eq!(leaf.delta.unwrap().to_bits(), expected_delta.to_bits());
        let clamped_delta = 0.5_f32 * ((-above_state.g) / 0.25_f32);
        assert_ne!(expected_delta.to_bits(), clamped_delta.to_bits());
        match &above_built.tree.nodes()[0] {
            DecisionTreeNode::Leaf { value } => {
                assert_eq!(value.to_bits(), expected_delta.to_bits());
            }
            other => panic!("expected leaf, got {other:?}"),
        }
    }

    #[test]
    fn t12_gain_overflow_and_eligible_failure_propagation() {
        let two64 = vectors64(&[0.0, 1.0]);
        let spec = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);

        let parent_term = run_build(
            &two64,
            &[0, 1],
            &[1.0e308, 0.0],
            &[1.0e-300, 1.0e-300],
            &spec,
            u64::MAX,
            0,
        );
        assert_numeric_overflow(error_of(parent_term.result), "parent gain term");
        assert_eq!(parent_term.charged, 56);
        assert_eq!(parent_term.row_visits, 2);
        let root = &parent_term.trace[0];
        assert!(root.parent_gradient.unwrap().is_finite());
        assert!(root.parent_curvature.unwrap() > 0.0);
        assert!(root.parent_denominator.is_some());
        assert!(root.parent_term.is_none());
        assert!(root.features.is_empty());

        let left_term = run_build(
            &two64,
            &[0, 1],
            &[1.0e308, -1.0e308],
            &[1.0e-300, 1.0e-300],
            &spec,
            u64::MAX,
            0,
        );
        assert_numeric_overflow(error_of(left_term.result), "left gain term");
        let root = &left_term.trace[0];
        assert_eq!(root.parent_term.unwrap().to_bits(), 0.0_f64.to_bits());
        let candidate = &root.candidates[0];
        assert!(candidate.structural_eligible && candidate.curvature_eligible);
        assert!(candidate.net_gain.is_none());
        assert_eq!(root.actual_candidates, 1);
        assert_eq!(root.actual_sort_comparisons, 1);
        assert_eq!(left_term.charged, 56);
        assert_eq!(left_term.row_visits, 2);

        let right_term = run_build(
            &two64,
            &[0, 1],
            &[0.0, 1.0e200],
            &[1.0e200, 1.0e-200],
            &spec,
            u64::MAX,
            0,
        );
        assert_numeric_overflow(error_of(right_term.result), "right gain term");
        let root = &right_term.trace[0];
        assert!(root.parent_term.unwrap().is_finite());
        assert!(root.candidates[0].net_gain.is_none());
        assert_eq!(right_term.charged, 56);

        let split_gain = run_build(
            &two64,
            &[0, 1],
            &[1.0e154, -1.0e154],
            &[1.0, 1.0],
            &spec,
            u64::MAX,
            0,
        );
        assert_numeric_overflow(error_of(split_gain.result), "split gain");
        let root = &split_gain.trace[0];
        assert_eq!(root.parent_term.unwrap().to_bits(), 0.0_f64.to_bits());
        assert!(root.candidates[0].net_gain.is_none());
        assert_eq!(split_gain.charged, 56);

        let four64 = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let failing_later = run_build(
            &four64,
            &[0, 1, 2, 3],
            &[1.0, -1.0, 1.0e200, -1.0e200],
            &[1.0, 1.0, 1.0, 1.0],
            &spec,
            u64::MAX,
            0,
        );
        assert_numeric_overflow(error_of(failing_later.result), "left gain term");
        let root = &failing_later.trace[0];
        assert_eq!(root.candidates.len(), 3);
        assert!(root.candidates[0].net_gain.is_some());
        assert!(root.candidates[1].net_gain.is_some());
        assert!(root.candidates[2].net_gain.is_none());
        assert!(root.winner.is_some());
        assert!(root.winner.unwrap().2 > 0.0);
        assert_eq!(root.actual_candidates, 3);
        assert_eq!(root.actual_sort_comparisons, 4);
        assert_eq!(failing_later.charged, 124);
        assert_eq!(failing_later.row_visits, 4);
        assert_eq!(failing_later.debit_trace.len(), 1);
        assert_eq!(failing_later.debit_trace[0].phase, "search");
    }

    #[test]
    fn t13_leaf_failures_underflow_envelope_signed_zero_and_shrink_once() {
        let features = vectors64(&[0.0]);

        let invalid_denominator = run_build(
            &features,
            &[0],
            &[1.0],
            &[0.0],
            &spec64(0, 1, 1, 0.0, 0.0, 0.0, 0.5),
            u64::MAX,
            0,
        );
        assert_unsafe_denominator(error_of(invalid_denominator.result), "leaf denominator");
        assert_eq!(invalid_denominator.charged, 6);
        assert_eq!(invalid_denominator.row_visits, 1);
        let leaf = invalid_denominator.trace[0].leaf.as_ref().unwrap();
        assert_eq!(leaf.denominator, None);
        assert_eq!(leaf.delta, None);

        let weight_overflow = run_build(
            &features,
            &[0],
            &[f64::MAX],
            &[1.0e-300],
            &spec64(0, 1, 1, 0.0, 0.0, 0.0, 0.5),
            u64::MAX,
            0,
        );
        assert_numeric_overflow(error_of(weight_overflow.result), "leaf weight");
        let leaf = weight_overflow.trace[0].leaf.as_ref().unwrap();
        assert_eq!(leaf.denominator.unwrap().to_bits(), 1.0e-300_f64.to_bits());
        assert_eq!(leaf.delta, None);

        let weight_underflow = run_build(
            &features,
            &[0],
            &[1.0e-300],
            &[1.0e300],
            &spec64(0, 1, 1, 0.0, 0.0, 0.0, 0.5),
            u64::MAX,
            0,
        );
        assert_leaf_weight_underflow(error_of(weight_underflow.result), 1);

        let features32 = vectors32(&[0.0]);
        let weight_underflow32 = run_build(
            &features32,
            &[0],
            &[1.0e-30_f32],
            &[1.0e30_f32],
            &spec32(0, 1, 1, 0.0, 0.0, 0.0, 0.5),
            u64::MAX,
            0,
        );
        assert_leaf_weight_underflow(error_of(weight_underflow32.result), 1);

        let shrinkage_overflow = run_build(
            &features,
            &[0],
            &[-1.0e308],
            &[1.0],
            &spec64(0, 1, 1, 0.0, 0.0, 0.0, 2.0),
            u64::MAX,
            0,
        );
        assert_numeric_overflow(error_of(shrinkage_overflow.result), "shrinkage");
        assert_eq!(
            shrinkage_overflow.trace[0].leaf.as_ref().unwrap().delta,
            None
        );

        let eta_min = f64::from_bits(1);
        let shrinkage_underflow = run_build(
            &features,
            &[0],
            &[-0.25],
            &[1.0],
            &spec64(0, 1, 1, 0.0, 0.0, 0.0, eta_min),
            u64::MAX,
            0,
        );
        assert_shrinkage_underflow(error_of(shrinkage_underflow.result), 1);

        let huge_weight = 2.0_f64.powi(401);
        let envelope = run_build(
            &features,
            &[0],
            &[-huge_weight],
            &[1.0],
            &spec64(0, 1, 1, 0.0, 0.0, 0.0, 1.0),
            u64::MAX,
            0,
        );
        assert_numeric_overflow(error_of(envelope.result), "leaf delta envelope");
        let at_limit = run_build(
            &features,
            &[0],
            &[-huge_weight],
            &[1.0],
            &spec64(0, 1, 1, 0.0, 0.0, 0.0, 0.5),
            u64::MAX,
            0,
        );
        let at_limit_built = built_of(at_limit.result);
        let limit = 2.0_f64.powi(400);
        match &at_limit_built.tree.nodes()[0] {
            DecisionTreeNode64::Leaf { value } => {
                assert_eq!(value.to_bits(), limit.to_bits());
            }
            other => panic!("expected leaf, got {other:?}"),
        }

        for gradient in [0.0_f64, -0.0_f64] {
            let signed = run_build(
                &features,
                &[0],
                &[gradient],
                &[1.0],
                &spec64(0, 1, 1, 0.0, 0.0, 0.0, 1.0),
                u64::MAX,
                0,
            );
            let signed_built = built_of(signed.result);
            let leaf = signed.trace[0].leaf.as_ref().unwrap();
            assert_eq!(
                leaf.gradient.unwrap().to_bits(),
                0.0_f64.to_bits(),
                "compensated accumulation starts at positive zero"
            );
            assert_eq!(
                leaf.delta.unwrap().to_bits(),
                (-0.0_f64).to_bits(),
                "unary negation of positive zero yields negative zero delta"
            );
            match &signed_built.tree.nodes()[0] {
                DecisionTreeNode64::Leaf { value } => {
                    assert_eq!(value.to_bits(), (-0.0_f64).to_bits());
                }
                other => panic!("expected leaf, got {other:?}"),
            }
        }

        for (gradient, expected) in [(-2.0_f64, 0.25_f64), (2.0_f64, -0.25_f64)] {
            let shrunk = run_build(
                &features,
                &[0],
                &[gradient],
                &[2.0],
                &spec64(0, 1, 1, 0.0, 0.0, 0.0, 0.25),
                u64::MAX,
                0,
            );
            let shrunk_built = built_of(shrunk.result);
            match &shrunk_built.tree.nodes()[0] {
                DecisionTreeNode64::Leaf { value } => {
                    assert_eq!(value.to_bits(), expected.to_bits());
                }
                other => panic!("expected leaf, got {other:?}"),
            }
        }
    }

    fn route64(tree: &DecisionTree64, x: f64) -> f64 {
        let mut index = 0usize;
        loop {
            match &tree.nodes()[index] {
                DecisionTreeNode64::Leaf { value } => return *value,
                DecisionTreeNode64::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    assert_eq!(*feature_index, 0);
                    index = if x <= *threshold { *left } else { *right };
                }
            }
        }
    }

    fn t14_fixture() -> (
        Vec<Vector64>,
        Vec<f64>,
        Vec<f64>,
        GradientBoostingClassifierSpec64,
    ) {
        (
            vectors64(&[0.0, 1.0, 2.0, 3.0]),
            vec![3.0, 1.0, -1.0, -3.0],
            vec![0.25, 0.25, 0.25, 0.25],
            spec64(2, 4, 1, 0.0, 0.0, 0.0, 0.5),
        )
    }

    #[test]
    fn t14_bfs_and_preorder_topology_depth_leaf_limits_and_routing() {
        let (features, gradients, curvatures, spec) = t14_fixture();
        let run = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            u64::MAX,
            0,
        );
        let built = built_of(run.result);
        assert_eq!(built.nodes, 7);
        assert_eq!(built.leaf_count, 4);
        assert_eq!(built.winner.map(|w| (w.0, w.1, w.2)), Some((0, 1.0, 32.0)));
        let node_ids: Vec<usize> = run.trace.iter().map(|trace| trace.node).collect();
        assert_eq!(node_ids, vec![0, 1, 2, 3, 4, 5, 6]);
        let depths: Vec<usize> = run.trace.iter().map(|trace| trace.depth).collect();
        assert_eq!(depths, vec![0, 1, 1, 2, 2, 2, 2]);
        assert_eq!(
            run.leaves,
            vec![
                (0, 1, -6.0_f64),
                (1, 2, -2.0_f64),
                (2, 3, 2.0_f64),
                (3, 4, 6.0_f64),
            ]
        );
        let nodes = built.tree.nodes();
        assert_eq!(nodes.len(), 7);
        assert_eq!(
            nodes[0],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 1.0,
                left: 1,
                right: 4,
            }
        );
        assert_eq!(
            nodes[1],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 0.0,
                left: 2,
                right: 3,
            }
        );
        assert_eq!(nodes[2], DecisionTreeNode64::Leaf { value: -6.0 });
        assert_eq!(nodes[3], DecisionTreeNode64::Leaf { value: -2.0 });
        assert_eq!(
            nodes[4],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 2.0,
                left: 5,
                right: 6,
            }
        );
        assert_eq!(nodes[5], DecisionTreeNode64::Leaf { value: 2.0 });
        assert_eq!(nodes[6], DecisionTreeNode64::Leaf { value: 6.0 });
        assert_eq!(route64(&built.tree, 0.0), -6.0);
        assert_eq!(route64(&built.tree, 1.0), -2.0);
        assert_eq!(route64(&built.tree, 2.0), 2.0);
        assert_eq!(route64(&built.tree, 3.0), 6.0);
        assert_eq!(run.slot_order, vec![0, 1, 2, 3]);

        let depth_one_spec = spec64(1, 4, 1, 0.0, 0.0, 0.0, 0.5);
        let depth_one = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &depth_one_spec,
            u64::MAX,
            0,
        );
        let depth_one_built = built_of(depth_one.result);
        assert_eq!(depth_one_built.nodes, 3);
        assert_eq!(depth_one_built.leaf_count, 2);
        assert_eq!(
            depth_one_built.tree.nodes()[1],
            DecisionTreeNode64::Leaf { value: -4.0 }
        );
        assert_eq!(
            depth_one_built.tree.nodes()[2],
            DecisionTreeNode64::Leaf { value: 4.0 }
        );

        let leaf_two_spec = spec64(2, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let leaf_two = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &leaf_two_spec,
            u64::MAX,
            0,
        );
        let leaf_two_built = built_of(leaf_two.result);
        assert_eq!(leaf_two_built.nodes, 3);
        assert_eq!(leaf_two_built.leaf_count, 2);
        assert_eq!(leaf_two.trace.len(), 3);

        let repeat = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            u64::MAX,
            0,
        );
        let repeat_built = built_of(repeat.result);
        assert_eq!(repeat_built.tree, built.tree);
        assert_eq!(repeat_built.nodes, built.nodes);
        assert_eq!(repeat_built.leaf_count, built.leaf_count);
    }

    #[test]
    fn t15_work_ordering_debits_no_refund_and_failure_precedence() {
        let (features, gradients, curvatures, spec) = t01_fixture();
        let exact = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            158,
            0,
        );
        let exact_built = built_of(exact.result);
        assert_eq!(exact.charged, 158);
        assert_eq!(exact.row_visits, 16);
        assert_eq!(exact_built.actual_candidates, 3);
        assert_eq!(exact_built.scheduled_candidate_evaluations, 3);
        assert_eq!(exact_built.scheduled_candidates, 72);
        assert_eq!(exact_built.actual_node_sort, 4);
        assert_eq!(exact_built.scheduled_node_sort, 8);
        assert_eq!(exact_built.actual_flatten_visits, 6);
        assert_eq!(exact_built.scheduled_flatten_visits, 6);
        assert!(exact.debit_trace.iter().all(|record| !record.failed));

        let short_flatten = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            157,
            0,
        );
        assert_budget_error(error_of(short_flatten.result), "flatten", 6, 5);
        assert_eq!(short_flatten.charged, 152);
        assert_eq!(short_flatten.row_visits, 16);
        let last = short_flatten.debit_trace.last().unwrap();
        assert_eq!(last.phase, "flatten");
        assert!(last.failed);
        assert_eq!(last.remaining, 5);

        let search_fail = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            123,
            0,
        );
        assert_budget_error(error_of(search_fail.result), "search", 124, 123);
        assert_eq!(search_fail.charged, 0);
        assert_eq!(search_fail.row_visits, 0);
        assert_eq!(search_fail.debit_trace.len(), 1);
        assert!(search_fail.debit_trace[0].failed);

        let partition_fail = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            135,
            0,
        );
        assert_budget_error(error_of(partition_fail.result), "partition", 12, 11);
        assert_eq!(partition_fail.charged, 124);
        assert_eq!(partition_fail.row_visits, 4);
        assert_eq!(partition_fail.debit_trace.len(), 2);
        assert!(partition_fail.debit_trace[1].failed);

        let leaf_fail = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            139,
            0,
        );
        assert_budget_error(error_of(leaf_fail.result), "leaf", 8, 3);
        assert_eq!(leaf_fail.charged, 136);
        assert_eq!(leaf_fail.row_visits, 12);
        assert_eq!(leaf_fail.debit_trace.len(), 3);
        assert!(leaf_fail.debit_trace[2].failed);

        let nonsearchable_spec = spec64(0, 1, 1, 0.0, 0.0, 0.0, 0.5);
        let nonsearchable = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &nonsearchable_spec,
            14,
            0,
        );
        let nonsearchable_built = built_of(nonsearchable.result);
        assert_eq!(nonsearchable.charged, 14);
        assert_eq!(nonsearchable.row_visits, 4);
        let phases: Vec<&'static str> = nonsearchable
            .debit_trace
            .iter()
            .map(|record| record.phase)
            .collect();
        assert_eq!(phases, vec!["leaf", "flatten"]);
        assert_eq!(nonsearchable_built.nodes, 1);
        assert_eq!(nonsearchable_built.actual_candidates, 0);
        assert_eq!(nonsearchable_built.scheduled_node_sort, 0);

        let two = vectors64(&[0.0, 1.0]);
        let invalid_parent = run_build(
            &two,
            &[0, 1],
            &[f64::INFINITY, 0.0],
            &[0.25, 0.25],
            &spec,
            0,
            0,
        );
        assert_budget_error(error_of(invalid_parent.result), "search", 56, 0);
        assert_eq!(invalid_parent.charged, 0);

        let invalid_parent_after_search = run_build(
            &two,
            &[0, 1],
            &[f64::INFINITY, 0.0],
            &[0.25, 0.25],
            &spec,
            56,
            0,
        );
        assert_numeric_overflow(
            error_of(invalid_parent_after_search.result),
            "parent statistics",
        );
        assert_eq!(invalid_parent_after_search.charged, 56);
        assert_eq!(invalid_parent_after_search.row_visits, 2);

        let one = vectors64(&[0.0]);
        let leaf_spec = spec64(0, 1, 1, 0.0, 0.0, 0.0, 0.5);
        let leaf_short = run_build(&one, &[0], &[f64::INFINITY], &[1.0], &leaf_spec, 5, 0);
        assert_budget_error(error_of(leaf_short.result), "leaf", 6, 5);
        assert_eq!(leaf_short.charged, 0);
        assert_eq!(leaf_short.row_visits, 0);
        let leaf_invalid = run_build(&one, &[0], &[f64::INFINITY], &[1.0], &leaf_spec, 6, 0);
        assert_numeric_overflow(error_of(leaf_invalid.result), "leaf statistics");
        assert_eq!(leaf_invalid.charged, 6);
        assert_eq!(leaf_invalid.row_visits, 1);
        let leaf = leaf_invalid.trace[0].leaf.as_ref().unwrap();
        assert!(!leaf.gradient.unwrap().is_finite());
        assert_eq!(leaf.curvature.unwrap().to_bits(), 1.0_f64.to_bits());
        assert!(leaf.denominator.is_none() && leaf.delta.is_none());

        let equal_features = vectors64(&[1.0, 1.0, 1.0, 1.0]);
        let reserve_leaf_spec = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let reserve_leaf = run_build(
            &equal_features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &reserve_leaf_spec,
            u64::MAX,
            0,
        );
        let reserve_leaf_built = built_of(reserve_leaf.result);
        assert_eq!(reserve_leaf.charged, 138);
        assert_eq!(reserve_leaf.row_visits, 8);
        assert_eq!(reserve_leaf_built.nodes, 1);
        assert_eq!(reserve_leaf_built.actual_candidates, 0);
        assert_eq!(reserve_leaf_built.scheduled_candidate_evaluations, 3);
        assert_eq!(reserve_leaf_built.scheduled_candidates, 72);
        let phases: Vec<&'static str> = reserve_leaf
            .debit_trace
            .iter()
            .map(|record| record.phase)
            .collect();
        assert_eq!(phases, vec!["search", "leaf", "flatten"]);
    }

    #[test]
    fn t16_workspace_capacity_reuse_stale_state_and_clean_retry() {
        let (features, gradients, curvatures, spec) = t01_fixture();
        let large = t14_fixture();
        let rows = 4usize;
        let mut scratch = Scratch::<f64>::new(rows);
        let inner = TreeWorkspace::<f64>::new(2).expect("workspace");
        let mut workspace = ClassifierBuildWorkspace::from_workspace(inner);
        let mut ledger = ClassifierWorkLedger::new(u64::MAX);
        workspace.begin_round(1);
        let first = built_of(run_in_workspace(
            &large.0,
            &[0, 1, 2, 3],
            &large.1,
            &large.2,
            &large.3,
            &mut scratch,
            &mut workspace,
            &mut ledger,
        ));
        assert_eq!(first.nodes, 7);
        assert_eq!(first.leaf_count, 4);
        assert_eq!(workspace.inner.arena.len(), 7);
        assert_eq!(workspace.leaves().len(), 4);
        let untouched_trace = workspace.take_trace();
        assert_eq!(untouched_trace.len(), 7);

        let first_large_build = built_of(
            run_build(
                &large.0,
                &[0, 1, 2, 3],
                &large.1,
                &large.2,
                &large.3,
                u64::MAX,
                0,
            )
            .result,
        );
        assert_eq!(first.tree, first_large_build.tree);

        scratch.reset_order();
        ledger = ClassifierWorkLedger::new(u64::MAX);
        workspace.begin_round(2);
        let small = built_of(run_in_workspace(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            &mut scratch,
            &mut workspace,
            &mut ledger,
        ));
        assert_eq!(small.nodes, 3);
        assert_eq!(small.leaf_count, 2);
        assert_eq!(workspace.inner.arena.len(), 3);
        assert_eq!(workspace.leaves().len(), 2);
        let small_trace = workspace.take_trace();
        assert_eq!(small_trace.len(), 3);
        assert!(small_trace.iter().all(|trace| trace.round == 2));
        let fresh_small = built_of(
            run_build(
                &features,
                &[0, 1, 2, 3],
                &gradients,
                &curvatures,
                &spec,
                u64::MAX,
                0,
            )
            .result,
        );
        assert_eq!(small.tree, fresh_small.tree);

        scratch.reset_order();
        ledger = ClassifierWorkLedger::new(u64::MAX);
        workspace.begin_round(3);
        let third = built_of(run_in_workspace(
            &large.0,
            &[0, 1, 2, 3],
            &large.1,
            &large.2,
            &large.3,
            &mut scratch,
            &mut workspace,
            &mut ledger,
        ));
        assert_eq!(third.nodes, 7);
        assert_eq!(third.leaf_count, 4);
        assert_eq!(workspace.inner.arena.len(), 7);
        assert_eq!(workspace.leaves().len(), 4);
        let third_trace = workspace.take_trace();
        assert_eq!(third_trace.len(), 7);
        assert!(third_trace.iter().all(|trace| trace.round == 3));
        assert_eq!(third.tree, first_large_build.tree);

        let mut exact_two_scratch = Scratch::<f64>::new(rows);
        let inner = TreeWorkspace::<f64>::new(2).expect("exact two-leaf workspace");
        let mut exact_two_workspace = ClassifierBuildWorkspace::from_workspace(inner);
        exact_two_workspace.begin_round(4);
        let mut exact_two_ledger = ClassifierWorkLedger::new(u64::MAX);
        let exact_two = built_of(run_in_workspace(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            &mut exact_two_scratch,
            &mut exact_two_workspace,
            &mut exact_two_ledger,
        ));
        assert_eq!(exact_two.leaf_count, 2);
        assert_eq!(exact_two.nodes, 3);

        let single_spec = spec64(1, 1, 1, 0.0, 0.0, 0.0, 0.5);
        let mut single_scratch = Scratch::<f64>::new(rows);
        let inner = TreeWorkspace::<f64>::new(1).expect("single leaf workspace");
        let mut single_workspace = ClassifierBuildWorkspace::from_workspace(inner);
        single_workspace.begin_round(5);
        let mut single_ledger = ClassifierWorkLedger::new(u64::MAX);
        let single = built_of(run_in_workspace(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &single_spec,
            &mut single_scratch,
            &mut single_workspace,
            &mut single_ledger,
        ));
        assert_eq!(single.nodes, 1);
        assert_eq!(single.leaf_count, 1);
        assert_eq!(single_workspace.leaves().len(), 1);

        let scrambled = vectors64(&[3.0, 1.0, 0.0, 2.0]);
        let failing_spec = spec64(1, 2, 1, 0.0, 0.0, 0.0, f64::MAX);
        let mut retry_scratch = Scratch::<f64>::new(rows);
        let inner = TreeWorkspace::<f64>::new(2).expect("retry workspace");
        let mut retry_workspace = ClassifierBuildWorkspace::from_workspace(inner);
        retry_workspace.begin_round(6);
        let mut retry_ledger = ClassifierWorkLedger::new(u64::MAX);
        let failed = run_in_workspace(
            &scrambled,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &failing_spec,
            &mut retry_scratch,
            &mut retry_workspace,
            &mut retry_ledger,
        );
        assert_numeric_overflow(error_of(failed), "shrinkage");
        assert_eq!(retry_scratch.slot_order, vec![2, 0, 1, 3]);
        assert_eq!(retry_workspace.take_trace().len(), 2);
        retry_scratch.reset_order();
        retry_ledger = ClassifierWorkLedger::new(u64::MAX);
        retry_workspace.begin_round(7);
        let retried = built_of(run_in_workspace(
            &scrambled,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            &mut retry_scratch,
            &mut retry_workspace,
            &mut retry_ledger,
        ));
        let fresh_retry = built_of(
            run_build(
                &scrambled,
                &[0, 1, 2, 3],
                &gradients,
                &curvatures,
                &spec,
                u64::MAX,
                0,
            )
            .result,
        );
        assert_eq!(retried.tree, fresh_retry.tree);
        assert_eq!(retried.nodes, 3);
        assert_eq!(retried.leaf_count, 2);
        let retry_trace = retry_workspace.take_trace();
        assert_eq!(retry_trace.len(), 3);
        assert!(retry_trace.iter().all(|trace| trace.round == 7));
    }

    #[test]
    fn t17_trace_records_actual_arithmetic_ineligible_candidates_and_failures() {
        let (features, gradients, curvatures, spec) = t01_fixture();
        let run = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec,
            u64::MAX,
            9,
        );
        let _built = built_of(run.result);
        assert_eq!(run.trace.len(), 3);
        let root = &run.trace[0];
        assert_eq!(root.round, 9);
        assert_eq!(root.node, 0);
        assert_eq!(root.depth, 0);
        assert_eq!(root.slots, vec![0, 1, 2, 3]);
        assert_eq!(root.rows, vec![0, 1, 2, 3]);
        assert_eq!(root.gradients, vec![0.5, 0.5, -0.5, -0.5]);
        assert_eq!(root.curvatures, vec![0.25, 0.25, 0.25, 0.25]);
        assert_eq!(root.parent_gradient.unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(root.parent_curvature.unwrap().to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            root.parent_denominator.unwrap().to_bits(),
            1.0_f64.to_bits()
        );
        assert_eq!(root.parent_term.unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!(root.features.len(), 1);
        let feature = &root.features[0];
        assert_eq!(feature.feature, 0);
        assert_eq!(feature.sorted_values, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(feature.sorted_slots, vec![0, 1, 2, 3]);
        assert_eq!(feature.actual_comparisons, 4);
        assert_eq!(root.candidates.len(), 3);
        let c0 = &root.candidates[0];
        assert_eq!(c0.feature, 0);
        assert_eq!(c0.boundary, 1);
        assert_eq!(c0.threshold.to_bits(), 0.0_f64.to_bits());
        assert_eq!((c0.left_count, c0.right_count), (1, 3));
        assert_eq!(c0.left_gradient.to_bits(), 0.5_f64.to_bits());
        assert_eq!(c0.left_curvature.to_bits(), 0.25_f64.to_bits());
        assert_eq!(c0.right_gradient.to_bits(), (-0.5_f64).to_bits());
        assert_eq!(c0.right_curvature.to_bits(), 0.75_f64.to_bits());
        assert!(c0.structural_eligible && c0.curvature_eligible);
        assert_eq!(c0.left_denominator.unwrap().to_bits(), 0.25_f64.to_bits());
        assert_eq!(c0.left_term.unwrap().to_bits(), 1.0_f64.to_bits());
        assert_eq!(c0.right_denominator.unwrap().to_bits(), 0.75_f64.to_bits());
        assert_eq!(c0.right_term.unwrap().to_bits(), (1.0_f64 / 3.0).to_bits());
        assert_eq!(
            c0.net_gain.unwrap().to_bits(),
            (0.5_f64 * (1.0 + 1.0 / 3.0)).to_bits()
        );
        let c1 = &root.candidates[1];
        assert_eq!(c1.boundary, 2);
        assert_eq!(c1.threshold.to_bits(), 1.0_f64.to_bits());
        assert_eq!((c1.left_count, c1.right_count), (2, 2));
        assert_eq!(c1.left_gradient.to_bits(), 1.0_f64.to_bits());
        assert_eq!(c1.left_curvature.to_bits(), 0.5_f64.to_bits());
        assert_eq!(c1.right_gradient.to_bits(), (-1.0_f64).to_bits());
        assert_eq!(c1.right_curvature.to_bits(), 0.5_f64.to_bits());
        assert_eq!(c1.left_denominator.unwrap().to_bits(), 0.5_f64.to_bits());
        assert_eq!(c1.left_term.unwrap().to_bits(), 2.0_f64.to_bits());
        assert_eq!(c1.right_denominator.unwrap().to_bits(), 0.5_f64.to_bits());
        assert_eq!(c1.right_term.unwrap().to_bits(), 2.0_f64.to_bits());
        assert_eq!(c1.net_gain.unwrap().to_bits(), 2.0_f64.to_bits());
        let c2 = &root.candidates[2];
        assert_eq!(c2.boundary, 3);
        assert_eq!(c2.threshold.to_bits(), 2.0_f64.to_bits());
        assert_eq!(
            c2.net_gain.unwrap().to_bits(),
            (0.5_f64 * (1.0 / 3.0 + 1.0)).to_bits()
        );
        assert!(root.leaf.is_none());
        assert_eq!(root.winner, Some((0, 1.0, 2.0)));
        assert_eq!(root.actual_candidates, 3);
        assert_eq!(root.actual_sort_comparisons, 4);
        assert_eq!(root.scheduled_node_sort, 8);
        assert_eq!(root.scheduled_candidate_evaluations, 3);
        assert_eq!(root.scheduled_candidate_charge, 72);

        for (index, (slots, leaf_delta)) in [
            (vec![0usize, 1usize], -1.0_f64),
            (vec![2usize, 3usize], 1.0_f64),
        ]
        .into_iter()
        .enumerate()
        {
            let trace = &run.trace[index + 1];
            assert_eq!(trace.round, 9);
            assert_eq!(trace.node, index + 1);
            assert_eq!(trace.depth, 1);
            assert_eq!(trace.slots, slots);
            assert_eq!(trace.rows, slots);
            assert_eq!(trace.gradients.len(), 2);
            assert_eq!(trace.curvatures.len(), 2);
            assert!(
                trace.parent_gradient.is_none()
                    && trace.parent_curvature.is_none()
                    && trace.parent_denominator.is_none()
                    && trace.parent_term.is_none()
            );
            assert!(trace.features.is_empty() && trace.candidates.is_empty());
            let leaf = trace.leaf.as_ref().expect("leaf trace");
            assert!(leaf.curvature.unwrap().is_finite());
            assert_eq!(leaf.denominator.unwrap().to_bits(), 0.5_f64.to_bits());
            assert_eq!(leaf.delta.unwrap().to_bits(), leaf_delta.to_bits());
            assert_eq!(trace.winner, None);
            assert_eq!(trace.actual_candidates, 0);
            assert_eq!(trace.actual_sort_comparisons, 0);
            assert_eq!(trace.scheduled_node_sort, 0);
            assert_eq!(trace.scheduled_candidate_evaluations, 0);
            assert_eq!(trace.scheduled_candidate_charge, 0);
        }

        let ineligible_features = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let ineligible_spec = spec64(1, 2, 2, 0.25, 0.0, 0.0, 0.5);
        let ineligible_run = run_build(
            &ineligible_features,
            &[0, 1, 2, 3],
            &[1.0, 1.0, -1.0, -1.0],
            &[0.1; 4],
            &ineligible_spec,
            u64::MAX,
            0,
        );
        let _ineligible_built = built_of(ineligible_run.result);
        let root = &ineligible_run.trace[0];
        assert_eq!(root.candidates.len(), 3);
        assert!(root.candidates.iter().all(|candidate| {
            candidate.left_denominator.is_none()
                && candidate.left_term.is_none()
                && candidate.right_denominator.is_none()
                && candidate.right_term.is_none()
                && candidate.net_gain.is_none()
                && !candidate.curvature_eligible
        }));
        assert_eq!(root.actual_candidates, 0);
        assert_eq!(root.actual_sort_comparisons, 4);
        assert_eq!(root.scheduled_node_sort, 8);
        assert_eq!(root.scheduled_candidate_charge, 72);
        assert!(root.leaf.is_some());
        assert_eq!(root.winner, None);

        let failing_features = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let failing_spec = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let failing_run = run_build(
            &failing_features,
            &[0, 1, 2, 3],
            &[1.0, -1.0, 1.0e200, -1.0e200],
            &[1.0; 4],
            &failing_spec,
            u64::MAX,
            0,
        );
        assert_numeric_overflow(error_of(failing_run.result), "left gain term");
        let root = &failing_run.trace[0];
        assert_eq!(root.candidates.len(), 3);
        assert!(root.candidates[2].net_gain.is_none());
        assert!(root.winner.is_some());
        assert!(root.leaf.is_none());
    }

    #[test]
    fn cg07_c01_compensated_g_h_statistics_f64() {
        const B_BITS: u64 = 0x3fc0_0000_0000_0000;
        const EPS_BITS: u64 = 0x3c70_0000_0000_0000;
        const B_PLUS_1_ULP: u64 = 0x3fc0_0000_0000_0001;
        const B_PLUS_2_ULP: u64 = 0x3fc0_0000_0000_0002;
        const THREE_EPS: u64 = 0x3c88_0000_0000_0000;
        const FOUR_EPS: u64 = 0x3c90_0000_0000_0000;
        let b = f64::from_bits(B_BITS);
        let eps = f64::from_bits(EPS_BITS);
        let features = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let primary = [b, eps, eps, eps];
        let spec = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let run = run_build(
            &features,
            &[0, 1, 2, 3],
            &primary,
            &primary,
            &spec,
            u64::MAX,
            0,
        );
        let _built = built_of(run.result);
        let root = &run.trace[0];
        assert_eq!(root.parent_gradient.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(root.parent_curvature.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(root.parent_denominator.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_ne!(root.parent_gradient.unwrap().to_bits(), B_BITS);
        assert_ne!(root.parent_curvature.unwrap().to_bits(), B_BITS);

        let c1 = root
            .candidates
            .iter()
            .find(|c| c.feature == 0 && c.boundary == 1)
            .expect("boundary 1");
        assert_eq!(c1.left_gradient.to_bits(), B_BITS);
        assert_eq!(c1.left_curvature.to_bits(), B_BITS);
        assert_eq!(c1.left_denominator.unwrap().to_bits(), B_BITS);
        assert_eq!(c1.right_gradient.to_bits(), THREE_EPS);
        assert_eq!(c1.right_curvature.to_bits(), THREE_EPS);
        assert_eq!(c1.right_denominator.unwrap().to_bits(), THREE_EPS);
        let parent_g = f64::from_bits(root.parent_gradient.unwrap().to_bits());
        let parent_h = f64::from_bits(root.parent_curvature.unwrap().to_bits());
        let left_g = f64::from_bits(c1.left_gradient.to_bits());
        let left_h = f64::from_bits(c1.left_curvature.to_bits());
        assert_eq!((parent_g - left_g).to_bits(), FOUR_EPS);
        assert_eq!((parent_h - left_h).to_bits(), FOUR_EPS);
        assert_ne!((parent_g - left_g).to_bits(), c1.right_gradient.to_bits());
        assert_ne!((parent_h - left_h).to_bits(), c1.right_curvature.to_bits());

        let c3 = root
            .candidates
            .iter()
            .find(|c| c.feature == 0 && c.boundary == 3)
            .expect("boundary 3");
        assert_eq!(c3.left_gradient.to_bits(), B_PLUS_1_ULP);
        assert_eq!(c3.left_curvature.to_bits(), B_PLUS_1_ULP);
        assert_eq!(c3.left_denominator.unwrap().to_bits(), B_PLUS_1_ULP);
        assert_ne!(c3.left_gradient.to_bits(), B_BITS);
        assert_ne!(c3.left_curvature.to_bits(), B_BITS);
        assert_eq!(c3.right_gradient.to_bits(), EPS_BITS);
        assert_eq!(c3.right_curvature.to_bits(), EPS_BITS);

        let mirror = [eps, eps, eps, b];
        let mirror_run = run_build(
            &features,
            &[0, 1, 2, 3],
            &mirror,
            &mirror,
            &spec,
            u64::MAX,
            0,
        );
        let _mirror_built = built_of(mirror_run.result);
        let mirror_root = &mirror_run.trace[0];
        assert_eq!(mirror_root.parent_gradient.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(
            mirror_root.parent_curvature.unwrap().to_bits(),
            B_PLUS_2_ULP
        );
        let mirror_c1 = mirror_root
            .candidates
            .iter()
            .find(|c| c.feature == 0 && c.boundary == 1)
            .expect("mirror boundary 1");
        assert_eq!(mirror_c1.right_gradient.to_bits(), B_PLUS_1_ULP);
        assert_eq!(mirror_c1.right_curvature.to_bits(), B_PLUS_1_ULP);
        assert_eq!(mirror_c1.right_denominator.unwrap().to_bits(), B_PLUS_1_ULP);
        assert_ne!(mirror_c1.right_gradient.to_bits(), B_BITS);
        assert_ne!(mirror_c1.right_curvature.to_bits(), B_BITS);
        let mirror_parent_g = f64::from_bits(mirror_root.parent_gradient.unwrap().to_bits());
        let mirror_parent_h = f64::from_bits(mirror_root.parent_curvature.unwrap().to_bits());
        let mirror_left_g = f64::from_bits(mirror_c1.left_gradient.to_bits());
        let mirror_left_h = f64::from_bits(mirror_c1.left_curvature.to_bits());
        assert_eq!((mirror_parent_g - mirror_left_g).to_bits(), B_PLUS_2_ULP);
        assert_eq!((mirror_parent_h - mirror_left_h).to_bits(), B_PLUS_2_ULP);
        assert_ne!(
            (mirror_parent_g - mirror_left_g).to_bits(),
            mirror_c1.right_gradient.to_bits()
        );
        assert_ne!(
            (mirror_parent_h - mirror_left_h).to_bits(),
            mirror_c1.right_curvature.to_bits()
        );

        let leaf_spec = spec64(0, 1, 1, 0.0, 0.0, 0.0, 0.5);
        let leaf_run = run_build(
            &features,
            &[0, 1, 2, 3],
            &primary,
            &primary,
            &leaf_spec,
            u64::MAX,
            0,
        );
        let leaf_built = built_of(leaf_run.result);
        let leaf = leaf_run.trace[0].leaf.as_ref().expect("leaf trace");
        assert_eq!(leaf.gradient.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(leaf.curvature.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(leaf.denominator.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(leaf.delta.unwrap().to_bits(), (-0.5_f64).to_bits());
        assert_ne!(leaf.gradient.unwrap().to_bits(), B_BITS);
        assert_ne!(leaf.curvature.unwrap().to_bits(), B_BITS);
        match &leaf_built.tree.nodes()[0] {
            DecisionTreeNode64::Leaf { value } => {
                assert_eq!(value.to_bits(), (-0.5_f64).to_bits());
            }
            other => panic!("expected leaf, got {other:?}"),
        }

        let unit_gradient = [1.0, 0.0, 0.0, 0.0];
        let h_run = run_build(
            &features,
            &[0, 1, 2, 3],
            &unit_gradient,
            &primary,
            &leaf_spec,
            u64::MAX,
            0,
        );
        let h_built = built_of(h_run.result);
        let h_leaf = h_run.trace[0].leaf.as_ref().expect("leaf trace");
        assert_eq!(h_leaf.curvature.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(h_leaf.denominator.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(h_leaf.delta.unwrap().to_bits(), 0xc00f_ffff_ffff_fffc);
        assert_ne!(h_leaf.delta.unwrap().to_bits(), 0xc010_0000_0000_0000);
        match &h_built.tree.nodes()[0] {
            DecisionTreeNode64::Leaf { value } => {
                assert_eq!(value.to_bits(), 0xc00f_ffff_ffff_fffc);
            }
            other => panic!("expected leaf, got {other:?}"),
        }
    }

    #[test]
    fn cg07_c01_compensated_g_h_statistics_f32() {
        const B_BITS: u32 = 0x3e00_0000;
        const EPS_BITS: u32 = 0x3200_0000;
        const B_PLUS_1_ULP: u32 = 0x3e00_0001;
        const B_PLUS_2_ULP: u32 = 0x3e00_0002;
        const THREE_EPS: u32 = 0x32c0_0000;
        const FOUR_EPS: u32 = 0x3300_0000;
        let b = f32::from_bits(B_BITS);
        let eps = f32::from_bits(EPS_BITS);
        let features = vectors32(&[0.0, 1.0, 2.0, 3.0]);
        let primary = [b, eps, eps, eps];
        let spec = spec32(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let run = run_build(
            &features,
            &[0, 1, 2, 3],
            &primary,
            &primary,
            &spec,
            u64::MAX,
            0,
        );
        let _built = built_of(run.result);
        let root = &run.trace[0];
        assert_eq!(root.parent_gradient.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(root.parent_curvature.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(root.parent_denominator.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_ne!(root.parent_gradient.unwrap().to_bits(), B_BITS);
        assert_ne!(root.parent_curvature.unwrap().to_bits(), B_BITS);

        let c1 = root
            .candidates
            .iter()
            .find(|c| c.feature == 0 && c.boundary == 1)
            .expect("boundary 1");
        assert_eq!(c1.left_gradient.to_bits(), B_BITS);
        assert_eq!(c1.left_curvature.to_bits(), B_BITS);
        assert_eq!(c1.left_denominator.unwrap().to_bits(), B_BITS);
        assert_eq!(c1.right_gradient.to_bits(), THREE_EPS);
        assert_eq!(c1.right_curvature.to_bits(), THREE_EPS);
        assert_eq!(c1.right_denominator.unwrap().to_bits(), THREE_EPS);
        let parent_g = f32::from_bits(root.parent_gradient.unwrap().to_bits());
        let parent_h = f32::from_bits(root.parent_curvature.unwrap().to_bits());
        let left_g = f32::from_bits(c1.left_gradient.to_bits());
        let left_h = f32::from_bits(c1.left_curvature.to_bits());
        assert_eq!((parent_g - left_g).to_bits(), FOUR_EPS);
        assert_eq!((parent_h - left_h).to_bits(), FOUR_EPS);
        assert_ne!((parent_g - left_g).to_bits(), c1.right_gradient.to_bits());
        assert_ne!((parent_h - left_h).to_bits(), c1.right_curvature.to_bits());

        let c3 = root
            .candidates
            .iter()
            .find(|c| c.feature == 0 && c.boundary == 3)
            .expect("boundary 3");
        assert_eq!(c3.left_gradient.to_bits(), B_PLUS_1_ULP);
        assert_eq!(c3.left_curvature.to_bits(), B_PLUS_1_ULP);
        assert_eq!(c3.left_denominator.unwrap().to_bits(), B_PLUS_1_ULP);
        assert_ne!(c3.left_gradient.to_bits(), B_BITS);
        assert_ne!(c3.left_curvature.to_bits(), B_BITS);
        assert_eq!(c3.right_gradient.to_bits(), EPS_BITS);
        assert_eq!(c3.right_curvature.to_bits(), EPS_BITS);

        let mirror = [eps, eps, eps, b];
        let mirror_run = run_build(
            &features,
            &[0, 1, 2, 3],
            &mirror,
            &mirror,
            &spec,
            u64::MAX,
            0,
        );
        let _mirror_built = built_of(mirror_run.result);
        let mirror_root = &mirror_run.trace[0];
        assert_eq!(mirror_root.parent_gradient.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(
            mirror_root.parent_curvature.unwrap().to_bits(),
            B_PLUS_2_ULP
        );
        let mirror_c1 = mirror_root
            .candidates
            .iter()
            .find(|c| c.feature == 0 && c.boundary == 1)
            .expect("mirror boundary 1");
        assert_eq!(mirror_c1.right_gradient.to_bits(), B_PLUS_1_ULP);
        assert_eq!(mirror_c1.right_curvature.to_bits(), B_PLUS_1_ULP);
        assert_eq!(mirror_c1.right_denominator.unwrap().to_bits(), B_PLUS_1_ULP);
        assert_ne!(mirror_c1.right_gradient.to_bits(), B_BITS);
        assert_ne!(mirror_c1.right_curvature.to_bits(), B_BITS);
        let mirror_parent_g = f32::from_bits(mirror_root.parent_gradient.unwrap().to_bits());
        let mirror_parent_h = f32::from_bits(mirror_root.parent_curvature.unwrap().to_bits());
        let mirror_left_g = f32::from_bits(mirror_c1.left_gradient.to_bits());
        let mirror_left_h = f32::from_bits(mirror_c1.left_curvature.to_bits());
        assert_eq!((mirror_parent_g - mirror_left_g).to_bits(), B_PLUS_2_ULP);
        assert_eq!((mirror_parent_h - mirror_left_h).to_bits(), B_PLUS_2_ULP);
        assert_ne!(
            (mirror_parent_g - mirror_left_g).to_bits(),
            mirror_c1.right_gradient.to_bits()
        );
        assert_ne!(
            (mirror_parent_h - mirror_left_h).to_bits(),
            mirror_c1.right_curvature.to_bits()
        );

        let leaf_spec = spec32(0, 1, 1, 0.0, 0.0, 0.0, 0.5);
        let leaf_run = run_build(
            &features,
            &[0, 1, 2, 3],
            &primary,
            &primary,
            &leaf_spec,
            u64::MAX,
            0,
        );
        let leaf_built = built_of(leaf_run.result);
        let leaf = leaf_run.trace[0].leaf.as_ref().expect("leaf trace");
        assert_eq!(leaf.gradient.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(leaf.curvature.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(leaf.denominator.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(leaf.delta.unwrap().to_bits(), (-0.5_f32).to_bits());
        assert_ne!(leaf.gradient.unwrap().to_bits(), B_BITS);
        assert_ne!(leaf.curvature.unwrap().to_bits(), B_BITS);
        match &leaf_built.tree.nodes()[0] {
            DecisionTreeNode::Leaf { value } => {
                assert_eq!(value.to_bits(), (-0.5_f32).to_bits());
            }
            other => panic!("expected leaf, got {other:?}"),
        }

        let unit_gradient = [1.0, 0.0, 0.0, 0.0];
        let h_run = run_build(
            &features,
            &[0, 1, 2, 3],
            &unit_gradient,
            &primary,
            &leaf_spec,
            u64::MAX,
            0,
        );
        let h_built = built_of(h_run.result);
        let h_leaf = h_run.trace[0].leaf.as_ref().expect("leaf trace");
        assert_eq!(h_leaf.curvature.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(h_leaf.denominator.unwrap().to_bits(), B_PLUS_2_ULP);
        assert_eq!(h_leaf.delta.unwrap().to_bits(), 0xc07f_fffc);
        assert_ne!(h_leaf.delta.unwrap().to_bits(), 0xc080_0000);
        match &h_built.tree.nodes()[0] {
            DecisionTreeNode::Leaf { value } => {
                assert_eq!(value.to_bits(), 0xc07f_fffc);
            }
            other => panic!("expected leaf, got {other:?}"),
        }
    }

    #[derive(Clone, Copy)]
    enum C03Mode {
        Variable,
        Count,
        Quarter,
    }

    fn c03_h64(values: &[f64], mode: C03Mode) -> f64 {
        match mode {
            C03Mode::Variable => {
                let mut sum = 0.0;
                for &value in values {
                    sum += value;
                }
                sum
            }
            C03Mode::Count => values.len() as f64,
            C03Mode::Quarter => 0.25 * values.len() as f64,
        }
    }

    fn c03_gains64(gradients: &[f64], curvatures: &[f64], mode: C03Mode) -> [f64; 3] {
        let mut out = [0.0; 3];
        let parent_g: f64 = gradients.iter().sum();
        let parent_h = c03_h64(curvatures, mode);
        let parent_term = parent_g * parent_g / parent_h;
        for boundary in 1..4 {
            let left_g: f64 = gradients[..boundary].iter().sum();
            let left_h = c03_h64(&curvatures[..boundary], mode);
            let right_g: f64 = gradients[boundary..].iter().sum();
            let right_h = c03_h64(&curvatures[boundary..], mode);
            out[boundary - 1] =
                0.5 * ((left_g * left_g / left_h + right_g * right_g / right_h) - parent_term);
        }
        out
    }

    fn c03_h32(values: &[f32], mode: C03Mode) -> f32 {
        match mode {
            C03Mode::Variable => {
                let mut sum = 0.0;
                for &value in values {
                    sum += value;
                }
                sum
            }
            C03Mode::Count => values.len() as f32,
            C03Mode::Quarter => 0.25 * values.len() as f32,
        }
    }

    fn c03_gains32(gradients: &[f32], curvatures: &[f32], mode: C03Mode) -> [f32; 3] {
        let mut out = [0.0; 3];
        let parent_g: f32 = gradients.iter().sum();
        let parent_h = c03_h32(curvatures, mode);
        let parent_term = parent_g * parent_g / parent_h;
        for boundary in 1..4 {
            let left_g: f32 = gradients[..boundary].iter().sum();
            let left_h = c03_h32(&curvatures[..boundary], mode);
            let right_g: f32 = gradients[boundary..].iter().sum();
            let right_h = c03_h32(&curvatures[boundary..], mode);
            out[boundary - 1] =
                0.5 * ((left_g * left_g / left_h + right_g * right_g / right_h) - parent_term);
        }
        out
    }

    fn c03_winner<T: PartialOrd + Copy>(gains: &[T; 3]) -> usize {
        let mut winner = 0;
        for index in 1..3 {
            if gains[index] > gains[winner] {
                winner = index;
            }
        }
        winner
    }

    #[test]
    fn cg07_c03_variable_curvature_winner_switch_f64_f32() {
        let features64 = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let margins64 = [-4.0_f64, -4.0, -4.0, -3.0];
        let labels = [false, false, true, false];
        let mut gradients64 = Vec::new();
        let mut curvatures64 = Vec::new();
        for (&margin, &label) in margins64.iter().zip(labels.iter()) {
            let state = evaluate_stable::<f64>(margin, label).expect("stable f64 statistics");
            gradients64.push(state.g);
            curvatures64.push(state.h);
        }
        let spec = spec64(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let run64 = run_build(
            &features64,
            &[0, 1, 2, 3],
            &gradients64,
            &curvatures64,
            &spec,
            u64::MAX,
            0,
        );
        let built64 = built_of(run64.result);
        let variable64 = c03_gains64(&gradients64, &curvatures64, C03Mode::Variable);
        let count64 = c03_gains64(&gradients64, &curvatures64, C03Mode::Count);
        let quarter64 = c03_gains64(&gradients64, &curvatures64, C03Mode::Quarter);
        assert_eq!(c03_winner(&variable64), 2);
        assert_eq!(c03_winner(&count64), 1);
        assert_eq!(c03_winner(&quarter64), 1);
        let root64 = &run64.trace[0];
        assert_eq!(root64.candidates.len(), 3);
        for (index, candidate) in root64.candidates.iter().enumerate() {
            assert_eq!(candidate.feature, 0);
            assert_eq!(candidate.boundary, index + 1);
            assert_eq!(candidate.threshold.to_bits(), (index as f64).to_bits());
            assert_eq!(candidate.left_count, index + 1);
            assert_eq!(candidate.right_count, 3 - index);
            let net = candidate.net_gain.expect("positive gain");
            assert!(net > 0.0);
            assert!((net - variable64[index]).abs() <= 1.0e-10 * variable64[index].abs().max(1.0));
        }
        let winner64 = built64.winner.expect("winner");
        assert_eq!(winner64.0, 0);
        assert_eq!(winner64.1.to_bits(), 2.0_f64.to_bits());
        assert!((winner64.2 - variable64[2]).abs() <= 1.0e-10 * variable64[2].abs().max(1.0));
        match &built64.tree.nodes()[0] {
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                assert_eq!(*feature_index, 0);
                assert_eq!(threshold.to_bits(), 2.0_f64.to_bits());
                assert_eq!((*left, *right), (1, 2));
            }
            other => panic!("expected root split, got {other:?}"),
        }
        let ranges64: Vec<(usize, usize)> = run64
            .leaves
            .iter()
            .map(|&(start, end, _)| (start, end))
            .collect();
        assert_eq!(ranges64, vec![(0, 3), (3, 4)]);
        let count_ranges = vec![(0, 2), (2, 4)];
        assert_ne!(ranges64, count_ranges);

        let features32 = vectors32(&[0.0, 1.0, 2.0, 3.0]);
        let margins32 = [-4.0_f32, -4.0, -4.0, -3.0];
        let mut gradients32 = Vec::new();
        let mut curvatures32 = Vec::new();
        for (&margin, &label) in margins32.iter().zip(labels.iter()) {
            let state = evaluate_stable::<f32>(margin, label).expect("stable f32 statistics");
            gradients32.push(state.g);
            curvatures32.push(state.h);
        }
        let spec32 = spec32(1, 2, 1, 0.0, 0.0, 0.0, 0.5);
        let run32 = run_build(
            &features32,
            &[0, 1, 2, 3],
            &gradients32,
            &curvatures32,
            &spec32,
            u64::MAX,
            0,
        );
        let built32 = built_of(run32.result);
        let variable32 = c03_gains32(&gradients32, &curvatures32, C03Mode::Variable);
        let count32 = c03_gains32(&gradients32, &curvatures32, C03Mode::Count);
        let quarter32 = c03_gains32(&gradients32, &curvatures32, C03Mode::Quarter);
        assert_eq!(c03_winner(&variable32), 2);
        assert_eq!(c03_winner(&count32), 1);
        assert_eq!(c03_winner(&quarter32), 1);
        let root32 = &run32.trace[0];
        assert_eq!(root32.candidates.len(), 3);
        for (index, candidate) in root32.candidates.iter().enumerate() {
            assert_eq!(candidate.feature, 0);
            assert_eq!(candidate.boundary, index + 1);
            assert_eq!(candidate.threshold.to_bits(), (index as f32).to_bits());
            assert_eq!(candidate.left_count, index + 1);
            assert_eq!(candidate.right_count, 3 - index);
            let net = candidate.net_gain.expect("positive gain");
            assert!(net > 0.0);
            assert!((net - variable32[index]).abs() <= 1.0e-4 * variable32[index].abs().max(1.0));
        }
        let winner32 = built32.winner.expect("winner");
        assert_eq!(winner32.0, 0);
        assert_eq!(winner32.1.to_bits(), 2.0_f32.to_bits());
        assert!((winner32.2 - variable32[2]).abs() <= 1.0e-4 * variable32[2].abs().max(1.0));
        match &built32.tree.nodes()[0] {
            DecisionTreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                assert_eq!(*feature_index, 0);
                assert_eq!(threshold.to_bits(), 2.0_f32.to_bits());
                assert_eq!((*left, *right), (1, 2));
            }
            other => panic!("expected root split, got {other:?}"),
        }
        let ranges32: Vec<(usize, usize)> = run32
            .leaves
            .iter()
            .map(|&(start, end, _)| (start, end))
            .collect();
        assert_eq!(ranges32, vec![(0, 3), (3, 4)]);
        assert_ne!(ranges32, count_ranges);
    }

    #[test]
    fn cg07_c04_constrained_leaf_budget_bfs_f64() {
        let features = vectors64(&[0.0, 1.0, 2.0, 3.0]);
        let gradients = [0.5_f64, 0.25, -0.25, -0.5];
        let curvatures = [0.25_f64; 4];
        let spec3 = spec64(2, 3, 1, 0.0, 0.0, 0.0, 0.5);
        let run3 = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec3,
            228,
            0,
        );
        let built3 = built_of(run3.result);
        assert_eq!(built3.nodes, 5);
        assert_eq!(built3.leaf_count, 3);
        let winner3 = built3.winner.expect("root winner");
        assert_eq!(winner3.0, 0);
        assert_eq!(winner3.1.to_bits(), 1.0_f64.to_bits());
        assert_eq!(winner3.2.to_bits(), (9.0_f64 / 8.0_f64).to_bits());
        assert_eq!(run3.charged, 228);
        assert_eq!(run3.row_visits, 22);
        let debits3: Vec<(&'static str, u64)> = run3
            .debit_trace
            .iter()
            .map(|record| (record.phase, record.amount))
            .collect();
        assert_eq!(
            debits3,
            vec![
                ("search", 124),
                ("partition", 12),
                ("search", 56),
                ("partition", 6),
                ("leaf", 8),
                ("leaf", 6),
                ("leaf", 6),
                ("flatten", 10),
            ]
        );
        assert!(run3.debit_trace.iter().all(|record| !record.failed));
        let nodes3 = built3.tree.nodes();
        assert_eq!(nodes3.len(), 5);
        assert_eq!(
            nodes3[0],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 1.0,
                left: 1,
                right: 4,
            }
        );
        assert_eq!(
            nodes3[1],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 0.0,
                left: 2,
                right: 3,
            }
        );
        assert_eq!(nodes3[2], DecisionTreeNode64::Leaf { value: -1.0 });
        assert_eq!(nodes3[3], DecisionTreeNode64::Leaf { value: -0.5 });
        assert_eq!(nodes3[4], DecisionTreeNode64::Leaf { value: 0.75 });
        assert_eq!(
            run3.leaves,
            vec![(2, 4, 0.75_f64), (0, 1, -1.0_f64), (1, 2, -0.5_f64),]
        );
        assert_eq!(route64(&built3.tree, 0.0), -1.0);
        assert_eq!(route64(&built3.tree, 1.0), -0.5);
        assert_eq!(route64(&built3.tree, 2.0), 0.75);
        assert_eq!(route64(&built3.tree, 3.0), 0.75);
        let node_ids3: Vec<usize> = run3.trace.iter().map(|trace| trace.node).collect();
        assert_eq!(node_ids3, vec![0, 1, 2, 3, 4]);
        let depths3: Vec<usize> = run3.trace.iter().map(|trace| trace.depth).collect();
        assert_eq!(depths3, vec![0, 1, 1, 2, 2]);
        assert_eq!(run3.trace[1].winner.map(|w| (w.0, w.1)), Some((0, 0.0)));
        assert_eq!(
            run3.trace[1].winner.expect("left winner").2.to_bits(),
            (1.0_f64 / 16.0_f64).to_bits()
        );
        assert!(run3.trace[2].features.is_empty());
        assert!(run3.trace[2].candidates.is_empty());
        assert_eq!(run3.trace[2].scheduled_node_sort, 0);
        assert_eq!(run3.trace[2].scheduled_candidate_evaluations, 0);
        assert_eq!(run3.trace[2].scheduled_candidate_charge, 0);
        let right_leaf3 = run3.trace[2].leaf.as_ref().expect("right leaf trace");
        assert_eq!(right_leaf3.delta.unwrap().to_bits(), 0.75_f64.to_bits());
        assert_eq!(
            run3.debit_trace
                .iter()
                .filter(|record| record.phase == "search")
                .count(),
            2
        );

        let spec4 = spec64(2, 4, 1, 0.0, 0.0, 0.0, 0.5);
        let run4 = run_build(
            &features,
            &[0, 1, 2, 3],
            &gradients,
            &curvatures,
            &spec4,
            298,
            0,
        );
        let built4 = built_of(run4.result);
        assert_eq!(built4.nodes, 7);
        assert_eq!(built4.leaf_count, 4);
        assert_eq!(run4.charged, 298);
        assert_eq!(run4.row_visits, 28);
        let debits4: Vec<(&'static str, u64)> = run4
            .debit_trace
            .iter()
            .map(|record| (record.phase, record.amount))
            .collect();
        assert_eq!(
            debits4,
            vec![
                ("search", 124),
                ("partition", 12),
                ("search", 56),
                ("partition", 6),
                ("search", 56),
                ("partition", 6),
                ("leaf", 6),
                ("leaf", 6),
                ("leaf", 6),
                ("leaf", 6),
                ("flatten", 14),
            ]
        );
        let nodes4 = built4.tree.nodes();
        assert_eq!(nodes4.len(), 7);
        assert_eq!(
            nodes4[0],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 1.0,
                left: 1,
                right: 4,
            }
        );
        assert_eq!(
            nodes4[1],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 0.0,
                left: 2,
                right: 3,
            }
        );
        assert_eq!(nodes4[2], DecisionTreeNode64::Leaf { value: -1.0 });
        assert_eq!(nodes4[3], DecisionTreeNode64::Leaf { value: -0.5 });
        assert_eq!(
            nodes4[4],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 2.0,
                left: 5,
                right: 6,
            }
        );
        assert_eq!(nodes4[5], DecisionTreeNode64::Leaf { value: 0.5 });
        assert_eq!(nodes4[6], DecisionTreeNode64::Leaf { value: 1.0 });
        assert_eq!(
            run4.leaves,
            vec![
                (0, 1, -1.0_f64),
                (1, 2, -0.5_f64),
                (2, 3, 0.5_f64),
                (3, 4, 1.0_f64),
            ]
        );
        assert_eq!(
            run4.debit_trace
                .iter()
                .filter(|record| record.phase == "search")
                .count(),
            3
        );
    }

    #[test]
    fn cg07_c04_deeper_constrained_bfs_dfs_witness_f64() {
        let features = vectors64(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let gradients = [8.0_f64, 4.0, 2.0, 1.0, -1.0, -2.0, -4.0, -8.0];
        let curvatures = [0.25_f64; 8];
        let spec = spec64(3, 4, 1, 0.0, 0.0, 0.0, 0.5);
        let run = run_build(
            &features,
            &[0, 1, 2, 3, 4, 5, 6, 7],
            &gradients,
            &curvatures,
            &spec,
            606,
            0,
        );
        let built = built_of(run.result);
        assert_eq!(built.nodes, 7);
        assert_eq!(built.leaf_count, 4);
        let winner = built.winner.expect("root winner");
        assert_eq!(winner.0, 0);
        assert_eq!(winner.1.to_bits(), 3.0_f64.to_bits());
        assert_eq!(winner.2.to_bits(), 225.0_f64.to_bits());
        assert_eq!(run.charged, 606);
        assert_eq!(run.row_visits, 56);
        let debits: Vec<(&'static str, u64)> = run
            .debit_trace
            .iter()
            .map(|record| (record.phase, record.amount))
            .collect();
        assert_eq!(
            debits,
            vec![
                ("search", 264),
                ("partition", 24),
                ("search", 124),
                ("partition", 12),
                ("search", 124),
                ("partition", 12),
                ("leaf", 6),
                ("leaf", 10),
                ("leaf", 10),
                ("leaf", 6),
                ("flatten", 14),
            ]
        );
        let nodes = built.tree.nodes();
        assert_eq!(nodes.len(), 7);
        assert_eq!(
            nodes[0],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 3.0,
                left: 1,
                right: 4,
            }
        );
        assert_eq!(
            nodes[1],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 0.0,
                left: 2,
                right: 3,
            }
        );
        assert_eq!(nodes[2], DecisionTreeNode64::Leaf { value: -16.0_f64 });
        match &nodes[3] {
            DecisionTreeNode64::Leaf { value } => {
                assert_eq!(value.to_bits(), 0xc012_aaaa_aaaa_aaab);
            }
            other => panic!("expected leaf, got {other:?}"),
        }
        assert_eq!(
            nodes[4],
            DecisionTreeNode64::Split {
                feature_index: 0,
                threshold: 6.0,
                left: 5,
                right: 6,
            }
        );
        match &nodes[5] {
            DecisionTreeNode64::Leaf { value } => {
                assert_eq!(value.to_bits(), 0x4012_aaaa_aaaa_aaab);
            }
            other => panic!("expected leaf, got {other:?}"),
        }
        assert_eq!(nodes[6], DecisionTreeNode64::Leaf { value: 16.0 });
        assert_eq!(
            run.leaves,
            vec![
                (0, 1, -16.0_f64),
                (1, 4, -4.666_666_666_666_667_f64),
                (4, 7, 4.666_666_666_666_667_f64),
                (7, 8, 16.0_f64),
            ]
        );
        let node_ids: Vec<usize> = run.trace.iter().map(|trace| trace.node).collect();
        assert_eq!(node_ids, vec![0, 1, 2, 3, 4, 5, 6]);
        let depths: Vec<usize> = run.trace.iter().map(|trace| trace.depth).collect();
        assert_eq!(depths, vec![0, 1, 1, 2, 2, 2, 2]);
        assert_eq!(run.trace[1].winner.map(|w| (w.0, w.1)), Some((0, 0.0)));
        assert_eq!(run.trace[2].winner.map(|w| (w.0, w.1)), Some((0, 6.0)));
        assert_eq!(route64(&built.tree, 0.0).to_bits(), (-16.0_f64).to_bits());
        for x in [1.0_f64, 2.0, 3.0] {
            assert_eq!(route64(&built.tree, x).to_bits(), 0xc012_aaaa_aaaa_aaab);
        }
        for x in [4.0_f64, 5.0, 6.0] {
            assert_eq!(route64(&built.tree, x).to_bits(), 0x4012_aaaa_aaaa_aaab);
        }
        assert_eq!(route64(&built.tree, 7.0).to_bits(), 16.0_f64.to_bits());
    }
}
