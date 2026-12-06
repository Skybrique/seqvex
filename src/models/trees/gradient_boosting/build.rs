//! Deterministic depth-wise boosted-tree construction.

use std::cmp::Ordering;
use std::fmt;
use std::mem::size_of;

use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};
use crate::models::trees::support;

use super::error::GradientBoostingError;
use super::row::FeatureRow;
use super::scoring::{CompensatedSum, Scalar, leaf_delta, split_gain};
use super::spec::GradientBoostingSpec;
use super::work::{self, WorkLedger};

pub(crate) trait Profile: Scalar {
    type Node: Clone + fmt::Debug;
    type Tree;

    const MODEL_FIXED_BYTES: usize;

    fn make_split(feature: usize, threshold: Self, left: usize, right: usize) -> Self::Node;
    fn make_leaf(delta: Self) -> Self::Node;
    fn make_tree(dimension: usize, nodes: Vec<Self::Node>) -> Self::Tree;
    fn node_size() -> usize;
    fn node_capacity(tree: &Self::Tree) -> usize;
}

impl Profile for f64 {
    type Node = DecisionTreeNode64;
    type Tree = DecisionTree64;

    const MODEL_FIXED_BYTES: usize = size_of::<super::fit::GradientBoosting64>();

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

    fn node_size() -> usize {
        size_of::<Self::Node>()
    }

    fn node_capacity(tree: &Self::Tree) -> usize {
        tree.node_capacity()
    }
}

impl Profile for f32 {
    type Node = DecisionTreeNode;
    type Tree = DecisionTree;

    const MODEL_FIXED_BYTES: usize = size_of::<super::fit::GradientBoosting>();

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

    fn node_size() -> usize {
        size_of::<Self::Node>()
    }

    fn node_capacity(tree: &Self::Tree) -> usize {
        tree.node_capacity()
    }
}

pub(crate) struct LeafRange<P> {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) delta: P,
}

pub(crate) struct BuiltTree<P: Profile> {
    pub(crate) tree: P::Tree,
    pub(crate) nodes: usize,
    pub(crate) leaf_count: usize,
    pub(crate) actual_candidates: u64,
    pub(crate) scheduled_candidates: u64,
    pub(crate) scheduled_candidate_evaluations: u64,
    pub(crate) actual_node_sort: u64,
    pub(crate) scheduled_node_sort: u64,
    pub(crate) actual_flatten_visits: u64,
    pub(crate) scheduled_flatten_visits: u64,
    pub(crate) winner: Option<(usize, P, P)>,
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct CandidateRecord<P> {
    pub(crate) feature: usize,
    pub(crate) threshold: P,
    pub(crate) boundary: usize,
    pub(crate) left_count: usize,
    pub(crate) right_count: usize,
    pub(crate) left_rows: Vec<usize>,
    pub(crate) right_rows: Vec<usize>,
    pub(crate) gain: P,
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct NodeTrace<P> {
    pub(crate) round: usize,
    pub(crate) node: usize,
    pub(crate) rows: Vec<usize>,
    pub(crate) gradients: Vec<P>,
    pub(crate) candidates: Vec<CandidateRecord<P>>,
    pub(crate) winner: Option<(usize, P, P)>,
}

pub(crate) struct BuildWorkspace<P: Profile> {
    arena: Vec<ArenaNode<P>>,
    queue: Vec<Task>,
    leaves: Vec<LeafRange<P>>,
    order: Vec<usize>,
    stack: Vec<(usize, usize)>,
    final_index: Vec<usize>,
    visited: Vec<bool>,
    max_nodes: usize,
    #[cfg(test)]
    trace: Vec<NodeTrace<P>>,
    #[cfg(test)]
    round: usize,
}

impl<P: Profile> BuildWorkspace<P> {
    pub(crate) fn new(max_leaves: usize) -> Result<Self, GradientBoostingError> {
        let max_nodes = max_leaves
            .checked_mul(2)
            .and_then(|value| value.checked_sub(1))
            .ok_or(GradientBoostingError::NumericOverflow {
                phase: "tree node capacity",
            })?;
        let mut arena = Vec::new();
        arena
            .try_reserve_exact(max_nodes)
            .map_err(|_| GradientBoostingError::AllocationFailed)?;
        let mut queue = Vec::new();
        queue
            .try_reserve_exact(max_nodes)
            .map_err(|_| GradientBoostingError::AllocationFailed)?;
        let mut leaves = Vec::new();
        leaves
            .try_reserve_exact(max_leaves)
            .map_err(|_| GradientBoostingError::AllocationFailed)?;
        let mut order = Vec::new();
        order
            .try_reserve_exact(max_nodes)
            .map_err(|_| GradientBoostingError::AllocationFailed)?;
        let mut stack = Vec::new();
        stack
            .try_reserve_exact(max_nodes)
            .map_err(|_| GradientBoostingError::AllocationFailed)?;
        let mut final_index = Vec::new();
        final_index
            .try_reserve_exact(max_nodes)
            .map_err(|_| GradientBoostingError::AllocationFailed)?;
        let mut visited = Vec::new();
        visited
            .try_reserve_exact(max_nodes)
            .map_err(|_| GradientBoostingError::AllocationFailed)?;
        Ok(Self {
            arena,
            queue,
            leaves,
            order,
            stack,
            final_index,
            visited,
            max_nodes,
            #[cfg(test)]
            trace: Vec::new(),
            #[cfg(test)]
            round: 0,
        })
    }

    fn clear(&mut self) {
        self.arena.clear();
        self.queue.clear();
        self.leaves.clear();
        self.order.clear();
        self.stack.clear();
        self.final_index.clear();
        self.visited.clear();
        #[cfg(test)]
        self.trace.clear();
    }

    #[cfg(test)]
    pub(crate) fn begin_round(&mut self, round: usize) {
        self.round = round;
        self.trace.clear();
    }

    #[cfg(test)]
    pub(crate) fn take_trace(&mut self) -> Vec<NodeTrace<P>> {
        std::mem::take(&mut self.trace)
    }

    pub(crate) fn leaves(&self) -> &[LeafRange<P>] {
        &self.leaves
    }

    pub(crate) fn logical_bytes(&self) -> usize {
        self.arena.capacity() * size_of::<ArenaNode<P>>()
            + self.queue.capacity() * size_of::<Task>()
            + self.leaves.capacity() * size_of::<LeafRange<P>>()
            + (self.order.capacity() + self.final_index.capacity()) * size_of::<usize>()
            + self.stack.capacity() * size_of::<(usize, usize)>()
            + self.visited.capacity() * size_of::<bool>()
            + self.max_nodes * size_of::<P::Node>()
    }
}

pub(crate) fn workspace_bytes<P: Profile>(max_leaves: usize) -> Option<usize> {
    let max_nodes = max_leaves.checked_mul(2)?.checked_sub(1)?;
    max_nodes
        .checked_mul(size_of::<ArenaNode<P>>())?
        .checked_add(max_nodes.checked_mul(size_of::<Task>())?)?
        .checked_add(max_leaves.checked_mul(size_of::<LeafRange<P>>())?)?
        .checked_add(max_nodes.checked_mul(2 * size_of::<usize>())?)?
        .checked_add(max_nodes.checked_mul(size_of::<(usize, usize)>())?)?
        .checked_add(max_nodes.checked_mul(size_of::<bool>())?)?
        .checked_add(max_nodes.checked_mul(size_of::<P::Node>())?)
}

#[derive(Debug, Clone, Copy)]
enum ArenaNode<P> {
    Placeholder,
    Split {
        feature: usize,
        threshold: P,
        left: usize,
        right: usize,
    },
    Leaf {
        delta: P,
    },
}

#[derive(Debug, Clone, Copy)]
struct Task {
    node: usize,
    start: usize,
    end: usize,
    depth: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_tree<P: Profile, R: FeatureRow<P>>(
    features: &[R],
    eligible_slots: &[usize],
    gradients: &[P],
    spec: &GradientBoostingSpec<P>,
    slot_order: &mut [usize],
    partition_scratch: &mut [usize],
    gather: &mut [(P, usize)],
    sort_scratch: &mut [(P, usize)],
    prefix: &mut [CompensatedSum<P>],
    suffix: &mut [CompensatedSum<P>],
    workspace: &mut BuildWorkspace<P>,
    ledger: &mut WorkLedger,
) -> Result<BuiltTree<P>, GradientBoostingError> {
    workspace.clear();
    let rows = slot_order.len();
    let dimension = features.first().map_or(0, FeatureRow::width);

    workspace.arena.push(ArenaNode::Placeholder);
    workspace.queue.push(Task {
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

    while head < workspace.queue.len() {
        let task = workspace.queue[head];
        head += 1;
        let count = task.end - task.start;
        let can_search = task.depth < spec.max_depth
            && spec.min_samples_leaf <= count / 2
            && leaf_count < spec.max_leaves;

        if !can_search {
            finalize_leaf::<P>(
                &mut workspace.arena,
                &mut workspace.leaves,
                task.node,
                task.start,
                task.end,
                &slot_order[task.start..task.end],
                gradients,
                spec,
                count,
                ledger,
            )?;
            continue;
        }

        #[cfg(test)]
        let mut node_trace = NodeTrace {
            round: workspace.round,
            node: task.node,
            rows: slot_order[task.start..task.end]
                .iter()
                .map(|&slot| eligible_slots[slot])
                .collect(),
            gradients: slot_order[task.start..task.end]
                .iter()
                .map(|&slot| gradients[slot])
                .collect(),
            candidates: Vec::new(),
            winner: None,
        };

        let reserve = work::search_reserve(dimension, count).ok_or(
            GradientBoostingError::NumericOverflow {
                phase: "search reserve",
            },
        )?;
        ledger.debit(reserve, "search")?;
        ledger.add_row_visits(count);
        scheduled_node_sort =
            scheduled_node_sort.saturating_add(dimension as u64 * work::sort_charge(count));
        let scheduled_node_candidates =
            (dimension as u64).saturating_mul(count.saturating_sub(1) as u64);
        scheduled_candidate_evaluations =
            scheduled_candidate_evaluations.saturating_add(scheduled_node_candidates);
        scheduled_candidates = scheduled_candidates
            .saturating_add(scheduled_node_candidates.saturating_mul(work::CANDIDATE_CHARGE));

        let mut parent = CompensatedSum::new();
        for &slot in &slot_order[task.start..task.end] {
            parent.add(gradients[slot]);
        }
        let parent_gradient = parent.finish();

        let mut best: Option<(usize, P, P)> = None;
        let node_order = &slot_order[task.start..task.end];

        for feature in 0..dimension {
            for (index, &slot) in node_order.iter().enumerate() {
                gather[index] = (features[eligible_slots[slot]].feature(feature), slot);
            }
            actual_node_sort = actual_node_sort.saturating_add(stable_sort_gather(
                &mut gather[..count],
                &mut sort_scratch[..count],
            ));

            prefix[0] = CompensatedSum::new();
            for index in 0..count.saturating_sub(1) {
                let mut value = prefix[index];
                value.add(gradients[gather[index].1]);
                prefix[index + 1] = value;
            }
            let mut right = CompensatedSum::new();
            for index in (0..count).rev() {
                right.add(gradients[gather[index].1]);
                suffix[index] = right;
            }

            for boundary in 1..count {
                if gather[boundary - 1].0 >= gather[boundary].0 {
                    continue;
                }
                if boundary < spec.min_samples_leaf || count - boundary < spec.min_samples_leaf {
                    continue;
                }
                actual_candidates += 1;
                let gain = split_gain(
                    prefix[boundary].finish(),
                    suffix[boundary].finish(),
                    parent_gradient,
                    boundary,
                    count - boundary,
                    count,
                    spec.lambda,
                    spec.gamma,
                )?;
                #[cfg(test)]
                node_trace.candidates.push(CandidateRecord {
                    feature,
                    threshold: gather[boundary - 1].0,
                    boundary,
                    left_count: boundary,
                    right_count: count - boundary,
                    left_rows: gather[..boundary]
                        .iter()
                        .map(|&(_, slot)| eligible_slots[slot])
                        .collect(),
                    right_rows: gather[boundary..count]
                        .iter()
                        .map(|&(_, slot)| eligible_slots[slot])
                        .collect(),
                    gain,
                });
                if gain > P::zero() && best.as_ref().is_none_or(|current| gain > current.2) {
                    best = Some((feature, gather[boundary - 1].0, gain));
                }
            }
        }

        #[cfg(test)]
        {
            node_trace.winner = best;
            workspace.trace.push(node_trace);
        }

        if task.node == 0 {
            root_winner = best;
        }
        if let Some((feature, threshold, _)) = best {
            let charge =
                work::partition_charge(count).ok_or(GradientBoostingError::NumericOverflow {
                    phase: "partition charge",
                })?;
            ledger.debit(charge, "partition")?;
            ledger.add_row_visits(2 * count);
            let left_count = support::stable_partition(
                &mut slot_order[task.start..task.end],
                &mut partition_scratch[..count],
                |slot| features[eligible_slots[slot]].feature(feature) <= threshold,
            );
            let mid = task.start + left_count;

            let left_node = workspace.arena.len();
            workspace.arena.push(ArenaNode::Placeholder);
            let right_node = workspace.arena.len();
            workspace.arena.push(ArenaNode::Placeholder);
            workspace.arena[task.node] = ArenaNode::Split {
                feature,
                threshold,
                left: left_node,
                right: right_node,
            };
            leaf_count += 1;

            workspace.queue.push(Task {
                node: left_node,
                start: task.start,
                end: mid,
                depth: task.depth + 1,
            });
            workspace.queue.push(Task {
                node: right_node,
                start: mid,
                end: task.end,
                depth: task.depth + 1,
            });
        } else {
            finalize_leaf::<P>(
                &mut workspace.arena,
                &mut workspace.leaves,
                task.node,
                task.start,
                task.end,
                &slot_order[task.start..task.end],
                gradients,
                spec,
                count,
                ledger,
            )?;
        }
    }

    let node_count = workspace.arena.len();
    let flatten =
        work::flatten_charge(node_count).ok_or(GradientBoostingError::NumericOverflow {
            phase: "flatten charge",
        })?;
    ledger.debit(flatten, "flatten")?;

    let mut actual_flatten_visits = 0u64;
    let mut leaves_seen = 0usize;
    let mut deepest = 0usize;
    // Buffer initialization/reset is not a node-processing visit under §4.6;
    // the two charged visits are the validated preorder walk (topology plus
    // final-index assignment) and the final-node construction below.
    workspace.visited.resize(node_count, false);
    workspace.final_index.resize(node_count, 0usize);
    workspace.stack.push((0usize, 0usize));
    while let Some((index, depth)) = workspace.stack.pop() {
        if index >= node_count || workspace.visited[index] {
            return Err(GradientBoostingError::InvalidTopology);
        }
        workspace.visited[index] = true;
        actual_flatten_visits += 1;
        deepest = deepest.max(depth);
        workspace.final_index[index] = workspace.order.len();
        workspace.order.push(index);
        match workspace.arena[index] {
            ArenaNode::Leaf { delta } => {
                if !delta.is_finite() || delta.abs() > P::target_limit() {
                    return Err(GradientBoostingError::NumericOverflow {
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
                    return Err(GradientBoostingError::InvalidTopology);
                }
                workspace.stack.push((right, depth + 1));
                workspace.stack.push((left, depth + 1));
            }
            ArenaNode::Placeholder => return Err(GradientBoostingError::InvalidTopology),
        }
    }
    if workspace.order.len() != node_count
        || leaves_seen > spec.max_leaves
        || deepest > spec.max_depth
    {
        return Err(GradientBoostingError::InvalidTopology);
    }

    // The preorder walk above completed `final_index`; this allocation is the
    // per-round candidate vector that is moved into the retained tree, so it
    // is not reusable scratch. Its worst-case bytes are part of workspace_bytes.
    let mut final_nodes = Vec::new();
    final_nodes
        .try_reserve_exact(node_count)
        .map_err(|_| GradientBoostingError::AllocationFailed)?;
    for &old in &workspace.order {
        actual_flatten_visits += 1;
        final_nodes.push(match workspace.arena[old] {
            ArenaNode::Leaf { delta } => P::make_leaf(delta),
            ArenaNode::Split {
                feature,
                threshold,
                left,
                right,
            } => P::make_split(
                feature,
                threshold,
                workspace.final_index[left],
                workspace.final_index[right],
            ),
            ArenaNode::Placeholder => return Err(GradientBoostingError::InvalidTopology),
        });
    }

    let tree = P::make_tree(dimension, final_nodes);
    if workspace.leaves.len() != leaf_count {
        return Err(GradientBoostingError::InvalidTopology);
    }
    Ok(BuiltTree {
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

pub(crate) fn checked_leaf_delta<P: Profile>(
    gradient_sum: P,
    count: usize,
    spec: &GradientBoostingSpec<P>,
) -> Result<P, GradientBoostingError> {
    let delta = leaf_delta(gradient_sum, count, spec.lambda, spec.learning_rate)?;
    if delta.abs() > P::target_limit() {
        return Err(GradientBoostingError::NumericOverflow {
            phase: "leaf delta envelope",
        });
    }
    Ok(delta)
}

#[allow(clippy::too_many_arguments)]
fn finalize_leaf<P: Profile>(
    arena: &mut [ArenaNode<P>],
    leaves: &mut Vec<LeafRange<P>>,
    node: usize,
    start: usize,
    end: usize,
    slots: &[usize],
    gradients: &[P],
    spec: &GradientBoostingSpec<P>,
    count: usize,
    ledger: &mut WorkLedger,
) -> Result<(), GradientBoostingError> {
    let charge = work::leaf_charge(count).ok_or(GradientBoostingError::NumericOverflow {
        phase: "leaf charge",
    })?;
    ledger.debit(charge, "leaf")?;
    ledger.add_row_visits(count);

    let mut sum = CompensatedSum::new();
    for &slot in slots {
        sum.add(gradients[slot]);
    }
    let delta = checked_leaf_delta::<P>(sum.finish(), count, spec)?;
    arena[node] = ArenaNode::Leaf { delta };
    leaves.push(LeafRange { start, end, delta });
    Ok(())
}

fn stable_sort_gather<T: Scalar>(items: &mut [(T, usize)], scratch: &mut [(T, usize)]) -> u64 {
    let len = items.len();
    if len < 2 {
        return 0;
    }
    let mut comparisons = 0u64;
    let mut width = 1;
    while width < len {
        let mut start = 0;
        while start < len {
            let middle = (start + width).min(len);
            let end = (start + 2 * width).min(len);
            comparisons = comparisons.saturating_add(merge(items, scratch, start, middle, end));
            start = end;
        }
        width *= 2;
    }
    comparisons
}

fn merge<T: Scalar>(
    items: &mut [(T, usize)],
    scratch: &mut [(T, usize)],
    start: usize,
    middle: usize,
    end: usize,
) -> u64 {
    let mut comparisons = 0u64;
    let mut left = start;
    let mut right = middle;
    let mut out = start;
    while left < middle && right < end {
        comparisons += 1;
        if less(items[left], items[right]) {
            scratch[out] = items[left];
            left += 1;
        } else {
            scratch[out] = items[right];
            right += 1;
        }
        out += 1;
    }
    while left < middle {
        scratch[out] = items[left];
        left += 1;
        out += 1;
    }
    while right < end {
        scratch[out] = items[right];
        right += 1;
        out += 1;
    }
    items[start..end].copy_from_slice(&scratch[start..end]);
    comparisons
}

fn less<T: Scalar>(left: (T, usize), right: (T, usize)) -> bool {
    match left.0.partial_cmp(&right.0) {
        Some(Ordering::Less) => true,
        Some(Ordering::Equal) => left.1 < right.1,
        _ => false,
    }
}
