//! Objective-neutral structural workspace for tree construction.
//!
//! The workspace owns only concrete reusable storage and checked structural
//! capacity arithmetic. Objective-specific scoring and tree policy remain in
//! the calling modules.

use std::mem::size_of;

use super::super::scoring::Scalar;

/// Neutral arena entry used during tree construction.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ArenaNode<P> {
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

/// Pending node task in depth-wise construction.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Task {
    pub(crate) node: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) depth: usize,
}

/// Leaf range and delta recorded during construction.
pub(crate) struct LeafRange<P> {
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) delta: P,
}

/// Neutral construction failure keeping capacity overflow distinct from
/// fallible reservation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkspaceError {
    NodeCapacityOverflow,
    AllocationFailed,
}

/// Concrete structural workspace shared by construction callers.
pub(crate) struct TreeWorkspace<P: Scalar> {
    pub(crate) arena: Vec<ArenaNode<P>>,
    pub(crate) queue: Vec<Task>,
    pub(crate) leaves: Vec<LeafRange<P>>,
    pub(crate) order: Vec<usize>,
    pub(crate) final_index: Vec<usize>,
    pub(crate) stack: Vec<(usize, usize)>,
    pub(crate) visited: Vec<bool>,
    pub(crate) max_nodes: usize,
}

impl<P: Scalar> TreeWorkspace<P> {
    /// Checked construction with fallible exact reservation.
    ///
    /// Reservation order preserves the existing regression contract:
    /// arena, queue, leaves, order, stack, final_index, visited.
    pub(crate) fn new(max_leaves: usize) -> Result<Self, WorkspaceError> {
        let max_nodes = max_leaves
            .checked_mul(2)
            .and_then(|value| value.checked_sub(1))
            .ok_or(WorkspaceError::NodeCapacityOverflow)?;
        let mut arena = Vec::new();
        arena
            .try_reserve_exact(max_nodes)
            .map_err(|_| WorkspaceError::AllocationFailed)?;
        let mut queue = Vec::new();
        queue
            .try_reserve_exact(max_nodes)
            .map_err(|_| WorkspaceError::AllocationFailed)?;
        let mut leaves = Vec::new();
        leaves
            .try_reserve_exact(max_leaves)
            .map_err(|_| WorkspaceError::AllocationFailed)?;
        let mut order = Vec::new();
        order
            .try_reserve_exact(max_nodes)
            .map_err(|_| WorkspaceError::AllocationFailed)?;
        let mut stack = Vec::new();
        stack
            .try_reserve_exact(max_nodes)
            .map_err(|_| WorkspaceError::AllocationFailed)?;
        let mut final_index = Vec::new();
        final_index
            .try_reserve_exact(max_nodes)
            .map_err(|_| WorkspaceError::AllocationFailed)?;
        let mut visited = Vec::new();
        visited
            .try_reserve_exact(max_nodes)
            .map_err(|_| WorkspaceError::AllocationFailed)?;
        Ok(Self {
            arena,
            queue,
            leaves,
            order,
            final_index,
            stack,
            visited,
            max_nodes,
        })
    }

    /// Clears logical content while preserving allocated capacities.
    pub(crate) fn clear(&mut self) {
        self.arena.clear();
        self.queue.clear();
        self.leaves.clear();
        self.order.clear();
        self.stack.clear();
        self.final_index.clear();
        self.visited.clear();
    }

    /// Returns the construction-produced leaf ranges in order.
    pub(crate) fn leaves(&self) -> &[LeafRange<P>] {
        &self.leaves
    }

    /// Checked logical bytes from observed vector capacities plus the final
    /// node candidate term.
    pub(crate) fn logical_bytes(&self, node_size: usize) -> Option<usize> {
        let mut bytes = self
            .arena
            .capacity()
            .checked_mul(size_of::<ArenaNode<P>>())?;
        bytes = bytes.checked_add(self.queue.capacity().checked_mul(size_of::<Task>())?)?;
        bytes = bytes.checked_add(
            self.leaves
                .capacity()
                .checked_mul(size_of::<LeafRange<P>>())?,
        )?;
        bytes = bytes.checked_add(self.order.capacity().checked_mul(size_of::<usize>())?)?;
        bytes = bytes.checked_add(
            self.final_index
                .capacity()
                .checked_mul(size_of::<usize>())?,
        )?;
        bytes = bytes.checked_add(
            self.stack
                .capacity()
                .checked_mul(size_of::<(usize, usize)>())?,
        )?;
        bytes = bytes.checked_add(self.visited.capacity().checked_mul(size_of::<bool>())?)?;
        bytes.checked_add(self.max_nodes.checked_mul(node_size)?)
    }
}

/// Checked preflight structural workspace bytes for `max_leaves` and the
/// caller's final Decision Tree node size.
pub(crate) fn workspace_bytes<P: Scalar>(max_leaves: usize, node_size: usize) -> Option<usize> {
    let max_nodes = max_leaves.checked_mul(2)?.checked_sub(1)?;
    let mut bytes = max_nodes.checked_mul(size_of::<ArenaNode<P>>())?;
    bytes = bytes.checked_add(max_nodes.checked_mul(size_of::<Task>())?)?;
    bytes = bytes.checked_add(max_leaves.checked_mul(size_of::<LeafRange<P>>())?)?;
    let index_pair = size_of::<usize>().checked_mul(2)?;
    bytes = bytes.checked_add(max_nodes.checked_mul(index_pair)?)?;
    bytes = bytes.checked_add(max_nodes.checked_mul(size_of::<(usize, usize)>())?)?;
    bytes = bytes.checked_add(max_nodes.checked_mul(size_of::<bool>())?)?;
    bytes.checked_add(max_nodes.checked_mul(node_size)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_preflight_matches_observed_capacities_for_supported_sizes() {
        for leaves in [1usize, 2, 4] {
            let node64 = size_of::<crate::models::trees::decision_tree::DecisionTreeNode64>();
            let ws64 = TreeWorkspace::<f64>::new(leaves).expect("f64 workspace");
            assert_eq!(
                workspace_bytes::<f64>(leaves, node64),
                ws64.logical_bytes(node64),
                "f64 preflight equals observed capacity bytes"
            );
            let node32 = size_of::<crate::models::trees::decision_tree::DecisionTreeNode>();
            let ws32 = TreeWorkspace::<f32>::new(leaves).expect("f32 workspace");
            assert_eq!(
                workspace_bytes::<f32>(leaves, node32),
                ws32.logical_bytes(node32),
                "f32 preflight equals observed capacity bytes"
            );
        }
    }

    #[test]
    fn capacity_overflow_and_reservation_failure_remain_distinct() {
        assert_eq!(workspace_bytes::<f64>(usize::MAX, 24), None);
        assert_eq!(workspace_bytes::<f64>(0, 24), None);
        assert_eq!(
            TreeWorkspace::<f64>::new(usize::MAX).err(),
            Some(WorkspaceError::NodeCapacityOverflow)
        );
        assert_eq!(
            TreeWorkspace::<f64>::new(0).err(),
            Some(WorkspaceError::NodeCapacityOverflow)
        );
        // Component/addition overflow and extreme node size.
        assert_eq!(workspace_bytes::<f64>(1, usize::MAX), None);
        assert_eq!(workspace_bytes::<f64>(usize::MAX / 2, 0), None);
        // Deterministic reservation failure via capacity overflow: arithmetic
        // succeeds for max_leaves = usize::MAX / 4, then exact reservation
        // rejects the impossible byte request without allocating memory.
        let leaves = usize::MAX / 4;
        assert_eq!(
            TreeWorkspace::<f64>::new(leaves).err(),
            Some(WorkspaceError::AllocationFailed)
        );
        assert_eq!(
            TreeWorkspace::<f32>::new(leaves).err(),
            Some(WorkspaceError::AllocationFailed)
        );
    }

    #[test]
    fn clear_preserves_capacity_and_removes_logical_content() {
        let mut workspace = TreeWorkspace::<f64>::new(4).expect("workspace");
        let capacities = (
            workspace.arena.capacity(),
            workspace.queue.capacity(),
            workspace.leaves.capacity(),
            workspace.order.capacity(),
            workspace.final_index.capacity(),
            workspace.stack.capacity(),
            workspace.visited.capacity(),
        );
        workspace.arena.push(ArenaNode::Placeholder);
        workspace.queue.push(Task {
            node: 0,
            start: 0,
            end: 4,
            depth: 0,
        });
        workspace.leaves.push(LeafRange {
            start: 0,
            end: 2,
            delta: 1.0,
        });
        workspace.leaves.push(LeafRange {
            start: 2,
            end: 4,
            delta: -0.5,
        });
        workspace.order.push(0);
        workspace.final_index.push(0);
        workspace.stack.push((0, 0));
        workspace.visited.push(true);
        let leaves = workspace.leaves();
        assert_eq!(leaves.len(), 2);
        assert_eq!((leaves[0].start, leaves[0].end), (0, 2));
        assert_eq!(leaves[0].delta, 1.0);
        assert_eq!((leaves[1].start, leaves[1].end), (2, 4));
        assert_eq!(leaves[1].delta, -0.5);
        workspace.clear();
        assert!(workspace.arena.is_empty());
        assert!(workspace.queue.is_empty());
        assert!(workspace.leaves().is_empty());
        assert!(workspace.order.is_empty());
        assert!(workspace.final_index.is_empty());
        assert!(workspace.stack.is_empty());
        assert!(workspace.visited.is_empty());
        assert_eq!(
            (
                workspace.arena.capacity(),
                workspace.queue.capacity(),
                workspace.leaves.capacity(),
                workspace.order.capacity(),
                workspace.final_index.capacity(),
                workspace.stack.capacity(),
                workspace.visited.capacity(),
            ),
            capacities
        );
    }
}
