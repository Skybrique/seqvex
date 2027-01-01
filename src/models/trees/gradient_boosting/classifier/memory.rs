//! Classifier memory and structural workspace accounting.
//!
//! All arithmetic is checked and returns `Option` so callers map overflow to
//! the applicable phase or capacity error. Concrete structural workspace
//! storage is shared with regression construction but remains objective-neutral.

use std::mem::size_of;

use sha2::Sha256;

use super::super::scoring::CompensatedSum;
use super::super::shared::workspace::{self as structural, WorkspaceError};
use super::super::spec::MAX_DEPTH;
use super::error::GradientBoostingClassifierError;
use super::numerics::ClassificationScalar;

/// Model-independent mapping from a concrete Decision Tree node type to size.
pub(crate) trait ClassifierMemoryScalar: ClassificationScalar {
    /// Size of the applicable final Decision Tree node type.
    fn decision_node_size() -> usize;
}

impl ClassifierMemoryScalar for f64 {
    fn decision_node_size() -> usize {
        size_of::<crate::models::trees::decision_tree::DecisionTreeNode64>()
    }
}

impl ClassifierMemoryScalar for f32 {
    fn decision_node_size() -> usize {
        size_of::<crate::models::trees::decision_tree::DecisionTreeNode>()
    }
}

/// Maps a neutral structural workspace failure to the classifier error.
// Future consumer: IP-09/IP-10 workspace construction; remove when wired.
#[allow(dead_code)]
pub(crate) fn map_workspace_error(error: WorkspaceError) -> GradientBoostingClassifierError {
    match error {
        WorkspaceError::NodeCapacityOverflow => GradientBoostingClassifierError::NumericOverflow {
            phase: "tree node capacity",
        },
        WorkspaceError::AllocationFailed => GradientBoostingClassifierError::AllocationFailed,
    }
}

/// Live admission pair: two `usize` fields plus a slot (`3u` bytes per row).
// Future consumer: IP-09 admission preflight; remove when wired.
#[allow(dead_code)]
pub(crate) fn admission_bytes(n: usize) -> Option<usize> {
    let per_row = size_of::<usize>().checked_mul(3)?;
    n.checked_mul(per_row)
}

/// Classification fit-row buffers: `n * (4s + 4cs + 3u + 2pair)`.
///
/// Includes gradient/curvature prefix and suffix compensated arrays.
// Future consumer: IP-09/IP-11 fit-workspace preflight; remove when wired.
#[allow(dead_code)]
pub(crate) fn fit_row_bytes_classifier<P: ClassifierMemoryScalar>(n: usize) -> Option<usize> {
    let scalar = size_of::<P>();
    let compensated = size_of::<CompensatedSum<P>>();
    let index = size_of::<usize>();
    let pair = size_of::<(P, usize)>();
    let per_row = scalar
        .checked_mul(4)?
        .checked_add(compensated.checked_mul(4)?)?
        .checked_add(index.checked_mul(3)?)?
        .checked_add(pair.checked_mul(2)?)?;
    n.checked_mul(per_row)
}

/// Checked structural workspace bytes for the classifier's concrete node type.
// Future consumer: IP-09/IP-10/IP-11 workspace accounting; remove when wired.
#[allow(dead_code)]
pub(crate) fn workspace_bytes_classifier<P: ClassifierMemoryScalar>(
    max_leaves: usize,
) -> Option<usize> {
    structural::workspace_bytes::<P>(max_leaves, P::decision_node_size())
}

/// Checked peak fit workspace for admission preflight.
///
/// Admission and fit phases are mutually exclusive, so the peak is
/// `max(admission_bytes(n), fit_row_bytes_classifier(n) + workspace_bytes(max_leaves))`.
// Future consumer: IP-09 admission/fit peak preflight; remove when wired.
#[allow(dead_code)]
pub(crate) fn fit_workspace_peak_bytes<P: ClassifierMemoryScalar>(
    n: usize,
    max_leaves: usize,
) -> Option<usize> {
    let admission = admission_bytes(n)?;
    let rows = fit_row_bytes_classifier::<P>(n)?;
    let workspace = workspace_bytes_classifier::<P>(max_leaves)?;
    let fit_phase = rows.checked_add(workspace)?;
    Some(admission.max(fit_phase))
}

/// Checked retained model bytes including the applicable candidate tree.
///
/// `node_capacities` are the actual per-tree node capacities to account for,
/// including any candidate tree slots before installation.
// Future consumer: IP-11/IP-12 model retained-storage accounting; remove when wired.
#[allow(dead_code)]
pub(crate) fn retained_bytes_for_model(
    fixed_model_bytes: usize,
    tree_slot_capacity: usize,
    tree_size: usize,
    node_capacities: impl IntoIterator<Item = usize>,
    node_size: usize,
) -> Option<usize> {
    let mut bytes = fixed_model_bytes;
    bytes = bytes.checked_add(tree_slot_capacity.checked_mul(tree_size)?)?;
    for capacity in node_capacities {
        bytes = bytes.checked_add(capacity.checked_mul(node_size)?)?;
    }
    Some(bytes)
}

/// Checked decoder scratch upper bound for an applicable profile node type.
// Future consumer: IP-14 artifact decoder scratch accounting; remove when wired.
#[allow(dead_code)]
pub(crate) fn decoder_scratch_upper_bound<P: ClassifierMemoryScalar>(
    max_round_nodes: usize,
) -> Option<usize> {
    let node_term = max_round_nodes.checked_mul(P::decision_node_size())?;
    let depth_frames = MAX_DEPTH.checked_add(3)?;
    let stack_term = depth_frames.checked_mul(size_of::<(usize, usize, usize)>())?;
    let fixed = size_of::<Sha256>().checked_add(32)?;
    node_term.checked_add(stack_term)?.checked_add(fixed)
}

/// Checked grouped output payload bytes (`len * size_of::<Output>()`).
///
/// This is the payload term only; the `Vec` header is accounted separately in
/// complete memory accounting.
// Future consumer: IP-12 grouped-output accounting; remove when wired.
#[allow(dead_code)]
pub(crate) fn grouped_output_bytes<Output>(len: usize) -> Option<usize> {
    len.checked_mul(size_of::<Output>())
}

#[cfg(test)]
mod tests {
    use super::super::super::build::{self, BuildWorkspace};
    use super::super::super::error::GradientBoostingError;
    use super::super::super::memory as regression_memory;
    use super::super::super::shared::workspace::TreeWorkspace;
    use super::*;
    use crate::models::trees::decision_tree::{
        DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
    };

    fn portable_fit_row<P>(n: usize) -> Option<usize> {
        let per_row = 4 * size_of::<P>()
            + 4 * size_of::<CompensatedSum<P>>()
            + 3 * size_of::<usize>()
            + 2 * size_of::<(P, usize)>();
        n.checked_mul(per_row)
    }

    fn portable_workspace<P>(max_leaves: usize, node_size: usize) -> Option<usize> {
        let n = max_leaves.checked_mul(2)?.checked_sub(1)?;
        n.checked_mul(size_of::<structural::ArenaNode<P>>())?
            .checked_add(n.checked_mul(size_of::<structural::Task>())?)?
            .checked_add(max_leaves.checked_mul(size_of::<structural::LeafRange<P>>())?)?
            .checked_add(n.checked_mul(2 * size_of::<usize>())?)?
            .checked_add(n.checked_mul(size_of::<(usize, usize)>())?)?
            .checked_add(n.checked_mul(size_of::<bool>())?)?
            .checked_add(n.checked_mul(node_size)?)
    }

    fn verified_host_layout() -> bool {
        // Verified review host ABI: x86_64-unknown-linux-gnu. Host literal
        // assertions also validate concrete layouts on this architecture, so a
        // layout regression on the supported host fails rather than skips.
        cfg!(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu",
            target_pointer_width = "64"
        ))
    }

    fn portable_peak<P: ClassifierMemoryScalar>(n: usize, max_leaves: usize) -> Option<usize> {
        let admission = n.checked_mul(3 * size_of::<usize>())?;
        let rows = portable_fit_row::<P>(n)?;
        let workspace = portable_workspace::<P>(max_leaves, P::decision_node_size())?;
        let fit_phase = rows.checked_add(workspace)?;
        Some(admission.max(fit_phase))
    }

    fn portable_actual_logical<P: ClassifierMemoryScalar>(
        workspace: &TreeWorkspace<P>,
        node_size: usize,
    ) -> Option<usize> {
        let mut bytes = workspace
            .arena
            .capacity()
            .checked_mul(size_of::<structural::ArenaNode<P>>())?;
        bytes = bytes.checked_add(
            workspace
                .queue
                .capacity()
                .checked_mul(size_of::<structural::Task>())?,
        )?;
        bytes = bytes.checked_add(
            workspace
                .leaves
                .capacity()
                .checked_mul(size_of::<structural::LeafRange<P>>())?,
        )?;
        bytes = bytes.checked_add(workspace.order.capacity().checked_mul(size_of::<usize>())?)?;
        bytes = bytes.checked_add(
            workspace
                .final_index
                .capacity()
                .checked_mul(size_of::<usize>())?,
        )?;
        bytes = bytes.checked_add(
            workspace
                .stack
                .capacity()
                .checked_mul(size_of::<(usize, usize)>())?,
        )?;
        bytes = bytes.checked_add(
            workspace
                .visited
                .capacity()
                .checked_mul(size_of::<bool>())?,
        )?;
        bytes.checked_add(workspace.max_nodes.checked_mul(node_size)?)
    }

    #[test]
    fn portable_row_and_workspace_formulas_match_concrete_sizes() {
        for n in [0usize, 1, 4, 17, 1024] {
            assert_eq!(
                admission_bytes(n),
                n.checked_mul(3 * size_of::<usize>()),
                "admission bytes"
            );
            assert_eq!(
                fit_row_bytes_classifier::<f64>(n),
                portable_fit_row::<f64>(n),
                "f64 fit-row bytes"
            );
            assert_eq!(
                fit_row_bytes_classifier::<f32>(n),
                portable_fit_row::<f32>(n),
                "f32 fit-row bytes"
            );
            assert_eq!(
                regression_memory::admission_bytes(n),
                admission_bytes(n),
                "regression admission bytes agree"
            );
            assert_eq!(
                regression_memory::fit_row_bytes::<f64>(n),
                Some(
                    n * (3 * size_of::<f64>()
                        + 3 * size_of::<usize>()
                        + 2 * size_of::<(f64, usize)>()
                        + 4 * size_of::<f64>())
                ),
                "regression f64 row formula"
            );
            assert_eq!(
                regression_memory::fit_row_bytes::<f32>(n),
                Some(
                    n * (3 * size_of::<f32>()
                        + 3 * size_of::<usize>()
                        + 2 * size_of::<(f32, usize)>()
                        + 4 * size_of::<f32>())
                ),
                "regression f32 row formula"
            );
        }
        let node64 = size_of::<DecisionTreeNode64>();
        let node32 = size_of::<DecisionTreeNode>();
        for leaves in [1usize, 2, 4, 16, 65_536] {
            assert_eq!(
                workspace_bytes_classifier::<f64>(leaves),
                portable_workspace::<f64>(leaves, node64),
                "f64 structural workspace formula"
            );
            assert_eq!(
                workspace_bytes_classifier::<f32>(leaves),
                portable_workspace::<f32>(leaves, node32),
                "f32 structural workspace formula"
            );
            assert_eq!(
                workspace_bytes_classifier::<f64>(leaves),
                build::workspace_bytes::<f64>(leaves),
                "f64 classifier and regression structural workspace agree"
            );
            assert_eq!(
                workspace_bytes_classifier::<f32>(leaves),
                build::workspace_bytes::<f32>(leaves),
                "f32 classifier and regression structural workspace agree"
            );
        }
    }

    #[test]
    fn host_layout_and_row_bytes_are_frozen() {
        // Record concrete layouts on the verified 64-bit host.
        let lines = [
            ("f32", size_of::<f32>(), std::mem::align_of::<f32>()),
            ("f64", size_of::<f64>(), std::mem::align_of::<f64>()),
            ("usize", size_of::<usize>(), std::mem::align_of::<usize>()),
            (
                "(f32,usize)",
                size_of::<(f32, usize)>(),
                std::mem::align_of::<(f32, usize)>(),
            ),
            (
                "(f64,usize)",
                size_of::<(f64, usize)>(),
                std::mem::align_of::<(f64, usize)>(),
            ),
            (
                "CompensatedSum<f32>",
                size_of::<CompensatedSum<f32>>(),
                std::mem::align_of::<CompensatedSum<f32>>(),
            ),
            (
                "CompensatedSum<f64>",
                size_of::<CompensatedSum<f64>>(),
                std::mem::align_of::<CompensatedSum<f64>>(),
            ),
            (
                "ArenaNode<f32>",
                size_of::<structural::ArenaNode<f32>>(),
                std::mem::align_of::<structural::ArenaNode<f32>>(),
            ),
            (
                "ArenaNode<f64>",
                size_of::<structural::ArenaNode<f64>>(),
                std::mem::align_of::<structural::ArenaNode<f64>>(),
            ),
            (
                "Task",
                size_of::<structural::Task>(),
                std::mem::align_of::<structural::Task>(),
            ),
            (
                "LeafRange<f32>",
                size_of::<structural::LeafRange<f32>>(),
                std::mem::align_of::<structural::LeafRange<f32>>(),
            ),
            (
                "LeafRange<f64>",
                size_of::<structural::LeafRange<f64>>(),
                std::mem::align_of::<structural::LeafRange<f64>>(),
            ),
            (
                "DecisionTreeNode",
                size_of::<DecisionTreeNode>(),
                std::mem::align_of::<DecisionTreeNode>(),
            ),
            (
                "DecisionTreeNode64",
                size_of::<DecisionTreeNode64>(),
                std::mem::align_of::<DecisionTreeNode64>(),
            ),
            (
                "DecisionTree",
                size_of::<DecisionTree>(),
                std::mem::align_of::<DecisionTree>(),
            ),
            (
                "DecisionTree64",
                size_of::<DecisionTree64>(),
                std::mem::align_of::<DecisionTree64>(),
            ),
        ];
        for (name, size, align) in lines {
            println!("LAYOUT {name} size={size} align={align}");
            assert_eq!(size % align, 0);
            assert!(size > 0);
        }

        if verified_host_layout() {
            assert_eq!(admission_bytes(0), Some(0));
            assert_eq!(admission_bytes(1), Some(24));
            assert_eq!(admission_bytes(4), Some(96));
            assert_eq!(fit_row_bytes_classifier::<f64>(1), Some(152));
            assert_eq!(fit_row_bytes_classifier::<f64>(4), Some(608));
            assert_eq!(fit_row_bytes_classifier::<f32>(1), Some(104));
            assert_eq!(fit_row_bytes_classifier::<f32>(4), Some(416));
            assert_eq!(regression_memory::fit_row_bytes::<f64>(1), Some(112));
            assert_eq!(regression_memory::fit_row_bytes::<f64>(4), Some(448));
            assert_eq!(regression_memory::fit_row_bytes::<f32>(1), Some(84));
            assert_eq!(regression_memory::fit_row_bytes::<f32>(4), Some(336));
            assert_eq!(size_of::<f32>(), 4);
            assert_eq!(size_of::<f64>(), 8);
            assert_eq!(size_of::<usize>(), 8);
            assert_eq!(size_of::<bool>(), 1);
            assert_eq!(size_of::<(f32, usize)>(), 16);
            assert_eq!(size_of::<(f64, usize)>(), 16);
            assert_eq!(size_of::<CompensatedSum<f32>>(), 8);
            assert_eq!(size_of::<CompensatedSum<f64>>(), 16);
            assert_eq!(size_of::<structural::ArenaNode<f64>>(), 40);
            assert_eq!(size_of::<structural::ArenaNode<f32>>(), 32);
            assert_eq!(size_of::<structural::Task>(), 32);
            assert_eq!(size_of::<structural::LeafRange<f64>>(), 24);
            assert_eq!(size_of::<structural::LeafRange<f32>>(), 24);
            assert_eq!(size_of::<DecisionTreeNode64>(), 40);
            assert_eq!(size_of::<DecisionTreeNode>(), 32);
            assert_eq!(size_of::<DecisionTree64>(), 32);
            assert_eq!(size_of::<DecisionTree>(), 32);
        }
    }

    #[test]
    fn structural_workspace_preflight_matches_actual_capacities() {
        for leaves in [1usize, 2, 4, 16, 65_536] {
            let node64 = size_of::<DecisionTreeNode64>();
            let node32 = size_of::<DecisionTreeNode>();
            let expected64 = portable_workspace::<f64>(leaves, node64);
            let expected32 = portable_workspace::<f32>(leaves, node32);
            assert_eq!(
                workspace_bytes_classifier::<f64>(leaves),
                expected64,
                "f64 preflight vs independent portable formula"
            );
            assert_eq!(
                workspace_bytes_classifier::<f32>(leaves),
                expected32,
                "f32 preflight vs independent portable formula"
            );
            assert_eq!(
                build::workspace_bytes::<f64>(leaves),
                expected64,
                "f64 regression preflight vs independent portable formula"
            );
            assert_eq!(
                build::workspace_bytes::<f32>(leaves),
                expected32,
                "f32 regression preflight vs independent portable formula"
            );

            let ws64 = TreeWorkspace::<f64>::new(leaves).expect("f64 workspace");
            let ws32 = TreeWorkspace::<f32>::new(leaves).expect("f32 workspace");
            let max_nodes = leaves.checked_mul(2).expect("small leaves") - 1;
            for capacity in [
                ws64.arena.capacity(),
                ws64.queue.capacity(),
                ws64.order.capacity(),
                ws64.final_index.capacity(),
                ws64.stack.capacity(),
                ws64.visited.capacity(),
                ws32.arena.capacity(),
                ws32.queue.capacity(),
                ws32.order.capacity(),
                ws32.final_index.capacity(),
                ws32.stack.capacity(),
                ws32.visited.capacity(),
            ] {
                assert!(capacity >= max_nodes);
            }
            assert!(ws64.leaves.capacity() >= leaves);
            assert!(ws32.leaves.capacity() >= leaves);
            assert_eq!(
                ws64.logical_bytes(node64),
                portable_actual_logical(&ws64, node64)
            );
            assert_eq!(
                ws32.logical_bytes(node32),
                portable_actual_logical(&ws32, node32)
            );
            if verified_host_layout() {
                assert_eq!(ws64.arena.capacity(), max_nodes);
                assert_eq!(ws64.queue.capacity(), max_nodes);
                assert_eq!(ws64.leaves.capacity(), leaves);
                assert_eq!(ws64.order.capacity(), max_nodes);
                assert_eq!(ws64.final_index.capacity(), max_nodes);
                assert_eq!(ws64.stack.capacity(), max_nodes);
                assert_eq!(ws64.visited.capacity(), max_nodes);
                assert_eq!(ws32.arena.capacity(), max_nodes);
                assert_eq!(ws32.queue.capacity(), max_nodes);
                assert_eq!(ws32.leaves.capacity(), leaves);
                assert_eq!(ws32.order.capacity(), max_nodes);
                assert_eq!(ws32.final_index.capacity(), max_nodes);
                assert_eq!(ws32.stack.capacity(), max_nodes);
                assert_eq!(ws32.visited.capacity(), max_nodes);
                assert_eq!(ws64.logical_bytes(node64), expected64);
                assert_eq!(ws32.logical_bytes(node32), expected32);
            }
        }
        if verified_host_layout() {
            for (leaves, bytes64, bytes32) in [
                (1usize, 169usize, 153usize),
                (2, 483, 435),
                (4, 1111, 999),
                (16, 4879, 4383),
                (65_536, 20_578_159, 18_481_023),
            ] {
                assert_eq!(workspace_bytes_classifier::<f64>(leaves), Some(bytes64));
                assert_eq!(workspace_bytes_classifier::<f32>(leaves), Some(bytes32));
                assert_eq!(build::workspace_bytes::<f64>(leaves), Some(bytes64));
                assert_eq!(build::workspace_bytes::<f32>(leaves), Some(bytes32));
            }
        }
    }

    #[test]
    fn workspace_peak_arithmetic_boundaries() {
        for n in [0usize, 1, 4, 17] {
            for leaves in [1usize, 4] {
                assert_eq!(
                    fit_workspace_peak_bytes::<f64>(n, leaves),
                    portable_peak::<f64>(n, leaves)
                );
                assert_eq!(
                    fit_workspace_peak_bytes::<f32>(n, leaves),
                    portable_peak::<f32>(n, leaves)
                );
            }
        }
        let f64_peak = fit_workspace_peak_bytes::<f64>(4, 4).unwrap();
        let f32_peak = fit_workspace_peak_bytes::<f32>(4, 4).unwrap();
        assert_eq!(
            f64_peak,
            fit_row_bytes_classifier::<f64>(4)
                .unwrap()
                .checked_add(workspace_bytes_classifier::<f64>(4).unwrap())
                .unwrap()
                .max(admission_bytes(4).unwrap())
        );
        assert_eq!(
            f32_peak,
            fit_row_bytes_classifier::<f32>(4)
                .unwrap()
                .checked_add(workspace_bytes_classifier::<f32>(4).unwrap())
                .unwrap()
                .max(admission_bytes(4).unwrap())
        );
        if verified_host_layout() {
            assert_eq!(f64_peak, 1719);
            assert_eq!(f32_peak, 1415);
            assert_eq!(fit_row_bytes_classifier::<f64>(4), Some(608));
            assert_eq!(fit_row_bytes_classifier::<f32>(4), Some(416));
            assert_eq!(workspace_bytes_classifier::<f64>(4), Some(1111));
            assert_eq!(workspace_bytes_classifier::<f32>(4), Some(999));
            assert_eq!(
                regression_memory::fit_row_bytes::<f64>(4).unwrap()
                    + build::workspace_bytes::<f64>(4).unwrap(),
                1559
            );
            assert_eq!(portable_peak::<f64>(4, 4), Some(1719));
            assert_eq!(portable_peak::<f32>(4, 4), Some(1415));
        }
        // Arithmetic capacity-limit interpretation boundaries only (exact,
        // one-below, one-above); classifier admission and actual allocation are
        // later packages. Structural allocation/capacity checks are exercised in
        // structural_workspace_preflight_matches_actual_capacities above.
        let within_limit = |bytes: usize, limit: usize| bytes <= limit;
        for peak in [f64_peak, f32_peak] {
            assert!(within_limit(peak, peak));
            assert!(!within_limit(peak, peak.checked_sub(1).unwrap()));
            assert!(within_limit(peak, peak.checked_add(1).unwrap()));
        }
    }

    #[test]
    fn memory_formula_and_overflow_boundaries() {
        assert_eq!(admission_bytes(usize::MAX), None);
        assert_eq!(fit_row_bytes_classifier::<f64>(usize::MAX), None);
        assert_eq!(fit_row_bytes_classifier::<f32>(usize::MAX), None);
        assert_eq!(workspace_bytes_classifier::<f64>(usize::MAX), None);
        assert_eq!(workspace_bytes_classifier::<f32>(usize::MAX), None);
        assert_eq!(workspace_bytes_classifier::<f64>(0), None);
        assert_eq!(workspace_bytes_classifier::<f32>(0), None);
        assert_eq!(fit_workspace_peak_bytes::<f64>(usize::MAX, 4), None);
        assert_eq!(fit_workspace_peak_bytes::<f64>(4, usize::MAX), None);
        // Extreme node-size helper overflow through the shared formula.
        assert_eq!(portable_workspace::<f64>(1, usize::MAX), None);
        assert_eq!(structural::workspace_bytes::<f64>(1, usize::MAX), None);
    }

    #[test]
    fn retained_model_bytes_checked() {
        let tree_size = size_of::<DecisionTree64>();
        let node_size = size_of::<DecisionTreeNode64>();
        let expected = 64usize + 3 * tree_size + (2 + 4 + 3) * node_size;
        assert_eq!(
            retained_bytes_for_model(64, 3, tree_size, [2, 4, 3], node_size),
            Some(expected)
        );
        assert_eq!(
            retained_bytes_for_model(0, 0, tree_size, [], node_size),
            Some(0)
        );
        // Candidate tree inclusion changes retained bytes.
        let without_candidate =
            retained_bytes_for_model(64, 2, tree_size, [2, 4], node_size).unwrap();
        let with_candidate =
            retained_bytes_for_model(64, 2, tree_size, [2, 4, 3], node_size).unwrap();
        assert_eq!(with_candidate - without_candidate, 3 * node_size);

        // Overflow at each variable stage.
        assert_eq!(retained_bytes_for_model(usize::MAX, 1, 1, [], 1), None);
        assert_eq!(retained_bytes_for_model(0, usize::MAX, 2, [], 1), None);
        assert_eq!(retained_bytes_for_model(0, 0, 1, [usize::MAX], 2), None);
        assert_eq!(retained_bytes_for_model(usize::MAX, 0, 0, [1], 1), None);
        assert_eq!(
            retained_bytes_for_model(usize::MAX, 0, 0, [], 1),
            Some(usize::MAX)
        );
    }

    #[test]
    fn decoder_scratch_upper_bound_checked() {
        let stack_unit = size_of::<(usize, usize, usize)>();
        let fixed = (MAX_DEPTH + 3) * stack_unit + size_of::<Sha256>() + 32;
        let node64 = size_of::<DecisionTreeNode64>();
        let node32 = size_of::<DecisionTreeNode>();
        assert_eq!(decoder_scratch_upper_bound::<f64>(0), Some(fixed));
        assert_eq!(decoder_scratch_upper_bound::<f32>(0), Some(fixed));
        for nodes in [1usize, 3, 7, 1024] {
            assert_eq!(
                decoder_scratch_upper_bound::<f64>(nodes),
                Some(nodes * node64 + fixed)
            );
            assert_eq!(
                decoder_scratch_upper_bound::<f32>(nodes),
                Some(nodes * node32 + fixed)
            );
        }
        assert_eq!(decoder_scratch_upper_bound::<f64>(usize::MAX), None);
        assert_eq!(
            decoder_scratch_upper_bound::<f64>(usize::MAX / node64),
            None
        );
        assert_eq!(decoder_scratch_upper_bound::<f32>(usize::MAX), None);
    }

    #[test]
    fn grouped_output_payload_sizes_checked() {
        assert_eq!(grouped_output_bytes::<f64>(0), Some(0));
        assert_eq!(grouped_output_bytes::<f64>(1), Some(size_of::<f64>()));
        assert_eq!(grouped_output_bytes::<f64>(5), Some(5 * size_of::<f64>()));
        assert_eq!(grouped_output_bytes::<f32>(0), Some(0));
        assert_eq!(grouped_output_bytes::<f32>(1), Some(size_of::<f32>()));
        assert_eq!(grouped_output_bytes::<f32>(5), Some(5 * size_of::<f32>()));
        assert_eq!(grouped_output_bytes::<u8>(0), Some(0));
        assert_eq!(grouped_output_bytes::<u8>(1), Some(1));
        assert_eq!(grouped_output_bytes::<u8>(5), Some(5));
        assert_eq!(grouped_output_bytes::<u8>(usize::MAX), Some(usize::MAX));
        assert_eq!(grouped_output_bytes::<f64>(usize::MAX), None);
        assert_eq!(
            grouped_output_bytes::<f64>(usize::MAX / size_of::<f64>() + 1),
            None
        );
        assert_eq!(grouped_output_bytes::<f32>(usize::MAX), None);
        // Header is accounted separately, not folded into payload bytes.
        assert_eq!(grouped_output_bytes::<f64>(1), Some(size_of::<f64>()));
        assert!(size_of::<Vec<f64>>() >= size_of::<f64>());
    }

    #[test]
    fn workspace_failure_distinctions_are_executable() {
        // Neutral failure remains distinct and maps to classifier identities.
        assert_eq!(
            TreeWorkspace::<f64>::new(usize::MAX).err(),
            Some(WorkspaceError::NodeCapacityOverflow)
        );
        assert_eq!(
            TreeWorkspace::<f64>::new(usize::MAX / 4).err(),
            Some(WorkspaceError::AllocationFailed)
        );
        assert!(matches!(
            map_workspace_error(WorkspaceError::NodeCapacityOverflow),
            GradientBoostingClassifierError::NumericOverflow {
                phase: "tree node capacity"
            }
        ));
        assert!(matches!(
            map_workspace_error(WorkspaceError::AllocationFailed),
            GradientBoostingClassifierError::AllocationFailed
        ));
        // Regression mapping preserves the exact phase and allocation identity.
        assert!(matches!(
            BuildWorkspace::<f64>::new(usize::MAX),
            Err(GradientBoostingError::NumericOverflow {
                phase: "tree node capacity"
            })
        ));
        assert!(matches!(
            BuildWorkspace::<f64>::new(usize::MAX / 4),
            Err(GradientBoostingError::AllocationFailed)
        ));
        assert!(matches!(
            BuildWorkspace::<f32>::new(usize::MAX / 4),
            Err(GradientBoostingError::AllocationFailed)
        ));
    }
}
