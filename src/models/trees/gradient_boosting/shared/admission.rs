//! Objective-neutral eligible-row ordering, duplicate and index/width helpers.
//!
//! These helpers preserve the regression admission allocation order, deterministic
//! heapsort comparison counting and first-failure diagnostics. Objective-specific
//! error identities and scheduled-charge arithmetic remain in the callers.

/// Source-row eligibility entry ordered by `(row, position)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DuplicateEntry {
    pub(crate) row: usize,
    pub(crate) position: usize,
}

/// First out-of-range eligible index observed in caller order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct IndexFailure {
    pub(crate) position: usize,
    pub(crate) row: usize,
    pub(crate) len: usize,
}

/// First selected ragged row observed in caller order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WidthFailure {
    pub(crate) position: usize,
    pub(crate) row: usize,
    pub(crate) expected: usize,
    pub(crate) actual: usize,
}

/// Neutral index/width scan outcome; callers decide precedence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct IndexWidthScan {
    pub(crate) index_error: Option<IndexFailure>,
    pub(crate) width_error: Option<WidthFailure>,
}

/// Neutral unique-slot admission failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UniqueFailure {
    AllocationFailed,
    Duplicate {
        row: usize,
        first_position: usize,
        duplicate_position: usize,
    },
}

/// Ascending unique source-row slots and exact heapsort comparison count.
///
/// `actual_sort` is widened scalar diagnostic accounting. It is narrowed by
/// callers through checked conversion where the approved `u64` result is
/// required; it is never truncated, wrapped or saturated here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UniqueRows {
    pub(crate) slots: Vec<usize>,
    pub(crate) actual_sort: u128,
}

/// Lexicographic ordering by `(row, original position)`.
pub(crate) fn entry_less(left: DuplicateEntry, right: DuplicateEntry) -> bool {
    (left.row, left.position) < (right.row, right.position)
}

/// Sifts down one heap node, accumulating exact comparisons in `u128`.
///
/// The ordinary `+= 1` increments are provably safe on every supported
/// target: `usize` is at most 64 bits, so `n <= usize::MAX <= 2^64 - 1` and
/// `ceil_log2(max(n, 2)) <= 64`. The approved admission comparison bound is
/// `2*n*ceil_log2(max(n, 2)) + 2*n <= 130*n < 2^72`, which is far below
/// `u128::MAX`; the build and extraction loops never exceed that bound.
fn sift_down(entries: &mut [DuplicateEntry], mut root: usize, end: usize, comparisons: &mut u128) {
    loop {
        let mut selected = root;
        let child = 2 * root + 1;
        if child < end {
            *comparisons += 1;
            if entry_less(entries[selected], entries[child]) {
                selected = child;
            }
        }
        if child + 1 < end {
            *comparisons += 1;
            if entry_less(entries[selected], entries[child + 1]) {
                selected = child + 1;
            }
        }
        if selected == root {
            break;
        }
        entries.swap(root, selected);
        root = selected;
    }
}

/// Deterministic heapsort returning the exact actual comparison count.
pub(crate) fn heapsort(entries: &mut [DuplicateEntry]) -> u128 {
    let n = entries.len();
    let mut comparisons = 0u128;
    if n < 2 {
        return comparisons;
    }
    for root in (0..n / 2).rev() {
        sift_down(entries, root, n, &mut comparisons);
    }
    for end in (1..n).rev() {
        entries.swap(0, end);
        sift_down(entries, 0, end, &mut comparisons);
    }
    comparisons
}

/// Scans eligible positions for the first out-of-range index and first ragged
/// selected row without indexing out of range.
pub(crate) fn scan_index_width(
    eligible_rows: &[usize],
    row_count: usize,
    expected_width: usize,
    mut width_of: impl FnMut(usize) -> usize,
) -> IndexWidthScan {
    let mut index_error = None;
    let mut width_error = None;
    for (position, &row) in eligible_rows.iter().enumerate() {
        if row >= row_count {
            index_error.get_or_insert(IndexFailure {
                position,
                row,
                len: row_count,
            });
            continue;
        }
        let actual = width_of(row);
        if actual != expected_width {
            width_error.get_or_insert(WidthFailure {
                position,
                row,
                expected: expected_width,
                actual,
            });
        }
    }
    IndexWidthScan {
        index_error,
        width_error,
    }
}

/// Allocates entries, sorts deterministically, lets the caller perform its
/// objective-specific scheduling between heapsort and slot allocation, then
/// allocates slots and rejects duplicates.
pub(crate) fn unique_sorted_rows_with_hook<T>(
    eligible_rows: &[usize],
    after_sort: impl FnOnce() -> T,
) -> Result<(UniqueRows, T), UniqueFailure> {
    let rows = eligible_rows.len();
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(rows)
        .map_err(|_| UniqueFailure::AllocationFailed)?;
    for (position, &row) in eligible_rows.iter().enumerate() {
        entries.push(DuplicateEntry { row, position });
    }
    let actual_sort = heapsort(&mut entries);
    let hook_value = after_sort();

    let mut slots = Vec::new();
    slots
        .try_reserve_exact(rows)
        .map_err(|_| UniqueFailure::AllocationFailed)?;
    let mut previous: Option<DuplicateEntry> = None;
    for &entry in &entries {
        if let Some(prior) = previous {
            if prior.row == entry.row {
                return Err(UniqueFailure::Duplicate {
                    row: prior.row,
                    first_position: prior.position,
                    duplicate_position: entry.position,
                });
            }
        }
        slots.push(entry.row);
        previous = Some(entry);
    }
    Ok((UniqueRows { slots, actual_sort }, hook_value))
}

/// Sorts eligible positions and returns ascending unique source-row slots.
pub(crate) fn unique_sorted_rows(eligible_rows: &[usize]) -> Result<UniqueRows, UniqueFailure> {
    unique_sorted_rows_with_hook(eligible_rows, || ()).map(|(rows, ())| rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_ordering_is_lexicographic_by_row_then_position() {
        let wide = 1usize << (usize::BITS - 1);
        let a = DuplicateEntry {
            row: wide,
            position: 1,
        };
        let b = DuplicateEntry {
            row: wide,
            position: 2,
        };
        let c = DuplicateEntry {
            row: wide.saturating_add(1),
            position: 0,
        };
        assert!(entry_less(a, b));
        assert!(!entry_less(b, a));
        assert!(entry_less(b, c));
        assert!(!entry_less(c, a));
        assert_eq!(
            std::mem::size_of::<DuplicateEntry>(),
            2 * std::mem::size_of::<usize>()
        );
    }

    #[test]
    fn heapsort_counts_zero_for_small_inputs_and_is_deterministic() {
        let mut empty: [DuplicateEntry; 0] = [];
        assert_eq!(heapsort(&mut empty), 0);
        let mut one = [DuplicateEntry {
            row: 9,
            position: 0,
        }];
        assert_eq!(heapsort(&mut one), 0);
        let mut two = [
            DuplicateEntry {
                row: 2,
                position: 0,
            },
            DuplicateEntry {
                row: 1,
                position: 1,
            },
        ];
        assert_eq!(heapsort(&mut two), 1);
        assert_eq!(two[0].row, 1);
        assert_eq!(two[1].row, 2);

        let input = [
            DuplicateEntry {
                row: 5,
                position: 0,
            },
            DuplicateEntry {
                row: 1,
                position: 1,
            },
            DuplicateEntry {
                row: 4,
                position: 2,
            },
            DuplicateEntry {
                row: 2,
                position: 3,
            },
        ];
        let mut first = input;
        let mut second = input;
        assert_eq!(heapsort(&mut first), heapsort(&mut second));
        assert_eq!(
            first.map(|e| (e.row, e.position)),
            second.map(|e| (e.row, e.position))
        );
        assert_eq!(
            first.map(|e| (e.row, e.position)),
            [(1, 1), (2, 3), (4, 2), (5, 0)]
        );
    }

    #[test]
    fn scan_records_first_index_and_width_failures_without_oob_indexing() {
        let scan = scan_index_width(&[0, 99, 1, 98], 2, 2, |row| if row == 0 { 2 } else { 3 });
        assert_eq!(
            scan.index_error,
            Some(IndexFailure {
                position: 1,
                row: 99,
                len: 2
            })
        );
        assert_eq!(
            scan.width_error,
            Some(WidthFailure {
                position: 2,
                row: 1,
                expected: 2,
                actual: 3
            })
        );

        let width_first = scan_index_width(&[1, 9], 2, 2, |_| 5);
        assert_eq!(
            width_first.width_error,
            Some(WidthFailure {
                position: 0,
                row: 1,
                expected: 2,
                actual: 5
            })
        );
        assert_eq!(
            width_first.index_error,
            Some(IndexFailure {
                position: 1,
                row: 9,
                len: 2
            })
        );

        let clean = scan_index_width(&[1, 0], 2, 2, |_| 2);
        assert_eq!(clean, IndexWidthScan::default());
    }

    #[test]
    fn unique_rows_return_ascending_slots_and_actual_sort_count() {
        let rows = unique_sorted_rows(&[3, 0, 2, 1]).unwrap();
        assert_eq!(rows.slots, vec![0, 1, 2, 3]);
        assert!(rows.actual_sort > 0);
        let empty = unique_sorted_rows(&[]).unwrap();
        assert!(empty.slots.is_empty());
        assert_eq!(empty.actual_sort, 0);
        let single = unique_sorted_rows(&[7]).unwrap();
        assert_eq!(single.slots, vec![7]);
        assert_eq!(single.actual_sort, 0);
    }

    #[test]
    fn duplicates_report_lowest_row_and_earliest_two_positions() {
        let failure = unique_sorted_rows(&[5, 2, 5, 2, 2]).unwrap_err();
        assert_eq!(
            failure,
            UniqueFailure::Duplicate {
                row: 2,
                first_position: 1,
                duplicate_position: 3,
            }
        );
        let three = unique_sorted_rows(&[4, 4, 4]).unwrap_err();
        assert_eq!(
            three,
            UniqueFailure::Duplicate {
                row: 4,
                first_position: 0,
                duplicate_position: 1,
            }
        );
        let later_lowest = unique_sorted_rows(&[9, 8, 9, 8, 7, 7]).unwrap_err();
        assert_eq!(
            later_lowest,
            UniqueFailure::Duplicate {
                row: 7,
                first_position: 4,
                duplicate_position: 5,
            }
        );
    }

    #[test]
    fn hook_runs_after_sort_before_slot_allocation_and_returns_value() {
        let mut calls = 0;
        let (rows, value) = unique_sorted_rows_with_hook(&[2, 0, 1], || {
            calls += 1;
            42_u64
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(value, 42);
        assert_eq!(rows.slots, vec![0, 1, 2]);

        let mut failed_calls = 0;
        let failure = unique_sorted_rows_with_hook(&[1, 1], || {
            failed_calls += 1;
            7_u64
        })
        .unwrap_err();
        assert_eq!(
            failure,
            UniqueFailure::Duplicate {
                row: 1,
                first_position: 0,
                duplicate_position: 1
            }
        );
        assert_eq!(failed_calls, 1);
    }

    #[test]
    fn ordinary_comparison_counts_match_independent_literals() {
        let mk = |rows: &[usize]| -> Vec<DuplicateEntry> {
            rows.iter()
                .enumerate()
                .map(|(position, &row)| DuplicateEntry { row, position })
                .collect()
        };
        let check = |rows: &[usize], expected: u128, sorted: &[(usize, usize)]| {
            let mut entries = mk(rows);
            assert_eq!(heapsort(&mut entries), expected);
            let actual: Vec<(usize, usize)> = entries.iter().map(|e| (e.row, e.position)).collect();
            assert_eq!(actual, sorted);
        };

        let mut empty: Vec<DuplicateEntry> = Vec::new();
        assert_eq!(heapsort(&mut empty), 0);
        let mut one = [DuplicateEntry {
            row: 5,
            position: 0,
        }];
        assert_eq!(heapsort(&mut one), 0);

        check(&[2, 1], 1, &[(1, 1), (2, 0)]);
        check(&[0, 1, 2, 3], 7, &[(0, 0), (1, 1), (2, 2), (3, 3)]);
        check(&[3, 2, 1, 0], 6, &[(0, 3), (1, 2), (2, 1), (3, 0)]);
        check(&[2, 0, 3, 1], 6, &[(0, 1), (1, 3), (2, 0), (3, 2)]);
        check(&[5, 1, 4, 2], 6, &[(1, 1), (2, 3), (4, 2), (5, 0)]);
        check(&[1, 1, 1, 1], 7, &[(1, 0), (1, 1), (1, 2), (1, 3)]);
        check(&[6, 2, 4], 3, &[(2, 1), (4, 2), (6, 0)]);
    }

    #[test]
    fn reverse_extraction_heap_family_matches_independent_counts() {
        fn build_family(n: usize) -> Vec<DuplicateEntry> {
            let mut heap = vec![DuplicateEntry {
                row: 0,
                position: 0,
            }];
            for m in 1..n {
                let j = m - 1;
                let min_entry = heap[j];
                let mut next = heap.clone();
                let mut path = Vec::new();
                let mut cur = j;
                loop {
                    path.push(cur);
                    if cur == 0 {
                        break;
                    }
                    cur = (cur - 1) / 2;
                }
                path.reverse();
                for t in 0..path.len() - 1 {
                    next[path[t + 1]] = heap[path[t]];
                }
                next[path[0]] = min_entry;
                next.push(min_entry);
                next[0] = DuplicateEntry {
                    row: m,
                    position: m,
                };
                heap = next;
            }
            heap
        }

        fn expected_build_comparisons(n: usize) -> u128 {
            let mut count = 0u128;
            for root in 0..n / 2 {
                let child = 2 * root + 1;
                if child < n {
                    count += 1;
                }
                if child + 1 < n {
                    count += 1;
                }
            }
            count
        }

        fn expected_extraction_comparisons(n: usize) -> u128 {
            let mut count = 0u128;
            for m in 1..n {
                let floor = (usize::BITS - 1 - m.leading_zeros()) as u128;
                let even = if m % 2 == 0 { 1u128 } else { 0u128 };
                count += 2 * floor - even;
            }
            count
        }

        for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
            let family = build_family(n);
            for i in 1..n {
                let parent = (i - 1) / 2;
                assert!(!entry_less(family[parent], family[i]));
            }
            let build = expected_build_comparisons(n);
            let extraction = expected_extraction_comparisons(n);
            let expected = build + extraction;
            let mut entries = family.clone();
            assert_eq!(heapsort(&mut entries), expected);
            let sorted_pairs: Vec<(usize, usize)> =
                entries.iter().map(|e| (e.row, e.position)).collect();
            let expected_pairs: Vec<(usize, usize)> = (0..n).map(|key| (key, key)).collect();
            assert_eq!(sorted_pairs, expected_pairs);

            match n {
                4 => {
                    assert_eq!((build, extraction, expected), (3, 3, 6));
                }
                8 => {
                    assert_eq!((build, extraction, expected), (7, 17, 24));
                }
                16 => {
                    assert_eq!((build, extraction, expected), (15, 61, 76));
                }
                17 => {
                    assert_eq!((build, extraction, expected), (16, 68, 84));
                }
                _ => {}
            }
        }
    }

    #[test]
    fn wide_comparison_accumulator_crosses_u64_boundary_exactly() {
        let mut entries = [
            DuplicateEntry {
                row: 0,
                position: 0,
            },
            DuplicateEntry {
                row: 1,
                position: 1,
            },
            DuplicateEntry {
                row: 2,
                position: 2,
            },
            DuplicateEntry {
                row: 3,
                position: 3,
            },
        ];
        let mut comparisons = u64::MAX as u128 - 1;
        sift_down(&mut entries, 0, 4, &mut comparisons);
        // Two genuine increments carry the accumulator past u64::MAX without
        // wrapping (would be 0) or saturating (would be u64::MAX).
        assert_eq!(comparisons, u64::MAX as u128 + 1);
        assert!(comparisons > u64::MAX as u128);
        assert_eq!(
            entries.map(|e| (e.row, e.position)),
            [(2, 2), (1, 1), (0, 0), (3, 3)]
        );
    }
}
