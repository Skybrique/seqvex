//! Objective-neutral stable gather sorting and distinct-boundary mechanics.
//!
//! Extracted from regression tree construction (IP-SH5) without changing the
//! merge-sort algorithm, comparison ordering or comparison-count convention.

use std::cmp::Ordering;

use super::super::scoring::Scalar;

/// Bottom-up stable merge sort over `(value, slot)` pairs returning comparisons.
pub(crate) fn stable_sort_gather<P: Scalar>(
    items: &mut [(P, usize)],
    scratch: &mut [(P, usize)],
) -> u64 {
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

/// Ascending numeric value, deterministic slot tie-break.
fn less<P: Scalar>(left: (P, usize), right: (P, usize)) -> bool {
    match left.0.partial_cmp(&right.0) {
        Some(Ordering::Less) => true,
        Some(Ordering::Equal) => left.1 < right.1,
        _ => false,
    }
}

fn merge<P: Scalar>(
    items: &mut [(P, usize)],
    scratch: &mut [(P, usize)],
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

/// Distinct boundary iff the represented preceding value is strictly less
/// than the following value.
pub(crate) fn distinct_boundary<P: Scalar>(preceding: P, following: P) -> bool {
    preceding < following
}

#[cfg(test)]
mod tests {
    use super::{distinct_boundary, stable_sort_gather};

    fn sort_f64_case(input: &[(f64, usize)], expected: &[(f64, usize)], expected_comparisons: u64) {
        let mut items = input.to_vec();
        let mut scratch = vec![(0.0_f64, 0usize); items.len()];
        let comparisons = stable_sort_gather(&mut items, &mut scratch);
        assert_eq!(comparisons, expected_comparisons, "comparison count");
        let actual: Vec<(u64, usize)> = items.iter().map(|&(v, s)| (v.to_bits(), s)).collect();
        let wanted: Vec<(u64, usize)> = expected.iter().map(|&(v, s)| (v.to_bits(), s)).collect();
        assert_eq!(actual, wanted, "sorted output");
    }

    fn sort_f32_case(input: &[(f32, usize)], expected: &[(f32, usize)], expected_comparisons: u64) {
        let mut items = input.to_vec();
        let mut scratch = vec![(0.0_f32, 0usize); items.len()];
        let comparisons = stable_sort_gather(&mut items, &mut scratch);
        assert_eq!(comparisons, expected_comparisons, "comparison count");
        let actual: Vec<(u32, usize)> = items.iter().map(|&(v, s)| (v.to_bits(), s)).collect();
        let wanted: Vec<(u32, usize)> = expected.iter().map(|&(v, s)| (v.to_bits(), s)).collect();
        assert_eq!(actual, wanted, "sorted output");
    }

    #[test]
    fn stable_sort_gather_matches_independent_f64_cases_and_counts() {
        sort_f64_case(&[], &[], 0);
        sort_f64_case(&[(1.0, 7)], &[(1.0, 7)], 0);
        sort_f64_case(&[(1.0, 0), (2.0, 1)], &[(1.0, 0), (2.0, 1)], 1);
        sort_f64_case(&[(2.0, 1), (1.0, 0)], &[(1.0, 0), (2.0, 1)], 1);
        sort_f64_case(
            &[(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 4)],
            &[(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 4)],
            8,
        );
        sort_f64_case(
            &[(4.0, 4), (3.0, 3), (2.0, 2), (1.0, 1), (0.0, 0)],
            &[(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 4)],
            5,
        );
        sort_f64_case(
            &[(3.0, 2), (1.0, 0), (2.0, 1)],
            &[(1.0, 0), (2.0, 1), (3.0, 2)],
            3,
        );
        sort_f64_case(
            &[(5.0, 5), (3.0, 3), (1.0, 1), (4.0, 4), (0.0, 0), (2.0, 2)],
            &[(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 4), (5.0, 5)],
            9,
        );
        sort_f64_case(
            &[
                (6.0, 6),
                (5.0, 5),
                (4.0, 4),
                (3.0, 3),
                (2.0, 2),
                (1.0, 1),
                (0.0, 0),
            ],
            &[
                (0.0, 0),
                (1.0, 1),
                (2.0, 2),
                (3.0, 3),
                (4.0, 4),
                (5.0, 5),
                (6.0, 6),
            ],
            9,
        );
        sort_f64_case(
            &[(2.0, 5), (1.0, 4), (2.0, 1), (1.0, 8), (2.0, 2), (1.0, 9)],
            &[(1.0, 4), (1.0, 8), (1.0, 9), (2.0, 1), (2.0, 2), (2.0, 5)],
            11,
        );
        sort_f64_case(
            &[(1.0, 9), (1.0, 2), (1.0, 7), (0.0, 3), (0.0, 1)],
            &[(0.0, 1), (0.0, 3), (1.0, 2), (1.0, 7), (1.0, 9)],
            6,
        );
        sort_f64_case(
            &[(-0.0, 2), (0.0, 1), (-0.0, 0), (0.0, 3)],
            &[(-0.0, 0), (0.0, 1), (-0.0, 2), (0.0, 3)],
            5,
        );
        let one = 1.0_f64;
        let next = f64::from_bits(one.to_bits() + 1);
        sort_f64_case(
            &[(next, 3), (one, 2), (next, 1), (one, 0)],
            &[(one, 0), (one, 2), (next, 1), (next, 3)],
            5,
        );
        sort_f64_case(
            &[
                (f64::MAX, 2),
                (f64::MIN, 0),
                (1.0e300, 1),
                (0.0, 3),
                (-1.0e300, 4),
            ],
            &[
                (f64::MIN, 0),
                (-1.0e300, 4),
                (0.0, 3),
                (1.0e300, 1),
                (f64::MAX, 2),
            ],
            7,
        );
    }

    #[test]
    fn stable_sort_gather_matches_independent_f32_cases_and_counts() {
        sort_f32_case(&[], &[], 0);
        sort_f32_case(&[(1.0, 7)], &[(1.0, 7)], 0);
        sort_f32_case(&[(1.0, 0), (2.0, 1)], &[(1.0, 0), (2.0, 1)], 1);
        sort_f32_case(&[(2.0, 1), (1.0, 0)], &[(1.0, 0), (2.0, 1)], 1);
        sort_f32_case(
            &[(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 4), (5.0, 5)],
            &[(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 4), (5.0, 5)],
            9,
        );
        sort_f32_case(
            &[(5.0, 5), (4.0, 4), (3.0, 3), (2.0, 2), (1.0, 1), (0.0, 0)],
            &[(0.0, 0), (1.0, 1), (2.0, 2), (3.0, 3), (4.0, 4), (5.0, 5)],
            7,
        );
        sort_f32_case(
            &[(3.0, 2), (1.0, 0), (2.0, 1)],
            &[(1.0, 0), (2.0, 1), (3.0, 2)],
            3,
        );
        sort_f32_case(
            &[(2.0, 4), (0.0, 0), (1.0, 6), (2.0, 1), (0.0, 2)],
            &[(0.0, 0), (0.0, 2), (1.0, 6), (2.0, 1), (2.0, 4)],
            7,
        );
        sort_f32_case(
            &[(2.0, 5), (1.0, 4), (2.0, 1), (1.0, 8), (2.0, 2), (1.0, 9)],
            &[(1.0, 4), (1.0, 8), (1.0, 9), (2.0, 1), (2.0, 2), (2.0, 5)],
            11,
        );
        sort_f32_case(
            &[(-0.0, 2), (0.0, 1), (-0.0, 0), (0.0, 3)],
            &[(-0.0, 0), (0.0, 1), (-0.0, 2), (0.0, 3)],
            5,
        );
        let one = 1.0_f32;
        let next = f32::from_bits(one.to_bits() + 1);
        sort_f32_case(
            &[(next, 3), (one, 2), (next, 1), (one, 0)],
            &[(one, 0), (one, 2), (next, 1), (next, 3)],
            5,
        );
        sort_f32_case(
            &[
                (f32::MAX, 2),
                (f32::MIN, 0),
                (1.0e30_f32, 1),
                (0.0, 3),
                (-1.0e30_f32, 4),
            ],
            &[
                (f32::MIN, 0),
                (-1.0e30_f32, 4),
                (0.0, 3),
                (1.0e30_f32, 1),
                (f32::MAX, 2),
            ],
            7,
        );
    }

    #[test]
    fn distinct_boundary_preserves_equal_signed_zero_and_adjacent_rules() {
        let one64 = 1.0_f64;
        let next64 = f64::from_bits(one64.to_bits() + 1);
        assert!(!distinct_boundary(-0.0_f64, 0.0_f64));
        assert!(!distinct_boundary(0.0_f64, -0.0_f64));
        assert!(!distinct_boundary(one64, one64));
        assert!(distinct_boundary(one64, next64));
        assert!(!distinct_boundary(next64, one64));
        assert!(distinct_boundary(f64::MIN, f64::MAX));
        assert!(!distinct_boundary(f64::MAX, f64::MAX));

        let one32 = 1.0_f32;
        let next32 = f32::from_bits(one32.to_bits() + 1);
        assert!(!distinct_boundary(-0.0_f32, 0.0_f32));
        assert!(!distinct_boundary(0.0_f32, -0.0_f32));
        assert!(!distinct_boundary(one32, one32));
        assert!(distinct_boundary(one32, next32));
        assert!(!distinct_boundary(next32, one32));
        assert!(distinct_boundary(f32::MIN, f32::MAX));
        assert!(!distinct_boundary(f32::MAX, f32::MAX));
    }
}
