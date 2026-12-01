//! Narrow, behaviour-preserving building blocks shared by the tree family.
//!
//! These helpers are deliberately small. They do not own candidate enumeration,
//! fitting policy, row admission, or model construction; those stay with each
//! trainer. The two consumers are the existing Decision Tree fitter and the
//! Extra Trees trainer.

/// Stable partition of an admitted row slice.
///
/// Rows for which `goes_left` returns `true` keep their relative order and move
/// to the front; the remaining rows keep their relative order behind them.
/// `scratch` is overwritten and must be at least as long as `rows`. The return
/// value is the number of left rows (the split boundary).
///
/// The count and placement loops are the two charged row passes; the final
/// `copy_from_slice` is a memory move that the winning-partition charge
/// includes but that is not a row visit.
pub(crate) fn stable_partition(
    rows: &mut [usize],
    scratch: &mut [usize],
    goes_left: impl Fn(usize) -> bool,
) -> usize {
    debug_assert!(scratch.len() >= rows.len());
    let scratch = &mut scratch[..rows.len()];

    let mut left_count = 0usize;
    for &row in rows.iter() {
        if goes_left(row) {
            left_count += 1;
        }
    }

    let mut left = 0usize;
    let mut right = left_count;
    for &row in rows.iter() {
        if goes_left(row) {
            scratch[left] = row;
            left += 1;
        } else {
            scratch[right] = row;
            right += 1;
        }
    }

    rows.copy_from_slice(scratch);
    left_count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_is_stable_and_preserves_multiplicity() {
        let mut rows = [3, 1, 4, 1, 5, 9, 2, 6];
        let mut scratch = [0usize; 8];
        let mid = stable_partition(&mut rows, &mut scratch, |row| row % 2 == 1);
        assert_eq!(mid, 5);
        assert_eq!(rows, [3, 1, 1, 5, 9, 4, 2, 6]);
    }
}
