//! Logical fit memory accounting for GB-2.

use std::mem::size_of;

use super::scoring::Scalar;

/// Live admission pair: a `DuplicateEntry` (two `usize`) plus a slot (`usize`),
/// 24 bytes per row on a 64-bit target (widened from 16 after the `u32`→`usize`
/// change).
pub(crate) fn admission_bytes(n: usize) -> Option<usize> {
    n.checked_mul(3 * size_of::<usize>())
}

pub(crate) fn fit_row_bytes<P: Scalar>(n: usize) -> Option<usize> {
    let scalar = size_of::<P>();
    let index = size_of::<usize>();
    let pair = size_of::<(P, usize)>();
    let mut bytes = n.checked_mul(3 * scalar)?;
    bytes = bytes.checked_add(n.checked_mul(3 * index)?)?;
    bytes = bytes.checked_add(n.checked_mul(2 * pair)?)?;
    bytes.checked_add(n.checked_mul(4 * scalar)?)
}
