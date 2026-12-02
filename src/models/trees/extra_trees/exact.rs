//! Exact dyadic split scoring for Extra Trees.
//!
//! The score is computed from the original labels as an exact integer in units
//! of the profile's least subnormal, then rounded once to the profile width with
//! nearest-even. No floating-point arithmetic is used after label conversion, so
//! Profile C never materialises an `f64` value.
//!
//! Scoring uses a **profile-sized, reusable, in-place scratch**: 47 limbs for
//! Profile C and 209 limbs for Profile A, matching the approved live-buffer
//! table. Every buffer tracks its active `len`; operations touch only active
//! limbs. Construction initialises the scratch once per fit worker; each
//! candidate resets the sum lengths and overwrites the active ranges, so a
//! narrow candidate after a wide one never reads stale limbs.

use std::cmp::Ordering;

/// Little-endian limb buffer with an active prefix length.
#[derive(Clone, Copy, Debug)]
pub(super) struct Buffer<const N: usize> {
    limbs: [u64; N],
    len: usize,
}

impl<const N: usize> Buffer<N> {
    pub(super) const fn zero() -> Self {
        Self {
            limbs: [0; N],
            len: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.len = 0;
    }

    pub(super) fn set_u64(&mut self, value: u64) {
        if value == 0 {
            self.len = 0;
        } else {
            self.limbs[0] = value;
            self.len = 1;
        }
    }

    pub(super) fn is_zero(&self) -> bool {
        self.len == 0
    }

    pub(super) fn as_u64(&self) -> u64 {
        if self.len == 0 {
            0
        } else {
            debug_assert!(self.len == 1);
            self.limbs[0]
        }
    }

    fn normalize(&mut self) {
        while self.len > 0 && self.limbs[self.len - 1] == 0 {
            self.len -= 1;
        }
    }

    pub(super) fn bit_len(&self) -> u32 {
        if self.len == 0 {
            return 0;
        }
        (self.len as u32 - 1) * 64 + (64 - self.limbs[self.len - 1].leading_zeros())
    }

    pub(super) fn bit(&self, index: u32) -> bool {
        let limb = (index / 64) as usize;
        if limb >= self.len {
            return false;
        }
        (self.limbs[limb] >> (index % 64)) & 1 == 1
    }

    pub(super) fn any_bits_below(&self, count: u32) -> bool {
        let full = (count / 64) as usize;
        if full > 0 {
            for &limb in &self.limbs[..full.min(self.len)] {
                if limb != 0 {
                    return true;
                }
            }
        }
        let remainder = count % 64;
        if remainder > 0 && full < self.len {
            return self.limbs[full] & ((1u64 << remainder) - 1) != 0;
        }
        false
    }

    fn cmp_buffer<const M: usize>(&self, other: &Buffer<M>) -> Ordering {
        self.cmp_slice(&other.limbs[..other.len])
    }

    fn cmp_slice(&self, rhs: &[u64]) -> Ordering {
        match self.len.cmp(&rhs.len()) {
            Ordering::Equal => {
                for index in (0..self.len).rev() {
                    match self.limbs[index].cmp(&rhs[index]) {
                        Ordering::Equal => {}
                        ordering => return ordering,
                    }
                }
                Ordering::Equal
            }
            ordering => ordering,
        }
    }

    fn add_slice_assign(&mut self, rhs: &[u64]) {
        let max = self.len.max(rhs.len());
        let mut carry = 0u64;
        for index in 0..max {
            let a = if index < self.len {
                self.limbs[index]
            } else {
                0
            };
            let b = if index < rhs.len() { rhs[index] } else { 0 };
            let (partial, overflow_a) = a.overflowing_add(b);
            let (sum, overflow_b) = partial.overflowing_add(carry);
            self.limbs[index] = sum;
            carry = u64::from(overflow_a) + u64::from(overflow_b);
        }
        self.len = max;
        if carry != 0 {
            assert!(self.len < N, "exact sum exceeds the scratch buffer");
            self.limbs[self.len] = carry;
            self.len += 1;
        }
        self.normalize();
    }

    fn sub_slice_assign(&mut self, rhs: &[u64]) {
        let mut borrow = 0u64;
        for index in 0..self.len {
            let a = self.limbs[index];
            let b = if index < rhs.len() { rhs[index] } else { 0 };
            let (partial, borrow_a) = a.overflowing_sub(b);
            let (difference, borrow_b) = partial.overflowing_sub(borrow);
            self.limbs[index] = difference;
            borrow = u64::from(borrow_a) + u64::from(borrow_b);
        }
        debug_assert_eq!(borrow, 0, "exact subtraction underflow");
        self.normalize();
    }

    fn add_limb_at(&mut self, index: usize, value: u64) {
        let mut carry = value;
        let mut index = index;
        while carry != 0 {
            assert!(index < N, "exact remainder exceeds the scratch buffer");
            if index >= self.len {
                self.limbs[index] = 0;
                self.len = index + 1;
            }
            let (sum, overflow) = self.limbs[index].overflowing_add(carry);
            self.limbs[index] = sum;
            carry = u64::from(overflow);
            index += 1;
        }
        self.normalize();
    }

    /// Adds `value << shift`, used to assemble the division remainder.
    pub(super) fn add_shifted_u64(&mut self, value: u64, shift: u32) {
        if value == 0 {
            return;
        }
        let limb = (shift / 64) as usize;
        let bit = shift % 64;
        let low = value << bit;
        let high = if bit == 0 { 0 } else { value >> (64 - bit) };
        self.add_limb_at(limb, low);
        if high != 0 {
            self.add_limb_at(limb + 1, high);
        }
    }

    pub(super) fn mul_small_into<const M: usize>(&self, factor: u64, out: &mut Buffer<M>) {
        out.reset();
        if self.is_zero() || factor == 0 {
            return;
        }
        let mut carry: u128 = 0;
        for index in 0..self.len {
            let accumulated = (self.limbs[index] as u128) * (factor as u128) + carry;
            out.limbs[index] = accumulated as u64;
            carry = accumulated >> 64;
        }
        let mut index = self.len;
        while carry != 0 {
            assert!(index < M, "exact product exceeds the scratch buffer");
            out.limbs[index] = carry as u64;
            carry >>= 64;
            index += 1;
        }
        out.len = index;
    }

    pub(super) fn square_into<const M: usize>(&self, out: &mut Buffer<M>) {
        debug_assert!(2 * self.len <= M);
        out.reset();
        if self.is_zero() {
            return;
        }
        let out_len = 2 * self.len;
        for limb in &mut out.limbs[..out_len] {
            *limb = 0;
        }
        for i in 0..self.len {
            let mut carry: u128 = 0;
            for j in 0..self.len {
                let index = i + j;
                let accumulated = (out.limbs[index] as u128)
                    + (self.limbs[i] as u128) * (self.limbs[j] as u128)
                    + carry;
                out.limbs[index] = accumulated as u64;
                carry = accumulated >> 64;
            }
            let mut index = i + self.len;
            while carry != 0 {
                assert!(index < M, "exact square exceeds the scratch buffer");
                let accumulated = out.limbs[index] as u128 + carry;
                out.limbs[index] = accumulated as u64;
                carry = accumulated >> 64;
                index += 1;
            }
        }
        out.len = out_len;
        out.normalize();
    }

    pub(super) fn shr_into<const M: usize>(&self, shift: u32, out: &mut Buffer<M>) {
        out.reset();
        let limb_shift = (shift / 64) as usize;
        let bit_shift = shift % 64;
        if self.is_zero() || limb_shift >= self.len {
            return;
        }
        let out_len = self.len - limb_shift;
        debug_assert!(out_len <= M);
        for (index, slot) in out.limbs[..out_len].iter_mut().enumerate() {
            let source = index + limb_shift;
            let low = self.limbs[source] >> bit_shift;
            let high = if bit_shift == 0 || source + 1 >= self.len {
                0
            } else {
                self.limbs[source + 1] << (64 - bit_shift)
            };
            *slot = low | high;
        }
        out.len = out_len;
        out.normalize();
    }

    /// Copies the low `count` bits into `out`, writing the full active range
    /// (including zero gap limbs) so a reusable buffer cannot leak stale limbs.
    pub(super) fn low_into<const M: usize>(&self, count: u32, out: &mut Buffer<M>) {
        out.reset();
        if count == 0 || self.is_zero() {
            return;
        }
        let full = (count / 64) as usize;
        let remainder = count % 64;
        let copy_len = full.min(self.len);
        out.limbs[..copy_len].copy_from_slice(&self.limbs[..copy_len]);
        for limb in &mut out.limbs[copy_len..full] {
            *limb = 0;
        }
        if remainder > 0 {
            debug_assert!(full < M);
            out.limbs[full] = if full < self.len {
                self.limbs[full] & ((1u64 << remainder) - 1)
            } else {
                0
            };
            out.len = full + 1;
        } else {
            out.len = full;
        }
        out.normalize();
    }

    pub(super) fn shl_u64_into<const M: usize>(value: u64, shift: u32, out: &mut Buffer<M>) {
        out.reset();
        if value == 0 {
            return;
        }
        let limb = (shift / 64) as usize;
        let bit = shift % 64;
        debug_assert!(limb < M);
        for slot in &mut out.limbs[..limb] {
            *slot = 0;
        }
        out.limbs[limb] = value << bit;
        let high = if bit == 0 { 0 } else { value >> (64 - bit) };
        if high != 0 {
            assert!(limb + 1 < M, "shift exceeds the scratch buffer");
            out.limbs[limb + 1] = high;
            out.len = limb + 2;
        } else {
            out.len = limb + 1;
        }
    }

    /// Divides in place by a single limb and returns the remainder.
    pub(super) fn div_rem_u64_in_place(&mut self, divisor: u64) -> u64 {
        debug_assert!(divisor != 0);
        let mut remainder: u128 = 0;
        for index in (0..self.len).rev() {
            let current = (remainder << 64) | (self.limbs[index] as u128);
            self.limbs[index] = (current / divisor as u128) as u64;
            remainder = current % divisor as u128;
        }
        self.normalize();
        remainder as u64
    }

    fn shr_to_u64(&self, shift: u32) -> u64 {
        let limb = (shift / 64) as usize;
        let bit = shift % 64;
        if limb >= self.len {
            return 0;
        }
        let low = self.limbs[limb] >> bit;
        let high = if bit == 0 || limb + 1 >= self.len {
            0
        } else {
            self.limbs[limb + 1] << (64 - bit)
        };
        low | high
    }
}

/// Signed exact label sum in units of the profile's least subnormal.
///
/// The scratch owns two of these (left and right). Signs live beside the
/// buffers so a candidate reset only clears two lengths and two flags.
pub(super) struct Scratch<
    const K: usize,
    const N: usize,
    const A: usize,
    const Q: usize,
    const R: usize,
    const D: usize,
    const DIV: usize,
> {
    k_left: Buffer<K>,
    k_right: Buffer<K>,
    n: Buffer<N>,
    a: Buffer<A>,
    q: Buffer<Q>,
    r: Buffer<R>,
    d: Buffer<D>,
    /// Reserved division/compare working set from the approved live budget.
    /// The in-place divide needs only a scalar remainder, so this buffer stays
    /// counted and unused.
    #[allow(dead_code)]
    div: Buffer<DIV>,
    k_left_neg: bool,
    k_right_neg: bool,
}

/// Profile C scratch: 47 live limbs.
pub(super) type Scratch32 = Scratch<4, 5, 10, 8, 4, 4, 8>;
/// Profile A scratch: 209 live limbs.
pub(super) type Scratch64 = Scratch<24, 25, 50, 34, 18, 18, 16>;

pub(super) const SCRATCH32_LIMBS: usize = 47;
pub(super) const SCRATCH64_LIMBS: usize = 209;

const _: () = {
    assert!(2 * 4 + 5 + 10 + 8 + 4 + 4 + 8 == SCRATCH32_LIMBS);
    assert!(2 * 24 + 25 + 50 + 34 + 18 + 18 + 16 == SCRATCH64_LIMBS);
};

impl<
    const K: usize,
    const N: usize,
    const A: usize,
    const Q: usize,
    const R: usize,
    const D: usize,
    const DIV: usize,
> Scratch<K, N, A, Q, R, D, DIV>
{
    pub(super) fn new() -> Self {
        Self {
            k_left: Buffer::zero(),
            k_right: Buffer::zero(),
            n: Buffer::zero(),
            a: Buffer::zero(),
            q: Buffer::zero(),
            r: Buffer::zero(),
            d: Buffer::zero(),
            div: Buffer::zero(),
            k_left_neg: false,
            k_right_neg: false,
        }
    }

    pub(super) fn reset(&mut self) {
        self.k_left.reset();
        self.k_right.reset();
        self.k_left_neg = false;
        self.k_right_neg = false;
    }
}

/// Width-specific profile constants.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProfileParams {
    /// Bits between an integer label unit and `1.0` (`149` f32, `1074` f64).
    pub e: u32,
    /// Profile precision (`24` f32, `53` f64).
    pub precision: u32,
    /// Stored significand bits (`23` f32, `52` f64).
    pub frac_bits: u32,
}

const F32_PARAMS: ProfileParams = ProfileParams {
    e: 149,
    precision: 24,
    frac_bits: 23,
};
const F64_PARAMS: ProfileParams = ProfileParams {
    e: 1074,
    precision: 53,
    frac_bits: 52,
};

/// Bit length of `|value| · 2^E` without constructing a limb buffer.
pub(super) fn unit_bit_len_f32(value: f32) -> u32 {
    let bits = value.to_bits();
    let exponent = (bits >> 23) & 0xff;
    let fraction = u64::from(bits & ((1u32 << 23) - 1));
    if exponent == 0 {
        if fraction == 0 {
            0
        } else {
            64 - fraction.leading_zeros()
        }
    } else {
        let significand = fraction | (1u64 << 23);
        (64 - significand.leading_zeros()) + (exponent - 1)
    }
}

/// Bit length of `|value| · 2^E` without constructing a limb buffer.
pub(super) fn unit_bit_len_f64(value: f64) -> u32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as u32;
    let fraction = bits & ((1u64 << 52) - 1);
    if exponent == 0 {
        if fraction == 0 {
            0
        } else {
            64 - fraction.leading_zeros()
        }
    } else {
        let significand = fraction | (1u64 << 52);
        (64 - significand.leading_zeros()) + (exponent - 1)
    }
}

fn write_shifted_u64<const N: usize>(buffer: &mut Buffer<N>, value: u64, shift: u32) {
    buffer.reset();
    if value == 0 {
        return;
    }
    let limb = (shift / 64) as usize;
    let bit = shift % 64;
    debug_assert!(limb < N);
    for slot in &mut buffer.limbs[..limb] {
        *slot = 0;
    }
    buffer.limbs[limb] = value << bit;
    let high = if bit == 0 { 0 } else { value >> (64 - bit) };
    if high != 0 {
        assert!(limb + 1 < N, "label magnitude exceeds the scratch buffer");
        buffer.limbs[limb + 1] = high;
        buffer.len = limb + 2;
    } else {
        buffer.len = limb + 1;
    }
}

fn write_label_f32(buffer: &mut Buffer<5>, value: f32) -> bool {
    let bits = value.to_bits();
    let negative = bits >> 31 != 0;
    let exponent = (bits >> 23) & 0xff;
    let fraction = u64::from(bits & ((1u32 << 23) - 1));
    if exponent == 0 {
        buffer.set_u64(fraction);
        return negative;
    }
    let significand = fraction | (1u64 << 23);
    write_shifted_u64(buffer, significand, exponent - 1);
    negative
}

fn write_label_f64(buffer: &mut Buffer<25>, value: f64) -> bool {
    let bits = value.to_bits();
    let negative = bits >> 63 != 0;
    let exponent = ((bits >> 52) & 0x7ff) as u32;
    let fraction = bits & ((1u64 << 52) - 1);
    if exponent == 0 {
        buffer.set_u64(fraction);
        return negative;
    }
    let significand = fraction | (1u64 << 52);
    write_shifted_u64(buffer, significand, exponent - 1);
    negative
}

fn signed_add_into<const K: usize, const L: usize>(
    sum: &mut Buffer<K>,
    sum_neg: &mut bool,
    add: &Buffer<L>,
    add_neg: bool,
) {
    if add.is_zero() {
        return;
    }
    let add_len = add.len;
    debug_assert!(add_len <= K, "addend exceeds the sum buffer");
    if sum.is_zero() {
        sum.limbs[..add_len].copy_from_slice(&add.limbs[..add_len]);
        sum.len = add_len;
        *sum_neg = add_neg;
        return;
    }
    if *sum_neg == add_neg {
        sum.add_slice_assign(&add.limbs[..add_len]);
        return;
    }
    match sum.cmp_slice(&add.limbs[..add_len]) {
        Ordering::Greater => sum.sub_slice_assign(&add.limbs[..add_len]),
        Ordering::Equal => {
            sum.len = 0;
            *sum_neg = false;
        }
        Ordering::Less => {
            let old_len = sum.len;
            let mut borrow = 0u64;
            for index in 0..add_len {
                let a = add.limbs[index];
                let s = if index < old_len { sum.limbs[index] } else { 0 };
                let (partial, borrow_a) = a.overflowing_sub(s);
                let (difference, borrow_b) = partial.overflowing_sub(borrow);
                sum.limbs[index] = difference;
                borrow = u64::from(borrow_a) + u64::from(borrow_b);
            }
            debug_assert_eq!(borrow, 0);
            sum.len = add_len;
            sum.normalize();
            *sum_neg = add_neg;
        }
    }
}

pub(super) fn add_left32(scratch: &mut Scratch32, value: f32) {
    let negative = write_label_f32(&mut scratch.n, value);
    let Scratch {
        k_left,
        k_left_neg,
        n,
        ..
    } = scratch;
    signed_add_into(k_left, k_left_neg, n, negative);
}

pub(super) fn add_right32(scratch: &mut Scratch32, value: f32) {
    let negative = write_label_f32(&mut scratch.n, value);
    let Scratch {
        k_right,
        k_right_neg,
        n,
        ..
    } = scratch;
    signed_add_into(k_right, k_right_neg, n, negative);
}

pub(super) fn add_left64(scratch: &mut Scratch64, value: f64) {
    let negative = write_label_f64(&mut scratch.n, value);
    let Scratch {
        k_left,
        k_left_neg,
        n,
        ..
    } = scratch;
    signed_add_into(k_left, k_left_neg, n, negative);
}

pub(super) fn add_right64(scratch: &mut Scratch64, value: f64) {
    let negative = write_label_f64(&mut scratch.n, value);
    let Scratch {
        k_right,
        k_right_neg,
        n,
        ..
    } = scratch;
    signed_add_into(k_right, k_right_neg, n, negative);
}

pub(super) fn score32(scratch: &mut Scratch32, n_left: usize, n_right: usize) -> Option<u64> {
    score(scratch, n_left, n_right, F32_PARAMS)
}

pub(super) fn score64(scratch: &mut Scratch64, n_left: usize, n_right: usize) -> Option<u64> {
    score(scratch, n_left, n_right, F64_PARAMS)
}

fn score<
    const K: usize,
    const N: usize,
    const A: usize,
    const Q: usize,
    const R: usize,
    const D: usize,
    const DIV: usize,
>(
    scratch: &mut Scratch<K, N, A, Q, R, D, DIV>,
    n_left: usize,
    n_right: usize,
    params: ProfileParams,
) -> Option<u64> {
    let n = (n_left + n_right) as u128;
    let m = n
        .checked_mul(n_left as u128)?
        .checked_mul(n_right as u128)?;
    if m == 0 || m > u64::MAX as u128 {
        return None;
    }

    let left_neg = scratch.k_left_neg;
    let right_neg = scratch.k_right_neg;
    let Scratch {
        k_left,
        k_right,
        n,
        a,
        q,
        r,
        d,
        ..
    } = scratch;

    // N' = n_R·K_L − n_L·K_R. The first product lands in N'; the second lands
    // in A (large enough for a single product) and is subtracted in place.
    k_left.mul_small_into(n_right as u64, n);
    k_right.mul_small_into(n_left as u64, a);
    let mut numerator_neg = left_neg;
    signed_add_into(n, &mut numerator_neg, &*a, !right_neg);
    if n.is_zero() {
        return None;
    }

    // A = N'^2; q = A >> E; r = (A mod 2^E) + (remainder·2^E).
    n.square_into(a);
    a.shr_into(params.e, q);
    a.low_into(params.e, r);
    let remainder = q.div_rem_u64_in_place(m as u64);
    r.add_shifted_u64(remainder, params.e);
    round_from_scratch(&*q, &*r, d, m as u64, params)
}

fn round_from_scratch<const Q: usize, const R: usize, const D: usize>(
    q: &Buffer<Q>,
    r: &Buffer<R>,
    d: &mut Buffer<D>,
    m: u64,
    params: ProfileParams,
) -> Option<u64> {
    let t = q.bit_len() as i64 - params.precision as i64;
    if t <= 0 {
        // 2r compared with M·2^E is equivalent to r compared with M·2^(E-1).
        Buffer::<D>::shl_u64_into(m, params.e - 1, d);
        let rounded = q.as_u64();
        let rounded = match r.cmp_buffer(d) {
            Ordering::Less => rounded,
            Ordering::Greater => rounded + 1,
            Ordering::Equal => {
                if rounded % 2 == 0 {
                    rounded
                } else {
                    rounded + 1
                }
            }
        };
        if rounded == 0 { None } else { Some(rounded) }
    } else {
        let t = t as u32;
        let significand = q.shr_to_u64(t);
        let guard = q.bit(t - 1);
        let sticky = q.any_bits_below(t - 1) || !r.is_zero();
        let mut significand = significand;
        let mut t = t;
        if guard && (sticky || significand & 1 == 1) {
            significand += 1;
            if significand == (1u64 << params.precision) {
                significand >>= 1;
                t += 1;
            }
        }
        let exponent_field = t as u64 + 1;
        debug_assert!(
            exponent_field < (1u64 << (64 - params.frac_bits - 1)),
            "score exponent exceeded the profile field"
        );
        let fraction = significand - (1u64 << (params.precision - 1));
        Some((exponent_field << params.frac_bits) | fraction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score_f32(left: &[f32], right: &[f32]) -> Option<u32> {
        let mut scratch = Scratch32::new();
        for &value in left {
            add_left32(&mut scratch, value);
        }
        for &value in right {
            add_right32(&mut scratch, value);
        }
        score32(&mut scratch, left.len(), right.len()).map(|bits| bits as u32)
    }

    fn score_f64(left: &[f64], right: &[f64]) -> Option<u64> {
        let mut scratch = Scratch64::new();
        for &value in left {
            add_left64(&mut scratch, value);
        }
        for &value in right {
            add_right64(&mut scratch, value);
        }
        score64(&mut scratch, left.len(), right.len())
    }

    #[test]
    fn large_offset_fixtures_score_a_quarter() {
        assert_eq!(
            score_f32(&[2f32.powi(24), 1.0], &[2f32.powi(24), 0.0]),
            Some(0x3E80_0000)
        );
        assert_eq!(
            score_f64(&[2f64.powi(53), 1.0], &[2f64.powi(53), 0.0]),
            Some(0x3FD0_0000_0000_0000)
        );
    }

    #[test]
    fn one_row_per_child_scores_the_least_subnormal() {
        assert_eq!(score_f32(&[2f32.powi(-74)], &[0.0]), Some(1));
        assert_eq!(score_f64(&[2f64.powi(-536)], &[0.0]), Some(2));
    }

    #[test]
    fn least_subnormal_f64_w1_is_below_the_half_denominator() {
        // 2^-1074 is the least subnormal; the W=1 score path rounds to zero.
        assert_eq!(score_f64(&[f64::from_bits(1)], &[0.0]), None);
    }

    #[test]
    fn weighted_gain_controls_round_up_to_eta() {
        let f32_left = [3.0f32 * 2f32.powi(-77); 4];
        let f32_right = [0.0f32; 4];
        assert_eq!(score_f32(&f32_left, &f32_right), Some(1));

        let f64_left = [3.0f64 * 2f64.powi(-540); 8];
        let f64_right = [0.0f64; 8];
        assert_eq!(score_f64(&f64_left, &f64_right), Some(1));
    }

    #[test]
    fn unrepresentable_positive_gain_is_skipped() {
        assert_eq!(score_f32(&[2f32.powi(-148)], &[0.0]), None);
    }

    #[test]
    fn carry_controls_construct_the_expected_bits() {
        let mut scratch = Scratch32::new();
        scratch.q.set_u64((1u64 << 25) - 1);
        scratch.r.reset();
        assert_eq!(
            round_from_scratch(&scratch.q, &scratch.r, &mut scratch.d, 1, F32_PARAMS),
            Some(0x0180_0000)
        );

        scratch.q.set_u64((1u64 << 25) - 2);
        scratch.r.reset();
        assert_eq!(
            round_from_scratch(&scratch.q, &scratch.r, &mut scratch.d, 1, F32_PARAMS),
            Some(0x017F_FFFF)
        );

        let mut scratch = Scratch64::new();
        scratch.q.set_u64((1u64 << 54) - 1);
        scratch.r.reset();
        assert_eq!(
            round_from_scratch(&scratch.q, &scratch.r, &mut scratch.d, 1, F64_PARAMS),
            Some(0x0030_0000_0000_0000)
        );
    }

    #[test]
    fn least_normal_fixtures_construct_the_expected_bits() {
        let mut scratch = Scratch32::new();
        scratch.q.set_u64(1u64 << 23);
        scratch.r.reset();
        assert_eq!(
            round_from_scratch(&scratch.q, &scratch.r, &mut scratch.d, 1, F32_PARAMS),
            Some(0x0080_0000)
        );

        let mut scratch = Scratch64::new();
        scratch.q.set_u64(1u64 << 52);
        scratch.r.reset();
        assert_eq!(
            round_from_scratch(&scratch.q, &scratch.r, &mut scratch.d, 1, F64_PARAMS),
            Some(0x0010_0000_0000_0000)
        );
    }

    #[test]
    fn scratch_sizes_fit_the_approved_live_budget() {
        assert_eq!(2 * 4 + 5 + 10 + 8 + 4 + 4 + 8, SCRATCH32_LIMBS);
        assert_eq!(2 * 24 + 25 + 50 + 34 + 18 + 18 + 16, SCRATCH64_LIMBS);
        // Limb arrays plus eight length words and the two sign flags.
        assert!(std::mem::size_of::<Scratch32>() <= SCRATCH32_LIMBS * 8 + 10 * 8);
        assert!(std::mem::size_of::<Scratch64>() <= SCRATCH64_LIMBS * 8 + 10 * 8);
    }

    #[test]
    fn narrow_candidate_after_wide_does_not_read_stale_limbs() {
        let mut scratch = Scratch32::new();
        add_left32(&mut scratch, 2f32.powi(24));
        add_left32(&mut scratch, 1.0);
        add_right32(&mut scratch, 2f32.powi(24));
        add_right32(&mut scratch, 0.0);
        assert_eq!(score32(&mut scratch, 2, 2), Some(0x3E80_0000));

        scratch.reset();
        add_left32(&mut scratch, 2f32.powi(-74));
        add_right32(&mut scratch, 0.0);
        assert_eq!(score32(&mut scratch, 1, 1), Some(1));

        let mut scratch = Scratch64::new();
        add_left64(&mut scratch, 2f64.powi(53));
        add_left64(&mut scratch, 1.0);
        add_right64(&mut scratch, 2f64.powi(53));
        add_right64(&mut scratch, 0.0);
        assert_eq!(score64(&mut scratch, 2, 2), Some(0x3FD0_0000_0000_0000));

        scratch.reset();
        add_left64(&mut scratch, 2f64.powi(-536));
        add_right64(&mut scratch, 0.0);
        assert_eq!(score64(&mut scratch, 1, 1), Some(2));
    }
}
