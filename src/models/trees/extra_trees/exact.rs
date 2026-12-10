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

    /// Inserts `src << shift` into `self`, which must contain only bits below
    /// `shift`. Returns `None` if the required length exceeds `N`.
    pub(super) fn insert_shifted_disjoint<const M: usize>(
        &mut self,
        src: &Buffer<M>,
        shift: u32,
    ) -> Option<()> {
        if src.is_zero() {
            return Some(());
        }
        let required = src.bit_len().checked_add(shift)?.div_ceil(64) as usize;
        if required > N {
            return None;
        }

        let new_len = self.len.max(required);
        self.limbs[self.len..new_len].fill(0);
        let offset = (shift / 64) as usize;
        let bits = shift % 64;

        for (i, &limb) in src.limbs[..src.len].iter().enumerate() {
            self.limbs[offset + i] |= limb << bits;
            if bits != 0 {
                let high = limb >> (64 - bits);
                if high != 0 {
                    self.limbs[offset + i + 1] |= high;
                }
            }
        }
        self.len = new_len;
        Some(())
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

    /// Streamed Knuth Algorithm D (design §4.3).
    ///
    /// `self` is the raw dividend and receives the quotient in `self[0..q_len]`;
    /// `window` is the four-limb scratch holding the rolling remainder. The
    /// normalized dividend is read virtually: `norm(i)` combines `self[i]` and
    /// `self[i-1]` only and is taken before `self[i]` is overwritten with its
    /// quotient digit. Returns `q_len`.
    #[allow(dead_code)] // wired by the internal wide scorer
    pub(super) fn div_rem_streamed<const R: usize>(
        &mut self,
        divisor: &[u64],
        window: &mut [u64],
        remainder_out: &mut Buffer<R>,
    ) -> (usize, DivideStats) {
        let d = divisor.len();
        assert!((1..=3).contains(&d));
        debug_assert!(R >= d);
        remainder_out.reset();
        window.fill(0);
        let mut stats = DivideStats::default();

        if self.len < d {
            let len = self.len;
            remainder_out.limbs[..len].copy_from_slice(&self.limbs[..len]);
            remainder_out.len = len;
            self.len = 0;
            return (0, stats);
        }

        let s = divisor[d - 1].leading_zeros();
        let mut vn = [0u64; 3];
        if s == 0 {
            vn[..d].copy_from_slice(divisor);
        } else {
            let mut carry = 0u64;
            for i in 0..d {
                let value = divisor[i];
                vn[i] = (value << s) | carry;
                carry = value >> (64 - s);
            }
            debug_assert_eq!(carry, 0);
        }

        let w_u = self.len;
        let raw = |u: &[u64; N], i: isize| -> u64 {
            if i < 0 || i as usize >= w_u {
                0
            } else {
                u[i as usize]
            }
        };
        let norm = |u: &[u64; N], i: isize| -> u64 {
            let cur = raw(u, i);
            if s == 0 {
                cur
            } else {
                let prev = raw(u, i - 1);
                (cur << s) | (prev >> (64 - s))
            }
        };

        // Seed the rolling remainder with the top d normalized words.
        let mut r = [0u64; 4];
        for (offset, i) in (w_u as isize - d as isize + 1..=w_u as isize).enumerate() {
            r[offset] = norm(&self.limbs, i);
        }

        let p = w_u - d + 1;
        let mut q_len = 0usize;
        for j in (0..p).rev() {
            stats.trials += 1;
            let next = norm(&self.limbs, j as isize);
            let mut win = [0u64; 4];
            win[0] = next;
            win[1..=d].copy_from_slice(&r[..d]);

            let qhat: u128;
            if d == 1 {
                let numerator = ((win[1] as u128) << 64) | win[0] as u128;
                qhat = numerator / vn[0] as u128;
                r[0] = (numerator % vn[0] as u128) as u64;
            } else {
                let hi = ((win[d] as u128) << 64) | win[d - 1] as u128;
                let mut q = hi / vn[d - 1] as u128;
                if q > u64::MAX as u128 {
                    q = u64::MAX as u128;
                }
                let mut rhat = hi - q * vn[d - 1] as u128;
                for _ in 0..2 {
                    if rhat >= 1u128 << 64 {
                        break;
                    }
                    let lhs = q * vn[d - 2] as u128;
                    let rhs = (rhat << 64) | win[d - 2] as u128;
                    if lhs <= rhs {
                        break;
                    }
                    q -= 1;
                    stats.corrections += 1;
                    rhat += vn[d - 1] as u128;
                }

                let mut borrow = 0u64;
                let mut carry = 0u64;
                for i in 0..d {
                    let prod = q * vn[i] as u128 + carry as u128;
                    carry = (prod >> 64) as u64;
                    let low = prod as u64;
                    let (diff, b1) = win[i].overflowing_sub(low);
                    let (diff, b2) = diff.overflowing_sub(borrow);
                    win[i] = diff;
                    borrow = u64::from(b1) + u64::from(b2);
                }
                let (diff, b1) = win[d].overflowing_sub(carry);
                let (diff, b2) = diff.overflowing_sub(borrow);
                win[d] = diff;
                if b1 || b2 {
                    q -= 1;
                    stats.add_backs += 1;
                    let mut carry_out = 0u64;
                    for i in 0..d {
                        let (sum, c1) = win[i].overflowing_add(vn[i]);
                        let (sum, c2) = sum.overflowing_add(carry_out);
                        win[i] = sum;
                        carry_out = u64::from(c1) + u64::from(c2);
                    }
                    let (sum, _) = win[d].overflowing_add(carry_out);
                    win[d] = sum;
                }
                r[..d].copy_from_slice(&win[..d]);
                qhat = q;
            }

            self.limbs[j] = qhat as u64;
            if q_len == 0 && qhat != 0 {
                q_len = j + 1;
            }
        }

        self.len = q_len;
        window[..d].copy_from_slice(&r[..d]);

        if s == 0 {
            remainder_out.limbs[..d].copy_from_slice(&r[..d]);
            remainder_out.len = d;
        } else {
            for i in 0..d {
                let low = r[i] >> s;
                let high = if i + 1 < d { r[i + 1] << (64 - s) } else { 0 };
                remainder_out.limbs[i] = low | high;
            }
            remainder_out.len = d;
        }
        remainder_out.normalize();
        (q_len, stats)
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

/// Instrumented divide work for the Algorithm D controls.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct DivideStats {
    pub(super) trials: u64,
    pub(super) corrections: u64,
    pub(super) add_backs: u64,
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
/// Wide Profile C scratch: 47 live limbs.
pub(super) type Scratch32Wide = Scratch<4, 5, 10, 8, 6, 6, 4>;
/// Wide Profile A scratch: 206 live limbs.
pub(super) type Scratch64Wide = Scratch<25, 26, 52, 34, 20, 20, 4>;

pub(super) const SCRATCH32_LIMBS: usize = 47;
pub(super) const SCRATCH64_LIMBS: usize = 209;
pub(super) const SCRATCH32_WIDE_LIMBS: usize = 47;
pub(super) const SCRATCH64_WIDE_LIMBS: usize = 206;

const _: () = {
    assert!(2 * 4 + 5 + 10 + 8 + 4 + 4 + 8 == SCRATCH32_LIMBS);
    assert!(2 * 24 + 25 + 50 + 34 + 18 + 18 + 16 == SCRATCH64_LIMBS);
    assert!(2 * 4 + 5 + 10 + 8 + 6 + 6 + 4 == SCRATCH32_WIDE_LIMBS);
    assert!(2 * 25 + 26 + 52 + 34 + 20 + 20 + 4 == SCRATCH64_WIDE_LIMBS);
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
    /// Total storage bits (`32` f32, `64` f64).
    pub bits: u32,
}

const F32_PARAMS: ProfileParams = ProfileParams {
    e: 149,
    precision: 24,
    frac_bits: 23,
    bits: 32,
};
const F64_PARAMS: ProfileParams = ProfileParams {
    e: 1074,
    precision: 53,
    frac_bits: 52,
    bits: 64,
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

fn write_label_f32<const N: usize>(buffer: &mut Buffer<N>, value: f32) -> bool {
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

fn write_label_f64<const N: usize>(buffer: &mut Buffer<N>, value: f64) -> bool {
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

pub(super) fn add_left32<
    const K: usize,
    const N: usize,
    const A: usize,
    const Q: usize,
    const R: usize,
    const D: usize,
    const DIV: usize,
>(
    scratch: &mut Scratch<K, N, A, Q, R, D, DIV>,
    value: f32,
) {
    let negative = write_label_f32(&mut scratch.n, value);
    let Scratch {
        k_left,
        k_left_neg,
        n,
        ..
    } = scratch;
    signed_add_into(k_left, k_left_neg, n, negative);
}

pub(super) fn add_right32<
    const K: usize,
    const N: usize,
    const A: usize,
    const Q: usize,
    const R: usize,
    const D: usize,
    const DIV: usize,
>(
    scratch: &mut Scratch<K, N, A, Q, R, D, DIV>,
    value: f32,
) {
    let negative = write_label_f32(&mut scratch.n, value);
    let Scratch {
        k_right,
        k_right_neg,
        n,
        ..
    } = scratch;
    signed_add_into(k_right, k_right_neg, n, negative);
}

pub(super) fn add_left64<
    const K: usize,
    const N: usize,
    const A: usize,
    const Q: usize,
    const R: usize,
    const D: usize,
    const DIV: usize,
>(
    scratch: &mut Scratch<K, N, A, Q, R, D, DIV>,
    value: f64,
) {
    let negative = write_label_f64(&mut scratch.n, value);
    let Scratch {
        k_left,
        k_left_neg,
        n,
        ..
    } = scratch;
    signed_add_into(k_left, k_left_neg, n, negative);
}

pub(super) fn add_right64<
    const K: usize,
    const N: usize,
    const A: usize,
    const Q: usize,
    const R: usize,
    const D: usize,
    const DIV: usize,
>(
    scratch: &mut Scratch<K, N, A, Q, R, D, DIV>,
    value: f64,
) {
    let negative = write_label_f64(&mut scratch.n, value);
    let Scratch {
        k_right,
        k_right_neg,
        n,
        ..
    } = scratch;
    signed_add_into(k_right, k_right_neg, n, negative);
}

/// Outcome of the wide exact scorer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScoreOutcome {
    /// Finite score bits.
    Value(u64),
    /// Exact-zero or rounded-zero omission.
    Omit,
    /// Rounded result is non-finite for the profile.
    Range,
    /// Scratch capacity was exceeded.
    Scratch,
    /// Divisor exceeded the three-limb bound.
    Divisor,
}

pub(super) fn score32(scratch: &mut Scratch32, n_left: usize, n_right: usize) -> Option<u64> {
    score(scratch, n_left, n_right, F32_PARAMS)
}

pub(super) fn score64(scratch: &mut Scratch64, n_left: usize, n_right: usize) -> Option<u64> {
    score(scratch, n_left, n_right, F64_PARAMS)
}

pub(super) fn score_wide32(
    scratch: &mut Scratch32Wide,
    n_left: usize,
    n_right: usize,
) -> ScoreOutcome {
    score_wide(scratch, n_left, n_right, F32_PARAMS)
}

// Test-only injection of the defensive three-limb divisor overflow outcome.
#[cfg(test)]
thread_local! {
    pub(super) static FORCE_DIVISOR_OVERFLOW: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

pub(super) fn score_wide64(
    scratch: &mut Scratch64Wide,
    n_left: usize,
    n_right: usize,
) -> ScoreOutcome {
    score_wide(scratch, n_left, n_right, F64_PARAMS)
}

fn score_wide<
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
) -> ScoreOutcome {
    #[cfg(test)]
    if FORCE_DIVISOR_OVERFLOW.with(|flag| flag.replace(false)) {
        return ScoreOutcome::Divisor;
    }
    if n_left == 0 || n_right == 0 {
        return ScoreOutcome::Omit;
    }
    let n = n_left as u128 + n_right as u128;
    let p = n * n_left as u128;
    let t0 = (p as u64 as u128) * n_right as u128;
    let t1 = (p >> 64) * n_right as u128 + (t0 >> 64);
    let m_limbs = [t0 as u64, t1 as u64, (t1 >> 64) as u64];
    let mut d = 3usize;
    while d > 1 && m_limbs[d - 1] == 0 {
        d -= 1;
    }
    if d > 3 {
        return ScoreOutcome::Divisor;
    }

    let left_neg = scratch.k_left_neg;
    let right_neg = scratch.k_right_neg;
    let Scratch {
        k_left,
        k_right,
        n: n_buf,
        a,
        q,
        r,
        d: d_buf,
        div,
        ..
    } = scratch;
    k_left.mul_small_into(n_right as u64, n_buf);
    k_right.mul_small_into(n_left as u64, a);
    let mut numerator_neg = left_neg;
    signed_add_into(n_buf, &mut numerator_neg, &*a, !right_neg);
    if n_buf.is_zero() {
        return ScoreOutcome::Omit;
    }

    n_buf.square_into(a);
    a.shr_into(params.e, q);
    a.low_into(params.e, r);

    let mut remainder = Buffer::<4>::zero();
    let (_qlen, _stats) = q.div_rem_streamed(&m_limbs[..d], &mut div.limbs[..], &mut remainder);
    if r.insert_shifted_disjoint(&remainder, params.e).is_none() {
        return ScoreOutcome::Scratch;
    }

    let mut m_buf = Buffer::<3>::zero();
    m_buf.limbs[..d].copy_from_slice(&m_limbs[..d]);
    m_buf.len = d;
    round_wide(&*q, &*r, d_buf, &m_buf, params)
}

fn round_wide<const Q: usize, const R: usize, const D: usize>(
    q: &Buffer<Q>,
    r: &Buffer<R>,
    d_buf: &mut Buffer<D>,
    m: &Buffer<3>,
    params: ProfileParams,
) -> ScoreOutcome {
    let t = q.bit_len() as i64 - params.precision as i64;
    if t <= 0 {
        d_buf.reset();
        if d_buf.insert_shifted_disjoint(m, params.e - 1).is_none() {
            return ScoreOutcome::Scratch;
        }
        let rounded = q.as_u64();
        let rounded = match r.cmp_buffer(d_buf) {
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
        if rounded == 0 {
            ScoreOutcome::Omit
        } else {
            ScoreOutcome::Value(rounded)
        }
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
        let exp_bits = params.bits - 1 - params.frac_bits;
        let max_finite = (1u64 << exp_bits) - 2;
        if exponent_field > max_finite {
            return ScoreOutcome::Range;
        }
        let fraction = significand - (1u64 << (params.precision - 1));
        ScoreOutcome::Value((exponent_field << params.frac_bits) | fraction)
    }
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

    fn buffer_from_limbs<const N: usize>(limbs: &[u64]) -> Buffer<N> {
        let mut buffer = Buffer::<N>::zero();
        buffer.limbs[..limbs.len()].copy_from_slice(limbs);
        buffer.len = limbs.len();
        buffer.normalize();
        buffer
    }

    fn trim(limbs: &[u64]) -> Vec<u64> {
        let mut out = limbs.to_vec();
        while out.len() > 1 && out[out.len() - 1] == 0 {
            out.pop();
        }
        if out == [0] {
            out.clear();
        }
        out
    }

    fn ge(a: &[u64], b: &[u64]) -> bool {
        let at = trim(a);
        let bt = trim(b);
        if at.len() != bt.len() {
            return at.len() > bt.len();
        }
        for i in (0..at.len()).rev() {
            if at[i] != bt[i] {
                return at[i] > bt[i];
            }
        }
        true
    }

    fn sub_assign(a: &mut [u64], b: &[u64]) {
        let mut borrow = 0u64;
        for i in 0..a.len() {
            let bi = if i < b.len() { b[i] } else { 0 };
            let (x, b1) = a[i].overflowing_sub(bi);
            let (x, b2) = x.overflowing_sub(borrow);
            a[i] = x;
            borrow = u64::from(b1) + u64::from(b2);
        }
        debug_assert_eq!(borrow, 0);
    }

    /// Independent binary long division used only as a test oracle.
    fn reference_div_rem(dividend: &[u64], divisor: &[u64]) -> (Vec<u64>, Vec<u64>) {
        let d = trim(dividend);
        let v = trim(divisor);
        let bits = d
            .iter()
            .rposition(|&x| x != 0)
            .map_or(0, |i| (i + 1) * 64 - d[i].leading_zeros() as usize);
        let mut rem = vec![0u64; d.len() + 1];
        let mut quotient = vec![0u64; d.len()];
        for bit in (0..bits).rev() {
            let mut carry = 0u64;
            for limb in rem.iter_mut() {
                let next = *limb >> 63;
                *limb = (*limb << 1) | carry;
                carry = next;
            }
            rem[0] |= (d[bit / 64] >> (bit % 64)) & 1;
            if ge(&rem, &v) {
                sub_assign(&mut rem, &v);
                quotient[bit / 64] |= 1u64 << (bit % 64);
            }
        }
        (trim(&quotient), trim(&rem))
    }

    fn check_div(dividend: &[u64], divisor: &[u64]) {
        let mut q = buffer_from_limbs::<8>(dividend);
        let mut r = Buffer::<4>::zero();
        let mut window = [0u64; 4];
        let (qlen, _) = q.div_rem_streamed(divisor, &mut window, &mut r);
        let (rq, rr) = reference_div_rem(dividend, divisor);
        assert_eq!(
            &q.limbs[..qlen],
            rq.as_slice(),
            "quotient mismatch for {dividend:?} / {divisor:?}"
        );
        assert_eq!(
            &r.limbs[..r.len],
            rr.as_slice(),
            "remainder mismatch for {dividend:?} / {divisor:?}"
        );
    }

    #[test]
    fn div_rem_one_limb() {
        check_div(&[0xFFFF_FFFF_FFFF_FFFF, 0x1234], &[97]);
        check_div(&[0x1234_5678_9ABC_DEF0, 0x0], &[0xFFFF_FFFF_FFFF_FFFB]);
    }

    #[test]
    fn div_rem_shorter_dividend() {
        check_div(&[5], &[3, 1]);
    }

    #[test]
    fn div_rem_equal_dividend_divisor() {
        check_div(
            &[0xDEAD_BEEF_DEAD_BEEF, 0xCAFE_BABE],
            &[0xDEAD_BEEF_DEAD_BEEF, 0xCAFE_BABE],
        );
    }

    #[test]
    fn div_rem_two_correction() {
        // Design §4.3 two-correction fixture: V=[0,B-1,B/2], U=[0,0,0,B/2-1].
        let b_half = 1u64 << 63;
        check_div(&[0, 0, 0, b_half - 1], &[0, u64::MAX, b_half]);
    }

    #[test]
    fn div_rem_saturated_estimate() {
        // Top dividend limb equals the top divisor limb, forcing a capped qhat.
        check_div(
            &[0, 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF],
            &[0, 0xFFFF_FFFF_FFFF_FFFF],
        );
    }

    #[test]
    fn div_rem_shifted_add_back() {
        // Design §4.3 full-width add-back fixture: V=(B/4)·B^2+1, U=V·B^5+(V-1).
        let quarter = 1u64 << 62;
        let v = [1, 0, quarter];
        let u = [0, 0, quarter, 0, 0, 1, 0, quarter];
        check_div(&u, &v);
    }

    #[test]
    fn div_rem_two_correction_instrumented() {
        let b_half = 1u64 << 63;
        let mut q = buffer_from_limbs::<8>(&[0, 0, 0, b_half - 1]);
        let mut r = Buffer::<4>::zero();
        let mut window = [0u64; 4];
        let (_qlen, stats) = q.div_rem_streamed(&[0, u64::MAX, b_half], &mut window, &mut r);
        let work = (3 + 4 + 1) + stats.trials * 13 + (3 + 1);
        assert_eq!(stats.corrections, 2, "expected exactly two corrections");
        assert!(work <= 38, "work {work} exceeds D=38");
    }

    fn add_back_case(l: usize, expected_work: u64) {
        let quarter = 1u64 << 62;
        let v = [1u64, 0, quarter];
        let mut u = vec![0u64; l];
        u[2] = quarter; // V - 1
        u[l - 3] += 1; // B^(L-3)
        u[l - 1] += quarter; // (B/4)·B^(L-1)
        let mut q = buffer_from_limbs::<40>(&u);
        let mut r = Buffer::<4>::zero();
        let mut window = [0u64; 4];
        let (_qlen, stats) = q.div_rem_streamed(&v, &mut window, &mut r);
        let work = (3 + l as u64 + 1) + stats.trials * 13 + (3 + 1);
        assert_eq!(stats.trials, (l - 2) as u64, "trial count for L={l}");
        assert!(
            stats.add_backs >= 1,
            "expected a final-trial add-back at L={l}"
        );
        assert!(
            work <= expected_work,
            "work {work} exceeds D={expected_work}"
        );
        assert_eq!(work, expected_work, "reserved debit for L={l}");
        assert_eq!(q.limbs[l - 3], 1, "expected quotient B^(L-3) at L={l}");
        assert_eq!(r.limbs[2], quarter, "expected remainder V-1 at L={l}");
    }

    #[test]
    fn div_rem_add_back_l8() {
        add_back_case(8, 94);
    }

    #[test]
    fn div_rem_add_back_l34() {
        add_back_case(34, 458);
    }

    #[test]
    fn et_algorithm_d_correction_add_back() {
        // Charges are the Profile C/A ledger bases (401/4328) plus the reserved
        // Algorithm D debit, driven through the production `div_rem_streamed`.
        const BASE_C: u64 = 401;
        const BASE_A: u64 = 4_328;

        // Two-correction: divisor [0, B-1, B/2], dividend [0,0,0,B/2-1]; two trials.
        let b_half = 1u64 << 63;
        let mut q = buffer_from_limbs::<8>(&[0, 0, 0, b_half - 1]);
        let mut r = Buffer::<4>::zero();
        let mut window = [0u64; 4];
        let (_qlen, stats) = q.div_rem_streamed(&[0, u64::MAX, b_half], &mut window, &mut r);
        let two_correction = (3 + 4 + 1) + stats.trials * 13 + (3 + 1);
        assert_eq!(stats.corrections, 2);
        assert_eq!(two_correction, 38);
        assert_eq!(BASE_C + two_correction, 439);
        assert_eq!(BASE_A + two_correction, 4_366);

        // Shifted full-width add-back: L=8 (D=94) charges Profile C 495; L=34
        // (D=458) charges Profile A 4,786.
        let add_back = |l: usize| -> u64 {
            let quarter = 1u64 << 62;
            let v = [1u64, 0, quarter];
            let mut u = vec![0u64; l];
            u[2] = quarter;
            u[l - 3] += 1;
            u[l - 1] += quarter;
            let mut q = buffer_from_limbs::<40>(&u);
            let mut r = Buffer::<4>::zero();
            let mut window = [0u64; 4];
            let (_qlen, stats) = q.div_rem_streamed(&v, &mut window, &mut r);
            assert!(stats.add_backs >= 1, "expected add-back at L={l}");
            (3 + l as u64 + 1) + stats.trials * 13 + (3 + 1)
        };
        let l8 = add_back(8);
        assert_eq!(l8, 94);
        assert_eq!(BASE_C + l8, 495);
        let l34 = add_back(34);
        assert_eq!(l34, 458);
        assert_eq!(BASE_A + l34, 4_786);
    }

    #[test]
    fn wide_score_matches_legacy_f32() {
        let left = [0.0f32, 1.5, -2.0];
        let right = [0.5f32, 2.5];
        let mut legacy_scratch = Scratch32::new();
        for &v in &left {
            add_left32(&mut legacy_scratch, v);
        }
        for &v in &right {
            add_right32(&mut legacy_scratch, v);
        }
        let legacy = score32(&mut legacy_scratch, left.len(), right.len());
        let mut wide_scratch = Scratch32Wide::new();
        for &v in &left {
            add_left32(&mut wide_scratch, v);
        }
        for &v in &right {
            add_right32(&mut wide_scratch, v);
        }
        let wide = score_wide32(&mut wide_scratch, left.len(), right.len());
        match (legacy, wide) {
            (Some(l), ScoreOutcome::Value(w)) => assert_eq!(l, w),
            (None, ScoreOutcome::Omit) => {}
            other => panic!("wide/legacy mismatch: {other:?}"),
        }
    }

    #[test]
    fn wide_score_matches_legacy_f64() {
        let left = [0.0f64, 1.5, -2.0];
        let right = [0.5f64, 2.5];
        let mut legacy_scratch = Scratch64::new();
        for &v in &left {
            add_left64(&mut legacy_scratch, v);
        }
        for &v in &right {
            add_right64(&mut legacy_scratch, v);
        }
        let legacy = score64(&mut legacy_scratch, left.len(), right.len());
        let mut wide_scratch = Scratch64Wide::new();
        for &v in &left {
            add_left64(&mut wide_scratch, v);
        }
        for &v in &right {
            add_right64(&mut wide_scratch, v);
        }
        let wide = score_wide64(&mut wide_scratch, left.len(), right.len());
        match (legacy, wide) {
            (Some(l), ScoreOutcome::Value(w)) => assert_eq!(l, w),
            (None, ScoreOutcome::Omit) => {}
            other => panic!("wide/legacy mismatch: {other:?}"),
        }
    }

    #[test]
    fn et_wide_ledger_d1_d2_d3_matches_design() {
        // Analytical control: base + (d + w_u + 1) + p·trial_charge + (d + 1).
        fn ledger(d: usize, w_u: usize, base: u64) -> u64 {
            let trial: u64 = match d {
                1 => 7,
                2 => 11,
                3 => 13,
                _ => unreachable!(),
            };
            let p = (w_u - d + 1) as u64;
            base + (d + w_u + 1) as u64 + p * trial + (d + 1) as u64
        }
        // Profile C: W_Q = 8, base 401.
        assert_eq!(ledger(1, 8, 401), 469);
        assert_eq!(ledger(2, 8, 401), 492);
        assert_eq!(ledger(3, 8, 401), 495);
        // Profile A: W_Q = 34, base 4328.
        assert_eq!(ledger(1, 34, 4328), 4_604);
        assert_eq!(ledger(2, 34, 4328), 4_731);
        assert_eq!(ledger(3, 34, 4328), 4_786);
        // The production preflight remains the fixed d=3 reserve; see
        // `wide_score_charge_is_fixed` in the fit tests.
    }

    #[test]
    fn et_scratch_overflow_independent() {
        let mut destination = Buffer::<2>::zero();
        let mut source = Buffer::<2>::zero();
        source.limbs = [u64::MAX, u64::MAX];
        source.len = 2;
        assert!(
            destination.insert_shifted_disjoint(&source, 128).is_none(),
            "a four-limb requirement must not fit a two-limb destination"
        );
        assert!(
            destination.insert_shifted_disjoint(&source, 0).is_some(),
            "an unshifted two-limb source fits"
        );
    }

    #[test]
    fn et_rounded_range_independent() {
        let m = Buffer::<3>::zero();
        let zero = Buffer::<20>::zero();
        let mut q32 = Buffer::<8>::zero();
        Buffer::<8>::shl_u64_into(1, 277, &mut q32); // exponent field 255
        let mut d32 = Buffer::<6>::zero();
        assert_eq!(
            round_wide(&q32, &zero, &mut d32, &m, F32_PARAMS),
            ScoreOutcome::Range
        );
        let mut q64 = Buffer::<34>::zero();
        Buffer::<34>::shl_u64_into(1, 2098, &mut q64); // exponent field 2047
        let mut d64 = Buffer::<20>::zero();
        assert_eq!(
            round_wide(&q64, &zero, &mut d64, &m, F64_PARAMS),
            ScoreOutcome::Range
        );
    }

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

    // Synthetic child sums encode `count * label`; the exact scorer's gain for a
    // near-balanced split is `(n_R*K_L - n_L*K_R)^2 / (n*n_L*n_R)`.

    #[test]
    fn et_boundary_above_2_40() {
        let n_left = 1usize << 39;
        let n_right = (1usize << 39) + 1;
        let n = n_left + n_right; // 2^40 + 1
        let expected = (4.0 * n_left as f64 * n_right as f64 / n as f64).to_bits();
        let mut scratch = Scratch64Wide::new();
        add_left64(&mut scratch, n_left as f64);
        add_right64(&mut scratch, -(n_right as f64));
        assert_eq!(
            score_wide64(&mut scratch, n_left, n_right),
            ScoreOutcome::Value(expected)
        );
    }

    #[test]
    fn et_synthetic_three_limb_range() {
        let half = 1usize << 43; // n = 2^44 -> three-limb divisor
        let expected = (4.0 * half as f64 * half as f64 / (2.0 * half as f64)).to_bits();
        let mut scratch = Scratch64Wide::new();
        add_left64(&mut scratch, half as f64);
        add_right64(&mut scratch, -(half as f64));
        assert_eq!(
            score_wide64(&mut scratch, half, half),
            ScoreOutcome::Value(expected)
        );
    }

    #[test]
    fn et_score_range_2_48() {
        // Balanced 2^48 split with labels +/-2^40 gives exact gain 2^128, which
        // rounds to a non-finite f32 -> Range.
        let half = 1usize << 47;
        let label = 2f32.powi(40);
        let sum = (half as f32) * label; // 2^87, exact power of two
        let mut scratch = Scratch32Wide::new();
        add_left32(&mut scratch, sum);
        add_right32(&mut scratch, -sum);
        assert_eq!(score_wide32(&mut scratch, half, half), ScoreOutcome::Range);
    }

    #[test]
    fn et_usize_max_oracle() {
        // n = usize::MAX split into +1 (n_left) and -1 (n_right) halves. Sums are
        // injected as exact `(count << e)` integers; the exact gain rounds to 2^64.
        let n_left = (usize::MAX - 1) / 2; // 2^63 - 1
        let n_right = n_left + 1; // 2^63
        let mut scratch = Scratch64Wide::new();
        Buffer::<25>::shl_u64_into(n_left as u64, F64_PARAMS.e, &mut scratch.k_left);
        scratch.k_left_neg = false;
        Buffer::<25>::shl_u64_into(n_right as u64, F64_PARAMS.e, &mut scratch.k_right);
        scratch.k_right_neg = true;
        assert_eq!(
            score_wide64(&mut scratch, n_left, n_right),
            ScoreOutcome::Value((2f64).powi(64).to_bits())
        );
    }

    #[test]
    fn et_rounded_finiteness_midpoint() {
        // Profile C stores q in units of 2^-149. T = 2^128 - 2^103 is the exact
        // max-finite/infinity rounding midpoint; one integer below rounds finite.
        let mut m = Buffer::<3>::zero();
        m.set_u64(1);
        let zero_r = Buffer::<4>::zero();
        let mut d = Buffer::<4>::zero();

        let mid = buffer_from_limbs::<8>(&[0, 0, 0, 0xf000_0000_0000_0000, 0x1f_ffff]);
        assert_eq!(
            round_wide(&mid, &zero_r, &mut d, &m, F32_PARAMS),
            ScoreOutcome::Range
        );

        let below = buffer_from_limbs::<8>(&[
            0,
            0,
            0xffff_ffff_ffe0_0000,
            0xefff_ffff_ffff_ffff,
            0x1f_ffff,
        ]);
        assert_eq!(
            round_wide(&below, &zero_r, &mut d, &m, F32_PARAMS),
            ScoreOutcome::Value(0x7f7f_ffff)
        );
    }

    #[test]
    fn et_buffers_1e9_1e12() {
        // Balanced divisor m = n*(n/2)^2 is two limbs at 1e9 (88 bits) and 1e12 (118 bits).
        for (n, bits) in [(1_000_000_000u128, 88u32), (1_000_000_000_000u128, 118u32)] {
            let half = n / 2;
            let m = n * half * half;
            let used = u128::BITS - m.leading_zeros();
            assert_eq!(used, bits);
            let d = (used as usize).div_ceil(64);
            assert_eq!(d, 2, "divisor occupies two limbs");
            // Wide scratch layout is used for these divisors:
            // Profile C <K=4,N=5,A=10,Q=8,R=6,D=6,DIV=4>,
            // Profile A <K=25,N=26,A=52,Q=34,R=20,D=20,DIV=4>.
            // The two-limb divisor and its remainder fit the wide buffers.
            assert!(d <= 4, "wide divisor buffer (DIV=4) holds the d=2 divisor");
            assert!(
                d <= 6,
                "Profile C wide d/remainder buffers (6) hold the d=2 divisor/remainder"
            );
            assert!(
                d <= 20,
                "Profile A wide d/remainder buffers (20) hold the d=2 divisor/remainder"
            );
        }
        // d = 2 modeled charges (distinct from the fixed d = 3 preflight reserve).
        fn ledger(d: usize, w_u: usize, base: u64) -> u64 {
            let trial: u64 = match d {
                1 => 7,
                2 => 11,
                3 => 13,
                _ => unreachable!(),
            };
            let p = (w_u - d + 1) as u64;
            base + (d + w_u + 1) as u64 + p * trial + (d + 1) as u64
        }
        assert_eq!(ledger(2, 8, 401), 492);
        assert_eq!(ledger(2, 34, 4328), 4_731);
        assert_eq!(
            <f32 as crate::models::trees::extra_trees::fit::Profile>::WIDE_SCORE_CHARGE,
            495
        );
        assert_eq!(
            <f64 as crate::models::trees::extra_trees::fit::Profile>::WIDE_SCORE_CHARGE,
            4_786
        );
    }
}
