//! Profile-local scalar arithmetic and native split scoring.
//!
//! The P0 first slice uses native rounded gains only. The independent exact
//! oracle lives in tests; no exact limb arithmetic is part of production here.

use super::error::GradientBoostingError;

/// Minimal profile scalar used by the standalone P0 scorer.
pub(crate) trait Scalar: Copy + std::fmt::Debug + PartialEq + PartialOrd + 'static {
    /// Additive identity.
    fn zero() -> Self;
    /// Multiplicative identity.
    fn one() -> Self;
    /// Exact small-count conversion.
    fn from_usize(value: usize) -> Self;
    /// Exact `u64` count converted once at the scoring boundary (RN-even).
    fn from_u64(value: u64) -> Self;
    /// Whether the Profile C overflow-only gain fallback applies.
    const CONDITIONAL_GAIN: bool;
    /// Addition.
    fn add(self, rhs: Self) -> Self;
    /// Subtraction.
    fn sub(self, rhs: Self) -> Self;
    /// Multiplication.
    fn mul(self, rhs: Self) -> Self;
    /// Division.
    fn div(self, rhs: Self) -> Self;
    /// Absolute value.
    fn abs(self) -> Self;
    /// Finite check.
    fn is_finite(self) -> bool;
    /// Sign of zero.
    fn is_sign_negative(self) -> bool;
    /// Negative zero.
    fn neg_zero() -> Self;
    /// Unary negation, preserving signed zero rules.
    fn neg(self) -> Self;
    /// Profile target/gain envelope.
    fn target_limit() -> Self;
    /// Diagnostic widening to f64.
    fn to_f64(self) -> f64;
}

impl Scalar for f32 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn from_usize(value: usize) -> Self {
        value as f32
    }
    fn from_u64(value: u64) -> Self {
        value as f32
    }
    const CONDITIONAL_GAIN: bool = true;
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    fn abs(self) -> Self {
        f32::abs(self)
    }
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    fn is_sign_negative(self) -> bool {
        f32::is_sign_negative(self)
    }
    fn neg_zero() -> Self {
        -0.0
    }
    fn neg(self) -> Self {
        -self
    }
    fn target_limit() -> Self {
        2.0_f32.powi(40)
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Scalar for f64 {
    fn zero() -> Self {
        0.0
    }
    fn one() -> Self {
        1.0
    }
    fn from_usize(value: usize) -> Self {
        value as f64
    }
    fn from_u64(value: u64) -> Self {
        value as f64
    }
    const CONDITIONAL_GAIN: bool = false;
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    fn div(self, rhs: Self) -> Self {
        self / rhs
    }
    fn abs(self) -> Self {
        f64::abs(self)
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    fn is_sign_negative(self) -> bool {
        f64::is_sign_negative(self)
    }
    fn neg_zero() -> Self {
        -0.0
    }
    fn neg(self) -> Self {
        -self
    }
    fn target_limit() -> Self {
        2.0_f64.powi(400)
    }
    fn to_f64(self) -> f64 {
        self
    }
}

/// Neumaier compensated sum.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompensatedSum<T> {
    sum: T,
    compensation: T,
}

impl<T: Scalar> Default for CompensatedSum<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar> CompensatedSum<T> {
    /// Starts at positive zero.
    pub(crate) fn new() -> Self {
        Self {
            sum: T::zero(),
            compensation: T::zero(),
        }
    }

    /// Adds one value in the caller's declared order.
    pub(crate) fn add(&mut self, value: T) {
        let total = self.sum.add(value);
        if self.sum.abs() >= value.abs() {
            self.compensation = self.compensation.add(self.sum.sub(total).add(value));
        } else {
            self.compensation = self.compensation.add(value.sub(total).add(self.sum));
        }
        self.sum = total;
    }

    /// Returns the compensated result.
    pub(crate) fn finish(self) -> T {
        self.sum.add(self.compensation)
    }
}

/// Native gradient `F - y`.
pub(crate) fn gradient<T: Scalar>(score: T, target: T) -> T {
    score.sub(target)
}

/// Checked RN-even `u64` count conversion with a preserved error phase.
fn count_to_scalar<T: Scalar>(count: u64, phase: &'static str) -> Result<T, GradientBoostingError> {
    let value = T::from_u64(count);
    if value.is_finite() && value > T::zero() {
        Ok(value)
    } else {
        Err(GradientBoostingError::NumericOverflow { phase })
    }
}

/// Native `G^2 / (H + lambda)` term with the pinned operation order.
pub(crate) fn gain_term<T: Scalar>(
    gradient_sum: T,
    count: usize,
    lambda: T,
) -> Result<T, GradientBoostingError> {
    let count_t = count_to_scalar::<T>(count as u64, "gain denominator")?;
    let denominator = lambda.add(count_t);
    if !denominator.is_finite() || denominator <= T::zero() {
        return Err(GradientBoostingError::NumericOverflow {
            phase: "gain denominator",
        });
    }
    let term = if T::CONDITIONAL_GAIN {
        let square = gradient_sum.mul(gradient_sum);
        if square.is_finite() {
            square.div(denominator)
        } else {
            gradient_sum.mul(gradient_sum.div(denominator))
        }
    } else {
        gradient_sum.mul(gradient_sum).div(denominator)
    };
    if !term.is_finite() {
        return Err(GradientBoostingError::NumericOverflow {
            phase: "split gain term",
        });
    }
    Ok(term)
}

/// Native net split gain with the pinned addition/subtraction order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn split_gain<T: Scalar>(
    left_gradient: T,
    right_gradient: T,
    parent_gradient: T,
    left_count: usize,
    right_count: usize,
    parent_count: usize,
    lambda: T,
    gamma: T,
) -> Result<T, GradientBoostingError> {
    let left = gain_term(left_gradient, left_count, lambda)?;
    let right = gain_term(right_gradient, right_count, lambda)?;
    let parent = gain_term(parent_gradient, parent_count, lambda)?;
    let half = T::one().div(T::from_usize(2));
    let net = left.add(right).sub(parent).mul(half).sub(gamma);
    if !net.is_finite() {
        return Err(GradientBoostingError::NumericOverflow {
            phase: "split gain",
        });
    }
    Ok(net)
}

/// Native shrunk leaf delta `eta * (-G / (H + lambda))`.
///
/// Native gain underflow is a valid zero. Leaf-weight and shrinkage underflow
/// are typed failures because they would silently drop a nonzero update.
pub(crate) fn leaf_delta<T: Scalar>(
    gradient_sum: T,
    count: usize,
    lambda: T,
    learning_rate: T,
) -> Result<T, GradientBoostingError> {
    let denominator = lambda.add(count_to_scalar::<T>(count as u64, "leaf denominator")?);
    if !denominator.is_finite() || denominator <= T::zero() {
        return Err(GradientBoostingError::NumericOverflow {
            phase: "leaf denominator",
        });
    }
    let weight = gradient_sum.neg().div(denominator);
    if !weight.is_finite() {
        return Err(GradientBoostingError::NumericOverflow {
            phase: "leaf weight",
        });
    }
    if gradient_sum != T::zero() && weight == T::zero() {
        return Err(GradientBoostingError::LeafWeightUnderflow { rows: count });
    }
    let delta = learning_rate.mul(weight);
    if !delta.is_finite() {
        return Err(GradientBoostingError::NumericOverflow { phase: "shrinkage" });
    }
    if weight != T::zero() && delta == T::zero() {
        return Err(GradientBoostingError::ShrinkageUnderflow { rows: count });
    }
    Ok(delta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compensated_sum_is_deterministic_for_the_four_row_control() {
        let mut sum = CompensatedSum::new();
        for value in [0.5_f64, 0.5, -0.5, -0.5] {
            sum.add(value);
        }
        assert_eq!(sum.finish().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn term_and_gain_follow_the_pinned_order() {
        let term = gain_term(2.0_f64, 2, 0.0).unwrap();
        assert_eq!(term, 2.0);
        let gain = split_gain(2.0, -2.0, 0.0, 2, 2, 4, 0.0, 0.0).unwrap();
        assert_eq!(gain, 2.0);
    }

    #[test]
    fn gb_control_3_3_gain_bits() {
        // Design fixture x=[0,0,0,1,1,1], y=[-3.5,0,0,3.5,0,0], f0=mean=0 so the
        // residuals equal y. Left G=-3.5/n=3, right G=3.5/n=3, parent G=0/n=6,
        // lambda=0. gamma = 0x4082AAAA (one ulp below the gain term), so the net
        // gain is 2^-21 = 0x35000000.
        let gamma = f32::from_bits(0x4082_AAAA);
        let net = split_gain::<f32>(-3.5, 3.5, 0.0, 3, 3, 6, 0.0, gamma).unwrap();
        assert_eq!(net.to_bits(), 0x3500_0000);
    }

    #[test]
    fn gb_dt_f32_overlap() {
        // 3.5/3 overlap witness: the landed finite term bits.
        assert_eq!(
            gain_term::<f32>(3.5, 3, 0.0).unwrap().to_bits(),
            0x4082_AAAB
        );
        // 2^70 / 2^30 intermediate square overflows f32 but recovers 2^110 via the
        // conditional fallback order (DT: sse_term in decision_tree retains the
        // same 3.5/3 bits and 2^110 recovery control).
        let recovered = gain_term::<f32>(2f32.powi(70), 1usize << 30, 0.0).unwrap();
        assert!(recovered.is_finite());
        assert_eq!(recovered.to_bits(), 2f32.powi(110).to_bits());
    }

    #[test]
    fn gain_term_conditional_fallback_preserves_bits_and_recovers_overflow() {
        // Finite square: Profile C keeps the landed (G*G)/den bits.
        let finite = gain_term::<f32>(3.5, 3, 0.0).unwrap();
        assert_eq!(finite.to_bits(), 0x4082_AAAB);
        // Square overflow: G*(G/den) recovers a finite term.
        let recovered = gain_term::<f32>(2.0_f32.powi(70), 1usize << 30, 0.0).unwrap();
        assert!(recovered.is_finite());
        // Profile A keeps the original order: an overflowing square is typed.
        assert!(matches!(
            gain_term::<f64>(1e200, 1, 0.0),
            Err(GradientBoostingError::NumericOverflow {
                phase: "split gain term"
            })
        ));
    }

    #[test]
    fn leaf_delta_shrinks_once() {
        let delta = leaf_delta(-2.0_f64, 2, 2.0, 0.5).unwrap();
        assert_eq!(delta, 0.25);
    }

    #[test]
    fn leaf_delta_uses_unary_negation_for_signed_zero() {
        let delta64 = leaf_delta(0.0_f64, 1, 0.0, 1.0).unwrap();
        assert_eq!(delta64.to_bits(), (-0.0_f64).to_bits());
        let delta32 = leaf_delta(0.0_f32, 1, 0.0, 1.0).unwrap();
        assert_eq!(delta32.to_bits(), (-0.0_f32).to_bits());

        let delta64 = leaf_delta(-0.0_f64, 1, 0.0, 1.0).unwrap();
        assert_eq!(delta64.to_bits(), 0.0_f64.to_bits());
        let delta32 = leaf_delta(-0.0_f32, 1, 0.0, 1.0).unwrap();
        assert_eq!(delta32.to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn native_gain_underflow_is_zero_but_leaf_underflow_is_typed() {
        let tiny = 2.0_f32.powi(-80);
        let gain = split_gain(tiny, -tiny, 0.0, 1, 1, 2, 0.0, 0.0).unwrap();
        assert_eq!(gain.to_bits(), 0.0_f32.to_bits());

        let error = leaf_delta(f32::MIN_POSITIVE, 1, 0.0, f32::from_bits(1)).unwrap_err();
        assert!(matches!(
            error,
            GradientBoostingError::ShrinkageUnderflow { .. }
        ));
    }
}
