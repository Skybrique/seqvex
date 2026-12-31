//! Profile-local binary-classification mathematics for gradient boosting.
//!
//! Every transcendental evaluation goes through the pinned `libm 0.2.16`
//! profile-local wrapper. Profile A/B learning uses native `f64`; strict
//! Profile C uses native `f32` and never promotes to `f64`.

use super::super::scoring::Scalar;
use super::error::GradientBoostingClassifierError;

/// Sealing module for [`ClassificationScalar`].
pub(crate) mod sealed {
    /// Prevents external implementations of the classification scalar.
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// Private sealed scalar with profile-local transcendental wrappers.
pub(crate) trait ClassificationScalar: Scalar + sealed::Sealed {
    /// Profile-local exponential.
    fn exp_profile(self) -> Self;
    /// Profile-local `ln_1p`.
    fn log1p_profile(self) -> Self;
    /// Profile target/gain envelope.
    fn target_limit_profile() -> Self {
        <Self as Scalar>::target_limit()
    }
    /// Converts an integer count once in the profile precision.
    fn checked_count(
        value: usize,
        phase: &'static str,
    ) -> Result<Self, GradientBoostingClassifierError> {
        let converted = <Self as Scalar>::from_usize(value);
        if converted.is_finite() {
            Ok(converted)
        } else {
            Err(GradientBoostingClassifierError::NumericOverflow { phase })
        }
    }
}

impl ClassificationScalar for f64 {
    fn exp_profile(self) -> Self {
        libm::exp(self)
    }

    fn log1p_profile(self) -> Self {
        libm::log1p(self)
    }
}

impl ClassificationScalar for f32 {
    fn exp_profile(self) -> Self {
        libm::expf(self)
    }

    fn log1p_profile(self) -> Self {
        libm::log1pf(self)
    }
}

/// Represented logistic derivative state for one validated row.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StableDerivative<T> {
    /// Represented `exp(-|F|)`.
    pub(crate) z: T,
    /// Represented `1 + z`.
    pub(crate) den: T,
    /// Represented probability `p`.
    pub(crate) p: T,
    /// Represented Hessian `h`.
    pub(crate) h: T,
    /// Represented signed gradient `g`.
    pub(crate) g: T,
}

/// Computes the stable logistic derivative state.
///
/// `positive` selects the validated hard label (`true` for class `1`,
/// `false` for class `0`). Non-finite margins and non-finite or negative
/// curvature are rejected; represented curvature above `0.25` is preserved.
#[allow(dead_code)]
pub(crate) fn evaluate_stable<T: ClassificationScalar>(
    margin: T,
    positive: bool,
) -> Result<StableDerivative<T>, GradientBoostingClassifierError> {
    if !margin.is_finite() {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "derivative",
        });
    }
    let zero = T::zero();
    let one = T::one();
    let z = margin.abs().neg().exp_profile();
    let den = one.add(z);
    let nonnegative = margin >= zero;
    let p = if nonnegative {
        one.div(den)
    } else {
        z.div(den)
    };
    let g = if positive {
        if nonnegative {
            z.neg().div(den)
        } else {
            one.neg().div(den)
        }
    } else if nonnegative {
        one.div(den)
    } else {
        z.div(den)
    };
    let den_squared = den.mul(den);
    let h = z.div(den_squared);
    if !p.is_finite() || !h.is_finite() || h < zero || !g.is_finite() {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "derivative",
        });
    }
    Ok(StableDerivative { z, den, p, h, g })
}

/// Computes the stable label-specific logistic loss.
///
/// `positive` selects the validated hard label. Non-finite margins and
/// non-finite results are rejected; probabilities are never clipped.
#[allow(dead_code)]
pub(crate) fn logistic_loss<T: ClassificationScalar>(
    margin: T,
    positive: bool,
) -> Result<T, GradientBoostingClassifierError> {
    if !margin.is_finite() {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "logistic loss",
        });
    }
    let zero = T::zero();
    let z = margin.abs().neg().exp_profile();
    let softplus_tail = z.log1p_profile();
    let linear = if positive {
        let negative_margin = margin.neg();
        if negative_margin > zero {
            negative_margin
        } else {
            zero
        }
    } else if margin > zero {
        margin
    } else {
        zero
    };
    let loss = linear.add(softplus_tail);
    if !loss.is_finite() {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "logistic loss",
        });
    }
    Ok(loss)
}

/// Computes the empirical log-odds initial score.
///
/// Precondition: `n1` and `n0` are the positive selected class counts after
/// single-class rejection. Equal counts return positive zero without a
/// logarithm.
#[allow(dead_code)]
pub(crate) fn empirical_logodds<T: ClassificationScalar>(
    n1: usize,
    n0: usize,
) -> Result<T, GradientBoostingClassifierError> {
    let zero = T::zero();
    if n1 == n0 {
        return Ok(zero);
    }
    let phase = "initial score";
    let (diff, base) = if n1 > n0 {
        (n1 - n0, n0)
    } else {
        (n0 - n1, n1)
    };
    let diff_t = T::checked_count(diff, phase)?;
    let base_t = T::checked_count(base, phase)?;
    if diff_t <= zero || base_t <= zero {
        return Err(GradientBoostingClassifierError::NumericOverflow { phase });
    }
    let ratio = diff_t.div(base_t);
    if !ratio.is_finite() {
        return Err(GradientBoostingClassifierError::NumericOverflow { phase });
    }
    let magnitude = ratio.log1p_profile();
    let f0 = if n1 > n0 { magnitude } else { magnitude.neg() };
    let limit = T::target_limit_profile();
    if !f0.is_finite() || f0.abs() > limit {
        return Err(GradientBoostingClassifierError::NumericOverflow { phase });
    }
    Ok(f0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_rel_f32(actual: f32, expected: f32, relative: f32) {
        let tolerance = expected.abs() * relative;
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual:?} expected {expected:?} tolerance {tolerance:?}"
        );
    }

    fn assert_rel_f64(actual: f64, expected: f64, relative: f64) {
        let tolerance = expected.abs() * relative;
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual:?} expected {expected:?} tolerance {tolerance:?}"
        );
    }

    #[test]
    fn zero_and_signed_zero_controls() {
        for margin in [0.0_f32, -0.0_f32] {
            for positive in [false, true] {
                let d = evaluate_stable(margin, positive).unwrap();
                assert_eq!(d.z.to_bits(), 1.0_f32.to_bits());
                assert_eq!(d.den.to_bits(), 2.0_f32.to_bits());
                assert_eq!(d.p.to_bits(), 0.5_f32.to_bits());
                assert_eq!(d.h.to_bits(), 0.25_f32.to_bits());
                let expected_g = if positive { -0.5_f32 } else { 0.5_f32 };
                assert_eq!(d.g.to_bits(), expected_g.to_bits());
                let loss = logistic_loss(margin, positive).unwrap();
                assert_rel_f32(loss, std::f32::consts::LN_2, 5.0e-7);
            }
            assert_eq!(
                logistic_loss(margin, false).unwrap().to_bits(),
                logistic_loss(margin, true).unwrap().to_bits()
            );
        }
        for margin in [0.0_f64, -0.0_f64] {
            for positive in [false, true] {
                let d = evaluate_stable(margin, positive).unwrap();
                assert_eq!(d.z.to_bits(), 1.0_f64.to_bits());
                assert_eq!(d.den.to_bits(), 2.0_f64.to_bits());
                assert_eq!(d.p.to_bits(), 0.5_f64.to_bits());
                assert_eq!(d.h.to_bits(), 0.25_f64.to_bits());
                let expected_g = if positive { -0.5_f64 } else { 0.5_f64 };
                assert_eq!(d.g.to_bits(), expected_g.to_bits());
                let loss = logistic_loss(margin, positive).unwrap();
                assert_rel_f64(loss, std::f64::consts::LN_2, 1e-14);
            }
            assert_eq!(
                logistic_loss(margin, false).unwrap().to_bits(),
                logistic_loss(margin, true).unwrap().to_bits()
            );
        }
    }

    #[test]
    fn f32_cancellation_tail_controls() {
        let exp_m20 = 2.0611536e-9_f32;
        let d = evaluate_stable(20.0_f32, true).unwrap();
        assert_eq!(d.den.to_bits(), 1.0_f32.to_bits());
        assert_eq!(d.p.to_bits(), 1.0_f32.to_bits());
        assert_eq!(d.g.to_bits(), (-d.z).to_bits());
        assert_eq!(d.h.to_bits(), d.z.to_bits());
        assert!(d.z > 0.0);
        assert_rel_f32(d.z, exp_m20, 5.0e-7);
        assert!(d.g < 0.0);
        assert_ne!(d.g.to_bits(), 0);
        assert_ne!(d.h.to_bits(), 0);
        let loss1 = logistic_loss(20.0_f32, true).unwrap();
        assert!(loss1 > 0.0);
        assert_rel_f32(loss1, exp_m20, 5.0e-7);
        assert_eq!(
            logistic_loss(20.0_f32, false).unwrap().to_bits(),
            20.0_f32.to_bits()
        );

        let d = evaluate_stable(-20.0_f32, false).unwrap();
        assert_eq!(d.den.to_bits(), 1.0_f32.to_bits());
        assert_eq!(d.p.to_bits(), d.z.to_bits());
        assert_eq!(d.g.to_bits(), d.z.to_bits());
        assert_eq!(d.h.to_bits(), d.z.to_bits());
        assert_rel_f32(d.z, exp_m20, 5.0e-7);
        let loss0 = logistic_loss(-20.0_f32, false).unwrap();
        assert!(loss0 > 0.0);
        assert_rel_f32(loss0, exp_m20, 5.0e-7);
        assert_eq!(
            logistic_loss(-20.0_f32, true).unwrap().to_bits(),
            20.0_f32.to_bits()
        );

        let d = evaluate_stable(20.0_f32, false).unwrap();
        assert_eq!(d.g.to_bits(), 1.0_f32.to_bits());
        let d = evaluate_stable(-20.0_f32, true).unwrap();
        assert_eq!(d.g.to_bits(), (-1.0_f32).to_bits());
    }

    #[test]
    fn f64_tail_controls() {
        let exp_m20 = 2.061153622438558e-9_f64;
        let d = evaluate_stable(20.0_f64, true).unwrap();
        assert_rel_f64(d.z, exp_m20, 1e-14);
        assert!(d.p > 0.99_f64 && d.p < 1.0_f64);
        let expected_den = 1.0_f64 + exp_m20;
        let expected_g = -exp_m20 / expected_den;
        assert_rel_f64(d.g, expected_g, 1e-13);
        let expected_h = exp_m20 / (expected_den * expected_den);
        assert_rel_f64(d.h, expected_h, 1e-13);
        let expected_loss = 2.061153620314381e-9_f64;
        let loss1 = logistic_loss(20.0_f64, true).unwrap();
        assert!(loss1 > 0.0);
        assert_rel_f64(loss1, expected_loss, 1e-14);
        assert_rel_f64(
            logistic_loss(20.0_f64, false).unwrap(),
            20.0_f64 + expected_loss,
            1e-14,
        );

        let d = evaluate_stable(-20.0_f64, false).unwrap();
        assert_rel_f64(d.z, exp_m20, 1e-14);
        assert!(d.p > 0.0_f64 && d.p < 1e-8_f64);
        assert_rel_f64(d.g, exp_m20 / expected_den, 1e-13);
        assert_rel_f64(d.h, expected_h, 1e-13);
        assert_rel_f64(
            logistic_loss(-20.0_f64, false).unwrap(),
            expected_loss,
            1e-14,
        );
        assert_rel_f64(
            logistic_loss(-20.0_f64, true).unwrap(),
            20.0_f64 + expected_loss,
            1e-14,
        );

        let d = evaluate_stable(20.0_f64, false).unwrap();
        assert_rel_f64(d.g, 1.0_f64 / expected_den, 1e-14);
        let d = evaluate_stable(-20.0_f64, true).unwrap();
        assert_rel_f64(d.g, -1.0_f64 / expected_den, 1e-14);
    }

    #[test]
    fn extreme_tail_and_underflow_controls() {
        let exp_m60 = 8.756_511e-27_f32;
        let d = evaluate_stable(60.0_f32, true).unwrap();
        assert_eq!(d.den.to_bits(), 1.0_f32.to_bits());
        assert_eq!(d.p.to_bits(), 1.0_f32.to_bits());
        assert!(d.z > 0.0);
        assert_rel_f32(d.z, exp_m60, 5.0e-7);
        assert_eq!(d.g.to_bits(), (-d.z).to_bits());
        assert_eq!(d.h.to_bits(), d.z.to_bits());
        let loss = logistic_loss(60.0_f32, true).unwrap();
        assert!(loss > 0.0);
        assert_rel_f32(loss, exp_m60, 5.0e-7);
        let d = evaluate_stable(-60.0_f32, false).unwrap();
        assert_eq!(d.p.to_bits(), d.z.to_bits());
        assert_eq!(d.g.to_bits(), d.z.to_bits());
        assert_rel_f32(logistic_loss(-60.0_f32, false).unwrap(), exp_m60, 5.0e-7);

        let d = evaluate_stable(380.0_f32, true).unwrap();
        assert_eq!(d.z.to_bits(), 0.0_f32.to_bits());
        assert_eq!(d.den.to_bits(), 1.0_f32.to_bits());
        assert_eq!(d.p.to_bits(), 1.0_f32.to_bits());
        assert_eq!(d.h.to_bits(), 0.0_f32.to_bits());
        assert_eq!(d.g.to_bits(), (-0.0_f32).to_bits());
        assert_eq!(
            logistic_loss(380.0_f32, true).unwrap().to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            logistic_loss(380.0_f32, false).unwrap().to_bits(),
            380.0_f32.to_bits()
        );
        let d = evaluate_stable(-380.0_f32, false).unwrap();
        assert_eq!(d.z.to_bits(), 0.0_f32.to_bits());
        assert_eq!(d.p.to_bits(), 0.0_f32.to_bits());
        assert_eq!(d.g.to_bits(), 0.0_f32.to_bits());
        assert_eq!(d.h.to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            logistic_loss(-380.0_f32, false).unwrap().to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            logistic_loss(-380.0_f32, true).unwrap().to_bits(),
            380.0_f32.to_bits()
        );
        let d = evaluate_stable(-380.0_f32, true).unwrap();
        assert_eq!(d.g.to_bits(), (-1.0_f32).to_bits());
        let d = evaluate_stable(380.0_f32, false).unwrap();
        assert_eq!(d.g.to_bits(), 1.0_f32.to_bits());

        let exp_m380 = 9.291736316326398e-166_f64;
        let d = evaluate_stable(380.0_f64, true).unwrap();
        assert_eq!(d.den.to_bits(), 1.0_f64.to_bits());
        assert_eq!(d.p.to_bits(), 1.0_f64.to_bits());
        assert!(d.z > 0.0);
        assert_rel_f64(d.z, exp_m380, 1e-14);
        assert_eq!(d.g.to_bits(), (-d.z).to_bits());
        assert_eq!(d.h.to_bits(), d.z.to_bits());
        let loss = logistic_loss(380.0_f64, true).unwrap();
        assert!(loss > 0.0);
        assert_rel_f64(loss, exp_m380, 1e-14);
        let d = evaluate_stable(-380.0_f64, false).unwrap();
        assert_eq!(d.p.to_bits(), d.z.to_bits());
        assert_eq!(d.g.to_bits(), d.z.to_bits());
        assert_rel_f64(logistic_loss(-380.0_f64, false).unwrap(), exp_m380, 1e-14);
    }

    #[test]
    fn f32_represented_curvature_above_quarter_witness() {
        let margin = f32::from_bits(0x3421_0fb0);
        let d = evaluate_stable(margin, false).unwrap();
        assert_eq!(d.z.to_bits(), 0x3f7f_fffd);
        assert_eq!(d.den.to_bits(), 0x3fff_fffe);
        assert_eq!((d.den * d.den).to_bits(), 0x407f_fffc);
        assert_eq!(d.h.to_bits(), 0x3e80_0001);
        assert!(d.h > 0.25_f32);
    }

    // For these libm 0.2.16 witnesses the approved Hessian order
    // `z / (den * den)` and the alternative `(z / den) / den` differ by one
    // ULP. Expected bits were derived independently with exact rational
    // round-to-nearest-even arithmetic from the represented intermediate `z`.
    #[test]
    fn hessian_operation_order_is_pinned_f32() {
        let d = evaluate_stable(2.0_f32, false).unwrap();
        assert_eq!(d.z.to_bits(), 0x3e0a_9555);
        assert_eq!(d.den.to_bits(), 0x3f91_52ab);
        let den_squared = d.den * d.den;
        assert_eq!(den_squared.to_bits(), 0x3fa4_fd81);
        assert_eq!(d.h.to_bits(), 0x3dd7_06df);
        let alternative = (d.z / d.den) / d.den;
        assert_eq!(alternative.to_bits(), 0x3dd7_06e0);
        assert_ne!(d.h.to_bits(), alternative.to_bits());
    }

    #[test]
    fn hessian_operation_order_is_pinned_f64() {
        let d = evaluate_stable(20.0_f64, false).unwrap();
        assert_eq!(d.z.to_bits(), 0x3e21_b486_55f3_7267);
        assert_eq!(d.den.to_bits(), 0x3ff0_0000_008d_a433);
        let den_squared = d.den * d.den;
        assert_eq!(den_squared.to_bits(), 0x3ff0_0000_011b_4866);
        assert_eq!(d.h.to_bits(), 0x3e21_b486_54b9_f942);
        let alternative = (d.z / d.den) / d.den;
        assert_eq!(alternative.to_bits(), 0x3e21_b486_54b9_f941);
        assert_ne!(d.h.to_bits(), alternative.to_bits());
    }

    #[test]
    fn empirical_logodds_equal_counts_return_positive_zero() {
        for (n1, n0) in [(1usize, 1usize), (7, 7), (1 << 30, 1 << 30)] {
            assert_eq!(
                empirical_logodds::<f32>(n1, n0).unwrap().to_bits(),
                0.0_f32.to_bits()
            );
            assert_eq!(
                empirical_logodds::<f64>(n1, n0).unwrap().to_bits(),
                0.0_f64.to_bits()
            );
        }
    }

    #[test]
    fn empirical_logodds_symmetry_and_ratio_identity() {
        let f32_pos = empirical_logodds::<f32>(10, 3).unwrap();
        let f32_neg = empirical_logodds::<f32>(3, 10).unwrap();
        assert_rel_f32(f32_pos, 1.2039728_f32, 5.0e-7);
        assert_eq!(f32_pos.to_bits(), (-f32_neg).to_bits());
        let f64_pos = empirical_logodds::<f64>(10, 3).unwrap();
        let f64_neg = empirical_logodds::<f64>(3, 10).unwrap();
        // Nearest binary64 to ln(10/3), independent of production log1p(7/3).
        let expected_ln_10_3 = f64::from_bits(0x3ff3_4378_fcbd_a720);
        assert_rel_f64(f64_pos, expected_ln_10_3, 1e-14);
        assert_eq!(f64_pos.to_bits(), (-f64_neg).to_bits());
        assert_rel_f32(
            empirical_logodds::<f32>(2, 1).unwrap(),
            std::f32::consts::LN_2,
            5.0e-7,
        );
        assert_rel_f64(
            empirical_logodds::<f64>(2, 1).unwrap(),
            std::f64::consts::LN_2,
            1e-14,
        );
    }

    #[test]
    fn empirical_logodds_near_balanced_witness_is_nonzero() {
        let f32_pos = empirical_logodds::<f32>(1_049_559, 1_049_558).unwrap();
        assert!(f32_pos > 0.0);
        assert_ne!(f32_pos.to_bits(), 0);
        assert_rel_f32(f32_pos, 9.527_816e-7_f32, 5.0e-7);
        let f32_neg = empirical_logodds::<f32>(1_049_558, 1_049_559).unwrap();
        assert_eq!(f32_pos.to_bits(), (-f32_neg).to_bits());
        let f64_pos = empirical_logodds::<f64>(1_049_559, 1_049_558).unwrap();
        assert!(f64_pos > 0.0);
        assert_rel_f64(f64_pos, 9.527815743477621e-7_f64, 1e-14);
    }

    #[test]
    fn empirical_logodds_above_two_pow_24_preserves_integer_difference() {
        let f32_pos = empirical_logodds::<f32>(16_777_217, 16_777_216).unwrap();
        assert!(f32_pos > 0.0);
        assert_ne!(f32_pos.to_bits(), 0);
        assert_rel_f32(f32_pos, 5.9604645e-8_f32, 5.0e-7);
        assert_rel_f64(
            empirical_logodds::<f64>(16_777_217, 16_777_216).unwrap(),
            5.960464299903386e-8_f64,
            1e-14,
        );
        let f32_pos = empirical_logodds::<f32>(20_000_000, 19_999_999).unwrap();
        assert!(f32_pos > 0.0);
        assert_rel_f32(f32_pos, 5.0e-8_f32, 5.0e-7);
        assert_rel_f64(
            empirical_logodds::<f64>(20_000_000, 19_999_999).unwrap(),
            5.000000125000004e-8_f64,
            1e-14,
        );
    }

    #[test]
    fn empirical_logodds_handles_extreme_supported_counts() {
        if let Some(two_pow_40) = 1usize.checked_shl(40) {
            let f64_pos = empirical_logodds::<f64>(two_pow_40, 1).unwrap();
            assert_rel_f64(f64_pos, 40.0 * std::f64::consts::LN_2, 1e-14);
            let f32_pos = empirical_logodds::<f32>(two_pow_40, 1).unwrap();
            assert_rel_f32(f32_pos, 27.725887_f32, 5.0e-7);
            let f32_neg = empirical_logodds::<f32>(1, two_pow_40).unwrap();
            assert_eq!(f32_pos.to_bits(), (-f32_neg).to_bits());
        }
        // empirical_logodds(usize::MAX, 1) targets ln(2^w - 1) for
        // w = usize::BITS. Form the independent reference from the maximum
        // count directly instead of approximating it as w * ln(2).
        let expected_max = (usize::MAX as f64).ln();
        let f64_max = empirical_logodds::<f64>(usize::MAX, 1).unwrap();
        assert!(f64_max.is_finite());
        assert_rel_f64(f64_max, expected_max, 1e-14);
        let f32_max = empirical_logodds::<f32>(usize::MAX, 1).unwrap();
        assert!(f32_max.is_finite());
        assert_rel_f32(f32_max, expected_max as f32, 5.0e-7);
        let c32 =
            <f32 as ClassificationScalar>::checked_count(usize::MAX, "initial score").unwrap();
        assert!(c32.is_finite() && c32 > 0.0);
        let c64 =
            <f64 as ClassificationScalar>::checked_count(usize::MAX, "initial score").unwrap();
        assert!(c64.is_finite() && c64 > 0.0);
    }

    // Binary64 near-balanced counts above 2^53: integer subtraction precedes
    // conversion, preserving the unit difference. Converting both counts
    // individually to f64 first would erase it (counterfactual below).
    #[test]
    fn binary64_count_subtraction_preserves_near_balanced_above_two_pow_53() {
        let Ok(n0) = usize::try_from(9_007_199_254_740_992_u64) else {
            return;
        };
        let n1 = n0.checked_add(1).unwrap();
        let positive = empirical_logodds::<f64>(n1, n0).unwrap();
        assert_eq!(positive.to_bits(), 0x3ca0_0000_0000_0000);
        assert!(positive > 0.0);
        assert_rel_f64(positive, 1.1102230246251565e-16_f64, 1e-15);
        let negative = empirical_logodds::<f64>(n0, n1).unwrap();
        assert_eq!(negative.to_bits(), 0xbca0_0000_0000_0000);
        assert!(negative < 0.0);
        assert_eq!(positive.to_bits(), (-negative).to_bits());
        let converted_difference = (n1 as f64) - (n0 as f64);
        assert_eq!(converted_difference.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn nonfinite_margins_are_rejected_with_typed_errors() {
        for margin in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for positive in [false, true] {
                assert_eq!(
                    evaluate_stable(margin, positive),
                    Err(GradientBoostingClassifierError::NumericOverflow {
                        phase: "derivative",
                    })
                );
                assert_eq!(
                    logistic_loss(margin, positive),
                    Err(GradientBoostingClassifierError::NumericOverflow {
                        phase: "logistic loss",
                    })
                );
            }
        }
        for margin in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for positive in [false, true] {
                assert_eq!(
                    evaluate_stable(margin, positive),
                    Err(GradientBoostingClassifierError::NumericOverflow {
                        phase: "derivative",
                    })
                );
                assert_eq!(
                    logistic_loss(margin, positive),
                    Err(GradientBoostingClassifierError::NumericOverflow {
                        phase: "logistic loss",
                    })
                );
            }
        }
    }

    #[test]
    fn finite_extreme_margins_and_profile_envelopes() {
        let d = evaluate_stable(f32::MAX, false).unwrap();
        assert_eq!(d.p.to_bits(), 1.0_f32.to_bits());
        assert_eq!(d.g.to_bits(), 1.0_f32.to_bits());
        assert_eq!(d.h.to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            logistic_loss(f32::MAX, false).unwrap().to_bits(),
            f32::MAX.to_bits()
        );
        let d = evaluate_stable(f32::MIN, true).unwrap();
        assert_eq!(d.p.to_bits(), 0.0_f32.to_bits());
        assert_eq!(d.g.to_bits(), (-1.0_f32).to_bits());
        assert_eq!(d.h.to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            logistic_loss(f32::MIN, true).unwrap().to_bits(),
            f32::MAX.to_bits()
        );

        let t32 = <f32 as ClassificationScalar>::target_limit_profile();
        assert_eq!(t32.to_bits(), 2.0_f32.powi(40).to_bits());
        let t64 = <f64 as ClassificationScalar>::target_limit_profile();
        assert_eq!(t64.to_bits(), 2.0_f64.powi(400).to_bits());
        assert!(evaluate_stable(t32, false).is_ok());
        assert!(evaluate_stable(-t32, false).is_ok());
        assert!(evaluate_stable(t64, true).is_ok());
        assert!(evaluate_stable(-t64, true).is_ok());
    }
}
