//! Binary-classification gain and leaf arithmetic.
//!
//! The primitives operate on already represented curvature and gradient sums.
//! They use only profile-local scalar arithmetic, never widen f32 to f64, and
//! preserve the pinned operation order from technical design §2.4.

use super::error::GradientBoostingClassifierError;
use super::numerics::ClassificationScalar;

/// Validates `fl(H + lambda)` as a finite strictly positive denominator.
pub(crate) fn validate_denominator<T: ClassificationScalar>(
    curvature: T,
    lambda: T,
    phase: &'static str,
) -> Result<T, GradientBoostingClassifierError> {
    let denominator = curvature.add(lambda);
    if !denominator.is_finite() || denominator <= T::zero() {
        return Err(GradientBoostingClassifierError::UnsafeDenominator { phase });
    }
    Ok(denominator)
}

/// Computes the bounded dual-order gain term `G² / d`.
///
/// Caller preconditions: `gradient` is finite; `denominator` has been validated
/// as finite and strictly positive (for example via `validate_denominator`);
/// `term_phase` identifies the applicable parent/left/right term.
///
/// Arithmetic follows the bounded native policy. Division-first is preferred;
/// the bounded square fallback is used only when the division-first product is
/// zero or non-finite, or the quotient itself is non-finite. Every returned term
/// is finite and nonnegative (positive zero).
pub(crate) fn classification_gain_term<T: ClassificationScalar>(
    gradient: T,
    denominator: T,
    term_phase: &'static str,
) -> Result<T, GradientBoostingClassifierError> {
    let zero = T::zero();
    if gradient == zero {
        return Ok(zero);
    }
    if !gradient.is_finite() || !denominator.is_finite() || denominator <= zero {
        return Err(GradientBoostingClassifierError::NumericOverflow { phase: term_phase });
    }

    let quotient = gradient.div(denominator);
    if quotient == zero {
        return Ok(zero);
    }

    let mut underflow_fallback = false;
    if quotient.is_finite() {
        let product = gradient.mul(quotient);
        if product.is_finite() && product != zero {
            return Ok(product);
        }
        underflow_fallback = product == zero;
    }

    let square = gradient.mul(gradient);
    if square.is_finite() && square > zero {
        let fallback = square.div(denominator);
        if fallback.is_finite() {
            return Ok(fallback);
        }
    } else if underflow_fallback && square == zero {
        return Ok(zero);
    }

    Err(GradientBoostingClassifierError::NumericOverflow { phase: term_phase })
}

/// Cached-parent split-gain result, including the terms used for the net gain.
// Future consumer: IP-10/IP-11 split-gain evaluation; remove when wired.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ClassificationSplitGain<T> {
    pub(crate) left_term: T,
    pub(crate) right_term: T,
    pub(crate) parent_term: T,
    pub(crate) gain: T,
}

/// Computes the pinned net split gain with a caller-cached parent term.
///
/// Order is fixed: left denominator, left term, right denominator, right term,
/// then `((left + right) - parent) * 0.5 - gamma`.
// Future consumer: IP-10/IP-11 split-gain evaluation; remove when wired.
#[allow(dead_code)]
pub(crate) fn split_gain_cached<T: ClassificationScalar>(
    left_gradient: T,
    left_curvature: T,
    right_gradient: T,
    right_curvature: T,
    lambda: T,
    gamma: T,
    cached_parent_term: T,
) -> Result<ClassificationSplitGain<T>, GradientBoostingClassifierError> {
    let left_denominator = validate_denominator(left_curvature, lambda, "left gain denominator")?;
    let left_term = classification_gain_term(left_gradient, left_denominator, "left gain term")?;
    let right_denominator =
        validate_denominator(right_curvature, lambda, "right gain denominator")?;
    let right_term =
        classification_gain_term(right_gradient, right_denominator, "right gain term")?;

    let sum = left_term.add(right_term);
    let difference = sum.sub(cached_parent_term);
    let half = T::one().div(T::from_usize(2));
    let gain = difference.mul(half).sub(gamma);
    if !gain.is_finite() {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "split gain",
        });
    }
    Ok(ClassificationSplitGain {
        left_term,
        right_term,
        parent_term: cached_parent_term,
        gain,
    })
}

/// Computes the shrunk leaf delta for a validated positive denominator.
///
/// Caller precondition: validate the leaf denominator through the applicable
/// denominator validation path using `"leaf denominator"` before invoking this
/// helper. The helper retains a defensive check mapping an invalid denominator
/// to `NumericOverflow { phase: "leaf weight" }` without changing that contract.
///
/// The unary negation precedes division, shrinkage is applied exactly once,
/// and weight/shrinkage underflows and the leaf envelope are distinct typed
/// failures.
// Future consumer: IP-10 tree construction / IP-11 fitting; remove when wired.
#[allow(dead_code)]
pub(crate) fn leaf_delta<T: ClassificationScalar>(
    gradient: T,
    denominator: T,
    learning_rate: T,
    rows: usize,
    target_limit: T,
) -> Result<T, GradientBoostingClassifierError> {
    if !denominator.is_finite() || denominator <= T::zero() {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "leaf weight",
        });
    }
    let weight = gradient.neg().div(denominator);
    if !weight.is_finite() {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "leaf weight",
        });
    }
    if gradient != T::zero() && weight == T::zero() {
        return Err(GradientBoostingClassifierError::LeafWeightUnderflow { rows });
    }
    let delta = learning_rate.mul(weight);
    if !delta.is_finite() {
        return Err(GradientBoostingClassifierError::NumericOverflow { phase: "shrinkage" });
    }
    if weight != T::zero() && delta == T::zero() {
        return Err(GradientBoostingClassifierError::ShrinkageUnderflow { rows });
    }
    if delta.abs() > target_limit {
        return Err(GradientBoostingClassifierError::NumericOverflow {
            phase: "leaf delta envelope",
        });
    }
    Ok(delta)
}

#[cfg(test)]
mod tests {
    use super::super::super::scoring::Scalar;
    use super::super::numerics::evaluate_stable;
    use super::*;
    use GradientBoostingClassifierError as ErrKind;

    const F32_U: f32 = f32::from_bits(0x3400_0000); // 2^-23
    const F64_U: f64 = f64::from_bits(0x3cb0_0000_0000_0000); // 2^-52

    fn f32_scale(mantissa: u32, exponent_bits: u32) -> f32 {
        f32::from_bits((exponent_bits << 23) | mantissa)
    }

    fn f64_scale(mantissa: u64, exponent_bits: u64) -> f64 {
        f64::from_bits((exponent_bits << 52) | mantissa)
    }

    fn assert_f32_overflow(error: GradientBoostingClassifierError, phase: &'static str) {
        match error {
            ErrKind::NumericOverflow { phase: actual } => assert_eq!(actual, phase),
            other => panic!("expected NumericOverflow({phase}), got {other:?}"),
        }
    }

    fn assert_f64_overflow(error: GradientBoostingClassifierError, phase: &'static str) {
        match error {
            ErrKind::NumericOverflow { phase: actual } => assert_eq!(actual, phase),
            other => panic!("expected NumericOverflow({phase}), got {other:?}"),
        }
    }

    fn f32_den(h: f32, lambda: f32, phase: &'static str) -> f32 {
        validate_denominator::<f32>(h, lambda, phase).unwrap()
    }

    fn f64_den(h: f64, lambda: f64, phase: &'static str) -> f64 {
        validate_denominator::<f64>(h, lambda, phase).unwrap()
    }

    // S01: ordinary scalar arithmetic, signed zeros and cached-parent arithmetic.
    #[test]
    fn ordinary_gain_terms_and_cached_parent_arithmetic() {
        let z32 = classification_gain_term::<f32>(0.0, 1.0, "parent gain term").unwrap();
        assert_eq!(z32.to_bits(), 0.0_f32.to_bits());
        let nz32 = classification_gain_term::<f32>(-0.0, 1.0, "parent gain term").unwrap();
        assert_eq!(nz32.to_bits(), 0.0_f32.to_bits());
        let z64 = classification_gain_term::<f64>(-0.0, 1.0, "parent gain term").unwrap();
        assert_eq!(z64.to_bits(), 0.0_f64.to_bits());

        assert_eq!(
            classification_gain_term::<f64>(
                2.0,
                f64_den(1.0, 1.0, "parent gain denominator"),
                "parent gain term"
            )
            .unwrap()
            .to_bits(),
            2.0_f64.to_bits()
        );
        assert_eq!(
            classification_gain_term::<f32>(
                -2.0,
                f32_den(1.0, 1.0, "parent gain denominator"),
                "left gain term"
            )
            .unwrap()
            .to_bits(),
            2.0_f32.to_bits()
        );

        // lambda = 1, gamma = 0.25; terms 0.5 each, cached parent 0.5.
        let cached = split_gain_cached::<f64>(1.0, 1.0, -1.0, 1.0, 1.0, 0.25, 0.5).unwrap();
        assert_eq!(cached.left_term, 0.5);
        assert_eq!(cached.right_term, 0.5);
        assert_eq!(cached.parent_term, 0.5);
        assert_eq!(cached.gain.to_bits(), 0.0_f64.to_bits());

        // Finite negative gains are returned, not rejected.
        let negative = split_gain_cached::<f64>(1.0, 1.0, -1.0, 1.0, 1.0, 0.5, 0.5).unwrap();
        assert_eq!(negative.gain.to_bits(), (-0.25_f64).to_bits());
        assert!(negative.gain < 0.0);
    }

    // S01/S10: division-first order differs from square-first/widened results.
    #[test]
    fn division_first_native_order_is_pinned_for_f32() {
        let den = f32_den(2.0, 1.0, "left gain denominator");
        assert_eq!(den.to_bits(), 3.0_f32.to_bits());
        let term = classification_gain_term::<f32>(-3.5, den, "left gain term").unwrap();
        assert_eq!(term.to_bits(), 0x4082_aaaa);
        let square_first = (-3.5_f32 * -3.5_f32) / den;
        assert_eq!(square_first.to_bits(), 0x4082_aaab);
        let widened = ((-3.5_f64 * -3.5_f64) / 3.0_f64) as f32;
        assert_eq!(widened.to_bits(), 0x4082_aaab);

        let gamma = f32::from_bits(0x4082_aaa9);
        let split = split_gain_cached::<f32>(-3.5, 2.0, 3.5, 2.0, 1.0, gamma, 0.0).unwrap();
        assert_eq!(split.left_term.to_bits(), 0x4082_aaaa);
        assert_eq!(split.right_term.to_bits(), 0x4082_aaaa);
        assert_eq!(split.gain.to_bits(), 0x3500_0000);
        // Gamma-placement counterfactual: subtracting gamma before the 0.5
        // factor changes the mathematical objective, so this is not an
        // algebraically equivalent reassociation of the pinned net order.
        let gamma_before_half = ((split.left_term + split.right_term) - gamma) * 0.5;
        assert_ne!(
            gamma_before_half.to_bits(),
            split.gain.to_bits(),
            "gamma placement must remain outside the half factor"
        );
    }

    // T04/CG05-OBS-03: true algebraic reassociation of the pinned net gain.
    #[test]
    fn true_split_gain_reassociation_is_detected_in_both_precisions() {
        // f32: L = P = 2^24 (0x4b800000), R = 1 (0x3f800000), gamma = 0.
        let l32 = f32::from_bits(0x4b80_0000);
        let r32 = f32::from_bits(0x3f80_0000);
        assert_eq!(l32.to_bits(), 0x4b80_0000);
        assert_eq!(r32.to_bits(), 0x3f80_0000);
        let split32 = split_gain_cached::<f32>(l32, l32, r32, r32, 0.0, 0.0, l32).unwrap();
        assert_eq!(split32.left_term.to_bits(), l32.to_bits());
        assert_eq!(split32.right_term.to_bits(), r32.to_bits());
        assert_eq!(split32.parent_term.to_bits(), l32.to_bits());
        assert_eq!(split32.gain.to_bits(), f32::from_bits(0).to_bits());
        let sum32 = split32.left_term + split32.right_term;
        assert_eq!(sum32.to_bits(), l32.to_bits());
        let difference32 = sum32 - split32.parent_term;
        assert_eq!(difference32.to_bits(), f32::from_bits(0).to_bits());
        let alternative32 =
            0.5_f32 * ((split32.left_term - split32.parent_term) + split32.right_term);
        assert_eq!(alternative32.to_bits(), 0x3f00_0000); // 0.5
        assert_ne!(alternative32.to_bits(), split32.gain.to_bits());

        // f64: L = P = 2^53 (0x4340000000000000), R = 1, gamma = 0.
        let l64 = f64::from_bits(0x4340_0000_0000_0000);
        let r64 = 1.0_f64;
        assert_eq!(l64.to_bits(), 0x4340_0000_0000_0000);
        let split64 = split_gain_cached::<f64>(l64, l64, r64, r64, 0.0, 0.0, l64).unwrap();
        assert_eq!(split64.left_term.to_bits(), l64.to_bits());
        assert_eq!(split64.right_term.to_bits(), r64.to_bits());
        assert_eq!(split64.parent_term.to_bits(), l64.to_bits());
        assert_eq!(split64.gain.to_bits(), f64::from_bits(0).to_bits());
        let sum64 = split64.left_term + split64.right_term;
        assert_eq!(sum64.to_bits(), l64.to_bits());
        let difference64 = sum64 - split64.parent_term;
        assert_eq!(difference64.to_bits(), f64::from_bits(0).to_bits());
        let alternative64 =
            0.5_f64 * ((split64.left_term - split64.parent_term) + split64.right_term);
        assert_eq!(alternative64.to_bits(), 0x3fe0_0000_0000_0000); // 0.5
        assert_ne!(alternative64.to_bits(), split64.gain.to_bits());
    }

    // S02: variable-curvature semantics (f32 margin +20, y=1; F=0 curvature 1/4).
    #[test]
    fn variable_curvature_semantics_and_quarter_curvature() {
        let state = evaluate_stable::<f32>(20.0, true).unwrap();
        assert!(state.z > 0.0);
        assert!(state.h > 0.0);
        assert_eq!(state.h.to_bits(), state.z.to_bits());
        let den = f32_den(state.h, 0.0, "leaf denominator");
        let weight = leaf_delta(state.g, den, 1.0, 1, f32::target_limit()).unwrap();
        assert_eq!(weight.to_bits(), 1.0_f32.to_bits());

        // Count-Hessian substitution (H = 1) gives the tail gradient instead.
        let count_den = f32_den(1.0, 0.0, "leaf denominator");
        let count_weight = leaf_delta(state.g, count_den, 1.0, 1, f32::target_limit()).unwrap();
        assert_eq!(count_weight.to_bits(), state.z.to_bits());
        assert_ne!(count_weight.to_bits(), weight.to_bits());
        assert!(count_weight < 1e-6_f32);

        let zero32 = evaluate_stable::<f32>(0.0, true).unwrap();
        assert_eq!(zero32.h.to_bits(), 0x3e80_0000); // 0.25
        assert_eq!(zero32.g.to_bits(), 0xbf00_0000); // -0.5
        let zero64 = evaluate_stable::<f64>(0.0, false).unwrap();
        assert_eq!(zero64.h.to_bits(), 0.25_f64.to_bits());
        assert_eq!(zero64.g.to_bits(), 0.5_f64.to_bits());
    }

    // S03: tail preservation f32 F=60 and f64 F=380 with y=1, lambda=0.
    #[test]
    fn tail_preservation_uses_division_first_order() {
        let state32 = evaluate_stable::<f32>(60.0, true).unwrap();
        assert!(state32.h.is_finite() && state32.h > 0.0);
        assert_eq!(state32.g.to_bits(), (-state32.h).to_bits());
        let den32 = f32_den(state32.h, 0.0, "parent gain denominator");
        let naive32 = state32.g * state32.g / den32;
        assert_eq!(naive32.to_bits(), 0.0_f32.to_bits());
        let term32 = classification_gain_term::<f32>(state32.g, den32, "parent gain term").unwrap();
        assert_eq!(term32.to_bits(), state32.h.to_bits());
        let symmetric32 =
            classification_gain_term::<f32>(state32.g.neg(), den32, "parent gain term").unwrap();
        assert_eq!(symmetric32.to_bits(), term32.to_bits());

        let state64 = evaluate_stable::<f64>(380.0, true).unwrap();
        assert!(state64.h.is_finite() && state64.h > 0.0);
        assert_eq!(state64.g.to_bits(), (-state64.h).to_bits());
        let den64 = f64_den(state64.h, 0.0, "parent gain denominator");
        let naive64 = state64.g * state64.g / den64;
        assert_eq!(naive64.to_bits(), 0.0_f64.to_bits());
        let term64 = classification_gain_term::<f64>(state64.g, den64, "parent gain term").unwrap();
        assert_eq!(term64.to_bits(), state64.h.to_bits());
        let symmetric64 =
            classification_gain_term::<f64>(state64.g.neg(), den64, "parent gain term").unwrap();
        assert_eq!(symmetric64.to_bits(), term64.to_bits());
    }

    // S04: R1 minimum-subnormal controls for binary32 and binary64.
    #[test]
    fn r1_minimum_subnormal_controls_differ_between_f32_and_f64() {
        // f32: G=(1+u)2^-75, d=1+2u, u=2^-23.
        let g32 = f32_scale(1, 52); // 0x1a000001
        let d32 = f32::from_bits(0x3f80_0002);
        assert_eq!(g32.to_bits(), 0x1a00_0001);
        assert_eq!(d32.to_bits(), 0x3f80_0002);
        let q32 = g32 / d32;
        assert_eq!(q32.to_bits(), 0x19ff_fffe);
        let t32 = g32 * q32;
        assert_eq!(t32.to_bits(), 0x0000_0000);
        let sq32 = g32 * g32;
        assert_eq!(sq32.to_bits(), 0x0000_0001);
        let term32 = classification_gain_term::<f32>(g32, d32, "left gain term").unwrap();
        assert_eq!(term32.to_bits(), 0x0000_0001); // correctly rounded R

        // f64: G=(1+u)2^-537, d=2(1+2u), u=2^-52.
        let g64 = f64_scale(1, 486); // 0x1e60000000000001
        let d64 = f64::from_bits(0x4000_0000_0000_0002);
        assert_eq!(g64.to_bits(), 0x1e60_0000_0000_0001);
        assert_eq!(d64.to_bits(), 0x4000_0000_0000_0002);
        let q64 = g64 / d64;
        assert_eq!(q64.to_bits(), 0x1e4f_ffff_ffff_fffe);
        let t64 = g64 * q64;
        assert_eq!(t64.to_bits(), 0x0000_0000_0000_0000);
        let sq64 = g64 * g64;
        assert_eq!(sq64.to_bits(), 0x0000_0000_0000_0001);
        let term64 = classification_gain_term::<f64>(g64, d64, "left gain term").unwrap();
        assert_eq!(term64.to_bits(), 0x0000_0000_0000_0000);
        // Correctly rounded exact E is one minimum subnormal; the returned +0
        // is one spacing unit below. For these nonnegative adjacent zero /
        // subnormal bit patterns, raw bit distance equals the subnormal
        // spacing-unit distance (one minimum-subnormal unit).
        let reference = f64::from_bits(0x0000_0000_0000_0001);
        assert_eq!(reference.to_bits(), 1);
        let distance = term64.to_bits().abs_diff(reference.to_bits());
        assert_eq!(distance, 1);
        assert!(distance <= 4);
    }

    // S05: square-first counterexample loses the minimum subnormal.
    #[test]
    fn square_first_counterexample_loses_minimum_subnormal() {
        let g = f32_scale(0x400000, 52); // 1.5 * 2^-75 = 0x1a400000
        assert_eq!(g.to_bits(), 0x1a40_0000);
        let d = 2.0_f32;
        let naive = (g * g) / d;
        assert_eq!(naive.to_bits(), 0x0000_0000);
        let term = classification_gain_term::<f32>(g, d, "right gain term").unwrap();
        assert_eq!(term.to_bits(), 0x0000_0001);
    }

    // S06: MAX witnesses, bounded overflow, quotient overflow recovery and no clamp.
    #[test]
    fn overflow_boundaries_and_max_witnesses_are_typed() {
        // Approved f32 MAX witness: fallback square is finite but sq/d
        // overflows, so the approved bounded order returns typed overflow.
        let g32_max = f32::from_bits(0x3f80_0e6d);
        let d32_max = f32::from_bits(0x0020_0737);
        assert_eq!(g32_max.to_bits(), 0x3f80_0e6d);
        assert_eq!(d32_max.to_bits(), 0x0020_0737);
        let q32 = g32_max / d32_max;
        assert!(q32.is_finite());
        assert_eq!(q32.to_bits(), 0x7f7f_e329);
        let sq32 = g32_max * g32_max;
        assert!(sq32.is_finite());
        assert_eq!(sq32.to_bits(), 0x3f80_1cdc);
        let fallback32 = sq32 / d32_max;
        assert_eq!(fallback32.to_bits(), f32::INFINITY.to_bits());
        assert!(fallback32.is_infinite() && fallback32.is_sign_positive());
        let err = classification_gain_term::<f32>(g32_max, d32_max, "left gain term").unwrap_err();
        assert_f32_overflow(err, "left gain term");
        // Exact reference rounds to f32::MAX (0x7f7fffff); behavior is typed
        // overflow, never a returned non-finite or clamped MAX.
        assert_eq!(f32::MAX.to_bits(), 0x7f7f_ffff);

        // C1 binary64 MAX witness.
        let g64_max = f64::from_bits(0x3ff0_0000_052f_83c1);
        let d64_max = f64::from_bits(0x0004_0000_0297_c1e1);
        assert_eq!(g64_max.to_bits(), 0x3ff0_0000_052f_83c1);
        assert_eq!(d64_max.to_bits(), 0x0004_0000_0297_c1e1);
        let q64 = g64_max / d64_max;
        assert!(q64.is_finite());
        assert_eq!(q64.to_bits(), 0x7fef_ffff_f5a0_f881);
        let sq64 = g64_max * g64_max;
        assert!(sq64.is_finite());
        assert_eq!(sq64.to_bits(), 0x3ff0_0000_0a5f_0784);
        let fallback64 = sq64 / d64_max;
        assert_eq!(fallback64.to_bits(), f64::INFINITY.to_bits());
        assert!(fallback64.is_infinite() && fallback64.is_sign_positive());
        let err64 =
            classification_gain_term::<f64>(g64_max, d64_max, "parent gain term").unwrap_err();
        assert_f64_overflow(err64, "parent gain term");
        assert_eq!(f64::MAX.to_bits(), 0x7fef_ffff_ffff_ffff);

        // Quotient overflow with bounded square recovery: q = 0.5 / 2^-129
        // overflows, while sq/d = 0.25 / 2^-129 = 2^127 returns finitely.
        let gq = 0.5_f32;
        let dq = f32::from_bits(0x0010_0000); // 2^-129
        assert!(dq > 0.0);
        let recovered = classification_gain_term::<f32>(gq, dq, "right gain term").unwrap();
        assert!(recovered.is_finite());
        assert_eq!(recovered.to_bits(), 0x7f00_0000); // 2^127

        // Finite quotient with product overflow and square overflow: typed.
        let gp = f32_scale(0, 120 + 127);
        assert_eq!(gp.to_bits(), 0x7b80_0000);
        let dp = f32_scale(0, 60 + 127);
        assert_eq!(dp.to_bits(), 0x5d80_0000);
        assert!((gp / dp).is_finite());
        let err = classification_gain_term::<f32>(gp, dp, "left gain term").unwrap_err();
        assert_f32_overflow(err, "left gain term");

        // Exact reference overflows positive infinity; production is typed.
        let g_ref = f32::MAX;
        let d_ref = 1.0_f32;
        let err = classification_gain_term::<f32>(g_ref, d_ref, "right gain term").unwrap_err();
        assert_f32_overflow(err, "right gain term");

        // Exact finite MAX (MAX * 1) is returned without clamping.
        let exact_max =
            classification_gain_term::<f64>(f64::MAX, f64::MAX, "parent gain term").unwrap();
        assert_eq!(exact_max.to_bits(), f64::MAX.to_bits());
        let exact_max32 =
            classification_gain_term::<f32>(f32::MAX, f32::MAX, "parent gain term").unwrap();
        assert_eq!(exact_max32.to_bits(), f32::MAX.to_bits());
    }

    // T01/CG05-OBS-01: product overflow followed by successful square fallback.
    // Isolated arithmetic control under C2; not an ordinary-training reachability claim.
    #[test]
    fn product_overflow_fallback_recovers_finite_term() {
        let g = f32::from_bits(0x3f80_fb55);
        let d = f32::from_bits(0x0020_7e26);
        assert_eq!(g.to_bits(), 0x3f80_fb55);
        assert_eq!(d.to_bits(), 0x0020_7e26);
        assert!(g.is_finite() && g > 0.0 && d.is_finite() && d > 0.0);

        // Quotient is finite; division-first product overflows to +infinity.
        let q = g / d;
        assert!(q.is_finite() && q != 0.0);
        assert_eq!(q.to_bits(), 0x7f7e_0d29);
        let product = g * q;
        assert_eq!(product.to_bits(), f32::INFINITY.to_bits());
        assert!(product.is_infinite() && product.is_sign_positive());

        // Bounded square fallback has finite positive square and finite t2.
        let square = g * g;
        assert!(square.is_finite() && square > 0.0);
        assert_eq!(square.to_bits(), 0x3f81_f897);
        let fallback = square / d;
        assert!(fallback.is_finite());
        assert_eq!(fallback.to_bits(), 0x7f7f_fffe);

        // Frozen independent production expectation (immediate product-overflow
        // failure would fail this assertion).
        let actual = classification_gain_term::<f32>(g, d, "left gain term").unwrap();
        assert_eq!(actual.to_bits(), 0x7f7f_fffe);
        assert!(actual.is_finite() && actual > 0.0);
        assert!(actual < f32::MAX);

        // Independent exact reference rounds to f32::MAX (0x7f7fffff).
        let reference = f32::from_bits(0x7f7f_ffff);
        assert_eq!(reference.to_bits(), f32::MAX.to_bits());
        let spacing_at_max = reference - f32::from_bits(0x7f7f_fffe);
        assert!(spacing_at_max > 0.0);
        let discrepancy = reference - actual;
        assert_eq!(discrepancy, spacing_at_max);
        assert!(discrepancy <= 4.0 * spacing_at_max);
    }

    // T02/CG05-OBS-02: exact reference overflows while division-first returns native MAX.
    #[test]
    fn reference_overflow_returns_native_finite_max() {
        let g = f32::from_bits(0x3f80_0ef9);
        let d = f32::from_bits(0x0020_077d);
        assert_eq!(g.to_bits(), 0x3f80_0ef9);
        assert_eq!(d.to_bits(), 0x0020_077d);

        let q = g / d;
        assert!(q.is_finite() && q != 0.0);
        assert_eq!(q.to_bits(), 0x7f7f_e211);
        let product = g * q;
        assert!(product.is_finite());
        assert_eq!(product.to_bits(), f32::MAX.to_bits());
        assert_eq!(product.to_bits(), 0x7f7f_ffff);

        // Alternative bounded square computation overflows.
        let square = g * g;
        assert!(square.is_finite() && square > 0.0);
        assert_eq!(square.to_bits(), 0x3f80_1df4);
        let fallback = square / d;
        assert_eq!(fallback.to_bits(), f32::INFINITY.to_bits());
        assert!(fallback.is_infinite() && fallback.is_sign_positive());

        // Exact reference bits: +infinity (0x7f800000).
        assert_eq!(f32::INFINITY.to_bits(), 0x7f80_0000);

        // Frozen independent production expectation: native finite MAX, no clamp.
        let actual = classification_gain_term::<f32>(g, d, "right gain term").unwrap();
        assert_eq!(actual.to_bits(), 0x7f7f_ffff);
        assert_eq!(actual.to_bits(), f32::MAX.to_bits());
        assert!(actual.is_finite());

        // Reference-overflow policy at MAX: MAX - T <= 4*u(MAX), with MAX-T = 0.
        let max_minus_t = f32::MAX - actual;
        assert_eq!(max_minus_t.to_bits(), 0.0_f32.to_bits());
        let spacing_at_max = f32::MAX - f32::from_bits(0x7f7f_fffe);
        assert!(spacing_at_max > 0.0);
        assert!(max_minus_t >= 0.0 && max_minus_t <= 4.0 * spacing_at_max);
    }

    // T03/F-C2: t == 0 and sq == 0 on the underflow path return positive zero.
    #[test]
    fn product_and_square_underflow_return_positive_zero() {
        for g_bits in [0x0000_0001_u32, 0x8000_0001_u32] {
            let g = f32::from_bits(g_bits);
            let d = 1.0_f32;
            assert!(g.is_finite() && g != 0.0);
            assert_eq!(d.to_bits(), 1.0_f32.to_bits());
            let q = g / d;
            assert!(q.is_finite() && q != 0.0);
            let t = g * q;
            assert_eq!(t.to_bits(), 0x0000_0000);
            assert!(t.is_sign_positive());
            let sq = g * g;
            assert_eq!(sq.to_bits(), 0x0000_0000);
            assert!(sq.is_sign_positive());
            // Incorrect typed failure for this underflow branch would panic here.
            let actual = classification_gain_term::<f32>(g, d, "left gain term").unwrap();
            assert_eq!(actual.to_bits(), 0x0000_0000);
            assert!(actual.is_sign_positive());
        }

        for g_bits in [0x0000_0000_0000_0001_u64, 0x8000_0000_0000_0001_u64] {
            let g = f64::from_bits(g_bits);
            let d = 1.0_f64;
            assert!(g.is_finite() && g != 0.0);
            assert_eq!(d.to_bits(), 1.0_f64.to_bits());
            let q = g / d;
            assert!(q.is_finite() && q != 0.0);
            let t = g * q;
            assert_eq!(t.to_bits(), 0x0000_0000_0000_0000);
            assert!(t.is_sign_positive());
            let sq = g * g;
            assert_eq!(sq.to_bits(), 0x0000_0000_0000_0000);
            assert!(sq.is_sign_positive());
            // Incorrect typed failure for this underflow branch would panic here.
            let actual = classification_gain_term::<f64>(g, d, "left gain term").unwrap();
            assert_eq!(actual.to_bits(), 0x0000_0000_0000_0000);
            assert!(actual.is_sign_positive());
        }
    }

    // S07: denominator and error precedence.
    #[test]
    fn denominator_validation_rejects_invalid_values_with_phase() {
        for (h, lambda, phase) in [
            (0.0_f64, 0.0, "parent gain denominator"),
            (-0.0_f64, 0.0, "left gain denominator"),
            (0.25_f64, -0.5, "right gain denominator"),
            (f64::NAN, 1.0, "leaf denominator"),
            (f64::INFINITY, 0.0, "parent gain denominator"),
        ] {
            let error = validate_denominator::<f64>(h, lambda, phase).unwrap_err();
            match error {
                ErrKind::UnsafeDenominator { phase: actual } => assert_eq!(actual, phase),
                other => panic!("expected UnsafeDenominator({phase}), got {other:?}"),
            }
        }
        let error =
            validate_denominator::<f32>(f32::MAX, f32::MAX, "parent gain denominator").unwrap_err();
        assert!(matches!(
            error,
            ErrKind::UnsafeDenominator {
                phase: "parent gain denominator"
            }
        ));
        let min_sub32 = f32::from_bits(1);
        assert_eq!(
            f32_den(0.0, min_sub32, "leaf denominator").to_bits(),
            min_sub32.to_bits()
        );
        let min_sub64 = f64::from_bits(1);
        assert_eq!(
            f64_den(0.0, min_sub64, "leaf denominator").to_bits(),
            min_sub64.to_bits()
        );

        // Left denominator precedes right term/denominator.
        let err = split_gain_cached::<f64>(1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0).unwrap_err();
        assert!(matches!(
            err,
            ErrKind::UnsafeDenominator {
                phase: "left gain denominator"
            }
        ));

        // Left term failure precedes right denominator validation.
        let err = split_gain_cached::<f64>(1e200, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0).unwrap_err();
        assert!(matches!(
            err,
            ErrKind::NumericOverflow {
                phase: "left gain term"
            }
        ));

        // Right denominator phase.
        let err = split_gain_cached::<f64>(1.0, 2.0, 1.0, -2.0, 0.0, 0.0, 0.0).unwrap_err();
        assert!(matches!(
            err,
            ErrKind::UnsafeDenominator {
                phase: "right gain denominator"
            }
        ));

        // Right term phase.
        let err = split_gain_cached::<f64>(1.0, 2.0, 1e200, 2.0, 0.0, 0.0, 0.0).unwrap_err();
        assert!(matches!(
            err,
            ErrKind::NumericOverflow {
                phase: "right gain term"
            }
        ));

        // Net gain overflow phase.
        let err = split_gain_cached::<f64>(1e154, 1.0, 1e154, 1.0, 0.0, 0.0, 0.0).unwrap_err();
        assert!(matches!(
            err,
            ErrKind::NumericOverflow {
                phase: "split gain"
            }
        ));
    }

    // S07: leaf denominator failure is separate from leaf weight arithmetic.
    #[test]
    fn leaf_failure_phases_are_preserved() {
        let err = validate_denominator::<f64>(0.0, 0.0, "leaf denominator").unwrap_err();
        assert!(matches!(
            err,
            ErrKind::UnsafeDenominator {
                phase: "leaf denominator"
            }
        ));
        let ok_den = f64_den(0.0, 1.0, "leaf denominator");
        let err = leaf_delta::<f64>(f64::INFINITY, ok_den, 1.0, 7, f64::MAX).unwrap_err();
        assert!(matches!(
            err,
            ErrKind::NumericOverflow {
                phase: "leaf weight"
            }
        ));
    }

    // S08: ordinary leaf delta, signed zero and single shrinkage.
    #[test]
    fn leaf_delta_ordinary_signed_zero_and_shrinks_once() {
        let delta = leaf_delta::<f64>(-2.0, 2.0, 0.25, 3, f64::MAX).unwrap();
        assert_eq!(delta.to_bits(), 0.25_f64.to_bits());
        let delta32 = leaf_delta::<f32>(2.0, 2.0, 0.25, 3, f32::MAX).unwrap();
        assert_eq!(delta32.to_bits(), (-0.25_f32).to_bits());

        let pos_zero = leaf_delta::<f64>(0.0, 1.0, 1.0, 1, f64::MAX).unwrap();
        assert_eq!(pos_zero.to_bits(), (-0.0_f64).to_bits());
        let neg_zero = leaf_delta::<f64>(-0.0, 1.0, 1.0, 1, f64::MAX).unwrap();
        assert_eq!(neg_zero.to_bits(), 0.0_f64.to_bits());
        let pos_zero32 = leaf_delta::<f32>(0.0, 1.0, 1.0, 1, f32::MAX).unwrap();
        assert_eq!(pos_zero32.to_bits(), (-0.0_f32).to_bits());
        let neg_zero32 = leaf_delta::<f32>(-0.0, 1.0, 1.0, 1, f32::MAX).unwrap();
        assert_eq!(neg_zero32.to_bits(), 0.0_f32.to_bits());

        // Learning rate applied exactly once: w=1, eta=0.25 -> 0.25.
        let once = leaf_delta::<f32>(-2.0, 2.0, 0.25, 1, f32::MAX).unwrap();
        assert_eq!(once.to_bits(), 0.25_f32.to_bits());
    }

    // S08: typed weight/shrinkage underflow and envelope boundaries.
    #[test]
    fn leaf_delta_underflow_and_envelope_boundaries() {
        let min_sub = f32::from_bits(1);
        let err = leaf_delta::<f32>(-min_sub, 2.0, 1.0, 3, f32::MAX).unwrap_err();
        match err {
            ErrKind::LeafWeightUnderflow { rows } => assert_eq!(rows, 3),
            other => panic!("expected LeafWeightUnderflow, got {other:?}"),
        }
        let err = leaf_delta::<f32>(-0.5, 1.0, min_sub, 4, f32::MAX).unwrap_err();
        match err {
            ErrKind::ShrinkageUnderflow { rows } => assert_eq!(rows, 4),
            other => panic!("expected ShrinkageUnderflow, got {other:?}"),
        }
        let err = leaf_delta::<f32>(-f32::MAX, 1.0, 2.0, 5, f32::MAX).unwrap_err();
        assert!(matches!(
            err,
            ErrKind::NumericOverflow { phase: "shrinkage" }
        ));

        // Envelope equality is accepted; immediate successor is rejected.
        let limit = 2.0_f32;
        let eq = leaf_delta::<f32>(-2.0, 1.0, 1.0, 1, limit).unwrap();
        assert_eq!(eq.to_bits(), 2.0_f32.to_bits());
        let above = f32::from_bits(0x4000_0001);
        let err = leaf_delta::<f32>(-above, 1.0, 1.0, 1, limit).unwrap_err();
        assert!(matches!(
            err,
            ErrKind::NumericOverflow {
                phase: "leaf delta envelope"
            }
        ));
    }

    // S09: approved design §4.3 first-round example as isolated arithmetic.
    #[test]
    fn worked_design_first_round_arithmetic() {
        let parent = classification_gain_term::<f64>(
            0.0,
            f64_den(1.0, 0.0, "parent gain denominator"),
            "parent gain term",
        )
        .unwrap();
        let left = classification_gain_term::<f64>(
            1.0,
            f64_den(0.5, 0.0, "left gain denominator"),
            "left gain term",
        )
        .unwrap();
        let right = classification_gain_term::<f64>(
            -1.0,
            f64_den(0.5, 0.0, "right gain denominator"),
            "right gain term",
        )
        .unwrap();
        let split = split_gain_cached::<f64>(1.0, 0.5, -1.0, 0.5, 0.0, 0.0, parent).unwrap();
        assert_eq!(parent, 0.0);
        assert_eq!(left, 2.0);
        assert_eq!(right, 2.0);
        assert_eq!(split.gain, 2.0);

        let leaf_den = f64_den(0.5, 0.0, "leaf denominator");
        let left_weight = leaf_delta::<f64>(1.0, leaf_den, 1.0, 1, f64::MAX).unwrap();
        let right_weight = leaf_delta::<f64>(-1.0, leaf_den, 1.0, 1, f64::MAX).unwrap();
        let left_delta = leaf_delta::<f64>(1.0, leaf_den, 0.5, 1, f64::MAX).unwrap();
        let right_delta = leaf_delta::<f64>(-1.0, leaf_den, 0.5, 1, f64::MAX).unwrap();
        assert_eq!(left_weight, -2.0);
        assert_eq!(right_weight, 2.0);
        assert_eq!(left_delta, -1.0);
        assert_eq!(right_delta, 1.0);

        // f32 has the same exact arithmetic.
        let parent32 = classification_gain_term::<f32>(
            0.0,
            f32_den(1.0, 0.0, "parent gain denominator"),
            "parent gain term",
        )
        .unwrap();
        let gain32 = split_gain_cached::<f32>(1.0, 0.5, -1.0, 0.5, 0.0, 0.0, parent32).unwrap();
        assert_eq!(gain32.gain.to_bits(), 2.0_f32.to_bits());
        let leaf_den32 = f32_den(0.5, 0.0, "leaf denominator");
        let left_weight32 = leaf_delta::<f32>(1.0, leaf_den32, 1.0, 1, f32::MAX).unwrap();
        let right_weight32 = leaf_delta::<f32>(-1.0, leaf_den32, 1.0, 1, f32::MAX).unwrap();
        let left_delta32 = leaf_delta::<f32>(1.0, leaf_den32, 0.5, 1, f32::MAX).unwrap();
        let right_delta32 = leaf_delta::<f32>(-1.0, leaf_den32, 0.5, 1, f32::MAX).unwrap();
        assert_eq!(left_weight32.to_bits(), (-2.0_f32).to_bits());
        assert_eq!(right_weight32.to_bits(), 2.0_f32.to_bits());
        assert_eq!(left_delta32.to_bits(), (-1.0_f32).to_bits());
        assert_eq!(right_delta32.to_bits(), 1.0_f32.to_bits());
    }

    // S10: native profile witness and source-path check helper.
    #[test]
    fn strict_profile_c_witnesses_are_sensitive_to_widening() {
        // f32 operation order differs from an f64-widened computation cast back.
        let den = f32_den(2.0, 1.0, "left gain denominator");
        let term = classification_gain_term::<f32>(3.5, den, "left gain term").unwrap();
        assert_eq!(term.to_bits(), 0x4082_aaaa);
        let widened = ((3.5_f64 * 3.5_f64) / 3.0_f64) as f32;
        assert_eq!(widened.to_bits(), 0x4082_aaab);
        // f32 R1 subnormal path returns minimum subnormal; f64 analogue does not.
        let g32 = f32_scale(1, 52);
        let d32 = f32::from_bits(0x3f80_0002);
        assert_eq!(
            classification_gain_term::<f32>(g32, d32, "left gain term")
                .unwrap()
                .to_bits(),
            0x0000_0001
        );
        // F32_U/F64_U are machine epsilons (2^-23 and 2^-52), not minimum
        // subnormals. Distinguish them from f32 minimum positive normal
        // (2^-126 = 0x00800000) and minimum positive subnormal (2^-149 = 0x1).
        let epsilon32 = F32_U;
        let epsilon64 = F64_U;
        assert_eq!((1.0_f32 + epsilon32).to_bits(), 0x3f80_0001);
        assert_eq!((1.0_f64 + epsilon64).to_bits(), 0x3ff0_0000_0000_0001);
        let min_subnormal32 = f32::from_bits(0x0000_0001);
        let min_normal32 = f32::from_bits(0x0080_0000);
        assert_eq!((min_subnormal32 * 2.0_f32).to_bits(), 0x0000_0002);
        assert_eq!((min_normal32 / 2.0_f32).to_bits(), 0x0040_0000);
        assert_ne!(epsilon32.to_bits(), min_subnormal32.to_bits());
        assert_ne!(epsilon32.to_bits(), min_normal32.to_bits());
    }
}
