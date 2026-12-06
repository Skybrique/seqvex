//! GB-1 public contract and independent exact-rational oracle controls.
//!
//! This target is intentionally independent of the crate-private native scoring
//! primitives: it checks the expected rational values and the public
//! specification/error contract. Native paired scoring lives in crate-private
//! tests.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use seqvex::models::trees::gradient_boosting::{
    GradientBoostingError, GradientBoostingFitError, GradientBoostingLimits,
    GradientBoostingSpec64, MAX_ROWS,
};

type R = BigRational;

fn r(numerator: i64, denominator: i64) -> R {
    R::new(BigInt::from(numerator), BigInt::from(denominator))
}

fn integer(value: i64) -> R {
    R::from_integer(BigInt::from(value))
}

#[test]
fn public_spec_validates_and_rejects_invalid_fields() {
    let spec = GradientBoostingSpec64::new(2, 1, 2, 1, 0.0, 0.0, 0.5);
    assert!(spec.validate().is_ok());
    assert!(GradientBoostingLimits::default().validate().is_ok());

    let mut invalid = spec;
    invalid.rounds = 0;
    match invalid.validate() {
        Err(GradientBoostingError::InvalidSpec { field }) => assert_eq!(field, "rounds"),
        other => panic!("unexpected validation result: {other:?}"),
    }

    let mut invalid = spec;
    invalid.limits.max_rows = MAX_ROWS + 1;
    match invalid.validate() {
        Err(GradientBoostingError::InvalidSpec { field }) => {
            assert_eq!(field, "limits.max_rows")
        }
        other => panic!("unexpected validation result: {other:?}"),
    }
}

#[test]
fn fit_error_carries_round_and_completed_prefix() {
    let error = GradientBoostingFitError {
        round: 2,
        completed_rounds: 1,
        cause: GradientBoostingError::NumericOverflow { phase: "test" },
    };
    assert_eq!(error.round, 2);
    assert_eq!(error.completed_rounds, 1);
    assert!(error.to_string().contains("round 2"));
    assert!(std::error::Error::source(&error).is_some());
}

#[test]
fn exact_control_one_recurrence() {
    let f0 = integer(1);
    let gradients = [integer(1), integer(1), integer(-1), integer(-1)];
    let left: R = gradients[..2].iter().sum();
    let right: R = gradients[2..].iter().sum();
    let parent: R = gradients.iter().sum();
    assert_eq!(left, integer(2));
    assert_eq!(right, integer(-2));
    assert_eq!(parent, integer(0));

    let term = |gradient: &R, count: i64| gradient * gradient / integer(count);
    let structural = (term(&left, 2) + term(&right, 2) - term(&parent, 4)) * r(1, 2);
    assert_eq!(structural, integer(2));
    let left_weight = -left / integer(2);
    let right_weight = -right / integer(2);
    assert_eq!(left_weight, integer(-1));
    assert_eq!(right_weight, integer(1));
    let left_step = r(1, 2) * left_weight.clone();
    let right_step = r(1, 2) * right_weight.clone();
    let round_one = [
        f0.clone() + left_step.clone(),
        f0.clone() + left_step.clone(),
        f0.clone() + right_step.clone(),
        f0.clone() + right_step.clone(),
    ];
    assert_eq!(round_one, [r(1, 2), r(1, 2), r(3, 2), r(3, 2)]);

    let gradients = [r(1, 2), r(1, 2), r(-1, 2), r(-1, 2)];
    let left: R = gradients[..2].iter().sum();
    let right: R = gradients[2..].iter().sum();
    let term = |gradient: &R, count: i64| gradient * gradient / integer(count);
    let structural = (term(&left, 2) + term(&right, 2) - term(&integer(0), 4)) * r(1, 2);
    assert_eq!(structural, r(1, 2));
    let left_weight = -left / integer(2);
    let right_weight = -right / integer(2);
    let left_step = r(1, 2) * left_weight;
    let right_step = r(1, 2) * right_weight;
    let round_two = [
        round_one[0].clone() + left_step.clone(),
        round_one[1].clone() + left_step.clone(),
        round_one[2].clone() + right_step.clone(),
        round_one[3].clone() + right_step.clone(),
    ];
    assert_eq!(round_two, [r(1, 4), r(1, 4), r(7, 4), r(7, 4)]);
}

#[test]
fn exact_control_two_and_three_regularization() {
    let lambda = integer(2);
    let left = integer(2);
    let right = integer(-2);
    let term = |gradient: &R, count: R| gradient * gradient / (count + &lambda);
    let structural = (term(&left, integer(2)) + term(&right, integer(2))
        - term(&integer(0), integer(4)))
        * r(1, 2);
    assert_eq!(structural, integer(1));
    assert_eq!(structural.clone() - r(1, 4), r(3, 4));
    assert_eq!(structural - integer(1), integer(0));
}

#[test]
fn exact_control_four_constant_targets() {
    let f0 = integer(2);
    let gradient = f0 - integer(2);
    assert_eq!(gradient, integer(0));
    let gain = (&gradient * &gradient / integer(2)) * r(1, 2);
    assert_eq!(gain, integer(0));
}

#[test]
fn exact_control_five_tied_thresholds() {
    let gradients = [integer(1), integer(-1), integer(-1), integer(1)];
    let gain = |left_count: usize| {
        let left: R = gradients[..left_count].iter().sum();
        let right: R = gradients[left_count..].iter().sum();
        let parent: R = gradients.iter().sum();
        let term = |gradient: &R, count: usize| gradient * gradient / integer(count as i64);
        (term(&left, left_count) + term(&right, 4 - left_count) - term(&parent, 4)) * r(1, 2)
    };
    assert_eq!(gain(1), gain(3));
    assert_eq!(gain(1), r(2, 3));
    assert!(gain(2).is_zero());
}

#[test]
fn exact_control_six_tied_features() {
    let column_a = [r(1, 1), integer(-1)];
    let column_b = [r(1, 1), integer(-1)];
    let gain = |column: &[R; 2]| {
        let term = |gradient: &R| gradient * gradient / integer(1);
        (term(&column[0]) + term(&column[1])) * r(1, 2)
    };
    assert_eq!(gain(&column_a), gain(&column_b));
}

#[test]
fn exact_two_to_the_minus_one_sixty_gain() {
    let tiny = R::new(BigInt::one(), BigInt::one() << 80);
    let term = |gradient: &R| gradient * gradient;
    let gain = (term(&tiny) + term(&(-tiny.clone()))) * r(1, 2);
    assert_eq!(gain, R::new(BigInt::one(), BigInt::one() << 160));
}

#[test]
fn exact_least_subnormal_lambda_witness() {
    let lambda = R::new(BigInt::one(), BigInt::one() << 149);
    let gain = R::one() / (R::one() + &lambda);
    assert!(gain < R::one());
    assert_eq!(R::one() - &gain, &lambda / (R::one() + &lambda));

    let native_denominator = 1.0_f32 + f32::from_bits(1);
    assert_eq!(native_denominator, 1.0);
    assert_eq!(1.0_f32 / native_denominator, 1.0);
}
