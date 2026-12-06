//! GB-1 standalone objective and rounding controls.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::foundation::numerical::{Vector, Vector64};
use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};
use crate::models::trees::gradient_boosting::build::NodeTrace;
use crate::models::trees::gradient_boosting::error::GradientBoostingError;
use crate::models::trees::gradient_boosting::fit::{
    GradientBoosting, GradientBoosting64, checked_mean_f0, fit_f32, fit_f64, fit_with_trace_f32,
    fit_with_trace_f64,
};
use crate::models::trees::gradient_boosting::scoring::{
    CompensatedSum, Scalar, leaf_delta, split_gain,
};
use crate::models::trees::gradient_boosting::spec::{
    GradientBoostingSpec32, GradientBoostingSpec64,
};

type Exact = BigRational;

fn to_exact(value: f64) -> Exact {
    Exact::from_float(value).expect("finite exact value")
}

fn ratio(numerator: i64, denominator: i64) -> Exact {
    Exact::new(BigInt::from(numerator), BigInt::from(denominator))
}

#[allow(clippy::too_many_arguments)]
fn exact_gain(
    left: Exact,
    right: Exact,
    parent: Exact,
    left_count: usize,
    right_count: usize,
    parent_count: usize,
    lambda: &Exact,
    gamma: &Exact,
) -> Exact {
    let term = |gradient: &Exact, count: usize| {
        gradient * gradient / (Exact::from_integer(BigInt::from(count)) + lambda)
    };
    (term(&left, left_count) + term(&right, right_count) - term(&parent, parent_count))
        * ratio(1, 2)
        - gamma
}

#[allow(clippy::needless_range_loop)]
fn exact_best_columns(
    features: &[Vec<f64>],
    gradients: &[f64],
    lambda: &Exact,
    gamma: &Exact,
    min_samples_leaf: usize,
) -> Option<(usize, f64, Exact)> {
    let rows = gradients.len();
    if rows == 0 {
        return None;
    }
    let feature_count = features.first().map_or(0, Vec::len);
    let parent: Exact = gradients.iter().map(|&gradient| to_exact(gradient)).sum();

    let mut best: Option<(usize, f64, Exact)> = None;
    for feature in 0..feature_count {
        let mut order: Vec<usize> = (0..rows).collect();
        order.sort_by(|&left, &right| {
            features[left][feature]
                .partial_cmp(&features[right][feature])
                .unwrap_or(Ordering::Equal)
                .then_with(|| left.cmp(&right))
        });

        let mut prefix = Vec::with_capacity(rows + 1);
        let mut sum = Exact::zero();
        prefix.push(Exact::zero());
        for &row in &order {
            sum += to_exact(gradients[row]);
            prefix.push(sum.clone());
        }

        let mut suffix = vec![Exact::zero(); rows + 1];
        let mut sum = Exact::zero();
        for index in (0..rows).rev() {
            sum += to_exact(gradients[order[index]]);
            suffix[index] = sum.clone();
        }

        for boundary in 1..rows {
            if features[order[boundary - 1]][feature] >= features[order[boundary]][feature] {
                continue;
            }
            if boundary < min_samples_leaf || rows - boundary < min_samples_leaf {
                continue;
            }
            let gain = exact_gain(
                prefix[boundary].clone(),
                suffix[boundary].clone(),
                parent.clone(),
                boundary,
                rows - boundary,
                rows,
                lambda,
                gamma,
            );
            if gain > Exact::zero() && best.as_ref().is_none_or(|current| gain > current.2) {
                best = Some((feature, features[order[boundary - 1]][feature], gain));
            }
        }
    }
    best
}

#[derive(Debug, Clone, Copy)]
struct Split<T> {
    threshold: T,
    gain: T,
    left_delta: T,
    right_delta: T,
}

fn best_split<T: Scalar>(
    features: &[T],
    targets: &[T],
    scores: &[T],
    lambda: T,
    gamma: T,
    learning_rate: T,
    min_samples_leaf: usize,
) -> Result<Option<Split<T>>, GradientBoostingError> {
    let gradients: Vec<T> = scores
        .iter()
        .zip(targets)
        .map(|(score, target)| score.sub(*target))
        .collect();
    best_split_from_gradients(
        features,
        &gradients,
        lambda,
        gamma,
        learning_rate,
        min_samples_leaf,
    )
}

fn best_candidate_from_gradients<T: Scalar>(
    features: &[T],
    gradients: &[T],
    lambda: T,
    gamma: T,
    min_samples_leaf: usize,
) -> Result<Option<(T, T)>, GradientBoostingError> {
    let rows = features.len();
    let mut order: Vec<usize> = (0..rows).collect();
    order.sort_by(|&left, &right| {
        features[left]
            .partial_cmp(&features[right])
            .unwrap_or(Ordering::Equal)
            .then_with(|| left.cmp(&right))
    });

    let mut parent = CompensatedSum::new();
    for &gradient in gradients {
        parent.add(gradient);
    }
    let parent_gradient = parent.finish();

    let mut prefix = Vec::with_capacity(rows + 1);
    let mut left = CompensatedSum::new();
    prefix.push(left.finish());
    for &row in &order {
        left.add(gradients[row]);
        prefix.push(left.finish());
    }

    let mut suffix = vec![T::zero(); rows + 1];
    let mut right = CompensatedSum::new();
    suffix[rows] = right.finish();
    for index in (0..rows).rev() {
        let row = order[index];
        right.add(gradients[row]);
        suffix[index] = right.finish();
    }

    let mut best: Option<(T, T)> = None;
    for boundary in 1..rows {
        let previous = order[boundary - 1];
        let next = order[boundary];
        if features[previous] >= features[next] {
            continue;
        }
        if boundary < min_samples_leaf || rows - boundary < min_samples_leaf {
            continue;
        }
        let gain = split_gain(
            prefix[boundary],
            suffix[boundary],
            parent_gradient,
            boundary,
            rows - boundary,
            rows,
            lambda,
            gamma,
        )?;
        if gain > T::zero() && best.as_ref().is_none_or(|current| gain > current.1) {
            best = Some((features[previous], gain));
        }
    }
    Ok(best)
}

#[allow(clippy::too_many_arguments)]
fn split_from_sums<T: Scalar>(
    threshold: T,
    gain: T,
    left: T,
    left_count: usize,
    right: T,
    right_count: usize,
    lambda: T,
    learning_rate: T,
) -> Result<Split<T>, GradientBoostingError> {
    Ok(Split {
        threshold,
        gain,
        left_delta: leaf_delta(left, left_count, lambda, learning_rate)?,
        right_delta: leaf_delta(right, right_count, lambda, learning_rate)?,
    })
}

fn split_from_source_slice<T: Scalar>(
    features: &[T],
    gradients: &[T],
    threshold: T,
    gain: T,
    lambda: T,
    learning_rate: T,
) -> Result<Split<T>, GradientBoostingError> {
    let mut left = CompensatedSum::new();
    let mut right = CompensatedSum::new();
    let mut left_count = 0;
    let mut right_count = 0;
    for (row, &feature) in features.iter().enumerate() {
        if feature <= threshold {
            left.add(gradients[row]);
            left_count += 1;
        } else {
            right.add(gradients[row]);
            right_count += 1;
        }
    }
    split_from_sums(
        threshold,
        gain,
        left.finish(),
        left_count,
        right.finish(),
        right_count,
        lambda,
        learning_rate,
    )
}

fn split_from_source_rows<T: Scalar>(
    features: &[Vec<T>],
    gradients: &[T],
    feature: usize,
    threshold: T,
    gain: T,
    lambda: T,
    learning_rate: T,
) -> Result<Split<T>, GradientBoostingError> {
    let mut left = CompensatedSum::new();
    let mut right = CompensatedSum::new();
    let mut left_count = 0;
    let mut right_count = 0;
    for (row, values) in features.iter().enumerate() {
        if values[feature] <= threshold {
            left.add(gradients[row]);
            left_count += 1;
        } else {
            right.add(gradients[row]);
            right_count += 1;
        }
    }
    split_from_sums(
        threshold,
        gain,
        left.finish(),
        left_count,
        right.finish(),
        right_count,
        lambda,
        learning_rate,
    )
}

fn best_split_from_gradients<T: Scalar>(
    features: &[T],
    gradients: &[T],
    lambda: T,
    gamma: T,
    learning_rate: T,
    min_samples_leaf: usize,
) -> Result<Option<Split<T>>, GradientBoostingError> {
    match best_candidate_from_gradients(features, gradients, lambda, gamma, min_samples_leaf)? {
        Some((threshold, gain)) => Ok(Some(split_from_source_slice(
            features,
            gradients,
            threshold,
            gain,
            lambda,
            learning_rate,
        )?)),
        None => Ok(None),
    }
}

fn native_best_feature<T: Scalar>(
    features: &[Vec<T>],
    gradients: &[T],
    lambda: T,
    gamma: T,
    learning_rate: T,
    min_samples_leaf: usize,
) -> Result<Option<(usize, Split<T>)>, GradientBoostingError> {
    let feature_count = features.first().map_or(0, Vec::len);
    let mut best: Option<(usize, T, T)> = None;
    for feature in 0..feature_count {
        let column: Vec<T> = features.iter().map(|row| row[feature]).collect();
        if let Some((threshold, gain)) =
            best_candidate_from_gradients(&column, gradients, lambda, gamma, min_samples_leaf)?
        {
            if best.as_ref().is_none_or(|current| gain > current.2) {
                best = Some((feature, threshold, gain));
            }
        }
    }

    match best {
        Some((feature, threshold, gain)) => Ok(Some((
            feature,
            split_from_source_rows(
                features,
                gradients,
                feature,
                threshold,
                gain,
                lambda,
                learning_rate,
            )?,
        ))),
        None => Ok(None),
    }
}

fn round<T: Scalar>(
    features: &[T],
    targets: &[T],
    scores: &[T],
    lambda: T,
    gamma: T,
    learning_rate: T,
    min_samples_leaf: usize,
) -> Result<(Vec<T>, Option<Split<T>>), GradientBoostingError> {
    let split = best_split(
        features,
        targets,
        scores,
        lambda,
        gamma,
        learning_rate,
        min_samples_leaf,
    )?;
    let mut output = Vec::with_capacity(scores.len());
    if let Some(split) = split {
        for (feature, score) in features.iter().zip(scores) {
            let delta = if *feature <= split.threshold {
                split.left_delta
            } else {
                split.right_delta
            };
            output.push(score.add(delta));
        }
    } else {
        let mut total = CompensatedSum::new();
        for (score, target) in scores.iter().zip(targets) {
            total.add(score.sub(*target));
        }
        let delta = leaf_delta(total.finish(), scores.len(), lambda, learning_rate)?;
        for score in scores {
            output.push(score.add(delta));
        }
    }
    Ok((output, split))
}

fn fit_rounds<T: Scalar>(
    features: &[T],
    targets: &[T],
    lambda: T,
    gamma: T,
    learning_rate: T,
    rounds: usize,
) -> Result<Vec<T>, GradientBoostingError> {
    let f0 = checked_mean_f0(targets)?;
    let mut scores = vec![f0; targets.len()];
    for _ in 0..rounds {
        scores = round(features, targets, &scores, lambda, gamma, learning_rate, 1)?.0;
    }
    Ok(scores)
}

fn close(left: f64, right: f64) {
    assert!((left - right).abs() < 1e-15, "{left} != {right}");
}

#[test]
fn control_one_two_rounds() {
    let features = [0.0_f64, 1.0, 2.0, 3.0];
    let targets = [0.0_f64, 0.0, 2.0, 2.0];
    let f0 = checked_mean_f0(&targets).unwrap();
    assert_eq!(f0, 1.0);
    let (round_one, split) = round(&features, &targets, &[f0; 4], 0.0, 0.0, 0.5, 1).unwrap();
    let split = split.unwrap();
    assert_eq!(split.threshold, 1.0);
    close(split.gain, 2.0);
    assert_eq!(round_one, vec![0.5, 0.5, 1.5, 1.5]);

    let (round_two, split) = round(&features, &targets, &round_one, 0.0, 0.0, 0.5, 1).unwrap();
    let split = split.unwrap();
    assert_eq!(split.threshold, 1.0);
    close(split.gain, 0.5);
    assert_eq!(round_two, vec![0.25, 0.25, 1.75, 1.75]);
}

#[test]
fn control_two_l2_and_gamma() {
    let features = [0.0_f64, 1.0, 2.0, 3.0];
    let targets = [0.0_f64, 0.0, 2.0, 2.0];
    let f0 = checked_mean_f0(&targets).unwrap();
    let (predictions, split) = round(&features, &targets, &[f0; 4], 2.0, 0.25, 0.5, 1).unwrap();
    let split = split.unwrap();
    assert_eq!(split.threshold, 1.0);
    close(split.gain, 0.75);
    assert_eq!(predictions, vec![0.75, 0.75, 1.25, 1.25]);
}

#[test]
fn control_three_gamma_stops_the_root() {
    let features = [0.0_f64, 1.0, 2.0, 3.0];
    let targets = [0.0_f64, 0.0, 2.0, 2.0];
    let f0 = checked_mean_f0(&targets).unwrap();
    let (predictions, split) = round(&features, &targets, &[f0; 4], 2.0, 1.0, 0.5, 1).unwrap();
    assert!(split.is_none());
    assert_eq!(predictions, vec![1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn control_four_constant_targets() {
    let features = [0.0_f64, 1.0];
    let targets = [2.0_f64, 2.0];
    let predictions = fit_rounds(&features, &targets, 0.0, 0.0, 0.5, 2).unwrap();
    assert_eq!(predictions, vec![2.0, 2.0]);
}

#[test]
fn control_five_tied_thresholds_choose_the_lower_endpoint() {
    let features = [0.0_f64, 1.0, 2.0, 3.0];
    let targets = [0.0_f64, 2.0, 2.0, 0.0];
    let f0 = checked_mean_f0(&targets).unwrap();
    let (_, split) = round(&features, &targets, &[f0; 4], 0.0, 0.0, 0.5, 1).unwrap();
    let split = split.unwrap();
    assert_eq!(split.threshold, 0.0);
    close(split.gain, 2.0 / 3.0);
}

#[test]
fn parent_is_source_order_and_right_child_uses_a_suffix() {
    let features = [0.0_f32, 1.0];
    let targets = [-33_554_432.0_f32, -1.0];
    let scores = [0.0_f32, 0.0];
    let split = best_split(&features, &targets, &scores, 0.0, 0.0, 1.0, 1)
        .unwrap()
        .unwrap();
    assert_eq!(split.threshold, 0.0);
    assert_eq!(split.right_delta.to_bits(), (-1.0_f32).to_bits());
}

#[test]
fn losing_candidate_shrinkage_underflow_does_not_abort_winner() {
    let features = [0.0_f32, 1.0, 2.0, 3.0];
    let gradients = [0.25_f32, 1.75, -1.0, -1.0];
    let learning_rate = f32::from_bits(1);
    let split = best_split_from_gradients(&features, &gradients, 0.0, 0.0, learning_rate, 1)
        .unwrap()
        .unwrap();
    assert_eq!(split.threshold, 1.0);
    assert_eq!(split.gain, 2.0);
    assert_eq!(split.left_delta.to_bits(), (-learning_rate).to_bits());
    assert_eq!(split.right_delta.to_bits(), learning_rate.to_bits());
}

#[test]
fn two_feature_selection_skips_losing_feature_underflow() {
    let features = vec![
        vec![0.0_f32, 0.0],
        vec![1.0, 0.0],
        vec![2.0, 1.0],
        vec![2.0, 2.0],
    ];
    let gradients = [0.25_f32, -0.25, 2.0, -2.0];
    let learning_rate = f32::from_bits(1);
    let (feature, split) = native_best_feature(&features, &gradients, 0.0, 0.0, learning_rate, 1)
        .unwrap()
        .unwrap();
    assert_eq!(feature, 1);
    assert_eq!(split.threshold, 1.0);
    assert!((split.gain - 8.0_f32 / 3.0).abs() < 1.0e-6);
    assert_eq!(split.left_delta.to_bits(), (-learning_rate).to_bits());
    assert_eq!(split.right_delta.to_bits(), (2.0 * learning_rate).to_bits());
}

#[test]
fn paired_native_and_exact_scoring_use_same_rounded_gradients() {
    let native = split_gain(2.0, -2.0, 0.0, 2, 2, 4, 0.0, 0.0).unwrap();
    let exact = exact_gain(
        ratio(2, 1),
        ratio(-2, 1),
        Exact::zero(),
        2,
        2,
        4,
        &Exact::zero(),
        &Exact::zero(),
    );
    assert_eq!(native, 2.0);
    assert_eq!(exact, ratio(2, 1));

    let native = split_gain(2.0, -2.0, 0.0, 2, 2, 4, 2.0, 0.25).unwrap();
    let exact = exact_gain(
        ratio(2, 1),
        ratio(-2, 1),
        Exact::zero(),
        2,
        2,
        4,
        &ratio(2, 1),
        &ratio(1, 4),
    );
    assert_eq!(native, 0.75);
    assert_eq!(exact, ratio(3, 4));

    let native = split_gain(2.0, -2.0, 0.0, 2, 2, 4, 2.0, 1.0).unwrap();
    let exact = exact_gain(
        ratio(2, 1),
        ratio(-2, 1),
        Exact::zero(),
        2,
        2,
        4,
        &ratio(2, 1),
        &Exact::one(),
    );
    assert_eq!(native, 0.0);
    assert_eq!(exact, Exact::zero());

    let native = split_gain(0.0, 0.0, 0.0, 1, 1, 2, 0.0, 0.0).unwrap();
    let exact = exact_gain(
        Exact::zero(),
        Exact::zero(),
        Exact::zero(),
        1,
        1,
        2,
        &Exact::zero(),
        &Exact::zero(),
    );
    assert_eq!(native, 0.0);
    assert_eq!(exact, Exact::zero());

    let tiny = 2.0_f32.powi(-80);
    let native = split_gain(tiny, -tiny, 0.0, 1, 1, 2, 0.0, 0.0).unwrap();
    let exact = exact_gain(
        to_exact(f64::from(tiny)),
        to_exact(f64::from(-tiny)),
        Exact::zero(),
        1,
        1,
        2,
        &Exact::zero(),
        &Exact::zero(),
    );
    assert_eq!(native.to_bits(), 0.0_f32.to_bits());
    assert_eq!(exact, Exact::new(BigInt::one(), BigInt::one() << 160));

    let lambda = f32::from_bits(1);
    let native = split_gain(1.0, -1.0, 0.0, 1, 1, 2, lambda, 0.0).unwrap();
    let lambda = to_exact(f64::from(lambda));
    let exact = exact_gain(
        ratio(1, 1),
        ratio(-1, 1),
        Exact::zero(),
        1,
        1,
        2,
        &lambda,
        &Exact::zero(),
    );
    assert_eq!(native, 1.0);
    assert_eq!(exact, Exact::one() / (Exact::one() + lambda));
}

#[test]
fn exact_enumeration_matches_native_winners_on_same_gradients() {
    let features = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
    let gradients = [1.0_f64, 1.0, -1.0, -1.0];
    let native = best_split_from_gradients(&[0.0, 1.0, 2.0, 3.0], &gradients, 0.0, 0.0, 0.5, 1)
        .unwrap()
        .unwrap();
    let exact =
        exact_best_columns(&features, &gradients, &Exact::zero(), &Exact::zero(), 1).unwrap();
    assert_eq!(exact.0, 0);
    assert_eq!(exact.1, 1.0);
    assert_eq!(exact.2, ratio(2, 1));
    assert_eq!(native.threshold, exact.1);
    assert_eq!(native.gain, 2.0);

    let native = best_split_from_gradients(&[0.0, 1.0, 2.0, 3.0], &gradients, 2.0, 0.25, 0.5, 1)
        .unwrap()
        .unwrap();
    let exact = exact_best_columns(&features, &gradients, &ratio(2, 1), &ratio(1, 4), 1).unwrap();
    assert_eq!(exact.1, 1.0);
    assert_eq!(exact.2, ratio(3, 4));
    assert_eq!(native.threshold, exact.1);
    assert_eq!(native.gain, 0.75);
}

#[test]
fn exact_and_native_feature_tie_select_feature_zero() {
    let features = vec![
        vec![0.0_f64, 0.0],
        vec![1.0, 1.0],
        vec![2.0, 2.0],
        vec![3.0, 3.0],
    ];
    let gradients = [1.0_f64, 1.0, -1.0, -1.0];
    let native = native_best_feature(&features, &gradients, 0.0, 0.0, 0.5, 1)
        .unwrap()
        .unwrap();
    assert_eq!(native.0, 0);
    assert_eq!(native.1.threshold, 1.0);
    assert_eq!(native.1.gain, 2.0);

    let exact =
        exact_best_columns(&features, &gradients, &Exact::zero(), &Exact::zero(), 1).unwrap();
    assert_eq!(exact.0, 0);
    assert_eq!(exact.1, 1.0);
    assert_eq!(exact.2, ratio(2, 1));
}

#[test]
fn derivative_control_has_gradient_f_minus_y() {
    assert_eq!(
        crate::models::trees::gradient_boosting::scoring::gradient(1.25_f64, 0.5),
        0.75
    );
    let f = 1.25_f64;
    let y = 0.5_f64;
    let delta = 2.0_f64.powi(-10);
    let left = 0.5 * (f + delta - y).powi(2);
    let right = 0.5 * (f - y).powi(2);
    let expected = 0.75 * delta + 0.5 * delta * delta;
    close(left - right, expected);
}

#[test]
fn gain_underflow_keeps_the_root_leaf() {
    let tiny = 2.0_f32.powi(-80);
    let features = [0.0_f32, 1.0];
    let targets = [-tiny, tiny];
    let f0 = checked_mean_f0(&targets).unwrap();
    let (predictions, split) = round(&features, &targets, &[f0; 2], 0.0, 0.0, 0.5, 1).unwrap();
    assert!(split.is_none());
    assert_eq!(predictions, vec![0.0, 0.0]);
    let native = split_gain(tiny, -tiny, 0.0, 1, 1, 2, 0.0, 0.0).unwrap();
    assert_eq!(native.to_bits(), 0.0_f32.to_bits());
}

#[test]
fn binary32_non_exact_mean_root_bits() {
    let targets = [1.0_f32, 1.0, 2.0];
    let f0 = checked_mean_f0(&targets).unwrap();
    assert_eq!(f0.to_bits(), 0x3FAA_AAAB);
    let g0 = f0.sub(1.0);
    let g1 = f0.sub(1.0);
    let g2 = f0.sub(2.0);
    assert_eq!(g0.to_bits(), 0x3EAA_AAAC);
    assert_eq!(g1.to_bits(), 0x3EAA_AAAC);
    assert_eq!(g2.to_bits(), 0xBF2A_AAAA);
    let mut total = CompensatedSum::new();
    total.add(g0);
    total.add(g1);
    total.add(g2);
    let gradient_sum = total.finish();
    assert_eq!(gradient_sum.to_bits(), 0x3400_0000);
    let delta = leaf_delta(gradient_sum, 3, 0.0, 1.0).unwrap();
    assert_eq!(delta.to_bits(), 0xB32A_AAAB);
    assert_eq!(f0.add(delta).to_bits(), 0x3FAA_AAAB);
}

#[test]
fn least_subnormal_lambda_loses_the_denominator_term() {
    let lambda = f32::from_bits(1);
    assert_eq!(1.0_f32.add(lambda), 1.0);
    let native = split_gain(1.0, -1.0, 0.0, 1, 1, 2, lambda, 0.0).unwrap();
    assert_eq!(native, 1.0);
    assert_eq!(1.0_f64 + f64::from(lambda), 1.0);
}

fn predict64(model: &GradientBoosting64, features: &[Vector64]) -> Vec<f64> {
    features
        .iter()
        .map(|row| {
            let mut score = model.initial_score();
            for tree in model.trees() {
                score += tree.predict(row).unwrap();
            }
            score
        })
        .collect()
}

fn predict32(model: &GradientBoosting, features: &[Vector]) -> Vec<f32> {
    features
        .iter()
        .map(|row| {
            let mut score = model.initial_score();
            for tree in model.trees() {
                score += tree.predict(row).unwrap();
            }
            score
        })
        .collect()
}

fn spec64(rounds: usize, lambda: f64, gamma: f64, eta: f64) -> GradientBoostingSpec64 {
    let mut spec = GradientBoostingSpec64::new(rounds, 1, 2, 1, lambda, gamma, eta);
    spec.limits.max_work = 1 << 30;
    spec
}

fn spec32(rounds: usize, lambda: f32, gamma: f32, eta: f32) -> GradientBoostingSpec32 {
    let mut spec = GradientBoostingSpec32::new(rounds, 1, 2, 1, lambda, gamma, eta);
    spec.limits.max_work = 1 << 30;
    spec
}

#[test]
fn production_f64_fitter_matches_the_approved_controls() {
    let features: Vec<Vector64> = (0..4)
        .map(|row| Vector64::from_slice(&[row as f64]))
        .collect();
    let targets = [0.0_f64, 0.0, 2.0, 2.0];
    let model = fit_f64(
        &features,
        &targets,
        &[0, 1, 2, 3],
        &spec64(2, 0.0, 0.0, 0.5),
    )
    .unwrap();
    assert_eq!(predict64(&model, &features), vec![0.25, 0.25, 1.75, 1.75]);

    let model = fit_f64(
        &features,
        &targets,
        &[0, 1, 2, 3],
        &spec64(1, 2.0, 0.25, 0.5),
    )
    .unwrap();
    assert_eq!(predict64(&model, &features), vec![0.75, 0.75, 1.25, 1.25]);

    let model = fit_f64(
        &features,
        &targets,
        &[0, 1, 2, 3],
        &spec64(1, 2.0, 1.0, 0.5),
    )
    .unwrap();
    assert_eq!(predict64(&model, &features), vec![1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn production_f32_fitter_matches_the_approved_controls() {
    let features: Vec<Vector> = (0..4)
        .map(|row| Vector::from_slice(&[row as f32]))
        .collect();
    let targets = [0.0_f32, 0.0, 2.0, 2.0];
    let model = fit_f32(
        &features,
        &targets,
        &[0, 1, 2, 3],
        &spec32(2, 0.0, 0.0, 0.5),
    )
    .unwrap();
    assert_eq!(predict32(&model, &features), vec![0.25, 0.25, 1.75, 1.75]);

    let model = fit_f32(
        &features,
        &targets,
        &[0, 1, 2, 3],
        &spec32(1, 2.0, 0.25, 0.5),
    )
    .unwrap();
    assert_eq!(predict32(&model, &features), vec![0.75, 0.75, 1.25, 1.25]);

    let model = fit_f32(
        &features,
        &targets,
        &[0, 1, 2, 3],
        &spec32(1, 2.0, 1.0, 0.5),
    )
    .unwrap();
    assert_eq!(predict32(&model, &features), vec![1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn production_binary32_root_bits_are_pinned() {
    let features: Vec<Vector> = (0..3)
        .map(|row| Vector::from_slice(&[row as f32]))
        .collect();
    let targets = [1.0_f32, 1.0, 2.0];
    let mut spec = GradientBoostingSpec32::new(1, 0, 2, 1, 0.0, 1.0, 1.0);
    spec.limits.max_work = 1 << 20;
    let model = fit_f32(&features, &targets, &[0, 1, 2], &spec).unwrap();
    assert_eq!(model.initial_score().to_bits(), 0x3FAA_AAAB);
    assert_eq!(model.rounds(), 1);
    assert_eq!(model.trees()[0].nodes().len(), 1);
    let leaf = match &model.trees()[0].nodes()[0] {
        crate::models::trees::decision_tree::DecisionTreeNode::Leaf { value } => *value,
        _ => panic!("expected root leaf"),
    };
    assert_eq!(leaf.to_bits(), 0xB32A_AAAB);
    assert_eq!((model.initial_score() + leaf).to_bits(), 0x3FAA_AAAB);
}

#[test]
fn production_gain_underflow_keeps_the_root_leaf() {
    let tiny = 2.0_f32.powi(-80);
    let features = vec![Vector::from_slice(&[0.0_f32]), Vector::from_slice(&[1.0])];
    let targets = [-tiny, tiny];
    let model = fit_f32(&features, &targets, &[0, 1], &spec32(1, 0.0, 0.0, 0.5)).unwrap();
    assert_eq!(model.rounds(), 1);
    assert_eq!(model.trees()[0].nodes().len(), 1);
    assert_eq!(predict32(&model, &features), vec![0.0, 0.0]);
}

#[test]
fn production_fitters_match_exact_oracle_splits_and_leaf_deltas() {
    let features: Vec<Vector64> = (0..4)
        .map(|row| Vector64::from_slice(&[row as f64]))
        .collect();
    let targets = [0.0_f64, 0.0, 2.0, 2.0];
    let gradients = [1.0_f64, 1.0, -1.0, -1.0];
    let exact = exact_best_columns(
        &features
            .iter()
            .map(|row| row.as_slice().to_vec())
            .collect::<Vec<_>>(),
        &gradients,
        &Exact::zero(),
        &Exact::zero(),
        1,
    )
    .unwrap();
    assert_eq!(exact.0, 0);
    assert_eq!(exact.1, 1.0);
    assert_eq!(exact.2, ratio(2, 1));

    let model = fit_f64(
        &features,
        &targets,
        &[0, 1, 2, 3],
        &spec64(2, 0.0, 0.0, 0.5),
    )
    .unwrap();
    assert_eq!(model.trees().len(), 2);
    let first = model.trees()[0].nodes();
    assert!(matches!(
        first[0],
        crate::models::trees::decision_tree::DecisionTreeNode64::Split {
            threshold,
            left: 1,
            right: 2,
            ..
        } if threshold == 1.0
    ));
    assert!(matches!(
        first[1],
        crate::models::trees::decision_tree::DecisionTreeNode64::Leaf { value } if value == -0.5
    ));
    assert!(matches!(
        first[2],
        crate::models::trees::decision_tree::DecisionTreeNode64::Leaf { value } if value == 0.5
    ));
    let second = model.trees()[1].nodes();
    assert!(matches!(
        second[1],
        crate::models::trees::decision_tree::DecisionTreeNode64::Leaf { value } if value == -0.25
    ));
    assert!(matches!(
        second[2],
        crate::models::trees::decision_tree::DecisionTreeNode64::Leaf { value } if value == 0.25
    ));

    let exact = exact_best_columns(
        &features
            .iter()
            .map(|row| row.as_slice().to_vec())
            .collect::<Vec<_>>(),
        &gradients,
        &ratio(2, 1),
        &ratio(1, 4),
        1,
    )
    .unwrap();
    assert_eq!(exact.1, 1.0);
    assert_eq!(exact.2, ratio(3, 4));
    let model = fit_f64(
        &features,
        &targets,
        &[0, 1, 2, 3],
        &spec64(1, 2.0, 0.25, 0.5),
    )
    .unwrap();
    let nodes = model.trees()[0].nodes();
    assert!(matches!(
        nodes[1],
        crate::models::trees::decision_tree::DecisionTreeNode64::Leaf { value } if value == -0.25
    ));
    assert!(matches!(
        nodes[2],
        crate::models::trees::decision_tree::DecisionTreeNode64::Leaf { value } if value == 0.25
    ));

    let features32: Vec<Vector> = (0..4)
        .map(|row| Vector::from_slice(&[row as f32]))
        .collect();
    let targets32 = [0.0_f32, 0.0, 2.0, 2.0];
    let model = fit_f32(
        &features32,
        &targets32,
        &[0, 1, 2, 3],
        &spec32(2, 0.0, 0.0, 0.5),
    )
    .unwrap();
    let nodes = model.trees()[0].nodes();
    assert!(matches!(
        nodes[1],
        crate::models::trees::decision_tree::DecisionTreeNode::Leaf { value } if value == -0.5
    ));
    assert!(matches!(
        nodes[2],
        crate::models::trees::decision_tree::DecisionTreeNode::Leaf { value } if value == 0.5
    ));
}

#[test]
fn scoring_only_audit_uses_production_root_winners() {
    let features = vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0]];
    let gradients = [1.0_f64, 1.0, -1.0, -1.0];
    let (_, report) = crate::models::trees::gradient_boosting::fit::fit_with_report_f64(
        &(0..4)
            .map(|row| Vector64::from_slice(&[row as f64]))
            .collect::<Vec<_>>(),
        &[0.0, 0.0, 2.0, 2.0],
        &[0, 1, 2, 3],
        &spec64(1, 0.0, 0.0, 0.5),
    )
    .unwrap();
    let winner = report.round_winners[0].unwrap();
    let exact =
        exact_best_columns(&features, &gradients, &Exact::zero(), &Exact::zero(), 1).unwrap();
    assert_eq!(winner.feature, exact.0);
    assert_eq!(winner.threshold, exact.1);
    assert_eq!(winner.gain, exact.2.to_f64().unwrap());

    let (_, report) = crate::models::trees::gradient_boosting::fit::fit_with_report_f64(
        &(0..4)
            .map(|row| Vector64::from_slice(&[row as f64]))
            .collect::<Vec<_>>(),
        &[0.0, 0.0, 2.0, 2.0],
        &[0, 1, 2, 3],
        &spec64(1, 2.0, 0.25, 0.5),
    )
    .unwrap();
    let winner = report.round_winners[0].unwrap();
    let exact = exact_best_columns(&features, &gradients, &ratio(2, 1), &ratio(1, 4), 1).unwrap();
    assert_eq!(winner.feature, exact.0);
    assert_eq!(winner.threshold, exact.1);
    assert_eq!(winner.gain, exact.2.to_f64().unwrap());

    let tiny = 2.0_f32.powi(-80);
    let (_, report) = crate::models::trees::gradient_boosting::fit::fit_with_report_f32(
        &[Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])],
        &[-tiny, tiny],
        &[0, 1],
        &spec32(1, 0.0, 0.0, 0.5),
    )
    .unwrap();
    assert!(report.round_winners[0].is_none());
    let exact = exact_best_columns(
        &[vec![0.0], vec![1.0]],
        &[f64::from(tiny), f64::from(-tiny)],
        &Exact::zero(),
        &Exact::zero(),
        1,
    )
    .unwrap();
    assert_eq!(exact.2, Exact::new(BigInt::one(), BigInt::one() << 160));

    let lambda = f32::from_bits(1);
    let (_, report) = crate::models::trees::gradient_boosting::fit::fit_with_report_f32(
        &[Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])],
        &[-1.0, 1.0],
        &[0, 1],
        &spec32(1, lambda, 0.0, 0.5),
    )
    .unwrap();
    let winner = report.round_winners[0].unwrap();
    let exact = exact_best_columns(
        &[vec![0.0], vec![1.0]],
        &[1.0, -1.0],
        &to_exact(f64::from(lambda)),
        &Exact::zero(),
        1,
    )
    .unwrap();
    assert_eq!(winner.feature, 0);
    assert_eq!(winner.threshold, 0.0);
    assert_eq!(winner.gain, 1.0);
    assert!(exact.2 < Exact::one());
}

fn leaf_index64(tree: &DecisionTree64, row: &Vector64) -> usize {
    let mut index = 0usize;
    loop {
        match &tree.nodes()[index] {
            DecisionTreeNode64::Leaf { .. } => return index,
            DecisionTreeNode64::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                index = if row.as_slice()[*feature_index] <= *threshold {
                    *left
                } else {
                    *right
                };
            }
        }
    }
}

fn leaf_index32(tree: &DecisionTree, row: &Vector) -> usize {
    let mut index = 0usize;
    loop {
        match &tree.nodes()[index] {
            DecisionTreeNode::Leaf { .. } => return index,
            DecisionTreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                index = if row.as_slice()[*feature_index] <= *threshold {
                    *left
                } else {
                    *right
                };
            }
        }
    }
}

#[allow(clippy::needless_range_loop)]
fn exact_follow64(
    model: &GradientBoosting64,
    features: &[Vector64],
    targets: &[f64],
    lambda: &Exact,
    eta: &Exact,
) -> (Vec<Vec<Exact>>, Vec<HashMap<usize, Exact>>) {
    let rows = targets.len();
    let total: Exact = targets.iter().map(|&target| to_exact(target)).sum();
    let f0 = total / Exact::from_integer(BigInt::from(rows));
    let mut scores = vec![f0; rows];
    let mut rounds = Vec::new();
    let mut leaf_maps = Vec::new();
    for tree in model.trees() {
        let mut by_leaf: HashMap<usize, Vec<usize>> = HashMap::new();
        for row in 0..rows {
            by_leaf
                .entry(leaf_index64(tree, &features[row]))
                .or_default()
                .push(row);
        }
        let mut deltas = HashMap::new();
        for (leaf, leaf_rows) in &by_leaf {
            let mut gradient = Exact::zero();
            for &row in leaf_rows {
                gradient += &scores[row] - to_exact(targets[row]);
            }
            let denominator = Exact::from_integer(BigInt::from(leaf_rows.len())) + lambda;
            let delta = eta * (-gradient / denominator);
            deltas.insert(*leaf, delta);
        }
        for row in 0..rows {
            let leaf = leaf_index64(tree, &features[row]);
            scores[row] = &scores[row] + &deltas[&leaf];
        }
        rounds.push(scores.clone());
        leaf_maps.push(deltas);
    }
    (rounds, leaf_maps)
}

#[allow(clippy::needless_range_loop)]
fn exact_follow32(
    model: &GradientBoosting,
    features: &[Vector],
    targets: &[f32],
    lambda: &Exact,
    eta: &Exact,
) -> (Vec<Vec<Exact>>, Vec<HashMap<usize, Exact>>) {
    let rows = targets.len();
    let total: Exact = targets
        .iter()
        .map(|&target| to_exact(f64::from(target)))
        .sum();
    let f0 = total / Exact::from_integer(BigInt::from(rows));
    let mut scores = vec![f0; rows];
    let mut rounds = Vec::new();
    let mut leaf_maps = Vec::new();
    for tree in model.trees() {
        let mut by_leaf: HashMap<usize, Vec<usize>> = HashMap::new();
        for row in 0..rows {
            by_leaf
                .entry(leaf_index32(tree, &features[row]))
                .or_default()
                .push(row);
        }
        let mut deltas = HashMap::new();
        for (leaf, leaf_rows) in &by_leaf {
            let mut gradient = Exact::zero();
            for &row in leaf_rows {
                gradient += &scores[row] - to_exact(f64::from(targets[row]));
            }
            let denominator = Exact::from_integer(BigInt::from(leaf_rows.len())) + lambda;
            let delta = eta * (-gradient / denominator);
            deltas.insert(*leaf, delta);
        }
        for row in 0..rows {
            let leaf = leaf_index32(tree, &features[row]);
            scores[row] = &scores[row] + &deltas[&leaf];
        }
        rounds.push(scores.clone());
        leaf_maps.push(deltas);
    }
    (rounds, leaf_maps)
}

fn to_exact_scalar<T: Scalar>(value: T) -> Exact {
    Exact::from_float(value.to_f64()).expect("finite scalar")
}

struct ExactCandidate<T> {
    feature: usize,
    threshold: T,
    boundary: usize,
    left_count: usize,
    right_count: usize,
    left_rows: Vec<usize>,
    right_rows: Vec<usize>,
    gain: Exact,
}

#[allow(clippy::needless_range_loop, clippy::type_complexity)]
fn exact_node_candidates<T: Scalar>(
    trace: &NodeTrace<T>,
    features: &[Vec<T>],
    dimension: usize,
    lambda: T,
    gamma: T,
    min_samples_leaf: usize,
) -> (Vec<ExactCandidate<T>>, Option<(usize, T, Exact)>) {
    let rows = trace.rows.len();
    let parent: Exact = trace
        .gradients
        .iter()
        .map(|&gradient| to_exact_scalar(gradient))
        .sum();
    let lambda = to_exact_scalar(lambda);
    let gamma = to_exact_scalar(gamma);
    let mut candidates = Vec::new();

    for feature in 0..dimension {
        let mut order: Vec<usize> = (0..rows).collect();
        order.sort_by(|&left, &right| {
            features[trace.rows[left]][feature]
                .partial_cmp(&features[trace.rows[right]][feature])
                .unwrap_or(Ordering::Equal)
                .then_with(|| trace.rows[left].cmp(&trace.rows[right]))
        });

        let mut prefix = vec![Exact::zero(); rows + 1];
        for index in 0..rows {
            prefix[index + 1] =
                prefix[index].clone() + to_exact_scalar(trace.gradients[order[index]]);
        }
        let mut suffix = vec![Exact::zero(); rows + 1];
        for index in (0..rows).rev() {
            suffix[index] =
                suffix[index + 1].clone() + to_exact_scalar(trace.gradients[order[index]]);
        }

        for boundary in 1..rows {
            let left_value = features[trace.rows[order[boundary - 1]]][feature];
            let right_value = features[trace.rows[order[boundary]]][feature];
            if left_value >= right_value {
                continue;
            }
            if boundary < min_samples_leaf || rows - boundary < min_samples_leaf {
                continue;
            }
            let gain = exact_gain(
                prefix[boundary].clone(),
                suffix[boundary].clone(),
                parent.clone(),
                boundary,
                rows - boundary,
                rows,
                &lambda,
                &gamma,
            );
            let left_rows = order[..boundary]
                .iter()
                .map(|&index| trace.rows[index])
                .collect();
            let right_rows = order[boundary..]
                .iter()
                .map(|&index| trace.rows[index])
                .collect();
            candidates.push(ExactCandidate {
                feature,
                threshold: left_value,
                boundary,
                left_count: boundary,
                right_count: rows - boundary,
                left_rows,
                right_rows,
                gain,
            });
        }
    }

    let mut best: Option<(usize, T, Exact)> = None;
    for candidate in &candidates {
        if candidate.gain > Exact::zero()
            && best
                .as_ref()
                .is_none_or(|current| candidate.gain > current.2)
        {
            best = Some((
                candidate.feature,
                candidate.threshold,
                candidate.gain.clone(),
            ));
        }
    }
    (candidates, best)
}

#[derive(Debug, Default)]
struct TraceAudit {
    nodes: usize,
    candidates: usize,
    nonroot_candidates: usize,
    later_round_candidates: usize,
    sign_mismatches: usize,
    tie_flips: usize,
    winner_diffs: usize,
    max_gain_diff: f64,
    rounds: BTreeSet<usize>,
}

#[allow(clippy::too_many_arguments)]
fn audit_trace<T: Scalar>(
    label: &str,
    profile: &str,
    traces: &[NodeTrace<T>],
    features: &[Vec<T>],
    dimension: usize,
    lambda: T,
    gamma: T,
    min_samples_leaf: usize,
) -> TraceAudit {
    let mut audit = TraceAudit::default();
    for trace in traces {
        audit.nodes += 1;
        audit.rounds.insert(trace.round);
        let (exact, exact_winner) =
            exact_node_candidates(trace, features, dimension, lambda, gamma, min_samples_leaf);
        assert_eq!(
            trace.candidates.len(),
            exact.len(),
            "{label} {profile} node {} candidate trace coverage",
            trace.node
        );
        for (native, independent) in trace.candidates.iter().zip(exact.iter()) {
            assert_eq!(
                native.feature, independent.feature,
                "{label} {profile} node {} feature identity",
                trace.node
            );
            assert_eq!(
                native.threshold, independent.threshold,
                "{label} {profile} node {} threshold identity",
                trace.node
            );
            assert_eq!(
                native.boundary, independent.boundary,
                "{label} {profile} node {} boundary identity",
                trace.node
            );
            assert_eq!(native.left_count, independent.left_count);
            assert_eq!(native.right_count, independent.right_count);
            let mut native_left = native.left_rows.clone();
            native_left.sort_unstable();
            let mut exact_left = independent.left_rows.clone();
            exact_left.sort_unstable();
            assert_eq!(
                native_left, exact_left,
                "{label} {profile} node {} left-row membership",
                trace.node
            );
            let mut native_right = native.right_rows.clone();
            native_right.sort_unstable();
            let mut exact_right = independent.right_rows.clone();
            exact_right.sort_unstable();
            assert_eq!(
                native_right, exact_right,
                "{label} {profile} node {} right-row membership",
                trace.node
            );

            audit.candidates += 1;
            if trace.node != 0 {
                audit.nonroot_candidates += 1;
            }
            if trace.round > 1 {
                audit.later_round_candidates += 1;
            }
            let native_positive = native.gain > T::zero();
            let exact_positive = independent.gain > Exact::zero();
            if native_positive != exact_positive {
                audit.sign_mismatches += 1;
            }
            let native_exact = to_exact_scalar(native.gain);
            let gain_diff = (native_exact - &independent.gain)
                .abs()
                .to_f64()
                .expect("finite exact gain difference");
            audit.max_gain_diff = audit.max_gain_diff.max(gain_diff);
        }

        match (trace.winner, exact_winner.as_ref()) {
            (
                Some((native_feature, native_threshold, _)),
                Some((exact_feature, exact_threshold, _)),
            ) => {
                if native_feature != *exact_feature || native_threshold != *exact_threshold {
                    audit.winner_diffs += 1;
                    let native_winner_gain = trace
                        .candidates
                        .iter()
                        .find(|candidate| {
                            candidate.feature == native_feature
                                && candidate.threshold == native_threshold
                        })
                        .map(|candidate| candidate.gain);
                    let exact_winner_native_gain = trace
                        .candidates
                        .iter()
                        .find(|candidate| {
                            candidate.feature == *exact_feature
                                && candidate.threshold == *exact_threshold
                        })
                        .map(|candidate| candidate.gain);
                    if native_winner_gain == exact_winner_native_gain {
                        audit.tie_flips += 1;
                    }
                }
            }
            (None, None) => {}
            _ => audit.winner_diffs += 1,
        }
    }
    println!(
        "{label} {profile}: nodes={} rounds={:?} candidates={} nonroot={} later={} sign_mismatch={} tie_flip={} winner_diff={} max_gain_diff={:.3e}",
        audit.nodes,
        audit.rounds,
        audit.candidates,
        audit.nonroot_candidates,
        audit.later_round_candidates,
        audit.sign_mismatches,
        audit.tie_flips,
        audit.winner_diffs,
        audit.max_gain_diff,
    );
    audit
}

struct Fixture64 {
    label: &'static str,
    features: Vec<Vector64>,
    targets: Vec<f64>,
    spec: GradientBoostingSpec64,
}

struct Fixture32 {
    label: &'static str,
    features: Vec<Vector>,
    targets: Vec<f32>,
    spec: GradientBoostingSpec32,
}

fn spec64_full(
    rounds: usize,
    depth: usize,
    leaves: usize,
    min_samples_leaf: usize,
    lambda: f64,
    gamma: f64,
    eta: f64,
) -> GradientBoostingSpec64 {
    let mut spec =
        GradientBoostingSpec64::new(rounds, depth, leaves, min_samples_leaf, lambda, gamma, eta);
    spec.limits.max_work = 1 << 30;
    spec
}

fn spec32_full(
    rounds: usize,
    depth: usize,
    leaves: usize,
    min_samples_leaf: usize,
    lambda: f32,
    gamma: f32,
    eta: f32,
) -> GradientBoostingSpec32 {
    let mut spec =
        GradientBoostingSpec32::new(rounds, depth, leaves, min_samples_leaf, lambda, gamma, eta);
    spec.limits.max_work = 1 << 30;
    spec
}

fn multi_round_fixtures64() -> Vec<Fixture64> {
    vec![
        Fixture64 {
            label: "E2-depth2",
            features: (0..8)
                .map(|row| Vector64::from_slice(&[row as f64, ((row * 3) % 8) as f64]))
                .collect(),
            targets: vec![0.0, 1.0, 0.0, 2.0, 1.0, 3.0, 2.0, 4.0],
            spec: spec64_full(3, 2, 4, 1, 1.0, 0.25, 0.5),
        },
        Fixture64 {
            label: "E3-depth3",
            features: (0..8)
                .map(|row| {
                    Vector64::from_slice(&[
                        row as f64,
                        ((row * 3) % 8) as f64,
                        ((row * 5) % 8) as f64,
                    ])
                })
                .collect(),
            targets: vec![0.0, 1.0, 0.0, 2.0, 1.0, 3.0, 2.0, 4.0],
            spec: spec64_full(3, 3, 6, 1, 0.5, 0.1, 0.75),
        },
        Fixture64 {
            label: "E4-depth2",
            features: (0..10)
                .map(|row| Vector64::from_slice(&[row as f64, ((row * 7) % 10) as f64]))
                .collect(),
            targets: vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
            spec: spec64_full(4, 2, 4, 1, 2.0, 0.0, 1.0),
        },
    ]
}

fn multi_round_fixtures32() -> Vec<Fixture32> {
    vec![
        Fixture32 {
            label: "E2-depth2",
            features: (0..8)
                .map(|row| Vector::from_slice(&[row as f32, ((row * 3) % 8) as f32]))
                .collect(),
            targets: vec![0.0, 1.0, 0.0, 2.0, 1.0, 3.0, 2.0, 4.0],
            spec: spec32_full(3, 2, 4, 1, 1.0, 0.25, 0.5),
        },
        Fixture32 {
            label: "E3-depth3",
            features: (0..8)
                .map(|row| {
                    Vector::from_slice(&[
                        row as f32,
                        ((row * 3) % 8) as f32,
                        ((row * 5) % 8) as f32,
                    ])
                })
                .collect(),
            targets: vec![0.0, 1.0, 0.0, 2.0, 1.0, 3.0, 2.0, 4.0],
            spec: spec32_full(3, 3, 6, 1, 0.5, 0.1, 0.75),
        },
        Fixture32 {
            label: "E4-depth2",
            features: (0..10)
                .map(|row| Vector::from_slice(&[row as f32, ((row * 7) % 10) as f32]))
                .collect(),
            targets: vec![0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0],
            spec: spec32_full(4, 2, 4, 1, 2.0, 0.0, 1.0),
        },
    ]
}

fn tolerance(epsilon: f64, rounds: usize, depth: usize, scale: f64) -> f64 {
    let operations = (rounds as f64) * (depth as f64 + 3.0) * 8.0;
    operations * epsilon * scale.max(1.0)
}

fn assert_exact_or_tolerance64(actual: f64, exact: &Exact, tolerance: f64, context: &str) {
    if let Some(value) = exact.to_f64() {
        if Exact::from_float(value).as_ref() == Some(exact) {
            // The exact rational reference has no signed zero; both zeros are
            // the same exact value even though the native leaf keeps its sign.
            if actual == 0.0 && value == 0.0 {
                return;
            }
            assert_eq!(actual.to_bits(), value.to_bits(), "{context}");
            return;
        }
    }
    let value = exact.to_f64().expect("finite exact value");
    assert!(
        (actual - value).abs() <= tolerance,
        "{context}: |{actual} - {value}| > {tolerance}"
    );
}

fn assert_exact_or_tolerance32(actual: f32, exact: &Exact, tolerance: f64, context: &str) {
    if let Some(value) = exact.to_f32() {
        if Exact::from_float(f64::from(value)).as_ref() == Some(exact) {
            if actual == 0.0 && value == 0.0 {
                return;
            }
            assert_eq!(actual.to_bits(), value.to_bits(), "{context}");
            return;
        }
    }
    let value = exact.to_f64().expect("finite exact value");
    assert!(
        (f64::from(actual) - value).abs() <= tolerance,
        "{context}: |{} - {value}| > {tolerance}",
        f64::from(actual)
    );
}

fn assert_end_to_end64(fixture: &Fixture64) {
    let eligible: Vec<usize> = (0..fixture.features.len()).collect();
    let model = fit_f64(
        &fixture.features,
        &fixture.targets,
        &eligible,
        &fixture.spec,
    )
    .unwrap();
    let (rounds, leaf_maps) = exact_follow64(
        &model,
        &fixture.features,
        &fixture.targets,
        &to_exact_scalar(fixture.spec.lambda),
        &to_exact_scalar(fixture.spec.learning_rate),
    );
    let scale = fixture
        .targets
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let tolerance = tolerance(
        f64::EPSILON,
        fixture.spec.rounds,
        fixture.spec.max_depth,
        scale,
    );
    for (round, exact_round) in rounds.iter().enumerate() {
        for (row, exact_value) in exact_round.iter().enumerate() {
            let mut production = model.initial_score();
            for tree in &model.trees()[..=round] {
                production += tree.predict(&fixture.features[row]).unwrap();
            }
            assert_exact_or_tolerance64(
                production,
                exact_value,
                tolerance,
                &format!("{} A round {} row {}", fixture.label, round + 1, row),
            );
        }
        for (index, node) in model.trees()[round].nodes().iter().enumerate() {
            if let DecisionTreeNode64::Leaf { value } = node {
                assert_exact_or_tolerance64(
                    *value,
                    &leaf_maps[round][&index],
                    tolerance,
                    &format!("{} A round {} leaf {}", fixture.label, round + 1, index),
                );
            }
        }
    }
}

fn assert_end_to_end32(fixture: &Fixture32) {
    let eligible: Vec<usize> = (0..fixture.features.len()).collect();
    let model = fit_f32(
        &fixture.features,
        &fixture.targets,
        &eligible,
        &fixture.spec,
    )
    .unwrap();
    let (rounds, leaf_maps) = exact_follow32(
        &model,
        &fixture.features,
        &fixture.targets,
        &to_exact_scalar(fixture.spec.lambda),
        &to_exact_scalar(fixture.spec.learning_rate),
    );
    let scale = fixture
        .targets
        .iter()
        .map(|value| f64::from(value.abs()))
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let tolerance = tolerance(
        f64::from(f32::EPSILON),
        fixture.spec.rounds,
        fixture.spec.max_depth,
        scale,
    );
    for (round, exact_round) in rounds.iter().enumerate() {
        for (row, exact_value) in exact_round.iter().enumerate() {
            let mut production = model.initial_score();
            for tree in &model.trees()[..=round] {
                production += tree.predict(&fixture.features[row]).unwrap();
            }
            assert_exact_or_tolerance32(
                production,
                exact_value,
                tolerance,
                &format!("{} C round {} row {}", fixture.label, round + 1, row),
            );
        }
        for (index, node) in model.trees()[round].nodes().iter().enumerate() {
            if let DecisionTreeNode::Leaf { value } = node {
                assert_exact_or_tolerance32(
                    *value,
                    &leaf_maps[round][&index],
                    tolerance,
                    &format!("{} C round {} leaf {}", fixture.label, round + 1, index),
                );
            }
        }
    }
}

#[test]
fn trace_audit_covers_production_candidates_across_rounds_a() {
    for fixture in multi_round_fixtures64() {
        let eligible: Vec<usize> = (0..fixture.features.len()).collect();
        let (model, report, traces) = fit_with_trace_f64(
            &fixture.features,
            &fixture.targets,
            &eligible,
            &fixture.spec,
        )
        .unwrap();
        let features: Vec<Vec<f64>> = fixture
            .features
            .iter()
            .map(|row| row.as_slice().to_vec())
            .collect();
        let dimension = fixture.features[0].len();
        let audit = audit_trace(
            fixture.label,
            "A",
            &traces,
            &features,
            dimension,
            fixture.spec.lambda,
            fixture.spec.gamma,
            fixture.spec.min_samples_leaf,
        );
        assert_eq!(audit.rounds.len(), fixture.spec.rounds);
        assert!(audit.rounds.contains(&1));
        assert!(audit.rounds.contains(&fixture.spec.rounds));
        assert!(
            audit.later_round_candidates > 0,
            "{} lacks later-round candidates",
            fixture.label
        );
        if fixture.spec.max_depth >= 2 {
            assert!(
                audit.nonroot_candidates > 0,
                "{} lacks non-root candidates",
                fixture.label
            );
        }
        assert!(audit.nodes <= report.nodes);
        assert_eq!(report.rounds, fixture.spec.rounds);
        assert_eq!(audit.sign_mismatches, 0, "{} sign mismatch", fixture.label);
        assert_eq!(audit.tie_flips, 0, "{} tie flip", fixture.label);
        assert_eq!(audit.winner_diffs, 0, "{} winner difference", fixture.label);
        assert_eq!(model.rounds(), fixture.spec.rounds);
    }
}

#[test]
fn trace_audit_covers_production_candidates_across_rounds_c() {
    for fixture in multi_round_fixtures32() {
        let eligible: Vec<usize> = (0..fixture.features.len()).collect();
        let (model, report, traces) = fit_with_trace_f32(
            &fixture.features,
            &fixture.targets,
            &eligible,
            &fixture.spec,
        )
        .unwrap();
        let features: Vec<Vec<f32>> = fixture
            .features
            .iter()
            .map(|row| row.as_slice().to_vec())
            .collect();
        let dimension = fixture.features[0].len();
        let audit = audit_trace(
            fixture.label,
            "C",
            &traces,
            &features,
            dimension,
            fixture.spec.lambda,
            fixture.spec.gamma,
            fixture.spec.min_samples_leaf,
        );
        assert_eq!(audit.rounds.len(), fixture.spec.rounds);
        assert!(audit.rounds.contains(&1));
        assert!(audit.rounds.contains(&fixture.spec.rounds));
        assert!(
            audit.later_round_candidates > 0,
            "{} lacks later-round candidates",
            fixture.label
        );
        if fixture.spec.max_depth >= 2 {
            assert!(
                audit.nonroot_candidates > 0,
                "{} lacks non-root candidates",
                fixture.label
            );
        }
        assert!(audit.nodes <= report.nodes);
        assert_eq!(report.rounds, fixture.spec.rounds);
        assert_eq!(audit.sign_mismatches, 0, "{} sign mismatch", fixture.label);
        assert_eq!(audit.tie_flips, 0, "{} tie flip", fixture.label);
        assert_eq!(audit.winner_diffs, 0, "{} winner difference", fixture.label);
        assert_eq!(model.rounds(), fixture.spec.rounds);
    }
}

#[test]
fn trace_audit_reports_underflow_and_least_subnormal_discrepancies() {
    let tiny = 2.0_f32.powi(-80);
    let features = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])];
    let matrix: Vec<Vec<f32>> = features.iter().map(|row| row.as_slice().to_vec()).collect();
    let targets = [-tiny, tiny];
    let spec = spec32(1, 0.0, 0.0, 0.5);
    let (_, _, traces) = fit_with_trace_f32(&features, &targets, &[0, 1], &spec).unwrap();
    let audit = audit_trace(
        "gain-underflow-2^-160",
        "C",
        &traces,
        &matrix,
        1,
        spec.lambda,
        spec.gamma,
        spec.min_samples_leaf,
    );
    assert_eq!(audit.sign_mismatches, 1);
    assert_eq!(audit.winner_diffs, 1);

    let lambda = f32::from_bits(1);
    let targets = [-1.0_f32, 1.0];
    let spec = spec32(1, lambda, 0.0, 0.5);
    let (_, _, traces) = fit_with_trace_f32(&features, &targets, &[0, 1], &spec).unwrap();
    let audit = audit_trace(
        "least-subnormal-lambda",
        "C",
        &traces,
        &matrix,
        1,
        spec.lambda,
        spec.gamma,
        spec.min_samples_leaf,
    );
    assert_eq!(audit.sign_mismatches, 0);
    assert_eq!(audit.winner_diffs, 0);
    assert!(audit.max_gain_diff > 0.0);
}

#[test]
fn end_to_end_exact_reference_matches_three_round_a_and_c() {
    let fixtures64 = multi_round_fixtures64();
    assert_end_to_end64(&fixtures64[0]);
    let fixtures32 = multi_round_fixtures32();
    assert_end_to_end32(&fixtures32[0]);
}

#[test]
fn end_to_end_exact_reference_matches_varied_multi_round_a_and_c() {
    let fixtures64 = multi_round_fixtures64();
    for fixture in &fixtures64[1..] {
        assert_end_to_end64(fixture);
    }
    let fixtures32 = multi_round_fixtures32();
    for fixture in &fixtures32[1..] {
        assert_end_to_end32(fixture);
    }
}
