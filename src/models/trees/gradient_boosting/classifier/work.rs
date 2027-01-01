//! Binary-classification scheduled work accounting, eligibility and ledger.
//!
//! Work units are deterministic scheduled logical currency; they are not
//! measured time, hardware instructions or allocator observations. Every
//! conversion, multiplication and addition is checked. Only the approved
//! `n.saturating_sub(1)` candidate-count factor is saturating.

use super::super::shared::ledger::{LedgerCore, LedgerFailure};
use super::super::work::ceil_log2;
use super::error::GradientBoostingClassifierError;

/// Fixed scheduler weight for one profile-local `exp` call.
// Future consumer: IP-11 derivative/initialization accounting; remove or reference when wired.
#[allow(dead_code)]
pub(crate) const EXP_WEIGHT: u64 = 8;
/// Fixed scheduler weight for one profile-local `ln_1p` call.
// Future consumer: IP-11 initialization accounting; remove or reference when wired.
#[allow(dead_code)]
pub(crate) const LOG1P_WEIGHT: u64 = 8;
/// Per selected row per round derivative charge.
// Future consumer: IP-11 round derivative debit; reassess at first wiring.
#[allow(dead_code)]
pub(crate) const DERIVATIVE_ROW_CHARGE: u64 = 16;
/// Initialization charge (count/ratio/envelope checks plus one `ln_1p`).
// Future consumer: IP-11 static initialization charge; reassess at first wiring.
#[allow(dead_code)]
pub(crate) const INIT_CHARGE: u64 = 12;
/// Per eligible boundary candidate charge.
// Future consumer: IP-10 candidate search reserve; reassess at first wiring.
#[allow(dead_code)]
pub(crate) const CANDIDATE_CHARGE: u64 = 24;
/// Per searchable-node parent/cache/queue overhead.
// Future consumer: IP-10 node search reserve; reassess at first wiring.
#[allow(dead_code)]
pub(crate) const NODE_OVERHEAD: u64 = 16;

/// Checked `usize -> u64` conversion with an enclosing overflow phase.
pub(crate) fn checked_u64_from_usize(
    n: usize,
    phase: &'static str,
) -> Result<u64, GradientBoostingClassifierError> {
    u64::try_from(n).map_err(|_| GradientBoostingClassifierError::NumericOverflow { phase })
}

/// Checked stable merge-sort bound `u(n) * ceil_log2(n.max(2))`.
// Future consumer: IP-10 search reserve; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn checked_sort_charge(
    n: usize,
    phase: &'static str,
) -> Result<u64, GradientBoostingClassifierError> {
    let u = checked_u64_from_usize(n, phase)?;
    let levels = ceil_log2(n.max(2));
    u.checked_mul(levels)
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })
}

/// Checked admission-heapsort bound `2*u*ceil_log2(n.max(2)) + 2*u`.
pub(crate) fn checked_admission_sort_charge(
    n: usize,
    phase: &'static str,
) -> Result<u64, GradientBoostingClassifierError> {
    let u = checked_u64_from_usize(n, phase)?;
    let levels = ceil_log2(n.max(2));
    let two_u = u
        .checked_mul(2)
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })?;
    two_u
        .checked_mul(levels)
        .and_then(|product| product.checked_add(two_u))
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })
}

/// Checked winning-partition charge `3*u(n)`.
// Future consumer: IP-10 partition debit; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn checked_partition_charge(n: usize) -> Result<u64, GradientBoostingClassifierError> {
    let phase = "partition charge";
    let u = checked_u64_from_usize(n, phase)?;
    u.checked_mul(3)
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })
}

/// Checked flatten/topology charge `2*u(nodes)`.
// Future consumer: IP-10 flatten debit; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn checked_flatten_charge(nodes: usize) -> Result<u64, GradientBoostingClassifierError> {
    let phase = "flatten charge";
    let u = checked_u64_from_usize(nodes, phase)?;
    u.checked_mul(2)
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })
}

/// Checked static admission/validation/initialization charge.
// Future consumer: IP-11 static debit; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn static_charge_class(
    n: usize,
    d: usize,
) -> Result<u64, GradientBoostingClassifierError> {
    let phase = "static work charge";
    let n_u = checked_u64_from_usize(n, phase)?;
    let d_u = checked_u64_from_usize(d, phase)?;

    let two_n = n_u
        .checked_mul(2)
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })?;
    let feature_term = d_u
        .checked_add(1)
        .and_then(|width_plus_one| n_u.checked_mul(width_plus_one))
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })?;
    let admission = checked_admission_sort_charge(n, phase)?;
    let two_n_margin = n_u
        .checked_mul(2)
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })?;

    two_n
        .checked_add(feature_term)
        .and_then(|sum| sum.checked_add(admission))
        .and_then(|sum| sum.checked_add(two_n_margin))
        .and_then(|sum| sum.checked_add(INIT_CHARGE))
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })
}

/// Checked per-round derivative charge `DERIVATIVE_ROW_CHARGE * u(n)`.
// Future consumer: IP-11 derivative debit; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn derivative_charge(n: usize) -> Result<u64, GradientBoostingClassifierError> {
    let phase = "derivative charge";
    let u = checked_u64_from_usize(n, phase)?;
    u.checked_mul(DERIVATIVE_ROW_CHARGE)
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })
}

/// Checked per-node search reserve.
// Future consumer: IP-10 search debit; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn search_reserve_class(
    d: usize,
    n: usize,
) -> Result<u64, GradientBoostingClassifierError> {
    let phase = "search reserve";
    let d_u = checked_u64_from_usize(d, phase)?;
    let n_u = checked_u64_from_usize(n, phase)?;

    let sort = checked_sort_charge(n, phase)?;
    let per_feature = n_u
        .checked_add(sort)
        .and_then(|sum| sum.checked_add(n_u.checked_mul(4)?))
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })?;
    let feature_term = d_u
        .checked_mul(per_feature)
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })?;
    let candidates = n.saturating_sub(1);
    let candidate_count = checked_u64_from_usize(candidates, phase)?;
    let candidate_term = d_u
        .checked_mul(candidate_count)
        .and_then(|value| value.checked_mul(CANDIDATE_CHARGE))
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })?;
    let two_n = n_u
        .checked_mul(2)
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })?;

    feature_term
        .checked_add(two_n)
        .and_then(|sum| sum.checked_add(NODE_OVERHEAD))
        .and_then(|sum| sum.checked_add(candidate_term))
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })
}

/// Checked leaf-finalization charge `2*u(n) + 4`.
// Future consumer: IP-10 leaf debit; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn leaf_charge_class(n: usize) -> Result<u64, GradientBoostingClassifierError> {
    let phase = "leaf charge";
    let u = checked_u64_from_usize(n, phase)?;
    u.checked_mul(2)
        .and_then(|two_n| two_n.checked_add(4))
        .ok_or(GradientBoostingClassifierError::NumericOverflow { phase })
}

/// Checked score-update charge `u(n)`.
///
/// The `usize -> u64` conversion is infallible on the supported 32-bit and
/// 64-bit targets; the fallible form preserves typed overflow handling if a
/// wider `usize` target is ever introduced.
// Future consumer: IP-11 score debit; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn score_charge(n: usize) -> Result<u64, GradientBoostingClassifierError> {
    checked_u64_from_usize(n, "score charge")
}

/// Overflow-safe searchability predicate using no `2 * min_samples_leaf`.
// Future consumer: IP-10 node search; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn can_search(
    depth: usize,
    leaf_count: usize,
    count: usize,
    max_depth: usize,
    max_leaves: usize,
    min_samples_leaf: usize,
) -> bool {
    depth < max_depth
        && leaf_count < max_leaves
        && count >= min_samples_leaf
        && count - min_samples_leaf >= min_samples_leaf
}

/// Structural candidate eligibility for a boundary's child row counts.
// Future consumer: IP-10 candidate eligibility; reassess at first wiring.
#[allow(dead_code)]
pub(crate) fn candidate_eligible(
    left_count: usize,
    right_count: usize,
    min_samples_leaf: usize,
) -> bool {
    left_count >= min_samples_leaf && right_count >= min_samples_leaf
}

/// One recorded debit attempt in cfg(test) builds.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkDebitRecord {
    pub(crate) phase: &'static str,
    pub(crate) amount: u64,
    pub(crate) required: u64,
    pub(crate) remaining: u64,
    pub(crate) failed: bool,
}

/// Classifier scheduled work ledger mapping neutral failures to classifier
/// error identities.
// Future consumer: IP-10/IP-11 tree construction and fit orchestration; reassess at first wiring.
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct ClassifierWorkLedger {
    core: LedgerCore,
    #[cfg(test)]
    trace: Vec<WorkDebitRecord>,
}

impl ClassifierWorkLedger {
    #[allow(dead_code)]
    pub(crate) fn new(budget: u64) -> Self {
        Self {
            core: LedgerCore::new(budget),
            #[cfg(test)]
            trace: Vec::new(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn debit(
        &mut self,
        amount: u64,
        phase: &'static str,
    ) -> Result<(), GradientBoostingClassifierError> {
        let result = match self.core.try_debit(amount) {
            Ok(_) => Ok(()),
            Err(LedgerFailure::Overflow) => Err(GradientBoostingClassifierError::NumericOverflow {
                phase: "work debit",
            }),
            Err(LedgerFailure::Exceeded { remaining }) => {
                Err(GradientBoostingClassifierError::WorkBudgetExceeded {
                    phase,
                    required: amount,
                    remaining,
                })
            }
        };
        #[cfg(test)]
        {
            let remaining = self.core.budget() - self.core.charged();
            self.trace.push(WorkDebitRecord {
                phase,
                amount,
                required: amount,
                remaining,
                failed: result.is_err(),
            });
        }
        result
    }

    #[allow(dead_code)]
    pub(crate) fn add_row_visits(&mut self, rows: usize) {
        self.core.add_row_visits(rows);
    }

    #[allow(dead_code)]
    pub(crate) fn charged(&self) -> u64 {
        self.core.charged()
    }

    #[allow(dead_code)]
    pub(crate) fn budget(&self) -> u64 {
        self.core.budget()
    }

    #[allow(dead_code)]
    pub(crate) fn row_visits(&self) -> u64 {
        self.core.row_visits()
    }

    /// Drains the deterministic per-ledger cfg(test) debit trace.
    #[cfg(test)]
    pub(crate) fn take_debit_trace(&mut self) -> Vec<WorkDebitRecord> {
        std::mem::take(&mut self.trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn err_phase(result: Result<u64, GradientBoostingClassifierError>) -> &'static str {
        match result {
            Err(GradientBoostingClassifierError::NumericOverflow { phase }) => phase,
            other => panic!("expected NumericOverflow, got {other:?}"),
        }
    }

    #[test]
    fn constants_match_the_approved_weights() {
        assert_eq!(EXP_WEIGHT, 8);
        assert_eq!(LOG1P_WEIGHT, 8);
        assert_eq!(DERIVATIVE_ROW_CHARGE, 16);
        assert_eq!(INIT_CHARGE, 12);
        assert_eq!(CANDIDATE_CHARGE, 24);
        assert_eq!(NODE_OVERHEAD, 16);
        assert_eq!(DERIVATIVE_ROW_CHARGE, EXP_WEIGHT + 8);
        assert_eq!(INIT_CHARGE, 4 + LOG1P_WEIGHT);
    }

    #[test]
    fn worked_charge_controls_match_independent_integer_derivation() {
        // n = 4, d = 2: independently derived literal expectations.
        assert_eq!(checked_sort_charge(4, "search reserve"), Ok(8));
        assert_eq!(
            checked_admission_sort_charge(4, "static work charge"),
            Ok(24)
        );
        assert_eq!(static_charge_class(4, 2), Ok(64));
        assert_eq!(derivative_charge(4), Ok(64));
        assert_eq!(search_reserve_class(2, 4), Ok(224));
        assert_eq!(checked_partition_charge(4), Ok(12));
        assert_eq!(leaf_charge_class(4), Ok(12));
        assert_eq!(checked_flatten_charge(4), Ok(8));
        assert_eq!(score_charge(4), Ok(4));

        // n = 0, 1, 2 and d = 1/2 literal controls.
        assert_eq!(checked_sort_charge(0, "search reserve"), Ok(0));
        assert_eq!(
            checked_admission_sort_charge(0, "static work charge"),
            Ok(0)
        );
        assert_eq!(static_charge_class(0, 2), Ok(12));
        assert_eq!(derivative_charge(0), Ok(0));
        assert_eq!(search_reserve_class(2, 0), Ok(16));
        assert_eq!(checked_partition_charge(0), Ok(0));
        assert_eq!(leaf_charge_class(0), Ok(4));
        assert_eq!(checked_flatten_charge(0), Ok(0));
        assert_eq!(score_charge(0), Ok(0));

        assert_eq!(checked_sort_charge(1, "search reserve"), Ok(1));
        assert_eq!(
            checked_admission_sort_charge(1, "static work charge"),
            Ok(4)
        );
        assert_eq!(static_charge_class(1, 1), Ok(22));
        assert_eq!(derivative_charge(1), Ok(16));
        assert_eq!(search_reserve_class(1, 1), Ok(24));
        assert_eq!(checked_partition_charge(1), Ok(3));
        assert_eq!(leaf_charge_class(1), Ok(6));
        assert_eq!(checked_flatten_charge(1), Ok(2));
        assert_eq!(score_charge(1), Ok(1));

        assert_eq!(checked_sort_charge(2, "search reserve"), Ok(2));
        assert_eq!(
            checked_admission_sort_charge(2, "static work charge"),
            Ok(8)
        );
        assert_eq!(static_charge_class(2, 1), Ok(32));
        assert_eq!(derivative_charge(2), Ok(32));
        assert_eq!(search_reserve_class(1, 2), Ok(56));
        assert_eq!(checked_partition_charge(2), Ok(6));
        assert_eq!(leaf_charge_class(2), Ok(8));
        assert_eq!(checked_flatten_charge(2), Ok(4));
        assert_eq!(score_charge(2), Ok(2));
    }

    #[test]
    fn powers_of_two_and_immediate_successors_match_literals() {
        assert_eq!(checked_sort_charge(4, "search reserve"), Ok(8));
        assert_eq!(checked_sort_charge(5, "search reserve"), Ok(15));
        assert_eq!(checked_sort_charge(8, "search reserve"), Ok(24));
        assert_eq!(checked_sort_charge(9, "search reserve"), Ok(36));
        assert_eq!(
            checked_admission_sort_charge(5, "static work charge"),
            Ok(40)
        );
        assert_eq!(
            checked_admission_sort_charge(8, "static work charge"),
            Ok(64)
        );
        assert_eq!(
            checked_admission_sort_charge(9, "static work charge"),
            Ok(90)
        );
        assert_eq!(static_charge_class(5, 3), Ok(92));
        assert_eq!(static_charge_class(8, 4), Ok(148));
        assert_eq!(search_reserve_class(3, 5), Ok(434));
        assert_eq!(search_reserve_class(4, 8), Ok(960));
    }

    #[test]
    fn maximum_feature_dimension_controls_match_literals() {
        assert_eq!(static_charge_class(4, 512), Ok(2104));
        assert_eq!(search_reserve_class(512, 4), Ok(51_224));
        assert_eq!(static_charge_class(4, 512), Ok(2104));
    }

    #[test]
    fn conversion_and_arithmetic_overflow_boundaries_are_typed() {
        assert_eq!(score_charge(usize::MAX), Ok(usize::MAX as u64));
        assert_eq!(
            checked_u64_from_usize(usize::MAX, "static work charge"),
            Ok(usize::MAX as u64)
        );

        #[cfg(target_pointer_width = "64")]
        {
            // usize -> u64 conversion overflow is unreachable on 64-bit.
            assert_eq!(
                err_phase(checked_sort_charge(usize::MAX, "search reserve")),
                "search reserve"
            );
            assert_eq!(
                err_phase(checked_admission_sort_charge(
                    usize::MAX,
                    "static work charge"
                )),
                "static work charge"
            );
            assert_eq!(
                err_phase(checked_partition_charge(usize::MAX)),
                "partition charge"
            );
            assert_eq!(
                err_phase(checked_flatten_charge(usize::MAX)),
                "flatten charge"
            );
            assert_eq!(
                err_phase(derivative_charge(usize::MAX)),
                "derivative charge"
            );
            assert_eq!(err_phase(leaf_charge_class(usize::MAX)), "leaf charge");

            // Intermediate multiplication overflow despite representable inputs.
            assert_eq!(
                err_phase(static_charge_class(1 << 40, 1 << 40)),
                "static work charge"
            );
            assert_eq!(
                err_phase(static_charge_class(4, usize::MAX)),
                "static work charge"
            );
            assert_eq!(
                err_phase(search_reserve_class(1 << 62, 4)),
                "search reserve"
            );
            // Feature term fits but the candidate term overflows.
            let d = u64::MAX / 50;
            assert!((28 * d) < u64::MAX);
            assert!(d.checked_mul(3).is_some());
            assert!((d * 3).checked_mul(24).is_none());
            assert_eq!(
                err_phase(search_reserve_class(d as usize, 4)),
                "search reserve"
            );

            // Intermediate addition overflow with representable subexpressions.
            let n = ((u64::MAX - 3) / 2) as usize;
            assert_eq!(n.checked_mul(2), Some((u64::MAX - 3) as usize));
            assert_eq!(err_phase(leaf_charge_class(n)), "leaf charge");
        }

        #[cfg(target_pointer_width = "32")]
        {
            let max = usize::MAX as u64;
            assert_eq!(
                checked_sort_charge(usize::MAX, "search reserve"),
                Ok(max * 32)
            );
            assert_eq!(
                checked_admission_sort_charge(usize::MAX, "static work charge"),
                Ok(2 * max * 32 + 2 * max)
            );
            assert_eq!(checked_partition_charge(usize::MAX), Ok(3 * max));
            assert_eq!(checked_flatten_charge(usize::MAX), Ok(2 * max));
            assert_eq!(derivative_charge(usize::MAX), Ok(16 * max));
            assert_eq!(leaf_charge_class(usize::MAX), Ok(2 * max + 4));
        }
    }

    #[test]
    fn ledger_debit_atomicity_fields_and_overflow_precedence() {
        let mut ledger = ClassifierWorkLedger::new(10);
        ledger.debit(4, "static").unwrap();
        assert_eq!(ledger.charged(), 4);
        let error = ledger.debit(7, "derivatives").unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::WorkBudgetExceeded {
                phase: "derivatives",
                required: 7,
                remaining: 6,
            }
        );
        assert_eq!(ledger.charged(), 4);
        ledger.debit(6, "static").unwrap();
        assert_eq!(ledger.charged(), 10);
        assert_eq!(ledger.budget(), 10);

        let error = ledger.debit(u64::MAX, "partition").unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::NumericOverflow {
                phase: "work debit"
            }
        );
        assert_eq!(ledger.charged(), 10);

        let mut zero = ClassifierWorkLedger::new(0);
        assert_eq!(zero.debit(0, "static"), Ok(()));
        assert_eq!(
            zero.debit(1, "static"),
            Err(GradientBoostingClassifierError::WorkBudgetExceeded {
                phase: "static",
                required: 1,
                remaining: 0,
            })
        );
        assert_eq!(zero.charged(), 0);
    }

    #[test]
    fn flatten_charge_overflow_is_distinct_from_flatten_budget_error() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            checked_flatten_charge(usize::MAX),
            Err(GradientBoostingClassifierError::NumericOverflow {
                phase: "flatten charge",
            })
        );
        #[cfg(target_pointer_width = "32")]
        assert_eq!(
            checked_flatten_charge(usize::MAX),
            Ok(2 * (usize::MAX as u64))
        );

        let mut ledger = ClassifierWorkLedger::new(4);
        let error = ledger.debit(6, "flatten").unwrap_err();
        assert_eq!(
            error,
            GradientBoostingClassifierError::WorkBudgetExceeded {
                phase: "flatten",
                required: 6,
                remaining: 4,
            }
        );
        assert_eq!(ledger.charged(), 0);
    }

    #[test]
    fn debit_trace_is_ordered_isolated_and_does_not_change_arithmetic() {
        let mut left = ClassifierWorkLedger::new(10);
        let mut right = ClassifierWorkLedger::new(10);
        left.debit(4, "static").unwrap();
        let error = left.debit(8, "search").unwrap_err();
        assert!(matches!(
            error,
            GradientBoostingClassifierError::WorkBudgetExceeded {
                phase: "search",
                required: 8,
                remaining: 6,
            }
        ));
        left.debit(6, "leaf").unwrap();
        let overflow = left.debit(u64::MAX, "score").unwrap_err();
        assert_eq!(
            overflow,
            GradientBoostingClassifierError::NumericOverflow {
                phase: "work debit"
            }
        );

        let trace = left.take_debit_trace();
        assert_eq!(
            trace,
            vec![
                WorkDebitRecord {
                    phase: "static",
                    amount: 4,
                    required: 4,
                    remaining: 6,
                    failed: false,
                },
                WorkDebitRecord {
                    phase: "search",
                    amount: 8,
                    required: 8,
                    remaining: 6,
                    failed: true,
                },
                WorkDebitRecord {
                    phase: "leaf",
                    amount: 6,
                    required: 6,
                    remaining: 0,
                    failed: false,
                },
                WorkDebitRecord {
                    phase: "score",
                    amount: u64::MAX,
                    required: u64::MAX,
                    remaining: 0,
                    failed: true,
                },
            ]
        );
        assert!(left.take_debit_trace().is_empty());
        assert_eq!(left.charged(), 10);
        assert!(right.take_debit_trace().is_empty());
        assert_eq!(right.charged(), 0);
        right.debit(3, "static").unwrap();
        assert_eq!(right.take_debit_trace().len(), 1);
    }

    #[test]
    fn classifier_row_visits_are_saturating_and_independent() {
        let mut ledger = ClassifierWorkLedger::new(5);
        ledger.debit(2, "static").unwrap();
        ledger.add_row_visits(usize::MAX);
        let first = ledger.row_visits();
        ledger.add_row_visits(usize::MAX);
        assert!(ledger.row_visits() >= first);
        assert_eq!(ledger.charged(), 2);
        assert_eq!(ledger.budget(), 5);
        let error = ledger.debit(4, "score").unwrap_err();
        assert!(matches!(
            error,
            GradientBoostingClassifierError::WorkBudgetExceeded {
                phase: "score",
                required: 4,
                remaining: 3,
            }
        ));
        assert_eq!(ledger.charged(), 2);
    }

    #[test]
    fn search_eligibility_never_forms_double_minimum() {
        assert!(can_search(0, 0, 2, 2, 4, 1));
        assert!(!can_search(2, 0, 2, 2, 4, 1));
        assert!(!can_search(3, 0, 2, 2, 4, 1));
        assert!(can_search(1, 3, 2, 2, 4, 1));
        assert!(!can_search(1, 4, 2, 2, 4, 1));
        assert!(!can_search(1, 5, 2, 2, 4, 1));

        assert!(!can_search(0, 0, 0, 2, 4, 1));
        assert!(!can_search(0, 0, 1, 2, 4, 2));
        assert!(!can_search(0, 0, 2, 2, 4, 2));
        assert!(!can_search(0, 0, 3, 2, 4, 2));
        assert!(can_search(0, 0, 4, 2, 4, 2));
        assert!(can_search(0, 0, 5, 2, 4, 2));

        let huge = usize::MAX;
        assert!(!can_search(0, 0, huge, 2, 4, huge));
        assert!(!can_search(0, 0, huge - 1, 2, 4, huge));
        assert!(!can_search(0, 0, huge, 2, 4, (huge / 2) + 1));
        assert!(can_search(0, 0, huge, 2, 4, huge / 2));
        assert!(!can_search(
            0,
            0,
            (usize::MAX / 2) - 1,
            2,
            4,
            usize::MAX / 2
        ));
    }

    #[test]
    fn candidate_eligibility_checks_both_children_independently() {
        assert!(!candidate_eligible(0, 2, 2));
        assert!(!candidate_eligible(2, 0, 2));
        assert!(!candidate_eligible(1, 3, 2));
        assert!(!candidate_eligible(3, 1, 2));
        assert!(candidate_eligible(2, 2, 2));
        assert!(candidate_eligible(usize::MAX, 1, 1));
        assert!(candidate_eligible(1, usize::MAX, 1));
        assert!(!candidate_eligible(usize::MAX, 0, 1));
        assert!(candidate_eligible(usize::MAX, usize::MAX, usize::MAX));
    }

    #[test]
    fn admission_sort_adjacent_additions_are_exact() {
        #[cfg(target_pointer_width = "64")]
        {
            let last = 156328339607708064_usize;
            let first = 156328339607708065_usize;
            assert_eq!(
                checked_admission_sort_charge(last, "static work charge"),
                Ok(18446744073709551552)
            );
            assert_eq!(
                err_phase(checked_admission_sort_charge(first, "static work charge")),
                "static work charge"
            );

            // Independent component derivation at the first overflowing input:
            // L = 58, 2*n fits, 2*n*L fits, and the final +2*n overflows.
            let two_n = 2u128 * first as u128;
            let two_n_l = two_n * 58u128;
            assert_eq!(two_n, 312656679215416130);
            assert_eq!(two_n_l, 18134087394494135540);
            assert!(two_n <= u64::MAX as u128);
            assert!(two_n_l <= u64::MAX as u128);
            assert_eq!(two_n_l + two_n, u64::MAX as u128 + 55);
            assert_eq!(
                2u128 * last as u128 * 58u128 + 2u128 * last as u128,
                18446744073709551552
            );

            // Ceil-log2 transitions around 2^57 drive sort and admission work.
            assert_eq!(
                checked_sort_charge(144115188075855871, "search reserve"),
                Ok(8214565720323784647)
            );
            assert_eq!(
                checked_sort_charge(144115188075855872, "search reserve"),
                Ok(8214565720323784704)
            );
            assert_eq!(
                checked_sort_charge(144115188075855873, "search reserve"),
                Ok(8358680908399640634)
            );
            assert_eq!(
                checked_admission_sort_charge(144115188075855873, "static work charge"),
                Ok(17005592192950993014)
            );
        }
    }

    #[test]
    fn admission_sort_multiplication_component_boundary_is_distinguished() {
        #[cfg(target_pointer_width = "64")]
        {
            let last_representable_mul = 159023655807840962_usize;
            let first_mul_overflow = 159023655807840963_usize;
            assert_eq!(
                2u128 * last_representable_mul as u128 * 58u128,
                18446744073709551592
            );
            assert!(2u128 * last_representable_mul as u128 * 58u128 <= u64::MAX as u128);
            assert_eq!(
                2u128 * first_mul_overflow as u128 * 58u128,
                18446744073709551708
            );
            assert!(2u128 * first_mul_overflow as u128 * 58u128 > u64::MAX as u128);

            // The complete helper has already crossed its earlier addition
            // threshold at the multiplication component's last representable
            // input, so both calls fail with the same typed phase.
            assert_eq!(
                err_phase(checked_admission_sort_charge(
                    last_representable_mul,
                    "static work charge"
                )),
                "static work charge"
            );
            assert_eq!(
                err_phase(checked_admission_sort_charge(
                    first_mul_overflow,
                    "static work charge"
                )),
                "static work charge"
            );

            // Required additional control: valid doubling, overflowing product.
            let n = 160000000000000000_usize;
            assert_eq!(2u128 * n as u128, 320000000000000000);
            assert_eq!(2u128 * n as u128 * 58u128, 18560000000000000000);
            assert!(2u128 * n as u128 <= u64::MAX as u128);
            assert!(2u128 * n as u128 * 58u128 > u64::MAX as u128);
            assert_eq!(
                err_phase(checked_admission_sort_charge(n, "static work charge")),
                "static work charge"
            );
        }
    }

    #[test]
    fn static_charge_adjacent_boundaries_are_exact() {
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(
                static_charge_class(148764065110560900, 1),
                Ok(18446744073709551612)
            );
            assert_eq!(
                err_phase(static_charge_class(148764065110560901, 1)),
                "static work charge"
            );
            assert_eq!(
                static_charge_class(145249953336295681, 4),
                Ok(18446744073709551499)
            );
            assert_eq!(
                err_phase(static_charge_class(145249953336295682, 4)),
                "static work charge"
            );

            // d = 4 first-overflow input is the initialization-addition witness:
            // every earlier term fits and the sum before INIT_CHARGE is u64::MAX - 1.
            let n = 145249953336295682_usize;
            let before_init = 2u128 * n as u128
                + 5u128 * n as u128
                + (2u128 * n as u128 * 58u128 + 2u128 * n as u128)
                + 2u128 * n as u128;
            assert_eq!(before_init, u64::MAX as u128 - 1);
            assert_eq!(before_init + 12, u64::MAX as u128 + 11);
            assert!(before_init <= u64::MAX as u128);
            assert!(before_init + 12 > u64::MAX as u128);

            // Required additional control: static total overflows after every
            // individual term is representable.
            let n = 150000000000000000_usize;
            let two_n = 2u128 * n as u128;
            let feature = 2u128 * n as u128;
            let admission = 2u128 * n as u128 * 58u128 + 2u128 * n as u128;
            assert_eq!(two_n, 300000000000000000);
            assert_eq!(feature, 300000000000000000);
            assert_eq!(admission, 17700000000000000000);
            assert!(admission <= u64::MAX as u128);
            assert_eq!(
                two_n + feature + admission + two_n + 12,
                18600000000000000012
            );
            assert_eq!(err_phase(static_charge_class(n, 1)), "static work charge");

            // 2^57 and immediate neighbors for static d = 1.
            assert_eq!(
                static_charge_class(144115188075855871, 1),
                Ok(17582052945254416274)
            );
            assert_eq!(
                static_charge_class(144115188075855872, 1),
                Ok(17582052945254416396)
            );
            assert_eq!(
                static_charge_class(144115188075855873, 1),
                Ok(17870283321406128264)
            );
        }
    }

    #[test]
    fn search_reserve_adjacent_boundaries_are_exact() {
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(
                search_reserve_class(1, 207266787345051141),
                Ok(18446744073709551541)
            );
            assert_eq!(
                err_phase(search_reserve_class(1, 207266787345051142)),
                "search reserve"
            );
            assert_eq!(
                search_reserve_class(2, 106015770538560641),
                Ok(18446744073709551502)
            );
            assert_eq!(
                err_phase(search_reserve_class(2, 106015770538560642)),
                "search reserve"
            );

            // d = 2 first overflow: feature and candidate terms fit and only
            // the final sum overflows.
            let n = 106015770538560642_usize;
            let sort = 6042898920697956594u128;
            let feature = 13145955546781519608u128;
            let candidate = 5088756985850910768u128;
            let two_n = 212031541077121284u128;
            assert_eq!(n as u128 + sort + 4u128 * n as u128, 6572977773390759804);
            assert_eq!(2u128 * (n as u128 + sort + 4u128 * n as u128), feature);
            assert_eq!(2u128 * (n as u128 - 1) * 24u128, candidate);
            assert_eq!(2u128 * n as u128, two_n);
            assert!(feature <= u64::MAX as u128);
            assert!(candidate <= u64::MAX as u128);
            assert!(two_n <= u64::MAX as u128);
            assert_eq!(feature + two_n + 16 + candidate, 18446744073709551676);
            assert!(feature + two_n + 16 + candidate > u64::MAX as u128);

            // 2^57 and immediate neighbors for search d = 1.
            assert_eq!(
                search_reserve_class(1, 144115188075855871),
                Ok(12682136550675316640)
            );
            assert_eq!(
                search_reserve_class(1, 144115188075855872),
                Ok(12682136550675316728)
            );
            assert_eq!(
                search_reserve_class(1, 144115188075855873),
                Ok(12826251738751172689)
            );
        }
    }

    #[test]
    fn derivative_partition_flatten_and_leaf_adjacent_boundaries_are_exact() {
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(
                derivative_charge(1152921504606846975),
                Ok(18446744073709551600)
            );
            assert_eq!(
                err_phase(derivative_charge(1152921504606846976)),
                "derivative charge"
            );
            assert_eq!(
                checked_partition_charge(6148914691236517205),
                Ok(18446744073709551615)
            );
            assert_eq!(
                err_phase(checked_partition_charge(6148914691236517206)),
                "partition charge"
            );
            assert_eq!(
                checked_flatten_charge(9223372036854775807),
                Ok(18446744073709551614)
            );
            assert_eq!(
                err_phase(checked_flatten_charge(9223372036854775808)),
                "flatten charge"
            );
            assert_eq!(
                leaf_charge_class(9223372036854775805),
                Ok(18446744073709551614)
            );
            assert_eq!(
                err_phase(leaf_charge_class(9223372036854775806)),
                "leaf charge"
            );

            // Leaf first overflow: 2*n is representable and +4 overflows.
            let n = 9223372036854775806_usize;
            assert_eq!(2u128 * n as u128, 18446744073709551612);
            assert!(2u128 * n as u128 <= u64::MAX as u128);
            assert_eq!(2u128 * n as u128 + 4, 18446744073709551616);
            assert!(2u128 * n as u128 + 4 > u64::MAX as u128);
        }
    }
}
