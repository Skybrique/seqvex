//! Scheduled work units, deterministic charges, and debit-before-execute.

use super::error::GradientBoostingError;
use super::shared::ledger::{LedgerCore, LedgerFailure};

/// Native candidate-evaluation charge.
pub(crate) const CANDIDATE_CHARGE: u64 = 16;

/// Ceiling of `log2(n)` for `n >= 2`.
pub(crate) fn ceil_log2(n: usize) -> u64 {
    let mut log = 0_u64;
    let mut value = n.saturating_sub(1);
    while value > 0 {
        log += 1;
        value >>= 1;
    }
    log
}

/// Scheduled node-sort debit for a stable merge sort.
pub(crate) fn sort_charge(n: usize) -> u64 {
    (n as u64) * ceil_log2(n.max(2))
}

/// Scheduled admission-heapsort debit.
pub(crate) fn admission_sort_charge(n: usize) -> u64 {
    2 * (n as u64) * ceil_log2(n.max(2)) + 2 * (n as u64)
}

/// Static admission/validation/F0 debit.
pub(crate) fn static_charge(n: usize, features: usize) -> Option<u64> {
    let n = n as u64;
    let features = features as u64;
    n.checked_mul(2)?
        .checked_add(n.checked_mul(features.checked_add(1)?)?)?
        .checked_add(admission_sort_charge(n as usize))?
        .checked_add(n)?
        .checked_add(n)
}

/// Conservative per-node search reserve.
pub(crate) fn search_reserve(features: usize, n: usize) -> Option<u64> {
    let features = features as u64;
    let n = n as u64;
    let per_feature = n.checked_add(sort_charge(n as usize))?.checked_add(2 * n)?;
    let candidates = features
        .checked_mul(n.saturating_sub(1))?
        .checked_mul(CANDIDATE_CHARGE)?;
    features
        .checked_mul(per_feature)?
        .checked_add(n)?
        .checked_add(candidates)
}

/// Winning-partition debit.
pub(crate) fn partition_charge(n: usize) -> Option<u64> {
    (n as u64).checked_mul(3)
}

/// Leaf-finalization debit.
pub(crate) fn leaf_charge(n: usize) -> Option<u64> {
    (n as u64).checked_add(1)
}

/// Flatten/topology debit.
pub(crate) fn flatten_charge(nodes: usize) -> Option<u64> {
    (nodes as u64).checked_mul(2)
}

/// Checked scheduled work account.
pub(crate) struct WorkLedger {
    core: LedgerCore,
}

impl std::fmt::Debug for WorkLedger {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("WorkLedger")
            .field("charged", &self.core.charged())
            .field("budget", &self.core.budget())
            .field("row_visits", &self.core.row_visits())
            .finish()
    }
}

impl WorkLedger {
    pub(crate) fn new(budget: u64) -> Self {
        Self {
            core: LedgerCore::new(budget),
        }
    }

    pub(crate) fn debit(
        &mut self,
        amount: u64,
        phase: &'static str,
    ) -> Result<(), GradientBoostingError> {
        match self.core.try_debit(amount) {
            Ok(_) => Ok(()),
            Err(LedgerFailure::Overflow) => Err(GradientBoostingError::NumericOverflow {
                phase: "work debit",
            }),
            Err(LedgerFailure::Exceeded { remaining }) => {
                Err(GradientBoostingError::WorkBudgetExceeded {
                    phase,
                    required: amount,
                    remaining,
                })
            }
        }
    }

    pub(crate) fn add_row_visits(&mut self, rows: usize) {
        self.core.add_row_visits(rows);
    }

    pub(crate) fn charged(&self) -> u64 {
        self.core.charged()
    }

    pub(crate) fn budget(&self) -> u64 {
        self.core.budget()
    }

    pub(crate) fn row_visits(&self) -> u64 {
        self.core.row_visits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_debit_does_not_consume_budget_or_execute() {
        let mut ledger = WorkLedger::new(10);
        ledger.debit(5, "first").unwrap();
        assert_eq!(ledger.charged(), 5);
        let error = ledger.debit(6, "second").unwrap_err();
        assert!(matches!(
            error,
            GradientBoostingError::WorkBudgetExceeded {
                phase: "second",
                required: 6,
                remaining: 5
            }
        ));
        assert_eq!(ledger.charged(), 5);
    }
}
