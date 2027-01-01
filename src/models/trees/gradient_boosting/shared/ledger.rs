//! Objective-neutral scheduled-work ledger mechanics.
//!
//! This module owns only checked debit accounting and diagnostic row visits.
//! Objective-specific constants, charge formulas, phases and error identities
//! stay in the calling modules.

/// Neutral failed-debit outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LedgerFailure {
    /// Checked addition of the requested amount to the charged total overflowed.
    Overflow,
    /// Adding the amount would exceed the budget; `remaining` is the unspent
    /// budget before the failed debit.
    Exceeded { remaining: u64 },
}

/// Shared checked scheduled-work account.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LedgerCore {
    charged: u64,
    budget: u64,
    row_visits: u64,
}

impl LedgerCore {
    pub(crate) fn new(budget: u64) -> Self {
        Self {
            charged: 0,
            budget,
            row_visits: 0,
        }
    }

    /// Attempts a debit and returns the new charged total on success.
    ///
    /// Arithmetic overflow is reported before budget exhaustion. A failed debit
    /// leaves `charged` unchanged.
    pub(crate) fn try_debit(&mut self, amount: u64) -> Result<u64, LedgerFailure> {
        let next = self
            .charged
            .checked_add(amount)
            .ok_or(LedgerFailure::Overflow)?;
        if next > self.budget {
            return Err(LedgerFailure::Exceeded {
                remaining: self.budget - self.charged,
            });
        }
        self.charged = next;
        Ok(self.charged)
    }

    pub(crate) fn charged(&self) -> u64 {
        self.charged
    }

    pub(crate) fn budget(&self) -> u64 {
        self.budget
    }

    pub(crate) fn row_visits(&self) -> u64 {
        self.row_visits
    }

    /// Adds a saturating diagnostic row-visit count independent of budget work.
    pub(crate) fn add_row_visits(&mut self, rows: usize) {
        let delta = u64::try_from(rows).unwrap_or(u64::MAX);
        self.row_visits = self.row_visits.saturating_add(delta);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_budget_accepts_zero_and_rejects_positive() {
        let mut core = LedgerCore::new(0);
        assert_eq!(core.try_debit(0), Ok(0));
        assert_eq!(
            core.try_debit(1),
            Err(LedgerFailure::Exceeded { remaining: 0 })
        );
        assert_eq!(core.charged(), 0);
        assert_eq!(core.budget(), 0);
    }

    #[test]
    fn exact_budget_consumption_and_one_over_failure() {
        let mut core = LedgerCore::new(10);
        assert_eq!(core.try_debit(3), Ok(3));
        assert_eq!(core.try_debit(7), Ok(10));
        assert_eq!(
            core.try_debit(1),
            Err(LedgerFailure::Exceeded { remaining: 0 })
        );
        assert_eq!(core.charged(), 10);
        assert_eq!(core.try_debit(0), Ok(10));
    }

    #[test]
    fn partial_consumption_followed_by_repeated_failure_and_retry() {
        let mut core = LedgerCore::new(10);
        assert_eq!(core.try_debit(4), Ok(4));
        for _ in 0..3 {
            assert_eq!(
                core.try_debit(7),
                Err(LedgerFailure::Exceeded { remaining: 6 })
            );
            assert_eq!(core.charged(), 4);
        }
        assert_eq!(core.try_debit(6), Ok(10));
        assert_eq!(core.charged(), 10);
    }

    #[test]
    fn overflow_precedes_budget_exhaustion() {
        let mut core = LedgerCore::new(10);
        assert_eq!(core.try_debit(10), Ok(10));
        assert_eq!(core.try_debit(u64::MAX), Err(LedgerFailure::Overflow));
        assert_eq!(core.charged(), 10);

        let mut maximum = LedgerCore::new(u64::MAX);
        assert_eq!(maximum.try_debit(u64::MAX), Ok(u64::MAX));
        assert_eq!(maximum.try_debit(1), Err(LedgerFailure::Overflow));
        assert_eq!(maximum.charged(), u64::MAX);
    }

    #[test]
    fn row_visits_saturate_and_remain_independent_of_charged_work() {
        let mut core = LedgerCore::new(5);
        assert_eq!(core.try_debit(2), Ok(2));
        core.row_visits = u64::MAX - 2;
        core.add_row_visits(3);
        assert_eq!(core.row_visits(), u64::MAX);
        assert_eq!(core.charged(), 2);

        assert_eq!(
            core.try_debit(4),
            Err(LedgerFailure::Exceeded { remaining: 3 })
        );
        assert_eq!(core.row_visits(), u64::MAX);
        assert_eq!(core.charged(), 2);
        assert_eq!(core.budget(), 5);
    }
}
