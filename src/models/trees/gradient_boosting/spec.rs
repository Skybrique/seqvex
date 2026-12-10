//! Gradient-boosting specification and resource ceilings.
//!
//! GB-1 freezes the public parameter envelope. The fitter consumes the same
//! spec in GB-2; no configuration value is silently clamped.

use super::error::GradientBoostingError;
use super::scoring::Scalar;

/// Default maximum eligible rows (`2^20`).
pub const DEFAULT_MAX_ROWS: usize = 1 << 20;
/// Deprecated alias for [`DEFAULT_MAX_ROWS`]; row count is a caller budget.
#[deprecated(note = "use DEFAULT_MAX_ROWS; row count is a caller budget")]
pub const MAX_ROWS: usize = DEFAULT_MAX_ROWS;
/// Maximum feature width.
pub const MAX_FEATURES: usize = 512;
/// Maximum boosting rounds.
pub const MAX_ROUNDS: usize = 4096;
/// Maximum tree depth.
pub const MAX_DEPTH: usize = 32;
/// Maximum leaves per tree.
pub const MAX_LEAVES: usize = 65_536;
/// Maximum total retained nodes.
pub const MAX_TOTAL_NODES: usize = 1 << 24;
/// Maximum predictions per batch.
pub const MAX_PREDICTIONS: usize = 1 << 20;
/// Hard retained-byte ceiling (1 GiB).
pub const MAX_RETAINED_BYTES: usize = 1 << 30;
/// Hard transient-workspace ceiling (512 MiB).
pub const MAX_WORKSPACE_BYTES: usize = 512 << 20;
/// Hard decoder-scratch ceiling for artifact import (512 MiB).
pub const MAX_DECODER_SCRATCH_BYTES: usize = 512 << 20;
/// Hard work-unit ceiling.
pub const MAX_WORK: u64 = 1 << 32;
/// Default retained-byte ceiling (64 MiB).
pub const DEFAULT_RETAINED_BYTES: usize = 64 << 20;
/// Default transient-workspace ceiling (128 MiB).
pub const DEFAULT_WORKSPACE_BYTES: usize = 128 << 20;
/// Default work-unit ceiling.
pub const DEFAULT_WORK: u64 = 1 << 30;
/// Default total-node ceiling.
pub const DEFAULT_TOTAL_NODES: usize = 1 << 20;
/// Default predictions per batch.
pub const DEFAULT_MAX_PREDICTIONS: usize = 65_536;
/// Profile A target/score envelope exponent (`2^400`).
pub const A_TARGET_LIMIT_LOG2: i32 = 400;
/// Profile B/C score envelope exponent (`2^40`).
pub const B_SERVING_MAX_ABS_LOG2: i32 = 40;

/// Gradient-boosting resource limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradientBoostingLimits {
    /// Maximum eligible rows.
    pub max_rows: usize,
    /// Maximum feature width.
    pub max_features: usize,
    /// Maximum cumulative retained nodes.
    pub max_total_nodes: usize,
    /// Maximum retained model bytes.
    pub max_retained_bytes: usize,
    /// Maximum transient workspace bytes.
    pub max_workspace_bytes: usize,
    /// Maximum scheduled work units.
    pub max_work: u64,
}

impl Default for GradientBoostingLimits {
    fn default() -> Self {
        Self {
            max_rows: DEFAULT_MAX_ROWS,
            max_features: MAX_FEATURES,
            max_total_nodes: DEFAULT_TOTAL_NODES,
            max_retained_bytes: DEFAULT_RETAINED_BYTES,
            max_workspace_bytes: DEFAULT_WORKSPACE_BYTES,
            max_work: DEFAULT_WORK,
        }
    }
}

impl GradientBoostingLimits {
    /// Validates limits against the hard ceilings.
    pub fn validate(&self) -> Result<(), GradientBoostingError> {
        if self.max_rows == 0 {
            return Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_rows",
            });
        }
        if self.max_features == 0 || self.max_features > MAX_FEATURES {
            return Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_features",
            });
        }
        if self.max_total_nodes == 0 {
            return Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_total_nodes",
            });
        }
        if self.max_retained_bytes == 0 {
            return Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_retained_bytes",
            });
        }
        if self.max_workspace_bytes == 0 {
            return Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_workspace_bytes",
            });
        }
        Ok(())
    }
}

/// Gradient-boosting specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradientBoostingSpec<T> {
    /// Fixed positive boosting rounds.
    pub rounds: usize,
    /// Maximum tree depth.
    pub max_depth: usize,
    /// Maximum leaves per tree.
    pub max_leaves: usize,
    /// Minimum child row support.
    pub min_samples_leaf: usize,
    /// L2 leaf penalty in row-count units.
    pub lambda: T,
    /// Per-split gain penalty.
    pub gamma: T,
    /// Learning rate.
    pub learning_rate: T,
    /// Persisted grouped-prediction cap.
    pub max_predictions: usize,
    /// Resource limits.
    pub limits: GradientBoostingLimits,
}

/// Native `f64` specification (Profile A).
pub type GradientBoostingSpec64 = GradientBoostingSpec<f64>;
/// Strict `f32` specification (Profile C).
pub type GradientBoostingSpec32 = GradientBoostingSpec<f32>;

#[allow(private_bounds)]
impl<T: Scalar> GradientBoostingSpec<T> {
    /// Builds a specification with the default limits and prediction cap.
    pub fn new(
        rounds: usize,
        max_depth: usize,
        max_leaves: usize,
        min_samples_leaf: usize,
        lambda: T,
        gamma: T,
        learning_rate: T,
    ) -> Self {
        Self {
            rounds,
            max_depth,
            max_leaves,
            min_samples_leaf,
            lambda,
            gamma,
            learning_rate,
            max_predictions: DEFAULT_MAX_PREDICTIONS,
            limits: GradientBoostingLimits::default(),
        }
    }

    /// Validates the full specification.
    pub fn validate(&self) -> Result<(), GradientBoostingError> {
        if self.rounds == 0 || self.rounds > MAX_ROUNDS {
            return Err(GradientBoostingError::InvalidSpec { field: "rounds" });
        }
        if self.max_depth > MAX_DEPTH {
            return Err(GradientBoostingError::InvalidSpec { field: "max_depth" });
        }
        if self.max_leaves == 0 || self.max_leaves > MAX_LEAVES {
            return Err(GradientBoostingError::InvalidSpec {
                field: "max_leaves",
            });
        }
        if self.min_samples_leaf == 0 {
            return Err(GradientBoostingError::InvalidSpec {
                field: "min_samples_leaf",
            });
        }
        let target_limit = T::target_limit();
        if !target_limit.is_finite()
            || !self.lambda.is_finite()
            || self.lambda < T::zero()
            || self.lambda > target_limit
        {
            return Err(GradientBoostingError::InvalidSpec { field: "lambda" });
        }
        if !self.gamma.is_finite() || self.gamma < T::zero() || self.gamma > target_limit {
            return Err(GradientBoostingError::InvalidSpec { field: "gamma" });
        }
        if !self.learning_rate.is_finite()
            || self.learning_rate <= T::zero()
            || self.learning_rate > T::one()
        {
            return Err(GradientBoostingError::InvalidSpec {
                field: "learning_rate",
            });
        }
        if self.max_predictions == 0 || self.max_predictions > MAX_PREDICTIONS {
            return Err(GradientBoostingError::InvalidSpec {
                field: "max_predictions",
            });
        }
        self.limits.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid() -> GradientBoostingSpec64 {
        GradientBoostingSpec64::new(2, 1, 2, 1, 0.0, 0.0, 0.5)
    }

    #[test]
    fn defaults_validate() {
        assert_eq!(valid().validate(), Ok(()));
    }

    #[test]
    fn invalid_fields_are_named() {
        let mut spec = valid();
        spec.rounds = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec { field: "rounds" })
        );
        let mut spec = valid();
        spec.max_depth = MAX_DEPTH + 1;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec { field: "max_depth" })
        );
        let mut spec = valid();
        spec.lambda = -1.0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec { field: "lambda" })
        );
        let mut spec = valid();
        spec.learning_rate = 0.0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec {
                field: "learning_rate"
            })
        );
    }

    #[test]
    fn fit_limits_reject_zero_and_admit_raised_node_retained() {
        let base = valid();

        let mut spec = base;
        spec.limits.max_features = MAX_FEATURES + 1;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_features"
            })
        );

        let mut spec = base;
        spec.limits.max_rows = DEFAULT_MAX_ROWS + 1;
        assert_eq!(spec.validate(), Ok(()));

        let mut spec = base;
        spec.limits.max_total_nodes = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_total_nodes"
            })
        );
        let mut spec = base;
        spec.limits.max_total_nodes = MAX_TOTAL_NODES + 1;
        assert_eq!(spec.validate(), Ok(()));

        let mut spec = base;
        spec.limits.max_retained_bytes = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_retained_bytes"
            })
        );
        let mut spec = base;
        spec.limits.max_retained_bytes = MAX_RETAINED_BYTES + 1;
        assert_eq!(spec.validate(), Ok(()));

        let mut spec = base;
        spec.limits.max_workspace_bytes = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_workspace_bytes"
            })
        );
        let mut spec = base;
        spec.limits.max_workspace_bytes = MAX_WORKSPACE_BYTES + 1;
        assert_eq!(spec.validate(), Ok(()));

        let mut spec = base;
        spec.limits.max_work = MAX_WORK + 1;
        assert_eq!(spec.validate(), Ok(()));
    }

    #[test]
    fn zero_work_is_valid_and_fails_at_the_first_debit_later() {
        let mut spec = valid();
        spec.limits.max_work = 0;
        assert_eq!(spec.validate(), Ok(()));
    }

    #[test]
    fn profile_ceilings_are_enforced() {
        let mut spec = valid();
        spec.lambda = 2.0_f64.powi(401);
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec { field: "lambda" })
        );

        let mut spec = valid();
        spec.gamma = 2.0_f64.powi(401);
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec { field: "gamma" })
        );

        let mut spec = GradientBoostingSpec32::new(1, 1, 1, 1, 0.0, 0.0, 0.5);
        spec.lambda = 2.0_f32.powi(41);
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingError::InvalidSpec { field: "lambda" })
        );
        spec.lambda = 2.0_f32.powi(40);
        assert_eq!(spec.validate(), Ok(()));
    }
}
