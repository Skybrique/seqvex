//! Classifier specification, operational limits and `SXCB` v1 metadata.
//!
//! IP-05 freezes the public configuration and metadata contract. Validation
//! follows the approved field order and never clamps or silently adjusts a
//! value. Model fitters and artifact operations live in later packages.

use super::super::spec::{
    DEFAULT_MAX_PREDICTIONS, DEFAULT_MAX_ROWS, DEFAULT_RETAINED_BYTES, DEFAULT_TOTAL_NODES,
    DEFAULT_WORK, DEFAULT_WORKSPACE_BYTES, MAX_DECODER_SCRATCH_BYTES, MAX_DEPTH, MAX_FEATURES,
    MAX_LEAVES, MAX_PREDICTIONS, MAX_RETAINED_BYTES, MAX_ROUNDS, MAX_TOTAL_NODES,
};
use super::error::GradientBoostingClassifierError;
use super::numerics::ClassificationScalar;

/// Exact `SXCB` artifact magic.
pub const SXCB_MAGIC: [u8; 4] = *b"SXCB";
/// Supported `SXCB` schema version.
pub const SXCB_VERSION: u16 = 1;
/// Exact SHA-256 domain for the trailing `SXCB` artifact id.
pub const SXCB_ARTIFACT_DOMAIN: &[u8] = b"sxcb.artifact.v1\0";

/// Classifier operational resource limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradientBoostingClassifierLimits {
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

impl Default for GradientBoostingClassifierLimits {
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

impl GradientBoostingClassifierLimits {
    /// Validates operational limits; a zero work budget remains valid.
    pub fn validate(&self) -> Result<(), GradientBoostingClassifierError> {
        if self.max_rows == 0 {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_rows",
            });
        }
        if self.max_features == 0 || self.max_features > MAX_FEATURES {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_features",
            });
        }
        if self.max_total_nodes == 0 {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_total_nodes",
            });
        }
        if self.max_retained_bytes == 0 {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_retained_bytes",
            });
        }
        if self.max_workspace_bytes == 0 {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_workspace_bytes",
            });
        }
        Ok(())
    }
}

/// Classifier specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradientBoostingClassifierSpec<T> {
    /// Fixed positive boosting rounds.
    pub rounds: usize,
    /// Maximum tree depth.
    pub max_depth: usize,
    /// Maximum leaves per tree.
    pub max_leaves: usize,
    /// Minimum child row support.
    pub min_samples_leaf: usize,
    /// Finite nonnegative minimum child curvature.
    pub min_child_curvature: T,
    /// L2 leaf penalty in row-count units.
    pub lambda: T,
    /// Per-split gain penalty.
    pub gamma: T,
    /// Learning rate in `(0, 1]`.
    pub learning_rate: T,
    /// Persisted grouped-prediction cap.
    pub max_predictions: usize,
    /// Operational resource limits.
    pub limits: GradientBoostingClassifierLimits,
}

/// Native `f64` classifier specification (Profile A).
pub type GradientBoostingClassifierSpec64 = GradientBoostingClassifierSpec<f64>;
/// Native `f32` classifier specification (Profile C input).
pub type GradientBoostingClassifierSpec32 = GradientBoostingClassifierSpec<f32>;

#[allow(private_bounds)]
impl<T: ClassificationScalar> GradientBoostingClassifierSpec<T> {
    /// Builds a specification with default limits and prediction cap.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rounds: usize,
        max_depth: usize,
        max_leaves: usize,
        min_samples_leaf: usize,
        min_child_curvature: T,
        lambda: T,
        gamma: T,
        learning_rate: T,
    ) -> Self {
        Self {
            rounds,
            max_depth,
            max_leaves,
            min_samples_leaf,
            min_child_curvature,
            lambda,
            gamma,
            learning_rate,
            max_predictions: DEFAULT_MAX_PREDICTIONS,
            limits: GradientBoostingClassifierLimits::default(),
        }
    }

    /// Validates the specification in the approved field order.
    pub fn validate(&self) -> Result<(), GradientBoostingClassifierError> {
        let zero = T::zero();
        let one = T::one();
        let target_limit = T::target_limit_profile();
        if self.rounds == 0 || self.rounds > MAX_ROUNDS {
            return Err(GradientBoostingClassifierError::InvalidSpec { field: "rounds" });
        }
        if self.max_depth > MAX_DEPTH {
            return Err(GradientBoostingClassifierError::InvalidSpec { field: "max_depth" });
        }
        if self.max_leaves == 0 || self.max_leaves > MAX_LEAVES {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "max_leaves",
            });
        }
        if self.min_samples_leaf == 0 {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "min_samples_leaf",
            });
        }
        if !self.min_child_curvature.is_finite() || self.min_child_curvature < zero {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "min_child_curvature",
            });
        }
        if !self.lambda.is_finite() || self.lambda < zero || self.lambda > target_limit {
            return Err(GradientBoostingClassifierError::InvalidSpec { field: "lambda" });
        }
        if !self.gamma.is_finite() || self.gamma < zero || self.gamma > target_limit {
            return Err(GradientBoostingClassifierError::InvalidSpec { field: "gamma" });
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= zero || self.learning_rate > one
        {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "learning_rate",
            });
        }
        if self.max_predictions == 0 || self.max_predictions > MAX_PREDICTIONS {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "max_predictions",
            });
        }
        self.limits.validate()
    }
}

/// Classifier `SXCB` artifact resource limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradientBoostingClassifierArtifactLimits {
    /// Maximum encoded byte length.
    pub max_encoded_bytes: usize,
    /// Maximum retained model bytes.
    pub max_retained_bytes: usize,
    /// Maximum temporary decoder storage.
    pub max_decoder_scratch_bytes: usize,
    /// Maximum cumulative stored nodes.
    pub max_total_nodes: usize,
}

impl Default for GradientBoostingClassifierArtifactLimits {
    fn default() -> Self {
        Self {
            max_encoded_bytes: DEFAULT_RETAINED_BYTES,
            max_retained_bytes: DEFAULT_RETAINED_BYTES,
            max_decoder_scratch_bytes: DEFAULT_WORKSPACE_BYTES,
            max_total_nodes: DEFAULT_TOTAL_NODES,
        }
    }
}

impl GradientBoostingClassifierArtifactLimits {
    /// Validates limits against the classifier hard ceilings.
    pub fn validate(&self) -> Result<(), GradientBoostingClassifierError> {
        if self.max_encoded_bytes == 0 || self.max_encoded_bytes > MAX_RETAINED_BYTES {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_encoded_bytes",
            });
        }
        if self.max_retained_bytes == 0 || self.max_retained_bytes > MAX_RETAINED_BYTES {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_retained_bytes",
            });
        }
        if self.max_decoder_scratch_bytes == 0
            || self.max_decoder_scratch_bytes > MAX_DECODER_SCRATCH_BYTES
        {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_decoder_scratch_bytes",
            });
        }
        if self.max_total_nodes == 0 || self.max_total_nodes > MAX_TOTAL_NODES {
            return Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_total_nodes",
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid64() -> GradientBoostingClassifierSpec64 {
        GradientBoostingClassifierSpec64::new(2, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
    }

    fn valid32() -> GradientBoostingClassifierSpec32 {
        GradientBoostingClassifierSpec32::new(2, 1, 2, 1, 0.0, 0.0, 0.0, 0.5)
    }

    #[test]
    fn constructor_fields_and_defaults() {
        let spec = GradientBoostingClassifierSpec64::new(3, 2, 4, 2, 0.25, 1.5, 0.5, 0.125);
        assert_eq!(spec.rounds, 3);
        assert_eq!(spec.max_depth, 2);
        assert_eq!(spec.max_leaves, 4);
        assert_eq!(spec.min_samples_leaf, 2);
        assert_eq!(spec.min_child_curvature.to_bits(), 0.25_f64.to_bits());
        assert_eq!(spec.lambda.to_bits(), 1.5_f64.to_bits());
        assert_eq!(spec.gamma.to_bits(), 0.5_f64.to_bits());
        assert_eq!(spec.learning_rate.to_bits(), 0.125_f64.to_bits());
        assert_eq!(spec.max_predictions, DEFAULT_MAX_PREDICTIONS);
        assert_eq!(spec.limits, GradientBoostingClassifierLimits::default());
        assert_eq!(spec.validate(), Ok(()));

        let spec = GradientBoostingClassifierSpec32::new(3, 2, 4, 2, 0.25, 1.5, 0.5, 0.125);
        assert_eq!(spec.max_predictions, DEFAULT_MAX_PREDICTIONS);
        assert_eq!(spec.limits, GradientBoostingClassifierLimits::default());
        assert_eq!(spec.validate(), Ok(()));
    }

    #[test]
    fn operational_limits_defaults_and_extremes() {
        let limits = GradientBoostingClassifierLimits::default();
        assert_eq!(limits.max_rows, DEFAULT_MAX_ROWS);
        assert_eq!(limits.max_features, MAX_FEATURES);
        assert_eq!(limits.max_total_nodes, DEFAULT_TOTAL_NODES);
        assert_eq!(limits.max_retained_bytes, DEFAULT_RETAINED_BYTES);
        assert_eq!(limits.max_workspace_bytes, DEFAULT_WORKSPACE_BYTES);
        assert_eq!(limits.max_work, DEFAULT_WORK);
        assert_eq!(limits.validate(), Ok(()));

        let raised = GradientBoostingClassifierLimits {
            max_rows: usize::MAX,
            max_features: MAX_FEATURES,
            max_total_nodes: usize::MAX,
            max_retained_bytes: usize::MAX,
            max_workspace_bytes: usize::MAX,
            max_work: u64::MAX,
        };
        assert_eq!(raised.validate(), Ok(()));

        let mut zero_work = raised;
        zero_work.max_work = 0;
        assert_eq!(zero_work.validate(), Ok(()));

        let mut limits = raised;
        limits.max_rows = 0;
        assert_eq!(
            limits.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_rows"
            })
        );
        let mut limits = raised;
        limits.max_features = 0;
        assert_eq!(
            limits.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_features"
            })
        );
        let mut limits = raised;
        limits.max_features = MAX_FEATURES + 1;
        assert_eq!(
            limits.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_features"
            })
        );
        let mut limits = raised;
        limits.max_total_nodes = 0;
        assert_eq!(
            limits.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_total_nodes"
            })
        );
        let mut limits = raised;
        limits.max_retained_bytes = 0;
        assert_eq!(
            limits.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_retained_bytes"
            })
        );
        let mut limits = raised;
        limits.max_workspace_bytes = 0;
        assert_eq!(
            limits.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_workspace_bytes"
            })
        );
    }

    #[test]
    fn spec_accepts_approved_boundaries() {
        let mut spec = valid64();
        spec.rounds = MAX_ROUNDS;
        spec.max_depth = MAX_DEPTH;
        spec.max_leaves = MAX_LEAVES;
        spec.min_samples_leaf = usize::MAX;
        spec.min_child_curvature = 0.0;
        spec.lambda = 2.0_f64.powi(400);
        spec.gamma = 2.0_f64.powi(400);
        spec.learning_rate = 1.0;
        spec.max_predictions = MAX_PREDICTIONS;
        assert_eq!(spec.validate(), Ok(()));

        let mut spec = valid64();
        spec.max_depth = 0;
        spec.min_child_curvature = -0.0;
        spec.lambda = -0.0;
        spec.gamma = -0.0;
        assert_eq!(spec.validate(), Ok(()));

        let mut spec = valid32();
        spec.rounds = MAX_ROUNDS;
        spec.max_depth = MAX_DEPTH;
        spec.max_leaves = MAX_LEAVES;
        spec.min_samples_leaf = usize::MAX;
        spec.lambda = 2.0_f32.powi(40);
        spec.gamma = 2.0_f32.powi(40);
        spec.learning_rate = 1.0;
        spec.max_predictions = MAX_PREDICTIONS;
        assert_eq!(spec.validate(), Ok(()));
    }

    #[test]
    fn spec_rejects_neighbors_and_checks_order() {
        let mut spec = valid64();
        spec.rounds = 0;
        spec.max_depth = MAX_DEPTH + 1;
        spec.lambda = -1.0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "rounds" })
        );

        let mut spec = valid64();
        spec.rounds = MAX_ROUNDS + 1;
        spec.max_leaves = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "rounds" })
        );

        let mut spec = valid64();
        spec.max_depth = MAX_DEPTH + 1;
        spec.max_leaves = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "max_depth" })
        );

        let mut spec = valid64();
        spec.max_leaves = MAX_LEAVES + 1;
        spec.min_samples_leaf = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "max_leaves"
            })
        );

        let mut spec = valid64();
        spec.min_samples_leaf = 0;
        spec.min_child_curvature = -1.0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "min_samples_leaf"
            })
        );

        let mut spec = valid64();
        spec.min_child_curvature = f64::NAN;
        spec.lambda = -1.0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "min_child_curvature"
            })
        );

        let mut spec = valid64();
        spec.lambda = 2.0_f64.powi(401);
        spec.gamma = -1.0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "lambda" })
        );

        let mut spec = valid64();
        spec.gamma = f64::INFINITY;
        spec.learning_rate = 0.0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "gamma" })
        );

        let mut spec = valid64();
        spec.learning_rate = 0.0;
        spec.max_predictions = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "learning_rate"
            })
        );

        let mut spec = valid64();
        spec.max_predictions = MAX_PREDICTIONS + 1;
        spec.limits.max_rows = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "max_predictions"
            })
        );
    }

    #[test]
    fn spec_rejects_each_invalid_field_value() {
        let checks: [(GradientBoostingClassifierSpec64, &str); 8] = [
            (
                {
                    let mut s = valid64();
                    s.rounds = MAX_ROUNDS + 1;
                    s
                },
                "rounds",
            ),
            (
                {
                    let mut s = valid64();
                    s.max_depth = MAX_DEPTH + 1;
                    s
                },
                "max_depth",
            ),
            (
                {
                    let mut s = valid64();
                    s.max_leaves = 0;
                    s
                },
                "max_leaves",
            ),
            (
                {
                    let mut s = valid64();
                    s.min_samples_leaf = 0;
                    s
                },
                "min_samples_leaf",
            ),
            (
                {
                    let mut s = valid64();
                    s.min_child_curvature = -1.0;
                    s
                },
                "min_child_curvature",
            ),
            (
                {
                    let mut s = valid64();
                    s.lambda = 2.0_f64.powi(401);
                    s
                },
                "lambda",
            ),
            (
                {
                    let mut s = valid64();
                    s.gamma = f64::NAN;
                    s
                },
                "gamma",
            ),
            (
                {
                    let mut s = valid64();
                    s.learning_rate = 1.0_f64 + f64::EPSILON;
                    s
                },
                "learning_rate",
            ),
        ];
        for (spec, field) in checks {
            assert_eq!(
                spec.validate(),
                Err(GradientBoostingClassifierError::InvalidSpec { field })
            );
        }
        let mut spec = valid64();
        spec.max_predictions = 0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "max_predictions"
            })
        );
        let mut spec = valid32();
        spec.lambda = 2.0_f32.powi(41);
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "lambda" })
        );
        let mut spec = valid32();
        spec.learning_rate = 0.0;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "learning_rate"
            })
        );
    }

    #[test]
    fn artifact_limits_defaults_ceilings_and_order() {
        let limits = GradientBoostingClassifierArtifactLimits::default();
        assert_eq!(limits.max_encoded_bytes, DEFAULT_RETAINED_BYTES);
        assert_eq!(limits.max_retained_bytes, DEFAULT_RETAINED_BYTES);
        assert_eq!(limits.max_decoder_scratch_bytes, DEFAULT_WORKSPACE_BYTES);
        assert_eq!(limits.max_total_nodes, DEFAULT_TOTAL_NODES);
        assert_eq!(limits.validate(), Ok(()));

        let ceilings = GradientBoostingClassifierArtifactLimits {
            max_encoded_bytes: MAX_RETAINED_BYTES,
            max_retained_bytes: MAX_RETAINED_BYTES,
            max_decoder_scratch_bytes: MAX_DECODER_SCRATCH_BYTES,
            max_total_nodes: MAX_TOTAL_NODES,
        };
        assert_eq!(ceilings.validate(), Ok(()));

        let mut over = ceilings;
        over.max_encoded_bytes = MAX_RETAINED_BYTES + 1;
        assert_eq!(
            over.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_encoded_bytes"
            })
        );
        let mut over = ceilings;
        over.max_retained_bytes = MAX_RETAINED_BYTES + 1;
        assert_eq!(
            over.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_retained_bytes"
            })
        );
        let mut over = ceilings;
        over.max_decoder_scratch_bytes = MAX_DECODER_SCRATCH_BYTES + 1;
        assert_eq!(
            over.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_decoder_scratch_bytes"
            })
        );
        let mut over = ceilings;
        over.max_total_nodes = MAX_TOTAL_NODES + 1;
        assert_eq!(
            over.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_total_nodes"
            })
        );

        let zero = GradientBoostingClassifierArtifactLimits {
            max_encoded_bytes: 0,
            max_retained_bytes: 0,
            max_decoder_scratch_bytes: 0,
            max_total_nodes: 0,
        };
        assert_eq!(
            zero.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_encoded_bytes"
            })
        );
        let only_encoded = GradientBoostingClassifierArtifactLimits {
            max_encoded_bytes: 1,
            ..zero
        };
        assert_eq!(
            only_encoded.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec {
                field: "limits.max_retained_bytes"
            })
        );
    }

    #[test]
    fn sxcb_metadata_is_frozen() {
        assert_eq!(SXCB_MAGIC, *b"SXCB");
        assert_eq!(SXCB_VERSION, 1);
        assert_eq!(SXCB_ARTIFACT_DOMAIN, b"sxcb.artifact.v1\0");
    }

    #[test]
    fn adjacent_lambda_gamma_envelopes_f32() {
        let below = f32::from_bits(0x537f_ffff);
        let exact = f32::from_bits(0x5380_0000);
        let above = f32::from_bits(0x5380_0001);
        assert_eq!(2.0_f32.powi(40).to_bits(), exact.to_bits());

        let mut spec = valid32();
        spec.lambda = below;
        assert_eq!(spec.validate(), Ok(()));
        spec.lambda = exact;
        assert_eq!(spec.validate(), Ok(()));
        spec.lambda = above;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "lambda" })
        );

        let mut spec = valid32();
        spec.gamma = below;
        assert_eq!(spec.validate(), Ok(()));
        spec.gamma = exact;
        assert_eq!(spec.validate(), Ok(()));
        spec.gamma = above;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "gamma" })
        );

        let mut spec = valid32();
        spec.lambda = above;
        spec.gamma = above;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "lambda" })
        );
    }

    #[test]
    fn adjacent_lambda_gamma_envelopes_f64() {
        let below = f64::from_bits(0x58ef_ffff_ffff_ffff);
        let exact = f64::from_bits(0x58f0_0000_0000_0000);
        let above = f64::from_bits(0x58f0_0000_0000_0001);
        assert_eq!(2.0_f64.powi(400).to_bits(), exact.to_bits());

        let mut spec = valid64();
        spec.lambda = below;
        assert_eq!(spec.validate(), Ok(()));
        spec.lambda = exact;
        assert_eq!(spec.validate(), Ok(()));
        spec.lambda = above;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "lambda" })
        );

        let mut spec = valid64();
        spec.gamma = below;
        assert_eq!(spec.validate(), Ok(()));
        spec.gamma = exact;
        assert_eq!(spec.validate(), Ok(()));
        spec.gamma = above;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "gamma" })
        );

        let mut spec = valid64();
        spec.lambda = above;
        spec.gamma = above;
        assert_eq!(
            spec.validate(),
            Err(GradientBoostingClassifierError::InvalidSpec { field: "lambda" })
        );
    }
}
