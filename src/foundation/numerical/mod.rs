//! Minimal numerical foundation.
//!
//! `statistics` holds the established `f64` primitives. `vector` and `linalg`
//! provide concrete `f32` and `f64` containers; the GRU uses the `f32` substrate.
//! `activations` remain scalar `f32`. `random` provides parameter-value and
//! bounded integer draws. Consumers select and order observations under
//! `docs/RANDOMNESS.md`. `narrowing` holds the private,
//! policy-neutral scalar `f64`→`f32` classification used by model serving
//! conversions; it does not own model-specific failure or underflow policy.
//! NarrowingError is defined in foundation::error::narrowing and re-exported
//! through numerical::narrowing; the scalar operation and successful outcome
//! classification remain numerical.
//! Statistics retain their established panic/IEEE contracts; container shape
//! errors use `DimensionMismatch`.

pub mod activations;
mod kernels;
pub mod linalg;
pub(crate) mod narrowing;
pub mod random;
pub mod statistics;
pub mod vector;

pub use activations::{sigmoid, tanh};
pub use linalg::{Matrix, Matrix64};
pub use random::{RandomError, RandomGenerator, UniformRange};
pub use statistics::{dot, mean, norm, online_mean, online_variance, sum, variance};
pub use vector::{Vector, Vector64};

pub use crate::foundation::error::shape::DimensionMismatch;
