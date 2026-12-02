//! Shared numerical aggregation used by ensemble serving.
//!
//! The checked mean was originally private to regression bagging. It has one
//! neutral owner now because both the baggers and Extra Trees serve a forest
//! mean with the same signed-zero and cancellation contract.

mod mean;

pub use mean::MeanError;
pub(crate) use mean::{mean_f32, mean_f32_with, mean_f64, mean_f64_with};
