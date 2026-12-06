//! Dense numeric feature-row access for the two native profiles.

use crate::foundation::numerical::{Vector, Vector64};

/// A feature row readable at a requested width.
pub(crate) trait FeatureRow<T: Copy> {
    /// Row width.
    fn width(&self) -> usize;
    /// Feature at `index`.
    fn feature(&self, index: usize) -> T;
}

impl FeatureRow<f32> for Vector {
    fn width(&self) -> usize {
        self.len()
    }

    fn feature(&self, index: usize) -> f32 {
        self.as_slice()[index]
    }
}

impl FeatureRow<f64> for Vector64 {
    fn width(&self) -> usize {
        self.len()
    }

    fn feature(&self, index: usize) -> f64 {
        self.as_slice()[index]
    }
}
