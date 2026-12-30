//! Private binary-classification implementation for gradient boosting.
//!
//! CG03 establishes the private module and the frozen classifier error
//! identities. Later classifier packages add their own modules here; public
//! re-exports from the parent `gradient_boosting` module are deferred to the
//! approved public-API package.

#[allow(dead_code)]
pub(crate) mod error;
