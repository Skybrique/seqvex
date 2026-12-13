//! Model namespace.
//!
//! Deliberately not a universal model trait: the foundation's `StateModel`
//! already expresses the stateful contract each model needs
//! (`docs/KILO_CONNECTOME_SPRINT_REVISED.md` §16).
//!
//! `recurrent` holds the stateful GRU slice. `linear` holds the linear-model
//! family (OLS, RLS and SGD). [`trees`] holds Decision Tree, Extra Trees, and
//! Gradient Boosting. `neighbors` holds the K-Nearest Neighbors model. See
//! `docs/ML_VERTICAL_SLICES.md`.

pub(crate) mod aggregate;
pub mod ensemble;
pub mod linear;
pub mod neighbors;
pub mod recurrent;
pub mod trees;
