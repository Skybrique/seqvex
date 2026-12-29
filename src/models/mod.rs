//! Model namespace.
//!
//! Each model owns its learning contract. The foundation's
//! [`StateModel`](crate::foundation::state::StateModel) describes state transitions.
//! See `src/models/README.md` for public families and workflow guides.

pub(crate) mod aggregate;
pub mod ensemble;
pub mod linear;
pub mod neighbors;
pub mod recurrent;
pub mod trees;
