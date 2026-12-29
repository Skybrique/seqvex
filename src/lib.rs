//! Seqvex — a streaming-first ML/RL framework for sequential, non-IID data.
//!
//! Seqvex provides observation and state-transition primitives, numerical
//! operations, preprocessing, execution support and model families for
//! sequential and other supported data regimes.
//!
//! Each model defines its learning, inference, state and failure behavior.
//! See `src/models/README.md` for public model paths and supported tasks.
//! Hardware placement and storage design remain separate concerns.
//!
//! The canonical development contract is `docs/DEVELOPMENT.md`.

#![forbid(unsafe_code)]

pub mod execution;
pub mod foundation;
pub mod models;
pub mod preprocessing;
