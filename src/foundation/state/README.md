# State

> **Model and failure boundary:** execution/state support does not establish model training or completion; model users require the [mandatory training-to-inference contract](../../../docs/DEVELOPMENT.md#model-training-and-valid-inference--mandatory). Existing continuation/commit semantics below describe actual APIs, not permission to invent a new recovery policy. Missing or contradictory failure decisions must be raised to the maintainer under the [failure decision rule](../../../docs/DEVELOPMENT.md#calculation-failures-and-error-handling--mandatory); preserved state must not be labelled a prediction for a failed observation.

## Purpose

Defines the smallest explicit semantics for persistent state, state
transitions, and failure atomicity.

## Responsibility

- `StateModel` — the transition contract: current valid state + observation →
  candidate next state, or a classified failure.
- Single-observation execution (`process_one`).
- `process_batch` performs a strict ordered fold. It imposes no
  micro-batch size limit. Callers supply the input bounds.
  Algorithm-specific bounded grouping follows the
  [execution semantics](../../../ARCHITECTURE.md#63-optional-bounded-micro-batching).
- `process_stream` stops at the first model failure or counter
  overflow and preserves the committed prefix.
- `process_stream_continuing` reports individual model failures
  through the supplied callback. Failed updates do not commit.
  Later successful observations may commit. Counter overflow
  stops processing.

## Relationship to Seqvex

A successful `StateModel::update` produces a candidate next
state. The foundation `process_one` returns that candidate
to the caller, who decides whether to commit it. Ordered folds
and state-owning executors commit successful transitions
within their execution paths.
A failed transition leaves the previous valid state intact.
Earlier successful updates remain committed when a strict
ordered fold stops.

Where exposed, progress is scoped to a single invocation.
Single-observation APIs and successful strict folds do not return
a progress record. `attempted` counts
observations submitted to the transition, `committed` counts
successful updates and `failed` is their difference. Model
failure positions are zero-based within the invocation.
Counter capacity is checked before another observation is
pulled.

Foundation batch and stream failure results carry the committed
state, progress and cause. An executor retains its committed
state and reports progress and cause through its stream failure
result. A failed `StreamingExecutor::process_one` returns the
model error directly.

Callers must account for committed progress when deciding
whether and where to resume. These APIs do not provide
automatic rollback of earlier successful updates, durable
checkpointing or external publication guarantees.

See [state and failure semantics](../../../docs/DEVELOPMENT.md#6-state-and-failure-semantics),
[state integrity](../../../docs/FAILURE_AND_RECOVERY.md#7-state-integrity)
and [streaming after failure](../../../docs/FAILURE_AND_RECOVERY.md#9-streaming-semantics-after-failure).

## Inside

- `transition` — the `StateModel` contract and single-observation execution
  (`process_one`).
- `atomicity` — the canonical ordered fold, strict `process_batch` and
  `process_stream`, explicit `process_stream_continuing`, `StreamSummary`, and
  failure-preserving progress mapping. `RunMode` and the fold remain here; the
  internal `RunFailure` type is canonically defined in
  `foundation::error::execution`.

## Outside

- Recovery mechanisms (rollback, checkpointing, retry policy): deferred.
- Scheduling, parallelism, and device placement.
- Any concrete model, optimizer, or ML algorithm.

## Current tests / specification

- `tests/streaming.rs`
- `tests/state.rs`
- `tests/failure.rs`
- `tests/determinism.rs`

## Provisional mechanism (explicitly not frozen)

The scaffold represents a candidate next state as a returned value and does not
mutate the current state. This makes failure atomicity structural, but it is a
reference mechanism only. `docs/FAILURE_AND_RECOVERY.md` §16 keeps
"transactional versus in-place updates" deferred; a future mechanism
(copy-on-write, double buffering, rollback information, or in-place mutation
with rollback) must satisfy the same tests.

## Major deferred decisions

- Exact state-update mechanism, ownership, and storage.
- Retry/recovery policy and failure-policy API.
- Determinism guarantees across platforms.
