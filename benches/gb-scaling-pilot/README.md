# Seqvex #139 Gradient Boosting scaling pilot

## Purpose and scientific scope

This directory contains the implementation of the Seqvex #139 exact-split
Gradient Boosting fit-scaling pilot: a controlled, evidence-bound way to
investigate how Gradient Boosting fit time and allocator-tracked peak memory
change with row count, feature count, boosting rounds and tree profile, and to
collect deterministic replay and optional profile-attribution observations.

The pilot does not modify the production learning algorithm, model API or
scoring semantics. It exercises the existing benchmark harness in
[`benches/gradient_boosting.rs`](../gradient_boosting.rs), preserves exact
splits, and records the workload configuration and validation outcome for every
attempt.

Implementation verification in this directory uses synthetic executables,
isolated filesystem roots and substituted external command boundaries. Passing
those tests establishes orchestration, evidence, containment and failure
behaviour only. It is not measured scientific evidence and does not establish
whether Histogram Boosting or any other algorithmic change is justified.
The accepted prefix-42 campaign (cells 01-42) measured periodic timing
(cells 03-26), periodic memory (cells 27-42) and legacy compatibility
(cells 01-02) on the original measured candidate and is terminal. No further benchmark
execution is authorized. Profiling (cells 43-46), replay (cells 47-50), live
host/attribution qualification, representative split-search attribution and
Histogram Boosting design decisions remain unexecuted and deferred. See the
issue-specific definitions and governing records in the repository-wide
[benchmarking guide](../../docs/BENCHMARK.md),
[development guide](../../docs/DEVELOPMENT.md) and
[failure and recovery guide](../../docs/FAILURE_AND_RECOVERY.md).

## Components and dependency direction

The maintained operational bundle is exactly four files:

| File | Responsibility |
|---|---|
| [`run-pilot.sh`](run-pilot.sh) | Thin launcher. Locates `python3` and executes `pilot.py` with `env -i LC_ALL=C LANG=C PATH=/usr/local/bin:/usr/bin:/bin` and `python3 -I -B -S`, preventing caller environment and bytecode interference. |
| [`pilot.py`](pilot.py) | CLI, bootstrap and source-bundle loading, fresh-verify candidate preparation, host/process observation, locking callers, capture and qualification orchestration, observation examination/output, and exit-class reporting. |
| [`evidence.py`](evidence.py) | Authoritative identity/serialization, campaign authority schemas, locks, immutable publication and durability primitives, attempt reservation/manifest validation, partial inventories, replacement policy, reconstruction/admission, raw-observation consumption and qualification receipt gates. |
| [`profile_parser.py`](profile_parser.py) | Standard-library-only profile parser: marker/metadata validation, structural and V2 reporting, raw normalization, binary/loss fixture validation and deterministic report output. It owns no campaign, lock or process policy. |

`pilot.py` validates the four operational files and their source identity,
reads their bytes into a candidate source bundle for fresh verification, and
explicitly loads `evidence.py` and `profile_parser.py` as Python modules.
`run-pilot.sh` is included in the operational source identity and source bundle
but is not loaded as a Python module. `README.md` and the `tests/` directory are
documentation/verification only and are excluded from the operational source
bundle, module loading, operational source hashing and candidate fingerprint
source-file membership.
`evidence.py` owns persisted authority policy; `pilot.py` owns operational
orchestration and live process boundaries; `profile_parser.py` owns parsing.
The standalone suites under [`tests/`](tests/) are maintained verification, not
part of the operational bundle.

Governance references: [architecture](../../ARCHITECTURE.md),
[feature development](../../FEATURE_DEVELOPMENT.md),
[contributing](../../CONTRIBUTING.md), [optimization](../../docs/OPTIMIZATION.md)
and [audit](../../docs/AUDIT.md). The approved Rev 4 technical design and
implementation plan are maintainer planning records outside this directory and
are intentionally not linked here.

## Acceptance status and capability classification

The maintainer accepted the prefix-42 evidence on 2026-12-26, including the
cell 29 procedural exception/missing diagnostic and the disclosed cell 27/28
retrospective limitations, and deferred profiling, replay and representative
split-search attribution. Cells 01-42 are terminal; no capture 43 or later
exists and no further benchmark execution is authorized. Local historical
ignored records (unavailable in a clean clone) are:

- Prefix-42 additive erratum:
  `target/gb-scaling-pilot-20261226-rev4-prefix42-local-erratum-0001-verification`
  (manifest SHA-256
  `c0b017f14a3601dd10b52b12730648196331dd798d3d2ecc9398edeb4653f42e`).
- Final scientific consolidation:
  `target/gb-scaling-pilot-20261226-rev4-prefix42-final-scientific-consolidation-0001-verification`
  (manifest SHA-256
  `fa236e75f0685b39f6d80cf78fb43134e4794285ef8046645d3e25474103af6a`).
- Option A delivery clarification:
  `target/gb-scaling-pilot-20261226-rev4-option-a-delivery-clarification-0001-verification`
  (manifest SHA-256
  `24f70c6fd9582870202a756ec0a86c865b76aa093471ba24a53113e9d7fd44ec`).
- Delivery harness correction:
  `target/gb-scaling-pilot-20261227-rev4-option-a-delivery-harness-correction-0001-verification`
  (manifest SHA-256
  `6a2eed10dfdc5e69c151a99b9e9c6dbc2342c5d911477050d205056d522f2b97`;
  focused diff SHA-256
  `77b6dddcfb02cb3bb826cd6759f0e7c84dd96df75c3c2c8393c1ba151fa4abfd`).
- Harness-correction hunk-count clarification:
  `target/gb-scaling-pilot-20261227-rev4-option-a-delivery-harness-correction-hunk-count-clarification-0001-verification`
  (manifest SHA-256
  `c769f3f356a3a830e43bab3a7838cc71546ceb5b24fe6bd14d816596e9792707`).

None of these ignored roots is tracked or present in a clean clone.

### Measured candidate and repository delivery harness provenance

Prefix-42 measurement attribution remains with the original measured candidate:
its harness is archived at
`target/gb-scaling-pilot-20261216-prefix42-phase-a-backup-0001/benches/gradient_boosting.rs`
(SHA-256
`f0eccccf21d5f1d1fb9679cfc39a5d372c2ff9c71839ec092b56fdab0d9e2729`),
and original candidate executables, fingerprint and source bundle remain bound
to those measured bytes (ordinary candidate executable SHA-256
`d7cf6a622812fadf12557fcefd5b42cdc63416f569215de32c997b64aa18fa4f`).

The repository delivery harness `benches/gradient_boosting.rs` has SHA-256
`37c95543e977c592641c55c38a5b76249eb808e2dd4b986902bdcadb1f9c08ce`.
It differs from the archived measured harness only by rustfmt layout in
profile/profile-validate output calls and two equivalent `while let` rewrites of
the V2 sentinel loops (10 unified-diff hunks; diff SHA-256
`77b6dddcfb02cb3bb826cd6759f0e7c84dd96df75c3c2c8393c1ba151fa4abfd`).
The rebuilt delivery ordinary release executable SHA-256 is
`282e6bb6e968d2d7fdd25e96b2d2bfe2315f4e874eda4c41877f0bd385b003fe`,
distinct from the original candidate executable. Non-measuring `fit` and
`mem-fit` `--dry-run` stdout for A and C matched the prior measured-candidate
verification byte-for-byte; this establishes identical dry-run output only,
not binary identity or measured-mode runtime equivalence. No new measurement is
claimed for the delivery revision.

Accepted periodic results are diagnostic whole-fit evidence only; they are not
production release guarantees, asymptotic-complexity proofs, numerical memory
ceilings or Histogram Boosting justification:

- Timing cells 03-26 (8 points, 24 fresh-process captures; legacy excluded):
  W1 A, W2 A and W2 C are unstable under the methodology `R > 1.20` rule;
  exploratory four-point slopes A `beta=1.0921860147375633`, C
  `beta=1.1066546136884707` are unsuitable for design decisions.
- Memory cells 27-42 (8 points x 2 independent repetitions): repetitions are
  identical across all 21 fields and RSS is `unavailable_not_measured`.
  Workload-specific `fixture_baseline_live` = `start_live` =
  `retained_after_old_drop_abs` values are W1 `345911`, W2 `1101623`,
  W3 `4124472`, W4 `8154936` bytes. `peak_fit_delta` (A/C) is W1
  `269895/209327`, W2 `811351/616431`, W3 `2887975/2174575`, W4
  `5641687/4239791` bytes; A-to-C reductions are 22.44%-24.85%;
  per-training-row incremental memory declines over W1-W4; logical retained
  bytes grow from `88536` to `127336` (A) and `71480` to `102200` (C).
  No numerical memory ceiling is claimed.
- Cell 29 is the accepted procedural exception: a pre-evidence relative-path
  invocation rejection was followed by the successful absolute-path invocation.
  The rejected invocation produced no campaign evidence, filesystem/path side
  effect or production release, and its diagnostic is missing (the retained
  temporary error capture is empty and no diagnostic is fabricated). No
  measurement was invalidated or repeated.
- Cells 27 and 28 production captures are valid. Original post-production
  tooling failures are preserved; retrospective associations are explicitly
  retrospective, lack contemporaneous post-run timestamp, immediate
  lock/survivor and final-workspace rechecks, and cell 28 pair reporting was
  deterministically recomputed from retained captures. Disclosed limitations
  are accepted; no contemporaneous observation was fabricated.
- `rendered_guard_valid=False unresolved_each_token=true` in effective B1
  preflights for cells 03-42 is a hardcoded diagnostic string; rendered
  procedures have zero unresolved tokens, pass bash/AST checks, contain the
  concrete bindings and executed successfully. See the local erratum.

| Capability | Status |
|---|---|
| Four-file operational bundle, harness periodic `fit`/`mem-fit` modes, evidence/locking/publication/reconstruction logic | Implemented and synthetically tested (112 methods); accepted prefix-42 measurements are attributed to the original measured candidate and archived harness; the operational bundle is unchanged and the post-measurement delivery harness revision is recorded separately above. |
| Process-lifecycle prerequisite guard, bounded final reap and centralized timeout group verification | Implemented and synthetically tested; controlled-host compatibility verified for the reviewed four-file operational bytes; no universal cross-host guarantee. |
| Legacy timing/memory cells 01-02 and periodic timing/memory cells 03-42 | Measured and accepted for diagnostic prefix-42; terminal. |
| Host/attribution qualification, live `perf`, `profile`/`profile-validate` modes and V1-V3 gates | Implemented and synthetically tested only; NOT operationally qualified. `PROFILE_EVENT` remains `pending-maintainer`; event availability, sysctls, export/loss behavior and attribution validation are unestablished. |
| Profile cells 43-46 and replay cells 47-50 | Deferred and unexecuted; outside prefix-42 authorization; no further benchmark execution authorized. |
| Representative split-search attribution and Histogram Boosting design | Unmeasured and deferred; periodic whole-fit scaling cannot establish representative target contribution; #130 quality gate remains separate. |

### External maintainer-record prerequisites and clean-clone limits

`verify` and approved-campaign operations require these ignored local
maintainer planning records under the caller's `--project-root` (normally the
repository root):

| Path | Expected SHA-256 | Role |
|---|---|---|
| `.kilo/plans/1797083295535-gb-exact-split-scaling-assessment.md` | `186b5c810d1bcfe1a7e7d739e26ba87dd95070282923901d9a50943ff9a6d70e` | Frozen design identity bound as `design_sha256`. The approved Rev 4 replacement design text and approval history are external maintainer issue records, not a workspace deliverable. |
| `.kilo/plans/1797776945689-gb-scaling-rev4-implementation-plan.md` | `a323fc9166380b196a0bd8eac85747126f8de52442329f3af9ca7be14a177f22` | Amended implementation plan bound as `plan_sha256`; its header records the in-place F1-F3 and U2-A1 amendments while retaining pending independent plan review and maintainer approval of the amended plan. |

`.kilo/*` is git-ignored. A clean clone contains neither file and `verify` or
campaign operations fail closed on missing, changed or mismatched records.
Materialize the exact external records at those paths/digests together with
their separate authoritative maintainer approval records before invoking those
commands; do not reconstruct, substitute or retrospectively approve missing
records. The external Revision 2 scientific methodology bytes
(SHA-256 `ef220d08f4621f81078a82d9c04424807f67dcbe4f08ebbd8b625555bf2c348b`)
and its maintainer approval record also live outside the tracked tree, as does
all accepted `target/` campaign evidence. The synthetic tests create temporary
synthetic project roots and do not require the real planning or campaign files.

## Supported operating environment

The operational workflow targets Linux with standard Python 3 (no third-party
Python packages):

- Cooperative filesystem behaviour: `O_NOFOLLOW`/`O_EXCL` publication, durable
  file and directory sync, atomic exclusive creation, and `fcntl.flock`
  campaign locking. Files are single-owner and single-writer per cooperative
  invocation.
- A cooperative same-UID, readable `/proc` process model for host quiescence,
  child identity capture (`/proc/<pid>/stat` PID/start time/PGID/SID) and
  process-group termination checks. This is not a host-wide supervisor or a
  race-free kernel identity service.
- A trusted local operator. Hashes, manifests and immutable publication detect
  inconsistency and accidental drift; they do not defend against coordinated
  rewriting or deletion by a same-privilege operator. Replacing the regular
  `writer.lock` path in place is not detectable without additional persistent
  authority.
- For candidate verification: a trusted local Rust toolchain through the
  account's `~/.cargo`/`~/.rustup` shims, an ELF build with GNU build IDs,
  and the repository's `Cargo.toml`/`Cargo.lock`/benchmark harness. The verifier
  compiles ordinary and symbolized benchmark executables; accepted campaign
  commands never rebuild or substitute binaries.
- For profiling and qualification: a local `perf` executable, a maintainer
  approved profile event, readable perf sysctls, a shell and documented Cargo
  profile expectations. No event is selected by this implementation.

### Process-lifecycle prerequisites

Managed child processes and direct subprocess helpers require the supported
Linux process-lifecycle environment. The prerequisite guard checks applicable
runtime conditions before the relevant work starts:

- **Structural startup assumptions:** the existing launcher starts a fresh
  isolated interpreter (`python3 -I -B -S`) under a controlled environment;
  fresh execution resets inherited caught handlers to default and clears
  inherited signal-action flags while preserving explicit `SIG_IGN`
  dispositions. Managed children start in their own session and process group
  and are waited for exclusively by the parent under this single-threaded
  ownership model.
- **Runtime conditions checked by the guard:** Linux; required process-group
  signalling primitives; default `SIGCHLD` disposition (not ignored, custom,
  unknown or unreadable); relevant `SigIgn`/`SigCgt` status evidence; readable
  and parseable self process metadata with matching PID, a live state and valid
  start/group/session fields; and a single thread (`Threads: 1`). Inspecting
  `SIGCHLD` through Python and observing one thread are supporting checks, not
  standalone proof of all kernel signal flags or exclusive child ownership.
- **Unsupported conditions:** non-Linux platforms, missing signalling
  primitives, unreadable or malformed process metadata, non-default `SIGCHLD`
  handling or status evidence, and multi-threaded execution are refused rather
  than normalized. A refusal is exit class 3
  (`process_lifecycle_prerequisites_unsupported`) with a specific
  `detail.reason`; see the diagnostic table under Failure and recovery.
- **Out of scope:** comprehensive prevention of PID-reuse races, arbitrary
  detached processes, hostile same-user activity, or host-wide process
  supervision. Controlled-host verification demonstrates compatibility on the
  observed environment; it does not make another platform or version a
  universal minimum requirement.

The guarded process-lifecycle implementation has been completed in the reviewed
operational source. Synthetic regression verification and controlled-host
lifecycle verification have been completed for those operational bytes, and
independent implementation review has passed. The maintainer accepted the
prefix-42 evidence (including the cell 29 procedural exception and disclosed
cell 27/28 retrospective limitations); no further benchmark execution or
qualification is authorized. Profiling, replay and representative
split-search attribution remain deferred.

`PROFILE_EVENT` remains `pending-maintainer`; host/attribution qualification
and profile work refuse until the maintainer approves an event. The supported
live host/perf combination, actual perf export/loss behaviour and event
availability have not been established by synthetic or lifecycle verification.
Profile cells 43-46 and replay cells 47-50 are unexecuted/deferred and outside
the prefix-42 delivery scope.

## Command reference and lifecycle

The command examples below are written for invocation from the repository root;
the launcher itself may be invoked from any working directory using its actual
path. All paths shown as
`<...>` are placeholders that the operator supplies; no operational values are
implied. Options use `--name value` or `--name=value`; flags take no value;
unknown, duplicate or positional arguments are rejected. Canonical sequence
IDs are two-digit `01`–`50`. Campaign roots (`--root`) must be absolute
canonical paths without symlink components; relative, non-normalized or
symlink-component roots are refused, as are roots containing control
characters.

Safe inspection commands (still require a complete validated campaign authority
and do not mutate authority state):

```text
benches/gb-scaling-pilot/run-pilot.sh status --root <campaign-root> [--observation-file <file>]
benches/gb-scaling-pilot/run-pilot.sh release --root <campaign-root> --plan-only [--observation-file <file>]
```

| Command | Options and prerequisites | Effect and refusal conditions |
|---|---|---|
| `verify` | `--root <fresh-campaign-root> [--project-root <absolute-repo-root>]` | Candidate-preparation phase requiring separate authorization before execution. Checks process-lifecycle prerequisites before candidate/root preparation side effects. Requires an absent/fresh root, trusted toolchain, clean hashes of the external ignored design/plan record files (`186b5c81...` and `a323fc91...` above), benchmark harness and Cargo manifest/lock, and buildable ordinary/symbolized bench binaries. Writes `candidate/` evidence and fingerprint/source bundle after ELF/build-ID/profile checks, dry runs and toolchain recording. Refuses clean clones lacking the external design/plan records, nonempty roots, source changes, profile mismatches, containment escape and build/verification failure. Never a live measurement command. |
| `preregister` | `--root DIR [--prefix-end N] [--captures-file FILE \| --capture CELL ...] [--criterion CODE ...]` | Requires a verified candidate; initial preregistration does not require a persisted preregistration or approval. Defaults: prefix end 42, the 50 built-in capture cells (`legacy` timing/memory; `timing` block/rows/profile; `memory` rows/profile/repetitions; `profile` and `replay` targets), and criteria `measurement_invalid`, `attempt_incomplete`. Accepts line-oriented capture files or repeated `--capture`; custom input must supply at least `--prefix-end` capture definitions. One-based sequence IDs are assigned canonically. Publishes immutable `preregistration.txt`. |
| `approve` | `--root DIR [--prefix-end N]` | Requires a validated candidate and persisted preregistration; binds the approval record (`RELEASE_APPROVED`) to the candidate fingerprint, source bundle and preregistration. If `--prefix-end` is supplied, it must equal the preregistration's approved prefix end; otherwise the persisted prefix end is used. No automatic approval is implied by verification. |
| `authorize` | `--root DIR --seq NN --prior-attempt ID --prior-evidence-binding VALUE --kind replace\|exclude_only --reason-code CODE --authorization-ref TEXT [--replacement-attempt ID] [--observation-file FILE]` | Requires an approved campaign and a preregistered closed criterion. `measurement_invalid` binds a structurally complete validated-invalid attempt manifest SHA; `attempt_incomplete` binds a partial-inventory SHA and a typed `no_valid_result_established` observation. `replace` requires an exact new `attempt-N`; `exclude_only` omits replacement and makes the cell terminal. Publishes an immutable authorization record. |
| `decision` | `--root DIR (--authorization-sha SHA \| --authorization-path PATH) [--observation-file FILE]` | Requires an existing campaign-bound authorization and any required observation evidence. Publishes an immutable decision record (`replace` or `exclude_only`). A consumed decision cannot be reused; interrupted replacement requires a new explicit authorization and decision. |
| `status` | `--root DIR [--observation-file FILE]` | Shared-lock read-only reconstruction. Reports assessment summary fields (`state`, prefix, unresolved cell, conflicts, authority errors, admissible/replacement candidates, terminal/exclusion status). Missing required observations remain indeterminate; no repair, retry, marker or evidence creation. |
| `release` | `--root DIR [--seq NN] [--attempt ID] [--observation-file FILE] [--observation-out FILE] [--plan-only] [--examine-incomplete]` | Ordinary explicit release acquires campaign then host locks, checks quiescence, admission, candidate/profile qualification and lifecycle prerequisites before reserving/capturing one cell; admission and terminal refusal ordering is preserved. `--plan-only` is read-only shared-lock planning. `--examine-incomplete --seq NN --attempt ID` is the supported non-launch manual examination operation for an existing supported incomplete attempt (see below). |
| `qualify-host` | `--root DIR` | Requires approved campaign, configured profile event, satisfied process-lifecycle prerequisites, locks and positive quiescence. Runs dry-run, a host capture, export/parser validation and timeout-control verification; publishes an immutable `host-qualification` receipt with `outcome=success\|failed\|incomplete`, or leaves refusal-only evidence with no receipt on operational/invocation refusal. Only `success` can satisfy the host gate. |
| `validate-attribution` | `--root DIR` | Requires approved campaign, configured profile event, satisfied process-lifecycle prerequisites, a passing host-qualification gate, locks and quiescence. Runs the symbolized `profile-validate` capture with exact perf/argv bindings and publishes an immutable `attribution-validation` receipt under the same outcome/refusal rules. |

Retired commands `reconcile`, `retry` and `decide` are refused with
`retired_command=<name>`, usage text and exit class 2; they never mutate a root.
Unknown commands and malformed invocations likewise exit class 2.

### Benchmark harness CLI behavior

The benchmark executable (`benches/gradient_boosting.rs`) is separate from the
pilot CLI and has its own release-mode interface:

- `timing` and `memory` are legacy compatibility modes and accept no options.
- `fit|mem-fit|replay --rows N --profile A|C [--dry-run]` selects the periodic
  or replay mode; `profile --rows N --profile A|C [--fits K] [--dry-run]` also
  accepts `--fits` (positive integer, default 30); `profile-validate --rows N
  --profile A|C [--dry-run]` runs the V2 sentinel validation path.
- `--profile` accepts `A`, `a`, `C` or `c`. Accepted row counts satisfy
  `N >= 8` (twice `min_samples_leaf`) and `N + 512 <= 1048576`; the CLI
  `pilot_rows_valid` check and mode-setup `config_for_rows` assertions enforce
  the same bounds. `--fits` is rejected outside `profile`. Missing, unknown or
  malformed arguments print usage and exit 2. Unlike the stricter pilot CLI,
  the harness parser does not reject repeated option flags (the last value wins).
- `--dry-run` is the documented non-measuring option. The legacy alias
  `--validate` is still accepted for all five pilot modes and has identical
  dry-run behavior; it is not a separate validation mode. Dry runs print
  workload/guard/verify markers and return before fit windows or memory
  observations; they emit no `gb_fit_window` or `gb_mem` measurement lines.
- Successful debug builds (`debug_assertions`) ignore CLI arguments and emit
  `gb_debug_smoke ...`; on Linux they additionally emit
  `gb_debug_smoke_clock mono_ns=... pid=... tid=...`. They return after the
  smoke and are not pilot measurement executables; use the release bench build
  from `cargo bench --locked --bench gradient_boosting --no-run`.
- `profile`, `profile-validate` and `replay` CLI paths are implemented and
  synthetically tested but operationally deferred/unqualified; cells 43-50 are
  unexecuted.

Pilot CLI argument behavior remains stricter: unknown, duplicate or positional
arguments are rejected, and `--name=value` or `--name value` forms are accepted
for valued options.

Process-lifecycle prerequisites are enforced at their applicable boundaries:

- `verify` checks them before candidate/root preparation side effects.
- `release` preserves admission and terminal ordering and checks them before
  capture reservation at the launch boundary; plan-only and manual
  examination paths do not launch a workload.
- `qualify-host`, `validate-attribution` and their probe paths enforce
  prerequisite checks before probe preparation and metadata work.
- Managed child spawn checks prerequisites before opening workload log
  descriptors; direct `subprocess.run` helpers retain their approved
  direct-child model and check prerequisites before launching.
- Authority publication operations (`preregister`, `approve`, `authorize`,
  `decision`) do not require a workload launch merely to publish authority
  records and are not blocked merely by the process-lifecycle guard. The
  lifecycle guard applies wherever an operation actually reaches a subprocess
  boundary, including applicable parser validation. `preregister` and `approve`
  remain authority-mutating; `authorize` and `decision` retain their existing
  prerequisite and evidence-validation requirements. `status` (which requires
  complete validated campaign authority) and `release --plan-only` preserve
  their read-only reconstruction and non-mutation semantics;
  `release --examine-incomplete` does not launch a measurement workload, while
  any parser subprocess it reaches retains lifecycle prerequisite checks.

Illustrative placeholders only — do not treat these as runnable values until
the required separate authorization is granted:

```text
# Synthetic/isolated test-style invocation forms (placeholders; from repo root)
benches/gb-scaling-pilot/run-pilot.sh preregister --root <campaign-root> \
  --prefix-end 42 \
  --criterion measurement_invalid --criterion attempt_incomplete

benches/gb-scaling-pilot/run-pilot.sh release --root <campaign-root> \
  --seq 01 --attempt attempt-1 --examine-incomplete \
  --observation-out <external-observation.json>

benches/gb-scaling-pilot/run-pilot.sh authorize --root <campaign-root> \
  --seq 01 --prior-attempt attempt-1 \
  --prior-evidence-binding <inventory-sha256> \
  --kind replace --reason-code attempt_incomplete \
  --authorization-ref '<operator-reference>' \
  --replacement-attempt attempt-2 \
  --observation-file <external-observation.json>
```

`--observation-out` may only name a new file outside the campaign root,
its `.qualification-probe`/`.build` sibling evidence areas, and protected
attempt/authority trees. It is non-authoritative; delivery failures are
structured and never announced as success.

## Evidence layout and interpretation

All generated evidence belongs to an explicitly chosen campaign root. Fresh
verification initializes the root and writes the candidate evidence.
Preregistration requires the validated candidate and does not require a prior
preregistration or approval; approval requires the persisted preregistration.
Commands that act on an approved campaign validate applicable source-bundle,
candidate, preregistration, approval and other authority bindings before
mutation. Read-only status requires a complete validated campaign authority for
shared-lock reconstruction and never mutates the root. Historical or old-format
roots are refused and never migrated, repaired or resumed. Do not manually edit,
delete or repair authority or measurement evidence.

Typical layout (`<root>` is the campaign root; build and probe siblings are
ignored operational evidence outside the root):

```text
<root>/
  writer.lock
  candidate/
    source-bundle.txt            # exact four-file operational bytes digest
    fingerprint.txt              # candidate identity/bindings
    build-metadata.txt           # checksummed candidate/toolchain/profile evidence
    build-evidence/              # raw cargo stdout/stderr, summary, manifest
  preregistration.txt            # immutable preregistration + capture cells + criteria
  RELEASE_APPROVED               # immutable campaign approval record
  authorizations/authorization-<sha>.txt
  decisions/decision-<sha>.txt
  qualification/host-qualification-<sha>.txt
  qualification/attribution-validation-<sha>.txt
  inventories/partial-inventory-<sha>.txt
  capture-<NN>/attempt-<N>/
    attempt-identity.txt
    command.txt stdout.log stderr.log start.txt child.txt end.txt exit-status.txt
    validation.txt               # when validation completed
    attempt.manifest             # immutable content-addressed completion manifest
<root>.build/                    # fresh candidate build target directories
<root>.qualification-probe/      # host/attribution probe evidence and archived refusals
```

Key distinctions:

- **Structural completeness**: required attempt artifacts and a valid immutable
  manifest exist with campaign/candidate/attempt bindings.
- **Scientific validity**: the capture output or profile parser validation
  produced a valid visible result (including valid-but-inconclusive outcomes)
  versus invalid or indeterminate evidence.
- **Durability / acknowledgement**: durable publication and re-establishment are
  verified independently of structural parsing; a structurally complete
  manifest whose durability cannot be confirmed is handled as a durability
  failure, not silently accepted or deleted.
- **Admission eligibility**: reconstructed from campaign authority, exact
  prefix/attempt evidence, validated predecessor bindings, any explicit
  replacement authorization/decision, and any required typed raw-result
  observation. Conflicts, post-gap states, predecessor drift, duplicate valid
  successes and incomplete replacement evidence refuse progression.

Attempt reservations and immutable identities are created before any child
launch. A surviving exclusive replacement reservation consumes its decision
and attempt identity even if later identity publication fails. Completion
manifests are published last. Raw artifacts/logs and partial inventories are
preserved on failure.

Profiling/probe evidence under `<root>.qualification-probe/` includes the exact
command, UTC bounds, exit status, raw perf exports/parser evidence and result.
Operational refusals produce a canonical refusal marker and structured error
without an immutable qualification receipt; explicit equivalent retry may
archive refusal-only evidence within the ignored probe area, while any
failed/incomplete receipt remains permanently conflicting for identical
applicability.

## Failure and recovery

CLI output uses stable `key=value` lines. Successful/report commands exit 0.
Usage/argument errors exit 2; policy/pre-admission/conflict/terminal refusals
exit 3; operational, durability, evidence or scientific-invalid outcomes exit 4.
Errors on stderr include `exit_class`, `error_code`, optional `error_message`
and `detail.*`. Representative structured reasons include
`process_lifecycle_prerequisites_unsupported`, `profile_event_pending_approval`,
`campaign_not_approved`, `host_not_quiescent`, `durability_unconfirmed`,
`qualification_failed`, `raw_result_observation_unverified`,
`observation_out_contained` and `observation_out_write_failed`.

A process-lifecycle prerequisite refusal is exit class 3 with
`error_code=process_lifecycle_prerequisites_unsupported` and a
`detail.reason` from the following categories:

| Reason | Meaning and operator guidance |
|---|---|
| `platform_unsupported` | The interpreter is not running on Linux. Use the supported Linux environment; the guard is not bypassed. |
| `signalling_primitives_missing` | Required process-group signalling primitives are unavailable or malformed. Use a supported Python/process environment; do not substitute another signalling path. |
| `proc_metadata_unavailable` | Required `/proc/self/status` or `/proc/self/stat` metadata is unreadable. Restore readable `/proc` visibility through a separately verified supported environment. |
| `proc_metadata_malformed` | Self process metadata is missing required fields, has a mismatched PID, invalid stat/state fields or invalid thread metadata. Inspect and use a supported process environment; preserve existing evidence. |
| `sigchld_ignored`, `sigchld_status_ignored` | `SIGCHLD` is ignored or the status mask indicates it is ignored, which conflicts with exclusive child reaping. Start through a clean supported launcher/process environment. |
| `sigchld_handler_unexpected`, `sigchld_status_caught` | `SIGCHLD` has an unexpected/custom/unknown handler or the status mask indicates it is caught. Use a fresh isolated interpreter without inherited or installed handlers. |
| `sigchld_disposition_unavailable` | The current `SIGCHLD` disposition could not be read. Confirm the interpreter/process environment and retry only through the supported procedure. |
| `threads_unsupported` | The interpreter is not single-threaded. Avoid threaded wrappers or embedding and launch a fresh isolated single-threaded interpreter. |

Inspect the reported reason, confirm supported startup and process conditions,
preserve existing evidence, and restore or select a separately verified
supported environment through the appropriate operational procedure. Do not
bypass the guard, automatically retry a measurement, or manually manipulate
campaign evidence.

Process-management failures use distinct structured outcomes:
`child_identity_indeterminate_no_signal`, `child_identity_changed_no_signal`,
`child_group_identity_indeterminate_no_signal`, `child_signal_failed` and
`child_reap_failed`. `child_reap_failed` carries `cause=reap_timeout` when the
bounded final reap after KILL times out, and `cause=wait_failed` when a
wait/reap operation fails; these paths preserve partial evidence and do not
issue further speculative signals or retry automatically. Unsafe or
indeterminate identity prevents speculative signalling. Indeterminate group
termination evidence in timeout-control qualification produces
`host_timeout_probe_state_indeterminate` refusal rather than a definitive
qualification receipt.

A lifecycle prerequisite refusal occurs before applicable preparation,
reservation, log creation or launch at that boundary; it does not promise
that no earlier filesystem changes occurred in every command (for example,
lock acquisition or read-only reconstruction may precede a release launch
check). Pre-launch refusal, interrupted execution, evidence validity,
committed progress, manual examination and replacement authorization remain
distinct; failures after launch preserve the partial attempts, logs and
inventories described below.

Failure handling is fail-closed and preserves evidence:

- Interrupted capture, timeout or nonzero child completion preserves partial
  logs/artifacts and a partial inventory, reports `capture_interrupted_indeterminate`
  (or a partial-evidence failure result), and requires explicit examination
  before any replacement.
- Incomplete reservation/identity or failed command publication leaves an
  immutable partial attempt; consumed reservations/decisions are never reused.
- Incomplete publication after a scientifically valid result preserves the
  visible valid result; replacement is blocked unless evidence supports a
  closed criterion.
- Invalid complete measurements may be replaced only through
  `measurement_invalid` using the manifest binding. Supported incomplete
  attempts may be examined only through `release --examine-incomplete`.

### Supported closed objective criteria

Only these two preregistered criteria may authorize later exclusion or
replacement in the initial scope:

1. **`measurement_invalid`** — a structurally complete, correctly bound attempt
   whose validated manifest declares invalid validation status and invalid
   outcome.
2. **`attempt_incomplete`** — a supported structurally incomplete attempt
   (`reserved_identity_missing` or `identity_present_manifest_missing`) with an
   exact immutable unchanged partial inventory, positive quiescence, no
   observation failures and a valid typed raw-result observation with
   `determination=no_valid_result_established`.

The typed raw-result observation is a non-persisted transport object with
canonical `schema=gb-scaling-pilot-raw-result-observation-v1`, `seq_id`,
`attempt_id`, `inventory_sha256`,
`determination=valid_visible_result|no_valid_result_established|indeterminate`,
`validator_identity` and `observed_utc`. The pilot's capture-kind-specific
examination validates the actual attempt evidence and emits it; the evidence
layer validates, binds and revalidates it at authorization, decision,
reconstruction, admission and post-durability revalidation.
`valid_visible_result` blocks replacement; indeterminate, malformed,
stale/changed or mismatched evidence refuses eligibility.
Incomplete-attempt examination never manufactures manifests/validation files or
rewrites attempt contents, and a genuine validator failure or contradictory
evidence remains indeterminate.

Valid slow, valid fast and valid-but-inconclusive measurements cannot be
selectively invalidated or replaced; only a distinct new explicit replacement
attempt may follow an objective exclusion/replacement decision. Duplicate valid
successes, post-gap captures, changed predecessors and unsupported historical
invalidation refuse without selection or history rewriting.

### Manual recovery and explicit replacement

For an existing supported incomplete attempt:

```text
benches/gb-scaling-pilot/run-pilot.sh release --root <campaign-root> \
  --seq <NN> --attempt <attempt-id> --examine-incomplete \
  --observation-out <external-observation.json>
```

This acquires exclusive campaign/host locks, requires positive quiescence,
records or revalidates the content-addressed partial inventory, performs
capture-kind-specific scientific examination, and emits an observation only for
`valid_visible_result` or `no_valid_result_established` (indeterminate returns
exit 4 with no observation). It does not launch a child, reserve an attempt, or
create authorization/decision records. A subsequent explicit `authorize` +
`decision` is required for replacement or exclusion-only terminal status; the
interrupted replacement itself requires a new decision. There is no automatic
retry, automatic replacement, automatic marker clearing or evidence repair
command. Observation output is non-authoritative and must remain outside
protected evidence trees.

## Qualification and profiling

Host qualification and attribution validation are independent profile gates;
passing one never implies the other. Cells 01–42 are legacy/timing/memory cells
and do not require profile qualification gates. Cells 43–46 are the built-in
profile cells and require the applicable qualification gates; cells 47–50 are
replay cells and do not implicitly require profile gates. All cells 43–50 remain
outside the prefix-42 authorization and require separate approval and scope
authorization before execution; prefix-42 completion never authorizes cell 43.

Both kinds bind campaign/root/approval/candidate/source-bundle/executable
identity, host identity, mandatory perf identity/version, approved event,
frequency and the exact command argv into immutable receipts with canonical
`outcome=success|failed|incomplete`. Only explicit `success` with exact
mandatory matching passes its gate. Any `failed` or `incomplete` receipt with
identical applicability permanently refuses that qualification context in the
same campaign; there is no latest-wins supersession or automatic recovery.
Multiple applicable successful receipts are allowed. Host and attribution gates
are kind-local; corrupt/unidentifiable records affect the affected kind, and
qualification does not block, advance or reclassify prefix 42.

### Managed process lifecycle

Managed workload and probe children are launched in a dedicated session and
process group. The pilot captures the child's PID, start time, process group
and session identity before reaping, then applies the configured execution
timeout:

1. A managed child starts in a new session/process group with direct exclusive
   stdout/stderr logs; the parent is the sole waiter under the supported
   single-threaded model.
2. The configured execution timeout is applied. On timeout, current identity
   is revalidated before sending TERM.
3. TERM receives a bounded ten-second grace period. If that grace expires,
   identity is revalidated again before eligible KILL escalation.
4. Waiting after KILL is also bounded to ten seconds. Both ten-second waits use
   the same shared termination-grace setting; the grace bound does not replace
   the configured execution timeout.
5. Failure to establish a safe, current signal target prevents speculative
   signalling. Reaped leaders are not subsequently targeted through stale
   numeric PID/PGID cleanup.
6. After a confirmed managed timeout reap, one centralized process-group/
   session termination verification runs. Normal successful completion does
   not incur that timeout-specific group scan.

Direct `subprocess.run` helpers used for tool, build and parser commands retain
their approved direct-child model and lifecycle prerequisite checks; they are
not managed process-group launches. There is no comprehensive runtime
supervisor or continuous measurement-time monitoring. Immediate group
termination verification and positive host quiescence before a subsequent
measured execution serve different purposes: verification classifies the
managed timeout group, while quiescence remains a separate admission
requirement using the cooperative scanner described below.

### Termination classification and timeout-control validation

Centralized verification reports one of three observable states:

- `terminated`: no live original-group/session member was found. Numeric PID
  reuse alone, without a relevant original-group member, does not establish a
  surviving original process or a failed timeout-control probe.
- `survivor`: a live original leader or same-group/session member was found;
  non-live zombie/dead states are not counted as live survivors.
- `indeterminate`: identity/membership evidence is missing, unreadable,
  ambiguous or otherwise unsafe to classify. Reused identity with ambiguous
  original/replacement membership is indeterminate.

The timeout-control consumer validates this centralized result before relying
on it. The applicable outcomes are:

| Outcome | Consequence |
|---|---|
| Ordinary interrupted capture | Partial attempt evidence remains preserved; existing reservation and manual recovery/examination semantics apply; no automatic retry or fabricated completion. |
| Genuine main host/attribution qualification interruption | May produce an immutable incomplete outcome under existing rules; applicable failed/incomplete receipt conflicts retain their existing permanent consequences. |
| Indeterminate or malformed timeout-control evidence | Structured `host_timeout_probe_state_indeterminate` refusal; no fabricated successful or failed determination and no definitive qualification receipt. |
| Positively established live timeout-control survivor | Genuine completed-negative timeout-control determination reported as `timeout_group_kill_failed`; scoped to timeout-control qualification, not a general failed qualification receipt for ordinary captures. |
| Verified timeout-control termination | Requires independently established timeout, identity, signal, confirmed reap and valid terminated evidence; successful timeout-control alone does not establish the complete host qualification gate. |

Operational/invocation/permission failures before a completed determination
produce structured refusal evidence (including a canonical refusal marker)
without fabricating a failed outcome. An explicit equivalent retry may archive
that refusal-only evidence and reuse the deterministic probe location with
identical argv; definitive failed/incomplete receipt conflicts remain permanent
as described above. Unknown identity, signal or termination state fails closed.
Surviving probe or capture processes recognized by the existing signature-based
quiescence scanner (for example shell/sleep processes with probe-directory
descriptors or campaign/probe working-directory evidence, and recognized
harness/perf signatures) remain visible under the cooperative process model.
That signature-based quiescence check is distinct from immediate managed-group
termination verification and does not imply generic descendant detection
outside the cooperative model. Controlled-host lifecycle verification validated
genuine termination records produced by the managed lifecycle cases; it did not
run operational qualification.

Live qualification requires the maintainer-approved event, satisfied
process-lifecycle prerequisites, actual host/perf availability and export/loss
compatibility. The guarded lifecycle implementation and controlled-host
compatibility are verified for the reviewed operational bytes. The prefix-42
timing/memory campaign was separately authorized, executed, reviewed and
accepted; live host/attribution qualification, profiling, replay, profile cells
43-46, replay cells 47-50 and representative split-search attribution remain
unexecuted and deferred. No further benchmark execution is authorized.

## Testing and limitations

Run the isolated synthetic suites from the repository root with bytecode
disabled and warnings visible. Use fresh temporary directories and keep them
outside the campaign roots:

```bash
export TMPDIR="$(mktemp -d)"
export GB_REV4_GROUP_A_CORRECTION_0003_SYNTHETIC_ROOT="$(mktemp -d)"
python3 -B -W always -m unittest -v benches/gb-scaling-pilot/tests/test_evidence.py
python3 -B -W always -m unittest -v benches/gb-scaling-pilot/tests/test_profile_parser.py
python3 -B -W always -m unittest -v benches/gb-scaling-pilot/tests/test_pilot.py
```

`GB_REV4_GROUP_A_CORRECTION_0003_SYNTHETIC_ROOT` underpins the evidence
suite's fixture-lifecycle cleanup coverage; it is retained as the stable test
interface name. With both variables set to fresh temporary directories, the
three suites currently produce **112 passing methods**: evidence 57, pilot 43
and profile parser 12, with **0 failures and 0 skips** (verified on Python
3.14.6 and system Python 3.12.3 with CI-style `PATH=/usr/bin:/bin`). If
`GB_REV4_GROUP_A_CORRECTION_0003_SYNTHETIC_ROOT` is left unset, one
fixture-lifecycle evidence test is conditionally skipped (56 passed, 1
skipped); set the documented temporary roots for full coverage. `TMPDIR`
selects the pilot suite's temporary root. The suites use only the Python
standard library (supports Python 3.12+) and do not read or modify campaign
evidence, operational locks, `.kilo/plans`, or the real `target/` campaign.

The suites cover unit/schema/durability/fault-injection cases, synthetic
filesystem and process boundary substitution, isolated harmless subprocess
integration and the profile parser. `test_pilot.py` covers bootstrap,
verify/build/profile containment, locks/quiescence, admission, failure
preservation, manual examination, qualification outcome/retry/conflict handling,
lifecycle prerequisite guard and placement, timeout process identity/group
termination, bounded final reap, centralized termination verification,
corrected termination-result validation and observation output safety.
`test_pilot.py` synthesizes its own temporary project/campaign roots, so it
does not require the ignored `.kilo/plans` records; real `verify` and campaign
commands still require those external records as documented above.

The repository CI adds one isolated `python-synthetic` job that runs these
three suites with fresh `mktemp -d` roots and no bytecode; existing Rust CI
jobs are unchanged. The suite counts are maintenance verification, not a
permanent test-count guarantee.

### Reviewed regression and controlled-host checkpoint

The reviewed implementation checkpoint has **112 passing test methods**: pilot
43, evidence 57, profile parser 12, with no failed or skipped tests when the
documented temporary roots are set. Coverage includes lifecycle prerequisite
refusals and placement, bounded TERM/KILL/final-reap behavior, centralized
group verification, malformed/contradictory termination-result validation and
refusal/retry paths.

Controlled-host lifecycle verification was separately authorized and completed
against the reviewed operational bytes using the isolated interpreter startup
contract and harmless harness-owned children. It demonstrated fresh
startup/prerequisite success, actual child waitability and parent reaping,
verified TERM, the actual
ten-second grace and KILL escalation, bounded final reap, surviving
original-group descendant detection, unrelated sentinel isolation, synthetic
lock-descriptor non-inheritance, unsupported configuration refusal, genuine
process-group records accepted by the corrected validation helper, and verified
cleanup of owned harmless fixtures. The observed environment was Ubuntu 24.04.4
LTS, Linux `6.18.58.1-microsoft-standard-WSL2`, Python 3.14.6 on x86_64; this is
observed compatibility evidence, not a claim of universal support or a
mandatory exact version pin beyond the approved contract. The production
operational launcher itself and real qualification commands were not executed
in that verification.

Synthetic verification remains appropriate for artificial PID reuse, malformed
or contradictory termination records, forced final-reap timeout, injected
wait/reap errors, artificial signal-operation failures, malformed or
inaccessible process metadata, and other unsafe or nondeterministic scenarios.
Real-host signature-based quiescence scanning was not separately exercised
during the lifecycle verification experiment; its applicable synthetic/static
verification remains distinct.

The synthetic substitutions and controlled-host lifecycle verification alone
do not establish live measurement or qualification:

- Real Cargo/rustc builds, ELF artifact checks and non-measuring dry-run harness
  behavior were established separately through earlier authorized verification
  and delivery regression checks, not by the synthetic suites. Non-measuring
  `fit`/`mem-fit --dry-run` paths for A and C were confirmed deterministic with
  no measured windows and no campaign mutation. The original measured-candidate
  ordinary executable SHA-256 is
  `d7cf6a622812fadf12557fcefd5b42cdc63416f569215de32c997b64aa18fa4f`; the
  post-measurement delivery correction rebuilt it as SHA-256
  `282e6bb6e968d2d7fdd25e96b2d2bfe2315f4e874eda4c41877f0bd385b003fe`.
  Dry-run stdout matched the prior verification, but binary identity and
  measured-mode runtime equivalence are not claimed (see the provenance note
  above).
- Live `perf` execution, event availability, sysctl/policy state, actual
  export/loss behaviour, host/attribution qualification and profile/replay cells
  43-50 remain unestablished/deferred; `PROFILE_EVENT` remains
  `pending-maintainer` and no live qualification or further benchmark execution
  is authorized.
- Real campaign execution and periodic timing/memory measurements exist only
  for the accepted terminal prefix-42 evidence in ignored local `target/`
  roots; a clean clone does not contain them, the retrospective limitations
  remain accepted, and no replay results, profile attribution conclusions or
  Histogram Boosting decision are established.
- Real-host signature-based quiescence scanning or universal race-free process
  identity and supervision are not established by synthetic or controlled-host
  lifecycle verification.

### Evidence renewal and safe cleanup

Controlled-host lifecycle evidence applies to the reviewed operational source
bytes and tested environment. Reconsider and renew it as required after changes
to operational source or launcher, interpreter/Python build or relevant
standard library, kernel/WSL2 environment, `/proc` behavior or visibility,
signal environment or inherited disposition, UID/security/process-isolation
environment, or PID namespace or other relevant lifecycle assumptions.
Documentation-only README changes do not alter the four-file operational source
bundle because `README.md` is an allowed regular non-symlink documentation file
excluded from operational identity.

Controlled verification cleanup must target only verified-owned harmless
fixtures with preserved identity safeguards; use bounded fixture lifetimes and
controlled observation; never use broad process-name or stale numeric-PID
cleanup and never signal after a confirmed leader reap. If ownership or identity
becomes uncertain, stop affected signalling, preserve evidence, allow bounded
fixtures to expire safely and report the condition rather than guessing or
bypassing identity checks.

Known cooperative limitations include regular `writer.lock` path replacement,
adversarial or coordinated same-user rewriting, descendant processes that
deliberately detach from the original session, and the absence of a host-wide
process supervisor. Detected inconsistencies and unavailable required evidence
produce structured refusal where applicable, but these mechanisms assume a
trusted local operator and cooperative filesystem/process environment:
coordinated same-user rewriting and complete deletion are outside the supported
integrity guarantees, replacement of a regular `writer.lock` at the same path is
not reliably detectable under the existing model, and cooperative process
observation does not establish comprehensive host supervision or race-free
identity. Maintainer accepted the prefix-42 evidence with its disclosed
exceptions/limitations and deferred profiling, replay and representative
split-search attribution; final repository delivery acceptance remains separate
from execution authorization. No further benchmark, qualification, profiling,
replay or cells 43-50 execution is authorized. None of these limitations grants
execution authorization or bypasses the lifecycle guard.
