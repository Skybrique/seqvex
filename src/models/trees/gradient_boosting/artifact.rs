//! SXGB v1 artifact encoding and candidate-only restore.
//!
//! Encoding is little-endian. The trailing 32 bytes are
//! `SHA-256(b"sxgb.artifact.v1\0" || every preceding byte)`. Import validates a
//! complete candidate before returning it; a failure never replaces anything the
//! caller already holds. Profile B/C restore reads only the stored `f32` bits and
//! never reconstructs an original Profile A value.

use std::mem::size_of;

#[cfg(test)]
use std::cell::Cell;

use sha2::{Digest, Sha256};

use crate::models::trees::decision_tree::{
    DecisionTree, DecisionTree64, DecisionTreeNode, DecisionTreeNode64,
};

use super::build::Profile;
use super::error::{
    ArtifactField, GradientBoostingArtifactError, GradientBoostingError, ServingField,
    ServingProfile,
};
use super::fit::{GradientBoosting, GradientBoosting64, retained_bytes_for};
use super::spec::{
    DEFAULT_RETAINED_BYTES, DEFAULT_TOTAL_NODES, DEFAULT_WORKSPACE_BYTES,
    MAX_DECODER_SCRATCH_BYTES, MAX_DEPTH, MAX_FEATURES, MAX_PREDICTIONS, MAX_RETAINED_BYTES,
    MAX_ROUNDS, MAX_TOTAL_NODES,
};
use super::validate::{ArtifactNodeView, validate_preorder};

/// Exact artifact magic.
pub const SXGB_MAGIC: [u8; 4] = *b"SXGB";
/// Supported schema version.
pub const SXGB_VERSION: u16 = 1;
/// Exact SHA-256 domain for the trailing artifact id.
pub const SXGB_ARTIFACT_DOMAIN: &[u8] = b"sxgb.artifact.v1\0";

const PROFILE_A: u8 = 0;
const PROFILE_B: u8 = 1;
const PROFILE_C: u8 = 2;
const ID_BYTES: usize = 32;
const HEADER_WITHOUT_ID: usize = 4 + 2 + 1 + 1 + 4 + 4 + 4;

/// Independent import resource limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradientBoostingArtifactLimits {
    /// Maximum accepted `bytes.len()`.
    pub max_encoded_bytes: usize,
    /// Maximum decoded immutable model bytes.
    pub max_retained_bytes: usize,
    /// Maximum temporary decoder storage.
    pub max_decoder_scratch_bytes: usize,
    /// Maximum cumulative stored nodes.
    pub max_total_nodes: usize,
}

impl Default for GradientBoostingArtifactLimits {
    fn default() -> Self {
        Self {
            max_encoded_bytes: DEFAULT_RETAINED_BYTES,
            max_retained_bytes: DEFAULT_RETAINED_BYTES,
            max_decoder_scratch_bytes: DEFAULT_WORKSPACE_BYTES,
            max_total_nodes: DEFAULT_TOTAL_NODES,
        }
    }
}

impl GradientBoostingArtifactLimits {
    /// Validates the limits against the hard ceilings.
    pub fn validate(&self) -> Result<(), GradientBoostingError> {
        if self.max_encoded_bytes == 0 || self.max_encoded_bytes > MAX_RETAINED_BYTES {
            return Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_encoded_bytes",
            });
        }
        if self.max_retained_bytes == 0 || self.max_retained_bytes > MAX_RETAINED_BYTES {
            return Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_retained_bytes",
            });
        }
        if self.max_decoder_scratch_bytes == 0
            || self.max_decoder_scratch_bytes > MAX_DECODER_SCRATCH_BYTES
        {
            return Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_decoder_scratch_bytes",
            });
        }
        if self.max_total_nodes == 0 || self.max_total_nodes > MAX_TOTAL_NODES {
            return Err(GradientBoostingError::InvalidSpec {
                field: "limits.max_total_nodes",
            });
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Header {
    feature_dimension: usize,
    rounds: usize,
    max_predictions: usize,
    profile: ServingProfile,
}

struct Decoded<P: ArtifactScalar> {
    header: Header,
    initial_score: P,
    trees: Vec<P::Tree>,
    retained_bytes: usize,
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], end: usize) -> Self {
        Self { bytes, pos: 0, end }
    }

    fn at(bytes: &'a [u8], start: usize, end: usize) -> Self {
        Self {
            bytes,
            pos: start,
            end,
        }
    }

    fn remaining(&self) -> usize {
        self.end.saturating_sub(self.pos)
    }

    fn take(&mut self, needed: usize) -> Result<&'a [u8], GradientBoostingError> {
        let available = self.remaining();
        if needed > available {
            return Err(GradientBoostingError::ArtifactTruncated { needed, available });
        }
        let start = self.pos;
        self.pos += needed;
        Ok(&self.bytes[start..self.pos])
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], GradientBoostingError> {
        let mut out = [0_u8; N];
        out.copy_from_slice(self.take(N)?);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, GradientBoostingError> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, GradientBoostingError> {
        Ok(u16::from_le_bytes(self.array::<2>()?))
    }

    fn u32(&mut self) -> Result<u32, GradientBoostingError> {
        Ok(u32::from_le_bytes(self.array::<4>()?))
    }
}

trait ArtifactScalar: Profile {
    const ENCODED_SIZE: usize;

    fn read_le(reader: &mut Reader<'_>) -> Result<Self, GradientBoostingError>;
}

impl ArtifactScalar for f64 {
    const ENCODED_SIZE: usize = 8;

    fn read_le(reader: &mut Reader<'_>) -> Result<Self, GradientBoostingError> {
        Ok(f64::from_le_bytes(reader.array::<8>()?))
    }
}

impl ArtifactScalar for f32 {
    const ENCODED_SIZE: usize = 4;

    fn read_le(reader: &mut Reader<'_>) -> Result<Self, GradientBoostingError> {
        Ok(f32::from_le_bytes(reader.array::<4>()?))
    }
}

#[cfg(test)]
thread_local! {
    static FAIL_NEXT_RESERVATION: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
fn arm_reservation_failure() -> ReservationFailureGuard {
    FAIL_NEXT_RESERVATION.with(|flag| flag.set(true));
    ReservationFailureGuard
}

#[cfg(test)]
struct ReservationFailureGuard;

#[cfg(test)]
impl Drop for ReservationFailureGuard {
    fn drop(&mut self) {
        FAIL_NEXT_RESERVATION.with(|flag| flag.set(false));
    }
}

fn reserve_exact<T>(vec: &mut Vec<T>, additional: usize) -> Result<(), GradientBoostingError> {
    #[cfg(test)]
    if FAIL_NEXT_RESERVATION.with(|flag| flag.replace(false)) {
        return Err(GradientBoostingError::AllocationFailed);
    }
    vec.try_reserve_exact(additional)
        .map_err(|_| GradientBoostingError::AllocationFailed)
}

fn profile_from_byte(byte: u8) -> Option<ServingProfile> {
    match byte {
        PROFILE_A => Some(ServingProfile::A),
        PROFILE_B => Some(ServingProfile::B),
        PROFILE_C => Some(ServingProfile::C),
        _ => None,
    }
}

fn profile_to_byte(profile: ServingProfile) -> u8 {
    match profile {
        ServingProfile::A => PROFILE_A,
        ServingProfile::B => PROFILE_B,
        ServingProfile::C => PROFILE_C,
    }
}

fn usize_from_u32(value: u32, field: &'static str) -> Result<usize, GradientBoostingError> {
    usize::try_from(value).map_err(|_| GradientBoostingError::ArtifactCount {
        field,
        value: value as usize,
        limit: usize::MAX,
    })
}

fn read_header<P: ArtifactScalar>(
    reader: &mut Reader<'_>,
    expected: ServingProfile,
) -> Result<(Header, P), GradientBoostingError> {
    if reader.take(4)? != SXGB_MAGIC {
        return Err(GradientBoostingError::InvalidArtifactMagic);
    }
    let version = reader.u16()?;
    if version != SXGB_VERSION {
        return Err(GradientBoostingError::UnsupportedVersion {
            found: version,
            supported: SXGB_VERSION,
        });
    }
    let profile_byte = reader.u8()?;
    let stored =
        profile_from_byte(profile_byte).ok_or(GradientBoostingError::ArtifactProfileMismatch {
            expected,
            found: profile_byte,
        })?;
    if stored != expected {
        return Err(GradientBoostingError::ArtifactProfileMismatch {
            expected,
            found: profile_byte,
        });
    }
    let flags = reader.u8()?;
    if flags != 0 {
        return Err(GradientBoostingError::ArtifactFlags { flags });
    }
    let feature_dimension = usize_from_u32(reader.u32()?, "feature_dimension")?;
    if feature_dimension == 0 || feature_dimension > MAX_FEATURES {
        return Err(GradientBoostingError::ArtifactCount {
            field: "feature_dimension",
            value: feature_dimension,
            limit: MAX_FEATURES,
        });
    }
    let rounds = usize_from_u32(reader.u32()?, "rounds")?;
    if rounds == 0 || rounds > MAX_ROUNDS {
        return Err(GradientBoostingError::ArtifactCount {
            field: "rounds",
            value: rounds,
            limit: MAX_ROUNDS,
        });
    }
    let max_predictions = usize_from_u32(reader.u32()?, "max_predictions")?;
    if max_predictions == 0 || max_predictions > MAX_PREDICTIONS {
        return Err(GradientBoostingError::ArtifactCount {
            field: "max_predictions",
            value: max_predictions,
            limit: MAX_PREDICTIONS,
        });
    }
    let initial_score = P::read_le(reader)?;
    Ok((
        Header {
            feature_dimension,
            rounds,
            max_predictions,
            profile: stored,
        },
        initial_score,
    ))
}

fn scan_layout<P: ArtifactScalar>(
    reader: &mut Reader<'_>,
    rounds: usize,
    max_total_nodes: usize,
) -> Result<(usize, usize), GradientBoostingError> {
    let scalar = P::ENCODED_SIZE;
    let mut total = 0_usize;
    let mut max_round = 0_usize;
    for round in 0..rounds {
        let node_count = usize_from_u32(reader.u32()?, "node_count")?;
        let remaining = max_total_nodes.saturating_sub(total);
        if node_count == 0 || node_count > remaining {
            return Err(GradientBoostingError::ArtifactCount {
                field: "node_count",
                value: node_count,
                limit: remaining,
            });
        }
        total += node_count;
        max_round = max_round.max(node_count);
        for node in 0..node_count {
            let tag = reader.u8()?;
            match tag {
                0 => {
                    reader.take(4)?;
                    reader.take(scalar)?;
                    reader.take(4)?;
                    reader.take(4)?;
                }
                1 => {
                    reader.take(scalar)?;
                }
                other => {
                    return Err(GradientBoostingError::ArtifactNodeTag {
                        round,
                        node,
                        tag: other,
                    });
                }
            }
        }
    }
    Ok((total, max_round))
}

enum RawNode<T> {
    Split {
        feature: usize,
        threshold: T,
        left: usize,
        right: usize,
    },
    Leaf {
        delta: T,
    },
}

fn read_raw_node<P: ArtifactScalar>(
    reader: &mut Reader<'_>,
    round: usize,
    node: usize,
) -> Result<RawNode<P>, GradientBoostingError> {
    let tag = reader.u8()?;
    match tag {
        0 => {
            let feature = usize_from_u32(reader.u32()?, "feature")?;
            let threshold = P::read_le(reader)?;
            let left = usize_from_u32(reader.u32()?, "left")?;
            let right = usize_from_u32(reader.u32()?, "right")?;
            Ok(RawNode::Split {
                feature,
                threshold,
                left,
                right,
            })
        }
        1 => Ok(RawNode::Leaf {
            delta: P::read_le(reader)?,
        }),
        other => Err(GradientBoostingError::ArtifactNodeTag {
            round,
            node,
            tag: other,
        }),
    }
}

fn validate_topology<P: ArtifactScalar>(
    bytes: &[u8],
    data_start: usize,
    body_end: usize,
    rounds: usize,
    dimension: usize,
) -> Result<(), GradientBoostingError>
where
    P::Node: ArtifactNodeView,
{
    let mut reader = Reader::at(bytes, data_start, body_end);
    let mut staging: Vec<P::Node> = Vec::new();
    for round in 0..rounds {
        let node_count = usize_from_u32(reader.u32()?, "node_count")?;
        staging.clear();
        reserve_exact(&mut staging, node_count)?;
        for node_index in 0..node_count {
            let node = match read_raw_node::<P>(&mut reader, round, node_index)? {
                RawNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => P::make_split(feature, threshold, left, right),
                RawNode::Leaf { delta } => P::make_leaf(delta),
            };
            staging.push(node);
        }
        validate_preorder(&staging, dimension)?;
    }
    Ok(())
}

fn validate_deltas<P: ArtifactScalar>(
    bytes: &[u8],
    data_start: usize,
    body_end: usize,
    rounds: usize,
    profile: ServingProfile,
) -> Result<(), GradientBoostingError> {
    let mut reader = Reader::at(bytes, data_start, body_end);
    for round in 0..rounds {
        let node_count = usize_from_u32(reader.u32()?, "node_count")?;
        for node_index in 0..node_count {
            match read_raw_node::<P>(&mut reader, round, node_index)? {
                RawNode::Split { .. } => {}
                RawNode::Leaf { delta } => {
                    if !delta.is_finite() {
                        return Err(GradientBoostingError::ArtifactNonFinite {
                            round,
                            node: Some(node_index),
                            field: ArtifactField::Leaf,
                        });
                    }
                    if delta.abs() > P::target_limit() {
                        return Err(GradientBoostingError::ServingEnvelopeExceeded {
                            profile,
                            field: ServingField::Leaf,
                            round,
                            value: delta.to_f64(),
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

fn validate_thresholds<P: ArtifactScalar>(
    bytes: &[u8],
    data_start: usize,
    body_end: usize,
    rounds: usize,
) -> Result<(), GradientBoostingError> {
    let mut reader = Reader::at(bytes, data_start, body_end);
    for round in 0..rounds {
        let node_count = usize_from_u32(reader.u32()?, "node_count")?;
        for node_index in 0..node_count {
            match read_raw_node::<P>(&mut reader, round, node_index)? {
                RawNode::Split { threshold, .. } => {
                    if !threshold.is_finite() {
                        return Err(GradientBoostingError::ArtifactNonFinite {
                            round,
                            node: Some(node_index),
                            field: ArtifactField::Threshold,
                        });
                    }
                }
                RawNode::Leaf { .. } => {}
            }
        }
    }
    Ok(())
}

fn build_trees<P: ArtifactScalar>(
    bytes: &[u8],
    data_start: usize,
    body_end: usize,
    rounds: usize,
    dimension: usize,
) -> Result<Vec<P::Tree>, GradientBoostingError> {
    let mut reader = Reader::at(bytes, data_start, body_end);
    let mut trees: Vec<P::Tree> = Vec::new();
    reserve_exact(&mut trees, rounds)?;
    let mut staging: Vec<P::Node> = Vec::new();
    for round in 0..rounds {
        let node_count = usize_from_u32(reader.u32()?, "node_count")?;
        staging.clear();
        reserve_exact(&mut staging, node_count)?;
        for node_index in 0..node_count {
            let node = match read_raw_node::<P>(&mut reader, round, node_index)? {
                RawNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => P::make_split(feature, threshold, left, right),
                RawNode::Leaf { delta } => P::make_leaf(delta),
            };
            staging.push(node);
        }
        let nodes = std::mem::take(&mut staging);
        trees.push(P::make_tree(dimension, nodes));
    }
    if reader.pos != body_end {
        return Err(GradientBoostingError::TrailingBytes {
            count: body_end - reader.pos,
        });
    }
    Ok(trees)
}

fn scratch_upper_bound<P: ArtifactScalar>(max_round_nodes: usize) -> Option<usize> {
    max_round_nodes
        .checked_mul(size_of::<P::Node>())?
        .checked_add((MAX_DEPTH + 3).checked_mul(size_of::<(usize, usize, usize)>())?)?
        .checked_add(size_of::<Sha256>())?
        .checked_add(ID_BYTES)
}

fn retained_upper_bound<P: ArtifactScalar>(rounds: usize, total_nodes: usize) -> Option<usize> {
    P::MODEL_FIXED_BYTES
        .checked_add(rounds.checked_mul(size_of::<P::Tree>())?)?
        .checked_add(total_nodes.checked_mul(P::node_size())?)
}

fn import_model<P: ArtifactScalar>(
    bytes: &[u8],
    expected: ServingProfile,
    limits: GradientBoostingArtifactLimits,
) -> Result<Decoded<P>, GradientBoostingError>
where
    P::Node: ArtifactNodeView,
{
    limits.validate()?;
    if bytes.len() > limits.max_encoded_bytes {
        return Err(GradientBoostingError::EncodedCapExceeded {
            bytes: bytes.len(),
            limit: limits.max_encoded_bytes,
        });
    }
    if bytes.len() < ID_BYTES {
        return Err(GradientBoostingError::ArtifactTruncated {
            needed: ID_BYTES,
            available: bytes.len(),
        });
    }
    let body_end = bytes.len() - ID_BYTES;
    let mut reader = Reader::new(bytes, body_end);

    let (header, initial_score) = read_header::<P>(&mut reader, expected)?;
    let data_start = reader.pos;
    let (total_nodes, max_round_nodes) =
        scan_layout::<P>(&mut reader, header.rounds, limits.max_total_nodes)?;
    if reader.pos != body_end {
        return Err(GradientBoostingError::TrailingBytes {
            count: body_end - reader.pos,
        });
    }

    let scratch = scratch_upper_bound::<P>(max_round_nodes).ok_or(
        GradientBoostingError::NumericOverflow {
            phase: "decoder scratch",
        },
    )?;
    if scratch > limits.max_decoder_scratch_bytes {
        return Err(GradientBoostingError::DecoderScratchExceeded {
            bytes: scratch,
            limit: limits.max_decoder_scratch_bytes,
        });
    }
    let retained_bound = retained_upper_bound::<P>(header.rounds, total_nodes).ok_or(
        GradientBoostingError::NumericOverflow {
            phase: "retained bytes",
        },
    )?;
    if retained_bound > limits.max_retained_bytes {
        return Err(GradientBoostingError::RetainedCapExceeded {
            bytes: retained_bound,
            limit: limits.max_retained_bytes,
        });
    }

    // GB-REG-TD-0.10 §4.4 restore precedence: header/counts/topology, then F0,
    // then every leaf delta, then every threshold. Each pass re-reads immutable
    // bytes, so the checked allocation bounds and iterative topology validator
    // are preserved without retaining all decoded nodes at once.
    validate_topology::<P>(
        bytes,
        data_start,
        body_end,
        header.rounds,
        header.feature_dimension,
    )?;

    if !initial_score.is_finite() {
        return Err(GradientBoostingError::ArtifactNonFinite {
            round: 0,
            node: None,
            field: ArtifactField::InitialScore,
        });
    }
    if initial_score.abs() > P::target_limit() {
        return Err(GradientBoostingError::ServingEnvelopeExceeded {
            profile: header.profile,
            field: ServingField::InitialScore,
            round: 0,
            value: initial_score.to_f64(),
        });
    }

    validate_deltas::<P>(bytes, data_start, body_end, header.rounds, header.profile)?;
    validate_thresholds::<P>(bytes, data_start, body_end, header.rounds)?;

    let trees = build_trees::<P>(
        bytes,
        data_start,
        body_end,
        header.rounds,
        header.feature_dimension,
    )?;

    let mut hasher = Sha256::new();
    hasher.update(SXGB_ARTIFACT_DOMAIN);
    hasher.update(&bytes[..body_end]);
    if hasher.finalize().as_slice() != &bytes[body_end..] {
        return Err(GradientBoostingError::ChecksumMismatch);
    }

    let tree_capacity = trees.capacity();
    let retained = retained_bytes_for::<P>(&trees, tree_capacity, None).ok_or(
        GradientBoostingError::NumericOverflow {
            phase: "retained bytes",
        },
    )?;
    if retained > limits.max_retained_bytes {
        return Err(GradientBoostingError::RetainedCapExceeded {
            bytes: retained,
            limit: limits.max_retained_bytes,
        });
    }

    Ok(Decoded {
        header,
        initial_score,
        trees,
        retained_bytes: retained,
    })
}

fn encoded_body_len_64(trees: &[DecisionTree64]) -> Option<usize> {
    let mut len = HEADER_WITHOUT_ID.checked_add(8)?;
    for tree in trees {
        len = len.checked_add(4)?;
        for node in tree.nodes() {
            len = len.checked_add(match node {
                DecisionTreeNode64::Split { .. } => 1 + 4 + 8 + 4 + 4,
                DecisionTreeNode64::Leaf { .. } => 1 + 8,
            })?;
        }
    }
    Some(len)
}

fn encoded_body_len_32(trees: &[DecisionTree]) -> Option<usize> {
    let mut len = HEADER_WITHOUT_ID.checked_add(4)?;
    for tree in trees {
        len = len.checked_add(4)?;
        for node in tree.nodes() {
            len = len.checked_add(match node {
                DecisionTreeNode::Split { .. } => 1 + 4 + 4 + 4 + 4,
                DecisionTreeNode::Leaf { .. } => 1 + 4,
            })?;
        }
    }
    Some(len)
}

fn append_id(out: &mut Vec<u8>) {
    let mut hasher = Sha256::new();
    hasher.update(SXGB_ARTIFACT_DOMAIN);
    hasher.update(out.as_slice());
    out.extend_from_slice(hasher.finalize().as_slice());
}

fn u32_field(value: usize, field: &'static str) -> Result<u32, GradientBoostingError> {
    u32::try_from(value).map_err(|_| GradientBoostingError::ArtifactCount {
        field,
        value,
        limit: u32::MAX as usize,
    })
}

fn export_64(
    feature_dimension: usize,
    initial_score: f64,
    max_predictions: usize,
    trees: &[DecisionTree64],
) -> Result<Vec<u8>, GradientBoostingError> {
    let body_len = encoded_body_len_64(trees).ok_or(GradientBoostingError::NumericOverflow {
        phase: "encoded bytes",
    })?;
    let total = body_len
        .checked_add(ID_BYTES)
        .ok_or(GradientBoostingError::NumericOverflow {
            phase: "encoded bytes",
        })?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| GradientBoostingError::AllocationFailed)?;
    out.extend_from_slice(&SXGB_MAGIC);
    out.extend_from_slice(&SXGB_VERSION.to_le_bytes());
    out.push(PROFILE_A);
    out.push(0);
    out.extend_from_slice(&u32_field(feature_dimension, "feature_dimension")?.to_le_bytes());
    out.extend_from_slice(&u32_field(trees.len(), "rounds")?.to_le_bytes());
    out.extend_from_slice(&u32_field(max_predictions, "max_predictions")?.to_le_bytes());
    out.extend_from_slice(&initial_score.to_le_bytes());
    for tree in trees {
        out.extend_from_slice(&u32_field(tree.nodes().len(), "node_count")?.to_le_bytes());
        for node in tree.nodes() {
            match node {
                DecisionTreeNode64::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    out.push(0);
                    out.extend_from_slice(&u32_field(*feature_index, "feature")?.to_le_bytes());
                    out.extend_from_slice(&threshold.to_le_bytes());
                    out.extend_from_slice(&u32_field(*left, "left")?.to_le_bytes());
                    out.extend_from_slice(&u32_field(*right, "right")?.to_le_bytes());
                }
                DecisionTreeNode64::Leaf { value } => {
                    out.push(1);
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
    }
    debug_assert_eq!(out.len(), body_len);
    append_id(&mut out);
    Ok(out)
}

fn export_32(
    feature_dimension: usize,
    initial_score: f32,
    profile: ServingProfile,
    max_predictions: usize,
    trees: &[DecisionTree],
) -> Result<Vec<u8>, GradientBoostingError> {
    let body_len = encoded_body_len_32(trees).ok_or(GradientBoostingError::NumericOverflow {
        phase: "encoded bytes",
    })?;
    let total = body_len
        .checked_add(ID_BYTES)
        .ok_or(GradientBoostingError::NumericOverflow {
            phase: "encoded bytes",
        })?;
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| GradientBoostingError::AllocationFailed)?;
    out.extend_from_slice(&SXGB_MAGIC);
    out.extend_from_slice(&SXGB_VERSION.to_le_bytes());
    out.push(profile_to_byte(profile));
    out.push(0);
    out.extend_from_slice(&u32_field(feature_dimension, "feature_dimension")?.to_le_bytes());
    out.extend_from_slice(&u32_field(trees.len(), "rounds")?.to_le_bytes());
    out.extend_from_slice(&u32_field(max_predictions, "max_predictions")?.to_le_bytes());
    out.extend_from_slice(&initial_score.to_le_bytes());
    for tree in trees {
        out.extend_from_slice(&u32_field(tree.nodes().len(), "node_count")?.to_le_bytes());
        for node in tree.nodes() {
            match node {
                DecisionTreeNode::Split {
                    feature_index,
                    threshold,
                    left,
                    right,
                } => {
                    out.push(0);
                    out.extend_from_slice(&u32_field(*feature_index, "feature")?.to_le_bytes());
                    out.extend_from_slice(&threshold.to_le_bytes());
                    out.extend_from_slice(&u32_field(*left, "left")?.to_le_bytes());
                    out.extend_from_slice(&u32_field(*right, "right")?.to_le_bytes());
                }
                DecisionTreeNode::Leaf { value } => {
                    out.push(1);
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
    }
    debug_assert_eq!(out.len(), body_len);
    append_id(&mut out);
    Ok(out)
}

impl GradientBoosting64 {
    /// Exports this Profile A model as an SXGB v1 byte artifact.
    ///
    /// # Errors
    ///
    /// Returns a typed encoded-size overflow or allocation failure.
    pub fn export_to(&self) -> Result<Vec<u8>, GradientBoostingArtifactError> {
        export_64(
            self.feature_dimension(),
            self.initial_score(),
            self.max_predictions(),
            self.trees(),
        )
    }

    /// Imports a Profile A candidate from an SXGB v1 artifact.
    ///
    /// # Errors
    ///
    /// Returns the first typed limit, header, value-envelope, topology,
    /// trailing-byte, or checksum failure. No candidate is returned on failure.
    pub fn import_from(
        bytes: &[u8],
        limits: GradientBoostingArtifactLimits,
    ) -> Result<Self, GradientBoostingArtifactError> {
        let decoded = import_model::<f64>(bytes, ServingProfile::A, limits)?;
        Ok(Self::from_artifact_parts(
            decoded.header.feature_dimension,
            decoded.initial_score,
            decoded.header.max_predictions,
            decoded.trees,
            decoded.retained_bytes,
        ))
    }
}

impl GradientBoosting {
    /// Exports this Profile B/C model as an SXGB v1 byte artifact.
    ///
    /// # Errors
    ///
    /// Returns a typed encoded-size overflow or allocation failure.
    pub fn export_to(&self) -> Result<Vec<u8>, GradientBoostingArtifactError> {
        export_32(
            self.feature_dimension(),
            self.initial_score(),
            self.serving_profile(),
            self.max_predictions(),
            self.trees(),
        )
    }

    /// Imports a Profile B or C candidate from an SXGB v1 artifact.
    ///
    /// The expected profile must be `B` or `C` and must match the stored byte.
    /// Stored `f32` bits are used directly; no original Profile A value is
    /// reconstructed.
    ///
    /// # Errors
    ///
    /// Returns the first typed limit, header, value-envelope, topology,
    /// trailing-byte, or checksum failure. No candidate is returned on failure.
    pub fn import_from(
        bytes: &[u8],
        expected: ServingProfile,
        limits: GradientBoostingArtifactLimits,
    ) -> Result<Self, GradientBoostingArtifactError> {
        if !matches!(expected, ServingProfile::B | ServingProfile::C) {
            return Err(GradientBoostingError::ArtifactExpectedProfile { expected });
        }
        let decoded = import_model::<f32>(bytes, expected, limits)?;
        Ok(Self::from_artifact_parts(
            decoded.header.feature_dimension,
            decoded.initial_score,
            decoded.header.profile,
            decoded.header.max_predictions,
            decoded.trees,
            decoded.retained_bytes,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::foundation::numerical::Vector64;
    use crate::models::trees::gradient_boosting::fit::fit_f64;
    use crate::models::trees::gradient_boosting::spec::GradientBoostingSpec64;

    fn ample_limits() -> GradientBoostingArtifactLimits {
        GradientBoostingArtifactLimits {
            max_encoded_bytes: 1 << 20,
            max_retained_bytes: 1 << 20,
            max_decoder_scratch_bytes: 1 << 20,
            max_total_nodes: 1 << 20,
        }
    }

    fn valid_artifact() -> Vec<u8> {
        let mut spec = GradientBoostingSpec64::new(2, 1, 2, 1, 0.0, 0.0, 0.5);
        spec.limits.max_work = 1 << 30;
        let features = [
            Vector64::from_slice(&[0.0]),
            Vector64::from_slice(&[1.0]),
            Vector64::from_slice(&[2.0]),
            Vector64::from_slice(&[3.0]),
        ];
        let model = fit_f64(&features, &[0.0, 0.0, 2.0, 2.0], &[0, 1, 2, 3], &spec).unwrap();
        model.export_to().unwrap()
    }

    #[test]
    fn gb_artifact_above_hard_node_cap_seam() {
        // Bounded synthetic header: one round whose declared node_count exceeds
        // the hard ceiling, with no payload. The reader rejects before decoding.
        let over = MAX_TOTAL_NODES as u32 + 1;
        let mut body = Vec::new();
        body.extend_from_slice(&SXGB_MAGIC);
        body.extend_from_slice(&SXGB_VERSION.to_le_bytes());
        body.push(0);
        body.push(0);
        body.extend_from_slice(&1u32.to_le_bytes()); // feature_dimension
        body.extend_from_slice(&1u32.to_le_bytes()); // rounds
        body.extend_from_slice(&16u32.to_le_bytes()); // max_predictions
        body.extend_from_slice(&0f64.to_le_bytes()); // initial score
        body.extend_from_slice(&over.to_le_bytes()); // node_count (no nodes follow)
        append_id(&mut body);
        let caps = GradientBoostingArtifactLimits {
            max_total_nodes: MAX_TOTAL_NODES,
            ..ample_limits()
        };
        assert_eq!(
            GradientBoosting64::import_from(&body, caps).unwrap_err(),
            GradientBoostingError::ArtifactCount {
                field: "node_count",
                value: over as usize,
                limit: MAX_TOTAL_NODES,
            }
        );
    }

    #[test]
    fn reservation_failure_is_allocation_failed_and_preserves_active_model() {
        let bytes = valid_artifact();
        let active = GradientBoosting64::import_from(&bytes, ample_limits()).unwrap();
        let rows = [
            Vector64::from_slice(&[0.0]),
            Vector64::from_slice(&[1.0]),
            Vector64::from_slice(&[2.0]),
            Vector64::from_slice(&[3.0]),
        ];
        let before: Vec<u64> = rows
            .iter()
            .map(|row| active.predict(row).unwrap().to_bits())
            .collect();

        let guard = arm_reservation_failure();
        let error = GradientBoosting64::import_from(&bytes, ample_limits()).unwrap_err();
        drop(guard);
        assert_eq!(error, GradientBoostingError::AllocationFailed);

        let after: Vec<u64> = rows
            .iter()
            .map(|row| active.predict(row).unwrap().to_bits())
            .collect();
        assert_eq!(before, after);
    }

    #[test]
    fn artifact_limits_reject_zero_and_above_hard_caps() {
        // Start from valid limits and change one field at a time. `max_total_nodes`
        // and `max_retained_bytes` each reject 0 and `MAX_* + 1`, with the matching
        // `InvalidSpec` field in all four cases.
        let mut zero_nodes = ample_limits();
        zero_nodes.max_total_nodes = 0;
        assert_eq!(
            zero_nodes.validate().unwrap_err(),
            GradientBoostingError::InvalidSpec {
                field: "limits.max_total_nodes",
            }
        );

        let mut over_nodes = ample_limits();
        over_nodes.max_total_nodes = MAX_TOTAL_NODES + 1;
        assert_eq!(
            over_nodes.validate().unwrap_err(),
            GradientBoostingError::InvalidSpec {
                field: "limits.max_total_nodes",
            }
        );

        let mut zero_retained = ample_limits();
        zero_retained.max_retained_bytes = 0;
        assert_eq!(
            zero_retained.validate().unwrap_err(),
            GradientBoostingError::InvalidSpec {
                field: "limits.max_retained_bytes",
            }
        );

        let mut over_retained = ample_limits();
        over_retained.max_retained_bytes = MAX_RETAINED_BYTES + 1;
        assert_eq!(
            over_retained.validate().unwrap_err(),
            GradientBoostingError::InvalidSpec {
                field: "limits.max_retained_bytes",
            }
        );
    }
}
