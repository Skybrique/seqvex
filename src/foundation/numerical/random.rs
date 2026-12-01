//! Seeded and entropy-seeded uniform parameter-value draws.
//!
//! This facility generates scalar values for model parameters. It does not
//! sample, shuffle, split, resample, or reorder observations; Seqvex's
//! temporal, sequential, non-IID data order is preserved
//! (`docs/RANDOMNESS.md`).
//!
//! The Rand dependency is confined to this module: callers see only
//! [`RandomGenerator`], [`UniformRange`], and [`RandomError`].

use std::error::Error;
use std::fmt;
use std::num::NonZeroU64;

use rand::Rng;
use rand::SeedableRng;
use rand::TryRng;
use rand::distr::Distribution;
use rand::distr::Uniform;
use rand::rngs::ChaCha12Rng;
use rand::rngs::SysRng;

/// Result of a capped integer draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CappedDraw {
    /// Accepted index in `[0, upper)`.
    pub index: u64,
    /// Raw 64-bit words consumed, including rejected attempts.
    pub attempts: u32,
}

/// Failure of a capped integer draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CappedDrawError {
    /// The fixed 32-word per-request rejection cap was reached.
    RejectionCapExceeded,
    /// No raw attempt was available under the caller's remaining budget.
    AttemptsUnavailable,
}

/// Opaque source retained for an operating-system entropy failure.
type EntropySource = Box<dyn Error + Send + Sync + 'static>;

/// A caller-owned generator for uniform parameter-value draws.
///
/// The engine is an implementation detail; it is never global, thread-local,
/// or model-owned, and advancement is explicit through `&mut self`.
#[derive(Debug)]
pub struct RandomGenerator {
    rng: ChaCha12Rng,
}

/// A validated uniform range for repeated parameter-value draws.
///
/// The nominal interval is half-open, `[low, high)`; Rand draws `f32` values
/// with approximate uniformity, and rounding may yield the nominal upper
/// bound.
#[derive(Debug)]
pub struct UniformRange {
    distribution: Uniform<f32>,
}

/// Failure classes for parameter-value generation.
#[derive(Debug)]
pub enum RandomError {
    /// The requested range is empty or not finite.
    InvalidRange,
    /// The operating system entropy source could not provide a seed.
    EntropyUnavailable {
        /// The underlying cause, kept opaque so no foreign type is exposed.
        source: EntropySource,
    },
}

impl fmt::Display for RandomError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRange => formatter.write_str("uniform range must be finite and non-empty"),
            Self::EntropyUnavailable { .. } => {
                formatter.write_str("operating system entropy is unavailable")
            }
        }
    }
}

impl Error for RandomError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::EntropyUnavailable { source } => Some(source.as_ref() as &(dyn Error + 'static)),
            Self::InvalidRange => None,
        }
    }
}

impl RandomGenerator {
    /// Builds a generator from an explicit 64-bit seed.
    ///
    /// This is reproducible for a fixed dependency version but is not
    /// cryptographically secure.
    pub fn from_seed(seed: u64) -> Self {
        Self {
            rng: ChaCha12Rng::seed_from_u64(seed),
        }
    }

    /// Builds a generator seeded from operating-system entropy.
    ///
    /// Fails rather than panicking or falling back to a fixed seed when the
    /// entropy source is unavailable.
    pub fn from_entropy() -> Result<Self, RandomError> {
        Self::from_entropy_source(|seed| {
            SysRng
                .try_fill_bytes(seed)
                .map_err(|error| Box::new(error) as EntropySource)
        })
    }

    /// Validates `[low, high)` once for repeated parameter-value draws.
    pub fn uniform_range(&self, low: f32, high: f32) -> Result<UniformRange, RandomError> {
        Uniform::new(low, high)
            .map(|distribution| UniformRange { distribution })
            .map_err(|_| RandomError::InvalidRange)
    }

    /// Draws one value from a previously validated range.
    pub fn draw_f32(&mut self, range: &UniformRange) -> f32 {
        range.distribution.sample(&mut self.rng)
    }

    /// Draws one uniformly distributed index in `[0, upper)`.
    ///
    /// Data-agnostic: this primitive serves any caller that needs a uniform
    /// integer. It does not sample, reorder, or interpret observations; the
    /// data-selection policy belongs to `preprocessing::sampling`.
    ///
    /// The distribution is constructed up front so the dependency's unbiased
    /// integer sampler is used, rather than the one-off range shortcut.
    pub fn draw_u64_below(&mut self, upper: NonZeroU64) -> u64 {
        let distribution = Uniform::new(0_u64, upper.get())
            .expect("a non-zero upper bound forms a non-empty range");
        distribution.sample(&mut self.rng)
    }

    /// Draws one uniformly distributed index in `[0, upper)` with an explicit
    /// attempt cap, reporting how many raw 64-bit words were consumed.
    ///
    /// This uses the same Lemire multiply-and-reject law as
    /// [`Self::draw_u64_below`], so an accepted index and the subsequent stream
    /// match the dependency's integer sampler. `allowed_attempts` is clamped to
    /// the fixed 32-word rejection cap. A success on the last allowed attempt is
    /// admitted; exhaustion is reported only after that attempt is rejected.
    pub(crate) fn draw_u64_below_capped(
        &mut self,
        upper: NonZeroU64,
        allowed_attempts: u32,
    ) -> Result<CappedDraw, CappedDrawError> {
        capped_draw_with(|| self.next_raw(), upper, allowed_attempts)
    }

    /// Private raw-word seam. `StandardUniform<u64>` also draws through
    /// `next_u64`, so stream positions stay comparable.
    fn next_raw(&mut self) -> u64 {
        self.rng.next_u64()
    }

    fn from_entropy_source(
        mut fill: impl FnMut(&mut [u8; 32]) -> Result<(), EntropySource>,
    ) -> Result<Self, RandomError> {
        let mut seed = [0_u8; 32];
        fill(&mut seed).map_err(|source| RandomError::EntropyUnavailable { source })?;
        Ok(Self {
            rng: ChaCha12Rng::from_seed(seed),
        })
    }
}

const REJECTION_CAP: u32 = 32;

fn capped_draw_with<F: FnMut() -> u64>(
    mut next_raw: F,
    upper: NonZeroU64,
    allowed_attempts: u32,
) -> Result<CappedDraw, CappedDrawError> {
    let range = upper.get();
    let threshold = range.wrapping_neg() % range;
    let allowed = allowed_attempts.min(REJECTION_CAP);
    if allowed == 0 {
        return Err(CappedDrawError::AttemptsUnavailable);
    }
    for attempt in 1..=allowed {
        let product = (next_raw() as u128) * (range as u128);
        let low = product as u64;
        let high = (product >> 64) as u64;
        if low >= threshold {
            return Ok(CappedDraw {
                index: high,
                attempts: attempt,
            });
        }
    }
    if allowed == REJECTION_CAP {
        Err(CappedDrawError::RejectionCapExceeded)
    } else {
        Err(CappedDrawError::AttemptsUnavailable)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    #[derive(Debug)]
    struct SeamError(&'static str);

    impl fmt::Display for SeamError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(self.0)
        }
    }

    impl Error for SeamError {}

    #[test]
    fn entropy_seam_success_seeds_a_working_generator() {
        let mut generator = RandomGenerator::from_entropy_source(|seed| {
            seed.fill(7);
            Ok(())
        })
        .unwrap();
        let range = generator.uniform_range(0.0, 1.0).unwrap();
        let value = generator.draw_f32(&range);
        assert!((0.0..=1.0).contains(&value));
    }

    #[test]
    fn entropy_seam_failure_is_propagated_with_its_source() {
        let error =
            RandomGenerator::from_entropy_source(|_| Err(Box::new(SeamError("no entropy"))))
                .unwrap_err();
        match &error {
            RandomError::EntropyUnavailable { source } => {
                assert_eq!(source.to_string(), "no entropy");
                assert!(error.source().is_some());
            }
            other => panic!("expected entropy failure, got {other:?}"),
        }
    }

    #[test]
    fn invalid_ranges_are_rejected() {
        let generator = RandomGenerator::from_seed(1);
        assert!(matches!(
            generator.uniform_range(1.0, 1.0),
            Err(RandomError::InvalidRange)
        ));
        assert!(matches!(
            generator.uniform_range(1.0, 0.0),
            Err(RandomError::InvalidRange)
        ));
        assert!(matches!(
            generator.uniform_range(f32::NAN, 1.0),
            Err(RandomError::InvalidRange)
        ));
    }

    #[test]
    fn capped_draw_matches_power_of_two_and_rejecting_streams() {
        let power = NonZeroU64::new(1u64 << 53).unwrap();
        let mut capped = RandomGenerator::from_seed(7);
        let mut direct = RandomGenerator::from_seed(7);
        let draw = capped.draw_u64_below_capped(power, 32).unwrap();
        assert_eq!(draw.attempts, 1);
        assert_eq!(draw.index, direct.draw_u64_below(power));
        assert_eq!(capped.next_raw(), direct.next_raw());

        let bound = NonZeroU64::new((1u64 << 63) + 1).unwrap();
        let seed = (0..4096u64)
            .find(|&seed| {
                RandomGenerator::from_seed(seed)
                    .draw_u64_below_capped(bound, 32)
                    .is_ok_and(|draw| draw.attempts >= 2)
            })
            .expect("a seed rejects once within 4096");

        let mut capped = RandomGenerator::from_seed(seed);
        let mut direct = RandomGenerator::from_seed(seed);
        let draw = capped.draw_u64_below_capped(bound, 32).unwrap();
        assert!(draw.attempts >= 2);
        assert_eq!(draw.index, direct.draw_u64_below(bound));
        assert_eq!(capped.next_raw(), direct.next_raw());
    }

    #[test]
    fn capped_draw_attempts_and_exhaustion_are_exact() {
        let bound = NonZeroU64::new(3).unwrap();
        let mut words = [0u64, 1u64].into_iter();
        let draw = capped_draw_with(|| words.next().unwrap(), bound, 2).unwrap();
        assert_eq!(
            draw,
            CappedDraw {
                index: 0,
                attempts: 2
            }
        );

        let mut zeros = std::iter::repeat(0u64);
        assert_eq!(
            capped_draw_with(|| zeros.next().unwrap(), bound, 32),
            Err(CappedDrawError::RejectionCapExceeded)
        );
        assert_eq!(
            capped_draw_with(|| zeros.next().unwrap(), bound, 5),
            Err(CappedDrawError::AttemptsUnavailable)
        );

        let mut called = false;
        assert_eq!(
            capped_draw_with(
                || {
                    called = true;
                    0
                },
                bound,
                0
            ),
            Err(CappedDrawError::AttemptsUnavailable)
        );
        assert!(!called, "a zero-attempt request must consume no words");
    }
}
