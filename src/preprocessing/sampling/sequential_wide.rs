#![allow(dead_code)]

//! Internal wider sequential bootstrap (f64 stored weights).
//!
//! This path is crate-internal. It mirrors the compact strict-`f32` algorithm's
//! validation and draw order, but uses `f64` stored-weight arithmetic and an
//! exact `Q = 2^32` ticket quantization. The draw-count boundary is
//! `2^53 - 1`; `2^53` is rejected with [`SamplingError::WideCountUnsupported`]
//! before any allocation or draw. There is no public API and no automatic
//! compact fallback.

use std::num::NonZeroU64;
use std::ops::Range;

use crate::foundation::numerical::RandomGenerator;

use super::sequential_f32::{
    admit_mode, check_hard_capacity, checked_element_count, checked_endpoint_count,
    checked_expanded_rows, checked_scratch_bytes, checked_support_span_count, checked_work,
    realized_row_count, select_unit, validate_limits, validate_shape_and_support,
};
use super::{SampleUnit, SamplingError, SamplingSpec, SequentialLimits, TrainingSample};

// Test-only per-call fault at the realized-output reservation.
#[cfg(test)]
thread_local! {
    static FAIL_WIDE_OUTPUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Maximum supported wide draw count (`2^53 - 1`).
const WIDE_DRAW_LIMIT: u128 = (1_u128 << 53) - 1;

/// Exact-f64 operand domain (`2^53`).
const WIDE_OPERAND_LIMIT: u128 = 1_u128 << 53;

/// Exact-binary ticket scale.
const TICKET_SCALE: u64 = 1 << 32;

#[derive(Debug)]
struct Prepared {
    sample_size: usize,
    endpoints_capacity: usize,
    unit_count: usize,
    span_count: usize,
    output_bound: usize,
}

struct Plan {
    sample_size: usize,
    output_bound: usize,
    endpoints: Vec<i64>,
    segment_counts: Vec<usize>,
    unit_tick_len: Vec<u64>,
    unit_span_ranges: Vec<Range<usize>>,
    span_segments: Vec<(usize, usize)>,
    weights: Vec<f64>,
    tickets: Vec<u64>,
    counts: Vec<usize>,
}

/// Draws one internal wide sequential-bootstrap sample.
pub(crate) fn sample_training_sequential_wide(
    units: &[SampleUnit],
    spec: SamplingSpec,
    limits: &SequentialLimits,
) -> Result<TrainingSample, SamplingError> {
    let prepared = preflight_wide(units, spec, limits)?;
    let mut plan = build_plan_wide(units, prepared)?;
    let mut generator = RandomGenerator::from_seed(spec.seed);
    draw_wide(units, spec, &mut plan, &mut |upper| {
        generator.draw_u64_below(NonZeroU64::new(upper).expect("draw bounds are positive"))
    })
}

fn preflight_wide(
    units: &[SampleUnit],
    spec: SamplingSpec,
    limits: &SequentialLimits,
) -> Result<Prepared, SamplingError> {
    validate_limits(limits)?;
    admit_mode(spec.mode)?;
    if spec.sample_size == 0 {
        return Err(SamplingError::ZeroSampleSize);
    }
    if units.is_empty() {
        return Err(SamplingError::NoEligibleUnits);
    }

    validate_shape_and_support(units)?;

    // Inherited outcome-span domain: exactly 2^53 passes; 2^53+1 overflows.
    let mut total_span: u128 = 0;
    for unit in units {
        let mut unit_span: u128 = 0;
        for outcome in &unit.outcomes {
            let length = (outcome.end as i128 - outcome.start as i128) as u128;
            unit_span = unit_span
                .checked_add(length)
                .ok_or(SamplingError::ArithmeticOverflow {
                    bound: "outcome_span",
                })?;
        }
        if unit_span > super::OUTCOME_SPAN_LIMIT {
            return Err(SamplingError::OutcomeSpanOverflow {
                computed: unit_span,
                limit: super::OUTCOME_SPAN_LIMIT,
            });
        }
        total_span =
            total_span
                .checked_add(unit_span)
                .ok_or(SamplingError::ArithmeticOverflow {
                    bound: "outcome_span",
                })?;
    }
    if total_span > super::OUTCOME_SPAN_LIMIT {
        return Err(SamplingError::OutcomeSpanOverflow {
            computed: total_span,
            limit: super::OUTCOME_SPAN_LIMIT,
        });
    }

    // Draw-count boundary is separate from the operand domain.
    let sample_size = spec.sample_size as u128;
    if sample_size > WIDE_DRAW_LIMIT {
        return Err(SamplingError::WideCountUnsupported {
            computed: sample_size,
            limit: WIDE_DRAW_LIMIT,
        });
    }

    // Defensive operand-exactness checks (public preflight catches >2^53 as an
    // inherited outcome-span failure first; the seam exercises these directly).
    for unit in units {
        for outcome in &unit.outcomes {
            check_operand(
                "length",
                (outcome.end as i128 - outcome.start as i128) as u128,
            )?;
        }
        let mut covered: u128 = 0;
        for outcome in &unit.outcomes {
            covered = covered
                .checked_add((outcome.end as i128 - outcome.start as i128) as u128)
                .ok_or(SamplingError::ArithmeticOverflow {
                    bound: "covered_ticks",
                })?;
        }
        check_operand("covered_ticks", covered)?;
    }

    // Per-call operational caps, preserving the compact order.
    let unit_count = units.len() as u128;
    if unit_count > limits.max_units as u128 {
        return Err(SamplingError::UnitLimitExceeded {
            computed: unit_count,
            limit: limits.max_units as u128,
        });
    }

    let span_count = checked_support_span_count(units)?;
    if span_count > limits.max_support_spans as u128 {
        return Err(SamplingError::SupportSpanLimitExceeded {
            computed: span_count,
            limit: limits.max_support_spans as u128,
        });
    }

    let scratch = checked_scratch_bytes(span_count, unit_count)?;
    if scratch > limits.max_endpoint_scratch_bytes as u128 {
        return Err(SamplingError::EndpointScratchExceeded {
            computed: scratch,
            limit: limits.max_endpoint_scratch_bytes as u128,
        });
    }

    let expanded_rows = checked_expanded_rows(units, sample_size)?;
    if expanded_rows > limits.max_expanded_rows as u128 {
        return Err(SamplingError::ExpandedRowsExceeded {
            computed: expanded_rows,
            limit: limits.max_expanded_rows as u128,
        });
    }

    let endpoints = checked_endpoint_count(span_count)?;
    let work = checked_work(sample_size, unit_count, endpoints)?;
    if work > limits.max_work_cells as u128 {
        return Err(SamplingError::WorkLimitExceeded {
            computed: work,
            limit: limits.max_work_cells as u128,
        });
    }

    let buffers = [
        (endpoints, std::mem::size_of::<i64>()),
        (endpoints.saturating_sub(1), std::mem::size_of::<usize>()),
        (unit_count, std::mem::size_of::<u64>()),
        (unit_count, std::mem::size_of::<Range<usize>>()),
        (span_count, std::mem::size_of::<(usize, usize)>()),
        (unit_count, std::mem::size_of::<f64>()),
        (unit_count, std::mem::size_of::<u64>()),
        (unit_count, std::mem::size_of::<usize>()),
        (expanded_rows, std::mem::size_of::<usize>()),
        (sample_size, std::mem::size_of::<usize>()),
    ];
    let buffer_count = if spec.shuffle {
        buffers.len()
    } else {
        buffers.len() - 1
    };
    check_hard_capacity(&buffers[..buffer_count], work)?;

    Ok(Prepared {
        sample_size: spec.sample_size,
        endpoints_capacity: checked_element_count(endpoints)?,
        unit_count: checked_element_count(unit_count)?,
        span_count: checked_element_count(span_count)?,
        output_bound: checked_element_count(expanded_rows)?,
    })
}

fn check_operand(field: &'static str, value: u128) -> Result<(), SamplingError> {
    if value > WIDE_OPERAND_LIMIT {
        return Err(SamplingError::WideOperandUnsupported {
            field,
            value,
            limit: WIDE_OPERAND_LIMIT,
        });
    }
    Ok(())
}

fn alloc_vec<T: Clone>(
    len: usize,
    value: T,
    buffer: &'static str,
) -> Result<Vec<T>, SamplingError> {
    let bytes = len.saturating_mul(std::mem::size_of::<T>());
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| SamplingError::AllocationFailed { buffer, bytes })?;
    out.resize(len, value);
    Ok(out)
}

fn build_plan_wide(units: &[SampleUnit], prepared: Prepared) -> Result<Plan, SamplingError> {
    let mut endpoints = Vec::new();
    endpoints
        .try_reserve_exact(prepared.endpoints_capacity)
        .map_err(|_| SamplingError::AllocationFailed {
            buffer: "wide_endpoints",
            bytes: prepared
                .endpoints_capacity
                .saturating_mul(std::mem::size_of::<i64>()),
        })?;
    for unit in units {
        for outcome in &unit.outcomes {
            endpoints.push(outcome.start);
            endpoints.push(outcome.end);
        }
    }
    endpoints.sort_unstable();
    endpoints.dedup();

    let segment_elements = (endpoints.len() as u128).saturating_sub(1);
    checked_element_count(segment_elements)?;
    let segment_counts = alloc_vec(segment_elements as usize, 0_usize, "wide_segment_counts")?;

    let mut span_segments = Vec::new();
    span_segments
        .try_reserve_exact(prepared.span_count)
        .map_err(|_| SamplingError::AllocationFailed {
            buffer: "wide_span_segments",
            bytes: prepared
                .span_count
                .saturating_mul(std::mem::size_of::<(usize, usize)>()),
        })?;
    let mut unit_span_ranges = Vec::new();
    unit_span_ranges
        .try_reserve_exact(prepared.unit_count)
        .map_err(|_| SamplingError::AllocationFailed {
            buffer: "wide_unit_span_ranges",
            bytes: prepared
                .unit_count
                .saturating_mul(std::mem::size_of::<Range<usize>>()),
        })?;
    let mut unit_tick_len = Vec::new();
    unit_tick_len
        .try_reserve_exact(prepared.unit_count)
        .map_err(|_| SamplingError::AllocationFailed {
            buffer: "wide_unit_tick_len",
            bytes: prepared
                .unit_count
                .saturating_mul(std::mem::size_of::<u64>()),
        })?;
    for unit in units {
        let span_start = span_segments.len();
        let mut ticks = 0_u128;
        for outcome in &unit.outcomes {
            let start_index = endpoints
                .binary_search(&outcome.start)
                .expect("declared start is an endpoint");
            let end_index = endpoints
                .binary_search(&outcome.end)
                .expect("declared end is an endpoint");
            span_segments.push((start_index, end_index));
            ticks = ticks
                .checked_add((outcome.end as i128 - outcome.start as i128) as u128)
                .ok_or(SamplingError::ArithmeticOverflow {
                    bound: "outcome_span",
                })?;
        }
        unit_span_ranges.push(span_start..span_segments.len());
        unit_tick_len.push(u64::try_from(ticks).expect("wide unit span fits u64"));
    }

    Ok(Plan {
        sample_size: prepared.sample_size,
        output_bound: prepared.output_bound,
        endpoints,
        segment_counts,
        unit_tick_len,
        unit_span_ranges,
        span_segments,
        weights: alloc_vec(prepared.unit_count, 0.0_f64, "wide_weights")?,
        tickets: alloc_vec(prepared.unit_count, 0_u64, "wide_tickets")?,
        counts: alloc_vec(prepared.unit_count, 0_usize, "wide_counts")?,
    })
}

fn draw_wide(
    units: &[SampleUnit],
    spec: SamplingSpec,
    plan: &mut Plan,
    next: &mut impl FnMut(u64) -> u64,
) -> Result<TrainingSample, SamplingError> {
    for draw_index in 0..plan.sample_size {
        compute_weights_wide(units, plan);
        let total = compute_tickets_wide(&plan.weights, draw_index, &mut plan.tickets)?;
        if total == 0 {
            return Err(SamplingError::WideZeroWeight {
                draw_index: draw_index as u64,
                unit: 0,
            });
        }

        let bounded_draw = next(total);
        if bounded_draw >= total {
            return Err(SamplingError::WideWeightOverflow { unit: 0 });
        }
        let chosen = select_unit(&plan.tickets, bounded_draw)
            .ok_or(SamplingError::WideWeightOverflow { unit: 0 })?;

        plan.counts[chosen] += 1;
        for span in plan.unit_span_ranges[chosen].clone() {
            let (start, end) = plan.span_segments[span];
            for count in &mut plan.segment_counts[start..end] {
                *count += 1;
            }
        }
    }

    let realized_rows = realized_row_count(&plan.counts, units);
    debug_assert!(realized_rows <= plan.output_bound);
    #[cfg(test)]
    if FAIL_WIDE_OUTPUT.with(|flag| flag.replace(false)) {
        return Err(SamplingError::AllocationFailed {
            buffer: "wide_row_indices",
            bytes: realized_rows.saturating_mul(std::mem::size_of::<usize>()),
        });
    }
    let mut rows = Vec::new();
    rows.try_reserve_exact(realized_rows)
        .map_err(|_| SamplingError::AllocationFailed {
            buffer: "wide_row_indices",
            bytes: realized_rows.saturating_mul(std::mem::size_of::<usize>()),
        })?;
    if spec.shuffle {
        let occurrences_total: usize = plan.counts.iter().sum();
        let mut occurrences = Vec::new();
        occurrences
            .try_reserve_exact(occurrences_total)
            .map_err(|_| SamplingError::AllocationFailed {
                buffer: "wide_occurrences",
                bytes: occurrences_total.saturating_mul(std::mem::size_of::<usize>()),
            })?;
        let mut first_unit = 0;
        while first_unit < units.len() {
            let sequence = units[first_unit].sequence;
            let mut next_unit = first_unit + 1;
            while next_unit < units.len() && units[next_unit].sequence == sequence {
                next_unit += 1;
            }
            let occurrence_start = occurrences.len();
            for (offset, &count) in plan.counts[first_unit..next_unit].iter().enumerate() {
                let unit_index = first_unit + offset;
                for _ in 0..count {
                    occurrences.push(unit_index);
                }
            }
            let occurrence_end = occurrences.len();
            super::shuffle(
                &mut occurrences[occurrence_start..occurrence_end],
                &mut |upper| next(upper),
            );
            first_unit = next_unit;
        }
        for unit_index in occurrences {
            super::push_unit_rows(&mut rows, &units[unit_index]);
        }
    } else {
        for (unit_index, &count) in plan.counts.iter().enumerate() {
            for _ in 0..count {
                super::push_unit_rows(&mut rows, &units[unit_index]);
            }
        }
    }

    Ok(TrainingSample {
        row_indices: rows,
        unit_counts: std::mem::take(&mut plan.counts),
    })
}

fn compute_weights_wide(units: &[SampleUnit], plan: &mut Plan) {
    for unit_index in 0..units.len() {
        let mut total = 0.0_f64;
        for span_index in plan.unit_span_ranges[unit_index].clone() {
            let (start, end) = plan.span_segments[span_index];
            for segment in start..end {
                let length =
                    (plan.endpoints[segment + 1] as i128 - plan.endpoints[segment] as i128) as f64;
                let concurrency = plan.segment_counts[segment] as f64;
                total += length / (1.0_f64 + concurrency);
            }
        }
        let ticks = plan.unit_tick_len[unit_index] as f64;
        plan.weights[unit_index] = total / ticks;
    }
}

fn compute_tickets_wide(
    weights: &[f64],
    draw_index: usize,
    tickets: &mut [u64],
) -> Result<u64, SamplingError> {
    debug_assert_eq!(weights.len(), tickets.len());
    if let Some(unit) = weights.iter().position(|&weight| weight == 0.0) {
        return Err(SamplingError::WideZeroWeight {
            draw_index: draw_index as u64,
            unit,
        });
    }
    let maximum = weights.iter().copied().fold(0.0_f64, f64::max);
    if maximum == 0.0 {
        return Err(SamplingError::WideZeroWeight {
            draw_index: draw_index as u64,
            unit: 0,
        });
    }
    if !maximum.is_finite() {
        return Err(SamplingError::WideWeightOverflow { unit: 0 });
    }

    let mut total = 0_u64;
    for (unit, (&weight, ticket)) in weights.iter().zip(tickets.iter_mut()).enumerate() {
        let value = ticket_for_weight_wide(weight, maximum)
            .ok_or(SamplingError::WideWeightOverflow { unit })?;
        *ticket = value;
        total = total
            .checked_add(value)
            .ok_or(SamplingError::WideTicketOverflow {
                computed: total as u128 + value as u128,
                limit: u64::MAX as u128,
            })?;
    }
    Ok(total)
}

fn ticket_for_weight_wide(weight: f64, maximum: f64) -> Option<u64> {
    if !weight.is_finite() || weight <= 0.0 || !maximum.is_finite() || maximum <= 0.0 {
        return None;
    }
    let scaled = (TICKET_SCALE as f64) * weight / maximum;
    if !scaled.is_finite() {
        return None;
    }
    // f64::round is round-half-away-from-zero; for positive tickets this is
    // the required round-half-up. Clamp to [1, Q].
    Some(scaled.round().clamp(1.0, TICKET_SCALE as f64) as u64)
}

/// Checked-`u64` ticket total for `count` maximum-sized tickets.
///
/// This is a bounded seam: it never allocates. `2^32` such tickets sum to
/// `2^64` (overflow); `2^32 - 1` sum to `2^64 - 2^32` (fits).
fn checked_max_ticket_total(count: u128) -> Result<u64, SamplingError> {
    let computed =
        count
            .checked_mul(TICKET_SCALE as u128)
            .ok_or(SamplingError::ArithmeticOverflow {
                bound: "ticket_total",
            })?;
    u64::try_from(computed).map_err(|_| SamplingError::WideTicketOverflow {
        computed,
        limit: u64::MAX as u128,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preprocessing::sampling::{OutcomeInterval, SamplingMode};

    fn unit(rows: &[Range<usize>], outcomes: &[(i64, i64)], sequence: u32) -> SampleUnit {
        SampleUnit {
            rows: rows.to_vec(),
            outcomes: outcomes
                .iter()
                .map(|&(start, end)| OutcomeInterval { start, end })
                .collect(),
            sequence,
        }
    }

    fn spec(sample_size: usize, seed: u64) -> SamplingSpec {
        SamplingSpec::new(SamplingMode::Default, sample_size, seed)
    }

    #[test]
    fn sampler_ticket_total_2_32() {
        let overflow =
            checked_max_ticket_total(1_u128 << 32).expect_err("2^32 max tickets overflow");
        assert_eq!(
            overflow,
            SamplingError::WideTicketOverflow {
                computed: 1_u128 << 64,
                limit: u64::MAX as u128,
            }
        );
        let fits = checked_max_ticket_total((1_u128 << 32) - 1).expect("2^32-1 max tickets fit");
        assert_eq!(fits as u128, (1_u128 << 64) - (1_u128 << 32));
    }

    #[test]
    fn wide_defensive_operand_seam() {
        let limit = 1_u128 << 53;
        assert_eq!(
            check_operand("length", limit + 1),
            Err(SamplingError::WideOperandUnsupported {
                field: "length",
                value: limit + 1,
                limit,
            })
        );
        assert!(check_operand("length", limit).is_ok());
        assert!(check_operand("covered_ticks", limit).is_ok());
    }

    #[test]
    fn wide_defensive_total_seam() {
        let mut tickets = [0_u64; 2];
        assert_eq!(
            compute_tickets_wide(&[0.0, 1.0], 0, &mut tickets),
            Err(SamplingError::WideZeroWeight {
                draw_index: 0,
                unit: 0,
            })
        );
        assert_eq!(
            compute_tickets_wide(&[f64::INFINITY, 1.0], 0, &mut tickets),
            Err(SamplingError::WideWeightOverflow { unit: 0 })
        );
        // A ticket total that cannot fit in u64 is the actual checked failure.
        assert!(matches!(
            checked_max_ticket_total(1_u128 << 32),
            Err(SamplingError::WideTicketOverflow { .. })
        ));
    }

    #[test]
    fn wide_count_boundary_precedes_allocation() {
        let units = [unit(std::slice::from_ref(&(0..1)), &[(0, 1)], 0)];
        let error = sample_training_sequential_wide(
            &units,
            spec(1_usize << 53, 7),
            &SequentialLimits::default(),
        )
        .expect_err("2^53 draw count is unsupported");
        assert_eq!(
            error,
            SamplingError::WideCountUnsupported {
                computed: 1_u128 << 53,
                limit: (1_u128 << 53) - 1,
            }
        );
    }

    #[test]
    fn wide_sequential_fit_replays() {
        let units = [
            unit(std::slice::from_ref(&(0..1)), &[(0, 1)], 0),
            unit(std::slice::from_ref(&(1..2)), &[(0, 1)], 1),
        ];
        let first =
            sample_training_sequential_wide(&units, spec(4, 31), &SequentialLimits::default())
                .expect("wide sample");
        let second =
            sample_training_sequential_wide(&units, spec(4, 31), &SequentialLimits::default())
                .expect("wide replay");
        assert_eq!(first.row_indices(), second.row_indices());
        assert_eq!(first.unit_counts(), second.unit_counts());
        assert_eq!(first.row_indices().len(), 4);
    }

    #[test]
    fn wide_equal_weight_is_not_eight_to_one() {
        // Unit A: 8 rows, one 1-tick span. Unit B: 1 row, one 1-tick span.
        let units = [
            unit(std::slice::from_ref(&(0..8)), &[(0, 1)], 0),
            unit(std::slice::from_ref(&(8..9)), &[(0, 1)], 1),
        ];
        let mut plan = build_plan_wide(
            &units,
            preflight_wide(&units, spec(1, 1), &SequentialLimits::default()).expect("preflight"),
        )
        .expect("plan");
        compute_weights_wide(&units, &mut plan);
        assert!((plan.weights[0] - plan.weights[1]).abs() < 1e-12);
        let mut tickets = [0_u64; 2];
        compute_tickets_wide(&plan.weights, 0, &mut tickets).expect("tickets");
        assert_eq!(tickets[0], tickets[1]);
        assert_eq!(tickets[0], TICKET_SCALE);
    }

    #[test]
    #[allow(clippy::single_range_in_vec_init)]
    fn sampler_allocation_failure() {
        // A per-call failure at the realized-output reservation must surface the
        // existing AllocationFailed mapping and publish no sample.
        let units = vec![SampleUnit {
            rows: vec![0..1],
            outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
            sequence: 0,
        }];
        let sample_size = 4usize;
        let spec = SamplingSpec::new(SamplingMode::Default, sample_size, 7);
        FAIL_WIDE_OUTPUT.with(|flag| flag.set(true));
        let error = sample_training_sequential_wide(&units, spec, &SequentialLimits::default())
            .unwrap_err();
        assert_eq!(
            error,
            SamplingError::AllocationFailed {
                buffer: "wide_row_indices",
                bytes: sample_size * std::mem::size_of::<usize>(),
            }
        );
    }

    #[test]
    fn sampler_one16_sixteen1_c2_29() {
        // Wide f64 kernel for the same one-length-16 vs sixteen-length-1 fixture.
        let concurrency = 1u64 << 29;
        let denominator = 1.0_f64 + concurrency as f64;
        assert_eq!(
            denominator,
            concurrency as f64 + 1.0,
            "wide denominator must be 2^29 + 1"
        );

        let b_outcomes: Vec<(i64, i64)> = (0..16).map(|i| (i, i + 1)).collect();
        let units = [
            unit(std::slice::from_ref(&(0..1)), &[(0, 16)], 0),
            unit(std::slice::from_ref(&(1..2)), &b_outcomes, 0),
        ];
        let mut plan = build_plan_wide(
            &units,
            preflight_wide(&units, spec(1, 1), &SequentialLimits::default()).expect("preflight"),
        )
        .expect("plan");
        for count in plan.segment_counts.iter_mut() {
            *count = concurrency as usize;
        }
        compute_weights_wide(&units, &mut plan);
        assert!(
            (plan.weights[0] - plan.weights[1]).abs() < 1e-20,
            "equal wide stored weights {} vs {}",
            plan.weights[0],
            plan.weights[1]
        );
        let mut tickets = [0_u64; 2];
        compute_tickets_wide(&plan.weights, 0, &mut tickets).expect("tickets");
        assert_eq!(tickets[0], tickets[1], "Q:Q tickets");
        assert_eq!(tickets[0], TICKET_SCALE);
    }

    #[test]
    fn sampler_bound_counterexample() {
        // U = 2^17 disjoint/shared probability counterexample.
        let q = (1u64 << 32) as f64;
        let units = 1u64 << 17;
        let c = 277_094_663u64;
        let shared_scaled = q / (c as f64 + 1.0); // ~15.5000000144
        let shared_ticket = shared_scaled.round() as u64; // half-up -> 16
        assert_eq!(shared_ticket, 16);
        let disjoint_ticket = 1u64 << 32; // Q
        let total_ticket = disjoint_ticket + shared_ticket * (units - 1);
        assert_eq!(total_ticket, 4_297_064_432);

        let total_exact = q + (units - 1) as f64 * shared_scaled;
        let p_exact = q / total_exact;
        let p_ticket = disjoint_ticket as f64 / total_ticket as f64;
        let error = (p_exact - p_ticket).abs();
        assert!(
            (error - 1.5244e-5).abs() < 1e-7,
            "exact-vs-ticket error {error}"
        );
        // Asserted bounds on the exact-vs-ticket probability error:
        //   full      (U-1)/T        ≈ 3.05025e-5   (integer E_i <= 1)
        //   half-ticket 0.5*(U-1)/T  ≈ 1.52512e-5
        let bound = (units - 1) as f64 / total_ticket as f64;
        assert!((bound - 3.05025e-5).abs() < 1e-9, "full bound {bound}");
        assert!(
            (0.5 * bound - 1.52512e-5).abs() < 1e-9,
            "half-ticket bound {}",
            0.5 * bound
        );
        assert!(bound >= error, "full bound {bound} covers error {error}");
        assert!(
            0.5 * bound >= error,
            "half-ticket bound {} covers error {error}",
            0.5 * bound
        );
    }

    #[test]
    fn sampler_perticket_concurrency_state() {
        // Production wide kernels on 259 synthetic segments: A = 2 segments
        // (N-1 ticks at concurrency 1, 1 tick at concurrency 0); B = 257 segments
        // (1,024 ticks at concurrency 0, then 256 one-tick segments at c=D-1).
        let n: u64 = 5 << 30;
        let d: u64 = (1u64 << 44) + 1;
        let n_i = n as i64;
        // A occupies endpoints [0, N-1, N]; B starts at N and adds 1,024 then
        // 256 one-tick segments. Segments are indexed explicitly by span_segments.
        let mut endpoints = vec![0i64, n_i - 1, n_i];
        endpoints.push(n_i + 1024);
        for k in 1..=256i64 {
            endpoints.push(n_i + 1024 + k);
        }
        assert_eq!(endpoints.len(), 260, "259 segments need 260 endpoints");

        let mut segment_counts = vec![1usize, 0usize, 0usize];
        for _ in 0..256 {
            segment_counts.push(1usize << 44);
        }
        assert_eq!(segment_counts.len(), 259, "2 for A + 257 for B");

        let units = [
            unit(std::slice::from_ref(&(0..1)), &[(0, 1)], 0),
            unit(std::slice::from_ref(&(1..2)), &[(0, 1)], 0),
        ];
        let mut plan = Plan {
            sample_size: 1,
            output_bound: 1,
            endpoints,
            segment_counts,
            unit_tick_len: vec![n, 1280],
            unit_span_ranges: vec![0..1, 1..2],
            span_segments: vec![(0, 2), (2, 259)],
            weights: vec![0.0, 0.0],
            tickets: vec![0_u64; 2],
            counts: vec![0_usize; 2],
        };
        compute_weights_wide(&units, &mut plan);
        assert!(
            (plan.weights[1] - 0.8).abs() < 1e-15,
            "B stored weight {}",
            plan.weights[1]
        );
        let maximum = plan.weights.iter().copied().fold(0.0_f64, f64::max);
        let scaled_a = TICKET_SCALE as f64 * plan.weights[0] / maximum;
        assert!(
            (scaled_a - 2_684_354_560.5).abs() < 0.1,
            "A scaled weight {scaled_a}"
        );
        let mut tickets = [0_u64; 2];
        compute_tickets_wide(&plan.weights, 0, &mut tickets).expect("tickets");
        assert_eq!(tickets[1], TICKET_SCALE);
        assert_eq!(tickets[0], 2_684_354_561, "A ticket");

        // Exact rational oracle and error bounds.
        let q = TICKET_SCALE as f64;
        let exact =
            q * 5.0 * d as f64 * (n as f64 + 1.0) / (2.0 * n as f64 * (4.0 * d as f64 + 1.0));
        let error = (tickets[0] as f64 - exact).abs();
        assert!(
            (error - 0.5000381469726634).abs() < 1e-6,
            "per-ticket error {error}"
        );
        let draft = 0.500004768371582_f64;
        assert!(error > draft, "error exceeds the draft bound {draft}");
        let u = 2f64.powi(-53);
        let corrected = q * 521.0 * u / (1.0 - 515.0 * u) + 1.0;
        assert!(
            (corrected - 1.000248432).abs() < 1e-6,
            "corrected bound {corrected}"
        );
        assert!(corrected >= error, "corrected bound covers the error");
    }
}
