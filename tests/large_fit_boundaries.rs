//! Extra Trees single-batch fit-boundary checks for #132 T4.
//!
//! `2^20 - 1` and `2^20` rows use the legacy exact scorer; `2^20 + 1` rows
//! select the wide scorer (one-limb divisor at this size). The balanced `2^22`
//! two-limb case is host-qualified and ignored by default.

#![allow(clippy::single_range_in_vec_init)]

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::ensemble::bagging::{
    BaggingError, BaggingLimits, BaggingSpec, DecisionTreeBag, DecisionTreeBag64,
    DecisionTreeBagError, OlsBag, OlsBag64,
};
use seqvex::models::linear::ols::{
    FitConfig32, FitConfig64, FitError32, FitError64, UnderflowPolicy, fit_f32, fit_f64,
};
use seqvex::models::trees::decision_tree::{
    TreeFitConfig, TreeFitError, TreeUnderflowPolicy, fit_tree_f32, fit_tree_f64,
};
use seqvex::models::trees::extra_trees::{
    DEFAULT_MAX_ROWS, ExtraTrees, ExtraTreesFitError, ExtraTreesSpec,
};
use seqvex::models::trees::gradient_boosting::{
    DEFAULT_RETAINED_BYTES as GB_DEFAULT_RETAINED_BYTES,
    DEFAULT_TOTAL_NODES as GB_DEFAULT_TOTAL_NODES, GradientBoosting64,
    GradientBoostingArtifactLimits, GradientBoostingError, GradientBoostingSpec32,
    GradientBoostingSpec64, MAX_DECODER_SCRATCH_BYTES, MAX_RETAINED_BYTES, MAX_TOTAL_NODES,
    fit_f32 as fit_gb_f32, fit_f64 as fit_gb_f64,
};
use seqvex::preprocessing::sampling::{
    OutcomeInterval, SampleUnit, SamplingError, SamplingMode, SamplingSpec, SequentialLimits,
    sample_training_sequential_f32,
};

fn features(n: usize) -> Vec<Vector> {
    (0..n)
        .map(|index| Vector::from_slice(&[index as f32]))
        .collect()
}

fn targets(n: usize) -> Vec<f32> {
    (0..n).map(|index| (index % 2) as f32).collect()
}

fn spec(max_rows: usize) -> ExtraTreesSpec {
    let mut spec = ExtraTreesSpec::new(1, 1, 1, 1, 0x132, 0);
    spec.limits.max_rows = max_rows;
    spec
}

fn fit_and_predict(n: usize) {
    let features = features(n);
    let targets = targets(n);
    let model = ExtraTrees::fit_f32(&features, &targets, &spec(n)).expect("fit");
    model.validate().expect("validate");
    assert!(model.predict(&features[0]).expect("predict").is_finite());
}

#[test]
fn et_rows_2_20_boundary() {
    fit_and_predict(DEFAULT_MAX_ROWS - 1);
    fit_and_predict(DEFAULT_MAX_ROWS);
}

#[test]
fn et_rows_2_20_plus_one() {
    fit_and_predict(DEFAULT_MAX_ROWS + 1);
}

#[test]
#[ignore = "host-qualified balanced 2^22 two-limb (m=2^64)"]
fn et_balanced_2_22_two_limb() {
    let half = 1usize << 21;
    let n = 1usize << 22;
    // One binary feature with equal halves: any threshold in (0, 1) yields an
    // exact 2^21 / 2^21 split.
    let features: Vec<Vector> = (0..n)
        .map(|index| Vector::from_slice(&[if index < half { 0.0 } else { 1.0 }]))
        .collect();
    let targets: Vec<f32> = (0..n)
        .map(|index| if index < half { 0.0 } else { 1.0 })
        .collect();

    // The balanced split makes the exact divisor m = n * n_L * n_R = 2^64,
    // which is above u64::MAX and therefore needs two limbs.
    let m = (n as u128) * (half as u128) * (half as u128);
    assert_eq!(m, 1u128 << 64);
    let bit_len = 128 - m.leading_zeros() as usize;
    assert_eq!(bit_len.div_ceil(64), 2, "m=2^64 needs two limbs");

    let started = std::time::Instant::now();
    let model = ExtraTrees::fit_f32(&features, &targets, &spec(n)).expect("wide 2^22 fit");
    model.validate().expect("validate");
    assert_eq!(model.predict(&features[0]).expect("predict"), 0.0);
    assert_eq!(model.predict(&features[n - 1]).expect("predict"), 1.0);
    let elapsed = started.elapsed();
    println!(
        "et_balanced_2_22_two_limb rows={n} split={half}/{half} divisor_bits={bit_len} \
         elapsed={elapsed:?} peak_rss_kb={:?}",
        peak_rss_kb()
    );
}

#[test]
fn dt_control_3_3() {
    let features = vec![
        Vector::from_slice(&[0.0]),
        Vector::from_slice(&[0.0]),
        Vector::from_slice(&[0.0]),
        Vector::from_slice(&[1.0]),
        Vector::from_slice(&[1.0]),
        Vector::from_slice(&[1.0]),
    ];
    let targets = vec![
        f32::from_bits(0x0000_0000),
        f32::from_bits(0x3e12_4925),
        f32::from_bits(0x3f92_4925),
        f32::from_bits(0x0000_0000),
        f32::from_bits(0x3e12_4925),
        f32::from_bits(0x3f93_3d45),
    ];
    let selected: Vec<usize> = (0..6).collect();
    let config = TreeFitConfig {
        min_samples_leaf: 3,
        max_depth: 1,
        max_leaves: 2,
        ..TreeFitConfig::default()
    };
    let model = fit_tree_f32(&features, &targets, &selected, &config).expect("3/3 fit");
    let predictor = model.predictor();
    let left = predictor
        .predict(&Vector::from_slice(&[0.0]))
        .expect("left predict");
    let right = predictor
        .predict(&Vector::from_slice(&[1.0]))
        .expect("right predict");
    assert!(left.is_finite() && right.is_finite());
    assert_ne!(
        left.to_bits(),
        right.to_bits(),
        "the root 3/3 split must produce two distinct leaf predictions"
    );
}

#[test]
fn bag_tree_c_compact_16_777_218() {
    let features = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])];
    let targets = vec![0.0f32, 1.0];
    let units = vec![SampleUnit {
        rows: vec![0..1, 1..2],
        outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
        sequence: 0,
    }];
    let sample_size = (1usize << 23) + 1;
    let spec =
        BaggingSpec::new(1, SamplingMode::Default, sample_size, 7, 0).with_limits(BaggingLimits {
            max_expanded_rows_per_member: 16_777_218,
            ..BaggingLimits::default()
        });
    let config = TreeFitConfig {
        min_samples_leaf: 1,
        max_depth: 1,
        max_leaves: 2,
        max_workspace_bytes: usize::MAX,
        max_split_evaluations: u64::MAX,
    };
    let model = DecisionTreeBag::fit_f32(&features, &targets, &units, &spec, &config)
        .expect("compact 16,777,218-expanded-row witness");
    let left = model.predict(&features[0]).expect("left predict");
    let right = model.predict(&features[1]).expect("right predict");
    assert!((left - 0.0).abs() < 1e-3, "left prediction {left}");
    assert!((right - 1.0).abs() < 1e-3, "right prediction {right}");
}

#[test]
fn bag_fold_id_width() {
    let features = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])];
    let targets = vec![0.0f32, 1.0];
    let units = vec![
        SampleUnit {
            rows: vec![0..1],
            outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
            sequence: 0,
        },
        SampleUnit {
            rows: vec![1..2],
            outcomes: vec![OutcomeInterval { start: 1, end: 2 }],
            sequence: 0,
        },
    ];
    let config = TreeFitConfig {
        min_samples_leaf: 1,
        max_depth: 1,
        max_leaves: 2,
        max_workspace_bytes: 64 << 20,
        max_split_evaluations: u64::MAX,
    };
    let spec = BaggingSpec::new(1, SamplingMode::Disabled, 0, 7, u32::MAX as usize + 1);
    let error = DecisionTreeBag::fit_f32(&features, &targets, &units, &spec, &config).unwrap_err();
    assert!(matches!(
        error,
        DecisionTreeBagError::Bagging(BaggingError::FoldIdTooLarge { .. })
    ));
}

#[test]
fn bagging_too_many_members_at_seed_width() {
    let features = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])];
    let targets = vec![0.0f32, 1.0];
    let units = vec![SampleUnit {
        rows: vec![0..1],
        outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
        sequence: 0,
    }];
    let config = TreeFitConfig {
        min_samples_leaf: 1,
        max_depth: 1,
        max_leaves: 2,
        max_workspace_bytes: 64 << 20,
        max_split_evaluations: u64::MAX,
    };
    let limits = BaggingLimits {
        max_members: u32::MAX as usize,
        ..BaggingLimits::default()
    };
    let spec = BaggingSpec::new(u32::MAX as usize + 1, SamplingMode::Disabled, 0, 7, 0)
        .with_limits(limits);
    let error = DecisionTreeBag::fit_f32(&features, &targets, &units, &spec, &config).unwrap_err();
    assert!(matches!(
        error,
        DecisionTreeBagError::Bagging(BaggingError::TooManyMembers { members, limit })
            if members == u32::MAX as usize + 1 && limit == u32::MAX as usize
    ));
}

#[test]
fn bag_tree_c_wide_dispatch_span() {
    let features = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])];
    let targets = vec![0.0f32, 1.0];
    // Small row count and compact-sized draw count, but a covered outcome span
    // above the compact 2^24 domain -> wide dispatch (no F32SpanUnsupported).
    let units = vec![SampleUnit {
        rows: vec![0..1, 1..2],
        outcomes: vec![OutcomeInterval {
            start: 0,
            end: (1 << 24) + 1,
        }],
        sequence: 0,
    }];
    let spec = BaggingSpec::new(1, SamplingMode::Default, 2, 7, 0).with_limits(BaggingLimits {
        max_expanded_rows_per_member: 16,
        ..BaggingLimits::default()
    });
    let config = TreeFitConfig {
        min_samples_leaf: 1,
        max_depth: 1,
        max_leaves: 2,
        max_workspace_bytes: 64 << 20,
        max_split_evaluations: u64::MAX,
    };
    let model = DecisionTreeBag::fit_f32(&features, &targets, &units, &spec, &config)
        .expect("wide dispatch with small covered-span fixture");
    assert!(model.predict(&features[0]).unwrap().is_finite());
}

#[test]
fn et_option_c_catchall() {
    // Public ExactScoreRangeExceeded with known member/path, passed through the
    // non-exhaustive downstream `other => Err(other)` catch-all.
    let original = ExtraTreesFitError::ExactScoreRangeExceeded { member: 1, path: 2 };

    fn downstream(error: ExtraTreesFitError) -> Result<(), ExtraTreesFitError> {
        match error {
            ExtraTreesFitError::FeatureLimitExceeded { features, limit } => {
                Err(ExtraTreesFitError::FeatureLimitExceeded { features, limit })
            }
            other => Err(other),
        }
    }

    match downstream(original).unwrap_err() {
        ExtraTreesFitError::ExactScoreRangeExceeded { member, path } => {
            assert_eq!(member, 1);
            assert_eq!(path, 2);
        }
        other => panic!("catch-all returned an unexpected error: {other:?}"),
    }
}

#[test]
fn gb_control_3_3() {
    let features = vec![
        Vector::from_slice(&[0.0]),
        Vector::from_slice(&[0.0]),
        Vector::from_slice(&[0.0]),
        Vector::from_slice(&[1.0]),
        Vector::from_slice(&[1.0]),
        Vector::from_slice(&[1.0]),
    ];
    let targets = vec![-3.5f32, 0.0, 0.0, 3.5, 0.0, 0.0];
    let selected: Vec<usize> = (0..6).collect();
    let gamma = f32::from_bits(0x4082_AAAA);
    let mut spec = GradientBoostingSpec32::new(1, 1, 2, 3, 0.0f32, gamma, 1.0f32);
    spec.limits.max_work = 1 << 30;
    let model = fit_gb_f32(&features, &targets, &selected, &spec).expect("gb 3/3 fit");
    let left = model
        .predict(&Vector::from_slice(&[0.0]))
        .expect("left predict");
    let right = model
        .predict(&Vector::from_slice(&[1.0]))
        .expect("right predict");
    assert!(left.is_finite() && right.is_finite());
    assert_ne!(
        left.to_bits(),
        right.to_bits(),
        "learned 3/3 root split under the near-threshold net gain"
    );
}

#[test]
fn sampler_compact_2_24_plus_one_count() {
    let units = vec![SampleUnit {
        rows: vec![0..1],
        outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
        sequence: 0,
    }];
    let spec = SamplingSpec::new(SamplingMode::Default, (1 << 24) + 1, 7);
    let error =
        sample_training_sequential_f32(&units, spec, &SequentialLimits::default()).unwrap_err();
    assert!(matches!(
        error,
        SamplingError::F32CountUnsupported {
            computed,
            limit,
        } if computed == ((1 << 24) + 1) as u128 && limit == (1 << 24) as u128
    ));
}

#[test]
fn sampler_compact_span_2_24_plus_one() {
    let units = vec![SampleUnit {
        rows: vec![0..1],
        outcomes: vec![OutcomeInterval {
            start: 0,
            end: (1 << 24) + 1,
        }],
        sequence: 0,
    }];
    let spec = SamplingSpec::new(SamplingMode::Default, 1, 7);
    let error =
        sample_training_sequential_f32(&units, spec, &SequentialLimits::default()).unwrap_err();
    assert!(matches!(
        error,
        SamplingError::F32SpanUnsupported {
            unit: 0,
            computed,
            limit,
        } if computed == ((1 << 24) + 1) as u128 && limit == (1 << 24) as u128
    ));
}

#[test]
fn sampler_compact_count_span_precedence() {
    // Both the draw count and a later unit span exceed 2^24; the count check is
    // first, so F32CountUnsupported wins.
    let units = vec![SampleUnit {
        rows: vec![0..1],
        outcomes: vec![OutcomeInterval {
            start: 0,
            end: (1 << 24) + 1,
        }],
        sequence: 0,
    }];
    let spec = SamplingSpec::new(SamplingMode::Default, (1 << 24) + 1, 7);
    let error =
        sample_training_sequential_f32(&units, spec, &SequentialLimits::default()).unwrap_err();
    assert!(matches!(error, SamplingError::F32CountUnsupported { .. }));
}

#[test]
fn sampler_compact_2_24_pass() {
    let units = vec![SampleUnit {
        rows: vec![0..1],
        outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
        sequence: 0,
    }];
    let spec = SamplingSpec::new(SamplingMode::Default, 1 << 24, 7);
    let limits = SequentialLimits {
        max_expanded_rows: 1 << 24,
        max_work_cells: 1 << 40,
        ..SequentialLimits::default()
    };
    let sample = sample_training_sequential_f32(&units, spec, &limits).expect("compact 2^24 draw");
    assert_eq!(sample.len(), 1 << 24);
}

#[test]
fn sampler_compact_1000001() {
    let units = vec![SampleUnit {
        rows: vec![0..1],
        outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
        sequence: 0,
    }];
    let spec = SamplingSpec::new(SamplingMode::Default, 1_000_001, 7);
    let limits = SequentialLimits {
        max_expanded_rows: 2_000_000,
        max_work_cells: 1 << 40,
        ..SequentialLimits::default()
    };
    let sample =
        sample_training_sequential_f32(&units, spec, &limits).expect("compact 1,000,001 draw");
    assert_eq!(sample.len(), 1_000_001);
}

fn exp_units() -> Vec<SampleUnit> {
    vec![
        SampleUnit {
            rows: vec![0..1],
            outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
            sequence: 0,
        },
        SampleUnit {
            rows: vec![1..2],
            outcomes: vec![OutcomeInterval { start: 1, end: 2 }],
            sequence: 0,
        },
    ]
}

fn exp_config() -> TreeFitConfig {
    TreeFitConfig {
        min_samples_leaf: 1,
        max_depth: 1,
        max_leaves: 2,
        max_workspace_bytes: usize::MAX,
        max_split_evaluations: u64::MAX,
    }
}

#[test]
fn bag_tree_expanded_boundary() {
    let features = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])];
    let targets = vec![0.0f32, 1.0];
    for expanded in [(1usize << 24) - 1, 1 << 24] {
        let spec =
            BaggingSpec::new(1, SamplingMode::Default, expanded, 7, 0).with_limits(BaggingLimits {
                max_expanded_rows_per_member: expanded,
                max_total_sequential_work: 1_000_000_000_000,
                ..BaggingLimits::default()
            });
        let model =
            DecisionTreeBag::fit_f32(&features, &targets, &exp_units(), &spec, &exp_config())
                .expect("expanded-row boundary fit");
        assert!(model.predict(&features[0]).unwrap().is_finite());
        assert!(model.predict(&features[1]).unwrap().is_finite());
    }
}

#[test]
fn bag_tree_c_wide_2_24_plus_one() {
    let features = vec![Vector::from_slice(&[0.0]), Vector::from_slice(&[1.0])];
    let targets = vec![0.0f32, 1.0];
    let expanded = (1usize << 24) + 1;
    let spec =
        BaggingSpec::new(1, SamplingMode::Default, expanded, 7, 0).with_limits(BaggingLimits {
            max_expanded_rows_per_member: expanded,
            max_total_sequential_work: 1_000_000_000_000,
            ..BaggingLimits::default()
        });
    let model = DecisionTreeBag::fit_f32(&features, &targets, &exp_units(), &spec, &exp_config())
        .expect("wide 2^24+1 draw fit");
    assert!(model.predict(&features[0]).unwrap().is_finite());
}

#[test]
fn sampler_outcome_span_2_53() {
    let spec = SamplingSpec::new(SamplingMode::Default, 1, 7);
    let at_limit = vec![SampleUnit {
        rows: vec![0..1],
        outcomes: vec![OutcomeInterval {
            start: 0,
            end: 1i64 << 53,
        }],
        sequence: 0,
    }];
    let error =
        sample_training_sequential_f32(&at_limit, spec, &SequentialLimits::default()).unwrap_err();
    assert!(
        matches!(error, SamplingError::F32SpanUnsupported { .. }),
        "2^53 reaches the later span check: got {error:?}"
    );

    let over = vec![SampleUnit {
        rows: vec![0..1],
        outcomes: vec![OutcomeInterval {
            start: 0,
            end: (1i64 << 53) + 1,
        }],
        sequence: 0,
    }];
    let error =
        sample_training_sequential_f32(&over, spec, &SequentialLimits::default()).unwrap_err();
    assert!(
        matches!(error, SamplingError::OutcomeSpanOverflow { .. }),
        "2^53+1 overflows first: got {error:?}"
    );
}

#[test]
fn sampler_aggregate_budget() {
    // Two members; sample_size=1,000,001 over one single-row unit gives aggregate
    // work = members*sample_size*units*2*spans = 2*1_000_001*1*2 = 4,000,004.
    let features = vec![Vector::from_slice(&[0.0])];
    let targets = vec![0.0f32];
    let units = vec![SampleUnit {
        rows: vec![0..1],
        outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
        sequence: 0,
    }];
    let config = TreeFitConfig {
        min_samples_leaf: 1,
        max_depth: 1,
        max_leaves: 2,
        max_workspace_bytes: usize::MAX,
        max_split_evaluations: u64::MAX,
    };
    let limits = |work| BaggingLimits {
        max_members: 2,
        max_expanded_rows_per_member: 1_000_001,
        max_total_sequential_work: work,
        ..BaggingLimits::default()
    };
    let reject =
        BaggingSpec::new(2, SamplingMode::Default, 1_000_001, 7, 0).with_limits(limits(2_000_002));
    let error =
        DecisionTreeBag::fit_f32(&features, &targets, &units, &reject, &config).unwrap_err();
    assert!(
        matches!(
            error,
            DecisionTreeBagError::Bagging(BaggingError::TotalSequentialWorkExceeded { .. })
        ),
        "got {error:?}"
    );

    let accept =
        BaggingSpec::new(2, SamplingMode::Default, 1_000_001, 7, 0).with_limits(limits(4_000_004));
    let model = DecisionTreeBag::fit_f32(&features, &targets, &units, &accept, &config)
        .expect("aggregate work at budget");
    assert!(model.predict(&features[0]).unwrap().is_finite());
}

#[test]
#[cfg_attr(debug_assertions, ignore = "host-qualified 2^24-row real fit")]
fn bag_tree_c_disabled_2_24_plus_one() {
    let n = (1usize << 24) + 1;
    let features: Vec<Vector> = (0..n)
        .map(|index| Vector::from_slice(&[(index % 2) as f32]))
        .collect();
    let targets: Vec<f32> = (0..n).map(|index| (index % 2) as f32).collect();
    let units = vec![SampleUnit {
        rows: vec![0..n],
        outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
        sequence: 0,
    }];
    let spec = BaggingSpec::new(1, SamplingMode::Disabled, 0, 7, 0).with_limits(BaggingLimits {
        max_expanded_rows_per_member: n,
        max_total_sequential_work: 1_000_000_000_000,
        ..BaggingLimits::default()
    });
    let config = TreeFitConfig {
        min_samples_leaf: 1,
        max_depth: 1,
        max_leaves: 2,
        max_workspace_bytes: usize::MAX,
        max_split_evaluations: u64::MAX,
    };
    let model = DecisionTreeBag::fit_f32(&features, &targets, &units, &spec, &config)
        .expect("Profile C disabled 2^24+1 fit");
    let c0 = model.predict(&features[0]).expect("C x=0");
    let c1 = model.predict(&features[1]).expect("C x=1");
    assert!((c0 - 0.0).abs() < 1e-6 && (c1 - 1.0).abs() < 1e-6);
    let rss = peak_rss_kb().unwrap_or(0);
    assert!(rss > 0);
    println!("bag_tree_c_disabled_2_24_plus_one rows={n} C=({c0},{c1}) peak_rss_kb={rss}");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "host-qualified 2^24-row real fit")]
fn bag_tree_a_b_2_24_plus_one() {
    let n = (1usize << 24) + 1;
    let features: Vec<Vector64> = (0..n)
        .map(|index| Vector64::from_slice(&[(index % 2) as f64]))
        .collect();
    let targets: Vec<f64> = (0..n).map(|index| (index % 2) as f64).collect();
    let units = vec![SampleUnit {
        rows: vec![0..n],
        outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
        sequence: 0,
    }];
    let spec = BaggingSpec::new(1, SamplingMode::Disabled, 0, 7, 0).with_limits(BaggingLimits {
        max_expanded_rows_per_member: n,
        max_total_sequential_work: 1_000_000_000_000,
        ..BaggingLimits::default()
    });
    let config = TreeFitConfig {
        min_samples_leaf: 1,
        max_depth: 1,
        max_leaves: 2,
        max_workspace_bytes: usize::MAX,
        max_split_evaluations: u64::MAX,
    };
    let model = DecisionTreeBag64::fit(&features, &targets, &units, &spec, &config)
        .expect("Profile A disabled 2^24+1 fit");
    let a0 = model.predict(&features[0]).expect("A x=0");
    let a1 = model.predict(&features[1]).expect("A x=1");
    assert!((a0 - 0.0).abs() < 1e-6 && (a1 - 1.0).abs() < 1e-6);

    let serving = DecisionTreeBag::fit_from_f64(
        &features,
        &targets,
        &units,
        &spec,
        &config,
        TreeUnderflowPolicy::Reject,
    )
    .expect("Profile B serving fit");
    let b0 = serving.predict(&Vector::from_slice(&[0.0])).expect("B x=0");
    let b1 = serving.predict(&Vector::from_slice(&[1.0])).expect("B x=1");
    assert!((b0 - 0.0).abs() < 1e-6 && (b1 - 1.0).abs() < 1e-6);

    let rss = peak_rss_kb().unwrap_or(0);
    assert!(rss > 0);
    println!("bag_tree_a_b_2_24_plus_one rows={n} A=({a0},{a1}) B=({b0},{b1}) peak_rss_kb={rss}");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "host-qualified 2^24-row real fit")]
fn bag_ols_2_24_plus_one() {
    let n = (1usize << 24) + 1;
    let spec = BaggingSpec::new(1, SamplingMode::Disabled, 0, 7, 0).with_limits(BaggingLimits {
        max_expanded_rows_per_member: n,
        max_total_sequential_work: 1_000_000_000_000,
        ..BaggingLimits::default()
    });

    let mut a = (0.0f64, 0.0f64);
    let mut b = (0.0f32, 0.0f32);
    let mut c = (0.0f32, 0.0f32);

    // f64 features/targets: Profile A (native f64) and Profile B (f64 fit, checked f32 serving).
    {
        let features: Vec<Vector64> = (0..n)
            .map(|index| Vector64::from_slice(&[(index % 2) as f64]))
            .collect();
        let targets: Vec<f64> = (0..n).map(|index| (index % 2) as f64).collect();
        let units = vec![SampleUnit {
            rows: vec![0..n],
            outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
            sequence: 0,
        }];
        let config = FitConfig64 {
            intercept: true,
            max_workspace_bytes: 1 << 30,
            max_features: None,
            rank_threshold: 1.0,
        };
        // Profile A: OlsBag64::fit (f64).
        let model_a = OlsBag64::fit(&features, &targets, &units, &spec, &config)
            .expect("A disabled 2^24+1 OLS bag");
        a.0 = model_a
            .predict(&Vector64::from_slice(&[0.0]))
            .expect("A x=0");
        a.1 = model_a
            .predict(&Vector64::from_slice(&[1.0]))
            .expect("A x=1");
        assert!((a.0 - 0.0).abs() < 1e-6 && (a.1 - 1.0).abs() < 1e-6);
        // Profile B: OlsBag::fit_from_f64 (f64 fit, checked f32 serving).
        let model_b = OlsBag::fit_from_f64(
            &features,
            &targets,
            &units,
            &spec,
            &config,
            UnderflowPolicy::Reject,
        )
        .expect("B disabled 2^24+1 OLS bag");
        b.0 = model_b.predict(&Vector::from_slice(&[0.0])).expect("B x=0");
        b.1 = model_b.predict(&Vector::from_slice(&[1.0])).expect("B x=1");
        assert!((b.0 - 0.0).abs() < 1e-3 && (b.1 - 1.0).abs() < 1e-3);
    }

    // f32 features/targets: Profile C (native f32).
    {
        let features: Vec<Vector> = (0..n)
            .map(|index| Vector::from_slice(&[(index % 2) as f32]))
            .collect();
        let targets: Vec<f32> = (0..n).map(|index| (index % 2) as f32).collect();
        let units = vec![SampleUnit {
            rows: vec![0..n],
            outcomes: vec![OutcomeInterval { start: 0, end: 1 }],
            sequence: 0,
        }];
        let config = FitConfig32 {
            intercept: true,
            max_workspace_bytes: 1 << 30,
            max_features: None,
            rank_threshold: 1.0,
        };
        let model_c = OlsBag::fit_f32(&features, &targets, &units, &spec, &config)
            .expect("C disabled 2^24+1 OLS bag");
        c.0 = model_c.predict(&Vector::from_slice(&[0.0])).expect("C x=0");
        c.1 = model_c.predict(&Vector::from_slice(&[1.0])).expect("C x=1");
        assert!((c.0 - 0.0).abs() < 1e-3 && (c.1 - 1.0).abs() < 1e-3);
    }

    let rss = peak_rss_kb().unwrap_or(0);
    assert!(rss > 0);
    println!(
        "bag_ols_2_24_plus_one rows={n} A=({},{}) B=({},{}) C=({},{}) peak_rss_kb={rss}",
        a.0, a.1, b.0, b.1, c.0, c.1
    );
}

#[test]
#[cfg_attr(debug_assertions, ignore = "host-qualified 2^24-row real fit")]
fn ols_rank_n_2_24_p2() {
    let n = 1usize << 24;
    let features: Vec<Vector> = (0..n)
        .map(|index| {
            let parity = if index % 2 == 0 { 1.0f32 } else { -1.0f32 };
            Vector::from_slice(&[1.0 + 1e-5 * parity])
        })
        .collect();
    let targets: Vec<f32> = features.iter().map(|row| row.as_slice()[0]).collect(); // y = x
    let selected: Vec<usize> = (0..n).collect();

    // Default R1 multiplier (rank_threshold = 1.0) keeps rank 2 on the
    // near-collinear design x_i = 1 + 1e-5*(-1)^i.
    let r1 = FitConfig32 {
        intercept: true,
        max_workspace_bytes: 1 << 30,
        max_features: None,
        rank_threshold: 1.0,
    };
    let model = fit_f32(&features, &targets, &selected, &r1).expect("R1 rank-2 fit");
    let diagnostics = model.diagnostics();
    assert_eq!(diagnostics.rows, n);
    assert_eq!(diagnostics.required_rank, 2);
    assert_eq!(diagnostics.rank, 2, "default R1 keeps rank 2");
    let prediction = model
        .predictor()
        .predict(&Vector::from_slice(&[1.0]))
        .expect("learned prediction");
    assert!(prediction.is_finite());

    // R0-equivalent cutoff: at p=2, c_rank = 2^23 makes R1's cutoff equal the
    // landed R0 cutoff at N=2^24 (tau == |R00|); the near-collinear pivot is
    // dropped -> RankDeficient.
    let r0_equivalent = FitConfig32 {
        intercept: true,
        max_workspace_bytes: 1 << 30,
        max_features: None,
        rank_threshold: (1u32 << 23) as f32,
    };
    let error = fit_f32(&features, &targets, &selected, &r0_equivalent).unwrap_err();
    assert!(
        matches!(error, FitError32::RankDeficient { .. }),
        "R0-equivalent must be RankDeficient, got {error:?}"
    );

    let rss = peak_rss_kb().unwrap_or(0);
    assert!(rss > 0);
    println!(
        "ols_rank_n_2_24_p2 rows={n} rank={} required={} prediction={prediction} r0_equivalent=RankDeficient peak_rss_kb={rss}",
        diagnostics.rank, diagnostics.required_rank
    );
}

#[test]
fn ols_f32_above_default_workspace() {
    let n = 4_000_000usize;
    let p = 16usize;
    let features: Vec<Vector> = (0..n)
        .map(|index| {
            let pattern = index % 32;
            let row: Vec<f32> = (0..p)
                .map(|column| {
                    if ((pattern as u32 & (column as u32 + 1)).count_ones() % 2) == 0 {
                        1.0f32
                    } else {
                        -1.0f32
                    }
                })
                .collect();
            Vector::from_slice(&row)
        })
        .collect();
    let targets: Vec<f32> = features.iter().map(|row| 1.0 + row.as_slice()[0]).collect();
    let selected: Vec<usize> = (0..n).collect();

    let default = FitConfig32::default();
    let requested = match fit_f32(&features, &targets, &selected, &default).unwrap_err() {
        FitError32::Capacity { requested, .. } => requested,
        other => panic!("expected Capacity, got {other:?}"),
    };
    assert!(
        requested > 256 << 20,
        "requested {requested} must exceed the 256 MiB default"
    );

    let raised = FitConfig32 {
        max_workspace_bytes: requested,
        ..FitConfig32::default()
    };
    let started = std::time::Instant::now();
    let model = fit_f32(&features, &targets, &selected, &raised).expect("raised-budget fit");
    let elapsed = started.elapsed();
    let mut plus = vec![0.0f32; p];
    plus[0] = 1.0;
    let mut minus = vec![0.0f32; p];
    minus[0] = -1.0;
    let plus_prediction = model
        .predictor()
        .predict(&Vector::from_slice(&plus))
        .expect("plus predict");
    let minus_prediction = model
        .predictor()
        .predict(&Vector::from_slice(&minus))
        .expect("minus predict");
    assert!(
        (plus_prediction - 2.0).abs() < 1e-3,
        "x0=+1 prediction {plus_prediction}"
    );
    assert!(
        minus_prediction.abs() < 1e-3,
        "x0=-1 prediction {minus_prediction}"
    );
    println!(
        "ols_f32_above_default_workspace requested={requested} elapsed={elapsed:?} \
         plus={plus_prediction} minus={minus_prediction} peak_rss_kb={:?}",
        peak_rss_kb()
    );
}

fn gb_spec(rows: usize, workspace: usize) -> GradientBoostingSpec32 {
    let mut spec = GradientBoostingSpec32::new(1, 1, 2, 1, 0.0_f32, 0.0_f32, 0.5_f32);
    spec.limits.max_rows = rows;
    spec.limits.max_workspace_bytes = workspace;
    spec
}

fn gb_fixture(n: usize) -> (Vec<Vector>, Vec<f32>, Vec<usize>) {
    let features = (0..n)
        .map(|index| Vector::from_slice(&[index as f32]))
        .collect();
    let targets = (0..n).map(|index| (index % 4) as f32).collect();
    (features, targets, (0..n).collect())
}

#[test]
fn gb_rows_2_20_boundary() {
    for n in [(1usize << 20) - 1, 1usize << 20] {
        let (features, targets, selected) = gb_fixture(n);
        let spec = gb_spec(n, 160 << 20);
        let model = fit_gb_f32(&features, &targets, &selected, &spec).expect("gb fit");
        assert!(
            model
                .predict(&Vector::from_slice(&[0.0]))
                .expect("predict")
                .is_finite()
        );
    }
}

#[test]
fn gb_rows_2_20_plus_one() {
    let n = (1usize << 20) + 1;
    let (features, targets, selected) = gb_fixture(n);
    let spec = gb_spec(n, 160 << 20);
    let model = fit_gb_f32(&features, &targets, &selected, &spec).expect("gb wide fit");
    assert!(
        model
            .predict(&Vector::from_slice(&[0.0]))
            .expect("predict")
            .is_finite()
    );
}

#[test]
fn gb_fit_workspace_above_old_cap() {
    // Configured workspace above the old 512 MiB cap on a small fit:
    // configuration-admission evidence only (actual demand is far below 512 MiB).
    let (features, targets, selected) = gb_fixture(4);
    let spec = gb_spec(4, (512usize << 20) + 1);
    let model = fit_gb_f32(&features, &targets, &selected, &spec).expect("raised workspace fit");
    assert!(
        model
            .predict(&Vector::from_slice(&[0.0]))
            .expect("predict")
            .is_finite()
    );
}

#[cfg_attr(debug_assertions, ignore = "release-only boundary")]
#[test]
fn gb_artifact_above_default_within_hard_caps() {
    let n = 1_024usize;
    let features: Vec<Vector64> = (0..n)
        .map(|index| Vector64::from_slice(&[index as f64]))
        .collect();
    let targets: Vec<f64> = (0..n).map(|index| index as f64).collect();
    let selected: Vec<usize> = (0..n).collect();
    let spec = |rounds: usize| {
        let mut spec = GradientBoostingSpec64::new(rounds, 10, 1_024, 1, 0.0, 0.0, 1.0 / 4096.0);
        spec.limits.max_rows = n;
        spec.limits.max_workspace_bytes = 512 << 20;
        spec.limits.max_total_nodes = MAX_TOTAL_NODES;
        spec.limits.max_retained_bytes = MAX_RETAINED_BYTES;
        spec.limits.max_work = u64::MAX;
        spec
    };

    let pilot = fit_gb_f64(&features, &targets, &selected, &spec(4)).expect("pilot fit");
    let pilot_nodes: usize = pilot.trees().iter().map(|tree| tree.nodes().len()).sum();
    assert!(
        pilot_nodes >= 4 * 2_000,
        "pilot did not reach full growth: {pilot_nodes} nodes"
    );

    let model = fit_gb_f64(&features, &targets, &selected, &spec(1_100)).expect("full fit");
    let nodes: usize = model.trees().iter().map(|tree| tree.nodes().len()).sum();
    let retained = model.retained_bytes();
    assert!(
        nodes > GB_DEFAULT_TOTAL_NODES,
        "nodes {nodes} must exceed default"
    );
    assert!(
        retained > GB_DEFAULT_RETAINED_BYTES,
        "retained {retained} must exceed default"
    );
    let bytes = model.export_to().unwrap();
    println!(
        "gb_above_default rounds={} nodes={nodes} retained={retained} encoded={}",
        model.rounds(),
        bytes.len()
    );

    let node_cap = GradientBoostingArtifactLimits {
        max_encoded_bytes: MAX_RETAINED_BYTES,
        max_retained_bytes: MAX_RETAINED_BYTES,
        max_decoder_scratch_bytes: MAX_DECODER_SCRATCH_BYTES,
        max_total_nodes: GB_DEFAULT_TOTAL_NODES,
    };
    assert!(matches!(
        GradientBoosting64::import_from(&bytes, node_cap),
        Err(GradientBoostingError::ArtifactCount { .. })
    ));

    let retained_cap = GradientBoostingArtifactLimits {
        max_encoded_bytes: MAX_RETAINED_BYTES,
        max_retained_bytes: GB_DEFAULT_RETAINED_BYTES,
        max_decoder_scratch_bytes: MAX_DECODER_SCRATCH_BYTES,
        max_total_nodes: MAX_TOTAL_NODES,
    };
    assert!(matches!(
        GradientBoosting64::import_from(&bytes, retained_cap),
        Err(GradientBoostingError::RetainedCapExceeded { .. })
    ));

    let raised = GradientBoostingArtifactLimits {
        max_encoded_bytes: MAX_RETAINED_BYTES,
        max_retained_bytes: MAX_RETAINED_BYTES,
        max_decoder_scratch_bytes: MAX_DECODER_SCRATCH_BYTES,
        max_total_nodes: MAX_TOTAL_NODES,
    };
    let restored = GradientBoosting64::import_from(&bytes, raised).expect("raised import");
    for x in [0.0f64, 100.0, 500.0, 1023.0] {
        let probe = Vector64::from_slice(&[x]);
        assert_eq!(
            model.predict(&probe).unwrap().to_bits(),
            restored.predict(&probe).unwrap().to_bits(),
            "prediction bits differ at x={x}"
        );
    }
}

fn peak_rss_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        line.strip_prefix("VmHWM:")
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.parse().ok())
    })
}

fn dt_config() -> TreeFitConfig {
    TreeFitConfig {
        min_samples_leaf: 1,
        max_depth: 2,
        max_leaves: 4,
        ..TreeFitConfig::default()
    }
}

#[test]
fn dt_workspace_boundary() {
    let features: Vec<Vector> = (0..16)
        .map(|index| Vector::from_slice(&[index as f32, (index % 3) as f32]))
        .collect();
    let targets: Vec<f32> = (0..16).map(|index| ((index * 7) % 5) as f32).collect();
    let selected: Vec<usize> = (0..16).collect();
    let config = dt_config();
    let base = fit_tree_f32(&features, &targets, &selected, &config).expect("base");
    let required = base.diagnostics().requested_workspace_bytes;
    let below = TreeFitConfig {
        max_workspace_bytes: required - 1,
        ..config
    };
    assert!(matches!(
        fit_tree_f32(&features, &targets, &selected, &below),
        Err(TreeFitError::Capacity { .. })
    ));
    let at = TreeFitConfig {
        max_workspace_bytes: required,
        ..config
    };
    let model = fit_tree_f32(&features, &targets, &selected, &at).expect("at required");
    assert!(
        model
            .predictor()
            .predict(&features[0])
            .expect("predict")
            .is_finite()
    );
}

#[test]
fn dt_workspace_boundary_a() {
    let features: Vec<Vector64> = (0..16)
        .map(|index| Vector64::from_slice(&[index as f64, (index % 3) as f64]))
        .collect();
    let targets: Vec<f64> = (0..16).map(|index| ((index * 7) % 5) as f64).collect();
    let selected: Vec<usize> = (0..16).collect();
    let config = dt_config();
    let base = fit_tree_f64(&features, &targets, &selected, &config).expect("base");
    let required = base.diagnostics().requested_workspace_bytes;
    let below = TreeFitConfig {
        max_workspace_bytes: required - 1,
        ..config
    };
    assert!(matches!(
        fit_tree_f64(&features, &targets, &selected, &below),
        Err(TreeFitError::Capacity { .. })
    ));
    let at = TreeFitConfig {
        max_workspace_bytes: required,
        ..config
    };
    let model = fit_tree_f64(&features, &targets, &selected, &at).expect("at required");
    assert!(
        model
            .predictor()
            .predict(&features[0])
            .expect("predict")
            .is_finite()
    );
}

#[test]
fn ols_workspace_boundary() {
    let features: Vec<Vector> = (0..16)
        .map(|index| Vector::from_slice(&[index as f32, (index * index) as f32]))
        .collect();
    let targets: Vec<f32> = (0..16).map(|index| 1.0 + 2.0 * index as f32).collect();
    let selected: Vec<usize> = (0..16).collect();
    let base = fit_f32(&features, &targets, &selected, &FitConfig32::default()).expect("base");
    let required = base.diagnostics().requested_workspace_bytes;
    let below = FitConfig32 {
        max_workspace_bytes: required - 1,
        ..FitConfig32::default()
    };
    assert!(matches!(
        fit_f32(&features, &targets, &selected, &below),
        Err(FitError32::Capacity { .. })
    ));
    let at = FitConfig32 {
        max_workspace_bytes: required,
        ..FitConfig32::default()
    };
    let model = fit_f32(&features, &targets, &selected, &at).expect("at required");
    assert!(
        model
            .predictor()
            .predict(&Vector::from_slice(&[2.0, 4.0]))
            .expect("predict")
            .is_finite()
    );
}

#[test]
fn ols_workspace_boundary_a() {
    let features: Vec<Vector64> = (0..16)
        .map(|index| Vector64::from_slice(&[index as f64, (index * index) as f64]))
        .collect();
    let targets: Vec<f64> = (0..16).map(|index| 1.0 + 2.0 * index as f64).collect();
    let selected: Vec<usize> = (0..16).collect();
    let base = fit_f64(&features, &targets, &selected, &FitConfig64::default()).expect("base");
    let required = base.diagnostics().requested_workspace_bytes;
    let below = FitConfig64 {
        max_workspace_bytes: required - 1,
        ..FitConfig64::default()
    };
    assert!(matches!(
        fit_f64(&features, &targets, &selected, &below),
        Err(FitError64::Capacity { .. })
    ));
    let at = FitConfig64 {
        max_workspace_bytes: required,
        ..FitConfig64::default()
    };
    let model = fit_f64(&features, &targets, &selected, &at).expect("at required");
    assert!(
        model
            .predictor()
            .predict(&Vector64::from_slice(&[2.0, 4.0]))
            .expect("predict")
            .is_finite()
    );
}
