//! Runnable Gradient Boosting regression workflow: data, fit, validate, predict.
//!
//! The example consumes the repository's authored teaching CSV
//! (`examples/data/displacement_time_offset.csv`), fits Profiles A and C, derives
//! B by checked conversion, validates each candidate through an SXGB artifact
//! round trip, and predicts one query. It writes a small evidence directory for
//! the caller. Installation is left to the caller; no externally active model is
//! replaced.

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use sha2::{Digest, Sha256};

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::trees::gradient_boosting::{
    GradientBoostingArtifactLimits, GradientBoostingSpec32, GradientBoostingSpec64, ServingProfile,
    fit_f32, fit_f64,
};

const QUERY: f64 = 6.5;
const ROUNDS: usize = 4;
const DEPTH: usize = 2;
const LEAVES: usize = 4;
const MIN_LEAF: usize = 1;
const LAMBDA: f64 = 0.0;
const GAMMA: f64 = 0.0;
const LEARNING_RATE: f64 = 0.5;

fn load(path: &Path) -> Result<(Vec<f64>, Vec<f64>), String> {
    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|error| format!("{} is not UTF-8: {error}", path.display()))?;
    let mut rows = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line_number == 0 {
            if line != "DisplacementMeters,TimeOffsetSeconds" {
                return Err(format!("unexpected header: {line}"));
            }
            continue;
        }
        let (feature, target) = line
            .split_once(',')
            .ok_or_else(|| format!("row {line_number}: expected feature,target"))?;
        let feature = feature
            .parse::<f64>()
            .map_err(|error| format!("row {line_number} feature: {error}"))?;
        let target = target
            .parse::<f64>()
            .map_err(|error| format!("row {line_number} target: {error}"))?;
        if !feature.is_finite() || !target.is_finite() {
            return Err(format!("row {line_number}: non-finite value"));
        }
        rows.push((feature, target));
    }
    if rows.is_empty() {
        return Err("no data rows".into());
    }
    Ok(rows.into_iter().unzip())
}

fn narrow(value: f64) -> Result<f32, String> {
    if !value.is_finite() {
        return Err("non-finite value".into());
    }
    if value.abs() > f32::MAX as f64 {
        return Err("value overflows f32".into());
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() {
        return Err("narrowed value is not finite".into());
    }
    if value != 0.0 && narrowed == 0.0 {
        return Err("nonzero value underflows to zero".into());
    }
    Ok(narrowed)
}

fn prepare_evidence(path: &Path) -> Result<(), String> {
    if path.exists() {
        if !path.is_dir() {
            return Err(format!("{} exists and is not a directory", path.display()));
        }
        let mut entries =
            fs::read_dir(path).map_err(|error| format!("{}: {error}", path.display()))?;
        if entries.next().is_some() {
            return Err(format!(
                "refusing to reuse non-empty evidence directory {}",
                path.display()
            ));
        }
    } else {
        fs::create_dir_all(path).map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(())
}

fn run(input: &Path, evidence: &Path) -> Result<String, String> {
    prepare_evidence(evidence)?;
    let (features64, targets64) = load(input)?;
    let features64: Vec<Vector64> = features64
        .iter()
        .map(|value| Vector64::from_slice(&[*value]))
        .collect();
    let features32: Vec<Vector> = features64
        .iter()
        .map(|row| {
            let value = narrow(row.as_slice()[0])?;
            Ok(Vector::from_slice(&[value]))
        })
        .collect::<Result<_, String>>()?;
    let targets32: Vec<f32> = targets64
        .iter()
        .map(|value| narrow(*value))
        .collect::<Result<_, String>>()?;
    let selected: Vec<usize> = (0..features64.len()).collect();

    let spec64 = GradientBoostingSpec64::new(
        ROUNDS,
        DEPTH,
        LEAVES,
        MIN_LEAF,
        LAMBDA,
        GAMMA,
        LEARNING_RATE,
    );
    let spec32 = GradientBoostingSpec32::new(
        ROUNDS,
        DEPTH,
        LEAVES,
        MIN_LEAF,
        LAMBDA as f32,
        GAMMA as f32,
        LEARNING_RATE as f32,
    );
    spec64
        .validate()
        .map_err(|error| format!("A spec: {error}"))?;
    spec32
        .validate()
        .map_err(|error| format!("C spec: {error}"))?;

    let a = fit_f64(&features64, &targets64, &selected, &spec64)
        .map_err(|error| format!("A fit: {error:?}"))?;
    let b = a
        .to_serving_f32()
        .map_err(|error| format!("B conversion: {error:?}"))?;
    let c = fit_f32(&features32, &targets32, &selected, &spec32)
        .map_err(|error| format!("C fit: {error:?}"))?;

    let limits = GradientBoostingArtifactLimits::default();
    let a_bytes = a
        .export_to()
        .map_err(|error| format!("A export: {error:?}"))?;
    let a_restored =
        seqvex::models::trees::gradient_boosting::GradientBoosting64::import_from(&a_bytes, limits)
            .map_err(|error| format!("A import: {error:?}"))?;
    let b_bytes = b
        .export_to()
        .map_err(|error| format!("B export: {error:?}"))?;
    let b_restored = seqvex::models::trees::gradient_boosting::GradientBoosting::import_from(
        &b_bytes,
        ServingProfile::B,
        limits,
    )
    .map_err(|error| format!("B import: {error:?}"))?;
    let c_bytes = c
        .export_to()
        .map_err(|error| format!("C export: {error:?}"))?;
    let c_restored = seqvex::models::trees::gradient_boosting::GradientBoosting::import_from(
        &c_bytes,
        ServingProfile::C,
        limits,
    )
    .map_err(|error| format!("C import: {error:?}"))?;

    let query64 = Vector64::from_slice(&[QUERY]);
    let query32 = Vector::from_slice(&[QUERY as f32]);
    let a_prediction = a
        .predict(&query64)
        .map_err(|error| format!("A predict: {error:?}"))?;
    let b_prediction = b
        .predict(&query32)
        .map_err(|error| format!("B predict: {error:?}"))?;
    let c_prediction = c
        .predict(&query32)
        .map_err(|error| format!("C predict: {error:?}"))?;
    let a_restored_prediction = a_restored
        .predict(&query64)
        .map_err(|error| format!("A restored predict: {error:?}"))?;
    let b_restored_prediction = b_restored
        .predict(&query32)
        .map_err(|error| format!("B restored predict: {error:?}"))?;
    let c_restored_prediction = c_restored
        .predict(&query32)
        .map_err(|error| format!("C restored predict: {error:?}"))?;
    if a_prediction.to_bits() != a_restored_prediction.to_bits()
        || b_prediction.to_bits() != b_restored_prediction.to_bits()
        || c_prediction.to_bits() != c_restored_prediction.to_bits()
    {
        return Err("artifact round trip changed a prediction".into());
    }
    if !a_prediction.is_finite() || !b_prediction.is_finite() || !c_prediction.is_finite() {
        return Err("a profile produced a non-finite prediction".into());
    }

    let digest = format!(
        "{:x}",
        Sha256::digest(
            fs::read(input).map_err(|error| { format!("{}: {error}", input.display()) })?
        )
    );
    let summary = format!(
        "rows={} features=1 rounds={ROUNDS} A_trees={} A_prediction={a_prediction:.6} B_prediction={b_prediction:.6} C_prediction={c_prediction:.6} A_artifact_bytes={} B_artifact_bytes={} C_artifact_bytes={} input_sha256={digest}",
        features64.len(),
        a.trees().len(),
        a_bytes.len(),
        b_bytes.len(),
        c_bytes.len(),
    );
    fs::write(
        evidence.join("manifest.txt"),
        format!(
            "command: gradient_boosting_regression\ninput: {}\n{summary}\n",
            input.display()
        ),
    )
    .map_err(|error| format!("manifest: {error}"))?;
    fs::write(
        evidence.join("predictions.csv"),
        format!(
            "query,profile,prediction\n{QUERY},A,{a_prediction:.9}\n{QUERY},B,{b_prediction:.9}\n{QUERY},C,{c_prediction:.9}\n"
        ),
    )
    .map_err(|error| format!("predictions: {error}"))?;
    fs::write(
        evidence.join("status.txt"),
        format!("status: complete\n{summary}\n"),
    )
    .map_err(|error| format!("status: {error}"))?;
    Ok(summary)
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().collect();
    if arguments.len() != 3 {
        eprintln!("usage: gradient_boosting_regression <input.csv> <evidence-dir>");
        return ExitCode::FAILURE;
    }
    match run(Path::new(&arguments[1]), Path::new(&arguments[2])) {
        Ok(summary) => {
            println!("{summary}");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("gradient_boosting_regression: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn unique(prefix: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "{prefix}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ))
    }

    #[test]
    fn example_workflow_succeeds() {
        let root = unique("seqvex-gb-regression");
        let input = root.join("input.csv");
        let evidence = root.join("evidence");
        fs::create_dir_all(&root).expect("temp root");
        fs::write(&input, include_bytes!("data/displacement_time_offset.csv")).expect("fixture");
        let summary = run(&input, &evidence).expect("gradient boosting regression example");
        assert!(summary.contains("rows=8"));
        assert!(evidence.join("manifest.txt").is_file());
        let _ = fs::remove_dir_all(root);
    }
}
