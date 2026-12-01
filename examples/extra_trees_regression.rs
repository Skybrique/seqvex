//! Runnable Extra Trees regression workflow on the authored displacement
//! fixture.
//!
//! The fixture `examples/data/displacement_time_offset.csv` is the repository's
//! small teaching input: `DisplacementMeters` is the feature and
//! `TimeOffsetSeconds` is the target. It is not a physical-law measurement or a
//! chronological-validation dataset. The example ingests it, fits Profiles A,
//! B and C from the same rows, validates each candidate, and predicts one
//! query. Installation is left to the caller; this example does not replace any
//! externally active model.

use std::process::ExitCode;

use seqvex::foundation::numerical::{Vector, Vector64};
use seqvex::models::trees::decision_tree::TreeUnderflowPolicy;
use seqvex::models::trees::extra_trees::{ExtraTrees, ExtraTrees64, ExtraTreesSpec};

const CSV: &[u8] = include_bytes!("data/displacement_time_offset.csv");

fn load() -> Result<(Vec<Vector64>, Vec<f64>), String> {
    let text =
        std::str::from_utf8(CSV).map_err(|error| format!("fixture is not UTF-8: {error}"))?;
    let mut features = Vec::new();
    let mut targets = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        if line_number == 0 {
            continue;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut fields = line.split(',');
        let feature = fields
            .next()
            .ok_or_else(|| format!("row {line_number} has no feature"))?
            .parse::<f64>()
            .map_err(|error| format!("row {line_number} feature: {error}"))?;
        let target = fields
            .next()
            .ok_or_else(|| format!("row {line_number} has no target"))?
            .parse::<f64>()
            .map_err(|error| format!("row {line_number} target: {error}"))?;
        features.push(Vector64::from_slice(&[feature]));
        targets.push(target);
    }
    if features.is_empty() {
        return Err("fixture has no data rows".into());
    }
    Ok((features, targets))
}

fn run() -> Result<(), String> {
    let (features64, targets64) = load()?;
    let features32: Vec<Vector> = features64
        .iter()
        .map(|row| {
            let narrowed: Vec<f32> = row.as_slice().iter().map(|value| *value as f32).collect();
            Vector::from_slice(&narrowed)
        })
        .collect();
    let targets32: Vec<f32> = targets64.iter().map(|value| *value as f32).collect();

    let spec = ExtraTreesSpec::new(8, 1, 4, 1, 0x1180_0101, 0);

    let a = ExtraTrees64::fit_f64(&features64, &targets64, &spec)
        .map_err(|error| format!("A fit failed: {error}"))?;
    a.validate()
        .map_err(|error| format!("A admission failed: {error}"))?;

    let b = a
        .to_serving_f32(TreeUnderflowPolicy::Reject)
        .map_err(|error| format!("B conversion failed: {error}"))?;
    b.validate()
        .map_err(|error| format!("B admission failed: {error}"))?;

    let c = ExtraTrees::fit_f32(&features32, &targets32, &spec)
        .map_err(|error| format!("C fit failed: {error}"))?;
    c.validate()
        .map_err(|error| format!("C admission failed: {error}"))?;

    let query64 = Vector64::from_slice(&[3.0]);
    let query32 = Vector::from_slice(&[3.0]);
    let a_prediction = a
        .predict(&query64)
        .map_err(|error| format!("A prediction failed: {error}"))?;
    let b_prediction = b
        .predict(&query32)
        .map_err(|error| format!("B prediction failed: {error}"))?;
    let c_prediction = c
        .predict(&query32)
        .map_err(|error| format!("C prediction failed: {error}"))?;

    if !a_prediction.is_finite() || !b_prediction.is_finite() || !c_prediction.is_finite() {
        return Err("a profile produced a non-finite prediction".into());
    }

    println!(
        "rows={} members={} A={a_prediction:.6} B={b_prediction:.6} C={c_prediction:.6}",
        features64.len(),
        a.members().len()
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("extra_trees_regression: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn example_workflow_succeeds() {
        super::run().expect("extra trees regression example");
    }
}
