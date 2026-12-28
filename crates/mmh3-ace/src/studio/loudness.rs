use crate::pipeline::check_cancelled;
use ebur128::{EbuR128, Mode};
use serde::{Deserialize, Serialize};

/// Loudness before the boundary fades. A missing level indicates silence.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Loudness {
    pub reference_lufs: Option<f64>,
    pub input_lufs: Option<f64>,
    pub gain_db: f64,
    pub peak_limited: bool,
}

const SECOND: usize = 48000 * 2;

fn measure(pcm: &[i16], mode: Mode) -> Result<EbuR128, String> {
    let mut meter = EbuR128::new(2, 48000, mode).map_err(|e| e.to_string())?;
    for chunk in pcm.chunks(SECOND) {
        check_cancelled()?;
        meter.add_frames_i16(chunk).map_err(|e| e.to_string())?;
    }
    // Use the same first 400 ms block for both sides of very short edits.
    if pcm.len() < SECOND * 2 / 5 {
        meter
            .add_frames_i16(&vec![0; SECOND * 2 / 5 - pcm.len()])
            .map_err(|e| e.to_string())?;
    }
    Ok(meter)
}

fn level(meter: &EbuR128) -> Result<Option<f64>, String> {
    let db = meter.loudness_global().map_err(|e| e.to_string())?;
    Ok(db.is_finite().then_some(db))
}

pub(super) fn apply(
    original: &[i16],
    insert: &mut [i16],
    extending: bool,
) -> Result<Loudness, String> {
    // A continuation follows the level near the join. Repainting targets
    // the displaced passage, including any intentional dynamic contrast.
    let len = if extending {
        original.len().min(insert.len()).min(3 * SECOND)
    } else {
        insert.len()
    };
    let reference = if extending {
        &original[original.len() - len..]
    } else {
        original
    };
    let reference_lufs = level(&measure(reference, Mode::I)?)?;
    let input = measure(insert, Mode::I | Mode::TRUE_PEAK)?;
    let input_lufs = if len == insert.len() {
        level(&input)?
    } else {
        level(&measure(&insert[..len], Mode::I)?)?
    };
    let mut report = Loudness {
        reference_lufs,
        input_lufs,
        gain_db: 0.,
        peak_limited: false,
    };
    if let (Some(target), Some(source)) = (reference_lufs, input_lufs)
        && target > -60.
        && source > -60.
    {
        let desired = (target - source).clamp(-12., 12.);
        // Check the full insert even when only its head set the level.
        let peak = input
            .true_peak(0)
            .map_err(|e| e.to_string())?
            .max(input.true_peak(1).map_err(|e| e.to_string())?);
        let headroom = (-1. - 20. * peak.log10()).max(0.);
        report.gain_db = desired.min(headroom);
        report.peak_limited = desired > headroom;
        let gain = 10_f64.powf(report.gain_db / 20.);
        for sample in insert {
            *sample = (*sample as f64 * gain).round() as i16;
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tone(amp: f64) -> Vec<i16> {
        (0..48000)
            .flat_map(|i| {
                let x = (amp * (i as f64 * std::f64::consts::TAU / 48.).sin()).round() as i16;
                [x, -x]
            })
            .collect()
    }

    #[test]
    fn corrects_known_gain_and_preserves_channel_balance() {
        for n in [3840, SECOND] {
            let reference = tone(8000.);
            let mut x = tone(2000.);
            let stats = apply(&reference[..n], &mut x[..n], false).unwrap();
            assert!((stats.gain_db - 12.).abs() < 0.01);
            assert!(x[..n].chunks_exact(2).all(|frame| frame[0] == -frame[1]));
            let mut loud = tone(16000.);
            let stats = apply(&reference[..n], &mut loud[..n], false).unwrap();
            assert!((stats.gain_db + 6.02).abs() < 0.02);
            assert!(
                reference[..n]
                    .iter()
                    .zip(&loud)
                    .all(|(x, y)| x.abs_diff(*y) <= 1)
            );
        }
    }

    #[test]
    fn silence_and_late_peaks_are_safe() {
        let mut silent = vec![0; SECOND];
        let mut x = tone(5000.);
        assert_eq!(apply(&silent, &mut x, false).unwrap().gain_db, 0.);
        assert_eq!(apply(&x, &mut silent, false).unwrap().gain_db, 0.);
        x.extend(tone(28000.));
        let report = apply(&tone(10000.), &mut x, true).unwrap();
        assert!(report.peak_limited && report.gain_db < 1.);
        assert!(x.iter().all(|s| s.unsigned_abs() < 30000));
    }
}
