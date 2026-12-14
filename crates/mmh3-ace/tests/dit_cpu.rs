//! DiT sampler/noise unit tests + real-weight encoder and flow-step
//! smoke tests (finite outputs; official parity runs separately).

use mmh3_ace::config::{read_json, DitConfig};
use mmh3_ace::dit_cpu::{
    ab_weights, encode_text, euler_times, flow_sample, seeded_noise, DitModel, TowerDims,
};
use mmh3_ace::weights::WeightFile;
use std::path::{Path, PathBuf};

fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
}

#[test]
fn euler_times_shift_one_is_linear() {
    let t = euler_times(4, 1.0);
    assert_eq!(t.len(), 5);
    for (i, v) in t.iter().enumerate() {
        assert!((v - (1.0 - i as f32 / 4.0)).abs() < 1e-6);
    }
    // shift=2: t = 2u/(1+u)
    let t2 = euler_times(2, 2.0);
    assert!((t2[1] - 2.0 * 0.5 / 1.5).abs() < 1e-6);
}

#[test]
fn ab_weights_match_equal_spacing() {
    // Official weights are step-normalised averages (sum to 1):
    // [1]; [1/2, 1/2]; [5/12, 8/12, -1/12] at equal spacing.
    let w1 = ab_weights(&[1.0], 1.0, 0.9);
    assert!((w1[0] - 1.0).abs() < 1e-9, "{w1:?}");
    let w2 = ab_weights(&[1.0, 0.9], 1.0, 0.9);
    assert!((w2[0] - 0.5).abs() < 1e-9 && (w2[1] - 0.5).abs() < 1e-9, "{w2:?}");
    let w3 = ab_weights(&[1.0, 0.9, 0.8], 1.0, 0.9);
    let expect = [5.0 / 12.0, 8.0 / 12.0, -1.0 / 12.0];
    for (a, b) in w3.iter().zip(&expect) {
        assert!((a - b).abs() < 1e-9, "{w3:?}");
    }
}

#[test]
fn euler_and_ab3_integrate_constant_velocity_exactly() {
    // predict returns constant velocity c in state space; with the
    // (x0, eps) pair update the final x0 must equal x0_star where
    // state(1)=noise. For constant vel = k, x0 decreases linearly:
    // after full integration x0_final = noise_state_at_t1 adjusted.
    // Direct check: velocity field v(x0,eps,t) = eps - x0 is exact
    // for the line x(t) = (1-t)*0 + t*noise, so both samplers must
    // land at x0 = 0 (the noise is the t=1 state, eps-x0 = noise).
    let noise = vec![0.3f32, -1.2, 2.0, 0.7];
    let mut predict = |x0: &[f32], eps: &[f32], _t: f32| -> Vec<f32> {
        x0.iter().zip(eps).map(|(a, b)| b - a).collect()
    };
    let out_e = flow_sample("euler", &mut predict, &noise, 8, 1.0);
    assert!(out_e.iter().all(|v| v.abs() < 1e-5), "euler {out_e:?}");
    let out_a = flow_sample("ab3", &mut predict, &noise, 16, 1.0);
    assert!(out_a.iter().all(|v| v.abs() < 1e-4), "ab3 {out_a:?}");
}

#[test]
fn seeded_noise_is_deterministic_and_shaped() {
    let a = seeded_noise(4, 42);
    let b = seeded_noise(4, 42);
    assert_eq!(a.len(), 4 * 128);
    assert_eq!(a, b);
    assert!(a.iter().all(|v| v.is_finite() && v.abs() < 6.0));
    let c = seeded_noise(4, 43);
    assert_ne!(a, c);
    // Roughly unit normal.
    let mean: f32 = a.iter().sum::<f32>() / a.len() as f32;
    let var: f32 = a.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / a.len() as f32;
    assert!(mean.abs() < 0.2 && (var - 1.0).abs() < 0.25, "mean={mean} var={var}");
}

#[test]
fn encodes_text_with_real_weights() {
    let root = models_dir();
    let weights_path = root.join("dit/weights.safetensors");
    if !weights_path.is_file() {
        return;
    }
    let cfg = DitConfig::parse(&read_json(&root.join("dit/config.json")).unwrap()).unwrap();
    let w = WeightFile::open(&weights_path).unwrap();
    assert_eq!(w.tensor_count(), 1003);
    let dims = TowerDims::text(&cfg);
    let out = encode_text(&w, "prompt_encoder.", &dims, &cfg.text_layer_types, &[100, 200, 300]).unwrap();
    assert_eq!(out.len(), 3 * 1024);
    assert!(out.iter().all(|v| v.is_finite()));
}

#[test]
fn flow_step_with_real_weights_is_finite() {
    let root = models_dir();
    let weights_path = root.join("dit/weights.safetensors");
    if !weights_path.is_file() {
        return;
    }
    let cfg = DitConfig::parse(&read_json(&root.join("dit/config.json")).unwrap()).unwrap();
    let model = DitModel::open(&weights_path, cfg.clone()).unwrap();
    let w = WeightFile::open(&weights_path).unwrap();
    let dims = TowerDims::text(&cfg);
    let prompt = encode_text(&w, "prompt_encoder.", &dims, &cfg.text_layer_types, &[100, 200]).unwrap();
    let lyric = encode_text(&w, "lyrics_encoder.", &dims, &cfg.text_layer_types, &[300]).unwrap();
    let frames = 4usize;
    let value = vec![0.01f32; frames * 128];
    let source = vec![0.0f32; frames * 128];
    let out = model
        .forward(&value, &source, &[1, 1, 1, 1], &[0, 1, 2, 3], 0.5, &prompt, &lyric)
        .unwrap();
    assert_eq!(out.len(), frames * 128);
    assert!(out.iter().all(|v| v.is_finite() && v.abs() < 1e4));
}
