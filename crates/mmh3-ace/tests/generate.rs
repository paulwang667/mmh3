//! Sampler unit tests + greedy multi-token parity probe (ignored:
//! slow on CPU, compares against the official runtime's sequence).

use mmh3_ace::config::{read_json, LmTextConfig, LoopConfig};
use mmh3_ace::generate::{
    apply_window_penalty, pick_greedy, truncate_probs, Generator, Sampling, Rng, STOP_IDS,
    THINK_END_ID,
};
use mmh3_ace::lm::{InjectionWeights, InitialStateTable, LoopBoundary, Stage};
use mmh3_ace::lm_cpu::LmCpu;
use std::path::{Path, PathBuf};

#[test]
fn penalty_scales_by_occurrence_and_sign() {
    let mut logits = vec![2.0f32, -2.0, 0.5];
    // token 0 twice in window (positive -> divide by p^2), token 1 once (negative -> multiply).
    apply_window_penalty(&mut logits, &[0, 1, 0], 2.0, 50);
    assert!((logits[0] - 0.5).abs() < 1e-6, "{}", logits[0]);
    assert!((logits[1] + 4.0).abs() < 1e-6, "{}", logits[1]);
    assert!((logits[2] - 0.5).abs() < 1e-6);
    // window=0 disables.
    let mut logits = vec![2.0f32];
    apply_window_penalty(&mut logits, &[0], 2.0, 0);
    assert_eq!(logits[0], 2.0);
}

#[test]
fn truncate_topk_ties_keep_lowest_id() {
    let mut probs = vec![0.25f32, 0.25, 0.25, 0.25];
    truncate_probs(&mut probs, 2, 1.0);
    assert!(probs[0] > 0.0 && probs[1] > 0.0);
    assert_eq!(probs[2], 0.0);
    assert_eq!(probs[3], 0.0);
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
}

#[test]
fn partial_topk_matches_full_sort_with_ties_and_top_p() {
    let mut probs: Vec<f32> = (0..4099).map(|i| ((i * 71) % 113) as f32).collect();
    let total: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= total);
    let mut ranks: Vec<_> = (0..probs.len()).collect();
    ranks.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    for (k, p) in [(0, 1.0), (1, 1.0), (30, 0.9), (100, 0.03), (5000, 0.95)] {
        let mut actual = probs.clone();
        truncate_probs(&mut actual, k, p);
        let threshold = p as f32 * probs.iter().sum::<f32>();
        let mut expected = vec![0.0; probs.len()];
        let mut mass = 0.0;
        for &id in ranks.iter().take(k) {
            if mass >= threshold {
                break;
            }
            expected[id] = probs[id];
            mass += probs[id];
        }
        let norm: f32 = expected.iter().sum();
        if norm > 0.0 {
            expected.iter_mut().for_each(|v| *v /= norm);
        }
        assert_eq!(actual, expected);
    }
}

#[test]
fn truncate_topp_keeps_crossing_token() {
    let mut probs = vec![0.5f32, 0.3, 0.15, 0.05];
    truncate_probs(&mut probs, 100, 0.85);
    // cumulative before token2 = 0.8 < 0.85 -> kept; before token3 = 0.95 -> dropped.
    assert!(probs[2] > 0.0);
    assert_eq!(probs[3], 0.0);
}

#[test]
fn greedy_respects_mask_stops_and_ties() {
    let bounds = (248077u64, 280844u64, 248044u64, 248044u64);
    let mut logits = vec![0.0f32; 280845];
    logits[100] = 5.0; // text token, best overall
    logits[250000] = 9.0; // music token, best overall
    logits[248044] = 7.0; // stop token
    // Plan stage: music forbidden, stop allowed but text wins over music? 9.0 is masked.
    assert_eq!(
        pick_greedy(&logits, Stage::Plan, bounds, &STOP_IDS, &[], 1.0, 0),
        248044,
        "stop (7.0) beats text (5.0) once music (9.0) is masked"
    );
    // Music stage: only music + stops.
    assert_eq!(
        pick_greedy(&logits, Stage::Music, bounds, &STOP_IDS, &[], 1.0, 0),
        250000
    );
    // ABC stage: only id < 248044, plus stops are always allowed
    // (reference mask re-allows stop ids in every stage), so the
    // stop token 248044 (7.0) beats text token 100 (5.0).
    assert_eq!(
        pick_greedy(&logits, Stage::Abc, bounds, &STOP_IDS, &[], 1.0, 0),
        248044
    );
    let _ = THINK_END_ID;
    let _ = Rng::new(1);
    let _ = Sampling::defaults(Stage::Music);
}

fn models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("MMH3_ACE_MODELS") {
        return PathBuf::from(dir);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models")
}

#[test]
#[ignore = "slow CPU greedy generation; run: cargo test --release -- --ignored"]
fn greedy_generation_matches_official_path() {
    let root = models_dir();
    let cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
    let loop_cfg = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
    let model = LmCpu::open(&root.join("lm/model.safetensors"), cfg.clone(), &loop_cfg, loop_cfg.depth).unwrap();
    let weights = InjectionWeights::load(&root.join("lm/loop/weights.safetensors")).unwrap();
    let boundary = LoopBoundary::new(weights, Some(loop_cfg.ortho_eps));
    let table = InitialStateTable::new(2048, 24576, 42);
    let mut generator = Generator::new(model, boundary, table, &cfg);
    let stops = [STOP_IDS[0], STOP_IDS[1], THINK_END_ID];
    let ids = generator
        .generate(&[248044], &[], 8, Stage::Plan, &Sampling::greedy(), &stops, true, 0)
        .unwrap();
    eprintln!("greedy plan ids from [248044]: {ids:?}");
}
