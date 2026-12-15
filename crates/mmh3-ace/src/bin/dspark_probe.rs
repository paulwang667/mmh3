//! DSpark probe: along a plain greedy rollout (FP32 block path),
//! measure drafter first-token agreement with incremental context.
use mmh3_ace::config::{read_json, LmTextConfig, LoopConfig};
use mmh3_ace::drafter_metal::DrafterMetal;
use mmh3_ace::lm_metal::LmMetal;
use mmh3_ace::text::{build_chat_prompt_user, load_hf_tokenizer, prepare_user_prompt};
use mmh3_metal::Device;
use std::path::PathBuf;

const TAPS: [usize; 5] = [1, 6, 23, 26, 29];

fn concat_taps(taps: &[Vec<Vec<f32>>], rows: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * 10240);
    for i in 0..rows {
        for t in 0..5 {
            out.extend_from_slice(&taps[t][i]);
        }
    }
    out
}

fn main() {
    let root = PathBuf::from("ace-music/models");
    let lm_cfg = LmTextConfig::parse(&read_json(&root.join("lm/config.json")).unwrap()).unwrap();
    let loop_cfg = LoopConfig::parse(&read_json(&root.join("lm/loop/config.json")).unwrap()).unwrap();
    let tok = load_hf_tokenizer(&root.join("lm/tokenizer.json")).unwrap();
    let device = Device::shared().unwrap();
    let mut lm = LmMetal::open(
        device.clone(),
        &root.join("lm/model.safetensors"),
        lm_cfg.clone(),
        &loop_cfg,
        loop_cfg.depth,
    )
    .unwrap();
    let mut drafter =
        DrafterMetal::open(device.clone(), &root.join("drafter/model.safetensors"), &root.join("lm/model.safetensors"))
            .unwrap();
    let bounds = lm_cfg.music_token_range();
    let bounds4 = (bounds.0, bounds.1, 248044, 248044);

    let user = prepare_user_prompt("solo piano melody", "la la");
    let chat = build_chat_prompt_user(&format!("{user}\n\n# Reference\nnone\nuse_abc: false"));
    let plan = "<think>\nbpm: 120\ncaption: solo piano\n[keyscale: C major]\nduration: 30\nkeyscale: C major\ntimesignature: 4\n</think>";
    let prefix_text = format!("{chat}{plan}\n\n");
    let prefix_ids: Vec<u64> = tok.encode(&prefix_text).iter().map(|&i| i as u64).collect();
    eprintln!("prefix tokens: {}", prefix_ids.len());

    lm.reset();
    drafter.reset_context();
    let mut position = 0usize;
    let mut last_hidden: Vec<f32> = Vec::new();
    for chunk in prefix_ids.chunks(256) {
        let (hs, taps) = lm.forward_block(position, chunk, &TAPS).unwrap();
        let ctx = concat_taps(&taps, chunk.len());
        drafter.append_context(&ctx, position).unwrap();
        last_hidden = hs.last().unwrap().clone();
        position += chunk.len();
    }
    let mut anchor = *prefix_ids.last().unwrap();
    let mut agree = 0usize;
    let steps = 40;
    for step in 0..steps {
        // target next token (greedy, music mask)
        let logits = lm.logits(&last_hidden).unwrap();
        let mut m = logits.clone();
        mmh3_ace::generate::apply_mask_pub(&mut m, mmh3_ace::lm::Stage::Music, bounds4);
        let target_next = m
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u64)
            .unwrap();
        // drafter pos0 argmax (with markov bias from anchor)
        let dhidden = drafter.forward_block(anchor, position - 1).unwrap();
        let embed = lm.embed_lin().clone();
        let base = drafter.base_logits(&dhidden, &embed).unwrap();
        let vocab = 280845usize;
        let bias = drafter.markov_bias(anchor).unwrap();
        let mut dl: Vec<f32> = base[..vocab].to_vec();
        for (v, b) in dl.iter_mut().zip(&bias) {
            *v += b;
        }
        let mut dm = dl.clone();
        mmh3_ace::generate::apply_mask_pub(&mut dm, mmh3_ace::lm::Stage::Music, bounds4);
        let draft_next = dm
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i as u64)
            .unwrap();
        let hit = draft_next == target_next;
        if hit {
            agree += 1;
        }
        eprintln!("step {step}: target={target_next} draft={draft_next} {}", if hit { "HIT" } else { "miss" });
        // feed target_next (block path), append its context
        let (hs, taps) = lm.forward_block(position, &[target_next], &TAPS).unwrap();
        let ctx = concat_taps(&taps, 1);
        drafter.append_context(&ctx, position).unwrap();
        last_hidden = hs[0].clone();
        anchor = target_next;
        position += 1;
    }
    eprintln!("pos0 agreement: {agree}/{steps}");
}
