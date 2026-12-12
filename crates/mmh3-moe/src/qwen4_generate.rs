//! Text generation for Qwen4-35B-A3B: GGUF tokenizer construction and the
//! prefill/decode loop over [`Qwen4Model`] with streamed experts.

use crate::cache::CachePolicy;
use crate::device::Device;
use crate::gguf::{GgufSet, Value};
use crate::predict::RouterPredictor;
use crate::qwen4_attn::KvState;
use crate::qwen4_model::{MtpDraft, Qwen4ExpertStream, Qwen4Model, argmax_last};
use crate::sample::stopped;
use crate::GenerateOptions;
use mmh3_core::tokenizer::Tokenizer;
use std::collections::HashSet;

/// Build the residual-lookahead predictor for a Qwen4 model: layer `L`'s
/// router applied to the previous layer's MoE input. Qwen4 routing applies
/// no norm before the router (the HC mix already normalized), and the
/// predictor's RMSNorm only rescales each token by a positive factor, so
/// its top-k matches routing on the approximated state token for token.
pub fn qwen4_predictor(model: &Qwen4Model) -> RouterPredictor {
    let routers = model
        .layers
        .iter()
        .map(|layer| layer.moe.router.to_f32_values().unwrap_or_default())
        .collect();
    let norms = vec![vec![1.0f32; model.cfg.hidden]; model.cfg.layers];
    RouterPredictor::new(
        routers,
        norms,
        model.cfg.experts,
        model.cfg.hidden,
    )
    .with_epsilon(model.cfg.rms_eps)
}

fn gguf_string_array(set: &GgufSet, key: &str) -> Result<Vec<String>, String> {
    match set.array(key) {
        Some(Value::ArrayString(values)) => Ok(values.clone()),
        _ => Err(format!("missing or invalid GGUF array {key}")),
    }
}

/// Token ids for the restricted draft vocabulary (MTP head scoring):
/// byte tokens and specials (never produced by a merge) always included,
/// then merge-created tokens by ascending merge rank (frequency proxy),
/// truncated to `limit`. Returned sorted ascending for stable row order.
pub fn draft_vocab_ids(set: &GgufSet, limit: usize) -> Result<Vec<u32>, String> {
    use std::collections::HashMap;
    let tokens = gguf_string_array(set, "tokenizer.ggml.tokens")?;
    let merges = gguf_string_array(set, "tokenizer.ggml.merges")?;
    let index: HashMap<&str, u32> = tokens
        .iter()
        .enumerate()
        .map(|(i, t)| (t.as_str(), i as u32))
        .collect();
    let mut rank: HashMap<u32, usize> = HashMap::new();
    for (r, merge) in merges.iter().enumerate() {
        if let Some((left, right)) = merge.split_once(' ') {
            let joined = format!("{left}{right}");
            if let Some(&id) = index.get(joined.as_str()) {
                rank.entry(id).or_insert(r);
            }
        }
    }
    let mut ids: Vec<u32> = (0..tokens.len() as u32).collect();
    ids.sort_by_key(|&id| {
        let no_merge = !rank.contains_key(&id);
        (
            if no_merge { 0 } else { 1 },
            rank.get(&id).copied().unwrap_or(usize::MAX),
        )
    });
    ids.truncate(limit);
    ids.sort_unstable();
    Ok(ids)
}

/// Build the byte-level BPE tokenizer from a checkpoint's GGUF metadata
/// (`tokenizer.ggml.tokens` in id order, `tokenizer.ggml.merges` in rank
/// order). Every `<|...|>` vocabulary entry is registered as an added
/// (verbatim) token so chat controls encode as single ids.
pub fn tokenizer_from_gguf(set: &GgufSet) -> Result<Tokenizer, String> {
    let strings = |key: &str| -> Result<Vec<String>, String> {
        match set.array(key) {
            Some(Value::ArrayString(values)) => Ok(values.clone()),
            _ => Err(format!("missing or invalid GGUF array {key}")),
        }
    };
    let tokens = strings("tokenizer.ggml.tokens")?;
    let merges = strings("tokenizer.ggml.merges")?;
    let mut tokenizer = Tokenizer::from_vocab(&tokens, &merges)?;
    for (id, token) in tokens.iter().enumerate() {
        if token.starts_with("<|") && token.ends_with("|>") {
            tokenizer.add_token(token, id as u32);
        }
    }
    Ok(tokenizer)
}

/// Generate text with a Qwen4 model. Prefill runs the whole prompt in one
/// forward pass; decoding then steps token by token, threading the SSM,
/// convolution, KV and PLE states across calls.
///
/// Returns the decoded output, excluding the prompt.
pub fn generate_qwen4<C: CachePolicy, D: Device>(
    model: &Qwen4Model,
    experts: &mut Qwen4ExpertStream<'_, C, D>,
    tokenizer: &Tokenizer,
    options: &GenerateOptions,
) -> Result<String, String> {
    generate_qwen4_impl(model, experts, None::<&mut MtpDraft<'_, C, D>>, 0, tokenizer, options)
}

/// Like [`generate_qwen4`], but drafts `depth` tokens per round with the
/// MTP head and verifies them in one trunk pass (greedy only — with a
/// sampling sampler this falls back to plain decoding). Verification is
/// exact: accepted tokens are those whose argmax matches the draft, plus
/// one bonus token, so output is identical to non-speculative greedy
/// decoding. `depth == 0` disables speculation.
pub fn generate_qwen4_speculative<C: CachePolicy, D: Device, C2: CachePolicy, D2: Device>(
    model: &Qwen4Model,
    experts: &mut Qwen4ExpertStream<'_, C, D>,
    mtp: Option<&mut MtpDraft<'_, C2, D2>>,
    depth: usize,
    tokenizer: &Tokenizer,
    options: &GenerateOptions,
) -> Result<String, String> {
    generate_qwen4_impl(model, experts, mtp, depth, tokenizer, options)
}

#[allow(clippy::too_many_arguments)]
fn generate_qwen4_impl<C: CachePolicy, D: Device, C2: CachePolicy, D2: Device>(
    model: &Qwen4Model,
    experts: &mut Qwen4ExpertStream<'_, C, D>,
    mut mtp: Option<&mut MtpDraft<'_, C2, D2>>,
    depth: usize,
    tokenizer: &Tokenizer,
    options: &GenerateOptions,
) -> Result<String, String> {
    let prompt_ids = tokenizer.encode(&options.prompt);
    if std::env::var_os("MMH3_DEBUG_PROMPT_IDS").is_some() {
        eprintln!("prompt_ids={prompt_ids:?}");
    }
    if prompt_ids.is_empty() {
        return Ok(String::new());
    }
    let (mut ssm_states, mut ssm_conv_states) = model.new_states();
    let mut kv = KvState::new();
    let ple_channels = model.cfg.hc_streams * model.cfg.hidden;
    let ple_state_len = model.cfg.ple_conv_kernel.saturating_sub(1) * model.cfg.ple_ngram_size;
    let mut ple_conv = vec![0.0f32; ple_channels * ple_state_len];
    let mut ple_ids = vec![
        model.cfg.ple_eos_token as f32;
        model.cfg.ple_ngram_size.saturating_sub(1)
    ];
    let top_k = model.cfg.experts_per_token;
    // Both the expert callback and the predict hook need the evaluator;
    // share it through Rc<RefCell> (single-threaded generation loop).
    let shared = std::rc::Rc::new(std::cell::RefCell::new(experts));
    let mut callback = {
        let shared = shared.clone();
        move |layer: usize, x: &[f32], tokens: usize, ids: &[usize], weights: &[f32]| {
            shared.borrow_mut().evaluate(layer, x, tokens, ids, weights, top_k)
        }
    };
    let mut predict = {
        let shared = shared.clone();
        move |layer: usize, residual: &[f32], tokens: usize| {
            shared.borrow_mut().predict_next(model, layer, residual, tokens);
        }
    };
    let vocab = model.cfg.vocabulary;
    let stop: HashSet<usize> =
        HashSet::from([tokenizer.token_id("<|im_end|>").unwrap_or(248_046) as usize]);
    let mut state = options.sampler.seed;

    let timing = std::env::var_os("MMH3_TIMING").is_some();
    let mut forward_ns: u128 = 0;
    // Speculation requires greedy decoding (exact-match verification).
    let speculate = mtp.is_some() && depth > 0 && options.sampler.temperature == 0.0;
    let mut output_ids = Vec::new();

    if speculate {
        // Prefill capturing per-token trunk residuals (last layer) for
        // seeding the draft head's KV cache with the prompt tail.
        let mut last_snapshot: Vec<f32> = Vec::new();
        let (logits, mut h_wide) = {
            let mut hook = |il: usize, r: &[f32]| {
                if il == model.cfg.layers - 1 {
                    last_snapshot = r.to_vec();
                }
            };
            model.forward_full_traced_predicted(
                &prompt_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
                &mut kv, &mut ple_conv, &mut ple_ids, &mut hook, &mut predict,
            )?
        };
        let mtp = mtp.as_deref_mut().expect("speculate implies mtp");
        // Seed draft KV with the last <=128 prompt tokens (absolute
        // positions; each step's h input is the trunk residual after the
        // previous token). Seeded entries persist across rounds; rejected
        // draft entries are truncated after each round.
        let dim = model.cfg.hc_streams * model.cfg.hidden;
        let seed_start = prompt_ids.len().saturating_sub(128);
        let mut draft_len = 0usize;
        {
            let mut h_prev: Vec<f32> = if seed_start == 0 {
                let e0 = model.embed.row_vec(prompt_ids[0] as usize)?;
                let mut v = Vec::with_capacity(dim);
                for _ in 0..model.cfg.hc_streams {
                    v.extend_from_slice(&e0);
                }
                v
            } else {
                last_snapshot[(seed_start - 1) * dim..seed_start * dim].to_vec()
            };
            for i in seed_start..prompt_ids.len() {
                mtp.draft_step_seed(model, prompt_ids[i], &h_prev, i)?;
                draft_len += 1;
                if i + 1 < prompt_ids.len() {
                    h_prev = last_snapshot[i * dim..(i + 1) * dim].to_vec();
                }
            }
        }
        let mut position = prompt_ids.len();
        let mut next_token = argmax_last(&logits[logits.len() - vocab..]) as u32;
        let (mut rounds, mut accepted_total, mut drafted_total) = (0usize, 0usize, 0usize);
        let mut accepted_at = vec![0usize; depth];
        'round: while output_ids.len() < options.max_tokens {
            if stopped(next_token as usize, &stop) {
                break;
            }
            // Draft `depth` tokens with the MTP head (persistent KV,
            // truncated to the accepted prefix after verification).
            let mut drafts: Vec<u32> = Vec::with_capacity(depth);
            let mut dh = h_wide.clone();
            let mut tok = next_token;
            for i in 0..depth {
                let (d, nh) = mtp.draft_step(model, tok, &dh, position + i)?;
                drafts.push(d);
                tok = d;
                dh = nh;
            }
            drafted_total += depth;
            rounds += 1;
            // Snapshot trunk state, then verify [next, drafts...] in one pass.
            let snap = (
                ssm_states.clone(),
                ssm_conv_states.clone(),
                kv.clone(),
                ple_conv.clone(),
                ple_ids.clone(),
            );
            let mut verify_input = Vec::with_capacity(depth + 1);
            verify_input.push(next_token);
            verify_input.extend_from_slice(&drafts);
            let fstarted = std::time::Instant::now();
            let (v_logits, v_resid) = model.forward_full_predicted(
                &verify_input, position, &mut callback, &mut ssm_states, &mut ssm_conv_states,
                &mut kv, &mut ple_conv, &mut ple_ids, &mut predict,
            )?;
            forward_ns += fstarted.elapsed().as_nanos();
            let mut accepted = 0usize;
            while accepted < depth
                && argmax_last(&v_logits[accepted * vocab..(accepted + 1) * vocab]) == drafts[accepted] as usize
            {
                accepted += 1;
            }
            if std::env::var_os("MMH3_SPEC_DEBUG").is_some() {
                let a0 = argmax_last(&v_logits[0..vocab]);
                eprintln!(
                    "[spec-round] pos={position} next={next_token} drafts={drafts:?} argmax0={a0} accepted={accepted}"
                );
            }
            accepted_total += accepted;
            for slot in accepted_at.iter_mut().take(accepted) {
                *slot += 1;
            }
            let bonus = argmax_last(&v_logits[accepted * vocab..(accepted + 1) * vocab]) as u32;
            // The bonus token is carried into the next round as
            // `next_token` and pushed there — pushing it here too would
            // emit it twice.
            let mut committed: Vec<u32> = Vec::with_capacity(accepted + 1);
            committed.push(next_token);
            committed.extend_from_slice(&drafts[..accepted]);
            let _ = bonus;
            for t in committed {
                if output_ids.len() >= options.max_tokens || stopped(t as usize, &stop) {
                    break 'round;
                }
                output_ids.push(t);
            }
            // Roll draft KV back to the committed prefix: seeded entries
            // plus this round's next_token and accepted drafts.
            {
                let keep = draft_len + 1 + accepted;
                mtp.truncate_kv(keep);
                draft_len = keep;
            }
            // Fix trunk state to the accepted prefix.
            if accepted == depth {
                h_wide = v_resid;
            } else {
                (ssm_states, ssm_conv_states, kv, ple_conv, ple_ids) = snap;
                let mut replay = Vec::with_capacity(accepted + 1);
                replay.push(next_token);
                replay.extend_from_slice(&drafts[..accepted]);
                let fstarted = std::time::Instant::now();
                let (_, r) = model.forward_full_predicted(
                    &replay, position, &mut callback, &mut ssm_states, &mut ssm_conv_states,
                    &mut kv, &mut ple_conv, &mut ple_ids, &mut predict,
                )?;
                forward_ns += fstarted.elapsed().as_nanos();
                h_wide = r;
            }
            position += 1 + accepted;
            next_token = bonus;
        }
        if rounds > 0 {
            eprintln!(
                "[spec] rounds={rounds} accepted={accepted_total}/{drafted_total} ({:.1}%) per-position={accepted_at:?}",
                accepted_total as f64 * 100.0 / drafted_total.max(1) as f64,
            );
        }
    } else {
        // Prefill: the whole prompt in one pass (chunked SSM, full KV append).
        let mut logits = model.forward_predicted(
            &prompt_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
            &mut kv, &mut ple_conv, &mut ple_ids, &mut predict,
        )?;
        for step in 0..options.max_tokens {
            let last = &logits[logits.len() - vocab..];
            if step == 0 && std::env::var_os("MMH3_DEBUG_LOGITS").is_some() {
                let non_finite = last.iter().filter(|v| !v.is_finite()).count();
                let mut idx: Vec<usize> = (0..last.len()).collect();
                idx.sort_by(|&a, &b| last[b].total_cmp(&last[a]));
                let top5: Vec<String> = idx[..5].iter().map(|&i| format!("{i}:{:.4}", last[i])).collect();
                eprintln!("[logits] non_finite={non_finite} top5={top5:?} first4={:?}", &last[..4]);
            }
            let token = options.sampler.sample(last, &mut state);
            if stopped(token, &stop) {
                break;
            }
            output_ids.push(token as u32);
            let position = prompt_ids.len() + step;
            let fstarted = std::time::Instant::now();
            logits = model.forward_predicted(
                &[token as u32], position, &mut callback, &mut ssm_states, &mut ssm_conv_states,
                &mut kv, &mut ple_conv, &mut ple_ids, &mut predict,
            )?;
            forward_ns += fstarted.elapsed().as_nanos();
        }
    }
    if timing {
        let ms = |ns: u64| ns as f64 / 1e6;
        eprintln!(
            "[timing] decode forwards: {:.1}ms | enter: {:.1}ms | gpu matmul: {:.1}ms ({} calls) | ssm cpu: {:.1}ms | attn cpu: {:.1}ms | predict: {:.1}ms | eval: {:.1}ms",
            forward_ns as f64 / 1e6,
            ms(crate::qwen4_model::ENTER_NS.load(std::sync::atomic::Ordering::Relaxed)),
            ms(crate::qwen4::GPU_MATMUL_NS.load(std::sync::atomic::Ordering::Relaxed)),
            crate::qwen4::GPU_MATMUL_CALLS.load(std::sync::atomic::Ordering::Relaxed),
            ms(crate::qwen4::SSM_NS.load(std::sync::atomic::Ordering::Relaxed)),
            ms(crate::qwen4_attn::ATTN_NS.load(std::sync::atomic::Ordering::Relaxed)),
            ms(crate::qwen4_model::PREDICT_NS.load(std::sync::atomic::Ordering::Relaxed)),
            ms(crate::qwen4_model::EVAL_NS.load(std::sync::atomic::Ordering::Relaxed)),
        );
    }
    Ok(tokenizer.decode(&output_ids))
}

/// Generate with GPU-resident decode: prefill runs the CPU path, then the
/// state transfers to [`ResidentState`] and decode steps run entirely on
/// the Metal device (one logits readback per token). Requires the model
/// matrices to be GPU-resident (`Qwen4Model::to_gpu`) and a Metal expert
/// device. Output is greedy-equivalent to [`generate_qwen4`] up to
/// floating-point accumulation order.
#[cfg(target_os = "macos")]
pub fn generate_qwen4_resident<C: CachePolicy>(
    cpu_model: &Qwen4Model,
    gpu_model: &Qwen4Model,
    experts: &mut Qwen4ExpertStream<'_, C, crate::device_factory::ExpertDevice>,
    device: &mmh3_metal::Device,
    tokenizer: &Tokenizer,
    options: &GenerateOptions,
) -> Result<String, String> {
    use crate::qwen4_model::ResidentState;
    let prompt_ids = tokenizer.encode(&options.prompt);
    if prompt_ids.is_empty() {
        return Ok(String::new());
    }
    let (mut ssm_states, mut ssm_conv_states) = cpu_model.new_states();
    let mut kv = KvState::new();
    let ple_channels = cpu_model.cfg.hc_streams * cpu_model.cfg.hidden;
    let ple_state_len = cpu_model.cfg.ple_conv_kernel.saturating_sub(1) * cpu_model.cfg.ple_ngram_size;
    let mut ple_conv = vec![0.0f32; ple_channels * ple_state_len];
    let mut ple_ids = vec![
        cpu_model.cfg.ple_eos_token as f32;
        cpu_model.cfg.ple_ngram_size.saturating_sub(1)
    ];
    let top_k = cpu_model.cfg.experts_per_token;
    let shared = std::rc::Rc::new(std::cell::RefCell::new(experts));
    let mut callback = {
        let shared = shared.clone();
        move |layer: usize, x: &[f32], tokens: usize, ids: &[usize], weights: &[f32]| {
            shared.borrow_mut().evaluate(layer, x, tokens, ids, weights, top_k)
        }
    };
    let mut predict = {
        let shared = shared.clone();
        move |layer: usize, residual: &[f32], tokens: usize| {
            shared.borrow_mut().predict_next(cpu_model, layer, residual, tokens);
        }
    };
    let vocab = cpu_model.cfg.vocabulary;
    let stop: HashSet<usize> =
        HashSet::from([tokenizer.token_id("<|im_end|>").unwrap_or(248_046) as usize]);
    let mut state = options.sampler.seed;
    let timing = std::env::var_os("MMH3_TIMING").is_some();
    let mut forward_ns: u128 = 0;

    // Prefill uses the CPU-stored model: mixing GPU matrices into the CPU
    // math path would sync per matmul and stall for thousands of roundtrips.
    let mut logits = cpu_model.forward_predicted(
        &prompt_ids, 0, &mut callback, &mut ssm_states, &mut ssm_conv_states,
        &mut kv, &mut ple_conv, &mut ple_ids, &mut predict,
    )?;
    // Transfer decode state to the resident structures (drop the shared
    // evaluator borrow by taking it back out of the Rc cell).
    drop(callback);
    drop(predict);
    let mut experts = match std::rc::Rc::try_unwrap(shared) {
        Ok(cell) => cell.into_inner(),
        Err(_) => return Err("expert evaluator still shared after prefill".into()),
    };
    let mut resident = ResidentState::from_cpu(
        gpu_model, device, &ssm_states, &ssm_conv_states, &kv, &ple_conv, &ple_ids,
    )?;
    let mut output_ids = Vec::new();
    for step in 0..options.max_tokens {
        let last = &logits[logits.len() - vocab..];
        let token = options.sampler.sample(last, &mut state);
        if stopped(token, &stop) {
            break;
        }
        output_ids.push(token as u32);
        let position = prompt_ids.len() + step;
        let fstarted = std::time::Instant::now();
        logits = gpu_model.forward_resident(device, &mut experts, &mut resident, token as u32, position)?;
        forward_ns += fstarted.elapsed().as_nanos();
    }
    if timing {
        let ms = |ns: u64| ns as f64 / 1e6;
        eprintln!(
            "[timing] resident decode forwards: {:.1}ms | enter: {:.1}ms",
            forward_ns as f64 / 1e6,
            ms(crate::qwen4_model::ENTER_NS.load(std::sync::atomic::Ordering::Relaxed)),
        );
    }
    Ok(tokenizer.decode(&output_ids))
}
