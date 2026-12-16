//! Formal generation path: staged LM generation with the released
//! sampling defaults and natural stops, followed by windowed DiT
//! rendering with locked-overlap semantics. Deviations from the
//! official driver are documented inline (plan-field forcing is
//! applied as a prefix rewrite + resample, as upstream; metadata
//! parsing is a small YAML-subset reader).

use crate::dit_cpu::{flow_sample, seeded_noise};
use crate::dit_metal::DitMetal;
use crate::lm::Stage;
use crate::lm_metal::LmMetal;
use crate::text::{build_chat_prompt_user, prepare_user_prompt};
use mmh3_core::tokenizer::Tokenizer;

type MR<T> = Result<T, String>;

pub const MAX_DURATION_SECONDS: f64 = 600.0;
pub const MIN_AUTOMATIC_DURATION_SECONDS: f64 = 30.0;
pub const MUSIC_TOKEN_RATE_HZ: f64 = 25.0;
const COT_RETRY_SEED_STRIDE: u64 = 1_000_003;
const CONTEXT: usize = 256;
const HOP: usize = 512;
const WINDOW_FRAMES: usize = 768;
const REDO: usize = 16;

#[derive(Clone, Debug)]
pub struct SongOptions {
    pub caption: String,
    pub lyrics: String,
    pub duration: Option<f64>,
    pub abc: bool,
    pub seed: u64,
    pub bpm: Option<String>,
    pub keyscale: Option<String>,
    pub timesignature: Option<String>,
    pub greedy: bool,
    pub dspark: bool,
    pub temp_override: Option<f64>,
    pub top_p_override: Option<f64>,
}

#[derive(Default, Clone, Debug)]
pub struct SpecStats {
    pub rounds: usize,
    pub proposed: usize,
    pub accepted_drafts: usize,
}

#[derive(Clone, Debug)]
pub struct Condition {
    pub caption: String,
    pub lyrics: String,
    pub duration_seconds: f64,
    pub bpm: Option<String>,
    pub timesignature: Option<String>,
    pub keyscale: Option<String>,
    pub language: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SongTokens {
    pub codes: Vec<u64>,
    pub plan: String,
    pub abc: Option<String>,
    pub condition: Condition,
}

#[derive(Default, Debug)]
struct PlanMeta {
    caption: Option<String>,
    bpm: Option<String>,
    timesignature: Option<String>,
    keyscale: Option<String>,
    duration: Option<f64>,
    language: Option<String>,
}

fn clean_value(v: &str) -> Option<String> {
    let t = v.trim();
    let t = t
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| t.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(t)
        .trim();
    if t.is_empty() || t == "N/A" {
        None
    } else {
        Some(t.to_owned())
    }
}

/// Minimal YAML-subset reader for the plan mapping: top-level
/// `key: value` lines with indented folded continuations.
fn parse_plan_meta(plan: &str) -> PlanMeta {
    let body = plan.replace("<think>", "").replace("</think>", "");
    let mut fields: Vec<(String, String)> = Vec::new();
    for line in body.lines() {
        if line.starts_with(|c: char| c.is_whitespace()) && !line.trim().is_empty() {
            if let Some(last) = fields.last_mut() {
                if !last.1.is_empty() {
                    last.1.push(' ');
                }
                last.1.push_str(line.trim());
            }
            continue;
        }
        if let Some((key, rest)) = line.split_once(':') {
            let key = key.trim();
            if !key.is_empty() && key.chars().all(|c| c.is_ascii_alphabetic() || c == '_') {
                fields.push((key.to_owned(), rest.trim().trim_start_matches(['>', '|']).trim().to_owned()));
            }
        }
    }
    let get = |k: &str| fields.iter().find(|(key, _)| key == k).and_then(|(_, v)| clean_value(v));
    let num = |k: &str| get(k).and_then(|v| v.parse::<f64>().ok());
    PlanMeta {
        caption: get("caption"),
        bpm: get("bpm"),
        timesignature: get("timesignature"),
        keyscale: get("keyscale"),
        duration: num("duration"),
        language: get("language"),
    }
}

fn extract_cot(text: &str) -> (String, bool) {
    match text.find("</think>") {
        Some(pos) => (text[..pos + "</think>".len()].to_owned(), true),
        None => (text.to_owned(), false),
    }
}

const PLAN_FIELDS: [&str; 6] = ["bpm", "caption", "duration", "keyscale", "language", "timesignature"];

/// Official `given_plan_prefix`: cut at the first given field that is
/// missing or written differently, with that field written as given.
fn given_plan_prefix(text: &str, given: &[(&str, String)]) -> Option<String> {
    let mut fields: Vec<(usize, String, String)> = Vec::new();
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        if let Some((key, rest)) = line.split_once(':') {
            let key = key.trim();
            if !key.is_empty() && key.chars().all(|c| c.is_ascii_alphabetic() || c == '_') {
                fields.push((offset, key.to_owned(), rest.trim().to_owned()));
            }
        }
        offset += line.len();
    }
    for key in PLAN_FIELDS {
        let Some(want) = given.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone()) else {
            continue;
        };
        let written = fields.iter().find(|(_, k, _)| k == &key);
        if let Some((_, _, v)) = written {
            if *v == want {
                continue;
            }
        }
        let cut = match written {
            Some((start, _, _)) => *start,
            None => {
                let later: Vec<usize> = fields
                    .iter()
                    .filter(|(_, k, _)| PLAN_FIELDS.contains(&k.as_str()) && PLAN_FIELDS.iter().position(|f| *f == k.as_str()) > PLAN_FIELDS.iter().position(|f| *f == key))
                    .map(|(s, _, _)| *s)
                    .collect();
                if let Some(m) = later.iter().min() {
                    *m
                } else {
                    text.find("</think>").unwrap_or(text.len())
                }
            }
        };
        return Some(format!("{}{key}: {want}\n", &text[..cut]));
    }
    None
}

/// Official `completed_abc_prefix`: keep through the last measure
/// separator (comments and quoted strings excluded).
fn completed_abc_prefix(text: &str) -> String {
    let header_end = {
        let mut found = None;
        let mut offset = 0usize;
        for line in text.split_inclusive('\n') {
            if line.starts_with("K:") {
                found = Some(offset + line.len());
                break;
            }
            if !line.trim().is_empty() {
                // header search is anchored at a line start anywhere
                // (regex ^K: with re.M); keep scanning.
            }
            offset += line.len();
        }
        match found {
            Some(e) => e,
            None => return String::new(),
        }
    };
    let body_chars: Vec<char> = text[header_end..].chars().collect();
    // Blank out comments (%) and quoted strings.
    let mut notation: Vec<char> = Vec::with_capacity(body_chars.len());
    let mut i = 0usize;
    while i < body_chars.len() {
        match body_chars[i] {
            '%' => {
                while i < body_chars.len() && body_chars[i] != '\n' {
                    notation.push(' ');
                    i += 1;
                }
            }
            '"' => {
                notation.push(' ');
                i += 1;
                while i < body_chars.len() && body_chars[i] != '"' && body_chars[i] != '\n' {
                    notation.push(' ');
                    i += 1;
                }
                if i < body_chars.len() && body_chars[i] == '"' {
                    notation.push(' ');
                    i += 1;
                }
            }
            c => {
                notation.push(c);
                i += 1;
            }
        }
    }
    let mut boundary: Option<usize> = None;
    let mut j = 0usize;
    while j < notation.len() {
        if notation[j] == '|' {
            let mut end = j + 1;
            if end < notation.len() && matches!(notation[end], '|' | ']' | ':') {
                end += 1;
            }
            boundary = Some(end);
            j = end;
        } else if notation[j] == ':' && j + 1 < notation.len() && notation[j + 1] == '|' {
            boundary = Some(j + 2);
            j += 2;
        } else {
            j += 1;
        }
    }
    let Some(boundary) = boundary else {
        return String::new();
    };
    if !notation[..boundary]
        .iter()
        .any(|c| matches!(c, 'A'..='G' | 'a'..='g' | 'z' | 'Z'))
    {
        return String::new();
    }
    // Map char boundary back to a byte offset in the original text.
    let byte_end = text[header_end..]
        .char_indices()
        .nth(boundary)
        .map(|(b, _)| header_end + b)
        .unwrap_or(text.len());
    text[..byte_end].to_owned()
}

fn fmt_given_number(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

pub fn generate_tokens(
    lm: &mut LmMetal,
    drafter: Option<&mut crate::drafter_metal::DrafterMetal>,
    tok: &Tokenizer,
    bounds: (u64, u64),
    opts: &SongOptions,
) -> MR<SongTokens> {
    let seed = opts.seed;
    let user = prepare_user_prompt(&opts.caption, &opts.lyrics);
    let chat_for = |abc: bool| {
        build_chat_prompt_user(&format!(
            "{user}\n\n# Reference\nnone\nuse_abc: {}",
            if abc { "true" } else { "false" }
        ))
    };
    let mut given: Vec<(&str, String)> = Vec::new();
    if let Some(b) = &opts.bpm {
        given.push(("bpm", b.clone()));
    }
    if let Some(k) = &opts.keyscale {
        given.push(("keyscale", k.clone()));
    }
    if let Some(t) = &opts.timesignature {
        given.push(("timesignature", t.clone()));
    }
    if let Some(d) = opts.duration {
        given.push(("duration", fmt_given_number(d.min(MAX_DURATION_SECONDS))));
    }

    // ---- plan (with retries and given-field forcing) ----
    let chat = chat_for(opts.abc);
    let mut attempt = 0u64;
    let (plan, meta, duration, music_limit) = loop {
        let mut prefix_ids: Vec<u64> = tok.encode(&chat).iter().map(|&i| i as u64).collect();
        let mut seeded_text = String::new();
        if let Some((_, bpm)) = given.iter().find(|(k, _)| *k == "bpm") {
            seeded_text = format!("<think>\nbpm: {bpm}\n");
            prefix_ids.extend(tok.encode(&seeded_text).iter().map(|&i| i as u64));
        }
        let plan_seed = seed + attempt * COT_RETRY_SEED_STRIDE;
        let (_ids, text) = lm.generate_stage(&prefix_ids, 1024, Stage::Plan, plan_seed, tok, Some("</think>"), opts.greedy, opts.temp_override, opts.top_p_override)?;
        let mut full_text = format!("{seeded_text}{text}");
        // Given-field forcing rounds.
        let mut outcome: Result<String, String> = Err("incomplete plan".into());
        for _round in 0..5 {
            let (plan_text, complete) = extract_cot(&full_text);
            if !complete {
                break;
            }
            match given_plan_prefix(&plan_text, &given) {
                None => {
                    outcome = Ok(plan_text);
                    break;
                }
                Some(cut) => {
                    let mut cont: Vec<u64> = tok.encode(&chat).iter().map(|&i| i as u64).collect();
                    cont.extend(tok.encode(&cut).iter().map(|&i| i as u64));
                    let (_i2, text2) = lm.generate_stage(&cont, 1024, Stage::Plan, plan_seed, tok, Some("</think>"), opts.greedy, opts.temp_override, opts.top_p_override)?;
                    full_text = format!("{cut}{text2}");
                }
            }
        }
        match outcome {
            Ok(plan_text) => {
                let meta = parse_plan_meta(&plan_text);
                let Some(meta_dur) = meta.duration else {
                    attempt += 1;
                    if attempt >= 5 {
                        return Err("plan metadata has no numeric duration".into());
                    }
                    continue;
                };
                let (duration, music_limit) = if opts.duration.is_some() {
                    let d = meta_dur.min(MAX_DURATION_SECONDS);
                    let budget = (d * MUSIC_TOKEN_RATE_HZ).floor() as usize;
                    if budget < 2 {
                        return Err("duration allows fewer than one token pair".into());
                    }
                    (d, budget)
                } else {
                    let resolved = meta_dur.clamp(MIN_AUTOMATIC_DURATION_SECONDS, MAX_DURATION_SECONDS);
                    (resolved, (MAX_DURATION_SECONDS * MUSIC_TOKEN_RATE_HZ) as usize)
                };
                break (plan_text, meta, duration, music_limit);
            }
            Err(_) => {
                attempt += 1;
                if attempt >= 5 {
                    return Err("language model did not close the plan".into());
                }
                continue;
            }
        }
    };

    let condition = Condition {
        caption: meta.caption.clone().unwrap_or_else(|| opts.caption.clone()),
        lyrics: opts.lyrics.clone(),
        duration_seconds: duration,
        bpm: meta.bpm.clone(),
        timesignature: meta.timesignature.clone(),
        keyscale: meta.keyscale.clone(),
        language: meta.language.clone(),
    };

    // ---- optional ABC score ----
    let mut abc_text: Option<String> = None;
    let music_prefix_text = if opts.abc {
        let prefix = format!("{chat}{plan}\n<abc>\n");
        let prefix_ids: Vec<u64> = tok.encode(&prefix).iter().map(|&i| i as u64).collect();
        let (_ids, text) = lm.generate_stage(&prefix_ids, 8192, Stage::Abc, seed, tok, Some("</abc>"), opts.greedy, opts.temp_override, opts.top_p_override)?;
        let truncated = match text.find("</abc>") {
            Some(pos) => text[..pos + "</abc>".len()].to_owned(),
            None => text.clone(),
        };
        if truncated.ends_with("</abc>") {
            abc_text = Some(truncated.trim_end_matches("</abc>").to_owned());
            format!("{chat}{plan}\n<abc>\n{truncated}\n\n")
        } else {
            let complete = completed_abc_prefix(&text);
            if complete.is_empty() {
                // Fall back to generation without a score.
                format!("{}{plan}\n\n", chat_for(false))
            } else {
                let score = format!("{complete}\n</abc>");
                abc_text = Some(complete);
                format!("{chat}{plan}\n<abc>\n{score}\n\n")
            }
        }
    } else {
        format!("{chat}{plan}\n\n")
    };

    // ---- music tokens ----
    let prefix_ids: Vec<u64> = tok.encode(&music_prefix_text).iter().map(|&i| i as u64).collect();
    let mut drafter = drafter;
    let (ids, _text) = if opts.dspark {
        match drafter.as_deref_mut() {
            Some(d) => {
                let mut sampling = if opts.greedy {
                    crate::generate::Sampling::greedy()
                } else {
                    crate::generate::Sampling::defaults(Stage::Music)
                };
                if let Some(t) = opts.temp_override {
                    sampling.temperature = t.clamp(0.05, 2.0);
                }
                if let Some(p) = opts.top_p_override {
                    sampling.top_p = p.clamp(0.0, 1.0);
                }
                let (ids, stats) = generate_music_speculative(
                    lm,
                    d,
                    &prefix_ids,
                    music_limit,
                    seed + 1,
                    &sampling,
                    opts.greedy,
                    bounds,
                )?;
                eprintln!(
                    "DSpark: {} rounds, {}/{} draft tokens accepted ({:.1}%)",
                    stats.rounds,
                    stats.accepted_drafts,
                    stats.proposed,
                    if stats.proposed > 0 {
                        100.0 * stats.accepted_drafts as f32 / stats.proposed as f32
                    } else {
                        0.0
                    }
                );
                (ids, String::new())
            }
            None => lm.generate_stage(&prefix_ids, music_limit, Stage::Music, seed + 1, tok, None, opts.greedy, opts.temp_override, opts.top_p_override)?,
        }
    } else {
        lm.generate_stage(&prefix_ids, music_limit, Stage::Music, seed + 1, tok, None, opts.greedy, opts.temp_override, opts.top_p_override)?
    };
    let (first, last) = bounds;
    let codes: Vec<u64> = ids
        .iter()
        .filter(|&&id| (first..=last).contains(&id))
        .map(|id| id - first)
        .collect();
    if codes.is_empty() {
        return Err("language model emitted no music tokens".into());
    }
    Ok(SongTokens {
        codes,
        plan,
        abc: abc_text,
        condition,
    })
}


/// Windowed DiT rendering with locked-overlap semantics (offline
/// form of the streaming Timeline: same windows, redo and locks;
/// PCM crossfade is left to the decoder's chunk ownership).
/// `silence` is the flattened [10000][128] silence block.
pub fn render_windows(
    dit: &DitMetal,
    codes: &[u64],
    silence: &[f32],
    prompt_h: &[f32],
    lyric_h: &[f32],
    seed: u64,
    nfe: usize,
    shift: f32,
) -> MR<Vec<f32>> {
    let mut latent: Vec<f32> = Vec::new();
    let mut previous = 0usize;
    let noise768 = seeded_noise(WINDOW_FRAMES, seed);
    loop {
        let available = codes.len();
        if available <= previous {
            break;
        }
        let overlap = previous.min(CONTEXT);
        let target = if previous == 0 { CONTEXT } else { previous + HOP };
        let end = available.min(target);
        let start = previous - overlap;
        let redo = overlap.min(REDO);
        let locked = overlap - redo;
        let frames = end - start;
        let reference: Vec<f32> = latent[start * 128..(start + overlap) * 128].to_vec();
        let noise = &noise768[..frames * 128];
        let mut source = vec![0.0f32; frames * 128];
        for i in 0..frames {
            let r = (i % 10000) * 128;
            source[i * 128..(i + 1) * 128].copy_from_slice(&silence[r..r + 128]);
        }
        let window_codes = &codes[start..end];
        let mask = vec![1u64; frames];
        let reference_ref = &reference;
        let noise_ref = &noise[..locked * 128];
        let mut predict = |x0: &[f32], eps: &[f32], t: f32| -> Vec<f32> {
            let mut state: Vec<f32> = x0
                .iter()
                .zip(eps)
                .map(|(a, b)| (1.0 - t) * a + t * b)
                .collect();
            if locked > 0 {
                for i in 0..locked * 128 {
                    state[i] = (1.0 - t) * reference_ref[i] + t * noise_ref[i];
                }
            }
            dit.forward(&state, &source, &mask, window_codes, t, prompt_h, lyric_h)
                .unwrap()
        };
        let mut result = flow_sample("ab3", &mut predict, &noise[..frames * 128], nfe, shift);
        if locked > 0 {
            result[..locked * 128].copy_from_slice(&reference[..locked * 128]);
        }
        if redo > 0 {
            for i in 0..redo {
                let w = if redo > 1 { i as f32 / (redo - 1) as f32 } else { 0.0 };
                let row = locked + i;
                for c in 0..128 {
                    let idx = row * 128 + c;
                    result[idx] = reference[idx] * (1.0 - w) + result[idx] * w;
                }
            }
        }
        latent.truncate(start * 128);
        latent.extend_from_slice(&result);
        previous = end;
        if end == available {
            break;
        }
    }
    Ok(latent)
}

const TAP_LAYERS: [usize; 5] = [1, 6, 23, 26, 29];
const DRAFT_BLOCK: usize = 7;

fn stage_probs(
    logits: &[f32],
    bounds4: (u64, u64, u64, u64),
    history: &[u64],
    sampling: &crate::generate::Sampling,
    greedy: bool,
) -> Vec<f32> {
    let mut m = logits.to_vec();
    crate::generate::apply_mask(&mut m, Stage::Music, bounds4, &crate::generate::STOP_IDS);
    crate::generate::apply_window_penalty(&mut m, history, sampling.penalty, sampling.window);
    if greedy {
        let best = m
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut p = vec![0.0f32; m.len()];
        p[best] = 1.0;
        return p;
    }
    let temperature = sampling.temperature.max(1e-5) as f32;
    for v in m.iter_mut() {
        *v /= temperature;
    }
    crate::cpu_ops::softmax_in_place(&mut m);
    crate::generate::truncate_probs(&mut m, sampling.top_k, sampling.top_p);
    let sum: f32 = m.iter().sum();
    if sum > 0.0 {
        for v in m.iter_mut() {
            *v /= sum;
        }
    }
    m
}

fn draft_probs(
    logits: &[f32],
    bounds4: (u64, u64, u64, u64),
    temperature: f64,
    greedy: bool,
) -> Vec<f32> {
    let mut m = logits.to_vec();
    crate::generate::apply_mask(&mut m, Stage::Music, bounds4, &crate::generate::STOP_IDS);
    if greedy {
        let best = m
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut p = vec![0.0f32; m.len()];
        p[best] = 1.0;
        return p;
    }
    let t = (temperature.max(1e-5)) as f32;
    for v in m.iter_mut() {
        *v /= t;
    }
    crate::cpu_ops::softmax_in_place(&mut m);
    m
}

fn sample_from_probs(probs: &[f32], rng: &mut crate::generate::Rng) -> u64 {
    let u = rng.next_f64() as f32;
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i as u64;
        }
    }
    (probs.len() - 1) as u64
}

fn argmax_probs(probs: &[f32]) -> u64 {
    probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u64)
        .unwrap_or(0)
}

fn concat_taps(taps: &[Vec<Vec<f32>>], rows: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * 10240);
    for i in 0..rows {
        for t in 0..5 {
            out.extend_from_slice(&taps[t][i]);
        }
    }
    out
}

/// DSpark speculative music generation. Target distribution preserved
/// by probabilistic acceptance (vLLM semantics): draft tokens sampled
/// left-to-right with Markov bias; each verified against target probs
/// (mask + window penalty + temp + top-k/p); first rejection resamples
/// from norm(max(0, p-q)); full acceptance draws a bonus token.
#[allow(clippy::too_many_arguments)]
pub fn generate_music_speculative(
    lm: &mut LmMetal,
    drafter: &mut crate::drafter_metal::DrafterMetal,
    prefix_ids: &[u64],
    cap: usize,
    seed: u64,
    sampling: &crate::generate::Sampling,
    greedy: bool,
    bounds: (u64, u64),
) -> MR<(Vec<u64>, SpecStats)> {
    let bounds4 = (bounds.0, bounds.1, 248044, 248044);
    let mut rng = crate::generate::Rng::new(seed);
    lm.reset();
    drafter.reset_context();
    // Prefill in block chunks, feeding drafter context taps.
    let mut position = 0usize;
    let mut last_hidden: Vec<f32> = Vec::new();
    for chunk in prefix_ids.chunks(256) {
        let (hs, taps) = lm.forward_block(position, chunk, &TAP_LAYERS)?;
        let ctx = concat_taps(&taps, chunk.len());
        drafter.append_context(&ctx, position)?;
        last_hidden = hs.last().expect("prefill hidden").clone();
        position += chunk.len();
    }
    let mut anchor = *prefix_ids.last().expect("non-empty prefix");
    let mut committed: Vec<u64> = Vec::new();
    let mut stats = SpecStats::default();
    let mut finished = false;
    while committed.len() < cap && !finished {
        stats.rounds += 1;
        // ---- draft ----
        let dhidden = drafter.forward_block(anchor, position - 1)?;
        let embed = lm.embed_lin().clone();
        let base_logits = drafter.base_logits(&dhidden, &embed)?;
        let vocab = base_logits.len() / 8;
        let mut draft_tokens: Vec<u64> = Vec::with_capacity(DRAFT_BLOCK);
        let mut q_probs: Vec<Vec<f32>> = Vec::with_capacity(DRAFT_BLOCK);
        let mut prev = anchor;
        for i in 0..DRAFT_BLOCK {
            let bias = drafter.markov_bias(prev)?;
            let mut logits_i = base_logits[i * vocab..(i + 1) * vocab].to_vec();
            for (v, b) in logits_i.iter_mut().zip(&bias) {
                *v += b;
            }
            let qp = draft_probs(&logits_i, bounds4, sampling.temperature, greedy);
            let x = if greedy { argmax_probs(&qp) } else { sample_from_probs(&qp, &mut rng) };
            draft_tokens.push(x);
            q_probs.push(qp);
            prev = x;
        }
        stats.proposed += DRAFT_BLOCK;
        let dbg = std::env::var("ACE_DSPARK_DEBUG").is_ok() && stats.rounds <= 3;
        if dbg {
            let bstd = base_logits[..vocab].iter().map(|v| v * v).sum::<f32>() / vocab as f32;
            eprintln!("round {} draft={:?} base_logit_rms={:.3}", stats.rounds, draft_tokens, bstd.sqrt());
        }
        // ---- verify ----
        let snapshot = lm.snapshot()?;
        let (block_hiddens, block_taps) = lm.forward_block(position, &draft_tokens, &TAP_LAYERS)?;
        let mut accepted = 0usize;
        let mut resampled: Option<u64> = None;
        for i in 0..DRAFT_BLOCK {
            if committed.len() + accepted >= cap {
                break;
            }
            let mut hist = committed.clone();
            hist.extend_from_slice(&draft_tokens[..accepted]);
            let hidden_i = if i == 0 { &last_hidden } else { &block_hiddens[i - 1] };
            let logits_i = lm.logits(hidden_i)?;
            let p = stage_probs(&logits_i, bounds4, &hist, sampling, greedy);
            let x = draft_tokens[i];
            if dbg {
                eprintln!("  pos{i} draft={x} target_argmax={} q(x)={:.4} p(x)={:.4}", argmax_probs(&p), q_probs[i][x as usize], p[x as usize]);
            }
            let ok = if greedy {
                x == argmax_probs(&p)
            } else {
                let qx = q_probs[i][x as usize];
                let px = p[x as usize];
                let u = rng.next_f64() as f32;
                u < (px / qx.max(1e-12)).min(1.0)
            };
            if ok {
                accepted += 1;
            } else {
                resampled = Some(if greedy {
                    argmax_probs(&p)
                } else {
                    let mut diff: Vec<f32> = p
                        .iter()
                        .zip(&q_probs[i])
                        .map(|(a, b)| (a - b).max(0.0))
                        .collect();
                    let sum: f32 = diff.iter().sum();
                    if sum > 0.0 {
                        for v in diff.iter_mut() {
                            *v /= sum;
                        }
                    }
                    sample_from_probs(&diff, &mut rng)
                });
                break;
            }
        }
        stats.accepted_drafts += accepted;
        // ---- commit ----
        let mut new_tokens: Vec<u64> = draft_tokens[..accepted].to_vec();
        if let Some(r) = resampled {
            lm.restore(snapshot);
            new_tokens.push(r);
            let (hs, taps2) = lm.forward_block(position, &new_tokens, &TAP_LAYERS)?;
            let ctx = concat_taps(&taps2, new_tokens.len());
            drafter.append_context(&ctx, position)?;
            last_hidden = hs.last().expect("refeed hidden").clone();
        } else if accepted == DRAFT_BLOCK {
            let mut hist = committed.clone();
            hist.extend_from_slice(&draft_tokens);
            let logits_b = lm.logits(&block_hiddens[DRAFT_BLOCK - 1])?;
            let p_b = stage_probs(&logits_b, bounds4, &hist, sampling, greedy);
            let bonus = if greedy { argmax_probs(&p_b) } else { sample_from_probs(&p_b, &mut rng) };
            let ctx = concat_taps(&block_taps, DRAFT_BLOCK);
            drafter.append_context(&ctx, position)?;
            lm.capture_layers = true;
            last_hidden = lm.forward_hidden(position + DRAFT_BLOCK, bonus)?;
            lm.capture_layers = false;
            let mut bctx = Vec::with_capacity(10240);
            for &tap in &TAP_LAYERS {
                bctx.extend_from_slice(&lm.layer_outputs[tap + 1]);
            }
            drafter.append_context(&bctx, position + DRAFT_BLOCK)?;
            new_tokens.push(bonus);
        } else {
            // Cap reached mid-block: roll back and re-feed accepted only.
            lm.restore(snapshot);
            if accepted > 0 {
                let (hs, taps2) = lm.forward_block(position, &draft_tokens[..accepted], &TAP_LAYERS)?;
                let ctx = concat_taps(&taps2, accepted);
                drafter.append_context(&ctx, position)?;
                last_hidden = hs.last().expect("refeed hidden").clone();
            }
        }
        let mut fed = 0usize;
        for tok in new_tokens {
            committed.push(tok);
            fed += 1;
            if crate::generate::STOP_IDS.contains(&tok) {
                finished = true;
                break;
            }
            if committed.len() >= cap {
                break;
            }
        }
        if fed == 0 {
            break;
        }
        anchor = *committed.last().unwrap();
        position += fed;
    }
    Ok((committed, stats))
}
