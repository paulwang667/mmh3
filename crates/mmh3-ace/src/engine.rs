//! Formal generation path: staged LM generation with the released
//! sampling defaults and natural stops, followed by windowed DiT
//! rendering with locked-overlap semantics. Deviations from the
//! official driver are documented inline (plan-field forcing is
//! applied as a prefix rewrite + resample, as upstream; metadata
//! parsing is a small YAML-subset reader).

use crate::dit_cpu::{seeded_noise, try_flow_sample};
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
pub(crate) const CONTEXT: usize = 256;
pub(crate) const HOP: usize = 512;
pub(crate) const WINDOW_FRAMES: usize = 768;
pub(crate) const REDO: usize = 16;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SongOptions {
    pub arrangement: Option<crate::studio::Arrangement>,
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

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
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
pub(crate) fn completed_abc_prefix(text: &str) -> String {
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
    let plan = prepare_plan(lm, tok, opts)?;
    sample_music(lm, drafter, bounds, opts, &plan, &[], None, None)
}

// A completed plan contains no mutable inference state or sampled music.
// It can be reused for another take with the same planning inputs.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct PreparedPlan {
    pub(crate) music_prefix_text: String,
    #[serde(skip)]
    pub(crate) prefix_ids: Vec<u64>,
    pub(crate) music_limit: usize,
    pub(crate) plan: String,
    abc: Option<String>,
    pub(crate) condition: Condition,
}

pub(crate) fn prepare_plan(
    lm: &mut LmMetal,
    tok: &Tokenizer,
    opts: &SongOptions,
) -> MR<PreparedPlan> {
    let seed = opts.seed;
    let arrangement = opts.arrangement.as_ref();
    if let Some(a) = arrangement {
        a.validate(opts.duration, opts.abc)?;
    }
    let score = arrangement.and_then(|a| a.melody_abc.as_deref());
    let local_scores = arrangement.into_iter().flat_map(|a| &a.sections)
        .filter_map(|s| s.melody_abc.as_deref());
    if score.into_iter().chain(local_scores).any(|s| tok.encode(s).len() > 8192) {
        return Err("melody_abc exceeds 8192 tokens".into());
    }
    let caption = |base: &str| arrangement.map_or_else(|| base.to_owned(), |a| a.caption(base, None));
    let lyrics = arrangement.and_then(|a| a.lyrics()).unwrap_or_else(|| opts.lyrics.clone());
    let user = prepare_user_prompt(&caption(&opts.caption), &lyrics);
    let chat_for = |abc| music_chat(&user, abc);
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
    if let Some(lang) = arrangement.and_then(|a| a.language.as_ref()) {
        given.push(("language", lang.clone()));
    }
    let chat = chat_for(opts.abc || score.is_some());
    let chat_ids: Vec<u64> = tok.encode(&chat).into_iter().map(u64::from).collect();
    let mut attempt = 0u64;
    let (plan, meta, duration, music_limit) = loop {
        let mut prefix_ids = chat_ids.clone();
        let mut seeded_text = String::new();
        if let Some((_, bpm)) = given.iter().find(|(k, _)| *k == "bpm") {
            seeded_text = format!("<think>\nbpm: {bpm}\n");
            prefix_ids.extend(tok.encode(&seeded_text).iter().map(|&i| i as u64));
        }
        let plan_seed = seed.wrapping_add(attempt * COT_RETRY_SEED_STRIDE);
        let (_ids, text) = lm.generate_stage(&prefix_ids, 1024, Stage::Plan, plan_seed, tok, Some("</think>"), opts.greedy, opts.temp_override, opts.top_p_override)?;
        let mut full_text = format!("{seeded_text}{text}");
        // Given-field forcing rounds.
        let mut outcome: Result<String, String> = Err("incomplete plan".into());
        for _round in 0..=5 {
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
                    let mut cont = chat_ids.clone();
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
        caption: caption(meta.caption.as_deref().unwrap_or(&opts.caption)),
        lyrics,
        duration_seconds: duration,
        bpm: meta.bpm.clone(),
        timesignature: meta.timesignature.clone(),
        keyscale: meta.keyscale.clone(),
        language: meta.language.clone(),
    };

    // ---- optional ABC score ----
    let mut abc_text: Option<String> = None;
    let music_prefix_text = if let Some(score) = score {
        abc_text = Some(score.to_owned());
        format!("{chat}{plan}\n<abc>\n{score}\n</abc>\n\n")
    } else if opts.abc {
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
    Ok(PreparedPlan { music_prefix_text, prefix_ids, music_limit, plan, abc: abc_text, condition })
}

fn music_sampling(opts: &SongOptions) -> crate::generate::Sampling {
    let mut sampling = crate::generate::Sampling::defaults(Stage::Music);
    if let Some(t) = opts.temp_override {
        sampling.temperature = t.clamp(0.05, 2.0);
    }
    if let Some(p) = opts.top_p_override {
        sampling.top_p = p.clamp(0.0, 1.0);
    }
    if opts.greedy {
        sampling = crate::generate::Sampling::greedy();
    }
    sampling
}

fn music_chat(user: &str, abc: bool) -> String {
    build_chat_prompt_user(&format!("{user}\n\n# Reference\nnone\nuse_abc: {abc}"))
}

// Each section gets its own prompt and exact code allocation. Prepend the
// entire musical history so crossing a section never resets the song.
fn fill_selection(
    lm: &mut LmMetal,
    tok: &Tokenizer,
    opts: &SongOptions,
    plan: &PreparedPlan,
    left: &[u64],
    saved: &[u64],
    count: usize,
    seed: u64,
    mut emit: Option<&mut dyn FnMut(u64) -> MR<()>>,
) -> MR<Vec<u64>> {
    let first = lm.music_range().0;
    let sampling = music_sampling(opts);
    let Some(a) = opts.arrangement.as_ref().filter(|a| !a.sections.is_empty()) else {
        let mut prefix = plan.prefix_ids.clone();
        prefix.extend(left.iter().map(|&code| first + code));
        return lm.fill_music(&prefix, count, seed, &sampling, saved, emit);
    };
    let mut codes = Vec::with_capacity(count);
    let mut send = |id| match &mut emit {
        Some(callback) => callback(id),
        None => Ok(()),
    };
    for (i, (range, section)) in a.ranges()?.into_iter().zip(&a.sections).enumerate() {
        let start = range.start.max(left.len());
        let end = range.end.min(left.len() + count);
        if start >= end { continue; }
        let caption = a.caption(&opts.caption, Some(section));
        let user = prepare_user_prompt(&caption, &section.lyric_block());
        let melody = section.melody_abc.as_ref().or(plan.abc.as_ref());
        let chat = music_chat(&user, melody.is_some());
        let score = melody.map(|s| format!("\n<abc>\n{s}\n</abc>")).unwrap_or_default();
        let text = format!("{chat}{}{score}\n\n", plan.plan);
        let mut prefix: Vec<u64> = tok.encode(&text).into_iter().map(u64::from).collect();
        prefix.extend(left.iter().chain(&codes).map(|&code| first + code));
        let section_seed = seed.wrapping_add((i as u64).wrapping_mul(COT_RETRY_SEED_STRIDE));
        let prior = saved.get(codes.len()..).unwrap_or_default();
        let prior = &prior[..prior.len().min(end - start)];
        codes.extend(lm.fill_music(&prefix, end - start, section_seed, &sampling, prior, Some(&mut send))?);
    }
    if codes.len() != count {
        return Err("timeline does not cover the selected music".into());
    }
    Ok(codes)
}

pub(crate) fn full_song(
    lm: &mut LmMetal,
    tok: &Tokenizer,
    opts: &SongOptions,
    plan: &PreparedPlan,
    saved: &[u64],
    count: usize,
    seed: u64,
    mut emit: Option<&mut dyn FnMut(&Condition, u64) -> MR<()>>,
) -> MR<SongTokens> {
    let first = lm.music_range().0;
    let mut send = |id| {
        if let Some(callback) = &mut emit {
            callback(&plan.condition, id - first)?;
        }
        Ok(())
    };
    let codes = fill_selection(lm, tok, opts, plan, &[], saved, count, seed, Some(&mut send))?;
    Ok(SongTokens {
        codes, plan: plan.plan.clone(), abc: plan.abc.clone(), condition: plan.condition.clone(),
    })
}

pub(crate) fn edit_music(
    lm: &mut LmMetal,
    tok: &Tokenizer,
    opts: &SongOptions,
    plan: &PreparedPlan,
    edit: &crate::studio::Edit<'_>,
    saved: &[u64],
    recovery: Option<&crate::studio::Recovery>,
    progress: &dyn Fn(usize),
    seed: u64,
    mut emit: Option<&mut dyn FnMut(&Condition, u64) -> MR<()>>,
) -> MR<SongTokens> {
    let mut generated = 0;
    let first = lm.music_range().0;
    let mut report = |token| {
        generated += 1;
        if let Some(r) = recovery {
            r.record(generated, token - first)?;
        }
        if generated == 1 || generated % 25 == 0 || generated == edit.code_count() {
            progress(generated);
        }
        Ok(())
    };
    let replacement = fill_selection(lm, tok, opts, plan, edit.left(), saved, edit.code_count(), seed, Some(&mut report))?;
    let codes = edit.assemble(&replacement);
    // Render both sides for DiT context. The studio restores the original
    // samples outside the selection after the decoder has crossed each seam.
    if let Some(send) = emit.as_mut() {
        for &code in &codes {
            send(&plan.condition, code)?;
        }
    }
    Ok(SongTokens {
        codes, plan: plan.plan.clone(), abc: plan.abc.clone(), condition: plan.condition.clone(),
    })
}

pub(crate) fn sample_music(
    lm: &mut LmMetal,
    drafter: Option<&mut crate::drafter_metal::DrafterMetal>,
    bounds: (u64, u64),
    opts: &SongOptions,
    prepared: &PreparedPlan,
    saved: &[u64],
    music_seed: Option<u64>,
    mut emit: Option<&mut dyn FnMut(&Condition, u64) -> MR<()>>,
) -> MR<SongTokens> {
    if opts.arrangement.as_ref().is_some_and(|a| !a.sections.is_empty()) {
        return Err("timed sections require song mode".into());
    }
    let drafter = if opts.dspark { drafter } else { None };
    if drafter.is_some() && bounds != lm.music_range() {
        return Err("drafter and target music ranges differ".into());
    }
    let sampling = music_sampling(opts);
    let (first, last) = bounds;
    let streaming = emit.is_some();
    let mut notify = |token| {
        if (first..=last).contains(&token) {
            if let Some(send) = &mut emit {
                send(&prepared.condition, token - first)?;
            }
        }
        Ok(())
    };
    let report = drafter.is_some();
    let seed = music_seed.unwrap_or_else(|| opts.seed.wrapping_add(1));
    let send = if streaming { Some(&mut notify as &mut dyn FnMut(u64) -> MR<()>) } else { None };
    let (ids, _, stats) = if saved.is_empty() {
        lm.generate_ids(&prepared.prefix_ids, prepared.music_limit, Stage::Music, seed,
            &sampling, None, drafter, send)?
    } else {
        lm.resume_music(&prepared.prefix_ids, prepared.music_limit, seed, &sampling, saved, send)?
    };
    if report {
        eprintln!(
            "DSpark: {} rounds, {}/{} draft tokens accepted ({:.1}%)",
            stats.rounds,
            stats.accepted_drafts,
            stats.proposed,
            100.0 * stats.accepted_drafts as f32 / stats.proposed.max(1) as f32
        );
    }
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
        plan: prepared.plan.clone(),
        abc: prepared.abc.clone(),
        condition: prepared.condition.clone(),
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
    let noise = seeded_noise(WINDOW_FRAMES, seed);
    append_windows(
        dit,
        codes,
        silence,
        prompt_h,
        lyric_h,
        &noise,
        nfe,
        shift,
        &mut latent,
        None,
    )?;
    Ok(latent)
}

/// Each call ends at a full window boundary or the true end of the song.
/// The final REDO rows remain private until a successor locks them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_windows(
    dit: &DitMetal,
    codes: &[u64],
    silence: &[f32],
    prompt_h: &[f32],
    lyric_h: &[f32],
    noise768: &[f32],
    nfe: usize,
    shift: f32,
    latent: &mut Vec<f32>,
    mut predictions: Option<(&mut crate::studio::audio::Journal, u32)>,
) -> MR<()> {
    if nfe < 2 {
        return Err("AB3 requires at least two evaluations".into());
    }
    let mut previous = latent.len() / 128;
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
        let prepare = || dit.prepare_window(&source, &mask, window_codes, prompt_h, lyric_h);
        let mut window = prepare()?;
        let mut predict = |x0: &[f32], eps: &[f32], t: f32| -> MR<Vec<f32>> {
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
            match predictions.as_mut() {
                Some((log, input)) => log.predict(*input, t, &state, || {
                    dit.predict(&mut window, &state, t, prepare)
                }),
                None => dit.predict(&mut window, &state, t, prepare),
            }
        };
        let mut result = try_flow_sample("ab3", &mut predict, noise, nfe, shift)?;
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
        if let Some(i) = result.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "non-finite DiT latent at frame {}",
                start + i / 128
            ));
        }
        latent.truncate(start * 128);
        latent.extend_from_slice(&result);
        previous = end;
        if end == available {
            break;
        }
    }
    Ok(())
}

/// Verify one DSpark proposal alongside each unfed target token. Only the
/// target sampler advances the random stream, including on rejection.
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
    let greedy_cfg = crate::generate::Sampling::greedy();
    let sampling = if greedy { &greedy_cfg } else { sampling };
    lm.speculate(prefix_ids, cap, seed, sampling, bounds, drafter)
}
