//! HF tokenizer.json loading (via mmh3-core's byte-level BPE) and the
//! released prompt/condition text formats.

use mmh3_core::json::Value;
use mmh3_core::tokenizer::Tokenizer;
use std::path::Path;

fn is_music_token(content: &str) -> bool {
    // `<|00000|>` .. `<|32767|>`
    content.len() == 9
        && content.starts_with("<|")
        && content.ends_with("|>")
        && content[2..7].chars().all(|c| c.is_ascii_digit())
}

/// Loads a HuggingFace `tokenizer.json` (byte-level BPE). Music tokens
/// are not registered as added tokens (they are handled numerically by
/// id offset); all other added tokens are.
pub fn load_hf_tokenizer(path: &Path) -> Result<Tokenizer, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path:?}: {e}"))?;
    let root = mmh3_core::json::parse(&text).map_err(|e| format!("{path:?}: {e}"))?;
    let model = root.get("model").ok_or("tokenizer.json: missing model")?;
    let vocab_obj = model
        .get("vocab")
        .and_then(Value::as_object)
        .ok_or("tokenizer.json: missing vocab")?;
    let max_id = vocab_obj
        .iter()
        .filter_map(|(_, v)| v.as_u64())
        .max()
        .ok_or("tokenizer.json: empty vocab")? as usize;
    let mut tokens: Vec<String> = vec![String::new(); max_id + 1];
    for (token, id) in vocab_obj {
        tokens[id.as_u64().ok_or("vocab id not integer")? as usize] = token.clone();
    }
    let merges_arr = model
        .get("merges")
        .and_then(Value::as_array)
        .ok_or("tokenizer.json: missing merges")?;
    let mut merges: Vec<String> = Vec::with_capacity(merges_arr.len());
    for entry in merges_arr {
        if let Some(s) = entry.as_str() {
            merges.push(s.to_owned());
        } else if let Some(pair) = entry.as_array() {
            if pair.len() != 2 {
                return Err("tokenizer.json: merge entry is not a pair".into());
            }
            let a = pair[0].as_str().ok_or("merge left is not a string")?;
            let b = pair[1].as_str().ok_or("merge right is not a string")?;
            merges.push(format!("{a} {b}"));
        } else {
            return Err("tokenizer.json: unsupported merge entry".into());
        }
    }
    let mut tokenizer = Tokenizer::from_vocab(&tokens, &merges)?;
    if let Some(added) = root.get("added_tokens").and_then(Value::as_array) {
        for entry in added {
            let content = entry.get("content").and_then(Value::as_str).unwrap_or("");
            let id = entry.get("id").and_then(Value::as_u64).unwrap_or(0);
            if !content.is_empty() && !is_music_token(content) {
                tokenizer.add_token(content, id as u32);
            }
        }
    }
    Ok(tokenizer)
}

const SYSTEM_PROMPT: &str =
    "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n";

fn strip_line_marks(line: &str) -> &str {
    line.trim()
        .trim_matches(|c: char| {
            matches!(
                c,
                '\u{feff}' | '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{200e}' | '\u{200f}'
                    | '\u{202a}' | '\u{202b}' | '\u{202c}' | '\u{202d}' | '\u{202e}' | '\u{2066}'
                    | '\u{2067}' | '\u{2068}' | '\u{2069}'
            )
        })
        .trim()
}

fn is_instrumental_lyric(lyrics: &str) -> bool {
    for line in lyrics.lines() {
        let stripped = strip_line_marks(line);
        if stripped.is_empty() {
            continue;
        }
        let without_tags: String = {
            let mut out = String::new();
            let mut chars = stripped.chars().peekable();
            while let Some(c) = chars.next() {
                if c == '[' {
                    for c2 in chars.by_ref() {
                        if c2 == ']' {
                            break;
                        }
                    }
                } else {
                    out.push(c);
                }
            }
            out
        };
        if !without_tags.trim().is_empty() {
            return false;
        }
    }
    true
}

/// `prepare_user_prompt` from the released contract.
pub fn prepare_user_prompt(caption: &str, lyrics: &str) -> String {
    let caption = caption.trim_start_matches('\u{feff}').trim();
    let cleaned = lyrics.replace('\r', "");
    let normalized_lyrics: Vec<&str> = cleaned.split('\n').map(|l| l.trim()).collect();
    let lyric_text = if is_instrumental_lyric(lyrics) {
        "[Instrumental]".to_owned()
    } else {
        normalized_lyrics.join("\n")
    };
    format!("# Caption\n{caption}\n\n# Lyric\n{lyric_text}\n")
}

/// Chat-template wrapping of an already-prepared user text.
pub fn build_chat_prompt_user(user: &str) -> String {
    format!(
        "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        SYSTEM_PROMPT.trim_end(),
        user
    )
}

/// `build_chat_prompt` from the released contract.
pub fn build_chat_prompt(caption: &str, lyrics: &str) -> String {
    build_chat_prompt_user(&prepare_user_prompt(caption, lyrics))
}

fn meta_text(value: Option<&str>) -> String {
    match value {
        Some(v) => {
            let t = v.trim();
            if t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none") || t == "N/A" {
                "N/A".to_owned()
            } else {
                t.to_owned()
            }
        }
        None => "N/A".to_owned(),
    }
}

/// `format_condition` from the released conditions module.
pub fn format_condition_texts(
    caption: &str,
    lyrics: &str,
    bpm: Option<&str>,
    timesignature: Option<&str>,
    keyscale: Option<&str>,
    duration_seconds: f64,
    language: &str,
) -> (String, String) {
    let mut ts = meta_text(timesignature);
    if ts != "N/A" {
        ts = ts.replace("time signature", "").trim().to_owned();
        if ts.is_empty() {
            ts = "N/A".to_owned();
        }
    }
    let metadata = format!(
        "- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n",
        meta_text(bpm),
        ts,
        meta_text(keyscale),
        duration_seconds.ceil() as i64
    );
    let prompt = format!(
        "# Instruction Generate audio semantic tokens based on the given conditions: # Caption {} # Metas {}<|endoftext|> ",
        caption, metadata
    );
    let lyric = format!("# Languages {} # Lyric {}<|endoftext|> ", language, lyrics);
    (prompt, lyric)
}
