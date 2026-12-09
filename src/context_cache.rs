//! Automatic cache of the text encoder's prompt states.
//!
//! `mmh3 image` and `mmh3 generate` can write a `--context` file and read it back instead of
//! encoding a prompt again. This module makes that reuse automatic for prompts without
//! references: the key is the prompt together with the options that change the encoded states,
//! and the file lives in the XDG cache next to the other mmh3 caches.
//!
//! Only plain-text prompts are cached. A prompt with pictures, clips or sounds runs the vision
//! tower, whose embeddings are not named by the text alone, so it keeps the existing path.

use crate::models::cache_file;
use mmh3_core::safetensors::write_f32;
use mmh3_core::tensor::Tensor;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};

/// Metadata key holding the prompt a cache file was written for.
const PROMPT: &str = "prompt";
/// Metadata key holding the options that change the encoded states.
const SETTINGS: &str = "settings";

/// The options that change the context a plain-text prompt encodes to. A change in any of them
/// must miss the cache, so they are part of the key and checked on read.
const KEY_OPTIONS: &[&str] = &[
    "text-encoder",
    "attention-precision",
    "linear-precision",
    "consistent",
];

fn key(prompt: &str, options: &HashMap<&str, &str>) -> u64 {
    let mut hasher = DefaultHasher::new();
    prompt.hash(&mut hasher);
    for name in KEY_OPTIONS {
        options.get(*name).map(|value| *value).unwrap_or("").hash(&mut hasher);
    }
    hasher.finish()
}

fn settings_signature(options: &HashMap<&str, &str>) -> String {
    KEY_OPTIONS
        .iter()
        .map(|name| format!("{}={}", name, options.get(*name).copied().unwrap_or("")))
        .collect::<Vec<_>>()
        .join(";")
}

/// Path of the cached context for `prompt`, when caching is on.
pub fn path(prompt: &str, options: &HashMap<&str, &str>) -> Option<PathBuf> {
    if options.contains_key("no-context-cache") {
        return None;
    }
    let directory = cache_file("contexts")?;
    Some(directory.join(format!("{:016x}.safetensors", key(prompt, options))))
}

/// Whether `file` holds a context written for this exact prompt and settings. A file whose
/// metadata does not match is a stale entry from another build or another key collision.
fn matches(file: &mmh3_core::safetensors::SafeTensors, prompt: &str, options: &HashMap<&str, &str>) -> bool {
    let signature = settings_signature(options);
    let mut prompt_ok = false;
    let mut settings_ok = false;
    for (key, value) in file.metadata() {
        match key.as_str() {
            PROMPT => prompt_ok = value == prompt,
            SETTINGS => settings_ok = value == &signature,
            _ => {}
        }
    }
    prompt_ok && settings_ok
}

/// Reads a cached context when one exists and matches. A broken or stale file is ignored: the
/// caller encodes the prompt and rewrites the cache.
pub fn load(path: &Path, prompt: &str, options: &HashMap<&str, &str>) -> Option<Tensor> {
    let file = mmh3_core::safetensors::SafeTensors::open(path).ok()?;
    if !matches(&file, prompt, options) {
        return None;
    }
    let info = file.get("context")?;
    Tensor::load(&file, info).ok()
}

/// Writes `context` to `path` atomically: a reader never sees a partially written file.
pub fn save(path: &Path, prompt: &str, options: &HashMap<&str, &str>, context: &Tensor) {
    let Some(parent) = path.parent() else { return };
    if let Err(error) = std::fs::create_dir_all(parent) {
        eprintln!("warning: creating the context cache: {error}");
        return;
    }
    let temporary = path.with_extension("tmp");
    let result = write_f32(
        &temporary,
        &[("context", &context.shape, &context.data)],
        &[
            (PROMPT, prompt),
            (SETTINGS, &settings_signature(options)),
        ],
    )
    .and_then(|()| std::fs::rename(&temporary, path));
    if let Err(error) = result {
        let _ = std::fs::remove_file(&temporary);
        eprintln!("warning: writing the context cache {}: {error}", path.display());
    }
}


