//! Text generation on top of the reference decoder.

use crate::decoder::Decoder;
use crate::device::Device;
use crate::sample::{Sampler, stopped};
use mmh3_core::tokenizer::Tokenizer;
use std::collections::HashSet;

/// Qwen3 chat template control tokens from the built-in tokenizer.
const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";

/// Settings for one generation run.
#[derive(Clone, Debug)]
pub struct GenerateOptions {
    pub max_tokens: usize,
    pub sampler: Sampler,
    pub prompt: String,
}

impl GenerateOptions {
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            max_tokens: 64,
            sampler: Sampler::default(),
            prompt: prompt.into(),
        }
    }
}

/// Apply the Qwen3 user-turn chat template around a prompt.
pub fn chat_prompt(user: &str) -> String {
    format!("{IM_START}user\n{user}{IM_END}\n{IM_START}assistant\n")
}

/// Generate text. Returns the decoded output (excluding the prompt).
///
/// Generic over the expert device: the decoder computes on the CPU, while the
/// device only supplies the routed experts, so any backend drives the same loop.
pub fn generate<D: Device>(
    decoder: &mut Decoder<'_, D>,
    tokenizer: &Tokenizer,
    options: &GenerateOptions,
) -> Result<String, String> {
    let prompt_ids = tokenizer.encode(&options.prompt);
    if prompt_ids.is_empty() {
        return Ok(String::new());
    }
    decoder.reset();
    let stop: HashSet<usize> = HashSet::from([tokenizer.token_id(IM_END).unwrap_or(151_645) as usize]);
    let mut state = options.sampler.seed;
    let mut output_ids = Vec::new();

    // Prefill: process the prompt, keeping only the last position's logits.
    let mut logits = Vec::new();
    for (position, &token) in prompt_ids.iter().enumerate() {
        logits = decoder
            .forward(token as usize, position)
            .map_err(|error| error.to_string())?;
    }

    for step in 0..options.max_tokens {
        let token = options.sampler.sample(&logits, &mut state);
        if stopped(token, &stop) {
            break;
        }
        output_ids.push(token as u32);
        let position = prompt_ids.len() + step;
        logits = decoder
            .forward(token, position)
            .map_err(|error| error.to_string())?;
    }
    Ok(tokenizer.decode(&output_ids))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chat_prompt_wraps_the_user_turn() {
        let prompt = chat_prompt("Hello");
        assert!(prompt.starts_with("<|im_start|>user\nHello"));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }
}
