//! Mirrors of the ACE Music v1 Flash weight-package JSON configs.
//!
//! Field values were probed from the downloaded package (2026-12-14):
//! `lm/config.json`, `lm/loop/config.json`, `dit/config.json`,
//! `decoder/config.json`, `drafter/config.json`. Parsers read the same
//! files through `mmh3_core::json` (no serde dependency in the workspace).

use mmh3_core::json::Value;

fn field<'a>(value: &'a Value, key: &str) -> Result<&'a Value, String> {
    value
        .get(key)
        .ok_or_else(|| format!("missing config field {key}"))
}

fn u64_field(value: &Value, key: &str) -> Result<u64, String> {
    field(value, key)?
        .as_u64()
        .ok_or_else(|| format!("config field {key} is not an unsigned integer"))
}

fn f64_field(value: &Value, key: &str) -> Result<f64, String> {
    field(value, key)?
        .as_f64()
        .ok_or_else(|| format!("config field {key} is not a number"))
}

fn str_field<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    field(value, key)?
        .as_str()
        .ok_or_else(|| format!("config field {key} is not a string"))
}

fn u64_array(value: &Value, key: &str) -> Result<Vec<u64>, String> {
    let items = field(value, key)?
        .as_array()
        .ok_or_else(|| format!("config field {key} is not an array"))?;
    items
        .iter()
        .map(|item| item.as_u64().ok_or_else(|| format!("config field {key} has a non-integer entry")))
        .collect()
}

fn str_array(value: &Value, key: &str) -> Result<Vec<String>, String> {
    let items = field(value, key)?
        .as_array()
        .ok_or_else(|| format!("config field {key} is not an array"))?;
    items
        .iter()
        .map(|item| {
            item.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("config field {key} has a non-string entry"))
        })
        .collect()
}

/// Text tower of `lm/config.json` (`text_config`): Qwen3.5-style hybrid
/// 24-layer stack with 3 gated-linear layers per 1 full-attention layer.
#[derive(Clone, Debug)]
pub struct LmTextConfig {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub layer_types: Vec<String>,
    pub full_attention_interval: u64,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub intermediate_size: usize,
    pub tie_word_embeddings: bool,
    pub eos_token_id: u64,
}

impl LmTextConfig {
    pub fn parse(config_json: &Value) -> Result<Self, String> {
        let text = config_json
            .get("text_config")
            .ok_or("lm config has no text_config")?;
        Ok(Self {
            hidden_size: u64_field(text, "hidden_size")? as usize,
            vocab_size: u64_field(text, "vocab_size")? as usize,
            num_layers: u64_field(text, "num_hidden_layers")? as usize,
            layer_types: str_array(text, "layer_types")?,
            full_attention_interval: u64_field(text, "full_attention_interval")?,
            head_dim: u64_field(text, "head_dim")? as usize,
            num_attention_heads: u64_field(text, "num_attention_heads")? as usize,
            num_key_value_heads: u64_field(text, "num_key_value_heads")? as usize,
            linear_num_key_heads: u64_field(text, "linear_num_key_heads")? as usize,
            linear_num_value_heads: u64_field(text, "linear_num_value_heads")? as usize,
            linear_key_head_dim: u64_field(text, "linear_key_head_dim")? as usize,
            linear_value_head_dim: u64_field(text, "linear_value_head_dim")? as usize,
            linear_conv_kernel_dim: u64_field(text, "linear_conv_kernel_dim")? as usize,
            intermediate_size: u64_field(text, "intermediate_size")? as usize,
            tie_word_embeddings: field(text, "tie_word_embeddings")?
                .as_bool()
                .ok_or("config field tie_word_embeddings is not a bool")?,
            eos_token_id: u64_field(text, "eos_token_id")?,
        })
    }

    /// Music tokens `<|0|>` .. `<|32767|>` occupy the added-token range
    /// starting at the first music id (probed: 248077, mask_token_id).
    pub fn music_token_range(&self) -> (u64, u64) {
        // vocab 280845 = BPE 248044 + added 32801; music ids end at vocab-1.
        let last = self.vocab_size as u64 - 1;
        (last - 32767, last)
    }
}

/// `lm/loop/config.json`: prelude/recurrent/coda layer counts, recurrence
/// depth, and the orthogonal input-injection mechanism (`orthoinj`).
#[derive(Clone, Debug)]
pub struct LoopConfig {
    pub layout: [usize; 3],
    pub depth: usize,
    pub injection: String,
    pub ortho_eps: f64,
}

impl LoopConfig {
    pub fn parse(config_json: &Value) -> Result<Self, String> {
        let layout = u64_array(config_json, "layout")?;
        if layout.len() != 3 {
            return Err(format!("loop layout must have 3 entries, got {}", layout.len()));
        }
        Ok(Self {
            layout: [layout[0] as usize, layout[1] as usize, layout[2] as usize],
            depth: u64_field(config_json, "depth")? as usize,
            injection: str_field(config_json, "injection")?.to_owned(),
            ortho_eps: f64_field(config_json, "ortho_eps")?,
        })
    }
}

/// `dit/config.json` sampler block (flow-matching defaults).
#[derive(Clone, Debug)]
pub struct DitSamplerConfig {
    pub num_steps: usize,
    pub cfg_scale: f64,
    pub guidance_mode: String,
    pub shift: f64,
    pub apg_momentum: f64,
    pub apg_eta: f64,
    pub apg_norm_threshold: f64,
}

#[derive(Clone, Debug)]
pub struct DitConfig {
    pub patch_size: usize,
    pub tower_hidden_size: usize,
    pub tower_layers: usize,
    pub tower_intermediate_size: usize,
    pub tower_num_attention_heads: usize,
    pub tower_num_key_value_heads: usize,
    pub tower_head_dim: usize,
    pub tower_linear_num_key_heads: usize,
    pub tower_linear_num_value_heads: usize,
    pub tower_linear_key_head_dim: usize,
    pub tower_linear_value_head_dim: usize,
    pub tower_linear_conv_kernel_dim: usize,
    pub text_hidden_size: usize,
    pub text_vocab_size: usize,
    pub text_layer_types: Vec<String>,
    pub text_num_attention_heads: usize,
    pub text_num_key_value_heads: usize,
    pub text_head_dim: usize,
    pub text_linear_num_key_heads: usize,
    pub text_linear_num_value_heads: usize,
    pub text_linear_key_head_dim: usize,
    pub text_linear_value_head_dim: usize,
    pub text_linear_conv_kernel_dim: usize,
    pub sampler: DitSamplerConfig,
}

impl DitConfig {
    pub fn parse(config_json: &Value) -> Result<Self, String> {
        let tower = field(config_json, "tower")?;
        let text = field(config_json, "text_tower")?;
        let sampler = field(config_json, "sampler")?;
        Ok(Self {
            patch_size: u64_field(config_json, "patch_size")? as usize,
            tower_hidden_size: u64_field(tower, "hidden_size")? as usize,
            tower_layers: u64_field(tower, "num_hidden_layers")? as usize,
            tower_intermediate_size: u64_field(tower, "intermediate_size")? as usize,
            tower_num_attention_heads: u64_field(tower, "num_attention_heads")? as usize,
            tower_num_key_value_heads: u64_field(tower, "num_key_value_heads")? as usize,
            tower_head_dim: u64_field(tower, "head_dim")? as usize,
            tower_linear_num_key_heads: u64_field(tower, "linear_num_key_heads")? as usize,
            tower_linear_num_value_heads: u64_field(tower, "linear_num_value_heads")? as usize,
            tower_linear_key_head_dim: u64_field(tower, "linear_key_head_dim")? as usize,
            tower_linear_value_head_dim: u64_field(tower, "linear_value_head_dim")? as usize,
            tower_linear_conv_kernel_dim: u64_field(tower, "linear_conv_kernel_dim")? as usize,
            text_hidden_size: u64_field(text, "hidden_size")? as usize,
            text_vocab_size: u64_field(text, "vocab_size")? as usize,
            text_layer_types: str_array(text, "layer_types")?,
            text_num_attention_heads: u64_field(text, "num_attention_heads")? as usize,
            text_num_key_value_heads: u64_field(text, "num_key_value_heads")? as usize,
            text_head_dim: u64_field(text, "head_dim")? as usize,
            text_linear_num_key_heads: u64_field(text, "linear_num_key_heads")? as usize,
            text_linear_num_value_heads: u64_field(text, "linear_num_value_heads")? as usize,
            text_linear_key_head_dim: u64_field(text, "linear_key_head_dim")? as usize,
            text_linear_value_head_dim: u64_field(text, "linear_value_head_dim")? as usize,
            text_linear_conv_kernel_dim: u64_field(text, "linear_conv_kernel_dim")? as usize,
            sampler: DitSamplerConfig {
                num_steps: u64_field(sampler, "num_steps")? as usize,
                cfg_scale: f64_field(sampler, "cfg_scale")?,
                guidance_mode: str_field(sampler, "guidance_mode")?.to_owned(),
                shift: f64_field(sampler, "shift")?,
                apg_momentum: f64_field(sampler, "apg_momentum")?,
                apg_eta: f64_field(sampler, "apg_eta")?,
                apg_norm_threshold: f64_field(sampler, "apg_norm_threshold")?,
            },
        })
    }
}

/// `decoder/config.json`: conv decoder + ISTFT front-end constants.
#[derive(Clone, Debug)]
pub struct DecoderConfig {
    pub width: usize,
    pub latent_channels: usize,
    pub fft_size: usize,
    pub hop_size: usize,
    pub samples_per_latent: usize,
    pub chunk_frames: usize,
    pub chunk_overlap: usize,
}

impl DecoderConfig {
    pub fn parse(config_json: &Value) -> Result<Self, String> {
        Ok(Self {
            width: u64_field(config_json, "width")? as usize,
            latent_channels: u64_field(config_json, "latent_channels")? as usize,
            fft_size: u64_field(config_json, "fft_size")? as usize,
            hop_size: u64_field(config_json, "hop_size")? as usize,
            samples_per_latent: u64_field(config_json, "samples_per_latent")? as usize,
            chunk_frames: u64_field(config_json, "chunk_frames")? as usize,
            chunk_overlap: u64_field(config_json, "chunk_overlap")? as usize,
        })
    }
}

/// `drafter/config.json`: DSpark draft model tapping LM hidden states at
/// `target_layer_ids_by_depth[depth]` (logical layer indices, i.e. in the
/// 32-layer unrolled space at the default depth 2).
#[derive(Clone, Debug)]
pub struct DrafterConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub block_size: usize,
    pub vocab_size: usize,
    pub target_layer_ids_by_depth: Vec<(usize, Vec<usize>)>,
}

impl DrafterConfig {
    pub fn parse(config_json: &Value) -> Result<Self, String> {
        let by_depth = field(config_json, "target_layer_ids_by_depth")?
            .as_object()
            .ok_or("config field target_layer_ids_by_depth is not an object")?;
        let mut taps = Vec::with_capacity(by_depth.len());
        for (depth, ids) in by_depth {
            let depth: usize = depth
                .parse()
                .map_err(|_| format!("bad depth key {depth}"))?;
            let ids = ids
                .as_array()
                .ok_or("layer ids are not an array")?
                .iter()
                .map(|id| {
                    id.as_u64()
                        .map(|v| v as usize)
                        .ok_or("layer id is not an integer")
                })
                .collect::<Result<Vec<_>, _>>()?;
            taps.push((depth, ids));
        }
        taps.sort_by_key(|(depth, _)| *depth);
        Ok(Self {
            hidden_size: u64_field(config_json, "hidden_size")? as usize,
            num_layers: u64_field(config_json, "num_hidden_layers")? as usize,
            block_size: u64_field(config_json, "block_size")? as usize,
            vocab_size: u64_field(config_json, "vocab_size")? as usize,
            target_layer_ids_by_depth: taps,
        })
    }

    pub fn taps_for_depth(&self, depth: usize) -> Option<&[usize]> {
        self.target_layer_ids_by_depth
            .iter()
            .find(|(d, _)| *d == depth)
            .map(|(_, ids)| ids.as_slice())
    }
}

/// Loads and parses a JSON config file from the weight package.
pub fn read_json(path: &std::path::Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path:?}: {e}"))?;
    mmh3_core::json::parse(&text).map_err(|e| format!("{path:?}: {e}"))
}
