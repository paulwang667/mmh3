//! ACE Music v1 Flash inference on the mmh3 base (Metal backend, no MLX).
//!
//! P0 scope: configuration mirroring the ACE weight package and safetensors
//! header probing through `mmh3_core`'s mmap loader. Model forward passes
//! (looped LM, DiT, ISTFT decoder) land in later phases; see
//! `ace-music/IMPLEMENTATION_PLAN.md`.

pub mod config;
pub mod cpu_ops;
pub mod decoder_cpu;
pub mod engine;
pub mod dit_cpu;
pub mod generate;
pub mod lm;
pub mod lm_cpu;
#[cfg(target_os = "macos")]
pub mod decoder_metal;
#[cfg(target_os = "macos")]
pub mod drafter_metal;
#[cfg(target_os = "macos")]
pub mod dit_metal;
#[cfg(target_os = "macos")]
pub mod lm_metal;
#[cfg(target_os = "macos")]
mod tile_cache;
#[cfg(target_os = "macos")]
pub mod pipeline;
pub mod text;
pub mod lm_weights;
pub mod probe;
pub mod quant;
pub mod weights;
