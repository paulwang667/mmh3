//! Weight-streaming inference for sparse Mixture-of-Experts language models.
//!
//! `mmh3_core::streaming` streams units whose content is fixed: a layer's weights are read from a
//! checkpoint once and reused every time the layer runs. An MoE layer is different. Only a few of
//! its experts — for Qwen3-30B-A3B, eight of 128 — are active for a token, and which ones is known
//! only after the router has seen that token's hidden state.
//!
//! This crate keeps the parts of that machinery that still apply — direct file reads, overlapping
//! I/O with compute, bounded device memory — and replaces the fixed layer unit with an
//! [`expert::ExpertSlot`]: a slot whose contents can change and whose payload is one expert's
//! weights. A [`cache::CachePolicy`] decides which experts stay resident; a
//! [`predict::RouterPredictor`] supplies the next layer's likely experts early enough for the
//! [`stream::ExpertStream`] to overlap their reads with the current layer's compute.
//!
//! The design is backend-independent. A backend supplies [`device::Device`] to turn a staged
//! expert into device tensors; the CPU implementation is a correctness reference.

pub mod cache;
pub mod decoder;
pub mod dequant;
pub mod sample;
pub mod device;
pub mod expert;
pub mod generate;
pub mod gguf;
pub mod model;
pub mod planner;
pub mod predict;
pub mod qwen4;
pub mod qwen4_attn;
pub mod qwen4_generate;
pub mod qwen4_model;
#[cfg(target_os = "linux")]
pub mod cuda_device;
#[cfg(target_os = "linux")]
pub mod cuda_resident;
pub mod device_factory;
pub mod stream;
pub mod weights;

#[cfg(target_os = "macos")]
pub mod metal_device;

pub use cache::{CachePolicy, Decision, LruCache, PredictiveCache};
pub use decoder::{DecodeError, Decoder, RefDecoder, RefStream};
pub use generate::{GenerateOptions, chat_prompt, generate as generate_text};
pub use qwen4_generate::{draft_vocab_ids, generate_qwen4, generate_qwen4_speculative, qwen4_predictor, tokenizer_from_gguf};
#[cfg(target_os = "macos")]
pub use qwen4_generate::generate_qwen4_resident;
pub use sample::Sampler;
pub use expert::{ExpertId, ExpertSlot, ExpertWeights};
pub use model::{ModelConfig, Routing};
pub use planner::{Footprint, Plan, plan as plan_memory};
pub use predict::{PrevLayerPredictor, RouterPredictor};
pub use stream::{ExpertStream, PrefetchRequest, StreamStats};
pub use weights::Weights;
pub use device_factory::{DeviceBackend, DeviceConfig, ExpertDevice};

#[cfg(target_os = "macos")]
pub use metal_device::MetalDevice;
#[cfg(target_os = "linux")]
pub use cuda_device::CudaDevice;
