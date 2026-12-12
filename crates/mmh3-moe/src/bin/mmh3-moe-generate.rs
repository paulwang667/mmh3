//! Generate text with a Qwen3-MoE GGUF checkpoint using a streaming expert device.
//!
//! The decoder computes on the CPU; the device backend (CPU, Metal on macOS,
//! CUDA on Linux) supplies the routed experts through the streaming arena.
//!
//! ```
//! mmh3-moe-generate --model Qwen3-30B-A3B-Q4_K_M.gguf --prompt "Hello" --max-tokens 32
//! mmh3-moe-generate --model ... --device cpu   # force the CPU reference device
//! mmh3-moe-generate --model ... --no-lookahead # disable next-layer expert prefetch
//! ```

use mmh3_core::tokenizer::Tokenizer;
use mmh3_moe::cache::LruCache;
use mmh3_moe::decoder::Decoder;
use mmh3_moe::device_factory::{DeviceBackend, DeviceConfig, ExpertDevice};
use mmh3_moe::gguf::GgufFile;
use mmh3_moe::model::ModelConfig;
use mmh3_moe::planner;
use mmh3_moe::stream::ExpertStream;
use mmh3_moe::weights::Weights;
use mmh3_moe::{GenerateOptions, RouterPredictor, Sampler, chat_prompt, generate_text};
use std::collections::HashMap;

fn usage() -> ! {
    eprintln!(
        "usage: mmh3-moe-generate --model FILE --prompt TEXT [--max-tokens N] \
         [--slots N] [--mtp PATH --draft N] [--device cpu|metal|cuda] [--temperature F] [--top-k N] [--top-p F] \
         [--readers N] [--lookahead-depth N] [--cache lru|crf --crf-halflife N] [--seed N] [--no-chat] [--no-lookahead] [--budget-gib N]"
    );
    std::process::exit(2);
}

fn args() -> HashMap<String, String> {
    let mut result = HashMap::new();
    let mut iter = std::env::args().skip(1);
    while let Some(argument) = iter.next() {
        if let Some(value) = argument.strip_prefix("--") {
            if ["no-chat", "no-lookahead", "resident", "no-resident", "full-draft-vocab", "preload-experts", "dense-gpu", "resident-mtp"].contains(&value) {
                result.insert(value.to_owned(), String::new());
            } else if let Some(next) = iter.next() {
                result.insert(value.to_owned(), next);
            }
        }
    }
    result
}

fn get(args: &HashMap<String, String>, key: &str, default: &str) -> String {
    args.get(key).cloned().unwrap_or_else(|| default.to_owned())
}

fn main() {
    let args = args();
    let model_path = args.get("model").cloned().unwrap_or_else(|| usage());
    let prompt = args.get("prompt").cloned().unwrap_or_else(|| usage());
    let max_tokens: usize = get(&args, "max-tokens", "32").parse().unwrap();
    let slots: usize = get(&args, "slots", "16").parse().unwrap();
    let temperature: f32 = get(&args, "temperature", "1.0").parse().unwrap();
    let top_k: usize = get(&args, "top-k", "20").parse().unwrap();
    let top_p: f32 = get(&args, "top-p", "0.95").parse().unwrap();
    let seed: u64 = get(&args, "seed", "0").parse().unwrap();

    eprintln!("loading GGUF header from {model_path}");
    let file = GgufFile::open(std::path::Path::new(&model_path)).unwrap_or_else(|error| panic!("{error}"));
    if file.text("general.architecture") == Some("qwen4exp") {
        run_qwen4(&args, &model_path);
        return;
    }
    let metadata: HashMap<String, u32> = file
        .metadata
        .iter()
        .filter_map(|(key, value)| value.as_u32().map(|number| (key.clone(), number)))
        .collect();
    let config = ModelConfig::qwen3_30b_a3b().from_metadata(&metadata);

    if let Some(budget) = args.get("budget-gib") {
        let gib: usize = 1 << 30;
        let budget = budget.parse::<f64>().unwrap() as usize * gib;
        let plan = planner::plan(&config, mmh3_moe::dequant::Quant::Q4K, budget, 2048, 512 << 20);
        eprintln!("{}", planner::describe(&config, mmh3_moe::dequant::Quant::Q4K, &plan, 2048));
    }

    eprintln!("loading {} non-expert tensors", file.tensors.len());
    let weights = Weights::load(&file).unwrap_or_else(|error| panic!("{error}"));
    eprintln!("loaded {} tensors", weights.len());

    let expert_bytes = expert_slot_bytes(config.hidden, config.expert_intermediate);
    let backend = match get(&args, "device", "").as_str() {
        "" => DeviceBackend::default(),
        "cpu" => DeviceBackend::Cpu,
        #[cfg(target_os = "macos")]
        "metal" => DeviceBackend::Metal,
        #[cfg(target_os = "linux")]
        "cuda" => DeviceBackend::Cuda,
        other => {
            eprintln!("unknown device '{other}' (expected cpu, metal on macOS, or cuda on Linux)");
            std::process::exit(2);
        }
    };
    let device = ExpertDevice::new(DeviceConfig {
        backend,
        slots,
        slot_bytes: expert_bytes,
    })
    .unwrap_or_else(|error| panic!("device setup failed: {error}"));
    eprintln!("using {backend:?} expert device: {slots} slots × {} KiB", expert_bytes / 1024);
    // Residual lookahead: each layer prefetches the next layer's routed experts
    // from its own router weights. Prediction hides latency, never changes output;
    // --no-lookahead falls back to purely synchronous expert reads.
    let predictor = if args.contains_key("no-lookahead") {
        eprintln!("lookahead disabled (--no-lookahead)");
        None
    } else {
        Some(RouterPredictor::from_weights(&weights, &config))
    };
    let stream = ExpertStream::new(&file, device, LruCache::new(slots), predictor)
        .unwrap_or_else(|error| panic!("{error}"));
    let mut decoder = Decoder::new(config, weights, stream);

    let tokenizer = Tokenizer::h3();
    let prompt = if args.contains_key("no-chat") {
        prompt
    } else {
        chat_prompt(&prompt)
    };
    let options = GenerateOptions {
        max_tokens,
        sampler: Sampler {
            temperature,
            top_k,
            top_p,
            seed,
        },
        prompt,
    };
    let output = generate_text(&mut decoder, &tokenizer, &options)
        .unwrap_or_else(|error| panic!("{error}"));
    print!("{output}");
    let stats = decoder.stream().stats.clone();
    eprintln!(
        "\nstats: {} expert predictions ({:.1}% accurate), {} cache hits / {} misses, \
         {} synchronous reads, {} bytes read in {:?}",
        stats.predicted,
        stats.prediction_accuracy() * 100.0,
        stats.cache_hits,
        stats.cache_misses,
        stats.synchronous_reads,
        stats.bytes_read,
        stats.read_time,
    );
}

/// Qwen4-35B-A3B path: split-GGUF streaming experts, optional Metal projections,
/// GGUF tokenizer, prefill + decode loop from `generate_qwen4`.
fn run_qwen4(args: &HashMap<String, String>, model_path: &str) {
    use mmh3_moe::gguf::GgufSet;
    use mmh3_moe::model::Qwen4Config;

    let prompt = args.get("prompt").cloned().unwrap_or_else(|| usage());
    let max_tokens: usize = get(args, "max-tokens", "32").parse().unwrap();
    // Slot count: explicit --slots wins; otherwise sized from the memory
    // budget once expert size is known (see `adaptive_slots`).
    let slots_arg: Option<usize> = args.get("slots").map(|s| s.parse().unwrap());
    let temperature: f32 = get(args, "temperature", "1.0").parse().unwrap();
    let top_k: usize = get(args, "top-k", "20").parse().unwrap();
    let top_p: f32 = get(args, "top-p", "0.95").parse().unwrap();
    let seed: u64 = get(args, "seed", "0").parse().unwrap();
    let readers: usize = get(args, "readers", "4").parse().unwrap();
    let halflife: f64 = get(args, "crf-halflife", "512").parse().unwrap();
    if let Some(depth) = args.get("lookahead-depth") {
        let d: usize = depth.parse().unwrap();
        mmh3_moe::qwen4_model::LOOKAHEAD_DEPTH.store(d, std::sync::atomic::Ordering::Relaxed);
        eprintln!("lookahead depth: {d}");
    }

    let set = std::sync::Arc::new(
        GgufSet::open_split(std::path::Path::new(model_path))
            .unwrap_or_else(|error| panic!("{error}")),
    );
    let cfg = Qwen4Config::from_gguf(&set).unwrap_or_else(|error| panic!("{error}"));
    let mut model = mmh3_moe::qwen4_model::Qwen4Model::from_gguf(&set)
        .unwrap_or_else(|error| panic!("{error}"));

    if let Some(k_text) = args.get("top-k-experts") {
        let k: usize = k_text.parse().unwrap();
        model.cfg.experts_per_token = k;
        for layer in &mut model.layers {
            layer.moe.top_k = k;
        }
        eprintln!("expert top-k override: {k} (quality trade-off knob)");
    }
    let backend = match get(args, "device", "").as_str() {
        "" => DeviceBackend::default(),
        "cpu" => DeviceBackend::Cpu,
        #[cfg(target_os = "macos")]
        "metal" => DeviceBackend::Metal,
        #[cfg(target_os = "linux")]
        "cuda" => DeviceBackend::Cuda,
        other => {
            eprintln!("unknown device '{other}' (expected cpu, metal on macOS, or cuda on Linux)");
            std::process::exit(2);
        }
    };
    // NOTE: non-expert projections stay in lazy-quantized CPU storage. On
    // this architecture a decode matvec costs ~7ms through the GPU
    // round-trip (upload + synchronize + readback per call) vs ~2-4ms for
    // the CPU dequantizing dot product; the fused GPU kernel is used where
    // it wins — routed experts (`--device metal`).

    let expert_bytes = expert_slot_bytes_for(&set, &cfg);
    let slots = slots_arg.unwrap_or_else(|| {
        let mut n = adaptive_slots(expert_bytes);
        // On CUDA the arena lives in VRAM: size it from free device memory
        // (capped at the checkpoint's expert count) so a RAM-cached file
        // streams into a mostly-resident arena without --preload-experts.
        #[cfg(target_os = "linux")]
        {
            let device_arg = get(&args, "device", "");
            if (device_arg.is_empty() || device_arg == "cuda")
                && let Ok(free) = mmh3_cuda::free_bytes()
            {
                let total_experts = cfg.experts * (cfg.layers + 1);
                let by_vram = (free * 55 / 100) / expert_bytes.max(1);
                n = by_vram.clamp(n, total_experts.max(n));
            }
        }
        n
    });
    eprintln!(
        "expert arena: {slots} slots x {} KiB = {} MiB",
        expert_bytes / 1024,
        slots * expert_bytes / (1 << 20)
    );
    // GPU-resident decode is opt-in (`--resident`). Prefill always runs on
    // the CPU-stored `model`; a separate `gpu_model` clone is uploaded for
    // decode only. Q8_0 matrices stay quantized on device (GpuQuant), so
    // the extra copy costs ~2.6 GiB rather than a 4.3 GiB f32 upload, and
    // the CPU math path never pays per-matmul GPU readbacks.
    // One expert device for the whole run. When --resident is set, dense
    // weights are uploaded into the SAME Metal context as the expert kernels,
    // avoiding cross-context copies on every layer.
    let expert_device = device_for(&args, slots, expert_bytes);
    // Hybrid dense path (Linux/CUDA): upload dense matrices once; the CPU
    // forward then dispatches each matmul to the GPU with per-call copies.
    #[cfg(target_os = "linux")]
    if args.contains_key("dense-gpu") && !args.contains_key("resident") && matches!(expert_device, ExpertDevice::Cuda(_)) {
        let started = std::time::Instant::now();
        model.to_cuda().unwrap_or_else(|error| panic!("dense CUDA upload failed: {error}"));
        eprintln!("dense weights uploaded to CUDA in {:?}", started.elapsed());
    }
    // Declared unconditionally so the (non-resident) call sites below type
    // check on Linux too, where --resident does not exist.
    let mut gpu_model_holder: Option<mmh3_moe::qwen4_model::Qwen4Model> = None;
    #[cfg(target_os = "macos")]
    let resident_holder: Option<mmh3_metal::Device> = if args.contains_key("resident") {
        let dev = expert_device.metal_device().expect("Metal expert device");
        let gpu = model.to_gpu_clone(&dev).expect("upload model to GPU");
        gpu_model_holder = Some(gpu);
        eprintln!("GPU-resident decode enabled (shared Metal context)");
        Some(dev)
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let resident_device: ResidentDeviceRef<'_> = resident_holder.as_ref();
    #[cfg(not(target_os = "macos"))]
    let resident_device: ResidentDeviceRef<'_> = None;
    // Residual lookahead: predict each layer's experts from the previous
    // layer's MoE input while that layer computes. Hides read latency,
    // never changes output; --no-lookahead falls back to synchronous reads.
    let make_predictor = || {
        if args.contains_key("no-lookahead") {
            None
        } else {
            Some(mmh3_moe::qwen4_predictor(&model))
        }
    };
    if args.contains_key("no-lookahead") {
        eprintln!("lookahead disabled (--no-lookahead)");
    }
    let tokenizer = mmh3_moe::tokenizer_from_gguf(&set).unwrap_or_else(|error| panic!("{error}"));
    let prompt = if args.contains_key("no-chat") {
        prompt
    } else {
        chat_prompt(&prompt)
    };
    let options = GenerateOptions {
        max_tokens,
        sampler: Sampler {
            temperature,
            top_k,
            top_p,
            seed,
        },
        prompt,
    };
    // Optional MTP draft head (standalone Unsloth mtp-*.gguf): drafts
    // `depth` tokens per round for exact greedy verification.
    let mut mtp_file: Option<mmh3_moe::gguf::GgufFile> = None;
    let mut mtp_set_holder: Option<mmh3_moe::gguf::GgufSet> = None;
    let mut mtp_draft: Option<mmh3_moe::qwen4_model::MtpDraft<'_, LruCache, ExpertDevice>> = None;
    let draft_depth: usize = match args.get("draft") {
        Some(text) => text.parse().unwrap(),
        None => 2,
    };
    if let Some(mtp_path) = args.get("mtp") {
        mtp_file = Some(
            mmh3_moe::gguf::GgufFile::open(std::path::Path::new(mtp_path))
                .unwrap_or_else(|error| panic!("{error}")),
        );
        mtp_set_holder = Some(
            mmh3_moe::gguf::GgufSet::open(std::path::Path::new(mtp_path))
                .unwrap_or_else(|error| panic!("{error}")),
        );
        let backend = match get(&args, "device", "").as_str() {
            "" => DeviceBackend::default(),
            "cpu" => DeviceBackend::Cpu,
            #[cfg(target_os = "macos")]
            "metal" => DeviceBackend::Metal,
            #[cfg(target_os = "linux")]
            "cuda" => DeviceBackend::Cuda,
            other => {
                eprintln!("unknown device '{other}'");
                std::process::exit(2);
            }
        };
        // Slot sized for the larger Q8_0 expert layout (covers Q4_K too).
        let mtp_slot_bytes = 3 * mmh3_moe::dequant::row_bytes(
            mmh3_moe::dequant::Quant::Q8_0,
            cfg.hidden * cfg.expert_intermediate,
        ).unwrap();
        let mtp_device = ExpertDevice::new(DeviceConfig {
            backend,
            slots: 32,
            slot_bytes: mtp_slot_bytes,
        })
        .unwrap_or_else(|error| panic!("MTP device setup failed: {error}"));
        let mtp_stream = ExpertStream::from_block(
            mtp_file.as_ref().expect("just opened"),
            40,
            mtp_device,
            LruCache::new(32),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let mtp_experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(mtp_stream, &cfg);
        mtp_draft = Some(
            mmh3_moe::qwen4_model::MtpDraft::from_gguf(
                mtp_set_holder.as_ref().expect("just opened"),
                &cfg,
                40,
                mtp_experts,
            )
            .unwrap_or_else(|error| panic!("{error}")),
        );
        if let Some(draft) = mtp_draft.as_mut() {
            if args.contains_key("top-k-experts") {
                draft.set_top_k(model.cfg.experts_per_token);
            }
            if !args.contains_key("full-draft-vocab") {
                match mmh3_moe::draft_vocab_ids(&set, 48000) {
                    Ok(ids) => {
                        draft.attach_draft_vocab(&model.head, &ids)
                            .unwrap_or_else(|error| panic!("{error}"));
                        eprintln!("draft vocab restricted to {} tokens", ids.len());
                    }
                    Err(error) => eprintln!("draft vocab unavailable, using full lm_head: {error}"),
                }
            }
        }
        eprintln!("MTP draft enabled (depth {draft_depth})");
    }
    match get(args, "cache", "crf").as_str() {
        "crf" => generate_with_cache(
            &set, expert_device, mmh3_moe::cache::CrfCache::with_params(slots, slots / 4, halflife),
            make_predictor(), &model, gpu_model_holder.as_ref(), &cfg, &tokenizer, &options,
            mtp_draft.as_mut(), draft_depth, resident_device, readers, args.contains_key("preload-experts"), args.contains_key("resident"), args.contains_key("resident-mtp"),
        ),
        "lru" => generate_with_cache(
            &set, expert_device, LruCache::new(slots),
            make_predictor(), &model, gpu_model_holder.as_ref(), &cfg, &tokenizer, &options,
            mtp_draft.as_mut(), draft_depth, resident_device, readers, args.contains_key("preload-experts"), args.contains_key("resident"), args.contains_key("resident-mtp"),
        ),
        other => {
            eprintln!("unknown cache '{other}' (expected crf or lru)");
            std::process::exit(2);
        }
    }
}

/// Total physical memory, for sizing the expert arena.
fn total_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut u64,
                oldlenp: *mut usize,
                newp: *const std::ffi::c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            sysctlbyname(c"hw.memsize".as_ptr(), &mut value, &mut len, std::ptr::null(), 0)
        };
        if rc == 0 && value > 0 {
            return Some(value);
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb: u64 = rest
                        .split_whitespace()
                        .next()
                        .and_then(|text| text.parse().ok())
                        .unwrap_or(0);
                    if kb > 0 {
                        return Some(kb * 1024);
                    }
                }
            }
        }
    }
    None
}

/// Slot count from a memory budget: ~1/6 of RAM for the expert arena
/// (weights stay lazy-quantized; the KV cache and OS need the rest),
/// clamped to [32, 512]. One decode token touches ~320 experts
/// (40 layers x top-8), so arena size trades RAM directly for avoided
/// disk reads and pipeline stalls.
/// Bytes one arena slot must hold: gate+up+down for one expert, sized for
/// the largest supported expert quant. Mixed-quant files (e.g. Unsloth UD)
/// store Q4_K/Q5_K/Q6_K experts in different layers and matrices, so a
/// Q4_K-only estimate would reject valid experts at upload time.
fn expert_slot_bytes(hidden: usize, intermediate: usize) -> usize {
    use mmh3_moe::dequant::{Quant, row_bytes};
    let values = hidden * intermediate;
    let per_matrix = [Quant::Q4K, Quant::Q5K, Quant::Q6K, Quant::Q8_0]
        .iter()
        .filter_map(|&q| row_bytes(q, values))
        .max()
        .expect("Q4K always fits");
    3 * per_matrix
}

/// Exact slot size from the checkpoint: the largest gate+up+down expert
/// slice over all blocks (mixed-quant files vary per layer/matrix).
/// Falls back to the quant-bound estimate when tensors are unavailable.
fn expert_slot_bytes_for(
    set: &mmh3_moe::gguf::GgufSet,
    cfg: &mmh3_moe::model::Qwen4Config,
) -> usize {
    let blocks = set.number("qwen4exp.block_count").unwrap_or(cfg.layers as u32) as usize;
    let mut max_expert = 0usize;
    for layer in 0..blocks {
        let mut total = 0usize;
        for suffix in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            if let Some(info) = set.tensor(&format!("blk.{layer}.{suffix}.weight")) {
                if let Ok(range) = info.expert_bytes(0) {
                    total += range.len();
                }
            }
        }
        max_expert = max_expert.max(total);
    }
    if max_expert > 0 {
        max_expert
    } else {
        expert_slot_bytes(cfg.hidden, cfg.expert_intermediate)
    }
}

fn adaptive_slots(expert_bytes: usize) -> usize {
    match total_memory_bytes() {
        Some(total) => (((total / 6) / expert_bytes as u64).clamp(32, 512)) as usize,
        None => 32,
    }
}

fn device_for(
    args: &HashMap<String, String>,
    slots: usize,
    slot_bytes: usize,
) -> ExpertDevice {
    let backend = match get(args, "device", "").as_str() {
        "" => DeviceBackend::default(),
        "cpu" => DeviceBackend::Cpu,
        #[cfg(target_os = "macos")]
        "metal" => DeviceBackend::Metal,
        #[cfg(target_os = "linux")]
        "cuda" => DeviceBackend::Cuda,
        other => {
            eprintln!("unknown device '{other}' (expected cpu, metal on macOS, or cuda on Linux)");
            std::process::exit(2);
        }
    };
    ExpertDevice::new(DeviceConfig {
        backend,
        slots,
        slot_bytes,
    })
    .unwrap_or_else(|error| panic!("device setup failed: {error}"))
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
#[cfg(target_os = "macos")]
type ResidentDeviceRef<'a> = Option<&'a mmh3_metal::Device>;
#[cfg(not(target_os = "macos"))]
type ResidentDeviceRef<'a> = Option<()>;

fn generate_with_cache<C: mmh3_moe::cache::CachePolicy>(
    set: &std::sync::Arc<mmh3_moe::gguf::GgufSet>,
    device: ExpertDevice,
    cache: C,
    predictor: Option<mmh3_moe::RouterPredictor>,
    model: &mmh3_moe::qwen4_model::Qwen4Model,
    _gpu_model: Option<&mmh3_moe::qwen4_model::Qwen4Model>,
    cfg: &mmh3_moe::model::Qwen4Config,
    tokenizer: &Tokenizer,
    options: &GenerateOptions,
    mtp: Option<&mut mmh3_moe::qwen4_model::MtpDraft<'_, LruCache, ExpertDevice>>,
    draft_depth: usize,
    resident_device: ResidentDeviceRef<'_>,
    readers: usize,
    preload: bool,
    _cuda_resident: bool,
    resident_mtp: bool,
) {
    let mut stream = ExpertStream::from_split(set, device, cache, predictor)
        .unwrap_or_else(|error| panic!("{error}"));
    // Background reader threads: expert disk reads for prefetches overlap
    // with compute instead of serializing on the generation thread.
    stream.enable_async_reader(set.clone(), readers);
    let mut experts = mmh3_moe::qwen4_model::Qwen4ExpertStream::new(stream, cfg);
    if preload || resident_mtp {
        let started = std::time::Instant::now();
        let n = experts.stream_mut().preload_all()
            .unwrap_or_else(|error| panic!("expert preload failed: {error}"));
        eprintln!("preloaded {n} experts resident in {:?}", started.elapsed());
    }
    #[cfg(target_os = "linux")]
    if _cuda_resident {
        let res = mmh3_moe::cuda_resident::CudaResModel::from_model(model, Some(&**set))
            .unwrap_or_else(|error| panic!("CUDA resident upload failed: {error}"));
        let output = if resident_mtp {
            mmh3_moe::cuda_resident::generate_mtp(model, &res, experts, tokenizer, options, true, draft_depth)
        } else {
            mmh3_moe::cuda_resident::generate(model, &res, experts, tokenizer, options, preload)
        }
            .unwrap_or_else(|error| panic!("{error}"));
        print!("{output}");
        return;
    }
    #[cfg(target_os = "macos")]
    let output = if let Some(dev) = resident_device {
        mmh3_moe::generate_qwen4_resident(
            model,
            _gpu_model.expect("a GPU model is uploaded with --resident"),
            &mut experts, dev, tokenizer, options,
        )
    } else {
        mmh3_moe::generate_qwen4_speculative(model, &mut experts, mtp, draft_depth, tokenizer, options)
    };
    #[cfg(not(target_os = "macos"))]
    let output = mmh3_moe::generate_qwen4_speculative(model, &mut experts, mtp, draft_depth, tokenizer, options);
    let output = output.unwrap_or_else(|error| panic!("{error}"));
    print!("{output}");
    let stats = experts.stream_mut().stats.clone();
    eprintln!(
        "\nstats: {} expert predictions ({:.1}% accurate), {} cache hits / {} misses, \
         {} synchronous reads, {} bytes read in {:?}",
        stats.predicted,
        stats.prediction_accuracy() * 100.0,
        stats.cache_hits,
        stats.cache_misses,
        stats.synchronous_reads,
        stats.bytes_read,
        stats.read_time,
    );
}
