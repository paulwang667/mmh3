//! Generate text with a Qwen3-MoE GGUF checkpoint using a streaming expert device.
//!
//! The decoder computes on the CPU; the device backend (CPU, Metal on macOS,
//! CUDA on Linux) supplies the routed experts through the streaming arena.
//!
//! ```
//! mmh3-moe-generate --model Qwen3-30B-A3B-Q4_K_M.gguf --prompt "Hello" --max-tokens 32
//! mmh3-moe-generate --model ... --device cpu   # force the CPU reference device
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
use mmh3_moe::{GenerateOptions, Sampler, chat_prompt, generate_text};
use std::collections::HashMap;

fn usage() -> ! {
    eprintln!(
        "usage: mmh3-moe-generate --model FILE --prompt TEXT [--max-tokens N] \
         [--slots N] [--device cpu|metal|cuda] [--temperature F] [--top-k N] [--top-p F] \
         [--seed N] [--no-chat] [--budget-gib N]"
    );
    std::process::exit(2);
}

fn args() -> HashMap<String, String> {
    let mut result = HashMap::new();
    let mut iter = std::env::args().skip(1);
    while let Some(argument) = iter.next() {
        if let Some(value) = argument.strip_prefix("--") {
            if ["no-chat"].contains(&value) {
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

    let expert_bytes = 3 * mmh3_moe::dequant::row_bytes(
        mmh3_moe::dequant::Quant::Q4K,
        config.hidden * config.expert_intermediate,
    ).unwrap();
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
    let stream = ExpertStream::new(&file, device, LruCache::new(slots), None)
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
    eprintln!("\nstats: {:?}", decoder.stream().stats);
}
