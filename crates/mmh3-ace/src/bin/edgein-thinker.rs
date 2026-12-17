//! Smoke-test CLI for the EdgeIn-Omni-2B Thinker text path.
//!
//! Example (Apple M1, 16 GB):
//!   cargo run --release -p mmh3-ace --bin edgein-thinker -- \
//!     --checkpoint models/edgein --prompt "What is the capital of France?" --max-new 32

use mmh3_ace::edgein::{chat_prompt, load_text_config, stop_ids, EdgeInThinker};
use mmh3_ace::text::load_hf_tokenizer;
use std::path::PathBuf;
use std::time::Instant;

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = PathBuf::from(
        arg(&args, "--checkpoint").unwrap_or_else(|| "models/edgein".to_owned()),
    );
    let prompt = arg(&args, "--prompt").unwrap_or_else(|| "What is the capital of France?".to_owned());
    let max_new: usize = arg(&args, "--max-new").and_then(|v| v.parse().ok()).unwrap_or(48);
    let system = arg(&args, "--system");
    let raw = args.iter().any(|a| a == "--raw");

    eprintln!("loading config/tokenizer ...");
    let cfg = load_text_config(&checkpoint.join("config.json")).expect("text config");
    let tokenizer = load_hf_tokenizer(&checkpoint.join("tokenizer.json")).expect("tokenizer");
    let mut stops = stop_ids(
        &checkpoint.join("config.json"),
        &checkpoint.join("generation_config.json"),
    );
    if args.iter().any(|a| a == "--no-stop") {
        stops.clear();
    }
    eprintln!("config: {} layers, vocab {}, stops {:?}", cfg.num_layers, cfg.vocab_size, stops);
    eprintln!("loading Thinker weights ...");
    let load_start = Instant::now();
    let mut model = EdgeInThinker::open(&checkpoint.join("model-lm-0.safetensors"), cfg)
        .expect("EdgeIn Thinker weights");
    eprintln!("weights loaded in {:.1}s", load_start.elapsed().as_secs_f64());
    model.set_block_prefill(!args.iter().any(|a| a == "--sequential-prefill"));

    let text = if raw { prompt.clone() } else { chat_prompt(&prompt, system.as_deref()) };
    let prompt_ids: Vec<u64> = tokenizer.encode(&text).into_iter().map(u64::from).collect();
    eprintln!("prompt {} chars -> {} tokens", text.chars().count(), prompt_ids.len());

    if args.iter().any(|a| a == "--prime") {
        let t = Instant::now();
        model.prime().expect("prime embed");
        eprintln!("embed primed in {:.1}s", t.elapsed().as_secs_f64());
    }
    let start = Instant::now();
    let out = model
        .generate_greedy(&prompt_ids, max_new, &stops)
        .expect("generation");
    let elapsed = start.elapsed().as_secs_f64();
    let ids: Vec<u32> = out.iter().map(|&id| id as u32).collect();
    let decoded = tokenizer.decode(&ids);
    println!("=== output ===\n{decoded}");
    eprintln!(
        "generated {} tokens in {:.1}s ({:.2} tok/s), incl. load {:.1}s",
        out.len(),
        elapsed,
        out.len() as f64 / elapsed,
        load_start.elapsed().as_secs_f64(),
    );
}
