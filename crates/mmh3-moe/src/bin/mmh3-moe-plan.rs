//! Size an expert arena for Qwen3-30B-A3B on a target device.
//!
//! ```
//! mmh3-moe-plan --budget-gib 16 --context 4096 --quant q4k --layers 48
//! ```

use mmh3_moe::dequant::Quant;
use mmh3_moe::model::ModelConfig;
use mmh3_moe::planner;

fn usage() -> ! {
    eprintln!(
        "usage: mmh3-moe-plan --budget-gib N [--context TOKENS] [--quant q4k|q6k|f16|f32] \
         [--headroom-gib N] [--experts N] [--layers N]"
    );
    std::process::exit(2);
}

fn argument(name: &str) -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(argument) = args.next() {
        if argument == name {
            return args.next();
        }
    }
    None
}

fn number(name: &str, default: f64) -> f64 {
    argument(name)
        .map(|value| value.parse().unwrap_or_else(|_| panic!("{name} needs a number")))
        .unwrap_or(default)
}

fn main() {
    let gib = 1 << 30;
    let budget = (number("--budget-gib", 0.0) * gib as f64) as usize;
    if budget == 0 {
        usage();
    }
    let context = number("--context", 2048.0) as usize;
    let headroom = (number("--headroom-gib", 0.5) * gib as f64) as usize;
    let quant = match argument("--quant").as_deref().unwrap_or("q4k") {
        "q4k" => Quant::Q4K,
        "q6k" => Quant::Q6K,
        "f16" => Quant::F16,
        "f32" => Quant::F32,
        other => panic!("unknown quant {other}"),
    };
    let mut config = ModelConfig::qwen3_30b_a3b();
    if let Some(experts) = argument("--experts") {
        config.experts = experts.parse().unwrap();
    }
    if let Some(layers) = argument("--layers") {
        config.layers = layers.parse().unwrap();
    }

    let plan = planner::plan(&config, quant, budget, context, headroom);
    let footprint = mmh3_moe::Footprint::estimate(&config, quant);
    println!("{}", planner::describe(&config, quant, &plan, context));
    println!(
        "  embeddings+head {:.2} GiB | attention {:.2} GiB | routers {:.2} GiB | norms {:.2} MiB",
        footprint.embeddings as f64 / gib as f64,
        footprint.attention as f64 / gib as f64,
        footprint.routers as f64 / gib as f64,
        footprint.norms as f64 / (1 << 20) as f64,
    );
    println!(
        "  KV/token {:.1} KiB | one expert slot {:.2} MiB | headroom {:.2} GiB",
        footprint.kv_cache as f64 / 1024.0,
        footprint.slot_mib(),
        headroom as f64 / gib as f64,
    );
    println!(
        "  budget {:.2} GiB | used {:.2} GiB ({:.1}%) | free {:.2} GiB",
        budget as f64 / gib as f64,
        plan.used as f64 / gib as f64,
        plan.utilization() * 100.0,
        (budget - plan.used) as f64 / gib as f64,
    );
    if !plan.viable(config.layers) {
        println!(
            "  WARNING: {} slots across {} layers is under one slot per layer; expect synchronous reads.",
            plan.slots, config.layers
        );
    }
}
