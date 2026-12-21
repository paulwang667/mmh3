//! Run Music or the first Plan pass on a fixed prompt. Redirect stdout to compare token IDs.
use mmh3_ace::config::{LmTextConfig, LoopConfig, read_json};
use mmh3_ace::lm::Stage;
use mmh3_ace::lm_metal::LmMetal;
use mmh3_ace::text::{build_chat_prompt_user, load_hf_tokenizer, prepare_user_prompt};
use mmh3_metal::Device;
use std::{path::Path, time::Instant};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    let value = |key: &str| args.windows(2).find(|p| p[0] == key).map(|p| p[1].as_str());
    let plan = args.iter().any(|a| a == "--plan");
    if plan && args.iter().any(|a| a == "--dspark" || a == "--dspark-light") {
        return Err("DSpark only supports the Music stage".into());
    }
    let seed = value("--seed")
        .unwrap_or(if plan { "42" } else { "43" })
        .parse::<u64>()
        .map_err(|e| e.to_string())?;
    let root = Path::new("ace-music/models/lm");
    let cfg = LmTextConfig::parse(&read_json(&root.join("config.json")).unwrap()).unwrap();
    let loops = LoopConfig::parse(&read_json(&root.join("loop/config.json")).unwrap()).unwrap();
    let tok = load_hf_tokenizer(&root.join("tokenizer.json")).unwrap();
    let user = prepare_user_prompt(
        value("--caption").unwrap_or("Solo piano, gentle flowing arpeggios"),
        "[Instrumental]",
    );
    let chat = build_chat_prompt_user(&format!("{user}\n\n# Reference\nnone\nuse_abc: false"));
    let prefix: Vec<_> = if plan {
        // Match generate_tokens_inner, including its tokenizer boundary
        // between the chat and the supplied BPM. Exclude forced-field retries.
        tok.encode(&chat)
            .into_iter()
            .chain(tok.encode("<think>\nbpm: 96\n"))
            .map(u64::from)
            .collect()
    } else {
        let prompt = format!(
            "{chat}<think>\nbpm: 96\nduration: 30\nkeyscale: C major\ntimesignature: 4\n</think>\n\n"
        );
        tok.encode(&prompt).into_iter().map(u64::from).collect()
    };
    let dev = Device::shared().unwrap();
    let bounds = cfg.music_token_range();
    let mut drafter = if args.iter().any(|a| a == "--dspark-light") {
        Some(mmh3_ace::drafter_metal::DrafterMetal::open_light(
            dev.clone(),
            &root.join("../drafter/model.safetensors"),
            &root.join("model.safetensors"),
        )?)
    } else if args.iter().any(|a| a == "--dspark") {
        Some(mmh3_ace::drafter_metal::DrafterMetal::open(
            dev.clone(),
            &root.join("../drafter/model.safetensors"),
            &root.join("model.safetensors"),
        )?)
    } else {
        None
    };
    let mut lm = LmMetal::open(
        dev,
        &root.join("model.safetensors"),
        cfg,
        &loops,
        loops.depth,
    )?;
    eprintln!("prefix={} seed={seed}", prefix.len());
    let mut cases = vec![
        ("warmup", 4, false),
        ("sample1", 64, false),
        ("sample2", 64, false),
        ("sample3", 64, false),
        ("greedy", 64, true),
    ];
    if let Some(count) = value("--tokens") {
        let count = count.parse::<usize>().map_err(|e| e.to_string())?;
        let runs = value("--runs")
            .unwrap_or("1")
            .parse::<usize>()
            .map_err(|e| e.to_string())?;
        if count == 0 || runs == 0 {
            return Err("expected positive --tokens and --runs".into());
        }
        cases.truncate(1);
        cases.extend(std::iter::repeat_n(
            ("measure", count, args.iter().any(|a| a == "--greedy")),
            runs,
        ));
    } else if args.iter().any(|arg| arg == "--long") {
        cases.push(("long", 256, false));
    }
    for (label, cap, greedy) in cases {
        let start = Instant::now();
        let ids = if let Some(d) = drafter.as_mut() {
            let (ids, stats) = mmh3_ace::engine::generate_music_speculative(
                &mut lm,
                d,
                &prefix,
                cap,
                seed,
                &mmh3_ace::generate::Sampling::defaults(Stage::Music),
                greedy,
                bounds,
            )?;
            eprintln!("{stats:?}");
            ids
        } else {
            lm.generate_stage(
                &prefix,
                cap,
                if plan { Stage::Plan } else { Stage::Music },
                seed,
                &tok,
                plan.then_some("</think>"),
                greedy,
                None,
                None,
            )?
            .0
        };
        let secs = start.elapsed().as_secs_f64();
        eprintln!(
            "{label} n={} {secs:.4}s {:.3} tok/s (includes prefill)",
            ids.len(),
            ids.len() as f64 / secs
        );
        println!("{label} {ids:?}");
    }
    Ok(())
}
