//! Parse a real Qwen3-MoE GGUF checkpoint when one is available locally.
//!
//! These tests are ignored by default because they need multi-gigabyte model files. Run them with
//! `cargo test -p mmh3-moe --test real_gguf -- --ignored` after downloading a checkpoint into
//! `models/moe/`.

use mmh3_moe::gguf::GgufFile;

fn file(name: &str, minimum_bytes: u64) -> Option<std::path::PathBuf> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/moe")
        .join(name);
    std::fs::metadata(&path)
        .ok()
        .filter(|metadata| metadata.len() >= minimum_bytes)
        .map(|_| path)
}

#[test]
#[ignore = "requires a downloaded GGUF checkpoint"]
fn parses_qwen3_30b_a3b_q4_k_m() {
    let path = file("Qwen3-30B-A3B-Q4_K_M.gguf", 18_000_000_000).expect("model not downloaded");
    let gguf = GgufFile::open(&path).expect("open the checkpoint");
    assert_eq!(gguf.number("qwen3moe.block_count"), Some(48));
    assert_eq!(gguf.number("qwen3moe.expert_count"), Some(128));
    assert_eq!(gguf.number("qwen3moe.expert_used_count"), Some(8));
    let experts: Vec<_> = gguf.tensors.values().filter(|tensor| tensor.experts() > 1).collect();
    assert_eq!(experts.len(), 48 * 3); // gate, up, down for every layer
    for tensor in &experts {
        assert_eq!(tensor.experts(), 128);
        let per_expert = tensor.expert_bytes(0).expect("one expert fits");
        assert!(per_expert.len() > 0);
    }
}

#[test]
#[ignore = "requires a downloaded GGUF checkpoint"]
fn parses_qwen35_2b_moe() {
    let path = file("Qwen35-2B-MoE-A1.3B-Q4_K_M.gguf", 1_000_000_000).expect("model not downloaded");
    let gguf = GgufFile::open(&path).expect("open the checkpoint");
    assert_eq!(gguf.number("qwen35moe.block_count"), Some(24));
    assert_eq!(gguf.number("qwen35moe.expert_count"), Some(32));
    let experts: Vec<_> = gguf.tensors.values().filter(|tensor| tensor.experts() > 1).collect();
    assert_eq!(experts.len(), 24 * 3);
}
