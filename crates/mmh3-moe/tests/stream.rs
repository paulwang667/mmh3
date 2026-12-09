//! End-to-end test of the expert-streaming pipeline on a small synthetic GGUF.
//!
//! The file has two layers and four experts per layer, with Q4_K expert tensors and F16
//! non-expert tensors. We check that prediction, cache hits, misses and synchronous fallbacks all
//! produce the right expert in the right slot.

use mmh3_moe::cache::LruCache;
use mmh3_moe::device::{CpuDevice, Device};
use mmh3_moe::expert::ExpertId;
use mmh3_moe::gguf::{bytes_for, GgufFile, GgmlType};
use mmh3_moe::model::Routing;
use mmh3_moe::stream::ExpertStream;
use std::io::Write;

const EXPERT_VALUES: u64 = 256; // one Q4_K block per matrix
const Q4_BYTES: usize = 144;

fn build_gguf(path: &std::path::Path, layers: usize, experts: usize) {
    let mut header = Vec::new();
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    // Metadata: block count, expert count, alignment.
    let metadata: &[(&str, u32)] = &[
        ("qwen3.block_count", layers as u32),
        ("qwen3.expert_count", experts as u32),
        ("general.alignment", 32),
    ];
    let mut names = Vec::new();
    for layer in 0..layers {
        for suffix in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            names.push(format!("blk.{layer}.{suffix}.weight"));
        }
    }
    header.extend_from_slice(&(names.len() as u64).to_le_bytes()); // tensor count
    header.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (name, value) in metadata {
        header.extend_from_slice(&(name.len() as u64).to_le_bytes());
        header.extend_from_slice(name.as_bytes());
        header.extend_from_slice(&4u32.to_le_bytes()); // U32
        header.extend_from_slice(&value.to_le_bytes());
    }

    let mut offset = 0u64;
    for name in &names {
        header.extend_from_slice(&(name.len() as u64).to_le_bytes());
        header.extend_from_slice(name.as_bytes());
        let shape = [EXPERT_VALUES, 1, experts as u64];
        header.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for dimension in shape {
            header.extend_from_slice(&dimension.to_le_bytes());
        }
        header.extend_from_slice(&(GgmlType::Q4K as u32).to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
        offset += bytes_for(GgmlType::Q4K, EXPERT_VALUES * experts as u64).unwrap() as u64;
    }
    while header.len() % 32 != 0 {
        header.push(0);
    }
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&header).unwrap();
    // Write one Q4_K block per expert per matrix. Each block encodes a unique constant via its
    // 4-bit scale so that we can identify the expert from the bytes later.
    for _layer in 0..layers {
        for _matrix in 0..3 {
            for expert in 0..experts {
                let mut block = vec![0u8; Q4_BYTES];
                block[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1
                block[4] = (expert + 1) as u8; // scale
                file.write_all(&block).unwrap();
            }
        }
    }
}

#[test]
fn streams_the_experts_the_router_asks_for() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny-qwen3.gguf");
    build_gguf(&path, 2, 4);

    let file = GgufFile::open(&path).unwrap();
    let slot_bytes = 3 * Q4_BYTES;
    let device = CpuDevice::new(4, slot_bytes);
    let cache = LruCache::new(4);
    let mut stream = ExpertStream::new(&file, device, cache, None).unwrap();

    // Layer 0 picks experts 0, 2. Both should be read from disk.
    let routing = Routing::new(vec![0, 2], vec![0.6, 0.4]).unwrap();
    let slots = stream.enter(0, &routing).unwrap();
    assert_eq!(slots.len(), 2);
    let first = stream.device().weights(slots[0]).unwrap();
    let second = stream.device().weights(slots[1]).unwrap();
    assert_eq!(first.id, ExpertId::new(0, 0));
    assert_eq!(second.id, ExpertId::new(0, 2));
    assert_eq!(stream.stats.cache_misses, 2);
    assert_eq!(stream.stats.synchronous_reads, 2);

    // Layer 1 picks the same expert indices. A different layer is a different cache key, so
    // these are misses too, but a second call with the same routing hits the cache.
    let routing = Routing::new(vec![1, 3], vec![0.5, 0.5]).unwrap();
    let slots = stream.enter(1, &routing).unwrap();
    assert_eq!(stream.device().weights(slots[0]).unwrap().id, ExpertId::new(1, 1));
    let slots_again = stream.enter(1, &routing).unwrap();
    assert_eq!(stream.stats.cache_hits, 2);
    assert_eq!(slots_again.len(), 2);
    assert_eq!(stream.stats.synchronous_reads, 4);
}

#[test]
fn a_wrong_prediction_falls_back_to_a_synchronous_read() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny-qwen3-pred.gguf");
    build_gguf(&path, 2, 4);
    let file = GgufFile::open(&path).unwrap();
    let device = CpuDevice::new(4, 3 * Q4_BYTES);
    let cache = LruCache::new(4);
    let mut stream = ExpertStream::new(&file, device, cache, None).unwrap();

    // Stage expert 0, then actually use expert 3: the real routing wins.
    let predicted = vec![ExpertId::new(0, 0)];
    stream.prefetch(&predicted).unwrap();
    let routing = Routing::new(vec![3], vec![1.0]).unwrap();
    let slots = stream.enter(0, &routing).unwrap();
    assert_eq!(stream.device().weights(slots[0]).unwrap().id, ExpertId::new(0, 3));
    assert_eq!(stream.stats.synchronous_reads, 1);
}
