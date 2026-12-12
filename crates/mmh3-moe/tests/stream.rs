//! End-to-end test of the expert-streaming pipeline on a small synthetic GGUF.
//!
//! The file has two layers and four experts per layer, with Q4_K expert tensors and F16
//! non-expert tensors. We check that prediction, cache hits, misses and synchronous fallbacks all
//! produce the right expert in the right slot.

use mmh3_moe::cache::LruCache;
use mmh3_moe::device::{CpuDevice, Device};
use mmh3_moe::expert::ExpertId;
use mmh3_moe::gguf::{GgufSet, bytes_for, GgufFile, GgmlType};
use mmh3_moe::model::Routing;
use mmh3_moe::predict::RouterPredictor;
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
fn a_correct_prediction_hides_the_read_behind_prefetch() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny-qwen3-pred-hit.gguf");
    build_gguf(&path, 2, 4);
    let file = GgufFile::open(&path).unwrap();
    let device = CpuDevice::new(4, 3 * Q4_BYTES);
    let cache = LruCache::new(4);
    // Layer 1's router: expert 0 responds to the first hidden dimension, expert 2 to the
    // second with half the weight, so the top-2 for a state of [1, 0] is [0, 2].
    let router = vec![5.0, 5.0, 1.0, -1.0, 2.0, -2.0, -5.0, 5.0];
    let predictor = RouterPredictor::new(
        vec![vec![], router],
        vec![vec![], vec![1.0, 1.0]],
        4,
        2,
    );
    let mut stream = ExpertStream::new(&file, device, cache, Some(predictor)).unwrap();

    // The predictor stages layer 1's top-2 experts before the layer runs. The read happens
    // here, off the critical path — `bytes_read` proves the disk was touched.
    let ids = stream.predict(1, &[1.0, 0.0], 2);
    assert_eq!(ids, vec![ExpertId::new(1, 0), ExpertId::new(1, 2)]);
    assert_eq!(stream.stats.predicted, 2);
    stream.prefetch(&ids).unwrap();
    assert_eq!(stream.stats.synchronous_reads, 0);
    assert!(stream.stats.bytes_read > 0, "prefetch should read the experts from disk");

    // The real routing agrees with the prediction: nothing is read synchronously. The prefetch
    // reserved the cache entries, so `enter` scores them as hits rather than misses.
    let routing = Routing::new(vec![0, 2], vec![0.6, 0.4]).unwrap();
    let slots = stream.enter(1, &routing).unwrap();
    assert_eq!(stream.device().weights(slots[0]).unwrap().id, ExpertId::new(1, 0));
    assert_eq!(stream.device().weights(slots[1]).unwrap().id, ExpertId::new(1, 2));
    assert_eq!(stream.stats.prediction_hits, 2);
    assert_eq!(stream.stats.synchronous_reads, 0);
    assert_eq!(stream.stats.cache_hits, 2);
    assert_eq!(stream.stats.cache_misses, 0);

    // A repeat routing is a pure cache hit on top of the reserved entries.
    let slots_again = stream.enter(1, &routing).unwrap();
    assert_eq!(slots_again, slots);
    assert_eq!(stream.stats.cache_hits, 4);
    assert_eq!(stream.stats.cache_misses, 0);
    assert_eq!(stream.stats.synchronous_reads, 0);

    // Layers without router weights predict nothing, and the flag gates prediction.
    assert!(stream.predict(0, &[1.0, 0.0], 2).is_empty());
    stream.use_predictor = false;
    assert!(stream.predict(1, &[1.0, 0.0], 2).is_empty());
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

#[test]
fn async_reader_prefetches_and_reenters_without_hanging() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny-qwen3-async.gguf");
    build_gguf(&path, 2, 4);
    let set = std::sync::Arc::new(GgufSet::open(&path).unwrap());
    let device = CpuDevice::new(4, 3 * Q4_BYTES);
    let cache = LruCache::new(4);
    let mut stream = ExpertStream::from_split(&set, device, cache, None).unwrap();
    assert!(stream.enable_async_reader(set.clone(), 2));

    // Prefetch (read lands on a worker thread), then enter the same experts.
    stream.prefetch(&[ExpertId::new(0, 1), ExpertId::new(0, 3)]).unwrap();
    let routing = Routing::new(vec![1, 3], vec![0.5, 0.5]).unwrap();
    let slots = stream.enter(0, &routing).unwrap();
    assert_eq!(stream.device().weights(slots[0]).unwrap().id, ExpertId::new(0, 1));
    assert_eq!(stream.device().weights(slots[1]).unwrap().id, ExpertId::new(0, 3));

    // Re-enter: the experts are cached and have no pending request any more.
    // (Regression: the async await used to wait forever in exactly this state.)
    let slots_again = stream.enter(0, &routing).unwrap();
    assert_eq!(slots_again, slots);
    assert_eq!(stream.stats.cache_hits, 4); // both enters resolve from cache

    // A never-prefetched expert still sync-reads correctly with the reader on.
    let routing = Routing::new(vec![2], vec![1.0]).unwrap();
    let slots = stream.enter(1, &routing).unwrap();
    assert_eq!(stream.device().weights(slots[0]).unwrap().id, ExpertId::new(1, 2));
}

#[test]
fn async_reserved_slots_are_not_reused_by_other_uploads() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny-qwen3-async-reserve.gguf");
    build_gguf(&path, 2, 4);
    let set = std::sync::Arc::new(GgufSet::open(&path).unwrap());
    let device = CpuDevice::new(4, 3 * Q4_BYTES);
    let cache = LruCache::new(4);
    let mut stream = ExpertStream::from_split(&set, device, cache, None).unwrap();
    assert!(stream.enable_async_reader(set.clone(), 2));

    // Reserve two slots with async reads for experts 0 and 1.
    stream.prefetch(&[ExpertId::new(0, 0), ExpertId::new(0, 1)]).unwrap();

    // A different expert must not be uploaded into a reserved slot.
    let routing2 = Routing::new(vec![2], vec![1.0]).unwrap();
    let slots2 = stream.enter(0, &routing2).unwrap();
    assert_eq!(stream.device().weights(slots2[0]).unwrap().id, ExpertId::new(0, 2));

    // The prefetched experts land in their own slots, undisturbed.
    let routing01 = Routing::new(vec![0, 1], vec![0.5, 0.5]).unwrap();
    let slots = stream.enter(0, &routing01).unwrap();
    assert_eq!(stream.device().weights(slots[0]).unwrap().id, ExpertId::new(0, 0));
    assert_eq!(stream.device().weights(slots[1]).unwrap().id, ExpertId::new(0, 1));
    assert_eq!(stream.device().weights(slots2[0]).unwrap().id, ExpertId::new(0, 2));
}

#[test]
fn stale_async_predictions_release_their_slots() {
    // Regression: async reads for experts the routing never picks used to
    // hold slot reservations forever, exhausting the arena.
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("tiny-qwen3-async-stale.gguf");
    build_gguf(&path, 2, 4);
    let set = std::sync::Arc::new(GgufSet::open(&path).unwrap());
    let device = CpuDevice::new(2, 3 * Q4_BYTES);
    let cache = LruCache::new(2);
    let mut stream = ExpertStream::from_split(&set, device, cache, None).unwrap();
    assert!(stream.enable_async_reader(set.clone(), 2));

    // Reserve both slots with async reads for experts 0 and 1.
    stream.prefetch(&[ExpertId::new(0, 0), ExpertId::new(0, 1)]).unwrap();

    // Routing picks expert 2 instead: the stale reservations are released
    // instead of starving this enter.
    let routing = Routing::new(vec![2], vec![1.0]).unwrap();
    let slots = stream.enter(0, &routing).unwrap();
    assert_eq!(stream.device().weights(slots[0]).unwrap().id, ExpertId::new(0, 2));

    // And a later layer still resolves normally.
    let routing = Routing::new(vec![0], vec![1.0]).unwrap();
    let slots = stream.enter(1, &routing).unwrap();
    assert_eq!(stream.device().weights(slots[0]).unwrap().id, ExpertId::new(1, 0));
}
