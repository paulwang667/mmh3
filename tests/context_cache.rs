//! The automatic prompt-state cache: exact round trips and the keys that keep entries apart.

use mmh3::context_cache;
use mmh3_core::tensor::Tensor;
use std::collections::HashMap;

#[test]
fn round_trips_the_context_exactly() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("a.safetensors");
    let prompt = "a woman in a yellow raincoat";
    let options = HashMap::new();
    let context = Tensor {
        shape: vec![3, 2048],
        data: (0..6144).map(|index| index as f32 * 0.001).collect(),
    };
    context_cache::save(&path, prompt, &options, &context);
    let loaded = context_cache::load(&path, prompt, &options).unwrap();
    assert_eq!(loaded.shape, context.shape);
    assert_eq!(loaded.data, context.data);
}

#[test]
fn a_different_prompt_or_setting_misses() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("a.safetensors");
    let options = HashMap::new();
    let context = Tensor {
        shape: vec![1, 4],
        data: vec![1.0, 2.0, 3.0, 4.0],
    };
    context_cache::save(&path, "first", &options, &context);
    assert!(context_cache::load(&path, "second", &options).is_none());
    let mut changed = HashMap::new();
    changed.insert("linear-precision", "fp16");
    assert!(context_cache::load(&path, "first", &changed).is_none());
}

#[test]
fn the_disable_flag_has_no_path() {
    let mut options = HashMap::new();
    options.insert("no-context-cache", "");
    assert!(context_cache::path("anything", &options).is_none());
}
