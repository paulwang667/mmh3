//! Print GGUF metadata and tensor summary for a checkpoint.

use mmh3_moe::gguf::GgufFile;

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: mmh3-moe-info FILE.gguf");
        std::process::exit(2);
    });
    let file = GgufFile::open(std::path::Path::new(&path)).unwrap_or_else(|e| panic!("{e}"));
    println!("data offset: {}", file.data_offset);
    let mut keys: Vec<_> = file.metadata.keys().collect();
    keys.sort();
    for key in keys {
        if key.starts_with("general.") || key.contains("count") || key.contains("length") || key.contains("head") || key.contains("expert") || key.contains("vocab") {
            println!("  {key} = {:?}", file.metadata[key]);
        }
    }
    let mut tensors: Vec<_> = file.tensors.values().collect();
    tensors.sort_by_key(|t| &t.name);
    println!("tensors: {}", tensors.len());
    for tensor in tensors.iter().take(40) {
        println!("  {:50} {:12?} {:?}", tensor.name, tensor.dtype, tensor.shape);
    }
    if tensors.len() > 40 {
        println!("  ... {} more", tensors.len() - 40);
    }
    let experts: Vec<_> = tensors.iter().filter(|t| t.experts() > 1).collect();
    println!("expert tensors: {}", experts.len());
    if let Some(first) = experts.first() {
        println!("  example: {} {:?}", first.name, first.shape);
    }
}
