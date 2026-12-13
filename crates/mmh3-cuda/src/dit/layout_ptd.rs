//! PTD stores separate Q, K and V and uses the reverse gate order.
pub(super) fn diagonal(parts: [&[u8]; 3], row_bytes: usize) -> Vec<u8> {
    let mut out = vec![0; 9 * parts[0].len()];
    for (col, part) in parts.iter().enumerate() {
        for (src, dst) in part
            .chunks_exact(row_bytes)
            .zip(out[3 * col * part.len()..].chunks_exact_mut(3 * row_bytes))
        {
            dst[col * row_bytes..(col + 1) * row_bytes].copy_from_slice(src);
        }
    }
    out
}
pub(super) fn swap_halves(data: &[u8]) -> Vec<u8> {
    let (a, b) = data.split_at(data.len() / 2);
    [b, a].concat()
}
pub(super) fn valid_grid(meta: &[(String, String)]) -> bool {
    [
        ("ptd_num_hops", 6.),
        ("pdd_num_steps", 6.),
        ("pdd_block_size", 1.),
        ("lora_rank", 128.),
        ("lora_alpha", 128.),
    ]
    .iter()
    .all(|(k, v)| {
        meta.iter()
            .any(|(key, value)| key == k && value.parse::<f64>() == Ok(*v))
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qkv_rows_are_independent() {
        let a = [1, 2, 3, 4];
        let b = [5, 6, 7, 8];
        let c = [9, 10, 11, 12];
        assert_eq!(
            diagonal([&a, &b, &c], 2),
            [
                1, 2, 0, 0, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0, 5, 6, 0, 0, 0, 0, 7, 8, 0, 0, 0, 0, 0, 0,
                9, 10, 0, 0, 0, 0, 11, 12
            ]
        );
    }
    #[test]
    fn native_gate_precedes_up() {
        assert_eq!(swap_halves(&[1, 2, 3, 4]), [3, 4, 1, 2]);
    }
    #[test]
    fn only_the_corrected_grid_is_accepted() {
        let mut m: Vec<(String, String)> = [
            ("ptd_num_hops", "6"),
            ("pdd_num_steps", "6"),
            ("pdd_block_size", "1"),
            ("lora_rank", "128"),
            ("lora_alpha", "128.0"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        assert!(valid_grid(&m));
        m[1].1 = "32".into();
        assert!(!valid_grid(&m));
        assert!(!valid_grid(&[]));
    }
}
