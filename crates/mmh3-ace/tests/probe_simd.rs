#![cfg(target_os = "macos")]

use mmh3_metal::ops::Array;
use mmh3_metal::Device;

#[test]
fn q8_0_simd_vs_serial() {
    let dev = Device::shared().unwrap();
    let rows = 280845usize;
    let cols = 2048usize;
    // Build real Q8_0 weight bytes from deterministic test data.
    let mut state = 12345u32;
    let mut bytes = Vec::with_capacity(rows * (cols / 32) * 34);
    for _ in 0..rows {
        for _ in 0..(cols / 32) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let scale = f16_from_f32((state as f32 / u32::MAX as f32) * 0.01 + 0.001);
            bytes.extend_from_slice(&scale.to_le_bytes());
            for _ in 0..32 {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                bytes.push((state >> 24) as i8 as u8);
            }
        }
    }
    let w = dev.buffer_from_bytes(&bytes).unwrap();
    let x = Array::from_f32(
        &dev,
        1,
        cols,
        &(0..cols)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
            .collect::<Vec<f32>>(),
    )
    .unwrap();

    let t = std::time::Instant::now();
    let a = x.linear_q8_0(&w, rows, cols).unwrap();
    let a = a.to_f32().unwrap();
    eprintln!("serial: {:.3}s", t.elapsed().as_secs_f32());

    let t = std::time::Instant::now();
    let b = x.linear_q8_0_simd(&w, rows, cols).unwrap();
    let b = b.to_f32().unwrap();
    eprintln!("simd: {:.3}s", t.elapsed().as_secs_f32());

    let mut maxdiff = 0.0f32;
    let mut nbad = 0usize;
    for (u, v) in a.iter().zip(&b) {
        let d = (u - v).abs();
        if d > 1e-3 {
            nbad += 1;
        }
        maxdiff = maxdiff.max(d);
    }
    println!("q8_0 simd vs serial: maxdiff={maxdiff} nbad={nbad}/{}", a.len());
    assert!(maxdiff < 0.02, "SIMD reduction diverged");

    // Isolate the change in head width on the same weights and SIMD path.
    // Each observation includes GPU completion and FP32 readback.
    let start = mmh3_ace::generate::STOP_IDS[0] as usize;
    let mut times = [Vec::new(), Vec::new()];
    for round in 0..12 {
        for slot in [round % 2, 1 - round % 2] {
            let offset = [0, start][slot];
            let t = std::time::Instant::now();
            let scores = x
                .linear_q8_0_range(&w, rows, cols, offset..rows)
                .unwrap()
                .to_f32()
                .unwrap();
            let elapsed = t.elapsed();
            assert_eq!(scores, b[offset..]);
            if round != 0 {
                times[slot].push(elapsed);
            }
        }
    }
    for (label, mut observations) in ["full", "music"].into_iter().zip(times) {
        observations.sort_unstable();
        eprintln!(
            "{label} head median: {:?}",
            observations[observations.len() / 2]
        );
    }
}

fn f16_from_f32(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = bits & 0x7fffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
}

#[test]
fn q8_contiguous_head_matches_full_output_and_rejects_bad_ranges() {
    let dev = Device::shared().unwrap();
    let rows = 71;
    // Cover the single-row-per-SIMD fallback and the four-row M1 path.
    for cols in [96, 1024, 2048, 6144] {
        let data: Vec<_> = (0..rows * cols)
            .map(|i| ((i * 37 % 211) as f32 - 105.0) * 0.002)
            .collect();
        let weights = mmh3_ace::quant::encode_q8_0(&data, rows, cols);
        let w = dev.buffer_from_bytes(&weights).unwrap();
        let x = Array::from_f32(&dev, 1, cols, &data[..cols]).unwrap();
        let full = x
            .linear_q8_0_simd(&w, rows, cols)
            .unwrap()
            .to_f32()
            .unwrap();
        let serial = x.linear_q8_0(&w, rows, cols).unwrap().to_f32().unwrap();
        for (a, b) in full.iter().zip(serial) {
            assert!((a - b).abs() < 1e-3);
        }
        for range in [1..2, 3..35, 5..38, 6..71, 70..71] {
            let y = x.linear_q8_0_range(&w, rows, cols, range.clone()).unwrap();
            assert_eq!(y.shape(), [1, range.len()]);
            assert_eq!(y.to_f32().unwrap(), full[range]);
        }
        assert!(x.linear_q8_0_range(&w, rows, cols, 5..5).is_err());
        assert!(x.linear_q8_0_range(&w, rows, cols, 0..rows + 1).is_err());
        assert!(x.linear_q8_0_range(&w, rows - 1, cols, 0..1).is_err());
    }
}
