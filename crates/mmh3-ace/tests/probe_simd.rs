#![cfg(target_os = "macos")]

use mmh3_metal::Device;
use mmh3_metal::ops::Array;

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
    println!(
        "q8_0 simd vs serial: maxdiff={maxdiff} nbad={nbad}/{}",
        a.len()
    );
    assert!(maxdiff < 0.02, "SIMD reduction diverged");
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
fn voice_projection_boundaries() {
    use mmh3_ace::quant::{decode_q8_0, encode_q8_0};

    let device = Device::shared().unwrap();
    for (rows, cols) in [(64, 32), (128, 96), (79, 128), (512, 2048)] {
        let weights: Vec<_> = (0..rows * cols)
            .map(|i| ((i * 179 % 509) as f32 - 254.) / 256.)
            .collect();
        let packed = encode_q8_0(&weights, rows, cols);
        let buf = device.buffer_from_bytes(&packed).unwrap();
        let dense = decode_q8_0(&packed, rows, cols);
        let matrix = Array::from_f32(&device, rows, cols, &dense).unwrap();
        let bf16 = weights
            .iter()
            .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect::<Vec<_>>();
        let packed_bf16 = device.buffer_from_bytes(&bf16).unwrap();
        let original = Array::from_f32(&device, rows, cols, &weights).unwrap();
        for batch in [1, 2, 3, 8, 15, 16, 17, 31, 32, 33, 48, 52, 64, 65] {
            let data: Vec<_> = (0..batch * cols)
                .map(|i| ((i * 137 % 241) as f32 - 120.) / 128.)
                .collect();
            let x = Array::from_f32(&device, batch, cols, &data).unwrap();
            let reference = x.linear(&matrix).unwrap().to_f32().unwrap();
            let quant = x.linear_q8_0_simd(&buf, rows, cols).unwrap();
            let short = x.linear_small_batch(&matrix).unwrap();
            if batch <= 17 {
                let actual = x
                    .linear_bf16_rows(&packed_bf16, rows)
                    .unwrap()
                    .to_f32()
                    .unwrap();
                let fp32 = x.linear(&original).unwrap().to_f32().unwrap();
                for (a, b) in actual.iter().zip(fp32) {
                    assert!((a - b).abs() < 5e-4, "BF16 batch {batch}: {a} vs {b}");
                }
            }
            for result in [quant, short] {
                let actual = result.to_f32().unwrap();
                assert_eq!(actual.len(), reference.len());
                for (&a, &b) in actual.iter().zip(&reference) {
                    assert!((a - b).abs() < 5e-4, "{batch}x{rows}x{cols}: {a} vs {b}");
                }
            }
        }
    }
}

#[test]
fn acoustic_tiles_preserve_rows_and_partial_stores() {
    use mmh3_ace::quant::encode_q8_0;
    let device = Device::shared().unwrap();
    let (outputs, width) = (128, 256);
    let weights: Vec<_> = (0..outputs * width)
        .map(|i| ((i * 23 % 971) as f32 - 485.) / 500.)
        .collect();
    let packed = device
        .buffer_from_bytes(&encode_q8_0(&weights, outputs, width))
        .unwrap();
    let samples: Vec<_> = (0..129 * width)
        .map(|i| ((i * 19 % 607) as f32 - 303.) / 310.)
        .collect();
    let project = |rows, data: &[f32]| {
        Array::from_f32(&device, rows, width, data)
            .unwrap()
            .linear_q8_0_simd(&packed, outputs, width)
            .unwrap()
            .to_f32()
            .unwrap()
    };
    // Reference rows use full 32-row tiles. The last row needs padding.
    let mut reference = Vec::new();
    for chunk in samples.chunks(32 * width) {
        let mut data = chunk.to_vec();
        data.resize(32 * width, 0.);
        reference.extend(project(32, &data));
    }
    for rows in (47..=65).chain([79, 96, 119, 127, 128, 129]) {
        let actual = project(rows, &samples[..rows * width]);
        assert_eq!(actual.len(), rows * outputs);
        for (i, (&x, &y)) in actual.iter().zip(&reference).enumerate() {
            assert_eq!(x, y, "{rows} rows, element {i}");
        }
    }
}
