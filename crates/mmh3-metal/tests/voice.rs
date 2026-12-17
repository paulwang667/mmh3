#![cfg(target_os = "macos")]

use mmh3_metal::{
    Device, Result,
    ops::Array,
    voice::{AcousticFinish, AcousticWeight, CodecWeight, VoiceCache},
};

#[test]
fn submitting_an_acoustic_batch_preserves_dependencies() -> Result<()> {
    let d = Device::new()?;
    let mut x = Array::from_f32(&d, 1, 32, &[1.; 32])?;
    let start = d.stats().command_buffers;
    for i in 1..=5 {
        x = x.add(&x)?;
        d.submit()?;
        d.submit()?;
        assert_eq!(d.stats().command_buffers, start + i);
    }
    assert_eq!(x.to_f32()?, [32.; 32]);
    Ok(())
}

#[test]
fn thinker_gate_pair_matches_dense_products() -> Result<()> {
    let d = Device::new()?;
    let mut seed = 12345u32;
    let mut matrix = |rows: usize, width: usize| {
        let values: Vec<_> = (0..rows * width)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / 2e9
            })
            .collect();
        Array::from_f32(&d, rows, width, &values)
    };
    let a = matrix(16, 2048)?;
    let b = matrix(16, 2048)?;
    for rows in 1..=64 {
        let x = matrix(rows, 2048)?;
        let (av, bv) = x.gdn_gates(&a, &b)?;
        for (weight, actual) in [(&a, av), (&b, bv)] {
            let expected = x.linear(weight)?.to_f32()?;
            let values = actual.to_f32()?;
            assert_eq!(values.len(), expected.len());
            assert!(
                values.iter().eq(&expected),
                "mismatched gate at {rows} rows"
            );
        }
    }
    let x = matrix(1, 2048)?;
    assert!(x.gdn_gates(&a, &matrix(16, 2047)?).is_err());
    Ok(())
}

#[test]
fn codec_residual_and_snake_preserve_operation_order() -> Result<()> {
    let d = Device::new()?;
    for (rows, channels) in [(32, 768), (160, 384), (640, 192), (1920, 96)] {
        let array = |r, seed| {
            let data: Vec<_> = (0..r * channels)
                .map(|i| ((i * 53 + seed) % 827) as f32 / 233. - 1.4)
                .collect();
            Array::from_f32(&d, r, channels, &data)
        };
        let input = array(rows, 5)?;
        let residual = array(rows, 12)?;
        let bias = array(1, 18)?;
        let alpha = array(1, 623)?;
        let beta = array(1, 371)?;
        let biased = input.add(&bias)?;
        let expected = biased.snake_beta(&alpha, &beta, 0)?.to_f32()?;
        assert!(
            expected
                .iter()
                .eq(input.bias_snake(&bias, &alpha, &beta)?.to_f32()?.iter())
        );
        let expected = residual.add(&biased)?.to_f32()?;
        assert!(
            expected
                .iter()
                .eq(input.bias_residual(&bias, &residual)?.to_f32()?.iter())
        );
        assert!(input.bias_residual(&bias, &bias).is_err());
        assert!(input.bias_snake(&residual, &alpha, &beta).is_err());
    }
    Ok(())
}

#[test]
fn codec_convolutions_preserve_dense_products() -> Result<()> {
    let d = Device::new()?;
    for (m, n, k, up) in [
        (1, 2048, 1024, true),
        (2, 2048, 1024, true),
        (4, 1536, 7168, false),
        (4, 12288, 1536, true),
        (4, 4096, 1024, false),
        (4, 1024, 4096, false),
        (32, 768, 5376, false),
        (32, 3840, 768, true),
        (32, 768, 768, false),
        (160, 384, 2688, false),
        (160, 1536, 384, true),
        (640, 192, 1344, false),
        (1920, 96, 96, false),
        (1920, 96, 672, false),
        (384, 480, 4320, false),
    ] {
        let values: Vec<_> = (0..n * k)
            .map(|i| {
                let x = ((i * 31 % 5671) as f32 - 2810.) * 0.0001;
                f32::from_bits(x.to_bits() & 0xffff0000)
            })
            .collect();
        let inputs: Vec<_> = (0..m * k)
            .map(|i| ((i * 17 % 2531) as f32 - 1250.) * 0.0003)
            .collect();
        let x = Array::from_f32(&d, m, k, &inputs)?;
        let dense = if up {
            Array::from_f32(&d, k, n, &values)?.transpose()?
        } else {
            Array::from_f32(&d, n, k, &values)?
        };
        let w = CodecWeight::from_f32(&d, k, n, &values, m, up)?;
        let reference = x.linear(&dense)?.to_f32()?;
        let actual = w.project(&x)?.to_f32()?;
        assert_eq!(actual.len(), reference.len());
        for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "{m}x{n}x{k} at {i}");
        }
        assert!(w.project(&Array::zeros(&d, m, k - 1)?).is_err());
        if cfg!(target_arch = "aarch64") && m <= 32 {
            assert!(w.project(&Array::zeros(&d, m + 1, k)?).is_err());
        }
    }
    Ok(())
}

#[test]
fn codec_keeps_full_precision_when_weights_require_it() -> Result<()> {
    let d = Device::new()?;
    let mut values = vec![1.; 32 * 64];
    values[0] += f32::EPSILON;
    let mut input = vec![0.; 4 * 32];
    input[0] = 1.;
    let x = Array::from_f32(&d, 4, 32, &input)?;
    for up in [false, true] {
        let w = CodecWeight::from_f32(&d, 32, 64, &values, 4, up)?;
        assert_eq!(w.project(&x)?.to_f32()?[0], values[0]);
    }
    Ok(())
}

#[test]
fn single_token_scores_and_winner_match_batched_q8() -> Result<()> {
    let d = Device::new()?;
    for (n, k) in [(37, 96), (2048, 2048), (128, 6144), (33024, 256)] {
        let mut bytes = vec![0; n * (k / 32) * 34];
        for (i, block) in bytes.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&(0x1701u16 + (i % 2341) as u16).to_le_bytes());
            for (j, v) in block[2..].iter_mut().enumerate() {
                *v = (i * 97 + j * 61) as u8;
            }
        }
        let weight = d.buffer_from_bytes(&bytes)?;
        let values: Vec<_> = (0..k * 2)
            .map(|i| ((i * 37 % 831) as f32 - 410.) / 572.)
            .collect();
        let pair = Array::from_f32(&d, 2, k, &values)?
            .linear_q8_0_simd(&weight, n, k)?
            .to_f32()?;
        let scores = Array::from_f32(&d, 1, k, &values[..k])?.linear_q8_0_simd(&weight, n, k)?;
        assert!(scores.to_f32()?.iter().eq(&pair[..n]));
        let mut triple = values.clone();
        triple.extend_from_slice(&values[k..]);
        let scores3 = Array::from_f32(&d, 3, k, &triple)?
            .linear_q8_0_simd(&weight, n, k)?
            .to_f32()?;
        assert_eq!(&scores3[..n * 2], pair);
        assert_eq!(&scores3[n * 2..], &pair[n..]);
        let best = pair[..n]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(scores.argmax_total()?, best);
    }
    for n in [1, 255, 256, 257, 248320] {
        let mut data = vec![-0.; n];
        data[0] = 0.;
        let winner = |v: &[f32]| Array::from_f32(&d, 1, n, v)?.argmax_total();
        assert_eq!(winner(&data)?, 0);
        data[n - 1] = 0.;
        assert_eq!(winner(&data)?, n - 1);
        data[0] = f32::NAN;
        assert_eq!(winner(&data)?, 0);
    }
    Ok(())
}

#[test]
fn packed_acoustic_attention_matches_split_qkv() -> Result<()> {
    let d = Device::new()?;
    for (rows, heads) in [(1, 4), (48, 16), (49, 4), (104, 16)] {
        let width = heads * 64;
        let values: Vec<_> = (0..rows * width * 3)
            .map(|i| ((i * 317) % 587) as f32 / 326. - 0.88)
            .collect();
        let packed = Array::from_f32(&d, rows, width * 3, &values)?;
        let part = |i| packed.slice(0, rows, i * width, width);
        let expected = part(0)?.attention(&part(1)?, &part(2)?, heads, heads, false)?;
        let output = packed.acoustic_attention()?;
        assert_eq!(output.shape(), [rows, width]);
        assert!(expected.to_f32()?.into_iter().eq(output.to_f32()?));
    }
    assert!(Array::zeros(&d, 48, 205)?.acoustic_attention().is_err());
    Ok(())
}

#[test]
fn acoustic_projection_finishes_match_individual_operations() -> Result<()> {
    let d = Device::new()?;
    let values = |len| {
        (0..len)
            .map(|i| (i * 71 % 137) as f32 / 97. - 0.67)
            .collect::<Vec<_>>()
    };
    let bias = Array::from_f32(&d, 1, 128, &values(128))?;
    for compact in [true, false] {
        let mut weights = values(128 * 96);
        if compact {
            for v in &mut weights {
                *v = f32::from_bits(v.to_bits() & 0xffff0000);
            }
        }
        let w = AcousticWeight::from_f32(&d, 128, 96, &weights)?;
        for rows in [1, 48, 49, 104] {
            let x = Array::from_f32(&d, rows, 96, &values(rows * 96))?;
            let residual = Array::from_f32(&d, rows, 128, &values(rows * 128))?;
            let y = w.project(&x)?.add(&bias)?;
            for (op, expected) in [
                (AcousticFinish::Bias(&bias), y.clone()),
                (AcousticFinish::Gelu(&bias), y.gelu(false)?),
                (
                    AcousticFinish::Residual(&bias, &residual),
                    residual.add(&y)?,
                ),
            ] {
                let got = w.project_with(&x, op)?.to_f32()?;
                for (i, (a, b)) in got.iter().zip(expected.to_f32()?).enumerate() {
                    assert_eq!(*a, b, "rows={rows} i={i}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn separate_gate_and_up_match_concatenated_swiglu() -> Result<()> {
    let d = Device::new()?;
    for rows in [1, 52] {
        let arr = |seed| {
            let values: Vec<_> = (0..rows * 6144)
                .map(|i| ((i * 17 + seed) % 311) as f32 * 0.04 - 6.)
                .collect();
            Array::from_f32(&d, rows, 6144, &values)
        };
        let gate = arr(43)?;
        let up = arr(91)?;
        let expected = Array::concat(&[gate.clone(), up.clone()], true)?.swiglu()?;
        assert_eq!(expected.to_f32()?, gate.swiglu_with(&up)?.to_f32()?);
        assert!(gate.swiglu_with(&Array::zeros(&d, rows, 16)?).is_err());
    }
    Ok(())
}

#[test]
#[cfg(target_arch = "aarch64")]
fn acoustic_matrix_uses_its_own_exponent_range() -> Result<()> {
    let d = Device::new()?;
    let mut values = vec![0.25; 64 * 32];
    values[0] = f32::from_bits((94 << 23) - 2);
    values[32] = -values[0];
    let x = Array::from_f32(&d, 48, 32, &{
        let mut data = vec![0.; 48 * 32];
        data[0] = 1.;
        data
    })?;
    let weight = AcousticWeight::from_f32(&d, 64, 32, &values)?;
    assert_eq!(weight.storage_bytes(), values.len() * 2);
    let y = weight.project(&x)?.to_f32()?;
    assert_eq!([y[0], y[1]], [values[0], values[32]]);
    values[64] = 1.0;
    let dense = AcousticWeight::from_f32(&d, 64, 32, &values)?;
    assert_eq!(dense.storage_bytes(), values.len() * 4);
    Ok(())
}

#[test]
fn lossless_acoustic_tiles_restore_low_bits_or_keep_the_whole_matrix() -> Result<()> {
    let d = Device::new()?;
    let (n, k) = (128, 96);
    let mut values: Vec<_> = (0..n * k)
        .map(|i| {
            let high = 0x3000 + i * 793 % 4096 + (i % 2) * 0x8000;
            f32::from_bits(
                ((high as u32) << 16)
                    .wrapping_add((i / 4096) as u32)
                    .wrapping_sub(2),
            )
        })
        .collect();
    for bad in [None, Some(0.0), Some(1.0 + f32::EPSILON * 4.), Some(2.0)] {
        if let Some(v) = bad {
            values[n * k - 1] = v;
        }
        let weight = AcousticWeight::from_f32(&d, n, k, &values)?;
        let bytes = if bad.is_none() && cfg!(target_arch = "aarch64") {
            2
        } else {
            4
        };
        assert_eq!(weight.storage_bytes(), n * k * bytes);
        // The identity exposes every decoded element and crosses a 48-row tile.
        let mut eye = vec![0.; k * k];
        for i in 0..k {
            eye[i * k + i] = 1.;
        }
        let y = weight
            .project(&Array::from_f32(&d, k, k, &eye)?)?
            .to_f32()?;
        for i in 0..n * k {
            assert_eq!(
                y[i % k * n + i / k].to_bits(),
                values[i].to_bits(),
                "weight {i}"
            );
        }
    }
    assert!(AcousticWeight::from_f32(&d, n, k, &values[1..]).is_err());
    Ok(())
}

#[test]
fn acoustic_q8_window_matches_padded_64_rows() -> Result<()> {
    let d = Device::new()?;
    let (n, k) = (128, 96);
    let mut bytes = vec![0u8; n * (k / 32) * 34];
    for (i, block) in bytes.chunks_exact_mut(34).enumerate() {
        block[..2].copy_from_slice(&(0x2100u16 + i as u16).to_le_bytes());
        for (j, q) in block[2..].iter_mut().enumerate() {
            *q = (i * 67 + j * 89) as u8;
        }
    }
    let w = d.buffer_from_bytes(&bytes)?;
    let data: Vec<_> = (0..64 * k)
        .map(|i| ((i * 13 % 53) as f32 - 26.) / 27.)
        .collect();
    let reference = Array::from_f32(&d, 64, k, &data)?
        .linear_q8_0_simd(&w, n, k)?
        .to_f32()?;
    for rows in 48..=57 {
        let x = Array::from_f32(&d, rows, k, &data[..rows * k])?;
        assert_eq!(
            x.linear_q8_0_simd(&w, n, k)?.to_f32()?,
            reference[..rows * n]
        );
    }
    Ok(())
}

#[test]
fn packed_acoustic_weights_match_dense_across_window_boundaries() -> Result<()> {
    let d = Device::new()?;
    let data = |len| {
        (0..len)
            .map(|i| ((i * 149 % 683) as f32 - 341.) / 340.)
            .collect::<Vec<_>>()
    };
    for (outputs, inputs) in [(128, 96), (64, 16384)] {
        let w = Array::from_f32(&d, outputs, inputs, &data(outputs * inputs))?;
        let packed = AcousticWeight::new(&w)?;
        for rows in [1, 7, 8, 26, 47, 48, 49, 52, 96, 104] {
            let x = Array::from_f32(&d, rows, inputs, &data(rows * inputs))?;
            let actual = packed.project(&x)?.to_f32()?;
            let mut expected = vec![];
            for part in x.to_f32()?.chunks(48 * inputs) {
                let mut pad = part.to_vec();
                pad.resize(48 * inputs, 0.);
                let dense = Array::from_f32(&d, 48, inputs, &pad)?.linear_small_batch(&w)?;
                expected.extend_from_slice(&dense.to_f32()?[..part.len() / inputs * outputs]);
            }
            assert_eq!(actual.len(), expected.len());
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(*a, b, "row count {rows}, index {i}");
            }
        }
        assert!(packed.project(&Array::zeros(&d, 48, inputs / 2)?).is_err());
    }
    assert!(AcousticWeight::new(&Array::zeros(&d, 63, 32)?).is_err());
    Ok(())
}

// Independent reference using the original sequence of Metal operations.
#[test]
fn streamed_voice_attention_matches_contiguous_history() -> Result<()> {
    let d = Device::new()?;
    let data = |rows: usize, cols: usize, seed: usize| {
        let values: Vec<_> = (0..rows * cols)
            .map(|i| ((i * 73 + seed * 31) % 3331) as f32 / 1700. - 1.)
            .collect();
        Array::from_f32(&d, rows, cols, &values)
    };
    let q_gain = data(1, 128, 1)?;
    let k_gain = data(1, 128, 2)?;
    for codec in [false, true] {
        let mut cache = if codec {
            VoiceCache::codec(&d)?
        } else {
            VoiceCache::talker(q_gain.clone(), k_gain.clone())?
        };
        let dim = if codec { 64 } else { 128 };
        let kv_heads = 1024 / dim;
        let width = 16 * dim;
        let mut history: Option<(Array, Array)> = None;
        for step in 0..if codec { 150 } else { 38 } {
            let rows = if !codec && step == 0 { 10 } else { 1 };
            let qkv = data(rows, width + 2048, step + 3)?;
            let angles = data(rows, dim / 2, step + 4)?;
            let project = |col, heads, gain: &Array| -> Result<Array> {
                let mut x = qkv.slice(0, rows, col, heads * dim)?;
                if !codec {
                    x = x
                        .reshape(rows * heads, dim)?
                        .norm(gain, 1e-6, false)?
                        .reshape(rows, heads * dim)?;
                }
                x.rope(heads, &angles)
            };
            let q = project(0, 16, &q_gain)?;
            let mut k = project(width, kv_heads, &k_gain)?;
            let mut v = qkv.slice(0, rows, width + 1024, 1024)?;
            if let Some((pk, pv)) = history.take() {
                k = Array::concat(&[pk, k], false)?;
                v = Array::concat(&[pv, v], false)?;
            }
            if codec && k.shape()[0] > 72 {
                k = k.slice(1, 72, 0, 1024)?;
                v = v.slice(1, 72, 0, 1024)?;
            }
            let expected = q.attention(&k, &v, 16, kv_heads, rows > 1)?;
            let actual = cache.forward(&qkv, &angles)?;
            assert_eq!(expected.shape(), actual.shape());
            for (i, (a, b)) in expected.to_f32()?.iter().zip(actual.to_f32()?).enumerate() {
                assert!(
                    (a - b).abs() < 1e-6,
                    "codec={codec} step {step} at {i}: {a} vs {b}"
                );
            }
            history = Some((k, v));
        }
        cache.reset();
        let qkv = data(1, width + 2048, 10)?;
        assert!(cache.forward(&qkv, &data(1, 1, 2)?).is_err());
        let angles = data(1, dim / 2, 1)?;
        let first = cache.forward(&qkv, &angles)?.to_f32()?;
        cache.reset();
        assert_eq!(first, cache.forward(&qkv, &angles)?.to_f32()?);
    }
    Ok(())
}

#[test]
fn causal_windows_and_overlap_match_split_blocks() -> Result<()> {
    let d = Device::new()?;
    let x = Array::from_f32(&d, 3, 2, &[1., 2., 3., 4., 5., 6.])?;
    let tail = Array::zeros(&d, 8, 2)?;
    let (w, next) = x.causal_windows(&tail, 3, 4)?;
    assert_eq!(
        w.to_f32()?,
        [
            0., 0., 0., 0., 1., 2., 0., 0., 0., 0., 3., 4., 0., 0., 0., 0., 5., 6.
        ]
    );
    assert_eq!(
        next.to_f32()?,
        [
            0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 1., 2., 3., 4., 5., 6.
        ]
    );
    let (later, _) = x.causal_windows(&next, 3, 4)?;
    assert_eq!(
        later.to_f32()?,
        [
            0., 0., 0., 0., 1., 2., 0., 0., 1., 2., 3., 4., 0., 0., 3., 4., 5., 6.
        ]
    );
    assert!(x.causal_windows(&tail, 3, 2).is_err());
    assert!(x.causal_windows(&tail, 0, 4).is_err());
    let z = Array::from_f32(
        &d,
        2,
        6,
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
    )?;
    let bias = Array::from_f32(&d, 1, 1, &[0.5])?;
    let carry = Array::from_f32(&d, 1, 3, &[3., 2., 1.])?;
    let (y, c) = z.overlap_add_bias(&carry, &bias)?;
    assert_eq!(y.shape(), [6, 1]);
    assert_eq!(y.to_f32()?, [4.5, 4.5, 4.5, 11.5, 13.5, 15.5]);
    assert_eq!(c.to_f32()?, [10., 11., 12.]);
    assert!(z.overlap_add_bias(&tail, &bias).is_err());
    Ok(())
}

#[test]
fn depthwise_stream_preserves_per_tap_arithmetic() -> Result<()> {
    let d = Device::new()?;
    let make = |n: usize, seed: usize| {
        let data = (0..n * 16)
            .map(|i| ((i * 37 + seed) % 71) as f32 / 23. - 1.)
            .collect::<Vec<_>>();
        Array::from_f32(&d, n, 16, &data)
    };
    let kernel = make(7, 91)?;
    let bias = make(1, 2)?;
    let mut tail = Array::zeros(&d, 6, 16)?;
    for rows in [2, 4, 1, 8] {
        let x = make(rows, 15 * rows)?;
        let padded = Array::concat(&[tail.clone(), x.clone()], false)?;
        let mut expected = Array::zeros(&d, rows, 16)?;
        for i in 0..7 {
            expected =
                expected.add_scaled(&padded.slice(i, rows, 0, 16)?, &kernel.slice(i, 1, 0, 16)?)?;
        }
        let (y, next) = x.causal_depthwise(&tail, &kernel, &bias)?;
        assert_eq!(y.to_f32()?, expected.add(&bias)?.to_f32()?);
        assert_eq!(next.to_f32()?, padded.slice(rows, 6, 0, 16)?.to_f32()?);
        tail = next;
    }
    assert!(bias.causal_depthwise(&tail, &bias, &bias).is_err());
    Ok(())
}

#[test]
fn decode_attention_matches_last_prefill_row_and_preserves_forks() -> Result<()> {
    let d = Device::new()?;
    let make = |n: usize, c: usize, seed: usize| {
        Array::from_f32(
            &d,
            n,
            c,
            &(0..n * c)
                .map(|i| ((i * 83 + seed) % 997) as f32 / 249. - 2.)
                .collect::<Vec<_>>(),
        )
    };
    let q = make(2, 2048, 7)?;
    let last = q.slice(1, 1, 0, 2048)?;
    let mut k = make(254, 512, 13)?;
    let mut v = make(254, 512, 17)?;
    let row = make(1, 512, 31)?;
    for n in 255..=259 {
        k.append_rows(&row)?;
        v.append_rows(&row)?;
        let expected = q
            .attention(&k, &v, 8, 2, true)?
            .slice(1, 1, 0, 2048)?
            .to_f32()?;
        let actual = last.attention(&k, &v, 8, 2, false)?.to_f32()?;
        assert!(actual.iter().eq(&expected), "attention changed at {n} keys");
    }
    let snapshot = k.clone();
    let mut branch = k.clone();
    k.append_rows(&row)?;
    branch.append_rows(&make(1, 512, 49)?)?;
    assert_eq!(snapshot.to_f32()?.len(), 259 * 512);
    assert_eq!(
        k.to_f32()?,
        Array::concat(&[snapshot, row], false)?.to_f32()?
    );
    assert_ne!(k.to_f32()?, branch.to_f32()?);
    assert!(k.append_rows(&q).is_err());
    Ok(())
}

#[test]
fn vision_bf16_tiles_keep_exact_projection_and_gelu() -> Result<()> {
    let device = Device::new()?;
    device.reuse_compute_encoder();
    let data = |n| {
        (0..n)
            .map(|i| {
                let v = (i * 37 % 719) as f32 / 287. - 1.2;
                f32::from_bits(v.to_bits() & 0xffff0000)
            })
            .collect::<Vec<_>>()
    };
    let w = data(128 * 96);
    let bytes = w
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect::<Vec<_>>();
    let packed = AcousticWeight::from_bf16(&device, 128, 96, &bytes)?;
    assert!(AcousticWeight::from_bf16(&device, 128, 96, &bytes[2..]).is_err());
    let reference = AcousticWeight::from_f32(&device, 128, 96, &w)?;
    let bias = Array::from_f32(&device, 1, 128, &data(128))?;
    for rows in [1, 48, 64, 65, 256] {
        let x = Array::from_f32(&device, rows, 96, &data(rows * 96))?;
        let y = reference.project(&x)?.add(&bias)?;
        for (op, expected) in [
            (AcousticFinish::Bias(&bias), y.clone()),
            (AcousticFinish::GeluTanh(&bias), y.gelu(true)?),
            (AcousticFinish::Gelu(&bias), y.gelu(false)?),
            (AcousticFinish::Residual(&bias, &y), y.add(&y)?),
        ] {
            let actual = packed.project_with(&x, op)?;
            assert!(
                actual.to_f32()?.iter().eq(&expected.to_f32()?),
                "mismatch at {rows} rows"
            );
        }
        // Force an MPS product between dispatches in a batch.
        let a = x.add(&x)?;
        let dense = Array::from_f32(&device, 128, 96, &w)?;
        let once = a.linear(&dense)?;
        let twice = once.add(&once)?;
        let expected = x.add(&x)?.linear(&dense)?.to_f32()?;
        assert!(
            twice
                .to_f32()?
                .iter()
                .copied()
                .eq(expected.into_iter().map(|v| v + v))
        );
    }
    Ok(())
}

#[test]
fn serial_scratch_reuse_waits_for_gpu_reads_before_host_uploads() -> Result<()> {
    let d = Device::new()?;
    d.reuse_compute_encoder();
    let size = 2048;
    let data = |v| Array::from_f32(&d, 1, size, &vec![v; size]);
    let x = data(1.)?;
    let twice = x.add(&x)?;
    let triple = twice.add(&x)?;
    drop(twice);
    // No command is committed yet. Host writes cannot borrow the
    // temporary still referenced by the second dispatch.
    let input = data(10.)?;
    let before = d.stats();
    let mut result = triple.add(&input)?;
    assert_eq!(d.stats().buffer_reuses, before.buffer_reuses + 1);
    assert_eq!(d.stats().command_buffers, before.command_buffers);
    // Cross several automatic submission boundaries while retaining
    // both a live intermediate and the original input.
    for _ in 0..96 {
        result = result.add(&x)?;
    }
    assert_eq!(result.to_f32()?, vec![109.; size]);
    assert_eq!(triple.to_f32()?, vec![3.; size]);
    assert_eq!(input.to_f32()?, vec![10.; size]);
    Ok(())
}
