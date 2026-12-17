#![cfg(target_os = "macos")]

use mmh3_metal::ops::Array;
use mmh3_metal::Device;

fn rand_data(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32) - 0.5
        })
        .collect()
}

#[test]
fn fused_vs_manual() {
    let dev = Device::shared().unwrap();
    let (vh, dk, dv, len) = (16usize, 128usize, 128usize, 8usize);
    let kh = vh;
    let channels = kh * dk * 3;
    let qkv = Array::from_f32(&dev, len, channels, &rand_data(len * channels, 3)).unwrap();
    let a_all = Array::from_f32(&dev, len, vh, &rand_data(len * vh, 5)).unwrap();
    let b_all = Array::from_f32(&dev, len, vh, &rand_data(len * vh, 7)).unwrap();
    let z_all = Array::from_f32(&dev, len, vh * dv, &rand_data(len * vh * dv, 11)).unwrap();
    let conv_w = Array::from_f32(&dev, channels, 4, &rand_data(channels * 4, 13)).unwrap();
    let dt_bias = Array::from_f32(&dev, 1, vh, &rand_data(vh, 17)).unwrap();
    let neg_exp_a = Array::from_f32(&dev, 1, vh, &rand_data(vh, 19)).unwrap();
    let norm_w = Array::from_f32(&dev, 1, dv, &rand_data(dv, 23)).unwrap();

    // fused
    let (gated_f, q_f) = qkv
        .gdn_scan_fused(&a_all, &b_all, &z_all, &conv_w, &dt_bias, &neg_exp_a, &norm_w, vh, dk, dv, kh, len, false)
        .unwrap();
    let gated_f = gated_f.to_f32().unwrap();
    let q_f = q_f.to_f32().unwrap();

    // manual loop (old path math)
    let state = Array::zeros(&dev, 1, vh * dk * dv).unwrap();
    let conv_state = Array::zeros(&dev, channels, 3).unwrap();
    let mut gated_rows: Vec<Array> = Vec::new();
    let mut q_rows: Vec<Array> = Vec::new();
    for pos in 0..len {
        let qkv_row = qkv.slice(pos, 1, 0, channels).unwrap();
        let mixed = qkv_row.conv1d_step(&conv_state, &conv_w).unwrap();
        q_rows.push(mixed.slice(0, 1, 0, kh * dk).unwrap());
        let (q, k, v) = mixed.expand_qkv(kh, vh, dk, dv).unwrap();
        let a = a_all.slice(pos, 1, 0, vh).unwrap();
        let b = b_all.slice(pos, 1, 0, vh).unwrap();
        let g = a.add(&dt_bias).unwrap().softplus().unwrap().mul(&neg_exp_a).unwrap();
        let beta = b.sigmoid().unwrap();
        let o = state.delta_step(&q, &k, &v, &g, &beta, vh, dk, dv).unwrap();
        let normed_o = o.norm(&norm_w, 1e-6, false).unwrap();
        let z = z_all.slice(pos, 1, 0, vh * dv).unwrap().reshape(vh, dv).unwrap();
        let silu_z = z.unary(1, 1.0).unwrap();
        let gated = normed_o.mul(&silu_z).unwrap();
        gated_rows.push(gated.reshape(1, vh * dv).unwrap());
    }
    let gated_m = Array::concat(&gated_rows, false).unwrap().to_f32().unwrap();
    let q_m = Array::concat(&q_rows, false).unwrap().to_f32().unwrap();

    // LM prefill must carry both states across a short block, a longer
    // block and the first decode step. No checkpoint is needed here.
    let mut s = Array::zeros(&dev, 1, vh * dk * dv).unwrap();
    let mut conv = Array::zeros(&dev, channels, 3).unwrap();
    let mut output = Vec::new();
    for (start, count) in [(0, 2), (2, 5), (7, 1)] {
        let next_s = Array::zeros(&dev, 1, vh * dk * dv).unwrap();
        let next_conv = Array::zeros(&dev, channels, 3).unwrap();
        let rows = |x: &Array| x.slice(start, count, 0, x.shape()[1]).unwrap();
        let gated = rows(&qkv)
            .gdn_step_fused(
                &rows(&a_all), &rows(&b_all), &rows(&z_all), &conv_w,
                &dt_bias, &neg_exp_a, &norm_w, &s, &conv, &next_s, &next_conv,
                vh, dk, dv, kh, channels,
            )
            .unwrap();
        output.extend(gated.to_f32().unwrap());
        s = next_s;
        conv = next_conv;
    }
    let close = |actual: &[f32], expected: &[f32]| {
        assert_eq!(actual.len(), expected.len());
        for (i, (x, y)) in actual.iter().zip(expected).enumerate() {
            assert!((x - y).abs() < 1e-3, "index {i}: {x} vs {y}");
        }
    };
    close(&output, &gated_m);
    close(&s.to_f32().unwrap(), &state.to_f32().unwrap());
    close(&conv.to_f32().unwrap(), &conv_state.to_f32().unwrap());

    let md_g = gated_f.iter().zip(&gated_m).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let md_q = q_f.iter().zip(&q_m).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    // first mismatch position in gated
    let first_bad = gated_f.iter().zip(&gated_m).position(|(a, b)| (a - b).abs() > 1e-3);
    println!("maxdiff gated={md_g} q={md_q} first_bad={first_bad:?}");
    println!("fused[0..6]={:?}", &gated_f[..6]);
    println!("manual[0..6]={:?}", &gated_m[..6]);
    let row1_f = &gated_f[vh*dv..vh*dv+4];
    let row1_m = &gated_m[vh*dv..vh*dv+4];
    println!("row1 fused={row1_f:?} manual={row1_m:?}");
    assert!(md_g < 1e-3 && md_q < 1e-3);
}
