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
    let mut state = Array::zeros(&dev, 1, vh * dk * dv).unwrap();
    let mut conv_state = Array::zeros(&dev, channels, 3).unwrap();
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

    // ACE keeps the convolution history and recurrent state across
    // prefill chunks. Include a one-token chunk and a short history.
    let _scope = dev.reuse_compute_encoder();
    let mut s = Array::zeros(&dev, 1, vh * dk * dv).unwrap();
    let mut c = Array::zeros(&dev, channels, 3).unwrap();
    let mut actual = Vec::new();
    for (first, count) in [(0, 2), (2, 1), (3, 5)] {
        let next_s = Array::zeros(&dev, 1, vh * dk * dv).unwrap();
        let next_c = Array::zeros(&dev, channels, 3).unwrap();
        let take = |x: &Array| x.slice(first, count, 0, x.shape()[1]).unwrap();
        actual.push(
            take(&qkv)
                .gdn_prefill(
                    &take(&a_all),
                    &take(&b_all),
                    &take(&z_all),
                    &conv_w,
                    &dt_bias,
                    &neg_exp_a,
                    &norm_w,
                    &s,
                    &c,
                    &next_s,
                    &next_c,
                    vh,
                    dk,
                    dv,
                    kh,
                    channels,
                )
                .unwrap(),
        );
        s = next_s;
        c = next_c;
    }
    let check = |x: &Array, expected: &[f32]| {
        let got = x.to_f32().unwrap();
        assert_eq!(got.len(), expected.len());
        for (i, (a, b)) in got.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 1e-5, "element {i}: {a} vs {b}");
        }
    };
    check(&Array::concat(&actual, false).unwrap(), &gated_m);
    check(&s, &state.to_f32().unwrap());
    check(&c, &conv_state.to_f32().unwrap());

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

#[test]
fn paired_gdn_matches_both_serial_states() {
    let dev = Device::shared().unwrap();
    let _scope = dev.reuse_compute_encoder();
    let (vh, dk, dv, channels) = (16, 128, 128, 6144);
    let array = |rows, cols, seed| {
        Array::from_f32(&dev, rows, cols, &rand_data(rows * cols, seed)).unwrap()
    };
    let inputs = [
        array(2, channels, 3),
        array(2, vh, 5),
        array(2, vh, 7),
        array(2, vh * dv, 9),
    ];
    let conv_w = array(channels, 4, 11);
    let dt = array(1, vh, 13);
    let neg = array(1, vh, 15);
    let norm = array(1, dv, 17);
    let state = || (array(1, vh * dk * dv, 19), array(channels, 3, 21));
    let apply = |x: &[Array; 4], from: &(Array, Array), to: &(Array, Array)| {
        x[0].gdn_step_fused(
            &x[1], &x[2], &x[3], &conv_w, &dt, &neg, &norm, &from.0, &from.1, &to.0, &to.1, vh, dk,
            dv, vh, channels,
        )
        .unwrap()
    };
    let at = |i| {
        inputs
            .each_ref()
            .map(|x| x.slice(i, 1, 0, x.shape()[1]).unwrap())
    };
    let (first, second) = (at(0), at(1));
    let (a, b, c, d) = (state(), state(), state(), state());
    let anchor = apply(&first, &a, &b);
    let proposal = apply(&second, &b, &a);
    let pair = apply(&inputs, &c, &d);
    assert_eq!(
        pair.to_f32().unwrap(),
        [anchor.to_f32().unwrap(), proposal.to_f32().unwrap()].concat()
    );
    for (serial, paired) in [(&a, &c), (&b, &d)] {
        assert_eq!(serial.0.to_f32().unwrap(), paired.0.to_f32().unwrap());
        assert_eq!(serial.1.to_f32().unwrap(), paired.1.to_f32().unwrap());
    }
    if std::env::var_os("MMH3_ACE_PROFILE").is_some() {
        let mut times = [Vec::new(), Vec::new()];
        for trial in 0..15 {
            for i in [trial % 2, 1 - trial % 2] {
                let start = std::time::Instant::now();
                for _ in 0..64 {
                    if i == 0 {
                        apply(&first, &a, &b);
                        apply(&second, &b, &a);
                    } else {
                        apply(&inputs, &c, &d);
                    }
                }
                dev.synchronize().unwrap();
                times[i].push(start.elapsed().as_secs_f64() * 1e6 / 64.0);
            }
        }
        let med = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[7]
        });
        eprintln!("GDN serial={:.1}us pair={:.1}us", med[0], med[1]);
    }
}
