use super::*;
use mmh3_metal::Device;

#[test]
fn convolution_checkpoint_layout() {
    let x: Vec<f32> = (0..12).map(|i| i as f32).collect();
    assert_eq!(
        time_major(&x, 2, 3),
        [0., 3., 1., 4., 2., 5., 6., 9., 7., 10., 8., 11.]
    );
}

#[test]
fn convolution_tails_and_overlap() -> Result<()> {
    let d = Device::new()?;
    let mut conv = Conv {
        proj: Projection {
            weight: CodecWeight::from_f32(
                &d,
                12,
                1,
                &[1., 0., 0., 0., 2., 0., 0., 0., 3., 0., 0., 0.],
                1,
                false,
            )?,
            bias: Array::from_f32(&d, 1, 1, &[1.])?,
        },
        taps: 3,
        dilation: 2,
        tail: None,
    };
    let mut data = vec![0.; 20];
    for i in 0..5 {
        data[i * 4] = (i + 1) as f32;
    }
    let x = Array::from_f32(&d, 5, 4, &data)?;
    let mut actual = Vec::new();
    for idx in 0..5 {
        actual.extend(conv.forward(&x.slice(idx, 1, 0, 4)?)?.to_f32()?);
    }
    assert_eq!(actual, [4., 7., 12., 17., 23.]);
    conv.tail = None;
    assert_eq!(actual, conv.forward(&x)?.to_f32()?);

    let mut up = Upsample {
        weight: CodecWeight::from_f32(&d, 1, 4, &[1., 2., 3., 4.], 1, true)?,
        bias: Array::from_f32(&d, 1, 1, &[1.])?,
        overlap: true,
        carry: None,
    };
    let x = Array::from_f32(&d, 3, 1, &[2., 5., 3.])?;
    let mut actual = up.forward(&x.slice(0, 1, 0, 1)?)?.to_f32()?;
    actual.extend(up.forward(&x.slice(1, 2, 0, 1)?)?.to_f32()?);
    assert_eq!(actual, [3., 5., 12., 19., 19., 27.]);
    up.carry = None;
    assert_eq!(actual, up.forward(&x)?.to_f32()?);
    Ok(())
}

#[test]
#[ignore = "requires the local EdgeIn checkpoint"]
fn fresh_reply_resets_all_history() -> Result<()> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edgein/model-duplex.safetensors");
    let w = Weights::open(&path, &Device::new()?)?;
    let mut codec = Codec::load(&w)?;
    assert!(codec.decode(&[2048; 16]).is_err());
    let frame = [42; 16];
    let start = std::time::Instant::now();
    let first = codec.decode(&frame)?;
    let next = codec.decode(&frame)?;
    eprintln!("two codec frames in {:?}", start.elapsed());
    assert_eq!(first.len(), 1920);
    assert!(first.iter().chain(&next).all(|v| (-1.0..=1.0).contains(v)));
    assert!(first.iter().any(|v| v.abs() > 1e-7));
    assert_ne!(first, next);
    codec.reset();
    assert_eq!(codec.decode(&frame)?, first);
    assert_eq!(codec.decode(&frame)?, next);
    Ok(())
}

#[test]
#[ignore = "requires the local EdgeIn checkpoint"]
fn packed_attention_matches_individual_projections() -> Result<()> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edgein/model-duplex.safetensors");
    let device = Device::new()?;
    let weights = Weights::open(&path, &device)?;
    let layer = AttentionBlock::load(&weights, 0)?;
    let x = Array::from_f32(
        &device,
        1,
        512,
        &std::array::from_fn::<_, 512, _>(|i| (i % 13) as f32 / 16. - 0.375),
    )?;
    let packed: &crate::weights::Packed = &layer.qkv;
    let actual = packed.forward_array(&x)?.to_f32()?;
    assert_eq!(actual.len(), 3072);
    for (i, axis) in ["q", "k", "v"].iter().enumerate() {
        let name = format!("codec.pre_transformer.layers.0.self_attn.{axis}_proj");
        let expected = weights
            .linear(&name, 512, 1024, false)?
            .forward_array(&x)?
            .to_f32()?;
        assert_eq!(actual[i * 1024..(i + 1) * 1024], expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires the local EdgeIn checkpoint"]
fn sliding_history_includes_current_and_71_prior_frames() -> Result<()> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/edgein/model-duplex.safetensors");
    let d = Device::new()?;
    let w = Weights::open(&path, &d)?;
    let mut layer = AttentionBlock::load(&w, 0)?;
    let input = Array::from_f32(&d, 1, 512, &[0.125; 512])?;
    let angles = Array::zeros(&d, 1, 32)?;
    for i in 0..74 {
        let output = layer.forward(&input, &angles)?;
        assert_eq!(layer.kv.valid_rows(), (i + 1).min(72));
        if i == 73 {
            assert!(output.to_f32()?.iter().all(|x| x.is_finite()));
        }
    }
    Ok(())
}
