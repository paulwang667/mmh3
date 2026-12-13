//! Direct BF16 RefAsymOPD import. Each step has its own refiner and AV heads.
use super::layout_ptd::{diagonal, swap_halves, valid_grid};
use super::*;
const HEADS: [(&str, &str); 4] = [
    ("proj_out.weight", "final_layer.video_out.weight"),
    ("proj_out.bias", "final_layer.video_out.bias"),
    ("audio_proj_out.weight", "final_layer.audio_out.weight"),
    ("audio_proj_out.bias", "final_layer.audio_out.bias"),
];
const R: usize = 128;
struct Hop {
    adapters: HashMap<String, LowRank>,
    heads: Vec<DeviceBuffer>,
}
pub(super) struct Bank {
    hops: Vec<Hop>,
    active: Option<usize>,
}

fn part<'a>(
    file: &'a SafeTensors,
    key: &str,
    h: usize,
    shape: &[usize],
) -> Result<&'a [u8], Error> {
    let info = file
        .get(key)
        .ok_or_else(|| Error::Model(format!("missing PTD tensor {key}")))?;
    if info.dtype != DType::BF16 || info.shape.split_first() != Some((&6, shape)) {
        return Err(Error::Model(format!("bad PTD tensor {key}")));
    }
    let n = file.data(info).len() / 6;
    Ok(&file.data(info)[n * h..n * (h + 1)])
}

fn load_hop(file: &SafeTensors, tensors: &DeviceTensors, h: usize) -> Result<Hop, Error> {
    let mut heads = Vec::new();
    for (src, dst) in HEADS {
        let base = tensors.get(dst)?;
        let bytes = part(file, src, h, &base.shape)?;
        let values: Vec<_> = bytes
            .chunks_exact(2)
            .map(|b| f32::from_le_bytes([0, 0, b[0], b[1]]))
            .collect();
        if base.dtype != DType::F32 || !values.iter().all(|v| v.is_finite()) {
            return Err(Error::Model(format!("invalid PTD output head {src}")));
        }
        heads.push(DeviceBuffer::from_f32(&values)?);
    }
    let mut adapters = HashMap::new();
    for (src, dst, count) in [
        ("transformer_blocks", "blocks", 50),
        ("token_refiner.refiner_blocks", "token_refiner.blocks", 2),
    ] {
        for i in 0..count {
            for (native, names) in [
                (
                    "attn.qkv_proj",
                    &["attn.to_q", "attn.to_k", "attn.to_v"][..],
                ),
                ("attn.out_proj", &["attn.to_out.0"][..]),
                ("mlp.fc1", &["ff.net.0.proj"][..]),
                ("mlp.fc2", &["ff.net.2"][..]),
            ] {
                let key = format!("{dst}.{i}.{native}");
                let weight = tensors.get(&format!("{key}.weight"))?;
                let [outputs, inputs] = weight.shape[..] else {
                    return Err(Error::Model(format!("bad shape: {key}")));
                };
                if !matches!(weight.dtype, DType::I8 | DType::BF16) || outputs % names.len() != 0 {
                    return Err(Error::Model(format!("bad PTD base: {key}")));
                }
                let rank = R * names.len();
                let mut down = Vec::with_capacity(rank * inputs * 2);
                let mut parts = Vec::new();
                for name in names {
                    let prefix = format!("{src}.{i}.{name}.lora");
                    down.extend_from_slice(part(file, &format!("{prefix}_down"), h, &[R, inputs])?);
                    parts.push(part(
                        file,
                        &format!("{prefix}_up"),
                        h,
                        &[outputs / names.len(), R],
                    )?);
                }
                let down = if weight.dtype == DType::I8 {
                    LowRank::quantize_down(&down, rank, inputs)?
                } else {
                    Down::Bf16(DeviceBuffer::from_bytes(&down)?)
                };
                let mut up = if parts.len() == 3 {
                    DeviceBuffer::from_bytes(&diagonal([parts[0], parts[1], parts[2]], R * 2))?
                } else if native == "mlp.fc1" {
                    DeviceBuffer::from_bytes(&swap_halves(parts[0]))?
                } else {
                    DeviceBuffer::from_bytes(parts[0])?
                };
                if native == "mlp.fc1" && tensors.is_int8(&key) {
                    up = interleave_swiglu_rows(&up, outputs, rank * 2)?;
                }
                adapters.insert(
                    key,
                    LowRank {
                        down,
                        up,
                        rank,
                        inputs,
                        outputs,
                        scale: 1.0,
                    },
                );
            }
        }
    }
    Ok(Hop { heads, adapters })
}
impl CudaDit {
    pub fn is_ptd(file: &SafeTensors) -> bool {
        file.path()
            .file_name()
            .is_some_and(|s| s == "ptd6.safetensors")
            || file.metadata().iter().any(|(key, _)| key == "ptd_num_hops")
    }
    pub fn install_ptd(&mut self, file: &SafeTensors) -> Result<(), Error> {
        if !valid_grid(file.metadata())
            || file.tensors().len() != 628
            || self.config.layers != 50
            || self.config.refiner_layers != 2
            || !self.config.step_sigmas.is_empty()
            || self.merged
            || self.patched
            || !self.nvfp4.is_empty()
            || self.ptd.is_some()
            || !self.adapters.is_empty()
        {
            return Err(Error::Model(
                "PTD6 requires corrected weights and an unmodified Ref2VA base".into(),
            ));
        }
        let hops = (0..6)
            .map(|h| load_hop(file, self.tensors.get_mut(), h))
            .collect::<Result<Vec<_>, _>>()?;
        self.ptd = Some(Bank { hops, active: None });
        Ok(())
    }
    // The active slot owns the original heads. Always restore them before switching or dropping.
    fn swap_slot(&mut self, h: usize) {
        let hop = &mut self.ptd.as_mut().expect("installed bank").hops[h];
        std::mem::swap(&mut self.adapters, &mut hop.adapters);
        for ((_, key), buf) in HEADS.iter().zip(&mut hop.heads) {
            self.tensors.get_mut().swap_buffer(key, buf);
        }
        self.buffers.get_mut().text = None;
    }
    fn restore_heads(&mut self) {
        if let Some(old) = self.ptd.as_mut().and_then(|b| b.active.take()) {
            self.swap_slot(old);
        }
    }
    pub(super) fn detach_ptd(&mut self) {
        self.restore_heads();
        self.ptd = None;
    }
    pub fn select_ptd_step(&mut self, h: usize, steps: usize, sigma: f32) -> Result<(), Error> {
        if self.ptd.is_none() {
            return Ok(());
        }
        if steps != 6
            || h >= 6
            || sigma != mmh3_core::dit::sampler::Schedule::uniform(6, 12., 3.).video[h]
        {
            return Err(Error::Model("invalid PTD6 step or sigma".into()));
        }
        self.restore_heads();
        self.swap_slot(h);
        self.ptd.as_mut().expect("installed bank").active = Some(h);
        println!(
            "PTD hop {h}: {} adapters + 4 heads/biases",
            self.adapters.len()
        );
        Ok(())
    }
}
