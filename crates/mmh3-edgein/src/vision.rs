//! EdgeIn's 24-layer visual transformer. A temporal pair is one independent
//! attention window. Still images repeat the same frame in both time slots.
use crate::{
    audio::Projection,
    weights::{Linear, Norm, Weights},
};
use anyhow::{Result, ensure};
use image::{
    RgbImage,
    imageops::{FilterType, resize},
};
use mmh3_metal::{Device, ops::Array};
use std::{
    borrow::Borrow,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{Builder, JoinHandle},
    time::Duration,
};

const WIDTH: usize = 1024;
const PATCH: usize = 16;
const INPUT: usize = 3 * 2 * PATCH * PATCH;
const GRID: usize = 48;
const EPS: f32 = 1e-6;

#[derive(Clone)]
pub(crate) struct Visual {
    pub rows: usize,
    pub cols: usize,
    pub seconds: Option<f64>,
    pub data: Arc<[f32]>,
}

struct Block {
    norm1: Norm,
    qkv: Projection,
    out: Projection,
    norm2: Norm,
    up: Projection,
    down: Projection,
}

impl Block {
    fn load(w: &Weights, p: &str) -> Result<Self> {
        let proj = |name: &str, i, o| Projection::visual(w, &format!("{p}.{name}"), i, o);
        Ok(Self {
            norm1: Norm::load(w, &format!("{p}.norm1"), WIDTH)?,
            qkv: proj("attn.qkv", WIDTH, 3 * WIDTH)?,
            out: proj("attn.proj", WIDTH, WIDTH)?,
            norm2: Norm::load(w, &format!("{p}.norm2"), WIDTH)?,
            up: proj("mlp.linear_fc1", WIDTH, 4 * WIDTH)?,
            down: proj("mlp.linear_fc2", 4 * WIDTH, WIDTH)?,
        })
    }

    fn run(&self, x: &Array, angles: &Array) -> Result<Array> {
        let qkv = self.qkv.forward_array(&self.norm1.forward_eps(x, EPS)?)?;
        let part = |i: usize| qkv.slice(0, x.shape()[0], i * WIDTH, WIDTH);
        let q = part(0)?.rope(16, angles)?;
        let k = part(1)?.rope(16, angles)?;
        let attn = q.attention(&k, &part(2)?, 16, 16, false)?;
        let x = self.out.residual(&attn, x)?;
        let up = self.up.gelu_tanh(&self.norm2.forward_eps(&x, EPS)?)?;
        self.down.residual(&up, &x)
    }
}

// Return merged grid dimensions, rounding on the 32-pixel lattice.
fn grid((w, h): (u32, u32), limit: u32) -> Result<(usize, usize)> {
    ensure!(
        w.min(h) > 0 && w.max(h) as u64 <= 200 * w.min(h) as u64,
        "invalid visual aspect ratio"
    );
    let (w, h) = (w as f64 / 32., h as f64 / 32.);
    let area = w.round().max(1.) * h.round().max(1.);
    let (cols, rows) = if area > limit as f64 {
        let scale = (limit as f64 / (w * h)).sqrt();
        ((w * scale).floor(), (h * scale).floor())
    } else if area < 64. {
        let scale = (64. / (w * h)).sqrt();
        ((w * scale).ceil(), (h * scale).ceil())
    } else {
        (w.round(), h.round())
    };
    let (rows, cols) = (rows.max(1.) as usize, cols.max(1.) as usize);
    ensure!(rows * cols <= limit as usize, "visual grid too large");
    Ok((rows, cols))
}

// Merge order is group row, group column, inner row, inner column.
// Within each patch the Conv3d kernel expects C,T,H,W.
fn patches(a: &RgbImage, b: &RgbImage, rows: usize, cols: usize) -> Vec<f32> {
    let mut data = Vec::with_capacity(rows * cols * 4 * INPUT);
    for (y, x) in coordinates(rows, cols) {
        for c in 0..3 {
            for image in [a, b] {
                for dy in 0..PATCH {
                    let start = ((y * PATCH + dy) * cols * 32 + x * PATCH) * 3;
                    for pixel in image.as_raw()[start..start + PATCH * 3].chunks_exact(3) {
                        data.push(pixel[c] as f32 / 127.5 - 1.);
                    }
                }
            }
        }
    }
    data
}

fn coordinates(rows: usize, cols: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..rows * cols * 4).map(move |i| ((i / 4 / cols) * 2 + i / 2 % 2, (i / 4 % cols) * 2 + i % 2))
}

pub(crate) struct Vision {
    patch: Linear,
    positions: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    merge: Projection,
    out: Projection,
}

impl Vision {
    pub fn load(w: &Weights) -> Result<Self> {
        let p = "thinker.model.visual";
        let patch = Linear::new(
            w.device(),
            INPUT,
            WIDTH,
            w.get(
                &format!("{p}.patch_embed.proj.weight"),
                &[WIDTH, 3, 2, PATCH, PATCH],
            )?,
            Some(w.get(&format!("{p}.patch_embed.proj.bias"), &[WIDTH])?),
        )?;
        Ok(Self {
            patch,
            positions: w.get(&format!("{p}.pos_embed.weight"), &[GRID * GRID, WIDTH])?,
            blocks: (0..24)
                .map(|i| Block::load(w, &format!("{p}.blocks.{i}")))
                .collect::<Result<_>>()?,
            norm: Norm::load(w, &format!("{p}.merger.norm"), WIDTH)?,
            merge: Projection::visual(w, &format!("{p}.merger.linear_fc1"), 4 * WIDTH, 4 * WIDTH)?,
            out: Projection::visual(w, &format!("{p}.merger.linear_fc2"), 4 * WIDTH, 2048)?,
        })
    }

    fn positions(&self, rows: usize, cols: usize) -> (Vec<f32>, Vec<f32>) {
        let mut learned = vec![0.; 4 * rows * cols * WIDTH];
        let mut angles = Vec::with_capacity(4 * rows * cols * 32);
        let axis = |i: usize, n: usize| {
            let f = (i * (GRID - 1)) as f32 / (2 * n - 1) as f32;
            let low = f.floor() as usize;
            [(low, 1. - f.fract()), ((low + 1).min(GRID - 1), f.fract())]
        };
        let freq: [f32; 16] = std::array::from_fn(|i| 10000f32.powf(-(i as f32) / 16.));
        for ((y, x), row) in coordinates(rows, cols).zip(learned.chunks_exact_mut(WIDTH)) {
            for (r, wy) in axis(y, rows) {
                for (c, wx) in axis(x, cols) {
                    let start = (r * GRID + c) * WIDTH;
                    for (dst, v) in row.iter_mut().zip(&self.positions[start..]) {
                        *dst += v * (wx * wy);
                    }
                }
            }
            for pos in [y, x] {
                angles.extend(freq.iter().map(|f| pos as f32 * f));
            }
        }
        (learned, angles)
    }

    fn encode(
        &self,
        a: &RgbImage,
        b: &RgbImage,
        seconds: Option<f64>,
        priority: Option<&Priority>,
    ) -> Result<Visual> {
        ensure!(
            a.dimensions() == b.dimensions(),
            "mismatched frame dimensions"
        );
        let limit = if seconds.is_some() { 147456 } else { 400000 };
        let (rows, cols) = grid(a.dimensions(), limit / 1024)?;
        let scale = |img: &RgbImage| {
            resize(
                img,
                cols as u32 * 32,
                rows as u32 * 32,
                FilterType::CatmullRom,
            )
        };
        let second = (!std::ptr::eq(a, b)).then(|| scale(b));
        let first = scale(a);
        let input = patches(&first, second.as_ref().unwrap_or(&first), rows, cols);
        let n = rows * cols;
        if let Some(p) = priority {
            p.wait()?;
        }
        let device = self.patch.device();
        let x = self
            .patch
            .forward_array(&Array::from_f32(device, 4 * n, INPUT, &input)?)?;
        let (pos, angles) = self.positions(rows, cols);
        let mut x = x.add(&Array::from_f32(device, 4 * n, WIDTH, &pos)?)?;
        let angles = Array::from_f32(device, 4 * n, 32, &angles)?;
        for chunk in self.blocks.chunks(if priority.is_some() { 1 } else { 3 }) {
            if let Some(p) = priority {
                p.wait()?;
            }
            for block in chunk {
                x = block.run(&x, &angles)?;
            }
            device.submit()?;
        }
        if let Some(p) = priority {
            p.wait()?;
        }
        let merged = self.norm.forward_eps(&x, EPS)?.reshape(n, 4 * WIDTH)?;
        let data = self
            .out
            .forward_array(&self.merge.gelu(&merged)?)?
            .to_f32()?;
        ensure!(
            data.len() == n * 2048 && data.iter().all(|v| v.is_finite()),
            "invalid visual features"
        );
        Ok(Visual {
            rows,
            cols,
            seconds,
            data: data.into(),
        })
    }
}

// Speculation runs on the otherwise idle speaker queue. The microphone
// never waits for a camera block. Only a turn boundary joins the worker.
#[derive(Default)]
struct Priority {
    listening: AtomicBool,
    cancelled: AtomicBool,
}

impl Priority {
    fn wait(&self) -> Result<()> {
        while self.listening.load(Ordering::Acquire) && !self.cancelled.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(1));
        }
        ensure!(
            !self.cancelled.load(Ordering::Acquire),
            "camera preparation cancelled"
        );
        Ok(())
    }
}

type Pair = [Arc<RgbImage>; 2];
struct Prepared {
    pair: Pair,
    features: Visual,
}

type Task = JoinHandle<(Option<Vision>, Option<Prepared>)>;

pub(crate) struct Pipeline {
    path: PathBuf,
    device: Device,
    model: Option<Vision>,
    task: Option<Task>,
    priority: Arc<Priority>,
    prepared: Vec<Prepared>,
    prefetch_failed: bool,
}

impl Pipeline {
    pub fn new(path: PathBuf, device: Device) -> Self {
        Self {
            path,
            device,
            model: None,
            task: None,
            priority: Arc::default(),
            prepared: Vec::new(),
            prefetch_failed: false,
        }
    }

    pub fn listening(&self, busy: bool) {
        self.priority.listening.store(busy, Ordering::Release);
    }

    pub fn clear(&mut self) {
        self.priority.cancelled.store(true, Ordering::Release);
        self.prepared.clear();
        self.prefetch_failed = false;
    }

    fn collect(&mut self) {
        if let Some(task) = self.task.take() {
            // Missing speculative results (including a worker error) fall
            // back to normal synchronous encoding with full error reporting.
            match task.join() {
                Ok((model, result)) => {
                    self.model = model;
                    if !self.priority.cancelled.load(Ordering::Acquire) {
                        self.prefetch_failed = self.model.is_none();
                        if let Some(result) = result {
                            self.prepared.push(result);
                        }
                    }
                }
                Err(_) => self.prefetch_failed = true,
            }
        }
    }

    pub fn prefetch(&mut self, frames: &[(f64, Arc<RgbImage>)]) {
        if frames.is_empty() || self.task.as_ref().is_some_and(|t| !t.is_finished()) {
            return;
        }
        self.collect();
        // A failing checkpoint must not trigger a new load on every frame.
        if self.prefetch_failed {
            return;
        }
        // Retain only pairs that can still occur in the eight-frame window.
        self.prepared
            .retain(|entry| frames.iter().any(|(_, f)| Arc::ptr_eq(&entry.pair[0], f)));
        let next = frames
            .chunks_exact(2)
            .find(|pair| {
                !self
                    .prepared
                    .iter()
                    .any(|entry| entry.pair[0] == pair[0].1 && entry.pair[1] == pair[1].1)
            })
            .map(|pair| [pair[0].1.clone(), pair[1].1.clone()]);
        if next.is_none() && self.model.is_some() {
            return;
        }
        let path = self.path.clone();
        let device = self.device.clone();
        let mut model = self.model.take();
        self.priority = Arc::default();
        let priority = self.priority.clone();
        self.task = Builder::new()
            .name("edgein-vision".into())
            .spawn(move || {
                if model.is_none() {
                    model = Weights::open(&path, &device)
                        .and_then(|w| Vision::load(&w))
                        .ok();
                }
                let result = next.and_then(|pair| {
                    let features = model
                        .as_ref()?
                        .encode(&pair[0], &pair[1], Some(0.), Some(&priority))
                        .ok()?;
                    Some(Prepared { pair, features })
                });
                (model, result)
            })
            .ok();
        self.prefetch_failed = self.task.is_none();
    }

    fn load(&mut self) -> Result<()> {
        self.collect();
        if self.model.is_none() {
            self.model = Some(Vision::load(&Weights::open(&self.path, &self.device)?)?);
        }
        Ok(())
    }

    pub fn image(&mut self, image: &RgbImage) -> Result<Visual> {
        self.load()?;
        self.model
            .as_ref()
            .unwrap()
            .encode(image, image, None, None)
    }

    pub fn video<T: Borrow<RgbImage>>(&mut self, frames: &[(f64, T)]) -> Result<Vec<Visual>> {
        self.load()?;
        let model = self.model.as_ref().unwrap();
        let mut result: Vec<Visual> = Vec::new();
        let pairs = frames.chunks(2);
        for (i, pair) in pairs.clone().enumerate() {
            let a = pair[0].1.borrow();
            let b = pair.last().unwrap().1.borrow();
            let seconds = Some(pair[0].0 * 0.5 + pair.last().unwrap().0 * 0.5);
            // Vision attention is confined to one pair. Reuse only identical
            // RGB inputs, and keep every timestamp and every Thinker row.
            let cached = self
                .prepared
                .iter()
                .find(|p| p.pair[0].as_ref() == a && p.pair[1].as_ref() == b)
                .map(|p| &p.features)
                .or_else(|| {
                    pairs
                        .clone()
                        .take(i)
                        .position(|p| p[0].1.borrow() == a && p.last().unwrap().1.borrow() == b)
                        .map(|j| &result[j])
                });
            let mut features = match cached {
                Some(v) => v.clone(),
                None => model.encode(a, b, seconds, None)?,
            };
            features.seconds = seconds;
            result.push(features);
        }
        Ok(result)
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.clear();
        self.collect();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn cancelled_work_never_waits_for_microphone() {
        let priority = Priority::default();
        priority.wait().unwrap();
        priority.listening.store(true, Ordering::Release);
        priority.cancelled.store(true, Ordering::Release);
        assert!(priority.wait().is_err());
    }

    #[test]
    fn temporal_rgb_order_and_spatial_merge() {
        assert_eq!(
            coordinates(1, 2).collect::<Vec<_>>(),
            [
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 3)
            ]
        );
        let a = RgbImage::from_fn(64, 32, |x, y| {
            Rgb([
                if x < 16 { 255 } else { 0 },
                if y < 16 { 0 } else { 255 },
                255,
            ])
        });
        let b = RgbImage::from_pixel(64, 32, Rgb([0, 255, 0]));
        let pixels = patches(&a, &b, 1, 2);
        assert_eq!(pixels.len(), 8 * INPUT);
        assert_eq!(
            std::array::from_fn::<_, 6, _>(|i| pixels[i * 256]),
            [1., -1., -1., 1., 1., -1.]
        );
        assert_eq!(pixels[INPUT], -1.);
        assert_eq!(pixels[2 * INPUT + 512], 1.);
    }

    #[test]
    fn visual_grids_bound_prefill() {
        assert_eq!(grid((32, 32), 390).unwrap(), (8, 8));
        assert_eq!(grid((256, 256), 390).unwrap(), (8, 8));
        assert_eq!(grid((4096, 4096), 144).unwrap(), (12, 12));
        for size in [(3840, 2160), (1920, 1080), (192, 108), (1200, 1600)] {
            let (h, w) = grid(size, 390).unwrap();
            assert!((64..=390).contains(&(h * w)));
        }
        assert!(grid((300, 1), 390).is_err());
        assert!(grid((0, 0), 390).is_err());
    }
}
