//! Bounded CPU caches of per-picture CUDA results. Never retain GPU allocations,
//! joint prompt states, or the noise drawn from a request's random stream.
use mmh3_core::{picture::Picture, safetensors::SafeTensors, tensor::Tensor};
use mmh3_cuda::{DeviceBuffer, vision::VisionEmbeddings};
use std::collections::VecDeque;
use std::error::Error;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex};

struct Entry<T> {
    model: u64,
    picture: Picture,
    value: Arc<T>,
    bytes: usize,
}

struct Cache<T> {
    entries: VecDeque<Entry<T>>,
    used: usize,
    limit: usize,
}

impl<T> Cache<T> {
    const fn new(limit: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            used: 0,
            limit,
        }
    }

    // References have already been resized. Compare their exact RGB pixels and
    // dimensions, independent of upload paths, original encoding and slot order.
    fn take(&mut self, model: u64, picture: &Picture) -> Option<Entry<T>> {
        let i = self
            .entries
            .iter()
            .position(|e| e.model == model && e.picture == *picture)?;
        self.entries.remove(i)
    }

    fn get(&mut self, model: u64, picture: &Picture) -> Option<Arc<T>> {
        let hit = self.take(model, picture)?;
        let value = Arc::clone(&hit.value);
        self.entries.push_front(hit);
        Some(value)
    }

    fn put(&mut self, model: u64, picture: &Picture, value: T, bytes: usize) {
        let bytes = bytes + picture.pixels.len();
        if bytes > self.limit {
            return;
        }
        if let Some(old) = self.take(model, picture) {
            self.used -= old.bytes;
        }
        while self.used + bytes > self.limit {
            self.used -= self.entries.pop_back().expect("accounted entry").bytes;
        }
        self.used += bytes;
        self.entries.push_front(Entry {
            model,
            picture: picture.clone(),
            value: Arc::new(value),
            bytes,
        });
    }
}

struct HostVision {
    merged: Vec<f32>,
    deepstack: Vec<Vec<f32>>,
    tokens: usize,
}

static VISION: Mutex<Cache<HostVision>> = Mutex::new(Cache::new(448 << 20));
static LATENTS: Mutex<Cache<Tensor>> = Mutex::new(Cache::new(64 << 20));

pub struct Batch<'a> {
    pictures: &'a [Picture],
    model: u64,
    hits: usize,
}

impl<'a> Batch<'a> {
    pub fn new(file: &SafeTensors, pictures: &'a [Picture]) -> Self {
        let mut identity = std::collections::hash_map::DefaultHasher::new();
        let enabled = !pictures.is_empty()
            && crate::generation::keeps_models()
            && std::env::var_os("MMH3_DISABLE_REFERENCE_CACHE").is_none();
        let pictures = if enabled
            && let Ok(metadata) = file.path().metadata()
            && let Ok(modified) = metadata.modified()
        {
            file.path().hash(&mut identity);
            modified.hash(&mut identity);
            crate::worker::digest(file).hash(&mut identity);
            pictures
        } else {
            &[]
        };
        Self {
            pictures,
            model: identity.finish(),
            hits: 0,
        }
    }

    pub fn report(&self, kind: &str) {
        if !self.pictures.is_empty() {
            println!(
                "reference cache {kind}: {}/{} hits",
                self.hits,
                self.pictures.len()
            );
        }
    }

    pub fn vision(
        &mut self,
        i: usize,
        encode: impl FnOnce() -> Result<VisionEmbeddings, Box<dyn Error>>,
    ) -> Result<VisionEmbeddings, Box<dyn Error>> {
        let Some(picture) = self.pictures.get(i) else {
            return encode();
        };
        let hit = VISION.lock().unwrap().get(self.model, picture);
        if let Some(v) = hit {
            self.hits += 1;
            return Ok(VisionEmbeddings {
                merged: DeviceBuffer::from_f32(&v.merged)?,
                deepstack: v
                    .deepstack
                    .iter()
                    .map(|b| DeviceBuffer::from_f32(b))
                    .collect::<Result<_, _>>()?,
                tokens: v.tokens,
            });
        }
        let v = encode()?;
        let bytes = v.merged.bytes() + v.deepstack.iter().map(DeviceBuffer::bytes).sum::<usize>();
        let host = HostVision {
            merged: v.merged.to_f32()?,
            deepstack: v
                .deepstack
                .iter()
                .map(DeviceBuffer::to_f32)
                .collect::<Result<_, _>>()?,
            tokens: v.tokens,
        };
        VISION.lock().unwrap().put(self.model, picture, host, bytes);
        Ok(v)
    }

    pub fn latent(
        &mut self,
        i: usize,
        encode: impl FnOnce() -> Result<Tensor, Box<dyn Error>>,
    ) -> Result<Tensor, Box<dyn Error>> {
        let Some(picture) = self.pictures.get(i) else {
            return encode();
        };
        let hit = LATENTS.lock().unwrap().get(self.model, picture);
        if let Some(v) = hit {
            self.hits += 1;
            return Ok((*v).clone());
        }
        let v = encode()?;
        LATENTS
            .lock()
            .unwrap()
            .put(self.model, picture, v.clone(), v.data.len() * 4);
        Ok(v)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ref2va_cache_checks_pixels_geometry_and_model_and_evicts_by_bytes() {
        let pic = |c| Picture {
            width: 2,
            height: 1,
            pixels: vec![c; 6],
        };
        let mut cache = Cache::new(20);
        cache.put(1, &pic(1), 101, 4);
        cache.put(1, &pic(2), 102, 4);
        assert!(cache.get(2, &pic(1)).is_none());
        assert!(
            cache
                .get(
                    1,
                    &Picture {
                        width: 1,
                        height: 2,
                        ..pic(1)
                    }
                )
                .is_none()
        );
        assert!(cache.get(1, &pic(3)).is_none());
        assert_eq!(*cache.get(1, &pic(1)).unwrap(), 101);
        cache.put(1, &pic(3), 103, 4);
        assert!(cache.get(1, &pic(2)).is_none());
        cache.put(1, &pic(1), 104, 4);
        cache.put(1, &pic(4), 105, 15);
        assert!(cache.get(1, &pic(4)).is_none());
        assert_eq!(*cache.get(1, &pic(1)).unwrap(), 104);
        assert_eq!(*cache.get(1, &pic(3)).unwrap(), 103);
        assert_eq!(cache.used, 20);
    }
}
