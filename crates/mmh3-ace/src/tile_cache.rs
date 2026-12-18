//! Process-independent cache of the exact LM Q8 bytes consumed by Metal.
//! Opt in with a private MMH3_ACE_CACHE_DIR. The mapped model remains
//! authoritative. Cache I/O failures never prevent ordinary conversion.
use mmh3_core::mapped_file::MappedFile;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) struct TileCache {
    root: PathBuf,
    identity: String,
    hits: AtomicU64,
    misses: AtomicU64,
    failures: AtomicU64,
}

impl TileCache {
    pub fn open(model: &Path) -> Option<Self> {
        let root = std::env::var_os("MMH3_ACE_CACHE_DIR").filter(|s| !s.is_empty())?;
        match Self::new(Path::new(&root), model) {
            Ok(cache) => Some(cache),
            Err(error) => {
                eprintln!("ACE LM cache unavailable, using ordinary conversion: {error}");
                None
            }
        }
    }

    fn new(root: &Path, model: &Path) -> io::Result<Self> {
        let meta = model.metadata()?;
        // Bump the version for changes to rounding, packing or scale encoding.
        let root = root.join(format!("lm-q8-v1-{}-{}", meta.dev(), meta.ino()));
        fs::create_dir_all(&root)?;
        Ok(Self {
            root,
            identity: Self::identity(&meta),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            failures: AtomicU64::new(0),
        })
    }

    fn identity(m: &fs::Metadata) -> String {
        format!(
            "{}:{}:{}:{}:{}:{}:{}",
            m.dev(),
            m.ino(),
            m.len(),
            m.mtime(),
            m.mtime_nsec(),
            m.ctime(),
            m.ctime_nsec()
        )
    }

    pub fn unchanged(&self, path: &Path) -> bool {
        path.metadata()
            .is_ok_and(|m| Self::identity(&m) == self.identity)
    }

    // A checksum binds the payload to the source revision, tensor, geometry
    // and packing mode. Only accept the two layouts understood by Metal.
    pub fn get<T>(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        raw: bool,
        build: impl FnOnce() -> Result<Vec<u8>, String>,
        upload: impl FnOnce(&[u8]) -> Result<T, String>,
    ) -> Result<T, String> {
        let key = format!("{}:{name}:{rows}:{cols}:{raw}", self.identity);
        let seed = crc32fast::hash(key.as_bytes());
        let checksum = |bytes: &[u8]| {
            let mut crc = crc32fast::Hasher::new_with_initial(seed);
            crc.update(bytes);
            crc.finalize().to_le_bytes()
        };
        if !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        {
            return upload(&build()?);
        }
        let path = self.root.join(format!("{name}-{rows}-{cols}-{raw}.bin"));
        let tiles = (rows / 4) * (cols / 1024);
        if let Ok(file) = MappedFile::open(&path) {
            let data = file.as_bytes();
            if let Some((bytes, stored)) = data.split_last_chunk::<4>()
                && (bytes.len() == tiles * 4352 || (!raw && bytes.len() == 2048 + tiles * 4256))
                && checksum(bytes) == *stored
            {
                self.hits.fetch_add(1, Relaxed);
                return upload(bytes);
            }
        }
        self.misses.fetch_add(1, Relaxed);
        let bytes = build()?;
        if let Err(error) = publish(&path, &bytes, checksum(&bytes)) {
            if self.failures.fetch_add(1, Relaxed) == 0 {
                eprintln!("ACE LM cache write failed at {}: {error}", path.display());
            }
        }
        upload(&bytes)
    }
}

impl Drop for TileCache {
    fn drop(&mut self) {
        if std::env::var_os("MMH3_ACE_PROFILE").is_some() {
            eprintln!(
                "LM tile cache hits={} misses={} write_errors={}",
                self.hits.load(Relaxed),
                self.misses.load(Relaxed),
                self.failures.load(Relaxed)
            );
        }
    }
}

// Readers keep their own read-only mappings. A competing writer can
// replace the directory entry but never truncate a live mapping.
fn publish(path: &Path, bytes: &[u8], crc: [u8; 4]) -> io::Result<()> {
    static ID: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        ID.fetch_add(1, Relaxed)
    ));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&tmp)?;
    let result = (|| {
        file.write_all(bytes)?;
        file.write_all(&crc)?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simultaneous_writers_publish_only_complete_tiles() {
        let root = std::env::temp_dir().join(format!("mmh3-writers-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let model = root.join("model");
        fs::write(&model, b"weights").unwrap();
        let cache = TileCache::new(&root, &model).unwrap();
        let barrier = std::sync::Barrier::new(2);
        let len = 2048 + 4256 * 32;
        let writer = || {
            cache
                .get(
                    "q",
                    128,
                    1024,
                    false,
                    || {
                        barrier.wait();
                        Ok(vec![7; len])
                    },
                    |b| Ok(b.len()),
                )
                .unwrap()
        };
        std::thread::scope(|s| {
            let other = s.spawn(writer);
            assert_eq!(writer(), len);
            assert_eq!(other.join().unwrap(), len);
        });
        assert_eq!(fs::read_dir(&cache.root).unwrap().count(), 1);
        let bytes = cache
            .get(
                "q",
                128,
                1024,
                false,
                || panic!("cache miss"),
                |b| Ok(b.to_vec()),
            )
            .unwrap();
        assert_eq!(bytes, vec![7; len]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn reopen_validate_and_rebuild() {
        let root = std::env::temp_dir().join(format!(
            "mmh3-tiles-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let model = root.join("model");
        fs::write(&model, b"source").unwrap();
        let open = || TileCache::new(&root, &model).unwrap();
        let read = |c: &TileCache, value: u8, raw| {
            c.get(
                "test",
                32,
                1024,
                raw,
                || Ok(vec![value; 4352 * 8]),
                |b| Ok(b[0]),
            )
            .unwrap()
        };
        assert_eq!(read(&open(), 1, false), 1);
        let cache = open();
        assert_eq!(read(&cache, 2, false), 1);
        let file = fs::read_dir(&cache.root)
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let mut contents = fs::read(&file).unwrap();
        contents[100] ^= 1;
        fs::write(&file, contents).unwrap();
        assert_eq!(read(&cache, 3, false), 3);
        fs::write(&file, [0]).unwrap();
        assert_eq!(read(&cache, 4, false), 4);
        assert_eq!(read(&cache, 5, true), 5);
        fs::write(&model, b"new source").unwrap();
        assert!(!cache.unchanged(&model));
        assert_eq!(read(&open(), 6, false), 6);
        fs::remove_dir_all(root).unwrap();
    }
}
