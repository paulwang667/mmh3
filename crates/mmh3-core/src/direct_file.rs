//! File reads that bypass the page cache, for streaming large checkpoints once.
//!
//! A checkpoint read through the page cache stays in memory next to its copy on the GPU, which on
//! unified-memory systems such as GB10 or a Mac holds the weights twice in the same RAM. Direct
//! reads leave nothing behind.

use std::fs::{File, OpenOptions};
use std::io;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// Offsets, lengths and buffer addresses of direct reads are multiples of this.
pub const DIRECT_ALIGNMENT: usize = 4096;

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const O_DIRECT: i32 = 0o200000;
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const O_DIRECT: i32 = 0o40000;
#[cfg(target_os = "linux")]
const POSIX_FADV_DONTNEED: i32 = 4;

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn posix_fadvise(descriptor: i32, offset: i64, length: i64, advice: i32) -> i32;
}

#[cfg(target_os = "macos")]
const F_NOCACHE: i32 = 48;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn fcntl(descriptor: i32, command: i32, ...) -> i32;
}

pub struct DirectFile {
    file: File,
    direct: bool,
}

impl Clone for DirectFile {
    /// Share the same open descriptor via `dup`, so cloned readers keep the
    /// same direct/NOCACHE flags and independent file offsets for pread.
    fn clone(&self) -> Self {
        Self {
            file: self.file.try_clone().expect("dup a GGUF reader"),
            direct: self.direct,
        }
    }
}

/// Whether streamed reads should stay in the page cache (RAM-backed
/// expert store) instead of being dropped after use. On when
/// `MMH3_CACHE_READS` is set, or automatically on RAM-rich machines
/// (total RAM >= 64 GiB) where a multi-tens-of-GiB checkpoint fits in
/// cache with room to spare; `MMH3_NO_CACHE_READS` forces the drop-cache
/// behaviour for small-memory deployments.
pub fn cache_reads_enabled() -> bool {
    if std::env::var_os("MMH3_CACHE_READS").is_some() {
        return true;
    }
    if std::env::var_os("MMH3_NO_CACHE_READS").is_some() {
        return false;
    }
    total_ram_bytes().map_or(false, |ram| ram >= 64 << 30)
}

fn total_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(name: *const u8, oldp: *mut u8, oldlenp: *mut usize, newp: *mut u8, newlen: usize) -> i32;
        }
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: name is NUL-terminated; value/len are valid out params.
        let rc = unsafe {
            sysctlbyname(b"hw.memsize\0".as_ptr(), (&mut value) as *mut u64 as *mut u8,
                         &mut len, std::ptr::null_mut(), 0)
        };
        if rc == 0 { return Some(value); }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                    return Some(kb * 1024);
                }
            }
        }
    }
    None
}

impl DirectFile {
    /// Opens `path` for direct reads, or, where the file system refuses them, for buffered reads
    /// that drop what they read from the page cache on Linux. On macOS the reads bypass the cache
    /// through `F_NOCACHE`, which asks no alignment of them. Other Unix platforms use ordinary
    /// buffered reads.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).open(path)?;
        #[cfg(target_os = "macos")]
        {
            // Ask the kernel not to cache the bytes we read: a streamed checkpoint should not
            // occupy the page cache alongside the device's copy of the weights.
            // MMH3_CACHE_READS opts out (RAM-rich machines keep the file resident).
            // SAFETY: a valid descriptor and a harmless flag with no variadic arguments.
            if !cache_reads_enabled() {
                unsafe {
                    fcntl(file.as_raw_fd(), F_NOCACHE, 1);
                }
            }
        }
        #[cfg(target_os = "linux")]
        {
            // Linux direct I/O is opened with O_DIRECT by the caller that needs it; here we only
            // hint that pages read from this file can be dropped once consumed.
            // MMH3_CACHE_READS opts out: on a machine with RAM to spare the
            // page cache becomes the expert store (reads hit RAM, not SSD).
            // SAFETY: a valid descriptor and a fixed advice value.
            if !cache_reads_enabled() {
                unsafe {
                    posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
                }
            }
        }
        Ok(DirectFile {
            file,
            direct: false,
        })
    }

    /// Open `path` for ordinary buffered reads, for tests and callers that need reads at arbitrary
    /// offsets without direct-I/O alignment.
    pub fn open_buffered(path: &Path) -> io::Result<Self> {
        Ok(DirectFile {
            file: OpenOptions::new().read(true).open(path)?,
            direct: false,
        })
    }

    pub fn is_direct(&self) -> bool {
        self.direct
    }

    /// Fills `buffer` from `offset` and returns the bytes read, fewer only at the end of the file.
    /// For direct reads `offset`, the buffer address and its length must be multiples of
    /// [`DIRECT_ALIGNMENT`].
    pub fn read_at(&self, offset: u64, buffer: &mut [u8]) -> io::Result<usize> {
        let mut filled = 0;
        while filled < buffer.len() {
            let read = self
                .file
                .read_at(&mut buffer[filled..], offset + filled as u64)?;
            if read == 0 {
                break;
            }
            filled += read;
        }
        Ok(filled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_aligned_blocks_to_the_end_of_the_file() {
        let path = std::env::temp_dir().join(format!("mmh3-direct-{}", std::process::id()));
        let contents: Vec<u8> = (0..3 * DIRECT_ALIGNMENT + 100)
            .map(|index| (index % 251) as u8)
            .collect();
        std::fs::write(&path, &contents).unwrap();
        let file = DirectFile::open(&path).unwrap();
        // An aligned buffer: over-allocate and start at the first aligned address.
        let mut storage = vec![0u8; 5 * DIRECT_ALIGNMENT];
        let start = storage.as_ptr().align_offset(DIRECT_ALIGNMENT);
        let buffer = &mut storage[start..start + 4 * DIRECT_ALIGNMENT];
        let read = file.read_at(DIRECT_ALIGNMENT as u64, buffer).unwrap();
        assert_eq!(read, 2 * DIRECT_ALIGNMENT + 100);
        assert_eq!(&buffer[..read], &contents[DIRECT_ALIGNMENT..]);
        std::fs::remove_file(&path).unwrap();
    }
}
