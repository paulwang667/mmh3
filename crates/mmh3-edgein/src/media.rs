//! Local stills and sampled H.264 video for the EdgeIn visual encoder.
use anyhow::{Context, Result, ensure};
use image::{DynamicImage, ImageDecoder, ImageReader, Limits, RgbImage};
use mmh3_input::mp4::{Mp4File, VideoTrack};
use mmh3_input_videotoolbox::Decoder;
use std::{path::Path, sync::Arc};

const MAX_BYTES: u64 = 96 << 20;
const MAX_IMAGE_PIXELS: u64 = 24_000_000;
const MAX_VIDEO_PIXELS: usize = 4096 * 2160;
const MAX_FRAMES: usize = 3600;
pub const MAX_SAMPLES: usize = 8;

fn file_size(path: &Path) -> Result<u64> {
    let meta = path
        .metadata()
        .with_context(|| format!("reading {}", path.display()))?;
    ensure!(
        meta.is_file() && (1..=MAX_BYTES).contains(&meta.len()),
        "expected a nonempty local media file up to 96 MiB"
    );
    Ok(meta.len())
}

/// Decode PNG or JPEG and respect the orientation stored by the camera.
pub fn load_image(path: &Path) -> Result<RgbImage> {
    file_size(path)?;
    decode_image(
        ImageReader::open(path)?.with_guessed_format()?,
        MAX_IMAGE_PIXELS,
    )
}

/// A compact inline camera sample for the JSON reader. Bound the size before
/// decoding so the 32-command queue cannot retain full-resolution stills.
pub fn camera_sample(bytes: &[u8]) -> Result<RgbImage> {
    let reader = ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    decode_image(reader, 640 * 480)
}

fn decode_image<R: std::io::BufRead + std::io::Seek>(
    mut reader: ImageReader<R>,
    max_pixels: u64,
) -> Result<RgbImage> {
    let mut limits = Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(256 << 20);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let (w, h) = decoder.dimensions();
    ensure!(
        (1..=max_pixels).contains(&(u64::from(w) * u64::from(h))),
        "expected an image of at most {max_pixels} pixels"
    );
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    Ok(image.into_rgb8())
}

#[derive(Default)]
pub(crate) struct CameraWindow(pub Vec<(f64, Arc<RgbImage>)>);

impl CameraWindow {
    pub fn push(&mut self, seconds: f64, image: RgbImage) -> Result<usize> {
        let (w, h) = image.dimensions();
        ensure!(
            w.min(h) > 0
                && w.max(h) as u64 <= 32 * w.min(h) as u64
                && w as u64 * h as u64 <= 1920 * 1080,
            "invalid camera dimensions"
        );
        ensure!(
            seconds.is_finite()
                && seconds >= 0.
                && self
                    .0
                    .last()
                    .is_none_or(|(t, last)| seconds > *t && last.dimensions() == (w, h)),
            "camera samples require stable size and increasing timestamps"
        );
        if self.0.len() == MAX_SAMPLES {
            self.0.remove(0);
        }
        self.0.push((seconds, Arc::new(image)));
        Ok(self.0.len())
    }
}

// B-frames may be decoded before earlier pictures. Use the same display
// positions as Decoder::take, and keep variable frame durations intact.
fn presentation_times(track: &VideoTrack, positions: &[usize]) -> Result<Vec<f64>> {
    ensure!(
        track.timescale > 0 && !positions.is_empty(),
        "missing video timing"
    );
    let mut times = vec![0.; positions.len()];
    let mut decoded = 0i64;
    for (sample, &position) in track.samples.iter().zip(positions) {
        times[position] = (decoded + i64::from(sample.composition_offset)) as f64;
        decoded += i64::from(sample.duration);
    }
    let start = times[0];
    for time in &mut times {
        *time = (*time - start) / f64::from(track.timescale);
    }
    Ok(times)
}

// Choose the nearest presentation time at each equally spaced target,
// reserving a distinct frame for each remaining target and the last frame.
fn sample_indices(times: &[f64]) -> Vec<usize> {
    if times.len() <= MAX_SAMPLES {
        return (0..times.len()).collect();
    }
    let mut indices = vec![0];
    let last = times.len() - 1;
    for i in 1..MAX_SAMPLES - 1 {
        let target = times[last] * i as f64 / (MAX_SAMPLES - 1) as f64;
        let first = indices[i - 1] + 1;
        let end = times.len() - (MAX_SAMPLES - i);
        let index = (first..=end)
            .min_by(|&a, &b| {
                (times[a] - target)
                    .abs()
                    .total_cmp(&(times[b] - target).abs())
            })
            .unwrap();
        indices.push(index);
    }
    indices.push(last);
    indices
}

/// Sample up to eight frames including both ends of a local H.264 MP4.
/// Timestamps are in seconds relative to the first displayed video frame.
/// Audio is supplied separately through the microphone input.
pub fn load_video(path: &Path) -> Result<Vec<(f64, RgbImage)>> {
    let bytes = file_size(path)?;
    let mut file = Mp4File::open(path).context("opening H.264 MP4")?;
    let track = file.track();
    ensure!(
        (1..=MAX_FRAMES).contains(&track.samples.len()),
        "expected 1..={MAX_FRAMES} video frames"
    );
    ensure!(
        track.samples.iter().all(|s| s.size != 0
            && s.offset
                .checked_add(s.size as u64)
                .is_some_and(|end| end <= bytes)),
        "sample outside video file"
    );
    let positions = track.display_positions();
    let times = presentation_times(track, &positions)?;
    let wanted = sample_indices(&times);
    let mut decoder = Decoder::open(&track.parameter_sets)?;
    let (w, h) = decoder.size();
    ensure!(
        w.is_multiple_of(2)
            && h.is_multiple_of(2)
            && w.checked_mul(h)
                .is_some_and(|n| (1..=MAX_VIDEO_PIXELS).contains(&n)),
        "expected even video dimensions up to {MAX_VIDEO_PIXELS} pixels"
    );

    let mut images = Vec::with_capacity(wanted.len());
    let mut displayed = 0;
    for index in 0..=positions.len() {
        if let Some(&position) = positions.get(index) {
            decoder.feed(&file.access_unit(index)?, position)?;
        } else {
            decoder.flush()?;
        }
        while let Some(nv12) = decoder.take()? {
            if wanted.get(images.len()) == Some(&displayed) {
                let rgb = decoder
                    .to_rgb(&nv12)
                    .data
                    .into_iter()
                    .map(|v| (v * 255.).round() as u8)
                    .collect();
                let image = RgbImage::from_raw(w as u32, h as u32, rgb)
                    .context("invalid decoded RGB frame")?;
                images.push((times[displayed], image));
            }
            displayed += 1;
        }
        // A dropped picture must not make the reorder queue retain an
        // entire movie waiting for a display position that will never arrive.
        ensure!(index < displayed + 24, "video decoder stalled");
    }
    ensure!(displayed == positions.len(), "incomplete video decode");
    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mmh3_input::mp4::Sample;

    #[test]
    fn camera_samples_are_bounded_and_ordered() {
        let mut window = CameraWindow::default();
        for i in 0..12 {
            let count = window.push(i as f64, RgbImage::new(32, 32)).unwrap();
            assert_eq!(count, (i + 1).min(MAX_SAMPLES));
        }
        assert!(window.push(11., RgbImage::new(32, 32)).is_err());
        assert!(window.push(12., RgbImage::new(16, 32)).is_err());
        assert_eq!(window.0[0].0, 4.);
        assert_eq!(window.0.last().unwrap().0, 11.);
    }

    #[test]
    fn timestamps_follow_display_order_with_negative_offsets() -> Result<()> {
        let track = VideoTrack {
            width: 64,
            height: 64,
            timescale: 100,
            parameter_sets: vec![],
            samples: [3, 13, -7]
                .into_iter()
                .map(|offset| Sample {
                    offset: 0,
                    size: 1,
                    duration: 10,
                    composition_offset: offset,
                    keyframe: false,
                })
                .collect(),
        };
        let times = presentation_times(&track, &track.display_positions())?;
        assert_eq!(times, [0., 0.1, 0.2]);
        assert_eq!(sample_indices(&times), [0, 1, 2]);
        Ok(())
    }

    #[test]
    fn variable_rate_sampling_covers_the_whole_clip() {
        let times = [0., 0.1, 0.2, 0.3, 1., 2., 3., 4., 5., 6., 7.];
        assert_eq!(sample_indices(&times), [0, 4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(sample_indices(&[0.]), [0]);
    }
}
