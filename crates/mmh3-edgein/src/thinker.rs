use crate::{heads::rms, vision::Visual};
use anyhow::{Context, Error, Result, ensure};
use mmh3_ace::{
    cpu_ops::add_in_place,
    edgein::{WEIGHT_PREFIX, load_text_config},
    lm_metal::{AcousticStack, BlockSnapshot, LmMetal},
    text::load_hf_tokenizer,
};
use mmh3_core::tokenizer::Tokenizer;
use mmh3_metal::{Device, ops::Array};
use std::path::Path;

const USER: &str = "<|im_start|>user\n";
const WIDTH: usize = 2048;
const TAPS: [usize; 3] = [7, 9, 11];
const EOS: u32 = 248046;
const ACOUSTIC_LAYERS: usize = 8;

/// The listening queue shares immutable Q8 pages with the Thinker.
/// It owns its prefix, recurrent workspace and all Metal bindings.
pub(crate) struct AcousticModel {
    stack: AcousticStack,
}

impl AcousticModel {
    pub fn classify(&mut self, audio: &Array) -> Result<Array> {
        ensure!(
            audio.shape() == [48, WIDTH],
            "invalid acoustic embedding count"
        );
        self.stack.classify(audio).map_err(Error::msg)
    }
}

// A 1–15 row remainder would fall back to the small-batch Q8 kernel.
// Move 16 rows into that remainder while keeping the same block count.
fn prefill_rows(left: usize) -> usize {
    match left {
        65..=79 => 48,
        _ => left.min(64),
    }
}
pub(crate) struct Tip {
    pos: usize,
    visual_extra: usize,
    cache: BlockSnapshot,
}
pub(crate) struct Candidate {
    pub first: Vec<Vec<f32>>,
    pub last: Vec<Vec<f32>>,
    pub suffix: Vec<Vec<f32>>,
    pub hidden: Vec<f32>,
}

pub(crate) struct Thinker {
    lm: LmMetal,
    tokenizer: Tokenizer,
    pos: usize,
    visual_extra: usize,
    prefix: Vec<f32>,
    suffix: Vec<f32>,
    closer: Vec<u32>,
}

impl Thinker {
    pub fn open(
        path: &Path,
        device: Device,
        special: &[f32],
        listener: Device,
    ) -> Result<(Self, AcousticModel)> {
        let cfg = load_text_config(&path.join("config.json")).map_err(Error::msg)?;
        ensure!(
            cfg.hidden_size == WIDTH && cfg.num_layers == 24 && cfg.vocab_size == 248320,
            "expected EdgeIn-Omni-2B Thinker"
        );
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
        let system = config["duplex_config"]["reply_prompt"]
            .as_str()
            .context("missing reply_prompt")?;
        let qa = config["qa_prompt"].as_str().context("missing qa_prompt")?;
        let tokenizer = load_hf_tokenizer(&path.join("tokenizer.json")).map_err(Error::msg)?;
        let weights = path.join("model-lm-0.safetensors");
        let (lm, acoustic) = LmMetal::open_plain_pair(
            device,
            listener,
            &weights,
            cfg,
            WEIGHT_PREFIX,
            ACOUSTIC_LAYERS,
        )
        .map_err(Error::msg)?;
        lm.prime_embed().map_err(Error::msg)?;
        let mut prefix = tokenizer.encode(USER);
        prefix.push(248070);
        let mut suffix = vec![248071];
        suffix.extend(tokenizer.encode(&format!(
            "\n{qa}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )));
        let mut prefix = embed(&lm, &prefix)?;
        let n = prefix.len();
        add_in_place(&mut prefix[n - WIDTH..], &special[..WIDTH]);
        let mut suffix = embed(&lm, &suffix)?;
        add_in_place(&mut suffix[..WIDTH], &special[WIDTH..2 * WIDTH]);
        let closer = tokenizer.encode("<|im_end|>\n");
        let system = tokenizer.encode(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
        let prompt = Array::from_f32(&acoustic.device, prefix.len() / WIDTH, WIDTH, &prefix)?;
        let acoustic = AcousticModel {
            stack: acoustic.into_acoustic(&prompt).map_err(Error::msg)?,
        };
        let mut model = Self {
            lm,
            tokenizer,
            pos: 0,
            visual_extra: 0,
            prefix,
            suffix,
            closer,
        };
        model.append(&system)?;
        Ok((model, acoustic))
    }

    pub fn snapshot(&self) -> Result<Tip> {
        Ok(Tip {
            pos: self.pos,
            visual_extra: self.visual_extra,
            cache: self.lm.snapshot().map_err(Error::msg)?,
        })
    }

    pub fn restore(&mut self, tip: &Tip) -> Result<()> {
        self.lm.restore_copy(&tip.cache).map_err(Error::msg)?;
        self.pos = tip.pos;
        self.visual_extra = tip.visual_extra;
        Ok(())
    }

    fn append(&mut self, ids: &[u32]) -> Result<()> {
        for chunk in ids.chunks(64) {
            self.lm
                .forward_block(
                    self.pos,
                    &chunk.iter().copied().map(u64::from).collect::<Vec<_>>(),
                    &[],
                )
                .map_err(Error::msg)?;
            self.pos += chunk.len();
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<()> {
        self.append(&self.closer.clone())
    }

    pub fn truncate(&mut self, tip: &Tip, heard: &[u32]) -> Result<()> {
        self.restore(tip)?;
        self.append(heard)?;
        self.finish()
    }

    fn check_room(&self, n: usize) -> Result<()> {
        ensure!(
            self.pos + self.visual_extra + n <= 16384,
            "session context exhausted"
        );
        Ok(())
    }

    // The KV cache stores every patch, while the next text position follows
    // the largest spatial coordinate. Rollback must restore both counters.
    pub fn stage_visual(&mut self, visual: &[Visual]) -> Result<Tip> {
        let live = self.snapshot()?;
        let staged = self.visual_prefix(visual).and_then(|_| self.snapshot());
        self.restore(&live)?;
        staged
    }

    fn visual_prefix(&mut self, visual: &[Visual]) -> Result<()> {
        let user = self.tokenizer.encode(USER);
        self.check_room(user.len())?;
        self.append(&user)?;
        for v in visual {
            let count = v.rows * v.cols;
            let mut header = v
                .seconds
                .map(|t| self.tokenizer.encode(&format!("<{t:.1} seconds>")))
                .unwrap_or_default();
            header.push(248053);
            self.check_room(header.len() + count + 1)?;
            self.append(&header)?;
            let mut start = 0;
            while start < count {
                let end = start + prefill_rows(count - start);
                let coords = (start..end)
                    .map(|i| [self.pos, self.pos + i / v.cols, self.pos + i % v.cols])
                    .collect::<Vec<_>>();
                self.lm
                    .append_visual(&v.data[start * WIDTH..end * WIDTH], &coords)
                    .map_err(Error::msg)?;
                start = end;
            }
            let span = v.rows.max(v.cols);
            self.pos += span;
            self.visual_extra += count - span;
            self.append(&[248054])?;
        }
        Ok(())
    }

    pub fn validate_prompt(text: &str) -> Result<()> {
        ensure!(!text.trim().is_empty(), "empty prompt");
        ensure!(
            !text.contains("<|") && !text.contains("<think>") && !text.contains("</think>"),
            "reserved chat marker"
        );
        Ok(())
    }

    pub fn prompt(&mut self, text: &str, visual: Option<&Tip>, reserve: usize) -> Result<Vec<f32>> {
        let chat = mmh3_ace::edgein::chat_prompt(text, None);
        let body = if let Some(tip) = visual {
            self.restore(tip)?;
            chat.strip_prefix(USER)
                .context("unexpected user template")?
        } else {
            chat.as_str()
        };
        let ids = self.tokenizer.encode(body);
        self.check_room(ids.len() + reserve + self.closer.len())?;
        let mut rest = ids.as_slice();
        loop {
            let (part, tail) = rest.split_at(prefill_rows(rest.len()));
            let input = embed(&self.lm, part)?;
            let (mut rows, _) = self
                .lm
                .forward_embeddings(self.pos, &input, &[])
                .map_err(Error::msg)?;
            self.pos += part.len();
            if tail.is_empty() {
                return rows.pop().context("missing prompt output");
            }
            rest = tail;
        }
    }

    pub fn visual_audio(
        &mut self,
        visual: &Tip,
        audio: &[f32],
        reserve: usize,
    ) -> Result<Vec<f32>> {
        self.restore(visual)?;
        // USER has already been appended. Keep the learned audio-start embedding.
        let start = &self.prefix[self.prefix.len() - WIDTH..];
        let input = [start, audio, self.suffix.as_slice()].concat();
        let n = input.len() / WIDTH;
        self.check_room(n + reserve + self.closer.len())?;
        let mut offset = 0;
        loop {
            let end = offset + prefill_rows(n - offset);
            let (mut rows, _) = self
                .lm
                .forward_embeddings(self.pos, &input[offset * WIDTH..end * WIDTH], &[])
                .map_err(Error::msg)?;
            self.pos += end - offset;
            if end == n {
                return rows.pop().context("missing visual audio output");
            }
            offset = end;
        }
    }

    pub fn candidate(&mut self, audio: &[f32], reserve: usize) -> Result<Candidate> {
        ensure!(
            !audio.is_empty() && audio.len().is_multiple_of(WIDTH),
            "invalid conversation audio"
        );
        let n = (self.prefix.len() + audio.len() + self.suffix.len()) / WIDTH;
        self.check_room(n + reserve + self.closer.len())?;
        // Causal attention lets the final audio rows and reply prompt share
        // one forward pass. Locate the decision taps in the combined input.
        let first_audio = self.prefix.len() / WIDTH;
        let last_audio = first_audio + audio.len() / WIDTH - 1;
        let input = [self.prefix.as_slice(), audio, self.suffix.as_slice()].concat();
        let mut first = Vec::new();
        let mut last = Vec::new();
        let mut offset = 0;
        loop {
            let end = offset + prefill_rows(n - offset);
            let part = &input[offset * WIDTH..end * WIDTH];
            let (mut rows, taps) = self
                .lm
                .forward_embeddings(self.pos, part, &TAPS)
                .map_err(Error::msg)?;
            self.pos += end - offset;
            for (index, target) in [(first_audio, &mut first), (last_audio, &mut last)] {
                if (offset..end).contains(&index) {
                    target.extend(taps.iter().map(|layer| layer[index - offset].clone()));
                }
            }
            if end == n {
                return Ok(Candidate {
                    first,
                    last,
                    suffix: last_rows(taps),
                    hidden: rows.pop().unwrap(),
                });
            }
            offset = end;
        }
    }

    pub fn text(&self, ids: &[u32]) -> String {
        self.tokenizer
            .decode(ids)
            .trim_end_matches('\u{fffd}')
            .to_owned()
    }

    pub fn next(&mut self, hidden: &mut Vec<f32>) -> Result<Option<(u32, Vec<f32>)>> {
        let id = self.lm.greedy_token(hidden).map_err(Error::msg)?;
        if id as u32 == EOS {
            return Ok(None);
        }
        let embedding = self.lm.embedding(id as u64).map_err(Error::msg)?;
        let (mut rows, taps) = self
            .lm
            .forward_embeddings(self.pos, &embedding, &[15])
            .map_err(Error::msg)?;
        self.pos += 1;
        *hidden = rows.pop().unwrap();
        let mut features = rms(&embedding);
        features.extend(rms(&taps[0][0]));
        features.extend(rms(hidden));
        Ok(Some((id as u32, features)))
    }
}

fn embed(lm: &LmMetal, ids: &[u32]) -> Result<Vec<f32>> {
    let mut values = Vec::with_capacity(ids.len() * WIDTH);
    for &id in ids {
        values.extend(lm.embedding(id.into()).map_err(Error::msg)?);
    }
    Ok(values)
}

fn last_rows(taps: Vec<Vec<Vec<f32>>>) -> Vec<Vec<f32>> {
    taps.into_iter()
        .map(|mut rows| rows.pop().unwrap())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_avoids_short_tail_batches() {
        assert_eq!(prefill_rows(23), 23);
        assert_eq!(prefill_rows(64), 64);
        for total in 65..=256 {
            let mut left = total;
            let mut steps = 0;
            while left > 0 {
                let take = prefill_rows(left);
                assert!((16..=64).contains(&take));
                left -= take;
                steps += 1;
            }
            assert_eq!(steps, total.div_ceil(64));
        }
    }

    #[test]
    #[ignore = "requires Metal and local EdgeIn weights"]
    fn independent_queue_matches_every_acoustic_row() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/edgein");
        let primary = Device::new()?;
        let listener = Device::new()?;
        let (model, mut acoustic) = Thinker::open(
            &path,
            primary.clone(),
            &vec![0.; 3 * WIDTH],
            listener.clone(),
        )?;
        let prefix = Array::from_f32(&primary, 4, WIDTH, &model.prefix)?;
        let mut replay = None;
        for start in [500, 724, 500] {
            let ids: Vec<_> = (start..start + 48).collect();
            let audio = embed(&model.lm, &ids)?;
            let combined = Array::concat(
                &[
                    prefix.clone(),
                    Array::from_f32(&primary, 48, WIDTH, &audio)?,
                ],
                false,
            )?;
            let reference = model
                .lm
                .classify_window_array(&combined, ACOUSTIC_LAYERS)
                .map_err(Error::msg)?
                .slice(4, 48, 0, WIDTH)?;
            let window = Array::from_f32(&listener, 48, WIDTH, &audio)?;
            let parallel = acoustic.classify(&window)?;
            let expected = reference.to_f32()?;
            let actual = parallel.to_f32()?;
            assert_eq!(expected.len(), 48 * WIDTH);
            assert_eq!(actual.len(), expected.len());
            for (i, (x, y)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "acoustic row {}, column {}",
                    i / WIDTH,
                    i % WIDTH
                );
            }
            replay = Some((window, expected));
        }
        // The second queue retains the shared pages after the text model
        // and its device have gone away.
        drop(model);
        drop(prefix);
        drop(primary);
        let (window, expected) = replay.unwrap();
        assert_eq!(acoustic.classify(&window)?.to_f32()?, expected);
        Ok(())
    }

    #[test]
    #[ignore = "requires Metal and local EdgeIn weights"]
    fn joint_prefill_matches_split_decision_taps() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/edgein");
        let device = Device::new()?;
        let (mut model, _) = Thinker::open(&path, device.clone(), &vec![0.; 3 * WIDTH], device)?;
        let tip = model.snapshot()?;
        let prefix_rows = model.prefix.len() / WIDTH;
        for audio_rows in [26, 48, 66] {
            let ids: Vec<_> = (0..audio_rows).map(|i| 500 + i as u32).collect();
            let audio = embed(&model.lm, &ids)?;
            let start = std::time::Instant::now();
            let mut input = model.prefix.clone();
            input.extend_from_slice(&audio);
            let mut first = vec![];
            let mut last = vec![];
            for chunk in input.chunks(64 * WIDTH) {
                let (_, taps) = model
                    .lm
                    .forward_embeddings(model.pos, chunk, &TAPS)
                    .map_err(Error::msg)?;
                model.pos += chunk.len() / WIDTH;
                if first.is_empty() {
                    first = taps.iter().map(|x| x[prefix_rows].clone()).collect();
                }
                last = last_rows(taps);
            }
            let (rows, suffix) = model
                .lm
                .forward_embeddings(model.pos, &model.suffix, &TAPS)
                .map_err(Error::msg)?;
            let pos = model.pos + model.suffix.len() / WIDTH;
            let reference = [
                first,
                last,
                last_rows(suffix),
                vec![rows.last().unwrap().clone()],
            ];
            let split = start.elapsed();
            model.restore(&tip)?;
            let start = std::time::Instant::now();
            let candidate = model.candidate(&audio, 32)?;
            eprintln!(
                "{audio_rows} audio rows: split {split:?}, joint {:?}",
                start.elapsed()
            );
            assert_eq!(model.pos, pos);
            let actual = [
                candidate.first,
                candidate.last,
                candidate.suffix,
                vec![candidate.hidden],
            ];
            for (a, b) in actual.iter().zip(reference) {
                assert_eq!(a.len(), b.len());
                for (observed, expected) in a.iter().zip(b) {
                    assert_eq!(observed.len(), WIDTH);
                    assert_eq!(expected.len(), WIDTH);
                    for (x, y) in observed.iter().zip(expected) {
                        assert!((x - y).abs() < 1e-3, "{audio_rows} audio rows: {x} vs {y}");
                    }
                }
            }
            model.restore(&tip)?;
        }
        Ok(())
    }
}
