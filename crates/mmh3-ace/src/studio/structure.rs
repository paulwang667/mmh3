//! Non-destructive edits of a timed take. Positions are one-based.
use super::{
    Arrangement, Cancellation, Edit, MAX_CODES, MUSIC_TOKEN_RATE_HZ, Result, STRIDE, Section, Take,
    code_index,
};
use serde::{Deserialize, Serialize};

/// Each operation addresses the result of the previous operation. A move
/// uses its final position after the original slot has been removed.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
pub enum StructureOp {
    Delete { section: usize },
    Move { section: usize, at: usize },
    Copy { section: usize, at: usize },
}

fn index(n: usize, len: usize) -> Result<usize> {
    if n == 0 || n > len {
        return Err(format!("section position {n} outside 1..={len}"));
    }
    Ok(n - 1)
}

impl Take {
    fn timed(&self) -> Result<&Arrangement> {
        self.arrangement()
            .filter(|a| !a.sections.is_empty())
            .ok_or_else(|| "a timed take is required".into())
    }

    // Validate the entire batch before allocating any output audio.
    fn order(&self, operations: &[StructureOp]) -> Result<Vec<usize>> {
        use StructureOp::*;
        if operations.is_empty() {
            return Err("supply at least one structure operation".into());
        }
        let a = self.timed()?;
        let ranges = a.ranges()?;
        let mut order: Vec<_> = (0..ranges.len()).collect();
        for op in operations {
            match *op {
                Delete { section } => {
                    if order.len() == 1 {
                        return Err("cannot delete the last section".into());
                    }
                    order.remove(index(section, order.len())?);
                }
                Move { section, at } => {
                    let pos = index(at, order.len())?;
                    let item = order.remove(index(section, order.len())?);
                    order.insert(pos, item);
                }
                Copy { section, at } => {
                    if order.len() >= 64 {
                        return Err("at most 64 sections per song".into());
                    }
                    let item = order[index(section, order.len())?];
                    order.insert(index(at, order.len() + 1)?, item);
                }
            }
        }
        let total: usize = order.iter().map(|&i| ranges[i].len()).sum();
        if !(2..=MAX_CODES).contains(&total) {
            return Err("result must be 0.08..600 seconds".into());
        }
        Ok(order)
    }

    pub fn validate_structure(&self, operations: &[StructureOp]) -> Result<()> {
        self.order(operations).map(|_| ())
    }

    /// Copy whole sections including both PCM channels, without fades or inference.
    pub fn arrange(&self, operations: &[StructureOp], cancel: &Cancellation) -> Result<Take> {
        let order = self.order(operations)?;
        let timeline = self.timed()?;
        let ranges = timeline.ranges()?;
        let mut info = self.info.clone();
        let mut pcm = Vec::new();
        info.codes.clear();
        let mut a = timeline.clone();
        a.sections.clear();
        for i in order {
            if cancel.cancelled() {
                return Err("generation cancelled".into());
            }
            let r = &ranges[i];
            info.codes.extend_from_slice(&self.codes()[r.clone()]);
            pcm.extend_from_slice(&self.pcm()[r.start * STRIDE..r.end * STRIDE]);
            a.sections.push(timeline.sections[i].clone());
        }
        let duration = info.codes.len() as f64 / MUSIC_TOKEN_RATE_HZ;
        a.validate(Some(duration), false)?;
        info.condition.duration_seconds = duration;
        info.condition.lyrics = a.lyrics().ok_or("empty arrangement")?;
        info.prompt = Some(self.prompt().to_owned());
        info.condition.caption = a.caption(self.prompt(), None);
        info.arrangement = Some(a);
        info.plan.clear();
        info.loudness = None;
        info.pcm_crc32 = None;
        Ok(Take { info, pcm })
    }

    /// Insert before the given position, or append at N+1. Only the new
    /// interval is synthesized. References address the original timeline.
    pub fn insert(&self, at: usize, mut section: Section) -> Result<Edit<'_>> {
        let a = self.timed()?;
        let pos = index(at, a.sections.len() + 1)?;
        if a.sections.len() >= 64 {
            return Err("at most 64 sections per song".into());
        }
        section.resolve_melody(&a.sections)?;
        let start = a.ranges()?.get(pos).map_or(self.codes().len(), |r| r.start);
        let len = code_index(section.seconds)?;
        if len == 0 || self.codes().len() + len > MAX_CODES {
            return Err("insert must be positive and total at most 600 seconds".into());
        }
        Ok(Edit {
            base: self,
            range: start..start + len,
            matching: true,
            insertion: Some((pos, section)),
            replaced: None,
        })
    }

    /// Regenerate a performance of a scored section, with optional changes
    /// to the text, vocals or instrumentation supplied through Creation.
    pub fn reprise(&self, section: usize, at: usize) -> Result<Edit<'_>> {
        let a = self.timed()?;
        let template = &a.sections[index(section, a.sections.len())?];
        if template.melody_abc.is_none() {
            return Err("reprise requires section melody_abc; use copy for an exact repeat".into());
        }
        self.insert(at, template.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio::Creation;
    use serde_json::json;

    fn fixture() -> Take {
        let info = serde_json::from_value(json!({
            "codes":[1,2,3,4,5,6], "duration_seconds":0.24,
            "caption":"piano", "lyrics":"", "seed":1,
            "arrangement":{"sections":[
                {"name":"A","seconds":0.08},
                {"name":"B","seconds":0.12,"melody_abc":"K:C\nCEG|","lyrics":"la"},
                {"name":"C","seconds":0.04}
            ]}
        }))
        .unwrap();
        let pcm = (1..=6).flat_map(|i| [i, -i].repeat(STRIDE / 2)).collect();
        Take { info, pcm }
    }

    #[test]
    fn recovered_edit_reconstructs_the_original_range_and_blending() {
        use crate::studio::recovery::SavedEdit;
        let base = fixture();
        let section =
            serde_json::from_value(json!({"name":"Bridge","seconds":0.08,"melody_from":2}))
                .unwrap();
        for edit in [
            base.repaint(1..4).unwrap(),
            base.repaint(2..5).unwrap().resize(4).unwrap(),
            base.extend(3).unwrap(),
            base.insert(1, section).unwrap().match_loudness(false),
            base.reprise(2, 2).unwrap(),
            base.reprise(2, 4).unwrap(),
        ] {
            let wire = serde_json::to_vec(&SavedEdit::new(&edit, 960, 1)).unwrap();
            let restored = serde_json::from_slice::<SavedEdit>(&wire)
                .unwrap()
                .restore(&base)
                .unwrap();
            assert_eq!(restored.range, edit.range);
            assert_eq!(restored.replaced, edit.replaced);
            assert_eq!(restored.insertion, edit.insertion);
            assert_eq!(restored.matching, edit.matching);
            let codes = vec![51; edit.code_count()];
            assert_eq!(restored.assemble(&codes), edit.assemble(&codes));
            let mut pcm = vec![521; edit.assemble(&codes).len() * STRIDE];
            let mut other = pcm.clone();
            edit.blend(&mut pcm, 960).unwrap();
            restored.blend(&mut other, 960).unwrap();
            assert!(pcm == other);
        }
    }

    #[test]
    fn resized_section_shifts_suffix_and_preserves_its_melody() {
        let base = fixture();
        for count in [1, 5, 30] {
            let edit = base.repaint(2..5).unwrap().resize(count).unwrap();
            let mut pcm = vec![333; (3 + count) * STRIDE];
            edit.blend(&mut pcm, 960).unwrap();
            assert!(pcm[..2 * STRIDE] == base.pcm()[..2 * STRIDE]);
            assert!(pcm[(2 + count) * STRIDE..] == base.pcm()[5 * STRIDE..]);
            let codes = edit.assemble(&vec![12; count]);
            assert_eq!(codes.len(), 3 + count);
            assert_eq!(&codes[..2], &[1, 2]);
            assert_eq!(codes.last(), Some(&6));
            assert_eq!(edit.seconds(), (3 + count) as f64 / 25.);
            let job = Creation {
                lyrics: Some("new words".into()),
                ..Default::default()
            }
            .compose(Some(edit), None, 960)
            .unwrap();
            job.validate_take().unwrap();
            let timeline = job.options.arrangement.unwrap();
            assert_eq!(timeline.sections[1].seconds, count as f64 / 25.);
            assert_eq!(
                timeline.sections[1].melody_abc,
                base.arrangement().unwrap().sections[1].melody_abc
            );
            assert_eq!(timeline.ranges().unwrap()[2], 2 + count..3 + count);
            assert!(job.options.lyrics.contains("new words"));
        }
        for count in [0, 15000, usize::MAX] {
            assert!(base.repaint(2..5).unwrap().resize(count).is_err());
        }
        assert!(base.repaint(2..4).unwrap().resize(5).is_err());
        assert!(base.extend(5).unwrap().resize(2).is_err());
    }

    #[test]
    fn insertion_shifts_both_channels_and_keeps_the_suffix() {
        let take = fixture();
        for (at, start) in [(1, 0), (2, 2), (3, 5), (4, 6)] {
            let edit = take.reprise(2, at).unwrap();
            let mut expected = take.codes().to_vec();
            expected.splice(start..start, [7, 8, 9]);
            assert_eq!(edit.assemble(&[7, 8, 9]), expected);
            assert_eq!(edit.seconds(), 0.36);
            let mut pcm = vec![1000; 9 * STRIDE];
            edit.blend(&mut pcm, 960).unwrap();
            assert!(pcm[..start * STRIDE] == take.pcm()[..start * STRIDE]);
            assert!(pcm[(start + 3) * STRIDE..] == take.pcm()[start * STRIDE..]);
            let mut pcm = vec![999; 9 * STRIDE];
            edit.match_loudness(false).blend(&mut pcm, 0).unwrap();
            assert!(
                pcm[start * STRIDE..(start + 3) * STRIDE]
                    .iter()
                    .all(|&x| x == 999)
            );
        }
    }

    #[test]
    fn operations_track_positions_and_keep_original_stereo_samples() {
        use StructureOp::*;
        let take = fixture();
        let cancel = Cancellation::default();
        let changed = take
            .arrange(
                &[
                    Move { section: 1, at: 3 },
                    Copy { section: 1, at: 3 },
                    Delete { section: 2 },
                ],
                &cancel,
            )
            .unwrap();
        assert_eq!(changed.codes(), &[3, 4, 5, 3, 4, 5, 1, 2]);
        let expected = [
            &take.pcm()[2 * STRIDE..5 * STRIDE],
            &take.pcm()[2 * STRIDE..5 * STRIDE],
            &take.pcm()[..2 * STRIDE],
        ]
        .concat();
        assert!(changed.pcm() == expected);
        assert_eq!(changed.section_range(3).unwrap(), 6..8);
        assert_eq!(changed.condition().duration_seconds, 0.32);
        assert_eq!(changed.condition().lyrics.matches("la").count(), 2);
        assert!(
            take.arrange(&vec![Copy { section: 1, at: 1 }; 62], &cancel)
                .is_err()
        );
        assert!(
            take.arrange(&[Delete { section: 2 }, Delete { section: 1 }], &cancel)
                .is_err()
        );
        cancel.cancel();
        assert!(
            take.arrange(&[Copy { section: 1, at: 1 }], &cancel)
                .is_err()
        );
        assert_eq!(take.codes(), &[1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn melody_references_expand_once_and_invalid_sources_fail() {
        let song = |last| {
            let c: Creation = serde_json::from_value(json!({"caption":"solo","arrangement":{
                "sections":[{"name":"A","seconds":2,"melody_abc":"\u{feff}K:C\r\nABC| \n"},
                {"name":"B","seconds":2,"melody_from":1},last]
            }}))
            .unwrap();
            c.compose(None, Some(6.), 0)
        };
        let job = song(json!({"name":"C","seconds":2,"melody_from":2})).unwrap();
        assert_eq!(job.song_codes().unwrap(), 150);
        for s in &job.options.arrangement.unwrap().sections {
            assert_eq!(s.melody_abc.as_deref(), Some("K:C\nABC|"));
            assert!(s.melody_from.is_none());
        }
        for n in [0, 3, 4] {
            assert!(song(json!({"name":"C","seconds":2,"melody_from":n})).is_err());
        }
        assert!(
            song(json!({"name":"C","seconds":2,"melody_from":1,"melody_abc":"K:C\nABC|"})).is_err()
        );
        assert!(
            song(json!({"name":"C","seconds":2,"melody_abc":"K:C\nABC|D"}))
                .unwrap()
                .song_codes()
                .is_err()
        );
    }
}
