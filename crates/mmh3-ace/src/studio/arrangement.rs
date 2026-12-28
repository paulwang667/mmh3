//! Structured musical direction shared by the studio CLI and HTTP API.
use super::{Edit, MUSIC_TOKEN_RATE_HZ, Result, Take, code_index};
use serde::{Deserialize, Serialize};
use std::ops::Range;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Arrangement {
    pub language: Option<String>,
    pub style: Option<String>,
    pub melody_abc: Option<String>,
    pub sections: Vec<Section>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Section {
    pub name: String,
    pub seconds: f64,
    pub style: Option<String>,
    pub vocal: Option<String>,
    pub lyrics: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub melody_abc: Option<String>,
    /// One-based input reference, materialized into melody_abc before saving.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub melody_from: Option<usize>,
}

fn label(value: &str) -> Result<()> {
    if value.trim().is_empty()
        || value.len() > 512
        || value.contains(['[', ']', '\r', '\n', '<', '>'])
    {
        return Err(
            "expected a nonempty single-line label without brackets (max 512 bytes)".into(),
        );
    }
    Ok(())
}

fn normalize_score(score: &str) -> String {
    score
        .trim_start_matches('\u{feff}')
        .trim()
        .replace("\r\n", "\n")
}

fn validate_score(score: &str) -> Result<()> {
    if score.len() > 65536
        || score.contains("<|")
        || score.contains("</")
        || score.contains("<abc>")
    {
        return Err("invalid or oversized ABC score".into());
    }
    let complete = crate::engine::completed_abc_prefix(score);
    if complete.is_empty()
        || score[complete.len()..].lines().any(|line| {
            let rest = line.trim();
            !rest.is_empty() && !rest.starts_with('%')
        })
    {
        return Err(
            "melody_abc requires a K: header and complete measures ending in a bar line".into(),
        );
    }
    Ok(())
}

impl Section {
    pub(super) fn resolve_melody(&mut self, sources: &[Section]) -> Result<()> {
        if let Some(number) = self.melody_from.take() {
            if self.melody_abc.is_some() {
                return Err("choose melody_abc or melody_from".into());
            }
            let source = number
                .checked_sub(1)
                .and_then(|i| sources.get(i))
                .ok_or("melody_from must refer to an existing earlier section")?;
            let score = source
                .melody_abc
                .as_ref()
                .ok_or("source section has no independent melody_abc")?;
            self.melody_abc = Some(score.clone());
        } else if let Some(score) = &self.melody_abc {
            self.melody_abc = Some(normalize_score(score));
        }
        Ok(())
    }

    pub(crate) fn description(&self) -> String {
        let mut text = format!("{} ({}s)", self.name, self.seconds);
        for detail in [&self.style, &self.vocal].into_iter().flatten() {
            text.push_str(", ");
            text.push_str(detail);
        }
        text
    }

    pub(crate) fn lyric_block(&self) -> String {
        let mut tag = self.name.clone();
        if let Some(vocal) = &self.vocal {
            tag.push_str(" - ");
            tag.push_str(vocal);
        }
        let words = self.lyrics.as_deref().unwrap_or("").trim();
        format!(
            "[{tag}]\n{}",
            if words.is_empty() {
                "[Instrumental]"
            } else {
                words
            }
        )
    }
}

impl Arrangement {
    pub(crate) fn ranges(&self) -> Result<Vec<Range<usize>>> {
        if self.sections.len() > 64 {
            return Err("at most 64 sections per song".into());
        }
        let mut offset = 0;
        self.sections
            .iter()
            .map(|s| {
                let start = offset;
                let length = code_index(s.seconds)?;
                if length == 0 {
                    return Err("section duration must be positive".into());
                }
                offset += length;
                Ok(start..offset)
            })
            .collect()
    }

    pub(crate) fn validate(&self, duration: Option<f64>, auto_abc: bool) -> Result<()> {
        if let Some(lang) = &self.language
            && !crate::pipeline::KNOWN_LANGUAGES.contains(&lang.as_str())
        {
            return Err(format!("unsupported language {lang}"));
        }
        if let Some(style) = &self.style {
            label(style)?;
        }
        if let Some(score) = &self.melody_abc {
            if auto_abc {
                return Err("choose either automatic ABC or melody_abc".into());
            }
            validate_score(score)?;
        }
        for s in &self.sections {
            label(&s.name)?;
            if s.melody_from.is_some() {
                return Err("unresolved melody_from in timeline".into());
            }
            if let Some(score) = &s.melody_abc {
                validate_score(score)?;
            }
            for detail in [&s.style, &s.vocal].into_iter().flatten() {
                label(detail)?;
            }
        }
        if let Some(last) = self.ranges()?.last() {
            let total = code_index(duration.ok_or("timed sections require song duration")?)?;
            if last.end != total {
                return Err("section lengths must add up to song duration".into());
            }
        }
        Ok(())
    }

    pub(crate) fn caption(&self, base: &str, focus: Option<&Section>) -> String {
        let mut text = base.to_owned();
        if let Some(style) = &self.style {
            text.push_str(&format!(". Style: {style}"));
        }
        if let Some(section) = focus {
            text.push_str(&format!(". Current section: {}", section.description()));
        } else if !self.sections.is_empty() {
            let parts = self
                .sections
                .iter()
                .map(Section::description)
                .collect::<Vec<_>>();
            text.push_str(&format!(". Structure: {}", parts.join(" / ")));
        }
        text
    }

    pub(crate) fn lyrics(&self) -> Option<String> {
        (!self.sections.is_empty()).then(|| {
            self.sections
                .iter()
                .map(Section::lyric_block)
                .collect::<Vec<_>>()
                .join("\n\n")
        })
    }

    pub(super) fn resolve(
        change: Option<Self>,
        edit: Option<&Edit<'_>>,
        lyrics: Option<String>,
        auto_abc: bool,
        vocal: Option<String>,
        section_score: Option<String>,
    ) -> Result<(Option<Self>, String)> {
        let prior = edit.map(|e| e.base);
        let mut a = prior
            .and_then(Take::arrangement)
            .cloned()
            .unwrap_or_default();
        let change = change.unwrap_or_default();
        if let Some(lang) = change.language {
            a.language = Some(lang.trim().to_ascii_lowercase());
        }
        if auto_abc {
            a.melody_abc = None;
        }
        if let Some(score) = change.melody_abc {
            a.melody_abc = Some(normalize_score(&score));
        }
        let local = vocal.is_some() || section_score.is_some();
        if !change.sections.is_empty() {
            if lyrics.is_some()
                || local
                || edit.is_some_and(|e| e.insertion.is_some() || e.replaced.is_some())
            {
                return Err(
                    "put section settings inside the timeline and omit the timeline for insertion or resize"
                        .into(),
                );
            }
            a.sections = change.sections;
            if a.sections.len() > 64 {
                return Err("at most 64 sections per song".into());
            }
            for i in 0..a.sections.len() {
                let (before, rest) = a.sections.split_at_mut(i);
                rest[0].resolve_melody(before)?;
            }
            if change.style.is_some() {
                a.style = change.style;
            }
        } else if let Some(e) = edit
            && !a.sections.is_empty()
        {
            let selected = if let Some((pos, section)) = &e.insertion {
                a.sections.insert(*pos, section.clone());
                Some(*pos)
            } else if let Some(old) = &e.replaced {
                let index = a
                    .ranges()?
                    .iter()
                    .position(|r| r == old)
                    .ok_or("invalid section to resize")?;
                a.sections[index].seconds = e.code_count() as f64 / MUSIC_TOKEN_RATE_HZ;
                Some(index)
            } else if e.range.start == e.base.codes().len() {
                a.sections.push(Section {
                    name: "Continuation".into(),
                    seconds: e.code_count() as f64 / MUSIC_TOKEN_RATE_HZ,
                    style: None,
                    vocal: None,
                    lyrics: None,
                    melody_abc: None,
                    melody_from: None,
                });
                Some(a.sections.len() - 1)
            } else if lyrics.is_some() || change.style.is_some() || local {
                Some(
                    a.ranges()?
                        .iter()
                        .position(|r| r == &e.range)
                        .ok_or("select one complete section to change section settings")?,
                )
            } else {
                None
            };
            if let Some(i) = selected {
                let section = &mut a.sections[i];
                if lyrics.is_some() {
                    section.lyrics = lyrics;
                }
                if change.style.is_some() {
                    section.style = change.style;
                }
                if vocal.is_some() {
                    section.vocal = vocal;
                }
                if let Some(score) = section_score {
                    section.melody_abc = Some(normalize_score(&score));
                }
            }
        } else {
            if local {
                return Err("section settings require a timed edit".into());
            }
            if change.style.is_some() {
                a.style = change.style;
            }
            let text = lyrics.unwrap_or_else(|| {
                prior.map_or_else(|| "[Instrumental]".into(), |t| t.condition().lyrics.clone())
            });
            return Ok(((a != Self::default()).then_some(a), text));
        }
        let text = a.lyrics().ok_or("missing sections")?;
        Ok((Some(a), text))
    }
}

impl Take {
    pub fn arrangement(&self) -> Option<&Arrangement> {
        self.info.arrangement.as_ref()
    }

    /// One-based section number to the half-open range of semantic codes.
    pub fn section_range(&self, number: usize) -> Result<Range<usize>> {
        let a = self.arrangement().ok_or("take has no arrangement")?;
        let ranges = a.ranges()?;
        number
            .checked_sub(1)
            .and_then(|i| ranges.get(i))
            .cloned()
            .ok_or_else(|| "section number outside timeline (starts at 1)".into())
    }
}
