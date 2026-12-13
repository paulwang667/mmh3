//! Opt in through the adapter name. Only inspect the multipart option/value pairs.
pub(crate) fn selected(path: &str) -> bool {
    std::path::Path::new(path)
        .file_name()
        .is_some_and(|s| s == "ptd6.safetensors")
}

#[cfg(any(feature = "server", test))]
pub(crate) fn profile(args: &mut Vec<String>) -> Result<(), String> {
    let pairs = args.as_chunks::<2>().0;
    if !pairs
        .iter()
        .any(|[key, value]| key == "--lora" && selected(value))
    {
        return Ok(());
    }
    let mut fields = std::collections::HashMap::<&str, Vec<&str>>::new();
    for [key, value] in pairs {
        fields.entry(key).or_default().push(value);
    }
    let mut defaults = Vec::new();
    if !fields.contains_key("--reference") {
        return Err("PTD6 requires a reference picture".into());
    }
    for k in [
        "--patch",
        "--draft-steps",
        "--latent-upscaler",
        "--renoise-sigma",
        "--first-frame",
        "--last-frame",
    ] {
        if fields.contains_key(k) {
            return Err(format!("PTD6 conflicts with {k}"));
        }
    }
    if fields["--lora"].len() != 1 {
        return Err("PTD6 requires one adapter".into());
    }
    for (key, default) in [
        ("--steps", "6"),
        ("--schedule", "uniform"),
        ("--sampler", "euler"),
        ("--shift-video", "12"),
        ("--shift-audio", "3"),
        ("--lora-mode", "adapter"),
        ("--lora-strength", "1"),
        ("--linear-precision", "int8"),
        ("--attention", "sol"),
        ("--attention-precision", "int8-fp8"),
        ("--sparse-start", "0"),
        ("--sparse-tau", "1.3"),
    ] {
        if let Some(values) = fields.get(key) {
            let s = values[0];
            let f = s.parse::<f32>().unwrap_or(f32::NAN);
            let valid = match key {
                "--sparse-start" => (0.0..=1.0).contains(&f),
                "--sparse-tau" => f.is_finite() && f > 0.0,
                "--lora-strength" | "--shift-video" | "--shift-audio" => {
                    Ok(f) == default.parse::<f32>()
                }
                _ => s == default,
            };
            if values.len() != 1 || !valid {
                return Err(format!(
                    "invalid or duplicate PTD6 setting {key} (default {default})"
                ));
            }
        } else {
            defaults.extend([key.to_owned(), default.to_owned()]);
        }
    }
    args.extend(defaults);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn args(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_owned).collect()
    }
    #[test]
    fn ptd_defaults_select_six_steps_and_full_sol() {
        let mut a = args("--reference a --lora /models/loras/ptd6.safetensors");
        profile(&mut a).unwrap();
        for pair in [
            ["--steps", "6"],
            ["--attention", "sol"],
            ["--sparse-start", "0"],
            ["--sparse-tau", "1.3"],
            ["--attention-precision", "int8-fp8"],
        ] {
            assert!(a.windows(2).any(|p| p == pair), "{pair:?}");
        }
    }
    #[test]
    fn old_requests_are_untouched() {
        for s in [
            "--steps 6 --reference a",
            "--steps 4 --lora light4.safetensors",
            "--lora light8.safetensors --steps 8",
        ] {
            let mut a = args(s);
            profile(&mut a).unwrap();
            assert_eq!(a, args(s));
        }
    }
    #[test]
    fn ptd_rejects_mixing_and_bad_schedules() {
        for s in [
            "--steps 8",
            "--schedule taomate",
            "--sampler renoise",
            "--shift-video 4",
            "--lora-mode merge",
            "--patch x",
            "--draft-steps 2",
            "--lora a",
            "--lora-strength 0.5",
            "--attention vsa",
            "--steps 4 --steps 6",
            "--linear-precision nvfp4",
            "--sparse-start NaN",
        ] {
            let mut a = args("--reference a --lora ptd6.safetensors");
            a.extend(args(s));
            assert!(profile(&mut a).is_err(), "{s}");
        }
        assert!(profile(&mut args("--lora ptd6.safetensors")).is_err());
    }
    #[test]
    fn ptd_preserves_explicit_valid_overrides() {
        let mut a = args("--reference a --lora ptd6.safetensors --sparse-start 0.1 --steps 6");
        profile(&mut a).unwrap();
        assert_eq!(a.iter().filter(|k| *k == "--sparse-start").count(), 1);
        assert!(a.windows(2).any(|p| p == ["--sparse-start", "0.1"]));
    }
}
