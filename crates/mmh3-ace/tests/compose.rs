#![cfg(target_os = "macos")]

use mmh3_ace::{
    engine::SongOptions,
    pipeline::{Cancellation, Session},
    studio::{Composition, Take, code_index},
};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

const STRIDE: usize = 1920 * 2; // interleaved stereo samples per code

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "ace-compose-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    // Original generate_song checkpoint, with a different value per channel and code.
    fn fixture(&self, name: &str, first: u16) -> Take {
        self.fixture_len(name, first, 8)
    }

    fn fixture_len(&self, name: &str, first: u16, count: u16) -> Take {
        let path = self.0.join(name);
        let codes: Vec<u16> = (first..first + count).collect();
        let meta = serde_json::json!({
            "caption":"piano", "lyrics":"[Instrumental]", "seed":42, "duration_seconds":count as f64 / 25., "codes":codes
        });
        fs::write(
            self.0.join(format!("{name}.session.json")),
            meta.to_string(),
        )
        .unwrap();
        let len = (codes.len() * STRIDE * 2) as u32;
        let mut wav = b"RIFF".to_vec();
        wav.extend((36 + len).to_le_bytes());
        wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x02\0\x80\xbb\0\0\0\xee\x02\0\x04\0\x10\0data");
        wav.extend(len.to_le_bytes());
        for code in codes {
            let v = code as i16;
            wav.extend([v.to_le_bytes(), (-v).to_le_bytes()].concat().repeat(1920));
        }
        fs::write(&path, wav).unwrap();
        Take::load(&path).unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn same(a: &Take, b: &Take, range: std::ops::Range<usize>) {
    let samples = range.start * STRIDE..range.end * STRIDE;
    assert!(a.codes()[range.clone()] == b.codes()[range]);
    assert!(a.pcm()[samples.clone()] == b.pcm()[samples]);
}

#[test]
fn project_cli_keeps_branches_after_moving_the_directory() {
    let dir = Scratch::new();
    let original = dir.fixture("a.wav", 1);
    let donor = dir.fixture("b.wav", 21);
    let run = |project: &str, action: &str, args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_compose"))
            .current_dir(&dir.0)
            .args(["project", action, "--project", project])
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&result.stdout).unwrap()
    };
    let created = run("work", "create", &["--name", "原稿"]);
    assert_eq!(created["revision"], 0);
    fs::write(
        dir.0.join("draft.json"),
        r#"{"duration":8,"options":{"caption":"warm folk","lyrics":"晚风","seed":81}}"#,
    )
    .unwrap();
    run(
        "work",
        "draft",
        &["--draft-file", "draft.json", "--label", "初稿"],
    );
    run("work", "save", &["--base", "a.wav", "--label", "A"]);
    let output = Command::new(env!("CARGO_BIN_EXE_compose"))
        .current_dir(&dir.0)
        .args([
            "replace",
            "--project",
            "work",
            "--donor",
            "b.wav",
            "--start",
            "0",
            "--end",
            "0.32",
            "--label",
            "B",
            "--out-dir",
            "result",
            "--no-match-loudness",
            "--fade-ms",
            "0",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()["version"],
        3
    );
    run("work", "undo", &[]);
    fs::rename(dir.0.join("work"), dir.0.join("moved")).unwrap();
    fs::remove_file(dir.0.join("a.wav")).unwrap();
    fs::remove_dir_all(dir.0.join("result")).unwrap();
    let info = run("moved", "show", &[]);
    assert_eq!(info["head"], 2);
    assert_eq!(info["redo"], serde_json::json!([3]));
    assert_eq!(info["versions"][0]["draft"]["options"]["lyrics"], "晚风");
    let snapshot = run("moved", "backup", &["--out", "work.ace-backup"]);
    assert_eq!(snapshot["versions"], 3);
    assert_eq!(
        run("copy", "restore", &["--backup", "work.ace-backup"]),
        info
    );
    assert_eq!(run("copy", "redo", &[])["head"], 3);
    assert_eq!(run("moved", "show", &[]), info);
    run("moved", "export", &["--out-dir", "previous"]);
    same(
        &original,
        &Take::load(&dir.0.join("previous/take-001.wav")).unwrap(),
        0..8,
    );
    assert_eq!(run("moved", "redo", &[])["head"], 3);
    run("moved", "export", &["--out-dir", "redo"]);
    same(
        &donor,
        &Take::load(&dir.0.join("redo/take-001.wav")).unwrap(),
        0..8,
    );
    run("moved", "undo", &[]);
    let branch = run("moved", "save", &["--base", "b.wav", "--label", "C"]);
    assert_eq!(branch["head"], 4);
    assert_eq!(branch["versions"][3]["parent"], 2);
    assert_eq!(branch["versions"][2]["parent"], 2);
    assert_eq!(branch["redo"], serde_json::json!([]));
    run("moved", "undo", &[]);
    assert_eq!(run("moved", "redo", &["--version", "3"])["head"], 3);
    assert_eq!(
        run("moved", "rename", &["--version", "4", "--name", "备选"])["versions"][3]["label"],
        "备选"
    );
    assert_eq!(
        run("moved", "rename", &["--name", "新名称"])["name"],
        "新名称"
    );
    assert_eq!(run("moved", "checkout", &["--version", "1"])["head"], 1);
}

#[test]
fn backup_preserves_branches_autosave_and_pending_batches_after_source_loss() {
    use mmh3_ace::studio::{Creation, Project, ProjectDraft};
    let dir = Scratch::new();
    let path = dir.0.join("work");
    let dst = dir.0.join("new");
    let archive = dir.0.join("work.ace-backup");
    let take = dir.fixture("voice.wav", 1);
    let mut p = Project::create(&path, "Live").unwrap();
    let stale = Project::open(&path).unwrap();
    p.save(&take, "original").unwrap();
    p.save(&take, "variant").unwrap();
    p.undo().unwrap();
    let draft = ProjectDraft {
        duration: 6.,
        options: Creation {
            caption: Some("strings".into()),
            takes: Some(3),
            ..Default::default()
        },
    };
    p.save_draft(draft.clone(), "different branch").unwrap();
    p.undo().unwrap();
    p.autosave(draft.clone()).unwrap();
    let before = serde_json::json!(p.info());
    let batch = p.batch("song", Some("pending")).unwrap();
    let request = draft.composition().unwrap();
    let r = batch.start_job(&request).unwrap();
    let id = r.checkpoint_id().unwrap();
    assert!(stale.backup(&archive).is_err());
    let p = Project::open(&path).unwrap();
    assert!(p.backup(&archive).is_err());
    assert!(!archive.exists());
    drop(r);
    drop(batch.start_job(&request).unwrap());
    let main = path.join(format!("{id}.ace-resume"));
    fs::write(&main, b"bad").unwrap();
    fs::write(main.with_added_extension("bak"), b"bad").unwrap();
    fs::write(path.join("v987.wav"), b"orphan").unwrap();
    std::os::unix::fs::symlink(&archive, path.join("unrelated")).unwrap();
    assert_eq!(p.backup(&archive).unwrap().checkpoints, 2);
    assert_eq!(fs::read(&main).unwrap(), b"bad");
    assert!(p.backup(&archive).is_err());
    assert!(Project::restore(&archive, &path).is_err());
    fs::remove_dir_all(&path).unwrap();
    assert!(Project::verify_backup(&archive).unwrap().has_autosave);
    // Removing a complete checkpoint leaves the other payload CRCs intact.
    let mut bytes = fs::read(&archive).unwrap();
    let mut pos = 8;
    for _ in 0..5 {
        // manifest and two WAV/session pairs
        pos += 12 + u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize;
    }
    let end = pos + 12 + u64::from_le_bytes(bytes[pos..pos + 8].try_into().unwrap()) as usize;
    bytes.drain(pos..end);
    let incomplete = dir.0.join("incomplete");
    fs::write(&incomplete, bytes).unwrap();
    assert!(Project::verify_backup(&incomplete).is_err());
    let mut p = Project::restore(&archive, &dst).unwrap();
    assert_eq!(serde_json::json!(p.info()), before);
    assert_eq!(p.recoveries().unwrap().len(), 2);
    let r = p.recovery(&id).unwrap();
    assert_eq!(r.recovery_source(), "primary");
    assert_eq!(r.total_takes(), 3);
    r.discard().unwrap();
    assert_eq!(p.recoveries().unwrap().len(), 1);
    assert!(!dst.join("v987.wav").exists());
    assert!(dst.join("unrelated").symlink_metadata().is_err());
    same(&p.load(Some(2)).unwrap(), &take, 0..8);
    p.redo(None).unwrap();
    assert_eq!(p.info().head, Some(3));
}

#[test]
fn damaged_backups_and_unsafe_project_assets_never_publish_a_destination() {
    use mmh3_ace::studio::Project;
    let dir = Scratch::new();
    let src = dir.0.join("original");
    let dst = dir.0.join("new");
    let file = dir.0.join("file");
    let mut p = Project::create(&src, "safe").unwrap();
    p.save(&dir.fixture("source.wav", 1), "one").unwrap();
    p.backup(&file).unwrap();
    let good = fs::read(&file).unwrap();
    let mut modified = good.clone();
    modified[good.len() / 2] ^= 1;
    let mut appended = good.clone();
    appended.push(0);
    for bytes in [modified, good[..good.len() - 1].to_vec(), appended] {
        fs::write(&file, bytes).unwrap();
        assert!(Project::verify_backup(&file).is_err());
        assert!(Project::restore(&file, &dst).is_err());
        assert!(!dst.exists());
    }
    fs::remove_file(src.join("v1.wav")).unwrap();
    std::os::unix::fs::symlink(dir.0.join("source.wav"), src.join("v1.wav")).unwrap();
    assert!(p.backup(&dst).is_err());
    assert!(!dst.exists());
    assert!(!fs::read_dir(&dir.0).unwrap().any(|e| {
        e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".ace-stage-")
    }));
}

#[test]
fn autosave_keeps_redo_and_recovers_under_the_original_parent() {
    use mmh3_ace::studio::{Creation, Project, ProjectDraft};
    let dir = Scratch::new();
    let path = dir.0.join("work");
    let draft = ProjectDraft {
        duration: 4.,
        options: Creation {
            caption: Some("piano".into()),
            ..Default::default()
        },
    };
    let mut p = Project::create(&path, "Branches").unwrap();
    p.save_draft(draft.clone(), "first").unwrap();
    p.save_draft(draft.clone(), "next").unwrap();
    p.undo().unwrap();
    p.autosave(draft.clone()).unwrap();
    let mut p = Project::open(&path).unwrap();
    assert_eq!(p.info().redo, vec![2]);
    p.redo(None).unwrap();
    assert!(p.autosave(draft.clone()).is_err());
    assert!(p.recover_draft("").is_err());
    assert!(p.info().autosave.is_some());
    assert_eq!(p.recover_draft("Recovered").unwrap(), 3);
    assert_eq!(p.info().version(3).unwrap().parent, Some(1));
    assert!(p.info().autosave.is_none());
    let take = dir.fixture("a.wav", 1);
    let mut batch = Project::open(&path)
        .unwrap()
        .batch("generate", None)
        .unwrap();
    p.autosave(draft.clone()).unwrap();
    p.autosave(draft.clone()).unwrap();
    assert_eq!(batch.record(&take).unwrap(), 4);
    let mut p = Project::open(&path).unwrap();
    assert_eq!(p.info().autosave.as_ref().unwrap().parent, Some(3));
    p.undo().unwrap();
    p.save_draft(draft, "Explicit save").unwrap();
    assert!(p.info().autosave.is_none());
}

#[test]
fn project_republishes_exact_loudness_values() {
    use mmh3_ace::studio::Project;
    let dir = Scratch::new();
    dir.fixture("a.wav", 1);
    let session = dir.0.join("a.wav.session.json");
    let mut json: serde_json::Value = serde_json::from_slice(&fs::read(&session).unwrap()).unwrap();
    json["loudness"] = serde_json::json!({"reference_lufs":-21.860262871093628,"input_lufs":-23.205435719494506,"gain_db":1.3451728484008783,"peak_limited":false});
    fs::write(&session, json.to_string()).unwrap();
    let mut p = Project::create(&dir.0.join("work"), "Project").unwrap();
    p.save(&Take::load(&dir.0.join("a.wav")).unwrap(), "First")
        .unwrap();
    let levels = p.load(None).unwrap().loudness().unwrap();
    assert_eq!(levels.gain_db, 1.3451728484008783);
    assert_eq!(levels.input_lufs, Some(-23.205435719494506));
}

#[test]
fn batch_reconciles_a_stale_cursor_without_changing_the_manifest() {
    use mmh3_ace::studio::{Creation, Project};
    let dir = Scratch::new();
    let path = dir.0.join("work");
    let take = dir.fixture("source.wav", 10);
    let mut p = Project::create(&path, "Batch").unwrap();
    p.save(&take, "base").unwrap();
    let batch = p.batch("extend", Some("Extend")).unwrap();
    let song = Creation {
        takes: Some(3),
        music_seed: Some(97),
        ..Default::default()
    }
    .compose(Some(take.extend(50).unwrap()), None, 120)
    .unwrap();
    let lease = batch.start_job(&song).unwrap();
    let id = lease.checkpoint_id().unwrap();
    let file = path.join(format!("{id}.ace-resume"));
    let before = fs::read(&file).unwrap();
    assert!(
        Project::open(&path)
            .unwrap()
            .recoveries()
            .unwrap()
            .is_empty()
    );
    drop(lease);
    let manifest = path.join("project.json");
    // Simulate repeated crashes after publishing the version but before advancing the cursor.
    // The backup is also stale. Only the manifest knows which candidates were published.
    for n in 1..=3 {
        if n == 2 {
            fs::write(&file, b"damaged").unwrap();
        }
        if n == 3 {
            fs::remove_file(&file).unwrap();
        }
        let mut p = Project::open(&path).unwrap();
        let r = p.recovery(&id).unwrap();
        assert_eq!(r.candidate(), n);
        assert_eq!(r.music_seed(), 96 + n as u64);
        assert_eq!(r.saved_codes(), 0);
        assert_eq!(r.total_takes(), 3);
        drop(r);
        assert_eq!(
            p.recoveries().unwrap()[0].completed_versions,
            (2..=n as u64).collect::<Vec<_>>()
        );
        match n {
            1 => assert_eq!(fs::read(&file).unwrap(), before),
            2 => assert_eq!(fs::read(&file).unwrap(), b"damaged"),
            _ => assert!(!file.exists()),
        }
        assert_eq!(p.recoveries().unwrap()[0].from_backup, n > 1);
        if n > 1 {
            p.checkout(1).unwrap();
        }
        p.save(&take, "published").unwrap();
        let mut info = serde_json::json!(p.info());
        let key = if n == 1 {
            id.clone()
        } else {
            format!("{id}:{n}")
        };
        info["versions"][n]["checkpoint"] = serde_json::json!(key);
        fs::write(&manifest, info.to_string()).unwrap();
    }
    let p = Project::open(&path).unwrap();
    assert!(p.recoveries().unwrap().is_empty());
    assert!(p.recovery(&id).is_err());
}

#[test]
fn project_rejects_stale_writes_missing_assets_and_corrupt_history() {
    use mmh3_ace::studio::Project;
    let dir = Scratch::new();
    let take = dir.fixture("a.wav", 1);
    let path = dir.0.join("project");
    let mut p = Project::create(&path, "One").unwrap();
    assert!(Project::create(&path, "Two").is_err());
    assert!(p.undo().is_err());
    assert!(p.save(&take, " ").is_err());
    assert_eq!(p.info().revision, 0);
    let mut stale = Project::open(&path)
        .unwrap()
        .batch("song", Some("pending"))
        .unwrap();
    assert_eq!(p.save(&take, "base").unwrap(), 1);
    assert!(
        stale
            .record(&take)
            .unwrap_err()
            .contains("revision conflict")
    );
    assert!(!path.join("v2.wav").exists());
    fs::write(path.join("v2.wav"), b"left behind").unwrap();
    assert_eq!(p.save(&take, "edit").unwrap(), 3);
    assert_eq!(fs::read(path.join("v2.wav")).unwrap(), b"left behind");
    p.undo().unwrap();
    let manifest = path.join("project.json");
    let old = fs::read(&manifest).unwrap();
    let (wav, json) = p.files(Some(3)).unwrap();
    let session = fs::read(&json).unwrap();
    fs::write(&json, b"{}").unwrap();
    assert!(p.redo(None).is_err());
    fs::write(&json, &session).unwrap();
    let mut data = fs::read(&wav).unwrap();
    data[45] ^= 1;
    fs::write(&wav, &data).unwrap();
    assert!(p.checkout(3).is_err());
    fs::remove_file(&wav).unwrap();
    std::os::unix::fs::symlink(dir.0.join("a.wav"), &wav).unwrap();
    assert!(p.load(Some(3)).is_err());
    assert_eq!(fs::read(&manifest).unwrap(), old);
    assert_eq!(p.info().head, Some(1));
    let mut invalid: serde_json::Value = serde_json::from_slice(&old).unwrap();
    invalid["versions"][0]["parent"] = serde_json::json!(3);
    fs::write(&manifest, invalid.to_string()).unwrap();
    assert!(Project::open(&path).is_err());
}

#[test]
fn project_rejects_manifest_metadata_that_disagrees_with_the_take() {
    use mmh3_ace::studio::Project;
    let dir = Scratch::new();
    let path = dir.0.join("project");
    let manifest = path.join("project.json");
    let archive = dir.0.join("song.ace-backup");
    let mut p = Project::create(&path, "Song").unwrap();
    p.save(&dir.fixture("a.wav", 1), "A").unwrap();
    let original = fs::read(&manifest).unwrap();
    for (key, value) in [
        ("duration", serde_json::json!(0.12)),
        ("seed", serde_json::json!(99)),
        ("music_seed", serde_json::json!(100)),
    ] {
        let mut info: serde_json::Value = serde_json::from_slice(&original).unwrap();
        info["versions"][0][key] = value;
        fs::write(&manifest, info.to_string()).unwrap();
        let project = Project::open(&path).unwrap();
        assert!(project.load(None).is_err());
        assert!(project.files(None).is_err());
        assert!(
            matches!(project.backup(&archive), Err(e) if e == "project take metadata mismatch")
        );
        assert!(!archive.exists());
    }
    fs::write(&manifest, original).unwrap();
    p.backup(&archive).unwrap();
    Project::verify_backup(&archive).unwrap();
}

#[test]
fn project_redo_stack_survives_reopen_and_new_edits_keep_prior_versions() {
    use mmh3_ace::studio::Project;
    let dir = Scratch::new();
    let take = dir.fixture("a.wav", 1);
    let path = dir.0.join("project");
    let mut p = Project::create(&path, "Demo").unwrap();
    p.save(&take, "first").unwrap();
    let mut batch = p.batch("generate", None).unwrap();
    batch.record(&take).unwrap();
    batch.record(&take).unwrap();
    let mut p = Project::open(&path).unwrap();
    assert_eq!(p.info().head, Some(2));
    p.undo().unwrap();
    p.undo().unwrap();
    let mut p = Project::open(&path).unwrap();
    assert_eq!(p.info().head, None);
    assert_eq!(p.info().redo, vec![2, 1]);
    p.redo(None).unwrap();
    p.redo(Some(3)).unwrap();
    assert_eq!(p.info().head, Some(3));
    assert!(p.info().redo.is_empty());
    p.checkout(2).unwrap();
    assert_eq!(p.info().version(3).unwrap().parent, Some(1));
}

#[test]
fn section_edits_inherit_the_timeline_and_save_a_readable_session() {
    use mmh3_ace::studio::Creation;
    let dir = Scratch::new();
    dir.fixture("base.wav", 1);
    let file = dir.0.join("base.wav.session.json");
    let mut meta: serde_json::Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    meta["arrangement"] = serde_json::json!({"language":"zh", "style":"folk", "melody_abc":"K:C\nCEG|",
        "sections":[{"name":"Verse","lyrics":"春天","seconds":0.12},{"name":"Chorus","lyrics":"夏天","seconds":0.2,"vocal":"soft"}]});
    fs::write(&file, meta.to_string()).unwrap();
    let base = Take::load(&dir.0.join("base.wav")).unwrap();
    assert_eq!(base.section_range(2).unwrap(), 3..8);
    assert!(base.section_range(0).is_err());
    assert!(base.section_range(3).is_err());
    let settings: Creation = serde_json::from_value(
        serde_json::json!({"lyrics":"秋天","arrangement":{"style":"strings"}}),
    )
    .unwrap();
    let repaint = settings
        .clone()
        .compose(Some(base.repaint(3..8).unwrap()), None, 0)
        .unwrap();
    repaint.validate_take().unwrap();
    assert_eq!(
        repaint.options.lyrics,
        "[Verse]\n春天\n\n[Chorus - soft]\n秋天"
    );
    let a = repaint.options.arrangement.unwrap();
    assert_eq!(a.style.as_deref(), Some("folk"));
    assert_eq!(a.sections[1].style.as_deref(), Some("strings"));
    assert_eq!(a.melody_abc.as_deref(), Some("K:C\nCEG|"));
    assert!(
        settings
            .clone()
            .compose(Some(base.repaint(2..5).unwrap()), None, 0)
            .is_err()
    );
    let extended = settings
        .compose(Some(base.extend(5).unwrap()), None, 0)
        .unwrap();
    extended.validate_take().unwrap();
    let sections = extended.options.arrangement.unwrap().sections;
    assert_eq!(sections.len(), 3);
    assert_eq!(sections[2].seconds, 0.2);
    let saved = dir.0.join("new.wav");
    base.extend(5)
        .unwrap()
        .replace(&base, 3, 0)
        .unwrap()
        .save(&saved)
        .unwrap();
    let appended = Take::load(&saved).unwrap();
    assert_eq!(appended.section_range(3).unwrap(), 8..13);
    assert_eq!(
        appended.arrangement().unwrap().sections[2]
            .lyrics
            .as_deref(),
        Some("夏天")
    );
    let status = Command::new(env!("CARGO_BIN_EXE_compose"))
        .current_dir(&dir.0)
        .args([
            "replace",
            "--base",
            "base.wav",
            "--donor",
            "base.wav",
            "--section",
            "2",
            "--no-match-loudness",
            "--fade-ms",
            "0",
            "--out-dir",
            "splice",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let spliced = Take::load(&dir.0.join("splice/take-001.wav")).unwrap();
    same(&base, &spliced, 0..3);
    assert_eq!(&spliced.codes()[3..], &base.codes()[..5]);
    fs::write(dir.0.join("ops.json"),r#"[{"op":"copy","section":2,"at":1},{"op":"move","section":2,"at":3},{"op":"delete","section":2}]"#).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_compose"))
        .current_dir(&dir.0)
        .args([
            "arrange",
            "--base",
            "base.wav",
            "--operations-file",
            "ops.json",
            "--out-dir",
            "reordered",
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let reordered = Take::load(&dir.0.join("reordered/take-001.wav")).unwrap();
    assert_eq!(reordered.section_range(1).unwrap(), 0..5);
    assert_eq!(
        reordered.codes(),
        [&base.codes()[3..], &base.codes()[..3]].concat()
    );
    assert!(reordered.pcm() == [&base.pcm()[3 * STRIDE..], &base.pcm()[..3 * STRIDE]].concat());
}

#[test]
fn selection_and_donor_bounds() {
    assert_eq!(code_index(0.28).unwrap(), 7);
    assert_eq!(code_index(600.).unwrap(), 15000);
    for time in [-1., 0.03, 600.04, f64::INFINITY, f64::NAN] {
        assert!(code_index(time).is_err());
    }
    let dir = Scratch::new();
    let base = dir.fixture("base.wav", 1);
    assert!(base.extend(0).is_err());
    assert!(base.extend(14993).is_err());
    assert!(base.extend(14992).is_ok());
    assert!(base.repaint(1..1).is_err());
    assert!(base.repaint(7..9).is_err());
    let edit = base.repaint(0..2).unwrap();
    assert!(edit.replace(&base, 7, 0).is_err());
    assert!(edit.replace(&base, usize::MAX, 0).is_err());
}

#[test]
fn replace_and_extend_keep_unselected_audio_and_codes() {
    let dir = Scratch::new();
    let base = dir.fixture("base.wav", 1);
    let donor = dir.fixture("donor.wav", 1000);
    let edit = base.repaint(2..5).unwrap().match_loudness(false);
    let exact = edit.replace(&donor, 4, 0).unwrap();
    assert_eq!(exact.codes(), &[1, 2, 1004, 1005, 1006, 6, 7, 8]);
    assert!(exact.pcm()[2 * STRIDE..5 * STRIDE] == donor.pcm()[4 * STRIDE..7 * STRIDE]);
    let blended = edit.replace(&donor, 4, 960).unwrap();
    for take in [&exact, &blended] {
        same(take, &base, 0..2);
        same(take, &base, 5..8);
    }
    assert_eq!(&blended.pcm()[2 * STRIDE..2 * STRIDE + 2], &[3, -3]);
    assert_eq!(&blended.pcm()[5 * STRIDE - 2..5 * STRIDE], &[5, -5]);
    same(&exact, &blended, 3..4);
    let extended = base
        .extend(1)
        .unwrap()
        .replace(&donor, 0, usize::MAX)
        .unwrap();
    same(&extended, &base, 0..8);
    assert_eq!(extended.codes()[8], 1000);
    assert_eq!(&extended.pcm()[8 * STRIDE..8 * STRIDE + 2], &[8, -8]);
    assert_eq!(extended.seconds(), 0.36);
    assert_eq!(extended.condition().duration_seconds, 0.36);
}

#[test]
fn take_roundtrip_checks_pair_and_preserves_existing_files() {
    let dir = Scratch::new();
    let base = dir.fixture("base.wav", 1);
    assert_eq!(base.music_seed(), 43);
    assert_eq!(base.prompt(), "piano");
    let path = dir.0.join("saved.wav");
    let json = dir.0.join("saved.wav.session.json");
    base.save(&path).unwrap();
    assert!(base.save(&path).is_err());
    same(&base, &Take::load(&path).unwrap(), 0..8);
    let mut data = fs::read(&path).unwrap();
    data[44] ^= 1;
    fs::write(&path, &data).unwrap();
    assert!(Take::load(&path).err().unwrap().contains("samples"));
    fs::write(&path, &data[..100]).unwrap();
    assert!(Take::load(&path).err().unwrap().contains("length"));
    fs::remove_file(&path).unwrap();
    fs::write(&json, b"keep").unwrap();
    assert!(base.save(&path).is_err());
    assert!(!path.exists());
    assert_eq!(fs::read(&json).unwrap(), b"keep");
}

#[test]
fn replace_cli_works_without_weights_and_can_be_edited_again() {
    let dir = Scratch::new();
    let base = dir.fixture("base.wav", 1);
    let donor = dir.fixture("donor.wav", 101);
    let run = |from: &str, out: &str| {
        Command::new(env!("CARGO_BIN_EXE_compose"))
            .current_dir(&dir.0)
            .args([
                "replace",
                "--no-match-loudness",
                "--base",
                from,
                "--start",
                "0.04",
                "--end",
                "0.16",
                "--donor",
                "donor.wav",
                "--donor-start",
                "0.08",
                "--fade-ms",
                "0",
                "--out-dir",
                out,
            ])
            .output()
            .unwrap()
    };
    let result = run("base.wav", "edited");
    assert!(result.status.success(), "{:?}", result);
    let msg: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    let path = msg["wav"].as_str().unwrap();
    assert!(!run("base.wav", "edited").status.success());
    assert!(run(path, "next").status.success());
    let edited = Take::load(&dir.0.join("next/take-001.wav")).unwrap();
    same(
        &edited,
        &base
            .repaint(1..4)
            .unwrap()
            .match_loudness(false)
            .replace(&donor, 2, 0)
            .unwrap(),
        0..8,
    );
}

#[test]
fn batch_rejects_invalid_settings_or_cancellation_before_inference() {
    let opts = SongOptions {
        arrangement: None,
        caption: "piano".into(),
        lyrics: "[Instrumental]".into(),
        seed: 42,
        duration: Some(10.),
        abc: false,
        bpm: None,
        keyscale: None,
        timesignature: None,
        greedy: false,
        dspark: false,
        temp_override: None,
        top_p_override: None,
    };
    let mut job = Composition {
        options: opts,
        edit: None,
        first_music_seed: 43,
        takes: 0,
        fade_frames: 960,
        nfe: 16,
    };
    let cancel = Cancellation::default();
    let error = |job: &Composition<'_>| {
        job.run(
            &mut Session::new(Path::new("unused"), true),
            &cancel,
            |_| panic!("unexpected output"),
        )
        .unwrap_err()
    };
    assert!(error(&job).contains("positive"));
    job.takes = 2;
    job.options.greedy = true;
    assert!(error(&job).contains("greedy"));
    job.options.greedy = false;
    job.first_music_seed = u64::MAX;
    assert!(error(&job).contains("overflow"));
    job.first_music_seed = 43;
    cancel.cancel();
    assert!(error(&job).contains("cancelled"));
}

#[test]
#[ignore = "interrupts a child compose process, requires local ACE weights and Metal"]
fn resume_after_process_exit_matches_uninterrupted_song() {
    verify_interrupted_song(false);
}

#[test]
#[ignore = "interrupts a project render, requires local ACE weights and Metal"]
fn project_crash_recovers_once_and_keeps_the_original_branch() {
    verify_interrupted_song(true);
}

#[test]
#[ignore = "interrupts a repaint batch, requires local ACE weights and Metal"]
fn resume_repaint_batch_preserves_siblings_and_exact_audio() {
    use mmh3_ace::studio::Project;
    use std::{
        io::{BufRead, BufReader},
        process::Stdio,
    };
    let dir = Scratch::new();
    let path = dir.0.join("work");
    let mut p = Project::create(&path, "Batch").unwrap();
    p.save(&dir.fixture_len("base.wav", 11, 200), "Base")
        .unwrap();
    let root = std::env::var_os("MMH3_ACE_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models"));
    let command = |mode: &str, out: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_compose"));
        cmd.current_dir(&dir.0)
            .arg(mode)
            .arg("--models-root")
            .arg(&root)
            .args(["--out-dir", out]);
        cmd
    };
    let args = [
        "--start",
        "1",
        "--end",
        "3",
        "--seconds",
        "3",
        "--takes",
        "3",
        "--music-seed",
        "65",
        "--bpm",
        "120",
        "--timesignature",
        "4",
        "--keyscale",
        "C major",
    ];
    let mut child = command("repaint", "partial")
        .args(args)
        .args(["--project", "work"])
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    for line in BufReader::new(child.stderr.take().unwrap()).lines() {
        if line.unwrap().contains("take 2 edit music 25/75") {
            child.kill().unwrap();
            break;
        }
    }
    assert!(!child.wait().unwrap().success());
    let p = Project::open(&path).unwrap();
    let pending = p.recoveries().unwrap();
    let [r] = pending.as_slice() else {
        panic!("expected one interrupted batch")
    };
    assert_eq!((r.candidate, r.total_takes, r.music_seed), (2, 3, 66));
    assert!((25..75).contains(&r.music_codes));
    assert_eq!(p.info().head, Some(2));
    assert_eq!(r.completed_versions, vec![2]);
    let file = path.join(format!("{}.ace-resume", r.checkpoint));
    fs::write(&file, b"truncated").unwrap();
    assert!(p.recovery(&r.checkpoint).unwrap().from_backup());
    let mut child = command("resume", "second")
        .args(["--project", "work", "--checkpoint", &r.checkpoint])
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    for line in BufReader::new(child.stderr.take().unwrap()).lines() {
        if line.unwrap().contains("take 3 audio frames ") {
            child.kill().unwrap();
            break;
        }
    }
    assert!(!child.wait().unwrap().success());
    fs::remove_file(&file).unwrap();
    let pending = Project::open(&path).unwrap().recoveries().unwrap();
    assert_eq!(pending.len(), 1);
    let last = &pending[0];
    assert_eq!(last.checkpoint, r.checkpoint);
    assert_eq!((last.candidate, last.music_seed), (3, 67));
    assert!(last.from_backup && last.audio_frames > 0);
    assert_eq!(last.completed_versions, vec![2, 3]);
    assert!(
        command("resume", "restored")
            .args(["--project", "work", "--checkpoint", &r.checkpoint])
            .status()
            .unwrap()
            .success()
    );
    assert!(!dir.0.join("restored/take-001.wav").exists());
    assert!(!dir.0.join("restored/take-002.wav").exists());
    assert!(!file.with_added_extension("bak").exists());
    let p = Project::open(&path).unwrap();
    assert!(p.recoveries().unwrap().is_empty());
    assert_eq!(p.info().head, Some(2));
    assert_eq!(p.info().versions.len(), 4);
    assert!(
        command("repaint", "whole")
            .args(args)
            .args(["--base", "base.wav"])
            .status()
            .unwrap()
            .success()
    );
    for n in 1..=3 {
        assert_eq!(p.info().version(n + 1).unwrap().parent, Some(1));
        let (wav, session) = p.files(Some(n + 1)).unwrap();
        for (ext, file) in [("wav", wav), ("wav.session.json", session)] {
            let reference = fs::read(dir.0.join(format!("whole/take-{n:03}.{ext}"))).unwrap();
            assert!(reference == fs::read(file).unwrap(), "candidate {n} {ext}");
        }
    }
}

#[test]
#[ignore = "interrupts an insertion during audio decode, requires ACE weights and Metal"]
fn resume_insert_during_render() {
    verify_interrupted_section("insert", &["--section-file", "bridge.json", "--at", "2"]);
}

#[test]
#[ignore = "interrupts a chorus reprise during audio decode, requires ACE weights and Metal"]
fn resume_reprise_during_render() {
    verify_interrupted_section(
        "reprise",
        &["--section", "2", "--at", "3", "--style", "strings"],
    );
}

fn verify_interrupted_section(action: &str, args: &[&str]) {
    use mmh3_ace::studio::Project;
    use std::{
        io::{BufRead, BufReader},
        process::Stdio,
    };
    let dir = Scratch::new();
    dir.fixture_len("base.wav", 11, 200);
    let file = dir.0.join("base.wav.session.json");
    let mut meta: serde_json::Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    meta["arrangement"] = serde_json::json!({"sections":[
        {"name":"Intro","seconds":4},
        {"name":"Chorus","seconds":4,"melody_abc":"M:4/4\nL:1/4\nK:C\nG E A G | D E C2 |]"}
    ]});
    fs::write(file, meta.to_string()).unwrap();
    fs::write(
        dir.0.join("bridge.json"),
        r#"{"name":"Bridge","seconds":3,"melody_from":2}"#,
    )
    .unwrap();
    let base = Take::load(&dir.0.join("base.wav")).unwrap();
    let path = dir.0.join("work");
    Project::create(&path, "Sections")
        .unwrap()
        .save(&base, "Base")
        .unwrap();
    let root = std::env::var_os("MMH3_ACE_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models"));
    let command = |mode: &str, out: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_compose"));
        cmd.current_dir(&dir.0)
            .arg(mode)
            .arg("--models-root")
            .arg(&root)
            .args(["--out-dir", out]);
        if mode != "resume" {
            cmd.args(args).args([
                "--music-seed",
                "177",
                "--fade-ms",
                "13",
                "--bpm",
                "120",
                "--keyscale",
                "C major",
                "--timesignature",
                "4",
            ]);
        }
        cmd
    };
    let mut child = command(action, "partial")
        .args(["--project", "work"])
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    for line in BufReader::new(child.stderr.take().unwrap()).lines() {
        if line.unwrap().contains("take 1 audio frames ") {
            child.kill().unwrap();
            break;
        }
    }
    assert!(!child.wait().unwrap().success());
    let pending = Project::open(&path).unwrap().recoveries().unwrap();
    let [r] = pending.as_slice() else {
        panic!("expected one interrupted render")
    };
    assert_eq!(r.operation, action);
    assert_eq!(r.music_codes, r.target_codes);
    assert!(r.latent_frames >= 256);
    assert!((1..(200 + r.target_codes) * 1920).contains(&r.audio_frames));
    let out = command("resume", "restored")
        .args(["--project", "work", "--checkpoint", &r.checkpoint])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["restored_latent_frames"], r.latent_frames);
    assert_eq!(report["restored_audio_frames"], r.audio_frames);
    assert!(
        command(action, "whole")
            .args(["--base", "base.wav"])
            .status()
            .unwrap()
            .success()
    );
    let p = Project::open(&path).unwrap();
    assert!(p.recoveries().unwrap().is_empty());
    assert_eq!(p.info().version(2).unwrap().parent, Some(1));
    let (wav, session) = p.files(Some(2)).unwrap();
    for (ext, file) in [("wav", wav), ("wav.session.json", session)] {
        let reference = fs::read(dir.0.join(format!("whole/take-001.{ext}"))).unwrap();
        assert!(reference == fs::read(file).unwrap(), "{action} {ext}");
    }
    assert!(!fs::read_dir(&path).unwrap().any(|e| {
        e.unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".ace-resume")
    }));
}

fn verify_interrupted_song(project: bool) {
    use mmh3_ace::studio::{Project, Recovery};
    use std::{
        io::{BufRead, BufReader},
        process::Stdio,
    };
    let dir = Scratch::new();
    let root = std::env::var_os("MMH3_ACE_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models"));
    let command = |mode: &str, out: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_compose"));
        cmd.current_dir(&dir.0)
            .arg(mode)
            .arg("--models-root")
            .arg(&root)
            .args(["--out-dir", out]);
        cmd
    };
    let args = [
        "--caption",
        "Quiet acoustic piano",
        "--duration",
        "4",
        "--seed",
        "88",
        "--music-seed",
        "199",
        "--bpm",
        "120",
        "--timesignature",
        "4",
        "--keyscale",
        "C major",
    ];
    let path = dir.0.join("work");
    let mut start = command("song", "unfinished");
    start.args(args);
    if project {
        Project::create(&path, "Project").unwrap();
        start.args(["--project", "work", "--label", "Interrupted"]);
    } else {
        start.arg("--recoverable");
    }
    let mut child = start.stderr(Stdio::piped()).spawn().unwrap();
    let stream = BufReader::new(child.stderr.take().unwrap());
    for line in stream.lines() {
        let line = line.unwrap();
        if line.contains("music 50/100") {
            child.kill().unwrap();
            break;
        }
    }
    assert!(!child.wait().unwrap().success());
    let mut resume = command("resume", "continued");
    let file = if project {
        let mut p = Project::open(&path).unwrap();
        let pending = p.recoveries().unwrap();
        assert_eq!(pending.len(), 1);
        let id = &pending[0].checkpoint;
        assert_eq!(pending[0].label, "Interrupted");
        p.save(&dir.fixture("other.wav", 7), "Another branch")
            .unwrap();
        resume.args(["--project", "work", "--checkpoint", id]);
        path.join(format!("{id}.ace-resume"))
    } else {
        let file = dir.0.join("unfinished/take-001.ace-resume");
        resume.arg("--checkpoint").arg(&file);
        file
    };
    let interrupted_bytes = fs::read(&file).unwrap();
    if project {
        let archive = dir.0.join("snapshot.ace-backup");
        fs::write(&file, b"torn").unwrap();
        fs::write(file.with_added_extension("bak"), b"broken").unwrap();
        assert_eq!(Recovery::open(&file).unwrap().recovery_source(), "history");
        let p = Project::open(&path).unwrap();
        assert_eq!(p.backup(&archive).unwrap().checkpoints, 1);
        fs::rename(&path, dir.0.join("damaged")).unwrap();
        Project::restore(&archive, &path).unwrap();
        assert_eq!(Recovery::open(&file).unwrap().recovery_source(), "primary");
    }
    assert!(!dir.0.join("unfinished/take-001.wav").exists());
    let saved = Recovery::open(&file).unwrap().saved_codes();
    assert!((50..100).contains(&saved));
    let output = resume.output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()["restored_codes"],
        saved
    );
    assert!(!file.exists());
    assert!(
        command("song", "whole")
            .args(args)
            .status()
            .unwrap()
            .success()
    );
    let load = |p: &str| Take::load(&dir.0.join(p).join("take-001.wav")).unwrap();
    let original = load("whole");
    let resumed = load("continued");
    assert_eq!(resumed.codes(), original.codes());
    assert!(resumed.pcm() == original.pcm());
    assert_eq!(resumed.condition(), original.condition());
    if project {
        let p = Project::open(&path).unwrap();
        assert_eq!(p.info().head, Some(1));
        let version = p.info().version(2).unwrap();
        assert_eq!(version.parent, None);
        assert_eq!(version.label, "Interrupted");
        assert!(p.load(Some(2)).unwrap().pcm() == original.pcm());
        // Simulate a process killed after manifest publication but before cleanup.
        fs::write(file, interrupted_bytes).unwrap();
        assert!(p.recoveries().unwrap().is_empty());
        assert!(p.recovery(version.checkpoint.as_ref().unwrap()).is_err());
    }
}

#[test]
#[ignore = "runs the full LM, DiT and decoder on Metal with local ACE weights"]
fn model_workflow() {
    let dir = Scratch::new();
    let models = std::env::var_os("MMH3_ACE_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ace-music/models"));
    let run = |args: &[&str], out: &str| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_compose"));
        cmd.current_dir(&dir.0).args(args).args(["--out-dir", out]);
        if args[0] != "replace" {
            cmd.arg("--models-root").arg(&models);
        }
        assert!(cmd.status().unwrap().success());
        Take::load(&dir.0.join(out).join("take-001.wav")).unwrap()
    };
    let a = run(
        &[
            "generate",
            "--caption",
            "Solo piano, gentle flowing arpeggios",
            "--duration",
            "10",
            "--bpm",
            "96",
            "--timesignature",
            "4",
            "--keyscale",
            "C major",
            "--seed",
            "42",
            "--takes",
            "2",
        ],
        "takes",
    );
    let b = Take::load(&dir.0.join("takes/take-002.wav")).unwrap();
    assert_eq!((a.music_seed(), b.music_seed()), (43, 44));
    assert_eq!(a.condition(), b.condition());
    assert!(a.codes() != b.codes() && a.pcm() != b.pcm());
    let extended = run(
        &[
            "extend",
            "--base",
            "takes/take-001.wav",
            "--seconds",
            "2",
            "--music-seed",
            "55",
        ],
        "extended",
    );
    let len = a.codes().len();
    same(&extended, &a, 0..len);
    assert_eq!(extended.codes().len(), len + 50);
    assert!(extended.pcm()[len * STRIDE..].iter().any(|&s| s != 0));
    let painted = run(
        &[
            "repaint",
            "--base",
            "extended/take-001.wav",
            "--start",
            "4",
            "--end",
            "7",
            "--music-seed",
            "100",
            "--caption",
            "Warm piano with gentle flowing arpeggios and delicate high notes",
        ],
        "repainted",
    );
    assert_eq!(painted.seconds(), extended.seconds());
    same(&painted, &extended, 0..100);
    same(&painted, &extended, 175..len + 50);
    assert!(painted.codes()[100..175] != extended.codes()[100..175]);
    assert!(
        painted.pcm()[100 * STRIDE..175 * STRIDE] != extended.pcm()[100 * STRIDE..175 * STRIDE]
    );
    let spliced = run(
        &[
            "replace",
            "--no-match-loudness",
            "--base",
            "repainted/take-001.wav",
            "--start",
            "2",
            "--end",
            "4",
            "--donor",
            "takes/take-002.wav",
            "--donor-start",
            "5",
        ],
        "replaced",
    );
    same(&spliced, &painted, 0..50);
    same(&spliced, &painted, 100..len + 50);
    assert_eq!(&spliced.codes()[50..100], &b.codes()[125..175]);
    let center = |start: usize| start * STRIDE + 1920..(start + 50) * STRIDE - 1920;
    assert!(spliced.pcm()[center(50)] == b.pcm()[center(125)]);
}
