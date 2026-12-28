use super::*;
use mmh3_ace::studio::Project;

pub(super) fn open(args: &mut Args) -> Result<Project> {
    let p = Project::open(Path::new(&args.required("--project")?))?;
    if let Some(r) = args.number("--revision")? {
        p.check_revision(r)?;
    }
    Ok(p)
}

pub(super) fn run(mut iter: impl Iterator<Item = String>) -> Result<()> {
    let action = iter.next().ok_or("expected a project command")?;
    let mut args = Args::parse(iter)?;
    if action == "create" {
        let dir = args.required("--project")?;
        let name = args.required("--name")?;
        args.finish()?;
        let project = Project::create(Path::new(&dir), &name)?;
        println!("{}", serde_json::json!(project.info()));
        return Ok(());
    }
    if action == "restore" || action == "verify-backup" {
        let file = PathBuf::from(args.required("--backup")?);
        if action == "verify-backup" {
            args.finish()?;
            println!("{}", serde_json::json!(Project::verify_backup(&file)?));
        } else {
            let dest = args.required("--project")?;
            args.finish()?;
            let p = Project::restore(&file, Path::new(&dest))?;
            let mut info = serde_json::json!(p.info());
            info["recoveries"] = serde_json::json!(p.recoveries()?);
            println!("{info}");
        }
        return Ok(());
    }
    let mut project = open(&mut args)?;
    match action.as_str() {
        "backup" => {
            let out = args.required("--out")?;
            args.finish()?;
            let mut info = serde_json::json!(project.backup(Path::new(&out))?);
            info["backup"] = serde_json::json!(out);
            println!("{info}");
            return Ok(());
        }
        "show" => {
            args.finish()?;
            let mut info = serde_json::json!(project.info());
            info["recoveries"] = serde_json::json!(project.recoveries()?);
            println!("{info}");
            return Ok(());
        }
        "autosave" => {
            let file = args.required("--draft-file")?;
            let watch = args.take("--watch").is_some();
            args.finish()?;
            let mut previous = None;
            loop {
                let bytes = fs::read(&file).map_err(|e| format!("{file}: {e}"));
                if previous.as_ref() != Some(&bytes) {
                    let draft = bytes
                        .as_ref()
                        .map_err(Clone::clone)
                        .and_then(|b| {
                            serde_json::from_slice::<mmh3_ace::studio::ProjectDraft>(b)
                                .map_err(|e| e.to_string())
                        })
                        .and_then(|draft| {
                            if watch {
                                draft.composition()?;
                            }
                            Ok(draft)
                        });
                    match draft {
                        Ok(draft) => {
                            project.autosave(draft)?;
                            if !watch {
                                break;
                            }
                            eprintln!("autosaved revision {}", project.info().revision);
                        }
                        Err(e) if watch => eprintln!("skipped invalid draft: {e}"),
                        Err(e) => return Err(e),
                    }
                    previous = Some(bytes);
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        }
        "recover" => {
            let label = args.take("--label");
            args.finish()?;
            project.recover_draft(label.as_deref().unwrap_or("Recovered draft"))?;
        }
        "discard" => {
            let id = args.take("--checkpoint");
            args.finish()?;
            if let Some(id) = id {
                project.recovery(&id)?.discard()?;
            } else {
                project.discard_autosave()?;
            }
        }
        "compare" => {
            let request = mmh3_ace::studio::Comparison {
                a: args.number("--a")?.ok_or("--a is required")?,
                b: args.number("--b")?.ok_or("--b is required")?,
                start: args.number("--start")?.unwrap_or(0.),
                end: args.number("--end")?,
            };
            let out = args.required("--out")?;
            args.finish()?;
            let audio = project.compare(request)?;
            use std::io::Write;
            let mut file = fs::File::create_new(&out).map_err(|e| e.to_string())?;
            if let Err(e) = file.write_all(&audio) {
                let _ = fs::remove_file(&out);
                return Err(e.to_string());
            }
            println!(
                "{}",
                serde_json::json!({"wav":out,"a":request.a,"b":request.b})
            );
            return Ok(());
        }
        "save" => {
            let path = args.required("--base")?;
            let label = args.required("--label")?;
            args.finish()?;
            project.save(&Take::load(Path::new(&path))?, &label)?;
        }
        "draft" => {
            let draft = read_json(args.required("--draft-file")?)?;
            let label = args.required("--label")?;
            args.finish()?;
            project.save_draft(draft, &label)?;
        }
        "rename" => {
            let id = args.number("--version")?;
            let name = args.required("--name")?;
            args.finish()?;
            project.rename(id, &name)?;
        }
        "undo" => {
            args.finish()?;
            project.undo()?;
        }
        "redo" => {
            let version = args.number("--version")?;
            args.finish()?;
            project.redo(version)?;
        }
        "checkout" => {
            let id = args.number("--version")?.ok_or("--version is required")?;
            args.finish()?;
            project.checkout(id)?;
        }
        "export" => {
            let version = args.number("--version")?;
            let out = PathBuf::from(args.required("--out-dir")?);
            args.finish()?;
            let take = project.load(version)?;
            fs::create_dir(&out).map_err(|e| e.to_string())?;
            return publish(&out, 1, take, &mut None);
        }
        _ => return Err(format!("unknown project command {action}")),
    }
    println!("{}", serde_json::json!(project.info()));
    Ok(())
}

pub(super) fn run_pending(
    mut batch: ProjectBatch,
    mut checkpoint: Recovery,
    root: &Path,
    out: &Path,
) -> Result<()> {
    let total = checkpoint.total_takes();
    let mut session = Session::new(root, total > 1);
    let cancel = Cancellation::default();
    eprintln!("project checkpoint {}", checkpoint.checkpoint_id().unwrap());
    loop {
        let number = checkpoint.candidate();
        let restored = checkpoint.saved_codes();
        let codes = checkpoint.target_codes();
        let path = out.join(format!("take-{number:03}.wav"));
        eprintln!("candidate {number}/{total}, restored {restored}/{codes} music codes");
        let take = batch.render_candidate(
            &checkpoint,
            &mut session,
            &cancel,
            &path,
            |event| report(number, codes, event),
            report_edit,
        )?;
        let recovery_source = checkpoint.recovery_source();
        let from_backup = checkpoint.from_backup();
        let render = checkpoint.restored_audio();
        let (version, next) = batch
            .record_candidate(&take, checkpoint)
            .map_err(|e| format!("{} saved, project publication: {e}", path.display()))?;
        println!(
            "{}",
            serde_json::json!({"take":number,"total_takes":total,"version":version,
            "wav":path,"duration":take.seconds(),"seed":take.seed(),"music_seed":take.music_seed(),
            "loudness":take.loudness(),"restored_codes":restored,
                "from_backup":from_backup,"recovery_source":recovery_source,"restored_dit_evaluations":render.dit_evaluations,
                "restored_latent_frames":render.latent_frames,"restored_audio_frames":render.audio_frames})
        );
        match next {
            Some(r) => checkpoint = r,
            None => return Ok(()),
        }
    }
}

pub(super) fn record(
    batch: &mut Option<ProjectBatch>,
    path: &Path,
    mut report: serde_json::Value,
) -> Result<()> {
    if let Some(batch) = batch {
        let take = Take::load(path)?;
        let version = batch
            .record(&take)
            .map_err(|e| format!("{} saved, project unchanged: {e}", path.display()))?;
        report["version"] = version.into();
    }
    println!("{report}");
    Ok(())
}
