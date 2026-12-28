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
    let mut project = open(&mut args)?;
    match action.as_str() {
        "show" => args.finish()?,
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
