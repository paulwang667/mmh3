//! Project routes use opaque IDs in the dedicated local studio.
use super::*;
use mmh3_ace::studio::{Project, ProjectDraft};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Create {
    name: String,
}

#[derive(Deserialize)]
#[serde(tag = "action", rename_all = "lowercase", deny_unknown_fields)]
enum Change {
    Save { take: String, label: String },
    Draft { draft: ProjectDraft, label: String },
    Rename { version: Option<u64>, name: String },
    Autosave { draft: ProjectDraft },
    Recover { label: Option<String> },
    Discard { checkpoint: Option<String> },
    Undo {},
    Redo { version: Option<u64> },
    Checkout { version: u64 },
}

pub(super) fn error(e: String) -> Failure {
    match e.as_str() {
        "recovery already in use"
        | "checkpoint already published"
        | "no autosave"
        | "autosave belongs to another version"
        | "project revision conflict"
        | "nothing to redo"
        | "no current version" => (409, e),
        "unknown project checkpoint" | "unknown version" => (404, e),
        _ if e.starts_with("project storage:") => (500, "project storage error".into()),
        _ => invalid(e),
    }
}

fn parse<T: serde::de::DeserializeOwned>(v: Value) -> Result<T> {
    serde_json::from_value(v).map_err(|e| invalid(e.to_string()))
}

fn check(p: &Project, body: &mut Value) -> Result<()> {
    let obj = body
        .as_object_mut()
        .ok_or_else(|| invalid("expected a JSON object".into()))?;
    if let Some(value) = obj.remove("revision") {
        p.check_revision(parse(value)?).map_err(error)?;
    }
    Ok(())
}

fn describe(id: &str, project: &Project) -> Value {
    let mut data = json!(project.info());
    data["id"] = json!(id);
    data["compare"] = json!(format!("/v1/projects/{id}/compare"));
    for v in data["versions"].as_array_mut().unwrap() {
        if v["kind"] == "take" {
            let prefix = format!("/v1/projects/{id}/versions/{}", v["id"]);
            v["wav"] = json!(format!("{prefix}.wav"));
            v["session"] = json!(format!("{prefix}.wav.session.json"));
        }
    }
    data
}

impl Studio {
    pub(super) fn backup_path(&self, id: &str) -> Result<PathBuf> {
        Self::valid_id(id)?;
        let path = self.dir.join(format!("{id}.ace-backup"));
        if !path.symlink_metadata().is_ok_and(|m| m.is_file()) {
            return Err((404, "unknown backup".into()));
        }
        Ok(path)
    }

    pub(super) fn backups(&self, method: &str, route: &str, body: &[u8]) -> Result<Value> {
        if method == "GET" && route.is_empty() {
            let mut backups = Vec::new();
            for entry in fs::read_dir(&self.dir).map_err(internal)? {
                let entry = entry.map_err(internal)?;
                let name = entry.file_name();
                if let Some(id) = name.to_str().and_then(|n| n.strip_suffix(".ace-backup"))
                    && Self::valid_id(id).is_ok()
                    && entry.file_type().map_err(internal)?.is_file()
                {
                    backups.push(
                        json!({"id":id,"bytes":entry.metadata().map_err(internal)?.len(),
                        "download":format!("/v1/project-backups/{id}")}),
                    );
                }
            }
            backups.sort_by_key(|b| b["id"].as_str().unwrap().to_owned());
            return Ok(json!({"backups":backups}));
        }
        if method == "POST"
            && let Some((id, action)) = route.split_once('/')
        {
            if !body.is_empty() && serde_json::from_slice::<Value>(body).ok() != Some(json!({})) {
                return Err(invalid("expected an empty object".into()));
            }
            let path = self.backup_path(id)?;
            match action {
                "verify" => return Ok(json!(Project::verify_backup(&path).map_err(error)?)),
                "restore" => {
                    let new_id = make_id("project");
                    let p =
                        Project::restore(&path, &self.dir.join(format!("{new_id}.ace-project")))
                            .map_err(error)?;
                    let mut data = describe(&new_id, &p);
                    data["recoveries"] = json!(p.recoveries().map_err(error)?);
                    return Ok(data);
                }
                _ => {}
            }
        }
        Err((404, "unknown backup route".into()))
    }

    pub(super) fn comparison(&self, id: &str, body: &[u8]) -> Result<Vec<u8>> {
        let request = serde_json::from_slice(body).map_err(|e| invalid(e.to_string()))?;
        self.project(id)?.compare(request).map_err(error)
    }

    pub(super) fn project(&self, id: &str) -> Result<Project> {
        Self::valid_id(id)?;
        let path = self.dir.join(format!("{id}.ace-project"));
        if !path.symlink_metadata().is_ok_and(|m| m.is_dir()) {
            return Err((404, "unknown project".into()));
        }
        Project::open(&path).map_err(error)
    }

    pub(super) fn projects(
        &self,
        state: &Arc<State>,
        method: &str,
        path: &str,
        body: &[u8],
    ) -> Result<Value> {
        let decode = || serde_json::from_slice::<Value>(body).map_err(|e| invalid(e.to_string()));
        let parts: Vec<_> = path.split('/').collect();
        match (method, parts.as_slice()) {
            ("POST", [""]) => {
                let Create { name } = parse(decode()?)?;
                let id = make_id("project");
                let project = Project::create(&self.dir.join(format!("{id}.ace-project")), &name)
                    .map_err(error)?;
                Ok(describe(&id, &project))
            }
            ("GET", [""]) => {
                let mut projects = Vec::new();
                for entry in fs::read_dir(&self.dir).map_err(internal)? {
                    let name = entry.map_err(internal)?.file_name();
                    if let Some(id) = name.to_str().and_then(|s| s.strip_suffix(".ace-project"))
                        && let Ok(p) = self.project(id)
                    {
                        let info = p.info();
                        projects.push(json!({"id":id,"name":info.name,"head":info.head,"revision":info.revision,
                            "has_autosave":info.autosave.is_some(),"version_count":info.versions.len(),"updated_ms":info.updated_ms}));
                    }
                }
                projects.sort_by(|a, b| {
                    b["updated_ms"]
                        .as_u64()
                        .cmp(&a["updated_ms"].as_u64())
                        .then_with(|| a["id"].as_str().cmp(&b["id"].as_str()))
                });
                Ok(json!({"projects":projects}))
            }
            ("GET", [id]) => {
                let p = self.project(id)?;
                let mut data = describe(id, &p);
                data["recoveries"] = json!(p.recoveries().map_err(error)?);
                Ok(data)
            }
            ("POST", [id]) => {
                let mut p = self.project(id)?;
                let mut body = decode()?;
                check(&p, &mut body)?;
                let change = parse(body)?;
                if let Change::Draft { draft, .. } | Change::Autosave { draft } = &change
                    && (draft.options.takes.is_some_and(|n| n > 16)
                        || draft.options.nfe.is_some_and(|n| n > 128))
                {
                    return Err(invalid(
                        "HTTP limits are 16 takes and 128 evaluations".into(),
                    ));
                }
                match change {
                    Change::Save { take, label } => {
                        p.save(&self.load(&take)?, &label).map_err(error)?;
                    }
                    Change::Draft { draft, label } => {
                        p.save_draft(draft, &label).map_err(error)?;
                    }
                    Change::Autosave { draft } => p.autosave(draft).map_err(error)?,
                    Change::Recover { label } => {
                        p.recover_draft(label.as_deref().unwrap_or("Recovered draft"))
                            .map_err(error)?;
                    }
                    Change::Discard { checkpoint } => {
                        if let Some(id) = checkpoint {
                            p.recovery(&id).map_err(error)?.discard().map_err(error)?;
                        } else {
                            p.discard_autosave().map_err(error)?;
                        }
                    }
                    Change::Undo {} => p.undo().map_err(error)?,
                    Change::Redo { version } => p.redo(version).map_err(error)?,
                    Change::Checkout { version } => p.checkout(version).map_err(error)?,
                    Change::Rename { version, name } => p.rename(version, &name).map_err(error)?,
                }
                Ok(describe(id, &p))
            }
            ("POST", [id, "backups"]) => {
                let p = self.project(id)?;
                let mut body = if body.is_empty() {
                    json!({})
                } else {
                    decode()?
                };
                check(&p, &mut body)?;
                if body != json!({}) {
                    return Err(invalid("expected only an optional revision".into()));
                }
                let key = make_id("backup");
                let mut data = json!(
                    p.backup(&self.dir.join(format!("{key}.ace-backup")))
                        .map_err(error)?
                );
                data["id"] = json!(key);
                data["download"] = json!(format!("/v1/project-backups/{key}"));
                Ok(data)
            }
            ("POST", [id, "compositions"]) => {
                let p = self.project(id)?;
                let mut body = decode()?;
                check(&p, &mut body)?;
                let fields = body.as_object_mut().unwrap();
                let name = fields.remove("label").map(parse::<String>).transpose()?;
                let action = fields
                    .get("action")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid("missing action".into()))?
                    .to_owned();
                if fields.contains_key("base") {
                    return Err(invalid(
                        "project edits use the current version, omit base".into(),
                    ));
                }
                if action == "render" {
                    let draft = p.draft(None).map_err(error)?;
                    if fields.contains_key("options") || fields.contains_key("duration") {
                        return Err(invalid("render uses the current draft settings".into()));
                    }
                    fields.insert("action".into(), json!("song"));
                    fields.insert("options".into(), json!(draft.options));
                    fields.insert("duration".into(), json!(draft.duration));
                } else if !matches!(action.as_str(), "song" | "generate" | "resume") {
                    fields.insert("base".into(), json!(""));
                }
                self.enqueue(state, parse(body)?, Some((p, action, name)))
            }
            _ => Err((404, "unknown project route".into())),
        }
    }

    pub(super) fn project_file(&self, id: &str, name: &str) -> Result<(fs::File, &'static str)> {
        let p = self.project(id)?;
        let (number, session) = if let Some(n) = name.strip_suffix(".wav.session.json") {
            (n, true)
        } else if let Some(n) = name.strip_suffix(".wav") {
            (n, false)
        } else {
            return Err(missing());
        };
        let version = number
            .parse::<u64>()
            .map_err(|_| invalid("invalid version".into()))?;
        let (wav, meta) = p.files(Some(version)).map_err(|e| {
            // Local decoding errors can contain filesystem paths.
            if e == "unknown version" || e.starts_with("project storage:") {
                error(e)
            } else {
                invalid("invalid project take".into())
            }
        })?;
        let (path, mime) = if session {
            (meta, "application/json")
        } else {
            (wav, "audio/wav")
        };
        Ok((fs::File::open(path).map_err(internal)?, mime))
    }
}
