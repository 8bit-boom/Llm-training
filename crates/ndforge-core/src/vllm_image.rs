//! "Use the vLLM image that loads Inkling" (docs/VLLM.md, "The image that loads Inkling"): sets the Inkling-only image setting (`inkling_image`) to the nightly vLLM image, or to a stable tag at or above
//! `MIN_VLLM` when the release check has seen one, and pulls that image with the engine kind's own command (`docker pull`, `wsl -- docker pull`, `wslc pull`). Every other model keeps `image`.
//!
//! The honest limit (`HONEST_LIMIT`, shown on screen): this is GROUNDWORK. The program's vLLM teacher route for Inkling is refused on purpose (it quantizes a 16-bit original while loading, which does not
//! fit the packed Inkling checkpoint; `reshape::runs::vllm_teacher_gate`), and nothing here changes that. Healing still uses the slower in-process teacher.
//!
//! Same pattern as the transformers upgrade: a plan to confirm, `confirm` required, refused while a job, a queue run or an Auto run is active, the previous value written down first, a plain
//! message for every failure and NOTHING changed on a failure (the setting is written only after the pull succeeded). "Go back" clears `inkling_image`.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::envmgr::process::{run_lines, Stream};
use crate::error::{Error, Result};
use crate::release_watch::Release;
use crate::settings::VllmSettings;
use crate::update::install::Activity;

/// An image of vLLM is large (CUDA libraries, PyTorch); the program asks for this much free space before it starts a pull.
pub const NEEDED_GB: f64 = 30.0;
pub const RECORD_FILE: &str = "vllm_image_update.json";

/// Shown on the screen and in the result, every time.
pub const HONEST_LIMIT: &str = "Healing still uses the slower in-process teacher until a vLLM route for the packed Inkling is verified. This only prepares the image: the program's vLLM route for the Inkling teacher is refused on purpose, because it quantizes a 16-bit original while loading, which does not fit the packed Inkling checkpoint, and nothing here changes that.";

/// The programs that run the pull (the real names; a test points them at stand-ins).
#[derive(Debug, Clone)]
pub struct Tools {
    pub docker: String,
    pub wsl: String,
    pub wslc: String,
}

impl Default for Tools {
    fn default() -> Self {
        Tools { docker: "docker".into(), wsl: "wsl.exe".into(), wslc: "wslc".into() }
    }
}

/// What the program needs to know about where it works. `production()` reads the real places; the tests give their own.
#[derive(Debug, Clone)]
pub struct ImageEnv {
    /// the small JSON in the program's data folder
    pub record: PathBuf,
    pub tools: Tools,
    /// the way the engine runs: docker | docker_wsl | wslc | wsl | url | missing
    pub kind: String,
    /// free space on the drive that holds the program's data; None = could not be read
    pub free_gb: Option<f64>,
}

impl ImageEnv {
    /// Looks at the computer (asks small programs: `docker version` ...; a few seconds at most), so call it off the main thread.
    pub fn production(s: &VllmSettings) -> ImageEnv {
        let facts = crate::vllm::gather_facts(&crate::vllm::real_runner, s);
        ImageEnv { record: crate::paths::config_dir().join(RECORD_FILE), tools: Tools::default(), kind: crate::vllm::used_kind(s, &facts), free_gb: crate::envmgr::health::free_disk_gb(&crate::paths::config_dir()) }
    }
}

/// The last change: what `inkling_image` was before (empty = it was not set).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub previous: String,
    pub image: String,
    pub kind: String,
    pub at: String,
    /// started | pulled | failed | cancelled | went_back
    pub state: String,
}

pub fn read_record(path: &Path) -> Option<Record> {
    serde_json::from_slice::<Record>(&std::fs::read(path).ok()?).ok()
}

fn write_record(path: &Path, r: &Record) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    crate::fsx::write_json_atomic(path, r)
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

/// Why now is not the time, in plain words; None = idle.
pub fn refusal(a: &Activity) -> Option<String> {
    let tail = "Wait until it has finished or stop it, then try again: the program must not change which image its jobs use under a running job.";
    if let Some(label) = &a.queue_running {
        return Some(format!("A queue run is active ({label}). {tail}"));
    }
    if a.job_running {
        return Some(format!("A job is running (training, a heal, an export, a measurement, a quant check or an Auto run). {tail}"));
    }
    if a.queue_waiting > 0 {
        return Some(format!("The queue has {} waiting job(s) that would start by themselves. Pause or clear the queue, or let it finish, then try again.", a.queue_waiting));
    }
    None
}

/// The checks every start makes before anything is touched.
pub fn check_start(confirm: bool, a: &Activity) -> Result<()> {
    if !confirm {
        return Err(Error::new("The change was not confirmed, so nothing was pulled and no setting was changed."));
    }
    match refusal(a) {
        Some(why) => Err(Error::new(why)),
        None => Ok(()),
    }
}

/// The command that pulls `image` for this way of running the engine, as a list of words (no shell), or the plain reason there is none.
pub fn pull_argv(s: &VllmSettings, kind: &str, image: &str, tools: &Tools) -> std::result::Result<Vec<String>, String> {
    let words = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
    match kind {
        "docker" => Ok(words(&[&tools.docker, "pull", image])),
        "docker_wsl" => {
            let mut v = vec![tools.wsl.clone()];
            if !s.distro.trim().is_empty() {
                v.extend(["-d".to_string(), s.distro.trim().to_string()]);
            }
            v.extend(words(&["--", "docker", "pull", image]));
            Ok(v)
        }
        "wslc" => {
            // the same template the worker uses (`wslc pull -q {image}`), which the person may have edited under "WSLc command templates"
            let template = s.wslc["pull"].as_str().filter(|t| !t.trim().is_empty()).unwrap_or("wslc pull -q {image}");
            let mut v: Vec<String> = template.split_whitespace().map(|w| w.replace("{image}", image)).collect();
            if v.first().is_some_and(|p| p == "wslc") {
                v[0] = tools.wslc.clone();
            }
            if !template.contains("{image}") || v.is_empty() {
                return Err("The \"pull\" template of the WSLc commands has no {image} in it, so the image cannot be named. Fix it under Settings, vLLM engine, WSLc command templates.".into());
            }
            Ok(v)
        }
        "wsl" => Err("The vLLM engine is set to run from a folder inside WSL, not from a Docker image, so there is no image to pull. Choose a Docker way under Settings, vLLM engine, or install a newer vLLM in that folder yourself.".into()),
        "url" => Err("The vLLM engine is set to a server that already runs (an address), not to a Docker image of this computer, so there is no image to pull here. Update that server yourself.".into()),
        _ => Err("No way to run Docker images was found on this computer (neither Docker Desktop, Docker inside WSL nor WSLc answered). Install one of them first (Settings, vLLM engine, \"Look for the engine\" says how); nothing was pulled and nothing was changed.".into()),
    }
}

/// The command as one line for the screen.
pub fn command_text(argv: &[String]) -> String {
    argv.iter().map(|a| if a.contains(' ') { format!("\"{a}\"") } else { a.clone() }).collect::<Vec<_>>().join(" ")
}

/// What the button would do, for the confirmation. Reads the saved release answer (no network) to choose the tag; changes nothing.
pub fn plan_view(s: &VllmSettings, env: &ImageEnv, releases: &[Release]) -> Value {
    let (image, why) = crate::release_watch::suggest_image(releases);
    let argv = pull_argv(s, &env.kind, &image, &env.tools);
    let record = read_record(&env.record);
    let problem = match (&argv, env.free_gb) {
        (Err(e), _) => Some(e.clone()),
        (_, Some(g)) if g < NEEDED_GB => Some(format!("Only {g:.0} GB are free on the drive of the program's data, and an image of vLLM needs about {NEEDED_GB:.0} GB. Free some space, then try again. Nothing was pulled and nothing was changed.")),
        _ => None,
    };
    let kind_name = match env.kind.as_str() { "docker" => "Docker Desktop", "docker_wsl" => "Docker inside WSL", "wslc" => "WSLc", "wsl" => "vLLM in a WSL folder", "url" => "a running server", _ => "none found" };
    let mut will_do = vec![
        format!("Download the image {image} with {kind_name}: {}.", argv.as_ref().map(|a| command_text(a)).unwrap_or_else(|_| "(no command for this way)".into())),
        format!("Then set \"image for Inkling\" to {image}. Every other model keeps {}.", s.image.trim()),
        "Nothing is started and no model is downloaded; the image is several GB, and the program needs free disk space for it first.".to_string(),
        format!("The earlier value (\"{}\") is written down first; \"Go back\" clears the Inkling image again.", if s.inkling_image.trim().is_empty() { "not set" } else { s.inkling_image.trim() }),
        "If the download fails or you cancel, no setting is changed.".to_string(),
    ];
    will_do.push(HONEST_LIMIT.to_string());
    json!({"image": image, "why": why, "kind": env.kind, "kind_name": kind_name, "command": argv.as_ref().ok().map(|a| command_text(a)), "current": s.inkling_image.trim(), "pinned_image": s.image.trim(),
           "already": s.inkling_image.trim() == image, "can_go_back": !s.inkling_image.trim().is_empty(), "previous": record.as_ref().map(|r| r.previous.clone()),
           "free_gb": env.free_gb.map(|g| (g * 10.0).round() / 10.0), "needed_gb": NEEDED_GB, "ready": problem.is_none(), "problem": problem, "record_path": env.record, "record": record,
           "honest_limit": HONEST_LIMIT, "will_do": will_do})
}

fn ev(on_event: &mut dyn FnMut(Value), v: Value) {
    let mut v = v;
    v["task"] = json!("vllm_image");
    on_event(v);
}

fn stopped(text: &str, image: &str) -> Value {
    json!({"task": "vllm_image", "action": "set", "ok": false, "stopped": true, "image": image, "changed": false, "text": text, "honest_limit": HONEST_LIMIT})
}

/// Pulls the image and, only after it came, sets `inkling_image` through `set_image` (the caller saves the settings and updates its copy). `image` must be the one the plan showed.
/// Err = nothing was touched (not confirmed, a job runs, no way to pull, not enough disk, the plan changed). Ok with `ok: false` = the pull failed or was cancelled: also nothing changed.
pub fn run_set(env: &ImageEnv, s: &VllmSettings, releases: &[Release], confirm: bool, image: &str, activity: &dyn Fn() -> Activity, cancel: &AtomicBool,
               on_event: &mut dyn FnMut(Value), set_image: &mut dyn FnMut(&str) -> Result<()>) -> Result<Value> {
    check_start(confirm, &activity())?;
    let (planned, _) = crate::release_watch::suggest_image(releases);
    if image.trim() != planned {
        return Err(Error::new(format!("The image to use is now {planned}, not {}. Look at the plan again.", image.trim())));
    }
    let argv = pull_argv(s, &env.kind, &planned, &env.tools).map_err(Error::new)?;
    if let Some(g) = env.free_gb.filter(|g| *g < NEEDED_GB) {
        return Err(Error::new(format!("Only {g:.0} GB are free on the drive of the program's data, and an image of vLLM needs about {NEEDED_GB:.0} GB. Free some space, then try again. Nothing was pulled and nothing was changed.")));
    }
    let previous = s.inkling_image.trim().to_string();
    let mut rec = Record { previous: previous.clone(), image: planned.clone(), kind: env.kind.clone(), at: now(), state: "started".into() };
    write_record(&env.record, &rec)?;
    ev(on_event, json!({"kind": "step", "index": 1, "total": 3, "text": format!("Checking the computer: {} free", env.free_gb.map(|g| format!("{g:.0} GB")).unwrap_or_else(|| "disk space not readable (going on)".into()))}));
    ev(on_event, json!({"kind": "step", "index": 2, "total": 3, "text": format!("Downloading {planned} - this can take many minutes")}));
    ev(on_event, json!({"kind": "log", "text": format!("Running: {}", command_text(&argv))}));
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..]);
    let (mut layers, mut done) = (std::collections::BTreeSet::<String>::new(), std::collections::BTreeSet::<String>::new());
    let st = run_lines(cmd, cancel, &mut |_: Stream, line: &str| {
        // Docker prints "<layer id>: Pulling fs layer" / "Pull complete" / "Already exists": the share of finished layers is the progress
        if let Some((id, what)) = line.split_once(':') {
            let (id, what) = (id.trim().to_string(), what.trim());
            if id.len() >= 6 && id.chars().all(|c| c.is_ascii_hexdigit()) {
                layers.insert(id.clone());
                if what.starts_with("Pull complete") || what.starts_with("Already exists") {
                    done.insert(id);
                }
            }
        }
        on_event(json!({"kind": "log", "task": "vllm_image", "text": line}));
        if !layers.is_empty() {
            on_event(json!({"kind": "progress", "task": "vllm_image", "value": done.len() as f64 / layers.len() as f64, "text": format!("{} of {} parts of the image are done", done.len(), layers.len())}));
        }
    });
    let finish = |state: &str, rec: &mut Record| {
        rec.state = state.into();
        let _ = write_record(&env.record, rec);
    };
    let st = match st {
        Ok(st) => st,
        Err(e) if e.is_cancelled() => {
            finish("cancelled", &mut rec);
            return Ok(stopped("Cancelled. The download was stopped and no setting was changed (parts of the image that were already loaded stay in Docker's cache).", &planned));
        }
        Err(e) => {
            finish("failed", &mut rec);
            return Ok(json!({"task": "vllm_image", "action": "set", "ok": false, "stopped": false, "image": planned, "changed": false, "honest_limit": HONEST_LIMIT,
                             "text": format!("The download could not be started ({}). Is Docker installed and running? Nothing was pulled and no setting was changed.", e.0)}));
        }
    };
    if !st.success() {
        finish("failed", &mut rec);
        return Ok(json!({"task": "vllm_image", "action": "set", "ok": false, "stopped": false, "image": planned, "changed": false, "honest_limit": HONEST_LIMIT,
                         "text": format!("The download of {planned} failed (exit code {}); the log shows why. No setting was changed.", st.code().unwrap_or(-1))}));
    }
    ev(on_event, json!({"kind": "step", "index": 3, "total": 3, "text": "Saving the setting"}));
    if let Err(e) = set_image(&planned) {
        finish("failed", &mut rec);
        return Ok(json!({"task": "vllm_image", "action": "set", "ok": false, "stopped": false, "image": planned, "changed": false, "honest_limit": HONEST_LIMIT,
                         "text": format!("The image came, but the setting could not be saved ({}). It was not changed.", e.0)}));
    }
    finish("pulled", &mut rec);
    Ok(json!({"task": "vllm_image", "action": "set", "ok": true, "stopped": false, "image": planned, "previous": previous, "changed": true, "honest_limit": HONEST_LIMIT,
              "text": format!("The image {planned} is downloaded and is now the vLLM image for Inkling. Other models keep {}. {HONEST_LIMIT} \"Go back\" clears the Inkling image.", s.image.trim())}))
}

/// "Go back": clears `inkling_image`, so the pinned image is used for everything again. The pulled image stays in Docker (removing it is the person's choice).
pub fn run_back(env: &ImageEnv, s: &VllmSettings, confirm: bool, activity: &dyn Fn() -> Activity, set_image: &mut dyn FnMut(&str) -> Result<()>) -> Result<Value> {
    check_start(confirm, &activity())?;
    let previous = s.inkling_image.trim().to_string();
    if previous.is_empty() {
        return Err(Error::new("The Inkling image is not set, so there is nothing to go back from. Nothing was changed."));
    }
    set_image("")?;
    let _ = write_record(&env.record, &Record { previous: previous.clone(), image: String::new(), kind: env.kind.clone(), at: now(), state: "went_back".into() });
    Ok(json!({"task": "vllm_image", "action": "back", "ok": true, "stopped": false, "image": "", "previous": previous, "changed": true, "honest_limit": HONEST_LIMIT,
              "text": format!("The Inkling image ({previous}) is cleared: every model, Inkling included, uses {} again. The downloaded image stays in Docker; remove it there if you want the space back.", s.image.trim())}))
}
