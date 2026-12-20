//! Is the software on this computer new enough for Inkling-2-Mini, and has the model's repository changed since this program was tested against it? Pure functions: the
//! caller reads the installed versions (the worker's `hello` answer, the llama.cpp install record, the vLLM settings); only `fetch_repo_state` talks to the network.
//!
//! Qwen4-35B-A3B has its own minimums (`FamilyMins`, `mins_of`): transformers 5.26.0 (5.25 only has the preview model type), llama.cpp b12969 for the converter, and nothing known for vLLM
//! and Ollama (experimental, shown as "not verified", decision D8). The constants below are Inkling's and stay as they are.
//!
//! The numbers (2026-11-26, docs/MOE_GUIDE.md "What changed upstream"): transformers 5.24.0 is the first release with the `inkling2_loop` model; llama.cpp build b12611 fixes the
//! per-expert NVFP4 scales of loop passes 2 and 3 (older builds give garbage after the first pass); vLLM 0.35 or a nightly image loads the model (0.34 does not). Nothing
//! here changes what Qwen or Gemma need: a finding exists only for the family `inkling2`.
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{Error, Result};

pub const MIN_TRANSFORMERS: &str = "5.24.0";
pub const MIN_LLAMA_BUILD: u32 = 12611;
pub const MIN_VLLM: &str = "0.35.0";
/// The first Ollama release that lists "Inkling 2 Mini" (v0.40.17, 10 Nov 2026; read from Ollama's release page on 2026-12-01). It is the minimum for the model's NAME to exist, not a promise that it runs on a PC.
pub const MIN_OLLAMA: &str = "0.40.17";
/// Said with EVERY Ollama line, whatever the version or whether the server answered: what Ollama's own notes say about where Inkling 2 Mini runs.
pub const OLLAMA_CAVEAT: &str = "Ollama's own release notes (v0.40.17, 10 Nov 2026) say Inkling 2 Mini is supported on Apple silicon only in that release and that PC support will follow; the later releases up to v0.40.19 only mention Metal speed-ups and general Inkling fixes, so PC (NVIDIA or CPU) support has not been announced. On a Windows/NVIDIA or Linux server, use llama.cpp or Unsloth Studio for this model instead of Ollama.";
/// How to update a server this program cannot update (it never installs or changes Ollama, and runs no command there).
pub const OLLAMA_UPDATE_HOWTO: &str = "This program does not update Ollama, and it runs no command on that server. Update it the way it was installed there: the installer from ollama.com on Windows or macOS, the install script or the package on Linux, or a newer Ollama app or image on a NAS such as TrueNAS (the server's own update path). Then press \"Check the software again\".";
/// The Hugging Face revision of thinkingmachines/Inkling-2-Mini this program was written against (2026-11-24, "Add evaluation results").
pub const TESTED_SHA: &str = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195";
pub const REPO: &str = "thinkingmachines/Inkling-2-Mini";
/// the research checkpoint that was trained for 1 or 2 loop passes
pub const VARLOOP_REPO: &str = "thinkingmachines/TML-d24-varloop-research";

/// The minimums of a family that needs special software (a family that is not listed needs nothing special).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamilyMins {
    pub family: &'static str,
    pub name: &'static str,
    pub transformers: &'static str,
    pub llama_build: u32,
    /// the Hugging Face repository the cut code was written against, and the revision it was tested on (the full hash; the check compares by prefix)
    pub repo: &'static str,
    pub tested_sha: &'static str,
}

pub const FAMILIES: [FamilyMins; 2] = [
    FamilyMins { family: "inkling2", name: "Inkling-2-Mini", transformers: MIN_TRANSFORMERS, llama_build: MIN_LLAMA_BUILD, repo: REPO, tested_sha: TESTED_SHA },
    // transformers 5.26.0 (2026-12-02) is the first release with qwen4_moe (5.25.1 has only the internal preview qwen4_exp); llama.cpp b12969 is the first build whose converter has
    // `conversion/qwen4exp.py` (b12966 does not). The runtime side is assumed to need the same build (GitHub's API was not reachable when this was written).
    FamilyMins { family: "qwen4", name: "Qwen4-35B-A3B", transformers: "5.26.0", llama_build: 12969, repo: "Qwen/Qwen4-35B-A3B", tested_sha: "849378c8db0d4537b7c6731738147378729d8920" },
];

pub fn mins_of(family: &str) -> Option<&'static FamilyMins> {
    FAMILIES.iter().find(|f| f.family == family)
}

/// The transformers version a family needs; Inkling's when the family needs nothing special (the old one-click upgrade).
pub fn min_transformers_of(family: &str) -> &'static str {
    mins_of(family).map(|f| f.transformers).unwrap_or(MIN_TRANSFORMERS)
}

/// What is installed here; None = not known (not installed, or not asked yet).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Have {
    #[serde(default)]
    pub transformers: Option<String>,
    /// the llama.cpp release tag, "b12649"
    #[serde(default)]
    pub llama_tag: Option<String>,
    /// the vLLM docker image or version the settings use ("vllm/vllm-openai:v0.34.0", "vllm/vllm-openai:nightly", "0.35.1")
    #[serde(default)]
    pub vllm: Option<String>,
}

/// One line of the check: "ok" / "too_old" / "unknown" (cannot be told: not installed or not asked), with plain words and what to do.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    pub tool: String,
    pub need: String,
    pub have: Option<String>,
    pub status: String,
    pub message: String,
    /// the action in plain words ("" when ok)
    pub fix: String,
    /// a command to run by hand where there is one (the program runs nothing for you here), and how to go back
    pub command: Option<String>,
    pub rollback: Option<String>,
    /// what stops working when this is missing: "all" (the model cannot be used at all) or a part ("export", "teacher")
    pub blocks: String,
}

/// "5.17.0" -> [5, 17, 0]; a suffix like "rc1" or ".dev0" stops the numbers.
pub fn parse_version(v: &str) -> Vec<u32> {
    let v = v.trim().trim_start_matches(['v', 'V']);
    let mut out = Vec::new();
    for part in v.split('.') {
        let digits: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
        match digits.parse::<u32>() {
            Ok(n) => out.push(n),
            Err(_) => break,
        }
        if digits.len() != part.len() {
            break;
        }
    }
    out
}

/// have >= need, numbers compared left to right, missing numbers count as 0. A development build of the needed release ("5.24.0.dev0") counts as older than the release itself.
pub fn version_at_least(have: &str, need: &str) -> bool {
    let (h, n) = (parse_version(have), parse_version(need));
    let len = h.len().max(n.len());
    for i in 0..len {
        let (a, b) = (h.get(i).copied().unwrap_or(0), n.get(i).copied().unwrap_or(0));
        if a != b {
            return a > b;
        }
    }
    !(have.to_ascii_lowercase().contains("dev") && h == n)
}

/// Before an export starts (it takes long): does the installed llama.cpp know this family's architecture? Only a family with a stated minimum is checked (Inkling-2-Mini, Qwen4-35B-A3B; every other
/// model is left alone). `tag` is the installed llama.cpp release ("b12649"). Err(plain text) when the build is older than the family needs; Ok when it is new enough, when no llama.cpp record
/// exists or the tag cannot be read (the converter's own message then says what is wrong, with a hint).
pub fn llama_ready_for_export(family: &str, tag: Option<&str>) -> std::result::Result<(), String> {
    let (Some(m), Some(tag)) = (mins_of(family), tag) else { return Ok(()) };
    match llama_build(tag) {
        Some(b) if b < m.llama_build => Err(format!(
            "Your llama.cpp ({tag}) is too old for {}: its converter needs build b{} or newer and would stop with \"Model ... is not supported\". Update it in Settings, llama.cpp (Install the newest), then export again. Nothing was started.",
            m.name, m.llama_build)),
        _ => Ok(()),
    }
}

/// "b12649" -> 12649
pub fn llama_build(tag: &str) -> Option<u32> {
    tag.trim().strip_prefix('b').and_then(|n| n.parse().ok())
}

/// Does this vLLM setting load Inkling? Some(true) for a nightly image or version 0.35 and newer, Some(false) for an older pinned one, None when it cannot be read.
pub fn vllm_loads_inkling(setting: &str) -> Option<bool> {
    let s = setting.trim().to_ascii_lowercase();
    if s.is_empty() {
        return None;
    }
    let tag = s.rsplit(':').next().unwrap_or(&s);
    if tag.contains("nightly") || tag.contains("main") {
        return Some(true);
    }
    let v = parse_version(tag);
    if v.len() < 2 {
        return None;
    }
    Some(version_at_least(tag, MIN_VLLM))
}

fn finding(tool: &str, need: &str, have: Option<&str>, ok: Option<bool>, too_old: String, unknown: String, fix: &str, command: Option<&str>, rollback: Option<&str>, blocks: &str) -> Finding {
    let (status, message) = match ok {
        Some(true) => ("ok", format!("{tool} {} is new enough (needs {need}).", have.unwrap_or(""))),
        Some(false) => ("too_old", too_old),
        None => ("unknown", unknown),
    };
    Finding { tool: tool.into(), need: need.into(), have: have.map(String::from), status: status.into(), message, fix: if ok == Some(true) { String::new() } else { fix.into() },
              command: if ok == Some(true) { None } else { command.map(String::from) }, rollback: if ok == Some(true) { None } else { rollback.map(String::from) }, blocks: blocks.into() }
}

/// The checks for a family; an empty list for every family that needs nothing special.
pub fn findings(family: &str, have: &Have) -> Vec<Finding> {
    if family == "qwen4" {
        return qwen4_findings(have);
    }
    if family != "inkling2" {
        return Vec::new();
    }
    let mut out = Vec::new();
    let t = have.transformers.as_deref();
    out.push(finding("transformers", &format!("{MIN_TRANSFORMERS} or newer"), t, t.map(|v| version_at_least(v, MIN_TRANSFORMERS)),
        format!("The training software (transformers {}) is too old for Inkling-2-Mini: the model type was added in transformers {MIN_TRANSFORMERS}. Cutting experts, Try first, healing and training need it; cutting loop passes or experts per token and exporting do not.", t.unwrap_or("?")),
        "The training software is not installed or its version could not be read. Run Training setup, then check again.".into(),
        "Upgrade the training software: it only adds the new model type, Qwen and Gemma keep working. Run the command in the program's Python environment.",
        Some(&format!("uv pip install \"transformers>={MIN_TRANSFORMERS},<6\"")), t.map(|v| format!("uv pip install \"transformers=={v}\"")).as_deref(), "measure, try, heal, train"));
    let l = have.llama_tag.as_deref();
    out.push(finding("llama.cpp", &format!("build b{MIN_LLAMA_BUILD} or newer"), l, l.and_then(llama_build).map(|b| b >= MIN_LLAMA_BUILD),
        format!("llama.cpp {} is older than b{MIN_LLAMA_BUILD}. Older builds read the packed experts wrongly after the first loop pass (the model's perplexity is about 130 instead of 7.65), so an export would be garbage.", l.unwrap_or("?")),
        "llama.cpp is not installed here, or its build number could not be read. Install it from the Export step, then check again.".into(),
        "Install the newest llama.cpp (Settings, llama.cpp, Install the newest).", None, None, "export"));
    let v = have.vllm.as_deref();
    out.push(finding("vLLM", &format!("{MIN_VLLM} or a nightly image"), v, v.and_then(vllm_loads_inkling),
        format!("vLLM {} cannot load Inkling-2-Mini: it needs 0.35 or newer, or the nightly image. The program's own pin is 0.34, so the teacher for healing falls back to the slower in-process packed teacher.", v.unwrap_or("?")),
        "vLLM is not set up (it is optional). Healing then uses the in-process packed teacher, which is slower.".into(),
        "Choose the nightly image in Settings, vLLM (this only changes the Inkling teacher; other models keep the pinned image).", Some("vllm/vllm-openai:nightly"), None, "teacher"));
    out
}

/// The checks for Qwen4-35B-A3B: transformers 5.26.0 and llama.cpp b12969, and two lines that say what is NOT known (vLLM, Ollama: experimental until tested on the owner's PC, decision D8).
fn qwen4_findings(have: &Have) -> Vec<Finding> {
    let m = mins_of("qwen4").expect("qwen4 is in FAMILIES");
    let mut out = Vec::new();
    let t = have.transformers.as_deref();
    out.push(finding("transformers", &format!("{} or newer", m.transformers), t, t.map(|v| version_at_least(v, m.transformers)),
        format!("The training software (transformers {}) is too old for Qwen4-35B-A3B: the model type qwen4_moe was added in transformers {} (5.25 has only an internal preview of it). Loading it for Try first, healing and training needs it; looking at the model (inspect) and exporting a finished model do not.", t.unwrap_or("?"), m.transformers),
        "The training software is not installed or its version could not be read. Run Training setup, then check again.".into(),
        "Upgrade the training software: it only adds the new model type, Qwen3.5 and Gemma keep working. Run the command in the program's Python environment (or use the Upgrade transformers button).",
        Some(&format!("uv pip install \"transformers>={},<6\"", m.transformers)), t.map(|v| format!("uv pip install \"transformers=={v}\"")).as_deref(), "measure, try, heal, train"));
    let l = have.llama_tag.as_deref();
    out.push(finding("llama.cpp", &format!("build b{} or newer", m.llama_build), l, l.and_then(llama_build).map(|b| b >= m.llama_build),
        format!("llama.cpp {} is older than b{}. Older builds cannot convert Qwen4-35B-A3B (its converter file was added in b12969), so an export would fail.", l.unwrap_or("?"), m.llama_build),
        "llama.cpp is not installed here, or its build number could not be read. Install it from the Export step, then check again.".into(),
        "Install the newest llama.cpp (Settings, llama.cpp, Install the newest). Other models keep working with the build you have.", None, None, "export"));
    let v = have.vllm.as_deref();
    out.push(Finding { tool: "vLLM".into(), need: "not verified".into(), have: v.map(String::from), status: "unknown".into(),
        message: "vLLM for Qwen4-35B-A3B is experimental and hidden until it has been tried on this PC: the model needs its own image (vllm/vllm-openai:qwen4) and remote code, and the RTX 5090 is not in the published hardware list. The program does not use vLLM for it.".into(),
        fix: String::new(), command: None, rollback: None, blocks: "teacher (not used)".into() });
    out.push(Finding { tool: "Ollama".into(), need: "not verified".into(), have: None, status: "unknown".into(),
        message: "Ollama lists a qwen4 model in its library, but whether it loads a cut of Qwen4-35B-A3B (a custom GGUF) is not known; the program does not install into Ollama for it until that was tried on this PC.".into(),
        fix: String::new(), command: None, rollback: None, blocks: "export install (not offered)".into() });
    out
}

/// What the quick look at one Ollama server found (`GET /api/version`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaSeen {
    pub name: String,
    pub url: String,
    /// None = not checked (the server did not answer in time)
    pub version: Option<String>,
    pub error: Option<String>,
}

/// Asks every configured Ollama server for its version, all at once, each with a short timeout (the answer is at most about 3 seconds away, however many servers are listed and whatever they do).
pub fn probe_ollama(servers: &[(String, String)]) -> Vec<OllamaSeen> {
    let handles: Vec<_> = servers.iter().cloned().map(|(name, url)| std::thread::spawn(move || {
        let c = crate::export::ollama::Ollama::quick(&url);
        match c.version() {
            Ok(v) if v != "?" => OllamaSeen { name, url, version: Some(v), error: None },
            Ok(_) => OllamaSeen { name, url, version: None, error: Some("it answered, but not with a version number".into()) },
            Err(_) => OllamaSeen { name, url, version: None, error: Some("no answer within 3 seconds (it is off, or not reachable from this computer)".into()) },
        }
    })).collect();
    handles.into_iter().zip(servers).map(|(h, (name, url))| h.join().unwrap_or(OllamaSeen { name: name.clone(), url: url.clone(), version: None, error: Some("the check failed".into()) })).collect()
}

/// The "Ollama" line of the software list. Unlike the others it is about a SERVER the person runs (this PC or another computer): the program only reads its version and never changes it.
/// Too old = a version before `MIN_OLLAMA`; "ok" only means the model's name exists there, NOT that the model runs on that server: the caveat about Apple silicon is part of the message every time.
/// It blocks only the Ollama step of the export (`blocks: "export install"`); `summary` and the plans never read it, so an old Ollama or a PC without support stops nothing else.
pub fn ollama_finding(seen: &[OllamaSeen]) -> Finding {
    let need = format!("{MIN_OLLAMA} or newer");
    let line = |o: &OllamaSeen| match &o.version {
        Some(v) if version_at_least(v, MIN_OLLAMA) => format!("{} runs Ollama {v}: new enough for the model's name (needs {MIN_OLLAMA})", o.name),
        Some(v) => format!("{} runs Ollama {v}: too old, Inkling 2 Mini first appears in Ollama {MIN_OLLAMA}", o.name),
        None => format!("{}: not checked ({})", o.name, o.error.as_deref().unwrap_or("no answer")),
    };
    let known: Vec<&OllamaSeen> = seen.iter().filter(|o| o.version.is_some()).collect();
    let old = known.iter().any(|o| !version_at_least(o.version.as_deref().unwrap_or(""), MIN_OLLAMA));
    let status = if seen.is_empty() || known.is_empty() { "unknown" } else if old { "too_old" } else { "ok" };
    let lines = if seen.is_empty() { "No Ollama server is set up (Export, Ollama), so nothing was checked.".to_string() } else { format!("{}.", seen.iter().map(line).collect::<Vec<_>>().join("; ")) };
    let have = if known.is_empty() { None } else { Some(known.iter().map(|o| format!("{} {}", o.name, o.version.as_deref().unwrap_or(""))).collect::<Vec<_>>().join(", ")) };
    Finding { tool: "Ollama".into(), need, have, status: status.into(), message: format!("{lines} {OLLAMA_CAVEAT}"),
              fix: if status == "ok" { String::new() } else { OLLAMA_UPDATE_HOWTO.into() }, command: None, rollback: None, blocks: "export install".into() }
}

/// "ok" when nothing blocks the whole model, else a one-line summary of what is old, for a banner.
pub fn summary(fs: &[Finding]) -> Option<String> {
    summary_for("inkling2", fs)
}

/// `summary` for a family's own name.
pub fn summary_for(family: &str, fs: &[Finding]) -> Option<String> {
    let old: Vec<&str> = fs.iter().filter(|f| f.status == "too_old").map(|f| f.tool.as_str()).collect();
    if old.is_empty() {
        None
    } else {
        Some(format!("Upgrade needed for {}: {}.", mins_of(family).map(|m| m.name).unwrap_or("Inkling-2-Mini"), old.join(", ")))
    }
}

/// What a look at the model's repository found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepoState {
    pub repo: String,
    pub tested_sha: String,
    pub latest_sha: Option<String>,
    pub changed: bool,
    pub last_modified: Option<String>,
    /// files whose names suggest the model itself changed (weights, config, chat template)
    pub watched_files: Vec<String>,
    pub message: String,
}

/// Compares Hugging Face's answer for the repository with the revision this program was tested on.
pub fn repo_state(info: &Value) -> RepoState {
    repo_state_for("inkling2", info)
}

/// `repo_state` for a family's repository and tested revision (a revision counts as the same when one hash starts with the other, so a short hash in the answer is fine).
pub fn repo_state_for(family: &str, info: &Value) -> RepoState {
    let (repo, tested_sha) = mins_of(family).map(|m| (m.repo, m.tested_sha)).unwrap_or((REPO, TESTED_SHA));
    let latest = info["sha"].as_str().map(String::from);
    let changed = latest.as_deref().is_some_and(|s| s != tested_sha && !(s.len() >= 7 && (tested_sha.starts_with(s) || s.starts_with(tested_sha))));
    let files: Vec<String> = info["siblings"].as_array().map(|a| a.iter().filter_map(|f| f["rfilename"].as_str()).filter(|n| n.ends_with(".safetensors") || ["config.json", "chat_template.jinja", "hf_quant_config.json", "tokenizer.json"].contains(n)).map(String::from).collect()).unwrap_or_default();
    let message = match (&latest, changed) {
        (None, _) => "The repository's revision could not be read.".to_string(),
        (Some(_), false) => format!("{repo} is unchanged since the version this program was tested with ({}).", &tested_sha[..7]),
        (Some(s), true) => format!("{repo} has new changes ({} instead of {}). The cut code was tested against the older files: look at the changes (config.json, weights, chat template) before cutting, and use Try first to see whether the model still behaves.", &s[..s.len().min(7)], &tested_sha[..7]),
    };
    RepoState { repo: repo.into(), tested_sha: tested_sha.into(), latest_sha: latest, changed, last_modified: info["lastModified"].as_str().map(String::from), watched_files: files, message }
}

fn base() -> String {
    std::env::var("NDFORGE_HF_URL").unwrap_or_else(|_| "https://huggingface.co".into())
}

/// Asks Hugging Face for the repository's current revision (a few kilobytes; no weights).
pub fn fetch_repo_state() -> Result<RepoState> {
    fetch_repo_state_for("inkling2")
}

/// `fetch_repo_state` for a family's repository.
pub fn fetch_repo_state_for(family: &str) -> Result<RepoState> {
    let repo_name = mins_of(family).map(|m| m.repo).unwrap_or(REPO);
    let url = format!("{}/api/models/{repo_name}", base());
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(10)).timeout_read(Duration::from_secs(30)).build();
    let mut req = agent.get(&url).set("User-Agent", "nd-lore-forge");
    if let Some(auth) = crate::general::hub_authorization() {
        req = req.set("Authorization", &auth);
    }
    match req.call() {
        Ok(r) => Ok(repo_state_for(family, &r.into_json::<Value>().map_err(|e| Error::new(format!("Hugging Face's answer was not readable: {e}")))?)),
        Err(ureq::Error::Status(401 | 403, _)) => Err(Error::new(crate::general::hub_refused(&format!("access to {repo_name}")))),
        Err(ureq::Error::Status(code, _)) => Err(Error::new(format!("Hugging Face answered with an error ({code}) for {repo_name}. Try again in a moment."))),
        Err(ureq::Error::Transport(t)) => Err(Error::new(format!("Hugging Face could not be reached. Check the internet connection. [{t}]"))),
    }
}

/// The whole answer of the window command `moe_compat`.
pub fn report(family: &str, have: &Have, repo: Option<&RepoState>) -> Value {
    report_with_ollama(family, have, repo, None)
}

/// `report` plus the "Ollama" line (`ollama` = what the quick look found; None = not looked at, the line is left out). The banner `summary` is made from the other lines only.
pub fn report_with_ollama(family: &str, have: &Have, repo: Option<&RepoState>, ollama: Option<&[OllamaSeen]>) -> Value {
    let mut fs = findings(family, have);
    let sum = summary_for(family, &fs);
    let mut v = json!({"family": family, "summary": sum, "repo": repo, "tested_sha": mins_of(family).map(|m| m.tested_sha).unwrap_or(TESTED_SHA)});
    if let (Some(seen), false, "inkling2") = (ollama, fs.is_empty(), family) {
        fs.push(ollama_finding(seen));
        v["ollama"] = json!(seen);
        v["ollama_caveat"] = json!(OLLAMA_CAVEAT);
    }
    v["findings"] = json!(fs);
    v
}
