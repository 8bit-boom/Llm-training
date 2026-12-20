//! "Check for newer releases" (docs/MOE_GUIDE.md section 7): asks the public GitHub REST API (no token, the updater's own network code: only GitHub hosts, the same plain failure texts, the
//! same rate-limit handling) for the latest STABLE release of ollama/ollama and vllm-project/vllm, and says whether the release notes mention Inkling, with the lines around the word, so the
//! owner sees when a release that supports Inkling appears. Nothing is installed and no setting is changed by looking.
//!
//! The answer is kept for 6 hours (a second press inside that time shows the saved answer and does not ask GitHub again); a check the program makes on its own (`auto`) runs at most once in 24 hours,
//! and an attempt counts even when it fails, so a computer without internet does not retry on every page. A failed look never replaces the saved answer.
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::reshape::moe_compat::{version_at_least, MIN_VLLM};
use crate::update::net;
use crate::update::{now_secs, Config, Failure};

pub const REPOS: [&str; 2] = ["ollama/ollama", "vllm-project/vllm"];
/// a button press inside this time shows the saved answer
pub const CACHE_SECS: u64 = 6 * 3600;
/// the program's own check runs at most this often
pub const AUTO_SECS: u64 = 24 * 3600;
/// one excerpt is at most this many characters, and at most this many excerpts are kept
pub const EXCERPT_CHARS: usize = 300;
pub const MAX_EXCERPTS: usize = 5;
/// the image the Inkling action uses when no stable tag at or above `MIN_VLLM` is known
pub const NIGHTLY_IMAGE: &str = "vllm/vllm-openai:nightly";
pub const VLLM_IMAGE_REPO: &str = "vllm/vllm-openai";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Release {
    pub repo: String,
    pub tag: String,
    /// the tag without a leading "v"
    pub version: String,
    pub name: String,
    pub published: String,
    pub url: String,
    /// the word "inkling" (any case) is in the title or the notes
    pub inkling: bool,
    /// the lines (or the stretch of a long line) around the word, each at most `EXCERPT_CHARS` long
    pub excerpts: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Saved {
    #[serde(default)]
    checked_at: u64,
    #[serde(default)]
    last_auto: u64,
    #[serde(default)]
    releases: Vec<Release>,
}

pub struct Watch {
    pub cfg: Config,
    pub state_file: PathBuf,
    pub repos: Vec<String>,
}

impl Watch {
    pub fn production() -> Watch {
        Watch { cfg: Config::production(), state_file: crate::paths::config_dir().join("release_watch.json"), repos: REPOS.iter().map(|r| r.to_string()).collect() }
    }
}

fn load(w: &Watch) -> Saved {
    std::fs::read(&w.state_file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

fn save(w: &Watch, s: &Saved) {
    let _ = crate::fsx::write_json_atomic(&w.state_file, s);
}

/// The lines of `text` that hold the word "inkling" (any case), trimmed; a line longer than `EXCERPT_CHARS` is cut to the stretch around the word, with "…" at the cut ends. Equal lines count once.
pub fn excerpts(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines() {
        let chars: Vec<char> = line.trim().chars().collect();
        let lower: Vec<char> = chars.iter().map(|c| c.to_lowercase().next().unwrap_or(*c)).collect();
        let needle: Vec<char> = "inkling".chars().collect();
        let Some(at) = lower.windows(needle.len()).position(|w| w == needle.as_slice()) else { continue };
        let piece: String = if chars.len() <= EXCERPT_CHARS {
            chars.iter().collect()
        } else {
            let start = at.saturating_sub(EXCERPT_CHARS / 2 - 10).min(chars.len() - EXCERPT_CHARS);
            let end = (start + EXCERPT_CHARS).min(chars.len());
            format!("{}{}{}", if start > 0 { "…" } else { "" }, chars[start..end].iter().collect::<String>().trim(), if end < chars.len() { "…" } else { "" })
        };
        if !out.contains(&piece) {
            out.push(piece);
        }
        if out.len() >= MAX_EXCERPTS {
            break;
        }
    }
    out
}

/// A release from GitHub's `releases/latest` answer. None for a draft or a prerelease (the endpoint never gives one; a stand-in or a proxy might).
pub fn release_from(repo: &str, v: &Value) -> Result<Option<Release>, Failure> {
    let tag = v["tag_name"].as_str().unwrap_or("").trim().to_string();
    if tag.is_empty() {
        return Err(net::fail("bad_answer", "GitHub's answer was not a release (a proxy page, perhaps). Try again later."));
    }
    if v["draft"].as_bool() == Some(true) || v["prerelease"].as_bool() == Some(true) {
        return Ok(None);
    }
    let (name, body) = (v["name"].as_str().unwrap_or("").to_string(), v["body"].as_str().unwrap_or(""));
    let mut ex = excerpts(&format!("{name}\n{body}"));
    ex.truncate(MAX_EXCERPTS);
    Ok(Some(Release { repo: repo.into(), version: tag.trim_start_matches(['v', 'V']).to_string(), tag, name, published: v["published_at"].as_str().unwrap_or("").to_string(),
                      url: v["html_url"].as_str().unwrap_or("").to_string(), inkling: !ex.is_empty(), excerpts: ex }))
}

fn fetch(w: &Watch) -> Result<Vec<Release>, Failure> {
    let mut out = Vec::new();
    for repo in &w.repos {
        let url = format!("{}/repos/{repo}/releases/latest", w.cfg.api_base);
        let text = net::get_text(&w.cfg, &url, true, "application/vnd.github+json", 2 << 20)?;
        let v: Value = serde_json::from_str(&text).map_err(|_| net::fail("bad_answer", "GitHub's answer was not a release (a proxy page, perhaps). Try again later."))?;
        if let Some(r) = release_from(repo, &v)? {
            out.push(r);
        }
    }
    Ok(out)
}

fn date_of(published: &str) -> &str {
    published.get(..10).unwrap_or(published)
}

fn line_of(r: &Release) -> String {
    let when = if r.published.is_empty() { String::new() } else { format!(" ({})", date_of(&r.published)) };
    format!("{} {}{when}: {}", r.repo, r.tag, if r.inkling { "the release notes mention Inkling" } else { "the release notes do not mention Inkling" })
}

/// The stable vLLM tag at or above `MIN_VLLM` among the releases, if there is one: `Some("v0.35.0")`.
pub fn stable_vllm_for_inkling(releases: &[Release]) -> Option<String> {
    releases.iter().find(|r| r.repo.ends_with("/vllm") && version_at_least(&r.version, MIN_VLLM) && r.version.split('.').all(|p| p.chars().all(|c| c.is_ascii_digit()))).map(|r| r.tag.clone())
}

/// The image the Inkling action would use: a stable tag at or above `MIN_VLLM` when the release check has seen one, else the nightly image. `(image, why)`.
pub fn suggest_image(releases: &[Release]) -> (String, String) {
    match stable_vllm_for_inkling(releases) {
        Some(tag) => (format!("{VLLM_IMAGE_REPO}:{tag}"), format!("vLLM {tag} is a stable release at or above {MIN_VLLM}.")),
        None => (NIGHTLY_IMAGE.into(), format!("No stable vLLM release at or above {MIN_VLLM} is known (the newest stable one the check saw is {}), so the nightly image is used.",
                                              releases.iter().find(|r| r.repo.ends_with("/vllm")).map(|r| r.tag.clone()).unwrap_or_else(|| "not looked up yet: press \"Check for newer releases\"".into()))),
    }
}

/// What is saved (no network): the releases of the last successful look and its time.
pub fn saved_releases(w: &Watch) -> Vec<Release> {
    load(w).releases
}

fn answer(s: &Saved, cached: bool, skipped: bool, error: Option<&Failure>) -> Value {
    let (image, why) = suggest_image(&s.releases);
    let message = match error {
        Some(f) => format!("{}{}", f.message, if s.releases.is_empty() { String::new() } else { " The answer below is the last one that was saved.".to_string() }),
        None if s.releases.is_empty() => "No release check has been made yet.".to_string(),
        None => s.releases.iter().map(line_of).collect::<Vec<_>>().join(". ") + ".",
    };
    json!({"ok": error.is_none(), "cached": cached, "skipped": skipped, "checked_at": s.checked_at, "releases": s.releases, "message": message,
           "error": error.map(|f| json!({"code": f.code, "message": f.message})), "inkling_in_notes": s.releases.iter().any(|r| r.inkling),
           "suggested_image": image, "suggested_why": why, "vllm_stable_for_inkling": stable_vllm_for_inkling(&s.releases), "cache_hours": CACHE_SECS / 3600})
}

/// The saved answer, without asking anyone.
pub fn status(w: &Watch) -> Value {
    answer(&load(w), true, false, None)
}

/// The check. `auto` = the program's own look: only when 24 hours have passed since the last one (else the saved answer, `skipped: true`); the button (`auto` false) shows the saved answer when it is
/// younger than 6 hours (`cached: true`) and asks GitHub otherwise. Always an `Ok`: a failure is `ok: false` with the plain `error` and the last saved answer, which a failure never replaces.
pub fn check(w: &Watch, auto: bool, now: u64) -> Value {
    let mut s = load(w);
    let fresh = |t: u64| t != 0 && now >= t && now - t < CACHE_SECS;
    if auto {
        let recent = s.last_auto != 0 && now >= s.last_auto && now - s.last_auto < AUTO_SECS;
        if recent {
            return answer(&s, true, true, None);
        }
        s.last_auto = now;          // the attempt counts, even when it fails
        save(w, &s);
    } else if fresh(s.checked_at) && !s.releases.is_empty() {
        return answer(&s, true, false, None);
    }
    match fetch(w) {
        Ok(releases) => {
            s.releases = releases;
            s.checked_at = now;
            save(w, &s);
            answer(&s, false, false, None)
        }
        Err(f) => answer(&s, false, false, Some(&f)),
    }
}

pub fn check_now(w: &Watch, auto: bool) -> Value {
    check(w, auto, now_secs())
}
