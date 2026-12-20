//! "Check for newer releases" against a stand-in GitHub API (127.0.0.1, no token, no network): the word Inkling in the notes or not, the rate limit, offline, the 6-hour cache and the once-a-day own check.
mod common;

use common::fake_github::{Fake, Reply};
use ndforge_core::release_watch::*;
use ndforge_core::update::Config;
use serde_json::{json, Value};

const DAY: u64 = 24 * 3600;

fn watch(base: &str, dir: &std::path::Path) -> Watch {
    let cfg = Config { api_base: base.into(), allow_local: true, ..Config::production() };
    Watch { cfg, state_file: dir.join("release_watch.json"), repos: REPOS.iter().map(|r| r.to_string()).collect() }
}

fn release(tag: &str, name: &str, body: &str) -> Reply {
    Reply::Json(200, json!({"tag_name": tag, "name": name, "body": body, "draft": false, "prerelease": false, "published_at": "2026-11-26T10:00:00Z", "html_url": format!("https://github.com/x/{tag}")}).to_string(), vec![])
}

fn serve(f: &Fake, ollama: Reply, vllm: Reply) {
    f.set("/repos/ollama/ollama/releases/latest", ollama);
    f.set("/repos/vllm-project/vllm/releases/latest", vllm);
}

fn hits(f: &Fake) -> usize {
    f.hits.lock().unwrap().len()
}

fn by<'a>(v: &'a Value, repo: &str) -> &'a Value {
    v["releases"].as_array().unwrap().iter().find(|r| r["repo"] == repo).unwrap()
}

#[test]
fn the_notes_with_the_word_inkling_are_found_with_the_lines_around_it_and_the_others_are_not() {
    let (f, d) = (Fake::start(), tempfile::tempdir().unwrap());
    serve(&f, release("v0.40.19", "v0.40.19", "## Changes\n* Faster Metal kernels\n* Fix INKLING2 loop on long prompts, and a sentence after it.\n* Another line\nMore on inkling 2 mini support for CUDA.\n* Fix INKLING2 loop on long prompts, and a sentence after it."), release("v0.34.0", "v0.34.0", "Bug fixes only.\nNothing about the new model."));
    let r = check(&watch(&f.base, d.path()), false, 1_000_000);
    assert_eq!(r["ok"], true);
    let (o, v) = (by(&r, "ollama/ollama"), by(&r, "vllm-project/vllm"));
    assert_eq!((o["tag"].as_str(), o["version"].as_str(), o["published"].as_str(), o["inkling"].as_bool()), (Some("v0.40.19"), Some("0.40.19"), Some("2026-11-26T10:00:00Z"), Some(true)));
    let ex: Vec<&str> = o["excerpts"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
    assert_eq!(ex, vec!["* Fix INKLING2 loop on long prompts, and a sentence after it.", "More on inkling 2 mini support for CUDA."], "case-insensitive, equal lines once");
    assert_eq!((v["inkling"].as_bool(), v["excerpts"].as_array().unwrap().len()), (Some(false), 0));
    assert_eq!(r["inkling_in_notes"], true);
    let m = r["message"].as_str().unwrap();
    assert!(m.contains("ollama/ollama v0.40.19 (2026-11-26): the release notes mention Inkling") && m.contains("vllm-project/vllm v0.34.0 (2026-11-26): the release notes do not mention Inkling"), "{m}");
    // no token, no login: the stand-in saw plain requests for the two public addresses only
    assert_eq!(f.hits.lock().unwrap().clone(), vec!["/repos/ollama/ollama/releases/latest", "/repos/vllm-project/vllm/releases/latest"]);

    let (f2, d2) = (Fake::start(), tempfile::tempdir().unwrap());
    serve(&f2, release("v0.40.19", "Inkling 2 Mini support", "Nothing else."), release("v0.34.0", "v0.34.0", "x"));
    let r2 = check(&watch(&f2.base, d2.path()), false, 5);
    assert_eq!((by(&r2, "ollama/ollama")["inkling"].clone(), by(&r2, "ollama/ollama")["excerpts"][0].clone()), (json!(true), json!("Inkling 2 Mini support")), "the title counts too");
}

#[test]
fn a_long_line_is_cut_to_the_stretch_around_the_word_and_the_list_is_capped() {
    let long = format!("{} inkling {}", "a".repeat(500), "b".repeat(500));
    let ex = excerpts(&long);
    assert_eq!(ex.len(), 1);
    assert!(ex[0].chars().count() <= EXCERPT_CHARS + 2 && ex[0].contains("inkling") && ex[0].starts_with('…') && ex[0].ends_with('…'), "{}", ex[0]);
    let many = (0..20).map(|i| format!("line {i} mentions Inkling")).collect::<Vec<_>>().join("\n");
    assert_eq!(excerpts(&many).len(), MAX_EXCERPTS);
    assert!(excerpts("nothing here\nİ is not it").is_empty());
    let _ = excerpts("İnkling with a dotted capital I, ünïcödé and 日本語 inkling");          // odd letters never panic
    assert_eq!(excerpts("日本語 Inkling 日本語").len(), 1);
}

#[test]
fn the_answer_is_kept_for_six_hours_and_the_own_check_runs_once_a_day() {
    let (f, d) = (Fake::start(), tempfile::tempdir().unwrap());
    serve(&f, release("v0.40.19", "v0.40.19", "x"), release("v0.34.0", "v0.34.0", "x"));
    let w = watch(&f.base, d.path());
    let t0 = 10_000_000u64;
    let first = check(&w, false, t0);
    assert_eq!((first["cached"].clone(), hits(&f)), (json!(false), 2));
    let again = check(&w, false, t0 + CACHE_SECS - 1);
    assert_eq!((again["cached"].clone(), again["ok"].clone(), hits(&f)), (json!(true), json!(true), 2), "inside 6 hours: the saved answer, GitHub is not asked");
    assert_eq!(again["checked_at"], first["checked_at"]);
    let later = check(&w, false, t0 + CACHE_SECS);
    assert_eq!((later["cached"].clone(), hits(&f)), (json!(false), 4), "after 6 hours it asks again");
    // the program's own look: not within a day of the last attempt (it did not run before, so the first is allowed)
    let (f2, d2) = (Fake::start(), tempfile::tempdir().unwrap());
    serve(&f2, release("v0.40.19", "v0.40.19", "x"), release("v0.34.0", "v0.34.0", "x"));
    let w2 = watch(&f2.base, d2.path());
    let a1 = check(&w2, true, t0);
    assert_eq!((a1["skipped"].clone(), hits(&f2)), (json!(false), 2));
    let a2 = check(&w2, true, t0 + DAY - 1);
    assert_eq!((a2["skipped"].clone(), a2["cached"].clone(), hits(&f2)), (json!(true), json!(true), 2), "never twice in a day on its own");
    assert_eq!(by(&a2, "ollama/ollama")["tag"], "v0.40.19", "it still shows what is saved");
    let a3 = check(&w2, true, t0 + DAY);
    assert_eq!((a3["skipped"].clone(), hits(&f2)), (json!(false), 4));
    // a press of the button does not use up the day, and the own look does not need the button's cache
    let (f3, d3) = (Fake::start(), tempfile::tempdir().unwrap());
    serve(&f3, release("v0.40.19", "v0.40.19", "x"), release("v0.34.0", "v0.34.0", "x"));
    let w3 = watch(&f3.base, d3.path());
    check(&w3, false, t0);
    assert_eq!(check(&w3, true, t0 + 60)["skipped"], false);
}

#[test]
fn a_failed_own_check_counts_as_the_days_attempt_and_a_failure_never_replaces_the_saved_answer() {
    let (f, d) = (Fake::start(), tempfile::tempdir().unwrap());
    let w = watch(&f.base, d.path());
    let t0 = 20_000_000u64;
    serve(&f, Reply::Json(500, "{}".into(), vec![]), release("v0.34.0", "v0.34.0", "x"));
    let bad = check(&w, true, t0);
    assert_eq!((bad["ok"].clone(), bad["error"]["code"].clone()), (json!(false), json!("http")));
    let n = hits(&f);
    let skipped = check(&w, true, t0 + 3600);
    assert_eq!((skipped["skipped"].clone(), hits(&f)), (json!(true), n), "the failed attempt used up the day: no retry loop on a broken connection");
    // a good answer is saved, then GitHub fails: the saved one is shown with the plain error
    serve(&f, release("v0.40.19", "v0.40.19", "mentions inkling"), release("v0.34.0", "v0.34.0", "x"));
    let good = check(&w, false, t0 + 10);
    assert_eq!(good["ok"], true);
    serve(&f, Reply::Json(500, "{}".into(), vec![]), Reply::Json(500, "{}".into(), vec![]));
    let failed = check(&w, false, t0 + 10 + CACHE_SECS + 1);
    assert_eq!(failed["ok"], false);
    assert_eq!(by(&failed, "ollama/ollama")["inkling"], true, "the last saved answer stays");
    assert!(failed["message"].as_str().unwrap().contains("last one that was saved"));
    assert_eq!(status(&w)["checked_at"], good["checked_at"], "a failure does not move the saved time");
}

#[test]
fn the_rate_limit_and_being_offline_are_plain_messages() {
    let (f, d) = (Fake::start(), tempfile::tempdir().unwrap());
    f.set("/repos/ollama/ollama/releases/latest", Reply::Json(403, json!({"message": "API rate limit exceeded for 1.2.3.4."}).to_string(), vec![("x-ratelimit-remaining", "0")]));
    let r = check(&watch(&f.base, d.path()), false, 1);
    assert_eq!((r["ok"].clone(), r["error"]["code"].clone()), (json!(false), json!("rate_limit")));
    assert!(r["message"].as_str().unwrap().contains("limiting how often") && r["message"].as_str().unwrap().contains("Wait about an hour"));
    f.set("/repos/ollama/ollama/releases/latest", Reply::Json(429, "{}".into(), vec![]));
    assert_eq!(check(&watch(&f.base, d.path()), false, 2)["error"]["code"], "rate_limit");
    // offline: nothing listens
    let dead = { let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap(); format!("http://127.0.0.1:{}", l.local_addr().unwrap().port()) };
    let off = check(&watch(&dead, d.path()), false, 3);
    assert_eq!((off["ok"].clone(), off["error"]["code"].clone()), (json!(false), json!("offline")));
    assert!(off["message"].as_str().unwrap().contains("could not be reached") && off["message"].as_str().unwrap().contains("internet connection"));
    // a page that is not a release (a proxy's login page)
    f.set("/repos/ollama/ollama/releases/latest", Reply::Json(200, "<html>login</html>".into(), vec![]));
    assert_eq!(check(&watch(&f.base, d.path()), false, 4)["error"]["code"], "bad_answer");
    // only GitHub hosts in production: a stand-in address is refused when `allow_local` is off
    let prod = Watch { cfg: Config { api_base: f.base.clone(), allow_local: false, ..Config::production() }, state_file: d.path().join("p.json"), repos: vec!["ollama/ollama".into()] };
    assert_eq!(check(&prod, false, 5)["error"]["code"], "host_not_allowed");
}

#[test]
fn the_image_follows_the_newest_stable_vllm_at_or_above_the_minimum_else_the_nightly() {
    let rel = |repo: &str, tag: &str| Release { repo: repo.into(), tag: tag.into(), version: tag.trim_start_matches('v').into(), name: tag.into(), published: "2026-11-16T00:00:00Z".into(), url: String::new(), inkling: false, excerpts: vec![] };
    let (img, why) = suggest_image(&[rel("ollama/ollama", "v0.40.19"), rel("vllm-project/vllm", "v0.34.0")]);
    assert_eq!(img, "vllm/vllm-openai:nightly");
    assert!(why.contains("No stable vLLM release at or above 0.35.0") && why.contains("v0.34.0"));
    assert_eq!(suggest_image(&[rel("vllm-project/vllm", "v0.35.1")]).0, "vllm/vllm-openai:v0.35.1");
    assert_eq!(suggest_image(&[rel("vllm-project/vllm", "v0.35.0")]).0, "vllm/vllm-openai:v0.35.0");
    assert_eq!(suggest_image(&[rel("vllm-project/vllm", "v0.35.0rc1")]).0, "vllm/vllm-openai:nightly", "a release candidate is not a stable tag");
    assert_eq!(suggest_image(&[]).0, "vllm/vllm-openai:nightly");
    assert!(suggest_image(&[]).1.contains("Check for newer releases"));
    // through a check: the saved answer carries the suggestion
    let (f, d) = (Fake::start(), tempfile::tempdir().unwrap());
    serve(&f, release("v0.40.19", "v0.40.19", "x"), release("v0.35.2", "v0.35.2", "Inkling 2 loads."));
    let r = check(&watch(&f.base, d.path()), false, 9);
    assert_eq!((r["suggested_image"].clone(), r["vllm_stable_for_inkling"].clone()), (json!("vllm/vllm-openai:v0.35.2"), json!("v0.35.2")));
    assert_eq!(status(&watch(&f.base, d.path()))["suggested_image"], "vllm/vllm-openai:v0.35.2", "the saved answer is read without the network");
}
