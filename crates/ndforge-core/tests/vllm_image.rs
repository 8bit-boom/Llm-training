//! "Use the vLLM image that loads Inkling" against a stand-in docker script: no network, no real Docker. The setting changes only after a successful pull; every failure changes nothing.
#![cfg(unix)]
use std::cell::RefCell;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use ndforge_core::release_watch::Release;
use ndforge_core::settings::VllmSettings;
use ndforge_core::update::install::Activity;
use ndforge_core::vllm::{settings_for, teacher_engine_job, teacher_identity};
use ndforge_core::vllm_image::*;
use serde_json::{json, Value};

fn script(p: &Path, body: &str) {
    std::fs::write(p, body).unwrap();
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// Switch files in the stand-in's folder: `fail` (the pull fails), `slow` (it waits 30 s). `docker.log` has every call.
struct Fake {
    d: tempfile::TempDir,
    env: ImageEnv,
}

fn fake(kind: &str, free_gb: Option<f64>) -> Fake {
    let d = tempfile::tempdir().unwrap();
    let p = d.path();
    let ds = p.display();
    let body = format!("#!/bin/sh\nD={ds}\necho \"$@\" >> $D/docker.log\nif [ -f $D/slow ]; then sleep 30; fi\nif [ -f $D/fail ]; then echo 'Error response from daemon: manifest unknown' >&2; exit 1; fi\nprintf 'nightly: Pulling from vllm/vllm-openai\\n'\nprintf 'aaaaaaaa1111: Pulling fs layer\\nbbbbbbbb2222: Pulling fs layer\\naaaaaaaa1111: Pull complete\\nbbbbbbbb2222: Pull complete\\nStatus: Downloaded newer image\\n'\n");
    for n in ["docker", "wsl", "wslc"] {
        script(&p.join(n), &body);
    }
    let tools = Tools { docker: p.join("docker").display().to_string(), wsl: p.join("wsl").display().to_string(), wslc: p.join("wslc").display().to_string() };
    Fake { env: ImageEnv { record: p.join("data/vllm_image_update.json"), tools, kind: kind.into(), free_gb }, d }
}

impl Fake {
    fn log(&self) -> Vec<String> {
        std::fs::read_to_string(self.d.path().join("docker.log")).unwrap_or_default().lines().map(String::from).collect()
    }
    fn flag(&self, n: &str) {
        std::fs::write(self.d.path().join(n), "1").unwrap();
    }
}

fn idle() -> Activity {
    Activity::default()
}

fn vllm_release(tag: &str) -> Vec<Release> {
    vec![Release { repo: "vllm-project/vllm".into(), tag: tag.into(), version: tag.trim_start_matches('v').into(), name: tag.into(), published: "2026-11-16T00:00:00Z".into(), url: String::new(), inkling: false, excerpts: vec![] }]
}

const NIGHTLY: &str = "vllm/vllm-openai:nightly";

/// Runs the update with a recorder for the setting and the events.
fn run(f: &Fake, s: &VllmSettings, releases: &[Release], confirm: bool, image: &str, act: Activity) -> (ndforge_core::Result<Value>, Vec<String>, Vec<Value>) {
    let set = RefCell::new(Vec::<String>::new());
    let mut events = Vec::new();
    let r = run_set(&f.env, s, releases, confirm, image, &|| act.clone(), &AtomicBool::new(false), &mut |e| events.push(e), &mut |i| { set.borrow_mut().push(i.to_string()); Ok(()) });
    (r, set.into_inner(), events)
}

#[test]
fn the_default_is_empty_and_only_inkling_uses_the_image_when_it_is_set() {
    let mut s = VllmSettings::default();
    assert_eq!(s.inkling_image, "", "empty = the pinned image for everything");
    assert_eq!(s.image, "vllm/vllm-openai:v0.34.0");
    for m in ["thinkingmachines/Inkling-2-Mini", "inkling2", "D:/models/inkling-2-mini"] {
        assert_eq!(settings_for(&s, m).image, s.image, "{m}: nothing set, nothing changes");
    }
    s.inkling_image = NIGHTLY.into();
    for m in ["thinkingmachines/Inkling-2-Mini", "inkling2", "D:/models/inkling-2-mini"] {
        assert_eq!(settings_for(&s, m).image, NIGHTLY, "{m}");
    }
    for m in ["Qwen/Qwen3.8-27B", "google/gemma-4", "Someone/Finetune", ""] {
        assert_eq!(settings_for(&s, m).image, "vllm/vllm-openai:v0.34.0", "{m} keeps the pinned image");
    }
    // the worker's engine object and the cache identity follow the image of the model they are made for
    assert_eq!(teacher_engine_job(&settings_for(&s, "Inkling"), None)["container"]["image"], NIGHTLY);
    assert_eq!(teacher_engine_job(&settings_for(&s, "Qwen/Qwen3.8-27B"), None)["container"]["image"], "vllm/vllm-openai:v0.34.0");
    assert_eq!(teacher_identity(&settings_for(&s, "Someone/Finetune"), "Someone/Finetune")["engine"], "vllm-0.34.0");
    assert_eq!(teacher_identity(&settings_for(&s, "Inkling"), "Inkling")["engine"], "vllm-nightly");
    // a settings file from before this setting existed still loads
    let old: VllmSettings = serde_json::from_value(json!({"enabled": true, "image": "vllm/vllm-openai:v0.34.0"})).unwrap();
    assert_eq!(old.inkling_image, "");
}

#[test]
fn the_inkling_teacher_route_is_still_refused_on_purpose_whatever_the_image() {
    let d = tempfile::tempdir().unwrap();
    std::env::set_var("NDFORGE_CONFIG_DIR", d.path());
    let mut set = ndforge_core::settings::Settings::default();
    set.vllm.enabled = true;
    set.vllm.teacher.enabled = true;
    set.vllm.inkling_image = NIGHTLY.into();
    set.save();
    let spec: ndforge_core::reshape::runs::HealSpec = serde_json::from_value(json!({"tokens_m": 40, "vllm": {"teacher_cache": true}})).unwrap();
    let e = ndforge_core::reshape::runs::vllm_teacher_gate(d.path(), &spec, "thinkingmachines/Inkling-2-Mini", "cache").unwrap_err();
    assert!(e.0.contains("not built for Inkling-2-Mini yet") && e.0.contains("in this program's own process"), "{}", e.0);
}

#[test]
fn the_plan_names_the_image_the_command_the_disk_and_the_honest_limit() {
    let f = fake("docker", Some(120.0));
    let s = VllmSettings::default();
    let p = plan_view(&s, &f.env, &vllm_release("v0.34.0"));
    assert_eq!((p["image"].as_str(), p["ready"].as_bool(), p["can_go_back"].as_bool(), p["needed_gb"].as_f64()), (Some(NIGHTLY), Some(true), Some(false), Some(30.0)));
    assert!(p["command"].as_str().unwrap().ends_with(&format!("docker pull {NIGHTLY}")) && p["why"].as_str().unwrap().contains("nightly"));
    assert!(p["honest_limit"].as_str().unwrap().contains("Healing still uses the slower in-process teacher until a vLLM route for the packed Inkling is verified"));
    assert!(p["will_do"].as_array().unwrap().iter().any(|x| x.as_str().unwrap().contains("Healing still uses the slower in-process teacher")));
    // a stable tag at or above the minimum is preferred once the release check has seen one
    assert_eq!(plan_view(&s, &f.env, &vllm_release("v0.35.0"))["image"], "vllm/vllm-openai:v0.35.0");
    // every way of running the engine has its own pull command; those without an image say so
    let argv = |kind: &str, s: &VllmSettings| pull_argv(s, kind, NIGHTLY, &Tools::default());
    assert_eq!(argv("docker", &s).unwrap(), vec!["docker", "pull", NIGHTLY]);
    assert_eq!(argv("docker_wsl", &s).unwrap(), vec!["wsl.exe", "--", "docker", "pull", NIGHTLY]);
    assert_eq!(argv("docker_wsl", &VllmSettings { distro: "Ubuntu".into(), ..s.clone() }).unwrap(), vec!["wsl.exe", "-d", "Ubuntu", "--", "docker", "pull", NIGHTLY]);
    assert_eq!(argv("wslc", &s).unwrap(), vec!["wslc", "pull", "-q", NIGHTLY]);
    assert_eq!(argv("wslc", &VllmSettings { wslc: json!({"pull": "wslc image pull {image}"}), ..s.clone() }).unwrap(), vec!["wslc", "image", "pull", NIGHTLY], "the person's template");
    assert!(argv("wslc", &VllmSettings { wslc: json!({"pull": "wslc pull"}), ..s.clone() }).unwrap_err().contains("{image}"));
    for (kind, word) in [("wsl", "WSL"), ("url", "server"), ("missing", "No way to run Docker")] {
        let e = argv(kind, &s).unwrap_err();
        assert!(e.contains(word), "{kind}: {e}");
        let p = plan_view(&s, &ImageEnv { kind: kind.into(), ..f.env.clone() }, &[]);
        assert_eq!((p["ready"].as_bool(), p["problem"].as_str().is_some()), (Some(false), true));
    }
}

#[test]
fn a_successful_pull_sets_the_image_after_the_pull_with_progress_and_a_record_of_the_previous_value() {
    for (kind, first) in [("docker", "pull"), ("docker_wsl", "--"), ("wslc", "pull")] {
        let f = fake(kind, Some(200.0));
        let s = VllmSettings { distro: "Ubuntu".into(), inkling_image: "vllm/vllm-openai:v0.33.0".into(), ..VllmSettings::default() };
        let (r, set, events) = run(&f, &s, &vllm_release("v0.34.0"), true, NIGHTLY, idle());
        let r = r.unwrap();
        assert_eq!((r["ok"].as_bool(), r["changed"].as_bool(), r["image"].as_str(), r["previous"].as_str()), (Some(true), Some(true), Some(NIGHTLY), Some("vllm/vllm-openai:v0.33.0")), "{kind}");
        assert_eq!(set, vec![NIGHTLY], "{kind}: the setting is set once, after the pull");
        let log = f.log();
        assert_eq!(log.len(), 1, "{kind}: {log:?}");
        assert!(log[0].contains(NIGHTLY) && log[0].starts_with(if kind == "docker_wsl" { "-d Ubuntu" } else { first }), "{kind}: {}", log[0]);
        assert!(r["text"].as_str().unwrap().contains("Other models keep vllm/vllm-openai:v0.34.0") && r["text"].as_str().unwrap().contains("Healing still uses the slower in-process teacher"));
        // progress events: steps, the log lines, and the share of finished layers
        assert!(events.iter().any(|e| e["kind"] == "step" && e["task"] == "vllm_image" && e["text"].as_str().unwrap().contains("Downloading")));
        assert!(events.iter().any(|e| e["kind"] == "log" && e["text"].as_str().unwrap().contains("Pull complete")));
        let prog: Vec<f64> = events.iter().filter(|e| e["kind"] == "progress").map(|e| e["value"].as_f64().unwrap()).collect();
        assert_eq!(prog.last().copied(), Some(1.0), "{kind}: {prog:?}");
        // the previous value is on record
        let rec = read_record(&f.env.record).unwrap();
        assert_eq!((rec.previous.as_str(), rec.image.as_str(), rec.state.as_str()), ("vllm/vllm-openai:v0.33.0", NIGHTLY, "pulled"));
    }
}

#[test]
fn every_failure_is_a_plain_message_and_changes_nothing() {
    let s = VllmSettings::default();
    // the pull fails
    let f = fake("docker", Some(200.0));
    f.flag("fail");
    let (r, set, events) = run(&f, &s, &[], true, NIGHTLY, idle());
    let r = r.unwrap();
    assert_eq!((r["ok"].as_bool(), r["changed"].as_bool(), set.len()), (Some(false), Some(false), 0));
    assert!(r["text"].as_str().unwrap().contains("download of vllm/vllm-openai:nightly failed") && r["text"].as_str().unwrap().contains("No setting was changed"));
    assert!(events.iter().any(|e| e["text"].as_str().is_some_and(|t| t.contains("manifest unknown"))), "the log shows why");
    assert_eq!(read_record(&f.env.record).unwrap().state, "failed");
    // no docker program at all (the stand-in path does not exist)
    let mut g = fake("docker", Some(200.0));
    g.env.tools.docker = g.d.path().join("no-such-docker").display().to_string();
    let (r, set, _) = run(&g, &s, &[], true, NIGHTLY, idle());
    let r = r.unwrap();
    assert_eq!((r["ok"].as_bool(), set.len()), (Some(false), 0));
    assert!(r["text"].as_str().unwrap().contains("Is Docker installed and running?"));
    // no way to run images was found: refused before anything starts
    let h = fake("missing", Some(200.0));
    let (r, set, _) = run(&h, &s, &[], true, NIGHTLY, idle());
    assert!(r.unwrap_err().0.contains("No way to run Docker images") && set.is_empty() && h.log().is_empty());
    assert!(read_record(&h.env.record).is_none(), "not even a record");
    // the setting could not be saved: not reported as done
    let i = fake("docker", Some(200.0));
    let r = run_set(&i.env, &s, &[], true, NIGHTLY, &idle, &AtomicBool::new(false), &mut |_| {}, &mut |_| Err(ndforge_core::Error::new("disk is read-only"))).unwrap();
    assert_eq!((r["ok"].clone(), r["changed"].clone()), (json!(false), json!(false)));
    assert!(r["text"].as_str().unwrap().contains("could not be saved"));
}

#[test]
fn not_enough_disk_stops_before_the_pull_and_an_unreadable_disk_goes_on() {
    let s = VllmSettings::default();
    let f = fake("docker", Some(12.4));
    let (r, set, _) = run(&f, &s, &[], true, NIGHTLY, idle());
    let e = r.unwrap_err().0;
    assert!(e.contains("Only 12 GB are free") && e.contains("about 30 GB") && e.contains("Nothing was pulled and nothing was changed"), "{e}");
    assert!(set.is_empty() && f.log().is_empty() && read_record(&f.env.record).is_none());
    let p = plan_view(&s, &f.env, &[]);
    assert_eq!((p["ready"].as_bool(), p["free_gb"].as_f64()), (Some(false), Some(12.4)));
    assert!(p["problem"].as_str().unwrap().contains("Free some space"));
    // exactly the need is enough; None (not readable) is not a reason to refuse
    for gb in [Some(30.0), None] {
        let g = fake("docker", gb);
        assert_eq!(run(&g, &s, &[], true, NIGHTLY, idle()).0.unwrap()["ok"], true, "{gb:?}");
    }
}

#[test]
fn a_running_job_a_queue_or_a_missing_confirm_refuse_and_a_changed_plan_is_noticed() {
    let s = VllmSettings::default();
    let f = fake("docker", Some(200.0));
    for (act, word) in [(Activity { job_running: true, ..Activity::default() }, "A job is running"), (Activity { queue_running: Some("Heal".into()), ..Activity::default() }, "A queue run is active (Heal)"), (Activity { queue_waiting: 2, ..Activity::default() }, "2 waiting job(s)")] {
        let (r, set, _) = run(&f, &s, &[], true, NIGHTLY, act);
        assert!(r.unwrap_err().0.contains(word), "{word}");
        assert!(set.is_empty());
    }
    let (r, set, _) = run(&f, &s, &[], false, NIGHTLY, idle());
    assert!(r.unwrap_err().0.contains("was not confirmed") && set.is_empty());
    assert!(f.log().is_empty(), "nothing was pulled by any of those");
    // the person saw the nightly image, then the release check found a stable tag: the plan must be looked at again
    let (r, set, _) = run(&f, &s, &vllm_release("v0.35.0"), true, NIGHTLY, idle());
    assert!(r.unwrap_err().0.contains("vllm/vllm-openai:v0.35.0") && set.is_empty() && f.log().is_empty());
}

#[test]
fn cancel_stops_the_pull_and_changes_nothing() {
    let f = fake("docker", Some(200.0));
    f.flag("slow");
    let s = VllmSettings::default();
    let cancel = std::sync::Arc::new(AtomicBool::new(false));
    let c2 = cancel.clone();
    std::thread::spawn(move || { std::thread::sleep(std::time::Duration::from_millis(400)); c2.store(true, Ordering::SeqCst); });
    let started = std::time::Instant::now();
    let set = RefCell::new(0);
    let r = run_set(&f.env, &s, &[], true, NIGHTLY, &idle, &cancel, &mut |_| {}, &mut |_| { *set.borrow_mut() += 1; Ok(()) }).unwrap();
    assert!(started.elapsed() < std::time::Duration::from_secs(10), "the stand-in's 30 s sleep was cut short");
    assert_eq!((r["ok"].as_bool(), r["stopped"].as_bool(), r["changed"].as_bool(), *set.borrow()), (Some(false), Some(true), Some(false), 0));
    assert!(r["text"].as_str().unwrap().contains("Cancelled") && r["text"].as_str().unwrap().contains("no setting was changed"));
    assert_eq!(read_record(&f.env.record).unwrap().state, "cancelled");
}

#[test]
fn go_back_clears_the_setting_and_needs_a_confirm_and_an_idle_program() {
    let f = fake("docker", Some(200.0));
    let s = VllmSettings { inkling_image: NIGHTLY.into(), ..VllmSettings::default() };
    let set = RefCell::new(Vec::<String>::new());
    assert!(run_back(&f.env, &s, false, &idle, &mut |i| { set.borrow_mut().push(i.into()); Ok(()) }).unwrap_err().0.contains("was not confirmed"));
    assert!(run_back(&f.env, &s, true, &|| Activity { job_running: true, ..Activity::default() }, &mut |i| { set.borrow_mut().push(i.into()); Ok(()) }).unwrap_err().0.contains("A job is running"));
    assert!(set.borrow().is_empty());
    let r = run_back(&f.env, &s, true, &idle, &mut |i| { set.borrow_mut().push(i.into()); Ok(()) }).unwrap();
    assert_eq!(*set.borrow(), vec![String::new()], "the setting is cleared (empty = the pinned image for everything)");
    assert_eq!((r["ok"].as_bool(), r["previous"].as_str(), r["changed"].as_bool()), (Some(true), Some(NIGHTLY), Some(true)));
    assert!(r["text"].as_str().unwrap().contains("vllm/vllm-openai:v0.34.0 again"));
    assert_eq!(read_record(&f.env.record).unwrap().state, "went_back");
    assert!(f.log().is_empty(), "going back pulls nothing and removes nothing from Docker");
    // nothing set: nothing to go back from
    assert!(run_back(&f.env, &VllmSettings::default(), true, &idle, &mut |_| Ok(())).unwrap_err().0.contains("nothing to go back from"));
    // and after going back every model, Inkling too, uses the pinned image
    assert_eq!(settings_for(&VllmSettings::default(), "Inkling").image, "vllm/vllm-openai:v0.34.0");
}
