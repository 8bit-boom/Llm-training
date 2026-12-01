//! The "Ollama" line of the Inkling software check, against stand-in Ollama servers on 127.0.0.1 (no network, no real Ollama): too old, new enough, not reachable, and the caveat that is said every time.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ndforge_core::reshape::moe_compat::*;
use serde_json::{json, Value};

/// A stand-in Ollama: answers `GET /api/version` with `version` (a status other than 200 when `status` is set). Stops when dropped.
struct Fake {
    url: String,
    stop: Arc<AtomicBool>,
}

fn fake(version: &str, status: u16) -> Fake {
    let srv = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let url = format!("127.0.0.1:{}", srv.server_addr().to_ip().unwrap().port());
    let stop = Arc::new(AtomicBool::new(false));
    let (st, v) = (stop.clone(), version.to_string());
    std::thread::spawn(move || {
        while !st.load(Ordering::SeqCst) {
            let Ok(Some(req)) = srv.recv_timeout(std::time::Duration::from_millis(50)) else { continue };
            let _ = if req.url() == "/api/version" { req.respond(tiny_http::Response::from_string(json!({"version": v}).to_string()).with_status_code(status)) } else { req.respond(tiny_http::Response::from_string("{}").with_status_code(404)) };
        }
    });
    Fake { url, stop }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
    }
}

fn dead() -> String {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    format!("127.0.0.1:{}", l.local_addr().unwrap().port())
}

fn servers(list: &[(&str, &str)]) -> Vec<(String, String)> {
    list.iter().map(|(n, u)| (n.to_string(), u.to_string())).collect()
}

fn caveat_is_in(f: &Finding) {
    assert!(f.message.contains(OLLAMA_CAVEAT), "the caveat is part of the message: {}", f.message);
    for w in ["Apple silicon", "PC support", "has not been announced", "llama.cpp", "Unsloth Studio", "Windows/NVIDIA"] {
        assert!(f.message.contains(w), "{w} missing from: {}", f.message);
    }
}

#[test]
fn the_minimum_is_the_release_that_first_lists_the_model() {
    assert_eq!(MIN_OLLAMA, "0.40.17");
    assert!(version_at_least("0.40.17", MIN_OLLAMA) && version_at_least("0.40.19", MIN_OLLAMA) && version_at_least("0.41.0", MIN_OLLAMA) && version_at_least("1.0.0", MIN_OLLAMA));
    assert!(!version_at_least("0.40.16", MIN_OLLAMA) && !version_at_least("0.39.99", MIN_OLLAMA) && !version_at_least("0.9.0", MIN_OLLAMA));
}

#[test]
fn an_old_server_is_too_old_and_a_new_one_is_new_enough_and_both_carry_the_caveat() {
    let (old, new) = (fake("0.40.9", 200), fake("0.40.19", 200));
    let seen = probe_ollama(&servers(&[("Old box", &old.url), ("New box", &new.url)]));
    assert_eq!(seen.iter().map(|s| s.version.clone()).collect::<Vec<_>>(), vec![Some("0.40.9".to_string()), Some("0.40.19".to_string())]);
    let f = ollama_finding(&seen);
    assert_eq!((f.tool.as_str(), f.status.as_str(), f.blocks.as_str()), ("Ollama", "too_old", "export install"));
    assert!(f.message.contains("Old box runs Ollama 0.40.9: too old") && f.message.contains("New box runs Ollama 0.40.19: new enough") && f.message.contains("0.40.17"));
    caveat_is_in(&f);
    // how to update a server this program cannot update; nothing is run by the program
    assert!(f.fix.contains("does not update Ollama") && f.fix.contains("runs no command") && f.fix.contains("TrueNAS") && f.command.is_none() && f.rollback.is_none());

    let f = ollama_finding(&probe_ollama(&servers(&[("This computer", &new.url)])));
    assert_eq!((f.status.as_str(), f.have.as_deref(), f.fix.as_str(), f.command.as_ref()), ("ok", Some("This computer 0.40.19"), "", None));
    assert!(f.message.contains("new enough"));
    caveat_is_in(&f);
    // exactly the minimum counts as new enough
    let min = fake("0.40.17", 200);
    assert_eq!(ollama_finding(&probe_ollama(&servers(&[("m", &min.url)]))).status, "ok");
}

#[test]
fn an_unreachable_or_confused_server_is_not_checked_and_never_an_alarm() {
    let broken = fake("", 500);
    let started = std::time::Instant::now();
    let seen = probe_ollama(&servers(&[("Gone", &dead()), ("Broken", &broken.url)]));
    assert!(started.elapsed() < std::time::Duration::from_secs(8), "never blocks");
    assert!(seen.iter().all(|s| s.version.is_none() && s.error.is_some()));
    let f = ollama_finding(&seen);
    assert_eq!(f.status, "unknown");
    assert!(f.message.contains("Gone: not checked") && f.message.contains("Broken: not checked"));
    assert!(f.have.is_none() && f.fix.contains("does not update Ollama"));
    caveat_is_in(&f);
    // no server set up at all
    let none = ollama_finding(&[]);
    assert_eq!(none.status, "unknown");
    assert!(none.message.contains("No Ollama server is set up"));
    caveat_is_in(&none);
    // one reachable and old server next to an unreachable one: too old (what is known counts)
    let old = fake("0.30.0", 200);
    assert_eq!(ollama_finding(&probe_ollama(&servers(&[("Gone", &dead()), ("Old", &old.url)]))).status, "too_old");
}

fn have_all_good() -> Have {
    serde_json::from_value(json!({"transformers": "5.24.1", "llama_tag": "b12649", "vllm": "vllm/vllm-openai:nightly"})).unwrap()
}

#[test]
fn the_report_has_the_line_only_for_inkling_and_an_old_ollama_blocks_nothing_else() {
    let old = fake("0.30.0", 200);
    let seen = probe_ollama(&servers(&[("Server", &old.url)]));
    let r = report_with_ollama("inkling2", &have_all_good(), None, Some(&seen));
    let f: Vec<Value> = r["findings"].as_array().unwrap().clone();
    assert_eq!(f.iter().map(|x| x["tool"].as_str().unwrap()).collect::<Vec<_>>(), vec!["transformers", "llama.cpp", "vLLM", "Ollama"]);
    assert_eq!(f[3]["status"], "too_old");
    assert!(r["summary"].is_null(), "an old Ollama raises no 'Upgrade needed' banner");
    assert_eq!(r["ollama"][0]["version"], "0.30.0");
    assert_eq!(r["ollama_caveat"], OLLAMA_CAVEAT);
    // the plans read `findings()`, which has no Ollama line: nothing else is blocked by it
    assert!(findings("inkling2", &have_all_good()).iter().all(|x| x.tool != "Ollama" && x.status == "ok"));
    // the old call is unchanged: three lines, no Ollama
    assert_eq!(report("inkling2", &have_all_good(), None)["findings"].as_array().unwrap().len(), 3);
    // other families: nothing at all
    for fam in ["qwen3_5", "gemma4", "generic"] {
        assert!(report_with_ollama(fam, &Have::default(), None, Some(&seen))["findings"].as_array().unwrap().is_empty());
    }
    // not looked at: the line is left out
    assert_eq!(report_with_ollama("inkling2", &have_all_good(), None, None)["findings"].as_array().unwrap().len(), 3);
}

#[test]
fn the_servers_come_from_the_saved_settings() {
    let d = tempfile::tempdir().unwrap();
    std::env::set_var("NDFORGE_CONFIG_DIR", d.path());
    let srv = fake("0.40.19", 200);
    let mut s = ndforge_core::settings::Settings::default();
    s.ollama_servers = vec![ndforge_core::settings::OllamaServer { name: "TrueNAS".into(), url: srv.url.clone() }];
    s.save();
    let cfg = ndforge_core::settings::Settings::load();
    let seen = probe_ollama(&cfg.ollama_servers.iter().map(|o| (o.name.clone(), o.url.clone())).collect::<Vec<_>>());
    assert_eq!((seen[0].name.as_str(), seen[0].version.as_deref()), ("TrueNAS", Some("0.40.19")));
}
