//! Qwen4-35B-A3B in the Rust core: the family rules (the twin of the worker's `moe_layout.FAMILY_LIMITS`), what the program offers before the cut is built, and the shared cases
//! the worker's tests read too (`worker/tests/data/moe_family_cases.json`), so the two languages cannot drift apart.
use ndforge_core::reshape::moe::*;
use ndforge_core::reshape::plan::{validate, Inspect, MoeExperts, Mode, ReshapeSpec};
use serde_json::{json, Value};

fn cases() -> Value {
    serde_json::from_str(&std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../worker/tests/data/moe_family_cases.json")).unwrap()).unwrap()
}

fn info(arch: &str, experts: u32, top_k: u32) -> MoeInfo {
    MoeInfo { arch: arch.into(), experts, top_k, family: if arch == "qwen4_moe" { "qwen4".into() } else { String::new() }, ..Default::default() }
}

fn spec(keep: Option<u32>, top_k: Option<u32>) -> ReshapeSpec {
    let mut v = json!({"source_model_id": "qwen4-35b-a3b", "mode": "prune", "blocks": 0});
    if let Some(k) = keep {
        v["experts"] = json!({"keep": k});
    }
    if let Some(k) = top_k {
        v["top_k"] = json!(k);
    }
    serde_json::from_value(v).unwrap()
}

#[test]
fn the_shared_cases_give_the_same_answers_as_the_worker() {
    let c = cases();
    for x in c["counts"].as_array().unwrap() {
        let (arch, e, k) = (x["arch"].as_str().unwrap(), x["experts"].as_u64().unwrap() as u32, x["top_k"].as_u64().unwrap() as u32);
        let want: Vec<u32> = x["allowed"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        assert_eq!(expert_counts_allowed_for(arch, e, k), want, "{x}");
    }
    for x in c["checks"].as_array().unwrap() {
        let (arch, e, k, keep) = (x["arch"].as_str().unwrap(), x["experts"].as_u64().unwrap() as u32, x["top_k"].as_u64().unwrap() as u32, x["keep"].as_u64().unwrap() as u32);
        assert_eq!(check_experts_kept_for(arch, e, k, keep).is_none(), x["ok"].as_bool().unwrap(), "{x}");
    }
}

#[test]
fn the_old_functions_still_mean_inkling() {
    assert_eq!(expert_counts_allowed(128, 8), expert_counts_allowed_for("inkling2_loop", 128, 8));
    assert_eq!(expert_counts_allowed(64, 8), vec![48, 32]);
    assert_eq!(check_experts_kept(128, 8, 48), check_experts_kept_for("inkling2_loop", 128, 8, 48));
    assert!(check_experts_kept(64, 8, 32).is_none());
}

#[test]
fn qwen4_counts_follow_decision_d2() {
    // 256 -> in steps of 16, at most half removed, never below 64; the ladder 256/192/128/96/64 is made of allowed counts
    let a = expert_counts_allowed_for("qwen4_moe", 256, 8);
    assert_eq!(a, vec![240, 224, 208, 192, 176, 160, 144, 128]);
    assert!(expert_counts_allowed_for("qwen4_moe", 128, 8).contains(&64) && expert_counts_allowed_for("qwen4_moe", 64, 8).is_empty());
    assert!(check_experts_kept_for("qwen4_moe", 256, 8, 200).unwrap().contains("16"), "a count off the 16 steps says so");
    assert!(check_experts_kept_for("qwen4_moe", 256, 8, 112).is_some(), "more than half removed in one stage");
    assert_eq!((rules_of("qwen4_moe").unwrap().step, rules_of("qwen4_moe").unwrap().min_experts, rules_of("inkling2_loop").unwrap().step), (16, 64, COUNT_STEP));
    assert!(rules_of("qwen3_5").is_none() && rules_of("").is_none());
}

#[test]
fn the_cut_is_not_offered_for_qwen4_until_it_is_built_and_says_so_plainly() {
    let m = info("qwen4_moe", 256, 8);
    assert!(!rules_of("qwen4_moe").unwrap().cut_built && rules_of("inkling2_loop").unwrap().cut_built);
    for s in [spec(Some(192), None), spec(None, Some(6)), spec(None, None)] {
        let e = validate_cut(&s, &m).unwrap_err().0;
        assert!(e.contains("not available in this version") && e.contains("depth") || e.contains("layers"), "{e}");
        assert_eq!(e, QWEN4_CUT_NOT_YET);
    }
    // with the switch on (the tests of the later step), the family's own rules apply
    assert!(validate_cut_with(&spec(Some(192), None), &m, true).is_ok());
    assert!(validate_cut_with(&spec(Some(200), None), &m, true).is_err());
    assert!(validate_cut_with(&spec(Some(112), None), &m, true).is_err());
    assert!(validate_cut_with(&spec(None, None), &m, true).unwrap_err().0.contains("Nothing to change"));
    let mut grow = spec(Some(192), None);
    grow.mode = Mode::Grow;
    assert!(validate_cut_with(&grow, &m, true).unwrap_err().0.contains("Growing Qwen4-35B-A3B"));
    let mut blocks = spec(Some(192), None);
    blocks.blocks = 1;
    assert!(validate_cut_with(&blocks, &m, true).unwrap_err().0.contains("whole blocks"));
    // Inkling is unchanged: its cut is built and goes through the same function
    assert!(validate_cut(&spec(Some(96), None), &info("inkling2_loop", 128, 8)).is_ok());
    let _ = MoeExperts { keep: 1, scoring: "reap".into(), rebalance: true };
}

#[test]
fn moe_cuttable_sees_inkling_and_qwen4_and_inkling_alone_stays_inkling() {
    let mut ins = Inspect::default();
    assert!(ins.moe_cuttable().is_none());
    ins.moe = Some(info("qwen4_moe", 256, 8));
    assert!(ins.moe_cuttable().is_some() && ins.inkling().is_none());
    ins.moe = Some(info("inkling2_loop", 128, 8));
    assert!(ins.moe_cuttable().is_some() && ins.inkling().is_some());
    ins.moe = Some(info("qwen3_moe", 128, 8));
    assert!(ins.moe_cuttable().is_none(), "the per-expert layouts keep the depth-cut path");
    let _ = validate;
}

#[test]
fn the_inspect_block_of_the_worker_reads_with_the_new_fields_and_without_them() {
    let new: MoeInfo = serde_json::from_value(json!({"arch": "qwen4_moe", "family": "qwen4", "experts": 256, "top_k": 8, "fused_experts": true, "ple_params": 20_480_458_752u64,
        "ple_layers": [1], "hc_count": 4, "shared_gate": true, "exact_prune": true, "vision_params": 446_571_248u64, "mtp_params": 860_000_000u64, "unknown_future_key": 1})).unwrap();
    assert!(new.fused_experts && new.shared_gate && new.exact_prune && new.ple_layers == vec![1] && new.hc_count == 4);
    assert_eq!(new.model_name(), "Qwen4-35B-A3B");
    let old: MoeInfo = serde_json::from_value(json!({"arch": "inkling2_loop", "experts": 128, "top_k": 8})).unwrap();
    assert!(!old.fused_experts && old.ple_params == 0 && old.ple_layers.is_empty() && old.model_name() == "Inkling-2-Mini");
}
