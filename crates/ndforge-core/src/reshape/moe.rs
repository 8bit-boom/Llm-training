//! Mixture-of-experts models (Inkling-2-Mini, Qwen4-35B-A3B and the per-expert Qwen/Mixtral layouts): what the worker's inspect says about them, and the rules for expert counts
//! that the page, the planner and Auto-cut share. Pure functions: no files, no network. The worker twin is `worker/ndforge_worker/moe_layout.py`; the cases in
//! `worker/tests/data/moe_cases.json` are read by both test suites.
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::plan::{Mode, ReshapeSpec};
use crate::error::{Error, Result};

/// Expert counts are multiples of this (decision D4: kernel friendly).
pub const COUNT_STEP: u32 = 16;
/// ... never below this many experts per layer,
pub const MIN_EXPERTS: u32 = 32;
/// ... never below this many times the experts used per token,
pub const MIN_PER_TOPK: u32 = 4;
/// ... and at most this share of the experts is removed in one stage.
pub const MAX_REMOVED: f64 = 0.5;

/// The rules of one family whose cuts go through the MoE path (`Inspect::moe_cuttable`): the worker's `moe_layout.FAMILY_LIMITS` twin. A family that is not listed keeps the depth-cut path
/// it always had (the per-expert Qwen/Mixtral layouts).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArchRules {
    pub arch: &'static str,
    /// the chat-format family of the catalog ("inkling2", "qwen4")
    pub family: &'static str,
    /// the name the pages say
    pub name: &'static str,
    pub step: u32,
    pub min_experts: u32,
    pub min_per_topk: u32,
    pub max_removed: f64,
    /// false while the worker has no cut for this family: the program then says so in plain words instead of starting a job that must refuse (flip with the worker's cut)
    pub cut_built: bool,
}

pub const ARCHES: [ArchRules; 2] = [
    ArchRules { arch: "inkling2_loop", family: "inkling2", name: "Inkling-2-Mini", step: COUNT_STEP, min_experts: MIN_EXPERTS, min_per_topk: MIN_PER_TOPK, max_removed: MAX_REMOVED, cut_built: true },
    // decision D2: 256 -> 192 -> 128 -> 96 -> 64, never below 8 x top-k
    ArchRules { arch: "qwen4_moe", family: "qwen4", name: "Qwen4-35B-A3B", step: 16, min_experts: 64, min_per_topk: 8, max_removed: 0.5, cut_built: false },
];

pub fn rules_of(arch: &str) -> Option<&'static ArchRules> {
    ARCHES.iter().find(|r| r.arch == arch)
}

/// What the program says when someone asks for a cut of Qwen4-35B-A3B before the worker can make one (the worker says the same).
pub const QWEN4_CUT_NOT_YET: &str = "Cutting Qwen4-35B-A3B is not available in this version of the program yet: the model can be looked at (inspect), but removing experts is added with the measuring step. \
Cutting whole layers, thinning the layers, the n-gram table and growing are not available for it yet either.";

/// The "moe" block of `reshape_inspect` (absent for a dense model). Every field has a default so an older or newer worker never breaks reading it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MoeInfo {
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub experts: u32,
    #[serde(default)]
    pub top_k: u32,
    #[serde(default)]
    pub expert_inter: u32,
    #[serde(default)]
    pub shared: u32,
    #[serde(default)]
    pub router_scoring: String,
    #[serde(default)]
    pub router_bias: bool,
    /// attention-residual blocks and their size (Inkling: 4 blocks of 6 layers); 0 for a model without them
    #[serde(default)]
    pub blocks: u32,
    #[serde(default)]
    pub block_size: u32,
    /// the layers [start, end) that run `passes` times
    #[serde(default)]
    pub core: Vec<u32>,
    #[serde(default)]
    pub passes: u32,
    #[serde(default)]
    pub varloop: bool,
    /// layer slots a token runs through (layers + (passes - 1) x core layers)
    #[serde(default)]
    pub visits: u32,
    #[serde(default)]
    pub global_layers: Vec<u32>,
    #[serde(default)]
    pub expert_params: u64,
    #[serde(default)]
    pub dense_params: u64,
    #[serde(default)]
    pub active_params: u64,
    /// {"nvfp4": [first, last layer], "mxfp8": [...]}
    #[serde(default)]
    pub packed: Value,
    #[serde(default)]
    pub packed_bytes: u64,
    #[serde(default)]
    pub bf16_bytes: u64,
    /// {"file": "mtp.safetensors" | null, "targets": [...]}
    #[serde(default)]
    pub mtp: Value,
    /// which cuts exist: {"experts": bool, "top_k": bool, "passes": false | "untrained", "blocks": false | "expert-only", "expert_width": ...}
    #[serde(default)]
    pub cuts: Value,
    #[serde(default)]
    pub status: String,
    /// [{"experts", "params", "packed_bytes", "bf16_bytes"}] for the current count and every count a cut may keep
    #[serde(default)]
    pub sizes: Vec<MoeSize>,
    /// the chat-format family the worker names ("qwen4"); empty for Inkling and the per-expert layouts
    #[serde(default)]
    pub family: String,
    /// the experts of a layer are two fused 3-D tensors with the expert on the first axis (Qwen4), not one tensor per expert
    #[serde(default)]
    pub fused_experts: bool,
    /// parameters of the hashed n-gram table (Qwen4: 20.5 B on layer 1, frozen, kept on the CPU), and the 0-based layers that have one
    #[serde(default)]
    pub ple_params: u64,
    #[serde(default)]
    pub ple_layers: Vec<u32>,
    /// residual streams per layer (hyper-connections); 0 for a model without them
    #[serde(default)]
    pub hc_count: u32,
    /// the shared expert has its own sigmoid gate
    #[serde(default)]
    pub shared_gate: bool,
    /// removing experts is exact for every token whose chosen experts all survive (a softmax router that renormalises the chosen weights)
    #[serde(default)]
    pub exact_prune: bool,
    #[serde(default)]
    pub vision_params: u64,
    #[serde(default)]
    pub mtp_params: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MoeSize {
    #[serde(default)]
    pub experts: u32,
    #[serde(default)]
    pub params: u64,
    #[serde(default)]
    pub packed_bytes: u64,
    #[serde(default)]
    pub bf16_bytes: u64,
}

impl MoeInfo {
    /// A looped model (Inkling): the core runs more than once.
    pub fn looped(&self) -> bool {
        self.core.len() == 2 && self.core[1] > self.core[0] && self.passes > 1
    }
    pub fn core_layers(&self) -> u32 {
        if self.core.len() == 2 { self.core[1].saturating_sub(self.core[0]) } else { 0 }
    }
    /// layer slots for another number of passes
    pub fn visits_for(&self, layers: u32, passes: u32) -> u32 {
        layers + passes.saturating_sub(1) * self.core_layers()
    }
    /// Counts the cut may keep, largest first (see `expert_counts_allowed_for`; the family's own rules).
    pub fn counts(&self) -> Vec<u32> {
        expert_counts_allowed_for(&self.arch, self.experts, self.top_k)
    }
    /// The rules of this model's family, when its cuts go through the MoE path.
    pub fn rules(&self) -> Option<&'static ArchRules> {
        rules_of(&self.arch)
    }
    /// The name the pages say ("Inkling-2-Mini", "Qwen4-35B-A3B"), "this model" for a layout without rules.
    pub fn model_name(&self) -> &'static str {
        self.rules().map(|r| r.name).unwrap_or("this model")
    }
    /// The size row for a kept-expert count, if the worker sent it.
    pub fn size_at(&self, experts: u32) -> Option<&MoeSize> {
        self.sizes.iter().find(|s| s.experts == experts)
    }
    /// Packed bytes of a model that keeps `experts` per layer: the worker's row when it has one, else a share of the experts' bytes by the ratio.
    pub fn packed_bytes_at(&self, experts: u32) -> u64 {
        if experts == self.experts {
            return self.packed_bytes;
        }
        match self.size_at(experts) {
            Some(r) if r.packed_bytes > 0 => r.packed_bytes,
            _ => {
                let share = self.expert_params as f64 / (self.expert_params + self.dense_params).max(1) as f64;
                (self.packed_bytes as f64 * (1.0 - share * (1.0 - experts as f64 / self.experts.max(1) as f64))) as u64
            }
        }
    }
}

/// Kept-expert counts the planner may offer, largest first: multiples of 16, not below 32 and not below 4 x top-k, at most half removed in one stage.
pub fn expert_counts_allowed(experts: u32, top_k: u32) -> Vec<u32> {
    let floor = MIN_EXPERTS.max(MIN_PER_TOPK * top_k).max((experts as f64 * (1.0 - MAX_REMOVED)).ceil() as u32);
    let floor = floor.div_ceil(COUNT_STEP) * COUNT_STEP;
    let mut out = Vec::new();
    let mut n = experts.saturating_sub(COUNT_STEP);
    while n >= floor && n >= 1 {
        out.push(n);
        if n < COUNT_STEP {
            break;
        }
        n -= COUNT_STEP;
    }
    out
}

/// The rules of a family, else the constants above.
fn rules_or_default(arch: &str) -> (u32, u32, u32, f64) {
    rules_of(arch).map(|r| (r.step, r.min_experts, r.min_per_topk, r.max_removed)).unwrap_or((COUNT_STEP, MIN_EXPERTS, MIN_PER_TOPK, MAX_REMOVED))
}

/// `expert_counts_allowed` with a family's own rules (Qwen4: multiples of 16, not below 64 and not below 8 x top-k).
pub fn expert_counts_allowed_for(arch: &str, experts: u32, top_k: u32) -> Vec<u32> {
    let (step, min_experts, min_per_topk, max_removed) = rules_or_default(arch);
    let floor = min_experts.max(min_per_topk * top_k).max((experts as f64 * (1.0 - max_removed)).ceil() as u32);
    let floor = floor.div_ceil(step) * step;
    let mut out = Vec::new();
    let mut n = experts.saturating_sub(step);
    while n >= floor && n >= 1 {
        out.push(n);
        if n < step {
            break;
        }
        n -= step;
    }
    out
}

/// The plain-words reason a kept-expert count is not allowed (the rules of decision D4), or None.
pub fn check_experts_kept(experts: u32, top_k: u32, keep: u32) -> Option<String> {
    check_experts_kept_for("", experts, top_k, keep)
}

/// `check_experts_kept` with a family's own rules (decision D2 for Qwen4).
pub fn check_experts_kept_for(arch: &str, experts: u32, top_k: u32, keep: u32) -> Option<String> {
    let (step, min_experts, min_per_topk, max_removed) = rules_or_default(arch);
    if keep >= experts {
        return Some("The kept number of experts must be smaller than the number the model has.".into());
    }
    if keep % step != 0 {
        return Some(format!("The number of experts to keep must be a multiple of {step}."));
    }
    if keep < min_experts {
        return Some(format!("Keep at least {min_experts} experts per layer."));
    }
    if keep < min_per_topk * top_k {
        return Some(format!("Keep at least {min_per_topk} times the experts used per token ({}).", min_per_topk * top_k));
    }
    if (keep as f64) < experts as f64 * (1.0 - max_removed) {
        return Some(format!("Remove at most {} % of the experts in one stage; cut again from the result for more.", (max_removed * 100.0).round()));
    }
    None
}

/// What the worker would refuse for a cut of a mixture of experts, in plain words. Config-only cuts (loop passes, experts per token) and experts for Inkling; Qwen4 answers
/// `QWEN4_CUT_NOT_YET` until its cut is built (`ArchRules::cut_built`).
pub fn validate_cut(spec: &ReshapeSpec, m: &MoeInfo) -> Result<()> {
    validate_cut_with(spec, m, m.rules().map(|r| r.cut_built).unwrap_or(true))
}

/// `validate_cut` with the "is the cut built" switch given (the tests of the Qwen4 rules turn it on).
pub fn validate_cut_with(spec: &ReshapeSpec, m: &MoeInfo, cut_built: bool) -> Result<()> {
    let qwen4 = m.arch == "qwen4_moe";
    if !cut_built {
        return Err(Error::new(QWEN4_CUT_NOT_YET));
    }
    if spec.mode != Mode::Prune {
        return Err(Error::new(if qwen4 { "Growing Qwen4-35B-A3B is not available in this version of the program yet.".to_string() }
                              else { "Only cutting is possible for this model; growing is a loop-pass or experts-per-token change (Try first).".to_string() }));
    }
    if spec.width.is_some() {
        return Err(Error::new("Thinning the layers' width does not apply to a mixture of experts; remove experts instead."));
    }
    if spec.blocks > 0 || spec.drop_layers.is_some() {
        return Err(Error::new(if qwen4 { "Removing whole blocks of layers from Qwen4-35B-A3B is not available in this version of the program yet.".to_string() }
                              else { "Removing whole blocks of an Inkling model is not available in this version of the program.".to_string() }));
    }
    if spec.passes.is_none() && spec.top_k.is_none() && spec.experts.is_none() {
        return Err(Error::new(if qwen4 { "Nothing to change: choose the number of experts per token or of experts to keep." }
                              else { "Nothing to change: choose the number of loop passes, of experts per token or of experts to keep." }));
    }
    if let Some(e) = &spec.experts {
        if !["reap", "freq", "gate"].contains(&e.scoring.as_str()) {
            return Err(Error::new("The way experts are ranked is reap (the default), freq or gate."));
        }
        if let Some(why) = check_experts_kept_for(&m.arch, m.experts, spec.top_k.unwrap_or(m.top_k), e.keep) {
            return Err(Error::new(why));
        }
    }
    if let Some(p) = spec.passes {
        if !m.looped() && m.core_layers() == 0 {
            return Err(Error::new("This model has no loop; there are no passes to change."));
        }
        if p < 1 || (p < 2 && !m.varloop) {
            return Err(Error::new("This model was built for a fixed loop and the GGUF converter refuses fewer than 2 passes; use the variable-loop research checkpoint (thinkingmachines/TML-d24-varloop-research) for 1 pass."));
        }
        if p > 8 {
            return Err(Error::new("More than 8 passes is not offered."));
        }
    }
    if let Some(k) = spec.top_k {
        if k < 1 || k > m.experts.max(1) || k > 4 * m.top_k.max(1) {
            return Err(Error::new(format!("Experts per token must be between 1 and {}.", (4 * m.top_k.max(1)).min(m.experts.max(1)))));
        }
    }
    Ok(())
}

/// Bytes of the `.safetensors` files of a model folder (a packed mixture of experts is stored packed, so this is its size on the card too).
pub fn packed_bytes_of(dir: &std::path::Path) -> u64 {
    std::fs::read_dir(dir).map(|d| d.flatten().filter(|e| e.path().extension().is_some_and(|x| x == "safetensors")).filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()).unwrap_or(0)
}
