//! Sizes, limits and checks for slimming or growing a model. Pure functions: no files, no network.
//!
//! The worker (`reshape_inspect`) reports what a model is made of; everything the page shows before the job starts is computed here from that.
//! Layers are cut / copied only in whole blocks of one pattern period (Qwen3.5: 3 linear-attention + 1 full-attention layer = 4 layers). The rules
//! for `limits` are the same as `reshape.limits` in the Python worker; `worker/tests/data/reshape_limits.json` is read by both test suites.
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{Error, Result};
use crate::train::hub::estimate_vram;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Prune,
    Grow,
}

impl Mode {
    pub fn key(self) -> &'static str {
        match self {
            Mode::Prune => "prune",
            Mode::Grow => "grow",
        }
    }
    /// "slim" / "grow" as used in folder names and the list of made models
    pub fn word(self) -> &'static str {
        match self {
            Mode::Prune => "slim",
            Mode::Grow => "grow",
        }
    }
}

/// What the worker's `reshape_inspect` job found out about a model (extra keys it sends are ignored).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Inspect {
    #[serde(default)]
    pub model_type: String,
    pub supported: bool,
    #[serde(default)]
    pub why: Option<String>,
    pub layers: u32,
    #[serde(default)]
    pub layer_types: Vec<String>,
    pub period: u32,
    pub blocks: u32,
    #[serde(default)]
    pub layer_params: Vec<u64>,
    #[serde(default)]
    pub embed_params: u64,
    #[serde(default)]
    pub lm_head_params: u64,
    #[serde(default)]
    pub vision_params: u64,
    #[serde(default)]
    pub mtp_params: u64,
    #[serde(default)]
    pub other_params: u64,
    pub total_params: u64,
    #[serde(default)]
    pub bytes_per_param: f64,
    #[serde(default)]
    pub has_vision: bool,
    #[serde(default)]
    pub tied: bool,
    #[serde(default)]
    pub source_bytes: u64,
    #[serde(default)]
    pub local: bool,
    /// width pruning ("thinner layers", version 2): the sizes it works on, whether this model allows it, the reason when not, and the allowed sizes
    #[serde(default)]
    pub width_dims: Option<WidthDims>,
    #[serde(default)]
    pub width_supported: bool,
    #[serde(default)]
    pub width_why: Option<String>,
    #[serde(default)]
    pub width_choices: Option<WidthChoices>,
    /// a mixture-of-experts model: its experts, loop and sizes (None for a dense model); see `reshape::moe`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe: Option<super::moe::MoeInfo>,
}

impl Inspect {
    /// The mixture-of-experts description of an Inkling model, whose cuts go through `moe` (config-only cuts, experts); None for a dense model and for the per-expert Qwen layouts,
    /// which keep the depth-cut path they always had.
    pub fn inkling(&self) -> Option<&super::moe::MoeInfo> {
        self.moe.as_ref().filter(|m| m.arch == "inkling2_loop")
    }

    /// The mixture-of-experts description of a model whose cuts go through `moe` (Inkling-2-Mini, Qwen4-35B-A3B: the families in `moe::ARCHES`); None for a dense model and for the
    /// per-expert layouts. `inkling()` is the same for Inkling alone, for the code that only Inkling's loop and packed experts need.
    pub fn moe_cuttable(&self) -> Option<&super::moe::MoeInfo> {
        self.moe.as_ref().filter(|m| super::moe::rules_of(&m.arch).is_some())
    }
}

/// The sizes of a Qwen3.5-style model that width pruning works on (the worker's `reshape_width.width_dims`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WidthDims {
    pub hidden: u32,
    pub intermediate: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub lin_k_heads: u32,
    pub lin_v_heads: u32,
    pub lin_k_dim: u32,
    pub lin_v_dim: u32,
    pub conv_kernel: u32,
    pub mtp_layers: u32,
    pub vocab: u32,
    pub tied: bool,
}

/// The sizes the page may offer: MLP widths ascending (multiples of 256 from half to all), linear-attention value heads and attention heads descending
/// (the original first).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WidthChoices {
    pub intermediate: Vec<u32>,
    pub lin_v_heads: Vec<u32>,
    pub heads: Vec<u32>,
}

/// What to thin: the MLP width of every layer, and (Expert, experimental) the value heads of the linear-attention layers and the query heads of the
/// full-attention layers. `None` keeps the model's own number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Width {
    pub intermediate: u32,
    #[serde(default)]
    pub lin_v_heads: Option<u32>,
    #[serde(default)]
    pub heads: Option<u32>,
}

/// What the person chose on the page: remove whole layers, make every layer thinner, or both. `Mode` stays Prune | Grow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Shape {
    #[default]
    Depth,
    Width,
    Both,
}

fn contiguous() -> String {
    "contiguous".into()
}
fn one() -> u32 {
    1
}
fn identity() -> String {
    "identity".into()
}
fn s128() -> u32 {
    128
}
fn s512() -> u32 {
    512
}
fn auto() -> String {
    "auto".into()
}
fn s256() -> u32 {
    256
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReshapeSpec {
    pub source_model_id: String,
    pub mode: Mode,
    /// whole blocks to drop (prune) or add (grow)
    pub blocks: u32,
    /// prune: "contiguous" (one run of blocks) | "separate" (the least useful blocks wherever they are)
    #[serde(default = "contiguous")]
    pub strategy: String,
    #[serde(default = "one")]
    pub protect_first: u32,
    #[serde(default = "one")]
    pub protect_last: u32,
    /// grow: "identity" (the new layers start switched off: an exact copy of the original) | "copy" (SOLAR style)
    #[serde(default = "identity")]
    pub init: String,
    #[serde(default = "s128")]
    pub calib_samples: u32,
    #[serde(default = "s512")]
    pub calib_len: u32,
    /// how the model is loaded for measuring: "auto" | "16bit" | "4bit" | "offload"
    #[serde(default = "auto")]
    pub load: String,
    /// expert: explicit old layer indices to remove (whole blocks); skips the measuring
    #[serde(default)]
    pub drop_layers: Option<Vec<u32>>,
    /// thinner layers (prune only): with `blocks` 0 and no `drop_layers` this is width only; with blocks or layers it is both
    #[serde(default)]
    pub width: Option<Width>,
    /// measuring samples when width is on (the measurement is kept per model, data version, samples and length)
    #[serde(default = "s256")]
    pub width_samples: u32,
    /// reasoning-aware measuring: part of the samples are conversations with thinking (None: the project's own text only, as before)
    #[serde(default)]
    pub reasoning: Option<ReasoningCalib>,
    /// do not measure the new model's loss after the cut (its loss was measured already, for instance by Try first): saves loading it once more
    #[serde(default)]
    pub skip_check: bool,
    /// how the MLP neurons are ranked when the width is cut: None / "activation" (the default: the mean of the absolute activation) or "output" (experimental: the mean square
    /// of the activation times the squared size of the neuron's output column, the expected squared contribution to the layer's output). Try first compares them; nothing here
    /// says "output" is better. Not sent to the worker unless "output".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width_scoring: Option<String>,
    /// Refit the kept neurons of the width cut (experimental, off): the output weights of the kept neurons are changed by least squares to make up for part of what the removed ones
    /// did. Needs a width. Try first measures it first; nothing here says it keeps more quality. None = as it always was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconstruct: Option<ReconSpec>,
    /// mixture of experts (Inkling): loop passes after the cut (3 -> 2 is never chosen by Auto-cut, only asked in Try first or in Expert mode). None = unchanged; not sent unless set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passes: Option<u32>,
    /// mixture of experts: experts used per token after the cut. None = unchanged; not sent unless set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// mixture of experts: remove experts so that `keep` stay in every layer (needs the experts measured first); not sent unless set
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experts: Option<MoeExperts>,
}

/// Removing experts: how many stay per layer, how they are ranked ("reap" | "freq" | "gate") and whether the router's selection bias is nudged afterwards (no training).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoeExperts {
    pub keep: u32,
    #[serde(default = "reap")]
    pub scoring: String,
    #[serde(default = "yes_true")]
    pub rebalance: bool,
}

fn reap() -> String {
    "reap".into()
}

fn yes_true() -> bool {
    true
}

/// How the kept neurons are refitted: `variant` "pruned" (fit on what the cut model feeds each layer) or "original" (on the uncut model's activations), `alpha` the ridge strength
/// relative to the mean eigenvalue (0 to 1, default 0.01).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReconSpec {
    #[serde(default = "pruned")]
    pub variant: String,
    #[serde(default = "recon_alpha")]
    pub alpha: f64,
}

fn pruned() -> String {
    "pruned".into()
}

fn recon_alpha() -> f64 {
    0.01
}

fn r_share() -> f64 {
    REASONING_SHARE
}
fn r_len() -> u32 {
    REASONING_LEN
}

/// The reasoning part of a measuring text: a dataset of conversations with thinking, the share of the samples it takes and the length of a row.
/// Part of the folder name of a measurement (`tag`) and of the worker's keys (`reasoning_key` in reshapejob.py names the same parts).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReasoningCalib {
    /// a Hugging Face dataset id (default: the teacher's own traces)
    #[serde(default)]
    pub id: Option<String>,
    /// a local file instead of a dataset
    #[serde(default)]
    pub file: Option<String>,
    #[serde(default = "r_share")]
    pub share: f64,
    #[serde(default = "r_len")]
    pub max_len: u32,
}

/// Half of the samples, rows of 2048 tokens.
pub const REASONING_SHARE: f64 = 0.5;
pub const REASONING_LEN: u32 = 2048;

impl Default for ReasoningCalib {
    fn default() -> Self {
        ReasoningCalib { id: None, file: None, share: REASONING_SHARE, max_len: REASONING_LEN }
    }
}

impl ReasoningCalib {
    pub fn validate(&self) -> Result<()> {
        if !(self.share > 0.0 && self.share <= 0.9) || !(64..=8192).contains(&self.max_len) {
            return Err(Error::new("The reasoning text takes up to 90 % of the samples, in rows of 64 to 8192 tokens."));
        }
        if self.id.as_deref().is_some_and(|i| i.trim().is_empty()) || self.file.as_deref().is_some_and(|f| f.trim().is_empty()) {
            return Err(Error::new("The reasoning text needs a dataset id or a file."));
        }
        Ok(())
    }

    /// The `reasoning` of the worker's calibration.
    pub fn json(&self) -> Value {
        let mut source = serde_json::Map::new();
        if let Some(f) = self.file.as_ref().filter(|f| !f.is_empty()) {
            source.insert("file".into(), json!(f));
        } else {
            source.insert("id".into(), json!(self.id.clone().filter(|i| !i.is_empty()).unwrap_or_else(|| THINKING_GENERAL_ID.to_string())));
        }
        json!({"source": source, "share": self.share, "max_len": self.max_len})
    }

    /// What goes after the measurement's key so that another reasoning text is another folder: `-r50x2048-<dataset>` (share in percent, row length, a short name).
    pub fn tag(&self) -> String {
        let name = self.file.as_deref().filter(|f| !f.is_empty()).map(|f| Path::new(f).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())
            .or_else(|| self.id.clone().filter(|i| !i.is_empty())).unwrap_or_else(|| THINKING_GENERAL_ID.to_string());
        let slug: String = name.to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' }).collect();
        let slug = slug.split('-').filter(|p| !p.is_empty()).collect::<Vec<_>>().join("-");
        let hash = format!("{:08x}", name.bytes().fold(0x811c9dc5u32, |h, b| (h ^ b as u32).wrapping_mul(0x01000193)));
        format!("-r{}x{}-{}-{hash}", (self.share * 100.0).round() as u32, self.max_len, slug.chars().take(16).collect::<String>().trim_matches('-'))
    }
}

/// Depth, width or both, from what the spec asks for.
pub fn shape_of(spec: &ReshapeSpec) -> Shape {
    match (&spec.width, spec.blocks > 0 || spec.drop_layers.is_some()) {
        (None, _) => Shape::Depth,
        (Some(_), true) => Shape::Both,
        (Some(_), false) => Shape::Width,
    }
}

/// Where the parameters of a model are: the decoder layers of the text model, the input embeddings, the output layer (0 when it is tied to the embeddings), the vision tower, the
/// multi-token head, and the rest (final norm and small things). `total` is the sum and equals `params_after` / `width_params`; `mtp_removed` is what a cut took out with the
/// multi-token head (not part of `total`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ParamsBreakdown {
    pub text_layers: u64,
    pub embeddings: u64,
    pub output: u64,
    pub vision: u64,
    pub mtp: u64,
    pub other: u64,
    pub total: u64,
    pub mtp_removed: u64,
}

impl ParamsBreakdown {
    /// The one line of the page: "text layers 19.0 B · embeddings 1.3 B · ...".
    pub fn line(&self) -> String {
        let b = |x: u64| format!("{:.2} B", x as f64 / 1e9);
        let mut parts = vec![format!("text layers {}", b(self.text_layers)), format!("embeddings {}", b(self.embeddings))];
        if self.output > 0 {
            parts.push(format!("output {}", b(self.output)));
        }
        if self.vision > 0 {
            parts.push(format!("vision {}", b(self.vision)));
        }
        if self.mtp > 0 {
            parts.push(format!("multi-token head {}", b(self.mtp)));
        }
        if self.mtp_removed > 0 {
            parts.push(format!("multi-token head removed {}", b(self.mtp_removed)));
        }
        parts.push(format!("other {}", b(self.other)));
        format!("{} · file total {}", parts.join(" · "), b(self.total))
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SizeOption {
    pub blocks: u32,
    pub layers: u32,
    pub params_b: f64,
    pub disk_gb: f64,
    pub vram_lora_gb: f64,
    pub vram_qlora_gb: f64,
    pub fits_lora: Option<bool>,
    pub fits_qlora: Option<bool>,
    /// width options: the MLP width of this stop (None for layer options)
    pub intermediate: Option<u32>,
    /// the size is known exactly before anything is measured (width: from the dimensions; layers: the layers are all alike, so also; "about" is for odd models)
    pub exact: bool,
    /// where the parameters are (additive; absent when the model's parts are not known)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub breakdown: Option<ParamsBreakdown>,
}

/// (min, max) blocks that can be dropped / added; max is 0 when nothing is feasible. Same rule as `reshape.limits` in the worker.
pub fn limits(ins: &Inspect, mode: Mode, protect_first: u32, protect_last: u32) -> (u32, u32) {
    let nb = ins.blocks;
    let max = match mode {
        Mode::Prune => (nb / 2).min(nb.saturating_sub(protect_first).saturating_sub(protect_last)),
        Mode::Grow => nb / 2,
    };
    (1, max)
}

fn sum(v: &[u64]) -> u64 {
    v.iter().sum()
}

/// Grow ("solar"): the layers `half - m .. half` appear twice. Returns that span (start, end) in old layer numbers, as the worker's `grow_src` makes it.
fn grow_span(ins: &Inspect, blocks: u32) -> Option<(usize, usize)> {
    let (l, p) = (ins.layers as usize, ins.period.max(1) as usize);
    let m = blocks as usize * p;
    if m == 0 || m > l / 2 {
        return None;
    }
    let mut half = (l + m) / 2;
    half -= half % p;
    half.checked_sub(m).map(|start| (start, half))
}

/// Parameters after the change. Grow is exact (the duplicated layers are known); prune subtracts the mean block (which blocks go is decided by the measuring).
pub fn params_after(ins: &Inspect, mode: Mode, blocks: u32) -> u64 {
    match mode {
        Mode::Prune => {
            let mean = if ins.blocks == 0 { 0.0 } else { sum(&ins.layer_params) as f64 / ins.blocks as f64 };
            ins.total_params.saturating_sub((mean * blocks as f64).round() as u64)
        }
        Mode::Grow => match grow_span(ins, blocks) {
            Some((a, b)) => ins.total_params + sum(&ins.layer_params[a.min(ins.layer_params.len())..b.min(ins.layer_params.len())]),
            None => ins.total_params,
        },
    }
}

fn layers_after(ins: &Inspect, mode: Mode, blocks: u32) -> u32 {
    match mode {
        Mode::Prune => ins.layers.saturating_sub(blocks * ins.period),
        Mode::Grow => ins.layers + blocks * ins.period,
    }
}

fn bytes_per_param(ins: &Inspect) -> f64 {
    if ins.bytes_per_param > 0.0 { ins.bytes_per_param } else { 2.0 }
}

/// Every feasible block count with the size it gives and whether training it fits `vram_gb`.
pub fn options(ins: &Inspect, mode: Mode, vram_gb: Option<f64>) -> Vec<SizeOption> {
    if !ins.supported {
        return Vec::new();
    }
    let (lo, hi) = limits(ins, mode, 1, 1);
    (lo..=hi).map(|blocks| {
        let params = params_after(ins, mode, blocks);
        let params_b = params as f64 / 1e9;
        let (lora, qlora) = estimate_vram(params_b);
        SizeOption {
            blocks, layers: layers_after(ins, mode, blocks), params_b: (params_b * 100.0).round() / 100.0,
            disk_gb: ((params as f64 * bytes_per_param(ins)) / 1e9 * 10.0).round() / 10.0,
            vram_lora_gb: lora, vram_qlora_gb: qlora, fits_lora: vram_gb.map(|v| lora <= v), fits_qlora: vram_gb.map(|v| qlora <= v),
            intermediate: None, exact: mode == Mode::Grow, breakdown: depth_breakdown(ins, mode, blocks),
        }
    }).collect()
}

/// The feasible block count whose result is nearest to `target_b` billion parameters (0 when nothing is feasible).
pub fn blocks_for_target(ins: &Inspect, mode: Mode, target_b: f64) -> u32 {
    let (lo, hi) = limits(ins, mode, 1, 1);
    if !ins.supported || hi < lo {
        return 0;
    }
    (lo..=hi).min_by(|a, b| {
        let (da, db) = ((params_after(ins, mode, *a) as f64 / 1e9 - target_b).abs(), (params_after(ins, mode, *b) as f64 / 1e9 - target_b).abs());
        da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b))
    }).unwrap_or(0)
}

/// How the model is loaded for measuring ("auto" in the worker): "16bit" when the weights fit the card with room to spare, else "4bit" (NF4) when
/// they fit that way, else "offload" (spread over the card and the PC's memory). Without a known card: "4bit".
pub fn scoring_load(params_total: u64, bytes_per_param: f64, vram_gb: Option<f64>) -> &'static str {
    let Some(vram) = vram_gb else { return "4bit" };
    let est = params_total as f64 * if bytes_per_param > 0.0 { bytes_per_param } else { 2.0 };
    let budget = vram * 1024f64.powi(3) * 0.85;
    if est <= budget {
        "16bit"
    } else if est / 3.6 <= budget {
        "4bit"
    } else {
        "offload"
    }
}

/// The disk space the new model needs (with 10 % to spare); a model that is not on this PC yet also needs its own download.
pub fn disk_needed_gb(ins: &Inspect, mode: Mode, blocks: u32) -> f64 {
    let bpp = bytes_per_param(ins);
    let out = params_after(ins, mode, blocks) as f64 * bpp * 1.1;
    let source = if ins.local { 0.0 } else if ins.source_bytes > 0 { ins.source_bytes as f64 } else { ins.total_params as f64 * bpp };
    ((out + source) / 1e9 * 10.0).round() / 10.0
}

const TOO_MANY: &str = "Slim at most half of the layers, and never the first or last block.";

/// Refuses what the worker would refuse, in plain words.
pub fn validate(spec: &ReshapeSpec, ins: &Inspect) -> Result<()> {
    if !ins.supported {
        return Err(Error::new(ins.why.clone().unwrap_or_else(|| "Only Qwen3.5 and plain Llama/Qwen/Mistral-style models can be slimmed or grown so far.".into())));
    }
    if let Some(m) = ins.moe_cuttable() {
        return super::moe::validate_cut(spec, m);
    }
    if spec.passes.is_some() || spec.top_k.is_some() {
        return Err(Error::new("Loop passes and experts per token can only be changed for a mixture-of-experts model."));
    }
    if !["contiguous", "separate"].contains(&spec.strategy.as_str()) {
        return Err(Error::new(format!("Unknown way of choosing layers: {}.", spec.strategy)));
    }
    if !["identity", "copy"].contains(&spec.init.as_str()) {
        return Err(Error::new(format!("Unknown start for the new layers: {}.", spec.init)));
    }
    if !["auto", "16bit", "4bit", "offload"].contains(&spec.load.as_str()) {
        return Err(Error::new(format!("Unknown way of loading the model for measuring: {}.", spec.load)));
    }
    if spec.calib_samples < 8 || spec.calib_samples > 4096 || spec.calib_len < 32 || spec.calib_len > 8192 || spec.width_samples < 8 || spec.width_samples > 4096 {
        return Err(Error::new("Measure on 8 to 4096 samples of 32 to 8192 tokens."));
    }
    if let Some(r) = &spec.reasoning {
        r.validate()?;
    }
    if let Some(r) = &spec.reconstruct {
        if !["pruned", "original"].contains(&r.variant.as_str()) || !(r.alpha > 0.0 && r.alpha <= 1.0) {
            return Err(Error::new("Refitting the kept neurons: the variant is pruned or original, and the strength is above 0 and at most 1."));
        }
        if spec.width.is_none() {
            return Err(Error::new("Refitting the kept neurons needs a thinner-layers cut (a width)."));
        }
    }
    if spec.width_scoring.as_deref().is_some_and(|s| !["activation", "output"].contains(&s)) {
        return Err(Error::new("The way the neurons are ranked is activation (the default) or output."));
    }
    if let Some(w) = &spec.width {
        validate_width(spec, ins, w)?;
    }
    let (lo, hi) = limits(ins, spec.mode, spec.protect_first, spec.protect_last);
    match (&spec.drop_layers, spec.mode) {
        (Some(_), Mode::Grow) => return Err(Error::new("Choosing layers by number is only for slimming.")),
        (Some(drop), Mode::Prune) => {
            let p = ins.period.max(1);
            let mut d = drop.clone();
            d.sort_unstable();
            d.dedup();
            let (first, last) = (d.first().copied(), d.last().copied());
            let (Some(first), Some(last)) = (first, last) else { return Err(Error::new("No layers to remove were given.")) };
            if last >= ins.layers {
                return Err(Error::new(format!("Layers must be between 0 and {}.", ins.layers.saturating_sub(1))));
            }
            let blocks: Vec<u32> = { let mut b: Vec<u32> = d.iter().map(|x| x / p).collect(); b.dedup(); b };
            let whole = d.len() as u32 == blocks.len() as u32 * p;
            if !whole {
                return Err(Error::new(format!("Layers {first} to {last} do not form whole blocks of {p}{}. Remove whole blocks so the model keeps its pattern.",
                    if p == 4 { " (3 fast + 1 full attention)" } else { "" })));
            }
            if blocks[0] < spec.protect_first || blocks[blocks.len() - 1] + spec.protect_last >= ins.blocks {
                return Err(Error::new("The first and the last block are protected and cannot be removed."));
            }
            if blocks.len() as u32 > ins.blocks / 2 {
                return Err(Error::new(TOO_MANY));
            }
        }
        (None, _) if spec.width.is_some() && spec.blocks == 0 => {}      // width only: no layers are removed
        (None, _) => {
            if hi < lo || spec.blocks < lo || spec.blocks > hi {
                return Err(Error::new(if spec.mode == Mode::Prune { TOO_MANY } else { "Grow by at most half of the layers." }));
            }
        }
    }
    Ok(())
}

/// Things worth knowing before pressing the button.
pub fn warnings(spec: &ReshapeSpec, ins: &Inspect, vram_gb: Option<f64>) -> Vec<String> {
    let mut out = Vec::new();
    let blocks = match (&spec.drop_layers, spec.mode) {
        (Some(d), Mode::Prune) => (d.len() as u32 / ins.period.max(1)).max(1),
        _ => spec.blocks,
    };
    let blocks = if spec.width.is_some() && spec.drop_layers.is_none() { spec.blocks } else { blocks };
    let after = match &spec.width {
        Some(w) => width_params(ins, &kept_layers(ins, blocks), w),
        None => params_after(ins, spec.mode, blocks),
    };
    if let (Some(w), Some(d)) = (&spec.width, &ins.width_dims) {
        let gone = 100.0 * (1.0 - w.intermediate as f64 / d.intermediate.max(1) as f64);
        if gone > 25.0 {
            out.push(format!("Removing {gone:.0} % of the MLP: answers get clearly worse until the model is healed (Heal step)."));
        }
        out.push("Healing is strongly recommended for width slimming: the original model teaches the thinner one to answer like it did.".to_string());
        if w.lin_v_heads.is_some_and(|v| v != d.lin_v_heads) || w.heads.is_some_and(|h| h != d.heads) {
            out.push("Thinning the attention layers is experimental: nobody has published how well it works for this kind of model.".to_string());
        }
    }
    if spec.mode == Mode::Prune && ins.model_type == "qwen3_5" {
        // a model that thinks: the error before healing does not say whether it can still think
        let inter = spec.width.as_ref().map(|w| w.intermediate);
        out.extend(super::auto_plan::beyond_guardrails(ins, blocks, inter).into_iter().map(|g| format!("{g} Reasoning suffers first when a cut goes this far.")));
        let mins = super::auto_plan::think_check_minutes(ins, blocks, inter, true);
        out.push(format!("Check its thinking before healing (Thinking check, \"Check the cut model\": about {mins:.0} minutes in Quick): a lower text-prediction error does not mean it can still think."));
    }
    match spec.mode {
        Mode::Prune => {
            if blocks * 4 > ins.blocks {
                out.push("More than a quarter of the layers are removed. Answers get clearly worse until the model has been trained again on your world.".to_string());
            }
            if spec.width.is_none() {
                out.push("A slimmed model is worse than the original until it is trained again (Step 3). Test it first, then train it.".to_string());
            }
        }
        Mode::Grow => {
            let more = if ins.total_params == 0 { 0.0 } else { (after as f64 / ins.total_params as f64 - 1.0) * 100.0 };
            out.push(format!("Expect little or no gain from your world's data alone: it uses about {more:.0} % more memory, disk space and time. Growing pays off only with much more training text."));
        }
    }
    if let Some(v) = vram_gb {
        let (lora, qlora) = estimate_vram(after as f64 / 1e9);
        if lora > v && qlora <= v {
            out.push(format!("Training this model needs QLoRA on this card (16-bit LoRA would need about {lora:.0} GB, QLoRA about {qlora:.0} GB; the card has {v:.0} GB). QLoRA can lose some quality on Qwen3.5."));
        } else if qlora > v {
            out.push(format!("Even QLoRA (about {qlora:.0} GB) does not fit on this card ({v:.0} GB), so this model could be made but not trained here."));
        }
    }
    out
}

// ------------------------------------------------------------------------------------------------------- thinner layers (width)

fn thousands(n: u32) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// The widths of a thinned model, every `None` of a `Width` filled from the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WidthSizes {
    pub intermediate: u32,
    pub lin_v_heads: u32,
    pub heads: u32,
}

pub fn resolve_width(d: &WidthDims, w: &Width) -> WidthSizes {
    WidthSizes { intermediate: w.intermediate, lin_v_heads: w.lin_v_heads.unwrap_or(d.lin_v_heads), heads: w.heads.unwrap_or(d.heads) }
}

/// Exact parameter count of a Qwen3.5-style model with `n_lin` linear-attention and `n_full` full-attention layers at the given widths (layers +
/// embeddings + output layer + final norm + multi-token head (not counted when the cut thins the MLP or the attention heads) + `vision` + `other`). The mirror of `reshape_width.params_for` in the worker;
/// `worker/tests/data/width_params.json` is read by both test suites.
pub fn width_params_dims(d: &WidthDims, n_lin: u64, n_full: u64, w: &WidthSizes, vision: u64, other: u64) -> u64 {
    width_breakdown_dims(d, n_lin, n_full, w, vision, other).total
}

/// The same count as `width_params_dims`, in its parts (the sum of the parts is the total, by construction).
pub fn width_breakdown_dims(d: &WidthDims, n_lin: u64, n_full: u64, w: &WidthSizes, vision: u64, other: u64) -> ParamsBreakdown {
    let (h, hd, kv) = (d.hidden as u64, d.head_dim as u64, d.kv_heads as u64);
    let (i, nh) = (w.intermediate as u64, w.heads as u64);
    let (nk, nv, dk, dv) = (d.lin_k_heads as u64, w.lin_v_heads as u64, d.lin_k_dim as u64, d.lin_v_dim as u64);
    let mlp = 3 * h * i;
    let norms = 2 * h;
    let conv = 2 * nk * dk + nv * dv;
    let gdn = h * conv + h * nv * dv + 2 * h * nv + conv * d.conv_kernel as u64 + 2 * nv + dv + nv * dv * h;
    let att = h * nh * hd * 2 + 2 * h * kv * hd + nh * hd * h + 2 * hd;
    let layers = n_lin * (gdn + mlp + norms) + n_full * (att + mlp + norms);
    // a cut that thins the MLP or the attention heads removes the multi-token head (the mirror of `mtp_removed` in the worker)
    let mtp_full = d.mtp_layers as u64 * (2 * h * h + att + mlp + norms + 3 * h);
    let removed = w.intermediate != d.intermediate || w.heads != d.heads;
    let mtp = if removed { 0 } else { mtp_full };
    let head = if d.tied { 0 } else { d.vocab as u64 * h };
    let embeddings = d.vocab as u64 * h;
    let rest = h + other;
    ParamsBreakdown { text_layers: layers, embeddings, output: head, vision, mtp, other: rest, total: layers + embeddings + head + rest + mtp + vision,
                      mtp_removed: if removed { mtp_full } else { 0 } }
}

/// The breakdown of a thinned model with the layers `layers_kept` (see `width_params`); None when the model cannot be thinned.
pub fn width_breakdown(ins: &Inspect, layers_kept: &[usize], w: &Width) -> Option<ParamsBreakdown> {
    let d = ins.width_dims.as_ref()?;
    let n_full = layers_kept.iter().filter(|i| layer_is_full(ins, **i)).count() as u64;
    let n_lin = layers_kept.len() as u64 - n_full;
    Some(width_breakdown_dims(d, n_lin, n_full, &resolve_width(d, w), ins.vision_params, ins.other_params.saturating_sub(d.hidden as u64)))
}

/// The breakdown of a model with whole blocks removed or added (`params_after`): the layers are what is left after the other parts, so the parts add up to the total. None when
/// the inspection does not know the other parts (their sum is more than the total).
pub fn depth_breakdown(ins: &Inspect, mode: Mode, blocks: u32) -> Option<ParamsBreakdown> {
    let total = params_after(ins, mode, blocks);
    let fixed = ins.embed_params + ins.lm_head_params + ins.vision_params + ins.mtp_params + ins.other_params;
    if fixed > total {
        return None;
    }
    Some(ParamsBreakdown { text_layers: total - fixed, embeddings: ins.embed_params, output: ins.lm_head_params, vision: ins.vision_params, mtp: ins.mtp_params, other: ins.other_params,
                           total, mtp_removed: 0 })
}

fn layer_is_full(ins: &Inspect, i: usize) -> bool {
    match ins.layer_types.get(i) {
        Some(t) => t == "full_attention",
        None => ins.period > 1 && (i as u32 + 1) % ins.period == 0,
    }
}

/// The layers that stay when `blocks` whole blocks are removed. Which blocks go is decided by the measuring, but every block has the same layer types,
/// so the count of each kind (and with it the parameter count of a width-thinned model) is the same whichever they are.
pub fn kept_layers(ins: &Inspect, blocks: u32) -> Vec<usize> {
    let n = (ins.layers as usize).saturating_sub((blocks * ins.period) as usize);
    (0..n).collect()
}

/// Exact parameters of the model after thinning, with the layers `layers_kept` (indices into the original) left. 0 when the model cannot be thinned.
pub fn width_params(ins: &Inspect, layers_kept: &[usize], w: &Width) -> u64 {
    width_breakdown(ins, layers_kept, w).map(|b| b.total).unwrap_or(0)
}

/// The MLP width nearest to `num / den` of the original, among the offered sizes.
fn nearest_choice(choices: &[u32], full: u32, num: u32, den: u32) -> Option<u32> {
    let target = full as f64 * num as f64 / den as f64;
    choices.iter().copied().min_by(|a, b| (*a as f64 - target).abs().partial_cmp(&(*b as f64 - target).abs()).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b)))
}

/// What the page suggests first (owner decision): the mild cut, 13/17 of the MLP (Qwen3.5 / 3.8 27B: 17,408 to 13,312 = 23.7 B), and as "Both" one block
/// removed plus 12/17 of the MLP (12,288 = 21.5 B). `(width only, (blocks, width for both))`
pub fn suggested_widths(ins: &Inspect) -> Option<(u32, (u32, u32))> {
    let (d, c) = (ins.width_dims.as_ref()?, ins.width_choices.as_ref()?);
    let mild = nearest_choice(&c.intermediate, d.intermediate, 13, 17)?;
    let both = nearest_choice(&c.intermediate, d.intermediate, 12, 17)?;
    Some((mild, (1, both)))
}

/// One stop for every MLP width the model allows, with `depth_blocks` blocks removed as well (0 = width only) and the Expert axes at the given values.
/// Ascending by width, so the slider's first stop is the thinnest; the exact size comes from the dimensions, before anything is measured.
pub fn width_options(ins: &Inspect, depth_blocks: u32, vram_gb: Option<f64>, lin_v_heads: Option<u32>, heads: Option<u32>) -> Vec<SizeOption> {
    let (Some(d), Some(c)) = (&ins.width_dims, &ins.width_choices) else { return Vec::new() };
    if !ins.supported || !ins.width_supported {
        return Vec::new();
    }
    let kept = kept_layers(ins, depth_blocks);
    c.intermediate.iter().map(|&i| {
        let params = width_params(ins, &kept, &Width { intermediate: i, lin_v_heads, heads });
        let params_b = params as f64 / 1e9;
        let (lora, qlora) = estimate_vram(params_b);
        SizeOption {
            blocks: depth_blocks, layers: kept.len() as u32, params_b: (params_b * 100.0).round() / 100.0,
            disk_gb: ((params as f64 * bytes_per_param(ins)) / 1e9 * 10.0).round() / 10.0,
            vram_lora_gb: lora, vram_qlora_gb: qlora, fits_lora: vram_gb.map(|v| lora <= v), fits_qlora: vram_gb.map(|v| qlora <= v),
            intermediate: Some(i), exact: i <= d.intermediate,
            breakdown: width_breakdown(ins, &kept, &Width { intermediate: i, lin_v_heads, heads }),
        }
    }).collect()
}

/// Refuses a width the worker would refuse, in plain words.
fn validate_width(spec: &ReshapeSpec, ins: &Inspect, w: &Width) -> Result<()> {
    if spec.mode != Mode::Prune {
        return Err(Error::new("Thinning the layers is only possible when slimming a model."));
    }
    let (Some(d), Some(c)) = (&ins.width_dims, &ins.width_choices) else {
        return Err(Error::new(ins.width_why.clone().unwrap_or_else(|| "Thinning the layers is only available for dense Qwen3.5 / Qwen3.8 models so far. You can still remove whole layers.".into())));
    };
    if !ins.width_supported {
        return Err(Error::new(ins.width_why.clone().unwrap_or_else(|| "Thinning the layers is not possible for this model.".into())));
    }
    if w.intermediate != d.intermediate && !c.intermediate.contains(&w.intermediate) {
        let div = if c.intermediate.len() > 1 { c.intermediate[1] - c.intermediate[0] } else { 256 };
        return Err(Error::new(format!("The MLP size must be a multiple of {div} between half and all of {}.", thousands(d.intermediate))));
    }
    if let Some(v) = w.lin_v_heads {
        if !c.lin_v_heads.contains(&v) {
            return Err(Error::new(match c.lin_v_heads.last() {
                Some(low) if c.lin_v_heads.len() > 1 => format!("Linear-attention value heads can only go from {} to {low}.", d.lin_v_heads),
                _ => "This model's linear-attention value heads cannot be reduced.".to_string(),
            }));
        }
    }
    if let Some(h) = w.heads {
        if !c.heads.contains(&h) {
            return Err(Error::new(format!("Attention heads must stay a multiple of {} and at least {}.", d.kv_heads, c.heads.last().copied().unwrap_or(d.heads))));
        }
    }
    if w.intermediate == d.intermediate && w.lin_v_heads.is_none_or(|v| v == d.lin_v_heads) && w.heads.is_none_or(|h| h == d.heads) {
        return Err(Error::new("The chosen width is the same as the original model's; there is nothing to thin."));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------------------------ healing

/// The heal budgets the page offers, in millions of tokens
pub const HEAL_TOKENS_M: [u32; 4] = [10, 20, 40, 80];

/// Default budget: 20 M tokens for students of 15 B or more, 40 M below (owner decision).
pub fn default_heal_tokens_m(student_b: f64) -> u32 {
    if student_b >= 15.0 { 20 } else { 40 }
}

// ---- the thinking recipe (docs/THINKING_CHECK.md, docs/RESHAPE.md): heal a cut model so that it keeps thinking

/// The name of the recipe in `HealSpec.recipe`, `heal.json` and `ndforge_reshape.json` (`healed.recipe`).
pub const THINKING_RECIPE: &str = "thinking";
/// The general text of the recipe: 40,000 reasoning traces written by Qwen3.8-27B (the original's own way of thinking), Apache-2.0.
pub const THINKING_GENERAL_ID: &str = "faunix/Qwen3.8-27B-Distillation-40K";
/// The share of the healing text that is general (reasoning) text; the project's own text is the rest.
pub const THINKING_SHARE: f64 = 0.8;
pub const THINKING_RANK: u32 = 64;
/// More than this share of the parameters cut: 80 million tokens instead of 40.
pub const THINKING_CUT_FOR_80M: f64 = 0.30;

/// 40 million tokens; 80 million when the cut took out more than 30 % of the parameters.
pub fn thinking_tokens_m(student_b: f64, teacher_b: f64) -> u32 {
    if teacher_b > 0.0 && 1.0 - student_b / teacher_b > THINKING_CUT_FOR_80M { 80 } else { 40 }
}

/// (sequence length, batch, LoRA rank) of the recipe: sequence 8192 when the estimate says it FITS the card (up to 85 % of it), else 4096 while that is not over the card,
/// else 2048 or 1024; 4096 when the card is not known. Batch 1 (32 sequences per update as always), gradient checkpointing on.
pub fn thinking_knobs(student_b: f64, vram_gb: Option<f64>, d: &HealDims) -> (u32, u32, u32) {
    let def = heal_defaults(student_b, vram_gb, d);
    let est = |seq: u32| heal_memory_gb(student_b, d, &HealKnobs { seq, batch: 1, grad_accum: 32, checkpointing: true, rank: THINKING_RANK, ..def.clone() });
    let seq = match vram_gb {
        None => 4096,
        Some(v) if heal_verdict(est(8192), Some(v)) == "fits" => 8192,
        Some(v) => [4096, 2048, 1024].into_iter().find(|&s| est(s) <= v).unwrap_or(1024),
    };
    (seq, 1, THINKING_RANK)
}

// ---- the memory of healing (the student's training step)

/// What the memory estimate needs to know about the student: the number of layers, the width and the vocabulary (the output layer is huge for Qwen3.5: 248,320 entries).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct HealDims {
    pub layers: u32,
    pub hidden: u32,
    pub vocab: u32,
}

impl HealDims {
    /// Without a config file: width from the size (hidden about 1024 x sqrt(billions)), 32 + b/2 layers, 150,000 tokens of vocabulary.
    pub fn guess(student_b: f64) -> Self {
        HealDims { layers: ((32.0 + student_b / 2.0).round() as u32).clamp(24, 64), hidden: ((1024.0 * student_b.max(0.1).sqrt() / 64.0).round() as u32 * 64).max(512), vocab: 150_000 }
    }

    /// From a model's config.json (the language part of a multimodal config is `text_config`); gaps are filled by `guess`.
    pub fn from_config(cfg: &serde_json::Value, student_b: f64) -> Self {
        let c = if cfg["text_config"].is_object() { &cfg["text_config"] } else { cfg };
        let g = Self::guess(student_b);
        let n = |k: &str, d: u32| c[k].as_u64().filter(|v| *v > 0).map(|v| v as u32).unwrap_or(d);
        HealDims { layers: n("num_hidden_layers", g.layers), hidden: n("hidden_size", g.hidden), vocab: n("vocab_size", g.vocab) }
    }
}

/// The settings of the student's training step that decide its memory. Shared with the job (`HealSpec` fills the gaps, see `heal_defaults`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealKnobs {
    pub seq: u32,
    pub batch: u32,
    pub grad_accum: u32,
    pub checkpointing: bool,
    pub rank: u32,
    pub kl_chunk: u32,
    pub qlora: bool,
    /// QLoRA only: PEFT's 32-bit copy of the embedding and the output layer (the old behaviour). Off = they stay in 16-bit. Student-side numerics only: it is not in
    /// the training key and not in the teacher's cache key, so changing it keeps both. Older saved settings have none: off.
    #[serde(default)]
    pub upcast: bool,
    /// The output layer's logits are made again in the backward pass (checkpointed; the default). Off keeps the logits of every chunk: faster, the same loss, about
    /// tokens x vocabulary x 10 bytes more graphics memory. Student-side only: not in the training key and not in the teacher's cache key. Older saved settings have none: on.
    #[serde(default = "yes")]
    pub head_ckpt: bool,
    /// Student micro-batching (`HealSpec.student_batch_tokens`): the tokens per forward pass; 0 = one row per forward pass (today's way). Older saved settings have none: 0.
    #[serde(default)]
    pub batch_tokens: u32,
}

fn yes() -> bool {
    true
}

/// The activations kept for the backward pass in GB. Per token and layer about 34 x hidden bytes without checkpointing (bf16; Korthikanti et al. for attention
/// that does not keep its score matrix, MLP of 3 x hidden); with checkpointing each layer's input (2 x hidden bytes) plus one layer being made again (34 x hidden).
/// The same rule as `healmem.activation_gb` in the worker; both are tested against worker/tests/data/heal_cases.json.
pub fn heal_activation_gb(layers: u32, hidden: u32, seq: u32, batch: u32, checkpointing: bool) -> f64 {
    let tokens = seq.max(1) as f64 * batch.max(1) as f64;
    let (l, h) = (layers as f64, hidden as f64);
    let per_token = if checkpointing { 2.0 * l * h + 34.0 * h } else { 34.0 * l * h };
    per_token * tokens / 1e9
}

/// Where the estimate comes from, GB each.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HealMemory {
    pub weights_gb: f64,
    pub lora_gb: f64,
    pub activations_gb: f64,
    pub kl_gb: f64,
    pub overhead_gb: f64,
    pub total_gb: f64,
}

/// Estimate of the graphics memory of the student's training step: weights + LoRA and optimizer + activations + the KL chunk + the card's own overhead, plus 10 %.
/// An ESTIMATE, not a measurement (docs/HEAL_SETTINGS.md, "Not verified yet"). The arithmetic, with E = vocab x hidden (the embedding and the output layer; both
/// are counted, a model with tied weights needs less):
/// * weights, LoRA 16-bit: 2 bytes per parameter. QLoRA: the layers are 4-bit (0.55 bytes per parameter with the scales); the embedding and the output layer
///   (2 E parameters) are not quantized: 2 bytes each (16-bit, the default for healing), or 4 bytes each with `upcast` (PEFT's kbit preparation turns them into
///   32-bit floats: the old behaviour). `upcast` costs 2 E x 2 bytes more: ~4 GB at hidden size 4096, ~5 GB at 5120 (both tables counted, as if untied).
/// * LoRA: rank x layers x 20 x hidden parameters (attention 8 x hidden + MLP 12 x hidden of input+output widths) at 16 bytes (32-bit weight, gradient, two Adam states;
///   the 8-bit optimizer needs less, so this is on the safe side).
/// * activations: `heal_activation_gb` for batch x seq tokens.
/// * KL chunk: kl_chunk x vocab x 4 bytes x 4 (logits, log-softmax, their gradient, the recomputation).
/// * overhead: 1 GB for the driver's context and the allocator; then x 1.10 for fragmentation and what is not counted.
pub fn heal_memory(student_b: f64, d: &HealDims, k: &HealKnobs) -> HealMemory {
    let params = student_b * 1e9;
    let ends = 2.0 * d.vocab as f64 * d.hidden as f64;
    let body = (params - ends).max(0.0);
    let weights = if k.qlora { body * 0.55 + ends * if k.upcast { 4.0 } else { 2.0 } } else { params * 2.0 } / 1e9;
    let lora = k.rank as f64 * d.layers as f64 * 20.0 * d.hidden as f64 * 16.0 / 1e9;
    let act = heal_activation_gb(d.layers, d.hidden, k.seq, k.batch, k.checkpointing);
    let mut kl = k.kl_chunk as f64 * d.vocab as f64 * 16.0 / 1e9;
    if !k.head_ckpt {
        // every token of a step keeps its logits and log-probabilities (32-bit, about 10 bytes per vocabulary entry)
        kl += k.seq.max(1) as f64 * k.batch.max(1) as f64 * d.vocab as f64 * 10.0 / 1e9;
    }
    let overhead = 1.0;
    let total = (weights + lora + act + kl + overhead) * 1.10;
    let r = |x: f64| (x * 100.0).round() / 100.0;
    HealMemory { weights_gb: r(weights), lora_gb: r(lora), activations_gb: r(act), kl_gb: r(kl), overhead_gb: overhead, total_gb: r(total) }
}

/// `heal_memory(..).total_gb`
pub fn heal_memory_gb(student_b: f64, d: &HealDims, k: &HealKnobs) -> f64 {
    heal_memory(student_b, d, k).total_gb
}

/// The graphics memory (GB, with the estimate's 10 % margin) that keeping the output layer's logits (`head_ckpt` off) costs on top of the checkpointed head, for these settings.
pub fn heal_head_off_extra_gb(student_b: f64, d: &HealDims, k: &HealKnobs) -> f64 {
    let m = |head_ckpt: bool| heal_memory_gb(student_b, d, &HealKnobs { head_ckpt, ..k.clone() });
    ((m(false) - m(true)) * 10.0).round() / 10.0
}

/// The graphics memory (GB, with the estimate's 10 % margin) that the 32-bit copy of the embedding and the output layer costs on top of the 16-bit tables in QLoRA,
/// for these sizes: what the Heal card's checkbox says. The same difference as `heal_memory_gb` with `upcast` on and off.
pub fn heal_upcast_extra_gb(student_b: f64, d: &HealDims, k: &HealKnobs) -> f64 {
    let q = |upcast: bool| heal_memory_gb(student_b, d, &HealKnobs { qlora: true, upcast, ..k.clone() });
    ((q(true) - q(false)) * 10.0).round() / 10.0
}

/// "fits" (up to 85 % of the card), "tight" (up to 100 %), "over" (more than the card has); "unknown" without a known card.
pub fn heal_verdict(est_gb: f64, vram_gb: Option<f64>) -> &'static str {
    match vram_gb {
        None => "unknown",
        Some(v) if est_gb <= v * 0.85 => "fits",
        Some(v) if est_gb <= v => "tight",
        Some(_) => "over",
    }
}

/// The verdict in plain words, for the page.
pub fn heal_verdict_text(est_gb: f64, vram_gb: Option<f64>) -> String {
    match (heal_verdict(est_gb, vram_gb), vram_gb) {
        ("fits", Some(v)) => format!("Fits: about {est_gb:.0} GB of the {v:.0} GB of this card (an estimate)."),
        ("tight", Some(v)) => format!("Tight: about {est_gb:.0} GB of the {v:.0} GB of this card (an estimate). It may run out of memory; the program then tries again with safer settings."),
        ("over", Some(v)) => format!("Will probably run out of memory: about {est_gb:.0} GB needed, this card has {v:.0} GB (an estimate). Use a shorter sequence length, a smaller batch, gradient checkpointing or QLoRA."),
        _ => format!("About {est_gb:.0} GB of graphics memory (an estimate; this card's memory is not known)."),
    }
}

/// The automatic settings (owner decisions): students of 15 B or more train as QLoRA at sequence length 1024, rank 32, batch 2 (1 from 25 B), KL chunk 128; smaller
/// ones at 2048 / 64 / 4 / 256. 32 sequences per update. Gradient checkpointing is always on from 8 B; below that it is on when the activations without it would
/// take more than 60 % of the memory left after the weights. A student whose 16-bit weights would not fit the card is trained as QLoRA whatever its size.
pub fn heal_defaults(student_b: f64, vram_gb: Option<f64>, d: &HealDims) -> HealKnobs {
    let big = student_b >= 15.0;
    let batch = if student_b >= 25.0 { 1 } else if big { 2 } else { 4 };
    let mut k = HealKnobs { seq: if big { 1024 } else { 2048 }, batch, grad_accum: 32 / batch, checkpointing: true, rank: if big { 32 } else { 64 }, kl_chunk: if big { 128 } else { 256 }, qlora: big, upcast: false, head_ckpt: true, batch_tokens: 0 };
    if !big && vram_gb.is_some_and(|v| heal_memory_gb(student_b, d, &HealKnobs { qlora: false, ..k.clone() }) > v * 0.85) {
        k.qlora = true;
    }
    k.checkpointing = heal_checkpointing_auto(student_b, d, &k, vram_gb);
    k
}

/// Gradient checkpointing "auto" for these settings (see `heal_defaults`). Unknown card: on.
pub fn heal_checkpointing_auto(student_b: f64, d: &HealDims, k: &HealKnobs, vram_gb: Option<f64>) -> bool {
    let Some(v) = vram_gb else { return true };
    if student_b >= 8.0 {
        return true;
    }
    let weights = heal_memory(student_b, d, &HealKnobs { checkpointing: true, ..k.clone() }).weights_gb;
    heal_activation_gb(d.layers, d.hidden, k.seq, k.batch, false) > 0.6 * (v - weights).max(0.0)
}

/// The next safer setting that keeps the maths (same rules as `healmem.next_safer` in the worker, tested against the same cases): 0. only when it is on: the 32-bit
/// copy of the embedding and the output layer off (frozen weights, so the maths hardly changes; the checkpoint resumes); 1. gradient checkpointing on;
/// 2. half the batch per step with twice the accumulation (the sequences per update stay); 3. half the KL chunk, down to 64. Returns the new settings and a short
/// label, or None when the ladder is used up. Changes that alter the maths (sequence length, rank) are never made here.
pub fn heal_next_safer(k: &HealKnobs) -> Option<(HealKnobs, String)> {
    let mut s = k.clone();
    if s.batch_tokens > 0 {
        // the token budget of the student's micro-batches comes down first (the worker's ladder does the same): it changes how many rows are on the card at once and nothing about what is learned
        let new = s.batch_tokens / 2;
        if new < 512 {
            s.batch_tokens = 0;
            return Some((s, "one row per forward pass again (the token budget was used up)".to_string()));
        }
        s.batch_tokens = new;
        return Some((s, format!("a smaller token budget per forward pass ({new})")));
    }
    if !s.head_ckpt {
        s.head_ckpt = true;
        return Some((s, "the output layer's logits made again in the backward pass (checkpointed)".to_string()));
    }
    if s.upcast {
        s.upcast = false;
        return Some((s, "the 32-bit embedding copy turned off".to_string()));
    }
    if !s.checkpointing {
        s.checkpointing = true;
        return Some((s, "gradient checkpointing".to_string()));
    }
    if s.batch > 1 {
        let new = if s.batch % 2 == 0 { s.batch / 2 } else { 1 };
        s.grad_accum = s.grad_accum * s.batch / new;
        s.batch = new;
        let label = format!("a smaller batch ({} per step, {} steps added up)", s.batch, s.grad_accum);
        return Some((s, label));
    }
    if s.kl_chunk > 64 {
        s.kl_chunk = (s.kl_chunk / 2).max(64);
        let label = format!("a smaller KL chunk ({})", s.kl_chunk);
        return Some((s, label));
    }
    None
}

/// How healing runs on this card.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HealPlan {
    /// "online": the teacher answers while the student learns; "cache": the teacher answers everything first, then the student learns
    pub mode: &'static str,
    /// "qlora" (students of 15 B or more, or when 16-bit does not fit) or "lora"
    pub student_method: &'static str,
    pub teacher_load: &'static str,
    /// the memory the heavier of the two steps needs
    pub est_gb: f64,
    pub fits: bool,
    pub why: Option<String>,
    /// GB of disk the teacher's saved answers need per 10 M tokens (k = 32)
    pub cache_gb_per_10m: f64,
    /// estimated hours per 10 M tokens, (low, high); an estimate until the benchmark has measured this card
    pub hours_per_10m: (f64, f64),
    /// the student's training step alone, and where it comes from
    pub student_gb: f64,
    pub breakdown: HealMemory,
    /// "fits" | "tight" | "over" | "unknown", and the sentence for the page
    pub verdict: &'static str,
    pub verdict_text: String,
    /// the settings the estimate was made for
    pub knobs: HealKnobs,
}

/// `heal_plan_with` at the automatic settings and the sizes guessed from the parameter count.
pub fn heal_plan(student_b: f64, teacher_b: f64, vram_gb: Option<f64>) -> HealPlan {
    let d = HealDims::guess(student_b);
    heal_plan_with(student_b, teacher_b, vram_gb, &d, &heal_defaults(student_b, vram_gb, &d))
}

/// Memory for the teacher (4-bit) and the student (`k`: its settings, LoRA or QLoRA) and the way of healing that fits `vram_gb`: both at once when they fit
/// together, else one after the other (the teacher's answers go to disk first). Without a known card: cache mode (it needs the least memory).
/// `fits` is false only when the estimate is more than the card has ("over"); "tight" still starts, and an out-of-memory error is then handled by the worker.
pub fn heal_plan_with(student_b: f64, teacher_b: f64, vram_gb: Option<f64>, d: &HealDims, k: &HealKnobs) -> HealPlan {
    let breakdown = heal_memory(student_b, d, k);
    let student_gb = breakdown.total_gb;
    let method: &'static str = if k.qlora { "qlora" } else { "lora" };
    let teacher_4bit = (teacher_b * 0.6 * 10.0).round() / 10.0;
    let online_gb = teacher_4bit + student_gb + 4.0;
    let cache_gb = (teacher_4bit + 2.0).max(student_gb);
    let online = vram_gb.is_some_and(|v| online_gb <= v);
    let est = if online { online_gb } else { cache_gb };
    let verdict = heal_verdict(est, vram_gb);
    let fits = verdict != "over";
    let why = match (fits, vram_gb) {
        (false, Some(v)) => Some(format!("Healing a model of {student_b:.0} B parameters needs about {est:.0} GB with the teacher's answers saved first and these settings (an estimate); this card has {v:.0} GB. Choose a smaller model or heal on a bigger card; in the healing settings (Expert) a shorter sequence length, a smaller batch or QLoRA may also make it fit.")),
        _ => None,
    };
    // tokens per second: the teacher reads 2,000 to 4,000 / s at 27 B, the student learns 800 to 1,500 / s at 21 B; both scale with the size
    let t = (2000.0 * 27.0 / teacher_b.max(1.0), 4000.0 * 27.0 / teacher_b.max(1.0));
    let st = (800.0 * 21.0 / student_b.max(1.0), 1500.0 * 21.0 / student_b.max(1.0));
    let hours = |tok_s: f64| 10e6 / tok_s / 3600.0;
    let per = if online { (hours(st.1 * 0.6), hours(st.0 * 0.6)) } else { (hours(t.1) + hours(st.1), hours(t.0) + hours(st.0)) };
    HealPlan {
        mode: if online { "online" } else { "cache" }, student_method: method, teacher_load: if online { "4bit" } else { "auto" }, est_gb: (est * 10.0).round() / 10.0, fits, why,
        cache_gb_per_10m: 10e6 * 196.0 / 1e9, hours_per_10m: ((per.0 * 10.0).round() / 10.0, (per.1 * 10.0).round() / 10.0),
        student_gb, breakdown, verdict, verdict_text: heal_verdict_text(est, vram_gb), knobs: k.clone(),
    }
}

// ------------------------------------------------------------------------------------------------------------- try before cutting

/// "Quick" and "Full" of the Try-first card: the number of calibration samples of a pass.
pub const TRY_QUICK_SAMPLES: u32 = 64;
pub const TRY_FULL_SAMPLES: u32 = 128;

/// Owner decision: Quick for models of 15 B or more (a pass over a 27B is slow), Full below.
pub fn default_try_samples(total_b: f64) -> u32 {
    if total_b >= 15.0 { TRY_QUICK_SAMPLES } else { TRY_FULL_SAMPLES }
}
