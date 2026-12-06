// Qwen4-35B-A3B on the Slim page: its own card (facts, software check, what is NOT available yet), no cut controls, and the upgrade button that asks for Qwen4's own minimum (5.26.0).
import test from "node:test";
import assert from "node:assert/strict";
import { makeBrowser, baseState, tick } from "./_browser.mjs";

const q4Inspect = { model_type: "qwen4_moe", supported: true, layers: 40, layer_types: [], period: 4, blocks: 10, total_params: 56.82e9, has_vision: true,
  moe: { arch: "qwen4_moe", family: "qwen4", experts: 256, top_k: 8, shared: 1, active_params: 3.32e9, ple_params: 20.48e9, ple_layers: [1], vision_params: 0.45e9, mtp_params: 0.86e9, fused_experts: true, exact_prune: true, sizes: [] } };
const finding = (tool, status, extra = {}) => ({ tool, need: "5.26.0 or newer", have: "5.25.1", status, message: "old", fix: "do this", command: null, rollback: null, blocks: "all", ...extra });
const plan = (over = {}) => ({ package: "transformers", family: "qwen4", target: "transformers>=5.26.0,<6", min: "5.26.0", python: "/env/bin/python", env_dir: "/env", installer: "uv pip install", current: "5.25.1", needed: true, ready: true, problem: null,
  previous: null, can_go_back: false, will_do: ["Install transformers>=5.26.0,<6 into the program's own Python environment: /env/bin/python"], go_back_to: null, ...over });

function open(answers = {}) {
  const b = makeBrowser({ cloneArgs: true, answers: { transformers_upgrade_plan: () => plan({ family: "inkling2" }), transformers_upgrade_plan_for: (a) => plan({ family: a.family }), help: "<p>qwen4 help</p>",
    moe_compat: { family: "qwen4", findings: [finding("transformers", "too_old"), finding("vLLM", "unknown", { need: "not verified", have: null })], summary: "Upgrade needed", repo: null }, env_status: { checks: [], can_install: false }, ...answers }, state: () => baseState() });
  b.run(`state = ${JSON.stringify(baseState())}; page = "reshape"; rs.state = {models: [{id: "qwen4-35b-a3b", name: "Q", params_b: 35}], made: [], dataset_version: 1, env_ready: true, free_disk_gb: 500}; rs.model = "qwen4-35b-a3b"; rs.mode = "prune"; rs.options = ${JSON.stringify({ model: { id: "qwen4-35b-a3b" }, mode: "prune", inspect: q4Inspect, options: [], default_blocks: 0, load: "auto", vram_gb: 32 })};`);
  return b;
}

test("the Qwen4 card shows the facts and says plainly what is not available, with no cut controls", async () => {
  const b = open();
  await b.run("moeLoad(false)"); await tick();
  const html = b.run("renderReshape()");
  assert.match(html, /id="q4-card"/);
  assert.match(html, /256 experts in each of 40 layers, 8 used per token/);
  assert.match(html, /id="q4-notyet"/);
  for (const w of [/Removing experts/, /Cutting whole layers/, /growing the model/, /vLLM and Ollama/, /Trimming the vocabulary/, /Nothing in this version was run on the real 113 GB checkpoint/]) assert.match(html, w);
  for (const id of ["moe-go", "moe-passes", "moe-topk", "moe-experts", "moe-measure", "rs-go"]) assert.doesNotMatch(html, new RegExp(`id="${id}"`), `${id} must not be offered`);
  assert.match(html, /Software this model needs/);
});

test("the Upgrade button for Qwen4 asks for Qwen4's plan and starts with its family; Inkling's commands are not used", async () => {
  const b = open();
  await b.run("moeLoad(false)"); await tick();
  const html = b.run("renderReshape()");
  assert.match(html, /id="tf-upgrade"[^>]*>Upgrade transformers</);
  b.run("render()");
  b.els["tf-upgrade"].onclick(); await tick();
  assert.deepEqual(b.calls.filter((c) => c[0] === "transformers_upgrade_plan_for").map((c) => c[1]), [{ family: "qwen4" }]);
  assert.match(b.run("tfDialogHtml()"), /transformers&gt;=5\.26\.0,&lt;6/);
  await b.els["tf-confirm"].onclick(); await tick();
  assert.deepEqual(b.calls.filter((c) => c[0] === "transformers_upgrade_start_for").map((c) => c[1]), [{ confirm: true, family: "qwen4" }]);
  assert.equal(b.calls.filter((c) => c[0] === "transformers_upgrade_start").length, 0);
  assert.equal(b.calls.filter((c) => c[0] === "transformers_upgrade_plan").length, 0, "the Inkling plan is not read for a Qwen4 dialog");
});
