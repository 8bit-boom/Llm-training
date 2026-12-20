// "Check for newer releases", the Ollama line, and "Use the vLLM image that loads Inkling": the buttons next to the software list and in Settings, the confirmation dialog, progress, result, Go back, and the honest limit.
import test from "node:test";
import assert from "node:assert/strict";
import { makeBrowser, baseState, tick } from "./_browser.mjs";

const LIMIT = /Healing still uses the slower in-process teacher until a vLLM route for the packed Inkling is verified/;
const OLLAMA_CAVEAT = "Ollama's own release notes (v0.40.17, 10 Nov 2026) say Inkling 2 Mini is supported on Apple silicon only in that release and that PC support will follow; the later releases up to v0.40.19 only mention Metal speed-ups and general Inkling fixes, so PC (NVIDIA or CPU) support has not been announced. On a Windows/NVIDIA or Linux server, use llama.cpp or Unsloth Studio for this model instead of Ollama.";
const f = (tool, status, extra = {}) => ({ tool, need: "x", have: "1", status, message: `${tool} says ${status}`, fix: "", command: null, rollback: null, blocks: "teacher", ...extra });
const FINDINGS = [f("transformers", "ok"), f("llama.cpp", "ok"), f("vLLM", "too_old", { have: "vllm/vllm-openai:v0.34.0", fix: "Choose the nightly image", command: "vllm/vllm-openai:nightly" }),
  f("Ollama", "too_old", { have: "TrueNAS 0.40.9", need: "0.40.17 or newer", message: `TrueNAS runs Ollama 0.40.9: too old. ${OLLAMA_CAVEAT}`, fix: "This program does not update Ollama, and it runs no command on that server.", blocks: "export install" })];
const moeInspect = { model_type: "inkling2_loop", supported: true, layers: 24, layer_types: [], period: 6, blocks: 4, total_params: 26.4e9, has_vision: true, moe: { arch: "inkling2_loop", experts: 128, top_k: 8, passes: 3, varloop: false, core: [6, 18], visits: 48, active_params: 5.4e9, packed_bytes: 19.5e9, sizes: [] } };
const plan = (over = {}) => ({ image: "vllm/vllm-openai:nightly", why: "No stable vLLM release at or above 0.35.0 is known, so the nightly image is used.", kind: "docker", kind_name: "Docker Desktop", command: "docker pull vllm/vllm-openai:nightly", current: "", pinned_image: "vllm/vllm-openai:v0.34.0",
  already: false, can_go_back: false, free_gb: 210.4, needed_gb: 30, ready: true, problem: null, honest_limit: "x", will_do: ["Download the image vllm/vllm-openai:nightly with Docker Desktop: docker pull vllm/vllm-openai:nightly.", "If the download fails or you cancel, no setting is changed."], ...over });
const releases = (over = {}) => ({ ok: true, cached: false, skipped: false, checked_at: 1796000000, error: null, message: "m", inkling_in_notes: true, suggested_image: "vllm/vllm-openai:nightly",
  releases: [{ repo: "ollama/ollama", tag: "v0.40.19", version: "0.40.19", published: "2026-11-26T10:00:00Z", inkling: true, excerpts: ["* Fix inkling2 loop on Metal", "<b>bold</b> Inkling line"] }, { repo: "vllm-project/vllm", tag: "v0.34.0", version: "0.34.0", published: "2026-11-16T10:00:00Z", inkling: false, excerpts: [] }], ...over });
const stateWith = (vllm = {}) => () => ({ ...baseState(), settings: { theme: "light", expert_mode: false, show_help_panel: true, vllm: { enabled: true, kind: "auto", image: "vllm/vllm-openai:v0.34.0", inkling_image: "", ...vllm } } });

function open(answers = {}, vllm = {}) {
  const b = makeBrowser({ cloneArgs: true, answers: { moe_compat: { family: "inkling2", findings: FINDINGS, summary: "Upgrade needed", repo: null }, transformers_upgrade_plan: null, release_watch_check: () => releases(), vllm_image_plan: () => plan(), env_status: { checks: [], can_install: false }, ...answers }, state: stateWith(vllm) });
  b.run(`state = ${JSON.stringify(stateWith(vllm)())}; page = "reshape"; rs.state = {models: [{id: "inkling-2-mini", name: "I", params_b: 26}], made: [], dataset_version: 1, env_ready: true, free_disk_gb: 500}; rs.model = "inkling-2-mini"; rs.mode = "prune"; rs.options = ${JSON.stringify({ model: { id: "inkling-2-mini" }, mode: "prune", inspect: moeInspect, options: [], default_blocks: 0, load: "auto", vram_gb: 32 })};`);
  return b;
}

test("the software list shows the Ollama line with the caveat, the vLLM action with the honest limit, and the release button", async () => {
  const b = open();
  await b.run("moeLoad(false)"); await tick();
  const html = b.run("renderReshape()");
  assert.match(html, /<strong>Ollama<\/strong> TrueNAS 0\.40\.9/);
  assert.match(html, /TrueNAS runs Ollama 0\.40\.9: too old\./);
  assert.match(html, /Apple silicon only/); assert.match(html, /PC support will follow/); assert.match(html, /use llama\.cpp or Unsloth Studio/);
  assert.match(html, /This program does not update Ollama, and it runs no command on that server/);
  assert.doesNotMatch(html, /Update Ollama|ollama_update|id="ol-/, "no auto-update for Ollama");
  assert.match(html, /id="vi-use"[^>]*>Use the vLLM image that loads Inkling</);
  assert.equal((html.match(/id="vi-use"/g) || []).length, 1, "only the vLLM line has the action");
  assert.match(html, LIMIT);
  assert.match(html, /id="rw-check"[^>]*>Check for newer releases</);
  assert.equal(b.calls.filter((c) => ["vllm_image_start", "vllm_image_back"].includes(c[0])).length, 0);
});

test("the release check: the button asks (auto false), shows version, date and the lines around Inkling, escaped; the first look of the page is the program's own (auto true) and only once", async () => {
  const b = open();
  await b.run("moeLoad(false)"); await tick();
  assert.deepEqual(b.calls.filter((c) => c[0] === "release_watch_check").map((c) => c[1]), [{ auto: true }]);
  await b.run("moeLoad(false)"); await tick();
  assert.equal(b.calls.filter((c) => c[0] === "release_watch_check").length, 1, "the page does not ask again by itself");
  b.run("render()");
  await b.els["rw-check"].onclick(); await tick();
  assert.deepEqual(b.calls.filter((c) => c[0] === "release_watch_check").map((c) => c[1]), [{ auto: true }, { auto: false }]);
  const html = b.run("rwHtml()");
  assert.match(html, /ollama\/ollama<\/strong> v0\.40\.19 <span class="dim">\(2026-11-26\)<\/span> — <span class="ok">the release notes mention Inkling/);
  assert.match(html, /<li>\* Fix inkling2 loop on Metal<\/li>/); assert.match(html, /&lt;b&gt;bold&lt;\/b&gt; Inkling line/); assert.doesNotMatch(html, /<b>bold/);
  assert.match(html, /vllm-project\/vllm<\/strong> v0\.34\.0[^]*the release notes do not mention Inkling/);
  assert.match(html, /Asked just now/); assert.match(html, /read it on GitHub before you update anything/);
  // an answer from the 6-hour cache says so
  const c = open({ release_watch_check: () => releases({ cached: true }) });
  await c.run("rwCheck(false)"); await tick();
  assert.match(c.run("rwHtml()"), /The saved answer/);
});

test("offline and the rate limit are plain messages, with the last saved answer still shown; a switched-off update setting means no own look", async () => {
  const off = open({ release_watch_check: () => releases({ ok: false, error: { code: "offline", message: "GitHub could not be reached." }, message: "GitHub could not be reached. Check the internet connection, then try again. The answer below is the last one that was saved." }) });
  await off.run("rwCheck(false)"); await tick();
  const html = off.run("rwHtml()");
  assert.match(html, /id="rw-error">GitHub could not be reached\. Check the internet connection/); assert.match(html, /last one that was saved/); assert.match(html, /id="rw-list"/);
  const rate = open({ release_watch_check: () => releases({ ok: false, releases: [], error: { code: "rate_limit", message: "x" }, message: "GitHub is limiting how often this internet address may ask for releases. Wait about an hour and try again." }) });
  await rate.run("rwCheck(false)"); await tick();
  assert.match(rate.run("rwHtml()"), /Wait about an hour/); assert.doesNotMatch(rate.run("rwHtml()"), /id="rw-list"/);
  const thrown = open({ release_watch_check: new Error("boom") });
  await thrown.run("rwCheck(false)"); await tick();
  assert.match(thrown.run("rwHtml()"), /class="err">Error: boom|class="err">boom/);
  // the update setting off: the page never asks on its own
  const quiet = open();
  await tick();          // the page's own first get_state has come
  quiet.run(`state.settings.check_updates = false`);
  await quiet.run("moeLoad(false)"); await tick();
  assert.equal(quiet.calls.filter((c) => c[0] === "release_watch_check").length, 0);
});

test("the dialog shows the image, the command, the disk and the honest limit, and nothing is pulled until Confirm", async () => {
  const b = open();
  await b.run("moeLoad(false)"); await tick();
  b.run("render()");
  b.els["vi-use"].onclick(); await tick();
  const dlg = b.run("viDialogHtml()");
  for (const w of [/<code id="vi-image">vllm\/vllm-openai:nightly<\/code>/, /Docker Desktop/, /docker pull vllm\/vllm-openai:nightly/, /210\.4 GB \(about 30 GB are needed\)/, /no setting is changed/, LIMIT, /id="vi-confirm"/, /id="vi-dismiss"/]) assert.match(dlg, w);
  assert.doesNotMatch(dlg, /id="vi-confirm" disabled/);
  assert.equal(b.calls.filter((c) => c[0] === "vllm_image_start").length, 0, "the dialog alone pulls nothing");
  assert.match(b.els.page.innerHTML, /id="vi-dialog"/);
  b.run("render()");
  b.els["vi-dismiss"].onclick();
  assert.equal(b.run("vi.open"), false);
  assert.equal(b.calls.filter((c) => c[0] === "vllm_image_start").length, 0);
});

test("a problem in the plan (not enough disk, no docker) turns Confirm off and says why", async () => {
  for (const problem of ["Only 12 GB are free on the drive of the program's data, and an image of vLLM needs about 30 GB.", "No way to run Docker images was found on this computer."]) {
    const b = open({ vllm_image_plan: () => plan({ ready: false, problem, free_gb: 12.4, command: null }) });
    await b.run(`viAsk("set")`); b.run("render()");
    const dlg = b.run("viDialogHtml()");
    assert.match(dlg, /id="vi-confirm" disabled/); assert.ok(dlg.includes(problem.slice(0, 40))); assert.match(dlg, /id="vi-problem"/);
  }
});

test("Confirm sends confirm: true and the image the plan showed; events show progress and Cancel; done shows the result and re-reads the settings and the software check", async () => {
  const b = open();
  await b.run("moeLoad(false)"); await tick();
  await b.run(`viAsk("set")`); b.run("render()");
  await b.els["vi-confirm"].onclick(); await tick();
  assert.deepEqual(b.calls.filter((c) => c[0] === "vllm_image_start").map((c) => c[1]), [{ confirm: true, image: "vllm/vllm-openai:nightly" }]);
  b.send("env-event", { kind: "step", task: "vllm_image", index: 2, total: 3, text: "Downloading vllm/vllm-openai:nightly - this can take many minutes" });
  b.send("env-event", { kind: "log", task: "vllm_image", text: "aaaa1111: Pull complete" });
  b.send("env-event", { kind: "progress", task: "vllm_image", value: 0.5, text: "1 of 2 parts of the image are done" });
  const running = b.run("viDialogHtml()");
  assert.match(running, /1 of 2 parts of the image are done/); assert.match(running, /aaaa1111: Pull complete/); assert.match(running, /<progress max="1" value="0\.5">/); assert.match(running, /id="vi-cancel"/); assert.doesNotMatch(running, /id="vi-confirm"/);
  b.run("render()");
  await b.els["vi-cancel"].onclick(); await tick();
  assert.equal(b.calls.filter((c) => c[0] === "env_cancel").length, 1);
  const before = b.calls.filter((c) => c[0] === "moe_compat").length;
  b.send("env-event", { kind: "done", data: { task: "vllm_image", ok: true, image: "vllm/vllm-openai:nightly", text: "The image vllm/vllm-openai:nightly is downloaded and is now the vLLM image for Inkling." } });
  await tick();
  const done = b.run("viDialogHtml()");
  assert.match(done, /class="ok" id="vi-result">The image vllm\/vllm-openai:nightly is downloaded/); assert.match(done, LIMIT); assert.match(done, /id="vi-close"/);
  assert.ok(b.calls.filter((c) => c[0] === "get_state").length >= 1, "the settings were read again");
  assert.ok(b.calls.filter((c) => c[0] === "moe_compat").length > before, "the software check ran again");
});

test("a failed pull, a cancel and a refusal while a job runs are plain messages that say nothing was changed", async () => {
  const b = open();
  await b.run(`viAsk("set")`); b.run("render()");
  await b.els["vi-confirm"].onclick(); await tick();
  b.send("env-event", { kind: "done", data: { task: "vllm_image", ok: false, stopped: false, changed: false, text: "The download of vllm/vllm-openai:nightly failed (exit code 1); the log shows why. No setting was changed." } });
  const html = b.run("viDialogHtml()");
  assert.match(html, /class="err" id="vi-result">The download of vllm\/vllm-openai:nightly failed/); assert.match(html, /No setting was changed\./);
  const refused = open({ vllm_image_start: new Error("A job is running (training, a heal, an export, a measurement, a quant check or an Auto run). Wait until it has finished") });
  await refused.run(`viAsk("set")`); refused.run("render()");
  await refused.els["vi-confirm"].onclick(); await tick();
  assert.match(refused.run("viDialogHtml()"), /A job is running/);
  assert.equal(refused.run("vi.running"), false, "the dialog is not stuck on 'running'");
  const err = open();
  await err.run(`viAsk("set")`); err.run("render()");
  await err.els["vi-confirm"].onclick(); await tick();
  err.send("env-event", { kind: "error", text: "Docker is not running." });
  assert.match(err.run("viDialogHtml()"), /class="err" id="vi-result">Docker is not running\./);
});

test("Go back appears only when an Inkling image is set, asks to confirm, and sends confirm: true", async () => {
  const none = open();
  await none.run("moeLoad(false)"); await tick();
  assert.doesNotMatch(none.run("renderReshape()"), /id="vi-back"/);
  const b = open({ vllm_image_plan: () => plan({ current: "vllm/vllm-openai:nightly", can_go_back: true, already: true }), vllm_image_back: () => ({ task: "vllm_image", ok: true, image: "", previous: "vllm/vllm-openai:nightly", text: "The Inkling image (vllm/vllm-openai:nightly) is cleared: every model, Inkling included, uses vllm/vllm-openai:v0.34.0 again." }),
    moe_compat: { family: "inkling2", findings: [f("vLLM", "ok", { have: "vllm/vllm-openai:nightly" })], summary: null, repo: null } }, { inkling_image: "vllm/vllm-openai:nightly" });
  await b.run("moeLoad(false)"); await tick();
  const html = b.run("renderReshape()");
  assert.match(html, /id="vi-back"[^>]*>Go back \(clear the Inkling image vllm\/vllm-openai:nightly\)</); assert.doesNotMatch(html, /id="vi-use"/, "an image that loads Inkling is already set"); assert.match(html, LIMIT);
  b.run("render()");
  await b.els["vi-back"].onclick(); await tick();
  const dlg = b.run("viDialogHtml()");
  assert.match(dlg, /Go back: clear the Inkling image/); assert.match(dlg, /every model, Inkling too, uses <code>vllm\/vllm-openai:v0\.34\.0<\/code>/);
  assert.equal(b.calls.filter((c) => c[0] === "vllm_image_back").length, 0);
  b.run("render()");
  await b.els["vi-confirm"].onclick(); await tick();
  assert.deepEqual(b.calls.filter((c) => c[0] === "vllm_image_back").map((c) => c[1]), [{ confirm: true }]);
  assert.match(b.run("viDialogHtml()"), /class="ok" id="vi-result">The Inkling image \(vllm\/vllm-openai:nightly\) is cleared/);
});

test("Settings, vLLM card: the Inkling image line with both buttons and the honest limit; saving the card keeps the Inkling image", async () => {
  const b = open({ vllm_set: (a) => ({ ...baseState(), settings: { theme: "light", vllm: a.vllm } }) }, { inkling_image: "vllm/vllm-openai:nightly" });
  b.run(`page = "setup"; env.status = {checks: [], can_install: false}`);
  const html = b.run("renderVllm()");
  assert.match(html, /id="vi-current">vllm\/vllm-openai:nightly<\/strong>/); assert.match(html, /Every other model keeps vllm\/vllm-openai:v0\.34\.0/);
  assert.match(html, /id="vi-use2"[^>]*>Use the vLLM image that loads Inkling</); assert.match(html, /id="vi-back2"[^>]*>Go back</); assert.match(html, LIMIT);
  const plain = open();
  assert.match(plain.run("renderVllm()"), /not set: the pinned image is used for everything/); assert.doesNotMatch(plain.run("renderVllm()"), /id="vi-back2"/);
  b.run("render()");
  await b.els["vl-save"].onclick(); await tick();
  const saved = b.calls.find((c) => c[0] === "vllm_set")[1].vllm;
  assert.equal(saved.inkling_image, "vllm/vllm-openai:nightly", "the card's Save does not clear it");
  assert.equal(saved.image, "", "the pinned image field is its own");
  b.run("render()");
  await b.els["vi-use2"].onclick(); await tick();
  assert.match(b.run("viDialogHtml()"), /id="vi-confirm"/);
});
