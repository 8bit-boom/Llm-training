# vLLM engine (EXPERIMENTAL, off by default)

> **Built from a research report, not yet run on this PC. Run the "vLLM self-test" first.** Every vLLM flag, image tag, speed and memory figure here comes from that
> report (its claims about vLLM 0.34.0 were not verified by us). Speeds are estimates, not measurements. Nothing here is installed for you: Docker, WSL and the NVIDIA driver
> are yours to install (guided text in the app). Nothing changes unless you switch it on.

## What it is for

| Use | Verdict of the report | Status here |
|---|---|---|
| The thinking check (many answers at once) | go after the 1-hour experiment (generation about 5-9x faster than the standard engine, whole check about 1.5-3x, start-up 2-5 minutes) | backend "vLLM (experimental)" |
| Checks of a model with a LoRA on top, every round | maybe: LoRA output on the linear-attention layers is reported garbled in some versions | setting, default OFF; the standard engine stays the exact path |
| Thinking answers written by the original model (`trace_gen`) | strongest case (5-10x) | job + card |
| Teacher cache (the original's answers) | maybe, effort L | job key `engine` of `distill_cache`, Heal card option, Auto-cut option (see "The teacher's answers through vLLM") |
| Everyday engine | no | not offered |

## Ways to run the engine (`engine.kind`)

1. **docker**: Windows `docker.exe` (Docker Desktop). `docker run --rm --gpus all --ipc=host -p 127.0.0.1:<port>:8000 --name ndforge-vllm-<port> vllm/vllm-openai:v0.34.0 ...`.
2. **docker_wsl**: a Docker engine installed INSIDE WSL; every docker command runs as `wsl.exe [-d <distro>] -- docker ...`; paths become Linux paths (`C:\x` -> `/mnt/c/x`).
3. **wslc**: WSLc, the container command of WSL 3.x (see below). Syntax unverified, templates you can edit.
4. **wsl**: a Python environment with vLLM inside WSL, started as `wsl.exe -d <distro> -- ~/.ndforge/vllm/bin/vllm serve ...`.
5. **url**: a server that already runs (nothing is started or stopped).
6. **auto**: tries 1, 2, 3, 4 in that order (`docker version`, `wsl.exe -- docker version`, `wslc --version` only if the first two are missing, a vLLM install in WSL). The app shows which was found and you can override it.

WSL 3.x behaviour is untested by us; the self-test tells you what works on your PC. WSL versions are compared as numbers: 2.7.3 and newer (3.x included) are fine; an unreadable
version is reported as "unknown, continuing".

The engine is always stopped explicitly (`docker stop`, `pkill` in the distro, the configured `wslc` stop template), in a `finally`, on Stop and on failure: killing `docker.exe`
or `wsl.exe` on Windows does not end the container. The app only touches containers and volumes named `ndforge-vllm-*`.

Models: prefer a NAMED volume (`ndforge-vllm-hf`, the default for a Hub id) or a folder inside the WSL filesystem. A folder on a Windows drive (`/mnt/c/...`) goes through a slow
9p share; the self-test report warns when your model folder is there.

## In the app (step 3)

- **Training setup, "vLLM engine (experimental)"**: the switch (off), the way to run it (auto / docker / docker in WSL / WSLc / WSL / url), the pinned image (`vllm/vllm-openai:v0.34.0`), the WSL
  distribution and folder, the Docker volume for models (`ndforge-vllm-*` only), an optional model folder, the pre-quantized original (`cyankiwi/Qwen3.8-27B-AWQ-INT4`), the round-check switch (off) and
  the WSLc templates. "Look for the engine" asks `docker version`, `wsl.exe -- docker version`, `wslc --version`, a vLLM install in WSL, `wsl --version` and `nvidia-smi`; it starts and installs
  nothing and prints plain install text when nothing is found (Docker Desktop or Docker in WSL or WSLc or a vLLM environment; Windows driver 580 or newer; about 60 GB of disk).
- **Thinking check card**: the engine choice and the separate vLLM table (see docs/THINKING_CHECK.md).
- **Before a vLLM check** the checklist asks: an engine is there, the card has room (the engine reserves 0.88 of it; when other programs such as the desktop use some, the share is LOWERED to fit, down to 0.70, and only below that is the start refused), driver and WSL not too old (versions are compared as numbers; unreadable = "unknown, continuing").

## Choosing the weights (step 4)

`vllmquant.pick` decides what the engine loads, from the report's estimates (usable memory = card x 0.88 minus about 6 GB for the cache): the 16-bit weights when they fit; for the 27 B
ORIGINAL the configured pre-quantized checkpoint (default `cyankiwi/Qwen3.8-27B-AWQ-INT4`: its answers differ a little from the original's, and the result says which weights ran);
for a cut that does not fit `--quantization fp8` at load (no tools needed); a folder that is already quantized is loaded as stored; if even 8 bits do not fit, a plain message says so.
`--language-model-only` is always passed. Whether it really fits is for your card: the self-test shows it.

## Rounds of a heal with vLLM (step 5, off by default)

"Check the rounds of a heal (model + LoRA) with vLLM" (Training setup, only with the engine on) serves the base model with `--enable-lora --max-lora-rank <rank> --lora-modules round=<folder>`.
**Untested and risky**: the report found a forum report of garbled output for LoRA on the linear-attention layers, and our 4-bit double-quantized base cannot be reproduced in vLLM (an 8-bit base
plus the adapter is "closer to what ships", not "as trained"). Round numbers from vLLM are judged against the original checked the standard way, so keep this OFF until the agreement check of
the self-test (LoRA folder field) shows the same numbers and sensible answers on 2-3 rounds. DoRA and LoftQ adapters are not served by vLLM: a round with one falls back to the standard
engine; so does any vLLM problem; the result carries a plain `fallback` note and the log says it. A round check never fails because of the experiment.

## Thinking answers written by the original (step 6)

Under a made model, "Make thinking answers with the original model": the original (or a model of your choice) answers prompts WITH its thinking; kept answers go to
`models/<name>/trace_gen/answers.jsonl` in the format of a heal's "My own file" general source (`messages` with `<think>...</think>` inline). The way is chosen by the worker: the experimental vLLM
engine when it is switched on and works, else llama-server (a GGUF file and llama.cpp), else the standard engine; a way that fails falls back to the next with a plain note. For the 27 B original
the configured pre-quantized checkpoint is served (its answers differ a little from the original's).

An answer is kept when `</think>` was written, the answer after it is not empty, the token limit (default 6144) did not cut it, it is no loop (`thinkcheck.loop_detect`) and not garbled
(`garbage_detect`). Rejected prompts are remembered (`answers.jsonl.rejected.jsonl`; delete it to retry) and a second run goes on with new prompts (resume by the hash of the prompt); Stop keeps
what was written. **Speed**: the report estimates 350-550 tokens per second on vLLM (1.3-2.0 million tokens per hour) against about 0.2 million on the standard engine, i.e. 5-10 times: an
estimate from a research report, not measured here; the self-test measures your PC. llama-server with many slots was never measured on this model.

## The vLLM self-test (Training setup, vLLM engine card)

The research report's 1-hour experiment, run for you as far as the app can. You choose a model (a folder or a Hugging Face id; the default is the configured pre-quantized original, about 21 GB:
the card asks you to confirm the download) and press **Run the vLLM self-test**. It:

1. checks the NVIDIA driver (580 or newer), the WSL version, that the card has room next to what the desktop already uses (`needed = 0.88 x card`, `free = card - used`; when `free < needed + 0.5 GB` the utilization is lowered to `(free - 0.6 GB) / card`, below 0.70 the test refuses and names the amount; an unreadable nvidia-smi continues with a note; the lowered value is used for the weights-fit check and recorded in the report), that the model folder is not on a slow `/mnt/` share, and that a throw-away
   container can see the card (`nvidia-smi` in `nvidia/cuda:13.0.0-base-ubuntu24.04`; the way it is run depends on the engine kind). When `wslc` is on the PATH its help is captured verbatim.
2. starts the engine, waits for `/health`, records the start-up time, the attention / GDN kernel and cache log lines, and checks that `/health` answers from the Windows side (if not: the WSL
   address workaround `wsl.exe hostname -I` as a hint; mirrored networking may matter, unverified).
3. asks the Quick thinking suite with 40 requests at once: wall time, completion tokens per second, closed / accuracy / loop rates, five sample answers to look at.
4. compares with your saved standard-engine (and llama.cpp) numbers (note: those may be of the original, not of the quantized model you test with). With a LoRA folder it serves the adapter and
   compares with a saved check of the same adapter on the standard engine ("agreement check").
5. stops the engine (always: also after an error and on Stop), writes `vllm_selftest.json` and `vllm_selftest.md` (also in the problem-report bundle) with a plain verdict.

Success criteria (from the report): engine ready in under 5 minutes; at least 300 tokens per second; numbers within the noise of +-2 questions. **Pass** = all, **Partly** = some, **Fail** =
none or the engine could not run. The report says which; nothing in it is a promise for other models or other PCs.

## WSLc (WSL 3.x containers)

What we know, from the owner's `wslc --help` and `wslc run --help` (3.0.x): the global option `--session`; top-level commands `container image network registry settings system volume attach build cp create exec events export images import info inspect kill list load login logout logs pull push remove restart rmi run save start stats stop tag version`. `wslc run [options] <image> [<command>] [<arguments>...]` has `-d/--detach`, `--gpus` ("Add GPU devices to the container ('all' to pass all GPUs)"), `-v/--volume`, `--mount`, `-p/--publish`, `--name`, `--rm`, `-e/--env`, `--shm-size`, `--pull (always|missing|never)`, `--entrypoint`, `--network`, and more. **There is no `--ipc` option** (docker's `--ipc=host` does not exist here): the shared memory vLLM needs is `--shm-size` (default 16g).

What we have NOT seen: the options of `wslc stop`, `wslc remove`, `wslc volume ...`. **Every command is a template you can edit** in Settings (the combination is untested):

    run      wslc run -d --rm --name {name} {gpu_flag} --shm-size {shm} -p {publish} -v {model_dir}:/models {env} {image} {args}
    stop     wslc stop {name}
    remove   wslc remove {name}        (in a finally; "no such container" is fine because of --rm)
    logs     wslc logs {name}          list: wslc list      pull: wslc pull {image}
    gputest  wslc run --rm {gpu_flag} {test_image} nvidia-smi

Placeholders: `{name} {port} {image} {model_dir} {args} {gpu_flag} {shm} {publish} {env} {test_image}`; defaults `gpu_flag` = `--gpus all`, `shm` = `16g`, `publish` = `{port}:8000`
(`publish_loopback` = `127.0.0.1:{port}:8000`), `test_image` = `nvidia/cuda:13.0.0-base-ubuntu24.04`.

**Security note.** Whether `-p 127.0.0.1:<port>:8000` is accepted (loopback only) is unknown, so the default publishes `<port>:8000`, which may be reachable from your network. For that
reason the engine ALWAYS starts vLLM with a fresh random `--api-key` per run (every engine kind) and the worker sends `Authorization: Bearer <key>`; the key is never logged (it is on
the scrub list and removed from recorded command lines). The self-test tries the loopback form once and records which works.

Unknowns the self-test is meant to answer: whether Docker Hub images (`vllm/vllm-openai`) pull unmodified (`--pull missing` suggests registries work; `wslc registry` and `wslc login`
exist), whether `-v C:\path:/models` bind mounts work and how slow they are (`wslc volume` would be the fast way, its syntax is unseen), whether `--gpus all` exposes CUDA to
PyTorch and vLLM inside WSLc (release notes mention "WSLC GPU containers" and "enable inbox gpu libs"), and whether the images' CUDA 13 userspace works with the WSLc GPU libraries.

The self-test saves the verbatim output of `wslc --version`, `info`, `--help`, `run --help`, `system --help`, `container --help`, `stop --help`, `remove --help`, `list --help`,
`logs --help`, `pull --help`, `volume --help`, `volume create --help`, `network --help` and `registry --help` into `vllm_selftest.json/.md` ("wslc help (for adapting the templates)"),
runs the GPU test image first, and says "wslc syntax unverified". Please paste the report into an issue so the real defaults can be set.


## The teacher's answers through vLLM (experimental, off)

The heal learns from the original's top-32 next-token answers (`distill_cache`). With the option on, **vLLM makes those answers** (offline scoring: `max_tokens=1, prompt_logprobs=32, logprobs=32`, the cache's own format) instead of the Hugging Face teacher. It is a long job (hours), so the engine's start-up is paid once and the faster scoring can pay back; a heal in rounds starts the engine for every round's chunk and the card warns about it (no "cache ahead" option was built).

**Everything vLLM-specific below is from the research report and unverified on this program's side**: `flat_logprobs`, `logprobs_mode`, the shape of `prompt_logprobs`, `language_model_only` as an `LLM(...)` argument, `min_tokens`/`ignore_eos` of the long-answer speed test. They are isolated: the conversion of vLLM's answer is ONE function (`vllm_cache.convert_row`, tested with fake answers in four shapes, a plain error for an unknown shape); a keyword this vLLM does not know is dropped with a note (`OPTIONAL_*`).

### The teacher must be YOUR original (the identity rule)

A pre-quantized checkpoint (such as `cyankiwi/Qwen3.8-27B-AWQ-INT4`) is a quantization of the **base** model. Using it as the teacher for a finetune would silently teach the wrong model. So:

- a pre-quantized repo is accepted only for the original it was made from: the settings table `pairs` ({original repo id: quantized repo id}; the default table has exactly `Qwen/Qwen3.8-27B` -> `cyankiwi/Qwen3.8-27B-AWQ-INT4`), or a copy **you confirm** ("this repository is a quantized copy of my original model", stored per original in `confirmed`);
- every other original uses the **in-flight bitsandbytes (NF4) route on your own folder**: the same 4-bit numbers as the standard teacher, speed unknown. **UNVERIFIED**: the report says vLLM moved bitsandbytes into the plugin `vllm-bnb-plugin` 0.0.3; this program pip-installs it into the throw-away container and passes `quantization="bitsandbytes"` (both editable: `engine.teacher.bnb_pip`, `bnb_args`). It may not work for the Qwen3.5/3.8 architecture; the job then falls back to the standard teacher with a note (or stops, if you ticked "a heal stops when vLLM does not work");
- the route `prequant` refuses an original without a confirmed copy; there is never a silent fall back to the base AWQ.

The cache records `engine: "vllm-<version>"`, `teacher_quant: "bnb-nf4" | "awq:<repo>@<rev>"` and `teacher_origin` (the original's repo and its weights manifest). They are part of `cache_matches`, `store_extends`, the shared store id (`shared_store_id(..., engine_id)`) and the program's `rows_key`: a vLLM cache is **never** adopted into a store made by the standard teacher and the other way round (separate store ids; tests in `test_vllm_cache_job.py` and `vllm_teacher.rs`). Without the key all ids are exactly what they were. If vLLM fails after some rows, the rest is made by the standard teacher into a store of ITS OWN identity; in a per-model (unshared) cache folder the vLLM rows are then discarded.

### How it runs

`vllmcache.py` (our environment) starts an idle container (`docker run -d ... --entrypoint sleep`, or the WSLc template `run_idle`), copies `rows.npz`, `vllm_cache.py` and `cachewrite.py` **into** it (`cp_in`; no bind mount of the project), runs the script by `exec`, follows its JSON progress lines, copies each finished part out while it runs (`cp_out`) and writes it into the worker's own cache writer (a stop or crash loses little), then stops **and removes** the container in a `finally`. The model folder is mounted read-only (a Windows drive goes through a slow 9p share: the job says so); Hub ids go into the named volume. `cp_in`, `cp_out`, `exec`, `run_idle` are command templates (`engine.exec_templates`, or `engine.wslc` for WSLc). **The WSLc `cp`/`exec` syntax is a GUESS** (docker-like); the self-test now captures `wslc cp --help`, `wslc exec --help`, `wslc image --help` and one `wslc list -a --format json` sample.

The pure-numpy writer is `cachewrite.py`; a test compares its parts and indexes byte for byte with the writer as it was before the extraction.

### Is it the same teacher? "Check the vLLM teacher"

Job `vllm_teacher_check` (Heal card button): 100 real rows of your heal data at the heal's sequence length; the reference is an existing complete standard cache of the same original when there is one (no GPU needed), else the standard 4-bit teacher runs first (never both models on the card). Metrics: top-1 agreement, top-32 overlap (Jaccard), KL(reference || vLLM) over the shared support (each side renormalised on it), the leftover-mass difference, and the same by position. **Verdict thresholds are heuristics chosen here** (not measured or published): `same` = top-1 >= 0.97 and KL <= 0.02; `close` = top-1 >= 0.93 and KL <= 0.08; else `different`; more than 1 % of positions without a shared token is `different`. `different` makes the heal refuse the vLLM teacher; an unchecked teacher only warns. The result (`models/<name>/vllm_teacher_check.json`) also holds the engine's start-up phases (lines of the container's log with times) and the scoring speed, so you learn where the start-up goes.

### Measured numbers: whose they are

The estimates use numbers from **your own files** and say so; nothing is shown as measured unless it is:

- `vllm_selftest.json`: start-up seconds, the model id, its size in billions of parameters, its quantization, the GPU; the speed on **long** answers (8 requests of 2,048 tokens, `min_tokens` forced) and the Quick suite's answer lengths. Numbers are used for another model only when its size is within 2 times of the model that was measured (start-up scaled by size, generation time scaled by parameters: a first-order rule, labelled an estimate); beyond that, or in an older report that does not say which model it ran, the report's formulas are used and the plan says why. The Quick suite's wall time is used only when its answers were thinking-long (median at least 300 tokens): short answers overstate a thinking check.
- `vllm_teacher_check.json`: the scoring speed of the teacher's answers. Without it the report's 3,000 to 3,800 tokens per second is used and labelled "not measured"; the self-test's generation speed is never used for scoring.

Example, **your PC, one run each, not a promise**: a 9 B model (RTX 5090, Windows, WSLc 3.0.5.0, driver 621.24): engine ready after 510.6 s, 659.2 tokens/s at 40 requests; the default 27 B AWQ-INT4: ready after 263.5 s, 447.6 tokens/s, but in 7.7 s: about 86 tokens per answer, i.e. short answers that do not predict a thinking check. This is why the self-test now reports the answer lengths, warns when the median is below 300 tokens and measures the long-answer speed.

### Engine containers: no `--rm`, fail fast

The app no longer starts engine containers with `--rm`: a container that crashed at start (an out-of-memory error) stays, so its last 60 log lines are read **before** it is removed (explicitly, in a `finally`). While waiting for `/health` the state is polled every few seconds (docker: `docker inspect`; WSLc: `wslc list -a --format json`, read defensively, field names unknown) and the start fails at once when the container is not running any more (no 25-minute wait); `WSLC_E_CONTAINER_NOT_FOUND` in a stop or remove counts as success. Before any start the self-test checks the model's real size (Hub file list) against the card and refuses a 16-bit model that cannot fit ("about 55 GB in 16-bit; your card has 32 GB ..."). The report is written on every end, with the start command (key replaced), the container's last lines and the timings.

### WSLc commands (verified from `--help` of wslc 3.0.5.0)

`wslc stop -t 30 <name>`, `wslc remove -f <name>`, `wslc logs -n 60 <name>`, `wslc pull -q <image>`, `wslc list -a --format json`, `wslc volume create <name>`; the engine command is the one in "WSLc" above, without `--rm`. Still guesses: `cp`, `exec`, `inspect`-style state fields.

### The report and your privacy

`vllm_selftest.md/.json` are written to `<config folder>/vllm_selftest/` (Windows: `%APPDATA%\NDLoreForge\vllm_selftest\`, i.e. Roaming). The card shows that path as text with **Copy path**, **Open the folder** and **Copy the whole report**, and the report text inline (also after a failure); the Heal card does the same for the teacher check. The files and the diagnostics bundle have your user name and home folder replaced (`<user>`, `~`).

### Unknowns (the self-test and the teacher check are meant to answer them)

Whether `vllm-bnb-plugin` works for this architecture and how fast it is; the real shape of `prompt_logprobs` with `flat_logprobs`; the scoring speed on your PC; the WSLc `cp`/`exec` syntax; whether the AWQ teacher is "close" to the NF4 one on your data; how much of the start-up is download, weight load or graph capture (the check's `load_phases`).

### Update: the real `wslc cp` / `exec` syntax and what the last report showed

From the owner's report (wslc 3.0.5): `wslc cp [-a] [-L] [-q] <source> <target>` (source: local path, `CONTAINER:PATH` or `-`; target: local path or `CONTAINER:PATH`) and `wslc exec [-d] [-e KEY=VAL] [--env-file] [-i] [-t] [-u user] [-w dir] <container-id> <command> [<arguments>...]`: the defaults are `wslc cp {src} {name}:{dst}`, `wslc cp {name}:{src} {dst}`, `wslc exec {name} {args}` and (detached) `wslc exec -d {name} {args}` (editable; the combination is untested). `wslc list -a --format json` printed nothing when no container existed, so its field names are still unknown: the self-test saves a sample right after its own container starts and in the failure path, and the running check accepts several shapes (a name found in the output with no stop word counts as running). Captured console text is tidied (CRLF, blank-line runs) and a failed run still prints the criteria as "not reached".


### The identity rule also holds for checks, trace generation and Auto-cut (one function)

The same decision (`vllmquant.select_original`, used by the cache runner, `thinkcheck_vllm`, trace generation and the self-test's "original" runs; the program's `vllm::teacher_route` / `served_text` show it) applies wherever vLLM stands in for the owner's ORIGINAL (a thinking check of the original, trace generation by the original, the original's check inside Auto-cut): if the original fits the card in 16 bits it is served from its own folder; if not, a pre-quantized checkpoint is used ONLY when the original's repo id is in the confirmed-pairs table (default: `Qwen/Qwen3.8-27B` -> the configured AWQ, nothing else) or you confirmed that copy for THIS original; otherwise it is served from its own folder quantized to 4 bits while loading (bitsandbytes, **unverified**), and if that does not fit or the route is refused (`prequant` without a copy), the vLLM check refuses with a plain message and the standard engine does the check (result key `fallback`, standard result file, byte-identical keys). The thinking gates compare each cut with the ORIGINAL's numbers, so checking the base model instead would set the wrong yardstick; trace generation would write in the wrong model's voice. The result and cache key of a vLLM check of an original carry `quant` (`bnb-nf4` or `prequant:<repo>`) and `teacher_origin`; other checks have no such key. The preflight and the check card say which model vLLM loads ("original: <id> (4-bit on the fly)" or "confirmed copy <repo>"). The self-test is a **generic engine test on the configured checkpoint**: its report says it does NOT test your own original.


### Are the self-test's answers "short"? (corrected rule)

A fixed limit (median under 300 tokens) was wrong: a 27 B original answers the suite with a median of about 100-250 tokens (your own saved check: 121 tokens, closed_rate 0.97). The report now judges the answers against **your saved standard-engine check of the same suite** when one is given (`compare.hf` / `compare.llama`): a warning only when the vLLM median is below half of its median, when the thinking rate is low (< 0.2), or when no answer has a `<think>` block (only then does it say the model did not think). Without a saved check it prints a plain note ("median around 100-250 tokens is typical for a 27 B original; compare with your standard check"), not a warning. The report always prints think_rate, closed_rate, how many answers have a `<think>` block and the first 300 characters of two sample answers. Only a warning makes the program ignore the Quick suite's wall time for check estimates; the estimates keep using the long-answer speed.

### The report, polished (4th run)

The `wslc list -a --format json` sample, the `wslc list -a` table and `wslc inspect <name>` are taken WHILE the container runs (right after `/health` answers, right before the stop, and in the failure path before the removal); an empty JSON is said to be empty. The kernel / backend / quantization lines come first in the start-up section, read from up to 800 log lines (`logs -n 800`, size-limited), then the cache and memory lines; the KV cache size gets a plain note ("only about N answers of 3.3k tokens fit at once; the rest wait"). The start-up is split into "container + model load" and "engine init (profile, create kv cache, warmup model)" when the log says so. One short and one long thinking answer are shown with the start and the end of their `<think>` block. A comparison with the saved numbers of ANOTHER model is marked "not like-for-like" and counts neither as a pass nor as a failure. The wslc hint lists what your runs verified (run with --gpus / --shm-size / -p / -v, stop -t, remove -f, pull, the published port) and what is still untested (cp, exec, the JSON field names, the flags of logs).


### The optional 8-bit KV cache (experimental, off)

`kv_cache_dtype` ("auto" default, "fp8") adds `--kv-cache-dtype fp8` to every engine kind that starts vLLM (docker, docker_wsl, wslc, wsl; for `url` it is only recorded: the server is yours). It changes the numbers a tiny bit and gives **fewer extra cached tokens than the arithmetic suggests on this hybrid model**: measured on a 5090 with Qwen3.8-27B AWQ, 71,141 tokens with auto and 85,196 with fp8 (about 1.2 times; 7.62 GiB, "Extended KV cache to 156 blocks": the attention block size of 1600 tokens is padded to the mamba page size, which the DeltaNet state dominates), and no speed gain on long answers (564.2 against 547.6 tokens per second); the Quick suite rates were 1.0/1.0/1.0. A plain transformer would gain more (not measured). Qwen3.8 is a hybrid: only its full-attention layers have a KV cache; the DeltaNet state is unchanged. **Untested on a real PC until you run the self-test with the fp8 pass.**

- **Thinking checks and trace generation** may use it. The result says "kv cache fp8" (`engine.kv_cache`), and the check's cache key has `kv_cache: "fp8"` so it never shares a result with an exact check (no key otherwise).
- **The teacher's answers** keep the exact cache unless you also tick the second confirmation (`kv_cache_dtype_teacher`); a cache made with fp8 carries `kv_cache: "fp8"` in its identity, in `cache_matches`, `store_extends`, the store id and the program's `rows_key`, so it is never mixed with exact ones. Auto-cut never uses it for the teacher.
- **Self-test, optional second pass** ("also test the 8-bit KV cache"): restarts the engine with fp8 and reports for both settings the KV cache size in tokens, the maximum concurrency, the speed on the same long-answer test, the Quick suite's think_rate / closed_rate / accuracy, the attention backend the log names, and whether the log refuses fp8; a start that fails (or a refusal in the log) is a plain message, the setting stays auto.
- **Cost on the teacher's answers**: `vllm_teacher_check` takes `kv_cache_dtype: "fp8"` and reports the mean KL and the top-1 agreement against the exact reference (the Heal card button "Check with the 8-bit KV cache").
- **llama.cpp**: `llama_cache_type` ("f16" default, "q8_0") adds `-ctk q8_0 -ctv q8_0` and flash attention (`-fa on`; the spelling is unverified, `flash_attn_args` replaces it) for the GGUF thinking check; the result records `llama_cache_type` and the key separates it. The compare-quants measurement is not changed.
- **Auto-cut**: one switch in the vLLM section, for the thinking checks only; the plan warns and the time note says more answers fit at once (not counted in the time).


### Update: the fp8 pass compares what it says it compares (5th report)

The first self-test engine of the pass is now started with `--kv-cache-dtype auto` explicitly (the baseline), whatever the setting says, and the second with `fp8`; each section of the report says the dtype that was passed and whether the log confirms an 8-bit cache ("Using fp8 data type to store kv cache" or `kv_cache_dtype=torch.float8...` in FlashInfer's line), and no comparison is printed when the "auto" run's log says fp8. The backends come from the real lines: "Using <X> attention backend out of potential backends: [...]" (text layers), the decode backend and KV dtype of "FlashInfer resolved query dtypes", "Using FlashInfer GDN prefill kernel", "Using MarlinLinearKernel"; the vision encoder's attention line is kept apart. The second engine's `wslc list` / `inspect` sample is taken after its `/health` answers and with its own name ("`wslc list` is empty while the container runs" is printed as a finding), its commands are printed, its kernel/cache log lines are printed, and a final `list -a` removes any `ndforge-vllm-*` container left behind.

### Update: verified wslc listing and the fp8 comparison on the owner's PC

**wslc.** The runs verified `list -a --format json` (fields `Command, CreatedAt, HealthStatus, ID, Image, Labels, LocalVolumes, Mounts, Names, Networks, Platform, Ports, RunningFor, Size, State, Status`; one JSON object per container, and a single object, not an array, when there is one container), `list -a` (table), `inspect <name>` (an array with `Name`, `State.Running`, `State.Status`, `HostConfig`, `Ports` ...) and `logs -n N`. Still untested: `cp`, `exec`.
Everything that reads the listing (`vllmengine.parse_list`, `wslc_running`, `list_names`, the clean-up of left-over containers) accepts an array, a single object and one object per line, finds the container by `Names` (a string or a list, a leading `/` dropped) and reads `State`; a table is still understood.
The block "`wslc list -a --format json`" at the end of the report is taken after the engines were removed: empty is expected.

**fp8 comparison on this PC (RTX 5090, 27B, Quick suite).** The two engines differ in the attention backend as well: vLLM uses FlashAttention-2 for `auto` and switches to FlashInfer for fp8 (FA2 has no fp8 KV cache on this card). So the comparison is cache type and backend together, and the report says so whenever the text-layer backend differs ("Not only the cache type changed: the attention backend changed from X to Y").

| engine | attention backend | KV cache | tokens per second (three runs) |
|---|---|---|---|
| auto | FLASH_ATTN, 832-token attention blocks | 71,141 tokens | 520 to 564 |
| fp8 | FLASHINFER (xqa decode), 1600-token blocks | 85,196 tokens (1.20 times) | 525 to 548 |

The run-to-run spread is about 5 %, so fp8 gives more room (1.2 times the tokens) and **no speed gain**. The report's kernel / backend / cache lines no longer contain the CUDA-graph progress bars, so the `GPU KV cache size` and `init engine ... took` lines of each engine are never cut off.

## How files get into the container (teacher cache) and "Test the container copy"
`vllmcache.Container` finds the way at start: (1) a host work folder bind-mounted at `/work` (`-v <folder>:/work`, tried as written, with forward slashes and as `/mnt/c/...`; no copy command at all), (2) the `cp_in` / `cp_out` templates in four forms (file destination, directory destination `name:/work/`, `touch` first, forward-slash source), (3) `exec -i name sh -c 'cat > /work/f' < file` and `exec name cat /work/f > file`. Each probe moves 1 KB both ways. A failed command is reported with its exact command line, stderr and a look inside (`ls -la /work`, mounts, `wslc cp --help`), in the job log and in the error. The verbatim `\\?\` prefix of a Windows path is removed before it reaches the engine. The same probe is the worker job `vllm_container_probe` (Heal card button "Test the container copy"), and runs first when vLLM is required. What the real `wslc cp` accepts is only proven by the owner's run of that button.

## Which weights vLLM loads and whether they fit (`vllmquant.pick`)
* **The fit is a sum, not a fixed reserve.** weights + overhead (1.5 GB, measured: activation, CUDA graphs, transient) + a minimum cache (2.5 GB, about 21 thousand tokens; one 8,192-token sequence needs about 1 GB; the cache costs about 0.118 GB per 1000 tokens) must be within the budget. The budget is the configured share of the card, lowered to the REAL free memory minus 0.6 GB when it is known (the worker asks `nvidia-smi`; the job may pass `gpu_free_gb`), and raised only when needed up to that free memory (never above 0.92 of the card). The reason text shows the arithmetic ("weights 22.3 + overhead 1.5 + minimum cache 2.5 = 26.3 GB; budget 24.0 GB (free 25 GB minus 0.6)"); when it fits it says how many answers of about 3.3 thousand tokens the left-over cache holds and `max-num-seqs` is set from it, so a check runs in waves instead of being refused. Nothing is raised or lowered silently: the share used is in the result (`pick.gpu_util`).
* **8-bit and 4-bit sizes come from the safetensors headers** of the model folder (`route_weights_gb`): the embedding, the output layer and the vision/audio tensors stay 16-bit, the transformer body is 1 byte in 8-bit and about 0.53 byte in 4-bit; when the headers cannot be read the old shares (0.56 and 1/3.6) are used.
* **Your own folders (cut, healed, merged, a finetune) that fit neither in 16 bits nor in 8 bits use the in-flight 4-bit route** (`bnb-nf4`, the one the original gets; UNVERIFIED for that model). A Hub id that is not the original keeps the old 8-bit rule. A stand-in checkpoint is never used for them, and the identity rule for originals is unchanged.
* **Route parity.** The check job may carry `engine.route_hint` (the route the original of the same run was served with; Auto-cut sets it from the original's result). When it fits, that route is used for the cut and the healed model, so the three are quantized the same way; when it cannot be matched the reason, the result (`engine.pick.like_for_like: false`) and the Auto-cut report say "different quantization: not like-for-like". The route is part of the result's cache key (`quant`), so results of different routes never mix, and the report's vLLM table shows "engine vllm, route bnb-nf4".

## Failures keep their root cause; the card's memory is checked first (teacher cache, thinking check, self-test)
* **Evidence before removal.** When the script in the container or the engine fails, the worker reads the output it kept (every line the script printed, up to 800) and the container's log BEFORE the container is removed, picks out the lines that name the cause (`vllmengine.root_cause`: Error, Traceback, "Free memory", out of memory, bitsandbytes, plugin, quantization, CUDA, "Engine core" ...), writes them to the job log ("Root cause lines ...") and puts the last ones into the error text ("Root cause: ... Last lines: ..."), as the export failure does. A script that printed nothing says so. The self-test report has the same lines (`root_cause`).
* **Free memory, in numbers, before every engine start**: "GPU free before the engine start: 29.8 GB of 31.8 GB; the engine takes 28.0 GB (0.88 of the card)" (the existing rule lowers the share to (free - 0.6)/total, floor 0.70, and refuses with a plain message below it). For the in-flight 4-bit route of the teacher cache the fit (4-bit weights from the safetensors headers + overhead + minimum cache against the free memory) is checked first and refuses with the arithmetic before the rows are staged. The teacher check releases the 4-bit original completely (`reshapejob.release_gpu`: collection, synchronize, cache, IPC handles; it logs what this process still holds) before the container starts. Not done: running the Hugging Face part in a child process that exits (a CUDA context of about half a GB stays until the job ends).
* **Test the in-flight 4-bit route alone**: Settings > vLLM, "Test the in-flight 4-bit route on my original" (the self-test with `in_flight: true` on the model folder above: no Hugging Face process, `--quantization bitsandbytes` forced, the report says whether it worked, the flags and, when it failed, the root-cause lines).
* **Verified on the owner's PC (job log of the vLLM teacher check):** with kind `wslc` the host work folder mounted at `/work` (`wslc run -v C:\path:/work`) works: the container was ready after 3.9 s and files went in and out through it with no copy command; the bitsandbytes plugin install took 8 s. `wslc cp` is still unverified. The scoring then failed with "Engine core initialization failed" and the cause was lost; this section is the fix for that.

## The teacher cache's engine start: max_num_seqs and the first real root cause
The owner's log (captured by the root-cause feature) showed why the first in-flight scoring run died: `ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (171). Each decode sequence requires one Mamba cache block, so CUDA graph capture cannot proceed. Please lower max_num_seqs to at most 171 or increase gpu_memory_utilization.` Memory was fine (0.2 GB held after the release, 29.7 GB free). The bug was ours: the in-container script built `LLM(...)` without `max_num_seqs`, so vLLM used its default of 256 (only the server path passed `--max-num-seqs 40`). What is recorded as observed: **the in-flight 4-bit route loaded the 55 GB original far enough to reach the KV-cache initialisation**; nothing is claimed beyond that until the next scoring run.
* `vllm_cache.py` now passes `max_num_seqs` explicitly (`--max-num-seqs`, default 32; 0 = vLLM's own default). The host caps it from the cache that is left (`vllmquant.seq_cap`: the budget minus the 4-bit weights and the overhead, divided by about 0.118 GB per 1000 tokens of a row) and logs "Rows scored at once: N (...)" before the start; a hybrid Mamba/attention model also has a block limit that only the engine knows, so the script retries ONCE on that exact error with `min(the number vLLM names, half of what failed)`, says so in the log ("vLLM said at most N ... trying again with max_num_seqs=M") and in the result's notes. A different error is never retried; a second failure says "vLLM needs a smaller max_num_seqs; the program already retried once".
* `vllmengine.ENGINE_HINTS` is a small table of plain-language hints for known startup errors (Mamba cache blocks, not enough free memory, max_model_len against the KV cache, unknown quantization / the bitsandbytes plugin, CUDA out of memory). The hints appear under the root-cause lines ("What it probably means: ...", also in the job log as "Known cause: ...") together with what the program already does about it.

## Measured on the owner's PC: the vLLM teacher check with the in-flight 4-bit route (RTX 5090)
vLLM 0.34, `kind` wslc, the in-flight bitsandbytes route on the 27.8 B original (55 GB in 16 bits), two successful `vllm_teacher_check` runs:
* **Scoring:** about **2,950 tokens/s** on 100 rows (17,644 tokens in 6.0 s). At scale this is unmeasured (the run is short and the numbers include warm-up effects).
* **Engine start 132 to 150 s:** import 13 s, model load 58 to 76 s ("Model loading took 17.8 GiB"), engine init 42 s, the bnb plugin install 9 s, container 0.8 s. KV cache 94,392 tokens. 15 rows scored at once (`max_num_seqs`).
* **Verdict "same"** (top-1 0.982, Jaccard 0.976, mean KL 0.00086, tail_diff_mean -0.028), **with the 8-bit KV cache on BOTH runs**: the first run was meant as "auto", but the owner's engine settings (`kv_cache_dtype` fp8 and `kv_cache_dtype_teacher`) made the engine use fp8 (the log said `'kv_cache_dtype': 'fp8'` and "Using fp8 data type to store kv cache"), and the result still said `"kv_cache_dtype": "auto"`. So nothing was measured against an exact cache yet.
* **Fixed:** the job's `kv_cache_dtype` now overrides the engine settings in both directions (`auto` turns both switches off and the script is told `--kv-cache-dtype auto` explicitly; `fp8` only when asked). The result records the type CONFIRMED from the engine's own log (`kv_cache_confirmed`: requested, seen, the evidence lines, agrees), the verdict text says which cache it measured, and a disagreement between the log and the request makes the result `invalid` (the verdict is "invalid", not "same"). `compare_kv: true` (Heal card: "Check auto and 8-bit cache") makes the standard teacher's reference once and scores the same rows twice with vLLM, exact then 8-bit, and prints both metric sets and the difference. The systematic tail difference (about -0.028 at every position range) is said plainly in the report: the vLLM teacher puts about 2.8 % less probability outside its top 32 than the standard teacher; the heal's tail term is affected a little; the cause is not known.

## The image that loads Inkling (`inkling_image`, 2026-12-01)

**Setting.** `settings.vllm.inkling_image` (empty by default). Empty means "the pinned image for everything" (`image`, default `vllm/vllm-openai:v0.34.0`, which every other model keeps). When it is set, the Inkling teacher uses it instead (`vllm::settings_for(settings, origin)`; only an id or family with "inkling" in it). The worker is not changed: it receives the image in the same `engine.image` key as always, and no worker job, event or error code was added.

**The action** ("Use the vLLM image that loads Inkling", in the Slim page's software list next to the vLLM line and in Settings, vLLM engine card): the image is `vllm/vllm-openai:nightly`, or `vllm/vllm-openai:<tag>` for the newest stable vLLM release at or above `MIN_VLLM` (0.35.0) when "Check for newer releases" has seen one (vLLM 0.34.0, 16 Nov 2026, is the latest stable one known and its notes do not mention Inkling, so today this is the nightly image). It is pulled with the engine kind's own command: `docker pull <image>` (kind `docker`), `wsl.exe [-d distro] -- docker pull <image>` (`docker_wsl`), the `pull` template of the WSLc commands (`wslc pull -q {image}` by default, editable; kind `wslc`). Kinds `wsl` (vLLM in a WSL folder) and `url` (a server that runs) have no image to pull and say so.

Rules (command `vllm_image_start(confirm, image)`, `vllm_image_back(confirm)`, plan `vllm_image_plan`): `confirm` and `image` (the one the plan showed) are required camelCase arguments (Tauri 2 ignores unknown keys; `ui/smoke/invoke_keys.test.mjs` checks them); refused while a job, a queue run, a waiting queue or an Auto run is active; about 30 GB free on the drive of the program's data are required before the pull (a disk that cannot be read does not stop it); progress is `env-event` tagged `task: "vllm_image"` (steps, log lines of the pull, the share of finished layers), Cancel is `env_cancel`; the previous value is written to `vllm_image_update.json` in the program's data folder; the setting is written only after the pull succeeded, so a missing Docker, a failed pull, a cancel or a full disk change nothing and say so in plain words. **Go back** clears `inkling_image` (nothing is pulled; the downloaded image stays in Docker, `docker image rm` frees the space).

**Honest limit (shown on the buttons, in the dialog and in the result).** This is groundwork. The worker's Inkling teacher route is refused on purpose: the program's vLLM route quantizes a 16-bit original to 4 bit while loading (`vllmquant.py`), which does not fit the packed Inkling checkpoint (`reshape::runs::vllm_teacher_gate` returns "vLLM for the original's answers is not built for Inkling-2-Mini yet", a fallback with a note). **Healing still uses the slower in-process teacher until a vLLM route for the packed Inkling is verified.** No serving route for the packed checkpoint was built, because it cannot be tested without the real model and engine. Not verified: a real `docker pull`, and whether the nightly image loads the model on the owner's PC.

**Release watch** (`release_watch_check(auto)`): `GET /repos/ollama/ollama/releases/latest` and `/repos/vllm-project/vllm/releases/latest` on the public GitHub API through the updater's network code (`update::net`); saved in `release_watch.json` (6-hour cache for the button, one own look per 24 hours; a failure never replaces the saved answer).

