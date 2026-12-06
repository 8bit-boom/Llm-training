"""The "Slim or grow a model" jobs.

    reshape_inspect   {"job": "reshape_inspect", "source": {"repo": "<hub id or folder>"}}  -> what the model is made of (no weights are read or downloaded)
    reshape           cut whole blocks of layers out of a model (prune) or copy a span of layers in (grow), writing a new model folder

Layers are moved as raw bytes between safetensors files (safetensors_io), so neither job needs a GPU or even torch, except for measuring which
layers to cut (prune without an explicit layer list)."""
import datetime
import json
import re
import shutil
import time
from pathlib import Path

from . import fsutil, generaltext, moe_layout, protocol, reshape, reshape_width, safetensors_io, slice_io, speed, vision
from .families import family, tokenizer_dir
from .reshape import ReshapeError

# copied byte for byte from the source folder when present (the weights and the index are written, never copied)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "added_tokens.json", "tokenizer.model",
                   "chat_template.jinja", "chat_template.json", "generation_config.json")
SIDE_FILES = tuple(dict.fromkeys(TOKENIZER_FILES + vision.PROCESSOR_FILES))
SIDE_DIRS = ("tokenizer-compat",)       # Qwen4 keeps a standard fast tokenizer here (its root tokenizer needs remote code); copied with its files, or the cut model loses it
DOWNLOAD_PATTERNS = ["*.safetensors", "*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken", "README*", "LICENSE*"]


# ---------------------------------------------------------------------------------------------------------------- sources

def _hub_config(repo: str) -> dict:
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(repo, "config.json")).read_text(encoding="utf-8"))


def _hub_tensors(repo: str) -> dict:
    """{name: (dtype, shape)} from the headers on the Hub (nothing is downloaded)."""
    from huggingface_hub import HfApi
    return safetensors_io.tensors_from_hub_metadata(HfApi().get_safetensors_metadata(repo))


QWEN4_CUT_NOT_YET = ("Cutting Qwen4-35B-A3B is not available in this version of the program yet: the model can be looked at (inspect), but removing experts is added with the measuring "
                     "step. Cutting whole layers, thinning the layers, the n-gram table and growing are not available for it yet either.")


def check_period(cfg: dict, types: list) -> int:
    """The pattern period, and for Qwen3.5 a check that it is the model's own full_attention_interval (so the interval rule stays true after a cut)."""
    period = reshape.pattern_period(types)
    interval = reshape.text_config(cfg).get("full_attention_interval")
    if reshape.model_type(cfg).startswith("qwen3_5") and isinstance(interval, int) and interval > 0 and period != interval:
        raise ReshapeError(f"The layer types of this model do not follow its attention interval ({interval}); it cannot be reshaped safely.")
    return period


# ------------------------------------------------------------------------------------------------------------------ inspect

def _empty(mt: str, why: str, layers: int = 0, local: bool = False) -> dict:
    return {"model_type": mt, "supported": False, "why": why, "layers": layers, "layer_types": [], "period": 1, "blocks": 0, "layer_params": [],
            "embed_params": 0, "lm_head_params": 0, "vision_params": 0, "mtp_params": 0, "other_params": 0, "total_params": 0, "bytes_per_param": 2.0,
            "has_vision": False, "tied": False, "source_bytes": 0, "local": local,
            "width_dims": None, "width_supported": False, "width_why": why, "width_choices": None}


def _width_info(cfg: dict, divisor: int) -> dict:
    """What the page needs to offer "thinner layers": the sizes, whether this model allows it, and why not."""
    why = reshape_width.width_supported(cfg)
    if why:
        return {"width_dims": None, "width_supported": False, "width_why": why, "width_choices": None}
    dims = reshape_width.width_dims(cfg)
    return {"width_dims": dims, "width_supported": True, "width_why": None, "width_choices": reshape_width.width_choices(dims, divisor)}


def inspect_model(repo: str, divisor: int = reshape_width.FFN_DIVISOR) -> dict:
    local = Path(repo).is_dir()
    if local:
        f = Path(repo) / "config.json"
        if not f.is_file():
            raise ReshapeError(f"There is no config.json in {repo}.")
        cfg = json.loads(f.read_text(encoding="utf-8"))
    else:
        cfg = _hub_config(repo)
    mt = reshape.model_type(cfg)
    tc = reshape.text_config(cfg)
    n = tc.get("num_hidden_layers")
    n = n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 0
    try:
        reshape.check_supported(cfg)
        if local:
            refs = safetensors_io.list_tensors(repo)
            tensors = {k: (r.dtype, r.shape) for k, r in refs.items()}
            source_bytes = sum(r.nbytes for r in refs.values())
        else:
            tensors = _hub_tensors(repo)
            source_bytes = sum(reshape_numel(s) * safetensors_io.DTYPE_BYTES.get(d, 2) for d, s in tensors.values())
        if moe_layout.is_inkling(cfg):
            return _inspect_inkling(cfg, tensors, n, mt, local, source_bytes, divisor)
        if moe_layout.is_qwen4(cfg):
            return _inspect_qwen4(cfg, tensors, n, mt, local, source_bytes)
        types = reshape.layer_types_of(tc)
        period = check_period(cfg, types)
        groups = reshape.group_params(tensors, n)
    except (ReshapeError, moe_layout.MoeError) as exc:
        return _empty(mt, str(exc), n, local)
    moe = moe_layout.describe_per_expert(cfg, tensors, groups) if moe_layout.arch_of(cfg) and moe_layout.has_moe_config(cfg) else None
    return {**({"moe": moe} if moe else {}), "model_type": mt, "supported": True, "why": None, "layers": n, "layer_types": types, "period": period, "blocks": n // period,
            "layer_params": groups["layers"], "embed_params": groups["embed"], "lm_head_params": groups["lm_head"], "vision_params": groups["vision"],
            "mtp_params": groups["mtp"], "other_params": groups["other"], "total_params": groups["total"], "bytes_per_param": groups["bytes_per_param"],
            "has_vision": groups["vision"] > 0 or cfg.get("vision_config") is not None, "tied": groups["lm_head"] == 0,
            "source_bytes": source_bytes, "local": local, **_width_info(cfg, divisor)}


def _inspect_inkling(cfg: dict, tensors: dict, n: int, mt: str, local: bool, source_bytes: int, divisor: int) -> dict:
    """inspect result of an Inkling-2-Mini folder or repo: the usual keys (layers, blocks, parameters per layer) plus "moe" (moe_layout.describe)"""
    moe_layout.check_inkling_config(cfg)
    types = moe_layout.layer_kinds(cfg)
    period = moe_layout.block_size_of(cfg)
    if reshape.pattern_period(types) not in (period, n):
        raise ReshapeError("The attention pattern of this model does not repeat every attention-residual block.")
    groups = moe_layout.group_params_moe(cfg, tensors, n)
    why = "Thinning the layers' width does not apply to a mixture of experts; remove experts instead."
    return {"model_type": mt, "supported": True, "why": None, "layers": n, "layer_types": types, "period": period, "blocks": n // period,
            "layer_params": groups["layers"], "embed_params": groups["embed"], "lm_head_params": groups["lm_head"], "vision_params": groups["vision"],
            "mtp_params": groups["mtp"], "other_params": groups["other"], "total_params": groups["total"], "bytes_per_param": groups["bytes_per_param"],
            "has_vision": groups["vision"] > 0 or cfg.get("vision_config") is not None, "tied": groups["lm_head"] == 0, "source_bytes": source_bytes, "local": local,
            "width_dims": None, "width_supported": False, "width_why": why, "width_choices": None, "moe": moe_layout.describe(cfg, groups, tensors, source_bytes)}


def _inspect_qwen4(cfg: dict, tensors: dict, n: int, mt: str, local: bool, source_bytes: int) -> dict:
    """inspect result of a Qwen4-35B-A3B folder or repo: the usual keys plus "moe" (moe_layout.describe_qwen4). The hashed n-gram table (20.5 B) is not a layer: it is counted in
    other_params, and moe.ple_params says how much it is."""
    moe_layout.check_qwen4_config(cfg)
    types = moe_layout.qwen4_layer_types(cfg)
    interval = int(reshape.text_config(cfg).get("full_attention_interval") or 4)
    if reshape.pattern_period(types) not in (interval, n):
        raise ReshapeError("The attention pattern of this model does not repeat every full_attention_interval layers.")
    groups = moe_layout.group_params_qwen4(cfg, tensors, n)
    why = "Thinning the layers' width does not apply to a mixture of experts; remove experts instead."
    return {"model_type": mt, "supported": True, "why": None, "layers": n, "layer_types": types, "period": interval, "blocks": n // interval if n % interval == 0 else 0,
            "layer_params": groups["layers"], "embed_params": groups["embed"], "lm_head_params": groups["lm_head"], "vision_params": groups["vision"],
            "mtp_params": groups["mtp"], "other_params": groups["other"] + groups["ple"], "total_params": groups["total"], "bytes_per_param": groups["bytes_per_param"],
            "has_vision": groups["vision"] > 0 or cfg.get("vision_config") is not None, "tied": groups["lm_head"] == 0, "source_bytes": source_bytes, "local": local,
            "width_dims": None, "width_supported": False, "width_why": why, "width_choices": None, "moe": moe_layout.describe_qwen4(cfg, groups, tensors, source_bytes)}


def reshape_numel(shape) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def run_inspect(cfg: dict) -> int:
    protocol.reserve_stdout()
    protocol.progress("inspect", 0.0, "Reading the model's layout")
    out = inspect_model(cfg["source"]["repo"], int(cfg.get("ffn_divisor", reshape_width.FFN_DIVISOR)))
    protocol.progress("inspect", 1.0, "")
    protocol.result(out)
    return 0


def run_measure(cfg: dict) -> int:
    """job reshape_measure: measure a model once (layer distances and width scores in one pass) and keep the result in cfg["out_dir"]; a measurement that
    is already there for the same model, data and sizes is reused unless cfg["force"] is set."""
    protocol.reserve_stdout()
    src_dir = _resolve_source(cfg["source"]["repo"])
    config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    reshape.check_supported(config)
    why = reshape_width.width_supported(config)
    if why:
        raise ReshapeError(why)
    tc = reshape.text_config(config)
    types = reshape.layer_types_of(tc)
    period = check_period(config, types)
    dims = reshape_width.width_dims(config)
    folder = Path(cfg["out_dir"])
    if cfg.get("force") and folder.is_dir():
        shutil.rmtree(folder)
    sc = _scores_for({**cfg, "scores_dir": str(folder)}, src_dir, period, config, dims, types, True, need_ms=True)      # a measurement without the mean squares is made again
    m = sc["meta"]
    stable = None
    try:
        nb = len(types) // period
        n = max(1, nb // 4)
        stable = reshape.halves_agree(m["matrix_h1"], m["matrix_h2"], n, "contiguous", 1, 1)
    except (KeyError, TypeError, ReshapeError):
        pass
    protocol.progress("done", 1.0, "")
    protocol.result({"key": folder.name, "tokens": m.get("tokens"), "load": m.get("load"), "loss": m.get("loss_before"), "stable_depth": stable, "dir": str(folder)})
    return 0


# ------------------------------------------------------------------------------------------------------------------- the job

def _resolve_source(repo: str) -> Path:
    """A local folder as it is, a Hub id downloaded (weights, configs, tokenizer; no GGUF or pictures) into the Hugging Face cache."""
    if Path(repo).is_dir():
        return Path(repo)
    from huggingface_hub import snapshot_download
    protocol.progress("download", 0.0, f"Downloading {repo} (this can take a while)")
    path = Path(snapshot_download(repo, allow_patterns=DOWNLOAD_PATTERNS))
    protocol.progress("download", 1.0, "")
    return path


def _require_torch() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        raise ReshapeError("Measuring the layers needs the training software (Training setup).") from None


def _have_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


# ------------------------------------------------------------------------------------------- measuring (needs torch)

BUILTIN_TEXTS = [
    "The harbour district was quiet until the bells rang; by dawn the smugglers had gone and only the gulls were left to argue over the nets.",
    "A guard captain keeps a ledger of every rumour. Most are false, some are dangerous, and a few are the reason the city still stands.",
    "Q: Who rules the northern marches? A: No single lord does. Three families share the road tolls and distrust each other equally.",
    "Rules: when a character is wounded twice in one scene, the next wound is serious. Healing takes a full night of rest or a skilled healer.",
]


def _dtype():
    import torch
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    return torch.float32


def _ram_bytes() -> int:
    import os
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0


def _choose_load(requested: str, est_bytes: int) -> str:
    """"16bit" | "4bit" | "offload" for the measuring run. auto: 16-bit if the weights fit the free graphics memory (with room for the measuring),
    else 4-bit NF4 if they fit that way, else the weights are spread over the card and the PC's memory."""
    import torch
    if requested in ("16bit", "4bit", "offload"):
        return requested
    if not torch.cuda.is_available():
        return "16bit"
    free = torch.cuda.mem_get_info()[0]
    if est_bytes <= 0.85 * free:
        return "16bit"
    if est_bytes / 3.6 <= 0.85 * free:
        return "4bit"
    return "offload"


def _folder_bytes(folder) -> int:
    try:
        return sum(f.stat().st_size for f in Path(folder).glob("*.safetensors") if f.is_file())
    except OSError:
        return 0


def _load(folder, mode: str, stage: str = "load_model", double_quant: bool = False):
    """The text model of a folder (AutoModelForCausalLM: vision tower and the multi-token head are left out), ready for measuring.
    The time it takes is recorded as `stage` (load_model, load_teacher, load_student) with the load mode and the bytes.
    `double_quant`: the 4-bit load also quantizes its scales (as the student is loaded for training); the default is the plain NF4 the other jobs use."""
    with protocol.timed(stage, load=mode, bytes=_folder_bytes(folder)):
        return _load_model(folder, mode, double_quant) if double_quant else _load_model(folder, mode)


def _is_inkling_folder(folder) -> bool:
    try:
        return json.loads((Path(folder) / "config.json").read_text(encoding="utf-8")).get("model_type") == "inkling2_loop"
    except (OSError, ValueError, AttributeError):
        return False


def _load_model(folder, mode: str, double_quant: bool = False):
    if _is_inkling_folder(folder):
        # a mixture of experts is only ever loaded packed (docs/MOE_GUIDE.md): this is also the in-process teacher of a heal (the load mode does not apply)
        from . import inkling_load
        return inkling_load.load_packed(folder)
    import torch
    from transformers import AutoModelForCausalLM
    kw: dict = {}
    dtype = _dtype()
    if torch.cuda.is_available():
        if mode == "4bit":
            from transformers import BitsAndBytesConfig
            extra = {"bnb_4bit_use_double_quant": True} if double_quant else {}
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, **extra)
            kw["device_map"] = {"": 0}
        elif mode == "offload":
            vram = torch.cuda.mem_get_info()[0] / 2**30
            ram = _ram_bytes() / 2**30
            kw["device_map"] = "auto"
            kw["max_memory"] = {0: f"{max(1, int(vram - 3))}GiB", "cpu": f"{max(4, int(ram - 8))}GiB"}
        else:
            kw["device_map"] = {"": 0}
    try:
        model = AutoModelForCausalLM.from_pretrained(str(folder), dtype=dtype, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(folder), torch_dtype=dtype, **kw)
    model.eval()
    model.config.use_cache = False
    return model


def _free() -> None:
    """Call after `del`-ing the model: collect garbage and give the graphics memory back."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_gpu(what: str = "the model") -> str:
    """Gives ALL the graphics memory of this process back before a container takes the card: garbage collection (twice), a synchronize, the allocator's cache and the shared-memory handles. Logs how much
    this process still holds and how much of the card is free, and returns that sentence (a CUDA context itself, about half a GB, stays until the process ends). Never raises."""
    try:
        import gc
        import torch
        gc.collect()
        if not torch.cuda.is_available():
            return ""
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        free, total = torch.cuda.mem_get_info()
        text = (f"After releasing {what}: this process holds {torch.cuda.memory_reserved() / 1e9:.1f} GB of graphics memory; {free / 1024 ** 3:.1f} GB of {total / 1024 ** 3:.1f} GB of the card are free.")
        protocol.log(text)
        return text
    except Exception as exc:                                    # noqa: BLE001 - a report, never a failure
        protocol.log(f"The graphics memory could not be measured after releasing {what} ({type(exc).__name__}).")
        return ""


def _find_layers(model, n: int):
    """The nn.ModuleList of exactly n decoder layers."""
    import torch
    found = [(name, m) for name, m in model.named_modules()
             if isinstance(m, torch.nn.ModuleList) and len(m) == n and all(type(x).__name__.endswith("DecoderLayer") for x in m)]
    if not found:
        raise ReshapeError("The layers of this model could not be found in the loaded program model, so they cannot be measured.")
    found.sort(key=lambda nm: (not nm[0].endswith("layers"), len(nm[0])))
    return found[0][1]


REASONING_ID = "faunix/Qwen3.8-27B-Distillation-40K"     # the default reasoning text: the teacher's own thinking traces (the app's preset list names the same)
REASONING_SHARE, REASONING_LEN = 0.5, 2048
REASONING_SCAN = 40                                         # rows read per row wanted, at most (a source with few traces ends the scan)


def reasoning_key(calib_cfg: dict):
    """What makes the reasoning part of a calibration another one (None when there is none): the dataset, its config / split / column, the share of the samples
    and the length of a row. Part of the keys of a measurement and of the Try-first answers; the app's Rust code names the same parts in the folder of a
    measurement (crates/ndforge-core/src/reshape/plan.rs `ReasoningCalib::tag`)."""
    r = (calib_cfg or {}).get("reasoning")
    if not isinstance(r, dict):
        return None
    share = float(r.get("share", REASONING_SHARE) or 0)
    if not share > 0:
        return None
    src = r.get("source") or {}
    key = {"id": src.get("id") or (None if src.get("file") else REASONING_ID), "file": src.get("file") or None, "config": src.get("config") or None,
           "split": src.get("split") or None, "column": src.get("column") or None, "share": round(min(share, 0.9), 4), "max_len": int(r.get("max_len", REASONING_LEN)),
           "render": generaltext.RENDER_VERSION}
    return key


def _reasoning_rows(tokenizer, key: dict, fam_name: str, want: int, seed: int) -> list:
    """`want` rows of thinking conversations of the reasoning source, written the way the model thinks (data.render_chat_full) and cut to key["max_len"] tokens
    (the first window only: a later one would have neither the question nor the chat frame). Conversations without a trace are passed over when the model
    family thinks. Raises ReshapeError (plain words) when the source cannot be read or has no traces."""
    from . import data
    fam = family(fam_name)
    src = {k: key[k] for k in ("id", "file", "config", "split", "column") if key.get(k)}
    report: dict = {}
    src.update(seed=seed, report=report, render=lambda msgs: data.render_chat_full(tokenizer, msgs, fam_name)[1])
    inner = data.text_tokenizer(tokenizer)
    rows, scanned = [], 0
    try:
        for text in generaltext.texts(src):
            scanned += 1
            if fam.get("thinks") and "</think>" not in text.replace("<think>\n\n</think>", ""):
                if scanned >= want * REASONING_SCAN:
                    break
                continue
            ids = inner(text, add_special_tokens=False)["input_ids"][: key["max_len"]]
            if len(ids) >= 16:
                rows.append({"input_ids": ids, "completion_mask": [1] * len(ids), "kind": "reasoning"})
            if len(rows) >= want or scanned >= want * REASONING_SCAN:
                break
    except Exception as exc:        # noqa: BLE001 - offline, gated, wrong id: one plain sentence, the measurement does not go on with other text
        note, _ = generaltext.failure_note(exc, src, "read for measuring", "Choose another reasoning text or switch the reasoning text off.", REASONING_ID)
        raise ReshapeError(note) from None
    if not rows:
        raise ReshapeError(f"The reasoning text ({generaltext.source_name(src)}) has no conversations with a thinking trace in its first {scanned} rows. Choose another dataset.")
    protocol.log(f"Reasoning text for measuring: {len(rows)} conversations with thinking from {generaltext.source_name(src)} (cut to {key['max_len']} tokens).")
    return rows


def _pad_batches(enc: list, bs: int, pad: int) -> list:
    import torch
    batches = []
    for i in range(0, len(enc), bs):
        part = [e["input_ids"] for e in enc[i:i + bs]]
        width = max(len(x) for x in part)
        ids = torch.full((len(part), width), pad, dtype=torch.long)
        mask = torch.zeros((len(part), width), dtype=torch.long)
        for k, x in enumerate(part):
            ids[k, :len(x)] = torch.tensor(x)
            mask[k, :len(x)] = 1
        batches.append({"input_ids": ids, "attention_mask": mask})
    return batches


def _calibration(tokenizer, calib_cfg: dict, fam_name: str, tail: bool = False, head: int = 0, skip_reasoning: int = 0) -> list:
    """Deterministic batches [{"input_ids": LongTensor[b,t], "attention_mask": LongTensor[b,t]}]: half world-book text, half practice conversations
    (whatever the training file has), right-padded. Without a training file a few built-in sentences are used (enough for the exact-copy self-check).
    With calib_cfg["reasoning"] ({"source": {"id" | "file", ...}, "share": 0.5, "max_len": 2048}) that share of the samples are conversations with thinking,
    written the way the model thinks (data.render_chat_full), measured in batches of their own after the project's batches; the others are the project's rows.
    `tail=True` (the refit of the kept neurons): the project's rows come from the END of the shuffled rows, never from the first `head` samples' worth (the rows Try first, the
    measurement and the cut check use), and the reasoning rows skip the first `skip_reasoning` ones the measuring used."""
    import random
    from . import data
    samples = max(2, int(calib_cfg.get("samples", 128)))
    max_len = int(calib_cfg.get("max_len", 512))
    seed = int(calib_cfg.get("seed", 3407))
    rkey = reasoning_key(calib_cfg)
    n_reason = max(1, min(samples - 1, round(samples * rkey["share"]))) if rkey else 0
    samples -= n_reason
    path = calib_cfg.get("train")
    rows = data.read_jsonl(path) if path and Path(path).is_file() else []
    if not rows:
        rows = [{"type": "text", "text": t} for t in BUILTIN_TEXTS] * max(1, samples // len(BUILTIN_TEXTS))
    rng = random.Random(seed)
    texts = [r for r in rows if r.get("type") == "text"]
    chats = [r for r in rows if r.get("type") != "text"]
    rng.shuffle(texts)
    rng.shuffle(chats)
    want_t = min(len(texts), samples // 2)
    want_c = min(len(chats), samples - want_t)
    want_t = min(len(texts), samples - want_c)
    if tail:
        from . import reshape_recon
        pick_t = reshape_recon.tail_rows(len(texts), min(len(texts), head // 2), want_t) or list(range(max(0, len(texts) - want_t), len(texts)))
        pick_c = reshape_recon.tail_rows(len(chats), min(len(chats), head - head // 2), want_c) or list(range(max(0, len(chats) - want_c), len(chats)))
        if len(pick_t) < want_t or len(pick_c) < want_c:
            protocol.log("There are not enough rows of your data that the measuring did not use; the refit gets fewer or overlapping rows.")
        chosen = [texts[i] for i in pick_t] + [chats[i] for i in pick_c]
    else:
        chosen = texts[:want_t] + chats[:want_c]
    enc, _ = data.encode_rows(tokenizer, chosen, fam_name, max_len, seed)
    if not enc:
        raise ReshapeError("Nothing in the training data could be used for measuring. Save a training-data version in Step 2 first.")
    inner = data.text_tokenizer(tokenizer)
    pad = inner.pad_token_id if inner.pad_token_id is not None else (inner.eos_token_id or 0)
    bs = max(1, min(int(calib_cfg.get("batch", 4)), len(enc) // 2))
    batches = _pad_batches(enc, bs, pad)
    if rkey:
        reasoning = _reasoning_rows(tokenizer, rkey, fam_name, n_reason + skip_reasoning, seed)[skip_reasoning:] if skip_reasoning else _reasoning_rows(tokenizer, rkey, fam_name, n_reason, seed)
        rbs = max(1, min(bs, bs * max_len // max(1, rkey["max_len"])))        # long rows go in smaller batches: about as many tokens per batch as the project's
        batches += _pad_batches(reasoning, rbs, pad)
    return batches


def _split_single(batches: list) -> list:
    return [{"input_ids": b["input_ids"][i:i + 1], "attention_mask": b["attention_mask"][i:i + 1]} for b in batches for i in range(len(b["input_ids"]))]


def _token_losses(logits, ids, mask):
    """(sum of next-token cross-entropy, number of tokens) over the real (non-padding) positions of a batch."""
    import torch.nn.functional as F
    total, count = 0.0, 0
    ids, mask = ids.to(logits.device), mask.to(logits.device)
    for i in range(ids.shape[0]):
        n = int(mask[i].sum())
        if n < 2:
            continue
        total += float(F.cross_entropy(logits[i, :n - 1].float(), ids[i, 1:n], reduction="sum"))
        count += n - 1
    return total, count


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def _measure(model, layers, period: int, batches: list, mode: str, on_batch=None):
    """One forward pass per batch with hooks on the block boundaries. Returns (D, D_half1, D_half2, mean loss, tokens).
    on_batch(index, input_ids, attention_mask), when given, is called before each forward pass (the width measuring uses it to learn the batch)."""
    import math
    import torch
    import torch.nn.functional as F
    nb = len(layers) // period
    dev = next(model.parameters()).device
    store = torch.device("cpu") if mode == "offload" else None
    held: dict = {}

    def pre(k):
        def hook(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            h = h.detach().float()
            held[k] = h.to(store) if store else h
        return hook

    def post(module, args, output):
        h = (output[0] if isinstance(output, tuple) else output).detach().float()
        held[nb] = h.to(store) if store else h

    handles = [layers[k * period].register_forward_pre_hook(pre(k), with_kwargs=True) for k in range(nb)]
    handles.append(layers[-1].register_forward_hook(post))
    size = nb + 1
    acc = [([[0.0] * size for _ in range(size)], [[0] * size for _ in range(size)]) for _ in range(3)]       # all, half 1, half 2
    loss_sum, loss_n, tokens = 0.0, 0, 0
    try:
        with torch.no_grad():
            for bi, b in enumerate(batches):
                held.clear()
                ids, mask = b["input_ids"].to(dev), b["attention_mask"].to(dev)
                if on_batch:
                    on_batch(bi, ids, mask)
                out = model(input_ids=ids, attention_mask=mask, use_cache=False)
                ls, ln = _token_losses(out.logits, ids, mask)
                loss_sum += ls
                loss_n += ln
                del out
                m = mask.to(held[0].device).float()
                tokens += int(m.sum())
                targets = (acc[0], acc[1 + bi % 2])
                for a in range(size):
                    for c in range(a + 1, size):
                        cos = F.cosine_similarity(held[a], held[c], dim=-1).clamp(-1.0, 1.0)
                        ang = torch.arccos(cos) / math.pi
                        s = float((ang * m).sum())
                        n = int(m.sum())
                        for sums, counts in targets:
                            sums[a][c] += s
                            counts[a][c] += n
                held.clear()
                protocol.progress("score", (bi + 1) / len(batches), f"Measuring the layers: {bi + 1} of {len(batches)} batches")
    finally:
        for h in handles:
            h.remove()
    all_, h1, h2 = (reshape.finalize_distance(*a) for a in acc)
    if not any(any(r) for r in acc[2][1]):          # only one batch: both halves are the same measurement
        h2 = h1
    return all_, h1, h2, (loss_sum / loss_n if loss_n else None), tokens


def _score(src_dir: Path, cfg: dict, period: int):
    """(D, D_half1, D_half2, loss_before, info) for the source model: D[a][b] = mean angular distance between the hidden states at block boundaries a and b
    over the calibration tokens. info = {"load", "tokens"}."""
    from transformers import AutoTokenizer
    config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = int(reshape.text_config(config)["num_hidden_layers"])
    est = sum(r.nbytes for r in safetensors_io.list_tensors(src_dir).values())
    mode = _choose_load(cfg.get("load", "auto"), est)
    protocol.progress("calibrate", 0.0, "Preparing the measuring text")
    tok = AutoTokenizer.from_pretrained(tokenizer_dir(str(src_dir)))
    with protocol.timed("calibrate"):
        batches = _calibration(tok, cfg.get("calibration") or {}, (cfg.get("source") or {}).get("family", "generic"))
    protocol.log(f"Measuring on {len(batches)} batches ({sum(int(b['attention_mask'].sum()) for b in batches):,} tokens), model loaded as {mode}.")
    protocol.progress("calibrate", 1.0, "")
    protocol.progress("score", 0.0, f"Loading the model ({mode})")
    model = _load(src_dir, mode)
    speed.report_kernels(model)
    layers = _find_layers(model, n_layers)
    t_score = time.monotonic()
    try:
        try:
            D, D1, D2, loss, tokens = _measure(model, layers, period, batches, mode)
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
            protocol.log("Out of memory; trying again with one text at a time.")
            _free()
            D, D1, D2, loss, tokens = _measure(model, layers, period, _split_single(batches), mode)
    except RuntimeError as exc:
        if _is_oom(exc):
            raise ReshapeError("The graphics card ran out of memory while measuring the layers. Choose 4-bit measuring (Expert mode) or fewer samples.") from None
        raise
    finally:
        del layers
        del model
        _free()
    protocol.timing("score", time.monotonic() - t_score, tokens=tokens, load=mode)
    return D, D1, D2, loss, {"load": mode, "tokens": tokens}


# ---------------------------------------------------------------------------------------------- width scores (the cache)

SCORES_FORMAT = 1
SCORE_ARRAYS = ("mlp", "attn", "gdn")


def _read_scores(scores_dir, cfg: dict, n_layers: int, dims: dict, types: list, weights: str | None = None, need_ms: bool = False):
    """The measurement cached in `scores_dir` (scores.json + scores.npz), or None when there is none or it does not belong to this model and data.
    Returns {"meta": scores.json, "mlp"/"attn"/"gdn": float32 arrays [layers, structures], and the same with "_h1" / "_h2" for the two halves}.
    A measurement made since the mean squares were recorded also has "mlp_ms" (+ "_h1", "_h2"), the mean square of every neuron's activation, and `"mean_square": true` in its
    scores.json; with `need_ms` one without them is None (the caller measures again)."""
    if not scores_dir:
        return None
    folder = Path(scores_dir)
    jf, nf = folder / "scores.json", folder / "scores.npz"
    if not (jf.is_file() and nf.is_file()):
        return None
    try:
        meta = json.loads(jf.read_text(encoding="utf-8"))
        np = slice_io.np()
        with np.load(nf) as z:
            arrays = {k: np.array(z[k], dtype=np.float32) for k in z.files}
    except (OSError, ValueError, KeyError) as exc:
        protocol.log(f"The earlier measurement could not be read ({exc}); measuring again.")
        return None
    cal = cfg.get("calibration") or {}
    if meta.get("format") != SCORES_FORMAT or meta.get("source") != (cfg.get("source") or {}).get("repo"):
        protocol.log("The earlier measurement belongs to another model; measuring again.")
        return None
    if cal.get("version") is not None and meta.get("data_version") not in (None, cal.get("version")):
        protocol.log(f"The earlier measurement used data version v{meta.get('data_version')}; measuring again on v{cal.get('version')}.")
        return None
    if (cal.get("samples") is not None and meta.get("samples") != cal.get("samples")) or (cal.get("max_len") is not None and meta.get("max_len") != cal.get("max_len")):
        protocol.log("The earlier measurement used another number of samples or length; measuring again.")
        return None
    if meta.get("reasoning") != reasoning_key(cal):
        protocol.log("The earlier measurement used another reasoning text; measuring again.")
        return None
    if weights and meta.get("weights") and meta["weights"] != weights:          # a measurement made before the weights were recorded is accepted
        protocol.log("The earlier measurement was made on other weight files of the model; measuring again.")
        return None
    n_full = sum(1 for t in types if t == "full_attention")
    want = {"mlp": (n_layers, dims["intermediate"]), "attn": (n_full, dims["heads"]), "gdn": (n_layers - n_full, dims["lin_v_heads"])}
    for name, shape in want.items():
        for suffix in ("", "_h1", "_h2"):
            a = arrays.get(name + suffix)
            if a is None or tuple(a.shape) != shape:
                protocol.log("The earlier measurement does not fit this model's layers; measuring again.")
                return None
    if need_ms:
        for suffix in ("", "_h1", "_h2"):
            a = arrays.get("mlp_ms" + suffix)
            if not meta.get("mean_square") or a is None or tuple(a.shape) != want["mlp"]:
                protocol.log("The earlier measurement did not record the mean square of the neurons, which ranking them by their output needs; measuring again.")
                return None
    return {"meta": meta, **arrays}


def _depth_from_scores(sc: dict):
    """(D, D_half1, D_half2, loss_before, info) from a cached measurement, or None when it holds no layer distances."""
    m = sc["meta"]
    if not m.get("matrix"):
        return None
    return m["matrix"], m.get("matrix_h1") or m["matrix"], m.get("matrix_h2") or m["matrix"], m.get("loss_before"), {"load": m.get("load"), "tokens": m.get("tokens")}


def _scores_for(cfg: dict, src_dir: Path, period: int, config: dict, dims: dict, types: list, need_depth: bool, need_ms: bool = False):
    """The cached measurement when it covers what is needed (`need_ms`: it also recorded the mean squares of the neurons); otherwise the model is measured (needs torch)."""
    sc = _read_scores(cfg.get("scores_dir"), cfg, int(reshape.text_config(config)["num_hidden_layers"]), dims, types, weights=safetensors_io.weights_manifest(src_dir), need_ms=need_ms)
    if sc is not None and (not need_depth or sc["meta"].get("matrix")):
        protocol.log("Using the earlier measurement of this model on your data.")
        return sc
    _require_torch()
    return _measure_and_save(cfg, src_dir, period, config, dims, types)


def with_output_scores(sc: dict, norms) -> dict:
    """`sc` with the MLP scores (and those of the two halves) replaced by the output-contribution score: the mean square of the neuron's activation times the squared norm of its
    down_proj column. Everything else (the attention heads, the layer distances) is as measured."""
    out = dict(sc)
    for suffix in ("", "_h1", "_h2"):
        out["mlp" + suffix] = reshape_width.output_scores(sc["mlp_ms" + suffix], norms)
    return out


def _keep_sets(sc: dict, src: list, types: list, dims: dict, width: dict, scoring: str = "activation", norms=None):
    """(keep, overlap): per kept old layer the structures that stay, and the mean Jaccard overlap of the choices made from the two halves of the
    measuring text (1.0 = the same choice from either half). With `scoring` "output" the neurons are ranked by `with_output_scores(sc, norms)` instead of the activation."""
    if scoring == "output":
        sc = with_output_scores(sc, norms)
    keep: dict = {"mlp": {}, "heads": {}, "gdn": {}}
    ov: list = []
    ordinal = {"full_attention": [], "linear_attention": []}
    for i, t in enumerate(types):
        ordinal[t if t == "full_attention" else "linear_attention"].append(i)
    row = {i: k for t in ordinal.values() for k, i in enumerate(t)}
    for s in sorted(set(src)):
        k = row[s]
        if width["intermediate"] != dims["intermediate"]:
            keep["mlp"][s] = reshape_width.keep_top([float(x) for x in sc["mlp"][s]], width["intermediate"])
            ov.append(reshape_width.overlap(reshape_width.keep_top([float(x) for x in sc["mlp_h1"][s]], width["intermediate"]),
                                            reshape_width.keep_top([float(x) for x in sc["mlp_h2"][s]], width["intermediate"])))
        if types[s] == "full_attention" and width["heads"] != dims["heads"]:
            g = lambda a: reshape_width.keep_grouped([float(x) for x in a[k]], dims["kv_heads"], width["heads"])  # noqa: E731
            keep["heads"][s] = g(sc["attn"])
            ov.append(reshape_width.overlap(g(sc["attn_h1"]), g(sc["attn_h2"])))
        if types[s] == "linear_attention" and width["lin_v_heads"] != dims["lin_v_heads"]:
            g = lambda a: reshape_width.keep_grouped([float(x) for x in a[k]], dims["lin_k_heads"], width["lin_v_heads"])  # noqa: E731
            keep["gdn"][s] = g(sc["gdn"])
            ov.append(reshape_width.overlap(g(sc["gdn_h1"]), g(sc["gdn_h2"])))
    return keep, (sum(ov) / len(ov) if ov else 1.0)


def _recon_refs(cfg: dict, src_dir: Path, tensors: dict, types: list, dims: dict, width: dict, keep: dict, src: list, chosen: list, scoring: str, period: int, n_layers: int,
                calibration: dict, stop):
    """({old layer: TensorRef of the refitted down_proj}, info) for a cut that refits the kept neurons (job key `reconstruct` {"variant", "alpha"}): the sidecar Try first (or an
    earlier cut) made for exactly this cut, else the refit is made now (needs torch, the model loaded again, and room for the sidecar). Experimental and off by default."""
    from . import reshape_recon as rr
    rc = cfg["reconstruct"]
    variant, alpha = rc.get("variant", "pruned"), float(rc.get("alpha", rr.DEFAULT_ALPHA))
    if variant not in rr.VARIANTS or not 0 < alpha <= 1:
        raise ReshapeError("Refitting the kept neurons: the variant is \"pruned\" or \"original\" and the strength 0 to 1.")
    scores_dir = cfg.get("scores_dir")
    if not scores_dir:
        raise ReshapeError("Refitting the kept neurons needs the folder of the measurement.")
    weights = safetensors_io.weights_manifest(src_dir)
    found = rr.find_sidecar(scores_dir, weights, width["intermediate"], scoring, chosen, variant, alpha)
    made = False
    if found is None:
        _require_torch()
        hidden, k = int(dims["hidden"]), int(width["intermediate"])
        need = int(len(set(src)) * hidden * k * 2 * 1.1)
        Path(scores_dir).mkdir(parents=True, exist_ok=True)
        free = fsutil.free_bytes(Path(scores_dir))
        if free < need:
            raise ReshapeError(f"The refit is saved next to the measurement and needs about {need / 1e9:.1f} GB; {free / 1e9:.1f} GB are free there.")
        from transformers import AutoTokenizer
        est = sum(r.nbytes for r in tensors.values())
        mode = _choose_load(cfg.get("load", "auto"), est)
        fam = (cfg.get("source") or {}).get("family", "generic")
        n_head = int(calibration.get("samples", 256))
        rkey = reasoning_key(calibration)
        used = max(1, min(n_head - 1, round(n_head * rkey["share"]))) if rkey and n_head > 1 else 0
        r_samples, r_len = rr.DEFAULT_SAMPLES, rr.DEFAULT_LEN
        protocol.progress("recon", 0.0, "Preparing the text for the refit")
        batches = _calibration(AutoTokenizer.from_pretrained(tokenizer_dir(str(src_dir))), {**calibration, "samples": r_samples, "max_len": r_len}, fam, tail=True, head=n_head, skip_reasoning=used)
        protocol.progress("recon", 0.0, f"Loading the model ({mode})")
        model = _load(src_dir, mode)
        layers = _find_layers(model, n_layers)
        skip = reshape.blocks_to_layers(list(chosen), period) if chosen else []
        t0 = time.monotonic()
        try:
            out = rr.fit_layers(model, layers, batches, types, skip, {s: keep["mlp"][s] for s in keep["mlp"]}, rr.w0_reader(rr.down_refs(tensors, n_layers)), hidden, alpha, variant, stop, _ram_bytes())
        except rr.Stopped:
            raise ReshapeError("Stopped.") from None
        finally:
            del layers
            del model
            _free()
        secs = round(time.monotonic() - t0, 1)
        protocol.timing("recon", secs, tokens=out["tokens"], layers=len(out["w_k"]), variant=variant)
        rows = rr.rows_key(rkey, r_samples, r_len, n_head, None, calibration.get("seed", 3407))
        tag = rr.recon_tag(weights, width["intermediate"], scoring, chosen, variant, alpha, rows)
        rr.write_sidecar(scores_dir, tag, out["w_k"], {s: keep["mlp"][s] for s in out["w_k"]},
                         {"tag": tag, "variant": variant, "alpha": alpha, "width": width["intermediate"], "scoring": scoring, "skipped": list(chosen), "weights": weights, "rows": rows,
                          "tokens": out["tokens"], "seconds": secs, "summary": out["summary"], "shares": {str(l): v for l, v in out["shares"].items()}})
        found = rr.read_sidecar(scores_dir, tag)
        made = True
    refs, meta = found
    for s in set(src):
        if s not in refs or [int(i) for i in meta["kept"][str(s)]] != [int(i) for i in keep["mlp"][s]]:
            raise ReshapeError(f"The saved refit does not belong to these neurons (layer {s}); delete the folder {Path(scores_dir) / 'recon'} and make it again.")
    summary = meta.get("summary") or {}
    return refs, {"variant": variant, "alpha": alpha, "tag": meta.get("tag"), "made_now": made, "median_removed_share": summary.get("median"), "worst_removed_share": summary.get("worst"),
                  "layers": len(set(src)), "tokens": meta.get("tokens"), "overlap": meta.get("overlap"), "seconds": meta.get("seconds"),
                  "note": "Experimental: the share is what the refit gives back on rows it was not fitted on; the loss gain before healing may not survive healing."}


MTP_REMOVED = "removed (no longer fits)"


def _mtp_keep(tensors: dict, dims: dict, width: dict):
    """What stays in the multi-token head (never run, so chosen by weight size), or None when there is none."""
    if not any(k.startswith("mtp.layers.") for k in tensors):
        return None
    scores = slice_io.weight_norm_scores(tensors, dims)
    keep: dict = {"mlp": {}, "heads": {}}
    for i, e in scores.items():
        if width["intermediate"] != dims["intermediate"]:
            keep["mlp"][i] = reshape_width.keep_top(e["mlp"], width["intermediate"])
        if width["heads"] != dims["heads"]:
            if e["heads"] is None:
                raise ReshapeError("The multi-token head of this model has no plain attention output; its attention heads cannot be thinned.")
            keep["heads"][i] = reshape_width.keep_grouped(e["heads"], dims["kv_heads"], width["heads"])
    return keep


def _width_event(sc: dict, keep: dict, src: list, overlap: float) -> dict:
    """a small summary for the page's chart: the mean MLP score of every layer, and the share of all scores that the kept neurons hold"""
    mean = [float(sum(float(x) for x in row) / max(1, len(row))) for row in sc["mlp"]]
    total = sum(float(x) for s in keep["mlp"] for x in sc["mlp"][s])
    kept = sum(float(sc["mlp"][s][i]) for s, idx in keep["mlp"].items() for i in idx)
    return {"layers": len(mean), "mlp_mean": mean, "kept_share": (kept / total) if total else None, "stable_overlap": overlap}


def _save_kept(path: Path, src: list, keep: dict, mtp_keep) -> None:
    """width_kept.npz: the kept indices of every layer of the new model (int32), so the surgery can be reproduced exactly"""
    np = slice_io.np()
    arrays: dict = {"src": np.array(src, dtype=np.int32)}
    for j, s in enumerate(src):
        for part in ("mlp", "heads", "gdn"):
            if s in keep[part]:
                arrays[f"{part}_{j}"] = np.array(keep[part][s], dtype=np.int32)
    for part, d in (mtp_keep or {}).items():
        for i, v in d.items():
            arrays[f"mtp_{part}_{i}"] = np.array(v, dtype=np.int32)
    np.savez(path, **arrays)


# ----------------------------------------------------------------------------------- measuring the width (needs torch)

def _measure_all(model, layers, period: int, batches: list, mode: str, types: list, dims: dict):
    """One pass over the batches that measures what the layer cut needs (block-boundary distances, as _measure) and what the width cut needs.
    Width importance (NVIDIA Model-Optimizer's aggregation): a hook on the INPUT of each output projection (mlp.down_proj, self_attn.o_proj,
    linear_attn.out_proj) takes |activation|, averages it over the real tokens of every text, squares it, and sums over the texts; the score of a channel is the
    square root of that sum. A head's score is the L2 norm of its channels' scores. Kept for all texts and separately for the two halves (by batch parity).
    The same pass also records `mlp_ms` [L, I] (+ "_h1", "_h2"): the mean over the real tokens of the SQUARED activation of every MLP neuron. That is not the square of the score above
    (which averages |a| per text first), so the output-contribution score needs it on its own: `reshape_width.output_scores(mlp_ms, down-column norms)`.
    Returns ((D, D1, D2, loss, tokens), scores) with scores = {"mlp": [L, I], "attn": [n_full, nh], "gdn": [n_lin, nv], "mlp_ms": [L, I]} (+ "_h1", "_h2") as float32 numpy arrays."""
    import numpy as np
    import torch
    sizes = {"mlp": dims["intermediate"], "attn": dims["heads"] * dims["head_dim"], "gdn": dims["lin_v_heads"] * dims["lin_v_dim"]}
    state = {"mask": None, "batch": 0}
    acc: dict = {}            # (kind, ordinal, part) -> float32 [C], part 0 = all texts, 1 / 2 = the halves
    msq: dict = {}            # (ordinal, part) -> [sum over real tokens of a^2 (float64 [I]), number of real tokens] for the MLP neurons (the output-contribution score)
    ordinals = {"mlp": {}, "attn": {}, "gdn": {}}
    handles = []

    def hook_for(kind, k):
        def hook(module, args):
            x = args[0] if args else None
            if x is None or x.shape[-1] != sizes[kind]:
                raise ReshapeError("The layers of this model do not have the sizes config.json promises, so they cannot be measured.")
            a = x.detach().float().abs()
            if a.dim() == 2:
                a = a[None]
            m = state["mask"].to(a.device).float()
            per = (a * m[..., None]).sum(1) / m.sum(1).clamp(min=1.0)[:, None]
            sq = (per ** 2).sum(0)
            for part in (0, 1 + state["batch"] % 2):
                key = (kind, k, part)
                acc[key] = sq.clone() if key not in acc else acc[key] + sq
            if kind == "mlp":
                sq_tok = ((a * a) * m[..., None]).sum((0, 1)).double()
                n_tok = float(m.sum())
                for part in (0, 1 + state["batch"] % 2):
                    cur = msq.get((k, part))
                    msq[(k, part)] = [sq_tok.clone(), n_tok] if cur is None else [cur[0] + sq_tok, cur[1] + n_tok]
        return hook

    for i, layer in enumerate(layers):
        full = types[i] == "full_attention"
        for kind, mod in (("mlp", getattr(getattr(layer, "mlp", None), "down_proj", None)),
                          ("attn" if full else "gdn", getattr(getattr(layer, "self_attn" if full else "linear_attn", None), "o_proj" if full else "out_proj", None))):
            if mod is None:
                raise ReshapeError(f"Layer {i} has no plain {'MLP' if kind == 'mlp' else 'attention'} output projection, so it cannot be measured.")
            k = i if kind == "mlp" else len(ordinals[kind])
            ordinals[kind][i] = k
            handles.append(mod.register_forward_pre_hook(hook_for(kind, k)))

    def on_batch(bi, ids, mask):
        state["mask"], state["batch"] = mask, bi

    try:
        depth = _measure(model, layers, period, batches, mode, on_batch)
    finally:
        for h in handles:
            h.remove()
    scores: dict = {}
    per_head = {"attn": dims["head_dim"], "gdn": dims["lin_v_dim"]}
    for kind in ("mlp", "attn", "gdn"):
        n = len(ordinals[kind])
        for part, suffix in ((0, ""), (1, "_h1"), (2, "_h2")):
            rows = []
            for k in range(n):
                v = acc.get((kind, k, part))
                if v is None and part == 2:
                    v = acc.get((kind, k, 1))            # a single batch: both halves are the same measurement
                if v is None:
                    raise ReshapeError("Nothing was measured; the measuring text is empty.")
                s = v.sqrt()
                if kind != "mlp":
                    s = s.reshape(-1, per_head[kind]).pow(2).sum(1).sqrt()
                rows.append(s.cpu().numpy().astype(np.float32))
            scores[kind + suffix] = np.stack(rows) if rows else np.zeros((0, 0), dtype=np.float32)
    for part, suffix in ((0, ""), (1, "_h1"), (2, "_h2")):
        rows = []
        for k in range(len(ordinals["mlp"])):
            v = msq.get((k, part)) or (msq.get((k, 1)) if part == 2 else None)
            if v is None:
                raise ReshapeError("Nothing was measured; the measuring text is empty.")
            rows.append((v[0] / max(v[1], 1.0)).cpu().numpy().astype(np.float32))
        scores["mlp_ms" + suffix] = np.stack(rows) if rows else np.zeros((0, 0), dtype=np.float32)
    return depth, scores


def _write_scores(folder: Path, meta: dict, scores: dict) -> None:
    """scores.npz first, scores.json last: a folder with a scores.json is complete"""
    import os
    np = slice_io.np()
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "scores.partial.npz"
    np.savez(tmp, **scores)
    os.replace(tmp, folder / "scores.npz")
    tmp_json = folder / "scores.partial.json"
    tmp_json.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp_json, folder / "scores.json")


DOWN_NORMS_FILE = "down_norms.npz"


def _down_norms(scores_dir, src_dir: Path, n_layers: int, tensors: dict | None = None):
    """float32 [layers, neurons]: the squared column norms of every layer's down_proj, from the weight files (no torch). Kept next to the measurement in `down_norms.npz` with the
    identity of the weight files, so the next job reads 1 file instead of every down_proj again; a file for other weights is made again."""
    np = slice_io.np()
    weights = safetensors_io.weights_manifest(src_dir)
    folder = Path(scores_dir) if scores_dir else None
    f = folder / DOWN_NORMS_FILE if folder else None
    if f is not None and f.is_file():
        try:
            with np.load(f) as z:
                if str(z["weights"]) == weights and z["norms"].shape[0] == n_layers:
                    return np.array(z["norms"], dtype=np.float32)
        except (OSError, ValueError, KeyError):
            pass
    norms = slice_io.down_col_sq_norms(tensors if tensors is not None else safetensors_io.list_tensors(src_dir), n_layers)
    if f is not None:
        import os
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / "down_norms.partial.npz"
        np.savez(tmp, norms=norms, weights=np.array(weights))
        os.replace(tmp, f)
    return norms


def _measure_and_save(cfg: dict, src_dir: Path, period: int, config: dict, dims: dict, types: list) -> dict:
    """Measures the model on the project's training text (needs torch), keeps the result in cfg["scores_dir"] and returns it like _read_scores."""
    from transformers import AutoTokenizer
    calib = cfg.get("calibration") or {}
    train = calib.get("train")
    if not (train and Path(train).is_file()):
        raise ReshapeError("Thinning the layers is measured on your own text. Save a training-data version in Step 2 first.")
    n_layers = int(reshape.text_config(config)["num_hidden_layers"])
    est = sum(r.nbytes for r in safetensors_io.list_tensors(src_dir).values())
    mode = _choose_load(cfg.get("load", "auto"), est)
    protocol.progress("calibrate", 0.0, "Preparing the measuring text")
    tok = AutoTokenizer.from_pretrained(tokenizer_dir(str(src_dir)))
    with protocol.timed("calibrate"):
        batches = _calibration(tok, calib, (cfg.get("source") or {}).get("family", "generic"))
    n_tokens = sum(int(b["attention_mask"].sum()) for b in batches)
    protocol.log(f"Measuring on {len(batches)} batches ({n_tokens:,} tokens), model loaded as {mode}.")
    protocol.progress("calibrate", 1.0, "")
    protocol.progress("score", 0.0, f"Loading the model ({mode})")
    model = _load(src_dir, mode)
    speed.report_kernels(model)
    layers = _find_layers(model, n_layers)
    timer = time.monotonic()
    try:
        try:
            (D, D1, D2, loss, tokens), scores = _measure_all(model, layers, period, batches, mode, types, dims)
        except RuntimeError as exc:
            if not _is_oom(exc):
                raise
            protocol.log("Out of memory; trying again with one text at a time.")
            _free()
            (D, D1, D2, loss, tokens), scores = _measure_all(model, layers, period, _split_single(batches), mode, types, dims)
    except RuntimeError as exc:
        if _is_oom(exc):
            raise ReshapeError("The graphics card ran out of memory while measuring the layers. Choose 4-bit measuring (Expert mode) or fewer samples.") from None
        raise
    finally:
        del layers
        del model
        _free()
    protocol.timing("score", time.monotonic() - timer, tokens=tokens, load=mode)
    meta = {"format": SCORES_FORMAT, "source": (cfg.get("source") or {}).get("repo"), "key": Path(cfg.get("scores_dir") or "").name or None,
            "data_version": calib.get("version"), "samples": calib.get("samples"), "max_len": calib.get("max_len"), "seed": calib.get("seed", 3407), "load": mode,
            "reasoning": reasoning_key(calib), "weights": safetensors_io.weights_manifest(src_dir), "mean_square": True, "tokens": tokens, "period": period, "boundary_distance": [D[k][k + 1] for k in range(len(D) - 1)], "matrix": D, "matrix_h1": D1, "matrix_h2": D2,
            "loss_before": loss, "seconds_per_pass": round(time.monotonic() - timer, 1), "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    if cfg.get("scores_dir"):
        _write_scores(Path(cfg["scores_dir"]), meta, scores)
    protocol.progress("score", 1.0, "")
    return {"meta": meta, **scores}


def _loss(folder, cfg: dict, mode: str):
    """(mean token cross-entropy of the model in `folder` on the calibration batches, load mode, tokens). Same batches as _score for the same cfg."""
    import torch
    from transformers import AutoTokenizer
    est = sum(r.nbytes for r in safetensors_io.list_tensors(folder).values())
    mode = _choose_load(mode, est)
    tok = AutoTokenizer.from_pretrained(tokenizer_dir(str(folder)))
    with protocol.timed("calibrate"):
        batches = _calibration(tok, cfg.get("calibration") or {}, (cfg.get("source") or {}).get("family", "generic"))
    model = _load(folder, mode)
    speed.report_kernels(model)
    try:
        dev = next(model.parameters()).device
        total, count = 0.0, 0
        t_score = time.monotonic()
        with torch.no_grad():
            for b in batches:
                ids, mask = b["input_ids"].to(dev), b["attention_mask"].to(dev)
                ls, ln = _token_losses(model(input_ids=ids, attention_mask=mask, use_cache=False).logits, ids, mask)
                total += ls
                count += ln
        protocol.timing("check", time.monotonic() - t_score, tokens=count, load=mode)
    finally:
        del model
        _free()
    return (total / count if count else None), mode, count


def _licence_front_matter(readme: Path) -> str:
    """The licence lines of a model card's front matter (license, license_name, license_link), or ''."""
    if not readme.is_file():
        return ""
    m = re.match(r"^---\r?\n(.*?)\r?\n---", readme.read_text(encoding="utf-8", errors="replace"), re.S)
    if not m:
        return ""
    return "".join(line + "\n" for line in m.group(1).splitlines() if re.match(r"^license(_name|_link)?\s*:", line))


def _copy_side_files(src_dir: Path, out: Path) -> list:
    copied = []
    names = [f for f in SIDE_FILES if (src_dir / f).is_file()] + sorted(p.name for p in src_dir.glob("LICENSE*") if p.is_file())
    for name in dict.fromkeys(names):
        shutil.copy2(src_dir / name, out / name)
        copied.append(name)
    for d in SIDE_DIRS:
        if (src_dir / d).is_dir():
            for f in sorted(p for p in (src_dir / d).rglob("*") if p.is_file()):
                rel = f.relative_to(src_dir)
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, out / rel)
                copied.append(rel.as_posix())
    return copied


def _ppl(loss):
    import math
    return None if loss is None else round(math.exp(min(loss, 50.0)), 3)


def _check(cfg: dict, mode: str, src_dir: Path, out: Path, zero, loss_before, load_used: str, notes: list):
    """Text-prediction error before and after (needs torch). A grown model that starts as an exact copy must predict exactly like the original: that is
    a self-test of the surgery. Returns (loss_before, loss_after, load mode); loss_after is the string "failed" when the self-test failed."""
    if not cfg.get("check", True) or (mode == "grow" and zero is None):
        return loss_before, None, load_used
    if not _have_torch():
        notes.append("The before/after check was skipped because the training software is not installed.")
        return loss_before, None, load_used
    try:
        protocol.progress("check", 0.0, "Checking the new model on your text")
        if loss_before is None:
            loss_before, load_used, _ = _loss(src_dir, cfg, load_used)
        protocol.progress("check", 0.5, "Checking the new model on your text")
        loss_after, _, _ = _loss(out, cfg, load_used)
        protocol.progress("check", 1.0, "")
    except Exception as exc:       # the model itself is fine; only the measurement failed
        protocol.log(f"The check failed: {type(exc).__name__}: {exc}")
        notes.append("The before/after check could not be run (see the log).")
        return loss_before, None, load_used
    if mode == "grow" and loss_before is not None and loss_after is not None and abs(loss_after - loss_before) > 1e-3 * max(abs(loss_before), 1e-9):
        protocol.log(f"Self-test failed: loss {loss_before} before, {loss_after} after.")
        return loss_before, "failed", load_used
    return loss_before, loss_after, load_used


def run(cfg: dict) -> int:
    protocol.reserve_stdout()
    started = time.monotonic()
    mode = cfg["mode"]
    if mode not in ("prune", "grow"):
        raise ReshapeError(f"Unknown mode {mode!r}.")
    out = Path(cfg["out"])
    final = Path(cfg["final"]) if cfg.get("final") else out.with_name("model")
    stop_file = out.parent / "STOP"
    if final.exists():
        raise ReshapeError(f"{final} already exists.")
    notes: list = []
    width_req = cfg.get("width")
    if width_req and mode != "prune":
        raise ReshapeError("Thinning the layers is only possible when slimming a model.")
    divisor = int(cfg.get("ffn_divisor", reshape_width.FFN_DIVISOR))

    src_dir = _resolve_source(cfg["source"]["repo"])
    protocol.progress("inspect", 0.0, "Reading the model's layout")
    config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    reshape.check_supported(config)
    if moe_layout.is_inkling(config):
        from . import moejob
        return moejob.run(cfg, src_dir, config)
    if moe_layout.is_qwen4(config):
        raise ReshapeError(QWEN4_CUT_NOT_YET)
    tc = reshape.text_config(config)
    n_layers = int(tc["num_hidden_layers"])
    tensors = safetensors_io.list_tensors(src_dir)
    groups = reshape.group_params({k: (r.dtype, r.shape) for k, r in tensors.items()}, n_layers)
    types = reshape.layer_types_of(tc)
    period = check_period(config, types)
    protect = cfg.get("protect") or {}
    pf, pl = int(protect.get("first", 1)), int(protect.get("last", 1))
    nb = reshape.block_count(n_layers, period)
    protocol.progress("inspect", 1.0, f"{n_layers} layers in blocks of {period}")
    width = dims = keep = mtp_keep = sc = None
    recon_refs = recon_info = None
    mtp_drop = False                    # a width cut that thins the MLP or the heads removes the multi-token head (job key keep_mtp: true keeps the old slicing)
    overlap = None
    if width_req:
        why = reshape_width.width_supported(config)
        if why:
            raise ReshapeError(why)
        dims = reshape_width.width_dims(config)
        width = reshape_width.check_width(dims, width_req, divisor)
    scoring = reshape_width.check_scoring(cfg.get("width_scoring"))
    if scoring == "output" and not (width and width["intermediate"] != dims["intermediate"]):
        scoring = "activation"                  # only the MLP neurons are ranked this way: nothing to rank without an MLP cut

    scores, loss_before, loss_after, stable, strategy, chosen = None, None, None, None, cfg.get("strategy", "contiguous"), []
    load_used, tokens = cfg.get("load", "auto"), None
    calibration = cfg.get("calibration") or {}
    zero = None
    if mode == "prune":
        blocks = int(cfg.get("blocks") or 0)
        if cfg.get("drop_layers"):
            chosen = reshape.check_whole_blocks([int(x) for x in cfg["drop_layers"]], period, n_layers, pf, pl)
            strategy = "explicit"
        elif width and blocks == 0:
            chosen, strategy = [], "none"
        else:
            lo, hi = reshape.limits(nb, "prune", pf, pl)
            if not lo <= blocks <= hi:
                raise ReshapeError("Slim at most half of the layers, and never the first or last block.")
            if width:
                sc = _scores_for(cfg, src_dir, period, config, dims, types, True, scoring == "output")
                D, D1, D2, loss_before, info = _depth_from_scores(sc)
            else:
                _require_torch()
                D, D1, D2, loss_before, info = _score(src_dir, cfg, period)
            load_used, tokens = info["load"], info["tokens"]
            chosen = reshape.choose_drop(D, blocks, strategy, pf, pl)
            stable = reshape.halves_agree(D1, D2, blocks, strategy, pf, pl)
            scores = {"boundary_distance": [D[k][k + 1] for k in range(nb)], "matrix": D, "chosen_blocks": chosen, "period": period, "stable": stable}
            protocol.emit("reshape_scores", **scores)
        if chosen:
            drop = reshape.blocks_to_layers(chosen, period)
            src = reshape.prune_src(n_layers, drop)
            protocol.log(f"Removing layers {drop[0]} to {drop[-1]} ({len(chosen)} blocks of {period})." if len(chosen) == 1 or drop == list(range(drop[0], drop[-1] + 1))
                         else f"Removing blocks {chosen} (layers {drop}).")
        else:
            src = list(range(n_layers))
        if width:
            if sc is None:
                sc = _scores_for(cfg, src_dir, period, config, dims, types, False, scoring == "output")
                load_used, tokens = sc["meta"].get("load", load_used), sc["meta"].get("tokens")
                loss_before = sc["meta"].get("loss_before")
            norms = _down_norms(cfg.get("scores_dir"), src_dir, n_layers, tensors) if scoring == "output" else None
            if scoring == "output":
                protocol.log("Ranking the MLP neurons by their expected output: the mean square of the activation times the squared size of the neuron's output column.")
            keep, overlap = _keep_sets(sc, src, types, dims, width, scoring, norms)
            mtp_drop = bool(groups["mtp"]) and not cfg.get("keep_mtp") and reshape_width.mtp_removed(dims, width)
            mtp_keep = _mtp_keep(tensors, dims, width) if groups["mtp"] and not mtp_drop else None
            if isinstance(cfg.get("reconstruct"), dict) and width["intermediate"] != dims["intermediate"]:
                recon_refs, recon_info = _recon_refs(cfg, src_dir, tensors, types, dims, width, keep, src, chosen, scoring, period, n_layers, calibration, lambda: stop_file.exists())
                notes.append("The kept neurons were refitted (experimental): the output weights of the kept neurons were changed to make up for part of what the removed ones did.")
            protocol.emit("width_scores", **_width_event(with_output_scores(sc, norms) if scoring == "output" else sc, keep, src, overlap))
            protocol.log(f"Thinning every layer: MLP {dims['intermediate']:,} to {width['intermediate']:,}"
                         + (f", linear-attention value heads {dims['lin_v_heads']} to {width['lin_v_heads']}" if width["lin_v_heads"] != dims["lin_v_heads"] else "")
                         + (f", attention heads {dims['heads']} to {width['heads']}" if width["heads"] != dims["heads"] else "") + ".")
    else:
        grow = cfg.get("grow") or {}
        src, zero_all = reshape.grow_src(n_layers, period, int(cfg["blocks"]), grow.get("layout", "solar"))
        init = grow.get("init", "identity")
        if init not in ("identity", "copy"):
            raise ReshapeError(f"Unknown start {init!r}.")
        zero = zero_all if init == "identity" else None
        if zero is not None:
            notes.append("The new layers start switched off (their output weights are zero), so the grown model first answers exactly like the original.")
    reshape.check_pattern(types, src, period)
    notes_cfg: list = []
    new_cfg = reshape.fix_config(config, src, notes_cfg)
    notes += notes_cfg
    plan = reshape.plan_tensors(tensors, src, zero)
    if width:
        new_cfg = reshape_width.fix_config_width(new_cfg, dims, width)
        plan = reshape_width.plan_width(plan, src, types, dims, width, keep, mtp_keep)
        if recon_refs:
            plan = reshape_width.apply_recon(plan, src, recon_refs)
        if mtp_drop:
            plan = [t for t in plan if not t.name.startswith("mtp.")]
            tc_new = reshape.text_config(new_cfg)
            for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
                if key in tc_new:
                    tc_new[key] = 0
            notes.append("The speculative-decoding (multi-token) head was removed: it no longer fits the thinner layers and was never measured or healed.")
        elif groups["mtp"]:
            notes.append("The multi-token head was cut to fit but was not measured or healed; do not use it for speculative decoding." if mtp_keep
                         else "The multi-token head was left as it was.")
    elif groups["mtp"] and mode == "prune":
        notes.append("The multi-token head was kept unchanged; it was not healed, so speculative decoding accepts fewer tokens.")
    new_groups = reshape.group_params({t.name: (t.dtype, t.shape) for t in plan}, len(src)) if width else None
    need = sum(t.nbytes for t in plan)
    free = fsutil.free_bytes(out.parent)
    if free < need * 1.1:
        protocol.error("disk_full", f"There is not enough free space: {need * 1.1 / 1e9:.1f} GB needed in {out.parent}, {free / 1e9:.1f} GB free.")
        return 1

    if out.exists():
        shutil.rmtree(out)
    fsutil.ensure_parent(out)
    fsutil.ensure_parent(final)
    out.mkdir(parents=True)
    last = [-1.0]

    def on_progress(done, total):
        if total and (done / total - last[0] >= 0.01 or done == total):
            last[0] = done / total
            protocol.progress("write", done / total, f"Writing the new model: {done / 1e9:.1f} of {total / 1e9:.1f} GB")

    try:
        with protocol.timed("write", bytes=need):
            safetensors_io.write_shards(plan, out, shard_bytes=int(float(cfg.get("shard_gb", 5)) * 2**30), on_progress=on_progress,
                                        should_stop=lambda: stop_file.exists())
        (out / "config.json").write_text(json.dumps(new_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        _copy_side_files(src_dir, out)
        with protocol.timed("check"):
            loss_before, loss_after, load_used = _check(cfg, mode, src_dir, out, zero, loss_before, load_used, notes)
        if loss_after == "failed":
            shutil.rmtree(out, ignore_errors=True)
            protocol.error("grow_check_failed", "The new model does not give the same answers as the original although it should; nothing was saved. "
                                                "Please make a problem report.")
            return 1
        zero_init = [j for j, z in enumerate(zero) if z] if zero else []
        info = reshape.describe(groups, n_layers, src, types)
        if width:
            info["params_after"] = new_groups["total"]            # exact: counted from the shapes that were written
        wmeta = None
        if width:
            wmeta = {"intermediate_size": [dims["intermediate"], width["intermediate"]], "linear_num_value_heads": [dims["lin_v_heads"], width["lin_v_heads"]],
                     "num_attention_heads": [dims["heads"], width["heads"]], "kept": "width_kept.npz", "scores_key": Path(cfg.get("scores_dir") or "").name or None,
                     "stable_overlap": round(overlap, 4), "mtp": MTP_REMOVED if mtp_drop else ("sliced by weight size, not measured" if mtp_keep else "copied unchanged") if groups["mtp"] else "none"}
            if recon_info:
                wmeta["recon"] = recon_info
            if scoring == "output":
                wmeta["scoring"] = "output"             # only written when asked for: a cut as before has the file as before
            _save_kept(out / "width_kept.npz", src, keep, mtp_keep)
        shape_word = ("both" if chosen else "width") if width else ("depth" if mode == "prune" else None)
        meta = {"format": 2 if width else 1, "tool": "ND Lore Forge", "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "origin": {"repo": cfg["source"]["repo"], "family": cfg["source"].get("family"), "layers": n_layers, "params": groups["total"]},
                "mode": mode, "period": period, "layers": len(src), "params": info["params_after"], "src_layers": src, "dropped": info["dropped"],
                "duplicated": info["duplicated"], "zero_init": zero_init, "strategy": strategy if mode == "prune" else cfg.get("grow", {}).get("layout", "solar"),
                "calibration": ({"version": calibration.get("version"), "samples": calibration.get("samples"), "max_len": calibration.get("max_len"),
                                 **({"reasoning": reasoning_key(calibration)} if reasoning_key(calibration) else {}), "tokens": tokens} if (scores or sc) else None),
                "loss_before": loss_before, "loss_after": loss_after, "stable": stable,
                "vision": "unchanged (copied from the original)" if groups["vision"] else "none",
                "mtp": MTP_REMOVED if mtp_drop else ("sliced by weight size, not measured" if mtp_keep else "copied unchanged") if width and groups["mtp"] else "copied unchanged" if groups["mtp"] else "none"}
        if mtp_drop:
            meta["mtp_removed"] = True
            meta["mtp_params_removed"] = int(groups["mtp"])
        if width:
            meta["shape"] = shape_word
            meta["width"] = wmeta
        (out / "ndforge_reshape.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        label = f"{'Slimmed' if mode == 'prune' else 'Grown'} from {cfg['source']['repo']}: {n_layers} to {len(src)} layers."
        if width:
            label += f" Every layer made thinner (MLP {dims['intermediate']} to {width['intermediate']})."
        (out / "README.md").write_text(f"---\n{_licence_front_matter(src_dir / 'README.md')}---\n# {out.parent.name}\n\n{label}\n\n"
                                        "Made with ND Lore Forge (Slim or grow a model). See ndforge_reshape.json for exactly which layers were used.\n", encoding="utf-8")
        fsutil.replace_retry(out, final)
    except safetensors_io.Cancelled:
        shutil.rmtree(out, ignore_errors=True)
        protocol.result({"stopped": True, "model_dir": None})
        return 0
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    protocol.progress("done", 1.0, "")
    protocol.result({"model_dir": str(final), "mode": mode, "layers_before": n_layers, "layers_after": len(src), "src_layers": src, "dropped": info["dropped"],
                     "duplicated": info["duplicated"], "zero_init": zero_init, "params_before": groups["total"], "params_after": info["params_after"],
                     "params_breakdown": reshape.breakdown(new_groups, None, groups) if width else reshape.breakdown(groups, src),
                     "bytes_written": need, "loss_before": loss_before, "loss_after": loss_after, "ppl_before": _ppl(loss_before), "ppl_after": _ppl(loss_after), "stable": stable,
                     "boundary_distance": (scores or {}).get("boundary_distance"), "chosen_blocks": chosen if mode == "prune" else None, "load": load_used,
                     "seconds": round(time.monotonic() - started, 1), "notes": notes, "stopped": False,
                     "shape": shape_word, "width": ({"before": {"intermediate_size": dims["intermediate"], "linear_num_value_heads": dims["lin_v_heads"],
                                                                "num_attention_heads": dims["heads"]},
                                                      "after": {"intermediate_size": width["intermediate"], "linear_num_value_heads": width["lin_v_heads"],
                                                                "num_attention_heads": width["heads"]},
                                                      "stable_overlap": wmeta["stable_overlap"], "scores_key": wmeta["scores_key"], "mtp": wmeta["mtp"],
                                                      **({"scoring": "output"} if wmeta.get("scoring") else {}), **({"recon": wmeta["recon"]} if wmeta.get("recon") else {})}
                                                     if width else None)})
    return 0
