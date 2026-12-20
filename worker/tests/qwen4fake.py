"""A fake Qwen4-35B-A3B folder for the tests: the REAL tensor names, dtypes and structure (40 layers = 10 blocks of 4: three Gated DeltaNet layers and one full-attention layer
with a QSA indexer, hyper-connections of 4 residual streams, fused 256-expert MoE layers with a shared expert, a 128-shard hashed n-gram table on layer 1, one MTP layer
inside the main shards, a vision tower) with tiny widths. No torch.

`specs(cfg)` is the shape rule that reproduces the real index (tests/data/qwen4_35b_a3b_tensors.json, read from the safetensors headers of the 33 shards of
Qwen/Qwen4-35B-A3B at revision 849378c) for the real config, which `test_qwen4_layout.py` checks; the same rule makes the tiny folder, so the folder and the real model cannot
drift apart. Bytes are deterministic and differ per expert, so a cut can be compared with a plain Python reference. The three PLE constants (I64) are computed with the same
arithmetic as transformers 5.26 (primes after ngram_vocab_size_base, SplitMix64 multipliers), so a loader that checks them sees the real kind of values.
"""
import copy
import json
import math
import struct
from pathlib import Path

import stfile

DATA = Path(__file__).resolve().parent / "data"
MASK64 = (1 << 64) - 1
GAMMA, M1, M2, PRIME_1 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 10007
SHARD = "model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight"


def real_config() -> dict:
    return json.loads((DATA / "qwen4_35b_a3b_config.json").read_text(encoding="utf-8"))


def real_tensors() -> dict:
    return {k: (v[0], tuple(v[1])) for k, v in json.loads((DATA / "qwen4_35b_a3b_tensors.json").read_text(encoding="utf-8")).items()}


def tiny_config(experts: int = 16, top_k: int = 4, layers: int = 8) -> dict:
    """8 layers = 2 blocks of 4 (full attention in layers 3 and 7), 16 experts, hidden 64 with 4 streams of 64 = 256, 4 n-gram shards, 1 vision block"""
    cfg = real_config()
    tc = cfg["text_config"]
    tc.update({"hidden_size": 64, "hc_lowrank": 8, "head_dim": 16, "indexer_head_dim": 8, "indexer_n_heads": 2, "indexer_budget": 16, "indexer_compress_ratio": 4,
               "linear_key_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 16, "moe_intermediate_size": 16,
               "shared_expert_intermediate_size": 16, "num_attention_heads": 4, "num_key_value_heads": 2, "num_experts": experts, "num_experts_per_tok": top_k,
               "num_hidden_layers": layers, "heads_per_ngram": 2, "ple_embed_dim": 64, "ngram_vocab_size_base": 1000, "make_ngram_vocab_size_divisible_by": 8,
               "split_ngram_parts": 4, "vocab_size": 512, "max_position_embeddings": 4096,
               "layer_types": ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(layers)]})
    tc["rope_parameters"]["mrope_section"] = [2, 3, 3]
    cfg["vision_config"].update({"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64, "num_position_embeddings": 16})
    return cfg


# ------------------------------------------------------------------------------------------------------------------ the PLE constants (same arithmetic as transformers 5.26)

def _is_prime(v: int) -> bool:
    if v < 2 or v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def _nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


def _splitmix(v: int) -> int:
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * M1) & MASK64
    v = ((v ^ (v >> 27)) * M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def ple_constants(tc: dict, ple_index: int = 0) -> dict:
    """{"head_sizes": [16], "offsets": [16], "multipliers": [3], "rows_per_shard": int} of the n-gram table of the ple_index-th PLE layer"""
    heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
    sizes = [_nth_prime_after(tc["ngram_vocab_size_base"] - 1, ple_index * heads + h + 1) for h in range(heads)]
    offsets = [sum(sizes[:h]) for h in range(heads)]
    div = tc["make_ngram_vocab_size_divisible_by"]
    padded = math.ceil(sum(sizes) / div) * div
    parts = tc["split_ngram_parts"]
    assert padded % parts == 0, "the padded table must split evenly into the shards"
    half = max(1, ((1 << 63) - 1) // max(tc["vocab_size"], 1) // 2)
    base = tc.get("seed", 1234) + PRIME_1 * ple_index
    mult = [2 * (_splitmix((base + GAMMA * (i + 1)) & MASK64) % half) + 1 for i in range(tc["ngram_size"])]
    return {"head_sizes": sizes, "offsets": offsets, "multipliers": mult, "rows_per_shard": padded // parts}


# ------------------------------------------------------------------------------------------------------------------ the shape rule

def _layer(add, p: str, tc: dict, kind: str, E: int, with_ple: bool = False) -> None:
    H, hc, lr = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"]
    W = hc * H
    for part in ("attn_hyper_connection", "mlp_hyper_connection"):
        add(f"{p}{part}.block_inject_weight.weight", "BF16", [hc, W])
        add(f"{p}{part}.hc_norm.weight", "BF16", [W])
        add(f"{p}{part}.input_mix_weight_down.weight", "BF16", [lr, W])
        add(f"{p}{part}.input_mix_weight_up.weight", "BF16", [W, lr])
    if kind == "linear_attention":
        kh, vh, kd, vd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        qkv = 2 * kh * kd + vh * vd
        add(p + "linear_attn.A_log", "BF16", [vh])
        add(p + "linear_attn.conv1d.weight", "BF16", [qkv, 1, tc["linear_conv_kernel_dim"]])
        add(p + "linear_attn.dt_bias", "BF16", [vh])
        add(p + "linear_attn.in_proj_a.weight", "BF16", [vh, H])
        add(p + "linear_attn.in_proj_b.weight", "BF16", [vh, H])
        add(p + "linear_attn.in_proj_qkv.weight", "BF16", [qkv, H])
        add(p + "linear_attn.in_proj_z.weight", "BF16", [vh * vd, H])
        add(p + "linear_attn.norm.weight", "BF16", [vd])
        add(p + "linear_attn.out_proj.weight", "BF16", [H, vh * vd])
    else:
        nh, kv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
        ih, idim, ikv = tc["indexer_n_heads"], tc["indexer_head_dim"], tc["indexer_kv_heads"]
        add(p + "self_attn.indexer.index_qk_proj.weight", "BF16", [(ih + ikv) * idim, H])
        add(p + "self_attn.indexer.k_layernorm.weight", "BF16", [idim])
        add(p + "self_attn.indexer.q_layernorm.weight", "BF16", [idim])
        add(p + "self_attn.k_norm.weight", "BF16", [hd])
        add(p + "self_attn.k_proj.weight", "BF16", [kv * hd, H])
        add(p + "self_attn.o_proj.weight", "BF16", [H, nh * hd])
        add(p + "self_attn.q_norm.weight", "BF16", [hd])
        add(p + "self_attn.q_proj.weight", "BF16", [nh * hd * 2, H])          # queries and the output gate
        add(p + "self_attn.v_proj.weight", "BF16", [kv * hd, H])
    I, S = tc["moe_intermediate_size"], tc["shared_expert_intermediate_size"]
    add(p + "mlp.experts.down_proj", "BF16", [E, H, I])
    add(p + "mlp.experts.gate_up_proj", "BF16", [E, 2 * I, H])
    add(p + "mlp.gate.weight", "BF16", [E, H])
    add(p + "mlp.shared_expert.down_proj.weight", "BF16", [H, S])
    add(p + "mlp.shared_expert.gate_proj.weight", "BF16", [S, H])
    add(p + "mlp.shared_expert.up_proj.weight", "BF16", [S, H])
    add(p + "mlp.shared_expert_gate.weight", "BF16", [1, H])
    if with_ple:
        ple_index = 0
        c = ple_constants(tc, ple_index)
        E_dim = tc["ple_embed_dim"]
        heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
        add(p + "ple.conv1d.weight", "BF16", [W, 1, tc["ple_conv_kernel_size"]])
        add(p + "ple.key_proj.weight", "BF16", [W, E_dim])
        add(p + "ple.norm_conv.weight", "BF16", [W])
        add(p + "ple.norm_key.weight", "BF16", [W])
        add(p + "ple.norm_query.weight", "BF16", [W])
        add(p + "ple.ple_embedding.layer_multipliers", "I64", [tc["ngram_size"]])
        for s in range(tc["split_ngram_parts"]):
            add(f"{p}ple.ple_embedding.ngram_embedding.shard_{s}.weight", "BF16", [c["rows_per_shard"], E_dim // heads])
        add(p + "ple.ple_embedding.ngram_heads_offsets", "I64", [heads])
        add(p + "ple.ple_embedding.ngram_heads_vocab_sizes", "I64", [heads])
        add(p + "ple.value_proj.weight", "BF16", [H, E_dim])


def specs(cfg: dict, vision: bool = True, mtp: bool = True) -> list:
    """[(name, dtype, shape)] of the checkpoint for a config"""
    tc = cfg["text_config"]
    H, V, n, E, hc, lr = tc["hidden_size"], tc["vocab_size"], tc["num_hidden_layers"], tc["num_experts"], tc["hc_count"], tc["hc_lowrank"]
    types = [("linear_attention" if (i + 1) % tc["full_attention_interval"] else "full_attention") for i in range(n)] if not tc.get("layer_types") else \
        ["full_attention" if t in ("full_attention", "indexed_attention") else t for t in tc["layer_types"]]
    ple = {i - 1 for i in tc.get("ple_layer_ids") or []}
    out = []

    def add(name, dtype, shape):
        out.append((name, dtype, tuple(shape)))
    add("lm_head.weight", "BF16", [V, H])
    add("model.language_model.embed_tokens.weight", "BF16", [V, H])
    add("model.language_model.hyper_connection_mixer.hc_norm.weight", "BF16", [hc * H])
    add("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", [lr, hc * H])
    add("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", [hc * H, lr])
    for L in range(n):
        _layer(add, f"model.language_model.layers.{L}.", tc, types[L], E, L in ple)
    if vision:
        vc = cfg["vision_config"]
        h, inter, o = vc["hidden_size"], vc["intermediate_size"], vc["out_hidden_size"]
        m = h * vc["spatial_merge_size"] ** 2
        for j in range(vc["depth"]):
            b = f"model.visual.blocks.{j}."
            for nm, shp in (("attn.proj", [h, h]), ("attn.qkv", [3 * h, h]), ("mlp.linear_fc1", [inter, h]), ("mlp.linear_fc2", [h, inter])):
                add(b + nm + ".bias", "BF16", [shp[0]])
                add(b + nm + ".weight", "BF16", shp)
            for nm in ("norm1", "norm2"):
                add(b + nm + ".bias", "BF16", [h])
                add(b + nm + ".weight", "BF16", [h])
        add("model.visual.merger.linear_fc1.bias", "BF16", [m])
        add("model.visual.merger.linear_fc1.weight", "BF16", [m, m])
        add("model.visual.merger.linear_fc2.bias", "BF16", [o])
        add("model.visual.merger.linear_fc2.weight", "BF16", [o, m])
        add("model.visual.merger.norm.bias", "BF16", [h])
        add("model.visual.merger.norm.weight", "BF16", [h])
        add("model.visual.patch_embed.proj.bias", "BF16", [h])
        add("model.visual.patch_embed.proj.weight", "BF16", [h, vc["in_channels"], vc["temporal_patch_size"], vc["patch_size"], vc["patch_size"]])
        add("model.visual.pos_embed.weight", "BF16", [vc["num_position_embeddings"], h])
    if mtp:
        add("mtp.fc_embedding.weight", "BF16", [H, H])
        add("mtp.fc_hidden.weight", "BF16", [H, H])
        add("mtp.hyper_connection_mixer.hc_norm.weight", "BF16", [hc * H])
        add("mtp.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", [lr, hc * H])
        add("mtp.hyper_connection_mixer.input_mix_weight_up.weight", "BF16", [hc * H, lr])
        _layer(add, "mtp.layers.0.", tc, "full_attention", E)
        add("mtp.pre_fc_norm_embedding.weight", "BF16", [H])
        add("mtp.pre_fc_norm_hidden.weight", "BF16", [hc * H])
    return out


# ------------------------------------------------------------------------------------------------------------------ the folder

def tensor_bytes(i: int, name: str, dtype: str, shape, tc: dict) -> bytes:
    if name.endswith("ple_embedding.layer_multipliers"):
        return struct.pack(f"<{shape[0]}q", *ple_constants(tc)["multipliers"])
    if name.endswith("ple_embedding.ngram_heads_offsets"):
        return struct.pack(f"<{shape[0]}q", *ple_constants(tc)["offsets"])
    if name.endswith("ple_embedding.ngram_heads_vocab_sizes"):
        return struct.pack(f"<{shape[0]}q", *ple_constants(tc)["head_sizes"])
    return stfile.fill(i, stfile.numel(shape) * stfile.BYTES[dtype])


def write_folder(folder, cfg: dict | None = None, shards: int = 3, vision: bool = True, mtp: bool = True, compat_tokenizer: bool = True) -> dict:
    """Writes config.json (with the original "full_attention" strings), a sharded model + index (the MTP and vision tensors live in the same shards, as in the real repo),
    generation_config, a root tokenizer_config with auto_map (remote code, as in the real repo) and `tokenizer-compat/` with the real chat template.
    Returns {"cfg", "specs", "tensors": {name: (dtype, shape, bytes)}}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(cfg if cfg is not None else tiny_config())
    tc = cfg["text_config"]
    sp = specs(cfg, vision, mtp)
    data = {name: (dtype, shape, tensor_bytes(i, name, dtype, shape, tc)) for i, (name, dtype, shape) in enumerate(sp)}
    names = sorted(data)
    per = -(-len(names) // shards)
    weight_map = {}
    for s in range(shards):
        part = names[s * per:(s + 1) * per]
        if not part:
            continue
        fname = f"model-{s + 1:05d}-of-{shards:05d}.safetensors"
        stfile.write_file(folder / fname, [(n, data[n][0], data[n][1], data[n][2]) for n in part])
        weight_map.update({n: fname for n in part})
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": sum(len(v[2]) for v in data.values())}, "weight_map": weight_map}), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (folder / "generation_config.json").write_text((DATA / "qwen4_generation_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    (folder / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
                                                              "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}}), encoding="utf-8")
    (folder / "processor_config.json").write_text(json.dumps({"processor_class": "Qwen4VLProcessor", "auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}}), encoding="utf-8")
    (folder / "preprocessor_config.json").write_text(json.dumps({"processor_class": "Qwen4VLProcessor", "patch_size": 16}), encoding="utf-8")
    if compat_tokenizer:
        c = folder / "tokenizer-compat"
        c.mkdir(exist_ok=True)
        (c / "chat_template.jinja").write_text((DATA / "qwen4_chat_template.jinja").read_text(encoding="utf-8"), encoding="utf-8")
        (c / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "TokenizersBackend", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"}), encoding="utf-8")
    return {"cfg": cfg, "specs": sp, "tensors": data}
