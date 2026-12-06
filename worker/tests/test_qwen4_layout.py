"""Qwen4-35B-A3B identity: the layer taxonomy, the numbers of the plan, the inspect result, the expert-count rules and the config surgery (no torch, no download)."""
import copy
import json

import pytest

import qwen4fake
from ndforge_worker import families, moe_layout as ml, reshape, reshapejob, safetensors_io
from ndforge_worker.reshape import ReshapeError

REAL = qwen4fake.real_tensors()
N = 40


@pytest.fixture(scope="module")
def real_cfg():
    return qwen4fake.real_config()


@pytest.fixture(scope="module")
def groups(real_cfg):
    return ml.group_params_qwen4(real_cfg, REAL, N)


# ------------------------------------------------------------------------------------------------------------------ identity

def test_the_config_is_a_qwen4_moe_and_is_supported(real_cfg):
    assert ml.arch_of(real_cfg) == ml.QWEN4 and ml.is_qwen4(real_cfg) and not ml.is_inkling(real_cfg)
    reshape.check_supported(real_cfg)
    assert ml.experts_of(real_cfg) == 256 and ml.top_k_of(real_cfg) == 8
    ml.check_qwen4_config(real_cfg)


def test_the_preview_and_the_compressed_copy_are_refused(real_cfg):
    prev = copy.deepcopy(real_cfg)
    prev["model_type"] = "qwen4_exp"
    prev["text_config"]["model_type"] = "qwen4_exp_text"
    assert ml.arch_of(prev) == "" and "preview" in ml.refused_reason(prev)
    with pytest.raises(ReshapeError, match="preview"):
        reshape.check_supported(prev)
    fp8 = copy.deepcopy(real_cfg)
    fp8["quantization_config"] = {"quant_method": "fp8"}
    with pytest.raises(ReshapeError, match="Qwen/Qwen4-35B-A3B"):
        reshape.check_supported(fp8)
    code = copy.deepcopy(real_cfg)
    code["auto_map"] = {"AutoConfig": "configuration_qwen4.Qwen4Config"}
    with pytest.raises(ReshapeError, match="trust_remote_code"):
        reshape.check_supported(code)


def test_ple_layer_ids_count_from_one(real_cfg):
    assert real_cfg["text_config"]["ple_layer_ids"] == [2] and ml.qwen4_ple_layers(real_cfg) == [1]
    bad = copy.deepcopy(real_cfg)
    bad["text_config"]["ple_layer_ids"] = [4]                    # layer 3 is a full-attention layer: the table only works on linear attention
    with pytest.raises(ml.MoeError, match="linear-attention"):
        ml.check_qwen4_config(bad)
    bad["text_config"]["ple_layer_ids"] = [0]
    with pytest.raises(ml.MoeError, match="counted from 1"):
        ml.check_qwen4_config(bad)


def test_both_spellings_of_full_attention_are_read(real_cfg):
    a = ml.qwen4_layer_types(real_cfg)
    other = copy.deepcopy(real_cfg)
    other["text_config"]["layer_types"] = ["indexed_attention" if t == "full_attention" else t for t in other["text_config"]["layer_types"]]
    assert ml.qwen4_layer_types(other) == a and [i for i, t in enumerate(a) if t == "full_attention"] == list(range(3, 40, 4))


def test_the_roles_of_the_real_tensors():
    roles = {}
    for name in REAL:
        roles.setdefault(ml.classify(name, ml.QWEN4)[1], []).append(name)
    assert {r: len(v) for r, v in roles.items()} == {"experts": 80, "router": 40, "expert_shared": 160, "ple_table": 128, "ple": 9, "hc": 323, "attn": 30 * 9 + 10 * 9,
                                                      "vision": 27 * 12 + 9, "mtp": sum(1 for n in REAL if n.startswith("mtp.")), "embed": 1, "output": 1}
    assert all(n.endswith(("mlp.experts.gate_up_proj", "mlp.experts.down_proj")) for n in roles["experts"])
    assert all(".ple." not in n for n in roles["experts"] + roles["router"])
    assert all(n.startswith("model.language_model.layers.1.ple.") for n in roles["ple"] + roles["ple_table"])
    assert ml.classify("model.language_model.layers.7.mlp.experts.down_proj", ml.QWEN4) == (7, "experts", None)
    assert ml.classify("mtp.layers.0.mlp.experts.down_proj", ml.QWEN4) == (None, "mtp", None)           # the MTP layer's own experts are never cut with the main ones
    assert ml.classify("model.language_model.layers.3.mlp.shared_expert_gate.weight", ml.QWEN4)[1] == "expert_shared"


# ------------------------------------------------------------------------------------------------------------------ the numbers of the plan

def test_real_parameter_groups(groups):
    assert groups["ple"] == 128 * 1_250_028 * 128 == 20_480_458_752                  # 20.48 B, not part of layer 1
    assert groups["expert_total"] == 40 * 256 * 3 * 2048 * 512 == 32_212_254_720
    assert groups["lm_head"] == groups["embed"] == 248_320 * 2048
    assert round(groups["mtp"] / 1e9, 2) == 0.86 and round(groups["vision"] / 1e9, 2) == 0.45
    assert groups["total"] == sum(groups["layers"]) + groups["embed"] + groups["lm_head"] + groups["vision"] + groups["mtp"] + groups["other"] + groups["ple"]
    assert round(groups["total"] / 1e9, 2) == 56.82
    assert all(e == groups["experts"][0] == 256 * 3 * 2048 * 512 for e in groups["experts"])
    assert groups["layers"][1] > groups["layers"][0] and groups["layers"][1] - groups["layers"][0] < 100_000_000       # the 20.5 B table is NOT counted as layer 1
    dense_text = sum(groups["dense"])
    assert abs(dense_text / 1e9 - 1.81) < 0.01                                          # the plan's "dense text" row


def test_the_active_parameters_are_the_plans(groups, real_cfg):
    active = ml.active_params(groups, real_cfg)
    assert active == pytest.approx(3.32e9, rel=0.01)                                  # dense + 8 of 256 experts + lm_head


def test_the_inspect_block(groups, real_cfg):
    d = ml.describe_qwen4(real_cfg, groups, REAL, 113_650_000_000)
    assert (d["arch"], d["family"], d["experts"], d["top_k"], d["expert_inter"], d["shared"]) == ("qwen4_moe", "qwen4", 256, 8, 512, 1)
    assert d["router_scoring"] == "softmax_topk_renorm" and d["router_bias"] is False and d["fused_experts"] is True and d["shared_gate"] is True and d["exact_prune"] is True
    assert (d["ple_params"], d["ple_layers"], d["hc_count"]) == (20_480_458_752, [1], 4)
    assert (d["blocks"], d["block_size"], d["core"], d["passes"], d["visits"]) == (10, 4, [0, 0], 1, 40)
    assert d["global_layers"] == list(range(3, 40, 4))
    assert d["cuts"]["experts"] is True and d["cuts"]["top_k"] is True and d["cuts"]["blocks"] is False and d["cuts"]["vocab"] is False
    assert {"blocks", "drop_ple", "grow"} <= set(d["cuts"]["not_yet"])
    assert d["mtp"]["inline"] is True and d["mtp"]["file"] is None and d["mtp"]["layers"] == 1
    assert d["bf16_bytes"] == groups["total"] * 2
    rows = {r["experts"]: r for r in d["sizes"]}
    assert sorted(rows, reverse=True) == [256, 240, 224, 208, 192, 176, 160, 144, 128]
    assert rows[256]["params"] == groups["total"]
    assert rows[192]["params"] == pytest.approx(48.8e9, rel=0.003)                    # the plan's table (3.5)
    assert rows[128]["params"] == pytest.approx(40.7e9, rel=0.003)
    assert rows[128]["bf16_bytes"] == pytest.approx(81.4e9, rel=0.01)
    d2 = copy.deepcopy(real_cfg)
    d2["text_config"]["norm_topk_prob"] = False
    assert ml.describe_qwen4(d2, groups, REAL)["exact_prune"] is False                 # a router that does not renormalise loses the exactness claim


def test_the_inspect_result_of_the_real_model():
    cfg = qwen4fake.real_config()
    out = reshapejob._inspect_qwen4(cfg, REAL, N, "qwen4_moe", False, 113_650_000_000)
    assert out["supported"] is True and out["layers"] == 40 and out["period"] == 4 and out["blocks"] == 10 and out["width_supported"] is False
    assert out["layer_types"][:4] == ["linear_attention"] * 3 + ["full_attention"]
    parts = sum(out["layer_params"]) + out["embed_params"] + out["lm_head_params"] + out["vision_params"] + out["mtp_params"] + out["other_params"]
    assert parts == out["total_params"] and out["other_params"] >= out["moe"]["ple_params"]
    assert out["has_vision"] is True and out["tied"] is False and out["moe"]["status"] == "supported"


def test_the_inspect_of_a_folder(tmp_path):
    info = qwen4fake.write_folder(tmp_path)
    out = reshapejob.inspect_model(str(tmp_path))
    assert out["supported"] is True and out["layers"] == 8 and out["moe"]["experts"] == 16 and out["moe"]["top_k"] == 4
    refs = safetensors_io.list_tensors(tmp_path)
    assert out["total_params"] == sum(qwen4fake.stfile.numel(r.shape) for r in refs.values())
    assert out["moe"]["ple_layers"] == [1] and out["moe"]["ple_params"] == 4 * qwen4fake.ple_constants(info["cfg"]["text_config"])["rows_per_shard"] * 16
    assert out["moe"]["sizes"][0]["experts"] == 16 and [r["experts"] for r in out["moe"]["sizes"]] == [16]       # 4 x top-k floor of the default rule would leave nothing to offer here


def test_cutting_is_not_offered_yet_and_says_so(tmp_path):
    qwen4fake.write_folder(tmp_path / "src")
    cfg = {"mode": "prune", "source": {"repo": str(tmp_path / "src")}, "out": str(tmp_path / "work" / "out")}
    with pytest.raises(ReshapeError, match="not available in this version"):
        reshapejob.run(cfg)


# ------------------------------------------------------------------------------------------------------------------ the rules for expert counts (decision D2)

def test_the_counts_for_qwen4_follow_the_owners_rules():
    assert ml.expert_counts_allowed(256, 8, arch=ml.QWEN4) == [240, 224, 208, 192, 176, 160, 144, 128]
    assert ml.expert_counts_allowed(128, 8, arch=ml.QWEN4) == [112, 96, 80, 64]
    assert ml.expert_counts_allowed(64, 8, arch=ml.QWEN4) == []                        # the floor is 64 (= 8 x top-k)
    assert ml.expert_counts_allowed(128, 8) == [112, 96, 80, 64] and ml.expert_counts_allowed(64, 8) == [48, 32]       # every other family keeps its own rules
    assert ml.expert_counts_allowed(256, 8) == [240, 224, 208, 192, 176, 160, 144, 128]
    ml.check_experts_kept(256, 8, 192, arch=ml.QWEN4)
    ml.check_experts_kept(128, 8, 64, arch=ml.QWEN4)
    for keep, why in ((200, "multiple of 16"), (48, "at least 64"), (112, "at most 50 %"), (256, "smaller")):
        with pytest.raises(ml.MoeError, match=why):
            ml.check_experts_kept(256 if keep != 48 else 128, 8, keep, arch=ml.QWEN4)
    with pytest.raises(ml.MoeError, match="at least 8 times"):
        ml.check_experts_kept(128, 16, 64, arch=ml.QWEN4)                              # top-k 16 needs 128 experts at least
    ml.check_experts_kept(64, 8, 32)                                                    # Inkling's rule (minimum 32) is untouched


def test_the_shared_cases_for_both_programs():
    cases = json.loads((qwen4fake.DATA / "moe_family_cases.json").read_text(encoding="utf-8"))
    for c in cases["counts"]:
        assert ml.expert_counts_allowed(c["experts"], c["top_k"], arch=c["arch"]) == c["allowed"], c
    for c in cases["checks"]:
        try:
            ml.check_experts_kept(c["experts"], c["top_k"], c["keep"], arch=c["arch"])
            ok = True
        except ml.MoeError:
            ok = False
        assert ok == c["ok"], c


# ------------------------------------------------------------------------------------------------------------------ the config surgery (golden)

def _diff(a, b, path=""):
    """{path: (old, new)} of every difference between two JSON values"""
    if isinstance(a, dict) and isinstance(b, dict):
        out = {}
        for k in sorted(set(a) | set(b)):
            out.update(_diff(a.get(k, "<absent>"), b.get(k, "<absent>"), f"{path}/{k}"))
        return out
    return {} if a == b else {path: (a, b)}


def test_an_expert_cut_changes_one_number(real_cfg):
    notes = []
    new = ml.fix_config_qwen4(real_cfg, experts=128, notes=notes)
    assert _diff(real_cfg, new) == {"/text_config/num_experts": (256, 128)}
    tc = new["text_config"]
    assert tc["layer_types"].count("full_attention") == 10 and "indexed_attention" not in json.dumps(new)       # the file's own strings, never the ones transformers writes
    assert tc["ple_layer_ids"] == [2] and tc["mtp"] == real_cfg["text_config"]["mtp"] and tc["mtp_num_hidden_layers"] == 1
    assert len(notes) == 1 and "MTP" in notes[0]
    both = ml.fix_config_qwen4(real_cfg, top_k=6, experts=128)
    assert _diff(real_cfg, both) == {"/text_config/num_experts": (256, 128), "/text_config/num_experts_per_tok": (8, 6)}
    assert real_cfg["text_config"]["num_experts"] == 256                                # the input was not touched
    with pytest.raises(ml.MoeError, match="multiple of 16"):
        ml.fix_config_qwen4(real_cfg, experts=100)
    with pytest.raises(ml.MoeError, match="at most 50 %"):
        ml.fix_config_qwen4(real_cfg, experts=112)
    with pytest.raises(ml.MoeError, match="at least 8 times"):
        ml.fix_config_qwen4(real_cfg, top_k=12, experts=64)                             # 12 experts per token need 96 experts at least
    with pytest.raises(ml.MoeError, match="not offered"):
        ml.fix_config_qwen4(real_cfg, top_k=33)


def test_a_depth_cut_remaps_ple_layer_ids_that_count_from_one():
    """generic layer surgery (reshape.fix_config, the one dense models use): the list is shifted back to counting from 1, the strings stay"""
    cfg = qwen4fake.tiny_config()                     # 8 layers, full attention in layers 3 and 7, ple_layer_ids [2] (layer 1)
    keep_first = reshape.fix_config(cfg, [0, 1, 2, 3])                     # block 1 removed
    assert keep_first["text_config"]["ple_layer_ids"] == [2] and keep_first["text_config"]["num_hidden_layers"] == 4
    assert keep_first["text_config"]["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
    moved = copy.deepcopy(cfg)
    moved["text_config"]["ple_layer_ids"] = [6]                            # layer 5
    new = reshape.fix_config(moved, [4, 5, 6, 7])                          # block 0 removed: layer 5 becomes layer 1
    assert new["text_config"]["ple_layer_ids"] == [2]
    gone = reshape.fix_config(cfg, [4, 5, 6, 7])                           # the layer with the table was removed with its block
    assert gone["text_config"]["ple_layer_ids"] == []
    assert "indexed_attention" not in json.dumps(gone)
    with pytest.raises(ReshapeError, match="protected"):                   # block 0 holds the n-gram table and is never offered for removal
        reshape.check_whole_blocks([0, 1, 2, 3], 4, 40)


def test_the_generic_groups_keep_the_table_apart(tmp_path):
    info = qwen4fake.write_folder(tmp_path)
    tensors = {n: (d, s) for n, d, s in info["specs"]}
    g = reshape.group_params(tensors, 8)
    table = sum(qwen4fake.stfile.numel(s) for n, (d, s) in tensors.items() if ".ngram_embedding." in n)
    assert g["ple"] == table and g["total"] == sum(g["layers"]) + g["embed"] + g["lm_head"] + g["vision"] + g["mtp"] + g["other"] + g["ple"]
    assert reshape.breakdown(g)["total"] == g["total"] and reshape.breakdown(g)["ple"] == table
    dense = {n: v for n, v in tensors.items() if ".ple." not in n and not n.startswith("mtp.")}
    assert "ple" not in reshape.group_params(dense, 8)                     # a model without the table has exactly the keys it always had


# ------------------------------------------------------------------------------------------------------------------ the chat format and the tokenizer folder

def test_the_family_exists_and_dense_families_are_unchanged():
    f = families.family("qwen4")
    assert f["thinks"] is True and f["end"] == "<|im_end|>\n" and f["prompt_kwargs"] == {"reasoning_effort": "off"} and f["tokenizer_dir"] == "tokenizer-compat"
    assert families.sampling_of("qwen4", {"temperature": 0.6, "top_p": 0.95, "top_k": 20}) == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
    assert families.family("qwen3_5")["prompt_kwargs"] == {"enable_thinking": False} and "tokenizer_dir" not in families.family("qwen3_5")


def test_the_tokenizer_comes_from_the_compat_folder(tmp_path):
    qwen4fake.write_folder(tmp_path / "q4")
    assert families.tokenizer_dir(str(tmp_path / "q4")) == str(tmp_path / "q4" / "tokenizer-compat")
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    assert families.tokenizer_dir(str(plain)) == str(plain)
    assert families.tokenizer_dir("Qwen/Qwen3.5-2B") == "Qwen/Qwen3.5-2B"
    assert families.tokenizer_dir("D:/models/not-here") == "D:/models/not-here"


def test_side_files_carry_the_compat_tokenizer(tmp_path):
    qwen4fake.write_folder(tmp_path / "q4")
    out = tmp_path / "out"
    out.mkdir()
    copied = reshapejob._copy_side_files(tmp_path / "q4", out)
    assert "tokenizer_config.json" in copied and "tokenizer-compat/chat_template.jinja" in copied
    assert (out / "tokenizer-compat" / "chat_template.jinja").read_bytes() == (qwen4fake.DATA / "qwen4_chat_template.jinja").read_bytes()
