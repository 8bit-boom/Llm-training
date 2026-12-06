"""Qwen4-35B-A3B fixtures: the shape rule of qwen4fake reproduces the real index exactly, the real numbers of the plan add up, and the tiny folder is a valid checkpoint (no torch)."""
import json
import struct

import pytest

import qwen4fake
import stfile
from ndforge_worker import safetensors_io


@pytest.fixture(scope="module")
def real_cfg():
    return qwen4fake.real_config()


def test_the_shape_rule_reproduces_the_real_index(real_cfg):
    """specs() (which builds the fake folders) must give exactly the 1466 real tensors for the real config"""
    got = {n: (d, s) for n, d, s in qwen4fake.specs(real_cfg)}
    real = qwen4fake.real_tensors()
    assert len(real) == 1466
    assert sorted(got) == sorted(real)
    assert {n: v for n, v in got.items() if v != real[n]} == {}


def _params(tensors, pred):
    return sum(stfile.numel(s) for n, (d, s) in tensors.items() if pred(n))


def test_the_real_parameter_groups_are_the_plans(real_cfg):
    t = qwen4fake.real_tensors()
    ple = _params(t, lambda n: ".ple.ple_embedding.ngram_embedding." in n)
    assert ple == 128 * 1250028 * 128 == 20_480_458_752                      # 20.48 B: the hashed n-gram table, 40.96 GB in BF16
    experts = _params(t, lambda n: n.startswith("model.language_model.layers.") and ".mlp.experts." in n)
    assert experts == 40 * 256 * 3 * 2048 * 512 == 32_212_254_720            # 32.21 B routed experts
    mtp = _params(t, lambda n: n.startswith("mtp."))
    vision = _params(t, lambda n: n.startswith("model.visual."))
    assert round(mtp / 1e9, 2) == 0.86 and round(vision / 1e9, 2) == 0.45
    total = _params(t, lambda n: True)
    assert round(total / 1e9, 2) == 56.82
    nbytes = sum(stfile.numel(s) * stfile.BYTES[d] for d, s in t.values())
    assert round(nbytes / 1e9, 2) == 113.65                                   # the 33 shards on disk
    assert {d for d, _ in t.values()} == {"BF16", "I64"}
    assert sum(1 for d, _ in t.values() if d == "I64") == 3


def test_the_ple_constants_follow_transformers(real_cfg):
    c = qwen4fake.ple_constants(real_cfg["text_config"])
    assert c["rows_per_shard"] == 1_250_028                                   # the real shard shape [1250028, 128]
    assert len(c["head_sizes"]) == 16 and all(s > 10_000_000 for s in c["head_sizes"])
    assert c["offsets"][0] == 0 and c["offsets"][1] == c["head_sizes"][0]
    assert len(c["multipliers"]) == 3 and all(m % 2 == 1 and 0 < m < 2 ** 63 for m in c["multipliers"])


def test_the_tiny_folder_is_a_valid_checkpoint(tmp_path):
    info = qwen4fake.write_folder(tmp_path)
    cfg = info["cfg"]["text_config"]
    assert cfg["num_experts"] == 16 and cfg["num_hidden_layers"] == 8 and cfg["layer_types"].count("full_attention") == 2     # the original string, never "indexed_attention"
    refs = safetensors_io.list_tensors(tmp_path)
    assert sorted(refs) == sorted(n for n, _, _ in info["specs"])
    for n, d, s in info["specs"]:
        assert (refs[n].dtype, tuple(refs[n].shape)) == (d, s)
    idx = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert sorted(idx["weight_map"]) == sorted(refs)
    assert (tmp_path / "tokenizer-compat" / "chat_template.jinja").is_file()
    assert json.loads((tmp_path / "tokenizer_config.json").read_text(encoding="utf-8"))["auto_map"]       # the root tokenizer needs remote code, as in the real repo
    # the n-gram table: 4 shards of equal shape, on layer 1 only (ple_layer_ids counts from 1)
    shards = [n for n in refs if ".ple_embedding.ngram_embedding.shard_" in n]
    assert len(shards) == cfg["split_ngram_parts"] and all(n.startswith("model.language_model.layers.1.ple.") for n in shards)
    assert len({tuple(refs[n].shape) for n in shards}) == 1
    # every bytes of the I64 constants are the transformers values
    data = stfile.read_folder(tmp_path)
    c = qwen4fake.ple_constants(cfg)
    base = "model.language_model.layers.1.ple.ple_embedding."
    assert list(struct.unpack("<4q", data[base + "ngram_heads_vocab_sizes"][2])) == c["head_sizes"]
    assert list(struct.unpack("<4q", data[base + "ngram_heads_offsets"][2])) == c["offsets"]
    assert list(struct.unpack("<3q", data[base + "layer_multipliers"][2])) == c["multipliers"]
