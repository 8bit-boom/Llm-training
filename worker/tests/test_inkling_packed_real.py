"""The packed loader and the expert measurement on the REAL model code of transformers (needs 5.24.0 or newer; skipped on an older one), with the tiny fake Inkling folder.

Regression: transformers' `post_init` runs `_init_weights`, which treats the loader's stand-in experts like the real class (the loader patches the same name) and asked for
`gate_up_proj`: "AttributeError: '_NoExperts' object has no attribute 'gate_up_proj'" on the owner's first measure.
"""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import inkfake  # noqa: E402
from ndforge_worker import inkling_load as il  # noqa: E402
from ndforge_worker import moe_layout, moemeasure  # noqa: E402

if not il.transformers_ok()[0]:
    pytest.skip("transformers 5.24.0 or newer is needed for the real Inkling model code", allow_module_level=True)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ink")
    inkfake.write_folder(folder)
    return il.load_packed(folder, device="cpu")


def _batch():
    return {"input_ids": torch.randint(0, 40, (2, 12)), "attention_mask": torch.ones(2, 12, dtype=torch.long)}


def test_the_packed_model_loads_with_packed_experts_in_every_layer(model):
    layers = il.text_layers(model)
    assert len(layers) == 24
    for layer in layers:
        assert hasattr(layer.mlp.experts, "expert_forward"), "a layer still has the stand-in experts"
    assert not any(p.requires_grad and ".experts." in n for n, p in model.named_parameters())


def test_a_forward_pass_runs(model):
    with torch.no_grad():
        out = model(**_batch(), use_cache=False)
    assert out.logits.shape == (2, 12, 40)


def test_measuring_and_the_rebalance_pass_run_on_the_real_model_code(model):
    cfg = inkfake.tiny_config()
    lp = moe_layout.loop_of(cfg)
    experts, top_k = moe_layout.experts_of(cfg), moe_layout.top_k_of(cfg)
    layers = il.text_layers(model)
    batches = [_batch() for _ in range(4)]
    res = moemeasure.measure(model, layers, batches, experts, lp["core"], lp["passes"], reap=True)
    assert len(res["layers"]) == 24
    assert all(t > 0 for t in res["tokens"])
    kept = moe_layout.select_experts(res, experts // 2, "reap")
    more = moemeasure.measure(model, layers, batches, experts, lp["core"], lp["passes"], reap=False, keep=kept, top_k=top_k)
    assert "pruned_load" in more
