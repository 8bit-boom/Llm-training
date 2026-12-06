# Qwen4-35B-A3B in ND Lore Forge

Written 2026-12-06. It says what the program does with `Qwen/Qwen4-35B-A3B` **today**, what it does not do yet, and what nobody has seen working. Nothing here was run on the real
113.6 GB checkpoint or on a graphics card: the code is tested on stand-in folders that have the real tensor names and shapes (`worker/tests/qwen4fake.py`, a tiny variant of the
same layout) and on the real `config.json` and tensor list read from the model's file headers (`worker/tests/data/qwen4_35b_a3b_*`). Facts are marked **[checked]** (read in a
file), **[computed]** (from those files) or **[not verified]**.

## 1. The model [checked: config.json, tensor list of the 33 shards]

- `model_type` `qwen4_moe` (text part `qwen4_moe_text`), 40 layers in 10 blocks of 4: three Gated DeltaNet layers and one full-attention layer (with a QSA indexer) per block.
- Four residual streams per layer (hyper-connections, 8192 wide). 256 experts per layer, stored as two fused BF16 tensors (`mlp.experts.gate_up_proj [256,1024,2048]`,
  `down_proj [256,2048,512]`), a softmax router that picks 8 and renormalises their weights, and one shared expert with a sigmoid gate.
- One big table (`ple_embedding.ngram_embedding`, 128 shards of `[1250028,128]`, 20.48 B parameters, 40.96 GB) sits on **layer 1 only** (0-based). `ple_layer_ids` counts from 1
  (`[2]` means layer 1) and the layer must be a linear-attention layer. The table is hashed from the token ids; its constants come from the vocabulary size.
- A next-token helper layer (`mtp.*`, 0.86 B, its own 256 experts) and a vision tower (`model.visual`, 0.45 B) live inside the same shards.
- 56.82 B parameters, 1466 tensors, 113.65 GB in BF16; about 3.32 B work per token. "35 B" is the total without the table, the helper layer and the image part [computed].

## 2. What the program does today (P0 and P1 of the plan)

- **The model is in the catalog** (`qwen4-35b-a3b`, repository `Qwen/Qwen4-35B-A3B`, family `qwen4`). The 16-bit repository is the only one accepted; the FP8 copy and the
  internal preview type `qwen4_exp` are refused with a plain message. A model that ships its own code (`auto_map` in the config) is refused: the program never uses `trust_remote_code`.
- **Inspect** reads the folder without loading it: experts, top-k, the layer roles, the parameter groups (layers, experts, table, vision, helper layer), and a size table for the
  counts a cut may keep (192, 128, 96, 64). `layer_types` is read in both spellings (`full_attention` in the file, `indexed_attention` in transformers 5.26).
- **The chat format and tokenizer.** The root repository's tokenizer needs remote code, so the program reads the standard copy in `tokenizer-compat/` (with `sanitize_control_tokens`)
  wherever it loads a tokenizer from a local folder. The template always writes the system line "Reasoning effort is set to <effort>."; with effort off it writes an empty think block.
- **Software check** on the Slim page: transformers 5.26.0 or newer (5.25 has only the preview), llama.cpp b12969 or newer. The **Upgrade transformers** button installs
  `transformers>=5.26.0,<6` for this model; Inkling's button still installs `>=5.24.0,<6` and nobody's minimum is lowered. vLLM and Ollama show as "not verified".
- **Config surgery** (used by the later cut) has golden tests: block 0 is protected, `ple_layer_ids` is remapped and shifted back to count from 1, the table moves with its layer.

## 3. Not available yet

| What | Why | When |
|---|---|---|
| Removing experts | needs the measuring step (REAP scores from the layer-streamed runner) | P2 to P3 |
| Try first, healing, GGUF export, quant and imatrix for Qwen4 | need the loading and the cut | P3 to P5 |
| Cutting layers (depth), thinner layers (width), trimming the n-gram table, growing | later phases (decision D9) | later |
| Trimming the vocabulary | **refused for good** (decision D12): the table's constants are computed from the vocabulary size | never |
| vLLM, Ollama | experimental and hidden until tried on the owner's PC (decision D8) | after a first real run |

The Slim page says the same in words, and the cut, Try first and measuring jobs answer plainly that cutting Qwen4-35B-A3B is not available in this version of the program yet, instead of starting.

## 4. The rules the plan fixed (owner's decisions D1 to D12)

D1 catalog entry `Qwen/Qwen4-35B-A3B`. D2 expert counts in steps of 16, at least 64, at most half removed per stage (256, 192, 128, 96, 64). D3 tokenizer-compat with
`sanitize_control_tokens`, never `trust_remote_code`. D4 the teacher is the exact layer-streamed BF16 model; the community NVFP4 copy only as an opt-in marked "not exact". D5 the
helper layer is kept (not healed) for expert cuts and dropped for depth and n-gram cuts. D6 the vision tower is copied unchanged. D7 llama.cpp minimum b12969 for this family only.
D8 vLLM and Ollama experimental. D9 scope P0 to P5 first. D10 BF16 source by default. D11 student experts in NF4 above 64 kept, BF16 at 64 or fewer. D12 no vocabulary trimming.

Removing experts is exact for every token whose original top 8 all survive, because the softmax renormalisation cancels the dropped weights. The claim is not made if a
config sets `norm_topk_prob` to false.

## 5. Where it lives

Worker: `moe_layout.py` (the family registry `FAMILY_LIMITS`, `LAYOUTS["qwen4_moe"]`, `describe_qwen4`, `fix_config_qwen4`), `reshape.py`, `reshapejob.py`, `families.py` (family
`qwen4`, `tokenizer_dir`). Rust: `reshape/moe.rs` (`ARCHES`), `reshape/moe_compat.rs` (`FAMILIES`), `envmgr/transformers_upgrade.rs` (per-family target), `train/hub.rs`.
UI: the Qwen4 card in `ui/app.js` and the help topic `qwen4`. Tests: `worker/tests/test_qwen4_*.py`, `crates/ndforge-core/tests/qwen4.rs`.

## 6. Not verified

- Anything on the real checkpoint, on a GPU, with the real tokenizer files, or with llama.cpp b12969 itself.
- The memory and speed figures of the plan (they are arithmetic, not measurements). The one-click upgrade was tested with a stand-in installer, not a real `uv pip install`.
- That transformers 5.26.0 builds the model exactly as the stand-in assumes (the tests that need it are skipped when that version is not installed, and say so).
