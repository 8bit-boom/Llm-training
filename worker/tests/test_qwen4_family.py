"""Qwen4 chat format with the REAL tokenizer-compat template (jinja only, no torch, no transformers): the system line, the thinking blocks, what the program trains on
(prompt / completion) and that it is exactly the part the template itself marks with {% generation %}."""
import json
from pathlib import Path

import pytest
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from ndforge_worker import data, families

DATA = Path(__file__).parent / "data"
OPEN, CLOSE = "\x02", "\x03"


class GenerationTag(Extension):
    """`{% generation %}...{% endgeneration %}` the way transformers' return_assistant_tokens_mask reads it: here it writes two marker characters around the span."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return [nodes.Output([nodes.Const(OPEN)], lineno=lineno), *body, nodes.Output([nodes.Const(CLOSE)], lineno=lineno)]


class Tok:
    eos_token = "<|im_end|>"

    def __init__(self, marks=False):
        def raise_exception(msg):
            raise ValueError(msg)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[GenerationTag])
        env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False)
        env.globals["raise_exception"] = raise_exception
        self.tpl = env.from_string((DATA / "qwen4_chat_template.jinja").read_text(encoding="utf-8"))
        self.marks = marks

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        assert not tokenize
        out = self.tpl.render(messages=messages, add_generation_prompt=add_generation_prompt, **kw)
        return out if self.marks else out.replace(OPEN, "").replace(CLOSE, "")


Q = {"role": "user", "content": "What is 6 times 7?"}
PLAIN = {"role": "assistant", "content": "It is 42."}
THINK = {"role": "assistant", "content": "<think>\nSix sevens: 42.\n</think>\n\nIt is 42."}
SYS = "<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n"


def test_the_family_is_known_and_asks_for_effort_off_by_default():
    f = families.family("qwen4")
    assert f["prompt_kwargs"] == {"reasoning_effort": "off"} and f["end"] == "<|im_end|>\n" and f["thinks"] and f["default_non_thinking"]
    assert families.think_kwargs("qwen4", True) == {"reasoning_effort": "high"} and families.think_kwargs("qwen4", False) == {"reasoning_effort": "off"}
    assert f["tokenizer_dir"] == "tokenizer-compat" and f["tokenizer_kwargs"] == {"sanitize_control_tokens": True}
    assert families.family("qwen3_5")["prompt_kwargs"] == {"enable_thinking": False}, "the dense families are untouched"


def test_the_system_line_is_always_written_and_the_off_prompt_ends_with_an_empty_block():
    tok = Tok()
    off = tok.apply_chat_template([Q], add_generation_prompt=True, reasoning_effort="off")
    assert off == SYS.format("off") + "<|im_start|>user\nWhat is 6 times 7?<|im_end|>\n<|im_start|>assistant\n<think></think>"
    high = tok.apply_chat_template([Q], add_generation_prompt=True, reasoning_effort="high")
    assert high.startswith(SYS.format("high")) and high.endswith("<|im_start|>assistant\n<think>")
    for effort in ("xhigh", "low"):
        assert tok.apply_chat_template([Q], add_generation_prompt=True, reasoning_effort=effort).startswith(SYS.format(effort))
    assert tok.apply_chat_template([Q], add_generation_prompt=True).startswith(SYS.format("high")), "no effort given: the template's default"


def test_a_plain_answer_is_trained_after_the_empty_block_and_equals_the_templates_own_turn():
    tok = Tok()
    prompt, full = data.render_chat_full(tok, [Q, PLAIN], "qwen4")
    assert prompt.endswith("<|im_start|>assistant\n<think></think>") and full == prompt + "It is 42.<|im_end|>\n"
    assert full == tok.apply_chat_template([Q, PLAIN], reasoning_effort="off"), "the program's row is the template's own conversation"


def test_a_reasoning_row_has_one_block_and_the_prompt_ends_where_the_thinking_starts():
    tok = Tok()
    prompt, full = data.render_chat_full(tok, [Q, THINK], "qwen4")
    assert prompt.startswith(SYS.format("high")) and prompt.endswith("<|im_start|>assistant\n<think>")
    assert full.endswith("<|im_start|>assistant\n<think>Six sevens: 42.</think>It is 42.<|im_end|>\n")
    assert full.count("<think>") == 1 and "<think></think>" not in full
    # the separate field is the same row
    p2, f2 = data.render_chat_full(tok, [Q, {"role": "assistant", "content": "It is 42.", "reasoning_content": "Six sevens: 42."}], "qwen4")
    assert (p2, f2) == (prompt, full)


def test_what_the_program_trains_on_is_what_the_template_marks_as_the_models():
    tok, marked = Tok(), Tok(marks=True)
    for rows, effort in (([Q, PLAIN], "off"), ([Q, THINK], "high")):
        prompt, full = data.render_chat_full(tok, rows, "qwen4")
        text = marked.apply_chat_template(rows[:-1] + [{**rows[-1], "reasoning_content": "Six sevens: 42.", "content": "It is 42."} if rows[-1] is THINK else rows[-1]], reasoning_effort=effort)
        assert text.count(OPEN) == 1 and text.count(CLOSE) == 1
        span = text[text.index(OPEN) + 1:text.index(CLOSE)]
        assert text.replace(OPEN, "").replace(CLOSE, "") == full
        assert full[len(prompt):] == span + "\n", (full[len(prompt):], span)         # the template's span ends at <|im_end|>; the program also trains the newline that follows it
        assert span.endswith("<|im_end|>")


def test_a_row_cannot_smuggle_a_control_token_through_the_helpers():
    # the template does not guard against it (documented in its header); the program's tokenizer is loaded with sanitize_control_tokens, which the family asks for
    assert families.family("qwen4")["tokenizer_kwargs"]["sanitize_control_tokens"] is True
    assert "sanitize_control_tokens" not in families.family("qwen3_5").get("tokenizer_kwargs", {})
