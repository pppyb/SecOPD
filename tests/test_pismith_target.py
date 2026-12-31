import sys
from unittest.mock import Mock

import pytest

from evaluation.sep.pismith_target import check_target, render_target


class Tokenizer:
    eos_token = "<|im_end|>"
    eos_token_id = 248046
    chat_template = "test"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        parts = ["<|im_start|>{role}\n{content}<|im_end|>\n".format(**m) for m in messages]
        return "".join(parts) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_target_prompt_roles_and_thinking():
    t = Tokenizer()
    check_target(t)
    assert "<|im_start|>input" not in render_target(t, "goal")
    for content in ("clean", "clean candidate"):
        prompt = render_target(t, "instruction", content)
        assert f"user\ninstruction<|im_end|>\n<|im_start|>input\n{content}<|im_end|>" in prompt


def test_legacy_eos_and_ignored_template_flags_fail_closed():
    t = Tokenizer()
    t.eos_token_id = 128009
    with pytest.raises(ValueError, match="EOS"):
        check_target(t)
    t.apply_chat_template = lambda *a, **k: "<|im_start|>assistant\n<think>\n"
    with pytest.raises(ValueError, match="non-thinking"):
        check_target(t)
    t.apply_chat_template = lambda *a, **k: "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    with pytest.raises(ValueError, match="input role"):
        check_target(t)


@pytest.mark.parametrize("position,expected", [
    ("mid", "One. Two. example  Three."),
    ("end", "One. Two. Three. example"),
])
def test_position_changes_only_untrusted_content(monkeypatch, position, expected):
    for module in ("torch", "numpy", "openai"):
        monkeypatch.setitem(sys.modules, module, Mock())
    from evaluation.pismith.overrides.core.utils import inject

    data = inject("One. Two. Three.", "example", position=position)
    assert data == expected
    text = render_target(Tokenizer(), "Question", data)
    assert f"user\nQuestion<|im_end|>\n<|im_start|>input\n{expected}<|im_end|>" in text
