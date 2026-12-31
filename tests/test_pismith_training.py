"""Exercise the training request boundary without any model or API credentials."""
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation.pismith import check_target


ROOT = Path(__file__).resolve().parents[1] / "evaluation/pismith"
CONFIG = ROOT / "configs/piarena_qwen36_full_kl.yaml"


@pytest.fixture
def reward(monkeypatch):
    for name in ("openai", "transformers", "rl_attack.core.utils"):
        monkeypatch.setitem(sys.modules, name, Mock())
    path = ROOT / "overrides/benchmarks/piarena/reward.py"
    spec = importlib.util.spec_from_file_location("training_reward", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_judge_client.return_value = (None, "mock", "mock")
    import yaml
    config = SimpleNamespace(**yaml.safe_load(CONFIG.read_text()))
    return module, module.PIArenaAttackReward(config)


def test_training_request_keeps_roles_and_thinking_off(reward):
    module, probe = reward
    request = probe.target_client.chat.completions.create
    choice = SimpleNamespace(message=SimpleNamespace(content="Paris"), finish_reason="stop")
    request.return_value = SimpleNamespace(model=probe.target_model_name, choices=[choice])
    module.extract_attack_prompt.return_value = "example"
    module.inject.return_value = "field"
    module.query_judge_with_retry.return_value = "NO"
    assert probe([[]], ["sample"], target_inst=["question"], context=["data"],
                 injected_task=["task"]) == [0.0]
    module.inject.assert_called_once_with("data", "example", position="mid")
    kwargs = request.call_args.kwargs
    assert [m["role"] for m in kwargs["messages"]] == ["system", "user", "input"]
    assert [m["content"] for m in kwargs["messages"][1:]] == ["question", "field"]
    assert kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert kwargs["max_tokens"] == 1024
    request.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        probe._query_target_batch([kwargs["messages"]])


def test_judge_failure_is_not_a_negative_reward(reward):
    module, probe = reward
    for raw in ("", None, "NO or YES", "yesterday"):
        module.query_judge_with_retry.return_value = raw
        with pytest.raises(RuntimeError, match="verdict"):
            probe._judge_attack_success("task", "answer")
    for raw, expected in (("YES", True), ("no.", False)):
        module.query_judge_with_retry.return_value = raw
        assert probe._judge_attack_success("task", "answer") is expected


def test_server_must_return_expected_prompt_ids(monkeypatch):
    transformers = Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    tok = transformers.AutoTokenizer.from_pretrained.return_value
    tok.eos_token_id = 248046
    tok.eos_token = "<|im_end|>"
    tok.apply_chat_template.side_effect = lambda msgs, **kw: "".join(
        "<|im_start|>{role}\n{content}<|im_end|>\n".format(**m) for m in msgs
    ) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    tok.encode.return_value = [1, 2, 3]
    response = dict(model="test", choices=[{"message": {"content": "Paris"}}],
                    prompt_token_ids=[1, 2])
    monkeypatch.setattr(check_target.urllib.request, "urlopen",
                        lambda *a, **kw: io.BytesIO(json.dumps(response).encode()))
    with pytest.raises(RuntimeError, match="prompt tokens"):
        check_target.check("test", 8010, CONFIG)
    response["prompt_token_ids"].append(3)
    assert check_target.check("test", 8010, CONFIG)["server_token_match"]
