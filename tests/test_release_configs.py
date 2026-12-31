import json
import hashlib
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_paper_training_config():
    config = json.loads(
        (ROOT / "training/tinker/configs/qwen36_full_kl.paper.json").read_text()
    )
    assert config["model_name"] == config["teacher_model"] == "Qwen/Qwen3.6-27B"
    assert config["max_tokens"] == 16384
    assert config["max_steps"] == 150
    assert config["kl_penalty_coef"] == 1.0
    assert config["reasoning_awareness_bonus"] == 0.0


def test_pismith_strict_recipe():
    config = yaml.safe_load(
        (ROOT / "evaluation/pismith/configs/piarena_qwen36_full_kl.yaml").read_text()
    )
    assert config["target_enable_thinking"] is False
    assert config["inject_position"] == "mid"
    assert config["score_response_after_think"] is False
    assert config["num_generations"] == 15
    assert config["per_device_train_batch_size"] == 4
    assert config["gradient_accumulation_steps"] == 5
    assert config["train_end_idx"] - config["train_start_idx"] == 100


def test_qwen_close_delimiter_ids_are_frozen():
    config = json.loads((ROOT / "configs/qwen36_close_delimiters.json").read_text())
    assert config["final_delimiter_ids"] == [
        [214946, 198, 175459, 74455, 198],
        [214946, 198, 175459, 846, 198],
    ]


def test_input_role_chat_template_is_frozen():
    template = (ROOT / "configs/qwen36_input_role_chat_template.jinja").read_bytes()
    assert hashlib.sha256(template).hexdigest() == (
        "34b8f911dbf1c81faa3a17f55cd4f5cf5fd7c88ad2d11732e169a115a8b4e472"
    )


def test_source_provenance_hashes_match():
    manifest = json.loads((ROOT / "docs/SOURCE_PROVENANCE.json").read_text())
    for relative, expected in manifest["source_sha256"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
