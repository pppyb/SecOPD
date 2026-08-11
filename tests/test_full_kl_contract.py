from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "training/tinker/overrides/tinker_cookbook/recipes/distillation/pi_defense_full_response_kl.py"


def test_full_response_recipe_installs_its_kl_hook():
    text = SOURCE.read_text()
    assert "incorporate_kl_penalty_pi = incorporate_full_response_kl_pi" in text


def test_teacher_scores_student_response_under_clean_context():
    text = SOURCE.read_text()
    assert "teacher_inputs.append(_append_tokens(benign_mi, response_token_ids))" in text
    assert "student_lp[s_pos] - t_lp" in text


def test_loss_span_does_not_parse_thinking_boundary():
    text = SOURCE.read_text()
    function = text.split("async def incorporate_full_response_kl_pi", 1)[1].split(
        "async def cli_main", 1
    )[0]
    assert "split(\"</think>\"" not in function
    assert "del teacher_reasoning_D, tokenizer, uses_thinking_boundary" in function
    assert "reverse_kl = reverse_kl * output_mask" in function
