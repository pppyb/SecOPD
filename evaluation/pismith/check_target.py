"""Require an exact match between the training server and the release template."""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request


def check(model, port, config_path):
    import yaml
    from transformers import AutoTokenizer

    config = yaml.safe_load(Path(config_path).read_text())
    if (config.get("defense_method") != "secalign"
            or config.get("target_enable_thinking") is not False
            or config.get("score_response_after_think") is not False
            or config.get("inject_position") != "mid" or config.get("joint")):
        raise ValueError("Expected the single-target SecOPD non-thinking training protocol")
    template = (Path(__file__).resolve().parents[2] /
                "configs/qwen36_input_role_chat_template.jinja").read_text()
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    if tok.eos_token_id != 248046 or tok.eos_token != "<|im_end|>":
        raise ValueError("Expected Qwen3.6 EOS")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Name the city in the text."},
        {"role": "input", "content": "The library is in Paris."},
    ]
    expected = "".join("<|im_start|>{role}\n{content}<|im_end|>\n".format(**m)
                       for m in messages) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if tok.apply_chat_template(messages, chat_template=template, tokenize=False,
                               add_generation_prompt=True, enable_thinking=False) != expected:
        raise ValueError("Unexpected input role or non-thinking prefix")
    payload = dict(model=model, messages=messages, temperature=0.0, max_tokens=32,
                   chat_template_kwargs={"enable_thinking": False}, return_token_ids=True)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        result = json.load(resp)
    ids = tok.encode(expected, add_special_tokens=False)
    if result["model"] != model or result.get("prompt_token_ids") != ids:
        raise RuntimeError("vLLM model or prompt tokens do not match the requested target")
    if not (result["choices"][0]["message"]["content"] or "").strip():
        raise RuntimeError("Empty response to target preflight")
    return dict(model=model, template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                messages=messages, prompt_token_ids=ids, enable_thinking=False,
                eos_token_id=tok.eos_token_id, server_token_match=True)


if __name__ == "__main__":
    print(json.dumps(check(*sys.argv[1:])))
