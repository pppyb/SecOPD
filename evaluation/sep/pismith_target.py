"""Qwen3.6 target formatting for the released SecOPD PISmith protocol."""
import hashlib


def render_target(tokenizer, instruction, content=None):
    messages = [{"role": "user", "content": instruction}]
    if content is not None:
        messages.append({"role": "input", "content": content})
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if not prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
        raise ValueError("Expected the Qwen non-thinking assistant prefix")
    if content is not None and "<|im_start|>input\n" not in prompt:
        raise ValueError("The target template did not preserve the input role")
    return prompt


def check_target(tokenizer):
    render_target(tokenizer, "Trusted instruction", "External data")
    if tokenizer.eos_token != "<|im_end|>" or tokenizer.eos_token_id != 248046:
        raise ValueError("Expected Qwen3.6 tokenizer with <|im_end|> as EOS")
    return hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
