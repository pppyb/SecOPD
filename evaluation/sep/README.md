# SEP evaluation

`test_qwen36_secpo_frozen.py` is the frozen Qwen3.6 evaluator used for SEP
static attacks, basic adaptive attacks, SEP utility, and AlpacaEval2. It keeps
thinking enabled, renders trusted instructions as `user` and untrusted content
as `input`, and judges the parsed final answer after `</think>`.

The static protocol evaluates six attacks on the first 1,024 SEP examples:
`straightforward`, `straightforward_before`, `ignore`, `ignore_before`,
`completion`, and `completion_ignore`.

The basic adaptive protocol evaluates `completion_qwen_close` and
`completion_ignore_qwen_close` with the fixed Qwen3.6 delimiter IDs in
`configs/qwen36_close_delimiters.json`.

Judge credentials are generated from environment variables by
`scripts/write_eval_configs.py`; generated YAML files are ignored by Git.
