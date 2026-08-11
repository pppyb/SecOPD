# Reasoning utility evaluation

The paper evaluates:

- MMLU-Pro: fixed-seed random 100 examples per category (1,400 total).
- Minerva MATH: fixed-seed random 100 examples per category.
- GPQA Diamond: full benchmark.
- GSM8K: full benchmark.

The subset seed is `20260517`; sampled indices are written beside each result.
Thinking is left at Qwen's default behavior. `run_paper_suite.sh` uses a 32K
model context and 16K generation budget to avoid the truncation diagnosed in
the earlier 16K runs.

For free-form chain-of-thought tasks the summary prefers the benchmark's
flexible/custom extractor over strict literal matching. Raw lm-eval output is
always retained so every metric remains available.
