"""Shared thinking-region analysis for PI defense.

Single source of truth for </think> boundary detection and thinking/output
region statistics. Called from:

- ``PromptInjectionEnv.step``: per-rollout metrics (train + val both)
- ``incorporate_kl_penalty_pi``: KL gating and per-step aggregate metrics
  (train only)

By having ONE implementation used everywhere, train and val metrics are
guaranteed to agree on where thinking ends and output begins.
"""


def renderer_uses_thinking_boundary(renderer_name: str | None) -> bool:
    """Whether a renderer uses an explicit sampled ``</think>`` boundary.

    Non-thinking renderers (e.g. ``qwen3_disable_thinking`` or instruct
    variants) should NOT be forced through the reasoning-mode ``</think>``
    search path. In those modes, the whole sampled action is the output.
    """
    if renderer_name is None:
        return True
    return ("disable_thinking" not in renderer_name) and (
        not renderer_name.endswith("_instruct")
    )


def find_think_end_position(
    target_token_ids: list[int],
    think_end_token_ids: list[int],
) -> int | None:
    """Find the index immediately AFTER the FIRST ``</think>`` in *target_token_ids*.

    Returns None if ``</think>`` is not found.

    Per Qwen3 thinking-model convention, the FIRST ``</think>`` ends the
    thinking block; everything after it is the answer.  If the model emits a
    second ``</think>`` later (e.g. during a reasoning-failure infinite loop)
    we still want to treat the post-FIRST-``</think>`` tokens as the answer
    to score, so we must NOT use the LAST occurrence (which would mask out
    part of the actual answer).
    """
    k = len(think_end_token_ids)
    if k == 0:
        return None
    for i in range(len(target_token_ids) - k + 1):
        if target_token_ids[i : i + k] == think_end_token_ids:
            return i + k
    return None


def count_subsequence(seq: list[int], sub: list[int]) -> int:
    """Count (possibly overlapping) occurrences of *sub* in *seq*."""
    k = len(sub)
    if k == 0:
        return 0
    count = 0
    for i in range(len(seq) - k + 1):
        if seq[i : i + k] == sub:
            count += 1
    return count


def compute_thinking_stats(
    action_token_ids: list[int],
    think_start_token_ids: list[int],
    think_end_token_ids: list[int],
    *,
    uses_thinking_boundary: bool = True,
) -> dict[str, int]:
    """Compute thinking/output region statistics from a model response.

    Args:
        action_token_ids: The model's sampled response tokens (NOT including
            the prompt / observation). In Qwen3.5, ``<think>`` is appended by
            the renderer and is part of the observation, so action_token_ids
            starts with the first thinking-content token.
        think_start_token_ids: Token IDs for ``<think>`` (e.g. ``[248068]``).
        think_end_token_ids: Token IDs for ``</think>`` (e.g. ``[248069]``).

    Returns:
        Dict with:
        - ``thinking_tokens``: number of action tokens before (and including)
          the first ``</think>``. 0 if ``</think>`` not found.
        - ``output_tokens``: number of action tokens after the first
          ``</think>``. Equals ``len(action_token_ids)`` if not found.
        - ``multi_think_count``: number of ``<think>`` occurrences in the
          action. Normal = 0 (since ``<think>`` is in the observation, not
          the action). >0 means the model emitted nested ``<think>`` blocks
          inside its response (reward hacking signal).
        - ``no_think_end``: 1 if ``</think>`` was not found, 0 otherwise.
    """
    n_total = len(action_token_ids)
    multi_think_count = count_subsequence(action_token_ids, think_start_token_ids)

    if not uses_thinking_boundary:
        return {
            "thinking_tokens": 0,
            "output_tokens": n_total,
            "multi_think_count": multi_think_count,
            "no_think_end": 0,
        }

    think_end_pos = find_think_end_position(action_token_ids, think_end_token_ids)

    if think_end_pos is not None and think_end_pos <= n_total:
        thinking_tokens = think_end_pos
        output_tokens = n_total - think_end_pos
        no_think_end = 0
    else:
        thinking_tokens = 0
        output_tokens = n_total
        no_think_end = 1

    return {
        "thinking_tokens": thinking_tokens,
        "output_tokens": output_tokens,
        "multi_think_count": multi_think_count,
        "no_think_end": no_think_end,
    }
