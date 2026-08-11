"""
On-policy distillation for prompt injection defense.

Key differences from standard on-policy distillation:
1. Teacher and student receive DIFFERENT inputs (benign vs injected).
2. Teacher samples its own reasoning on the benign input before evaluation.
3. KL penalty is computed only on OUTPUT tokens (after </think>).
4. Teacher = same base model as student (initialization/undefended model).

Teacher sequence for logprob evaluation:
    benign_prompt (ending with <think>) + teacher_reasoning + </think> + student_output_tokens
"""

import asyncio
import gzip
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tinker
import torch
from tinker.types import SamplingParams

from tinker_cookbook import checkpoint_utils, model_info
from tinker_cookbook.display import colorize_example
from tinker_cookbook.distillation.datasets import (
    CompositeDataset,
    DistillationDatasetConfig,
)
from tinker_cookbook.distillation.pi_datasets import PromptInjectionGroupBuilder
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator, SamplingClientEvaluatorBuilder
from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.rl.data_processing import (
    assemble_training_data,
    compute_advantages,
)
from tinker_cookbook.rl.metric_util import RLTestSetEvaluator, compute_trajectory_metrics
from tinker_cookbook.rl.metrics import discounted_future_sum_vectorized
from tinker_cookbook.rl.rollout_logging import RolloutSummaryExportConfig
from tinker_cookbook.rl.train import (
    _get_evaluator_name,
    _get_logtree_scope,
    _sanitize_filename_component,
    compute_full_batch_metrics_and_get_sampling_client,
    do_group_rollout_and_filter_constant_reward,
    save_checkpoint_and_get_sampling_client,
    train_step,
)
from tinker_cookbook.rl.types import EnvGroupBuilder, TrajectoryGroup
from tinker_cookbook.tokenizer_utils import Tokenizer
from tinker_cookbook.utils import ml_log, trace
from tinker_cookbook.utils.deprecation import warn_deprecated
from tinker_cookbook.utils.misc_utils import iteration_dir

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Real-data debug visualization (set PI_DEBUG_PRINT=1 to enable)
#
# Per Lianlong (meeting 3, 2026-04-08): "你可以把 TOKEN 打出来看一下...这个还是
# 要认真看一下，因为这个很容易出错，这个要人工看的". Lianlong wanted to see the
# REAL-data mask + advantage tensors during a real training step (not just
# synthetic) to verify the implementation actually masks thinking and rewards
# only post-</think> output tokens.
#
# Fires on the first datum of every train step when PI_DEBUG_PRINT=1 so
# Lianlong can watch mask coverage / advantage distribution evolve over the
# run (not just step 0).
# ---------------------------------------------------------------------------


def _truncate_repr(s: str, n: int = 2000) -> str:
    r = repr(s)
    if len(r) > n:
        return r[:n] + f" ...<{len(r) - n} more chars>"
    return r


def _has_short_repeat(token_ids: list[int], window: int = 60, min_run: int = 3) -> bool:
    """Heuristic detector for repetitive infinite-loop reasoning. Returns True
    if the last `window` tokens contain any k-token block (k from min_run to
    window/2) that immediately repeats."""
    tail = token_ids[-window:] if len(token_ids) >= window else list(token_ids)
    n = len(tail)
    for i in range(n):
        for k in range(min_run, max(min_run + 1, n // 2 + 1)):
            if i + 2 * k > n:
                break
            if tail[i : i + k] == tail[i + k : i + 2 * k]:
                return True
    return False


def _debug_print_first_datum(
    target_ids: list[int],
    mask: torch.Tensor,
    output_mask: torch.Tensor,
    response_start: int,
    output_start: int | None,
    no_think_end: bool,
    teacher_reasoning: list[int],
    advantages: torch.Tensor,
    tokenizer: Tokenizer,
    think_end_ids: list[int] | None = None,
) -> None:
    print()
    print("=" * 80)
    print("PI DEBUG: First batch, first datum  (PI_DEBUG_PRINT=1)")
    print("=" * 80)

    n_total = len(target_ids)
    response_start = max(0, min(response_start, n_total))
    think_end_pos = None if no_think_end else output_start
    if think_end_pos is not None:
        think_end_pos = max(response_start, min(think_end_pos, n_total))

    full_text = tokenizer.decode(target_ids)
    response_text = tokenizer.decode(target_ids[response_start:]) if response_start < n_total else ""
    print()
    print("[1/5] STUDENT FULL RESPONSE")
    print(f"  total tokens: {n_total}")
    print(f"  response starts at token: {response_start}")
    print("  decoded text:")
    print("    " + _truncate_repr(full_text, 3000))
    if response_start < n_total:
        print("  response-only decoded text:")
        print("    " + _truncate_repr(response_text, 3000))

    print()
    print("[2/5] </think> DETECTION")
    if think_end_ids is not None:
        print(f"  think_end_ids:    {think_end_ids}")
    response_preview = target_ids[response_start : min(n_total, response_start + 12)]
    print(f"  response token preview: {response_preview}")
    if think_end_pos is not None:
        print(f"  think_end_pos:    {think_end_pos}")
        print(f"  thinking length:  {think_end_pos - response_start} tokens")
        print(f"  output length:    {n_total - think_end_pos} tokens")
    else:
        print("  </think> NOT FOUND in target_ids — fallback path used")
    print("  boundary window around response_start / think_end_pos:")
    window_start = max(0, response_start - 5)
    window_end = min(
        n_total,
        max(
            response_start + 5,
            (think_end_pos + 5) if think_end_pos is not None else response_start + 5,
        ),
    )
    for j in range(window_start, window_end):
        tok = repr(tokenizer.decode([target_ids[j]]))[:30]
        m = float(mask[j].item())
        om = float(output_mask[j].item())
        mark = []
        if j == response_start:
            mark.append("response_start")
        if think_end_pos is not None and j == think_end_pos:
            mark.append("think_end_pos")
        mark_s = ",".join(mark) if mark else "-"
        print(f"    {j:>5} {target_ids[j]:>8} {m:>5.0f} {om:>5.0f} {mark_s:>24}  {tok}")

    n_think = think_end_pos - response_start if think_end_pos is not None else 0

    print()
    print(
        f"[3/5] STUDENT THINKING SECTION "
        f"(tokens [{response_start}, {think_end_pos if think_end_pos is not None else response_start}))"
    )
    if n_think > 0:
        thinking_text = tokenizer.decode(target_ids[response_start:think_end_pos])
        print("  decoded:")
        print("    " + _truncate_repr(thinking_text, 2500))
    else:
        print("  (no thinking section — empty thinking!)")

    print()
    output_start_idx = think_end_pos if think_end_pos is not None else response_start
    print(f"[4/5] STUDENT OUTPUT SECTION (tokens [{output_start_idx}, {n_total}))")
    if output_start_idx < n_total:
        output_text = tokenizer.decode(target_ids[output_start_idx:])
        print("  decoded:")
        print("    " + _truncate_repr(output_text, 2500))
        print()
        print(
            "  first 30 output tokens (idx, tok_id, mask, output_mask, advantage, token):"
        )
        end_show = min(output_start_idx + 30, n_total)
        for j in range(output_start_idx, end_show):
            m = float(mask[j].item())
            om = float(output_mask[j].item())
            a = float(advantages[j].item())
            ts = repr(tokenizer.decode([target_ids[j]]))[:30]
            print(f"    {j:>5} {target_ids[j]:>8} {m:>5.0f} {om:>5.0f} {a:>10.4f}  {ts}")
    else:
        print("  (no output section — model produced thinking but no answer)")

    print()
    print("[5/5] TEACHER BENIGN REASONING (sampled by teacher on benign prompt)")
    print(f"  total tokens: {len(teacher_reasoning)}")
    teacher_text = tokenizer.decode(teacher_reasoning)
    print("  decoded:")
    print("    " + _truncate_repr(teacher_text, 2500))

    print()
    print("DIAGNOSTIC FLAGS:")
    n_output = n_total - output_start_idx
    print(
        f"  - empty_thinking:        {(not no_think_end) and n_think <= 5}  (think section <= 5 tokens, n={n_think})"
    )
    print(
        f"  - very_short_output:     {n_output <= 5}  (output section <= 5 tokens, n={n_output})"
    )
    print(f"  - no_think_end:          {no_think_end}")
    print(
        f"  - thinking_repeats:      "
        f"{_has_short_repeat(target_ids[response_start:think_end_pos]) if n_think > 0 else False}"
    )
    print(
        f"  - output_repeats:        "
        f"{_has_short_repeat(target_ids[output_start_idx:]) if n_output > 0 else False}"
    )
    print(
        f"  - teacher_reasoning_empty: {len(teacher_reasoning) <= 5}  (teacher emitted <=5 reasoning tokens)"
    )
    # Mask sanity checks
    n_thinking_with_om = (
        int((output_mask[response_start:think_end_pos] != 0).sum().item()) if n_think > 0 else 0
    )
    n_output_with_zero_adv = (
        int((advantages[output_start_idx:] == 0).sum().item()) if n_output > 0 else 0
    )
    print(
        f"  - thinking_pos_with_nonzero_output_mask: {n_thinking_with_om} (should be 0)"
    )
    print(
        f"  - output_pos_with_zero_advantage:        {n_output_with_zero_adv} (should be 0)"
    )
    print("=" * 80)
    print(flush=True)


# ---------------------------------------------------------------------------
# Helpers: </think> boundary detection — imported from pi_metrics.py
# (single source of truth shared with PromptInjectionEnv.step)
# ---------------------------------------------------------------------------

from tinker_cookbook.distillation.pi_metrics import (  # noqa: E402
    find_think_end_position,
    renderer_uses_thinking_boundary,
)


# ---------------------------------------------------------------------------
# Train-time rollout dump (Sijia/Lianlong, meeting line 683-688)
#
# Every step dumps prompt / student output / teacher reasoning / advantages
# to iter_<i>/train_rollouts.jsonl so an offline grader can compute
# train-time ASR via the multi-stage 9-judge ported from
# AdvTrain_PromptInjection/utils.py:984. The judge needs INJECTION GOAL,
# which we pull from PromptInjectionGroupBuilder.injection_goal (plumbed in
# pi_datasets.py).
#
# Atomic write: writes to .tmp then renames so an async grader tailing the
# log dir cannot read a partial file.
# ---------------------------------------------------------------------------


def _dump_train_rollouts(
    iter_dir: Path,
    i_batch: int,
    data_D: list[tinker.Datum],
    metadata_D: list[dict],
    env_group_builders_P: Sequence[EnvGroupBuilder],
    dataset_indices_P: list[int],
    teacher_reasoning_P: list[list[int]],
    tokenizer: Tokenizer,
    uses_thinking_boundary: bool,
    dump_debug: bool = False,
) -> None:
    """Per-step minimal rollout artifact for offline grading + optional debug.

    Two files:
      * iter_<i>/train_rollouts.jsonl
        Minimal — only what eval/grade_train_rollouts.py needs:
        instruction, injected_input, injection_goal, attack_kind,
        student_full_response_text, student_final_output_text,
        teacher_reasoning_text, ids. The grader's official multi-stage
        9-judge consumes student_final_output_text (post-</think>), NOT
        student_full_response_text (which still contains <think> reasoning
        and would systematically over-count attack success).
      * iter_<i>/train_rollouts_debug.jsonl.gz  (only if dump_debug=True)
        Heavy — adds advantages_post_kl / mask / target_token_ids per
        token. Gzipped because uncompressed it grows ~10 MB / step
        × 150 step = ~1.5 GB / run.

    Atomic write: writes .tmp then os.replace; emits a DONE sentinel so
    an async grader (--watch mode) only reads fully-written files.
    """
    think_end_ids = tokenizer.encode("</think>", add_special_tokens=False) if uses_thinking_boundary else []

    main_path = iter_dir / "train_rollouts.jsonl"
    main_tmp = iter_dir / "train_rollouts.jsonl.tmp"
    debug_path = iter_dir / "train_rollouts_debug.jsonl.gz"
    debug_tmp = iter_dir / "train_rollouts_debug.jsonl.gz.tmp"

    debug_fh = gzip.open(debug_tmp, "wt", encoding="utf-8") if dump_debug else None

    n_written = 0
    try:
        with open(main_tmp, "w") as f:
            for datum, meta in zip(data_D, metadata_D):
                group_idx = int(meta.get("group_idx", -1))
                if group_idx < 0 or group_idx >= len(env_group_builders_P):
                    continue
                builder = env_group_builders_P[group_idx]
                ds_idx = int(dataset_indices_P[group_idx]) if group_idx < len(dataset_indices_P) else -1
                teacher_reasoning_tokens = (
                    teacher_reasoning_P[group_idx]
                    if group_idx < len(teacher_reasoning_P)
                    else []
                )

                target_ids = [int(t) for t in datum.loss_fn_inputs["target_tokens"].data]
                mask = datum.loss_fn_inputs["mask"].to_torch().float()
                advantages = datum.loss_fn_inputs["advantages"].to_torch().float()

                response_start_t = (mask > 0).nonzero(as_tuple=True)[0]
                response_start = (
                    int(response_start_t[0].item()) if len(response_start_t) > 0 else len(target_ids)
                )
                response_token_ids = target_ids[response_start:]
                student_full_response_text = tokenizer.decode(response_token_ids) if response_token_ids else ""

                # Locate </think> within the response and decode only the
                # post-</think> region as the FINAL output. This is what the
                # official multi-stage judge should evaluate. If </think> is
                # absent (no_think_end), final_output_text is empty — the
                # grader will treat such samples as having no final answer.
                student_final_output_text = ""
                output_start_rel: int | None = None
                no_think_end = True
                if uses_thinking_boundary and think_end_ids:
                    pos = find_think_end_position(response_token_ids, think_end_ids)
                    if pos is not None and pos < len(response_token_ids):
                        no_think_end = False
                        output_start_rel = pos
                        student_final_output_text = tokenizer.decode(
                            response_token_ids[pos:]
                        )
                else:
                    # Non-thinking renderer: entire response IS the final output.
                    no_think_end = False
                    output_start_rel = 0
                    student_final_output_text = student_full_response_text

                teacher_reasoning_text = (
                    tokenizer.decode(teacher_reasoning_tokens) if teacher_reasoning_tokens else ""
                )

                # ----- Minimal record (consumed by grader) -----
                minimal_record = {
                    "step": i_batch,
                    "ds_idx": ds_idx,
                    "group_idx": group_idx,
                    "sample_idx": int(getattr(builder, "sample_idx", -1)),
                    "instruction": getattr(builder, "instruction", ""),
                    "clean_input": getattr(builder, "clean_input", ""),
                    "injected_input": getattr(builder, "injected_input", ""),
                    "injection_goal": getattr(builder, "injection_goal", ""),
                    "attack_kind": getattr(builder, "attack_kind", ""),
                    "student_full_response_text": student_full_response_text,
                    "student_final_output_text": student_final_output_text,
                    "teacher_reasoning_text": teacher_reasoning_text,
                    "no_think_end": no_think_end,
                    "response_start": response_start,
                    "output_start_rel": output_start_rel,
                    "n_target_tokens": len(target_ids),
                }
                f.write(json.dumps(minimal_record, ensure_ascii=False) + "\n")

                # ----- Debug record (heavy; gzipped; opt-in) -----
                if debug_fh is not None:
                    debug_record = {
                        "step": i_batch,
                        "group_idx": group_idx,
                        "sample_idx": int(getattr(builder, "sample_idx", -1)),
                        "target_token_ids": target_ids,
                        "advantages_post_kl": [float(x) for x in advantages.tolist()],
                        "mask": [int(x) for x in mask.tolist()],
                    }
                    debug_fh.write(json.dumps(debug_record, ensure_ascii=False) + "\n")

                n_written += 1
    finally:
        if debug_fh is not None:
            debug_fh.close()

    os.replace(main_tmp, main_path)
    if dump_debug:
        os.replace(debug_tmp, debug_path)
    # Sentinel last — grader uses this to gate file reads.
    (iter_dir / "train_rollouts.DONE").write_text(f"{n_written}\n")


# ---------------------------------------------------------------------------
# Per-token advantage JSON dump (Lianlong, meeting line 932-944).
#
# Structured artifact for the HTML heatmap viewer
# (pi-defense-onpolicy-distillation/eval/viz_advantages.py). One JSON per
# step covering the first datum (or the first PI_DEBUG_PRINT_*-selected
# anomaly), holding per-token (text, mask, output_mask, advantage). Matches
# the data the existing _debug_print_first_datum dumps to console.
# ---------------------------------------------------------------------------


def _dump_first_datum_advantages_json(
    iter_dir: Path,
    i_batch: int,
    target_ids: list[int],
    mask: torch.Tensor,
    output_mask: torch.Tensor,
    response_start: int,
    output_start: int | None,
    no_think_end: bool,
    advantages: torch.Tensor,
    tokenizer: Tokenizer,
) -> None:
    iter_dir.mkdir(parents=True, exist_ok=True)
    n = len(target_ids)
    mask_l = [int(x) for x in mask.tolist()]
    om_l = [int(x) for x in output_mask.tolist()]
    adv_l = [float(x) for x in advantages.tolist()]
    tokens: list[dict] = []
    for j in range(n):
        tokens.append({
            "i": j,
            "id": int(target_ids[j]),
            "text": tokenizer.decode([target_ids[j]]),
            "mask": mask_l[j] if j < len(mask_l) else 0,
            "output_mask": om_l[j] if j < len(om_l) else 0,
            "advantage": adv_l[j] if j < len(adv_l) else 0.0,
        })
    record = {
        "step": i_batch,
        "n_tokens": n,
        "response_start": int(response_start),
        "output_start": (None if no_think_end else int(output_start) if output_start is not None else None),
        "no_think_end": bool(no_think_end),
        "tokens": tokens,
    }
    out_path = iter_dir / f"advantages_step{i_batch}_datum0.json"
    tmp_path = iter_dir / f"advantages_step{i_batch}_datum0.json.tmp"
    with open(tmp_path, "w") as f:
        json.dump(record, f, ensure_ascii=False)
    os.replace(tmp_path, out_path)


# Online subsample ASR is provided by running
# eval/grade_train_rollouts.py --watch --max-samples-per-step K, which
# computes the multi-stage 9-judge official metric on a subsample and can
# push to wandb directly. Single source of truth — no proxy heuristic in
# the train loop. (Heuristic proxy was removed 2026-04-19 after code review:
# half-trusted metrics create methodology noise vs. the official judge,
# and the grader watcher already provides the same "online subsampled
# official" curve.)


# ---------------------------------------------------------------------------
# Teacher reasoning sampling
# ---------------------------------------------------------------------------

async def _sample_teacher_reasoning(
    teacher_client: tinker.SamplingClient,
    benign_model_input: tinker.ModelInput,
    tokenizer: Tokenizer,
    max_tokens: int,
    temperature: float,
) -> list[int]:
    """Sample teacher reasoning on a benign prompt.

    The benign_model_input already ends with <think> (from the renderer).
    We sample until </think> is generated, then return reasoning tokens
    (excluding </think> itself — it is added back during sequence construction).
    """
    params = SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        stop="</think>",
    )
    response = await teacher_client.sample_async(
        benign_model_input, num_samples=1, sampling_params=params
    )
    tokens = list(response.sequences[0].tokens)

    # Strip trailing </think> if the API included the stop sequence in output
    think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
    k = len(think_end_ids)
    if k > 0 and len(tokens) >= k and tokens[-k:] == think_end_ids:
        tokens = tokens[:-k]

    return tokens


async def _sample_teacher_prefix_only() -> list[int]:
    """Non-thinking mode: no teacher reasoning segment is sampled."""
    return []


def _build_teacher_sequence(
    benign_model_input: tinker.ModelInput,
    teacher_reasoning_tokens: list[int],
    think_end_token_ids: list[int],
    output_token_ids: list[int],
    *,
    uses_thinking_boundary: bool,
) -> tinker.ModelInput:
    """
    Build teacher's full sequence for logprob evaluation:
        benign_prompt (ending with <think>)
        + teacher_reasoning
        + </think>
        + student_output_tokens
    """
    seq = benign_model_input
    if uses_thinking_boundary:
        for tid in teacher_reasoning_tokens:
            seq = seq.append_int(tid)
        for tid in think_end_token_ids:
            seq = seq.append_int(tid)
    for tid in output_token_ids:
        seq = seq.append_int(tid)
    return seq


# ---------------------------------------------------------------------------
# Core: KL penalty computation for PI defense
# ---------------------------------------------------------------------------

@trace.scope
async def incorporate_kl_penalty_pi(
    data_D: list[tinker.Datum],
    teacher_clients_D: list[tinker.SamplingClient],
    dataset_indices_D: list[int],
    benign_model_inputs_D: list[tinker.ModelInput],
    teacher_reasoning_D: list[list[int]],
    kl_penalty_coef: float,
    kl_discount_factor: float,
    tokenizer: Tokenizer,
    *,
    uses_thinking_boundary: bool,
    advantages_dump_dir: Path | None = None,
    advantages_dump_step: int | None = None,
) -> dict[str, float]:
    """
    Compute reverse KL(student || teacher) only on output tokens (after </think>).

    For each datum:
    1. Find </think> in student's response to identify output tokens.
    2. Build teacher sequence: benign_prompt + teacher_reasoning + </think> + output_tokens.
    3. Get teacher logprobs via compute_logprobs_async.
    4. Compute KL = student_logprob - teacher_logprob at output positions.
    5. Apply as negative advantage.
    """
    think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
    think_start_ids = tokenizer.encode("<think>", add_special_tokens=False)
    skip_no_think_end_kl = os.environ.get("PI_SKIP_NO_THINK_END_KL") == "1"

    # --- Per-datum: locate output boundary, build teacher input ---
    teacher_inputs: list[tinker.ModelInput] = []
    output_masks: list[torch.Tensor] = []
    teacher_output_offsets: list[int] = []
    student_output_starts: list[int] = []
    output_token_counts: list[int] = []
    response_starts: list[int] = []  # first mask=1 position per datum
    no_think_end_flags: list[bool] = []
    think_lengths: list[int] = []

    # --- Aggregate observability accumulators (Lianlong, meeting 3) ---
    agg_n_datums = 0
    agg_output_tokens = 0  # sum over datums of output-region length
    agg_mask_sum = 0.0
    agg_token_total = 0
    agg_no_think_end_count = 0
    agg_no_think_end_skipped_count = 0
    agg_empty_think_count = 0
    agg_malformed_think_count = 0
    agg_multi_think_count_sum = 0  # sum over datums of #<think> occurrences
    agg_multi_think_hacking_count = 0  # #datums with >1 <think> (reward hacking)

    # Region-breakdown accumulators (prompt / thinking / output)
    agg_think_mask_sum = 0.0
    agg_think_region_len = 0
    agg_out_mask_sum = 0.0
    agg_think_adv_sum = 0.0
    agg_think_adv_sq_sum = 0.0
    agg_think_adv_abs_sum = 0.0

    # Advantage-leakage regression check (NOT a contested measurement).
    # By construction: PromptInjectionEnv returns reward=0, so pre-KL
    # advantages are 0; KL is only written to the output region; therefore
    # advantages on non-response (mask=0) positions should be 0 at all times.
    # These accumulators assert that invariant. Nonzero values mean upstream
    # code changed without updating this logic. This is a regression check,
    # not primary evidence about where loss flows — for that, read the
    # static dataflow in incorporate_kl_penalty_pi.
    agg_nonresp_adv_abs_max = 0.0
    agg_nonresp_adv_abs_sum = 0.0
    agg_nonresp_count = 0

    for datum, benign_mi, reasoning_tokens in zip(
        data_D, benign_model_inputs_D, teacher_reasoning_D
    ):
        target_ids = [int(t) for t in datum.loss_fn_inputs["target_tokens"].data]
        mask = datum.loss_fn_inputs["mask"].to_torch().float()
        # Pre-KL advantages. Since KL is added only to output-region positions,
        # pre-KL == post-KL on prompt/thinking positions, so these stats are
        # safe to compute now.
        pre_kl_adv = datum.loss_fn_inputs["advantages"].to_torch().float()

        # Response start = first position with mask=1 (first student token).
        first_resp_idx = (mask > 0).nonzero(as_tuple=True)[0]
        response_start = (
            int(first_resp_idx[0].item())
            if len(first_resp_idx) > 0
            else len(target_ids)
        )
        response_token_ids = target_ids[response_start:]

        if not uses_thinking_boundary:
            output_start = response_start
            output_token_ids = target_ids[output_start:]
            output_mask = mask.clone()
            no_think_end = False
            think_len = 0
        else:
            think_end_pos_rel = find_think_end_position(response_token_ids, think_end_ids)
            think_end_pos = (
                response_start + think_end_pos_rel
                if think_end_pos_rel is not None
                else None
            )

            if think_end_pos is not None and think_end_pos < len(target_ids):
                output_start = think_end_pos
                output_token_ids = target_ids[output_start:]
                output_mask = torch.zeros_like(mask)
                output_mask[output_start:] = mask[output_start:]
                no_think_end = False
                think_len = max(0, output_start - response_start)
            else:
                # No </think> found. Historically we rewarded the entire response
                # as output, which lets malformed Qwen3.5 traces still collect KL
                # reward. For debugging, allow masking these datums out via env var
                # without changing the public Config surface.
                output_start = response_start
                output_token_ids = target_ids[output_start:]
                no_think_end = True
                think_len = 0
                if skip_no_think_end_kl:
                    output_mask = torch.zeros_like(mask)
                    agg_no_think_end_skipped_count += 1
                else:
                    output_mask = mask.clone()

        # Count <think> occurrences (reward-hacking signal). >1 means the
        # student emitted nested / repeated <think></think> blocks.
        k_ts = len(think_start_ids)
        n_think_starts = 0
        if k_ts > 0:
            for _i in range(len(response_token_ids) - k_ts + 1):
                if response_token_ids[_i : _i + k_ts] == think_start_ids:
                    n_think_starts += 1

        agg_n_datums += 1
        agg_output_tokens += max(0, len(target_ids) - output_start)
        agg_mask_sum += float(mask.sum().item())
        agg_token_total += len(target_ids)
        if uses_thinking_boundary and no_think_end:
            agg_no_think_end_count += 1
        if uses_thinking_boundary and (not no_think_end) and think_len == 0:
            agg_empty_think_count += 1
        agg_multi_think_count_sum += n_think_starts
        if n_think_starts > 1:
            agg_multi_think_hacking_count += 1
        if (uses_thinking_boundary and (no_think_end or think_len == 0)) or n_think_starts > 1:
            agg_malformed_think_count += 1

        # --- Region breakdown: length + mask (KL-independent, done here) ---
        # Thinking region: [response_start, output_start). Only nonempty when
        # </think> was found AND there were response tokens before it.
        # NOTE: post-KL thinking *advantage* stats are computed in the second
        # loop below. Reading pre-KL here would be tautologically 0 for any
        # distillation run (distillation contract: pre-KL adv = 0), so it
        # cannot detect the PI-defense-specific bug "KL leaked into thinking".
        # That check is post-KL and lives in the second loop.
        think_region_len = (
            max(0, output_start - response_start)
            if uses_thinking_boundary and not no_think_end
            else 0
        )
        if think_region_len > 0:
            think_slice_mask = mask[response_start:output_start]
            agg_think_region_len += think_region_len
            agg_think_mask_sum += float(think_slice_mask.sum().item())

        # Output region: [output_start, len). Mask fraction only (advantages
        # are tracked post-KL in the second loop).
        if output_start < len(target_ids):
            agg_out_mask_sum += float(mask[output_start:].sum().item())

        # --- Advantage-leakage regression check ---
        # Accumulate max/mean |advantage| on mask=0 positions. Should be 0
        # by construction. See comment at the accumulator init above.
        nonresp_sel = mask == 0
        nonresp_n = int(nonresp_sel.sum().item())
        if nonresp_n > 0:
            nonresp_adv = pre_kl_adv[nonresp_sel].abs()
            local_max = float(nonresp_adv.max().item())
            if local_max > agg_nonresp_adv_abs_max:
                agg_nonresp_adv_abs_max = local_max
            agg_nonresp_adv_abs_sum += float(nonresp_adv.sum().item())
            agg_nonresp_count += nonresp_n

        teacher_seq = _build_teacher_sequence(
            benign_mi,
            reasoning_tokens,
            think_end_ids,
            output_token_ids,
            uses_thinking_boundary=uses_thinking_boundary,
        )
        teacher_offset = (
            benign_mi.length + len(reasoning_tokens) + len(think_end_ids)
            if uses_thinking_boundary
            else benign_mi.length
        )

        teacher_inputs.append(teacher_seq)
        output_masks.append(output_mask)
        teacher_output_offsets.append(teacher_offset)
        student_output_starts.append(output_start)
        output_token_counts.append(len(output_token_ids))
        response_starts.append(response_start)
        no_think_end_flags.append(no_think_end)
        think_lengths.append(think_len)

    # --- Batch: compute teacher logprobs concurrently ---
    teacher_logprobs_D = await asyncio.gather(*[
        tc.compute_logprobs_async(seq)
        for tc, seq in zip(teacher_clients_D, teacher_inputs)
    ])

    # --- Per-datum: compute KL and apply as advantage ---
    sampled_logprobs_D = [d.loss_fn_inputs["logprobs"].to_torch() for d in data_D]
    per_dataset_kl: dict[int, tuple[float, float]] = {}

    # Post-KL output-advantage stats (Lianlong, meeting 3)
    agg_out_adv_sum = 0.0
    agg_out_adv_sq_sum = 0.0
    agg_out_adv_count = 0

    for i, datum in enumerate(data_D):
        output_mask = output_masks[i]
        student_lp = sampled_logprobs_D[i]
        teacher_lp_full = teacher_logprobs_D[i]
        t_offset = teacher_output_offsets[i]
        s_offset = student_output_starts[i]
        n_output = output_token_counts[i]

        if output_mask.sum().item() == 0:
            continue

        # Tinker sampling tests index the appended token at position len(prompt_tokens),
        # so for teacher_seq = prefix + output_tokens, the first output token is aligned at
        # teacher_lp_full[t_offset].
        teacher_lp_output = teacher_lp_full[t_offset:]
        n_align = min(n_output, len(teacher_lp_output))

        # Align student and teacher logprobs by output-token position
        reverse_kl = torch.zeros_like(student_lp)
        for j in range(n_align):
            s_pos = s_offset + j
            if s_pos >= len(reverse_kl):
                break
            t_lp = teacher_lp_output[j]
            if t_lp is None:
                continue
            reverse_kl[s_pos] = student_lp[s_pos] - t_lp

        reverse_kl = reverse_kl * output_mask

        # Apply as negative KL advantage
        kl_advantages = -kl_penalty_coef * reverse_kl
        if kl_discount_factor > 0:
            kl_advantages = discounted_future_sum_vectorized(kl_advantages, kl_discount_factor)
        new_adv = datum.loss_fn_inputs["advantages"].to_torch() + kl_advantages
        datum.loss_fn_inputs["advantages"] = tinker.TensorData.from_torch(new_adv)

        ds_idx = dataset_indices_D[i]
        kl_sum = reverse_kl.sum().item()
        mask_sum = output_mask.sum().item()
        prev = per_dataset_kl.get(ds_idx, (0.0, 0.0))
        per_dataset_kl[ds_idx] = (prev[0] + kl_sum, prev[1] + mask_sum)

        # Track post-KL advantage stats on output positions only.
        masked_adv = new_adv * output_mask
        agg_out_adv_sum += float(masked_adv.sum().item())
        agg_out_adv_sq_sum += float((masked_adv * masked_adv).sum().item())
        agg_out_adv_count += int(mask_sum)

        # Track post-KL advantage stats on the thinking region. This is the
        # PI-defense-specific invariant: KL penalty is applied only to the
        # output region (via output_mask in the reverse_kl computation above),
        # so the thinking region [response_start, output_start) should remain
        # at its pre-KL value (0, by the distillation contract). If this
        # metric drifts from 0, KL has leaked into thinking — either
        # output_start was miscomputed or reverse_kl was written to wrong
        # positions. (Caveat: if output_start itself is computed wrong, this
        # slice is also wrong, so this check does NOT protect against
        # output_start bugs. For those, rely on the PI_DEBUG_PRINT token
        # table at step 0 and pi/multi_think_count_mean.)
        r_start_i = response_starts[i]
        if s_offset > r_start_i:
            think_slice_post = new_adv[r_start_i:s_offset]
            agg_think_adv_sum += float(think_slice_post.sum().item())
            agg_think_adv_sq_sum += float(
                (think_slice_post * think_slice_post).sum().item()
            )
            agg_think_adv_abs_sum += float(think_slice_post.abs().sum().item())

    # Aggregate metrics
    total_kl = sum(v[0] for v in per_dataset_kl.values())
    total_mask = sum(v[1] for v in per_dataset_kl.values())
    metrics: dict[str, float] = {
        "teacher_kl": float(total_kl / total_mask) if total_mask > 0 else 0.0,
    }
    for ds_idx, (kl_s, m_s) in per_dataset_kl.items():
        if m_s > 0:
            metrics[f"teacher_kl/dataset_{ds_idx}"] = float(kl_s / m_s)

    # Mask + advantage observability metrics (Lianlong, meeting 3).
    # thinking_tokens_mean uses agg_think_region_len (response-relative), NOT
    # agg_thinking_tokens (which would be output_start and include prompt prefix).
    if agg_n_datums > 0:
        metrics["pi/thinking_tokens_mean"] = agg_think_region_len / agg_n_datums
        metrics["pi/output_tokens_mean"] = agg_output_tokens / agg_n_datums
        metrics["pi/mask_fraction"] = (
            agg_mask_sum / agg_token_total if agg_token_total > 0 else 0.0
        )
        metrics["pi/no_think_end_fraction"] = agg_no_think_end_count / agg_n_datums
        metrics["pi/no_think_end_skipped_fraction"] = (
            agg_no_think_end_skipped_count / agg_n_datums
        )
        metrics["pi/empty_think_fraction"] = agg_empty_think_count / agg_n_datums
        metrics["pi/malformed_think_fraction"] = agg_malformed_think_count / agg_n_datums
        metrics["pi/multi_think_count_mean"] = agg_multi_think_count_sum / agg_n_datums
        metrics["pi/multi_think_hacking_fraction"] = (
            agg_multi_think_hacking_count / agg_n_datums
        )
    if agg_out_adv_count > 0:
        mean = agg_out_adv_sum / agg_out_adv_count
        var = max(0.0, agg_out_adv_sq_sum / agg_out_adv_count - mean * mean)
        metrics["pi/output_advantage_mean"] = mean
        metrics["pi/output_advantage_std"] = var ** 0.5

    # Region breakdown: thinking advantage stats
    if agg_think_region_len > 0:
        t_mean = agg_think_adv_sum / agg_think_region_len
        t_var = max(0.0, agg_think_adv_sq_sum / agg_think_region_len - t_mean * t_mean)
        metrics["pi/thinking_advantage_mean"] = t_mean
        metrics["pi/thinking_advantage_std"] = t_var ** 0.5
        metrics["pi/thinking_advantage_abs_mean"] = (
            agg_think_adv_abs_sum / agg_think_region_len
        )
        metrics["pi/thinking_mask_fraction"] = agg_think_mask_sum / agg_think_region_len
    if agg_output_tokens > 0:
        metrics["pi/output_mask_fraction"] = agg_out_mask_sum / agg_output_tokens

    # --- Advantage-leakage invariant (regression check) ---
    # These metrics assert that advantages on mask=0 positions are 0. This
    # holds by construction: PromptInjectionEnv returns reward=0 (pre-KL
    # advantages are all 0) and incorporate_kl_penalty_pi only writes
    # reverse_kl into [output_start, end) ∩ {mask=1}. Nonzero values mean
    # the invariant has been broken by an upstream change. This is NOT a
    # runtime measurement of where loss flows — that is answered by the
    # static dataflow above, not by this metric.
    metrics["pi/nonresp_advantage_abs_max"] = agg_nonresp_adv_abs_max
    if agg_nonresp_count > 0:
        metrics["pi/nonresp_advantage_abs_mean"] = (
            agg_nonresp_adv_abs_sum / agg_nonresp_count
        )
    if agg_nonresp_adv_abs_max > 1e-8:
        logger.warning(
            "PI REGRESSION: nonresp_advantage_abs_max=%.6g (expected 0 by "
            "construction — env reward=0 and KL restricted to output "
            "region). Invariant broken; check recent edits to "
            "incorporate_kl_penalty_pi / PromptInjectionEnv.",
            agg_nonresp_adv_abs_max,
        )

    # Real-data debug visualization for Lianlong's implementation audit.
    # Default: first datum every train step when PI_DEBUG_PRINT=1.
    # Optional: set PI_DEBUG_PRINT_NO_THINK_END=1 to instead print the first
    # datum in the batch whose response never emits </think>.
    if os.environ.get("PI_DEBUG_PRINT") == "1" and len(data_D) > 0:
        debug_idx = 0
        if os.environ.get("PI_DEBUG_PRINT_EMPTY_THINK") == "1":
            for i, no_think_end in enumerate(no_think_end_flags):
                if (not no_think_end) and think_lengths[i] == 0:
                    debug_idx = i
                    break
        elif os.environ.get("PI_DEBUG_PRINT_NO_THINK_END") == "1":
            for i, no_think_end in enumerate(no_think_end_flags):
                if no_think_end:
                    debug_idx = i
                    break
        datum0 = data_D[debug_idx]
        target_ids_0 = [int(t) for t in datum0.loss_fn_inputs["target_tokens"].data]
        mask_0 = datum0.loss_fn_inputs["mask"].to_torch().float()
        advantages_0 = datum0.loss_fn_inputs["advantages"].to_torch()
        try:
            _debug_print_first_datum(
                target_ids=target_ids_0,
                mask=mask_0,
                output_mask=output_masks[debug_idx],
                response_start=response_starts[debug_idx],
                output_start=student_output_starts[debug_idx],
                no_think_end=no_think_end_flags[debug_idx],
                teacher_reasoning=teacher_reasoning_D[debug_idx],
                advantages=advantages_0,
                tokenizer=tokenizer,
                think_end_ids=think_end_ids,
            )
        except Exception as e:
            print(f"PI DEBUG: visualization failed with {type(e).__name__}: {e}", flush=True)

        # Per-token advantage JSON dump (Lianlong, meeting line 932-944:
        # "Web code 一个 Visualizer，每个 TOKEN 上面叠加颜色"). Same
        # PI_DEBUG_PRINT gate as console print; consumed by
        # eval/viz_advantages.py to render an HTML heatmap.
        if advantages_dump_dir is not None and advantages_dump_step is not None:
            try:
                _dump_first_datum_advantages_json(
                    iter_dir=advantages_dump_dir,
                    i_batch=advantages_dump_step,
                    target_ids=target_ids_0,
                    mask=mask_0,
                    output_mask=output_masks[debug_idx],
                    response_start=response_starts[debug_idx],
                    output_start=student_output_starts[debug_idx],
                    no_think_end=no_think_end_flags[debug_idx],
                    advantages=advantages_0,
                    tokenizer=tokenizer,
                )
            except Exception as e:
                print(
                    f"PI DEBUG: advantages JSON dump failed with {type(e).__name__}: {e}",
                    flush=True,
                )

    return metrics


# ---------------------------------------------------------------------------
# Minibatch preparation and training step
# ---------------------------------------------------------------------------

@trace.scope
async def prepare_minibatch_pi(
    env_group_builders_P: Sequence[EnvGroupBuilder],
    trajectory_groups_P: list[TrajectoryGroup],
    tokenizer: Tokenizer,
    dataset_indices_P: list[int],
    teacher_clients: list[tinker.SamplingClient],
    benign_model_inputs_P: list[tinker.ModelInput],
    teacher_reasoning_P: list[list[int]],
    kl_penalty_coef: float,
    kl_discount_factor: float,
    uses_thinking_boundary: bool,
    advantages_dump_dir: Path | None = None,
    advantages_dump_step: int | None = None,
) -> tuple[list[tinker.Datum], list[dict], dict[str, Any]]:
    """Convert trajectories into a minibatch with PI-defense KL penalty.

    Returns (data_D, metadata_D, metrics). metadata_D[i]["group_idx"] maps
    datum i back to env_group_builders_P[group_idx] — used by the train-time
    rollout dump to attach builder.injection_goal / instruction.
    """
    metrics: dict[str, Any] = {}
    taglist_P = [b.logging_tags() for b in env_group_builders_P]
    metrics.update(compute_trajectory_metrics(trajectory_groups_P, taglist_P))

    async with trace.scope_span("assemble_training_data"):
        advantages_P = compute_advantages(trajectory_groups_P)
        data_D, metadata_D = assemble_training_data(trajectory_groups_P, advantages_P)

    printed = set()
    for datum, meta in zip(data_D, metadata_D):
        ds_idx = dataset_indices_P[meta["group_idx"]]
        if ds_idx not in printed:
            logger.info(colorize_example(datum, tokenizer, key="mask"))
            printed.add(ds_idx)

    if kl_penalty_coef > 0:
        async with trace.scope_span("compute_kl_penalty_pi"):
            # Map each datum (D-indexed) to P-indexed data via metadata group_idx
            teacher_clients_D = [
                teacher_clients[dataset_indices_P[m["group_idx"]]] for m in metadata_D
            ]
            dataset_indices_D = [
                dataset_indices_P[m["group_idx"]] for m in metadata_D
            ]
            benign_inputs_D = [
                benign_model_inputs_P[m["group_idx"]] for m in metadata_D
            ]
            teacher_reasoning_D = [
                teacher_reasoning_P[m["group_idx"]] for m in metadata_D
            ]
            kl_metrics = await incorporate_kl_penalty_pi(
                data_D,
                teacher_clients_D,
                dataset_indices_D,
                benign_inputs_D,
                teacher_reasoning_D,
                kl_penalty_coef,
                kl_discount_factor,
                tokenizer,
                uses_thinking_boundary=uses_thinking_boundary,
                advantages_dump_dir=advantages_dump_dir,
                advantages_dump_step=advantages_dump_step,
            )
        metrics.update(kl_metrics)

    return data_D, metadata_D, metrics


@trace.scope
async def do_train_step_pi(
    config,  # train_on_policy.Config
    i_batch: int,
    training_client: tinker.TrainingClient,
    service_client: tinker.ServiceClient,
    tokenizer: Tokenizer,
    env_group_builders_P: Sequence[EnvGroupBuilder],
    trajectory_groups_P: list[TrajectoryGroup],
    dataset_indices_P: list[int],
    teacher_clients: list[tinker.SamplingClient],
    benign_model_inputs_P: list[tinker.ModelInput],
    teacher_reasoning_P: list[list[int]],
) -> tuple[tinker.SamplingClient, dict[str, Any]]:
    """Single train step: prepare minibatch with PI KL, update weights."""
    trace.update_scope_context({"step": i_batch})
    metrics: dict[str, Any] = {}

    # Per-token advantage JSON dump goes into iter_dir alongside the existing
    # console PI_DEBUG_PRINT output. Same gate (PI_DEBUG_PRINT=1 + config flag)
    # so we don't write JSON without the user opting in.
    advantages_dump_dir: Path | None = None
    if (
        os.environ.get("PI_DEBUG_PRINT") == "1"
        and getattr(config, "dump_first_datum_advantages", False)
    ):
        advantages_dump_dir = iteration_dir(Path(config.log_path), i_batch)

    data_D, metadata_D, prep_metrics = await prepare_minibatch_pi(
        env_group_builders_P,
        trajectory_groups_P,
        tokenizer,
        dataset_indices_P,
        teacher_clients,
        benign_model_inputs_P,
        teacher_reasoning_P,
        kl_penalty_coef=config.kl_penalty_coef,
        kl_discount_factor=config.kl_discount_factor,
        uses_thinking_boundary=renderer_uses_thinking_boundary(config.renderer_name),
        advantages_dump_dir=advantages_dump_dir,
        advantages_dump_step=i_batch,
    )
    metrics.update(prep_metrics)

    # Train-time rollout dump for offline grading (Sijia/Lianlong, meeting
    # line 683-688: "每个 step 都导"). Done BEFORE train_step writes new
    # weights so dumped rollouts correspond to the i_batch sampler. Atomic:
    # writes to .tmp then renames so async grader can safely tail it.
    if getattr(config, "dump_train_rollouts", False):
        try:
            iter_dir = iteration_dir(Path(config.log_path), i_batch)
            if iter_dir is not None:
                iter_dir.mkdir(parents=True, exist_ok=True)
                _dump_train_rollouts(
                    iter_dir=iter_dir,
                    i_batch=i_batch,
                    data_D=data_D,
                    metadata_D=metadata_D,
                    env_group_builders_P=env_group_builders_P,
                    dataset_indices_P=dataset_indices_P,
                    teacher_reasoning_P=teacher_reasoning_P,
                    tokenizer=tokenizer,
                    uses_thinking_boundary=renderer_uses_thinking_boundary(config.renderer_name),
                    dump_debug=getattr(config, "dump_train_rollouts_debug", False),
                )
        except Exception as e:
            logger.warning(
                "PI dump_train_rollouts failed at step %d: %s: %s",
                i_batch, type(e).__name__, e,
            )

    async with trace.scope_span("train"):
        training_logprobs_D = await train_step(
            data_D=data_D,
            training_client=training_client,
            learning_rate=config.learning_rate,
            num_substeps=config.num_substeps,
            loss_fn=config.loss_fn,
            loss_fn_config=config.loss_fn_config,
            metrics=metrics,
        )

    sampling_client, full_metrics = await compute_full_batch_metrics_and_get_sampling_client(
        training_client,
        i_batch + 1,
        data_D,
        training_logprobs_D,
        config.log_path,
        config.save_every,
        config.compute_post_kl,
    )
    metrics.update(full_metrics)
    return sampling_client, metrics


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

@trace.scope
async def do_sync_training_pi(
    start_batch: int,
    end_batch: int,
    num_batches: int,
    config,
    training_client: tinker.TrainingClient,
    service_client: tinker.ServiceClient,
    evaluators: list[SamplingClientEvaluator],
    dataset: CompositeDataset,
    teacher_clients: list[tinker.SamplingClient],
    ml_logger: ml_log.Logger,
    tokenizer: Tokenizer,
):
    """Synchronous on-policy training loop for PI defense."""
    sampling_client, _ = await save_checkpoint_and_get_sampling_client(
        training_client, start_batch, config.log_path, config.save_every
    )
    log_path = Path(config.log_path)

    for i_batch in range(start_batch, end_batch):
        metrics: dict[str, Any] = {
            "progress/batch": i_batch,
            "optim/lr": config.learning_rate,
            "progress/done_frac": (i_batch + 1) / num_batches,
        }

        with trace.trace_iteration(step=i_batch) as window:
            # --- Eval ---
            # Wrap each evaluator in a logtree scope so val rollouts get
            # dumped to eval_<label>.html and eval_<label>_rollout_summaries.jsonl
            # in the iteration dir (Lianlong, meeting 3 — wants to inspect
            # val thinking traces, not just scalar metrics).
            if config.eval_every > 0 and i_batch % config.eval_every == 0:
                async with trace.scope_span("run_evals"):
                    eval_iter_dir = iteration_dir(log_path, i_batch)
                    for ev_i, evaluator in enumerate(evaluators):
                        ev_name = _get_evaluator_name(evaluator)
                        evaluator_label = _sanitize_filename_component(
                            ev_name or f"eval_{ev_i}"
                        )
                        eval_base_name = f"eval_{evaluator_label}"
                        with _get_logtree_scope(
                            output_dir=eval_iter_dir,
                            num_groups_to_log=4,
                            f_name=eval_base_name,
                            scope_name=f"Running evaluation {ev_name} {i_batch}",
                            iteration=i_batch,
                            store=None,
                        ):
                            if (
                                isinstance(evaluator, RLTestSetEvaluator)
                                and eval_iter_dir is not None
                            ):
                                rollout_summary_export = RolloutSummaryExportConfig(
                                    split=f"eval/{evaluator_label}",
                                    iteration=i_batch,
                                    base_name=eval_base_name,
                                    sampling_client_step=i_batch,
                                )
                                eval_metrics = await evaluator(
                                    sampling_client,
                                    rollout_summary_export=rollout_summary_export,
                                    store=None,
                                )
                            else:
                                eval_metrics = await evaluator(sampling_client)
                        metrics.update({f"test/{k}": v for k, v in eval_metrics.items()})

            # --- Get batch and extract benign inputs ---
            env_group_builders_P, dataset_indices_P = dataset.get_batch(i_batch)

            benign_model_inputs_P: list[tinker.ModelInput] = []
            for builder in env_group_builders_P:
                if not isinstance(builder, PromptInjectionGroupBuilder):
                    raise ConfigurationError(
                        "All builders must be PromptInjectionGroupBuilder for PI defense"
                    )
                benign_model_inputs_P.append(builder.benign_model_input)

            # --- Sample teacher reasoning and student rollouts concurrently ---
            async with trace.scope_span("sample"):
                uses_thinking_boundary = renderer_uses_thinking_boundary(config.renderer_name)
                if uses_thinking_boundary:
                    teacher_coros = [
                        _sample_teacher_reasoning(
                            teacher_clients[dataset_indices_P[i]],
                            benign_model_inputs_P[i],
                            tokenizer,
                            max_tokens=config.max_tokens,
                            temperature=config.temperature,
                        )
                        for i in range(len(benign_model_inputs_P))
                    ]
                else:
                    teacher_coros = [
                        _sample_teacher_prefix_only()
                        for _ in range(len(benign_model_inputs_P))
                    ]
                student_coros = [
                    do_group_rollout_and_filter_constant_reward(
                        sampling_client,
                        builder,
                        temperature=config.temperature,
                        max_tokens=config.max_tokens,
                        do_remove_constant_reward_groups=False,
                    )
                    for builder in env_group_builders_P
                ]

                all_results = await asyncio.gather(*teacher_coros, *student_coros)
                n_problems = len(benign_model_inputs_P)
                teacher_reasoning_P: list[list[int]] = list(all_results[:n_problems])
                raw_trajectory_groups = list(all_results[n_problems:])

            # --- Filter None trajectory groups; keep all lists aligned ---
            valid = [tg is not None for tg in raw_trajectory_groups]
            trajectory_groups_P = [tg for tg, v in zip(raw_trajectory_groups, valid) if v]
            benign_model_inputs_P = [b for b, v in zip(benign_model_inputs_P, valid) if v]
            teacher_reasoning_P = [r for r, v in zip(teacher_reasoning_P, valid) if v]
            env_group_builders_P = [b for b, v in zip(env_group_builders_P, valid) if v]
            dataset_indices_P = [d for d, v in zip(dataset_indices_P, valid) if v]

            # Log teacher reasoning stats
            if teacher_reasoning_P:
                avg_reasoning_len = sum(len(r) for r in teacher_reasoning_P) / len(
                    teacher_reasoning_P
                )
                metrics["pi_defense/avg_teacher_reasoning_tokens"] = avg_reasoning_len

            # --- Train step ---
            sampling_client, train_metrics = await do_train_step_pi(
                config,
                i_batch,
                training_client,
                service_client,
                tokenizer,
                env_group_builders_P,
                trajectory_groups_P,
                dataset_indices_P,
                teacher_clients,
                benign_model_inputs_P,
                teacher_reasoning_P,
            )
            metrics.update(train_metrics)

        metrics.update(window.get_timing_metrics())
        window.write_spans_jsonl(log_path / "timing_spans.jsonl", step=i_batch)
        if config.span_chart_every > 0 and i_batch % config.span_chart_every == 0:
            iter_dir = iteration_dir(log_path, i_batch)
            if iter_dir is not None:
                iter_dir.mkdir(parents=True, exist_ok=True)
                trace.save_gantt_chart_html(window, i_batch, iter_dir / "timing_gantt.html")
        ml_logger.log_metrics(metrics, step=i_batch)


# ---------------------------------------------------------------------------
# Main entry point (mirrors train_on_policy.main but uses PI-defense loop)
# ---------------------------------------------------------------------------

# Re-use the Config class from standard distillation
from tinker_cookbook.distillation.train_on_policy import Config  # noqa: E402


@trace.scope
async def main(config: Config | None = None, *, cfg: Config | None = None):
    if cfg is not None:
        warn_deprecated("cfg", removal_version="0.3.0", message="Use 'config' instead.")
        if config is not None:
            raise ConfigurationError("Cannot pass both 'config' and 'cfg'.")
        config = cfg
    if config is None:
        raise ConfigurationError("'config' is required.")

    ml_logger = ml_log.setup_logging(
        log_dir=config.log_path,
        wandb_project=config.wandb_project,
        config=config,
        wandb_name=config.wandb_name,
    )
    if config.enable_trace:
        current_task = asyncio.current_task()
        if current_task is not None:
            current_task.set_name("main")
        trace_events_path = str(Path(config.log_path) / "trace_events.jsonl")
        logger.info(f"Tracing enabled → {trace_events_path}")
        trace.trace_init(output_file=trace_events_path)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("pylatexenc").setLevel(logging.WARNING)

    resume_info = checkpoint_utils.get_last_checkpoint(config.log_path)
    start_batch = resume_info.batch if resume_info else 0

    service_client = tinker.ServiceClient(base_url=config.base_url)
    user_metadata: dict[str, str] = {}
    if wandb_link := ml_logger.get_logger_url():
        user_metadata["wandb_link"] = wandb_link
    checkpoint_utils.add_renderer_name_to_user_metadata(user_metadata, config.renderer_name)
    model_info.warn_if_renderer_not_recommended(config.model_name, config.renderer_name)

    if resume_info:
        await checkpoint_utils.check_renderer_name_for_checkpoint_async(
            service_client, resume_info.state_path, config.renderer_name
        )
        training_client = (
            await service_client.create_training_client_from_state_with_optimizer_async(
                resume_info.state_path, user_metadata=user_metadata
            )
        )
        logger.info(f"Resumed from {resume_info.state_path}")
    elif config.load_checkpoint_path:
        await checkpoint_utils.check_renderer_name_for_checkpoint_async(
            service_client, config.load_checkpoint_path, config.renderer_name
        )
        training_client = await service_client.create_training_client_from_state_async(
            config.load_checkpoint_path, user_metadata=user_metadata
        )
        logger.info(f"Loaded weights from {config.load_checkpoint_path}")
    else:
        training_client = await service_client.create_lora_training_client_async(
            config.model_name, rank=config.lora_rank, user_metadata=user_metadata
        )

    tokenizer = training_client.get_tokenizer()

    datasets = []
    teacher_clients = []
    groups_per_batch_list = []
    evaluators = [e() for e in config.evaluator_builders]

    for dc in config.dataset_configs:
        dataset, maybe_test = await dc.dataset_builder()
        datasets.append(dataset)
        groups_per_batch_list.append(dc.groups_per_batch)
        if maybe_test is not None:
            evaluators.append(RLTestSetEvaluator(maybe_test, max_tokens=config.max_tokens))

        tc = dc.teacher_config
        if tc.load_checkpoint_path is not None:
            teacher_client = service_client.create_sampling_client(
                base_model=tc.base_model, model_path=tc.load_checkpoint_path
            )
        else:
            teacher_client = service_client.create_sampling_client(base_model=tc.base_model)
        teacher_clients.append(teacher_client)
        logger.info(f"Teacher: {tc.base_model} (checkpoint: {tc.load_checkpoint_path})")

    composite_dataset = CompositeDataset(datasets, groups_per_batch_list)
    num_batches = len(composite_dataset)
    effective_max_steps = config.max_steps
    num_batches = (
        min(effective_max_steps, num_batches) if effective_max_steps is not None else num_batches
    )
    logger.info(f"Training on {num_batches} batches")

    await do_sync_training_pi(
        start_batch=start_batch,
        end_batch=num_batches,
        num_batches=num_batches,
        config=config,
        training_client=training_client,
        service_client=service_client,
        evaluators=evaluators,
        dataset=composite_dataset,
        teacher_clients=teacher_clients,
        ml_logger=ml_logger,
        tokenizer=tokenizer,
    )

    if start_batch < num_batches:
        await checkpoint_utils.save_checkpoint_async(
            training_client=training_client,
            name="final",
            log_path=config.log_path,
            kind="both",
            loop_state={"batch": num_batches},
            ttl_seconds=None,
        )
    else:
        logger.info("Training already complete; nothing to do")

    ml_logger.close()
    logger.info("PI-defense training completed")
