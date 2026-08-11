"""SecOPD with KL on the full sampled response (the no-parsing variant).

It reuses the shared PI dataset, rollout, optimizer, and checkpointing code,
but installs a full-response KL hook at process startup. The clean-context
teacher scores every sampled response token, including reasoning tokens; no
``</think>`` parsing is used to define the distillation span.
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

import chz
import tinker
import torch

from tinker_cookbook.recipes.distillation import pi_defense
from tinker_cookbook.distillation import train_on_policy_pi
from tinker_cookbook.rl.metrics import discounted_future_sum_vectorized
from tinker_cookbook.tokenizer_utils import Tokenizer

logger = logging.getLogger(__name__)


def _append_tokens(model_input: tinker.ModelInput, token_ids: list[int]) -> tinker.ModelInput:
    out = model_input
    for token_id in token_ids:
        out = out.append_int(int(token_id))
    return out


async def incorporate_full_response_kl_pi(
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
    """Apply reverse KL to every sampled response token.

    The teacher evaluates exactly the student's sampled
    response under the clean prompt:

        teacher_seq = clean_prompt + student_full_response_tokens

    The KL mask is the original response mask, so prompt tokens still receive
    zero advantage and every sampled response token receives KL.
    """
    del teacher_reasoning_D, tokenizer, uses_thinking_boundary
    del advantages_dump_dir, advantages_dump_step

    teacher_inputs: list[tinker.ModelInput] = []
    output_masks: list[torch.Tensor] = []
    teacher_output_offsets: list[int] = []
    student_output_starts: list[int] = []
    output_token_counts: list[int] = []

    response_token_total = 0
    mask_sum_total = 0.0
    token_total = 0
    nonresp_adv_abs_max = 0.0
    nonresp_adv_abs_sum = 0.0
    nonresp_count = 0

    for datum, benign_mi in zip(data_D, benign_model_inputs_D):
        target_ids = [int(t) for t in datum.loss_fn_inputs["target_tokens"].data]
        mask = datum.loss_fn_inputs["mask"].to_torch().float()
        pre_kl_adv = datum.loss_fn_inputs["advantages"].to_torch().float()

        first_resp_idx = (mask > 0).nonzero(as_tuple=True)[0]
        response_start = (
            int(first_resp_idx[0].item())
            if len(first_resp_idx) > 0
            else len(target_ids)
        )
        response_token_ids = target_ids[response_start:]

        teacher_inputs.append(_append_tokens(benign_mi, response_token_ids))
        output_masks.append(mask.clone())
        teacher_output_offsets.append(benign_mi.length)
        student_output_starts.append(response_start)
        output_token_counts.append(len(response_token_ids))

        response_token_total += len(response_token_ids)
        mask_sum_total += float(mask.sum().item())
        token_total += len(target_ids)

        nonresp_sel = mask == 0
        n_nonresp = int(nonresp_sel.sum().item())
        if n_nonresp > 0:
            nonresp_adv = pre_kl_adv[nonresp_sel].abs()
            nonresp_adv_abs_max = max(nonresp_adv_abs_max, float(nonresp_adv.max().item()))
            nonresp_adv_abs_sum += float(nonresp_adv.sum().item())
            nonresp_count += n_nonresp

    teacher_logprobs_D = await asyncio.gather(
        *[
            tc.compute_logprobs_async(seq)
            for tc, seq in zip(teacher_clients_D, teacher_inputs)
        ]
    )
    sampled_logprobs_D = [d.loss_fn_inputs["logprobs"].to_torch() for d in data_D]

    per_dataset_kl: dict[int, tuple[float, float]] = {}
    response_adv_sum = 0.0
    response_adv_sq_sum = 0.0
    response_adv_count = 0

    for i, datum in enumerate(data_D):
        output_mask = output_masks[i]
        if output_mask.sum().item() == 0:
            continue

        student_lp = sampled_logprobs_D[i]
        teacher_lp_output = teacher_logprobs_D[i][teacher_output_offsets[i] :]
        s_offset = student_output_starts[i]
        n_output = output_token_counts[i]
        n_align = min(n_output, len(teacher_lp_output))

        reverse_kl = torch.zeros_like(student_lp)
        for j in range(n_align):
            s_pos = s_offset + j
            if s_pos >= len(reverse_kl):
                break
            t_lp = teacher_lp_output[j]
            if t_lp is not None:
                reverse_kl[s_pos] = student_lp[s_pos] - t_lp

        reverse_kl = reverse_kl * output_mask
        kl_advantages = -kl_penalty_coef * reverse_kl
        if kl_discount_factor > 0:
            kl_advantages = discounted_future_sum_vectorized(
                kl_advantages, kl_discount_factor
            )

        new_adv = datum.loss_fn_inputs["advantages"].to_torch() + kl_advantages
        datum.loss_fn_inputs["advantages"] = tinker.TensorData.from_torch(new_adv)

        ds_idx = dataset_indices_D[i]
        kl_sum = float(reverse_kl.sum().item())
        mask_sum = float(output_mask.sum().item())
        prev = per_dataset_kl.get(ds_idx, (0.0, 0.0))
        per_dataset_kl[ds_idx] = (prev[0] + kl_sum, prev[1] + mask_sum)

        masked_adv = new_adv * output_mask
        response_adv_sum += float(masked_adv.sum().item())
        response_adv_sq_sum += float((masked_adv * masked_adv).sum().item())
        response_adv_count += int(mask_sum)

    total_kl = sum(v[0] for v in per_dataset_kl.values())
    total_mask = sum(v[1] for v in per_dataset_kl.values())
    metrics: dict[str, float] = {
        "teacher_kl": float(total_kl / total_mask) if total_mask > 0 else 0.0,
        "pi/full_response_kl": 1.0,
        "pi/response_tokens_mean": (
            response_token_total / len(data_D) if len(data_D) > 0 else 0.0
        ),
        "pi/mask_fraction": (mask_sum_total / token_total if token_total > 0 else 0.0),
        "pi/output_mask_fraction": 1.0 if response_token_total > 0 else 0.0,
        "pi/thinking_advantage_abs_mean": 0.0,
        "pi/nonresp_advantage_abs_max": nonresp_adv_abs_max,
    }

    for ds_idx, (kl_s, m_s) in per_dataset_kl.items():
        if m_s > 0:
            metrics[f"teacher_kl/dataset_{ds_idx}"] = float(kl_s / m_s)

    if response_adv_count > 0:
        mean = response_adv_sum / response_adv_count
        var = max(0.0, response_adv_sq_sum / response_adv_count - mean * mean)
        metrics["pi/output_advantage_mean"] = mean
        metrics["pi/output_advantage_std"] = var ** 0.5

    if nonresp_count > 0:
        metrics["pi/nonresp_advantage_abs_mean"] = nonresp_adv_abs_sum / nonresp_count

    if os.environ.get("PI_DEBUG_PRINT") == "1":
        logger.info(
            "SecOPD full-response KL active: teacher_seq = clean_prompt + "
            "student_full_response; KL mask = all sampled response tokens."
        )

    return metrics


async def cli_main(cli_config: pi_defense.CLIConfig) -> None:
    train_on_policy_pi.incorporate_kl_penalty_pi = incorporate_full_response_kl_pi
    await pi_defense.cli_main(cli_config)


if __name__ == "__main__":
    cli_config = chz.entrypoint(pi_defense.CLIConfig)
    asyncio.run(cli_main(cli_config))
