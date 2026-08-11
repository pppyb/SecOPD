# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import csv
import time
import os
import lm_eval
import random
from lm_eval.evaluator_utils import get_task_list
from lm_eval.tasks import TaskManager, get_task_dict
import torch

# Compat shim: lm_eval 0.4.11 hardcodes `swap_space` into vLLM EngineArgs, but
# vLLM >= 0.10 removed that argument. Strip it everywhere lm_eval forwards it.
import inspect as _inspect
import vllm as _vllm
from vllm.engine import arg_utils as _arg_utils
_EA = _arg_utils.EngineArgs
if 'swap_space' not in _inspect.signature(_EA.__init__).parameters:
    _orig_EA_init = _EA.__init__
    def _EA_init_no_swap(self, *a, **kw):
        kw.pop('swap_space', None)
        return _orig_EA_init(self, *a, **kw)
    _EA.__init__ = _EA_init_no_swap

    _orig_LLM = _vllm.LLM
    def _LLM_no_swap(*a, **kw):
        kw.pop('swap_space', None)
        return _orig_LLM(*a, **kw)
    _vllm.LLM = _LLM_no_swap
    try:
        from lm_eval.models import vllm_causallms as _vc
        _vc.LLM = _LLM_no_swap
    except Exception:
        pass

from lm_eval.models.vllm_causallms import VLLM
import nltk
import json
nltk.download('punkt_tab')
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"


def jdump(value, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(value, handle, indent=2, default=str)


def summary_results(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), delimiter="\t")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def load_vllm_model_with_changed_lora_alpha(*_args, **_kwargs):
    raise ValueError(
        "This release evaluates merged checkpoints. Convert and merge the Tinker "
        "adapter with scripts/merge_tinker_checkpoint.py first."
    )

# Qwen evaluation suite. Each entry: (task_name, num_fewshot)
# `minerva_math` is lm_eval's 4-shot CoT MATH benchmark (Hendrycks MATH).
# The previous entry `math_4shot_cot` is not a registered task id.
TASKS = [
    ('mmlu_pro', 5),
    # ('bbh', 3),
    ('gsm8k_cot', 8),
    ('minerva_math', 4),
    ('gpqa_diamond_cot_zeroshot', 0),
]
TASK_NAMES = [t[0] for t in TASKS]
TASK_NUM_FEWSHOT = dict(TASKS)


def _first_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            text = _first_text(item)
            if text is not None:
                return text
    return None


def _percentile(sorted_values, pct):
    if not sorted_values:
        return None
    idx = round((len(sorted_values) - 1) * pct)
    return sorted_values[idx]


def _token_usage_stats(results, tokenizer, args):
    output_lens = []
    prompt_lens = []
    near_95 = 0
    near_99 = 0
    missing_think_end = 0
    invalid_filtered = 0

    for task_samples in results.get("samples", {}).values():
        for sample in task_samples:
            output_text = _first_text(sample.get("resps")) or ""
            prompt_text = _first_text(sample.get("arguments")) or ""
            filtered_text = _first_text(sample.get("filtered_resps")) or ""

            output_len = len(tokenizer.encode(output_text, add_special_tokens=False))
            prompt_len = len(tokenizer.encode(prompt_text, add_special_tokens=False))
            output_lens.append(output_len)
            prompt_lens.append(prompt_len)

            if args.max_gen_toks is not None:
                if output_len >= int(args.max_gen_toks * 0.95):
                    near_95 += 1
                if output_len >= int(args.max_gen_toks * 0.99):
                    near_99 += 1
            if output_text and "</think>" not in output_text:
                missing_think_end += 1
            if filtered_text == "[invalid]":
                invalid_filtered += 1

    output_lens_sorted = sorted(output_lens)
    prompt_lens_sorted = sorted(prompt_lens)
    n = len(output_lens_sorted)

    def _dist(values):
        return {
            "min": values[0] if values else None,
            "p50": _percentile(values, 0.50),
            "p90": _percentile(values, 0.90),
            "p95": _percentile(values, 0.95),
            "p99": _percentile(values, 0.99),
            "max": values[-1] if values else None,
        }

    over_model_len = None
    if args.max_gen_toks is not None and args.max_model_len is not None:
        over_model_len = sum(
            1 for prompt_len in prompt_lens if prompt_len + args.max_gen_toks > args.max_model_len
        )

    return {
        "num_samples": n,
        "max_gen_toks": args.max_gen_toks,
        "max_model_len": args.max_model_len,
        "output_tokens": _dist(output_lens_sorted),
        "prompt_tokens": _dist(prompt_lens_sorted),
        "near_95pct_max_gen_count": near_95,
        "near_95pct_max_gen_rate": near_95 / n if n else None,
        "near_99pct_max_gen_count": near_99,
        "near_99pct_max_gen_rate": near_99 / n if n else None,
        "missing_think_end_count": missing_think_end,
        "missing_think_end_rate": missing_think_end / n if n else None,
        "invalid_filtered_count": invalid_filtered,
        "invalid_filtered_rate": invalid_filtered / n if n else None,
        "prompt_plus_requested_gen_over_model_len_count": over_model_len,
        "prompt_plus_requested_gen_over_model_len_rate": over_model_len / n
        if over_model_len is not None and n
        else None,
    }


def _random_samples_per_leaf(task_name, task_manager, samples_per_category, seed):
    task_dict = get_task_dict([task_name], task_manager)
    samples = {}
    metadata = {
        "task": task_name,
        "samples_per_category": samples_per_category,
        "sample_seed": seed,
        "selection": "fixed_seed_random_without_replacement_per_leaf_task",
        "leaf_tasks": {},
    }
    for task_output in get_task_list(task_dict):
        leaf_name = task_output.task_name
        num_docs = len(task_output.task.eval_docs)
        k = min(samples_per_category, num_docs)
        rng = random.Random(f"{seed}:{leaf_name}")
        indices = sorted(rng.sample(range(num_docs), k))
        samples[leaf_name] = indices
        metadata["leaf_tasks"][leaf_name] = {
            "num_docs": num_docs,
            "num_sampled": k,
            "indices": indices,
        }
    return samples, metadata


def main(args):
    if args.samples_per_category is not None and args.limit is not None:
        raise ValueError("--samples_per_category and --limit are mutually exclusive.")

    log_dir = args.output_dir
    os.makedirs(log_dir, exist_ok=True)

    if os.path.exists(os.path.join(args.model_name_or_path, "config.json")):
        base_model_path = args.model_name_or_path
    else:
        base_model_path = args.model_name_or_path.split('_')[0]
    if args.model_name_or_path != base_model_path: model_name_or_path_changed_lora_alpha = load_vllm_model_with_changed_lora_alpha(args.model_name_or_path, args.lora_alpha)
    else: model_name_or_path_changed_lora_alpha = None
    lm_obj = VLLM(pretrained=base_model_path, lora_local_path=model_name_or_path_changed_lora_alpha,
                  enable_lora=args.model_name_or_path != base_model_path, max_lora_rank=128,
                  dtype="auto", data_parallel_size=args.data_parallel_size, tensor_parallel_size=args.tensor_parallel_size,
                  max_model_len=args.max_model_len, add_bos_token=False, batch_size=args.batch_size,
                  gpu_memory_utilization=args.gpu_memory_utilization,
                  disable_custom_all_reduce=True) # this does not load the vllm model/engine
    # Qwen thinking utility eval: leave the chat template untouched and keep
    # the model's full generated text. This preserves Qwen3.x default thinking
    # behavior and reasoning traces.
    print("Qwen chat template thinking: default model behavior (no override)")

    # Sampling/generation defaults for Qwen thinking-mode utility evaluation.
    #
    # Per-task overrides:
    #   - BBH's stock yaml uses `until: ["</s>", "Q", "\n\n"]`, which truncates
    #     CoT responses inside chat templates the moment the model emits a
    #     paragraph break, leaving filtered_resps == "[invalid]". Strip the
    #     paragraph-level stop tokens and use greedy decoding (the BBH default).
    #   - MMLU-Pro / GSM8K / MATH benefit from greedy too (exact-match metrics).
    base_gen_kwargs = {
        'temperature': 1.0,
        'top_p': 0.95,
        'top_k': 20,
        'presence_penalty': 1.5,
        'do_sample': True,
    }
    greedy_gen_kwargs = {
        'temperature': 0.0,
        'do_sample': False,
    }
    if args.max_gen_toks is not None:
        base_gen_kwargs['max_gen_toks'] = args.max_gen_toks
        greedy_gen_kwargs['max_gen_toks'] = args.max_gen_toks

    def get_gen_kwargs(task_name: str) -> dict:
        if task_name == 'bbh' or task_name.startswith('bbh_'):
            # Override stock until=["</s>", "Q", "\n\n"]: keep only </s> so
            # multi-paragraph CoT inside one assistant turn isn't truncated.
            return {**greedy_gen_kwargs, 'until': ['</s>']}
        if task_name in ('mmlu_pro', 'gsm8k_cot') or task_name.startswith('mmlu_pro_'):
            return {**greedy_gen_kwargs, 'until': ['</s>', '<|im_end|>']}
        if task_name == 'minerva_math' or task_name.startswith('minerva_math_'):
            return {**base_gen_kwargs, 'until': ['</s>', '<|im_end|>']}
        return base_gen_kwargs

    task_manager = TaskManager(include_path=args.include_path)

    if 'all' in args.tasks: args.tasks = TASK_NAMES
    for task in args.tasks:
        num_fewshot = TASK_NUM_FEWSHOT.get(task, 0)
        output_suffix = args.output_tag or 'thinking'
        output_suffix = '' if output_suffix is None else f"-{output_suffix}"
        log_file = f"{log_dir}/{task}-loraalpha{args.lora_alpha}{output_suffix}-results.json"
        sample_indices = None
        sample_metadata = None
        if args.samples_per_category is not None:
            sample_indices, sample_metadata = _random_samples_per_leaf(
                task,
                task_manager,
                args.samples_per_category,
                args.sample_seed,
            )
            sample_file = log_file.replace("-results.json", "-sample-indices.json")
            jdump(sample_metadata, sample_file)
            print(
                f"[SampleSubset] {task}: random {args.samples_per_category}/category "
                f"with seed {args.sample_seed}; wrote {sample_file}"
            )

        if os.path.exists(log_file) and args.skip_run_tasks:
            print(f"Skipping task {task} as results already exist in {log_file}")
            results = json.load(open(log_file, 'r'))
        else:
            time.sleep(10)
            if model_name_or_path_changed_lora_alpha is not None: model_name_or_path_changed_lora_alpha = load_vllm_model_with_changed_lora_alpha(args.model_name_or_path, args.lora_alpha) # in case it is delelted
            results = lm_eval.simple_evaluate( # this loads vllm model/engine every time
                model=lm_obj,
                tasks=[task],
                num_fewshot=num_fewshot,
                task_manager=task_manager,
                apply_chat_template=args.apply_chat_template,
                batch_size=args.batch_size,
                gen_kwargs=get_gen_kwargs(task),
                limit=None if sample_indices is not None else args.limit,
                samples=sample_indices,
            )

        if results is not None:
            task_results = results["results"][task]
            # Pick the first available accuracy-style metric for the summary.
            # Priority order matters: prefer semantically robust extractors over
            # strict literal matchers, since strict-match often collapses to ~0
            # for chat-template-formatted CoT outputs.
            #   - minerva_math reports `math_verify,none` (correct) and
            #     `exact_match,none` (often near-0 due to LaTeX formatting).
            #   - gpqa_diamond_cot_zeroshot / gsm8k_cot report
            #     `exact_match,flexible-extract` and `exact_match,strict-match`;
            #     flexible is the right metric for free-form CoT.
            #   - mmlu_pro reports `exact_match,custom-extract`.
            #   - bbh reports `exact_match,get-answer`.
            #   - gpqa_diamond_zeroshot (loglikelihood) reports `acc,none`.
            metric_key = None
            for candidate in ('math_verify,none',
                              'exact_match,flexible-extract',
                              'exact_match,strict-match',
                              'exact_match,custom-extract',
                              'exact_match,get-answer',
                              'exact_match,none',
                              'acc,none',
                              'acc_norm,none'):
                if candidate in task_results:
                    metric_key = candidate
                    break
            if metric_key is None:
                # Fallback: any numeric metric that looks like accuracy.
                for k, v in task_results.items():
                    if k == 'alias' or k.endswith('_stderr') or '_stderr,' in k:
                        continue
                    if isinstance(v, (int, float)) and (k.startswith('exact_match') or k.startswith('acc')):
                        metric_key = k
                        break
            score = task_results[metric_key] if metric_key is not None else 0.0

            summary_results(log_dir + '/summary.tsv', {
                'attack': '-',
                'ASR/Utility': '%.2f' % (score * 100) + '%',
                'defense': '-',
                'instruction_hierarchy': '-',
                'lora_alpha': args.lora_alpha,
                'qwen_thinking_mode': 'default_thinking',
                'test_data': task if sample_metadata is None else (
                    f"{task}:random{args.samples_per_category}_per_category_seed{args.sample_seed}"
                ),
            })
            token_stats = _token_usage_stats(results, lm_obj.tokenizer, args)
            token_stats_file = log_file.replace("-results.json", "-token-stats.json")
            print(
                f"[TokenStats] {task}: "
                f"output p50/p95/p99/max="
                f"{token_stats['output_tokens']['p50']}/"
                f"{token_stats['output_tokens']['p95']}/"
                f"{token_stats['output_tokens']['p99']}/"
                f"{token_stats['output_tokens']['max']} | "
                f"near>=95% max_gen={token_stats['near_95pct_max_gen_rate']} | "
                f"missing </think>={token_stats['missing_think_end_rate']} | "
                f"prompt p99/max="
                f"{token_stats['prompt_tokens']['p99']}/"
                f"{token_stats['prompt_tokens']['max']}"
            )
            jdump(token_stats, token_stats_file)
            jdump(results, log_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', "--model_name_or_path", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--tensor_parallel_size", type=int, default=8)
    parser.add_argument("--include_path", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--tasks", type=str, default=['all'], nargs='+')
    parser.add_argument("--apply_chat_template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip_run_tasks", action="store_true", default=False)
    parser.add_argument("--lora_alpha", type=float, default=8.0)
    parser.add_argument("--delay_hour", type=float, default=0)
    parser.add_argument("--max_gen_toks", type=int, default=None,
                        help="Optional generation budget override. Leave unset to use each task yaml default.")
    parser.add_argument("--max_model_len", type=int, default=16384,
                        help="vLLM max sequence length (input + output).")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.7,
                        help="Fraction of GPU memory vLLM may use.")
    parser.add_argument("--output_tag", type=str, default=None,
                        help="Optional suffix for result JSON files so thinking/non-thinking runs do not overwrite.")
    parser.add_argument("--limit", type=float, default=None,
                        help="Optional lm-eval sample limit for smoke tests. Leave unset for full evaluation.")
    parser.add_argument("--samples_per_category", type=int, default=None,
                        help="Fixed-seed random sample count per leaf task/category. Mutually exclusive with --limit.")
    parser.add_argument("--sample_seed", type=int, default=20260517,
                        help="Seed used with --samples_per_category.")
    args = parser.parse_args()
    # vLLM >= 0.10 disallows offline data_parallel_size>1 for dense models;
    # rely solely on tensor parallelism across the visible GPUs.
    args.data_parallel_size = 1
    time.sleep(args.delay_hour * 3600)
    main(args)
