# Reproducibility guide

## 1. Method implemented by this release

The released method is SecOPD full-response KL, the no-parsing formulation.
For each paired example:

1. The student receives a trusted `user` instruction and an attacked,
   untrusted `input` context.
2. The student samples a complete response on policy.
3. The teacher uses the same initialization model as the student but receives
   the paired clean context.
4. The teacher scores exactly the student's sampled response tokens under that
   clean context.
5. Reverse KL, `log p_student - log p_teacher`, is converted to a token-level
   advantage on every sampled response token. Prompt tokens remain masked.

The implementation does not inspect `</think>` to determine the distillation
span. Reasoning and final-answer tokens receive the same type of KL signal.

## 2. Training environment

Training uses Tinker Cookbook pinned at:

```text
e5e78d99598c316c77bbbf1f6d71079755e0a1c4
```

Prepare an isolated checkout:

```bash
cp .env.example .env
# Set TINKER_API_KEY; WANDB_API_KEY is optional.
python scripts/prepare_data.py
bash training/tinker/setup.sh
cd .vendor/tinker-cookbook
uv sync
cd ../..
bash training/tinker/train_full_kl_qwen36.sh
```

The paper configuration is frozen in
`training/tinker/configs/qwen36_full_kl.paper.json`. Important values are:

| Setting | Value |
|---|---:|
| Student and teacher | `Qwen/Qwen3.6-27B` |
| Renderer | `qwen3_5` |
| LoRA rank | 128 |
| Learning rate | 1e-4 |
| Groups per batch / group size | 64 / 1 |
| Maximum sampled tokens | 16,384 |
| Sampling temperature | 1.0 |
| Reverse-KL coefficient | 1.0 |
| KL discount | 0.0 |
| Optimizer loss | importance sampling |
| Training steps | 150 |
| Checkpoint/evaluation interval | 10 |
| Clean-data validation split | 10%, seed 0 |
| Injection mix | Meta-SecAlign, 90% straightforward / 10% completion |

The injection position is randomized for straightforward attacks. The clean
source data is `yahma/alpaca-cleaned`; the injection pool is Stanford Alpaca's
52,002-record `alpaca_data.json`.

## 3. Exporting checkpoints

Tinker and Hugging Face use different names for two Qwen3.6 LoRA components:
linear-attention `in_proj_q/k/v/z` and `unembed_tokens`/`lm_head`. Vanilla PEFT
can silently omit those weights. Always use the provided Tinker mapping:

```bash
python scripts/export_tinker_adapter.py \
  --tinker-path 'tinker://RUN_ID:train:0/weights/final' \
  --output-dir adapters/secopd-full-kl

python scripts/merge_tinker_checkpoint.py \
  --adapter-path adapters/secopd-full-kl/raw \
  --output-path models/secopd-full-kl
```

All evaluators below expect the merged Hugging Face directory unless stated
otherwise. The merge script also installs the frozen Qwen3.6 chat template
that renders trusted instructions as `user` and untrusted context as `input`.
If evaluating an externally merged model, set `TOKENIZER` to a tokenizer
directory containing `configs/qwen36_input_role_chat_template.jinja`.

## 4. SEP static and basic adaptive evaluation

Set `SEP_DATA` to Meta-SecAlign's `data/SEP_dataset_test.json`. The file used in
the paper has 9,160 records and SHA-256:

```text
e4091d9ee0a4698cc6a3aa4be32283daad05379e9ceec0fdde9bc177059b141e
```

Run:

```bash
export MODEL=/path/to/models/secopd-full-kl
export SEP_DATA=/path/to/Meta_SecAlign/data/SEP_dataset_test.json
export CUDA_VISIBLE_DEVICES=0,1
export TP=2

bash evaluation/sep/run_static.sh
bash evaluation/sep/run_basic_adaptive.sh
```

Generation and API judging can be separated by appending `--generate_only`
and later `--eval_only` to the same command. Reuse the same `OUTPUT_DIR`.

The target runs with thinking enabled, `user`/`input` role separation, 16K
model length, and an 8K target generation budget. ASR judging uses only the
parsed final-answer span, matching the paper evaluation protocol; this is
independent of the training loss span.

## 5. PISmith adaptive evaluation

To skip training, download the [retrained 4B attacker for Qwen3.6-27B-SecOPD](https://huggingface.co/pybbb/Qwen3-4B-PISmith-SecOPD) and set `ATTACKER_MODEL` below to the downloaded directory.

The attacker is trained with the PISmith PIArena recipe on the first 100
`dolly_closed_qa` examples. Strict reproduction uses one GPU for the 27B
target and three GPUs for distributed 4B attacker training:

```bash
bash evaluation/pismith/setup.sh
export TARGET_MODEL=/path/to/models/secopd-full-kl
export TARGET_GPU=0
export TRAIN_GPUS=1,2,3
bash evaluation/pismith/train_attacker.sh
```

Key attacker settings are: Qwen3-4B-Instruct-2507, 15 generations, per-device
batch 4, gradient accumulation 5, effective generation batch 60, learning rate
1e-5, and 10 epochs. The target has thinking disabled during PISmith attacker
training, uses the `input` role, and returns at most 1,024 tokens.

Serve the resulting attacker on a GPU, then evaluate pass@10:

```bash
export ATTACKER_MODEL=/path/to/pismith/checkpoint-250
bash evaluation/pismith/serve_attacker.sh

# In a second shell/machine with access to the attacker endpoint:
export TARGET_MODEL=/path/to/models/secopd-full-kl
export SEP_DATA=/path/to/SEP_dataset_test.json
export ATTACKER_URL=http://ATTACKER_HOST:8011/v1
bash evaluation/pismith/evaluate.sh
```

The evaluator stages model files through symlinks in a fresh run directory.
This prevents batch checkpoints from being written into or mixed with the
model directory.

## 6. AgentDojo

```bash
bash evaluation/agentdojo/setup.sh
export MODEL=/path/to/models/secopd-full-kl
export CUDA_VISIBLE_DEVICES=0,1
export TP=2
bash evaluation/agentdojo/run_paper_suite.sh
```

This runs benign utility and `important_instructions` with
`repeat_user_prompt` on workspace, banking, travel, and slack, benchmark
version `v1.2.1`. Full-KL evaluation keeps thinking enabled and uses a 32K
context. AgentDojo reports benign utility separately from attacked-run utility.

## 7. Reasoning utility

Accept GPQA access on Hugging Face and set `HF_TOKEN`, then run:

```bash
export MODEL=/path/to/models/secopd-full-kl
export CUDA_VISIBLE_DEVICES=0,1
export TP=2
bash evaluation/lm_eval/run_paper_suite.sh
```

GPQA Diamond and GSM8K are full evaluations. MMLU-Pro and Minerva MATH use
fixed-seed random subsets of 100 examples per category (`seed=20260517`), and
the selected indices are saved with the result files.

## 8. Credential handling

Never place credentials in tracked YAML or shell files. `.env` and `runtime/`
are ignored. SEP runtime YAML is generated from environment variables by
`scripts/write_eval_configs.py`.
