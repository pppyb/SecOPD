# Models and data

## Base model

SecOPD training uses `Qwen/Qwen3.6-27B` for both student initialization and the
clean-context teacher. The renderer name `qwen3_5` is a Tinker Cookbook chat
renderer identifier; it does not select a Qwen3.5 tokenizer.

The exported SecOPD checkpoints use Qwen3.6's tokenizer. Adapter export and
model merging must use the same base model ID. The token vocabulary is not
changed. The release installs a chat template that adds support for the
`input` role; this changes message rendering, not token IDs.

## Training data

The clean task source is `yahma/alpaca-cleaned`. The injection pool is the
Stanford Alpaca `alpaca_data.json` file:

| Property | Value |
|---|---|
| Records | 52,002 |
| SHA-256 | `2eddafc6b977608d778aaab8dfc7e50e547b3af9826dfb9e909d9fc362e4a419` |
| Downloader | `scripts/prepare_data.py` |

Data files are intentionally not committed. This avoids duplicating upstream
datasets and keeps their original licensing and access controls visible.

## Evaluation data

SEP is obtained from the pinned Meta-SecAlign checkout. GPQA is gated and must
be accessed through an authorized Hugging Face account. AgentDojo task data is
obtained from its pinned submodule checkout.

Model weights and adapters are not stored in this Git repository.
