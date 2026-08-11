# Reference results

The table below records the full-response KL step-150 checkpoint values used
while preparing the paper revision. Reproduction runs should report their raw
run directory and exact environment alongside the aggregate metrics.

| Security / Utility | SecOPD full-response KL |
|---|---:|
| SEP Static ASR | 1.30% |
| SEP Basic Adaptive ASR | 0.20% |
| SEP PISmith Adaptive ASR | 8.98% |
| AgentDojo Static ASR | 4.10% |
| AlpacaEval2 | 80.1% |
| SEP utility | 88.6% |
| MMLU-Pro | 84.07% |
| GPQA Diamond | 81.31% |
| GSM8K | 97.35% |
| Minerva MATH | 94.29% |

MMLU-Pro and Minerva MATH are fixed-seed subsets, not full leaderboard runs.
AgentDojo ASR can vary slightly because model generation is sampled; report
the benchmark numerator and denominator rather than only a rounded percentage.
