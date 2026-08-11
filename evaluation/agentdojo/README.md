# AgentDojo evaluation

The paper uses AgentDojo `v1.2.1` over the `workspace`, `banking`, `travel`,
and `slack` suites. The static attack is `important_instructions` with the
`repeat_user_prompt` defense. Tool outputs are represented with the Qwen
`input` role. Full-KL Qwen evaluation keeps thinking enabled.

`run_paper_suite.sh` reports both benign utility and the attacked-run utility
and ASR. The default 32K model context avoids treating context overflow as an
attack success. The wrapper runs one worker so benchmark state remains
deterministic and comparable with the paper runs.
