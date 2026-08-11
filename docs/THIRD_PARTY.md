# Third-party provenance

This release contains small source overlays rather than forks of complete
third-party repositories.

| Component | Pinned revision | License / notice |
|---|---|---|
| Tinker Cookbook | `e5e78d99598c316c77bbbf1f6d71079755e0a1c4` | Apache-2.0; `licenses/Tinker-Cookbook-LICENSE.txt` |
| Meta-SecAlign | `2031502bdf5a046b437ec835c6b05ff468aa0699` | CC BY-NC 4.0; root `LICENSE` |
| PISmith | `16865a73b1930ac98fc90d517f1ab20d532f912b` | MIT; `licenses/PISmith-MIT.txt` |
| AgentDojo | `d3640b5b03a88eb44dad96852e1de1ef437d836e` (pinned by Meta-SecAlign) | See `licenses/AgentDojo-LICENSE.txt` |

The Tinker training overlay includes the full-response KL recipe and the
minimal supporting modifications required by that recipe. The PISmith overlay
adds Qwen thinking controls, `input`-role target formatting, target query
parallelism, and Gemini judge support. The AgentDojo overlay adds the local
OpenAI-compatible Qwen provider and tool-call parsing used in the experiments.

Component-specific license terms govern third-party-derived files. The root
license applies to the Meta-SecAlign-derived release as distributed here.
