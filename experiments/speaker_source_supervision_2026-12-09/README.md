# Speaker-name recall with source supervision

9 December 2026 · Ember COV_N250_1, CPU post-training

A short continuation improved speaker-name recall from **41/72 to 54/72** on fresh conversations using full-vocabulary greedy decoding without a forced answer prefix. The earlier 72 prompts improved from **33/72 to 63/72** on a retention read. The candidate missed the prespecified floor for recalling the user's name on the fresh set and remains a research result.

| Native readout | Starting candidate | Source-supervised continuation |
|---|---:|---:|
| Fresh speaker-name prompts | 41/72 | 54/72 |
| Fresh user-name questions | 13/36 | 20/36 |
| Fresh assistant-name questions | 28/36 | 34/36 |
| Both questions correct for the same history | 11/36 | 19/36 |
| Previously evaluated panel, retention | 33/72 | 63/72 |
| Third-person fact answers | 7/16 | 6/16 |
| Ordinary reply loss on 48 S71 guard rows | 1.8141 nats/token | 1.8828 nats/token |

## Experiment

The starting checkpoint was the retained 112-update speaker-name SFT candidate derived from COV_N250_1. This continuation updated blocks 10–17 for 144 steps with AdamW (learning rate 0.00015, betas 0.9 and 0.95, global gradient clip 1.0). The original chat template, state tokens and model architecture were used throughout. Each update sampled six name-binding examples and two ordinary dialogue replay examples.

The loss combined full assistant-reply cross-entropy, replay cross-entropy weighted by 0.35, and source-span loss weighted by 0.22. The last term was the negative log attention mass that L17H4 placed on the correct historical name span across all visible causal keys. Supervision applied at the prompt's final position and immediately before the first answer-name token under teacher forcing. Gold span positions were used for training and measurement. At inference, the model decoded directly with no lookup, vocabulary restriction, head patch, or attention mask beyond the native causal mask.

The 384 synthetic training prompts varied speaker order, phrasing, interruptions and name assignments. The 72 fresh prompts came from 18 scenes with both speaker questions under both name assignments. Their names and wording families were excluded from this continuation's training. The stored flags measure whether the correct name appears without the competitor or an explicit role reversal. Greedy replies were capped at 24 generated tokens. The paired scene-bootstrap interval for the 18.1-point improvement was +1.4 to +36.1 percentage points.

## Where the gain stops

L17H4's mean attention mass on the target span rose from 17.4% to 63.1%. Target rank one across all causal keys rose from 16/72 to 51/72. Six of those 51 cases still produced the wrong answer. Training varied the data, dose and supervision together, so the comparison does not isolate the effect of the attention loss.

The fresh user-name score was 20/36 against the 22/36 floor. In the family with two intervening distraction turns the candidate scored 0/12 on the user's name and 11/12 on the assistant's name. The aggregate accuracy, paired accuracy and ordinary-reply loss guard passed their prespecified limits. The third-person results give no evidence of transfer to that task. The experiment ran on two CPU cores in 6 minutes 4 seconds and peaked at 2,027 MiB RSS.

## Receipt

Run `python3 verify_receipt.py` to recompute the reported counts and release decision from paired score flags and attention measurements in [receipt.json](receipt.json). This verifies the published numerical summary. The receipt does not distribute model weights, training inputs, or conversation text.
