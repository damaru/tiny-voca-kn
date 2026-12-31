# Training logs

Raw logs copied from `data/kn/` of the training workspace as proof of work.

| File | What it records |
|---|---|
| `import-neutral.log` | Rasa neutral-style import (`WIKI CONV NEWS BOOK`) to 24 kHz FLAC |
| `import-extra.log` | Rasa extra-style import (`PROPER NOUN`, `FEAR`, `HAPPY`, etc.) |
| `pipeline-v1.log` | v1 feature preparation, annotation and training run |
| `pipeline-v2.log` | v2 neutral-only preparation, annotation and 20k-step training |
| `pipeline-v3.log` | v3 extra-style preparation, merge, combined annotation and 20k-step GAN + perceptual training |

Each pipeline log ends with `EXIT=0`. Training metrics are also available in
`reports/run_v2_metrics.jsonl` and `reports/run_v3_metrics.jsonl`; annotation
summaries are in `reports/annotations_v2_summary.json` and
`reports/annotations_v3_summary.json`.
