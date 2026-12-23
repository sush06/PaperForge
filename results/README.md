# Evaluation results

| Study | Data | Reports |
|---|---|---|
| OCR and zero-shot extraction | 200 invoices, 560 pages | [Summary](baselines/summary.json) · [Original OCR](baselines/tesseract.json) · [Revised parser](baselines/parser-v2.json) · [Qwen](baselines/qwen.json) |
| Synthetic fine-tuning | 100 invoices, 500 pages | [E0–E3 in the combined table](ablations/README.md) · [Input hashes](fine-tuning/inputs.json) |
| Abstention and layout diversity | Same 500 pages | [E0–E5](ablations/README.md) · [Input hashes](ablations/inputs.json) |

The baseline suite used different date formats, prompts and damage distributions. Compare scores within each study. The six-run table includes the original four models for reference.

Replaying the same OCR words with improved label and column handling raised clean micro F1 from 0.808 to 0.955. Those parser changes used errors from this validation set. Replay does not measure new inference latency.

To reproduce the replay after generating both baseline model reports and saving their raw outputs, run the following from the project root.

```sh
uv run python scripts/archive_baselines.py runs/replay runs/baselines/manifest.jsonl runs/ocr-vlm
```

[Methodology and setup](../README.md#reproduce-the-experiments)
