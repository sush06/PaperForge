# PaperForge

[Try E4 on Hugging Face](https://huggingface.co/spaces/sushr06/PaperForge) · [Run in Colab](https://colab.research.google.com/github/sush06/PaperForge/blob/main/E4.ipynb) · [Model weights](https://huggingface.co/sushr06/PaperForge-E4) · [Benchmark results](results/README.md)

Start with a synthetic sample. Only upload non-sensitive invoices to hosted services.

PaperForge extracts six fields from invoices and measures how well a small vision-language model handles damaged scans and missing information. The local workspace lets you review an invoice beside the extracted values, make corrections and export JSON or CSV.

![Invoice review with a synthetic example](assets/workspace.png)

## Findings

On 100 synthetic invoices, replacing half of the 500 clean training examples with degraded copies raised field F1 from **0.840 to 0.882** under heavy blur and from **0.823 to 0.860** at low resolution. The mixed model still returned a value for every hidden field.

Training on examples with missing or covered fields changed that behavior. E4 omitted all 200 hidden targets and supplied a value for all 2,800 visible fields. Some values were wrong. Visible-field recall fell from 94.4% to 94.1% compared with E2.

| Experiment | Training invoices | Clean F1 | Blur F1 | Low resolution F1 | Overall F1 |
|---|---:|---:|---:|---:|---:|
| E0 · Qwen3-VL-4B base | 0 | 1.000 | .825 | .823 | .886 |
| E1 · Clean | 500 | .998 | .840 | .823 | .895 |
| E2 · Mixed | 500 | .998 | .882 | .860 | .911 |
| E3 · Mixed, larger sample | 2,000 | .998 | .910 | .900 | .924 |
| E4 · Missing and covered fields | 500 | .998 | .872 | .857 | .941 |
| E5 · Additional layouts | 500 | .998 | .880 | .862 | .911 |

These are development results from one seed. Every source contributes five views, so two fifths of the overall score comes from pages with a hidden field. E3 used four times the data and optimizer steps of E2. E5 matched E2 on familiar layouts. These experiments do not establish performance on unfamiliar layouts or real invoices.

[Detailed measurements](results/README.md) · [Training configuration](configs/qlora.json) · [Evaluation code](src/paperforge/report.py)

## Selected document comparisons: Tesseract vs. E4 

Three manually selected uploads illustrate behavior outside the synthetic development suite. These are qualitative case studies, not a representative real-world benchmark. The comparison uses the workspace's offline Tesseract.js + rules parser and E4 (Hugging Face), with one observed run per engine and document. [Comparison images](assets/real-comparisons)

| Document | Tesseract fields populated | E4 fields populated | Tesseract elapsed | E4 elapsed |
|---|---:|---:|---:|---:|
| Business Agency · service invoice | 0/6 | 4/6 | 1.25 s | 10.07 s |
| PetSmart · retail receipt | 3/6 | 5/6 | 2.28 s | 9.75 s |
| DHL Express · customs invoice | 1/6 | 6/6 | 3.39 s | 11.97 s |
| **Total / mean** | **4/18 (22.2%)** | **15/18 (83.3%)** | **2.31 s** | **10.60 s** |

Field coverage counts nonempty outputs, not correct values. Missing fields can be correct abstentions; populated fields can be incorrect. Elapsed times are those displayed by the workspace, not controlled model-only latency measurements.

<details open>
<summary><strong>1. Business Agency — recovering fields from a service invoice</strong></summary>

| Field | Document reference | Tesseract | E4 |
|---|---|---|---|
| Vendor | Business Agency | Missing | Missing |
| Invoice number | Redacted | Missing | Matches reference |
| Invoice date | 2026-07-16 | Missing | 2026-07-16 |
| Subtotal | 1,800.00 USD | Missing | 1,800.00 |
| Tax | 0.00 USD | Missing | Missing |
| Total | 1,800.00 USD | Missing | 1,800.00 |

E4 recovered four correct values where the workspace OCR parser produced none. Its raw output omitted both vendor and explicit zero tax: 4/4 returned values were correct, but only 4/6 reference fields were recovered.

</details>

<details open>
<summary><strong>2. PetSmart — monetary precision on a retail receipt</strong></summary>

| Field | Document reference | Tesseract | E4 |
|---|---|---|---|
| Vendor | PetSmart | Missing | PetSmart |
| Invoice number | Not visible | Missing | Missing |
| Invoice date | Not visible | Missing | 2023-12-25 (unsupported) |
| Subtotal | 17.98 USD | 1,758.00 | 17.98 |
| Tax | 1.08 USD | 108.00 | 1.08 |
| Total charged | 0.00 USD | 0.00 | 0.00 |

E4 corrected both monetary parsing errors and recovered the vendor while preserving the explicit zero total charged. Both engines correctly omitted the absent invoice number. E4 nevertheless returned a date not supported by the supplied receipt; this illustrates why a populated field needs verification.

</details>

<details open>
<summary><strong>3. DHL Express — dense layout with repeated identifiers and customs charges</strong></summary>

| Field | Document reference | Tesseract | E4 |
|---|---|---|---|
| Vendor | DHL Express (India) Pvt. Ltd. | Missing | Matches reference |
| Invoice number | Redacted | Missing | Matches reference |
| Invoice date | 2017-01-19 | Missing | 2017-01-19 |
| Subtotal | No explicit subtotal | Missing | 2,548.00 (unsupported as subtotal) |
| Tax | Nonzero (service tax 418.00 INR plus other charges) | Missing | 0.00 (incorrect) |
| Total payable | 2,548.00 INR | 2,548.00 | 2,548.00 |

E4 distinguished the vendor, invoice number and issue date despite multiple identifiers. Both engines recovered the payable amount numerically. The tax breakdown was not extracted correctly, and the workspace's USD display is unsuitable for this INR invoice. Currency is outside the current six-field schema; this example probes behavior beyond the supported USD workflow.

</details>

The three examples show improved extraction coverage with E4, alongside higher observed elapsed time and remaining issues with unsupported values, missing visible fields and non-USD invoices. Raw invoices and screenshots are not published because they contain private customer and payment information; identifiers in these transcriptions are redacted. 

## Run the workspace

Use Python 3.11+, uv and Node 22.12+ from the repository root.

```sh
npm ci --prefix web
npm run build --prefix web
uv run --locked --extra app uvicorn paperforge.app:app --host 127.0.0.1 --port 8064
```

Hosted requests use anonymous quota by default. To use your own quota, run `uv run --locked --extra app hf auth login` with a read token. In PowerShell, set `$env:PAPERFORGE_HF_LOGIN = "1"` before starting the server with the command above and append `--no-proxy-headers`. Keep the server on localhost. This lets local users spend your quota. The server sends the token only to the PaperForge Space. Unset the variable and restart to return to anonymous access.

Open the [local demo](http://127.0.0.1:8064). Try the sample or an English USD invoice in PNG, JPEG or single-page PDF format. The upload limit is 10 MB and the image limit is 20 megapixels. Green checks indicate populated values. Review amounts before exporting.

The workspace selects local E4 when configured. Otherwise, **Send to E4** sends a rendered PNG to the [PaperForge Space](https://huggingface.co/spaces/sushr06/PaperForge) for that request. Hugging Face temporarily stores uploads and results. Use only non-sensitive invoices. If the Space is busy, retry or choose **Use offline OCR**. Offline OCR runs Tesseract.js locally with bundled English data and a rules parser. It differs from the native Tesseract baseline. The API keeps no invoice database. GPU inference uses a temporary PNG. Keep the server bound to localhost.

The comparison examples pair live OCR with saved E4 predictions for the same synthetic pages. For live GPU inference, install the app and GPU dependencies in the same environment and set PAPERFORGE_CUDA=1 before starting the server. Set PAPERFORGE_ADAPTER to the E4 adapter directory if it differs from runs/train-E4/adapter. Weights download on first use. Trained adapters and raw invoices are excluded from this repository.

With a trained E4 adapter, run `python scripts/build_colab.py` to create a private notebook under `runs/`. On a CPU laptop, use **Run E4 in Colab** to export the PNG. Run the notebook on a GPU, upload only documents you have permission to share with Google, then import the result JSON into the workspace. The app checks the image digest and model revision.

## Reproduce the experiments

### OCR and zero-shot baselines

```sh
uv sync --locked
uv run paperforge suite --out runs/baselines --count 200 --paired 20 --seed 42
uv run paperforge export runs/baselines/manifest.jsonl --split validation --out runs/baseline-images
uv run python scripts/check_suite.py runs/baselines/manifest.jsonl runs/baseline-images
```

This creates 200 clean pages. Twenty also have three severity levels each of blur, JPEG compression, rotation, noise, downsampling and uneven lighting. Compare each condition to its 20 paired originals. The checker prints a fingerprint of decoded pixels. Use fresh output directories.

For native OCR, install Tesseract with English data and pytesseract in the active Python environment. The original run used Tesseract 5.3.4 and pytesseract 0.3.13. Run the commands below in that environment. For zero-shot inference substitute qwen for tesseract and pass the model revision to predict.

```sh
paperforge predict --images runs/baseline-images --model tesseract --out runs/ocr-vlm
paperforge report runs/baselines/manifest.jsonl runs/ocr-vlm --model tesseract --out runs/tesseract-v2.json
```

### Fine-tuning and ablations

The GPU runs used a Tesla T4, Python 3.13.18, PyTorch 2.14.1+cu130, Transformers 5.24.1, PEFT 0.22.0, bitsandbytes 0.51.0, Accelerate 1.16.0 and Pillow 13.0.0. Install the project with pip install -e . in the GPU environment. The CPU lockfile excludes GPU dependencies.

```sh
python -I scripts/launch.py study runs/study
python -I scripts/launch.py study runs/study --check results/fine-tuning/inputs.json
python -I scripts/launch.py ablations runs/study
python -I scripts/launch.py cli export runs/study/validation/manifest.jsonl --split validation --out runs/images
python -I scripts/launch.py training runs/study E4
```

The last command verifies the inputs without training. All training runs start from the same pinned Qwen checkpoint. QLoRA uses NF4 weights, FP16 computation and rank-8 adapters on decoder query and value projections. The vision tower is frozen. Only answer tokens contribute to loss. Each optimizer update accumulates four examples. One epoch takes 125 updates for the 500-example runs and 500 for E3.

E4 uses 150 clean, 150 degraded, 100 missing-field and 100 covered-field examples. Each hidden target is a vendor or invoice number. E5 changes the positions of invoice sections on 200 of E2’s pages while preserving their contents and degradation. Training and validation share vendor vocabulary and masking patterns.

```sh
python -I scripts/launch.py training runs/study E4 --mode full --out runs/train-E4
python -I scripts/launch.py cli predict --study --model qwen --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --adapter runs/train-E4/adapter --images runs/images --out runs/E4
python -I scripts/launch.py cli report runs/study/validation/manifest.jsonl runs/E4 --model qwen --out runs/E4.json
```

Repeat with E1, E2, E3 and E5 in separate output directories. For E0 skip training and omit the adapter argument. Evaluation uses the same FP16 base, prompt and greedy decoding for every run. Only image files go to inference. Append --resume to the original training command to recover from a saved optimizer boundary with the same code and environment.

```sh
python -I scripts/launch.py compare runs/study runs/comparison runs/E0 runs/E1 runs/E2 runs/E3 runs/E4 runs/E5
```

Field F1 matches normalized key-value pairs after case folding and whitespace normalization. An incorrect value contributes a false positive and a false negative. Document exact match requires every field to match. Confidence intervals resample source invoices together with their variants. Failed calls get empty predictions and no abstention credit.

## Tests

```sh
uv run --locked --extra app pytest -q
npx --prefix web playwright test web/workspace.spec.ts --workers=1
```

The browser test requires Chrome and the local workspace running on port 8064. The optimizer recovery test requires PyTorch.
