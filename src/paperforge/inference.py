"""Run a model over exported images and save predictions, raw outputs and errors.

Heavy dependencies (pytesseract, torch, transformers) are imported only inside
the model loaders, so the CPU package stays light. The runner sees only image
files named by opaque document IDs, never the manifest.
"""
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from .parse import parse_json_response, parse_ocr_words

PROMPT = (
    "Extract these fields from the invoice image and reply with one JSON object only.\n"
    "Keys: vendor, invoice_id, date, subtotal, tax, total.\n"
    "Every value is a JSON string. Write dates as YYYY-MM-DD. Write amounts in USD "
    'with two decimals and no currency symbol or thousands separators, like "1234.50".\n'
    "Leave out any key whose value does not appear in the document."
)
QWEN_ID = "Qwen/Qwen3-VL-4B-Instruct"
GENERATION = {"max_new_tokens": 256, "do_sample": False}


def load_tesseract(revised=False):
    from .parse import parse_ocr_v2
    parser = parse_ocr_v2 if revised else parse_ocr_words
    import pytesseract
    from PIL import Image

    def predict(path):
        with Image.open(path) as image:
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        words = [
            {"text": t, "left": l, "top": tp, "right": l + w, "bottom": tp + h, "conf": float(c)}
            for t, l, tp, w, h, c in zip(data["text"], data["left"], data["top"],
                                         data["width"], data["height"], data["conf"])
            if t.strip()
        ]
        return words, parser(words), None

    info = {"engine": "tesseract", "tesseract": str(pytesseract.get_tesseract_version()),
            "pytesseract": _version("pytesseract"), "config": "default (--oem 3 --psm 3)",
            "parser": f"paperforge.parse.{parser.__name__}"}
    return predict, info


def load_qwen(model_id=QWEN_ID, revision=None, prompt=PROMPT, adapter=None):
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForImageTextToText, AutoProcessor

    revision = revision or HfApi().model_info(model_id).sha
    # The T4 has no bfloat16, so run in float16.
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, revision=revision, dtype=torch.float16, device_map="cuda")
    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()

    def predict(path):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": str(path)}, {"type": "text", "text": prompt}]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, **GENERATION)
        text = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0]
        fields, error = parse_json_response(text)
        return text, fields, error

    info = {"engine": "transformers", "model": model_id, "revision": revision,
            "dtype": "float16", "prompt": prompt, "generation": GENERATION,
            "adapter": str(adapter) if adapter else None,
            "image_processor": {k: v for k, v in vars(processor.image_processor).items()
                                if isinstance(v, (int, float, str, bool)) or k == "size"},
            "torch": torch.__version__, "transformers": _version("transformers")}
    return predict, info


def _version(package):
    from importlib.metadata import version
    return version(package)


def hardware():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(gpu=props.name, vram_gb=round(props.total_memory / 1e9, 1),
                        cuda=torch.version.cuda)
    except ImportError:
        pass
    return info


def run(name, predict, images, out, info=None, sync=None):
    """Predict every image in `images` (paths named <id>.png) and write artifacts to `out`.

    Writes predictions/<name>.jsonl (scorable), raw/<name>.jsonl (raw output,
    latency, error per document), errors/<name>.jsonl and meta/<name>.json.
    A failed document gets empty fields and an error entry; nothing is filled in.
    `sync` is called around each prediction to make GPU timings honest.
    """
    out = Path(out)
    for folder in ("predictions", "raw", "errors", "meta"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    images = sorted(Path(p) for p in images)
    predictions, raws, errors = [], [], []
    for path in images:
        uid = path.stem
        if sync:
            sync()
        start = time.perf_counter()
        try:
            raw, fields, error = predict(path)
        except Exception as exc:  # recorded, never hidden
            raw, fields, error = None, {}, f"{type(exc).__name__}: {exc}"
        if sync:
            sync()
        latency = time.perf_counter() - start
        if error:
            fields = {}
            errors.append({"id": uid, "error": error})
        predictions.append({"id": uid, "fields": fields})
        raws.append({"id": uid, "raw": raw, "latency_s": round(latency, 4), "error": error})
    for folder, rows in (("predictions", predictions), ("raw", raws), ("errors", errors)):
        with (out / folder / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as file:
            for row in rows:
                print(json.dumps(row), file=file)
    meta = {"name": name, "documents": len(images), "failures": len(errors),
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": hardware(), **(info or {})}
    if name == "qwen" and sync is not None:
        import torch
        meta["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    (out / "meta" / f"{name}.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta
