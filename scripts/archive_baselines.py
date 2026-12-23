"""Recompute the historical scores and replay OCR v2 without rerunning Tesseract."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from paperforge.cli import read
from paperforge.metrics import score
from paperforge.parse import parse_ocr_words, parse_ocr_v2
from paperforge.report import report
from paperforge.study import field_errors, write


def archive(manifest, root, reports, out):
    truth = read(manifest)
    out.mkdir(parents=True, exist_ok=False)
    config = {"seed": 42, "sources": 200, "paired": 20, "version": 2,
              "manifest_sha256": sha256(manifest.read_bytes()).hexdigest()}
    summary = {}

    def save(name, data):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def summarize(name, preds):
        clean = [r for r in truth if r["severity"] == 0]
        ids = {r["id"] for r in clean}
        errors = field_errors(truth, preds)
        write(out / f"{name}-errors.jsonl", errors)
        summary[name] = {"overall": score(truth, preds),
                         "clean": score(clean, [p for p in preds if p["id"] in ids]),
                         "sources_with_errors": len({e["source_id"] for e in errors})}

    for model in ("qwen", "tesseract"):
        pred_path = root / "predictions" / f"{model}.jsonl"
        raw_path = root / "raw" / f"{model}.jsonl"
        preds, raw = read(pred_path), read(raw_path)
        config[model] = {p.parent.name: sha256(p.read_bytes()).hexdigest() for p in (pred_path, raw_path)}
        results = report(truth, preds, raw, model)
        original = json.loads((reports / f"{model}-v2.json").read_text(encoding="utf-8"))
        if results["overall"] != original["overall"]:
            raise ValueError("Historical report mismatch")
        save(model, original)
        summarize(model, preds)
        if model == "tesseract":
            def replay(parser):
                return [{"id": r["id"], "fields": parser(r["raw"]) if not r["error"] else {}} for r in raw]
            if replay(parse_ocr_words) != preds:
                raise ValueError("Historical parser drift")
            revised = replay(parse_ocr_v2)
            summarize("parser-v2", revised)
            save("parser-v2", {"method": "replayed stored OCR words, no new timings",
                               "conditions": {k: {key:v for key,v in group.items() if key not in ("p50_s","p95_s")}
                                              for k,group in report(truth,revised,raw,model)["conditions"].items()}})
    save("experiment_config", config)
    save("summary", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--reports", type=Path, default=Path("runs"))
    args = parser.parse_args()
    archive(args.manifest, args.artifacts, args.reports, args.out)
