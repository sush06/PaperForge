import argparse
import json
import shutil
from pathlib import Path

from .generate import generate
from .metrics import score


def read(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def export_images(manifest, split, out, limit=None):
    """Copy a split's images to `out` as <id>.png. No fields, boxes or layout leave."""
    rows = [r for r in read(manifest) if r["split"] == split][:limit]
    out.mkdir(parents=True, exist_ok=False)
    paths = []
    for row in rows:
        target = out / f"{row['id']}.png"
        shutil.copyfile(manifest.parent / row["image"], target)
        paths.append(target)
    return paths


def run_model(model, images, out, revision=None, study=False, adapter=None):
    from . import inference
    if adapter and (not study or model != "qwen"):
        raise ValueError("Adapters require --study --model qwen")
    if study and (out / "meta" / f"{model}.json").exists():
        raise ValueError("Use a new artifact directory for each experiment")
    if model == "tesseract":
        predict, info = inference.load_tesseract(revised=study)
        sync = None
    else:
        import torch
        from .study import STUDY_PROMPT
        predict, info = inference.load_qwen(revision=revision,
                                            prompt=STUDY_PROMPT if study else inference.PROMPT,
                                            adapter=adapter)
        sync = torch.cuda.synchronize
        import tempfile
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:  # exclude one-off setup from latency
            Image.new("RGB", (900, 1100), "white").save(Path(tmp) / "warmup.png")
            predict(Path(tmp) / "warmup.png")
        info["warmup"] = "one untimed call on a blank page"
        sync()
        torch.cuda.reset_peak_memory_stats()
    paths = sorted(images.glob("*.png"))
    if not paths:
        raise ValueError("No PNGs to predict")
    return inference.run(model, predict, paths, out, info, sync)


def main():
    parser = argparse.ArgumentParser(prog="paperforge")
    commands = parser.add_subparsers(dest="command", required=True)
    suite = commands.add_parser("suite", help="generate a separate robustness split")
    suite.add_argument("--out", type=Path, required=True)
    suite.add_argument("--split", choices=["train", "validation", "seen", "unseen"], default="validation")
    suite.add_argument("--count", type=int, default=200)
    suite.add_argument("--paired", type=int, default=20)
    suite.add_argument("--seed", type=int, default=42)
    summary = commands.add_parser("report", help="score one evaluation split with raw timings")
    summary.add_argument("manifest", type=Path)
    summary.add_argument("artifacts", type=Path)
    summary.add_argument("--model", choices=["qwen", "tesseract"], required=True)
    summary.add_argument("--out", type=Path, required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--count", type=int, default=10)
    gen.add_argument("--seed", type=int, default=42)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("--split", required=True, choices=["validation", "seen", "unseen"])
    export = commands.add_parser("export", help="copy one split's images, named by ID, with no labels")
    export.add_argument("manifest", type=Path)
    export.add_argument("--split", required=True, choices=["validation", "seen", "unseen"])
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--limit", type=int)
    predict = commands.add_parser("predict", help="run a model over exported images")
    predict.add_argument("--model", required=True, choices=["tesseract", "qwen"])
    predict.add_argument("--images", type=Path, required=True)
    predict.add_argument("--out", type=Path, required=True)
    predict.add_argument("--revision")
    predict.add_argument("--study", action="store_true", help="use study prompt or revised OCR parser")
    predict.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "suite":
            from .suite import build
            rows = build(args.out, args.split, args.count, args.paired, args.seed)
            print(f"{len(rows)} pages in {args.out}")
        elif args.command == "report":
            from .report import report
            name = args.model
            meta = json.loads((args.artifacts / "meta" / f"{name}.json").read_text(encoding="utf-8"))
            truth = read(args.manifest)
            preds = read(args.artifacts / "predictions" / f"{name}.jsonl")
            logs = read(args.artifacts / "raw" / f"{name}.jsonl")
            result = report(truth, preds, logs, name)
            if truth[0].get("version") == 3:
                from .study import STUDY_PROMPT, field_errors, reliability
                if name == "qwen" and meta.get("prompt") != STUDY_PROMPT:
                    raise ValueError("Wrong study prompt")
                failed = {r["id"] for r in logs if r["error"]}
                result["reliability"] = {
                    kind: reliability([r for r in truth if r["corruption"] == kind], preds, failed)
                    for kind in ("missing", "covered")}
                result["field_errors"] = field_errors(truth, preds)
            result["metadata"] = meta
            with args.out.open("x", encoding="utf-8") as file:
                json.dump(result, file, indent=2)
            print(args.out)
        elif args.command == "generate":
            generate(args.out, args.count, args.seed)
            print(args.out / "manifest.jsonl")
        elif args.command == "export":
            for path in export_images(args.manifest, args.split, args.out, args.limit):
                print(path)
        elif args.command == "predict":
            print(json.dumps(run_model(args.model, args.images, args.out, args.revision,
                                       args.study, args.adapter), indent=2, default=str))
        else:
            truth = [r for r in read(args.manifest) if r["split"] == args.split]
            print(json.dumps(score(truth, read(args.predictions)), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
