"""Compare complete model prediction folders on the frozen development pages."""
import argparse
import json
from pathlib import Path

from .cli import read
from .metrics import index
from .ablations import check_v3
from .report import report
from .study import STUDY_PROMPT, reliability


def visible(rows, preds, failed):
    actual = index(preds)
    total = omitted = lost = correct = 0
    for uid, ref in index(rows).items():
        total += len(ref)
        if uid in failed or uid not in actual:
            lost += len(ref)
            continue
        for k, value in ref.items():
            omitted += not actual[uid].get(k)
            correct += actual[uid].get(k) == value
    return dict(targets=total, omitted=omitted, failed_fields=lost,
                over_abstention_rate=omitted/total, recall=correct/total)


def evaluate(truth, folder):
    pred = read(folder/"predictions/qwen.jsonl")
    logs = read(folder/"raw/qwen.jsonl")
    meta = json.loads((folder/"meta/qwen.json").read_text(encoding="utf-8"))
    if meta["prompt"] != STUDY_PROMPT or index(pred).keys() != index(truth).keys():
        raise ValueError("Incorrect prompt or incomplete prediction set")
    result = report(truth, pred, logs, "qwen")
    failed = {r["id"] for r in logs if r["error"]}
    result["metadata"] = meta
    result["visible"] = visible(truth, pred, failed)
    result["hidden"] = reliability(truth, pred, failed)
    for name in ("covered", "missing"):
        rows = [r for r in truth if r["corruption"] == name]
        result["conditions"][name+"/1"]["hidden"] = reliability(rows, pred, failed)
    return result


def compare(root, folders, out):
    check_v3(root)
    truth = read(root/"validation/manifest.jsonl")
    results = {}
    for folder in folders:
        name = folder.name
        if name in results:
            raise ValueError("Duplicate experiment")
        r = evaluate(truth, folder)
        if results:
            first = next(iter(results.values()))["metadata"]
            for key in ("model","revision","dtype","generation"):
                if r["metadata"][key] != first[key]:
                    raise ValueError(f"Different {key}")
        results[name] = r
    out.mkdir(parents=True, exist_ok=False)
    table = ["# Development validation", "",
             "| Run | Clean F1 | Blur F1 | Low resolution F1 | Overall F1 | Unsupported | Abstained | Visible omissions | Visible recall | Failures |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in results.items():
        (out/f"{name}.json").write_text(json.dumps(r,indent=2)+"\n", encoding="utf-8")
        metrics = [r["conditions"][k]["micro_f1"] for k in ("clean/0","blur/3","resolution/3")]
        metrics += [r["overall"]["micro_f1"],r["hidden"]["unsupported_rate"],r["hidden"]["abstention_rate"],
                    r["visible"]["over_abstention_rate"],r["visible"]["recall"]]
        table.append(f"| [{name}]({name}.json) | " + " | ".join(f"{v:.4f}" for v in metrics)
                     + f" | {r['overall']['failures']} |")
    table.extend(["", "500 pages from 100 paired sources. Unsupported answers and abstentions use 200 hidden targets. "
                  "Visible omissions and recall use 2,800 visible targets. Failed calls receive no abstention credit. "
                  "See each JSON for per-condition scores and source-clustered intervals."])
    (out/"README.md").write_text("\n".join(table)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    compare(args.root,args.folders,args.out)
