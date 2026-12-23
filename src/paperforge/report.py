"""Summarize one model's artifacts without treating repeated scans as independent."""
import json
import random
from collections import Counter, defaultdict

from .metrics import index, score


def percentile(values, p):
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    low = int(pos)
    return ordered[low] + (pos - low) * (ordered[min(low + 1, len(ordered)-1)] - ordered[low])


def interval(clusters):
    rng = random.Random(42)
    samples = []
    for _ in range(1000):
        correct, denominator = zip(*rng.choices(clusters, k=len(clusters)))
        samples.append(2 * sum(correct) / sum(denominator))
    return [percentile(samples, p) for p in (0.025, 0.975)]


def invalid_json(row):
    if row["raw"] is None:
        return False  # Runtime failures counted separately.
    try:
        return not isinstance(json.loads(row["raw"]), dict)
    except (ValueError, TypeError):
        return True


def report(truth, predictions, raw, model):
    overall = score(truth, predictions)
    expected, actual = index(truth), index(predictions)
    logs = {r["id"]: r for r in raw}
    if len(logs) != len(raw) or logs.keys() != expected.keys():
        raise ValueError("Expected exactly one raw log per reference ID")
    if any(r["error"] and actual.get(r["id"]) for r in raw):
        raise ValueError("Failed predictions must have empty fields")

    def summarize(rows):
        refs, guesses, hits = Counter(), Counter(), Counter()
        clusters = defaultdict(lambda: [0, 0])
        timings = []
        missing = failures = invalid = exact = 0
        for row in rows:
            uid = row["id"]
            ref, pred = expected[uid], actual.get(uid, {})
            log = logs[uid]
            timings.append(log["latency_s"])
            failures += bool(log["error"])
            invalid += model == "qwen" and invalid_json(log)
            exact += ref == pred
            refs.update(ref.keys())
            guesses.update(pred.keys())
            match = [k for k in ref if ref[k] == pred.get(k)]
            hits.update(match)
            missing += len(ref.keys() - pred.keys())
            cluster = clusters[row["source_id"]]
            cluster[0] += len(match)
            cluster[1] += len(ref) + len(pred)
        fields = {
            k: {"precision": hits[k] / max(1, guesses[k]), "recall": hits[k] / refs[k],
                "f1": 2 * hits[k] / (refs[k] + guesses[k])}
            for k in sorted(refs)
        }
        return dict(documents=len(rows), sources=len(clusters), failures=failures,
                    micro_f1=2 * hits.total() / (refs.total() + guesses.total()),
                    micro_f1_ci95=interval(list(clusters.values())),
                    macro_f1=sum(f["f1"] for f in fields.values()) / len(fields),
                    per_field=fields, document_exact_match=exact / len(rows),
                    missing_field_rate=missing / refs.total(),
                    invalid_json_rate=invalid / len(rows) if model == "qwen" else None,
                    p50_s=percentile(timings, 0.5), p95_s=percentile(timings, 0.95))

    layouts, conditions = defaultdict(list), defaultdict(list)
    paired = {r["source_id"] for r in truth if r["severity"]}
    for row in truth:
        layouts[row["layout"]].append(row)
        conditions[f"{row['corruption']}/{row['severity']}"].append(row)
    if paired:
        conditions["paired_clean"] = [r for r in conditions["clean/0"] if r["id"] in paired]
        if len(conditions["paired_clean"]) != len(paired):
            raise ValueError("Missing clean source")
    return {"model": model, "overall": overall | summarize(truth),
            "layouts": {k: summarize(v) for k, v in layouts.items()},
            "conditions": {k: summarize(v) for k, v in conditions.items()}}
