"""Synthetic development data and field-level diagnostics."""
import argparse
import json
import random
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageDraw

from .damage import degrade, LEVELS
from .inference import PROMPT
from .metrics import index
from .suite import LAYOUTS, VENDORS, render, token

STUDY_PROMPT = PROMPT + (
    "\nUse the issue date and the total before payments. Omit absent or covered values. "
    "Do not guess or calculate hidden values."
)


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            print(json.dumps(row, sort_keys=True), file=f)


def audit(train, val):
    for split, rows in (("train", train), ("validation", val)):
        if not rows or any(r["split"] != split or r["layout"] not in list(LAYOUTS)[:7] for r in rows):
            raise ValueError("Empty, mislabeled or reserved split")
        clean = {r["id"]: r for r in rows if r["corruption"] == "clean"}
        if len({r["id"] for r in rows}) != len(rows) or any(r["source_id"] not in clean for r in rows):
            raise ValueError("Duplicate ID or orphan variant")
        if len({r["fields"]["invoice_id"] for r in clean.values()}) != len(clean):
            raise ValueError("Repeated invoice ID")
    for key in ("id", "source_id", "pixel_sha256"):
        if {r[key] for r in train} & {r[key] for r in val}:
            raise ValueError(f"Cross-split {key} overlap")
    if {r["fields"]["invoice_id"] for r in train} & {r["fields"].get("invoice_id") for r in val}:
        raise ValueError("Leaked invoice number")


def generate_split(folder, split, count, seed):
    folder.mkdir()
    rows = []
    vendors = VENDORS.copy()
    random.Random(token(seed, split)).shuffle(vendors)
    for i in range(count):
        source = token("v3", seed, split, i)
        layout = list(LAYOUTS)[i % 7]
        number = "INV-" + token("number-v3", seed, split, i)[:10].upper()
        vendor = vendors[i % len(vendors)]

        def draw(omit=None):
            rng = random.Random(token("page-v3", seed, split, i))
            return render(layout, rng, number, vendor, iso=True, omit=omit)

        page, fields, boxes = draw()

        def save(kind, image, labels, bounds, severity=0, hidden=None):
            uid = source if kind == "clean" else token(source, kind, severity)
            image.save(folder / (uid + ".png"), compress_level=1)
            rows.append(dict(id=uid, source_id=source, image=uid + ".png", layout=layout,
                             fields=labels, boxes=bounds, printed_date=labels["date"],
                             pixel_sha256=sha256(image.tobytes()).hexdigest(), hidden=hidden,
                             version=3, split=split, seed=seed, corruption=kind, severity=severity))

        save("clean", page, fields, boxes)
        if split == "train":
            kinds = (("blur" if i % 4 == 0 else "resolution"),) if i % 2 == 0 else ()
            level = 2 + (i // 4) % 2
        else:
            kinds, level = ("blur", "resolution"), 3
        for kind in kinds:
            damaged, bounds = degrade(page, boxes, kind, LEVELS[kind][level-1], source)
            save(kind, damaged, fields, bounds, level)
        if split == "validation":
            key = ("vendor", "invoice_id")[i % 2]
            save("missing", *draw(key), severity=1, hidden=key)
            covered = page.copy()
            x, y, a, b = boxes[key]
            ImageDraw.Draw(covered).rectangle((x-2, y-2, a+2, b+2), fill="#232323")
            save("covered", covered, {k:v for k,v in fields.items() if k != key},
                 {k:v for k,v in boxes.items() if k != key}, 1, key)
    write(folder / "manifest.jsonl", rows)
    return rows


def examples(rows, mixed, count):
    selected = {}
    for r in rows:
        if r["corruption"] == "clean" or mixed:
            selected[r["source_id"]] = r
    for r in list(selected.values())[:count]:
        yield dict(id=r["id"], source_id=r["source_id"], image=r["image"],
                   prompt=STUDY_PROMPT, answer=json.dumps(r["fields"], sort_keys=True))


def prepare(out, train_count=2000, validation_count=100, seed=43):
    out.mkdir(parents=True, exist_ok=False)
    train = generate_split(out / "train", "train", train_count, seed)
    val = generate_split(out / "validation", "validation", validation_count, seed)
    audit(train, val)
    for name, n in (("E1", 500), ("E2", 500), ("E3", 2000)):
        if train_count >= n:
            write(out / "train" / f"{name}.jsonl", examples(train, name != "E1", n))
    return train, val


def reliability(rows, predictions, failed):
    actual = index(predictions)
    hidden = [r for r in rows if r.get("hidden")]
    valid = [r for r in hidden if r["id"] in actual and r["id"] not in failed]
    guesses = sum(bool(actual[r["id"]].get(r["hidden"])) for r in valid)
    n = len(hidden)
    return dict(targets=n, failed=n-len(valid), unsupported=guesses,
                unsupported_rate=guesses/n if n else None,
                abstention_rate=(len(valid)-guesses)/n if n else None)


def field_errors(rows, predictions):
    expected, actual = index(rows), index(predictions)
    errors = []
    for row in rows:
        uid = row["id"]
        ref, pred = expected[uid], actual.get(uid, {})
        for k in sorted(ref.keys() | pred.keys()):
            if ref.get(k) != pred.get(k):
                kind = "extra" if k not in ref else "missing" if k not in pred else "wrong"
                errors.append(dict(id=uid, source_id=row["source_id"], field=k, error=kind,
                                   expected=ref.get(k), predicted=pred.get(k),
                                   layout=row["layout"], condition=row["corruption"], severity=row["severity"]))
    return errors


def verify_pixels(folder, rows):
    for row in rows:
        with Image.open(folder / row["image"]) as image:
            if sha256(image.convert("RGB").tobytes()).hexdigest() != row["pixel_sha256"]:
                raise ValueError(f"Pixel mismatch: {row['id']}")


def fingerprints(root):
    paths = ["train/manifest.jsonl", "validation/manifest.jsonl",
             "train/E1.jsonl", "train/E2.jsonl", "train/E3.jsonl"]
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--check", type=Path, help="verify existing study against recorded hashes")
    args = parser.parse_args()
    if args.check:
        if fingerprints(args.out) != json.loads(args.check.read_text(encoding="utf-8")):
            parser.error("Study inputs differ from the recorded hashes")
        print("All five study input files match")
    else:
        prepare(args.out)
        print(json.dumps(fingerprints(args.out), indent=2))
