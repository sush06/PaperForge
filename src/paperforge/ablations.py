"""Matched E2 follow-ups. Keep new files under train/ablations only."""
import argparse
import json
import random
from hashlib import sha256
from pathlib import Path

from PIL import ImageDraw

from .cli import read
from .damage import LEVELS, degrade
from .study import audit, examples, fingerprints, verify_pixels, write
from .suite import render, token

# Seller, buyer, references, item ledger and totals. Never added to the frozen registry.
EXTRA = {
    "top_items": ((60,400),(480,400),(60,640),(60,140),(480,640)),
    "top_totals": ((480,145),(480,315),(60,405),(60,695),(60,145)),
    "right_stack": ((480,145),(480,330),(480,500),(60,745),(60,275)),
    "center_bill": ((60,145),(270,310),(480,145),(60,505),(60,800)),
}


def treatment(exp, i):
    if i % 5 >= 2:
        return "original", None
    if exp == "E4":
        return ("missing" if i % 5 == 0 else "covered"), ("vendor" if i % 2 else "invoice_id")
    return "layout", list(EXTRA)[(i // 5 + 2*(i % 5)) % 4]


def matched(train, n):
    selected = {r["source_id"]:r for r in train}
    return list(selected.values())[:n]


def variant(folder, base, exp, i):
    kind, target = treatment(exp, i)
    if kind == "original":
        return base
    labels = base["fields"]
    rng = random.Random(token("page-v3", base["seed"], "train", i))
    page, fields, boxes = render(base["layout"], rng, labels["invoice_id"], labels["vendor"],
                                 iso=True, omit=target if kind=="missing" else None,
                                 anchors=EXTRA.get(target))
    if kind == "covered":
        x,y,a,b = boxes.pop(target)
        ImageDraw.Draw(page).rectangle((x-2,y-2,a+2,b+2), fill="#232323")
        del fields[target]
    if kind == "layout" and base["severity"]:
        damage = base["corruption"]
        page, boxes = degrade(page, boxes, damage, LEVELS[damage][base["severity"]-1], base["source_id"])
    uid = token("v4", exp, base["source_id"])
    page.save(folder / f"{uid}.png", compress_level=1)
    row = dict(base, id=uid, version=4, image=f"ablations/{uid}.png", fields=fields,
               boxes=boxes, pixel_sha256=sha256(page.tobytes()).hexdigest())
    if kind == "layout":
        row.update(layout=target)
    else:
        row.update(hidden=target, corruption=kind, severity=1)
    return row


def audit_rows(rows, train, val, exp, n=500):
    audit(train, val)
    blocked = {r["pixel_sha256"] for r in val}
    if len(rows)!=n or len({r["id"] for r in rows})!=n or len({r["pixel_sha256"] for r in rows})!=n:
        raise ValueError("Missing or duplicated training pages")
    for i,(r,base) in enumerate(zip(rows, matched(train,n), strict=True)):
        kind,target = treatment(exp,i)
        hidden = target if kind in ("missing","covered") else None
        expected = {k:v for k,v in base["fields"].items() if k!=hidden}
        if (r["split"]!="train" or r["source_id"]!=base["source_id"] or r["pixel_sha256"] in blocked
                or r["fields"]!=expected or set(r["boxes"])!=set(expected) or r["hidden"]!=hidden
                or r["layout"]!=(target if kind=="layout" else base["layout"])
                or r["corruption"]!=(kind if hidden else base["corruption"])
                or r["severity"]!=(1 if hidden else base["severity"])
                or (kind=="original" and r!=base)):
            raise ValueError(f"Invalid {exp} pair at {i}")


def prepare(root,n=500):
    folder = root/"train"/"ablations"
    train = read(root/"train/manifest.jsonl")
    val = read(root/"validation/manifest.jsonl")
    folder.mkdir()
    sets = []
    for exp in ("E4","E5"):
        rows = [variant(folder,r,exp,i) for i,r in enumerate(matched(train,n))]
        audit_rows(rows,train,val,exp,n)
        write(folder/f"{exp}-manifest.jsonl",rows)
        write(folder/f"{exp}.jsonl",examples(rows,True,n))
        sets.append(rows)
    return sets


def hashes(root):
    folder = root/"train/ablations"
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("E*.jsonl"))}


def check_v3(root):
    if fingerprints(root)!=json.loads(Path("results/fine-tuning/inputs.json").read_text()):
        raise ValueError("Fine-tuning inputs changed")


def check(root,exp,pixels=True):
    check_v3(root)
    if hashes(root)!=json.loads(Path("results/ablations/inputs.json").read_text()):
        raise ValueError("Ablation inputs changed")
    folder = root/"train/ablations"
    rows = read(folder/f"{exp}-manifest.jsonl")
    val = read(root/"validation/manifest.jsonl")
    audit_rows(rows,read(root/"train/manifest.jsonl"),val,exp)
    data = read(folder/f"{exp}.jsonl")
    if data!=list(examples(rows,True,500)):
        raise ValueError("Examples differ from manifest")
    if pixels:
        verify_pixels(root/"train",rows)
        verify_pixels(root/"validation",val)
    return data


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    check_v3(root)
    prepare(root)
    print(json.dumps(hashes(root),indent=2))
