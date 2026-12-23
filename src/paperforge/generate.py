import json
import random
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def money(cents):
    return f"{cents // 100}.{cents % 100:02d}"


def render(fields, layout, path):
    image = Image.new("RGB", (900, 1100), "white")
    draw = ImageDraw.Draw(image)
    ink, accent = "#173049", "#007568"
    boxes = {}

    def label(x, y, text, size=22, color=ink):
        font = ImageFont.load_default(size=size)
        draw.text((x, y), text, font=font, fill=color)
        return list(draw.textbbox((x, y), text, font=font))

    def field(key, x, y):
        boxes[key] = label(x, y, fields[key], 26)

    draw.rectangle((0, 0, 900, 14), fill=accent)
    label(64, 70, "INVOICE", 48)
    if layout == "columns":
        for i, key in enumerate(("vendor", "invoice_id", "date")):
            x = (64, 400, 660)[i]
            label(x, 210, key.replace("_", " ").upper(), 18, accent)
            field(key, x, 250)
    else:
        for i, key in enumerate(("invoice_id", "date", "vendor")):
            label(64, 170 + i * 52, key.replace("_", " ").upper(), 18, accent)
            field(key, 320, 164 + i * 52)
    draw.rectangle((64, 375, 836, 435), fill=ink)
    label(84, 393, "DESCRIPTION", 19, "white")
    label(660, 393, "USD", 19, "white")
    label(84, 470, "Design services")
    label(660, 470, fields["subtotal"])
    x = 64 if layout == "columns" else 430
    for i, key in enumerate(("subtotal", "tax", "total")):
        y = 625 + i * 76
        draw.line((x, y - 18, x + 405, y - 18), fill="#bdd3d5")
        label(x, y, key.upper(), 21, accent)
        field(key, x + 230, y)
    label(64, 990, "Payment due within 30 days.", 19)
    image.save(path)
    return boxes


def generate(out: Path, count: int, seed: int):
    if count < 5:
        raise ValueError("Generate at least five documents")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(count):
        split = ("train", "train", "validation", "seen", "unseen")[i % 5]
        layout = "columns" if split == "unseen" else "stacked"
        uid = f"pf-{seed}-{i:06d}"
        rng = random.Random(uid)
        cents = rng.randint(1000, 999999)
        tax = (cents * 8 + 50) // 100
        fields = {
            "vendor": rng.choice(["Cedar Studio", "Vale Design", "North Works"]),
            "invoice_id": f"INV-{rng.randrange(10000000, 100000000)}",
            "date": (date(2025, 1, 1) + timedelta(days=rng.randrange(365))).isoformat(),
            "subtotal": money(cents), "tax": money(tax), "total": money(cents + tax),
        }
        image = uid + ".png"
        boxes = render(fields, layout, out / image)
        rows.append(dict(id=uid, split=split, layout=layout, seed=seed,
                         image=image, fields=fields, boxes=boxes))
    with (out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            print(json.dumps(row), file=file)
    return rows
