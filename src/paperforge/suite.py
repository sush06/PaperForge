"""Robustness suite. Each split has a stable prefix independent of run size."""
import json
import random
from datetime import date, timedelta
from hashlib import sha256

from PIL import Image, ImageDraw, ImageFont

from .damage import LEVELS, degrade
from .generate import money

VENDORS = [f"{a} {b}" for a in "Alder Birch Cedar Delta Elm Fir Grove Hazel Indigo Jade Lake Maple".split()
           for b in "Works Design Transit Foods Studio Labs Systems Marine Supply Press".split()]
# Top-left anchors for seller, billing, references, item ledger and settlement.
LAYOUTS = {
    "corporate": ((60, 150), (480, 150), (60, 330), (60, 510), (480, 770)),
    "freelance": ((60, 150), (60, 330), (480, 150), (60, 530), (60, 790)),
    "retail": ((270, 140), (60, 325), (480, 325), (60, 510), (270, 760)),
    "logistics": ((480, 150), (60, 150), (480, 330), (60, 520), (60, 800)),
    "services": ((60, 145), (480, 325), (480, 145), (60, 770), (60, 475)),
    "columns": ((60, 145), (60, 320), (60, 495), (60, 770), (480, 240)),
    "ledger": ((60, 145), (480, 145), (60, 605), (60, 330), (480, 610)),
    "letterhead": ((270, 145), (480, 580), (60, 580), (60, 320), (480, 780)),
    "mono": ((480, 370), (480, 190), (60, 190), (60, 650), (60, 370)),
    "footer": ((480, 135), (60, 135), (60, 735), (60, 380), (480, 790)),
}
SPLITS = ("train", "validation", "seen", "unseen")


def token(*parts):
    return sha256(":".join(map(str, parts)).encode()).hexdigest()[:20]


def render(layout, rng, number, vendor, *, iso=False, omit=None, anchors=None):
    page = Image.new("RGB", (900, 1100), "white")
    draw = ImageDraw.Draw(page)
    accent = "#222222" if layout == "mono" else rng.choice(["#165665", "#373663", "#85351d"])
    ink = "#202733"
    fonts = {size: ImageFont.load_default(size=size) for size in (16, 18, 20, 22, 36)}
    size = 18 if layout == "ledger" else rng.choice([18, 20, 22])
    boxes = {}
    fields = {}

    def text(x, y, value, pt, color=ink):
        draw.text((x, y), value, font=fonts[pt], fill=color)
        return list(draw.textbbox((x, y), value, font=fonts[pt]))

    seller, buyer, refs, items, summary = anchors or LAYOUTS[layout]
    issued = date(2025, 1, 1) + timedelta(days=rng.randrange(365))
    amounts = [rng.randint(1000, 300000) for _ in range(3)]
    subtotal = sum(amounts)
    rate = rng.choice([5, 7, 8, 10])
    tax = (subtotal * rate + 50) // 100
    total = subtotal + tax
    paid = total // 4
    currency = rng.choice(["$", "USD ", ""])
    fmt = rng.choice(["%Y-%m-%d", "%m/%d/%Y", "%d.%m.%Y"])
    if iso:
        fmt = "%Y-%m-%d"

    def usd(cents):
        return currency + f"{cents // 100:,}.{cents % 100:02d}"

    def line(anchor, n, label, value, key=None, canonical=None):
        if key and key == omit:
            return
        x, y = anchor
        y += n * 44
        text(x, y + 3, label, 16, accent)
        box = text(x + 158, y, value, size)
        if box[2] > x + 360:
            raise ValueError(f"Value too wide: {value}")
        if key:
            fields[key] = canonical or value
            boxes[key] = box

    draw.rectangle((0, 0, 900, 93), fill=accent)
    text(60, 24, "INVOICE", 36, "white")
    text(725, 36, "USD", 20, "white")
    seller_label = rng.choice(["VENDOR", "SELLER", "FROM"])
    if omit != "vendor":
        text(*seller, seller_label, 16, accent)
        boxes["vendor"] = text(seller[0], seller[1] + 32, vendor, size)
        fields["vendor"] = vendor
    text(seller[0], seller[1] + 74, f"{rng.randint(1, 999)} Market Street", 16)
    line(buyer, 0, "BILL TO", rng.choice(["Orion Group", "Coast Retail", "Pine Partners"]))
    line(buyer, 1, "PO NUMBER", f"PO-{rng.randrange(10000, 99999)}")
    line(buyer, 2, "DUE DATE", (issued + timedelta(days=30)).strftime(fmt))
    line(refs, 0, rng.choice(["INVOICE NO", "INVOICE ID", "INVOICE #"]), number, "invoice_id")
    line(refs, 1, "INVOICE DATE", issued.strftime(fmt), "date", issued.isoformat())
    x, y = items
    draw.rectangle((x, y, 840, y + 40), fill=accent)
    text(x + 12, y + 8, "DESCRIPTION", 18, "white")
    text(660, y + 8, "AMOUNT", 18, "white")
    names = {"logistics": ["Freight", "Handling", "Storage"],
             "retail": ["Desk", "Chair", "Lamp"]}.get(layout, ["Planning", "Production", "Delivery"])
    for i, (name, amount) in enumerate(zip(names, amounts)):
        top = y + 54 + i * 47
        text(x + 12, top, name, 18)
        text(660, top, usd(amount), 18)
        draw.line((x, top + 32, 840, top + 32), fill="#cccccc")
    line(summary, 0, rng.choice(["SUBTOTAL", "SUB TOTAL"]), usd(subtotal), "subtotal", money(subtotal))
    line(summary, 1, rng.choice(["TAX", "SALES TAX"]), usd(tax), "tax", money(tax))
    line(summary, 2, "TOTAL", usd(total), "total", money(total))
    line(summary, 3, "PAID", usd(paid))
    line(summary, 4, "BALANCE DUE", usd(total - paid))
    if iso:
        fields["date"] = issued.strftime(fmt)
    return page, fields, boxes


def build(out, split, count, paired, seed):
    if split not in SPLITS or not 0 <= paired <= count or count < 1:
        raise ValueError("Choose a valid split and 0 <= paired <= count, count >= 1")
    layouts = list(LAYOUTS)[-3:] if split == "unseen" else list(LAYOUTS)[:-3]
    vendors = VENDORS.copy()
    random.Random(token(seed, split)).shuffle(vendors)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(count):
        uid = token("image-v2", seed, split, i)
        layout = layouts[i % len(layouts)]
        number = "INV-" + token("invoice", seed, split, i)[:10].upper()
        rng = random.Random(token("content", seed, split, i))
        page, fields, boxes = render(layout, rng, number, vendors[i % len(vendors)])
        base = dict(source_id=uid, split=split, layout=layout, seed=seed, fields=fields)
        page.save(out / f"{uid}.png")
        rows.append(dict(base, id=uid, boxes=boxes, image=f"{uid}.png",
                         corruption="clean", severity=0, parameters={}))
        if i >= paired:
            continue
        for kind, levels in LEVELS.items():
            for severity, value in enumerate(levels, 1):
                key = token(uid, kind, severity)
                damaged, transformed = degrade(page, boxes, kind, value, key)
                damaged.save(out / f"{key}.png", compress_level=1)
                rows.append(dict(base, id=key, boxes=transformed, image=f"{key}.png",
                                 corruption=kind, severity=severity,
                                 parameters={"value": value, "seed": key}))
    with (out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            print(json.dumps(row), file=file)
    return rows
