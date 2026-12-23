"""Turn raw model output into field predictions.

`parse_ocr_words` is the shared rules parser for OCR engines: it finds field
labels among positioned words and reads the value to their right or, failing
that, directly below. It knows label vocabulary, not any template's coordinates.

`parse_json_response` reads a VLM's JSON answer. It keeps values as the model
wrote them (only stripped), so formatting mistakes count against the model.
"""
import json
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation

FIELDS = ("vendor", "invoice_id", "date", "subtotal", "tax", "total")

# Longest phrases first, so "INVOICE DATE" wins over "INVOICE" + "DATE".
LABELS = sorted([
    (("INVOICE", "ID"), "invoice_id"), (("INVOICE", "NO"), "invoice_id"),
    (("INVOICE", "NUMBER"), "invoice_id"), (("INVOICE", "#"), "invoice_id"),
    (("INVOICE", "DATE"), "date"), (("DATE",), "date"),
    (("VENDOR",), "vendor"), (("SELLER",), "vendor"), (("FROM",), "vendor"),
    (("SUBTOTAL",), "subtotal"), (("SUB", "TOTAL"), "subtotal"),
    (("TAX",), "tax"), (("VAT",), "tax"),
    (("TOTAL",), "total"), (("AMOUNT", "DUE"), "total"), (("TOTAL", "DUE"), "total"),
], key=lambda item: -len(item[0]))

DATE_FORMATS = ("%Y-%m-%d", "%m/%d/%Y", "%d.%m.%Y", "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y")


def _token(text):
    return re.sub(r"[^A-Z0-9#]", "", text.upper())


def _overlap(a, b):
    """Vertical overlap of two boxes as a share of the shorter one."""
    shared = min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])
    return shared / max(1, min(a["bottom"] - a["top"], b["bottom"] - b["top"]))


def _find_labels(words, vocabulary=LABELS):
    """Return (labels, used) where labels are dicts with a field and a box."""
    rows = []
    for i in sorted(range(len(words)), key=lambda i: words[i]["top"]):
        row = next((r for r in rows if _overlap(words[r[0]], words[i]) > 0.5), None)
        if row is None:
            rows.append([i])
        else:
            row.append(i)
    order = [i for row in rows for i in sorted(row, key=lambda i: words[i]["left"])]
    labels, used = [], set()
    for start, i in enumerate(order):
        if i in used:
            continue
        for phrase, field in vocabulary:
            run = order[start:start + len(phrase)]
            if len(run) == len(phrase) and not used.intersection(run) \
                    and all(_token(words[j]["text"]) == p for j, p in zip(run, phrase)) \
                    and all(_overlap(words[run[0]], words[j]) > 0.5 for j in run):
                box = {k: f([words[j][k] for j in run]) for k, f in
                       (("left", min), ("top", min), ("right", max), ("bottom", max))}
                labels.append({"field": field, **box})
                used.update(run)
                break
    return labels, used


def _value_words(label, labels, words, used):
    free = [w for i, w in enumerate(words) if i not in used]
    # Same row, to the right, up to the next label on that row.
    row_labels = [l for l in labels if l is not label and _overlap(l, label) > 0.5 and l["left"] > label["right"]]
    stop = min((l["left"] for l in row_labels), default=float("inf"))
    right = [w for w in free if _overlap(w, label) > 0.5 and label["right"] < w["left"] < stop]
    if right:
        return right
    # Otherwise the nearest row below, within this label's column.
    height = label["bottom"] - label["top"]
    below = [w for w in free if label["bottom"] <= w["top"] <= label["bottom"] + 4 * height
             and label["left"] - height <= w["left"] < stop]
    if not below:
        return []
    first = min(below, key=lambda w: w["top"])
    # A label in between, or on that row, means the row belongs to another field.
    if any(l is not label and label["bottom"] <= l["top"] <= first["bottom"] for l in labels):
        return []
    return [w for w in below if _overlap(w, first) > 0.5]


def normalize_amount(text):
    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", text.replace(" ", ""))
    if not match:
        return None
    try:
        return f"{Decimal(match.group().replace(',', '')).quantize(Decimal('0.01'))}"
    except InvalidOperation:
        return None


def normalize_date(text):
    text = " ".join(text.replace(",", ", ").split()).replace(" ,", ",")
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_ocr_v2(words):
    return parse_ocr_words(words, revised=True)


def parse_ocr_words(words, *, revised=False):
    """Extract fields from OCR words, each a dict with text, left, top, right, bottom."""
    words = [w for w in words if w["text"].strip()]
    blockers = [(tuple(s.split()), None) for s in ("DUE DATE", "BILL TO", "PO NUMBER", "BALANCE DUE", "PAID")]
    labels, used = _find_labels(words, blockers + LABELS if revised else LABELS)
    fields = {}
    for label in labels:
        if label["field"] is None or label["field"] in fields:
            continue
        found = sorted(_value_words(label, labels, words, used), key=lambda w: w["left"])
        if revised and label["field"] == "vendor":
            # Seller names under standalone headings can share a line with other columns.
            h = label["bottom"] - label["top"]
            below = [w for i,w in enumerate(words) if i not in used
                     and label["bottom"] <= w["top"] <= label["bottom"] + 3*h
                     and abs(w["left"] - label["left"]) <= h and not w["text"][:1].isdigit()]
            if below:
                first = min(below, key=lambda w: w["top"])
                found = []
                edge = first["left"]
                for w in sorted(words, key=lambda w: w["left"]):
                    if w["left"] >= first["left"] and _overlap(w, first) > 0.5:
                        if w["left"] - edge > 2*h:
                            break
                        found.append(w)
                        edge = w["right"]
        text = " ".join(w["text"].strip() for w in found)
        if not text:
            continue
        field = label["field"]
        if field in ("subtotal", "tax", "total"):
            value = normalize_amount(text)
        elif field == "date":
            value = normalize_date(text)
        elif field == "invoice_id":
            value = text.replace(" ", "")
        else:
            value = text
        if value:
            fields[field] = value
    return fields


def parse_json_response(text):
    """Return (fields, error). On any failure fields is empty and error says why."""
    start = text.find("{")
    if start < 0:
        return {}, "no JSON object in response"
    try:
        data, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as error:
        return {}, f"invalid JSON: {error.msg}"
    if not isinstance(data, dict):
        return {}, "JSON is not an object"
    fields = {}
    for key in FIELDS:
        value = data.get(key)
        if value is None or isinstance(value, (dict, list)):
            continue
        value = str(value).strip()
        if value:
            fields[key] = value
    return fields, None
