import json

import pytest

from paperforge.cli import export_images
from paperforge.generate import generate
from paperforge.inference import run
from paperforge.parse import normalize_amount, normalize_date, parse_json_response, parse_ocr_words


def words(*items):
    """Build OCR words from (text, left, top, height) with a rough width per character."""
    return [{"text": t, "left": x, "top": y, "right": x + 11 * len(t), "bottom": y + h}
            for t, x, y, h in items]


STACKED = words(
    ("INVOICE", 64, 78, 36),
    ("INVOICE", 64, 174, 14), ("ID", 150, 175, 13), ("INV-19603971", 320, 168, 20),
    ("DATE", 64, 226, 13), ("2025-09-24", 321, 220, 19),
    ("VENDOR", 64, 278, 13), ("Vale", 321, 272, 19), ("Design", 375, 272, 25),
    ("DESCRIPTION", 85, 398, 14), ("USD", 660, 398, 13),
    ("Design", 85, 474, 20), ("services", 156, 474, 16), ("7129.07", 660, 476, 15),
    ("SUBTOTAL", 430, 630, 16), ("7129.07", 660, 633, 18),
    ("TAX", 430, 706, 16), ("570.33", 660, 709, 18),
    ("TOTAL", 430, 782, 16), ("7699.40", 660, 785, 18),
    ("Payment", 64, 994, 18), ("due", 140, 995, 13),
)

COLUMNS = words(
    ("INVOICE", 64, 78, 36),
    ("VENDOR", 64, 213, 13), ("INVOICE", 400, 214, 13), ("ID", 482, 213, 13), ("DATE", 660, 214, 13),
    ("North", 64, 252, 19), ("Works", 126, 252, 19), ("INV-55500123", 400, 253, 19),
    ("2025-03-01", 660, 252, 19),
    ("SUBTOTAL", 64, 630, 16), ("1,250.5", 294, 633, 18),
    ("TAX", 64, 706, 16), ("$100.04", 294, 709, 18),
    ("TOTAL", 64, 782, 16), ("1350.54", 294, 785, 18),
)


def test_ocr_parser_reads_values_to_the_right():
    assert parse_ocr_words(STACKED) == {
        "invoice_id": "INV-19603971", "date": "2025-09-24", "vendor": "Vale Design",
        "subtotal": "7129.07", "tax": "570.33", "total": "7699.40"}


def test_ocr_parser_reads_values_below_in_columns():
    assert parse_ocr_words(COLUMNS) == {
        "vendor": "North Works", "invoice_id": "INV-55500123", "date": "2025-03-01",
        "subtotal": "1250.50", "tax": "100.04", "total": "1350.54"}


def test_ocr_parser_omits_unreadable_values():
    damaged = [w for w in STACKED if w["text"] not in ("570.33", "2025-09-24")]
    damaged += words(("2O25-O9-24", 321, 220, 19))  # letter O misread for zero
    fields = parse_ocr_words(damaged)
    assert "tax" not in fields and "date" not in fields
    assert parse_ocr_words([]) == {}


def test_normalizers():
    assert normalize_amount("$1,234.5") == "1234.50"
    assert normalize_amount("USD") is None
    assert normalize_date("Sep 24, 2025") == normalize_date("09/24/2025") == "2025-09-24"
    assert normalize_date("yesterday") is None


@pytest.mark.parametrize("text, fields", [
    ('{"vendor": "Vale Design", "total": "7699.40"}', {"vendor": "Vale Design", "total": "7699.40"}),
    ('```json\n{"tax": "570.33", "extra": "x"}\n```', {"tax": "570.33"}),
    ('Here it is: {"date": " 2025-09-24 ", "vendor": null, "tax": ""} thanks', {"date": "2025-09-24"}),
    ('{"total": 7699.4}', {"total": "7699.4"}),  # numbers are kept as written, not repaired
])
def test_json_parser(text, fields):
    assert parse_json_response(text) == (fields, None)


@pytest.mark.parametrize("text", ["no json here", '{"vendor": "Vale', '["a"]'])
def test_json_parser_failures(text):
    fields, error = parse_json_response(text)
    assert fields == {} and error


def test_run_records_failures_without_filling_in(tmp_path):
    images = [tmp_path / f"doc-{i}.png" for i in range(3)]

    def predict(path):
        if path.stem == "doc-1":
            raise RuntimeError("CUDA out of memory")
        if path.stem == "doc-2":
            return "garbled", {"vendor": "ignored"}, "invalid JSON: x"
        return "{}", {"vendor": "Acme"}, None

    meta = run("fake", predict, images, tmp_path / "out", {"model": "fake"})
    assert meta["documents"] == 3 and meta["failures"] == 2 and meta["model"] == "fake"
    read = lambda f: [json.loads(l) for l in (tmp_path / "out" / f / "fake.jsonl").read_text().splitlines()]
    assert read("predictions") == [{"id": "doc-0", "fields": {"vendor": "Acme"}},
                                   {"id": "doc-1", "fields": {}}, {"id": "doc-2", "fields": {}}]
    assert [e["id"] for e in read("errors")] == ["doc-1", "doc-2"]
    raw = read("raw")
    assert raw[1]["raw"] is None and "out of memory" in raw[1]["error"]
    assert all(r["latency_s"] >= 0 for r in raw)


def test_export_sends_only_images(tmp_path):
    rows = generate(tmp_path / "gen", 10, 7)
    paths = export_images(tmp_path / "gen" / "manifest.jsonl", "validation", tmp_path / "x")
    expected = sorted(r["id"] + ".png" for r in rows if r["split"] == "validation")
    assert sorted(p.name for p in (tmp_path / "x").iterdir()) == expected == sorted(p.name for p in paths)
