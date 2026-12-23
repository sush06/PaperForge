from decimal import Decimal

import pytest
from PIL import Image

from paperforge.suite import build, VENDORS
from paperforge.report import report
from paperforge.damage import rotate_box


def test_rotation_direction():
    assert rotate_box([60, 40, 80, 60], (100, 100), 90) == [40, 20, 60, 40]


def test_suite(tmp_path):
    rows = build(tmp_path / "v", "validation", 7, 1, 42)
    assert len(VENDORS) == len(set(VENDORS)) >= 100
    assert len(rows) == len({r["id"] for r in rows}) == 25
    layouts = {r["layout"] for r in rows}
    other = build(tmp_path / "test", "unseen", 3, 0, 42)
    assert len(layouts) == 7 and len({r["layout"] for r in other} - layouts) == 3
    assert len({r["fields"]["invoice_id"] for r in rows + other}) == 10
    variants = [r for r in rows if r["severity"]]
    assert len({(r["corruption"], r["severity"]) for r in variants}) == 18
    result = report(rows, rows, [
        dict(id=r["id"], latency_s=1, error=None, raw=[]) for r in rows
    ], "tesseract")
    assert result["conditions"]["paired_clean"]["documents"] == 1
    assert result["conditions"]["rotation/3"]["micro_f1"] == 1
    assert result["overall"]["sources"] == 7
    assert result["overall"]["invalid_json_rate"] is None
    for r in variants:
        assert r["source_id"] == rows[0]["id"] and r["fields"] == rows[0]["fields"]
    for r in rows + other:
        f = r["fields"]
        assert f["invoice_id"][4:].lower() not in r["source_id"]
        assert Decimal(f["total"]) == Decimal(f["subtotal"]) + Decimal(f["tax"])
        assert f.keys() == r["boxes"].keys()
        with Image.open(tmp_path / ("v" if r in rows else "test") / r["image"]) as im:
            for x, y, a, b in r["boxes"].values():
                assert 0 <= x < a <= im.width and 0 <= y < b <= im.height
    assert build(tmp_path / "repeat", "validation", 7, 1, 42) == rows
    for r in rows:
        assert (tmp_path / "v" / r["image"]).read_bytes() == (tmp_path / "repeat" / r["image"]).read_bytes()


def test_report():
    truth = [dict(id=i, source_id=i, layout="a", corruption="clean", severity=0,
                  fields={"vendor": "x", "tax": "1"}) for i in ("1", "2")]
    predictions = [truth[0], {"id": "2", "fields": {}}]
    raw = [dict(id="1", latency_s=1, raw="{}", error=None),
           dict(id="2", latency_s=3, raw="oops", error="no JSON object in response")]
    result = report(truth, predictions, raw, "qwen")
    s = result["overall"]
    assert s["macro_f1"] == pytest.approx(2/3)
    assert s["per_field"]["tax"]["recall"] == 0.5
    assert s["missing_field_rate"] == s["invalid_json_rate"] == 0.5
    assert s["p50_s"] == 2 and s["p95_s"] == pytest.approx(2.9)
    assert s["micro_f1_ci95"] == [0, 1]
    with pytest.raises(ValueError):
        report(truth, predictions, raw[:1], "qwen")
