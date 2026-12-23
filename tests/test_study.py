import pytest
import json
import sys

from paperforge.cli import main
from paperforge.study import prepare, audit, reliability, field_errors, examples, verify_pixels, write, STUDY_PROMPT
from paperforge.parse import parse_ocr_v2
from paperforge.training import mask_labels


def test_study(tmp_path):
    train, val = prepare(tmp_path / "study", 12, 8)
    assert len(val) == 40
    assert len(train) == 18
    clean = list(examples(train, False, 12))
    mixed = list(examples(train, True, 12))
    assert [r["source_id"] for r in clean] == [r["source_id"] for r in mixed]
    assert sum(a["id"] != b["id"] for a,b in zip(clean,mixed)) == 6
    assert all(a["answer"] == b["answer"] for a,b in zip(clean,mixed))
    verify_pixels(tmp_path / "study/train", train)
    with pytest.raises(ValueError):
        verify_pixels(tmp_path / "study/train", [dict(train[0], pixel_sha256="bad")])
    audit(train, val)
    assert all(r["fields"]["date"] == r["printed_date"] for r in train + val)
    with pytest.raises(ValueError):
        audit(train, val + [dict(val[0], source_id=train[0]["id"])])
    with pytest.raises(ValueError):
        audit(train, val + [dict(val[0], id="other", pixel_sha256=train[0]["pixel_sha256"])])
    assert reliability(val, val, set())["unsupported_rate"] == 0
    hidden = [r for r in val if r.get("hidden")]
    assert len(hidden) == 16
    preds = [dict(r, fields={**r["fields"], r["hidden"]: "guess"}) for r in hidden]
    assert reliability(hidden, preds, set())["unsupported_rate"] == 1
    assert reliability(hidden, [], set())["abstention_rate"] == 0
    assert reliability(hidden, hidden, {r["id"] for r in hidden})["abstention_rate"] == 0
    assert len(field_errors(hidden, preds)) == 16


def test_study_report(tmp_path, monkeypatch):
    _, val = prepare(tmp_path / "data", 2, 2)
    for directory in ("meta", "predictions", "raw"):
        (tmp_path / directory).mkdir()
    (tmp_path / "meta/qwen.json").write_text(json.dumps({"prompt":STUDY_PROMPT}))
    write(tmp_path / "predictions/qwen.jsonl", [
        {"id":r["id"], "fields":{} if r["corruption"] == "missing" else r["fields"]} for r in val])
    write(tmp_path / "raw/qwen.jsonl", [
        dict(id=r["id"], raw="{}", latency_s=1, error="failure" if r["corruption"]=="missing" else None)
        for r in val])
    out = tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["paperforge","report", str(tmp_path / "data/validation/manifest.jsonl"),
                                     str(tmp_path), "--model", "qwen", "--out", str(out)])
    main()
    result = json.loads(out.read_text())
    assert result["reliability"]["missing"]["failed"] == 2
    assert result["reliability"]["covered"]["abstention_rate"] == 1
    assert len(result["field_errors"]) == 10


def test_mask():
    assert mask_labels([1,2,3,4], [1,2]) == [-100,-100,3,4]
    with pytest.raises(ValueError):
        mask_labels([1,2], [1,3])


def test_parser():
    words = [dict(text=t, left=x, right=x+len(t)*9, top=y, bottom=y+16)
             for t,x,y in [('SELLER',10,0),('BILL',450,0),('TO',500,0),('Customer',600,0),
                           ('Acme',10,32),('DUE',450,50),('DATE',500,50),('2025-05-02',600,50),
                           ('INVOICE',10,120),('DATE',100,120),('2025-04-02',180,120)]]
    assert parse_ocr_v2(words) == {'vendor':'Acme','date':'2025-04-02'}
