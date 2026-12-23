from decimal import Decimal

import pytest
from PIL import Image

from paperforge.generate import generate
from paperforge.metrics import score


def test_generation(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    rows = generate(a, 5, 42)
    assert rows == generate(b, 5, 42)
    assert len({r["id"] for r in rows}) == len(rows) == 5
    train = {r["layout"] for r in rows if r["split"] == "train"}
    assert train and all(r["layout"] not in train for r in rows if r["split"] == "unseen")
    assert {r["split"] for r in rows} == {"train", "validation", "seen", "unseen"}
    for row in rows:
        f = row["fields"]
        assert Decimal(f["subtotal"]) + Decimal(f["tax"]) == Decimal(f["total"])
        assert (a / row["image"]).read_bytes() == (b / row["image"]).read_bytes()
        with Image.open(a / row["image"]) as im:
            assert row["boxes"].keys() == f.keys()
            for x, y, right, bottom in row["boxes"].values():
                assert 0 <= x < right <= im.width and 0 <= y < bottom <= im.height
    with pytest.raises(FileExistsError):
        generate(a, 5, 42)


def test_score():
    truth = [{"id": "1", "fields": {"a": "Blue Sky", "b": "2"}},
             {"id": "2", "fields": {"a": "Hello"}}]
    result = score(truth, [{"id": "1", "fields": {"a": " blue  SKY ", "b": "3", "c": "4"}}])
    assert result["micro_f1"] == pytest.approx(1/3)
    assert result["missing_documents"] == 1
    assert result["document_exact_match"] == 0
    assert score(truth, truth)["micro_f1"] == 1
    assert score(truth, [])["micro_f1"] == 0
    with pytest.raises(ValueError):
        score(truth, truth * 2)
    with pytest.raises(ValueError):
        score(truth, [{"id": "3", "fields": {}}])
