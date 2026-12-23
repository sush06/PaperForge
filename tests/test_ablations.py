from collections import Counter
import pytest
from paperforge.ablations import treatment, prepare, audit_rows
from paperforge.study import prepare as prepare_v3
from paperforge.compare import visible


def test_plan():
    kinds = Counter(treatment("E4", i)[0] for i in range(500))
    assert kinds == {"missing":100,"covered":100,"original":300}
    for kind in ("covered","missing"):
        assert sum(treatment("E4",i)==(kind,"vendor") for i in range(500)) == 50
    assert sum(treatment("E5",i)[0]=="layout" for i in range(500)) == 200


def test_pairs(tmp_path):
    root = tmp_path/"data"
    train,val = prepare_v3(root, 20, 6)
    a,b = prepare(root, 20)
    assert len(a)==len(b)==20
    assert [r["source_id"] for r in a]==[r["source_id"] for r in b]
    assert all(r["hidden"] not in r["fields"] for r in a)
    with pytest.raises(ValueError):
        audit_rows([dict(a[0],pixel_sha256=val[0]["pixel_sha256"]),*a[1:]],train,val,"E4",20)
    with pytest.raises(ValueError):
        audit_rows([dict(b[0],layout="mono"),*b[1:]],train,val,"E5",20)


def test_visible():
    refs = [{"id":"a","fields":{"vendor":"x","date":"y"}},{"id":"b","fields":{"vendor":"v"}}]
    preds = [{"id":"a","fields":{"date":"wrong"}},{"id":"b","fields":{}}]
    result = visible(refs,preds,{"b"})
    assert result["omitted"]==1 and result["failed_fields"]==1
    assert result["over_abstention_rate"]==pytest.approx(1/3)
    assert result["recall"]==0
