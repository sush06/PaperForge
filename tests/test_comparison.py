import base64
from hashlib import sha256

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from paperforge import app as api

client = TestClient(api.app)


def test_live_pair(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "engines", lambda: ["ocr", "e4"])
    monkeypatch.setattr(api, "ocr", lambda b: calls.append(b) or {"vendor":"Acme"})
    def model(name):
        assert name == "e4"
        return lambda p: (None, {"vendor":"Example"} if p.read_bytes()==calls[0] else {}, None)
    monkeypatch.setattr(api, "predictor", model)
    r = client.post("/api/extract?engine=compare", content=api.png(api.sample()))
    assert r.status_code == 200
    result = r.json()
    assert result["fields"]["vendor"] == "Acme"
    assert result["alternative"]["vendor"] == "Example"
    assert sha256(base64.b64decode(result["preview"].split(",")[1])).hexdigest() == result["digest"]


def test_saved_pages(monkeypatch):
    monkeypatch.setattr(api, "ocr", lambda b: {})
    data = client.get("/api/examples/covered").json()
    assert data["source"] == "saved"
    assert len(data["alternative"]) == 5
    assert "invoice_id" not in data["alternative"]
    assert client.get("/api/examples/unknown").status_code == 404
    ordinary = client.post("/api/extract",content=api.png(api.sample())).json()
    assert "alternative" not in ordinary


def test_no_gpu(monkeypatch):
    monkeypatch.setattr(api,"GPU",False)
    assert client.post("/api/extract?engine=compare",content=b"x").status_code == 422
