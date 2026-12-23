import io

import pytest
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from paperforge.app import app

client = TestClient(app)


def test_validation():
    assert client.post("/api/extract",content=b"bogus").status_code == 422
    assert client.post("/api/extract",content=b"x"*(10*1024**2+1)).status_code == 413
    assert len(client.get("/api/status").json()["results"]) == 6


@pytest.mark.parametrize("fmt", ["JPEG","PDF","PNG"])
def test_preview(fmt, monkeypatch):
    monkeypatch.setattr("paperforge.app.ocr",lambda image: {"vendor":"Test"})
    buf=io.BytesIO()
    Image.new("RGB",(500,600),"white").save(buf,fmt)
    result=client.post("/api/extract",content=buf.getvalue())
    assert result.status_code==200, result.text
    assert result.json()["fields"]=={"vendor":"Test"}
    assert result.json()["preview"].startswith("data:image/png;base64,")


def test_pdf_page_limit():
    buf=io.BytesIO()
    im=Image.new("RGB",(400,500))
    im.save(buf,"PDF",save_all=True,append_images=[im])
    assert client.post("/api/extract",content=buf.getvalue()).status_code==422
