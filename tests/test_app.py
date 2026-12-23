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

def test_space_consent_and_failure(monkeypatch):
    import httpx
    from paperforge import app as workspace

    calls = []
    def remote(image):
        calls.append(image)
        raise httpx.ReadTimeout("unavailable")

    monkeypatch.setattr(workspace, "space_fields", remote)
    url = "/api/extract?engine=space"
    page = workspace.png(Image.new("RGB", (100, 100)))
    assert client.post(url, content=page).status_code == 403
    assert not calls
    headers = {"X-PaperForge-Consent": "send-page"}
    assert client.post(url, content=page, headers=headers).status_code == 503
    assert len(calls) == 1
    assert client.post(url, content=page).status_code == 403
    assert len(calls) == 1


@pytest.mark.parametrize("enabled,hosted", [(False, False), (True, False), (True, True)])
def test_space_auth_is_local_and_opt_in(monkeypatch, enabled, hosted):
    import httpx
    from paperforge import app as workspace

    monkeypatch.setenv("PAPERFORGE_HF_LOGIN", "1" if enabled else "0")
    monkeypatch.setattr(workspace, "HOSTED", hosted)
    monkeypatch.setattr("huggingface_hub.get_token", lambda: "test-only")
    requests = []

    def handle(request):
        requests.append(request)
        assert request.url.host == "sushr06-paperforge.hf.space"
        expected = "Bearer test-only" if enabled and not hosted else None
        assert request.headers.get("authorization") == expected
        if request.url.path.endswith("/upload"):
            return httpx.Response(200, json=["page.png"])
        if request.method == "POST":
            return httpx.Response(200, json={"event_id": "abc"})
        return httpx.Response(200, text='event: error\ndata: {"error":"quota exceeded"}\n')

    original = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: original(transport=httpx.MockTransport(handle), **kw))
    with pytest.raises(workspace.HTTPException) as caught:
        workspace.space_fields(b"sample")
    assert caught.value.status_code == 429
    assert "test-only" not in caught.value.detail
    assert len(requests) == 3
