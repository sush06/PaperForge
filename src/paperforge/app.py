"""Local, single-page invoice review. Run from the project checkout."""
import base64
import io
import json
import os
import subprocess
import tempfile
import time
from hashlib import sha256
from pathlib import Path
from threading import Lock

import httpx
from .parse import FIELDS

import pypdfium2 as pdfium
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont, ImageOps
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import Response

from .parse import parse_ocr_v2

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
ADAPTER = Path(os.getenv("PAPERFORGE_ADAPTER", ROOT / "runs/train-E4/adapter"))
GPU = os.getenv("PAPERFORGE_CUDA") == "1"
HOSTED = os.getenv("PAPERFORGE_HOSTED") == "1"
lock = Lock()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
hosts = ["localhost","127.0.0.1","testserver"]
if HOSTED:
    hosts.append("*.hf.space")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)


def sample():
    im = Image.new("RGB",(1200,1480),"white")
    d = ImageDraw.Draw(im)
    ink, teal = "#152c36", "#097765"

    def label(x,y,s,size=30,color=ink):
        d.text((x,y),s,font=ImageFont.load_default(size),fill=color)

    for x in (85,108,131):
        d.polygon([(x,125),(x+22,80),(x+39,80),(x+17,125)],fill=teal)
    label(190,75,"Fieldwork",49)
    label(865,80,"INVOICE",52)
    d.line((85,185,1115,185),fill=teal,width=4)
    for i,(left,right) in enumerate([
        ("Vendor","Fieldwork Studio"),("Invoice ID","INV-2048"),
        ("Invoice Date","2026-04-18"),("Bill to","Evergreen Press")]):
        y=245+74*i
        label(90,y,left,32)
        label(460,y,right,32)
    d.rectangle((85,600,1115,678),fill="#def1ec")
    label(110,620,"Description",31,teal)
    label(900,620,"USD",31,teal)
    for i,(name,value) in enumerate([("Brand strategy","1,200.00"),("Visual identity","1,600.00"),("Print design","400.00")]):
        y=710+85*i
        label(110,y,name)
        label(900,y,value)
        d.line((85,y+60,1115,y+60),fill="#d0dcda",width=2)
    for i,(name,value) in enumerate([("Subtotal","3,200.00"),("Tax","256.00"),("Total","3,456.00")]):
        y=1020+i*85
        label(610,y,name,34)
        label(900,y,value,34)
    d.line((85,1320,1115,1320),fill=teal,width=3)
    label(90,1360,"Thank you for your business.",26,teal)
    return im


def png(image):
    buf=io.BytesIO()
    image.save(buf,"PNG")
    return buf.getvalue()


def decode(data):
    try:
        if data.startswith(b"%PDF-"):
            with pdfium.PdfDocument(data) as pdf:
                if len(pdf)!=1:
                    raise HTTPException(422,"Choose a single-page PDF.")
                page=pdf[0]
                scale=min(3,2400/max(page.get_size()))
                return page.render(scale=scale).to_pil().convert("RGB")
        with Image.open(io.BytesIO(data),formats=["PNG","JPEG"]) as im:
            if im.width*im.height>20000000:
                raise HTTPException(413,"Choose an image under 20 megapixels.")
            im.thumbnail((2400,2400))
            im=ImageOps.exif_transpose(im).convert("RGBA")
            white=Image.new("RGB",im.size,"white")
            white.paste(im,mask=im.getchannel("A"))
            return white
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(422,"Choose a readable PNG, JPEG or unlocked single-page PDF.") from None


def ocr(image):
    try:
        result=subprocess.run(["node",str(WEB/"ocr.cjs")],input=image,capture_output=True,
                              timeout=60,check=True,cwd=WEB)
        return parse_ocr_v2(json.loads(result.stdout))
    except (OSError,subprocess.SubprocessError,ValueError):
        raise HTTPException(503,"Local OCR failed. Check Node and run npm ci in web.") from None


_predictors = {}


def predictor(engine):
    if engine in _predictors:
        return _predictors[engine]
    # Called under the inference lock. Release the previous model before loading another.
    import gc
    import torch
    from .inference import load_qwen
    from .study import STUDY_PROMPT
    _predictors.clear()
    gc.collect()
    torch.cuda.empty_cache()
    revision=json.loads((ROOT/"configs/qlora.json").read_text())["revision"]
    _predictors[engine] = load_qwen(revision=revision,prompt=STUDY_PROMPT,
                                    adapter=ADAPTER if engine=="e4" else None)[0]
    return _predictors[engine]


def engines():
    if GPU:
        try:
            import torch
            if torch.cuda.is_available():
                ready = all((ADAPTER/p).is_file() for p in ("adapter_model.safetensors","adapter_config.json"))
                return ["ocr","base","e4"] if ready else ["ocr","base"]
        except ImportError:
            pass
    return ["ocr"]


@app.get("/api/status")
def status():
    results={}
    for path in sorted((ROOT/"results/ablations").glob("E?.json")):
        r=json.loads(path.read_text(encoding="utf-8"))
        results[path.stem]={k:r[k] for k in ("conditions","overall","visible","hidden")}
    return {"engines":[*engines(), "space"],"results":results,"hosted":HOSTED,
            "revision":json.loads((ROOT/"configs/qlora.json").read_text())["revision"]}


@app.get("/api/sample")
def example():
    return Response(png(sample()),media_type="image/png")


def local_auth():
    return not HOSTED and os.getenv("PAPERFORGE_HF_LOGIN") == "1"


def space_fields(image):
    headers = {}
    if local_auth():
        from huggingface_hub import get_token
        token = get_token()
        if not token:
            raise HTTPException(401, "Run hf auth login on this computer or select offline OCR.")
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(base_url="https://sushr06-paperforge.hf.space/gradio_api/",
                      headers=headers, follow_redirects=False, timeout=90) as client:
        paths = client.post("upload", files={"files": ("page.png", image, "image/png")}).raise_for_status().json()
        page = {"path": paths[0], "meta": {"_type": "gradio.FileData"}}
        job = client.post("call/review", json={"data": [page]}).raise_for_status().json()
        deadline = time.monotonic() + 180
        with client.stream("GET", "call/review/" + job["event_id"]) as response:
            response.raise_for_status()
            event = ""
            for line in response.iter_lines():
                if time.monotonic() > deadline:
                    break
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif event == "complete" and line.startswith("data:"):
                    fields = json.loads(line[5:])[1]
                    if isinstance(fields, dict) and all(
                        k in FIELDS and isinstance(v, str) for k, v in fields.items()
                    ):
                        return fields
                    break
                if event == "error" and line.startswith("data:"):
                    if "quota" in line.lower() or "runs limit" in line.lower():
                        hint = ("Try again later or use offline OCR." if headers else
                                "Sign in on the public Space or enable local login.")
                        raise HTTPException(429, "ZeroGPU quota reached. " + hint)
                    break
    raise ValueError("No valid E4 prediction")


def hosted_result(data):
    start = time.perf_counter()
    with lock:
        page = decode(data)
        page.thumbnail((2048, 2048))
        page.info.clear()
        image = png(page)
    if len(image) > 10_000_000:
        raise HTTPException(413, "Rendered page exceeds 10 MB. Choose a smaller image.")
    try:
        fields = space_fields(image)
    except (httpx.HTTPError, ValueError, IndexError, KeyError, TypeError):
        raise HTTPException(503, "Hugging Face E4 unavailable. Retry later or select offline OCR.") from None
    return dict(fields=fields, seconds=round(time.perf_counter() - start, 2),
                preview="data:image/png;base64," + base64.b64encode(image).decode(),
                digest=sha256(image).hexdigest(), engine="space")


def process(data,engine):
    with lock:
        start=time.perf_counter()
        image=png(decode(data))
        extra = {}
        if engine in ("ocr","compare"):
            fields=ocr(image)
        if engine!="ocr":
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/"input.png"
                path.write_bytes(image)
                try:
                    _,prediction,error=predictor("e4" if engine=="compare" else engine)(path)
                except Exception:
                    raise HTTPException(503,"Check the GPU environment, model access and adapter files.") from None
                if error:
                    raise HTTPException(422,"The model returned an unreadable response.")
                if engine=="compare":
                    extra.update(alternative=prediction, source="live")
                else:
                    fields=prediction
        return dict(fields=fields,seconds=round(time.perf_counter()-start,2),
                    preview="data:image/png;base64,"+base64.b64encode(image).decode(),
                    digest=sha256(image).hexdigest(), **extra)


@app.get("/api/examples/{kind}")
def comparison_example(kind:str):
    folder=ROOT/"assets/examples"
    record=json.loads((folder/"predictions.json").read_text()).get(kind)
    if not record:
        raise HTTPException(404,"Unknown example.")
    image=(folder/f"{kind}.png").read_bytes()
    if sha256(image).hexdigest()!=record["digest"]:
        raise HTTPException(409,"Sample image changed.")
    return dict(process(image,"ocr"), alternative=record["fields"], source="saved")


@app.post("/api/extract")
async def extract(request:Request,engine:str="ocr"):
    if engine == "space":
        if local_auth() and (not request.client or request.client.host not in ("127.0.0.1", "::1")):
            raise HTTPException(403, "Authenticated E4 is restricted to localhost.")
        if request.headers.get("x-paperforge-consent") != "send-page":
            raise HTTPException(403, "Confirm this upload to Hugging Face first.")
    elif (engine if engine!="compare" else "e4") not in engines():
        raise HTTPException(422,"Engine unavailable.")
    data=bytearray()
    async for part in request.stream():
        if len(data)+len(part)>10*1024**2:
            raise HTTPException(413,"Choose a file up to 10 MB.")
        data.extend(part)
    if engine == "space":
        result = await run_in_threadpool(hosted_result, bytes(data))
    else:
        result = await run_in_threadpool(process, bytes(data), engine)
    return Response(json.dumps(result),media_type="application/json",headers={"Cache-Control":"no-store"})


if (WEB/"dist").is_dir():
    app.mount("/",StaticFiles(directory=WEB/"dist",html=True))
