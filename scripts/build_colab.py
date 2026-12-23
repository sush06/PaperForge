"""Build a private, self-contained E4 notebook. Never bundle uploaded invoices."""
import base64
import json
import os
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
adapter = Path(os.getenv("PAPERFORGE_ADAPTER", root/"runs/train-E4/adapter"))
config = json.loads((adapter/"adapter_config.json").read_text())
if config["base_model_name_or_path"] != "Qwen/Qwen3-VL-4B-Instruct":
    raise ValueError("Unexpected adapter base")
revision = json.loads((root/"configs/qlora.json").read_text())["revision"]
out = root/"runs/E4-Colab.ipynb"
out.parent.mkdir(exist_ok=True)
from io import BytesIO
bundle = BytesIO()
with ZipFile(bundle, "w") as archive:
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        archive.write(adapter/name, "adapter/"+name)
    for name in ("__init__", "inference", "parse", "study", "damage", "suite", "generate", "metrics"):
        archive.write(root/f"src/paperforge/{name}.py", f"paperforge/{name}.py")
payload = bundle.getvalue()


def cell(code):
    return dict(cell_type="code",metadata={},source=code.splitlines(keepends=True),outputs=[],execution_count=None)


setup = f"""# @title Load the bundled adapter and pinned base model
import base64, hashlib, io, json, sys, tempfile, zipfile
from pathlib import Path
import torch
from google.colab import files
if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime before loading E4.")
work = tempfile.TemporaryDirectory()
root = Path(work.name)
data = base64.b64decode("{base64.b64encode(payload).decode()}")
assert hashlib.sha256(data).hexdigest() == "{sha256(payload).hexdigest()}"
with zipfile.ZipFile(io.BytesIO(data)) as archive:
    archive.extractall(root)
sys.path.insert(0,str(root))
from paperforge.inference import load_qwen
from paperforge.study import STUDY_PROMPT
revision = "{revision}"
predict, info = load_qwen(revision=revision, prompt=STUDY_PROMPT, adapter=root/"adapter")
print("E4 ready")
"""
run = """# @title Select one PaperForge PNG and download the E4 result
with tempfile.TemporaryDirectory() as tmp:
    uploaded = files.upload(target_dir=tmp)
    if len(uploaded) != 1:
        raise ValueError("Select exactly one PNG")
    image = next(iter(uploaded.values()))
    if not image.startswith(b'\\x89PNG'):
        raise ValueError("Use the exported PaperForge PNG")
    path = Path(tmp)/"invoice.png"
    path.write_bytes(image)
    _, fields, error = predict(path)
    if error:
        raise RuntimeError(error)
    result = dict(engine="e4", revision=revision, digest=hashlib.sha256(image).hexdigest(), fields=fields)
    dest = root/"E4-result.json"
    dest.write_text(json.dumps(result))
    files.download(str(dest))
    del uploaded, image
"""
cells = [dict(cell_type="markdown",metadata={},source=[
    "# PaperForge · E4 invoice extraction\\n".replace("\\n","\n"),
    "Use a fresh T4 runtime. This private notebook contains adapter weights. Run the first two cells once. Repeat the last cell for each exported PNG. Google Colab receives the image and may use compute units. Only upload authorized documents. Import the JSON into the original workspace, then disconnect the runtime."]),
    cell("%pip install -q transformers==5.24.1 peft==0.22.0 accelerate==1.16.0"),
    cell(setup),cell(run)]
out.write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata={"kernelspec":{"name":"python3","display_name":"Python 3"}},cells=cells)),encoding="utf-8")
print(out)
