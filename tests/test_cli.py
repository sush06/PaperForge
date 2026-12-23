import json
import subprocess
import sys
from pathlib import Path

CLI = str(Path(sys.executable).with_name('paperforge.exe' if sys.platform == 'win32' else 'paperforge'))


def test_cli(tmp_path):
    out = tmp_path / "sample"
    subprocess.run([CLI, "generate", "--out", str(out)], check=True)
    manifest = out / "manifest.jsonl"
    predictions = out / "fixture.jsonl"
    with predictions.open("w", encoding="utf-8") as file:
        for line in manifest.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["split"] == "unseen":
                print(json.dumps({"id": row["id"], "fields": row["fields"]}), file=file)
    result = subprocess.check_output(
        [CLI, "score", str(manifest), str(predictions), "--split", "unseen"]
    )
    assert json.loads(result) == {
        "documents": 2, "missing_documents": 0, "micro_f1": 1, "document_exact_match": 1
    }
