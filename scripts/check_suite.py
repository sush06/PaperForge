"""Check the robustness validation export and print a portable RGB fingerprint."""
import hashlib
from collections import Counter
from pathlib import Path
import sys

from PIL import Image

from paperforge.cli import read
from paperforge.damage import LEVELS


def check(manifest, images):
    rows = read(manifest)
    clean = {r["id"]: r for r in rows if not r["severity"]}
    assert len(clean) == 200 and len(rows) == 560
    assert len({r["fields"]["vendor"] for r in rows}) == 120
    assert len({r["layout"] for r in rows}) == 7
    assert len({r["fields"]["invoice_id"] for r in rows}) == 200
    assert len({r["id"] for r in rows}) == len(rows)
    assert {p.name for p in images.iterdir()} == {r["image"] for r in rows}
    paired = {r["source_id"] for r in rows if r["severity"]}
    assert len(paired) == 20
    expected = Counter((uid, kind, level) for uid in paired for kind in LEVELS for level in (1, 2, 3))
    assert expected == Counter((r["source_id"], r["corruption"], r["severity"]) for r in rows if r["severity"])
    digest = hashlib.sha256()
    preview = Image.new("RGB", (1000, 612), "#cccccc")
    samples = list(clean.values())[:7] + [next(r for r in rows if r["corruption"] == "rotation" and r["severity"] == 3)]
    for r in sorted(rows, key=lambda r: r["id"]):
        assert r["split"] == "validation" and r["fields"] == clean[r["source_id"]]["fields"]
        assert r["fields"]["invoice_id"][4:].lower() not in r["id"]
        source = manifest.parent / r["image"]
        exported = images / (r["id"] + ".png")
        assert source.read_bytes() == exported.read_bytes()
        with Image.open(exported) as image:
            assert image.mode == "RGB" and image.size == (900, 1100)
            digest.update(r["id"].encode())
            digest.update(image.tobytes())
            if r in samples:
                i = samples.index(r)
                preview.paste(image.resize((248, 304)), (250*(i%4), 306*(i//4)))
    preview.save(manifest.parent / "preview.png")
    print(digest.hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization to enable assertions")
    check(Path(sys.argv[1]), Path(sys.argv[2]))
