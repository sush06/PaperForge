"""Run the selected module from this checkout, even with an old PYTHONPATH."""
from pathlib import Path
import runpy
import sys

src = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(src))
import paperforge

if Path(paperforge.__file__).resolve() != src / "paperforge" / "__init__.py":
    raise SystemExit("Unexpected PaperForge import. Start a fresh process.")
if len(sys.argv) < 2 or sys.argv[1] not in ("training", "study", "cli", "ablations", "compare"):
    raise SystemExit("Usage: python scripts/launch.py {training,study,cli,ablations,compare} ...")
print(f"Source: {paperforge.__file__}", file=sys.stderr, flush=True)
runpy.run_module("paperforge." + sys.argv.pop(1), run_name="__main__", alter_sys=True)
