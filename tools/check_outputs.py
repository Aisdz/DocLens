"""Check a saved notebook without running any model or contacting a service."""
from pathlib import Path
import nbformat
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
nb = nbformat.read(ROOT / "DocLens.ipynb", as_version=4)
nbformat.validate(nb)
code = [c for c in nb.cells if c.cell_type == "code"]
assert all(c.execution_count is not None for c in code), "Restart the kernel and run all cells."
assignments = [c.execution_count for c in code]
assert assignments == sorted(set(assignments)), "Cells appear out of order."
outputs = [out for cell in code for out in cell.outputs]
assert not [out for out in outputs if out.output_type == "error"], "Error output in notebook"
figures = [out for out in outputs if "image/png" in out.get("data", {})]
assert len(figures) >= 4, "Missing embedded charts"
assert all("bound method" not in o.get("text", "") for o in outputs)
assert all("application/vnd.jupyter.widget-view+json" not in o.get("data", {}) for o in outputs)
assert any("Highest Hit@3" in out.get("text", "") for out in outputs)
questions = pd.read_csv(ROOT / "data/questions.psv", sep="|")
assert len(questions) == 42 and questions.topic.nunique() == 42
rows = pd.read_csv(ROOT / "results/rankings.csv")
assert rows.groupby("method").size().tolist() == [126] * 6
assert not rows.duplicated(["method", "topic", "style"]).any()
assert (rows["Hit@3"] == rows["rank"].between(1, 3)).all()
print(f"Verified {len(code)} executed cells, {len(figures)} embedded charts and {len(rows)} rankings.")
latest = ROOT / ".cache/rankings.csv"
if latest.exists():
    current = pd.read_csv(latest)
    if not rows.equals(current):
        print("The latest run differs from the saved results. Review the scores before publishing.")
        sys.exit(1)
    print("The latest run agrees with the saved rankings.")
