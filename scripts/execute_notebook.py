"""Проверить блокнот в новом ядре текущего Python, не требуя глобальной регистрации."""
from pathlib import Path
import json
import os
import sys
import time
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

root = Path(__file__).resolve().parents[1]
runs = root / "runs"
runs.mkdir(exist_ok=True)
os.environ["JUPYTER_RUNTIME_DIR"] = str(runs / "jupyter-runtime")
os.environ["IPYTHONDIR"] = str(runs / "ipython")
os.environ["MPLCONFIGDIR"] = str(root / ".mplconfig")
path = root / "notebooks/01-eda.ipynb"
notebook = nbformat.read(path, as_version=4)
for cell in notebook.cells:
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None
km = KernelManager(kernel_name="python3")
km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
started = time.perf_counter()
client = NotebookClient(notebook, timeout=180, km=km, resources={"metadata": {"path": str(root)}}, allow_errors=False)
client.execute()
nbformat.write(notebook, path)
code_cells = [c for c in notebook.cells if c.cell_type == "code"]
assert all(c.execution_count is not None for c in code_cells)
assert not any(o.output_type == "error" for c in code_cells for o in c.outputs)
result = {"new_kernel": True, "python": sys.version, "code_cells": len(code_cells), "errors": 0, "duration_seconds": round(time.perf_counter()-started, 2)}
(root / "reports/notebook-verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
