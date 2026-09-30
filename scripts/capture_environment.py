"""Сохранить точные версии установленного окружения для воспроизведения."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
result = subprocess.run([sys.executable, "-m", "pip", "freeze"], check=True, capture_output=True, text=True)
(root / "requirements-course-lock.txt").write_text(result.stdout, encoding="utf-8")
print("Saved requirements-course-lock.txt")
