"""Build one offline HTML file from the measured evaluation, no CDN required."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "docs/evaluation.json").read_text())
source = (ROOT / "demo.template.html").read_text()
safe = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
(ROOT / "docs/index.html").write_text(source.replace("/*EVALUATION*/null", safe))
