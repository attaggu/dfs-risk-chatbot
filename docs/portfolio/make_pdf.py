"""profile.json과 template.html로 portfolio.pdf를 만든다. Google Chrome이 필요하다."""
import html
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

profile = json.loads((HERE / "profile.json").read_text(encoding="utf-8"))
line = "".join(f"<span>{html.escape(v)}</span>" for v in profile.values() if v)
page = HERE / "_page.html"
page.write_text((HERE / "template.html").read_text(encoding="utf-8").replace("{{profile}}", line), encoding="utf-8")
try:
    subprocess.run([CHROME, "--headless", "--no-pdf-header-footer", f"--print-to-pdf={HERE / 'portfolio.pdf'}",
                    page.as_uri()], check=True, capture_output=True, timeout=60)
finally:
    page.unlink()
print("저장:", HERE / "portfolio.pdf")
