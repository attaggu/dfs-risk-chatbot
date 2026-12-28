"""profile.json과 template.html로 portfolio.pdf를 만든다. Google Chrome이 필요하다.

연락처가 든 제출용은 저장소 밖에 만든다: python make_pdf.py <profile.json 경로> <저장할 pdf 경로>
"""
import html
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

source, output = map(Path, sys.argv[1:3]) if len(sys.argv) > 2 else (HERE / "profile.json", HERE / "portfolio.pdf")
profile = json.loads(source.read_text(encoding="utf-8"))
line = "".join(f"<span>{html.escape(v)}</span>" for v in profile.values() if v)
page = HERE / "_page.html"
page.write_text((HERE / "template.html").read_text(encoding="utf-8").replace("{{profile}}", line), encoding="utf-8")
try:
    subprocess.run([CHROME, "--headless", "--no-pdf-header-footer", f"--print-to-pdf={output.resolve()}",
                    page.as_uri()], check=True, capture_output=True, timeout=60)
finally:
    page.unlink()
print("저장:", output)
