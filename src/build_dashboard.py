"""Inject output/results.json into the dashboard template -> output/dashboard.html"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def build():
    data = (ROOT / "output" / "results.json").read_text().replace("</", "<\\/")
    html = (ROOT / "src" / "dashboard_template.html").read_text().replace("/*__DATA__*/", data)
    (ROOT / "output" / "dashboard.html").write_text(html)
    return ROOT / "output" / "dashboard.html"
if __name__ == "__main__":
    print(build())
