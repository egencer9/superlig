"""Download the latest football-data.co.uk Süper Lig file (current season) and upcoming-fixture odds.

football-data.co.uk is blocked by some Turkish ISPs: connect a VPN first if the download returns an HTML page.
Usage: python engine/fetch.py
"""
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "data" / "fd"
CUR = "2627"


def get(url, dest):
    tmp = dest.with_suffix(".part")
    subprocess.run(["curl", "-sS", "-L", "-m", "60", "-o", str(tmp), url], check=True)
    head = tmp.read_text(encoding="utf-8-sig", errors="replace")[:200]
    if not head.startswith("Div,"):
        tmp.unlink()
        sys.exit(f"{url} did not return a CSV (blocked? try a VPN). First bytes: {head[:80]!r}")
    tmp.replace(dest)
    return dest


if __name__ == "__main__":
    f = get(f"https://www.football-data.co.uk/mmz4281/{CUR}/T1.csv", FD / f"T1_{CUR}.csv")
    print("saved", f, sum(1 for _ in open(f, encoding="utf-8-sig")) - 1, "matches")
    fx = get("https://www.football-data.co.uk/fixtures.csv", ROOT / "data" / "current" / "fd_fixtures.csv")
    n = sum(1 for line in open(fx, encoding="utf-8-sig") if line.startswith("T1,"))
    print("saved", fx, n, "Süper Lig fixtures with odds")
