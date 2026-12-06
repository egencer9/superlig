"""Download coaches (every Süper Lig match) and Turkish Cup dates from the TFF archive (tff.org).

Usage: python engine/fetch_tff.py [--what coaches cup] [--seasons 0708 0809 ...]
Writes data/tff/:
  coaches.csv   one row per league match: season, week, macId, home/away club id, TFF name, football-data name, coach
  cup.csv       one row per Turkish Cup match: season, date, round, home/away club id, TFF name, football-data name
  clubs.csv     TFF club id -> football-data name (from matching each season's fixture list with football-data)

Polite by design: one request every DELAY seconds, a long back-off when tff.org refuses connections, and every page
cached under data/tff/cache, so a rerun resumes and never downloads a page twice.
Coaches per team are found by bisection over its season (fetch the first and last match; if the coach is the same,
assume no change in between; otherwise split), so a season needs about a third of its match pages. A caretaker who
leaves and is replaced by the same coach again would be missed; that is rare.
TFF match pages name the coach ("Teknik Sorumlu") from 2007/08; 2006/07 has none.
"""
import argparse, csv, gzip, re, subprocess, sys, time, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "tff"; CACHE = OUT / "cache"
BASE = "https://www.tff.org/Default.aspx?pageID="
DELAY = 2.5
# season tag -> TFF archive page (Süper Lig index pageID=545, Turkish Cup index pageID=411)
LEAGUE = {"0607": 546, "0708": 752, "0809": 898, "0910": 974, "1011": 1059, "1112": 1139, "1213": 1236, "1314": 1274,
          "1415": 1318, "1516": 1382, "1617": 1413, "1718": 1440, "1819": 1467, "1920": 1501, "2021": 1529, "2122": 1576,
          "2223": 1628, "2324": 1648, "2425": 1730, "2526": 1768}
CUP = {"0607": 601, "0708": 819, "0809": 909, "0910": 985, "1011": 1090, "1112": 1141, "1213": 1243, "1314": 1292,
       "1415": 1335, "1516": 1383, "1617": 1425, "1718": 1463, "1819": 1487, "1920": 1517, "2021": 1540, "2122": 1578,
       "2223": 1634, "2324": 1666, "2425": 1734, "2526": 1771}
CUR = "2627"   # current season: its match ids come from data/current/season_2627_fixtures.csv (played matches only)
MONTHS = {"Ocak": 1, "Şubat": 2, "Mart": 3, "Nisan": 4, "Mayıs": 5, "Haziran": 6, "Temmuz": 7, "Ağustos": 8,
          "Eylül": 9, "Ekim": 10, "Kasım": 11, "Aralık": 12}
_last = [0.0]


def get(page, key):
    """Page text (windows-1254 decoded), from the cache or tff.org."""
    f = CACHE / f"{key}.html.gz"
    if f.exists():
        return gzip.open(f, "rt", encoding="utf-8").read()
    for attempt, wait in enumerate((0, 60, 180, 600, 1200)):
        if wait:
            print(f"  tff.org refused ({key}); waiting {wait}s", flush=True); time.sleep(wait)
        time.sleep(max(0.0, DELAY - (time.time() - _last[0])))
        r = subprocess.run(["curl", "-sS", "-L", "-m", "60", BASE + page], capture_output=True)
        _last[0] = time.time()
        if r.returncode == 0 and len(r.stdout) > 20000:
            t = r.stdout.decode("windows-1254", errors="replace")
            CACHE.mkdir(parents=True, exist_ok=True)
            with gzip.open(f, "wt", encoding="utf-8") as g:
                g.write(t)
            return t
    raise RuntimeError(f"tff.org: gave up on {key}")


def _text(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).replace("&amp;", "&").strip()


# ---------------------------------------------------------------- league season pages and match pages
ROW = re.compile(r"(\d+)\.Hafta|kulupId=(\d+)\">([^<]*)</a></td>\s*<td[^>]*><a href=\"/Default\.aspx\?pageID=\d+&macId=(\d+)\">"
                 r"([^<]*)</a></td>\s*<td[^>]*><a href=\"/Default\.aspx\?pageID=28&kulupId=(\d+)\">([^<]*)</a>", re.I)


def league_matches(tag):
    """[(week, macId, home_id, home_name, away_id, away_name, score)] in week order."""
    t = get(str(LEAGUE[tag]), f"league_{tag}")
    out, week = [], 0
    for m in ROW.finditer(t):
        if m.group(1):
            week = int(m.group(1)); continue
        out.append((week, m.group(4), m.group(2), _text(m.group(3)), m.group(6), _text(m.group(7)), _text(m.group(5))))
    return out


def match_page(mac):
    """{'date': 'YYYY-MM-DD' or '', 'coach1': ..., 'coach2': ...} from a TFF match page."""
    t = get(f"29&macId={mac}", f"mac_{mac}")
    d = re.search(r"lblTarih\"[^>]*>([^<]*)<", t)
    date = ""
    if d:
        m = re.search(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", d.group(1))
        if m:
            date = f"{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    c = {}
    for k in ("1", "2"):
        m = re.search(rf"grdTakim{k}_rptTeknikKadro_ctl\d+_lnkTeknikSorumlu\"[^>]*>([^<]*)<", t)
        c[k] = _text(m.group(1)) if m else ""
    return {"date": date, "coach1": c["1"], "coach2": c["2"]}


def coaches(tag, matches):
    """Coach of each side of each match, by bisection over each club's matches. Returns {(macId, side): coach}."""
    by_club = {}
    for k, (wk, mac, hid, _, aid, _, _) in enumerate(matches):
        by_club.setdefault(hid, []).append((k, mac, "1")); by_club.setdefault(aid, []).append((k, mac, "2"))
    known = {}

    def coach(i, lst):
        k, mac, side = lst[i]
        if (mac, side) not in known:
            p = match_page(mac); known[(mac, "1")] = p["coach1"]; known[(mac, "2")] = p["coach2"]
        return known[(mac, side)]

    def fill(lst, lo, hi):
        a, b = coach(lo, lst), coach(hi, lst)
        if hi - lo <= 1:
            return
        if a == b:
            for i in range(lo + 1, hi):
                known.setdefault((lst[i][1], lst[i][2]), a)
            return
        mid = (lo + hi) // 2
        fill(lst, lo, mid); fill(lst, mid, hi)

    for n, (club, lst) in enumerate(sorted(by_club.items())):
        lst.sort()
        if lst:
            fill(lst, 0, len(lst) - 1)
    return known


# ---------------------------------------------------------------- cup season pages
CUPROW = re.compile(r"lblTarih\">([^<]*)</span>.*?lblTakim1\" href=\"[^\"]*kulupID=(\d+)\">([^<]*)</a>.*?"
                    r"lblTakim2\" href=\"[^\"]*kulupID=(\d+)\">([^<]*)</a>", re.S | re.I)


def cup_matches(tag):
    t = get(str(CUP[tag]), f"cup_{tag}")
    out = []
    for m in CUPROW.finditer(t):
        d = m.group(1).split()
        if len(d) < 3 or d[1] not in MONTHS:
            continue
        out.append((f"{d[2]}-{MONTHS[d[1]]:02d}-{int(d[0]):02d}", m.group(2), _text(m.group(3)), m.group(4), _text(m.group(5))))
    return out


# ---------------------------------------------------------------- club ids -> football-data names
def _plain(s):
    s = s.replace("İ", "I").replace("ı", "i")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def map_clubs(tag, matches, fd):
    """TFF club id -> football-data name for one season, by comparing each club's results with football-data's.

    A club's signature is its set of (opponent-agnostic) home and away results per week; the fd team with the same
    multiset of (venue, goals for, goals against) and the most name overlap wins."""
    from collections import Counter
    fs = fd[fd.season == tag]
    if not len(fs):
        return {}
    sig_fd = {}
    for tm in set(fs.home) | set(fs.away):
        h = fs[fs.home == tm]; a = fs[fs.away == tm]
        sig_fd[tm] = Counter([("H", int(x), int(y)) for x, y in zip(h.hg, h.ag)] + [("A", int(y), int(x)) for x, y in zip(a.hg, a.ag)])
    sig_t, names = {}, {}
    for wk, mac, hid, hn, aid, an, sc in matches:
        m = re.match(r"\s*(\d+)\s*-\s*(\d+)", sc)
        names[hid], names[aid] = hn, an
        if not m:
            continue
        g1, g2 = int(m.group(1)), int(m.group(2))
        sig_t.setdefault(hid, Counter())[("H", g1, g2)] += 1; sig_t.setdefault(aid, Counter())[("A", g2, g1)] += 1
    from data import DISPLAY
    out = {}
    for cid, sig in sig_t.items():
        def score(tm):
            overlap = sum((sig & sig_fd[tm]).values()) / max(sum(sig.values()), 1)
            toks = [w for w in re.findall(r"[a-z]{4,}", _plain(tm + " " + DISPLAY.get(tm, "")))]
            name = any(w[:6] in _plain(names[cid]).replace(" ", "") for w in toks)
            return overlap + 0.5 * name
        best = max(sig_fd, key=score)
        if score(best) >= 1.2:   # results agree almost fully and the name fits
            out[cid] = best
    return out


def write(path, cols, rows):
    tmp = path.with_suffix(".part")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)
    tmp.replace(path)


def main(what, seasons):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import pandas as pd
    from data import load_matches
    fd = load_matches()
    OUT.mkdir(parents=True, exist_ok=True)
    clubs_f = OUT / "clubs.csv"
    clubs = dict(csv.reader(open(clubs_f, encoding="utf-8"))) if clubs_f.exists() else {}
    clubs.pop("club_id", None)
    seasons = seasons or list(LEAGUE)
    lg = {}
    for tag in seasons:   # club map needs the league pages (one request per season)
        if tag in LEAGUE:
            lg[tag] = league_matches(tag)
            mp = map_clubs(tag, lg[tag], fd)
            clubs.update(mp)
            ids = {x for r in lg[tag] for x in (r[2], r[4])}
            miss = [r[3] for r in lg[tag] if r[2] in ids - set(mp)][:3]
            print(f"{tag}: {len(lg[tag])} league matches, {len(mp)}/{len(ids)} clubs matched{'; unmatched ' + str(miss) if miss else ''}", flush=True)
    write(clubs_f, ["club_id", "fd_name"], sorted(clubs.items()))

    if "cup" in what:
        rows = []
        for tag in seasons:
            if tag not in CUP:
                continue
            cm = cup_matches(tag)
            rows += [(tag, d, h, hn, clubs.get(h, ""), a, an, clubs.get(a, "")) for d, h, hn, a, an in cm]
            print(f"{tag}: {len(cm)} cup matches, {sum(1 for r in cm if r[1] in clubs or r[3] in clubs)} with a Süper Lig club", flush=True)
        f = OUT / "cup.csv"
        if f.exists():   # keep seasons not in this run
            old = [r for r in csv.reader(open(f, encoding="utf-8"))][1:]
            rows = [r for r in old if r[0] not in {x[0] for x in rows}] + rows
        write(f, ["season", "date", "home_id", "home_tff", "home_fd", "away_id", "away_tff", "away_fd"], sorted(rows, key=lambda r: (r[1], r[2])))

    if "coaches" in what:
        f = OUT / "coaches.csv"
        old = [r for r in csv.reader(open(f, encoding="utf-8"))][1:] if f.exists() else []
        for tag in seasons + ([CUR] if CUR not in seasons and not seasons_given[0] else []):
            if tag == "0607":
                continue   # no coach field on 2006/07 match pages
            if tag == CUR:
                fx = pd.read_csv(ROOT / "data" / "current" / "season_2627_fixtures.csv")
                fx = fx[fx.hg.notna()] if "hg" in fx else fx
                played = set(zip(fd[fd.season == CUR].home, fd[fd.season == CUR].away))
                fx = fx[[(h, a) in played for h, a in zip(fx.home, fx.away)]]
                inv = {}
                ms = [(int(r.week), str(int(r.macId)), "fd:" + r.home, r.home, "fd:" + r.away, r.away, "") for r in fx.itertuples()]
            else:
                ms = lg[tag]
            t0 = time.time()
            kn = coaches(tag, ms)
            rows = []
            for wk, mac, hid, hn, aid, an, sc in ms:
                hf = hid[3:] if hid.startswith("fd:") else clubs.get(hid, "")
                af = aid[3:] if aid.startswith("fd:") else clubs.get(aid, "")
                rows.append((tag, wk, mac, hid, hn, hf, kn.get((mac, "1"), ""), aid, an, af, kn.get((mac, "2"), "")))
            old = [r for r in old if r[0] != tag] + rows
            write(f, ["season", "week", "macId", "home_id", "home_tff", "home_fd", "home_coach", "away_id", "away_tff",
                      "away_fd", "away_coach"], old)
            n_pages = len({k[0] for k in kn})
            print(f"{tag}: coaches for {len(rows)} matches ({sum(1 for r in rows if r[6] and r[10])} complete), "
                  f"{len({r[6] for r in rows} | {r[10] for r in rows})} coaches, {time.time() - t0:.0f}s", flush=True)


seasons_given = [False]
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", nargs="+", default=["cup", "coaches"], choices=["cup", "coaches"])
    ap.add_argument("--seasons", nargs="+")
    a = ap.parse_args(); seasons_given[0] = bool(a.seasons)
    main(a.what, a.seasons)
