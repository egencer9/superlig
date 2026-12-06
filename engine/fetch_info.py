"""Download background info for every Süper Lig team from ESPN's public API: European matches and squads.

This information is shown next to the forecasts. The models don't use it.
Usage: python engine/fetch_info.py [--season 2026 [2025 ...]]   (season = the year it starts; default: current)
       python engine/fetch_info.py --european-history 2006 2025  (European matches only, for every season in the range:
                                                                  the rest-day features need them for past seasons too)
Writes, per season, in data/current/:
  european_<yy><yy>.csv     every UEFA match of every Süper Lig team (qualifiers included), played and upcoming
  players_<yy><yy>.csv      squads with this season's league stats (apps, goals, assists, cards, ...)
  espn_stats_<yy><yy>.csv   one row per team per league match: possession, passes, tackles, ... (for playstyle.py)
espn_stats is incremental: matches already in the file are not downloaded again.
A file is only replaced when its download worked, so a failed run leaves the last good copy in place.
"""
import argparse, csv, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
CUR_DIR = ROOT / "data" / "current"
API = "https://site.api.espn.com/apis/site/v2/sports/soccer"
TZ = ZoneInfo("Europe/Istanbul")
# ESPN league slug -> short label
COMPS = {"uefa.champions": "UCL", "uefa.champions_qual": "UCL qual", "uefa.europa": "UEL", "uefa.europa_qual": "UEL qual",
         "uefa.europa.conf": "UECL", "uefa.europa.conf_qual": "UECL qual", "uefa.super_cup": "UEFA Super Cup"}

MATCH_STATS = ["possessionPct", "totalPasses", "accuratePasses", "totalShots", "shotsOnTarget", "blockedShots", "wonCorners",
               "foulsCommitted", "yellowCards", "redCards", "offsides", "saves", "totalTackles", "effectiveTackles",
               "totalClearance", "penaltyKickShots", "penaltyKickGoals"]
STATS_COLS = ["season", "date", "event_id", "team", "opponent", "venue", "gf", "ga", *MATCH_STATS]
EURO_COLS = ["season", "date", "kickoff_utc", "team", "competition", "comp_slug", "stage", "venue", "opponent",
             "gf", "ga", "result", "status", "event_id"]
PLAYER_COLS = ["season", "team", "player_id", "name", "position", "jersey", "age", "nationality", "status", "injury",
               "apps", "sub_ins", "goals", "assists", "shots", "shots_on_target", "yellow", "red",
               "fouls_committed", "fouls_suffered", "saves", "goals_conceded"]
STAT = {"apps": "appearances", "sub_ins": "subIns", "goals": "totalGoals", "assists": "goalAssists", "shots": "totalShots",
        "shots_on_target": "shotsOnTarget", "yellow": "yellowCards", "red": "redCards", "fouls_committed": "foulsCommitted",
        "fouls_suffered": "foulsSuffered", "saves": "saves", "goals_conceded": "goalsConceded"}


def get(url):
    r = subprocess.run(["curl", "-sS", "-L", "--compressed", "-m", "40", url], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{url}: {r.stderr.strip()}")
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(f"{url} did not return JSON. First bytes: {r.stdout[:80]!r}")


def fd_name(espn_name):
    from info import espn_to_fd
    return espn_to_fd(espn_name)


def teams(season):
    d = get(f"{API}/tur.1/teams?season={season}")
    return [(t["team"]["id"], t["team"]["displayName"]) for t in d["sports"][0]["leagues"][0]["teams"]]


def _score(c):
    s = c.get("score")
    if isinstance(s, dict):
        s = s.get("displayValue", s.get("value"))
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


_SCHED = {}


def schedule(tid, q):
    if (tid, q) not in _SCHED:
        _SCHED[tid, q] = get(f"{API}/all/teams/{tid}/schedule?{q}").get("events", [])
    return _SCHED[tid, q]


def league_events(tid, season):
    """Completed Süper Lig matches of one team in the season: {event_id: date}."""
    return {e["id"]: e["date"] for e in schedule(tid, f"season={season}")
            if (e.get("league") or {}).get("slug") == "tur.1" and e["competitions"][0]["status"]["type"].get("completed")}


def match_stats(eid, utc_date, season):
    """Both teams' box-score stats for one league match."""
    d = get(f"{API}/tur.1/summary?event={eid}")
    teams_ = d["boxscore"]["teams"]
    comp = d["header"]["competitions"][0]["competitors"]
    score = {c["team"]["id"]: _score(c) for c in comp}
    ha = {c["team"]["id"]: c.get("homeAway") for c in comp}
    date = datetime.fromisoformat(utc_date.replace("Z", "+00:00")).astimezone(TZ).strftime("%Y-%m-%d")
    rows = []
    for i, t in enumerate(teams_):
        o = teams_[1 - i]
        st = {x["name"]: x.get("displayValue") for x in t.get("statistics", [])}
        if not st:
            continue
        tid, oid = t["team"]["id"], o["team"]["id"]
        row = {"season": f"{season % 100:02d}{(season + 1) % 100:02d}", "date": date, "event_id": eid,
               "team": fd_name(t["team"]["displayName"]), "opponent": fd_name(o["team"]["displayName"]),
               "venue": "H" if ha.get(tid) == "home" else "A", "gf": score.get(tid), "ga": score.get(oid)}
        for k in MATCH_STATS:
            try:
                row[k] = float(st.get(k))
            except (TypeError, ValueError):
                row[k] = ""
        rows.append(row)
    return rows


def european(tid, tname, season):
    """Every UEFA match of one team in the season: played (season schedule) and upcoming (fixture list)."""
    out = {}
    for q in (f"season={season}", "fixture=true"):
        for e in schedule(tid, q):
            slug = (e.get("league") or {}).get("slug", "")
            if slug not in COMPS:
                continue
            c = e["competitions"][0]
            me = [x for x in c["competitors"] if x["id"] == str(tid)]
            op = [x for x in c["competitors"] if x["id"] != str(tid)]
            if not me or not op:
                continue
            me, op = me[0], op[0]
            utc = datetime.fromisoformat(e["date"].replace("Z", "+00:00")).astimezone(timezone.utc)
            if q == "fixture=true" and utc.year > season + 1:
                continue
            st = c["status"]["type"]
            done = bool(st.get("completed"))
            gf, ga = (_score(me), _score(op)) if done else (None, None)
            res = "" if gf is None else ("W" if gf > ga else "D" if gf == ga else "L")
            # two-legged ties decided on penalties are still recorded as the 90/120-minute score
            out[e["id"]] = {"season": f"{season % 100:02d}{(season + 1) % 100:02d}", "date": utc.astimezone(TZ).strftime("%Y-%m-%d"),
                            "kickoff_utc": utc.strftime("%Y-%m-%dT%H:%MZ"), "team": fd_name(tname), "competition": COMPS[slug],
                            "comp_slug": slug, "stage": (e.get("seasonType") or {}).get("name", ""),
                            "venue": "H" if me.get("homeAway") == "home" else "A", "opponent": op["team"]["displayName"],
                            "gf": gf, "ga": ga, "result": res, "status": "played" if done else st.get("name", "").replace("STATUS_", "").lower(),
                            "event_id": e["id"]}
    # keep only matches inside the season (1 Jun to 31 May)
    lo, hi = f"{season}-06-01", f"{season + 1}-05-31"
    return [r for r in out.values() if lo <= r["date"] <= hi]


def players(tid, tname, season):
    d = get(f"{API}/tur.1/teams/{tid}/roster?season={season}")
    rows = []
    for p in d.get("athletes", []):
        s = {}
        for cat in (p.get("statistics") or {}).get("splits", {}).get("categories", []):
            for x in cat.get("stats", []):
                s[x["name"]] = x.get("value")
        inj = p.get("injuries") or []
        inj_txt = "; ".join(filter(None, (i.get("status") or i.get("type", {}).get("description", "") for i in inj))) if inj else ""
        row = {"season": f"{season % 100:02d}{(season + 1) % 100:02d}", "team": fd_name(tname), "player_id": p["id"],
               "name": p.get("displayName", ""), "position": (p.get("position") or {}).get("abbreviation", ""),
               "jersey": p.get("jersey", ""), "age": p.get("age", ""), "nationality": p.get("citizenship", ""),
               "status": (p.get("status") or {}).get("type", ""), "injury": inj_txt}
        for k, v in STAT.items():
            row[k] = "" if s.get(v) is None else int(s[v])
        rows.append(row)
    return rows


def write(path, cols, rows):
    tmp = path.with_suffix(".part")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def run(season):
    tag = f"{season % 100:02d}{(season + 1) % 100:02d}"
    try:
        tl = teams(season)
    except (RuntimeError, KeyError, IndexError) as e:
        print(f"could not list Süper Lig teams for {season}: {e}"); return False
    euro, squad, failed, events = [], [], [], {}
    for tid, name in tl:
        try:
            euro += european(tid, name, season)
        except (RuntimeError, KeyError) as e:
            failed.append(f"{name} European matches: {e}")
        try:
            events.update(league_events(tid, season))
        except (RuntimeError, KeyError) as e:
            failed.append(f"{name} league schedule: {e}")
        try:
            squad += players(tid, name, season)
        except (RuntimeError, KeyError) as e:
            failed.append(f"{name} squad: {e}")
    euro.sort(key=lambda r: (r["date"], r["team"]))
    squad.sort(key=lambda r: (r["team"], -(r["apps"] or 0), r["name"]))
    if not any("European" in f for f in failed):
        write(CUR_DIR / f"european_{tag}.csv", EURO_COLS, euro)
        print(f"saved european_{tag}.csv: {len(euro)} matches ({sum(r['status'] == 'played' for r in euro)} played) "
              f"for {len({r['team'] for r in euro})} teams")
    else:
        print(f"european_{tag}.csv left unchanged (some downloads failed)")
    if squad:
        write(CUR_DIR / f"players_{tag}.csv", PLAYER_COLS, squad)
        print(f"saved players_{tag}.csv: {len(squad)} players for {len({r['team'] for r in squad})} teams")
    # match stats: keep what we have, download only new matches
    sf = CUR_DIR / f"espn_stats_{tag}.csv"
    have = list(csv.DictReader(open(sf, encoding="utf-8"))) if sf.exists() else []
    done = {r["event_id"] for r in have}
    new = []
    todo = sorted(e for e in events if e not in done)
    for k, eid in enumerate(todo):
        try:
            new += match_stats(eid, events[eid], season)
        except (RuntimeError, KeyError, IndexError) as e:
            failed.append(f"match {eid} stats: {e}")
        if (k + 1) % 25 == 0:
            print(f"  match stats {k + 1}/{len(todo)}", flush=True)
    rows = sorted(have + new, key=lambda r: (r["date"], r["event_id"], r["venue"] != "H"))
    if rows:
        write(sf, STATS_COLS, rows)
        print(f"saved espn_stats_{tag}.csv: {len(rows) // 2} matches ({len(new) // 2} new)")
    for f in failed:
        print("WARNING", f)
    return not failed


GALATASARAY_ID, FENERBAHCE_ID = 432, 436   # always in the league: their league schedules list every team of a season


def league_teams(season):
    """ESPN (id, name) of every Süper Lig team in a past season, read from the opponents in two clubs' league schedules.
    (The teams endpoint ignores its season parameter and always returns the current teams.)"""
    out = {}
    for tid in (GALATASARAY_ID, FENERBAHCE_ID):
        for e in schedule(tid, f"season={season}"):
            if (e.get("league") or {}).get("slug") != "tur.1":
                continue
            for c in e["competitions"][0]["competitors"]:
                out[c["id"]] = c["team"]["displayName"]
    return sorted(out.items())


def european_history(first, last):
    """european_<tag>.csv for every season first..last (start years). Existing files are replaced only on success."""
    ok = True
    for season in range(first, last + 1):
        tag = f"{season % 100:02d}{(season + 1) % 100:02d}"
        try:
            tl = league_teams(season)
        except (RuntimeError, KeyError) as e:
            print(f"{tag}: could not list teams: {e}"); ok = False; continue
        rows, failed = [], []
        for tid, name in tl:
            try:
                rows += [r for r in european(tid, name, season) if r["status"] == "played"]
            except (RuntimeError, KeyError) as e:
                failed.append(f"{name}: {e}")
        if failed:
            print(f"{tag}: left unchanged, {len(failed)} downloads failed ({failed[0]})"); ok = False; continue
        rows.sort(key=lambda r: (r["date"], r["team"]))
        f = CUR_DIR / f"european_{tag}.csv"
        if f.exists() and season >= current_season() - 1:
            print(f"{tag}: kept the existing file (current seasons come from the normal run)"); continue
        write(f, EURO_COLS, rows)
        print(f"{tag}: {len(tl)} teams, {len(rows)} European matches for {len({r['team'] for r in rows})} teams", flush=True)
    return ok


def current_season():
    now = datetime.now(TZ)
    return now.year if now.month >= 7 else now.year - 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser(); ap.add_argument("--season", type=int, nargs="+", default=[current_season()])
    ap.add_argument("--european-history", type=int, nargs=2, metavar=("FIRST", "LAST"))
    a = ap.parse_args()
    ok = european_history(*a.european_history) if a.european_history else all([run(s) for s in a.season])
    sys.exit(0 if ok else 1)
