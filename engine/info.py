"""Background info next to the forecasts: European matches and player info for each Süper Lig team.

Reads data/current/european_<tag>.csv and players_<tag>.csv written by fetch_info.py.
Information only: none of it is a model input. Every function works (returns blanks) when the files are missing.
"""
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from data import DISPLAY, TO_FD, ROOT

CUR_DIR = ROOT / "data" / "current"
CUR = "2627"
# ESPN display name -> football-data name, where they differ
ESPN_FD = {"Amed SFK": "Amedspor", "Caykur Rizespor": "Rizespor", "Erzurum BB": "Erzurumspor", "Gaziantep FK": "Gaziantep",
           "Goztepe": "Goztep", "Istanbul Basaksehir": "Buyuksehyr", "Çorum FK": "Corum", "Corum FK": "Corum",
           "Fatih Karagumruk": "Karagumruk", "Adana Demirspor": "Ad. Demirspor", "MKE Ankaragucu": "Ankaragucu"}


def _plain(s):
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace(" ", "")


def espn_to_fd(name):
    if name in ESPN_FD:
        return ESPN_FD[name]
    p = _plain(name)
    for fd, disp in DISPLAY.items():
        if _plain(fd) == p or _plain(disp) == p:
            return fd
    return name


def fd(name):
    """Display (TFF) or football-data name -> football-data name."""
    return TO_FD.get(name, name)


def _read(kind, tag=CUR):
    f = CUR_DIR / f"{kind}_{tag}.csv"
    if not f.exists():
        return pd.DataFrame()
    return pd.read_csv(f, dtype={"season": str, "event_id": str, "player_id": str})


def load_european(tag=CUR):
    e = _read("european", tag)
    if len(e):
        e["date"] = pd.to_datetime(e.date)
    return e


def load_players(tag=CUR):
    return _read("players", tag)


def _md(d):
    return f"{d.day} {d.strftime('%b')}"


def euro_line(r):
    where = "home" if r.venue == "H" else "away"
    if r.status == "played":
        return f"{_md(r.date)} {r.competition}: {r.opponent} ({where}) {r.result} {int(r.gf)}-{int(r.ga)}"
    return f"{_md(r.date)} {r.competition}: {r.opponent} ({where})"


def euro_context(team, date, eu):
    """Last European match before `date` and the next one after it, for one team (football-data name)."""
    out = {"euro_last": "", "euro_days_since": None, "euro_next": "", "euro_days_until": None}
    if not len(eu):
        return out
    t = eu[eu.team == team]
    before, after = t[t.date < date], t[t.date > date]
    if len(before):
        r = before.iloc[-1]; out["euro_last"] = euro_line(r); out["euro_days_since"] = int((date - r.date).days)
    if len(after):
        r = after.iloc[0]; out["euro_next"] = euro_line(r); out["euro_days_until"] = int((r.date - date).days)
    return out


def _top(p, col, fmt, n=1):
    q = p[p[col].fillna(0) > 0].sort_values([col, "apps"], ascending=[False, True]).head(n)
    return ", ".join(fmt(r) for r in q.itertuples())


def player_context(team, pl):
    """Key players for one team (football-data name), from this season's league stats."""
    out = {"top_scorer": "", "top_assist": "", "most_booked": "", "sent_off": "", "injured": "", "squad_size": None, "avg_age": None}
    if not len(pl):
        return out
    p = pl[pl.team == team]
    if not len(p):
        return out
    used = p[p.apps.fillna(0) > 0]
    out["top_scorer"] = _top(p, "goals", lambda r: f"{r.name} ({int(r.goals)})", 2)
    out["top_assist"] = _top(p, "assists", lambda r: f"{r.name} ({int(r.assists)})", 1)
    out["most_booked"] = _top(p, "yellow", lambda r: f"{r.name} ({int(r.yellow)}Y)", 2)
    out["sent_off"] = _top(p, "red", lambda r: f"{r.name} ({int(r.red)}R)", 3)
    inj = p[p.injury.fillna("").astype(str).str.strip() != ""]
    out["injured"] = ", ".join(f"{r.name} ({r.injury})" for r in inj.itertuples())
    out["squad_size"] = int(len(used))
    if len(used) and used.age.notna().any():
        w = used.apps.astype(float); a = used.age.astype(float)
        out["avg_age"] = round(float((a * w).sum() / w.sum()), 1)
    return out


def team_summary(team, eu=None, pl=None):
    eu = load_european() if eu is None else eu
    pl = load_players() if pl is None else pl
    t = eu[eu.team == team] if len(eu) else eu
    played = t[t.status == "played"] if len(t) else t
    return {"team": DISPLAY.get(team, team),
            "euro_comp": ", ".join(sorted(set(t.competition))) if len(t) else "",
            "euro_played": int(len(played)), "euro_w": int((played.result == "W").sum()) if len(played) else 0,
            "euro_d": int((played.result == "D").sum()) if len(played) else 0, "euro_l": int((played.result == "L").sum()) if len(played) else 0,
            **player_context(team, pl)}


def enrich(df):
    """Add European and player columns for both sides to a fixtures frame with home, away (any spelling), date."""
    eu, pl = load_european(), load_players()
    df = df.copy()
    cols = {}
    for side in ("home", "away"):
        rows = []
        for name, date in zip(df[side], pd.to_datetime(df["date"])):
            rows.append({**euro_context(fd(name), date, eu), **player_context(fd(name), pl)})
        for k in rows[0] if rows else []:
            cols[f"{side}_{k}"] = [r[k] for r in rows]
    for k, v in cols.items():
        df[k] = v
    return df


if __name__ == "__main__":
    eu, pl = load_european(), load_players()
    print(f"{len(eu)} European matches, {len(pl)} players")
    teams = sorted(set(pl.team)) if len(pl) else []
    print(pd.DataFrame([team_summary(t, eu, pl) for t in teams]).to_string(index=False))
    from data import load_fixtures
    nx = load_fixtures()
    x = enrich(nx)
    print(x[["home", "away", "home_euro_last", "home_euro_days_since", "away_euro_last", "away_euro_days_since"]].to_string(index=False))
