"""Unified Süper Lig match table from football-data.co.uk (2005/06 onward) + TFF referees.

One row per match, football-data team names. Columns:
  season, date, home, away, hg, ag, hthg, htag, hs, as_, hst, ast, hf, af, hc, ac (corners),
  hy, ay, hr, ar, hcard, acard (yellow+red), hxg, axg (2026/27 only),
  o_h, o_d, o_a (closing 1X2 odds, market average), o_over, o_under (closing O/U 2.5),
  mx_h, mx_d, mx_a, mx_over, mx_under (best available closing odds; often stale quotes, not used for backtests),
  op_h, op_d, op_a, op_over, op_under (market-average odds published before the closing line: where a bet can be placed),
  ps_h, ps_d, ps_a, ps_over, ps_under (Pinnacle closing odds, the sharpest benchmark; to 2025/26), referee
"""
import csv
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FD = ROOT / "data" / "fd"
TFF_CUR = ROOT / "data" / "current" / "season_2627_tff.csv"
TFF_REF = ROOT / "data" / "tff" / "referees_hist.csv"     # optional: scraped past seasons
FIXTURES = ROOT / "data" / "current" / "fixtures_next.csv"
FD_FIXTURES = ROOT / "data" / "current" / "fd_fixtures.csv"   # upcoming matches with odds (fetch.py)

ALIAS = {"Erzurum BB": "Erzurumspor"}
# football-data name -> display (TFF style) name
DISPLAY = {
    "Besiktas": "Beşiktaş", "Fenerbahce": "Fenerbahçe", "Buyuksehyr": "İstanbul Başakşehir", "Goztep": "Göztepe",
    "Rizespor": "Çaykur Rizespor", "Kasimpasa": "Kasımpaşa SK", "Gaziantep": "Gaziantep FK", "Genclerbirligi": "Gençlerbirliği",
    "Eyupspor": "Eyüpspor", "Amedspor": "Amed SK", "Corum": "Çorum FK", "Erzurumspor": "Erzurumspor FK",
    "Ankaragucu": "Ankaragücü", "Karagumruk": "Fatih Karagümrük", "Ad. Demirspor": "Adana Demirspor",
    "Umraniyespor": "Ümraniyespor", "Eskisehirspor": "Eskişehirspor", "Elazigspor": "Elazığspor",
    "Karabukspor": "Karabükspor", "Istanbulspor": "İstanbulspor",
}
TO_FD = {v: k for k, v in DISPLAY.items()}
BIG4 = {"Galatasaray", "Fenerbahce", "Besiktas", "Trabzonspor"}


def _read(f: Path) -> pd.DataFrame:
    """football-data files sometimes have ragged rows; pad/trim to the header."""
    rows = list(csv.reader(f.read_text(encoding="utf-8-sig", errors="replace").splitlines()))
    hdr = rows[0]; n = len(hdr)
    body = [r[:n] + [""] * (n - len(r)) for r in rows[1:] if any(x.strip() for x in r)]
    d = pd.DataFrame(body, columns=hdr).replace("", np.nan)
    return d[d.HomeTeam.notna()]


def _num(d, col):
    return pd.to_numeric(d[col], errors="coerce") if col in d else pd.Series(np.nan, index=d.index)


def _first(d, groups):
    """First available odds group (list of column names) per row."""
    out = pd.DataFrame(np.nan, index=d.index, columns=range(len(groups[0])))
    for g in groups:
        if all(c in d for c in g):
            vals = pd.concat([_num(d, c) for c in g], axis=1); vals.columns = out.columns
            out = out.fillna(vals)
    return out


def load_matches() -> pd.DataFrame:
    frames = []
    for f in sorted(FD.glob("T1_*.csv")):
        s = f.stem.split("_")[1]
        d = _read(f)
        date = pd.to_datetime(d.Date, dayfirst=True, format="mixed", errors="coerce")
        o = _first(d, [["AvgCH", "AvgCD", "AvgCA"], ["PSCH", "PSCD", "PSCA"], ["B365CH", "B365CD", "B365CA"],
                       ["AvgH", "AvgD", "AvgA"], ["BbAvH", "BbAvD", "BbAvA"], ["B365H", "B365D", "B365A"], ["BWH", "BWD", "BWA"]])
        ou = _first(d, [["AvgC>2.5", "AvgC<2.5"], ["PC>2.5", "PC<2.5"], ["Avg>2.5", "Avg<2.5"], ["BbAv>2.5", "BbAv<2.5"], ["B365>2.5", "B365<2.5"]])
        mx = _first(d, [["MaxCH", "MaxCD", "MaxCA"], ["MaxH", "MaxD", "MaxA"], ["BbMxH", "BbMxD", "BbMxA"]])
        mou = _first(d, [["MaxC>2.5", "MaxC<2.5"], ["Max>2.5", "Max<2.5"], ["BbMx>2.5", "BbMx<2.5"]])
        op = _first(d, [["AvgH", "AvgD", "AvgA"], ["BbAvH", "BbAvD", "BbAvA"], ["B365H", "B365D", "B365A"]])
        opou = _first(d, [["Avg>2.5", "Avg<2.5"], ["BbAv>2.5", "BbAv<2.5"], ["B365>2.5", "B365<2.5"]])
        ps = _first(d, [["PSCH", "PSCD", "PSCA"]]); psou = _first(d, [["PC>2.5", "PC<2.5"]])
        x = pd.DataFrame({
            "season": s, "date": date,
            "home": d.HomeTeam.str.strip().replace(ALIAS), "away": d.AwayTeam.str.strip().replace(ALIAS),
            "hg": _num(d, "FTHG"), "ag": _num(d, "FTAG"), "hthg": _num(d, "HTHG"), "htag": _num(d, "HTAG"),
            "hs": _num(d, "HS"), "as_": _num(d, "AS"), "hst": _num(d, "HST"), "ast": _num(d, "AST"),
            "hf": _num(d, "HF"), "af": _num(d, "AF"), "hc": _num(d, "HC"), "ac": _num(d, "AC"),
            "hy": _num(d, "HY"), "ay": _num(d, "AY"), "hr": _num(d, "HR"), "ar": _num(d, "AR"),
            "hxg": _num(d, "HxG"), "axg": _num(d, "AxG"),
            "o_h": o[0], "o_d": o[1], "o_a": o[2], "o_over": ou[0], "o_under": ou[1],
            "mx_h": mx[0], "mx_d": mx[1], "mx_a": mx[2], "mx_over": mou[0], "mx_under": mou[1],
            "op_h": op[0], "op_d": op[1], "op_a": op[2], "op_over": opou[0], "op_under": opou[1],
            "ps_h": ps[0], "ps_d": ps[1], "ps_a": ps[2], "ps_over": psou[0], "ps_under": psou[1],
        })
        frames.append(x)
    m = pd.concat(frames, ignore_index=True).dropna(subset=["date", "hg", "ag"])
    m["hcard"] = m.hy + m.hr; m["acard"] = m.ay + m.ar
    m["referee"] = np.nan
    m = _attach_referees(m)
    m = _attach_espn(m)
    return m.sort_values(["date", "home"]).reset_index(drop=True)


def _attach_referees(m: pd.DataFrame) -> pd.DataFrame:
    refs = []
    if TFF_CUR.exists():
        t = pd.read_csv(TFF_CUR)
        refs.append(pd.DataFrame({"date": pd.to_datetime(t.Tarih), "home": t["Ev Sahibi"].map(lambda n: TO_FD.get(n, n)),
                                  "referee": t.Hakem}))
    if TFF_REF.exists():
        t = pd.read_csv(TFF_REF, parse_dates=["date"])
        refs.append(t[["date", "home", "referee"]])
    if not refs:
        return m
    r = pd.concat(refs).dropna().drop_duplicates(["date", "home"])
    # match on home team and date (±1 day: late kick-offs sometimes cross midnight in one source)
    m = m.drop(columns="referee")
    out = m.merge(r, on=["date", "home"], how="left")
    miss = out.referee.isna()
    if miss.any():
        r2 = r.assign(date=r.date + pd.Timedelta(days=1)); r3 = r.assign(date=r.date - pd.Timedelta(days=1))
        for rr in (r2, r3):
            fill = out[miss].drop(columns="referee").merge(rr, on=["date", "home"], how="left").referee.values
            out.loc[miss, "referee"] = fill
            miss = out.referee.isna()
    return out


ESPN_STATS_GLOB = "espn_stats_*.csv"   # data/current, fetch_info.py: real possession / blocked shots from 2024/25


def _attach_espn(m: pd.DataFrame) -> pd.DataFrame:
    """Possession share (hposs/aposs, 0-100) and blocked shots (hblk/ablk) from ESPN box scores, where available.
    Rows ESPN recorded as all-zero (no data) stay NaN."""
    for c in ("hposs", "aposs", "hblk", "ablk"):
        m[c] = np.nan
    fs = sorted((ROOT / "data" / "current").glob(ESPN_STATS_GLOB))
    if not fs:
        return m
    e = pd.concat([pd.read_csv(f) for f in fs])
    e = e[(e.venue == "H") & (e.possessionPct > 0)]
    o = pd.concat([pd.read_csv(f) for f in fs]); o = o[o.venue == "A"][["event_id", "possessionPct", "blockedShots"]]
    e = e.merge(o, on="event_id", suffixes=("", "_a"))
    r = pd.DataFrame({"date": pd.to_datetime(e.date), "home": e.team, "hposs": e.possessionPct, "aposs": e.possessionPct_a,
                      "hblk": e.blockedShots, "ablk": e.blockedShots_a}).drop_duplicates(["date", "home"])
    m = m.drop(columns=["hposs", "aposs", "hblk", "ablk"])
    out = m.merge(r, on=["date", "home"], how="left")
    miss = out.hposs.isna()
    for shift in (1, -1):   # kick-offs near midnight can be dated a day apart
        rr = r.assign(date=r.date + pd.Timedelta(days=shift))
        fill = out.loc[miss, ["date", "home"]].merge(rr, on=["date", "home"], how="left")
        for c in ("hposs", "aposs", "hblk", "ablk"):
            out.loc[miss, c] = fill[c].values
        miss = out.hposs.isna()
    return out


def load_fixtures() -> pd.DataFrame:
    d = pd.read_csv(FIXTURES)
    ref = d["Hakem"].where(d["Hakem"].notna() & (d["Hakem"].astype(str).str.strip() != ""), np.nan)
    return pd.DataFrame({"season": "2627", "date": pd.to_datetime(d["Tarih"]),
                         "home": d["Ev Sahibi"].map(lambda n: TO_FD.get(n, n)),
                         "away": d["Deplasman"].map(lambda n: TO_FD.get(n, n)), "referee": ref})


EUROPE_GLOB = "european_*.csv"   # data/current, written by fetch_info.py (--european-history for past seasons)


def load_european_dates() -> dict:
    """{football-data team name: sorted array of dates (datetime64[D]) of its UEFA matches}, played and scheduled.

    Used for rest days: a league match three days after a European one is not a full week's rest.
    Empty when no files exist. Coverage before 2009/10 is partial (ESPN lists fewer clubs).
    """
    rows = []
    for f in sorted((ROOT / "data" / "current").glob(EUROPE_GLOB)):
        d = pd.read_csv(f, dtype=str)
        if not len(d):
            continue
        d = d[~d.status.fillna("").str.lower().isin(["postponed", "canceled", "cancelled"])]
        rows.append(pd.DataFrame({"team": d.team.map(lambda n: TO_FD.get(n, n)), "date": pd.to_datetime(d.date)}))
    if not rows:
        return {}
    e = pd.concat(rows).dropna().drop_duplicates()
    return {t: np.sort(g.date.values.astype("datetime64[D]")) for t, g in e.groupby("team")}


TFF_CUP = ROOT / "data" / "tff" / "cup.csv"            # fetch_tff.py: Turkish Cup dates per club
TFF_COACHES = ROOT / "data" / "tff" / "coaches.csv"    # fetch_tff.py: coach of each side in every league match


def load_cup_dates() -> dict:
    """{football-data team name: sorted datetime64[D] array of its Turkish Cup match dates}. Empty if no file.
    Gaps: the group stages from 2024/25 sit on separate TFF pages and are missing; the current season isn't fetched."""
    if not TFF_CUP.exists():
        return {}
    d = pd.read_csv(TFF_CUP, dtype=str)
    e = pd.concat([d[["home_fd", "date"]].rename(columns={"home_fd": "team"}), d[["away_fd", "date"]].rename(columns={"away_fd": "team"})])
    e = e.dropna(); e = e[e.team.str.len() > 0]; e["date"] = pd.to_datetime(e.date)
    return {t: np.sort(g.date.values.astype("datetime64[D]")) for t, g in e.groupby("team")}


def load_coaches() -> dict:
    """{(season, home, away): (home coach, away coach)} for league matches, football-data names. Empty if no file."""
    if not TFF_COACHES.exists():
        return {}
    d = pd.read_csv(TFF_COACHES, dtype=str).fillna("")
    d = d[(d.home_fd != "") & (d.away_fd != "")]
    return {(s, h, a): (hc or None, ac or None) for s, h, a, hc, ac in zip(d.season, d.home_fd, d.away_fd, d.home_coach, d.away_coach)}


CORNER_ODDS = ROOT / "data" / "current" / "corner_odds.csv"   # optional, filled in by hand from a bookmaker


def load_corner_odds() -> pd.DataFrame:
    """Corner odds typed in from a bookmaker (optional). One row per selection:

      date, home, away       match (TFF spelling, as in fixtures_next.csv)
      market                 total | home | away | most | handicap
      line                   corners line (total/home/away, e.g. 9.5) or the home team's handicap (handicap, e.g. -1.5);
                             empty for most
      selection              over | under (total/home/away), home | draw | away (most), home | away (handicap)
      odds                   decimal odds
      bookmaker              free text
    """
    cols = ["date", "home", "away", "market", "line", "selection", "odds", "bookmaker"]
    if not CORNER_ODDS.exists():
        return pd.DataFrame(columns=cols)
    d = pd.read_csv(CORNER_ODDS)
    if not len(d):
        return pd.DataFrame(columns=cols)
    d["date"] = pd.to_datetime(d.date)
    for c in ("home", "away"):
        d[c] = d[c].map(lambda n: TO_FD.get(str(n).strip(), str(n).strip()))
    d["market"] = d.market.str.strip().str.lower(); d["selection"] = d.selection.str.strip().str.lower()
    d["line"] = pd.to_numeric(d.line, errors="coerce"); d["odds"] = pd.to_numeric(d.odds, errors="coerce")
    return d


def load_upcoming_odds() -> pd.DataFrame:
    """Süper Lig rows of football-data's fixtures.csv: the latest pre-match odds for the coming matches.

    Columns: date, home, away, kickoff (Istanbul time), odds_fetched (when fetch.py saved the file, Istanbul time),
    op_* (market average), mx_* (best price), b365_* (Bet365), bfe_* (Betfair exchange).
    Empty frame when the file is missing (fetch.py not run, or no Süper Lig fixtures listed).
    """
    cols = ["date", "home", "away"]
    if not FD_FIXTURES.exists():
        return pd.DataFrame(columns=cols)
    d = _read(FD_FIXTURES)
    d = d[d.Div.astype(str).str.strip() == "T1"]
    if not len(d):
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame({"date": pd.to_datetime(d.Date, dayfirst=True, format="mixed", errors="coerce"),
                        "home": d.HomeTeam.str.strip().replace(ALIAS), "away": d.AwayTeam.str.strip().replace(ALIAS)})
    # football-data kick-off times are UK local time; convert to Istanbul time
    uk = pd.to_datetime(d.Date.astype(str) + " " + d.get("Time", pd.Series("", index=d.index)).astype(str),
                        dayfirst=True, format="mixed", errors="coerce")
    out["kickoff"] = (uk.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT")
                        .dt.tz_convert("Europe/Istanbul").dt.tz_localize(None)).values
    out["odds_fetched"] = pd.Timestamp.fromtimestamp(FD_FIXTURES.stat().st_mtime, tz="Europe/Istanbul").tz_localize(None)
    for pre, (h, dr, a, ov, un) in {"op": ("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"),
                                    "mx": ("MaxH", "MaxD", "MaxA", "Max>2.5", "Max<2.5"),
                                    "b365": ("B365H", "B365D", "B365A", "B365>2.5", "B365<2.5"),
                                    "bfe": ("BFEH", "BFED", "BFEA", "BFE>2.5", "BFE<2.5")}.items():
        for k, c in zip(("h", "d", "a", "over", "under"), (h, dr, a, ov, un)):
            out[f"{pre}_{k}"] = _num(d, c)
    return out.reset_index(drop=True)


if __name__ == "__main__":
    m = load_matches()
    print(len(m), m.season.nunique(), "seasons;", m.hy.notna().sum(), "with cards;", m.referee.notna().sum(), "with referee")
    print(m.groupby("season").agg(n=("hg", "size"), cards=("hy", lambda s: s.notna().mean()), odds=("o_h", lambda s: s.notna().mean()),
                                  ou=("o_over", lambda s: s.notna().mean()), ref=("referee", lambda s: s.notna().mean())).round(2).T.to_string())
    print(load_fixtures())
