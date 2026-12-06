"""Load historical (football-data.co.uk) and current-season (TFF) Süper Lig data into one match table."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CUR = ROOT / "data" / "current"

# football-data names -> TFF-style names used in the current-season file
NAME_MAP = {
    "Buyuksehyr": "İstanbul Başakşehir", "Goztep": "Göztepe", "Rizespor": "Çaykur Rizespor",
    "Kasimpasa": "Kasımpaşa SK", "Gaziantep": "Gaziantep FK", "Genclerbirligi": "Gençlerbirliği",
    "Besiktas": "Beşiktaş", "Fenerbahce": "Fenerbahçe", "Eyupspor": "Eyüpspor",
}
BIG4 = {"Galatasaray", "Fenerbahçe", "Beşiktaş", "Trabzonspor"}


def _implied(h, d, a):
    inv = 1 / h + 1 / d + 1 / a
    return (1 / h) / inv, (1 / d) / inv, (1 / a) / inv


def load_history() -> pd.DataFrame:
    frames = []
    for f in sorted(RAW.glob("season-*.csv")):
        s = f.stem.split("-")[1]
        d = pd.read_csv(f, encoding="utf-8-sig")
        d = d.dropna(subset=["HY", "AY", "HR", "AR"])  # 2022-23 has ~29 rows without stats
        out = pd.DataFrame({
            "season": s,
            "date": pd.to_datetime(d["Date"], dayfirst=True),
            "home": d["HomeTeam"].replace(NAME_MAP), "away": d["AwayTeam"].replace(NAME_MAP),
            "hg": d["FTHG"], "ag": d["FTAG"],
            "hy": d["HY"], "ay": d["AY"], "hr": d["HR"], "ar": d["AR"],
            "hf": d.get("HF"), "af": d.get("AF"), "hs": d.get("HS"), "as_": d.get("AS"),
            "referee": np.nan, "source": "football-data",
        })
        # closing 1X2 (market average, fallback Pinnacle/B365) and closing O/U 2.5
        for cols in (["AvgCH", "AvgCD", "AvgCA"], ["PSCH", "PSCD", "PSCA"], ["B365CH", "B365CD", "B365CA"], ["AvgH", "AvgD", "AvgA"]):
            if all(c in d for c in cols):
                ph, pd_, pa = _implied(d[cols[0]], d[cols[1]], d[cols[2]])
                out["p_home"] = ph.values if "p_home" not in out else out["p_home"].fillna(pd.Series(ph.values, index=out.index))
                out["p_draw"] = pd_.values if "p_draw" not in out else out["p_draw"].fillna(pd.Series(pd_.values, index=out.index))
                out["p_away"] = pa.values if "p_away" not in out else out["p_away"].fillna(pd.Series(pa.values, index=out.index))
        for o, u in (("AvgC>2.5", "AvgC<2.5"), ("Avg>2.5", "Avg<2.5"), ("B365>2.5", "B365<2.5")):
            if o in d and u in d:
                p = (1 / d[o]) / (1 / d[o] + 1 / d[u])
                out["p_over25"] = p.values if "p_over25" not in out else out["p_over25"].fillna(pd.Series(p.values, index=out.index))
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def load_current() -> pd.DataFrame:
    d = pd.read_csv(CUR / "season_2627_tff.csv")
    return pd.DataFrame({
        "season": "2627", "date": pd.to_datetime(d["Tarih"]),
        "home": d["Ev Sahibi"], "away": d["Deplasman"], "hg": d["Ev Gol"], "ag": d["Dep Gol"],
        "hy": d["Ev Sarı Kart"], "ay": d["Dep Sarı Kart"], "hr": d["Ev Kırmızı Kart"], "ar": d["Dep Kırmızı Kart"],
        "hf": np.nan, "af": np.nan, "hs": np.nan, "as_": np.nan,
        "referee": d["Hakem"], "source": "TFF",
        "p_home": np.nan, "p_draw": np.nan, "p_away": np.nan, "p_over25": np.nan,
    })


def load_fixtures() -> pd.DataFrame:
    d = pd.read_csv(CUR / "fixtures_next.csv")
    return pd.DataFrame({
        "season": "2627", "date": pd.to_datetime(d["Tarih"]), "home": d["Ev Sahibi"], "away": d["Deplasman"],
        "referee": d["Hakem"].where(d["Hakem"].notna() & (d["Hakem"].astype(str).str.strip() != ""), np.nan),
        "source": "fixture",
    })


def load_all() -> pd.DataFrame:
    m = pd.concat([load_history(), load_current()], ignore_index=True)
    m["tc"] = m[["hy", "ay", "hr", "ar"]].sum(axis=1)          # total cards (yellow + red)
    m["hc"] = m["hy"] + m["hr"]; m["ac"] = m["ay"] + m["ar"]
    return m.sort_values(["date", "home"]).reset_index(drop=True)
