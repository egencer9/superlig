"""Playstyle vectors: one standardised vector per Süper Lig team describing how it plays, plus style clusters,
a 2-D style map (PCA) and each team's most similar sides.

Usage: python engine/playstyle.py [--asof 2026-11-25] [--clusters 0]
  --asof      use only matches before this date (default: everything), so the vectors can serve as leak-free features
  --clusters  number of style groups; 0 picks it by silhouette score (3–6)
Writes engine/output/playstyle.csv and playstyle.json. Information only: the forecast models don't read these files.

Inputs
  football-data (data/fd, via data.py)      shots, shots on target, corners, fouls, cards, goals, half-time goals, xG
  data/current/espn_stats_<tag>.csv         possession, passes, pass accuracy, tackles, clearances, offsides (fetch_info.py)
  data/current/players_<tag>.csv            squad age, foreign share, how much the goals depend on one player

How a team's value is built
  1. Per match, every stat is taken for the team and against it (what its opponent did).
  2. Opponent adjustment: a stat is corrected by how far the opponent's usual value sits from the league average
     (possession against Galatasaray counts for more than possession against a relegation side).
  3. Time-weighted average (half-life HALF_LIFE matches; last season's matches count PRIOR_WEIGHT as much),
     shrunk toward the league average by SHRINK pseudo-matches.
  4. Each feature is z-scored across this season's 18 teams. That is the full vector (z_<feature> columns).
  5. Strong teams shoot more, keep the ball more and concede less, whatever their style. So each feature also gets
     a strength-neutral version (s_<feature>): the part explained by the team's goal difference per match is
     regressed out. Clusters, the style map and similar teams use this style vector; `strength` is kept beside it.
"""
import argparse, json
import numpy as np
import pandas as pd
from data import load_matches, DISPLAY, ROOT
from info import load_players, CUR

OUT = ROOT / "engine" / "output"; OUT.mkdir(parents=True, exist_ok=True)
CUR_DIR = ROOT / "data" / "current"
HALF_LIFE = 12          # matches
PRIOR_WEIGHT = 0.5      # weight of previous-season matches relative to this season's
SHRINK = 3              # pseudo-matches of league average
PREV = f"{int(CUR[:2]) - 1:02d}{int(CUR[2:]) - 1:02d}"

# feature -> (description, group). Higher z = more of the thing described.
FEATURES = {
    "possession":       ("ball possession %", "ball"),
    "passes":           ("passes per match", "ball"),
    "pass_acc":         ("pass accuracy", "ball"),
    "pass_tempo":       ("passes per 1% possession (quick circulation)", "ball"),
    "directness":       ("shots per 100 passes (direct play)", "attack"),
    "shots_for":        ("shots per match", "attack"),
    "sot_ratio":        ("share of shots on target", "attack"),
    "xg_per_shot":      ("xG per shot (chance quality)", "attack"),
    "corners_for":      ("corners won per match", "attack"),
    "offsides":         ("offsides per match (runs in behind)", "attack"),
    "goals_for":        ("goals per match", "attack"),
    "first_half_share": ("share of goals scored before half-time", "attack"),
    "shots_against":    ("shots conceded per match", "defence"),
    "corners_against":  ("corners conceded per match", "defence"),
    "goals_against":    ("goals conceded per match", "defence"),
    "opp_pass_acc":     ("opponent pass accuracy allowed", "defence"),
    "ppda":             ("opponent passes per defensive action (high = less pressing)", "defence"),
    "tackles":          ("tackles per match", "defence"),
    "tackle_success":   ("tackle success rate", "defence"),
    "clearances":       ("clearances per match (deep defending)", "defence"),
    "fouls":            ("fouls committed per match", "discipline"),
    "fouls_drawn":      ("fouls won per match", "discipline"),
    "cards":            ("cards per match", "discipline"),
    "squad_age":        ("appearance-weighted squad age", "squad"),
    "foreign_share":    ("share of appearances by non-Turkish players", "squad"),
    "goal_concentration": ("share of league goals by the top scorer", "squad"),
    "rotation":         ("players used per match played", "squad"),
}


def _espn(tags):
    frames = []
    for t in tags:
        f = CUR_DIR / f"espn_stats_{t}.csv"
        if f.exists():
            frames.append(pd.read_csv(f, dtype={"season": str, "event_id": str}))
    if not frames:
        return pd.DataFrame()
    e = pd.concat(frames, ignore_index=True)
    e["date"] = pd.to_datetime(e.date)
    return e


def per_match(asof=None):
    """One row per team per match: raw 'for' values and the matching 'against' values."""
    m = load_matches()
    m = m[m.season.isin([CUR, PREV])]
    if asof is not None:
        m = m[m.date < asof]
    rows = []
    for r in m.itertuples():
        for side, (t, o) in {"H": (r.home, r.away), "A": (r.away, r.home)}.items():
            h = side == "H"
            g = (r.hg, r.ag) if h else (r.ag, r.hg); hg = (r.hthg, r.htag) if h else (r.htag, r.hthg)
            pick = lambda a, b: (a, b) if h else (b, a)
            s, sa = pick(r.hs, r.as_); st, _ = pick(r.hst, r.ast); c, ca = pick(r.hc, r.ac)
            f, fa = pick(r.hf, r.af); k, _ = pick(r.hcard, r.acard); xg, _ = pick(r.hxg, r.axg)
            rows.append({"season": r.season, "date": r.date, "team": t, "opponent": o, "venue": side,
                         "goals_for": g[0], "goals_against": g[1], "ht_goals": hg[0],
                         "shots_for": s, "shots_against": sa, "sot": st, "xg": xg,
                         "corners_for": c, "corners_against": ca, "fouls": f, "fouls_drawn": fa, "cards": k})
    fd = pd.DataFrame(rows)
    e = _espn([CUR, PREV])
    if len(e):
        if asof is not None:
            e = e[e.date < asof]
        opp = e[["event_id", "team", "possessionPct", "totalPasses", "accuratePasses", "totalTackles", "foulsCommitted"]].rename(
            columns={"team": "opponent", "possessionPct": "o_poss", "totalPasses": "o_passes", "accuratePasses": "o_acc",
                     "totalTackles": "o_tackles", "foulsCommitted": "o_fouls"})
        e = e.merge(opp, on=["event_id", "opponent"], how="left")
        es = pd.DataFrame({"team": e.team, "opponent": e.opponent, "date": e.date,
                           "possession": e.possessionPct, "passes": e.totalPasses, "acc_passes": e.accuratePasses,
                           "o_passes": e.o_passes, "o_acc": e.o_acc, "tackles": e.totalTackles,
                           "eff_tackles": e.effectiveTackles, "clearances": e.totalClearance, "offsides": e.offsides,
                           "def_actions": e.totalTackles + e.foulsCommitted, "espn_shots": e.totalShots})
        # ESPN and football-data can disagree on the date by a day; join on team, opponent and date within ±1 day
        fd["key"] = fd.team + "|" + fd.opponent; es["key"] = es.team + "|" + es.opponent
        fd = pd.merge_asof(fd.sort_values("date"), es.drop(columns=["team", "opponent"]).sort_values("date"),
                           on="date", by="key", tolerance=pd.Timedelta(days=1), direction="nearest").drop(columns="key")
    return fd


def _wavg(x, w):
    ok = x.notna() & (w > 0)
    return (x[ok] * w[ok]).sum(), w[ok].sum()


# base per-match stats that get the opponent adjustment: stat -> stat the opponent "allows" (its against-counterpart)
PAIRS = {"goals_for": "goals_against", "shots_for": "shots_against", "corners_for": "corners_against",
         "fouls": "fouls_drawn", "possession": "possession_against", "passes": "o_passes"}


def team_table(pm):
    teams = sorted(pm[pm.season == CUR].team.unique())
    pm = pm.sort_values("date").copy()
    if "possession" in pm:
        pm["possession_against"] = 100 - pm.possession
    # recency weights: n-th most recent match of a team gets 0.5^(n/HALF_LIFE); last season scaled by PRIOR_WEIGHT
    pm["k"] = pm.groupby("team").cumcount(ascending=False)
    pm["w"] = 0.5 ** (pm.k / HALF_LIFE) * np.where(pm.season == CUR, 1.0, PRIOR_WEIGHT)
    avail = [c for c in PAIRS if c in pm]
    lg = {c: pm[c].mean() for c in set(avail) | {PAIRS[c] for c in avail}}
    # unadjusted per-team means of what each team does and allows (used for the opponent adjustment)
    def tmean(col):
        return pm.groupby("team").apply(lambda d: (lambda s, w: s / w if w else np.nan)(*_wavg(d[col], d.w)))
    allows = {c: tmean(PAIRS[c]) for c in avail}; does = {c: tmean(c) for c in avail}
    for c in avail:
        a = PAIRS[c]
        pm[c + "_adj"] = pm[c] - (pm.opponent.map(allows[c]).fillna(lg[a]) - lg[a])
        pm[a + "_adj"] = pm[a] - (pm.opponent.map(does[c]).fillna(lg[c]) - lg[c])

    def val(d, col, base):
        """Weighted mean shrunk toward the league average by SHRINK pseudo-matches."""
        s, w = _wavg(d[col], d.w)
        return (s + SHRINK * base) / (w + SHRINK)

    def ratio(d, num, den, lg_ratio):
        """Ratio of weighted sums, shrunk toward the league ratio by SHRINK average-sized pseudo-matches."""
        ok = d[num].notna() & d[den].notna() & (d[den] > 0)
        sn, sd = (d[num][ok] * d.w[ok]).sum(), (d[den][ok] * d.w[ok]).sum()
        per = sd / d.w[ok].sum() if d.w[ok].sum() > 0 else 1.0
        return (sn + SHRINK * per * lg_ratio) / (sd + SHRINK * per) if sd > 0 else lg_ratio

    def lgr(num, den):
        ok = pm[num].notna() & pm[den].notna() & (pm[den] > 0)
        return pm[num][ok].sum() / pm[den][ok].sum() if ok.any() else np.nan

    has = lambda c: c in pm and pm[c].notna().any()
    rows = []
    for t in teams:
        d = pm[pm.team == t]
        r = {"team": t, "matches": int((d.season == CUR).sum())}
        for c in ("goals_for", "goals_against", "shots_for", "shots_against", "corners_for", "corners_against", "fouls", "fouls_drawn"):
            col = c + "_adj" if c + "_adj" in pm else c
            r[c] = val(d, col, base=pm[col].mean())
        r["cards"] = val(d, "cards", base=pm.cards.mean())
        r["sot_ratio"] = ratio(d, "sot", "shots_for", lgr("sot", "shots_for"))
        r["xg_per_shot"] = ratio(d, "xg", "shots_for", lgr("xg", "shots_for")) if has("xg") else np.nan
        r["first_half_share"] = ratio(d, "ht_goals", "goals_for", lgr("ht_goals", "goals_for"))
        if has("possession"):
            r["possession"] = val(d, "possession_adj", base=50.0)
            r["passes"] = val(d, "passes_adj", base=pm.passes_adj.mean())
            r["pass_acc"] = ratio(d, "acc_passes", "passes", lgr("acc_passes", "passes"))
            r["opp_pass_acc"] = ratio(d, "o_acc", "o_passes", lgr("o_acc", "o_passes"))
            r["pass_tempo"] = ratio(d, "passes", "possession", lgr("passes", "possession"))
            r["directness"] = 100 * ratio(d, "espn_shots", "passes", lgr("espn_shots", "passes"))
            r["ppda"] = ratio(d, "o_passes", "def_actions", lgr("o_passes", "def_actions"))
            r["tackles"] = val(d, "tackles", base=pm.tackles.mean())
            r["tackle_success"] = ratio(d, "eff_tackles", "tackles", lgr("eff_tackles", "tackles"))
            r["clearances"] = val(d, "clearances", base=pm.clearances.mean())
            r["offsides"] = val(d, "offsides", base=pm.offsides.mean())
        rows.append(r)
    tt = pd.DataFrame(rows).set_index("team")
    # squad features from this season's player stats
    pl = load_players()
    if len(pl):
        for t in teams:
            p = pl[(pl.team == t) & (pl.apps.fillna(0) > 0)]
            if not len(p):
                continue
            w = p.apps.astype(float)
            a = pd.to_numeric(p.age, errors="coerce"); ok = a.notna()
            tt.loc[t, "squad_age"] = float((a[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan
            tt.loc[t, "foreign_share"] = float(w[p.nationality.fillna("") != "Türkiye"].sum() / w.sum())
            goals = p.goals.fillna(0)
            tt.loc[t, "goal_concentration"] = float(goals.max() / goals.sum()) if goals.sum() > 0 else np.nan
            if tt.loc[t, "matches"] > 0:
                tt.loc[t, "rotation"] = len(p) / tt.loc[t, "matches"]
    return tt


def vectors(tt):
    feats = [f for f in FEATURES if f in tt and tt[f].notna().sum() >= len(tt) - 2]
    X = tt[feats].astype(float)
    X = X.fillna(X.mean())
    Z = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    return feats, Z


QUALITY = ("goals_for", "goals_against")


def strength_neutral(Z, tt):
    """Remove the part of each feature explained by goal difference per match (z-scored); re-standardise."""
    gd = (tt.goals_for - tt.goals_against).loc[Z.index].astype(float)
    g = ((gd - gd.mean()) / gd.std(ddof=0)).values
    S = {}
    for f in Z.columns:
        if f in QUALITY:
            continue
        b = float(np.dot(Z[f].values, g) / np.dot(g, g))
        r = Z[f].values - b * g
        sd = r.std()
        S[f] = r / sd if sd > 1e-9 else r
    return pd.DataFrame(S, index=Z.index), pd.Series(g, index=Z.index)


def pca(Z, k=3):
    U, S, Vt = np.linalg.svd(Z.values - Z.values.mean(0), full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    return U[:, :k] * S[:k], Vt[:k], var[:k]


def clusters(Z, k=0, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    best = None
    for kk in ([k] if k else range(3, 7)):
        km = KMeans(kk, n_init=50, random_state=seed).fit(Z.values)
        sc = silhouette_score(Z.values, km.labels_)
        if best is None or sc > best[0]:
            best = (sc, kk, km)
    return best


# (word when high, word when low) for descriptions
WORDS = {"possession": ("keeps the ball", "cedes possession"), "passes": ("many passes", "few passes"),
         "pass_acc": ("accurate passing", "loose passing"), "pass_tempo": ("quick circulation", "slow circulation"),
         "directness": ("direct", "patient build-up"), "shots_for": ("shoots a lot", "shoots little"),
         "sot_ratio": ("accurate shooting", "wasteful shooting"), "xg_per_shot": ("good chances", "low-quality shots"),
         "corners_for": ("wins corners", "few corners"), "offsides": ("runs in behind", "few offsides"),
         "first_half_share": ("fast starters", "late scorers"), "shots_against": ("allows shots", "restricts shots"),
         "corners_against": ("concedes corners", "concedes few corners"), "opp_pass_acc": ("lets opponents pass", "disrupts passing"),
         "ppda": ("sits off", "presses high"), "tackles": ("tackles a lot", "tackles little"),
         "tackle_success": ("clean tackling", "loses tackles"), "clearances": ("defends deep", "few clearances"),
         "fouls": ("fouls a lot", "fouls little"), "fouls_drawn": ("draws fouls", "draws few fouls"),
         "cards": ("many cards", "few cards"), "squad_age": ("older squad", "young squad"),
         "foreign_share": ("foreign-heavy", "Turkish core"), "goal_concentration": ("relies on one scorer", "goals spread out"),
         "rotation": ("rotates", "settled XI"), "goals_for": ("scores a lot", "scores little"),
         "goals_against": ("leaky", "tight")}


def describe(vec, feats, n=3):
    """Short words for a centroid or a team: its most extreme style features."""
    s = pd.Series(vec, index=feats)
    s = s.drop([f for f in ("squad_age", "foreign_share", "goal_concentration", "rotation") if f in s])
    top = s.abs().sort_values(ascending=False).index[:n]
    return ", ".join(WORDS[f][0 if s[f] > 0 else 1] for f in top)


def main(asof=None, k=0):
    asof = pd.Timestamp(asof) if asof else None
    pm = per_match(asof)
    tt = team_table(pm)
    feats, Z = vectors(tt)
    Sv, strength = strength_neutral(Z, tt)
    sfeats = list(Sv.columns)
    pcs, load, var = pca(Sv)
    sil, kk, km = clusters(Sv, k)
    zc = Sv.values / np.linalg.norm(Sv.values, axis=1, keepdims=True)
    sim = zc @ zc.T
    out = pd.DataFrame(index=Z.index)
    out["team_display"] = [DISPLAY.get(t, t) for t in Z.index]
    out["matches"] = tt.matches
    out["strength"] = strength.round(3)
    out["cluster"] = km.labels_ + 1
    cdesc = {c + 1: describe(km.cluster_centers_[c], sfeats) for c in range(kk)}
    out["cluster_style"] = out.cluster.map(cdesc)
    out["team_style"] = [describe(Sv.loc[t].values, sfeats) for t in Z.index]
    out["pc1"], out["pc2"], out["pc3"] = pcs[:, 0], pcs[:, 1], pcs[:, 2]
    names = list(Z.index)
    out["similar"] = ["; ".join(f"{DISPLAY.get(names[j], names[j])} ({sim[i, j]:.2f})"
                               for j in np.argsort(-sim[i])[1:3]) for i in range(len(names))]
    out["opposite"] = [DISPLAY.get(names[int(np.argmin(sim[i]))], names[int(np.argmin(sim[i]))]) for i in range(len(names))]
    for f in sfeats:
        out[f"s_{f}"] = Sv[f].round(3)
    for f in feats:
        out[f"z_{f}"] = Z[f].round(3)
    for f in feats:
        out[f] = tt[f].astype(float).round(4)
    out = out.sort_values(["cluster", "pc1"])
    out.index.name = "team"
    out.to_csv(OUT / "playstyle.csv")
    pc_desc = []
    for i in range(3):
        o = np.argsort(load[i])
        pc_desc.append({"component": i + 1, "variance": float(var[i]),
                        "high": [sfeats[j] for j in o[::-1][:4]], "low": [sfeats[j] for j in o[:4]],
                        "loadings": {sfeats[j]: float(load[i, j]) for j in range(len(sfeats))}})
    res = {"asof": str(asof.date()) if asof else "all matches", "season": CUR, "features": feats, "style_features": sfeats,
           "feature_info": {f: {"description": FEATURES[f][0], "group": FEATURES[f][1]} for f in feats},
           "settings": {"half_life_matches": HALF_LIFE, "prior_season_weight": PRIOR_WEIGHT, "shrink_matches": SHRINK},
           "n_clusters": int(kk), "silhouette": float(sil), "clusters": {str(c): d for c, d in cdesc.items()},
           "components": pc_desc,
           "teams": [{"team": t, "team_display": out.loc[t, "team_display"], "cluster": int(out.loc[t, "cluster"]),
                      "strength": float(strength[t]), "style_vector": [float(x) for x in Sv.loc[t].values],
                      "vector": [float(x) for x in Z.loc[t].values], "pc": [float(out.loc[t, f"pc{i}"]) for i in (1, 2, 3)],
                      "similar": out.loc[t, "similar"], "style": out.loc[t, "team_style"]} for t in out.index],
           "similarity": {names[i]: {names[j]: round(float(sim[i, j]), 3) for j in range(len(names))} for i in range(len(names))}}
    (OUT / "playstyle.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    return out, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--asof"); ap.add_argument("--clusters", type=int, default=0)
    a = ap.parse_args()
    out, res = main(a.asof, a.clusters)
    print(f"{len(out)} teams × {len(res['features'])} features; {res['n_clusters']} clusters (silhouette {res['silhouette']:.2f})")
    for c in res["components"]:
        print(f"PC{c['component']} {c['variance']:.0%}: high {', '.join(c['high'])} | low {', '.join(c['low'])}")
    for c, d in res["clusters"].items():
        print(f"cluster {c}: {', '.join(out[out.cluster == int(c)].team_display)}  — {d}")
    print(out[["team_display", "strength", "cluster", "pc1", "pc2", "similar", "team_style"]].round(2).to_string())
