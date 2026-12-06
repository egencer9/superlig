"""Weekly pipeline: rebuild features, re-validate, fit on all data, price next fixtures.

Usage:  python src/run.py
Inputs: data/raw/season-*.csv (football-data.co.uk), data/current/season_2627_tff.csv, data/current/fixtures_next.csv
Output: output/results.json, output/fixtures_priced.csv, output/team_ratings.csv, output/referees.csv
"""
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from load import load_all, load_fixtures, ROOT, BIG4
from features import build
from models import prep, NBGLM, Baseline, GBM, CORE, EXT, walk_forward, metrics, nb_sf
from goals import GoalsModel

OUT = ROOT / "output"; OUT.mkdir(exist_ok=True)
REF_PSEUDO_CARDS = 20      # shrinkage for referee factor (about 4-5 matches of league-average cards)
SAFETY_LAMBDA, SAFETY_EDGE = 0.5, 0.05
CURRENT = "2627"


def unit_dev(y, l):
    return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / l), 0) - (y - l))


def main():
    m = load_all(); fx = load_fixtures()
    F, FX, st = build(m, fx); F = prep(F); FX = prep(FX.assign(p_home=np.nan, p_away=np.nan))

    # ---------------- 1. walk-forward validation ----------------
    models = {
        "League average (baseline)": lambda: (Baseline(), ["lg_season"]),
        "Negative binomial GLM (core)": lambda: (NBGLM(CORE), CORE),
        "NB GLM + fouls + odds": lambda: (NBGLM(EXT), EXT),
        "Gradient boosting (Poisson)": lambda: (GBM(), ["h_cf", "p_over25"]),
    }
    test = ["2425", "2526", CURRENT]
    ev, P = walk_forward(F, models, test)
    pooled = P.groupby("model").apply(lambda g: pd.Series(metrics(g.y, g.lam, g.alpha.iloc[0]))).reset_index()
    base = P[P.model == "League average (baseline)"]; core = P[P.model == "Negative binomial GLM (core)"]
    d = unit_dev(core.y.values, core.lam.values) - unit_dev(base.loc[core.index].y.values, base.loc[core.index].lam.values)
    rng = np.random.default_rng(1); bs = np.array([rng.choice(d, len(d)).mean() for _ in range(10000)])
    boot = {"deviance_gain_pct": float(-d.mean() / unit_dev(base.y.values, base.lam.values).mean() * 100),
            "p_core_better": float((bs < 0).mean()), "n": int(len(d))}

    # lift & calibration of the core model (pooled out-of-sample)
    c = core.copy(); c["q"] = pd.qcut(c.lam.rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    c["p45"] = nb_sf(4.5, c.lam, c.alpha.iloc[0])
    lift = c.groupby("q").agg(pred=("lam", "mean"), actual=("y", "mean"), p_over45=("p45", "mean"),
                              over45=("y", lambda s: (s > 4.5).mean()), n=("y", "size")).reset_index()

    # ---------------- 2. final fit on everything ----------------
    final = NBGLM(CORE).fit(F)
    ci = final.res.conf_int(); prm = final.res.params
    labels = {"l_h_cf": "Home team's own card rate (per doubling)", "l_h_ca": "Home team provokes cards (per doubling)",
              "l_a_cf": "Away team's own card rate (per doubling)", "l_a_ca": "Away team provokes cards (per doubling)",
              "big4": "Each big-4 club involved", "derby": "Big-4 derby (extra)", "elo_lopsided": "Mismatch (Elo, 0→0.3)",
              "new_team": "Each promoted/new team"}
    coefs = []
    for k in CORE:
        scale = np.log(2) if k.startswith("l_") else (0.3 if k == "elo_lopsided" else 1.0)
        coefs.append({"factor": labels[k], "multiplier": float(np.exp(prm[k] * scale)),
                      "lo": float(np.exp(ci.loc[k, 0] * scale)), "hi": float(np.exp(ci.loc[k, 1] * scale)),
                      "p": float(final.res.pvalues[k])})
    F["lam"] = final.predict(F)

    # ---------------- 3. referees (current season only; football-data has no Turkish referees) ----------------
    cur = F[F.season == CURRENT]
    rf = cur.groupby("referee").agg(matches=("tc", "size"), cards=("tc", "sum"), expected=("lam", "sum"), reds=("hr", "sum"))
    rf["reds"] += cur.groupby("referee")["ar"].sum()
    rf["cards_per_match"] = rf.cards / rf.matches
    rf["factor"] = (rf.cards + REF_PSEUDO_CARDS) / (rf.expected + REF_PSEUDO_CARDS)
    rf = rf.sort_values("factor", ascending=False).reset_index()
    rf.to_csv(OUT / "referees.csv", index=False)

    # ---------------- 4. team ratings (current state) ----------------
    teams = sorted(set(cur.home) | set(cur.away))
    tr = pd.DataFrame([{"team": t, "discipline": st.rate(t, "cf"), "provocation": st.rate(t, "ca"),
                        "elo": st.elo[t], "new": t not in set(F[F.season < CURRENT].home)} for t in teams])
    tr = tr.sort_values("discipline", ascending=False); tr.to_csv(OUT / "team_ratings.csv", index=False)

    # ---------------- 5. price next fixtures ----------------
    FX["lam_model"] = final.predict(FX)
    rmap = dict(zip(rf.referee, rf.factor))
    FX["ref_factor"] = [rmap.get(r, 1.0) if isinstance(r, str) else 1.0 for r in FX.referee]
    FX["lam"] = FX.lam_model * FX.ref_factor
    a = final.alpha; rows = []
    gm = GoalsModel().fit(m, FX.date.min())
    for r in FX.itertuples():
        row = {"date": r.date.strftime("%Y-%m-%d"), "home": r.home, "away": r.away,
               "referee": r.referee if isinstance(r.referee, str) else "TBA",
               "lam_model": r.lam_model, "ref_factor": r.ref_factor, "lam": r.lam}
        for line in (3.5, 4.5, 5.5):
            p = float(nb_sf(line, r.lam, a)); plo = float(nb_sf(line, r.lam - SAFETY_LAMBDA, a)); phi = float(nb_sf(line, r.lam + SAFETY_LAMBDA, a))
            row[f"p_over_{line}"] = p
            row[f"fair_over_{line}"] = 1 / p; row[f"fair_under_{line}"] = 1 / (1 - p)
            row[f"min_over_{line}"] = (1 + SAFETY_EDGE) / plo; row[f"min_under_{line}"] = (1 + SAFETY_EDGE) / (1 - phi)
        row.update(gm.price(r.home, r.away))
        rows.append(row)
    priced = pd.DataFrame(rows); priced.to_csv(OUT / "fixtures_priced.csv", index=False)

    # ---------------- 6. descriptive context ----------------
    H = F[F.season < CURRENT].copy()
    H["round"] = pd.cut(H.phase * 34, [-1, 6, 12, 24, 30, 40], labels=["1–6", "7–12", "13–24", "25–30", "31–34"])
    by_round = H.groupby("round").tc.agg(["mean", "size"]).reset_index().rename(columns={"mean": "cards", "size": "n"})
    by_round["round"] = by_round["round"].astype(str)
    seasons = F.groupby("season").agg(cards=("tc", "mean"), n=("tc", "size"), yellow=("hy", "mean")).reset_index()
    seasons["yellow"] = F.groupby("season").apply(lambda g: (g.hy + g.ay).mean()).values
    seasons["red"] = F.groupby("season").apply(lambda g: (g.hr + g.ar).mean()).values
    derby = {"derby": float(H[H.derby == 1].tc.mean()), "n_derby": int((H.derby == 1).sum()),
             "one_big4": float(H[(H.big4 == 1)].tc.mean()), "none": float(H[H.big4 == 0].tc.mean())}
    dist = H.tc.value_counts().sort_index()
    ha = {"home": float(H.hc.mean()), "away": float(H.ac.mean())}

    res = {
        "generated": pd.Timestamp.now(tz="Europe/Istanbul").strftime("%Y-%m-%d %H:%M"),
        "n_matches": int(len(F)), "n_history": int(len(H)), "n_current": int(len(cur)),
        "alpha": a, "seasons": seasons.to_dict("records"), "by_round": by_round.to_dict("records"),
        "derby": derby, "home_away": ha, "dist": {int(k): int(v) for k, v in dist.items()},
        "eval": ev.to_dict("records"), "pooled": pooled.to_dict("records"), "boot": boot,
        "lift": lift.astype({"q": int}).to_dict("records"), "coefs": coefs,
        "referees": rf.to_dict("records"), "teams": tr.to_dict("records"), "fixtures": priced.to_dict("records"),
    }
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(f"OK — {len(F)} matches, core model deviance gain {boot['deviance_gain_pct']:.1f}% (P better={boot['p_core_better']:.2f})")
    from build_dashboard import build as build_dash; build_dash()
    return res


if __name__ == "__main__":
    main()
