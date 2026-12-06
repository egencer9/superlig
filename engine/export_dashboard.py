"""Write engine/output/dashboard/*.json ({rows, meta}) for the Süper Lig Engine dashboard.

Reads engine/output/eval.json and engine_results.json. Percentages are stored as whole-number percents.
Each file's meta carries the code that made its numbers (read from disk, not retyped).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "engine" / "output"; D = OUT / "dashboard"; D.mkdir(parents=True, exist_ok=True)
EV = json.loads((OUT / "eval.json").read_text())
RES = json.loads((OUT / "engine_results.json").read_text())


def code(*names):
    return [{"label": n, "value": (ROOT / "engine" / n).read_text(), "type": "code", "lang": "python"} for n in names]


def pct(x):
    return None if x is None else round(100 * x)


def r2(x, k=2):
    return None if x is None else round(x, k)


def write(name, rows, meta):
    (D / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False, allow_nan=False))


ORDER = ["Pinnacle closing odds", "Bookmaker closing odds", "Opening odds, calibrated", "Bookmaker opening odds", "Ensemble+market blend", "Ensemble (calibrated)",
         "Ensemble", "Deep", "GBM", "GBM+market", "DixonColes", "League average"]
NAMES = {"Ensemble+market blend": "Calibrated ensemble + odds blend", "Deep": "Deep network (GRU)", "GBM": "Gradient boosting",
         "GBM+market": "Gradient boosting + odds", "DixonColes": "Dixon-Coles"}
sb = [r for r in EV["by_model"] if r["season"] == "all"]
sb.sort(key=lambda r: ORDER.index(r["model"]))
write("scoreboard", [{"model": NAMES.get(r["model"], r["model"]),
                      "rps_1x2": r2(r.get("1x2_rps"), 4), "logloss_1x2": r2(r.get("1x2_logloss"), 4),
                      "acc_1x2": pct(r.get("1x2_acc")), "logloss_o25": r2(r.get("o25_logloss"), 4),
                      "dev_cards": r2(r.get("cards_dev"), 4), "dev_corners": r2(r.get("corners_dev"), 4)} for r in sb],
      [{"label": "Test", "value": "Walk-forward: each season 2023/24–2026/27 predicted by models trained only on earlier seasons. 1,136 matches."},
       {"label": "Input", "value": "engine/output/eval.json"},
       *code("evaluate.py", "export_dashboard.py")])

seasons = []
for r in EV["by_model"]:
    if r["season"] != "all" and r["model"] in ("Bookmaker closing odds", "Ensemble") and r.get("1x2_rps") is not None:
        seasons.append({"season": f"20{r['season'][:2]}/{r['season'][2:]}", "model": NAMES.get(r["model"], r["model"]),
                        "rps_1x2": r2(r["1x2_rps"], 4)})
write("rps_by_season", seasons, [{"label": "Input", "value": "engine/output/eval.json"}, *code("evaluate.py", "export_dashboard.py")])

bet = [{"strategy": f"{NAMES.get(b['model'], b['model'])} · {b['market']} · {b['odds']}", "bets": b["bets"],
        "roi": round(100 * b["roi"], 1), "roi_lo": round(100 * b["roi_lo"], 1), "roi_hi": round(100 * b["roi_hi"], 1)}
       for b in EV["betting"]]
write("betting", bet, [{"label": "Rule", "value": "One 1-unit bet per match and market on the outcome with the highest model probability × odds − 1, if above 5%. Placed at opening or closing average odds (best-available odds are not used: they often add up to less than 1). Interval: 95% bootstrap."},
                       {"label": "Input", "value": "engine/output/eval.json"}, *code("evaluate.py", "export_dashboard.py")])

LBL = {"home_win": "Home win", "goals_over_2.5": "Over 2.5 goals", "cards_over_4.5": "Over 4.5 cards"}
cal = [{"market": LBL[k], "bin": i + 1, "predicted": pct(b["pred"]), "actual": pct(b["actual"]), "n": b["n"]}
       for k, v in EV["calibration"].items() for i, b in enumerate(v)]
write("calibration", cal, [{"label": "Model", "value": "Ensemble, out of sample, grouped into ten equal-size bins by predicted probability"},
                           {"label": "Input", "value": "engine/output/eval.json"}, *code("evaluate.py", "export_dashboard.py")])

nx = []
for r in RES["next"]:
    nx.append({"fixture": f"{r['home']} – {r['away']}", "date": r["date"], "home": r["home"], "away": r["away"], "referee": r["referee"],
               "xg_home": r2(r["xg_home"]), "xg_away": r2(r["xg_away"]),
               "p_home": pct(r["p_home"]), "p_draw": pct(r["p_draw"]), "p_away": pct(r["p_away"]),
               "p_over_25": pct(r["p_goals_over_2.5"]), "p_btts": pct(r["p_btts"]), "top3": r["top3"],
               "score_if_home": r["score_if_home"], "score_if_draw": r["score_if_draw"], "score_if_away": r["score_if_away"],
               "top_scores": r["top_scores"], "cards": r2(r["cards_total"], 1), "p_cards_over_45": pct(r["p_cards_over_4.5"]),
               "corners": r2(r["corners_total"], 1), "p_corners_over_95": pct(r["p_corners_over_9.5"])})
write("next_week", nx, [{"label": "Model", "value": "Ensemble of gradient boosting, the deep network and Dixon-Coles (goals); trained on all matches to 23 Nov 2026"},
                        {"label": "Low-score correction", "value": f"rho = {RES['rho']} (fitted on out-of-sample predictions)"},
                        {"label": "Generated", "value": RES["generated"]}, {"label": "Input", "value": "engine/output/engine_results.json"},
                        *code("predict.py", "export_dashboard.py")])

sim = [{"team": s["team"], "points_now": int(s["points_now"]), "exp_points": round(s["exp_points"], 1),
        "p_title": pct(s["p_title"]), "p_top4": pct(s["p_top4"]), "p_bottom3": pct(s["p_bottom3"]),
        "exp_position": round(s["exp_position"], 1)} for s in RES["simulation"]]
write("season_sim", sim, [{"label": "Simulations", "value": f"{RES['sims']:,} seasons over the {RES['remaining']} remaining fixtures"},
                          {"label": "Method", "value": "Ensemble expected goals per fixture, Poisson scores, a random strength shift per team per simulated season (sd 8%). Scores drawn from the same Dixon-Coles distribution used for match prices. Ties broken as in the Süper Lig rules: head-to-head points, head-to-head goal difference and goals among the tied teams, then overall goal difference and goals scored."},
                          {"label": "Generated", "value": RES["generated"]}, {"label": "Input", "value": "engine/output/engine_results.json"},
                          *code("predict.py", "export_dashboard.py")])

tm = [{"team": t["team"], "elo": round(t["elo"]), "attack": r2(t["attack"]), "defence": r2(t["defence"]),
       "shots_for": r2(t["s_f"]), "shots_against": r2(t["s_a"]), "corners_for": r2(t["c_f"]), "cards_for": r2(t["k_f"]),
       "fouls_for": r2(t["f_f"])} for t in RES["teams"]]
write("teams", tm, [{"label": "Columns", "value": "elo: rating points. attack/defence: Dixon-Coles multipliers on goals scored/conceded (1 = average; lower defence is better). Other columns: team's long-run rate relative to the league average (1 = average)."},
                    {"label": "Generated", "value": RES["generated"]}, {"label": "Input", "value": "engine/output/engine_results.json"},
                    *code("predict.py", "export_dashboard.py")])

# ---------- background info and playstyle (written only when their inputs exist; nothing above depends on them) ----------
import math, sys
sys.path.insert(0, str(Path(__file__).resolve().parent))


def clean(v):
    """JSON-safe cell: NaN/None -> None, numpy scalars -> Python."""
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


try:
    import pandas as pd
    from info import load_european, load_players, enrich, team_summary, CUR_DIR
    from data import DISPLAY
    eu, pl = load_european(), load_players()
    info_meta = [{"label": "Source", "value": "ESPN public API (site.api.espn.com), downloaded by engine/fetch_info.py"},
                 {"label": "Use", "value": "Information only. The forecast models don't read it."},
                 {"label": "Input", "value": "data/current/european_2627.csv, data/current/players_2627.csv"},
                 *code("fetch_info.py", "info.py", "export_dashboard.py")]
    if len(eu):
        write("european", [{"date": r.date.strftime("%Y-%m-%d"), "team": DISPLAY.get(r.team, r.team), "competition": r.competition,
                            "stage": clean(r.stage), "venue": r.venue, "opponent": r.opponent,
                            "gf": clean(r.gf), "ga": clean(r.ga), "result": clean(r.result) or None, "status": r.status}
                           for r in eu.itertuples()], info_meta)
    if len(pl):
        keep = ["name", "position", "jersey", "age", "nationality", "status", "injury", "apps", "sub_ins", "goals", "assists",
                "shots", "shots_on_target", "yellow", "red", "fouls_committed", "fouls_suffered", "saves", "goals_conceded"]
        write("players", [{"team": DISPLAY.get(r["team"], r["team"]), **{k: clean(r[k]) for k in keep}}
                          for r in pl.to_dict("records")], info_meta)
        teams = sorted(set(pl.team))
        write("team_info", [{k: clean(v) for k, v in team_summary(t, eu, pl).items()} for t in teams], info_meta)
    if len(eu) or len(pl):
        fx = pd.DataFrame([{"home": r["home"], "away": r["away"], "date": r["date"]} for r in RES["next"]])
        if len(fx):
            ex = enrich(fx)
            cols = [c for c in ex.columns if c.startswith(("home_", "away_"))]
            write("next_week_info", [{"fixture": f"{r['home']} – {r['away']}", "date": r["date"], **{c: clean(r[c]) for c in cols}}
                                     for r in ex.to_dict("records")], info_meta)
except Exception as ex:
    print("info files skipped:", ex)

try:
    PS = json.loads((OUT / "playstyle.json").read_text())
    feats, sfeats = PS["features"], PS["style_features"]
    ps_meta = [{"label": "Method", "value": "Opponent-adjusted, time-weighted per-match stats, shrunk to the league average and z-scored across this season's teams (z_ columns). s_ columns: the same with the part explained by goal difference removed (style net of strength). Clusters (k-means), map (first two principal components) and similar teams use the s_ vector."},
               {"label": "As of", "value": PS["asof"]},
               {"label": "Input", "value": "football-data, data/current/espn_stats_*.csv, data/current/players_2627.csv"},
               *code("playstyle.py", "export_dashboard.py")]
    write("playstyle", [{"team": t["team_display"], "cluster": t["cluster"], "cluster_style": PS["clusters"][str(t["cluster"])],
                         "style": t["style"], "similar": t["similar"], "strength": round(t["strength"], 3),
                         "pc1": round(t["pc"][0], 3), "pc2": round(t["pc"][1], 3),
                         **{f"s_{f}": round(v, 3) for f, v in zip(sfeats, t["style_vector"])},
                         **{f"z_{f}": round(v, 3) for f, v in zip(feats, t["vector"])}} for t in PS["teams"]], ps_meta)
    load = [c["loadings"] for c in PS["components"]]
    write("playstyle_features", [{"feature": f, "description": PS["feature_info"][f]["description"], "group": PS["feature_info"][f]["group"],
                                  "in_style_vector": f in sfeats,
                                  "pc1_loading": r2(load[0].get(f), 3), "pc2_loading": r2(load[1].get(f), 3)} for f in feats], ps_meta)
except FileNotFoundError:
    pass
except Exception as ex:
    print("playstyle files skipped:", ex)
print("wrote", sorted(p.name for p in D.glob("*.json")))

# ---------- local HTML interface (engine/output/interface.html) ----------
try:
    from interface import build_interface
    print("wrote", build_interface())
except Exception as ex:
    print("interface skipped:", ex)
