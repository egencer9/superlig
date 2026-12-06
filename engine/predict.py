"""Fit every model on all data, price next week's fixtures in all markets, simulate the rest of the season.

Usage: python engine/predict.py [--sims 20000] [--seeds 5]
Writes engine/output/: predictions_next.csv, simulation.csv, team_ratings.csv, engine_results.json

Probabilities for next week are calibrated (temperatures fitted on evaluate.py's out-of-sample
predictions) and compared with the latest odds in data/current/fd_fixtures.csv (fetch.py). Suggested stakes are
quarter Kelly, and stay at 0 unless evaluate.py's betting gate is open for that market.
"""
import argparse, json, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from data import load_matches, load_fixtures, load_upcoming_odds, load_corner_odds, CORNER_ODDS, ROOT, DISPLAY, BIG4
from features import build
from models import GBM, DeepNet, DixonColes, corner_frame, TARGETS
from markets import (goal_markets, nb_sf, fit_rho, devig_shin, kelly, cap_stakes, corner_joint, calibrated_matrix,
                     matrix_markets, corner_markets, fit_corner_dispersion, fit_nb_alpha, TOTAL_LINES, TEAM_LINES, HANDICAPS)

OUT = ROOT / "engine" / "output"; OUT.mkdir(parents=True, exist_ok=True)
SEASON_FIX = ROOT / "data" / "current" / "season_2627_fixtures.csv"
CUR = "2627"
MAXS = 7
RHO_DEFAULT = -0.06
NO_TEMP = {"1x2": 1.0, "goals_k": 1.0, "goals_mu": 2.6}
CARD_ALPHA_DEFAULT = 0.07
EDGE = 0.05          # same threshold as the evaluate.py backtest
MAX_PLAUSIBLE_EV = 0.15   # above this the model most likely lacks information the market has (team news): flagged
GOAL_LINES = (0.5, 1.5, 2.5, 3.5, 4.5)
MATCH_CAP, DAY_CAP = 0.05, 0.10   # most bankroll staked on one match (all its markets) and on one day
SHOCK_SD = 0.08   # season simulation: sd of each team's attack and defence shift (log scale)


def fitted_calibration():
    """Low-score correction rho and temperatures, fitted on the ensemble's out-of-sample predictions from evaluate.py.

    Defaults (rho -0.06, no temperature) if evaluate.py has not been run yet.
    """
    f = OUT / "eval_predictions.csv"
    if not f.exists():
        return RHO_DEFAULT, dict(NO_TEMP)
    q = pd.read_csv(f, index_col=0)
    q = q[q.model == "Ensemble"].dropna(subset=["lam_hg", "lam_ag", "hg", "ag"])
    rho = fit_rho(q.lam_hg, q.lam_ag, q.hg, q.ag)[0]
    from evaluate import fit_temps
    return rho, fit_temps(q, rho)


def fitted_card_dispersion():
    """NB dispersion of total cards, fitted on the ensemble's out-of-sample forecasts in eval_predictions.csv."""
    f = OUT / "eval_predictions.csv"
    if not f.exists():
        return CARD_ALPHA_DEFAULT
    q = pd.read_csv(f, index_col=0)
    q = q[q.model == "Ensemble"].dropna(subset=["lam_hcard", "lam_acard", "hcard", "acard"])
    return fit_nb_alpha(q.hcard + q.acard, q.lam_hcard + q.lam_acard) if len(q) > 300 else CARD_ALPHA_DEFAULT


CORNER_DEFAULT = (0.013, 15.0)   # joint corner model dispersion if evaluate.py hasn't been run
CORNER_LOG = OUT.parent.parent / "data" / "current" / "corner_odds_log.csv"


def fitted_corner_dispersion():
    """alpha_total and conc of the joint corner model, fitted on evaluate.py's out-of-sample ensemble forecasts."""
    f = OUT / "eval_predictions.csv"
    if not f.exists():
        return CORNER_DEFAULT
    q = pd.read_csv(f, index_col=0)
    q = q[q.model == "Ensemble"].dropna(subset=["lam_hc", "lam_ac", "hc", "ac"])
    return fit_corner_dispersion(q.lam_hc, q.lam_ac, q.hc, q.ac) if len(q) > 300 else CORNER_DEFAULT


def corner_values(rows, corner_odds, generated):
    """Model probability and EV for every corner price typed into corner_odds.csv; logged for a future backtest.

    There is no history of corner odds yet, so nothing is staked: the log builds the history the gate needs.
    """
    out = []
    by = {(r["home_fd"], r["away_fd"]): r for r in rows}
    for o in corner_odds.to_dict("records"):
        r = by.get((o["home"], o["away"]))
        if r is None or not (o["odds"] > 1):
            continue
        mk, sel, line = o["market"], o["selection"], o["line"]
        if mk == "total":   p = r.get(f"p_corners_over_{line}")
        elif mk in ("home", "away"): p = r.get(f"p_{mk}_corners_over_{line}")
        elif mk == "most":  p = r.get(f"p_most_corners_{sel}")
        elif mk == "handicap":
            p = r.get(f"p_corner_hcap_home_{line:+}")
            if p is not None and sel == "away": p = 1 - p
        else: p = None
        if p is not None and sel == "under": p = 1 - p
        if p is None:
            out.append({**o, "date": str(o["date"].date()), "model_p": None, "ev": None, "note": "line not modelled"}); continue
        ev = p * o["odds"] - 1
        out.append({**o, "date": str(o["date"].date()), "home": DISPLAY.get(o["home"], o["home"]), "away": DISPLAY.get(o["away"], o["away"]),
                    "model_p": p, "fair_odds": 1 / p, "ev": ev,
                    "note": "implausible edge" if ev > MAX_PLAUSIBLE_EV else ("value" if ev > EDGE else ""),
                    "stake": 0.0, "generated": generated})
    if out:   # append to the log (latest entry per match/market/line/selection/bookmaker wins)
        new = pd.DataFrame(out)
        log = pd.concat([pd.read_csv(CORNER_LOG), new]) if CORNER_LOG.exists() else new
        log = log.drop_duplicates(["date", "home", "away", "market", "line", "selection", "bookmaker"], keep="last")
        log.to_csv(CORNER_LOG, index=False)
    return out


def betting_gate():
    """Per-market gate from eval.json: live stakes are allowed only where the backtest showed positive CLV and ROI."""
    f = OUT / "eval.json"
    if not f.exists():
        return {}
    return json.loads(f.read_text()).get("betting_gate", {})


def market_view(row, odds, gate, T_mkt, now):
    """Model vs market for one fixture: Shin fair probabilities, calibrated-market probabilities, EV at average and
    best price, value flags and quarter-Kelly stake (0 while the betting gate is closed or the match has started)."""
    out = {}
    if odds is None:
        return out
    ko = odds.get("kickoff")
    out["kickoff"] = ko.strftime("%Y-%m-%d %H:%M") if pd.notna(ko) else None
    out["odds_fetched"] = odds["odds_fetched"].strftime("%Y-%m-%d %H:%M")
    started = pd.notna(ko) and ko <= now
    out["started"] = bool(started)
    from evaluate import calibrated_market
    c1, co = calibrated_market(pd.DataFrame([odds]), T_mkt)
    out.update(mktcal_p_home=c1[0, 0], mktcal_p_draw=c1[0, 1], mktcal_p_away=c1[0, 2], mktcal_p_over25=co[0],
               mktcal_p_under25=1 - co[0])
    for mkt, outs, pm, cols in (("1X2", ("home", "draw", "away"), [row["p_home"], row["p_draw"], row["p_away"]], ("h", "d", "a")),
                                ("Over/Under 2.5", ("over25", "under25"), [row["p_goals_over_2.5"], 1 - row["p_goals_over_2.5"]], ("over", "under"))):
        avg = np.array([odds.get(f"op_{c}", np.nan) for c in cols], float)
        best = np.array([odds.get(f"mx_{c}", np.nan) for c in cols], float)
        fair = devig_shin([avg])[0]
        ev = np.array(pm) * avg - 1
        open_ = gate.get(mkt, {}).get("enabled", False)
        for j, o in enumerate(outs):
            out[f"odds_{o}"] = avg[j]; out[f"best_odds_{o}"] = best[j]; out[f"mkt_p_{o}"] = fair[j]
            out[f"ev_{o}"] = ev[j]; out[f"ev_best_{o}"] = pm[j] * best[j] - 1
        out[f"overround_{'1x2' if mkt == '1X2' else 'ou25'}"] = float(np.nansum(1 / avg)) if np.isfinite(avg).all() else np.nan
        k = int(np.nanargmax(np.where(np.isnan(ev), -np.inf, ev))) if np.isfinite(ev).any() else None
        key = "1x2" if mkt == "1X2" else "ou25"
        pick = k is not None and ev[k] > EDGE and not started
        out[f"pick_{key}"] = outs[k] if pick else ""
        out[f"flag_{key}"] = ("started" if started and k is not None and ev[k] > EDGE else
                              "implausible edge" if pick and ev[k] > MAX_PLAUSIBLE_EV else "")
        out[f"gate_{key}"] = "open" if open_ else "closed"
        out[f"stake_{key}"] = float(kelly(pm[k], avg[k])) if (pick and open_ and ev[k] <= MAX_PLAUSIBLE_EV) else 0.0
    return out


def dc_scores(LH, LA, rho, rng):
    """Scores drawn from the Dixon-Coles distribution (the one used to price matches), by rejection sampling:
    independent Poisson draws are accepted with probability tau(x, y) / max tau."""
    tau = lambda x, y, lh, la: np.select([(x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)],
                                         [1 - lh * la * rho, 1 + lh * rho, 1 + la * rho, 1 - rho], 1.0)
    tmax = np.maximum.reduce([np.ones_like(LH), 1 - LH * LA * rho, 1 + LH * rho, 1 + LA * rho, np.full_like(LH, 1 - rho)])
    GH = np.zeros(LH.shape, int); GA = np.zeros(LH.shape, int); todo = np.ones(LH.shape, bool)
    while todo.any():
        lh, la = LH[todo], LA[todo]
        x, y = rng.poisson(lh), rng.poisson(la)
        ok = rng.random(len(x)) < np.clip(tau(x, y, lh, la), 0, None) / tmax[todo]
        idx = np.flatnonzero(todo)[ok]
        GH.flat[idx] = x[ok]; GA.flat[idx] = y[ok]; todo.flat[idx] = False
    return GH, GA


def rank_table(pts, gd, gf, hp, hg, rng):
    """Final order (best first) per simulated season, (nb, nT) team indices.

    Süper Lig tie-breaks: points, then among the tied teams head-to-head points, head-to-head goal difference and
    head-to-head goals, then overall goal difference and goals scored; a random draw for anything still level."""
    tie = (pts[:, :, None] == pts[:, None, :])
    h2h_pts = (tie * hp).sum(2)
    h2h_gd = (tie * (hg - hg.transpose(0, 2, 1))).sum(2)
    h2h_gf = (tie * hg).sum(2)
    keys = (rng.random(pts.shape), -gf, -gd, -h2h_gf, -h2h_gd, -h2h_pts, -pts)   # lexsort: last key is primary
    return np.lexsort(keys, axis=-1)


def disp(t):
    return DISPLAY.get(t, t)


def main(sims=20000, seeds=5):
    t0 = time.time()
    RHO, TEMP = fitted_calibration(); print(f"low-score correction rho = {RHO}; temperatures {TEMP}", flush=True)
    gate = betting_gate()
    from evaluate import market_temps
    m = load_matches(); nxt = load_fixtures()
    allfx = pd.read_csv(SEASON_FIX, parse_dates=["date"])
    played_keys = set(zip(m[m.season == CUR].home, m[m.season == CUR].away))
    rem = allfx[[(h, a) not in played_keys for h, a in zip(allfx.home, allfx.away)]].copy()
    rem["season"] = CUR; rem["referee"] = np.nan
    # next-week fixtures carry their referee (if appointed); merge so they appear once
    rem = rem.merge(nxt[["home", "away", "referee"]].rename(columns={"referee": "ref_next"}), on=["home", "away"], how="left")
    rem["referee"] = rem.ref_next; rem = rem.drop(columns="ref_next").reset_index(drop=True)
    F, S, FX, SX, st = build(m, rem)
    is_next = rem.merge(nxt[["home", "away"]].assign(nx=1), on=["home", "away"], how="left").nx.eq(1).values
    # rest days: real values for next week's matches (as in training); later fixtures get a typical week, since
    # their true rest depends on matches not yet played
    FX.loc[~is_next, "rest_h"] = 7; FX.loc[~is_next, "rest_a"] = 7
    tr = (m.season != "0506").values
    Ftr, Mtr = F[tr], m[tr]
    Str = {k: v[tr] for k, v in S.items()}
    print(f"features {time.time() - t0:.0f}s; training on {tr.sum()} matches", flush=True)

    gbm = GBM().fit(Ftr, Mtr); pg = gbm.predict(FX)
    nn = DeepNet(seeds=seeds).fit(Ftr, Str, Mtr); pn = nn.predict(FX, SX, rem.home, rem.away, rem.referee)
    dc = DixonColes().fit(m, rem.date.min())
    pd_ = pd.DataFrame([dc.rates(h, a) for h, a in zip(rem.home, rem.away)], columns=["hg", "ag"], index=rem.index)
    ens = (pg + pn) / 2
    ens[["hg", "ag"]] = (pg[["hg", "ag"]] + pn[["hg", "ag"]] + pd_) / 3
    # corners: deep network + corner ratings (team corner attack/defence), as tested in evaluate.py
    cdc = DixonColes().fit(corner_frame(m), rem.date.min())
    pc_ = pd.DataFrame([cdc.rates(h, a) for h, a in zip(rem.home, rem.away)], columns=["hc", "ac"], index=rem.index)
    ens[["hc", "ac"]] = (pn[["hc", "ac"]] + pc_) / 2
    C_ALPHA, C_CONC = fitted_corner_dispersion()
    if C_ALPHA * C_CONC >= 1:   # Cov(home, away) = pi(1-pi) mu^2 (conc*alpha - 1)/(conc + 1): negative only below 1
        print(f"WARNING: corner conc*alpha_total = {C_ALPHA * C_CONC:.2f} >= 1, home and away corners are no longer "
              "negatively correlated", flush=True)
    print(f"models {time.time() - t0:.0f}s", flush=True)

    a_cards = fitted_card_dispersion()   # same out-of-sample fit as the evaluate.py test

    # ---------- next week: every market ----------
    up = load_upcoming_odds()
    T_mkt = market_temps(m, "9999")   # all seasons from MKT_CAL_FROM, current one included
    now = pd.Timestamp.now(tz="Europe/Istanbul").tz_localize(None)
    upk = {(r["home"], r["away"]): r for r in up.to_dict("records")}
    rows = []
    for i in np.where(is_next)[0]:
        r = rem.iloc[i]; e = ens.iloc[i]
        raw = {k: v for k, v in goal_markets(e.hg, e.ag, RHO).items() if k in ("p_home", "p_draw", "p_away")}
        # calibration (evaluate.py found the raw probabilities too cautious): one calibrated score matrix (stretched
        # expected total, 1X2 temperature) gives 1X2, BTTS, every goal line and the scores, so they agree
        M = calibrated_matrix(e.hg, e.ag, RHO, TEMP)
        g = {k: (float(v) if k != "likely_score" else v) for k, v in matrix_markets(M).items()}
        top = sorted(((M[a, b], f"{a}-{b}") for a in range(6) for b in range(6)), reverse=True)[:5]
        cells = [(M[a, b], a, b) for a in range(MAXS) for b in range(MAXS)]
        best = lambda cond: max((c for c in cells if cond(c[1], c[2])), key=lambda c: c[0])
        bh, bd, ba = best(lambda a, b: a > b), best(lambda a, b: a == b), best(lambda a, b: a < b)
        tc, tk = e.hcard + e.acard, e.hc + e.ac
        row = {"date": r.date.strftime("%Y-%m-%d"), "home": disp(r.home), "away": disp(r.away),
               "referee": r.referee if isinstance(r.referee, str) else "TBA",
               "xg_home": e.hg, "xg_away": e.ag, "xg_home_gbm": pg.iloc[i].hg, "xg_home_deep": pn.iloc[i].hg, "xg_home_dc": pd_.iloc[i].hg,
               "xg_away_gbm": pg.iloc[i].ag, "xg_away_deep": pn.iloc[i].ag, "xg_away_dc": pd_.iloc[i].ag,
               **{k: v for k, v in g.items()}, "p_1x": g["p_home"] + g["p_draw"], "p_x2": g["p_draw"] + g["p_away"],
               "top_scores": "; ".join(f"{s} {p:.0%}" for p, s in top),
               "top3": " · ".join(f"{s} {p:.0%}" for p, s in top[:3]),
               "score_if_home": f"{bh[1]}-{bh[2]}", "score_if_draw": f"{bd[1]}-{bd[2]}", "score_if_away": f"{ba[1]}-{ba[2]}",
               "cards_home": e.hcard, "cards_away": e.acard, "cards_total": tc,
               "corners_home": e.hc, "corners_away": e.ac, "corners_total": tk,
               "elo_home": FX.iloc[i].elo_h, "elo_away": FX.iloc[i].elo_a,
               "rest_home": FX.iloc[i].rest_h, "rest_away": FX.iloc[i].rest_a,
               **{f"{k}_raw": v for k, v in raw.items()}}
        for line in (2.5, 3.5, 4.5, 5.5, 6.5, 7.5):
            row[f"p_cards_over_{line}"] = float(nb_sf(line, tc, a_cards))
        # every corner market from the joint home/away model (replaces independent counts)
        cm = corner_markets(corner_joint([e.hc], [e.ac], C_ALPHA, C_CONC))
        row.update({k: float(v[0]) for k, v in cm.items()}); row["home_fd"], row["away_fd"] = r.home, r.away
        for line in (0.5, 1.5, 2.5):
            row[f"p_home_cards_over_{line}"] = float(nb_sf(line, e.hcard, a_cards))
            row[f"p_away_cards_over_{line}"] = float(nb_sf(line, e.acard, a_cards))
        row.update(market_view(row, upk.get((r.home, r.away)), gate, T_mkt, now))
        rows.append(row)
    # combined risk: correlated bets on one match (1X2 and over/under) and all bets of a day share a cap
    keys = [(j, k) for j, r in enumerate(rows) for k in ("stake_1x2", "stake_ou25") if r.get(k, 0) > 0]
    if keys:
        capped = cap_stakes([rows[j][k] for j, k in keys], [j for j, _ in keys], [rows[j]["date"] for j, _ in keys],
                            MATCH_CAP, DAY_CAP)
        for (j, k), v in zip(keys, capped): rows[j][k] = float(v)
    corner_vals = corner_values(rows, load_corner_odds(), pd.Timestamp.now(tz="Europe/Istanbul").strftime("%Y-%m-%d %H:%M"))
    rows = [{k: v for k, v in r.items() if k not in ("home_fd", "away_fd")} for r in rows]
    nextdf = pd.DataFrame(rows)
    # background info (European matches, key players) from fetch_info.py: extra columns only, never a model input
    try:
        from info import enrich
        nextdf = enrich(nextdf)
    except Exception as ex:  # missing or malformed info files must not stop the forecast
        print(f"info columns skipped: {ex}", flush=True)
    nextdf.to_csv(OUT / "predictions_next.csv", index=False)

    # ---------- season simulation ----------
    cur = m[m.season == CUR]
    teams = sorted(set(cur.home) | set(cur.away)); ti = {t: k for k, t in enumerate(teams)}
    nT = len(teams)
    pts0 = np.zeros(nT); gd0 = np.zeros(nT); gf0 = np.zeros(nT)
    hp0 = np.zeros((nT, nT)); hg0 = np.zeros((nT, nT))   # head to head: points / goals team i took from team j
    for r in cur.itertuples():
        h, a = ti[r.home], ti[r.away]
        gf0[h] += r.hg; gf0[a] += r.ag; gd0[h] += r.hg - r.ag; gd0[a] += r.ag - r.hg
        hg0[h, a] += r.hg; hg0[a, h] += r.ag
        if r.hg > r.ag: pts0[h] += 3; hp0[h, a] += 3
        elif r.hg == r.ag: pts0[h] += 1; pts0[a] += 1; hp0[h, a] += 1; hp0[a, h] += 1
        else: pts0[a] += 3; hp0[a, h] += 3
    rng = np.random.default_rng(42)
    H = np.array([ti[t] for t in rem.home]); A = np.array([ti[t] for t in rem.away])
    lh, la = ens.hg.values, ens.ag.values
    nM = len(rem)
    pos_count = np.zeros((nT, nT)); exp_pts = np.zeros(nT)
    B = 2000
    for b0 in range(0, sims, B):
        nb = min(B, sims - b0)
        # team-strength uncertainty: each simulated season draws its own attack/defence shift per team
        # mean -sd^2/2 per shock: each rate gets two shocks, so E[exp(att + dfn)] = 1 and expected goals are unbiased
        att = rng.normal(-SHOCK_SD ** 2 / 2, SHOCK_SD, (nb, nT)); dfn = rng.normal(-SHOCK_SD ** 2 / 2, SHOCK_SD, (nb, nT))
        LH = lh[None] * np.exp(att[:, H] + dfn[:, A]); LA = la[None] * np.exp(att[:, A] + dfn[:, H])
        GH, GA = dc_scores(LH, LA, RHO, rng)
        pts = np.tile(pts0, (nb, 1)); gd = np.tile(gd0, (nb, 1)); gf = np.tile(gf0, (nb, 1))
        hp = np.tile(hp0, (nb, 1, 1)); hgl = np.tile(hg0, (nb, 1, 1))
        hw, dr, aw = GH > GA, GH == GA, GA > GH
        for k in range(nM):
            h, a = H[k], A[k]
            ph, pa = 3 * hw[:, k] + dr[:, k], 3 * aw[:, k] + dr[:, k]
            pts[:, h] += ph; pts[:, a] += pa; hp[:, h, a] += ph; hp[:, a, h] += pa
            hgl[:, h, a] += GH[:, k]; hgl[:, a, h] += GA[:, k]
            gd[:, h] += GH[:, k] - GA[:, k]; gd[:, a] += GA[:, k] - GH[:, k]; gf[:, h] += GH[:, k]; gf[:, a] += GA[:, k]
        order = rank_table(pts, gd, gf, hp, hgl, rng)
        for p in range(nT):
            np.add.at(pos_count[:, p], order[:, p], 1)
        exp_pts += pts.sum(0)
    pos = pos_count / sims
    sim = pd.DataFrame({"team": [disp(t) for t in teams], "points_now": pts0, "gd_now": gd0, "exp_points": exp_pts / sims,
                        "p_title": pos[:, 0], "p_top2": pos[:, :2].sum(1), "p_top4": pos[:, :4].sum(1),
                        "p_top5": pos[:, :5].sum(1), "p_bottom3": pos[:, -3:].sum(1),
                        "exp_position": (pos * np.arange(1, nT + 1)).sum(1)})
    for p in range(nT): sim[f"pos_{p + 1}"] = pos[:, p]
    sim = sim.sort_values("exp_points", ascending=False); sim.to_csv(OUT / "simulation.csv", index=False)

    # ---------- team ratings ----------
    rt = dc.ratings()
    tr_rows = []
    for t in teams:
        tr_rows.append({"team": disp(t), "elo": st.elo[t], "attack": rt.attack.get(t, np.nan), "defence": rt.defence.get(t, np.nan),
                        **{f"{k}_{s}": st.rate(t, "long", k + s) for k in ("g", "s", "st", "c", "k", "f", "xg") for s in ("f", "a")}})
    trd = pd.DataFrame(tr_rows).sort_values("elo", ascending=False); trd.to_csv(OUT / "team_ratings.csv", index=False)

    res = {"generated": pd.Timestamp.now(tz="Europe/Istanbul").strftime("%Y-%m-%d %H:%M"),
           "n_matches": int(len(m)), "n_train": int(tr.sum()), "seasons": f"{m.season.iloc[0]}–{CUR}",
           "n_referee": int(m.referee.notna().sum()), "rho": RHO, "temperature": TEMP, "market_temperature": T_mkt, "betting_gate": gate,
           "odds_matched": int(sum(1 for r in rows if "odds_home" in r)), "alpha_cards": a_cards, "corner_dispersion": {"alpha_total": C_ALPHA, "conc": C_CONC},
           "corner_values": corner_vals, "corner_odds_file": str(CORNER_ODDS.relative_to(ROOT)),
           "sims": sims, "remaining": int(nM), "next": nextdf.to_dict("records"), "simulation": sim.to_dict("records"),
           "teams": trd.to_dict("records")}
    (OUT / "engine_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(f"done {time.time() - t0:.0f}s")
    print(nextdf[["home", "away", "xg_home", "xg_away", "p_home", "p_draw", "p_away", "p_goals_over_2.5", "p_btts",
                  "cards_total", "corners_total"]].round(2).to_string(index=False))
    print(sim[["team", "points_now", "exp_points", "p_title", "p_top4", "p_bottom3"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sims", type=int, default=20000); ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args(); main(a.sims, a.seeds)
