"""Walk-forward evaluation. For each test season: train on everything before it, predict it, score it.

Usage: python engine/evaluate.py            (writes engine/output/eval.json and eval_predictions.csv)
       python engine/evaluate.py --final    (also scores the untouched holdout, matches from HOLDOUT_START on)

What it measures
- Accuracy of every model and of three market benchmarks (average closing, average opening, Pinnacle closing odds),
  with the bookmaker margin removed by Shin's method.
- Paired significance tests of model against market, an encompassing test (does the model add anything to the
  market?) and the edge slope (do model-market disagreements predict results?).
- Calibration, raw and after temperature scaling. Temperatures for a test season are fitted only on out-of-sample
  predictions of earlier seasons; WARMUP is predicted for that purpose and is not scored.
- A betting backtest that places bets at the pre-closing (opening) average odds, one bet per match and market, and
  reports ROI, drawdown, quarter-Kelly growth and closing-line value (CLV) against the de-vigged closing line.
  Best-available odds are not used: they add up to less than 1 (an arbitrage) in about a quarter of matches.
- A betting gate: live stakes stay at 0 unless the calibrated model shows positive CLV with a 95% interval above 0
  and a positive ROI over at least MIN_GATE_BETS bets.
"""
import argparse, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
warnings.filterwarnings("ignore")

from data import load_matches, ROOT
from features import build
from models import GBM, DeepNet, dc_walk, corner_walk, TARGETS
from markets import (goal_markets, nb_sf, nb_alpha, rps, logloss, pois_dev, devig_shin, temper, fit_temperature,
                     kelly, max_drawdown, corner_joint, fit_corner_dispersion, corner_markets, CMAX, fit_nb_alpha,
                     fit_goal_stretch, calibrated_matrix, matrix_markets, fit_rho)

OUT = ROOT / "engine" / "output"; OUT.mkdir(parents=True, exist_ok=True)
WARMUP = ["2223"]                      # predicted out of sample only to fit the first test season's calibration
TEST = ["2324", "2425", "2526", "2627"]
HOLDOUT_START = pd.Timestamp("2027-01-01")   # never scored unless --final: keep it untouched while tuning
RHO = -0.06   # low-score correction for the warm-up season only; test seasons fit it on earlier seasons (fit_rhos)
EDGE = 0.05
BLEND_W = 0.5   # model share when blending with the market
MIN_GATE_BETS = 200
GOAL_LINES = (0.5, 1.5, 2.5, 3.5, 4.5)
CAL = "Ensemble (calibrated)"
MKT_CAL_FROM = "1718"   # opening-odds calibration is fitted on seasons from here up to the one before the forecast
MCAL = "Opening odds, calibrated"


def subset(S, mask):
    return {k: v[mask] for k, v in S.items()}


def main(nn_seeds=3, final=False):
    t0 = time.time()
    m = load_matches(); F, S, _, _, _ = build(m)
    m = m.join(F[["lg_k", "lg_c"]])
    preds = []
    for s in WARMUP + TEST:
        start = m[m.season == s].date.min()
        tr = (m.date < start) & (m.season != "0506")
        te = (m.season == s).values
        trn = tr.values
        print(f"[{s}{' warm-up' if s in WARMUP else ''}] train {trn.sum()} test {te.sum()}", flush=True)
        P = {}
        P["GBM"] = GBM().fit(F[trn], m[trn]).predict(F[te])
        P["GBM+market"] = GBM(market=True).fit(F[trn], m[trn]).predict(F[te])
        nn = DeepNet(seeds=nn_seeds).fit(F[trn], subset(S, trn), m[trn])
        P["Deep"] = nn.predict(F[te], subset(S, te), m.home[te], m.away[te], m.referee[te])
        dc = dc_walk(m, m.index[te])
        P["DixonColes"] = P["GBM"].copy() * np.nan; P["DixonColes"][["hg", "ag"]] = dc.loc[P["GBM"].index].values
        cr = corner_walk(m, m.index[te])
        P["CornerRatings"] = P["GBM"].copy() * np.nan; P["CornerRatings"][["hc", "ac"]] = cr.loc[P["GBM"].index].values
        ens = (P["GBM"] + P["Deep"]) / 2
        ens[["hg", "ag"]] = (P["GBM"][["hg", "ag"]] + P["Deep"][["hg", "ag"]] + P["DixonColes"][["hg", "ag"]]) / 3
        # corners: deep network + corner ratings (beat gradient boosting + deep network in the corner tests)
        ens[["hc", "ac"]] = ((P["Deep"][["hc", "ac"]] + P["CornerRatings"][["hc", "ac"]].fillna(P["Deep"][["hc", "ac"]])) / 2).values
        P["Ensemble"] = ens
        # card dispersion is fitted later (score), on the ensemble's own out-of-sample errors of earlier seasons
        past = m[(m.season >= "1718") & (m.date < start) & m.hc.notna()]   # league-average corner baseline
        for name, p in P.items():
            d = p.add_prefix("lam_"); d["model"] = name; d["season"] = s
            d["lg_hc"], d["lg_ac"] = past.hc.mean(), past.ac.mean()
            preds.append(d)
        print(f"  done {time.time() - t0:.0f}s", flush=True)
    P = pd.concat(preds)
    odds = [f"{p}_{k}" for p in ("o", "mx", "op", "ps") for k in ("h", "d", "a", "over", "under")]
    P = P.join(m[["date", "home", "away", "hg", "ag", "hcard", "acard", "hc", "ac", *odds, "lg_k", "lg_c", "referee"]], how="left")
    # calibrated opening odds per test season, temperatures fitted on earlier seasons only
    mc, mtemps = [], {}
    for s in TEST:
        T = market_temps(m, s); mtemps[s] = T; rows = m[m.season == s]
        p1, po = calibrated_market(rows, T)
        mc.append(pd.DataFrame({"mc_h": p1[:, 0], "mc_d": p1[:, 1], "mc_a": p1[:, 2], "mc_over": po}, index=rows.index))
    P = P.join(pd.concat(mc), how="left")
    held = P.date >= HOLDOUT_START
    if held.any() and not final:
        print(f"holdout: {held.sum() // P.model.nunique()} matches from {HOLDOUT_START.date()} kept out (use --final)")
        P = P[~held]
    P.to_csv(OUT / "eval_predictions.csv")
    res = score(P)
    res["market_temperature"] = mtemps
    res["holdout_start"] = str(HOLDOUT_START.date()); res["holdout_scored"] = bool(final)
    (OUT / "eval.json").write_text(json.dumps(res, indent=1, default=float))
    print_summary(res)
    print(f"total {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- probabilities
def fit_rhos(P):
    """Dixon-Coles rho per test season, by maximum likelihood on the ensemble's out-of-sample forecasts of earlier
    seasons (warm-up included): the same procedure predict.py uses on all of them."""
    E = P[(P.model == "Ensemble")].dropna(subset=["lam_hg", "lam_ag", "hg", "ag"])
    out = {s: RHO for s in WARMUP}
    for s in TEST:
        past = E[E.season < s]
        out[s] = fit_rho(past.lam_hg, past.lam_ag, past.hg, past.ag)[0] if len(past) else RHO
    return out


def probs(P, rhos):
    """Add market probabilities to a predictions frame."""
    rows = [goal_markets(h, a, rhos.get(s, RHO)) if pd.notna(h) else {} for h, a, s in zip(P.lam_hg, P.lam_ag, P.season)]
    G = pd.DataFrame(rows, index=P.index)
    P = pd.concat([P, G], axis=1)
    tc = P.lam_hcard + P.lam_acard
    for line in (3.5, 4.5, 5.5):
        P[f"p_cards_over_{line}"] = [nb_sf(line, mu, a) if pd.notna(mu) and pd.notna(a) else np.nan for mu, a in zip(tc, P.alpha_cards)]
    # corner probabilities come from the joint home/away model (corners)
    return P


def card_dispersion(P):
    """NB dispersion of total cards per test season, fitted by maximum likelihood on the ensemble's out-of-sample
    forecasts of earlier seasons (warm-up included); the league-average baseline gets its own fit the same way."""
    P = P.copy(); P["alpha_cards"] = np.nan; P["alpha_cards_lg"] = np.nan
    E = P[(P.model == "Ensemble") & P.hcard.notna()]
    out = {}
    for s in TEST:
        past = E[E.season < s]
        a = fit_nb_alpha(past.hcard + past.acard, past.lam_hcard + past.lam_acard)
        al = fit_nb_alpha(past.hcard + past.acard, 2 * past.lg_k)
        P.loc[P.season == s, "alpha_cards"] = a; P.loc[P.season == s, "alpha_cards_lg"] = al
        out[s] = {"model": a, "league_average": al}
    return P, out


def fit_temps(E, rho):
    """Calibration from out-of-sample ensemble forecasts with known results (E needs lam_hg, lam_ag, hg, ag).

    Goal totals: a stretch of the expected-total spread (goals_k, around goals_mu), which moves every line
    consistently (a temperature fitted on the 2.5 line made 1.5 and 3.5 much worse). 1X2: a temperature fitted on the
    1X2 of the stretched matrix. calibrated_matrix applies both to one score matrix, so BTTS, every goal line and
    correct score are read from the same distribution as the 1X2.
    """
    y = np.select([E.hg > E.ag, E.hg == E.ag], [0, 1], 2)
    k, mu = fit_goal_stretch(E.lam_hg, E.lam_ag, E.hg, E.ag)
    T = {"1x2": 1.0, "goals_k": k, "goals_mu": mu}
    p1 = np.array([[g["p_home"], g["p_draw"], g["p_away"]] for g in
                   (matrix_markets(calibrated_matrix(h, a, rho, T)) for h, a in zip(E.lam_hg, E.lam_ag))])
    T["1x2"] = fit_temperature(p1, y)
    return T


def calibrated_markets(lh, la, T, rho):
    """Every goal market from the calibrated score matrix, one row per match."""
    return pd.DataFrame([matrix_markets(calibrated_matrix(h, a, rho, T)) for h, a in zip(lh, la)])


def apply_temps(E, T, rho):
    E = E.copy()
    G = calibrated_markets(E.lam_hg.values.astype(float), E.lam_ag.values.astype(float), T, rho)
    for c in G.columns:
        E[c] = G[c].values
    return E


def calibrate(P, rhos):
    """Adds model CAL: the ensemble with calibration (rho, stretch, 1X2 temperature) fitted on earlier seasons only."""
    E = P[P.model == "Ensemble"]; out, temps = [], {}
    for s in TEST:
        past = E[E.season < s].dropna(subset=["lam_hg", "lam_ag", "hg", "ag"])
        T = fit_temps(past, rhos[s]) if len(past) else {"1x2": 1.0, "goals_k": 1.0, "goals_mu": 2.6}
        temps[s] = {**T, "rho": rhos[s]}
        out.append(apply_temps(E[E.season == s], T, rhos[s]).assign(model=CAL))
    return pd.concat([P, *out]), temps


def market_temps(m, before):
    """Temperatures that correct the favourite-longshot bias left in Shin-devigged opening odds.

    Fitted on matches of seasons MKT_CAL_FROM .. the season before `before` (a season code), 1X2 and O/U 2.5.
    """
    h = m[(m.season >= MKT_CAL_FROM) & (m.season < before)]
    p1 = devig_shin(h[["op_h", "op_d", "op_a"]].values); ok = ~np.isnan(p1).any(1)
    y = np.select([h.hg > h.ag, h.hg == h.ag], [0, 1], 2)
    po = devig_shin(h[["op_over", "op_under"]].values)[:, 0]; oko = ~np.isnan(po)
    return {"1x2": fit_temperature(p1[ok], y[ok]),
            "goals": fit_temperature(po[oko], ((h.hg + h.ag) > 2.5).astype(int).values[oko], False)}


def calibrated_market(rows, T):
    """Calibrated opening-odds probabilities for rows with op_* columns: (n,3) 1X2 and (n,) over 2.5."""
    p1 = devig_shin(rows[["op_h", "op_d", "op_a"]].values); ok = ~np.isnan(p1).any(1)
    p1[ok] = temper(p1[ok], T["1x2"])
    po = devig_shin(rows[["op_over", "op_under"]].values)[:, 0]; oko = ~np.isnan(po)
    po[oko] = temper(po[oko], T["goals"])
    return p1, po


def market_probs(P, prefix):
    """De-vigged (Shin) market probabilities from the odds columns starting with prefix ('o', 'op', 'ps')."""
    mk = pd.DataFrame(devig_shin(P[[f"{prefix}_h", f"{prefix}_d", f"{prefix}_a"]].values), index=P.index,
                      columns=["p_home", "p_draw", "p_away"])
    mk["p_goals_over_2.5"] = devig_shin(P[[f"{prefix}_over", f"{prefix}_under"]].values)[:, 0]
    return mk


# ---------------------------------------------------------------- tests
def _ll1x2(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))


def _llbin(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9); return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def paired(a, b):
    """Mean difference a-b of per-match losses with its standard error and t statistic (negative = a better)."""
    ok = ~(np.isnan(a) | np.isnan(b)); d = a[ok] - b[ok]
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"n": int(ok.sum()), "diff": float(d.mean()), "se": float(se), "t": float(d.mean() / se)}


def edge_tests(q, mk, y_res, y_o25):
    """Encompassing and edge-slope tests of model probabilities q against market probabilities mk."""
    out = {}
    Y = np.eye(3)[y_res]
    for k, name in enumerate(("home", "draw", "away")):
        r = sm.Logit(Y[:, k], sm.add_constant(np.c_[_logit(mk[:, k]), _logit(q[:, k])])).fit(disp=0)
        out[f"encompass_{name}"] = {"market_coef": float(r.params[1]), "model_coef": float(r.params[2]),
                                    "model_p": float(r.pvalues[2])}
    qo, mo = q[:, 3], mk[:, 3]; ok = ~np.isnan(mo)
    r = sm.Logit(y_o25[ok], sm.add_constant(np.c_[_logit(mo[ok]), _logit(qo[ok])])).fit(disp=0)
    out["encompass_over25"] = {"market_coef": float(r.params[1]), "model_coef": float(r.params[2]), "model_p": float(r.pvalues[2])}
    # edge slope: regress (result - market p) on (model p - market p); 1 = model's disagreements fully right, 0 = no information
    for label, cols, Yk in (("1x2", [0, 1, 2], Y), ("over25", [3], y_o25[:, None])):
        gap = (q[:, cols] - mk[:, cols]).ravel(); res = (Yk - mk[:, cols]).ravel()
        grp = np.repeat(np.arange(len(q)), len(cols)); ok = ~np.isnan(gap) & ~np.isnan(res)
        r = sm.OLS(res[ok], sm.add_constant(gap[ok])).fit(cov_type="cluster", cov_kwds={"groups": grp[ok]})
        out[f"edge_slope_{label}"] = {"slope": float(r.params[1]), "se": float(r.bse[1])}
    return out


# ---------------------------------------------------------------- betting
def backtest(p, odds, y, close_fair, dates, rng, threshold=EDGE):
    """One bet per match: the outcome with the highest EV, if above threshold. Settled at the given odds.

    p, odds, y, close_fair: (n, k) arrays (model probability, odds taken, 1 if the outcome happened, de-vigged
    closing probability). CLV of a bet = odds taken x closing fair probability - 1.
    """
    ev = p * odds - 1
    ev = np.where(np.isnan(ev), -np.inf, ev)
    k = ev.argmax(1); n = np.arange(len(p))
    bet = ev[n, k] > threshold
    i, k = n[bet], k[bet]
    o, win = odds[i, k], y[i, k]
    order = np.argsort(dates[i], kind="stable"); i, k, o, win = i[order], k[order], o[order], win[order]
    pnl = np.where(win == 1, o - 1, -1.0)
    clv = o * close_fair[i, k] - 1
    if len(pnl) == 0:
        return None, pnl
    bs = rng.integers(0, len(pnl), (4000, len(pnl)))
    roi_bs = pnl[bs].mean(1)
    clv_ok = ~np.isnan(clv); c = clv[clv_ok]
    clv_bs = c[rng.integers(0, len(c), (4000, len(c)))].mean(1) if len(c) else np.array([np.nan])
    bank, peak, mdd = 1.0, 1.0, 0.0
    for st, ok, oo in zip(kelly(p[i, k], o), win, o):     # quarter Kelly, 5% cap, compounding
        bank += bank * st * ((oo - 1) if ok else -1); peak = max(peak, bank); mdd = max(mdd, 1 - bank / peak)
    eq = np.cumsum(pnl)
    stats = {"bets": int(len(pnl)), "roi": float(pnl.mean()), "roi_lo": float(np.percentile(roi_bs, 2.5)),
             "roi_hi": float(np.percentile(roi_bs, 97.5)), "p_profit": float((roi_bs > 0).mean()),
             "profit_units": float(pnl.sum()), "max_drawdown_units": max_drawdown(pnl),
             "avg_odds": float(o.mean()), "hit_rate": float(win.mean()), "avg_model_p": float(p[i, k].mean()),
             "avg_close_p": float(np.nanmean(close_fair[i, k])),
             "clv": float(c.mean()) if len(c) else None, "clv_lo": float(np.percentile(clv_bs, 2.5)) if len(c) else None,
             "clv_hi": float(np.percentile(clv_bs, 97.5)) if len(c) else None,
             "beat_close": float((c > 0).mean()) if len(c) else None,
             "kelly_q_bankroll": float(bank), "kelly_q_max_drawdown": float(mdd),
             "equity": [round(float(x), 2) for x in eq]}
    return stats, pnl


# ---------------------------------------------------------------- scoring
def score(P):
    P, card_alpha = card_dispersion(P)
    rhos = fit_rhos(P)
    P = probs(P, rhos)
    P, temps = calibrate(P, rhos)
    P, corner_out = corners(P)
    P = P[P.season.isin(TEST)]
    base = P[P.model == "GBM"].copy()
    mk = market_probs(base, "o"); mk_open = market_probs(base, "op"); mk_ps = market_probs(base, "ps")
    mk_cal = pd.DataFrame({"p_home": base.mc_h, "p_draw": base.mc_d, "p_away": base.mc_a, "p_goals_over_2.5": base.mc_over}, index=base.index)
    out = {"by_model": [], "betting": [], "calibration": {}, "calibration_detail": {}, "n_by_season": base.season.value_counts().to_dict(),
           "temperature": temps, "edge": {}, "paired": [], "threshold_curve": [], "baseline_all_outcomes": [],
           "corners": corner_out, "card_dispersion": card_alpha,
           "settings": {"edge": EDGE, "rho": rhos, "blend_w": BLEND_W, "min_gate_bets": MIN_GATE_BETS, "test": TEST, "warmup": WARMUP}}
    y_res = np.select([base.hg > base.ag, base.hg == base.ag], [0, 1], 2)
    y_o25 = ((base.hg + base.ag) > 2.5).astype(int).values
    y_btts = ((base.hg > 0) & (base.ag > 0)).astype(int)
    tc = base.hcard + base.acard; tcor = base.hc + base.ac

    def add(name, season_mask, p1x2=None, po25=None, pbtts=None, lam_goals=None, lam_cards=None, lam_corn=None,
            pc45=None, pk95=None, plines=None):
        r = {"model": name, "season": "all" if season_mask is None else season_mask}
        msk = np.ones(len(base), bool) if season_mask is None else (base.season == season_mask).values
        if p1x2 is not None:
            ok = msk & ~np.isnan(p1x2).any(1)
            if ok.sum() == 0: return
            r["n"] = int(ok.sum())
            r["1x2_logloss"] = float(np.mean(_ll1x2(p1x2[ok], y_res[ok])))
            r["1x2_rps"] = rps(p1x2[ok], y_res[ok]); r["1x2_acc"] = float((p1x2[ok].argmax(1) == y_res[ok]).mean())
            r["1x2_brier"] = float(np.mean(((p1x2[ok] - np.eye(3)[y_res[ok]]) ** 2).sum(1)))
        if po25 is not None:
            ok = msk & ~np.isnan(po25)
            r["o25_logloss"] = logloss(po25[ok], y_o25[ok]); r["o25_brier"] = float(np.mean((po25[ok] - y_o25[ok]) ** 2))
        if pbtts is not None:
            r["btts_logloss"] = logloss(pbtts[msk], y_btts[msk])
        if plines is not None:   # every goal line, not only 2.5: calibration has to hold on all of them
            tg = (base.hg + base.ag).values
            for line, pl in plines.items():
                r[f"o{line}_logloss"] = logloss(pl[msk], tg[msk] > line)
        if lam_goals is not None:
            r["goals_dev"] = pois_dev((base.hg + base.ag)[msk], lam_goals[msk])
        if lam_cards is not None:
            ok = msk & tc.notna().values
            r["cards_dev"] = pois_dev(tc[ok], lam_cards[ok]); r["cards_o45_logloss"] = logloss(pc45[ok], (tc[ok] > 4.5))
        if lam_corn is not None:
            ok = msk & tcor.notna().values
            r["corners_dev"] = pois_dev(tcor[ok], lam_corn[ok]); r["corners_o95_logloss"] = logloss(pk95[ok], (tcor[ok] > 9.5))
        out["by_model"].append(r)

    def model_frame(name):
        return P[P.model == name].loc[base.index]

    for s in [None] + sorted(base.season.unique()):
        for name in ["GBM", "GBM+market", "Deep", "DixonColes", "Ensemble", CAL]:
            q = model_frame(name)
            p1 = q[["p_home", "p_draw", "p_away"]].values.astype(float)
            has_c = q.lam_hcard.notna().all()
            add(name, s, p1, q["p_goals_over_2.5"].values.astype(float), q.p_btts.values.astype(float),
                (q.lam_hg + q.lam_ag).values,
                (q.lam_hcard + q.lam_acard).values if has_c else None, (q.lam_hc + q.lam_ac).values if has_c else None,
                q["p_cards_over_4.5"].values if has_c else None, q["p_corners_over_9.5"].values if has_c else None,
                {l: q[f"p_goals_over_{l}"].values.astype(float) for l in GOAL_LINES})
        q = model_frame(CAL)
        bl = BLEND_W * q[["p_home", "p_draw", "p_away"]].values.astype(float) + (1 - BLEND_W) * mk[["p_home", "p_draw", "p_away"]].values
        blo = BLEND_W * q["p_goals_over_2.5"].values.astype(float) + (1 - BLEND_W) * mk["p_goals_over_2.5"].values
        add("Ensemble+market blend", s, bl, blo)
        for label, M in (("Bookmaker closing odds", mk), ("Bookmaker opening odds", mk_open), (MCAL, mk_cal), ("Pinnacle closing odds", mk_ps)):
            add(label, s, M[["p_home", "p_draw", "p_away"]].values, M["p_goals_over_2.5"].values)
        # naive baselines: league average for cards/corners
        lc = (2 * base.lg_k).values; lk = (base.lg_hc + base.lg_ac).values
        a_c = base.alpha_cards_lg.values
        add("League average", s, None, None, None, None, lc, lk,
            np.array([nb_sf(4.5, mu, a) for mu, a in zip(lc, a_c)]), base["lg_p_corners_over_9.5"].values)

    # paired tests: model minus market, per match (negative diff = model better)
    for name in ("Ensemble", CAL):
        q = model_frame(name); p1 = q[["p_home", "p_draw", "p_away"]].values.astype(float); po = q["p_goals_over_2.5"].values.astype(float)
        for label, M in (("Bookmaker closing odds", mk), ("Bookmaker opening odds", mk_open), (MCAL, mk_cal), ("Pinnacle closing odds", mk_ps)):
            m1 = M[["p_home", "p_draw", "p_away"]].values
            ok = ~np.isnan(m1).any(1)
            a = np.full(len(base), np.nan); b = np.full(len(base), np.nan)
            a[ok] = _ll1x2(p1[ok], y_res[ok]); b[ok] = _ll1x2(m1[ok], y_res[ok])
            out["paired"].append({"model": name, "benchmark": label, "market": "1X2", **paired(a, b)})
            out["paired"].append({"model": name, "benchmark": label, "market": "Over/Under 2.5",
                                  **paired(_llbin(po, y_o25), _llbin(M["p_goals_over_2.5"].values, y_o25))})
    a1 = _ll1x2(mk_cal[["p_home", "p_draw", "p_away"]].values, y_res); b1 = _ll1x2(mk_open[["p_home", "p_draw", "p_away"]].values, y_res)
    out["paired"].append({"model": MCAL, "benchmark": "Bookmaker opening odds", "market": "1X2", **paired(a1, b1)})
    out["paired"].append({"model": MCAL, "benchmark": "Bookmaker opening odds", "market": "Over/Under 2.5",
                          **paired(_llbin(mk_cal["p_goals_over_2.5"].values, y_o25), _llbin(mk_open["p_goals_over_2.5"].values, y_o25))})
    for name in ("Ensemble", CAL):
        q = model_frame(name)
        qa = np.c_[q[["p_home", "p_draw", "p_away"]].values.astype(float), q["p_goals_over_2.5"].values.astype(float)]
        out["edge"][name] = edge_tests(qa, mk[["p_home", "p_draw", "p_away", "p_goals_over_2.5"]].values, y_res, y_o25)

    # ---------- betting ----------
    rng = np.random.default_rng(7)
    Y1 = np.eye(3)[y_res]; Yo = np.c_[y_o25, 1 - y_o25]
    # closing fair probability for CLV: Pinnacle closing where available, else average closing
    cf1 = np.where(np.isnan(mk_ps[["p_home", "p_draw", "p_away"]].values), mk[["p_home", "p_draw", "p_away"]].values,
                   mk_ps[["p_home", "p_draw", "p_away"]].values)
    cfo1 = np.where(np.isnan(mk_ps["p_goals_over_2.5"].values), mk["p_goals_over_2.5"].values, mk_ps["p_goals_over_2.5"].values)
    cfo = np.c_[cfo1, 1 - cfo1]
    dates = base.date.values
    for k, (mkt, cols, Yk, cf) in enumerate((("1X2", ("h", "d", "a"), Y1, cf1), ("Over/Under 2.5", ("over", "under"), Yo, cfo))):
        O = base[[f"o_{c}" for c in cols]].values.astype(float)
        pnl = np.where(Yk == 1, O - 1, -1.0)
        out["baseline_all_outcomes"].append({"market": mkt, "odds": "average closing odds",
                                             "by_outcome": {c: float(pnl[:, j].mean()) for j, c in enumerate(cols)}})
    strategies = []
    for mname in ("Ensemble", CAL, "Ensemble+market blend"):
        q = model_frame(CAL if mname == "Ensemble+market blend" else mname)
        p1 = q[["p_home", "p_draw", "p_away"]].values.astype(float); po = q["p_goals_over_2.5"].values.astype(float)
        if mname == "Ensemble+market blend":
            p1 = BLEND_W * p1 + (1 - BLEND_W) * mk_open[["p_home", "p_draw", "p_away"]].values
            po = BLEND_W * po + (1 - BLEND_W) * mk_open["p_goals_over_2.5"].values
        strategies.append((mname, p1, np.c_[po, 1 - po]))
    for label, pre in (("opening average odds", "op"), ("closing average odds", "o")):
        for mname, p1, po in strategies:
            for mkt, cols, pm, Yk, cf in (("1X2", ("h", "d", "a"), p1, Y1, cf1), ("Over/Under 2.5", ("over", "under"), po, Yo, cfo)):
                O = base[[f"{pre}_{c}" for c in cols]].values.astype(float)
                st, _ = backtest(pm, O, Yk, cf, dates, rng)
                if st is None: continue
                out["betting"].append({"model": mname, "market": mkt, "odds": label, **st})
                if mname == CAL and pre == "op":
                    for th in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
                        s2, _ = backtest(pm, O, Yk, cf, dates, rng, th)
                        if s2: out["threshold_curve"].append({"market": mkt, "threshold": th, "bets": s2["bets"], "roi": s2["roi"],
                                                               "clv": s2["clv"]})
    # gate for live stakes
    gate = {}
    for b in out["betting"]:
        if b["model"] == CAL and b["odds"] == "opening average odds":
            ok = b["bets"] >= MIN_GATE_BETS and (b["clv_lo"] or -1) > 0 and b["roi"] > 0
            gate[b["market"]] = {"enabled": bool(ok), "bets": b["bets"], "clv": b["clv"], "clv_lo": b["clv_lo"], "roi": b["roi"],
                                 "reason": "positive closing-line value and ROI" if ok else
                                 f"no proven edge: CLV {b['clv']:+.1%} (95% {b['clv_lo']:+.1%} to {b['clv_hi']:+.1%}), ROI {b['roi']:+.1%} over {b['bets']} bets"}
    out["betting_gate"] = gate

    # ---------- calibration ----------
    qraw, qcal = model_frame("Ensemble"), model_frame(CAL)

    def bins(p, y, n=10):
        d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float)}).dropna()
        d["bin"] = pd.qcut(d.p, n, labels=False, duplicates="drop")
        return d.groupby("bin").agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size")).to_dict("records")

    yh_c, ya_c = base.hc.values, base.ac.values; has_c = ~np.isnan(yh_c) & ~np.isnan(ya_c)
    for key, pcol, y in (("corners_home_over_4.5", "p_home_corners_over_4.5", yh_c > 4.5), ("corners_away_over_4.5", "p_away_corners_over_4.5", ya_c > 4.5),
                         ("most_corners_home", "p_most_corners_home", yh_c > ya_c), ("corners_over_9.5", "p_corners_over_9.5", (yh_c + ya_c) > 9.5)):
        y = np.where(has_c, np.asarray(y, float), np.nan); pr = qraw[pcol].values.astype(float)
        ok = ~np.isnan(pr) & ~np.isnan(y)
        r = sm.Logit(y[ok], sm.add_constant(_logit(pr[ok]))).fit(disp=0)
        lgp = base[f"lg_{pcol}"].values.astype(float) if f"lg_{pcol}" in base else None
        d = {"raw": bins(pr, y, 5), "calibrated": bins(pr, y, 5), "slope_raw": float(r.params[1]), "slope_se_raw": float(r.bse[1]),
             "slope_calibrated": float(r.params[1]), "slope_se_calibrated": float(r.bse[1])}
        out["calibration_detail"][key] = d
    for key, pcol, y in (("home_win", "p_home", (y_res == 0).astype(int)), ("goals_over_2.5", "p_goals_over_2.5", y_o25),
                         ("cards_over_4.5", "p_cards_over_4.5", (tc > 4.5).astype(int).values)):
        out["calibration"][key] = bins(qraw[pcol].values, y)            # raw ensemble (dashboard)
    for key, pcol, y, mcol in (("home_win", "p_home", y_res == 0, "p_home"), ("draw", "p_draw", y_res == 1, "p_draw"),
                               ("away_win", "p_away", y_res == 2, "p_away"), ("goals_over_2.5", "p_goals_over_2.5", y_o25, "p_goals_over_2.5"),
                               ("btts", "p_btts", y_btts.values, None), ("cards_over_4.5", "p_cards_over_4.5", (tc > 4.5).values, None)):
        y = np.asarray(y, int)
        if key == "cards_over_4.5": y = np.where(tc.notna(), y, np.nan)
        d = {"raw": bins(qraw[pcol].values, y, 5), "calibrated": bins(qcal[pcol].values, y, 5)}
        if mcol: d["market"] = bins(mk[mcol].values, y, 5)
        for lab, p in (("raw", qraw[pcol].values), ("calibrated", qcal[pcol].values)):
            p = np.asarray(p, float); ok = ~np.isnan(p) & ~np.isnan(np.asarray(y, float))
            r = sm.Logit(np.asarray(y, float)[ok], sm.add_constant(_logit(p[ok]))).fit(disp=0)
            d[f"slope_{lab}"] = float(r.params[1]); d[f"slope_se_{lab}"] = float(r.bse[1])
        out["calibration_detail"][key] = d
    return out


CORNER_MODELS = ("GBM", "GBM+market", "Deep", "CornerRatings", "Ensemble")


def corners(P):
    """Corner markets from the joint home/away model for every model with corner forecasts, plus a league-average
    baseline. The joint model's dispersion (alpha_total, conc) for each test season is fitted on the ensemble's
    out-of-sample forecasts of earlier seasons (warm-up included)."""
    E = P[P.model == "Ensemble"]; params, params_lg = {}, {}
    for s in TEST:
        past = E[E.season < s]
        params[s] = fit_corner_dispersion(past.lam_hc, past.lam_ac, past.hc, past.ac)
        # the league-average baseline is wider than the ensemble's forecasts: it gets its own dispersion
        params_lg[s] = fit_corner_dispersion(past.lg_hc, past.lg_ac, past.hc, past.ac)
    P = P.copy()
    for s in TEST:
        a, k = params[s]
        for name in CORNER_MODELS + (CAL,):
            msk = (P.model == name) & (P.season == s) & P.lam_hc.notna() & P.lam_ac.notna()
            if not msk.any(): continue
            M = corner_markets(corner_joint(P.loc[msk, "lam_hc"].values, P.loc[msk, "lam_ac"].values, a, k))
            for col, v in M.items(): P.loc[msk, col] = v
        msk = (P.model == "GBM") & (P.season == s)
        M = corner_markets(corner_joint(P.loc[msk, "lg_hc"].values, P.loc[msk, "lg_ac"].values, *params_lg[s]))
        for col, v in M.items(): P.loc[msk, f"lg_{col}"] = v
    # scores
    T = P[P.season.isin(TEST)]
    out = {"params": {s: {"alpha_total": params[s][0], "conc": params[s][1]} for s in TEST},
           "params_league_average": {s: {"alpha_total": params_lg[s][0], "conc": params_lg[s][1]} for s in TEST}, "by_model": []}
    base = T[T.model == "GBM"]; ok = base.hc.notna() & base.ac.notna(); yh, ya = base.hc[ok].values, base.ac[ok].values

    def scores(name, get):
        r = {"model": name, "n": int(ok.sum())}
        for line in (8.5, 9.5, 10.5):
            r[f"total_o{line}"] = logloss(get(f"p_corners_over_{line}"), (yh + ya) > line)
        for side, yy in (("home", yh), ("away", ya)):
            for line in (3.5, 4.5, 5.5):
                r[f"{side}_o{line}"] = logloss(get(f"p_{side}_corners_over_{line}"), yy > line)
        most = np.c_[get("p_most_corners_home"), get("p_most_corners_draw"), get("p_most_corners_away")]
        ym = np.select([yh > ya, yh == ya], [0, 1], 2)
        r["most_corners"] = float(np.mean(_ll1x2(most, ym)))
        r["hcap_home_-1.5"] = logloss(get("p_corner_hcap_home_-1.5"), (yh - ya) > 1.5)
        r["hcap_home_+1.5"] = logloss(get("p_corner_hcap_home_+1.5"), (yh - ya) > -1.5)
        out["by_model"].append(r)
    for name in CORNER_MODELS:
        q = T[T.model == name].loc[base.index][ok]
        scores(name, lambda c: q[c].values.astype(float))
    scores("League average", lambda c: base[ok][f"lg_{c}"].values.astype(float))
    return P, out


def print_summary(res):
    df = pd.DataFrame(res["by_model"])
    cols = ["model", "1x2_logloss", "1x2_rps", "1x2_acc", "o25_logloss", "o1.5_logloss", "o3.5_logloss", "btts_logloss", "goals_dev", "cards_dev",
            "cards_o45_logloss", "corners_dev", "corners_o95_logloss"]
    print(df[df.season == "all"][[c for c in cols if c in df]].round(4).to_string(index=False))
    print(pd.DataFrame(res["paired"]).round(4).to_string(index=False))
    b = pd.DataFrame(res["betting"]).drop(columns="equity")
    print(b[["model", "market", "odds", "bets", "roi", "roi_lo", "roi_hi", "clv", "clv_lo", "beat_close", "max_drawdown_units",
             "kelly_q_bankroll"]].round(3).to_string(index=False))
    print("temperatures:", res["temperature"])
    print("edge slopes:", {k: {kk: round(v[kk]["slope"], 3) for kk in v if kk.startswith("edge")} for k, v in res["edge"].items()})
    print("betting gate:", {k: v["reason"] for k, v in res["betting_gate"].items()})
    print("corners (log loss by market):"); print(pd.DataFrame(res["corners"]["by_model"]).round(4).to_string(index=False))
    print("corner dispersion:", res["corners"]["params"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--final", action="store_true", help="also score the holdout")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args(); main(a.seeds, a.final)
