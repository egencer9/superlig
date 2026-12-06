"""Models for total cards and walk-forward evaluation."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

CORE = ["l_h_cf", "l_h_ca", "l_a_cf", "l_a_ca", "big4", "derby", "elo_lopsided", "new_team"]
EXT = CORE + ["l_h_ff", "l_a_ff", "l_h_fa", "l_a_fa", "odds_lopsided", "p_over25"]
GBM_X = ["lg_season", "h_cf", "h_ca", "a_cf", "a_ca", "h_ff", "a_ff", "h_fa", "a_fa", "big4", "derby",
         "elo_lopsided", "new_team", "phase", "odds_lopsided", "p_over25"]


def prep(F: pd.DataFrame) -> pd.DataFrame:
    F = F.copy()
    for c in ["h_cf", "h_ca", "a_cf", "a_ca", "h_ff", "a_ff", "h_fa", "a_fa"]:
        F["l_" + c] = np.log(F[c])
    F["odds_lopsided"] = (F["p_home"] - F["p_away"]).abs()
    F["offset"] = np.log(F["lg_season"])
    return F


class NBGLM:
    """Negative-binomial GLM, log link, offset = log(league average). Estimates dispersion alpha by ML."""
    def __init__(self, cols): self.cols = cols

    def fit(self, D):
        X = sm.add_constant(D[self.cols], has_constant="add")
        m = sm.NegativeBinomial(D["tc"], X, offset=D["offset"]).fit(disp=0, maxiter=200)
        self.res, self.alpha = m, float(m.params["alpha"])
        return self

    def predict(self, D):
        X = sm.add_constant(D[self.cols], has_constant="add")
        p = self.res.params.drop("alpha")
        return np.exp(X[p.index] @ p + D["offset"]).values


class Baseline:
    def fit(self, D):
        mu = D["tc"].mean(); v = D["tc"].var()
        self.alpha = max((v - mu) / mu ** 2, 1e-3); return self

    def predict(self, D): return D["lg_season"].values


class GBM:
    def __init__(self, cols=GBM_X): self.cols = cols

    def fit(self, D):
        self.m = HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.03, max_iter=300,
                                               min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        self.m.fit(D[self.cols], D["tc"]); r = D["tc"] - self.m.predict(D[self.cols])
        mu = D["tc"].mean(); self.alpha = max((D["tc"].var() - mu) / mu ** 2, 1e-3); return self

    def predict(self, D): return self.m.predict(D[self.cols])


def nb_sf(line, lam, alpha):
    """P(total cards > line) under NB2 with mean lam and dispersion alpha (var = lam + alpha*lam^2)."""
    lam = np.asarray(lam, float)
    if alpha < 1e-6:
        return stats.poisson.sf(np.floor(line), lam)
    r = 1 / alpha; p = r / (r + lam)
    return stats.nbinom.sf(np.floor(line), r, p)


def metrics(y, lam, alpha):
    y = np.asarray(y, float); lam = np.asarray(lam, float)
    dev = 2 * np.mean(np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / lam), 0) - (y - lam))
    out = {"n": len(y), "MAE": np.mean(np.abs(y - lam)), "Poisson deviance": dev}
    for line in (3.5, 4.5, 5.5):
        q = np.clip(nb_sf(line, lam, alpha), 1e-4, 1 - 1e-4); o = (y > line).astype(float)
        out[f"LogLoss O{line}"] = -np.mean(o * np.log(q) + (1 - o) * np.log(1 - q))
        out[f"Brier O{line}"] = np.mean((q - o) ** 2)
    q = pd.qcut(pd.Series(lam).rank(method="first"), 5, labels=False)
    o45 = pd.Series(y > 4.5)
    out["O4.5 rate, top 20% predicted"] = o45[q.values == 4].mean()
    out["O4.5 rate, bottom 20% predicted"] = o45[q.values == 0].mean()
    out["Avg cards, top 20%"] = y[q.values == 4].mean(); out["Avg cards, bottom 20%"] = y[q.values == 0].mean()
    out["Prediction spread (sd)"] = np.std(lam)
    return out


def walk_forward(F, models, test_seasons):
    rows, preds = [], []
    for s in test_seasons:
        tr, te = F[F.season < s], F[F.season == s]
        for name, factory in models.items():
            mdl, cols_needed = factory()
            tr_ = tr.dropna(subset=cols_needed); te_ = te.dropna(subset=cols_needed)
            if len(te_) < len(te):   # model needs inputs this season doesn't have
                continue
            mdl.fit(tr_); lam = mdl.predict(te_)
            rows.append({"season": s, "model": name, **metrics(te_["tc"], lam, mdl.alpha)})
            preds.append(pd.DataFrame({"season": s, "model": name, "y": te_["tc"].values, "lam": lam, "alpha": mdl.alpha}, index=te_.index))
    return pd.DataFrame(rows), pd.concat(preds)
