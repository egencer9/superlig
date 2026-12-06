"""Goals model: time-weighted Poisson with team attack/defence and home advantage, plus a Dixon-Coles low-score fix.

Not backtested like the card model. Use it as context for a fixture, not as a betting edge.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import poisson

HL_DAYS = 365   # match weight halves every year
RHO = -0.10     # Dixon-Coles low-score correlation (typical value, not fitted)
MAX_GOALS = 10


class GoalsModel:
    def fit(self, m: pd.DataFrame, asof: pd.Timestamp):
        g = m.dropna(subset=["hg", "ag"])
        w = 0.5 ** ((asof - g.date).dt.days.clip(lower=0) / HL_DAYS)
        rows, y, wt = [], [], []
        for r, wi in zip(g.itertuples(), w):
            for att, dfn, home, goals in ((r.home, r.away, 1, r.hg), (r.away, r.home, 0, r.ag)):
                rows.append({f"att_{att}": 1, f"def_{dfn}": 1, "home": home}); y.append(goals); wt.append(wi)
        X = pd.DataFrame(rows).fillna(0)
        ref = sorted(set(g.home) | set(g.away))[0]
        X = sm.add_constant(X.drop(columns=[f"att_{ref}", f"def_{ref}"]))
        self.cols = X.columns
        self.res = sm.GLM(np.array(y), X, family=sm.families.Poisson(), freq_weights=np.array(wt)).fit()
        return self

    def xg(self, att, dfn, home):
        x = pd.Series(0.0, index=self.cols); x["const"] = 1; x["home"] = home
        for k in (f"att_{att}", f"def_{dfn}"):
            if k in x: x[k] = 1
        return float(np.exp(self.res.params @ x))

    def matrix(self, home, away):
        lh, la = self.xg(home, away, 1), self.xg(away, home, 0)
        k = np.arange(MAX_GOALS + 1)
        M = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
        M[0, 0] *= 1 - lh * la * RHO; M[0, 1] *= 1 + lh * RHO; M[1, 0] *= 1 + la * RHO; M[1, 1] *= 1 - RHO
        return lh, la, M / M.sum()

    def price(self, home, away):
        lh, la, M = self.matrix(home, away)
        tot = np.add.outer(np.arange(MAX_GOALS + 1), np.arange(MAX_GOALS + 1))
        i, j = np.unravel_index(M.argmax(), M.shape)
        return {"xg_home": lh, "xg_away": la,
                "p_home_win": float(np.tril(M, -1).sum()), "p_draw": float(np.trace(M)), "p_away_win": float(np.triu(M, 1).sum()),
                "p_goals_over_2.5": float(M[tot > 2.5].sum()), "p_btts": float(M[1:, 1:].sum()),
                "likely_score": f"{i}-{j}"}
