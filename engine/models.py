"""Models. Each predicts expected counts (rates) for six targets:
home goals, away goals, home cards, away cards, home corners, away corners.

- DixonColes: time-weighted Poisson team ratings (goals only).
- GBM: gradient-boosted trees with Poisson loss, one per target (scikit-learn).
- DeepNet: PyTorch multi-task network. A shared GRU reads each team's last 10 matches;
  team and referee embeddings plus the pre-match features join it; six Poisson heads.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import HistGradientBoostingRegressor

TARGETS = ["hg", "ag", "hcard", "acard", "hc", "ac"]
MARKET = ["mk_h", "mk_d", "mk_a", "mk_over"]


DEEP_MIN_COVERAGE = 0.05   # the deep network uses a feature only if at least 5% of its training rows have it


def feature_cols(F, market=False):
    return [c for c in F.columns if market or c not in MARKET]


# ---------------------------------------------------------------- Dixon-Coles
class DixonColes:
    def __init__(self, half_life_days=300, window_days=1500):
        self.hl, self.win = half_life_days, window_days

    def fit(self, m, asof):
        g = m[(m.date < asof) & (m.date >= asof - pd.Timedelta(days=self.win))]
        w = 0.5 ** ((asof - g.date).dt.days / self.hl)
        teams = sorted(set(g.home) | set(g.away)); idx = {t: i for i, t in enumerate(teams)}
        n, T = len(g), len(teams)
        X = np.zeros((2 * n, 2 * T + 2)); y = np.zeros(2 * n); ww = np.zeros(2 * n)
        for k, (h, a, hg, ag, wi) in enumerate(zip(g.home, g.away, g.hg, g.ag, w)):
            X[2 * k, 0] = 1; X[2 * k, 1] = 1; X[2 * k, 2 + idx[h]] = 1; X[2 * k, 2 + T + idx[a]] = 1; y[2 * k] = hg
            X[2 * k + 1, 0] = 1; X[2 * k + 1, 2 + idx[a]] = 1; X[2 * k + 1, 2 + T + idx[h]] = 1; y[2 * k + 1] = ag
            ww[2 * k] = ww[2 * k + 1] = wi
        # ridge-penalised Poisson (keeps promoted / sparse teams near average)
        res = sm.GLM(y, X, family=sm.families.Poisson(), freq_weights=ww).fit_regularized(alpha=0.002, L1_wt=0.0)
        p = np.asarray(res.params)
        self.const, self.home = p[0], p[1]
        self.att = dict(zip(teams, p[2:2 + T])); self.dfn = dict(zip(teams, p[2 + T:]))
        # unseen (promoted) teams: weaker than average
        self.att_new = np.percentile(list(self.att.values()), 25); self.dfn_new = np.percentile(list(self.dfn.values()), 75)
        return self

    def rates(self, home, away):
        lh = np.exp(self.const + self.home + self.att.get(home, self.att_new) + self.dfn.get(away, self.dfn_new))
        la = np.exp(self.const + self.att.get(away, self.att_new) + self.dfn.get(home, self.dfn_new))
        return lh, la

    def ratings(self):
        return pd.DataFrame({"attack": pd.Series(self.att).apply(np.exp), "defence": pd.Series(self.dfn).apply(np.exp)})


def dc_walk(m, test_idx, refit_days=28):
    """Dixon-Coles predictions for the rows in test_idx, refitting every refit_days."""
    t = m.loc[test_idx].sort_values("date")
    out = pd.DataFrame(index=t.index, columns=["hg", "ag"], dtype=float)
    model, fitted_at = None, None
    for i, r in t.iterrows():
        if model is None or (r.date - fitted_at).days >= refit_days:
            model, fitted_at = DixonColes().fit(m, r.date), r.date
        out.loc[i] = model.rates(r.home, r.away)
    return out


# ---------------------------------------------------------------- Gradient boosting
class GBM:
    def __init__(self, market=False, seed=0):
        self.market, self.seed = market, seed

    def fit(self, F, m):
        # drop columns with no data in this training window (e.g. xG before 2026/27)
        self.cols = [c for c in feature_cols(F, self.market) if F[c].notna().sum() > 50]; self.models = {}
        for tg in TARGETS:
            ok = m[tg].notna()
            mdl = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.03, max_iter=400, max_leaf_nodes=15,
                                                min_samples_leaf=60, l2_regularization=2.0, early_stopping=True,
                                                validation_fraction=0.15, n_iter_no_change=30, random_state=self.seed)
            mdl.fit(F.loc[ok, self.cols], m.loc[ok, tg]); self.models[tg] = mdl
        return self

    def predict(self, F):
        return pd.DataFrame({tg: self.models[tg].predict(F[self.cols]) for tg in TARGETS}, index=F.index)


# ---------------------------------------------------------------- Deep multi-task network
class DeepNet:
    def __init__(self, seeds=5, epochs=60, market=False, device="cpu"):
        self.seeds, self.epochs, self.market, self.device = seeds, epochs, market, device

    def _prep_x(self, F):
        X = F[self.cols].astype(float)
        miss = X.isna().astype(np.float32).values[:, self.miss_cols]
        Z = ((X - self.mu) / self.sd).fillna(0).clip(-6, 6).values.astype(np.float32)
        return np.concatenate([Z, miss], axis=1)

    def _ids(self, s, vocab):
        return np.array([vocab.get(x, 0) for x in s], dtype=np.int64)

    def fit(self, F, S, m):
        import torch
        torch.set_num_threads(4)
        # a feature that is almost always missing in training (xG exists only from 2026/27) would make its missing
        # flag a near-constant that flips at prediction time: an input pattern the network never learned from
        cov = F.notna().mean()
        self.cols = [c for c in feature_cols(F, self.market) if cov[c] >= DEEP_MIN_COVERAGE]
        X = F[self.cols].astype(float)
        self.mu, self.sd = X.mean(), X.std().replace(0, 1).fillna(1)
        self.miss_cols = [i for i, c in enumerate(self.cols) if X[c].isna().mean() > 0.01]
        teams = pd.concat([m.home, m.away]).value_counts(); self.tv = {t: i + 1 for i, t in enumerate(teams.index)}
        refs = m.referee.dropna().value_counts(); refs = refs[refs >= 5]; self.rv = {r: i + 1 for i, r in enumerate(refs.index)}
        Y = m[TARGETS].values.astype(np.float32); M = (~np.isnan(Y)).astype(np.float32); Y = np.nan_to_num(Y)
        self.base = np.log(np.nanmean(m[TARGETS].values, axis=0)).astype(np.float32)
        data = self._tensors(F, S, m.home, m.away, m.referee)
        n = len(F); cut = int(n * 0.85)  # chronological validation tail for early stopping
        self.nets = []
        for seed in range(self.seeds):
            torch.manual_seed(seed); np.random.seed(seed)
            net = _Net(data["x"].shape[1], len(self.tv) + 1, len(self.rv) + 1, S["sh"].shape[2], self.base)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
            best, best_state, bad = 1e9, None, 0
            tr = np.arange(cut); va = np.arange(cut, n)
            Yt, Mt = torch.tensor(Y), torch.tensor(M)
            for ep in range(self.epochs):
                net.train(); np.random.shuffle(tr)
                for b in range(0, len(tr), 256):
                    ix = tr[b:b + 256]
                    lam_log = net(*[d[ix] for d in data.values()])
                    loss = _pois(lam_log, Yt[ix], Mt[ix])
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
                net.eval()
                with torch.no_grad():
                    vl = _pois(net(*[d[va] for d in data.values()]), Yt[va], Mt[va]).item()
                if vl < best - 1e-4: best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
                else:
                    bad += 1
                    if bad >= 8: break
            net.load_state_dict(best_state)
            # brief refit on the full set (including the validation tail) at a low learning rate
            for g in opt.param_groups: g["lr"] = 3e-4
            net.train()
            for ep in range(3):
                for b in range(0, n, 256):
                    ix = np.arange(b, min(b + 256, n))
                    loss = _pois(net(*[d[ix] for d in data.values()]), Yt[ix], Mt[ix])
                    opt.zero_grad(); loss.backward(); opt.step()
            net.eval(); self.nets.append(net)
        return self

    def _tensors(self, F, S, home, away, ref):
        import torch
        return {"x": torch.tensor(self._prep_x(F)), "th": torch.tensor(self._ids(home, self.tv)),
                "ta": torch.tensor(self._ids(away, self.tv)), "rf": torch.tensor(self._ids(ref, self.rv)),
                "sh": torch.tensor(S["sh"]), "mh": torch.tensor(S["mh"]), "sa": torch.tensor(S["sa"]), "ma": torch.tensor(S["ma"])}

    def predict(self, F, S, home, away, ref):
        import torch
        data = self._tensors(F, S, home, away, ref)
        with torch.no_grad():
            preds = np.mean([np.exp(net(*data.values()).numpy()) for net in self.nets], axis=0)
        return pd.DataFrame(preds, index=F.index, columns=TARGETS)


def _pois(lam_log, y, mask):
    import torch
    l = torch.exp(lam_log) - y * lam_log
    return (l * mask).sum() / mask.sum()


def _Net(n_x, n_team, n_ref, n_seq, base):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(n_seq + 1, 32, batch_first=True)
            self.team = nn.Embedding(n_team, 6); self.ref = nn.Embedding(n_ref, 4)
            nn.init.normal_(self.team.weight, 0, 0.05); nn.init.normal_(self.ref.weight, 0, 0.05)
            self.xin = nn.Sequential(nn.Linear(n_x, 64), nn.GELU(), nn.Dropout(0.2))
            self.trunk = nn.Sequential(nn.Linear(64 + 32 * 2 + 6 * 2 + 4, 96), nn.GELU(), nn.Dropout(0.25),
                                       nn.Linear(96, 48), nn.GELU())
            self.head = nn.Linear(48, len(TARGETS))
            nn.init.zeros_(self.head.weight)
            self.head.bias.data = torch.tensor(base)

        def enc(self, s, mk):
            _, h = self.gru(torch.cat([s, mk.unsqueeze(-1)], dim=-1))
            return h[-1]

        def forward(self, x, th, ta, rf, sh, mh, sa, ma):
            z = torch.cat([self.xin(x), self.enc(sh, mh), self.enc(sa, ma), self.team(th), self.team(ta), self.ref(rf)], dim=1)
            return self.head(self.trunk(z))
    return Net()


# ---------------------------------------------------------------- corner ratings
def corner_frame(m):
    """Matches with corner counts, renamed so DixonColes rates corners: hg/ag = home/away corners."""
    c = m[m.hc.notna() & m.ac.notna()].copy()
    c["hg"], c["ag"] = c.hc, c.ac
    return c


def corner_walk(m, test_idx, refit_days=28):
    """Dixon-Coles-style corner ratings (team corner attack/defence, home edge, half-life 300 days) for the rows
    in test_idx, refitted every refit_days on earlier matches only. Columns hc, ac."""
    c = corner_frame(m)
    idx = [i for i in test_idx if i in c.index]          # rows without corner counts get NaN
    return dc_walk(c, idx, refit_days).rename(columns={"hg": "hc", "ag": "ac"}).reindex(test_idx)
