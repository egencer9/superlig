"""Turn expected counts into market probabilities."""
import numpy as np
from scipy.stats import poisson, nbinom

MAXG = 10


def score_matrix(lh, la, rho=-0.06):
    """Dixon-Coles score matrix. Every corrected cell is clipped at 0 (as in predict.dc_scores) and the matrix is
    normalised by the sum of the clipped cells, so numerator and denominator use the same tau."""
    k = np.arange(MAXG + 1)
    M = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
    M[0, 0] *= max(1 - lh * la * rho, 0); M[0, 1] *= max(1 + lh * rho, 0)
    M[1, 0] *= max(1 + la * rho, 0); M[1, 1] *= max(1 - rho, 0)
    return M / M.sum()


def calibrated_matrix(lh, la, rho, T):
    """One calibrated score distribution for a match, from which every goal market is read.

    1. stretch the expected total (goals_k around goals_mu), 2. Dixon-Coles matrix, 3. rescale the home-win, draw and
    away-win regions so their sums equal the 1X2 temperature-scaled probabilities. Within each region the shape of the
    score distribution is kept, so 1X2, BTTS, over/under and correct score all describe the same matrix.
    """
    h, a = stretch_goals(lh, la, T.get("goals_k", 1.0), T.get("goals_mu", lh + la))
    M = score_matrix(float(h), float(a), rho)
    t1 = T.get("1x2", 1.0)
    if t1 != 1.0:
        lo, dg, up = np.tril(np.ones_like(M), -1), np.eye(len(M)), np.triu(np.ones_like(M), 1)
        p = np.array([(M * lo).sum(), np.trace(M), (M * up).sum()])
        q = temper(p[None, :], t1)[0]
        M = M * (lo * q[0] / p[0] + dg * q[1] / p[1] + up * q[2] / p[2])
    return M / M.sum()


def matrix_markets(M):
    """1X2, BTTS, goal lines and the likeliest score from a score matrix."""
    tot = np.add.outer(np.arange(MAXG + 1), np.arange(MAXG + 1))
    out = {"p_home": np.tril(M, -1).sum(), "p_draw": np.trace(M), "p_away": np.triu(M, 1).sum(),
           "p_btts": M[1:, 1:].sum()}
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        out[f"p_goals_over_{line}"] = M[tot > line].sum()
    i, j = np.unravel_index(M.argmax(), M.shape)
    out["likely_score"] = f"{i}-{j}"
    return out


def goal_markets(lh, la, rho=-0.06):
    """Uncalibrated goal markets from the raw expected goals."""
    return matrix_markets(score_matrix(lh, la, rho))


def nb_sf(line, mu, alpha):
    """P(X > line) for a negative binomial with mean mu and variance mu + alpha*mu^2."""
    mu = np.asarray(mu, dtype=float)
    if alpha <= 1e-6:
        return poisson.sf(np.floor(line), mu)
    n = 1 / alpha; p = n / (n + mu)
    return nbinom.sf(np.floor(line), n, p)


def fit_nb_alpha(y, mu):
    """Maximum-likelihood negative-binomial dispersion (variance mu + alpha*mu^2) of counts y around forecasts mu."""
    from scipy.optimize import minimize_scalar
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    ok = ~np.isnan(y) & ~np.isnan(mu) & (mu > 0); y, mu = y[ok], mu[ok]
    def nll(a):
        n = 1 / a
        return -nbinom.logpmf(y, n, n / (n + mu)).mean()
    return float(minimize_scalar(nll, bounds=(1e-4, 1.0), method="bounded").x)


def stretch_goals(lh, la, k, mu):
    """Widen (k > 1) or narrow the spread of expected total goals around mu, keeping each side's share.

    Replaces per-line temperature scaling of the goal lines: one parameter keeps every line (0.5 .. 4.5) consistent
    with a single score distribution. A temperature fitted on the 2.5 line made the 1.5 and 3.5 lines much worse.
    """
    lh, la = np.asarray(lh, float), np.asarray(la, float)
    t = lh + la; f = (t / mu) ** k * mu / t
    return lh * f, la * f


def fit_goal_stretch(lh, la, hg, ag):
    """Maximum-likelihood stretch exponent k (Poisson likelihood of total goals) and the centre mu."""
    from scipy.optimize import minimize_scalar
    lh, la, y = np.asarray(lh, float), np.asarray(la, float), np.asarray(hg, float) + np.asarray(ag, float)
    ok = ~(np.isnan(lh) | np.isnan(la) | np.isnan(y)); lh, la, y = lh[ok], la[ok], y[ok]
    mu = float((lh + la).mean())
    def nll(k):
        h, a = stretch_goals(lh, la, k, mu); return -poisson.logpmf(y, h + a).mean()
    return float(minimize_scalar(nll, bounds=(0.5, 3.0), method="bounded").x), mu


def nb_alpha(y, mu):
    """Method-of-moments dispersion from held-out predictions."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    ok = ~np.isnan(y) & ~np.isnan(mu)
    y, mu = y[ok], mu[ok]
    return float(max(((y - mu) ** 2 - y).sum() / (mu ** 2).sum(), 0.0))


def rps(p, outcome):
    """Ranked probability score for 1X2. p: (n,3) home/draw/away, outcome: 0/1/2."""
    p = np.asarray(p); o = np.zeros_like(p); o[np.arange(len(p)), outcome] = 1
    return float(np.mean(np.sum((np.cumsum(p, 1)[:, :2] - np.cumsum(o, 1)[:, :2]) ** 2, axis=1) / 2))


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def pois_dev(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    ok = ~np.isnan(y) & ~np.isnan(mu); y, mu = y[ok], mu[ok]
    return float(np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y - mu))))


def fit_rho(lh, la, hg, ag, grid=None):
    """Maximum-likelihood Dixon-Coles low-score correction from out-of-sample expected goals and actual scores."""
    lh, la = np.asarray(lh, float), np.asarray(la, float)
    hg, ag = np.asarray(hg, int), np.asarray(ag, int)
    grid = np.round(np.arange(-0.25, 0.151, 0.01), 2) if grid is None else grid
    ll = []
    for rho in grid:
        p = [score_matrix(h, a, rho)[min(x, MAXG), min(y, MAXG)] for h, a, x, y in zip(lh, la, hg, ag)]
        ll.append(np.sum(np.log(np.clip(p, 1e-12, 1))))
    ll = np.array(ll)
    return float(grid[ll.argmax()]), dict(zip(grid.tolist(), ll.tolist()))


# ---------------------------------------------------------------- bookmaker margin, calibration, staking
def devig_shin(odds):
    """Fair probabilities from decimal odds with Shin's method (rows = matches, columns = outcomes).

    Proportional normalisation leaves longshots overpriced (favourite-longshot bias); Shin's insider-trading
    model removes more of the margin from longshots. Rows with any missing or invalid odds give NaN.
    """
    O = np.atleast_2d(np.asarray(odds, float))
    out = np.full(O.shape, np.nan)
    ok = np.all(np.isfinite(O) & (O > 1), axis=1)
    if not ok.any():
        return out
    q = 1 / O[ok]; S = q.sum(1, keepdims=True)
    lo, hi = np.zeros((len(q), 1)), np.full((len(q), 1), 0.5)
    def probs(z): return (np.sqrt(z ** 2 + 4 * (1 - z) * q ** 2 / S) - z) / (2 * (1 - z))
    for _ in range(60):                                   # bisection on z so that probabilities sum to 1
        z = (lo + hi) / 2; s = probs(z).sum(1, keepdims=True)
        hi = np.where(s < 1, z, hi); lo = np.where(s < 1, lo, z)
    p = probs((lo + hi) / 2)
    out[ok] = p / p.sum(1, keepdims=True)
    return out


def temper(p, T):
    """Temperature scaling of a probability vector (last axis) or of binary probabilities (1-d input).

    T > 1 sharpens (fixes under-confidence), T < 1 flattens. Order of outcomes is preserved.
    """
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    if p.ndim == 1:
        return 1 / (1 + np.exp(-T * np.log(p / (1 - p))))
    z = p ** T
    return z / z.sum(-1, keepdims=True)


def fit_temperature(p, y, multiclass=True, grid=None):
    """Maximum-likelihood temperature. p: (n,k) with y in 0..k-1 when multiclass, else (n,) with y in {0,1}."""
    grid = np.round(np.arange(0.40, 3.001, 0.01), 2) if grid is None else grid
    p = np.asarray(p, float); y = np.asarray(y, int)
    best, bll = 1.0, np.inf
    for T in grid:
        q = temper(p, T)
        ll = -np.mean(np.log(q[np.arange(len(y)), y])) if multiclass else -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        if ll < bll: best, bll = float(T), ll
    return best


def kelly(p, odds, fraction=0.25, cap=0.05):
    """Fractional Kelly stake as a share of bankroll; 0 when the bet has no positive expected value."""
    p, o = np.asarray(p, float), np.asarray(odds, float)
    f = (p * o - 1) / (o - 1)
    return np.clip(np.nan_to_num(fraction * f, nan=0.0), 0, cap)


def cap_stakes(stakes, match, day, match_cap=0.05, day_cap=0.10):
    """Scale stakes down so that no match carries more than match_cap and no day more than day_cap of the bankroll.

    stakes: (n,) per-bet Kelly stakes; match, day: (n,) labels. Bets on the same match (1X2, over/under, BTTS) are
    correlated, so the per-bet 5% cap alone lets their risk add up.
    """
    s = np.asarray(stakes, float).copy(); match = np.asarray(match); day = np.asarray(day)
    for labels, cap in ((match, match_cap), (day, day_cap)):
        for g in np.unique(labels):
            i = labels == g; tot = s[i].sum()
            if tot > cap: s[i] *= cap / tot
    return s


def max_drawdown(pnl):
    """Largest peak-to-trough fall of the cumulative profit series (in stake units)."""
    eq = np.cumsum(np.r_[0.0, np.asarray(pnl, float)])
    return float((np.maximum.accumulate(eq) - eq).max())


# ---------------------------------------------------------------- corners: joint home/away distribution
CMAX = 30   # corner counts 0..30 per side and in total


def _nb_pmf_matrix(mu, alpha, kmax=CMAX):
    k = np.arange(kmax + 1); mu = np.atleast_1d(np.asarray(mu, float))[:, None]
    if alpha <= 1e-6:
        return poisson.pmf(k, mu)
    n = 1 / alpha
    return nbinom.pmf(k, n, n / (n + mu))


def corner_joint(lh, la, alpha_total, conc):
    """Joint distribution of home and away corners, shape (n, CMAX+1, CMAX+1).

    Home and away corners are negatively correlated (about -0.2 after the forecast is accounted for: when one side
    attacks, the other doesn't), so they are not modelled as independent counts. Instead:
      total ~ negative binomial(mean lh+la, dispersion alpha_total)
      home corners | total ~ beta-binomial(total, home share lh/(lh+la), concentration conc)
    """
    from scipy.stats import betabinom
    lh, la = np.atleast_1d(np.asarray(lh, float)), np.atleast_1d(np.asarray(la, float))
    PT = _nb_pmf_matrix(lh + la, alpha_total); p = (lh / (lh + la))[:, None]
    J = np.zeros((len(lh), CMAX + 1, CMAX + 1))
    for t in range(CMAX + 1):
        h = np.arange(t + 1)
        J[:, h, t - h] = PT[:, t:t + 1] * betabinom.pmf(h[None, :], t, p * conc, (1 - p) * conc)
    return J


def fit_corner_dispersion(lh, la, yh, ya):
    """Maximum-likelihood alpha_total and conc for corner_joint from out-of-sample forecasts and actual counts."""
    from scipy.optimize import minimize_scalar
    from scipy.stats import betabinom
    lh, la, yh, ya = (np.asarray(x, float) for x in (lh, la, yh, ya))
    ok = ~(np.isnan(lh) | np.isnan(la) | np.isnan(yh) | np.isnan(ya)); lh, la, yh, ya = lh[ok], la[ok], yh[ok], ya[ok]
    t = np.minimum(yh + ya, CMAX).astype(int); h = np.minimum(yh, t).astype(int)
    a = minimize_scalar(lambda a: -np.log(np.clip(_nb_pmf_matrix(lh + la, a)[np.arange(len(t)), t], 1e-12, 1)).mean(),
                        bounds=(1e-4, 0.5), method="bounded").x
    p = lh / (lh + la)
    lk = minimize_scalar(lambda lk: -betabinom.logpmf(h, t, p * np.exp(lk), (1 - p) * np.exp(lk)).mean(),
                         bounds=(0, 8), method="bounded").x
    return float(a), float(np.exp(lk))


TOTAL_LINES = (7.5, 8.5, 9.5, 10.5, 11.5, 12.5)
TEAM_LINES = (2.5, 3.5, 4.5, 5.5, 6.5)
HANDICAPS = (-2.5, -1.5, 1.5, 2.5)   # added to the home team's corners


def corner_markets(J):
    """Probabilities for every corner market from joint matrices J (n, CMAX+1, CMAX+1). Returns dict of arrays."""
    k = np.arange(CMAX + 1); tot = k[:, None] + k[None, :]; diff = k[:, None] - k[None, :]
    out = {"corners_home_exp": (J.sum(2) * k).sum(1), "corners_away_exp": (J.sum(1) * k).sum(1)}
    for line in TOTAL_LINES:
        out[f"p_corners_over_{line}"] = J[:, tot > line].sum(1)
    for line in TEAM_LINES:
        out[f"p_home_corners_over_{line}"] = J[:, k > line, :].sum((1, 2))
        out[f"p_away_corners_over_{line}"] = J[:, :, k > line].sum((1, 2))
    out["p_most_corners_home"] = J[:, diff > 0].sum(1)
    out["p_most_corners_draw"] = J[:, diff == 0].sum(1)
    out["p_most_corners_away"] = J[:, diff < 0].sum(1)
    for hc in HANDICAPS:
        out[f"p_corner_hcap_home_{hc:+}"] = J[:, diff + hc > 0].sum(1)
    return out
