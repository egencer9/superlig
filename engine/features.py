"""Leak-free pre-match features + per-team match histories (for the sequence model).

Every feature for a match is computed only from matches played on earlier dates.
"""
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from data import BIG4, load_european_dates, load_cup_dates, load_coaches
from markets import devig_shin

# per-team stat streams: (name, home column, away column). "for" = the team's own value, "against" = opponent's.
STATS = [("g", "hg", "ag"), ("s", "hs", "as_"), ("st", "hst", "ast"), ("c", "hc", "ac"),
         ("f", "hf", "af"), ("k", "hcard", "acard"), ("xg", "hxg", "axg")]
ESPN_FEATURES = False   # possession and blocked-shot rates from ESPN box scores (real data only from 2024/25)
if ESPN_FEATURES:
    STATS += [("poss", "hposs", "aposs"), ("blk", "hblk", "ablk")]
SPARSE = ("xg", "poss", "blk")   # streams with short history: no data yet means unknown, not average
HALF_LIVES = {"short": 8, "long": 40}          # in matches
SEASON_CARRY = 0.7                              # share of a team's rate kept over the summer
SHRINK = 6                                      # pseudo-matches of league average in each rate
ELO_K, ELO_HFA, ELO_NEW, ELO_PROMOTED = 22, 65, 1500, 1440
REF_PSEUDO = 25                                 # pseudo-cards of shrinkage for referee factor
SEQ_LEN = 10                                    # matches per team history for the sequence model
SEQ_FIELDS = ["gf", "ga", "sf", "sa", "stf", "sta", "cf", "ca", "ff", "fa", "kf", "ka",
              "home", "opp_elo", "elo_exp", "res", "has_stats", "gap"]   # gap must stay last
EURO_REST = True        # rest days count the team's last European match, not only its last league match
CUP_REST = False        # rest days also count Turkish Cup matches (data/tff/cup.csv)
COACH_FEATURES = False  # coach_matches_h/a: league matches the current coach has had with the team (data/tff/coaches.csv)
COACH_CAP = 40
EURO_NEXT = False       # feature: days until the team's next European match (rotation before a big midweek game)


class Rolling:
    """Mean of the last n non-missing values, O(1) per update."""
    def __init__(self, n):
        self.q = deque(); self.n = n; self.s = 0.0
    def append(self, x):
        if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x): return
        self.q.append(float(x)); self.s += float(x)
        if len(self.q) > self.n: self.s -= self.q.popleft()
    def mean(self):
        return self.s / len(self.q) if len(self.q) > 20 else np.nan


class State:
    def __init__(self, euro=None, coaches=None):
        self.euro = {} if euro is None else euro   # team -> sorted datetime64[D] array of European (and cup) match dates
        self.coaches = {} if coaches is None else coaches   # (season, home, away) -> (home coach, away coach)
        self.coach, self.tenure = {}, defaultdict(int)      # team -> current coach, league matches under that coach
        self.w = {k: 0.5 ** (1 / h) for k, h in HALF_LIVES.items()}
        # sums S[team][hl][stat_for/against] and weights N[team][hl][stat]
        self.S = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.N = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self.elo = {}
        self.seen_season = defaultdict(set)
        self.last_date = {}
        self.played = defaultdict(int)
        self.hist = defaultdict(lambda: deque(maxlen=SEQ_LEN))
        self.lg = {k: Rolling(600) for k, _, _ in STATS}   # league per-team means
        self.ref = defaultdict(lambda: [0.0, 0.0, 0])            # cards, expected, matches
        self.season = None
        self.prev_teams, self.cur_teams = set(), set()

    def lg_mean(self, k):
        return self.lg[k].mean()

    def new_season(self, s):
        self.prev_teams, self.cur_teams = (self.cur_teams or self.prev_teams), set()
        self.season = s
        for tm in list(self.S):
            for hl in self.S[tm]:
                for key in list(self.S[tm][hl]):
                    n = self.N[tm][hl][key]
                    if n <= 0: continue
                    mean = self.S[tm][hl][key] / n
                    prior = self.lg_mean(key[:-1]) if key[-1] in "fa" else mean
                    if np.isnan(prior): prior = mean
                    newmean = SEASON_CARRY * mean + (1 - SEASON_CARRY) * prior
                    self.N[tm][hl][key] = n * 0.5
                    self.S[tm][hl][key] = newmean * n * 0.5
        for tm in self.elo:
            self.elo[tm] = 0.8 * self.elo[tm] + 0.2 * ELO_NEW
        self.played = defaultdict(int)

    def get_elo(self, tm):
        if tm not in self.elo:
            self.elo[tm] = ELO_PROMOTED if self.prev_teams else ELO_NEW
        return self.elo[tm]

    def rate(self, tm, hl, key):
        """Shrunk exponentially weighted mean, as a ratio to the league per-team mean."""
        base = self.lg_mean(key[:-1])
        if np.isnan(base) or base <= 0: return np.nan
        n = self.N[tm][hl][key]
        if n == 0 and key[:-1] in SPARSE: return np.nan
        return (self.S[tm][hl][key] + SHRINK * base) / (n + SHRINK) / base

    def ref_factor(self, ref):
        if not isinstance(ref, str): return np.nan, 0
        c, e, n = self.ref[ref]
        return (c + REF_PSEUDO) / (e + REF_PSEUDO), n

    def features(self, r):
        h, a = r.home, r.away
        eh, ea = self.get_elo(h), self.get_elo(a)
        p_elo = 1 / (1 + 10 ** (-(eh + ELO_HFA - ea) / 400))
        f = {"elo_h": eh, "elo_a": ea, "elo_diff": eh - ea, "elo_p": p_elo, "elo_lopsided": abs(p_elo - 0.5),
             "derby": int(h in BIG4 and a in BIG4), "big4": int(h in BIG4) + int(a in BIG4),
             "promoted_h": int(bool(self.prev_teams) and h not in self.prev_teams),
             "promoted_a": int(bool(self.prev_teams) and a not in self.prev_teams),
             "played_h": self.played[h], "played_a": self.played[a],
             "rest_h": self.rest(h, r.date), "rest_a": self.rest(a, r.date),
             "month": r.date.month}
        if COACH_FEATURES:
            ch = self.coaches.get((self.season, h, a), (None, None))
            for side, tm, c in (("h", h, ch[0]), ("a", a, ch[1])):
                if c is None:   # unknown (fixture not played yet, or no TFF data): the last known coach carries on
                    f[f"coach_matches_{side}"] = min(self.tenure[tm], COACH_CAP) if tm in self.coach else np.nan
                else:
                    f[f"coach_matches_{side}"] = min(self.tenure[tm], COACH_CAP) if self.coach.get(tm) == c else 0
        if EURO_NEXT:
            f["eu_next_h"], f["eu_next_a"] = self.euro_next(h, r.date), self.euro_next(a, r.date)
        for k, _, _ in STATS:
            f[f"lg_{k}"] = self.lg_mean(k)
            for hl in HALF_LIVES:
                for side, tm in (("h", h), ("a", a)):
                    f[f"{side}_{k}f_{hl}"] = self.rate(tm, hl, k + "f")
                    f[f"{side}_{k}a_{hl}"] = self.rate(tm, hl, k + "a")
        rf, rn = self.ref_factor(getattr(r, "referee", np.nan))
        f["ref_factor"], f["ref_n"] = rf, rn
        # bookmaker closing odds, margin removed with Shin's method. Present for history; for fixtures only if supplied.
        o3 = [getattr(r, c, np.nan) for c in ("o_h", "o_d", "o_a")]
        f["mk_h"], f["mk_d"], f["mk_a"] = devig_shin([o3])[0]
        f["mk_over"] = devig_shin([[getattr(r, "o_over", np.nan), getattr(r, "o_under", np.nan)]])[0, 0]
        return f

    def rest(self, tm, date):
        """Days since the team's previous match (league, or European when EURO_REST), capped at 30."""
        days = (date - self.last_date[tm]).days if tm in self.last_date else 30
        e = self.euro.get(tm)
        if EURO_REST and e is not None and len(e):
            d = np.datetime64(pd.Timestamp(date).date(), "D"); i = np.searchsorted(e, d) - 1   # strictly earlier days
            if i >= 0:
                days = min(days, int((d - e[i]).astype(int)))
        return min(days, 30)

    def euro_next(self, tm, date):
        """Days until the team's next European match after this one (scheduled in advance, so leak-free), capped at 14."""
        e = self.euro.get(tm)
        if e is None or not len(e):
            return 14
        d = np.datetime64(pd.Timestamp(date).date(), "D"); i = np.searchsorted(e, d, side="right")
        return 14 if i >= len(e) else min(int((e[i] - d).astype(int)), 14)

    def seq(self, tm, date):
        """Last SEQ_LEN matches of a team as a fixed (SEQ_LEN, fields) array, oldest first, zero padded."""
        out = np.zeros((SEQ_LEN, len(SEQ_FIELDS)), dtype=np.float32)
        mask = np.zeros(SEQ_LEN, dtype=np.float32)
        H = list(self.hist[tm])
        for i, row in enumerate(H[-SEQ_LEN:]):
            j = SEQ_LEN - len(H[-SEQ_LEN:]) + i
            v = row.copy(); v[-1] = min((date - row[-1]).days, 400) / 100.0  # gap: days ago
            out[j] = np.nan_to_num(np.array(v, dtype=np.float32)); mask[j] = 1
        return out, mask

    def update(self, r):
        h, a = r.home, r.away
        self.cur_teams |= {h, a}
        for tm, side in ((h, "h"), (a, "a")):
            for k, hc, ac in STATS:
                own, opp = (getattr(r, hc), getattr(r, ac)) if side == "h" else (getattr(r, ac), getattr(r, hc))
                if pd.isna(own) or pd.isna(opp): continue
                for hl, w in self.w.items():
                    for key, x in ((k + "f", own), (k + "a", opp)):
                        self.S[tm][hl][key] = w * self.S[tm][hl][key] + x
                        self.N[tm][hl][key] = w * self.N[tm][hl][key] + 1
        # history rows for the sequence model (scaled roughly to unit range)
        eh, ea = self.get_elo(h), self.get_elo(a)
        e = 1 / (1 + 10 ** (-(eh + ELO_HFA - ea) / 400))
        def val(x, s): return np.nan if pd.isna(x) else x / s
        for tm, side in ((h, 1), (a, 0)):
            g = (r.hg, r.ag) if side else (r.ag, r.hg)
            sh = (r.hs, r.as_) if side else (r.as_, r.hs)
            st = (r.hst, r.ast) if side else (r.ast, r.hst)
            co = (r.hc, r.ac) if side else (r.ac, r.hc)
            fo = (r.hf, r.af) if side else (r.af, r.hf)
            ka = (r.hcard, r.acard) if side else (r.acard, r.hcard)
            res = 1.0 if g[0] > g[1] else 0.5 if g[0] == g[1] else 0.0
            # missing stats become 0 in seq(); this flag tells the network a 0 there means "not recorded"
            has = float(pd.notna(co[0]) and pd.notna(sh[0]))
            self.hist[tm].append([val(g[0], 2), val(g[1], 2), val(sh[0], 12), val(sh[1], 12), val(st[0], 5), val(st[1], 5),
                                  val(co[0], 5), val(co[1], 5), val(fo[0], 14), val(fo[1], 14), val(ka[0], 3), val(ka[1], 3),
                                  float(side), ((ea if side else eh) - 1500) / 200, (e if side else 1 - e), res, has, r.date])
        # Elo with goal-difference multiplier
        s = 1.0 if r.hg > r.ag else 0.5 if r.hg == r.ag else 0.0
        mult = np.log(abs(r.hg - r.ag) + 1) + 1
        self.elo[h] = eh + ELO_K * mult * (s - e); self.elo[a] = ea - ELO_K * mult * (s - e)
        # league means (per team per match)
        for k, hc, ac in STATS:
            for c in (hc, ac):
                self.lg[k].append(getattr(r, c))
        # referee: actual cards vs league-average expectation
        if isinstance(r.referee, str) and pd.notna(r.hcard):
            lk = self.lg_mean("k")
            if not np.isnan(lk):
                rr = self.ref[r.referee]; rr[0] += r.hcard + r.acard; rr[1] += 2 * lk; rr[2] += 1
        ch = self.coaches.get((self.season, h, a), (None, None))
        for tm, c in ((h, ch[0]), (a, ch[1])):
            if c is None:
                if tm in self.coach: self.tenure[tm] += 1
            elif self.coach.get(tm) == c:
                self.tenure[tm] += 1
            else:
                self.coach[tm] = c; self.tenure[tm] = 1
        self.last_date[h] = self.last_date[a] = r.date
        self.played[h] += 1; self.played[a] += 1


def build(matches: pd.DataFrame, fixtures: pd.DataFrame | None = None, euro=None):
    """Returns (features for matches, sequences for matches, features for fixtures, sequences for fixtures, state).

    euro: European match calendar (data.load_european_dates()); loaded from data/current when None."""
    if euro is None:
        euro = load_european_dates()
        if CUP_REST:   # merge cup dates into the same midweek calendar
            for t, d in load_cup_dates().items():
                euro[t] = np.unique(np.concatenate([euro.get(t, np.array([], dtype="datetime64[D]")), d]))
    st = State(euro, load_coaches() if COACH_FEATURES else {}); rows, seqs = [], []
    for date, day in matches.groupby("date", sort=True):
        if day.season.iloc[0] != st.season:
            st.new_season(day.season.iloc[0])
        for r in day.itertuples():
            rows.append(dict(idx=r.Index, **st.features(r)))
            sh, mh = st.seq(r.home, date); sa, ma = st.seq(r.away, date)
            seqs.append((sh, mh, sa, ma))
        for r in day.itertuples():
            st.update(r)
    F = pd.DataFrame(rows).set_index("idx").loc[matches.index]
    order = {i: k for k, i in enumerate(F.index)}
    S = _stack(seqs)
    FX, SX = None, None
    if fixtures is not None and len(fixtures):
        fr, fs = [], []
        for r in fixtures.itertuples():
            fr.append(st.features(r)); sh, mh = st.seq(r.home, r.date); sa, ma = st.seq(r.away, r.date); fs.append((sh, mh, sa, ma))
        FX = pd.DataFrame(fr, index=fixtures.index); SX = _stack(fs)
    return F, S, FX, SX, st


def _stack(seqs):
    return {"sh": np.stack([s[0] for s in seqs]), "mh": np.stack([s[1] for s in seqs]),
            "sa": np.stack([s[2] for s in seqs]), "ma": np.stack([s[3] for s in seqs])}


if __name__ == "__main__":
    import time
    from data import load_matches, load_fixtures
    t = time.time(); m = load_matches(); fx = load_fixtures()
    F, S, FX, SX, st = build(m, fx)
    print(F.shape, S["sh"].shape, FX.shape, f"{time.time() - t:.1f}s")
    print(F.iloc[-1].round(3).to_dict())
    print(FX[["elo_h", "elo_a", "elo_p", "h_gf_long", "a_gf_long", "ref_factor"]].round(3))
