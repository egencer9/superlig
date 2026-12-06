"""Leak-free pre-match features. Every feature for a match uses only matches played on earlier dates."""
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from load import BIG4

HALF_LIFE = 45          # team discipline half-life in matches (tuned on 2022-24 validation)
SHRINK_K = 12           # pseudo-matches of league average added to each team rate
SEASON_CARRY = 0.8      # share of a team rate kept over the summer
ELO_K, ELO_HFA, ELO_NEW = 20, 60, 1450
LEAGUE_WINDOW = 306     # rolling league average over roughly one season


class State:
    def __init__(self):
        self.w = 0.5 ** (1 / HALF_LIFE)
        # exponentially weighted SUMS (S_*) and weights (n, nf): rate = S / n is a bias-free weighted mean
        self.t = defaultdict(lambda: {"cf": 0.0, "ca": 0.0, "ff": 0.0, "fa": 0.0, "n": 0.0, "nf": 0.0, "played": 0})
        self.elo = defaultdict(lambda: ELO_NEW)
        self.seen = set()
        self.league = deque(maxlen=LEAGUE_WINDOW)
        self.league_fouls = deque(maxlen=LEAGUE_WINDOW)
        self.season = None
        self.season_tc = []

    # ---------- league level ----------
    def lg(self):
        return float(np.mean(self.league)) if self.league else 4.6

    def lg_season(self):
        # season-to-date mean shrunk toward the rolling mean (k = 45 matches, about 5 rounds)
        n = len(self.season_tc)
        return (sum(self.season_tc) + 45 * self.lg()) / (n + 45)

    def lg_fouls(self):
        return float(np.mean(self.league_fouls)) if self.league_fouls else 26.0

    # ---------- season boundary ----------
    def new_season(self, s):
        self.season, self.season_tc = s, []
        half = self.lg() / 2
        for tm, st in self.t.items():
            for key, prior, nk in (("cf", half, "n"), ("ca", half, "n"), ("ff", self.lg_fouls() / 2, "nf"), ("fa", self.lg_fouls() / 2, "nf")):
                if st[nk] > 0:
                    mean = SEASON_CARRY * st[key] / st[nk] + (1 - SEASON_CARRY) * prior
                    st[key] = mean * st[nk] * 0.5
            st["n"] *= 0.5; st["nf"] *= 0.5; st["played"] = 0
        for tm in list(self.elo):
            self.elo[tm] = 0.75 * self.elo[tm] + 0.25 * 1500

    # ---------- team rates ----------
    def rate(self, tm, key):
        st = self.t[tm]; half = self.lg() / 2 if key in ("cf", "ca") else self.lg_fouls() / 2
        n = st["n"] if key in ("cf", "ca") else st["nf"]
        return (st[key] + SHRINK_K * half) / (n + SHRINK_K) / half   # ratio to league average (1.0 = average)

    def features(self, home, away, date):
        eh, ea = self.elo[home], self.elo[away]
        e_home = 1 / (1 + 10 ** (-(eh + ELO_HFA - ea) / 400))
        played = self.t[home]["played"]
        return {
            "lg": self.lg(), "lg_season": self.lg_season(),
            "h_cf": self.rate(home, "cf"), "h_ca": self.rate(home, "ca"),
            "a_cf": self.rate(away, "cf"), "a_ca": self.rate(away, "ca"),
            "h_ff": self.rate(home, "ff"), "a_ff": self.rate(away, "ff"),
            "h_fa": self.rate(home, "fa"), "a_fa": self.rate(away, "fa"),
            "elo_home_p": e_home, "elo_lopsided": abs(e_home - 0.5),
            "big4": int(home in BIG4) + int(away in BIG4),
            "derby": int(home in BIG4 and away in BIG4),
            "new_team": int(home not in self.seen) + int(away not in self.seen),
            "phase": min(played / 34, 1.0), "month": date.month,
        }

    def update(self, r):
        for tm, cf, ca, ff, fa in ((r.home, r.hc, r.ac, r.hf, r.af), (r.away, r.ac, r.hc, r.af, r.hf)):
            st = self.t[tm]
            for key, x in (("cf", cf), ("ca", ca)):
                st[key] = self.w * st[key] + x
            st["n"] = self.w * st["n"] + 1
            if pd.notna(ff) and pd.notna(fa):
                for key, x in (("ff", ff), ("fa", fa)):
                    st[key] = self.w * st[key] + x
                st["nf"] = self.w * st["nf"] + 1
            st["played"] += 1
            self.seen.add(tm)
        # Elo with goal-difference multiplier
        eh, ea = self.elo[r.home], self.elo[r.away]
        e = 1 / (1 + 10 ** (-(eh + ELO_HFA - ea) / 400))
        s = 1.0 if r.hg > r.ag else 0.5 if r.hg == r.ag else 0.0
        mult = np.log(abs(r.hg - r.ag) + 1) + 1
        self.elo[r.home] += ELO_K * mult * (s - e); self.elo[r.away] -= ELO_K * mult * (s - e)
        self.league.append(r.tc); self.season_tc.append(r.tc)
        if pd.notna(r.hf) and pd.notna(r.af):
            self.league_fouls.append(r.hf + r.af)


def build(matches: pd.DataFrame, fixtures: pd.DataFrame | None = None):
    """Return (match features, fixture features, final state)."""
    st = State(); rows = []
    for date, day in matches.groupby("date", sort=True):
        if day.season.iloc[0] != st.season:
            st.new_season(day.season.iloc[0])
        feats = [st.features(r.home, r.away, date) for r in day.itertuples()]
        rows += [dict(idx=i, **f) for i, f in zip(day.index, feats)]
        for r in day.itertuples():
            st.update(r)
    F = pd.DataFrame(rows).set_index("idx").sort_index()
    out = matches.join(F)
    fx = None
    if fixtures is not None and len(fixtures):
        fx = fixtures.copy()
        fx = fx.join(pd.DataFrame([st.features(r.home, r.away, r.date) for r in fx.itertuples()], index=fx.index))
    return out, fx, st
