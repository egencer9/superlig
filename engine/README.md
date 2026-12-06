# Süper Lig Engine

Forecasts for every Süper Lig fixture: result, goals, both teams to score, likeliest score, cards and corners. It also simulates the rest of the season. Three models (Dixon-Coles, gradient boosting and a PyTorch deep network) are averaged into one ensemble.

Next to the forecasts it shows background info: every team's European matches, its squad and player stats, and a playstyle vector that places each team on a style map (see [Background info and playstyle](#background-info-and-playstyle)). The models don't use any of it.

It is separate from the card model in `src/` (see the main `README.md`). Neither pipeline reads the other's output.

## Weekly routine

Run from the project root with the virtual environment (`.venv/bin/python`, or activate it first).

> **Info:** the weekly order is `fetch_info.py`, then `playstyle.py`, then `predict.py`, then `export_dashboard.py`.

1. **Connect a VPN** if you're on a Turkish ISP. football-data.co.uk is blocked there and returns an HTML page instead of a CSV.
2. **Download new data:** `python engine/fetch.py`. This updates `data/fd/T1_2627.csv` and `data/current/fd_fixtures.csv`.
3. **Set the coming matchweek** in `data/current/fixtures_next.csv`, the same file the card model uses. Add referees once they're appointed; they improve the card and corner forecasts.
   Optional: type this week's corner prices from your bookmaker into `data/current/corner_odds.csv` (see [Corners](#corners)). Each run logs them, which builds the history a corner backtest needs.
4. **Download background info:** `python engine/fetch_info.py`. It gets European matches, squads and per-match team stats from ESPN and takes about 2 minutes the first time, then only fetches new matches. Optional: the forecasts run without it.
5. **Playstyle vectors:** `python engine/playstyle.py`. Takes a few seconds.
6. **Forecast:** `python engine/predict.py`. Takes about 30 seconds.
7. **Optional, retest the models:** `python engine/evaluate.py`. Takes about a minute and a half. Run it before `predict.py` after any code change: `predict.py` takes its calibration and betting gate from its output.
8. **Update the dashboard:** `python engine/export_dashboard.py`. It writes the dashboard JSON and the local page `engine/output/interface.html` (open it in a browser). Then ask Claude to upload `engine/output/dashboard/*.json` to the Süper Lig Engine artifact.

## Folder layout

```
engine/
  README.md             this file
  fetch.py              downloads the current season and upcoming odds from football-data.co.uk
  fetch_info.py         downloads European matches, squads and per-match team stats from ESPN
  fetch_tff.py          slow one-off download of coaches and Turkish Cup dates from the TFF archive (data/tff/)
  info.py               European-match and key-player context for each fixture (info only)
  playstyle.py          playstyle feature engineering: one vector per team, clusters, style map, similar teams
  data.py               loads all seasons into one match table, attaches referees, reads fixtures
  features.py           pre-match features and each team's last-10-match history
  models.py             Dixon-Coles, gradient boosting and the deep network
  markets.py            turns expected counts into probabilities; scoring, Shin margin removal, temperature calibration, Kelly
  predict.py            trains on everything, forecasts the next matchweek, simulates the season
  evaluate.py           walk-forward test against bookmakers' closing odds
  export_dashboard.py   writes the dashboard's data files and the local page
  interface.py          builds output/interface.html: forecasts vs odds, season, model vs market, calibration, backtest
  output/
    predictions_next.csv   next matchweek, every market
    simulation.csv         each team's expected points and chance of every final position
    team_ratings.csv       Elo, attack, defence and style rates
    engine_results.json    all of the above in one file
    eval.json              test scores, betting backtest, calibration
    eval_predictions.csv   every test-match prediction from every model
    playstyle.csv          each team's style vector (z-scores), raw values, cluster, map position, most similar teams
    playstyle.json         the same plus feature descriptions, principal-component loadings and the team-by-team similarity matrix
    interface.html         self-contained local page (no internet needed)
    dashboard/             JSON files uploaded to the dashboard
```

The engine reads these inputs outside its own folder:

| File | What it is |
|---|---|
| `data/fd/T1_<season>.csv` | football-data.co.uk, 2005/06–2026/27 |
| `data/tff/referees_hist.csv` | referees for 2023/24–2025/26 from TFF match reports |
| `data/current/season_2627_tff.csv` | this season's referees, shared with the card model |
| `data/current/fixtures_next.csv` | the matchweek to forecast, shared with the card model |
| `data/current/fd_fixtures.csv` | football-data's upcoming matches with the latest odds and kick-off times (`fetch.py`); compared with the forecasts |
| `data/current/corner_odds.csv` | optional: corner prices typed in by hand (one row per selection) |
| `data/current/corner_odds_log.csv` | written by `predict.py`: every corner price entered, with the model's probability at the time |
| `data/current/season_2627_fixtures.csv` | all 306 fixtures of 2026/27 for the simulation |
| `data/current/european_2627.csv` | every UEFA match of every Süper Lig team in 2026/27, qualifiers included, played and upcoming (`fetch_info.py`) |
| `data/current/players_2627.csv` | squads with this season's league stats: apps, goals, assists, shots, cards, fouls, saves (`fetch_info.py`) |
| `data/current/espn_stats_<season>.csv` | one row per team per league match: possession, passes, tackles, clearances, offsides and more (`fetch_info.py`) |
| `data/current/european_wiki_0609.csv` | 60 UEFA Cup / Intertoto matches of 2006–09 that ESPN lacks, from Wikipedia |
| `data/tff/coaches.csv` | both coaches of every league match 2007/08–2026/27, with TFF and football-data club names (`fetch_tff.py`; 82–99% of matches per season) |
| `data/tff/cup.csv` | Turkish Cup match dates 2006/07–2025/26 (group stages from 2024/25 missing) (`fetch_tff.py`) |

## Data

- **Matches:** 6,834 from football-data.co.uk. Results and bookmaker odds cover every season since 2005/06. Three kinds of odds are loaded: market-average closing odds (`o_*`), market-average odds from before the close (`op_*`, where a bet could actually be placed) and Pinnacle closing odds (`ps_*`, the sharpest benchmark; missing from part of 2025/26 onward). Best-available odds (`mx_*`) are loaded but not used for testing: they add up to less than 1 in about a quarter of matches, so they're stale quotes nobody could actually bet. Shots, shots on target, corners, fouls and cards start in 2017/18. xG exists only for 2026/27. Team names follow football-data spelling (`Besiktas`, `Buyuksehyr`); `data.py` maps them to TFF spelling for display.
- **Referees:** 1,019 matches from 2023/24–2025/26, scraped from TFF match reports and matched to football-data rows by date, score and team names. Card totals agree with football-data in 85% of them. 2026/27 referees come from `season_2627_tff.csv`. There are no referees before 2023/24.
- **Cards:** football-data counts. These can differ by one from TFF in some matches.

## Features

Every feature for a match uses only matches played before it, so the tests don't see the future.

- **Team rates:** goals, shots, shots on target, corners, fouls, cards and xG, each for and against. Each is a weighted average over recent matches, measured over two windows (half-lives of 8 and 40 matches), shrunk toward the league average and expressed relative to it.
- **Elo:** with a home edge and a goal-difference multiplier. Ratings move 20% back toward average each summer.
- **Context:** rest days (since the last league or European match), month, big-4 involvement, derbies, promoted teams and a referee card factor (cards shown against expected, shrunk).
- **Odds:** bookmaker probabilities (margin removed with Shin's method) are features only in the "+ odds" test variants. The forecasts don't use them.
- **Sparse features:** the deep network skips any feature that fewer than 5% of its training rows have (`DEEP_MIN_COVERAGE`). Today that's xG: it's almost always missing in training, so its missing flag would flip at prediction time.
- **Sequences:** each team's last 10 matches feed the deep network.

## Models

| Model | What it predicts | How |
|---|---|---|
| Dixon-Coles | goals | Time-weighted Poisson attack and defence ratings with a home edge (half-life 300 days), refit every 28 days in testing |
| Gradient boosting | goals, cards, corners for each side | One Poisson-loss scikit-learn model per target |
| Corner ratings | corners | The Dixon-Coles method applied to corner counts: each team's corner attack and defence plus a home edge, refit every 28 days in testing |
| Deep network | the same six counts at once | A GRU reads each team's last 10 matches. Team and referee embeddings and the features join it. Six Poisson outputs, averaged over 5 training runs. |
| Ensemble | all | Goals: Dixon-Coles, gradient boosting and the deep network. Corners: the deep network and the corner ratings (they beat gradient boosting + deep network in the corner tests). Cards: gradient boosting and the deep network. |
| Calibration | 1X2 and goal lines | The raw ensemble is too cautious. 1X2: temperature scaling (about 1.25, fitted on out-of-sample predictions). Goal lines: the spread of expected total goals is stretched (exponent `goals_k` about 1.2 around the average), so every line from 0.5 to 4.5 moves consistently. A temperature fitted on the 2.5 line and applied to all lines made Over 1.5 and 3.5 much worse (1.5 log loss 0.564 vs 0.527). BTTS is left raw because calibrating it didn't help. |

`markets.py` turns expected counts into probabilities. Goals use a Dixon-Coles score matrix, which gives 1X2, double chance, Over/Under 0.5–4.5, both teams to score and exact scores. Its low-score correction is fitted from data: 0-0 and 1-1 happen a little more often than independent goal counts suggest.

**Why so many 1-1s:** 1-1 is the most common real score (12% of test matches). It's the single likeliest score whenever both sides expect between 1 and 2 goals, which covers most fixtures. Even so, the top score has only about a 12% chance. The forecasts therefore show the top 3 scores and the likeliest score for each result (home win, draw, away win). Cards use a negative binomial whose spread is fitted on the ensemble's out-of-sample errors. Corners use a joint home/away model, described under [Corners](#corners).

**Best estimate for results and goals:** the page's headline 1X2 and Over/Under 2.5 probabilities aren't the engine's. They come from the latest average odds: the margin is removed with Shin's method, then a temperature fitted on past opening odds (from 2017/18) corrects the remaining favourite–longshot bias. This was the most accurate forecast in testing. The engine's own probabilities are shown next to them as a second opinion.

## How good it is

The test is walk-forward: each season from 2023/24 to now was predicted by models trained only on earlier seasons, 1,136 matches in all. 2022/23 is also predicted, but only to fit the first test season's calibration, and isn't scored. Matches from 1 January 2027 on are a holdout: no score includes them until `evaluate.py --final` is run, once, to test the final settings. Market probabilities have the margin removed with Shin's method. Lower is better in every column.

| Model | 1X2 log loss | 1X2 RPS | O/U 2.5 log loss | Cards deviance | Corners deviance |
|---|---|---|---|---|---|
| Pinnacle closing odds (857 matches) | **0.932** | **0.181** | 0.662 | – | – |
| Average closing odds | 0.936 | 0.184 | **0.661** | – | – |
| Average opening odds | 0.942 | 0.186 | 0.669 | – | – |
| Calibrated ensemble + odds blend | 0.945 | 0.187 | 0.663 | – | – |
| Opening odds, calibrated (best estimate) | 0.939 | 0.185 | 0.669 | – | – |
| Ensemble, calibrated | 0.966 | 0.193 | 0.670 | **1.524** | **1.139** |
| Ensemble, raw | 0.968 | 0.194 | 0.670 | **1.524** | **1.139** |
| Deep network | 0.969 | 0.195 | 0.671 | 1.526 | 1.141 |
| Gradient boosting | 0.968 | 0.194 | 0.675 | 1.538 | 1.185 |
| Dixon-Coles | 0.982 | 0.199 | 0.678 | – | – |
| League average | – | – | – | 1.549 | 1.161 |

- **There's no edge over the market in results or goals.** The model loses to closing odds by 0.030 log loss per match (t = 4.6), and to opening and Pinnacle odds too. When model and market are combined, the model's weight is about 0 or negative (p > 0.2), so it adds nothing the market doesn't already know. Its disagreements with the market don't predict results (edge slope −0.15 ± 0.27; 1 would mean the model is right when it disagrees).
- **The betting backtest loses.** It places one bet per match and market at opening odds, on the outcome with the highest expected value if that is above 5%:
  - The calibrated ensemble returned −12% on 1X2 and +0.6% on Over/Under 2.5 (95% interval −8% to +10%).
  - Its bets got worse prices than the de-vigged closing line by 5–7% on average (closing-line value), and only about 20% beat it. Positive closing-line value is the most reliable sign of a real edge.
  - The uncalibrated ensemble did worse (−28% on 1X2). It was too cautious, so it kept backing longshots, which are the most overpriced bets: backing every away team at closing odds loses 22%.
- **Betting gate:** `evaluate.py` writes a per-market gate to `eval.json`. It opens only with positive closing-line value (95% interval above 0) and positive ROI over at least 200 bets. Both markets are closed, so `predict.py` sets every suggested stake to 0. The value checks are still shown, as information.
- **Calibrated opening odds:** better than the raw opening odds (−0.0035 log loss per match, t = −2.2) and far better than the engine (by 0.027). They correct the bookmakers' own bias, so they don't produce bets: none clear the margin plus 5%.
- **Cards:** deviance beats the league average by 1.6%. On the Over 4.5 line the gain isn't significant. There are no historical card odds.
- **Corners:** see [Corners](#corners).
- **Value-check flags:** a value check above 15% EV is marked "implausible edge" and never staked, because large disagreements with the market have usually meant the model is missing team news. Matches that have kicked off get no picks.
- **Calibration:** the raw ensemble is too cautious (calibration slope 1.26 for home wins, 1.39 for away wins, 1.52 for Over 2.5; 1 is perfect). After calibration the slopes are 0.90–1.03.
- **Deep network noise:** retraining the network from a different random start moves its 1X2 log loss by about ±0.004. Treat smaller differences between versions as noise.

## Corners

Corners are where the engine is strongest relative to a naive baseline, and probably where bookmakers are least sharp.

**How corners are forecast:**
- **Expected corners** for each side are the average of the deep network and the corner ratings.
- **Home and away corners aren't independent.** Their correlation is about −0.2 after the forecast is accounted for, and it's stable every season: when one side attacks, the other doesn't. Independent counts would misprice "most corners" and handicaps.
- So the joint distribution is built in two steps:
  - total corners follow a negative binomial with very little spread (`alpha_total` about 0.014);
  - the total is split between the teams by a beta-binomial around the expected home share (concentration about 15).
- Both parameters are fitted on out-of-sample forecasts (`markets.corner_joint`, `fit_corner_dispersion`).
- **Markets covered:** total over/under 7.5–12.5, each team over/under 2.5–6.5, most corners (home / equal / away), and corner handicaps −2.5, −1.5, +1.5 and +2.5 for the home team.

**How well it does** (log loss over 1,134 test matches; lower is better):

| Market | Ensemble | League average |
|---|---|---|
| Home corners over 4.5 | **0.668** | 0.693 |
| Away corners over 4.5 | **0.650** | 0.684 |
| Most corners (3-way) | **0.884** | 0.934 |
| Home −1.5 handicap | **0.637** | 0.683 |
| Total over 9.5 | **0.689** | 0.693 |

The forecast correlates with each team's corners at about 0.27, but with total corners at only 0.07. So team corners, most corners and handicaps carry the signal, while totals are barely better than the league average.

**How the setup was chosen:** design choices were made on 2022/23–2023/24 and confirmed once on 2024/25–2026/27. On the confirmation seasons the joint score improved from 4.656 to 4.624 against the previous setup (gradient boosting + deep network, independent counts).

**Corner odds:** there's no free source of historical corner odds, so profitability can't be tested yet. To start building that history, enter this week's prices in `data/current/corner_odds.csv`, one row per selection:

```
date,home,away,market,line,selection,odds,bookmaker
2026-11-29,Fenerbahçe,Erzurumspor FK,handicap,-1.5,home,1.60,MyBook
2026-11-29,Fenerbahçe,Erzurumspor FK,most,,home,1.30,MyBook
2026-11-29,Fenerbahçe,Erzurumspor FK,home,4.5,over,1.40,MyBook
```

- **Fields:**
  - `market` is one of `total`, `home`, `away`, `most`, `handicap`.
  - `line` is the corner line, or the home team's handicap; leave it empty for `most`.
  - `selection` is `over`/`under`, `home`/`draw`/`away` for most corners, or `home`/`away` for handicaps.
  - Team names use the TFF spelling, as in `fixtures_next.csv`.
- **What happens:** `predict.py` shows the model probability, fair odds and EV for each price on the page. It appends every price to `corner_odds_log.csv`.
- **Stakes:** nothing is staked. After a season or so of logged prices and results, the log can be backtested like the 1X2 market, with a gate of its own.

**TFF data:** TFF match reports have starting XIs, substitutes, goal and card minutes, substitutions and the head coach, but no corners or shots. Lineup-based features (regular starters missing, coach changes) are possible later. Corner counts come from football-data (from 2017/18).

## Season simulation

`predict.py` plays out the remaining fixtures 20,000 times, using the ensemble's expected goals per match. Each simulated season also gets a random strength shift per team (8%), so the chances aren't overconfident. `simulation.csv` gives expected points, title, top-4 and bottom-3 chances, and the full chance of every final position.

Scores are drawn from the same Dixon-Coles distribution used to price matches (low-score correction included, by rejection sampling). Ties are broken as in the Süper Lig rules: head-to-head points, head-to-head goal difference and head-to-head goals among all the tied teams, then overall goal difference and goals scored. "Bottom 3" doesn't assume this season's relegation count.

## Background info and playstyle

None of this feeds the forecast models, so it can't change a forecast. Every step skips itself quietly if its input files are missing.

### European matches and players (`fetch_info.py`, `info.py`)

- **Source:** ESPN's public API (`site.api.espn.com`). It has no key and isn't blocked in Turkey. Team names are mapped to football-data spelling in `info.py` (`ESPN_FD`).
- **European matches:** Champions League, Europa League and Conference League, qualifiers included. Dates are Istanbul time. A two-legged tie decided on penalties shows the score after extra time.
- **Players:** league stats only (European and cup matches aren't counted). ESPN's injury list for the Süper Lig is currently empty, so `injury` is usually blank. Treat that as unknown, not as fit.
- **In `predictions_next.csv`:** for each side (`home_…`, `away_…`): `euro_last` and `euro_days_since` (the last European match before the fixture and how many days earlier), `euro_next` and `euro_days_until`, `top_scorer`, `top_assist`, `most_booked`, `sent_off`, `injured`, `squad_size` (players used) and `avg_age` (weighted by appearances).
- **Run alone:** `python engine/info.py` prints every team's summary and next week's European context.

### Playstyle vectors (`playstyle.py`)

Each team becomes a vector of up to 27 style features in five groups:

| Group | Features |
|---|---|
| Ball | possession, passes, pass accuracy, pass tempo (passes per 1% possession) |
| Attack | directness (shots per 100 passes), shots, share on target, xG per shot, corners won, offsides, goals, share of goals before half-time |
| Defence | shots, corners and goals conceded, opponent pass accuracy allowed, PPDA-style pressing (opponent passes per tackle or foul), tackles, tackle success, clearances |
| Discipline | fouls committed, fouls won, cards |
| Squad | appearance-weighted age, share of appearances by non-Turkish players, top scorer's share of goals, players used per match |

How a value is built:

1. Every match gives the team's figure and its opponent's.
2. **Opponent adjustment:** goals, shots, corners, fouls, possession and passes are corrected by how far the opponent's usual figure sits from the league average.
3. **Weighting:** a time-weighted average with a half-life of 12 matches. Last season's matches count half as much. The result is shrunk toward the league average by 3 pseudo-matches.
4. **Standardising:** each feature is z-scored across this season's teams (0 = league average, ±1 = one standard deviation). This is the full vector, the `z_…` columns.
5. **Removing strength:** strong teams shoot more, keep the ball more and concede less whatever their style. So the part of each feature explained by goal difference per match is regressed out and the rest is re-standardised. This is the style vector (`s_…` columns). Goal difference itself is kept as `strength`.

On top of the style vector:

- **Clusters:** k-means groups the teams, picking 3–6 groups by silhouette score. Each group is described in words by its most extreme features. With only 18 teams the groups overlap (silhouette about 0.13), so read them as tendencies, not types.
- **Style map:** the first two principal components. The first is usually possession and passing against direct, physical play.
- **Similar teams:** cosine similarity gives each team's two nearest teams and its opposite.

`--asof YYYY-MM-DD` uses only matches before that date, so the vectors can be added as leak-free model features later. That would need ESPN stats for past seasons, via `python engine/fetch_info.py --season 2025 2024 …`, and a fresh `evaluate.py` run to prove they help.

Possession, passing, tackling and offsides come only from ESPN (this season, plus last season if fetched). Shots, corners, fouls and cards come from football-data. xG per shot exists only for this season.

## Settings worth knowing

| Where | Setting | Value |
|---|---|---|
| `features.py` | `HALF_LIVES` | 8 and 40 matches |
| `features.py` | `SEASON_CARRY` | 0.7 of a team's rate kept over the summer |
| `features.py` | `SHRINK`, `REF_PSEUDO` | 6 matches and 25 cards of league average |
| `models.py` | `DixonColes(half_life_days=300)` | match weight halves every 300 days |
| `predict.py` | low-score correction (rho) | fitted on the ensemble's out-of-sample predictions in `eval_predictions.csv`; currently −0.08. `evaluate.py` scores with a fixed −0.06 so its test stays leak-free. |
| `predict.py` | calibration | fitted on the same out-of-sample predictions: 1X2 temperature and the goal-spread exponent `goals_k`. In `evaluate.py` each test season uses values fitted only on earlier seasons. |
| `predict.py` | card dispersion | negative-binomial alpha fitted by maximum likelihood on the ensemble's out-of-sample card forecasts (also per test season in `evaluate.py`). The league-average baselines for cards and corners get their own dispersion. |
| `features.py` | `EURO_REST` | on: rest days count the team's last European match (`fetch_info.py --european-history 2006 2024` for past seasons) |
| `features.py` | `EURO_NEXT`, `ESPN_FEATURES` | off: days to the next European match, and ESPN possession / blocked-shot rates. Both were tested and didn't help (Nov 2026). |
| `features.py` | `COACH_FEATURES`, `CUP_REST` | off: league matches of the current coach (capped at 40), and cup matches in rest days. Tested 29 Nov 2026: 1X2 log loss +0.001 for each, cards slightly worse, so neither is used. |
| `evaluate.py` | `EDGE` | 5% edge needed to place a backtest bet (also used for the value check in `predict.py`) |
| `evaluate.py` | `HOLDOUT_START` | 2027-01-01: matches from then on are scored only with `--final` |
| `evaluate.py` | `MIN_GATE_BETS` | 200 backtest bets needed before the betting gate can open |
| `models.py` | `DEEP_MIN_COVERAGE` | 5%: features rarer than this in training are skipped by the deep network |
| `markets.py` | `kelly()` | quarter Kelly, capped at 5% of the bankroll |
| `predict.py` | `MAX_PLAUSIBLE_EV` | 15%: value checks above this are flagged "implausible edge" and never staked |
| `evaluate.py` | `MKT_CAL_FROM` | 2017/18: first season used to calibrate the opening odds |
| `markets.py` | `CMAX`, `TOTAL_LINES`, `TEAM_LINES`, `HANDICAPS` | corner count range and the corner lines priced |
| `predict.py` | `--sims`, `--seeds` | 20,000 seasons, 5 network runs |
| `playstyle.py` | `HALF_LIFE`, `PRIOR_WEIGHT`, `SHRINK` | 12 matches, 0.5, 3 pseudo-matches |

These are sensible defaults and weren't tuned. Tune any of them against `evaluate.py`, never against this season's results.

## Limits

- No proven edge over bookmaker odds in any market that can be tested. Don't stake real money on the value checks while the betting gate is closed.
- No injuries, suspensions, lineups or transfers in the models. Players and European matches are shown as information only.
- Before 2017/18 there are no card or corner data, and before 2023/24 no referees.
- xG covers only this season, so it carries little weight yet.
- LightGBM needs `libomp`, which isn't installed, so gradient boosting uses scikit-learn instead.

## Troubleshooting

- **`fetch_info.py` prints WARNING lines:** some ESPN requests failed. Files whose download failed keep their last good copy. Rerun it. Match stats already saved aren't fetched again.
- **A team has no info or appears under an ESPN spelling:** add the name to `ESPN_FD` in `info.py`.

- **`fetch.py` says "did not return a CSV":** the site is blocked. Connect the VPN and retry.
- **A team shows up twice or isn't recognised:** football-data and TFF spell names differently. Add the mapping to `DISPLAY` or `ALIAS` in `data.py`.
- **A new season:** add its football-data file to `data/fd/`, update `CUR` in `fetch.py` and `predict.py`, and rebuild `season_<yy><yy>_fixtures.csv` from TFF.
