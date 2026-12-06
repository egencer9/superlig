# Recommendations after matchweek 13

Written 30 November 2026, after comparing `engine/output/interface.html` (built 28 Nov, 20:22) with the real matchweek 13 results.

Results, cards and corners came from ESPN. Beşiktaş–Galatasaray is counted as a final 1-1. ESPN still showed it in stoppage time, so its cards (5) and corners (3–1) are provisional.

## What the comparison showed

| | 1X2 favourite right | 1X2 log loss | Over 2.5 right | Over 2.5 log loss |
|---|---|---|---|---|
| Headline (calibrated odds) | **7/9** | **0.808** | **6/9** | 0.699 |
| Engine | 6/9 | 0.831 | 4/9 | 0.679 |
| Card Lab goals model | 6/9 | 0.869 | 4/9 | 0.683 |
| Season base rate | 3/9 | 1.015 | 6/9 | **0.648** |

- **Most corners:** right side in 8/9. Total corners missed by 2.87 per match, against 2.81 for the season average.
- **Cards, Over 4.5:** engine 3/9, Card Lab 6/9. Average miss: engine 2.22, Card Lab 2.04, season average 2.02.
- **Card bias:** in the 2026/27 backtest (108 matches) the engine averages 4.83 cards against 4.14 real. The gap is +0.69, about 3 standard errors. In the four previous seasons it was between −0.22 and +0.06.

Nine matches is a tiny sample. Only the card bias has enough matches behind it to act on.

## Recommendations, in order

### 1. Fix the card level in the engine
- Scale card forecasts by this season's actual ÷ predicted cards, shrunk toward 1, using only earlier matches.
- Choose the shrinkage on 2022/23–2025/26, not on this season (the README forbids tuning on the current one). Matches from January 2027 are then a clean test.
- Slow adaptation to this season's drop in cards is the likely cause, but that is untested.
- Until it's fixed, use the Card Lab for cards. It averaged 4.29 this week against 4.00 real; the engine averaged 4.84.

### 2. Save every forecast before kickoff
- `predictions_next.csv` is a single current-week file. Append each run to a `forecast_log.csv` with a timestamp.
- Add a small `score_week.py` that scores the log against results.
- Score only forecasts made before kickoff. The 28 Nov run included four matches that had already started.

### 3. Run later, with referees and fresh odds
- All nine referees were `TBA`, and the odds were from 27 Nov even for the 30 Nov matches.
- Rerun on matchday, or at least the evening before. Referees should help cards most.

### 4. Start filling in `corner_odds.csv`
- Corners are the engine's best lead. The 1,134-match backtest on most corners gives 0.884 log loss against 0.934 for the league average.
- Whether it's profitable can't be tested without logged prices.
- Prioritise most corners, handicaps and team corners. Skip totals.

### 5. Change the score headline
- The likeliest score was 1-1 in 8 of 9 matches, even for Eyüpspor–Başakşehir with a 68% away win.
- Lead with the favourite plus its likeliest score ("Away 68%, 0-2") and show 1-1 as secondary.

### 6. Show bias per season
- Add predicted vs actual cards, goals and corners by season to the Calibration tab. The pooled scores hid the card problem.

## Not worth the time

- **Better 1X2 and goals models:** the odds beat the engine over 1,136 matches. Keep them as the headline.
- **Staking:** keep it at 0. Both value picks won this week (Kocaelispor away at 3.78, derby under 2.5 at 2.54), but two picks don't change a closed gate.
- **Retuning on one week's results.**

Start with 1 and 2 together: the log shows whether the card fix works in real life.
