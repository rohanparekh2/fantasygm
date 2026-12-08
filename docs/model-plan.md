# Projection model plan: basketball and football

Status: plan, not yet built. Football v1 (`data/nflmodel.py`) exists and is the starting point for
football. Basketball still uses the simple per-game blend in `data/nba.py`.

## Principles

1. **Project stats, not fantasy points.** Each sport has one projection engine that outputs, for
   every player and every game, a distribution of box-score stats (minutes, FGA, FGM, rebounds;
   targets, carries, yards, TDs). League scoring is applied afterward. The same projections then
   serve 9-cat, most-categories, other category sets, and points leagues in basketball, and
   standard, half PPR, full PPR and any custom scoring in football.
2. **Built from raw data, not platform projections.** Box scores and schedules come from nba_api
   and nflverse. Platforms supply only rosters, scoring settings, injury statuses and transactions.
   Platform projections are kept only as a benchmark to beat.
3. **Game by game.** A player's week is the sum of his individual games, each with its own
   opponent, rest, venue and injury situation. Weekly totals and category odds come from simulating
   those games.
4. **Uncertainty is part of the model.** Projections carry calibrated spreads (game-to-game luck
   plus projection error), which also fixes today's overconfident playoff odds.
5. **Every component has to earn its place in a backtest.** It's added only if it improves accuracy
   on seasons it wasn't tuned on, and an ablation shows what it contributes. The results are kept
   in a generated report (`docs/model-report.md`).
6. **Read the league's scoring before saying anything.** Every suggestion is computed under the
   league's actual rules. Rules the model doesn't cover are shown to the user, not silently ignored.

## 1. Shared foundation (build first)

### 1.1 Data layer
- A cache of raw game-level tables (`.cache/<sport>/*.parquet`) with incremental daily updates.
- Basketball: 2021-22 through the current season. Football: 2019 through now.
- Every row carries the time it became known, so a backtest can ask what was known before a game.

### 1.2 Point-in-time backtests
Projections for a past game use only data available before it started. That includes the injury
report as it stood before the game, not who actually played. Football v1's backtest is told who
played, which flatters it a little; v2 removes that.

### 1.3 Metrics
- **Per stat, per game:** mean absolute error (MAE), root mean squared error (RMSE), bias, and
  minutes error.
- **Fantasy level:** points error under standard, half PPR and full PPR (and the league's own
  scoring). For category leagues, weekly category-total error, weighted by how much each category
  swings matchups.
- **Calibration:** do 80% intervals contain the result 80% of the time? Probability integral
  transform (PIT) histograms check the full distribution.
- **Matchup level:** Brier score and a reliability curve for weekly win probabilities, using
  synthetic head-to-head weeks built from real player-weeks. This is the number that matters most
  for the app.

### 1.4 Baselines to beat
- Season average.
- The current production model (basketball blend, football v1).
- Platform projections. Their history isn't available, so from now on we log ours next to ESPN's
  and Yahoo's every week and compare after the games. Over the rest of this season that gives a
  head-to-head record.

### 1.5 Tuning protocol
Tune on older seasons, validate on the last full season, and use the current season only as a
final check. Settings are chosen on validation and never on test.

### 1.6 League scoring reader
One normalized `LeagueRules` per league, read from each platform:
- Categories, including which are ratios (FG%, FT%, A/TO) and their components.
- Points per stat, including receptions: full, half or none is always read, never assumed.
- Bonuses: double-doubles, triple-doubles, 100-yard and 300-yard games.
- TE premium, first downs, ESPN's "every N yards" rules.
- Defense tiers for points and yards allowed.
- Lineup slots.
- Weekly acquisition limits and games-played limits.
- Playoff weeks.

Unsupported rules are listed in the UI (for example: "This league scores 40+ yard TDs; projections
ignore that bonus"), and suggestions mention them.

## 2. Injuries: the player, his team, his backups, and the opponent

An injury changes four things, and the model handles each of them:

1. whether the player plays;
2. how good his team is without him;
3. who absorbs his minutes, snaps and touches, and how well they use them;
4. how the opponent's injuries change the matchup.

The guiding rule: **team totals come first, players second.** When Jokic is out, his teammates'
shares of the team's shots, rebounds and assists go up. But the team scores less and plays
differently, so the pie they're sharing is smaller. Every player projection is reconciled so that
teammates add up to the team's projection.

### 2.1 Whether he plays
- **Probabilities, not yes/no.** Each player gets P(plays this game), plus P(limited role) if he
  plays.
- **Sources:** the platform's status, the official injury report (NFL: Out, Doubtful and
  Questionable plus Wed/Thu/Fri practice participation; NBA: Out, Doubtful, Questionable and
  Probable), ESPN return dates, and how long he's been out.
- **Learned from history:** for example, how often an NFL "Questionable, limited Friday" WR played,
  or an NBA "Probable" or "Questionable" player.
- **The simulation draws availability.** A 60% player is sometimes out, and in exactly those draws
  his teammates get his share. That's what makes a questionable star's matchup odds honest.

### 2.2 The team without him
How much a player matters to his team is estimated per player:
- **NBA:** on/off ratings from rotation data (team offense, defense and pace with and without him
  on the court), shrunk toward a box-score impact estimate, since on/off splits are noisy.
- **NFL:** for QBs, the drop from starter to backup in expected points per play. For skill players
  and linemen, a smaller team-level effect estimated from games they missed, shrunk heavily.

With that, his absence lowers the team's offensive (and defensive) rating and can change its pace,
and that flows into every teammate's projection and into the opponent's.

**Betting lines vs. our adjustment.** Lines already move when injury news breaks. A line posted
after the news is used as is. If the news came after the line, or there's no line yet (future
weeks), our team-level adjustment applies instead, so injuries are never counted twice.

### 2.3 Who absorbs his role
**NBA:**
- **Minutes first:** his minutes go to the players who historically play more when he sits. That's
  learned from rotation data (who checks in for him) and from games he missed, with same-position
  depth as the fallback.
- **Then usage:** his shots, free throws, assists and rebounds go to the players on the floor in
  proportion to their usage strength, mostly at his position (from football v1). Rebounds go mostly
  to bigs, assists to ball handlers.
- **Some teammates get worse.** Players who depend on his passing lose easy shots. Gordon and Murray
  without Jokic shoot worse, and their assist totals change. Assisted-shot data (who assisted whom)
  plus with/without splits measure this per pair, shrunk toward the general usage–efficiency
  trade-off.

**NFL:**
- **Snaps first:** the next player on the depth chart takes most of the starter's snaps. Snap-share
  history in games the starter missed says how much (an RB2 often splits work, a WR3 usually takes
  WR1 snaps).
- **Then touches:** the backup's targets and carries come from the snaps he inherits and his own
  per-route and per-carry rates, not the starter's. Volume he can't absorb spreads to the other
  receivers, using the v1 position-group logic.
- **QB changes** also change the receivers' efficiency and the team's pass rate and scoring.
- **Offensive line:** missing linemen raise sack and pressure rates and lower rushing efficiency.
  Those effects are smaller and shrunk hard, kept only if the backtest supports them.

### 2.4 Opponent injuries
Opponent factors (section 3.2(d) and section 4.4) are computed from the defense that will actually
be on the field, not the season-long one.

**NBA:**
- **Who guards whom:** `boxscorematchupsv3` records each defender's matchups and partial
  possessions. That gives each defender's share of time on each position and his effect on their
  shooting, scoring and turnovers.
- **When a defender is out:** the positions he usually guards get the team's defense without him.
  That's estimated from minutes he sat, shrunk toward the full-team rating. So if the defense
  shifts and covers for him, the data shows a smaller drop, which handles the "unless the defense
  shifts" case automatically.
- **Rim protectors** also affect opposing FG% at the rim, opposing bigs' rebounding, and blocks.

**NFL:**
- **Pass rushers:** a top edge rusher out lowers the defense's pressure and sack rates, from each
  rusher's pressures per snap (`load_pfr_advstats`, play-by-play). That raises the opposing QB's
  efficiency and lowers that defense's fantasy points (sacks).
- **Cornerbacks:** a CB1 out raises the opposing WR1's expected efficiency, more if he usually
  shadows. Coverage data comes from `load_pfr_advstats` and participation where available.
- **Linebackers and safeties:** they affect TE and RB receiving. These effects are smaller and
  shrunk hard.
- The opponent's injuries also feed the opponent's own implied points, which moves our defense
  projections and game script.

### 2.5 Validation focused on injuries
The backtest reports a separate "injury games" slice. These are games where a top player at a
position (by usage, snaps or on/off impact) was out on either team, checked three ways:
- his teammates' projections;
- the team totals;
- the opposing players' projections.

Each injury component (team adjustment, minutes and snaps redistribution, opponent defenders) is
kept only if it improves that slice without hurting the rest. Pairs we expect to matter, like
Denver without Jokic or a team losing its top pass rusher, are spot-checked by hand.

## 3. Basketball model

### 3.1 Data
| Source | What it gives | Cost |
|---|---|---|
| `leaguegamelog` / `playergamelogs` | Every player's box score for every game: MIN, FGM/A, 3PM/A, FTM/A, OREB/DREB, AST, STL, BLK, TOV, PF, PTS | One call per season |
| `teamgamelogs`, `boxscoreadvancedv3` | Team possessions and pace, offensive and defensive ratings | One call per season, or computed from box scores |
| `scheduleleaguev2` | Dates, home/away, back-to-backs, rest days | Already used |
| `gamerotation` | Every substitution, so who was on the court together | One call per game (about 1,230 a season), cached once |
| `boxscoreusagev3` | Each player's share of team FGA, FTA, AST and REB while on the court | One call per game, cached |
| Platform injury statuses | Out, GTD, DTD and IL (ESPN adds return dates) | Already loaded |
| Official NBA injury report | Out, Doubtful, Questionable and Probable per game, published several times a day | PDF parsing (see risks) |
| Betting lines (optional) | Spread and total, which drive pace and blowout minutes | No free official source; ESPN's public scoreboard has them, undocumented. Use only if the backtest shows a gain |

### 3.2 Structure
For player *i* in game *g*:

```
stat(i, g) = minutes(i, g) × rate(i, stat) × usage adjustment(i, g) × matchup(i, g, stat)
```

**(a) Minutes model.** Minutes drive everything, especially volume categories.
- **Baseline:** recency-weighted minutes in games he finished. Games he left injured are dropped,
  detected by an early exit followed by missed games.
- **Teammates out:** their minutes go to the players who historically absorb them. That's learned
  from rotation data where possible, otherwise from same-position depth. This uses the same
  multinomial usage-strength fit as football, applied to minutes.
- **Rest:** fewer minutes on the second night of a back-to-back, and a chance of a rest day off
  for veterans and high-minute players. Both are learned from history by age, minutes load and
  schedule.
- **Blowouts:** a large expected margin cuts starters' minutes (from lines, or from rating
  differences).
- **Returning from injury:** a ramp of reduced minutes for the first few games back after a
  multi-game absence, fit from history.
- **Role changes:** a moved-into-the-starting-lineup flag, and a trend term on recent minutes.
- **Output:** a minutes distribution, including the chance he doesn't play.

**(b) Per-minute rates.**
- Each stat has its own recency weighting and shrinkage toward a prior (career, then
  position/archetype). Each stat stabilizes at a different speed: rebounds and blocks within a few
  games, 3P% and FT% only after hundreds of attempts. So shooting percentages are shrunk hard and
  counting stats lightly.
- Shooting is modeled as attempts per minute and make percentage separately. FG% and FT% depend on
  volume, which matters a lot in 9-cat.

**(c) Teammate injuries and usage redistribution** (full design in section 2).
- When a high-usage teammate is out, the players still playing absorb his shots, free throws,
  assists and turnovers. Each player has a usage strength for each component, fitted across games
  with whoever was on the floor (the multinomial model from football v1). His share in a game is
  his strength over the total of the players who are playing.
- Assists go mostly to the other ball handlers and rebounds mostly to the bigs: the position-group
  pull from football v1.
- Efficiency drops a little as usage rises. That trade-off is fit from data so a backup's
  percentages don't stay inflated.
- Specific with/without splits ("player X without player Y") are learned where the sample allows,
  pulled toward the generic redistribution model.

**(d) Opponent and pace.**
- **Expected possessions** come from both teams' pace, with home/away effects. Counting stats scale
  with possessions.
- **Opponent factors by stat and position:** rebounding rate allowed, 3PA allowed, opponent
  turnover rate (steals), opponent rim attempt rate (blocks), and assists allowed. They're adjusted
  for the quality of offenses each defense has faced and shrunk by sample size.

**(e) Schedule context.** Back-to-backs, three games in four nights, and rest advantages. Small
effects, kept only if they survive the backtest.

### 3.3 Distributions and simulation
- **Each game:** minutes are drawn first, which correlates all of a player's stats. Counting stats
  are drawn around minutes × rate with dispersion fit from residuals (negative binomial). Makes are
  drawn as binomial given attempts, with uncertainty in the make rate.
- **Projection error:** a spread estimated from backtest residuals is added. This is the main fix
  for overconfident odds.
- **Correlations:** within a game, pace and overtime raise both teams' counting stats. Teammates
  compete for usage, which pulls their stats slightly apart.
- **The week:** simulated game day by game day. Daily lineup limits (existing), weekly games-played
  limits and stats already scored (existing) all apply naturally.

### 3.4 Rest of the week
For the current fantasy week, each remaining game is projected individually: opponent, rest, the
injury report for that date, and teammates' statuses for that date. Simulated together with stats
already scored, that gives per-category win probabilities that move as the week plays out.

### 3.5 League types (same projections, different scoring)
- **9-cat and other category sets** (8-cat, 3PM vs 3P%, A/TO, DD): each category comes from
  simulated components, so ratios are volume-weighted correctly. Head-to-head each-category and
  most-categories formats are both handled.
- **Points leagues:** the league's points per stat, plus double-double and triple-double bonuses
  using each game's joint distribution. This adds points-league support for basketball, which the
  app doesn't have today.
- **Roto:** possible later, using the same season-total distributions.

### 3.6 Validation
- **Test set:** 2024-25 per game. Baselines are the season average and the current blend.
- **Ablations:** minutes model alone, + rate shrinkage, + teammate injuries, + opponent and pace,
  + rest, + lines.
- **Weekly level:** category-total error, interval calibration, and Brier score on synthetic
  head-to-head weeks.
- **Gates:** beat the current blend on every category's weekly total, and keep calibration within
  ±5 points at every probability level.

## 4. Football model v2 (from v1)

**v1 today:** team volume × usage share × efficiency × matchup, with injury redistribution and
betting lines. Backtest over 2025-26 (full PPR): 3.9% lower mean absolute error than the
recency-weighted average and correlation 0.56 vs 0.51. Upgrades in expected order of value:

**4.1 Availability as a probability** (full injury design in section 2).
- Learn P(plays | report status, Wed/Thu/Fri practice pattern, position, injury type) from
  2019-onward injury reports joined with who actually played. Questionable players play most of the
  time, which yes/no handling ignores.
- Also estimate a reduced role for players who play through an injury.
- Make the backtest realistic by using the Friday/Saturday report, not who played.

**4.2 Opportunity detail.**
- **Snaps and routes:** snap share (`load_snap_counts`), and route participation where
  `load_participation` covers the season.
- **High-value touches:** red-zone and goal-line shares, and air yards (`load_pbp`).
- **Team volume:** plays from neutral-situation pace, and pass rate over expectation.
- **Game script:** spread-dependent pass/run mix, since trailing teams throw more.

**4.3 Efficiency from expected fantasy points.**
- `load_ff_opportunity` gives expected yards and TDs for every opportunity, based on depth and
  field position.
- Shrink each player's efficiency toward his expected value rather than a position average.
- TDs especially follow red-zone usage rather than past TD luck.

**4.4 Matchups.**
- Defense-vs-position adjusted for the offenses each defense has faced, solved iteratively.
- Pass-funnel and run-funnel defenses.
- When a QB changes, receivers' efficiency scales with the new QB's quality.

**4.5 Weather and kickers.**
- Wind, temperature and roof are in the schedule data; they affect passing and kicking.
- Kickers: field-goal attempts from a drive-stall model (implied points, red-zone efficiency)
  times a distance distribution, so distance-tier scoring is exact.

**4.6 Distributions.**
- Position-specific, skewed (TD-driven) distributions fit from residuals.
- Correlations for matchup simulation: QB with his receivers, and both sides of a shootout.
- Projection uncertainty added on top.

**4.7 Scoring.**
- Because the model outputs stats, every rule is computable: standard, half or full PPR (always
  read from the league), TE premium, points per first down (nflverse has first-down columns), and
  yardage bonuses (probability from the distribution).
- ESPN's "every N yards" flooring.
- Defense tiers for yards allowed, using team yards allowed.

**4.8 Validation.**
- Tune on 2019–2023, validate on 2024, test on 2025–26, with realistic availability.
- Report per scoring format (standard, half, full).
- Weekly matchup Brier score, plus logged comparisons against ESPN's projections from now on.

## 5. Add/drop and streaming (after the models; differs by league type)

**5.1 Roster churn from transactions.** Read the user's adds and drops (Yahoo league transactions,
ESPN recent activity, Sleeper weekly transactions) to find their streaming slots: roster spots
that turn over. Separate those from the core roster, which suggestions leave alone unless the gain
is large.

**5.2 Category needs (category leagues).**
- This week: each category's win probability and its leverage, meaning how much a little more of
  that stat moves the chance of winning the matchup. Categories near a coin flip have the most
  leverage; locked or lost ones have none.
- Punts are detected from the roster and season results, and ignored.
- Rest of season: category strength against the likely playoff opponents.

**5.3 Basketball streaming.**
- Score each churn slot against the free agents: change in this week's win probability (games
  left, days with open lineup spots, the categories it moves) plus change in season odds.
- **Timing:** drop a streamer after his last useful game this week, or as soon as a free agent with
  more remaining games is worth more.
- **Acquisition limits:** read the league's weekly add limit and plan adds across the remaining
  days so they aren't spent early.

**5.4 Football.** Matchup streaming at DST, K, QB and TE with a two- to three-week lookahead, bye
coverage, and drop candidates by rest-of-season value. Waiver priority and FAAB come later.

**5.5 Points leagues.** Same machinery, aimed at expected points and win probability.

**5.6 Explanations.** Every suggestion states the scoring it assumed and the categories it helps,
for example: "+11 pts chance to win this week: 3 more games, helps 3PM and PTS, costs FT%."

## 6. Milestones

Each milestone ends with a backtest report. A milestone doesn't count as done until it beats the
one before it.

| # | Milestone | Done when |
|---|---|---|
| M1 | Foundation: data layer, `LeagueRules`, backtest harness v2 (both sports), projection logging vs platforms | Both current models reproduced in the new harness; ESPN/Yahoo comparison logging live |
| M2 | Football v2, part 1: availability probabilities, team-level injury adjustment, backups' snap share, realistic backtest, game script | Beats v1 on the realistic backtest; calibrated play probabilities |
| M3 | Basketball core: game logs, minutes model, per-minute rates with shrinkage, per-game projection | Beats the current blend per game and per week on held-out 2024-25 |
| M4 | Basketball context: team-level injury adjustment (on/off), minutes and usage redistribution, teammate efficiency effects, opponent and pace with injured defenders, rest, return-from-injury ramp | Each component improves the held-out backtest (ablation table) |
| M5 | Basketball distributions and simulation: per-game sampling, calibration, rest of week, points leagues, other category sets | Calibration within ±5 pts; Brier score better than current |
| M6 | Football v2, part 2: expected-fantasy-points efficiency, snaps and red zone, opponent-adjusted defense with injured defenders (pass rush, coverage), offensive line, weather and kickers, correlated distributions | Beats M2 on the test seasons |
| M7 | Add/drop and streaming using transaction history, category leverage and acquisition limits | Suggestions explained and checked against league rules |

Order: M2 comes before basketball because your fantasy football playoffs are now, and it's the
biggest live improvement (questionable players). Basketball runs to April, so M3–M5 follow
immediately.

## Progress log

**M2 (football v2, part 1): done, 2026-12-07.** Realistic backtest, 2024–25, weeks 4+, half PPR:
MAE 5.02 vs 5.35 for the recency-weighted average (6.1% better), RMSE 6.51 vs 6.80, bias +0.02.
Findings:

- **Availability probabilities** (`data/nflavail.py`) beat in/out rules: injury-game slice 5.25
  vs 5.31, bias +0.02 vs +0.09. Fitting only on regulars matters (a healthy backup QB on the
  report never takes a snap, which read as "didn't play"). Learned rates: Questionable/Limited
  plays 69%, Questionable/DNP 44%, Questionable/Full 81%, Doubtful 1%. Role if he plays: about
  0.87 of normal. Held-out 2025 Questionable/DNP players played more than predicted (62% vs 46%),
  so recent seasons may deserve more weight.
- **Snap-share redistribution to backups hurt** (5.08 at full strength, 5.04 at a quarter vs
  5.03 off). The usage model's shares already capture next-man-up. It's left off
  (`SNAP_POWER = 0`).
- **Game script, the QB-change receiver effect and the QB-based team adjustment** each help a
  little (about 0.01 MAE each).
- **Calibration** by projected band is within about 0.3 points. Players averaging 15+ are
  projected about 0.6 low, a mild over-regression to revisit in M6.

**M3 (basketball core): done, 2026-12-07.** `data/nbalogs.py` loads one request per season
(about 26,000 player-games). `data/nbamodel.py` projects minutes × per-minute rates with
shooting split into attempts and shrunk percentages. Held-out 2025–26, compared with the
current blend:

| | 9-cat RMSE | Points-league RMSE | Minutes MAE |
|---|---|---|---|
| Per game | 1.0% better | 1.8% better | 4.95 vs 5.33 |
| Per week | 2.5% better | 3.9% better | 10.05 vs 11.10 |

Results this season so far agree: per week, 9-cat 2.9% better. Findings:

- Tuning barely moves anything except minutes memory. Shrinkage strengths are flat within ±0.3%
  because three seasons of careers dominate the priors.
- Minutes want very short memory (half-life of 2 games, mixed 50/50 with 20 games). That points
  to context, meaning teammates out and blowouts, as the real driver, which is M4's job.
- On blocks per game, MAE favors the blend while RMSE favors the model. Blocks are skewed, so
  MAE rewards predicting the median; the simulator needs the mean.

**M4 (basketball context): done, 2026-12-07.** `data/nbacontext.py` replays every game in
order and projects it given who's out on both teams, the opponent, pace, the line and recent
returns. Effects are fit on the two seasons before the test season. Held-out 2025–26, per-week
9-cat RMSE vs the old blend:

| Model | 9-cat per game | 9-cat per week | Minutes RMSE |
|---|---|---|---|
| Usual minutes × rates (M3) | 1.0% better | 1.4% better | 6.46 |
| In context (M4) | 2.3% better | 3.0% better | 5.82 |

Validation on 2024–25, adding one effect at a time: freed minutes +1.1 points, conserving team
minutes +0.2, usage absorbed by who's left +0.2, opponent +0.1; injured defenders and the
first-games-back ramp are about neutral. Findings:

- **Presence matters more than the injury list.** Freed minutes are scaled by how often the
  player has played lately (fast and slow recency), so a long absence is already in his
  teammates' minutes. Without it minutes RMSE goes 5.92 → 6.35.
- **Conserve expected team minutes** (241.5, weighted by each player's chance to play). Without
  it live projections pushed teammates *down* when a star sat.
- **Usage reference:** the gap is measured against the team's typical lineup, not team totals
  (which include garbage time). Slightly worse in the backtest, much more robust live.
- **Betting lines are neutral** (minutes 5.837 → 5.820 on 2025–26, 9-cat unchanged): the model's
  own margin and pace carry nearly all of it. ESPN's history has no lines for 2023–24 and
  2024–25. Kept on; it fails soft.
- **Substitution affinity** (from `gamerotation` stints, who checks in for whom) helps slightly:
  minutes 5.828 → 5.824. Bench players get 0.33–0.44 of a minute per minute their usual
  partner loses. Kept on; rotations update daily, at most 40 new games per load.
- **Back-to-back rest** as a minutes effect hurt, so it's off; rest shows up instead as a lower
  chance of playing (M5).

**M5 (basketball simulation): done, 2026-12-07.** `sports/nbasim.py` simulates each game box score
by box score from its projected line. Residuals on held-out seasons showed:

- Given actual minutes, counts are Poisson (variance/mean 0.9–1.2); free throws come in pairs
  (variance/mean about 2); makes are binomial given attempts (no hot-hand spread).
- Minutes miss by about 6 a game at every role size; a little of the miss is shared by the
  whole week (minutes SD 7.8%, per-minute production 6.6%).
- **Whether he plays:** a regular healthy now plays his team's next game 94.6% of the time
  (89.6% on the second night of a back-to-back). Absences cluster: after a missed game he plays
  the next only about half the time. Modeled as a two-state chain per week.

Calibration test (`fantasygm backtest-nba`): synthetic head-to-head weeks between random
10-player teams of real players, every category decided by what actually happened, seen from
the week's start (missed games count zero). Held-out 2025–26:

| Simulation | Brier | Worst calibration bin |
|---|---|---|
| Old (blend, normal spread with guessed CVs, every game played) | 0.1887 | 12.0 points |
| New, every game played | 0.1813 | 5.4 points |
| New, with play chances | 0.1796 | 1.5 points |

The old simulation called 85% favorites that won 73% of the time; the new one's 85% favorites
win 84%. 2024–25 agrees (1.3-point worst bin). The analytic moments used in trade screening
now use the same variance structure and match the simulation to within 1%.

Also in M5: basketball points leagues (FPTS from each simulated game, double- and triple-double
bonuses included), the other common categories (FGM, FGA, FTM, FTA, 3PA, 3P%, OREB, DREB, DD,
TD, A/TO, MIN) with directions read from the league, Yahoo and ESPN parsing for both, and
players listed out dropped from the days they miss so lineup filling starts someone else.

**M6 (football v2, part 2): done 2026-12-07.** Tuned on 2024, tested on 2025 and 2026 weeks
4+ (realistic backtest, half PPR). Variants are compared on one fixed set of player-games (those
the recency-weighted baseline projects for 5+), since letting each variant pick its own set moved
the score as much as some of the changes did. MAE, and RMSE in brackets, against M6's
projection changes all switched off:

| | 2024 (tuning) | 2025 | 2026 so far |
|---|---|---|---|
| Recency-weighted average | 5.381 | 5.360 | 5.322 |
| M2 settings | 5.072 (6.558) | 4.940 (6.434) | 4.973 (6.466) |
| M6 | 5.027 (6.506) | 4.922 (6.421) | 4.970 (6.457) |

The projection gains are small and shrink out of sample (−0.9%, −0.4%, −0.1%). Most of M6's
value is in the distributions and correlations below, which drive the win probabilities. What
each piece is worth on 2024 (MAE when it alone is switched off, against 5.027):

| Switched off | 2024 MAE | Kept? |
|---|---|---|
| Expected-stat efficiency prior | 5.059 | yes |
| Weather (wind) | 5.034 | yes |
| Kicker split (back to scaled recent points) | 5.028 (K 3.950 vs 3.942) | yes |
| Opponent-adjusted defense | 5.027 (also +0.000 in 2025 and 2026) | yes, it's about neutral but principled |
| Defense shrinkage back to M2's (4× smaller) | 5.031 | |

- **Expected-stat efficiency** (nflverse `ff_opportunity`): catch rate, yards and TDs per target
  and per pass attempt are shrunk toward the position average *scaled by how valuable his
  opportunities were* (depth, field position). QBs gain most (2024 MAE 6.89 → 6.71). For rushing
  it hurt RBs, so rushing keeps the plain position prior.
- **Opponent-adjusted defense:** offense and defense yardage factors solved together. About
  neutral by itself; with it, the best defense shrinkage is 4× the old one (matchups move
  yardage less than raw splits suggest).
- Shrinkage strengths are flat (±0.01 MAE), as in basketball: efficiency is near its ceiling.
- **Distributions** (`sports/nflsim.py`), the biggest change for win probabilities: misses are
  much wider than the old guesses (an 18-point QB misses by 7.9, not 6.3; a 7-point RB by 6.4,
  not 3.6) and right-skewed. Each player now draws from the empirical distribution of misses
  for his position and projection level (fit on 2023–24). Draws are linked by measured
  correlations: QB and his receivers +0.30, opposing QBs +0.15, a defense and the QB it faces
  −0.38, two receivers about 0. Synthetic matchups between random lineups of projected
  starters, 2025 + 2026:

| Simulation | Brier | Worst calibration bin |
|---|---|---|
| Old (normal, guessed spreads) | 0.2271 | 5.6 points (its 84% favorites won 79%) |
| New | 0.2256 | 1.0 point |

With the final model, refit residuals and 300 matchups a week (`fantasygm backtest-nfl --seasons
2025 2026`, 7,200 matchups), the old simulation scores Brier 0.2240 with an 8.6-point worst gap
(its 92% favorites won 84%), the new one 0.2233 and 4.1 points (its 84% favorites won 80%, within
two standard errors). The new one is still slightly overconfident on big favorites; worth
watching as the 2026 season fills in.

- **Weather:** per mph of wind over 10, the log change in team passing yards, rushing yards and
  kicker points against the team's season average, fit on 2022–2025 (−1.5%, −1.1%, −3.9% per
  mph). Domes and closed roofs count as calm. Live games use Open-Meteo's hourly forecast at the
  stadium (`data/nfl.py: forecast_wind`), averaged over the three hours from kickoff. 2024 MAE
  5.034 → 5.027, mostly QBs and kickers.
- **Kickers:** field goals and extra points projected separately: his points per attempt
  (shrunk toward the league's over 15 and 20 attempts) times his team's attempts (shrunk over
  25 games), FG attempts scaling with the square root of the implied-points ratio and extra
  points one for one. Wind applies to field goals only. A small gain (kicker MAE 3.95 → 3.94);
  kicking is mostly noise.
- **Red zone and snaps:** the expected rushing-TD prior hurt RBs, and TD shrinkage strengths are
  flat, so nothing beyond what expected receiving and passing TDs carry was adopted.
- **Injured defenders and offensive line** (`ModelState.unit_missing`: each injured player's
  chance of sitting × his snap share over the last 4 games ÷ the unit's size). Off by default
  (`DEF_INJURY = OL_INJURY = 0`). Defenders: raising the opponent's yardage improved RMSE but
  worsened MAE in all three seasons. Linemen: cutting the team's yardage by the share missing
  improved MAE by 0.3% (2024 5.027 → 5.012, 2025 → 4.912, 2026 → 4.956). But a placebo that
  gave every team the league-average share missing (about 7%) did as well (5.017, 4.908,
  4.957), and projections are unbiased on average (actual vs projected means match by
  position). So the gain was only shaving projections toward the median, which MAE rewards and
  the simulation's averages shouldn't take. The code stays for retesting with better
  lineman-quality data (pass-block grades, not snap shares).

**M7 (add/drop and streaming): first pass done 2026-12-07** (`engine/streaming.py`, `fantasygm
streams`, the This week view).

- **5.1 Churn:** recent pickups come from Yahoo's and ESPN's transaction feeds and Sleeper's
  weekly transactions (`LeagueRules.recent_adds`). Streaming spots are those, the team's two
  least valuable players, and anyone at least three free agents match season-long (by position
  in football). Nothing else is offered as a drop.
- **5.2 Category needs:** leverage per category (the change in the chance to win the week, or
  that category where each counts on its own, from a push of a quarter of the week's spread)
  and punts (categories won against under 20% of the league in a typical week). Not done: the
  rest-of-season view against likely playoff opponents.
- **5.3 Basketball streaming:** partial-week rosters (`Team.windows`) let the simulation count
  the dropped player until the day before the pickup starts. Every pair is simulated from the
  first day the pickup can play, then the best twelve from each of his later game days. Pickup
  limits (`LeagueRules`: weekly and season limits, pickups used, next-day rule) come from Yahoo
  (`max_weekly_adds`, `max_adds`, `roster_adds`, `number_of_moves`, `weekly_deadline`) and ESPN
  (`acquisitionSettings`, `transactionCounter`). The plan is greedy: the best move, then the best
  on the roster it leaves, up to the pickups left (at most three), each worth at least 0.05
  expected categories or 1 point of win chance.
- **5.4 Football:** three-week lookahead by each week's projections (byes and matchups included),
  this week by simulation (points already scored; free agents whose NFL game is over don't
  count), later playoff weeks discounted by the chance of getting there. Waiver priority and
  FAAB aren't modeled.
- **5.5 Points leagues:** the same plans, ranked by chance to win.
- **5.6 Explanations:** each option states the day to move, games that count, the change in
  win chance or expected categories, the categories it helps and costs, and the scoring assumed.

Not yet checked against live leagues: the Yahoo and ESPN keys for pickup limits are from their
API docs and libraries.

**Streaming backtest** (`data/streamcalib.py`, `fantasygm backtest-streams`), 2026-12-08. Each past
week, ten teams are drafted from what was known at the week's start, the next best players are
free agents, and every team plays its real opponent (who stands pat) four ways. Each version is
scored by what actually happened, with the same lineup rules. ± is one standard error.

Basketball, 9-cat H2H (each category counts), 2024-25 and 2025-26 from November, 460 team-weeks:

| | Moves a week | Categories gained | Predicted | Matchups won |
|---|---|---|---|---|
| Best single move | 0.97 | +0.15 ± 0.03 | +0.20 | +2.5 ± 1.2 pts |
| Whole plan (up to 3) | 1.3 | +0.19 ± 0.04 | +0.26 | +4.6 ± 1.4 pts |
| Rule of thumb: most games, drop the least valuable, Monday | 1 | +0.05 ± 0.03 | | −0.1 ± 1.4 pts |

The plan beats the rule of thumb by 0.14 ± 0.04 categories a week on the same team-weeks: timing
(keeping the dropped player's early games) and picking for the categories in play are worth more
than raw games. It overstates its own gains by about a quarter (predicted +0.26, got +0.19).

Football, half PPR, 2025 and 2026 weeks 4–17, six leagues a week, 1,440 team-weeks (this week
only; projections from the realistic backtest):

| | Moves a week | Points gained | Win chance gained | Predicted |
|---|---|---|---|---|
| Best single move | 0.93 | +4.2 ± 0.2 | +5.2 ± 0.8 pts | +5.6 pts |
| Whole plan (up to 3) | 1.8 | +5.8 ± 0.3 | +7.1 ± 0.9 pts | +8.3 pts |
| Rule of thumb: the swap that most raises projected points | 1 | +4.5 ± 0.2 | +5.6 ± 0.8 pts | |

The plan's predictions are about right (+8.3 predicted, +7.1 won). But one move ranked by
simulated win chance is no better than one ranked by projected points (+5.2 vs +5.6): in
football, chasing variance doesn't pay on its own. The plan's edge (+1.5 ± 0.8 win chance, +1.4
points over the rule of thumb) comes from making a second move when one helps. Not tested: the
three-week lookahead and playoff discounting (later weeks' projections would use later news).

Caveats: synthetic leagues (basketball lineups are ten UTIL spots, rosters drafted fresh each week,
healthy players only); in basketball, a starter who sits scores zero rather than being benched.

**M1 (foundation): done.** The realistic harness with RMSE, bias and calibration bands;
projection logging against ESPN with `fantasygm compare-projections`; unmodeled scoring rules
listed per league; basketball backtests (M3–M5); and `LeagueRules` (pickup limits and rules,
added with M7).

**Start/sit (2026-12-08).** `engine/startsit.py`: the lineup that maximizes the chance to win
(football, basketball points and most-categories) or expected categories won (H2H categories),
by best-improvement single swaps from the usual lineup, scored on common random numbers against
one set of opponent draws. Football keeps players whose game is over in place; basketball sets
each day's lineup, sitting players only on days when not everyone playing can start. Each change
and close call carries a reason. Web: a Start/sit section on This week; CLI: `fantasygm startsit`.

Found along the way: the greedy lineup filler in `sports/lineup.py` could leave a slot empty while
an eligible player sat (a G/F player taking F before a G-only player came up). It is now exact
(greedy by value with augmenting paths, which is optimal for this matroid), with a regression
test. Every simulated week uses it.

Backtest (`backtest_nfl_lineups`, `backtest_nba_lineups`; the streaming backtest's synthetic
leagues, scored on what actually happened):

| | Team-weeks | Lineup differs | Gain over the usual lineup | Predicted |
|---|---|---|---|---|
| Football 2025 | 840 | 6% | +0.12 ± 0.12 pts win chance | +0.02 |
| Football 2026 | 600 | 7% | +0.00 ± 0.24 pts win chance | +0.03 |
| Basketball 2024-25 | 230 | 31% | +0.009 ± 0.020 categories | +0.011 |
| Basketball 2025-26 | 230 | 26% | +0.020 ± 0.016 categories | +0.007 |

The edge is small and within noise, which is about what the predictions said. In football the
usual lineup is nearly always the start/sit lineup (one result flipped in 92 weeks where they
differed); in basketball, when they differ, the gain is +0.03 ± 0.07 and +0.08 ± 0.06
categories. Start/sit is for close calls; the projections matter far more than the objective.

**Season plan (2026-12-08).** `engine/catplan.py`, for category leagues: what each category
is worth in playoff and title odds, who you'd likely meet in the playoffs, every player priced for
your team (fit), and the pickups and trades that fit best, simulated in full. The season simulator
can now track one team's playoff opponents by round.

Method: a push of half a standard deviation of a simulated week's difference, one category at a
time. Its gain is measured on the simulated weeks themselves: categories (or matchups) won in the
regular-season matchups left, and the chance to beat each possible playoff opponent. The gain
becomes odds through one season simulated with every category pushed (title and playoff odds per
regular-season win) and the chance of the title from each playoff round. Re-simulating the season
per category was the first version; it was too noisy (a push changes few simulated seasons), and
the categories' order changed between seeds.

| Check (demo league) | Result |
|---|---|
| Category worth, seed 0 vs seed 1 | Moves under 0.1 pts title odds (re-simulation: up to 1 pt) |
| Weekly estimate vs re-simulating each push, 4,000 sims | r = 0.86 and 0.82 across categories; sums 0.78 and 1.09 of re-simulation |
| Fit difference vs simulated value, 300 random pickups and 1-for-1 trades | r = 0.90, slope 1.15, rank 0.86 (strength screen: r = 0.85, rank 0.82; after the screen fix below, r = 0.88, rank 0.95) |

Found along the way: the analytic weekly moments understate the simulated spread far more in
PTS/REB/AST (by 20–36%) than in STL/BLK (2–4%), since lineup limits and games played add spread
to volume stats. Sizing pushes from them made STL every team's top category. Pushes now come from
the simulated weeks. The same understatement affected the screens behind pickups and the trade
finder; fixed next.

Fit is a straight line through what a player produces, so for stars it's too high (a
superstar scores more title-odds points than the team has). The page shows it as a score for
comparing players and gives odds only for simulated moves.

**Screens' typical week (2026-12-08).** The basketball typical week (`week_moments`) behind
the trade and pickup screens, category win rates, trade explanations and profiles now counts
games the way the simulation does:

- **Missed games.** Each game is played with the simulation's chances (`play_chances`, with
  absences clustering), so a typical week's means drop about 10% and its spread rises, most in
  volume stats: missing a game removes a whole game's points but few steals. (`typical_week` in
  `nbasim`; only when the projections give play chances, as the simulation does.)
- **Daily lineups.** Only games that make the daily lineup count, by the simulation's own count
  (`counted_games`, averaged over the weeks left; about 3 ms a team for a season).

Against the simulation, team by team in the demo league: means went from 10–11% too high to
within 1%, and spreads from 2–25% too low to within 0–6%. The lineups mattered most for trades:
one that gave a team two centers for its empty C slots read as costing it 18 points a week, where
the simulation has it gaining 2.

Trade finder and pickups on five demo teams, the same 1,000-simulation baseline, with each
version of the typical week (score: title odds plus a quarter of playoff odds, simulated in full):

| Typical week | Trades found (of 25) | Best trade | Top-5 mean | Best pickup | Screen vs sim: mine | Partner | Partner check agrees |
|---|---|---|---|---|---|---|---|
| Old: every scheduled game | 16 | +4.7 | +3.9 | +4.1 | r = 0.44 | r = 0.41 | 48% |
| Missed games | 18 | +4.8 | +3.7 | +3.9 | 0.59 | 0.50 | 57% |
| Missed games and daily lineups | 25 | +9.0 | +7.6 | +4.8 | 0.83 | 0.55 | 63% |

The old screen let through trades the simulation then showed hurting the partner (rejected), and
missed the ones that fix lineup holes; for one demo team it found no trades at all. The partner
side is still the weak spot (r = 0.55): the screen judges the partner against an average team in
a typical week, while the simulation uses their real schedule.

After the fix, on the 300 random moves from the season plan's check, the strength screen ranks
simulated value better than fit (rank correlation 0.95 against 0.86). So the season plan now uses
fit to choose which players to try (free agents and targets who fit, its trade chips) and the
strength screen to choose which moves to simulate. On the same five demo teams:

| Season plan moves | Pickups found | Avg best pickup | Trades found | Avg best trade | Avg trade |
|---|---|---|---|---|---|
| Ranked by fit | 16 | +6.38 | 14 | +3.91 | +2.73 |
| Ranked by the strength screen | 16 | +6.39 | 14 | +4.82 | +3.65 |

## 7. Risks and open questions

- **nba_api pace:** stats.nba.com throttles requests. Rotation and usage data are about 1,230
  calls a season; at a polite rate that's 30–60 minutes per season once, then cached. Three
  seasons means a few hours of first-time download, run in the background.
- **The official NBA injury report** is a PDF. Parsing it is doable but fragile, so platform
  statuses remain the fallback.
- **NBA betting lines** have no free official source. ESPN's scoreboard API works but is
  undocumented. Lines stay optional and are used only if they help in the backtest.
- **`load_participation` (routes)** may lag or not cover the current season. Snap counts are the
  fallback.
- **Simulation cost:** game-level basketball simulation is about 3–4 games × 13 players × 10 teams
  × several thousand simulations a week. That's fine vectorized, but trade search runs many
  simulations, so trade screening keeps the fast analytic estimate and only finalists get the full
  model.
