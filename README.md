# fantasygm

A fantasy GM for **football** and **9-category basketball** that judges every move by one question: *how much does it change my chance of winning the league?*

It simulates the rest of the season and the playoffs thousands of times, with a move and without it, and reports the change in title odds, playoff odds and expected wins. It evaluates and searches for trades (ones that help you without hurting the other team, so they have a real chance of being accepted), ranks waiver pickups and drops, and plans this week's streaming: who to add, who to drop, and on which day, within your league's pickup limits.

```
$ fantasygm suggest
1. You give Jalen Duren, Moussa Diabaté  |  You get Dyson Daniels, Ayo Dosunmu  (from Team 4)
  Your Team
    title odds      4.1% ->  10.9%  (+6.8 pts)
    playoff odds   41.0% ->  52.8%  (+11.8 pts)
    - Expected categories won per week: 4.3 -> 4.5
    - STL: wins it in 17% -> 40% of matchups
    - AST: wins it in 75% -> 91% of matchups
  Team 4: category wins +0.1, title odds +0.4 pts
```

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[all,dev]'
(cd frontend && npm install && npm run build)
.venv/bin/fantasygm serve          # open http://127.0.0.1:8000
```

The web app opens on a **demo league**: real NBA players drafted into ten teams, mid-season, so everything works without logging in. Your own leagues show up in the league picker once they're in `.env`.

| View | What it does |
|---|---|
| **Odds** | Every team's playoff and title odds, from 2,000 simulations of the rest of the season |
| **This week** | Your chance to win this week's matchup and each category in it, counting stats already scored; which categories are in play and which you're punting; and a pickup plan: who to add, who to drop, and on which day, within your league's pickup limit |
| **Rosters** | Each team's category strengths and weaknesses (basketball) or projected lineup (football), and players' projections |
| **Waivers** | The best free-agent pickups ranked by how much they raise your title and playoff odds, and an evaluator for any add/drop |
| **Trade builder** | Pick players on both sides and simulate. Shows both teams' change in title and playoff odds, and why: category win rates or lineup changes. "Copy link" shares the trade; opening the link runs it |
| **Trade finder** | Searches every deal with every team for trades that help you without costing the other team projected wins |

### Command line

```bash
.venv/bin/pytest

# Try it on a synthetic league, no accounts needed
.venv/bin/fantasygm outlook --platform fake
.venv/bin/fantasygm suggest --platform fake --sport football

# Your own leagues
cp .env.example .env     # fill in credentials and league ids
.venv/bin/fantasygm outlook                                  # Yahoo basketball (default)
.venv/bin/fantasygm suggest --sport football                 # ESPN football (default)
.venv/bin/fantasygm outlook --sport football --platform sleeper
.venv/bin/fantasygm evaluate --give "Jalen Duren" --get "Dyson Daniels"
.venv/bin/fantasygm roster "Team Name"
.venv/bin/fantasygm streams                                  # this week's pickups: what, for whom, when
.venv/bin/fantasygm startsit                                 # this week's lineup, by chance to win
.venv/bin/fantasygm plan                                     # categories that decide your season, moves that fit

# The NFL model
.venv/bin/fantasygm backtest-nfl --seasons 2024 2025         # score it on past weeks
.venv/bin/fantasygm compare-projections                      # ours vs ESPN's, this season so far
```

Common options: `--sport basketball|football`, `--platform yahoo|espn|sleeper|fake`, `--league ID`, `--me TEAM`, `--sims N`, `--refresh` (league data is cached for 6 hours, NBA stats for a day).

### Connecting leagues

In the web app, create an account (top right), then pick **+ Connect a league…** in the menu. For Sleeper, type your username and pick from your leagues. For ESPN, paste the league id (or its URL) and, for a private league, the two cookies below. Anyone can open the demo leagues without an account.

Each league belongs to the account that connected it: nobody else signed in to the same copy of the app can see it, its jobs or its chat. Accounts live in `.fantasygm/fantasygm.db` (git-ignored, readable only by you). Passwords are stored as scrypt hashes, and league logins (ESPN cookies, Sleeper usernames, Yahoo tokens) are encrypted with AES-256-GCM. The key is `FANTASYGM_SECRET_KEY`, or else `.fantasygm/secret.key`, made on first run. A hosted copy should set the variable (`fantasygm secret-key` prints a new one) and keep it apart from the database. Losing the key means reconnecting your leagues. Leagues connected before accounts existed (the old plain-text `.fantasygm/connections.json`) move into the first account made, encrypted, and the plain file is deleted. `FANTASYGM_SIGNUPS=closed` allows only that first account.

The Groq key is shared by everyone using a copy of the app, so it has daily allowances per account. Asking your GM needs an account, and each account gets 25 questions a day (`FANTASYGM_CHAT_PER_DAY`, counted in the database, so a restart doesn't reset them; a question that fails doesn't count). The chat panel shows the questions you have left, or the free tier's when those run out first. The injury-news searches go to accounts in turn, the one with the fewest searches today first, with at most 20 of the day's 60 for any one account (`FANTASYGM_NEWS_PER_ACCOUNT`). A player looked up for one league counts for every league.

Leagues can also be set in `.env`, which the CLI uses; in the web app they show for the first account only:

- **Yahoo:** create an app at <https://developer.yahoo.com/apps/> (redirect URI `https://localhost:8000/yahoo`, Fantasy Sports read access; Yahoo no longer accepts `oob`) and put its key and secret in `.env`. The first time you open the league, the web app (or the CLI) links to Yahoo; approve access, and Yahoo sends your browser to that localhost address. The page won't load, which is fine: paste its address (the code is in it) back into the app. Registered a different redirect URI? Set `YAHOO_REDIRECT_URI` to it. Since mid-2026 Yahoo also approves each app for its Fantasy Sports API by hand: apply at <https://sports.yahoo.com/developer/access/> with the app's Client ID. Until it's approved, sign-in works but every league request is refused ("This application is not authorized to perform this action"). In the web app the tokens are encrypted in your account; the CLI keeps them in `.yahoo_oauth.json` (git-ignored).
- **ESPN:** public leagues need only the league id. Private leagues also need the `espn_s2` and `SWID` cookies from your browser while logged in to ESPN. `SWID` also tells the app which team is yours.
- **Sleeper** (football): no login; set `SLEEPER_NFL_LEAGUE_ID` (the number in the league's URL) and `SLEEPER_USERNAME` (so the app knows your team). Sleeper's API has no projections, so they come from fantasygm's own NFL model (below).

## How it works

1. **Load** the league through a platform adapter into one shared model (`models.py`): rosters, schedule, standings, scoring and lineup slots, free agents. Nothing past this point knows which platform the league came from.
2. **Project** players. Basketball uses fantasygm's NBA model (below), built from every game of the last three seasons via `nba_api`. Football uses fantasygm's NFL model (next section), in your league's scoring. For ESPN leagues it's averaged with ESPN's own projections by default (`FOOTBALL_PROJECTIONS=blend`, or `model` / `espn`).
3. **Simulate** each remaining week, starting from what's already been scored in the current one. Every player's performance is drawn at random around their projection. In basketball, FG% and FT% come from simulated makes and attempts, and **daily lineup limits** are applied using the real NBA schedule, so a bench player only counts on days a starter has no game. In football, the best lineup is picked each week around bye weeks. Then the playoff bracket is played out.
4. **Compare** with and without the trade, using the *same random draws for every player* in both runs (common random numbers). The difference comes from the trade, not from simulation noise.
5. **Search** (`engine/search.py`) runs in three stages. It enumerates deals up to N-for-N, skips ones the other manager would see as lopsided by player value, and screens the rest with a fast analytic estimate of weekly strength. It then fully simulates a shortlist, keeps trades where the partner doesn't get worse, and drops trades padded with players that add nothing.

Uneven trades are balanced automatically. A team left with too many players drops its least valuable one, and a team left short picks up the best free agent.

### The NFL projection model

`data/nflmodel.py` projects every player for every remaining week from nflverse box scores:

- **Opportunity:** team volume (targets, carries, pass attempts per game) times the player's share of it. Shares come from a usage model fitted across games: each player's share of a game is his usage strength over the total strength of the teammates who played in it. Players who filled in for an injured starter don't keep inflated shares when he returns, and a returning star gets his role back.
- **Injuries:** players ruled out (by the platform's status or the official injury report) are dropped, and their volume goes to the teammates who are playing, mostly at the same position. Questionable and Doubtful players get a learned chance of playing, by game status, last practice and position, fit on six seasons of injury reports joined with snap counts (`data/nflavail.py`). A Questionable player who was limited in practice plays about 70% of the time, one who didn't practice about 45%, and Doubtful players almost never play. If they do play, their role is about 10% smaller than usual. Their projection, and every teammate's, blends the game with them and the game without them by that chance. The starting QB comes from the latest depth chart.
- **Efficiency:** catch rate, yards and touchdowns per opportunity, shrunk toward the position average when the sample is small. For receiving and passing, that average is scaled by how valuable his opportunities were (nflverse expected stats from each target's depth and field position), so a red-zone target or a deep threat isn't pulled toward a checkdown back's rates.
- **Matchup:** yardage is scaled by how the opponent defends that position, measured against the offenses it has faced. Touchdowns are scaled by the team's implied points from the betting line when there is one, otherwise from offense and defense ratings. Team defenses come from their sack and turnover rates, the opponent's tendencies, and points-allowed tiers scored over the opponent's whole points distribution.
- **Weather:** wind above 10 mph at an open-air stadium cuts passing yards (1.5% per mph), rushing yards (1.1%) and kicking (3.9%), fit on 2022–2025 games. Upcoming games use Open-Meteo's free hourly forecast for the stadium, averaged over the three hours from kickoff (only stadium coordinates are sent).
- **Kickers:** field goals and extra points are projected separately. Each is his own rate per attempt, shrunk toward the league's, times his team's attempts, which follow its implied points (field goals less than one for one).

`fantasygm backtest-nfl` projects past weeks with only what was known before kickoff, including that week's injury report but not who actually played. A player projected who then sat out counts as zero. It compares the model with each player's recency-weighted average, given the same knowledge: the chance of playing, the starting QB and one kicker per team.

| 2025 and 2026 so far, weeks 4+, half PPR (6,276 player-games) | Model | Average |
|---|---|---|
| Mean absolute error | 4.97 | 5.33 (model 6.8% better) |
| Root mean squared error | 6.45 | 6.78 (model 4.8% better) |
| Correlation with actual points | 0.549 | 0.488 |
| Teammates of an injured top target or rusher | 5.11 | 5.51 |
| Bias | −0.01 pts | |

By position the model is 8.8% better for RBs, 8.1% for TEs, 7.9% for WRs, 5.5% for defenses, 4.1% for QBs and 2.1% for kickers. It is calibrated: players it projects for 15–20 points average 16.6, and those it projects for 20+ average 21.4.

Things tried and left out because they didn't help in the backtest: shifting snaps to backups from snap-count data; treating Questionable players as fully in or out; expected rushing touchdowns as an RB prior; and raising the opponent's yardage for injured defenders or cutting a team's for injured offensive linemen. The linemen looked like a 0.3% gain, but giving every team the league-average number of linemen out did as well, so it was only shaving projections down, which helps absolute error and biases the average. `--known-actives` runs the older, easier test where both methods are told who played.

**The simulation** (`sports/nflsim.py`) draws each player's week from the real distribution of misses for his position and projection level, measured in the backtest. Misses are wide and skewed: a QB projected for 18 misses by about 8 points, and outcomes bunch near zero with a long touchdown tail. Teammates and opponents move together: a QB and his receivers (+0.30), opposing QBs in a shootout (+0.15), and a defense against the QB it faces (−0.38). The backtest command also checks the resulting win probabilities on synthetic matchups between lineups of projected starters (7,200 of them in 2025 and 2026):

| | Brier score | Worst calibration bin |
|---|---|---|
| Previous simulation (normal, guessed spreads) | 0.2240 | 8.6 points (its 92% favorites won 84%) |
| Current simulation | 0.2233 | 4.1 points (its 84% favorites won 80%) |

ESPN leagues blend the model 50/50 with ESPN's own projections. Each time the league loads, both projections are logged before kickoff (`.cache/projlog/`), and `fantasygm compare-projections` scores them once games are final. It reports each one's error and the blend weight that would have done best.

**Injuries past this week.** The injury report covers one game, but a player who is Out or Doubtful now often misses the next one too. The model learns from past seasons how often a player with each status and practice line plays one, two and three team games later, and how much of his usual role he gets back, relative to a healthy player at the same position. A running back listed Out plays his next game about 30% of the time and his third game about 65%. In the 2024–2025 backtest (rates fit only on earlier seasons) this cut the error on the next game by 42% for players listed Out, 18% for anyone with a tag, and 2% overall, with teammates about the same (−0.8%).

Scoring rules the model doesn't project, such as yardage bonuses, first downs or yards-allowed tiers, are read from the league and listed in the web app, so they aren't silently ignored.

### The NBA projection model

`data/nbamodel.py` projects each player's box score for a game as **minutes × per-minute rates**:

- **Minutes:** a fast recency-weighted average (half-life of two games) mixed 50/50 with a slower one (20 games). Roles change quickly, but single games are noisy. A game he left early and then missed the next games for counts as an injury exit, not a smaller role.
- **Rates:** each stat per minute, recency-weighted and shrunk toward his position group (guard, forward, center) by its own amount. Shooting is split into attempts per minute and make percentage. Recent makes are shrunk toward his career percentage, which is shrunk toward his position's. Points come from makes (2 × FGM + 3PM + FTM), so they stay consistent with the shooting categories.

`fantasygm backtest-nba --seasons 2025` replays every game of a season in order and projects each one with only earlier games. Settings were tuned on 2023–24 and 2024–25, and 2025–26 was held out. The core model (usual minutes × rates, before game context) against the previous production blend:

| 2025–26, held out | 9-cat error | Points-league error | Minutes error |
|---|---|---|---|
| Per game (24,801 player-games) | 1.0% lower than the blend | 1.8% lower | 4.95 vs 5.33 |
| Per week (9,397 player-weeks) | 2.5% lower | 3.9% lower | 10.05 vs 11.10 |

Errors are RMSE except minutes, which is mean absolute error. The 9-cat error is each category's error divided by its spread, then averaged; FG% and FT% are scored by impact (makes above league-average shooting). A single game is mostly noise, so per-game gains are small.

**Game context** (`data/nbacontext.py`) then adjusts each game for who's out on both teams, using ESPN's injury list live:

- Minutes freed by an absent teammate go mostly to his position and to the players who usually sub in for him (learned from `gamerotation` stints), scaled by how often he's played lately, so a long absence isn't counted twice. Expected team minutes stay at 240 plus overtime.
- Shots and other stats the absent player usually produces are partly absorbed by who's left, with a small efficiency cost.
- The opponent: what it allows by stat, its pace, and its own missing rebounders and rim protectors. The betting line sets the expected margin (starters sit in blowouts).

On 2025–26, held out (context fit on the two seasons before), RMSE against the old blend:

| | 9-cat per game | 9-cat per week | Minutes |
|---|---|---|---|
| Usual minutes × rates | 1.0% lower | 1.4% lower | 6.46 |
| In context | 2.3% lower | 3.0% lower | 5.82 |

**The simulation** (`sports/nbasim.py`) plays each game box score by box score: minutes first (they miss by about 6 a game), then Poisson counts at the projected per-minute rates, then makes from attempts. A small weekly factor is shared by a player's games. Each game also has a chance he sits it: a healthy regular plays his next game about 95% of the time (90% on a back-to-back), and absences cluster, since injuries last. All of this was measured on past game logs.

`fantasygm backtest-nba` checks the resulting win probabilities. It builds synthetic weeks between random 10-player teams of real players and decides every category by what actually happened, seen from the week's start:

| 2025–26 | Brier score | Worst calibration bin |
|---|---|---|
| Previous simulation | 0.1887 | 12.0 points (its 85% favorites won 73%) |
| Current simulation | 0.1796 | 1.5 points (its 85% favorites won 84%) |

Category and points leagues are both supported. Besides the nine standard categories, these work: FGM, FGA, FTM, FTA, 3PA, 3P%, OREB, DREB, double-doubles, triple-doubles, A/TO and minutes. Points leagues score each simulated game, including DD and TD bonuses.

### Streaming

`engine/streaming.py` plans this week's pickups (and, in football, the next few weeks'):

- **Who can go:** only players in streaming spots: your two least valuable players for the rest of the season, anyone at least three free agents are worth as much as (at his position, in football), and anyone you picked up in the last two weeks (from the league's transactions). Core players stay put however good a stream looks.
- **Basketball:** every free agent with games left is simulated in each streaming spot against this week's opponent, with daily lineup limits, so a pickup only helps on days you have an open slot. The best pairs are also tried starting on each of the pickup's later game days, with the dropped player playing until then. The advice says which day to make the move: "Thu, after X's last game that counts: add Y, drop X. Y plays Thu, Sat (2 games)". Yahoo pickups play from the next day unless the league changes lineups intraday; ESPN pickups can play the same day.
- **Football:** each free agent is tried over the next three weeks you play, using each week's projections, so bye weeks and matchups count. This week comes from the simulation, which counts points already scored and drops free agents whose game is already over. In the playoffs a later week counts only as much as your chance of still being alive.
- **Limits:** the league's weekly and season pickup limits and the pickups you've made are read from Yahoo and ESPN. The plan makes moves one at a time, each on the roster the last one leaves, until the pickups run out or nothing helps.
- **Leverage:** for each category, how much a small push in it alone (about one good game) changes your chance to win the week. Close categories in a close matchup have the most; locked or lost ones have none. Categories you win less than 20% of the time against the league are marked punted.

Each suggestion says what it assumes (the scoring and the dropped player's role) and which categories it helps and costs. "Season impact" on any suggestion simulates the rest of the season with and without the move.

`fantasygm backtest-streams --sport basketball|football --seasons ...` replays past weeks: ten teams drafted from what was known at the week's start, the next best players as free agents, and each team's actual result with no moves, with the plan, and with a rule of thumb, against an opponent who stands pat.

| Gain over standing pat, per team-week | Basketball (9-cat, 2024-25 and 2025-26, 460) | Football (2025 and 2026, 1,440) |
|---|---|---|
| The plan | +0.19 ± 0.04 categories; matchups won +4.6 pts | +5.8 points; win chance +7.1 pts |
| Rule of thumb | +0.05 ± 0.03 categories (most games this week); +0.0 pts | +4.5 points; +5.6 pts (biggest projected-points swap) |
| The plan's own prediction | +0.26 categories (a quarter too high) | +8.3 pts (about right) |

In basketball the plan clearly beats the rule of thumb: timing and the categories in play matter more than raw games. In football a single move ranked by win chance does no better than one ranked by projected points; the plan's edge there comes from making a second move when one helps.

### Start/sit

`engine/startsit.py` picks this week's lineup to maximize your chance of winning the matchup, not your projected points. It starts from the usual lineup (best projections in each slot) and swaps one starter for one bench player at a time while the simulated result improves, with every lineup simulated against the same draws of your opponent's week.

- **Football:** the objective is the chance to win (in points leagues), so variance and correlation count. An underdog gains from a boom-or-bust player, and from one who plays with your other starters; a favorite gains from steady ones, and from one who plays with the opponent's starters, since the two cancel out. Players whose game is already over stay where they are, and their slots are filled. With no opponent this week (a playoff bye), the lineup is judged against an average team, and the page says so.
- **Basketball:** each day's lineup is set separately, but judged on the week. A player sits only on days when more players have games than can start, so on crowded days the choice is by the categories in play (expected categories won in H2H categories leagues, chance to win in most-categories and points leagues).
- **Each change** says what it gives up and gets ("X projects 11.2 (± 7.9), Y 12.0 (± 4.1); you're the underdog, so his bigger range is worth more than the points"). Close calls (other swaps within 3 points of win chance of the best lineup; half that in basketball) are listed too.

The usual lineup is now filled exactly (an augmenting-path assignment), where the old greedy filler could leave a slot empty while an eligible player sat; the simulations of every team's week use the fix.

`backtest_nfl_lineups` and `backtest_nba_lineups` in `data/streamcalib.py` replay the same synthetic leagues as the streaming backtest, playing each team's start/sit lineup and its usual one with what actually happened:

| Per team-week | Football (2025 and 2026, 1,440) | Basketball (9-cat, 2024-25 and 2025-26, 460) |
|---|---|---|
| Lineup differs from the usual one | 6-7% of weeks | 26-31% of weeks |
| Gain over the usual lineup | +0.1 ± 0.1 and +0.0 ± 0.2 pts of win chance | +0.009 ± 0.020 and +0.020 ± 0.016 categories |
| Predicted | +0.02 pts | +0.011 and +0.007 categories |

The edge is small and within noise. In football the usual lineup is almost always right: the start/sit lineup differs about once in 15 weeks, and flipped one result in 92 such weeks. In basketball it differs more often, since crowded days are common, and the gain when it does (+0.05 categories) is in line with its prediction. Use it for close calls, not as a reason to bench a star.

### Season plan (category leagues)

`engine/catplan.py` answers which categories decide your season, and which players fit it. It's the Season plan tab and `fantasygm plan`.

- **What each category is worth:** each one is pushed a little (half a standard deviation of a simulated week's difference with your opponent) in your simulated weeks, one category at a time. The plan counts the extra categories (or matchups) that wins in your regular-season matchups left, and the change in your chance to beat each team you could meet in the playoffs. Regular-season wins become playoff and title odds through one simulation of the season with your team pushed everywhere. Playoff wins become title odds through your chance of winning the title from each round. Categories worth clearly more than average are the ones to **push**. Those worth clearly less are **spare** if you win them anyway or **punt** if you lose them anyway: those are what to trade from.
- **Likely playoff opponents:** the season simulation records who you play in each playoff round. The plan shows how often you'd meet each team, your chance to beat them, and each category against them.
- **Fit:** every player in the league, free agents included, is priced for your team. That's his production in each category times what the category is worth to you, with his games in the playoff weeks counting toward the playoff part, measured against the best free agent. Players who fit you better than their overall value suggests are **targets**. Yours who fit worse are **trade chips**.
- **Moves:** fit picks which players to try: free agents and targets who fit, and your trade chips. The general screen (below) picks which of those pickups and one-for-one or two-for-one trades to simulate in full, since it ranks moves better than fit. Trades must leave the other team no weaker.

Checks on the demo league:
- **Stability:** measuring a category's worth week by week is far steadier than re-simulating the season with the push. Between two seeds, the estimate moves under 0.1 pts of title odds and re-simulation up to 1 pt. The two agree (r = 0.82 to 0.86 across categories), with re-simulation's own seed-to-seed swing as the margin.
- **Push size:** pushes are sized from the simulated weeks. The analytic typical week understated the spread in points and rebounds by a third but in steals and blocks by only 3%, which made steals look like everyone's top category. (The typical week has since been fixed too; see below.)
- **Fit:** on 300 random pickups and one-for-one trades across five teams, the difference in fit predicts the simulated change in odds (title plus a quarter of playoff) with r = 0.90 and a slope of 1.15 (rank correlation 0.86). The generic strength screen that pickups and the trade finder use scored r = 0.85 (rank 0.82) at the time; after the screening fix below, r = 0.88 and rank 0.95, so it now ranks random moves better than fit does. Fit is a straight line, so it is too high for stars; the page shows it as a score for comparing players and leaves odds to the simulated moves.

### Screening moves (basketball)

The trade finder and pickups try hundreds of moves with a fast estimate of a typical week, then simulate the best in full. That estimate now counts games the way the simulation does: players miss games at the simulation's rates (absences cluster), and only games that make the daily lineup count, by position. Before, it counted every scheduled game, so it overrated deep or position-crowded rosters and missed trades that fill lineup holes.

On five demo teams, with the same final simulations, the trade finder found 25 trades instead of 16. Its best trades gained +9.0 instead of +4.7 pts (title odds plus a quarter of playoff odds), and its best pickups +4.8 instead of +4.1. The estimate's agreement with the simulation rose from r = 0.44 to 0.83 for your side of a trade, and from 0.41 to 0.55 for the other team's side. The other team's side is still the weak spot: the screen judges them against an average team, not their real schedule. Details are in `docs/model-plan.md`.

### Trade cards

Every simulated trade (from the trade builder, the trade finder or the season plan) has a **Share card** button. The card is one 1200×630 image for a league chat:
- who wins the trade, by title odds (plus a quarter of playoff odds, as everywhere else): one team, both ("Win-win") or neither,
- who gets whom,
- both teams' title odds before and after, on one scale, and their playoff odds,
- what changes for your team: the biggest swings in your weekly chance to win each category, or projected points in football.

`web/cards.py` draws it as SVG (no image library), served at `/api/cards/{id}.svg`. The page turns it into a PNG at twice the size to download, copy, or send with the phone's share sheet. Cards are kept in memory for the 200 most recent trades. 1200×630 is the size link previews use, so a hosted version can serve the same card as a shared link's preview.

### Injury news

While the web app is open it reloads your platform leagues every 30 minutes (`FANTASYGM_REFRESH_MINUTES`). nflverse's injury report and depth charts refresh on the same schedule. Each reload compares every player's status with the last load. Changes show up as injury news, with your team's first, and the page offers the updated odds.

Official reports lag the news: a player can be Questionable on ESPN while beat reporters say he won't play. With a Groq key the app also searches the web (`data/news.py`, Groq's browser search on `openai/gpt-oss-20b`) for injured football players on rostered teams, yours first. It asks for whether he plays this week, whether his season is over, and when he is expected back, each with a dated source. A source counts only if its site came up in the search, and an answer without one is ignored. News can only lower a player's outlook (Questionable to Doubtful or Out, a later return week, the season over), never raise it above what the platform lists. Results are kept for 6 hours in `.fantasygm/news.json`, and the free tier is respected: 2 players per request, a minute between requests, at most 60 requests a day (`FANTASYGM_NEWS=off` turns it off). The player panel shows what was found, with links.

### Your GM: the weekly plan and alerts

The top of the Today tab is your GM's game plan for the week, made on the server rather than in the page:

- **The plan.** Made once a week, when the league moves to a new week (or the first time you open Today that week). It runs the same engines as the rest of the app: the lineup that gives the best chance to win, the pickup worth making (with a waiver bid in a budget league), the best trade the other team would likely take, injuries on your roster with their news, and the game to root for. On a bye, it sets up the next round. The AI (the chat's Groq key) writes a short note on top, from those numbers and nothing else; without it, the note comes from a template. **Update plan** makes it again with the latest news, 5 times a day per account (`FANTASYGM_PLANS_PER_DAY`). Earlier weeks' plans stay, with how each week turned out.
- **Scouting the opponent.** With a game this week, the plan scouts the other team (`engine/scout.py`): projected points on each side (points leagues) or the categories near a coin flip (category leagues), their best players, who of theirs is hurt, any starting spot they can't fill, and the free agents who'd help them most. Each of those free agents is simulated three ways on the same random draws: as things stand, the opponent adding him, and you adding him first. When grabbing him costs you nothing (with a drop the pickup and the lineup don't already use), the plan says **Grab X before them**; when only the pickup's drop works, it's offered in place of the pickup. Its number is what it keeps from them, if they'd otherwise add him.
- **Alerts.** Each reload of a league (every 30 minutes, and after injury news comes in) compares every player's status with the last load. When a player on your team changes, the best lineup is worked out before and after, and the alert says what that means: start someone else in his place, pick someone up because nobody on the bench can take his spot, start him again now that he's back, or nothing to change. Players whose game is over, and players in an IR slot, are left out. When this week's opponent adds or drops a player (and it moves your chance to win), or one of their players who matters changes status, the alert says how your chance to win moved ("Rishipuffs added X: your chance to win 58% → 52%"). New alerts show as a count on the Today tab.
- **Watching.** The leagues of every account that's signed in somewhere are loaded and kept fresh in the background, so plans and alerts are ready whether or not the page is open. `FANTASYGM_GM=off` stops that (plans are still made when you open Today). `FANTASYGM_GM_AI=off` writes every note from the template, saving the Groq requests (about one a league a week, plus updates).

Plans and alerts are kept in the accounts database (`gm_notes`), per league and team: the platform's "my team", or the team you last looked at. The demo leagues' plans are kept in memory, and they have no alerts (they don't reload).

## Frontend development

```bash
.venv/bin/fantasygm serve --reload        # API on :8000, restarts on Python changes
cd frontend && npm run dev               # app on :5173 with hot reload, /api proxied to :8000
```

The frontend is React + TypeScript (Vite) with no UI or chart libraries; charts are plain HTML/CSS. `npm run build` writes into `src/fantasygm/web/static/`, which `fantasygm serve` serves.

## Layout

```
frontend/            React + TypeScript app (Vite)
src/fantasygm/
  models.py          Shared data model (League, Team, Player, Trade, ...)
  randomness.py      Per-player random streams (common random numbers)
  adapters/          yahoo.py, espn.py (both sports), sleeper.py (football): platform -> shared model
  data/nba.py        NBA projections + schedule from nba_api, cached daily
  data/nbalogs.py    NBA game logs (one row per player-game), past seasons cached for good
  data/nbamodel.py   NBA projection model (minutes x rates) and its backtest
  data/nbacontext.py Game context: who's out on both teams, usage, opponent, lines; replay and backtest
  data/nbaextra.py   ESPN lines and injury list, nba_api rotations (cached, updated daily)
  data/nbacalib.py   Calibration test: synthetic head-to-head weeks scored by what happened
  data/nfl.py        nflverse data, scoring rules, per-week projections for any platform's players
  data/nflmodel.py   NFL projection model (usage, efficiency, matchup, injuries, wind, kickers) and its backtest
  data/nflavail.py   Chance an injury-report player plays, and his role if he does
  data/nflcalib.py   Calibration test: synthetic football matchups scored by what happened
  data/projlog.py    Our projections vs the platform's, logged before kickoff and scored after
  data/static.py     In-memory projections (tests, fake leagues, ESPN football)
  sports/
    base.py          The SportModule interface the engine uses
    basketball.py    Category and points leagues, daily lineups, volume-weighted z-scores, explanations
    nbasim.py        Game-by-game box-score simulation, chances of playing, matching analytic moments
    football.py      Weekly lineups, points simulation, explanations
    nflsim.py        Football draws: empirical misses by position (nfl_residuals.json), linked teammates and opponents
    lineup.py        Exact slot filling with multi-position slots (FLEX, G, F, UTIL, ...)
    scoring.py       Category and points matchup scoring, vectorized over simulations
  engine/
    simulator.py     Rest-of-season + playoff bracket Monte Carlo (optionally tracking playoff opponents)
    trades.py        execute_trade (with roster balancing), evaluate_trade
    search.py        find_trades
    moves.py         Add/drop judged by season odds (find_pickups)
    week.py          This week's matchup: odds per line, leverage, punts
    streaming.py     Pickup plans: streaming spots, timing, pickup limits, football lookahead
    scout.py         Scouting this week's opponent: their team, and the pickups to keep from them
    startsit.py      This week's lineup, by chance to win
    catplan.py       Season plan: what each category is worth, playoff opponents, player fit
  web/
    app.py           FastAPI: leagues, odds, rosters, trade evaluation, trade search jobs, Yahoo login
    store.py         Loaded leagues, cached baseline simulations, background jobs
    gm.py            Your GM: the weekly game plan and scouting, alerts on lineup news and the opponent's moves, watching signed-in accounts' leagues
    serialize.py     Engine objects -> JSON
    cards.py         Shareable trade cards (SVG)
    connections.py   Leagues connected in the app, saved in .fantasygm/
  loader.py          Adapter + projections + sport module wiring, league cache
  cli.py             The `fantasygm` command (`fantasygm serve` runs the web app)
  demo.py            Demo leagues (real NBA players; synthetic football)
  fake.py            Synthetic leagues for tests
```

## Known limitations

- **Not yet run against live Yahoo or ESPN leagues.** The adapters are written against the libraries' source and tested on payloads shaped like their responses, but the first run on a real league may need fixes. The Sleeper adapter has run against Sleeper's public sample league, which is from a finished season.
- Yahoo football has no projection source yet. The nflverse projections Sleeper uses would cover it, given a map from Yahoo's scoring stat ids.
- The NFL model has no projection for players with no NFL games yet (rookies before their debut). Scoring rules it doesn't model (yardage bonuses, yards allowed) are left out; the web app lists them per league.
- The week in progress counts stats already scored (Yahoo and ESPN basketball, ESPN and Sleeper football) and simulates the rest. ESPN basketball reports only FG% and FT% so far, not makes and attempts, so the attempts are estimated from the games played.
- Both sports' odds are calibrated against past seasons (see the model sections).
- Injured players are assumed out for a fixed number of weeks by status (ESPN basketball uses real return dates).
- Standings ties are broken randomly instead of by platform rules; playoff rounds are one week each (two-week rounds are simulated as one).
- Roto leagues aren't supported. In basketball, a starter who sits a game isn't replaced by a bench player that day in the simulation (lineups are set before the draws).
- The web app is built for one user on their own computer: leagues, simulations and jobs live in memory, and credentials sit in `.env` or `.fantasygm/connections.json` as plain text. Hosting it for other people needs:
  - **Accounts:** each person's leagues and credentials kept apart, behind a login.
  - **Sleeper:** nothing more. It's public, and a username finds a person's leagues.
  - **ESPN:** ESPN has no public login for apps, so hosted tools ask for the `espn_s2`/`SWID` cookies (pasted, or read by a small browser extension). They work like a password for the person's ESPN account, so they must be encrypted at rest and never logged.
  - **Yahoo:** the proper OAuth flow: a redirect URI on the app's own domain instead of pasting a code, and each person's tokens stored with their account.
  - **Work:** simulations moved off the web process (a job queue), and league data cached per league rather than per process.
