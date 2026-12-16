"""Monte Carlo simulation of the rest of a season, including playoffs. Sport-agnostic."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fantasygm.models import League, ScoringType, Team
from fantasygm.randomness import RandomSource
from fantasygm.sports.base import SportModule


@dataclass(frozen=True)
class TeamOutlook:
    team_id: str
    expected_wins: float  # in category leagues these are category wins
    expected_losses: float
    expected_ties: float
    playoff_odds: float
    title_odds: float


@dataclass(frozen=True)
class SeasonOutlook:
    n_sims: int
    seed: int
    teams: dict[str, TeamOutlook]
    # With `track`: playoff week -> opponent id -> chance the tracked team plays them that week.
    meetings: dict[int, dict[str, float]] = field(default_factory=dict)
    # With `keep`: that team's result in each simulation ("title", "playoffs": one bool per simulation).
    by_sim: dict[str, np.ndarray] = field(default_factory=dict, compare=False, repr=False)


class SampleCache:
    """Reuses simulated team-weeks across simulations of the same league.

    Because each player's randomness depends only on (seed, week, player), a
    team-week with the same roster produces identical samples in every
    simulation with the same seed. When evaluating many trades, only the teams
    involved need resampling. Call freeze() after the baseline run so trade
    variants read from the cache without filling memory.
    """

    def __init__(self) -> None:
        self._samples: dict[tuple, dict[str, np.ndarray]] = {}
        self.frozen = False

    def freeze(self) -> None:
        self.frozen = True

    def sample(self, sport: SportModule, team: Team, week: int, league: League, rand: RandomSource, n: int):
        key = (tuple(sorted(p.id for p in team.roster)), week, n, rand.seed)
        hit = self._samples.get(key)
        if hit is not None:
            return hit
        stats = sport.sample_team_week(team, week, league, rand, n)
        if not self.frozen:
            self._samples[key] = stats
        return stats


def bracket_order(size: int) -> list[int]:
    """Seed positions in a standard bracket: 8 -> [1, 8, 4, 5, 2, 7, 3, 6]."""
    order = [1]
    while len(order) < size:
        n = len(order) * 2
        order = [x for seed in order for x in (seed, n + 1 - seed)]
    return order


def simulate_season(
    league: League,
    sport: SportModule,
    n_sims: int = 2000,
    seed: int = 0,
    cache: SampleCache | None = None,
    track: str | None = None,
    force: tuple[int, bool] | None = None,
    winners: dict[tuple[int, frozenset], str] | None = None,
    keep: str | None = None,
) -> SeasonOutlook:
    """Pass `track` (a team id) to record who that team plays in each playoff week.

    `force` = (week, won): with `track`, that team's result that week is set (a 1-0 win or loss; in
    the playoffs, advancing or going out) instead of simulated. Everything else is drawn as usual,
    so comparing a forced win with a forced loss (same seed) measures what the week is worth.
    Head-to-head points leagues only.

    `winners` = {(week, {team_a, team_b}): winner}: in those regular-season matchups, every simulation
    the other team won is flipped (the margin kept, so category tallies swap), in any scoring; in a
    playoff game between them, the winner advances in every simulation. Comparing
    one winner with the other on the same seed measures what that game is worth to everyone else.

    `keep` (a team id) returns that team's result in every simulation as `by_sim`, so a comparison of two
    runs on the same seed can tell a real difference from noise."""
    if sport.sport is not league.sport:
        raise ValueError(f"{type(sport).__name__} cannot simulate a {league.sport.value} league")
    if force is not None and (track is None or league.scoring.scoring_type is not ScoringType.H2H_POINTS):
        raise ValueError("force needs a tracked team in a head-to-head points league")

    rand = RandomSource(seed)
    cache = cache or SampleCache()
    ids = [t.id for t in league.teams]
    index = {tid: i for i, tid in enumerate(ids)}
    n_teams = len(ids)
    sims = np.arange(n_sims)

    def sample(team: Team, week: int) -> dict[str, np.ndarray]:
        return cache.sample(sport, team, week, league, rand, n_sims)

    wins = np.zeros((n_teams, n_sims))
    losses = np.zeros((n_teams, n_sims))
    ties = np.zeros((n_teams, n_sims))
    for tid, rec in league.records.items():
        if tid in index:
            wins[index[tid]] += rec.wins
            losses[index[tid]] += rec.losses
            ties[index[tid]] += rec.ties

    # Regular season: each matchup is simulated for all sims at once.
    for m in league.remaining_matchups():
        r = sport.score_matchup(
            sample(league.team(m.team_a), m.week), sample(league.team(m.team_b), m.week), league.scoring
        )
        ia, ib = index[m.team_a], index[m.team_b]
        winner = (winners or {}).get((m.week, frozenset((m.team_a, m.team_b))))
        if winner is not None:
            flip = (r.wins < r.losses) if winner == m.team_a else (r.wins > r.losses)
            r = r._replace(wins=np.where(flip, r.losses, r.wins), losses=np.where(flip, r.wins, r.losses))
        if force is not None and m.week == force[0] and track in (m.team_a, m.team_b):
            a_won = force[1] == (m.team_a == track)
            r = r._replace(wins=np.full(n_sims, float(a_won)), losses=np.full(n_sims, float(not a_won)),
                           ties=np.zeros(n_sims))
        wins[ia] += r.wins
        losses[ia] += r.losses
        ties[ia] += r.ties
        wins[ib] += r.losses
        losses[ib] += r.wins
        ties[ib] += r.ties

    # Seeding: the platform's seeds once the regular season is over, otherwise by win
    # percentage. TODO: platform tiebreakers (points for, head-to-head) before then.
    if league.playoff_seeds:
        ranked = sorted((tid for tid in league.playoff_seeds if tid in index), key=league.playoff_seeds.get)
        ranked += [tid for tid in ids if tid not in league.playoff_seeds]
        seeds = np.repeat(np.array([index[tid] for tid in ranked])[:, None], n_sims, axis=1)
    else:
        games = wins + losses + ties
        with np.errstate(divide="ignore", invalid="ignore"):
            pct = np.where(games > 0, (wins + 0.5 * ties) / games, 0.0)
        jitter = rand.for_key("seeding").random((n_teams, n_sims)) * 1e-9
        seeds = np.argsort(-(pct + jitter), axis=0)  # seeds[k, s] = team index of seed k+1 in sim s

    n_playoff = min(league.playoff_teams, n_teams)
    made_playoffs = np.zeros((n_teams, n_sims), dtype=bool)
    made_playoffs[seeds[:n_playoff], sims] = True

    # Playoffs, vectorized across sims: slot arrays hold (team index, seed) per sim; -1 = bye.
    size = 1 << (n_playoff - 1).bit_length()
    slot_team = np.full((size, n_sims), -1)
    slot_seed = np.full((size, n_sims), size + 1)
    for pos, k in enumerate(bracket_order(size)):
        if k <= n_playoff:
            slot_team[pos] = seeds[k - 1]
            slot_seed[pos] = k

    knocked_out = np.zeros(n_teams + 1, dtype=bool)  # last entry stands for "bye"
    for tid in league.eliminated:
        if tid in index:
            knocked_out[index[tid]] = True

    meetings: dict[int, dict[str, float]] = {}
    for week in league.playoff_weeks():
        if len(slot_team) == 1:
            break
        ta, tb = slot_team[0::2], slot_team[1::2]
        sa, sb = slot_seed[0::2], slot_seed[1::2]
        if track is not None and week >= league.current_week:
            me = index[track]
            opp = np.where(ta == me, tb, np.where(tb == me, ta, -1)).max(axis=0)  # -1: not playing
            counts = np.bincount(opp[opp >= 0], minlength=n_teams) / n_sims
            meetings[week] = {ids[i]: float(c) for i, c in enumerate(counts) if c > 0}
        if week < league.current_week:
            # Already played: the team still alive advances.
            a_advances = (tb < 0) | ((ta >= 0) & ~knocked_out[ta])
        else:
            weekly = [sample(t, week) for t in league.teams]
            stacked = {stat: np.stack([w[stat] for w in weekly]) for stat in weekly[0]}
            a_advances = np.empty(ta.shape, dtype=bool)
            for j in range(len(ta)):
                a = {stat: v[ta[j].clip(0), sims] for stat, v in stacked.items()}
                b = {stat: v[tb[j].clip(0), sims] for stat, v in stacked.items()}
                r = sport.score_matchup(a, b, league.scoring)
                a_wins = (r.wins > r.losses) | ((r.wins == r.losses) & (sa[j] < sb[j]))  # ties: higher seed
                a_advances[j] = np.where(tb[j] < 0, True, np.where(ta[j] < 0, False, a_wins))
            for (w, pair), winner in (winners or {}).items():  # a playoff game's result, set
                if w == week and winner in index and len(pair) == 2:
                    wi, li = index[winner], index[next(t for t in pair if t != winner)]
                    a_advances = np.where(((ta == wi) & (tb == li)) | ((ta == li) & (tb == wi)), ta == wi, a_advances)
            if force is not None and week == force[0]:
                me = index[track]
                a_advances = np.where(ta == me, force[1], np.where(tb == me, not force[1], a_advances))
        slot_team = np.where(a_advances, ta, tb)
        slot_seed = np.where(a_advances, sa, sb)
    champions = slot_team[0]

    return SeasonOutlook(
        n_sims=n_sims,
        seed=seed,
        teams={
            tid: TeamOutlook(
                team_id=tid,
                expected_wins=float(wins[i].mean()),
                expected_losses=float(losses[i].mean()),
                expected_ties=float(ties[i].mean()),
                playoff_odds=float(made_playoffs[i].mean()),
                title_odds=float((champions == i).mean()),
            )
            for tid, i in index.items()
        },
        meetings=meetings,
        by_sim={"title": champions == index[keep], "playoffs": made_playoffs[index[keep]].copy()} if keep else {},
    )
