import { api, type League, type Matchup, type StatOdds, type StreamOption } from "../api";
import { pct, pts, signed } from "../format";
import { useAsync } from "../hooks";
import { Meter } from "./charts";
import { ErrorCard, Loading, PlayerName, Section } from "./common";

interface Props {
  league: League;
  me: string;
  onSeasonImpact: (add: string, drop: string) => void;
}

export function ThisWeek({ league, me, onSeasonImpact }: Props) {
  const matchup = useAsync(() => api.matchup(league.key, me), [league.key, me]);
  const streams = useAsync(() => api.streams(league.key, me), [league.key, me]);

  if (matchup.error) return <ErrorCard error={matchup.error} retry={matchup.reload} />;
  if (!matchup.data) return <Loading label="Simulating this week's matchup…" />;
  const m = matchup.data.matchup;
  if (!m) {
    return (
      <div className="state-card">
        <div>
          <div className="state-title">No matchup for you this week</div>
          <div className="muted">{matchup.data.reason}</div>
        </div>
      </div>
    );
  }

  const categories = league.sport === "basketball";
  return (
    <>
      <MatchupHero league={league} m={m} />

      <Section
        title={categories ? "Category by category" : "Score"}
        sub={m.in_progress
          ? "Scored so far, where each team is projected to finish, and your chance to win each line. Only the rest of the week is simulated."
          : "Projected totals and your chance to win each line."}>
        <div className="table-wrap">
          <table className="table matchup">
            <thead>
              <tr>
                <th>{categories ? "Category" : ""}</th>
                {m.in_progress && <th className="num">You so far</th>}
                <th className="num">You (proj.)</th>
                {m.in_progress && <th className="num">Them so far</th>}
                <th className="num">Them (proj.)</th>
                <th>Your chance to win it</th>
                <th aria-label="Outlook" />
              </tr>
            </thead>
            <tbody>
              {m.stats.map((s) => <StatRow key={s.stat} s={s} inProgress={m.in_progress} />)}
            </tbody>
          </table>
        </div>
      </Section>

      <Section
        title="Pickups for this week"
        sub={categories
          ? "Free agents who'd most improve this week's matchup, each with the best player to drop. Players with more games left this week help most."
          : "Free agents who'd most raise your chance of winning this week, each with the best player to drop."}>
        {streams.error ? <ErrorCard error={streams.error} retry={streams.reload} /> : !streams.data ? (
          <Loading label="Trying every free agent in your lineup…" />
        ) : streams.data.length === 0 ? (
          <div className="empty">No free agent would improve this week's matchup.</div>
        ) : (
          <ul className="streams">
            {streams.data.map((o) => (
              <StreamRow key={o.add.id} o={o} categories={categories} onSeasonImpact={() => onSeasonImpact(o.add.id, o.drop.id)} />
            ))}
          </ul>
        )}
      </Section>
    </>
  );
}

function MatchupHero({ league, m }: { league: League; m: Matchup }) {
  const categories = league.sport === "basketball";
  const n = m.stats.length;
  const theirs = n - m.expected_wins - m.stats.reduce((a, s) => a + s.tie, 0);
  const asOf = league.progress?.as_of ? new Date(`${league.progress.as_of}T12:00:00`) : null;
  const status = !m.in_progress
    ? "Not started"
    : asOf
      ? `In progress · stats through ${new Date(asOf.getTime() - 86400000).toLocaleDateString(undefined, { weekday: "long" })}`
      : "In progress · finished games counted";
  return (
    <div className="hero">
      <div className="hero-main">
        <div className="eyebrow">
          {m.kind === "regular" ? `Week ${m.week}` : m.kind === "playoff" ? `Playoffs · ${m.round_name}` : "Consolation bracket"}{" "}
          vs {m.opponent_name}
        </div>
        <div className="hero-figure">{pct(m.win, 0)}</div>
        <div className="muted">
          {m.kind === "playoff"
            ? m.round_name === "Championship" ? "chance to win the title" : "chance to advance"
            : "chance to win the week"}
          {categories ? " (more categories than them)" : ""}
        </div>
      </div>
      <div className="tiles">
        {categories ? (
          <div className="tile">
            <div className="tile-label">Projected category score</div>
            <div className="tile-value">{m.expected_wins.toFixed(1)}–{theirs.toFixed(1)}</div>
            <div className="muted small">Each category counts in the standings</div>
          </div>
        ) : (
          <div className="tile">
            <div className="tile-label">Projected score</div>
            <div className="tile-value">{m.stats[0].mine_proj.toFixed(1)}–{m.stats[0].theirs_proj.toFixed(1)}</div>
            {m.in_progress && m.stats[0].mine_now !== null && (
              <div className="muted small">{m.stats[0].mine_now.toFixed(1)}–{m.stats[0].theirs_now?.toFixed(1)} so far</div>
            )}
          </div>
        )}
        <div className="tile">
          <div className="tile-label">Status</div>
          <div className="tile-value status">{m.in_progress ? "Live" : "Upcoming"}</div>
          <div className="muted small">{status}</div>
        </div>
        <div className="tile">
          <div className="tile-label">Simulations</div>
          <div className="tile-value">{m.n_sims.toLocaleString()}</div>
          <div className="muted small">of the rest of the week</div>
        </div>
      </div>
    </div>
  );
}

function fmt(stat: string, v: number | null) {
  if (v === null) return "—";
  if (stat.endsWith("%")) return v.toFixed(3).replace(/^0/, "");
  return stat === "Points" ? v.toFixed(1) : Math.round(v).toString();
}

function StatRow({ s, inProgress }: { s: StatOdds; inProgress: boolean }) {
  const outlook = s.win >= 0.7 ? ["Likely win", "good"] : s.win <= 0.3 ? ["Likely loss", "weak"] : ["Toss-up", "close"];
  return (
    <tr>
      <td className="strong">{s.stat}{!s.higher_is_better && <span className="muted small"> (lower wins)</span>}</td>
      {inProgress && <td className="num muted">{fmt(s.stat, s.mine_now)}</td>}
      <td className="num strong">{fmt(s.stat, s.mine_proj)}</td>
      {inProgress && <td className="num muted">{fmt(s.stat, s.theirs_now)}</td>}
      <td className="num">{fmt(s.stat, s.theirs_proj)}</td>
      <td><Meter value={s.win} label={`Chance to win ${s.stat}`} /></td>
      <td><span className={`tag ${outlook[1]}`}>{outlook[0]}</span></td>
    </tr>
  );
}

function StreamRow({ o, categories, onSeasonImpact }: { o: StreamOption; categories: boolean; onSeasonImpact: () => void }) {
  return (
    <li className="stream">
      <div className="stream-move">
        <div>
          <span className="tag good">Add</span> <PlayerName player={o.add} />
          {o.games_left !== null && <span className="games">{o.games_left} game{o.games_left === 1 ? "" : "s"} left</span>}
        </div>
        <div>
          <span className="tag weak">Drop</span> <PlayerName player={o.drop} />
        </div>
      </div>
      <div className="stream-effect">
        {categories ? (
          <div className="mini-value up"><span aria-hidden>▲</span> {signed(o.expected_wins_change, 2)} categories</div>
        ) : (
          <div className="mini-value up"><span aria-hidden>▲</span> {pts(o.win_change)}</div>
        )}
        <div className="mini-label">{categories ? "expected this week" : "chance to win this week"}</div>
        {o.stat_changes.length > 0 && categories && (
          <div className="flips">
            {o.stat_changes.slice(0, 3).map((c) => (
              <span key={c.stat} className={`flip ${c.after > c.before ? "up" : "down"}`}>
                {c.stat} {pct(c.before, 0)} → {pct(c.after, 0)}
                {c.before < 0.5 !== c.after < 0.5 && <strong> flips</strong>}
              </span>
            ))}
          </div>
        )}
      </div>
      <button className="btn ghost small" onClick={onSeasonImpact}>Season impact</button>
    </li>
  );
}
