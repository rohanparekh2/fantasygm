import { api, type League, type LineupSwap, type Matchup, type StartSit, type StatOdds } from "../api";
import { pct, signed } from "../format";
import { useShared } from "../hooks";
import { Meter } from "./charts";
import { ErrorCard, Loading, PlayerName, Section } from "./common";
import { WeekChip } from "./MoveRows";
import { PickupList } from "./PickupList";
import { WeekLineups } from "./WeekLineups";

// This week, split in two views: Lineup (the matchup and start/sit) and Pickups (streams).
// Home shows the same data, so requests are shared (useShared) rather than repeated.

const keyOf = (league: League, me: string, what: string) => `${league.key}|${league.loaded_at ?? ""}|${me}|${what}`;
export const useMatchup = (league: League, me: string) =>
  useShared(keyOf(league, me, "matchup"), () => api.matchup(league.key, me));
export const useStartSit = (league: League, me: string) =>
  useShared(keyOf(league, me, "startsit"), () => api.startSit(league.key, me));
export const useStreams = (league: League, me: string) =>
  useShared(keyOf(league, me, "streams"), () => api.streams(league.key, me));

export function LineupView({ league, me }: { league: League; me: string }) {
  const matchup = useMatchup(league, me);
  const lineup = useStartSit(league, me);

  if (matchup.error) return <ErrorCard error={matchup.error} retry={matchup.reload} />;
  if (!matchup.data) return <Loading label="Simulating this week's matchup…" />;
  const m = matchup.data.matchup;
  const sides = matchup.data.sides ?? [];
  const categories = league.sport === "basketball";
  // A bye (or out of the playoffs): this week's lineup counts for nothing, so there's nothing to start or sit.
  const nothingToSet = !m && !!lineup.data && lineup.data.lineup.length === 0 && lineup.data.days.length === 0;
  return (
    <>
      {m ? <MatchupHero league={league} m={m} /> : (
        <div className="state-card">
          <div>
            <div className="state-title">No matchup for you this week</div>
            <div className="muted">{matchup.data.reason}</div>
          </div>
        </div>
      )}

      {sides.length > 0 && (
        <Section title={m ? "Matchup" : "Your team"}
          sub={m
            ? categories
              ? "Each side's players and the games they have left this week that count."
              : `The lineups the odds assume: each side's best by this week's projections.${m.in_progress ? " Scores marked F are final." : ""}`
            : categories
              ? "Your players and their games this week."
              : "Your best lineup by this week's projections."}>
          <WeekLineups sides={sides} categories={categories} />
        </Section>
      )}

      {!nothingToSet && (
        <Section title="Start/sit"
          sub={categories ? "Who to sit on days you have more players with games than spots." : "The lineup with the best chance to beat your opponent."}>
          {lineup.error ? <ErrorCard error={lineup.error} retry={lineup.reload} /> : !lineup.data ? (
            <Loading label="Simulating your lineup options…" />
          ) : (
            <Lineup s={lineup.data} categories={categories} />
          )}
        </Section>
      )}

      {m && categories && (
        <Section title={categories ? "Category by category" : "Score"}
          sub={m.in_progress ? "So far, projected finish, and your chance to win each line." : "Projected totals and your chance to win each line."}>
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
                  {categories && <th className="num" title="How much a small push in this category alone (about one good game) moves your chance to win the week">In play</th>}
                  <th aria-label="Outlook" />
                </tr>
              </thead>
              <tbody>
                {m.stats.map((s) => <StatRow key={s.stat} s={s} inProgress={m.in_progress} categories={categories} />)}
              </tbody>
            </table>
          </div>
        </Section>
      )}
    </>
  );
}

export function PickupsView({ league, me, onSeasonImpact }: {
  league: League; me: string; onSeasonImpact: (add: string, drop: string) => void;
}) {
  const streams = useStreams(league, me);
  const categories = league.sport === "basketball";
  return (
    <Section title="Pickups for this week"
      sub={categories
        ? "Free agents who'd most improve this week's matchup, who to drop, and when."
        : "Free agents who'd most raise your title odds over the next three weeks, and who to drop."}>
      {streams.error ? <ErrorCard error={streams.error} retry={streams.reload} /> : !streams.data ? (
        <Loading label="Trying every free agent in your lineup…" />
      ) : (
        <PickupList p={streams.data} categories={categories} onSeasonImpact={onSeasonImpact} />
      )}
    </Section>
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

function StatRow({ s, inProgress, categories }: { s: StatOdds; inProgress: boolean; categories: boolean }) {
  const outlook = s.punted
    ? ["Punted", "weak"]
    : s.win >= 0.7 ? ["Likely win", "good"] : s.win <= 0.3 ? ["Likely loss", "weak"] : ["Toss-up", "close"];
  return (
    <tr>
      <td className="strong">{s.stat}{!s.higher_is_better && <span className="muted small"> (lower wins)</span>}</td>
      {inProgress && <td className="num muted">{fmt(s.stat, s.mine_now)}</td>}
      <td className="num strong">{fmt(s.stat, s.mine_proj)}</td>
      {inProgress && <td className="num muted">{fmt(s.stat, s.theirs_now)}</td>}
      <td className="num">{fmt(s.stat, s.theirs_proj)}</td>
      <td><Meter value={s.win} label={`Chance to win ${s.stat}`} /></td>
      {categories && <td className="num">{s.leverage === null ? "—" : signed(s.leverage * 100, 0)}</td>}
      <td><span className={`tag ${outlook[1]}`}>{outlook[0]}</span></td>
    </tr>
  );
}

function Lineup({ s, categories }: { s: StartSit; categories: boolean }) {
  const pctObjective = s.objective === "chance to win";
  const show = (v: number) => (pctObjective ? pct(v, 1) : v.toFixed(2));
  const gain = s.best - s.by_points;
  if (s.note && s.lineup.length === 0 && s.days.length === 0) return <div className="empty">{s.note}</div>;
  return (
    <>
      <div className="lineup-head">
        <div>
          <div className="tile-label">{pctObjective ? "Chance to win with this lineup" : "Categories expected with this lineup"}</div>
          <div className="tile-value">{show(s.best)}</div>
        </div>
        <div className="muted small">
          {Math.abs(gain) < (pctObjective ? 0.001 : 0.005)
            ? `Same as the usual lineup (${categories ? "starters by season value" : "highest projections"}).`
            : <>
                {pctObjective ? `Usual lineup: ${show(s.by_points)}.` : `${signed(gain, 2)} categories over the usual lineup (${show(s.by_points)}).`}
                <WeekChip change={s.win_change} />
              </>}
          {s.note && <> {s.note}</>}
        </div>
      </div>
      {s.changes.length > 0 && (
        <ul className="reasons changes">
          {s.changes.map((c) => <li key={c.start.id + (c.day ?? "")}><SwapLine c={c} /></li>)}
        </ul>
      )}
      {s.lineup.length > 0 && (
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Slot</th><th>Player</th><th className="num">Projected</th></tr></thead>
            <tbody>
              {s.lineup.map((x) => (
                <tr key={x.player.id}>
                  <td className="muted">{x.slot}</td>
                  <td><PlayerName player={x.player} link />{s.changes.some((c) => c.start.id === x.player.id) && <span className="tag good">Start</span>}</td>
                  <td className="num">{x.projection.toFixed(1)}</td>
                </tr>
              ))}
              {s.bench.map((x) => (
                <tr key={x.player.id} className="muted">
                  <td>BN</td>
                  <td><PlayerName player={x.player} link />{s.changes.some((c) => c.sit.id === x.player.id) && <span className="tag weak">Sit</span>}</td>
                  <td className="num">{x.projection.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {s.days.length > 0 && (
        <ul className="reasons">
          {s.days.filter((d) => d.sitting.length > 0).map((d) => (
            <li key={d.day}>
              <strong>{new Date(`${d.day}T12:00:00`).toLocaleDateString(undefined, { weekday: "short" })}</strong>: sit{" "}
              {d.sitting.map((x) => x.player.name).join(", ")}
            </li>
          ))}
          {s.days.every((d) => d.sitting.length === 0) && <li>Everyone with a game can start every day.</li>}
        </ul>
      )}
      {s.locked.length > 0 && <div className="muted small">Already played: {s.locked.map((p) => p.name).join(", ")}</div>}
      {s.close_calls.length > 0 && (
        <div className="muted small close-calls">
          Close calls: {s.close_calls.slice(0, 4).map((c) => (
            `${c.day ? new Date(`${c.day}T12:00:00`).toLocaleDateString(undefined, { weekday: "short" }) + " " : ""}${c.start.name} for ${c.sit.name} (${pctObjective ? signed(c.change * 100, 1) + " pts" : signed(c.change, 2)})`
          )).join("; ")}
        </div>
      )}
    </>
  );
}

function SwapLine({ c }: { c: LineupSwap }) {
  return <>{c.reason || `Start ${c.start.name} over ${c.sit.name}`}<WeekChip change={c.win_change} /></>;
}
