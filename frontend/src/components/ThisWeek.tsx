import { api, type League, type LineupSwap, type Matchup, type StartSit, type StatOdds, type StreamOption, type StreamPlan } from "../api";
import { pct, pts, signed } from "../format";
import { useShared } from "../hooks";
import { Meter } from "./charts";
import { ErrorCard, Loading, PlayerName, Section } from "./common";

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
  const categories = league.sport === "basketball";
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

      <Section title="Start/sit"
        sub={categories ? "Who to sit on days you have more players with games than spots." : "The lineup with the best chance to beat your opponent."}>
        {lineup.error ? <ErrorCard error={lineup.error} retry={lineup.reload} /> : !lineup.data ? (
          <Loading label="Simulating your lineup options…" />
        ) : (
          <Lineup s={lineup.data} categories={categories} />
        )}
      </Section>

      {m && (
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
        <Streams p={streams.data} categories={categories} regularWeeks={league.regular_season_weeks}
          onSeasonImpact={onSeasonImpact} />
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
            : `${pctObjective ? signed(gain * 100, 1) + " pts" : signed(gain, 2) + " categories"} over the usual lineup (${show(s.by_points)}).`}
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
                  <td><PlayerName player={x.player} />{s.changes.some((c) => c.start.id === x.player.id) && <span className="tag good">Start</span>}</td>
                  <td className="num">{x.projection.toFixed(1)}</td>
                </tr>
              ))}
              {s.bench.map((x) => (
                <tr key={x.player.id} className="muted">
                  <td>BN</td>
                  <td><PlayerName player={x.player} />{s.changes.some((c) => c.sit.id === x.player.id) && <span className="tag weak">Sit</span>}</td>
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
  return <>{c.reason || `Start ${c.start.name} over ${c.sit.name}`}</>;
}

function Streams({ p, categories, regularWeeks, onSeasonImpact }: {
  p: StreamPlan; categories: boolean; regularWeeks: number; onSeasonImpact: (add: string, drop: string) => void;
}) {
  const inPlan = new Set(p.plan.map((o) => o.add.id));
  return (
    <>
      <div className="muted small stream-rules">
        {p.adds_left !== null ? <><strong>{p.adds_left} pickups left</strong> · {p.rules}</> : <>Pickups: {p.rules}</>}
      </div>
      {p.objective === "title" && p.stakes.length > 0 && (
        <div className="stakes" aria-label="What winning each week is worth">
          <span className="tile-label">Ranked by title odds. A win is worth</span>
          {p.stakes.map((s) => (
            <span key={s.week} className={`stake ${s.worth < 0.002 ? "quiet" : ""}`}>
              Wk {s.week}{s.week > regularWeeks ? " (playoffs)" : ""}: <b>{titlePts(s.worth).slice(1)}</b>
            </span>
          ))}
        </div>
      )}
      {p.note && p.options.length === 0 ? (
        <div className="empty">{p.note}</div>
      ) : (
        <>
          {p.plan.length > 0 && (
            <div className="stream-plan">
              <div className="tile-label">The plan{p.plan.length > 1 ? `: ${p.plan.length} moves` : ""}</div>
              <ol>
                {p.plan.map((o) => <li key={o.add.id}>{o.reasons[0]}</li>)}
              </ol>
            </div>
          )}
          <ul className="streams">
            {p.options.map((o) => (
              <StreamRow key={o.add.id} o={o} categories={categories} planned={inPlan.has(o.add.id)} regularWeeks={regularWeeks}
                title={p.objective === "title"}
                onSeasonImpact={() => onSeasonImpact(o.add.id, o.drop.id)} />
            ))}
          </ul>
        </>
      )}
    </>
  );
}

function when(o: StreamOption) {
  if (!o.move_on) return null;
  return new Date(`${o.move_on}T12:00:00`).toLocaleDateString(undefined, { weekday: "short" });
}

function StreamRow({ o, categories, planned, regularWeeks, title, onSeasonImpact }: {
  o: StreamOption; categories: boolean; planned: boolean; regularWeeks: number; title: boolean; onSeasonImpact: () => void;
}) {
  return (
    <li className="stream">
      <div className="stream-move">
        <div>
          <span className="tag good">Add</span> <PlayerName player={o.add} />
          {o.games_left !== null && <span className="games">{o.games_left} game{o.games_left === 1 ? "" : "s"} that count</span>}
          {when(o) && <span className="games">move {when(o)}</span>}
          {planned && <span className="tag good">In the plan</span>}
        </div>
        <div>
          <span className="tag weak">Drop</span> <PlayerName player={o.drop} />
        </div>
      </div>
      <div className="stream-effect">
        {categories ? (
          <div className="mini-value up"><span aria-hidden>▲</span> {signed(o.expected_wins_change, 2)} categories</div>
        ) : title ? (
          <div className="mini-value up"><span aria-hidden>▲</span> {titlePts(o.score)}</div>
        ) : (
          <div className="mini-value up"><span aria-hidden>▲</span> {pts(o.weeks.length > 1 ? o.score : o.win_change)}</div>
        )}
        <div className="mini-label">
          {categories ? "expected this week"
            : title ? `title odds, ${o.weeks.length > 1 ? weekSpan(o, regularWeeks) : `week ${o.weeks[0].week}`}`
            : o.weeks.length > 1 ? `chance to win, ${weekSpan(o, regularWeeks)}` : "chance to win this week"}
        </div>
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
        {o.headline && !categories && <div className="headline">{o.headline}</div>}
        <details className="why">
          <summary>Why?</summary>
          <ul className="reasons">
            {o.reasons.map((r) => <li key={r}>{r}</li>)}
          </ul>
        </details>
      </div>
      <button className="btn ghost small" onClick={onSeasonImpact}>Season impact</button>
    </li>
  );
}

/** "weeks 14–16 (incl. playoffs)", or "weeks 14, 16" when a bye week is skipped. */
function weekSpan(o: StreamOption, regularWeeks: number) {
  const ws = o.weeks.map((w) => w.week);
  const runs = ws.every((w, i) => i === 0 || w === ws[i - 1] + 1);
  const span = runs ? `weeks ${ws[0]}–${ws[ws.length - 1]}` : `weeks ${ws.join(", ")}`;
  return ws.some((w) => w > regularWeeks) ? `${span} (incl. playoffs)` : span;
}

/** Title odds in percentage points, with a second decimal when small: "+0.04 pts", "+1.3 pts". */
function titlePts(x: number) {
  const v = x * 100;
  return `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(Math.abs(v) < 0.1 ? 2 : 1)} pts`;
}
