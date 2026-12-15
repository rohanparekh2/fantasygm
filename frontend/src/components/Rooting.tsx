import { api, type GameStakes, type League } from "../api";
import { pct, pts } from "../format";
import { useShared } from "../hooks";
import { ErrorCard, Loading, Section } from "./common";

/** Who to root for: every game this week, by what it's worth to me. */
export function useRootFor(league: League, me: string) {
  return useShared(`${league.key}|${league.loaded_at ?? ""}|root|${me}`, () => api.rootFor(league.key, me));
}

/** A change in my odds as a chip: green up, red down, grey when it's under 0.1 pts. */
export function OddsChip({ label, change }: { label: string; change: number }) {
  const tone = Math.abs(change) < 0.001 ? "" : change > 0 ? "fair" : "cost";
  return <span className={`pick-when inline ${tone}`}>{label} {pts(change)}</span>;
}

/** The full guide, for the standings page. */
export function RootingGuide({ league, me }: { league: League; me: string }) {
  const root = useRootFor(league, me);
  return (
    <Section title="Who to root for"
      sub="Every game this week, simulated with each side winning: how much each result moves your title and playoff odds.">
      {root.error ? <ErrorCard error={root.error} retry={root.reload} />
        : !root.data ? <Loading label="Simulating the season with each of this week's results…" />
        : root.data.games.length === 0 ? <div className="empty">No regular-season games left to root for.</div>
        : <ul className="root-list">{root.data.games.map((g) => <GameLine key={g.a.team_id} g={g} me={me} />)}</ul>}
    </Section>
  );
}

/** Title and playoff chips, leaving out one that doesn't move (under 0.1 pts) unless both don't. */
function Chips({ g }: { g: GameStakes }) {
  const title = Math.abs(g.title_change) >= 0.001;
  const playoff = Math.abs(g.playoff_change) >= 0.001;
  return (
    <span className="root-chips">
      {(title || !playoff) && <OddsChip label="Title" change={g.title_change} />}
      {playoff && <OddsChip label="Playoffs" change={g.playoff_change} />}
    </span>
  );
}

function GameLine({ g, me }: { g: GameStakes; me: string }) {
  const [fav, other] = g.root_for === g.b.team_id ? [g.b, g.a] : [g.a, g.b];
  if (g.mine) {
    const them = g.a.team_id === me ? g.b : g.a;
    const mine = g.a.team_id === me ? g.a : g.b;
    const moot = Math.abs(g.title_change) < 0.001 && Math.abs(g.playoff_change) < 0.001;
    return (
      <li className="root-line mine">
        <span className="root-text">
          <b>Your game vs {them.name}</b>
          <span className="muted small">
            {mine.win != null && ` · you're ${pct(mine.win, 0)} to win`}
            {moot ? " · win or lose, your odds barely change"
              : g.title_change <= -0.001 && Math.abs(g.playoff_change) < 0.001
              ? " · you're in either way; the playoff bracket after a win is a little tougher"
              : " · a win is worth"}
          </span>
        </span>
        {!moot && <Chips g={g} />}
      </li>
    );
  }
  if (!g.root_for) {
    return (
      <li className="root-line idle">
        <span className="root-text muted">{g.a.name} vs {g.b.name} <span className="small">· doesn't matter to you</span></span>
      </li>
    );
  }
  return (
    <li className="root-line">
      <span className="root-text">
        Root for <b>{fav.name}</b> over {other.name}
        {fav.win != null && <span className="muted small"> · {pct(fav.win, 0)} to win</span>}
      </span>
      <Chips g={g} />
    </li>
  );
}
