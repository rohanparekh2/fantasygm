import type { WeekSide, WeekSpot } from "../api";
import { PlayerName } from "./common";

const SPOT_NOTE: Record<WeekSpot["state"], string> = {
  start: "", bench: "", played: "Played", bye: "Bye", out: "Out", empty: "Empty",
};

/** This week's matchup, player by player: both lineups side by side, slot by slot (football), or
 * each side's games left (basketball). With one side (a bye), just that team. */
export function WeekLineups({ sides, categories }: { sides: WeekSide[]; categories: boolean }) {
  if (sides.length === 0) return null;
  if (categories) return <GamesLeft sides={sides} />;
  const [mine, theirs] = sides;
  if (!theirs) return <OneSide side={mine} />;
  return (
    <div className="h2h">
      <div className="h2h-row h2h-head">
        <SideTotal side={mine} />
        <span />
        <span />
        <span />
        <SideTotal side={theirs} right />
      </div>
      {mine.starters.map((a, i) => {
        const b = theirs.starters[i];
        return (
          <div className="h2h-row" key={i}>
            <SpotName s={a} />
            <SpotPoints s={a} />
            <span className="h2h-slot">{a.slot}</span>
            <SpotPoints s={b} />
            <SpotName s={b} right />
          </div>
        );
      })}
      <details className="h2h-bench">
        <summary>Benches</summary>
        <div className="h2h-benches">
          {[mine, theirs].map((side) => (
            <div key={side.team_id}>
              <div className="tile-label">{side.name}</div>
              <BenchList spots={side.bench} />
            </div>
          ))}
        </div>
      </details>
    </div>
  );
}

function SideTotal({ side, right = false }: { side: WeekSide; right?: boolean }) {
  return (
    <div className={`h2h-total${right ? " right" : ""}`}>
      <div className="h2h-team">{side.name}</div>
      <div className="h2h-proj">{side.projected?.toFixed(1)}</div>
      <div className="muted small">{side.so_far !== null ? `${side.so_far.toFixed(1)} so far · projected` : "projected"}</div>
    </div>
  );
}

function SpotName({ s, right = false }: { s?: WeekSpot; right?: boolean }) {
  return (
    <div className={`h2h-name${right ? " right" : ""}`}>
      {s?.player ? <PlayerName player={s.player} link />
        : <span className={s?.state === "empty" ? "h2h-empty" : "muted"} title={s?.state === "empty" ? "Nobody on the roster can play this slot this week" : undefined}>{s ? SPOT_NOTE[s.state] : ""}</span>}
    </div>
  );
}

/** A finished player's points, or the projection of one still to play. */
function Pts({ s }: { s: WeekSpot }) {
  if (s.points !== null) return <span className="h2h-pts final" title="Final: his game is over">{s.points.toFixed(1)}</span>;
  if (s.projection !== null) return <span className="h2h-pts">{s.projection.toFixed(1)}</span>;
  return <span className="h2h-pts muted">{s.player ? SPOT_NOTE[s.state] : "–"}</span>;
}

function SpotPoints({ s }: { s?: WeekSpot }) {
  return s ? <Pts s={s} /> : <span />;
}

function BenchList({ spots }: { spots: WeekSpot[] }) {
  if (spots.length === 0) return <div className="muted small">Nobody on the bench.</div>;
  return (
    <ul className="bench-list">
      {spots.map((s) => s.player && (
        <li key={s.player.id} className={s.state === "bench" ? "" : "dim"}>
          <PlayerName player={s.player} link />
          <Pts s={s} />
        </li>
      ))}
    </ul>
  );
}

/** One team's lineup (a bye, or no matchup set yet): starters slot by slot, then the bench. */
function OneSide({ side }: { side: WeekSide }) {
  return (
    <div className="table-wrap">
      <table className="table">
        <thead><tr><th>Slot</th><th>Player</th><th className="num">Projected</th></tr></thead>
        <tbody>
          {side.starters.map((s, i) => (
            <tr key={i}>
              <td className="muted">{s.slot}</td>
              <td>{s.player ? <PlayerName player={s.player} link /> : <span className="muted">{SPOT_NOTE[s.state]}</span>}</td>
              <td className="num"><Pts s={s} /></td>
            </tr>
          ))}
          {side.bench.map((s) => s.player && (
            <tr key={s.player.id} className="muted">
              <td>BN</td>
              <td><PlayerName player={s.player} link /></td>
              <td className="num"><Pts s={s} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Basketball: each side's players with the games they have left this week that count. */
function GamesLeft({ sides }: { sides: WeekSide[] }) {
  return (
    <div className={sides.length > 1 ? "h2h-benches" : ""}>
      {sides.map((side) => {
        const total = side.bench.reduce((a, s) => a + (s.games ?? 0), 0);
        return (
          <div key={side.team_id}>
            <div className="h2h-games-head">
              <span className="h2h-team">{side.name}</span>
              <span className="muted small">{total} games left that count</span>
            </div>
            <ul className="bench-list">
              {side.bench.map((s) => s.player && (
                <li key={s.player.id} className={s.games ? "" : "dim"}>
                  <PlayerName player={s.player} link />
                  <span className="h2h-pts">{s.state === "out" ? "Out" : `${s.games} ${s.games === 1 ? "game" : "games"}`}</span>
                </li>
              ))}
            </ul>
          </div>
        );
      })}
    </div>
  );
}
