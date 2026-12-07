import { useEffect, useRef, useState } from "react";
import { api, type AddDropResult, type Job, type League, type Player } from "../api";
import { pct, pts, signed, stat } from "../format";
import { useAsync } from "../hooks";
import { ProfileChange } from "./charts";
import { ErrorCard, Loading, PlayerName, Section } from "./common";
import { ImpactCard } from "./TradeResult";
import { Progress, Stat } from "./TradeFinder";

export interface PickupsState {
  me: string;
  job: Job<{ suggestions: AddDropResult[] }>;
}

interface Props {
  league: League;
  me: string;
  add: string | null;
  drop: string | null;
  onChange: (patch: { add?: string | null; drop?: string | null }) => void;
  state: PickupsState | null;
  setState: (s: PickupsState | null) => void;
}

const STAGES: Record<string, string> = {
  starting: "Starting…",
  baseline: "Simulating the season as is…",
  screening: "Trying every free agent with every drop…",
  simulating: "Simulating the most promising pickups",
  done: "Done",
};

export function Waivers({ league, me, add, drop, onChange, state, setState }: Props) {
  const evaluator = useRef<HTMLDivElement>(null);
  const open = (a: string, d: string) => {
    onChange({ add: a, drop: d });
    evaluator.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };
  return (
    <>
      <BestPickups league={league} me={me} state={state} setState={setState} onOpen={open} />
      <div ref={evaluator}>
        <Evaluator league={league} me={me} add={add} drop={drop} onChange={onChange} />
      </div>
    </>
  );
}

function BestPickups({ league, me, state, setState, onOpen }: {
  league: League; me: string; state: PickupsState | null; setState: (s: PickupsState | null) => void;
  onOpen: (add: string, drop: string) => void;
}) {
  const [error, setError] = useState<unknown>(null);
  const stateRef = useRef(state);
  stateRef.current = state;
  const job = state?.me === me ? state.job : null;
  const running = job?.status === "running";

  useEffect(() => {
    if (!running || !job) return;
    const id = setInterval(async () => {
      try {
        const next = await api.job<{ suggestions: AddDropResult[] }>(job.id);
        const cur = stateRef.current;
        if (cur && cur.job.id === next.id) setState({ ...cur, job: next });
      } catch (e) {
        setError(e);
      }
    }, 400);
    return () => clearInterval(id);
  }, [running, job?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = async () => {
    setError(null);
    try {
      const { job_id } = await api.pickups(league.key, { me });
      setState({ me, job: { id: job_id, status: "running", stage: "starting", progress: 0, total: 0, result: null, error: null } });
    } catch (e) {
      setError(e);
    }
  };

  const found = job?.status === "done" ? job.result?.suggestions ?? [] : null;
  return (
    <Section title="Best pickups"
      sub="Every free agent, paired with each of your most droppable players, judged by how much the move raises your title and playoff odds for the rest of the season."
      actions={<button className="btn primary" onClick={start} disabled={running}>{running ? "Searching…" : found ? "Search again" : "Find best pickups"}</button>}>
      {running && job && <Progress job={job} stages={STAGES} />}
      {error != null && <ErrorCard error={error} />}
      {job?.status === "error" && <ErrorCard error={job.error} />}
      {!job && <div className="empty">Search the waiver wire for moves that raise your odds.</div>}
      {found && found.length === 0 && <div className="empty">No free agent would raise your odds. Your roster is in good shape.</div>}
      {found && found.length > 0 && (
        <ol className="pickups">
          {found.map((s, i) => (
            <li key={s.add.id} className="pickup">
              <div className="rank">{i + 1}</div>
              <div className="pickup-move">
                <div><span className="tag good">Add</span> <PlayerName player={s.add} /></div>
                <div><span className="tag weak">Drop</span> {s.drop && <PlayerName player={s.drop} />}</div>
              </div>
              <div className="suggestion-stats">
                <Stat label="Title odds" value={pts(s.impact.title_odds_change)} good={s.impact.title_odds_change >= 0} />
                <Stat label="Playoff odds" value={pts(s.impact.playoff_odds_change)} good={s.impact.playoff_odds_change >= 0} />
                <Stat label={`Proj. ${league.wins_label}`} value={signed(s.impact.expected_wins_change)} good={s.impact.expected_wins_change >= 0} />
              </div>
              <button className="btn small" onClick={() => onOpen(s.add.id, s.drop!.id)}>Details</button>
            </li>
          ))}
        </ol>
      )}
    </Section>
  );
}

function Evaluator({ league, me, add, drop, onChange }: {
  league: League; me: string; add: string | null; drop: string | null;
  onChange: (patch: { add?: string | null; drop?: string | null }) => void;
}) {
  const fas = useAsync(() => api.freeAgents(league.key), [league.key]);
  const mine = useAsync(() => api.team(league.key, me), [league.key, me]);
  const [query, setQuery] = useState("");
  const [result, setResult] = useState<AddDropResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const run = async (a = add, d = drop) => {
    if (!a) return;
    setRunning(true);
    setError(null);
    try {
      setResult(await api.addDrop(league.key, { me, add: a, drop: d }));
    } catch (e) {
      setError(e);
    } finally {
      setRunning(false);
    }
  };

  // Run whenever a complete move is chosen (including from a link or the pickups list).
  useEffect(() => {
    setResult(null);
    if (add && drop) void run(add, drop);
  }, [add, drop, me]); // eslint-disable-line react-hooks/exhaustive-deps

  const columns = league.sport === "basketball" ? ["PTS", "REB", "AST", "STL", "BLK", "3PM", "G/wk"] : ["Pts/wk"];
  const shown = (fas.data ?? []).filter((p) => p.name.toLowerCase().includes(query.trim().toLowerCase())).slice(0, 40);
  const addPlayer = fas.data?.find((p) => p.id === add);
  const dropPlayer = mine.data?.players.find((p) => p.id === drop);

  return (
    <Section title="Evaluate a pickup" sub="Choose a free agent and who you'd drop to see how the move changes your season.">
      <div className="builder">
        <div className="builder-col">
          <div className="col-head">
            <input className="search" placeholder="Search free agents" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search free agents" />
          </div>
          {fas.error ? <ErrorCard error={fas.error} /> : !fas.data ? <Loading label="Loading free agents…" /> : (
            <FaList players={shown} selected={add} columns={columns} onPick={(id) => onChange({ add: id })} />
          )}
        </div>
        <div className="builder-col">
          <div className="col-head"><span className="side-label">Drop from your roster</span></div>
          {mine.error ? <ErrorCard error={mine.error} /> : !mine.data ? <Loading label="Loading your roster…" /> : (
            <ul className="picker-list">
              {[...mine.data.players].reverse().map((p) => (
                <li key={p.id}>
                  <label className={`pick ${drop === p.id ? "on" : ""}`}>
                    <input type="radio" name="drop" checked={drop === p.id} onChange={() => onChange({ drop: p.id })} />
                    <PlayerName player={p} />
                    <span className="pick-value">{p.value.toFixed(1)}</span>
                  </label>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="trade-bar">
        <div className="trade-bar-summary">
          <div className="chips"><span className="side-label">Add</span>{addPlayer ? <span className="chip plain">{addPlayer.name}</span> : <span className="muted small">pick a free agent</span>}</div>
          <div className="chips"><span className="side-label">Drop</span>{dropPlayer ? <span className="chip plain">{dropPlayer.name}</span> : <span className="muted small">pick a player</span>}</div>
        </div>
        <button className="btn primary" disabled={!add || !drop || running} onClick={() => run()}>
          {running ? "Simulating…" : "Simulate move"}
        </button>
      </div>

      {running && !result && <Loading label="Simulating the season with and without this move…" />}
      {error != null && <ErrorCard error={error} retry={() => run()} />}
      {result && (
        <div className="result">
          <div className={`verdict ${verdictTone(result)}`}>
            <div className="verdict-head">{verdictText(result)}</div>
            <div className="muted">
              Title odds {pct(result.impact.before.title_odds)} → {pct(result.impact.after.title_odds)}, playoff odds{" "}
              {pct(result.impact.before.playoff_odds)} → {pct(result.impact.after.playoff_odds)}.
            </div>
          </div>
          <ImpactCard impact={result.impact} title="Your team" league={league} />
          <div className="breakdown">
            <div className="breakdown-head"><h3>Why</h3></div>
            <ProfileChange before={result.impact.profile_before} after={result.impact.profile_after}
              tradedAway={new Set(result.drop ? [result.drop.id] : [])} afterLabel="After the move" awayLabel="Dropped" />
          </div>
        </div>
      )}
    </Section>
  );
}

function verdictScore(r: AddDropResult) {
  return r.impact.title_odds_change + 0.25 * r.impact.playoff_odds_change;
}
const verdictTone = (r: AddDropResult) => (verdictScore(r) > 0.005 ? "good" : verdictScore(r) < -0.005 ? "bad" : "flat");
const verdictText = (r: AddDropResult) =>
  verdictScore(r) > 0.005 ? `Make this move: ${r.add.name} helps you` :
  verdictScore(r) < -0.005 ? `Skip it: dropping ${r.drop?.name} costs you more than ${r.add.name} adds` :
  "This move barely changes your season";

function FaList({ players, selected, columns, onPick }: { players: Player[]; selected: string | null; columns: string[]; onPick: (id: string) => void }) {
  if (players.length === 0) return <div className="empty">No free agents match.</div>;
  return (
    <ul className="picker-list">
      {players.map((p) => (
        <li key={p.id}>
          <label className={`pick fa ${selected === p.id ? "on" : ""}`}>
            <input type="radio" name="add" checked={selected === p.id} onChange={() => onPick(p.id)} />
            <PlayerName player={p} />
            <span className="fa-stats">
              {columns.map((c) => p.stats[c] !== undefined && (
                <span key={c}><b>{stat(c, p.stats[c])}</b> {c}</span>
              ))}
            </span>
          </label>
        </li>
      ))}
    </ul>
  );
}
