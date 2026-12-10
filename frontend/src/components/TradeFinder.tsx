import { useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { api, type Job, type League, type TradeResult } from "../api";
import { ErrorCard, Section } from "./common";
import { TradeRow } from "./MoveRows";

export interface FinderState {
  me: string;
  partner: string | null;
  maxPlayers: number;
  /** Keep deals that lower the other team's title odds (they still don't lose projected points). */
  titleCost: boolean;
  job: Job;
}

type SetFinder = Dispatch<SetStateAction<FinderState | null>>;

interface Props {
  league: League;
  me: string;
  state: FinderState | null;
  setState: SetFinder;
  onOpen: (r: TradeResult) => void;
}

/** Start a trade search. Results land in the app's finder state, which survives switching pages. */
export async function startFinder(league: League, me: string, setState: SetFinder,
  { partner = null, maxPlayers = 2, titleCost = true }: { partner?: string | null; maxPlayers?: number; titleCost?: boolean } = {}) {
  const { job_id } = await api.search(league.key, { me, partner, max_players: maxPlayers, protect_partner_title: !titleCost });
  setState({ me, partner, maxPlayers, titleCost, job: { id: job_id, status: "running", stage: "starting", progress: 0, total: 0, result: null, error: null } });
}

/** Poll a running search, wherever the page is. Used once, by the app. */
export function useFinderJob(state: FinderState | null, setState: SetFinder) {
  const job = state?.job;
  const running = job?.status === "running";
  useEffect(() => {
    if (!running || !job) return;
    const id = setInterval(async () => {
      try {
        const next = await api.job<{ suggestions: TradeResult[] }>(job.id);
        setState((cur) => (cur && cur.job.id === next.id ? { ...cur, job: next } : cur));
      } catch (e) {
        setState((cur) => (cur && cur.job.id === job.id
          ? { ...cur, job: { ...cur.job, status: "error", error: e instanceof Error ? e.message : String(e) } } : cur));
      }
    }, 500);
    return () => clearInterval(id);
  }, [running, job?.id]); // eslint-disable-line react-hooks/exhaustive-deps
}

const STAGES: Record<string, string> = {
  starting: "Starting…",
  baseline: "Simulating the season without a trade…",
  screening: "Screening every possible deal…",
  simulating: "Simulating the most promising trades",
  done: "Done",
};

export function TradeFinder({ league, me, state, setState, onOpen }: Props) {
  const [partner, setPartner] = useState<string | null>(state?.partner ?? null);
  const [maxPlayers, setMaxPlayers] = useState(state?.maxPlayers ?? 2);
  const [titleCost, setTitleCost] = useState(state?.titleCost ?? true);
  const [error, setError] = useState<unknown>(null);

  const job = state?.me === me ? state.job : null;
  const running = job?.status === "running";

  const start = async () => {
    setError(null);
    try {
      await startFinder(league, me, setState, { partner, maxPlayers, titleCost });
    } catch (e) {
      setError(e);
    }
  };

  const suggestions = job?.status === "done" ? job.result?.suggestions ?? [] : null;

  return (
    <>
      <Section title="Find trades"
        sub="Deals that raise your title odds without costing the other team projected points, so they'd likely say yes.">
        <div className="finder-controls">
          <label className="picker inline">
            <span>Trade with</span>
            <select value={partner ?? ""} onChange={(e) => setPartner(e.target.value || null)} disabled={running}>
              <option value="">Any team</option>
              {league.teams.filter((t) => t.id !== me).map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
            </select>
          </label>
          <div className="picker inline">
            <span>Players per side</span>
            <div className="segmented" role="radiogroup" aria-label="Most players per side">
              {[1, 2, 3].map((n) => (
                <button key={n} role="radio" aria-checked={maxPlayers === n} className={maxPlayers === n ? "on" : ""}
                  onClick={() => setMaxPlayers(n)} disabled={running}>
                  {n === 1 ? "1-for-1" : `Up to ${n}`}
                </button>
              ))}
            </div>
          </div>
          <button className="btn primary" onClick={start} disabled={running}>
            {running ? "Searching…" : suggestions ? "Search again" : "Find trades"}
          </button>
        </div>
        <label className="check">
          <input type="checkbox" checked={titleCost} onChange={(e) => setTitleCost(e.target.checked)} disabled={running} />
          <span>
            Include deals that lower their title odds
            <span className="muted small"> · Managers judge trades by projected points, and late in the season almost every
              deal that helps you costs a contender some title odds. Each suggestion shows what it costs them.</span>
          </span>
        </label>
        {maxPlayers === 3 && !running && <p className="muted small">3-for-3 searches take noticeably longer.</p>}

        {running && job && <Progress job={job} />}
        {error != null && <ErrorCard error={error} />}
        {job?.status === "error" && <ErrorCard error={job.error} />}
      </Section>

      {suggestions && suggestions.length === 0 && (
        <div className="state-card">
          <div>
            <div className="state-title">No trades found that help you without hurting the other team</div>
            <div className="muted">Try allowing more players per side, or search all teams.</div>
          </div>
        </div>
      )}
      {suggestions && suggestions.length > 0 && (
        <section className="card">
          <div className="pick-group">
            <h3 className="pick-group-title">
              Suggested deals <span className="muted">· {suggestions.length === 1 ? "1 deal" : `${suggestions.length} deals`}, ranked by your title odds</span>
            </h3>
            <ul className="pick-list">
              {suggestions.map((s, i) => (
                <TradeRow key={i} rank={i + 1} result={s} league={league} onOpen={() => onOpen(s)} />
              ))}
            </ul>
          </div>
          <p className="muted small pick-hint">Click a deal to see what it does for both teams.</p>
        </section>
      )}
    </>
  );
}

export function Progress({ job, stages = STAGES }: { job: Job<unknown>; stages?: Record<string, string> }) {
  const frac = job.stage === "simulating" && job.total ? job.progress / job.total : job.stage === "screening" ? 0.05 : 0.02;
  return (
    <div className="progress" role="status" aria-live="polite">
      <div className="progress-label">
        {stages[job.stage] ?? job.stage}
        {job.stage === "simulating" && job.total > 0 && <span className="muted"> {job.progress} of {job.total}</span>}
      </div>
      <div className="progress-track"><div className="progress-fill" style={{ width: `${Math.max(frac, 0.02) * 100}%` }} /></div>
    </div>
  );
}


