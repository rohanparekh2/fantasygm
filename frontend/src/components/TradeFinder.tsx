import { useEffect, useRef, useState } from "react";
import { ShareButton } from "./ShareCard";
import { api, type Job, type League, type TradeResult } from "../api";
import { pts, signed } from "../format";
import { ErrorCard, Section } from "./common";
import { TradeResultView, TradeSummary } from "./TradeResult";

export interface FinderState {
  me: string;
  partner: string | null;
  maxPlayers: number;
  job: Job;
}

interface Props {
  league: League;
  me: string;
  state: FinderState | null;
  setState: (s: FinderState | null) => void;
  onOpen: (r: TradeResult) => void;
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
  const [error, setError] = useState<unknown>(null);
  const stateRef = useRef(state);
  stateRef.current = state;

  const job = state?.me === me ? state.job : null;
  const running = job?.status === "running";

  // Poll the running job.
  useEffect(() => {
    if (!running || !job) return;
    const id = setInterval(async () => {
      try {
        const next = await api.job<{ suggestions: TradeResult[] }>(job.id);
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
      const { job_id } = await api.search(league.key, { me, partner, max_players: maxPlayers });
      setState({ me, partner, maxPlayers, job: { id: job_id, status: "running", stage: "starting", progress: 0, total: 0, result: null, error: null } });
    } catch (e) {
      setError(e);
    }
  };

  const suggestions = job?.status === "done" ? job.result?.suggestions ?? [] : null;

  return (
    <>
      <Section title="Find trades"
        sub="Deals that raise your title odds and don't cost the other team, so they might say yes.">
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
        <div className="suggestions">
          {suggestions.map((s, i) => (
            <Suggestion key={i} rank={i + 1} result={s} league={league} onOpen={() => onOpen(s)} />
          ))}
        </div>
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

function Suggestion({ rank, result, league, onOpen }: { rank: number; result: TradeResult; league: League; onOpen: () => void }) {
  const [open, setOpen] = useState(false);
  const { mine, theirs } = result;
  const reason = mine.explanation[0]?.replace(" -> ", " → ");
  return (
    <article className="card suggestion">
      <div className="suggestion-head">
        <div className="rank">{rank}</div>
        <TradeSummary result={result} />
        <div className="suggestion-stats">
          <Stat label="Your title odds" value={pts(mine.title_odds_change)} good={mine.title_odds_change >= 0} />
          <Stat label="Your playoff odds" value={pts(mine.playoff_odds_change)} good={mine.playoff_odds_change >= 0} />
          <Stat label={`Their ${league.wins_label}`} value={signed(theirs.expected_wins_change)} good={theirs.expected_wins_change >= 0} />
        </div>
      </div>
      {reason && <p className="headline">{reason}</p>}
      <div className="suggestion-actions">
        <button className="btn ghost small" onClick={() => setOpen(!open)} aria-expanded={open}>
          {open ? "Hide" : "Why?"}
        </button>
        <button className="btn small" onClick={onOpen}>Open in builder</button>
        {!open && <ShareButton result={result} small />}
      </div>
      {open && <TradeResultView result={result} league={league} />}
    </article>
  );
}

export function Stat({ label, value, good }: { label: string; value: string; good: boolean }) {
  return (
    <div className="mini-stat">
      <div className={`mini-value ${good ? "up" : "down"}`}><span aria-hidden>{good ? "▲" : "▼"}</span> {value}</div>
      <div className="mini-label">{label}</div>
    </div>
  );
}
