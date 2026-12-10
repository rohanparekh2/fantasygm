import { useEffect, useRef, useState } from "react";
import { api, type Counteroffer, type Job, type League, type Player, type TradeResult } from "../api";
import { urlFor, useAsync, type UrlState } from "../hooks";
import { ErrorCard, Loading, PlayerName, Section } from "./common";
import { TradeRow, type Chip } from "./MoveRows";
import { Progress } from "./TradeFinder";
import { pushback, TradeResultView } from "./TradeResult";

interface Props {
  league: League;
  me: string;
  partner: string | null;
  give: string[];
  get: string[];
  onChange: (patch: Partial<UrlState>) => void;
}

export function TradeBuilder({ league, me, partner, give, get, onChange }: Props) {
  const mine = useAsync(() => api.team(league.key, me), [league.key, me]);
  const theirs = useAsync(() => api.team(league.key, partner!), [league.key, partner], partner !== null);
  const [result, setResult] = useState<TradeResult | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [copied, setCopied] = useState(false);

  // A different trade makes the old result stale, unless it's a counteroffer whose result is already known.
  const tradeKey = `${partner}|${give.join(",")}|${get.join(",")}`;
  const known = useRef<TradeResult | null>(null);
  useEffect(() => {
    setResult(known.current);
    known.current = null;
    setError(null);
  }, [tradeKey]);

  // A shared link opens with the whole trade filled in: show its result straight away.
  const autoRun = useRef(partner !== null && give.length > 0 && get.length > 0);
  useEffect(() => {
    if (autoRun.current) {
      autoRun.current = false;
      void simulate();
    }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const toggle = (side: "give" | "get", id: string) => {
    const list = side === "give" ? give : get;
    onChange({ [side]: list.includes(id) ? list.filter((x) => x !== id) : [...list, id] });
  };

  const simulate = async () => {
    if (!partner) return;
    setRunning(true);
    setError(null);
    try {
      setResult(await api.evaluate(league.key, { me, partner, give, get }));
    } catch (e) {
      setError(e);
    } finally {
      setRunning(false);
    }
  };

  const share = async () => {
    const url = window.location.origin + urlFor({ league: league.key, tab: "trade", team: null, me, partner, give, get, add: null, drop: null });
    await navigator.clipboard.writeText(url);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const names = new Map<string, Player>();
  for (const p of [...(mine.data?.players ?? []), ...(theirs.data?.players ?? [])]) names.set(p.id, p);
  const ready = partner && (give.length > 0 || get.length > 0);

  return (
    <>
      <Section title="Build a trade" sub="Pick a team, then choose the players on each side. Uneven trades are balanced automatically: the team with too many players drops its weakest, and a team left short picks up the best free agent.">
        <div className="builder">
          <div className="builder-col">
            <div className="col-head"><span className="side-label">You give</span></div>
            {mine.error ? <ErrorCard error={mine.error} /> : !mine.data ? <Loading label="Loading your roster…" /> : (
              <PlayerPicker players={mine.data.players} selected={give} onToggle={(id) => toggle("give", id)} />
            )}
          </div>
          <div className="builder-col">
            <div className="col-head">
              <label className="picker inline">
                <span className="side-label">You get from</span>
                <select value={partner ?? ""} onChange={(e) => onChange({ partner: e.target.value || null, get: [] })}>
                  <option value="">Choose a team…</option>
                  {league.teams.filter((t) => t.id !== me).map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
                </select>
              </label>
            </div>
            {!partner ? (
              <div className="empty">Choose a team to trade with.</div>
            ) : theirs.error ? <ErrorCard error={theirs.error} /> : !theirs.data ? <Loading label="Loading their roster…" /> : (
              <PlayerPicker players={theirs.data.players} selected={get} onToggle={(id) => toggle("get", id)} />
            )}
          </div>
        </div>

        <div className="trade-bar">
          <div className="trade-bar-summary">
            <Chips label="Give" ids={give} names={names} onRemove={(id) => toggle("give", id)} />
            <Chips label="Get" ids={get} names={names} onRemove={(id) => toggle("get", id)} />
          </div>
          <div className="trade-bar-actions">
            {(give.length > 0 || get.length > 0) && (
              <button className="btn ghost small" onClick={() => onChange({ give: [], get: [] })}>Clear</button>
            )}
            <button className="btn ghost" onClick={share} disabled={!ready}>{copied ? "Link copied" : "Copy link"}</button>
            <button className="btn primary" onClick={simulate} disabled={!ready || running}>
              {running ? "Simulating…" : "Simulate trade"}
            </button>
          </div>
        </div>
      </Section>

      {running && !result && <Loading label="Simulating the season with and without this trade…" />}
      {error != null && <ErrorCard error={error} retry={simulate} />}
      {result && (
        <Section title="Result" sub="2,000 simulated seasons with the trade and 2,000 without, using the same random draws for every player.">
          <TradeResultView result={result} league={league} />
        </Section>
      )}
      {result && partner && pushback(result, league) && (
        <Counteroffers key={tradeKey} league={league} me={me} partner={partner} give={give} get={get}
          partnerName={result.partner_name}
          onOpen={(c) => {
            known.current = c.result;
            onChange({ give: c.result.give.map((p) => p.id), get: c.result.get.map((p) => p.id) });
            window.scrollTo({ top: 0, behavior: "smooth" });
          }} />
      )}
    </>
  );
}

function PlayerPicker({ players, selected, onToggle }: { players: Player[]; selected: string[]; onToggle: (id: string) => void }) {
  return (
    <ul className="picker-list">
      {players.map((p) => {
        const on = selected.includes(p.id);
        return (
          <li key={p.id}>
            <label className={`pick ${on ? "on" : ""}`}>
              <input type="checkbox" checked={on} onChange={() => onToggle(p.id)} />
              <PlayerName player={p} />
              <span className="pick-value" title="Player value">{p.value.toFixed(1)}</span>
            </label>
          </li>
        );
      })}
    </ul>
  );
}

function Chips({ label, ids, names, onRemove }: { label: string; ids: string[]; names: Map<string, Player>; onRemove: (id: string) => void }) {
  return (
    <div className="chips">
      <span className="side-label">{label}</span>
      {ids.length === 0 ? <span className="muted small">nobody</span> : ids.map((id) => (
        <span className="chip" key={id}>
          {names.get(id)?.name ?? "…"}
          <button aria-label={`Remove ${names.get(id)?.name ?? "player"}`} onClick={() => onRemove(id)}>×</button>
        </span>
      ))}
    </div>
  );
}

const COUNTER_STAGES: Record<string, string> = {
  starting: "Starting…",
  baseline: "Simulating the season without a trade…",
  screening: "Trying small changes to this deal…",
  simulating: "Simulating the most promising versions",
  done: "Done",
};

const list = (ps: Player[]) => ps.map((p) => p.name).join(" and ");

/** What a counteroffer changes from the deal in the builder, one chip per side. */
function changeChips(c: Counteroffer): Chip[] {
  const out: string[] = [];
  const side = (added: Player[], removed: Player[], verb: string, also: string, without: string) => {
    if (added.length && removed.length) out.push(`${verb} ${list(added)} instead of ${list(removed)}`);
    else if (added.length) out.push(`${also} ${list(added)}`);
    else if (removed.length) out.push(`${without} ${list(removed)}`);
  };
  side(c.give_added, c.give_removed, "Give", "Also give", "Keep");
  side(c.get_added, c.get_removed, "Ask for", "Also ask for", "Don't ask for");
  return out.map((text) => ({ text, tone: "info", title: "The change from the deal in the builder" }));
}

/** When the other team would likely say no: the smallest changes that get them to yes and still help you. */
function Counteroffers({ league, me, partner, give, get, partnerName, onOpen }: {
  league: League; me: string; partner: string; give: string[]; get: string[]; partnerName: string;
  onOpen: (c: Counteroffer) => void;
}) {
  const [job, setJob] = useState<Job<{ counteroffers: Counteroffer[] }> | null>(null);
  const [error, setError] = useState<unknown>(null);
  const running = job?.status === "running";

  useEffect(() => {
    if (!running || !job) return;
    const id = setInterval(async () => {
      try {
        setJob(await api.job<{ counteroffers: Counteroffer[] }>(job.id));
      } catch (e) {
        setError(e);
      }
    }, 400);
    return () => clearInterval(id);
  }, [running, job?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = async () => {
    setError(null);
    try {
      const { job_id } = await api.counteroffers(league.key, { me, partner, give, get });
      setJob({ id: job_id, status: "running", stage: "starting", progress: 0, total: 0, result: null, error: null });
    } catch (e) {
      setError(e);
    }
  };

  const found = job?.status === "done" ? job.result?.counteroffers ?? [] : null;
  return (
    <Section title="Counteroffer"
      sub={`${partnerName} would likely turn this down. Find a change of one or two players that works for them and still raises your title odds.`}>
      {!job && <button className="btn primary" onClick={start}>Find a counteroffer</button>}
      {running && job && <Progress job={job} stages={COUNTER_STAGES} />}
      {error != null && <ErrorCard error={error} retry={start} />}
      {job?.status === "error" && <ErrorCard error={job.error} retry={start} />}
      {found && found.length === 0 && (
        <p className="muted counter-empty">
          No change of one or two players gets {partnerName} to about even while still helping you. Try asking for a different player.
        </p>
      )}
      {found && found.length > 0 && (
        <>
          <ul className="pick-list">
            {found.map((c, i) => (
              <TradeRow key={i} rank={i + 1} result={c.result} league={league} changes={changeChips(c)} onOpen={() => onOpen(c)} />
            ))}
          </ul>
          <p className="muted small pick-hint">Each one leaves {partnerName} about even or better in projected {league.wins_label}. Ranked by your title odds.</p>
        </>
      )}
    </Section>
  );
}
