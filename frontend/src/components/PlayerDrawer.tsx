import { useEffect, useRef } from "react";
import { api, type League } from "../api";
import { useAsync } from "../hooks";
import { ErrorCard, Loading } from "./common";

const HEALTHY = new Set(["ACTIVE", "NORMAL", "HEALTHY"]);

interface Props {
  league: League;
  me: string;
  id: string;
  onClose: () => void;
  /** Open the trade builder with this deal. */
  onTrade: (partner: string, give: string[], get: string[]) => void;
  /** Open the waiver evaluator to add this free agent. */
  onPickup: (add: string) => void;
  /** Ask the GM chat a question. */
  onAsk: (question: string) => void;
}

/** A side panel for one player, opened by clicking his name anywhere it's a link. */
export function PlayerDrawer({ league, me, id, onClose, onTrade, onPickup, onAsk }: Props) {
  const detail = useAsync(() => api.player(league.key, id), [league.key, id]);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const d = detail.data;
  const p = d?.player;
  const status = typeof p?.injury_status === "string" && !HEALTHY.has(p.injury_status.toUpperCase()) ? p.injury_status : null;
  const mine = d?.team_id === me;
  const stats = p ? Object.entries(p.stats).slice(0, 9) : [];

  return (
    <div className="drawer-layer" onClick={onClose}>
      <aside className="drawer" role="dialog" aria-modal="true" aria-label={p ? p.name : "Player"} onClick={(e) => e.stopPropagation()}>
        <header className="drawer-head">
          <div>
            <div className="drawer-name">{p?.name ?? "Player"}</div>
            {d && (
              <div className="drawer-sub">
                {p!.positions.join("/")}{p!.pro_team ? ` · ${p!.pro_team}` : ""} · {mine ? "your team" : d.team_name ?? "free agent"}
              </div>
            )}
          </div>
          <button ref={closeRef} className="drawer-close" onClick={onClose} aria-label="Close player panel">
            <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden><path d="M3 3l12 12M15 3L3 15" stroke="currentColor" strokeWidth="2" /></svg>
          </button>
        </header>

        <div className="drawer-body">
          {detail.error ? <ErrorCard error={detail.error} retry={detail.reload} /> : !d || !p ? <Loading label="Loading player…" /> : (
            <>
              <div className="drawer-tiles">
                <div className="drawer-tile"><b>{p.value.toFixed(1)}</b><span>player value</span></div>
                <div className="drawer-tile"><b>{d.position}{d.position_rank}</b><span>of {d.position_count} {d.position}s</span></div>
                <div className={`drawer-tile ${status ? "warn" : ""}`}><b className={(status ?? "").length > 7 ? "long" : undefined}>{status ?? "Healthy"}</b><span>{p.out_until_week ? `out until week ${p.out_until_week}` : "status"}</span></div>
              </div>

              {stats.length > 0 && (
                <div>
                  <h3 className="drawer-h">Projection</h3>
                  <dl className="drawer-stats">
                    {stats.map(([k, v]) => (
                      <div key={k}><dt>{k}</dt><dd>{formatStat(k, v)}</dd></div>
                    ))}
                  </dl>
                </div>
              )}

              <div className="drawer-actions">
                {mine ? (
                  <>
                    <button className="btn primary" onClick={() => onTrade("", [p.id], [])}>Trade him away</button>
                    <button className="btn" onClick={() => onAsk(`Should I trade ${p.name}? What could I get for him?`)}>Ask your GM about him</button>
                  </>
                ) : d.team_id ? (
                  <>
                    <button className="btn primary" onClick={() => onTrade(d.team_id!, [], [p.id])} disabled={league.trades_closed}>
                      Trade for him
                    </button>
                    <button className="btn" onClick={() => onAsk(`Should I trade for ${p.name}? What would it take?`)}>Ask your GM about him</button>
                  </>
                ) : (
                  <>
                    <button className="btn primary" onClick={() => onPickup(p.id)}>See what adding him does</button>
                    <button className="btn" onClick={() => onAsk(`Should I pick up ${p.name}? Who would I drop?`)}>Ask your GM about him</button>
                  </>
                )}
                {league.trades_closed && !mine && d.team_id && <p className="muted small">Trades are closed for the season.</p>}
              </div>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}

const formatStat = (k: string, v: number) =>
  k.includes("%") ? v.toFixed(3).replace(/^0/, "") : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1);
