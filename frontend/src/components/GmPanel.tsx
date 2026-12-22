import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, type GmAlert, type GmPlan, type GmScout, type GmState, type GmStep, type League } from "../api";
import { pct, pts, signed } from "../format";
import type { Tab } from "../hooks";
import { useOpenPlayer } from "../playerContext";

const MAKING_POLL_MS = 2500;

/** A chance to win, whole percent: "<1%" and ">99%" rather than 0% and 100% for a long shot or a lock. */
const win = (x: number) => (x > 0 && x < 0.005 ? "<1%" : x < 1 && x > 0.995 ? ">99%" : pct(x, 0));
const ALERT_POLL_MS = 2 * 60 * 1000;

export interface Gm {
  data: GmState | null;
  error: string | null;
  busy: boolean;
  again: () => Promise<void>;
  seen: () => void;
  unseen: number;
}

/** The GM's plan and alerts for one team: fetched once, then again while a plan is being made (every few
 * seconds) and now and then for new alerts. Lives in the app, so the Today tab can show a count. */
export function useGm(league: League | null, me: string | null): Gm {
  const [data, setData] = useState<GmState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const key = league?.key ?? null;
  const live = useRef("");

  const load = useCallback(async () => {
    if (!key || !me) return;
    const asked = `${key}|${me}`;
    try {
      const next = await api.gm(key, me);
      if (live.current === asked) { setData(next); setError(null); }
    } catch (e) {
      if (live.current === asked) setError(e instanceof Error ? e.message : String(e));
    }
  }, [key, me]);

  useEffect(() => {
    live.current = `${key}|${me}`;
    setData(null);
    setError(null);
    load();
  }, [key, me, league?.loaded_at, load]);

  const making = !!data?.making;
  useEffect(() => {
    if (!key || !me || league?.demo && !making) return;
    const id = window.setInterval(load, making ? MAKING_POLL_MS : ALERT_POLL_MS);
    return () => window.clearInterval(id);
  }, [key, me, making, league?.demo, load]);

  const again = useCallback(async () => {
    if (!key || !me) return;
    setBusy(true);
    try {
      setData(await api.gmAgain(key, me));
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError || e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [key, me]);

  const seen = useCallback(() => {
    if (!key || !me) return;
    setData((d) => d && { ...d, alerts: d.alerts.map((a) => ({ ...a, seen: true })) });
    api.gmSeen(key, me).catch(() => {});
  }, [key, me]);

  const unseen = (data?.alerts ?? []).filter((a) => !a.seen && a.week === data?.week).length;
  return { data, error, busy, again, seen, unseen };
}

interface Props {
  gm: Gm;
  go: (tab: Tab) => void;
  openTrade: (partner: string, give: string[], get: string[]) => void;
  signedIn: boolean;
  onSignIn: () => void;
}

/** Your GM, at the top of Today: alerts about your team, then this week's game plan. */
export function GmPanel({ gm, go, openTrade, signedIn, onSignIn }: Props) {
  const { data, error } = gm;
  if (!data) {
    return error ? null : (
      <article className="gm-plan pending" aria-busy="true">
        <GmHead label="Your GM" meta="Opening this week's plan…" />
      </article>
    );
  }
  return (
    <section className="gm" aria-label="Your GM">
      <Alerts gm={gm} go={go} />
      <Plan gm={gm} go={go} openTrade={openTrade} signedIn={signedIn} onSignIn={onSignIn} />
    </section>
  );
}

function GmHead({ label, meta, chip }: { label: string; meta?: string; chip?: React.ReactNode }) {
  return (
    <header className="gm-head">
      <span className="gm-mark" aria-hidden>GM</span>
      <div className="gm-head-text">
        <div className="move-kind">{label}</div>
        {meta && <div className="gm-meta">{meta}</div>}
      </div>
      {chip}
    </header>
  );
}

function Plan({ gm, go, openTrade, signedIn, onSignIn }: Props) {
  const data = gm.data!;
  const plan = data.plan;
  const label = `Your GM · Week ${data.week} game plan`;

  if (!plan) {
    return (
      <article className={`gm-plan ${data.making ? "pending" : ""}`} aria-busy={!!data.making}>
        <GmHead label={label} meta={data.making ? data.making.stage : data.failed ? "Couldn't put this week's plan together." : "Starting…"} />
        {data.making && <div className="move-progress indeterminate"><span /></div>}
        {data.failed && !data.making && (
          <div className="gm-foot">
            <span className="muted small">{data.failed}</span>
            <AgainButton gm={gm} signedIn={signedIn} onSignIn={onSignIn} label="Try again" />
          </div>
        )}
      </article>
    );
  }

  const m = plan.matchup;
  return (
    <article className="gm-plan">
      <GmHead label={label} meta={madeLine(plan)}
        chip={m ? <span className="gm-chip" title={`Chance to beat ${m.opponent} this week`}>{win(m.win)} vs {m.opponent}</span>
          : <span className="gm-chip muted">No game this week</span>} />
      <p className="gm-take">{plan.take}</p>
      {plan.steps.length > 0 && (
        <ol className="gm-steps">
          {plan.steps.map((s, i) => <Step key={`${s.kind}${i}`} s={s} n={i + 1} go={go} openTrade={openTrade} />)}
        </ol>
      )}
      {plan.scout && <Scouting sc={plan.scout} go={go} />}
      <div className="gm-foot">
        {data.making ? <span className="muted small">{data.making.stage}</span>
          : <AgainButton gm={gm} signedIn={signedIn} onSignIn={onSignIn} label="Update plan" />}
        {gm.error && <span className="gm-error small">{gm.error}</span>}
        <History plans={data.history} />
      </div>
    </article>
  );
}

function AgainButton({ gm, signedIn, onSignIn, label }: { gm: Gm; signedIn: boolean; onSignIn: () => void; label: string }) {
  const left = gm.data?.plans_left;
  if (!signedIn) return <button className="btn small" onClick={onSignIn}>Sign in to update it</button>;
  return (
    <button className="btn small" onClick={gm.again} disabled={gm.busy || left === 0}
      title="Make the plan again with the latest news, lineups and free agents">
      {gm.busy ? "Starting…" : left === 0 ? "Updated enough for today" : `${label}${left != null ? ` · ${left} left today` : ""}`}
    </button>
  );
}

function Step({ s, n, go, openTrade }: { s: GmStep; n: number; go: (tab: Tab) => void; openTrade: Props["openTrade"] }) {
  const open = () => (s.kind === "trade" && s.partner ? openTrade(s.partner, s.give ?? [], s.get ?? []) : go(s.tab as Tab));
  const fig = figure(s);
  return (
    <li className={`gm-step ${s.kind}`}>
      <span className="gm-n" aria-hidden>{n}</span>
      <div className="gm-step-main">
        <div className="gm-step-title"><Titled s={s} /></div>
        {s.detail && <div className="gm-step-detail">{s.detail}</div>}
      </div>
      {fig && <div className={`gm-fig ${fig.good ? "up" : "down"}`}><b>{fig.value}</b><span>{fig.label}</span></div>}
      <button className="btn small gm-go" onClick={open}>{s.kind === "trade" ? "Open" : "See"}</button>
    </li>
  );
}

/** A step's title with its players' names opening the player panel. */
function Titled({ s }: { s: GmStep }) {
  const open = useOpenPlayer();
  if (!open || s.players.length === 0) return <>{s.title}</>;
  const names = [...s.players].sort((a, b) => b.name.length - a.name.length);
  const parts: React.ReactNode[] = [];
  let rest = s.title;
  while (rest) {
    let hit: { i: number; p: { id: string; name: string } } | null = null;
    for (const p of names) {
      const i = rest.indexOf(p.name);
      if (i >= 0 && (!hit || i < hit.i)) hit = { i, p };
    }
    if (!hit) { parts.push(rest); break; }
    if (hit.i > 0) parts.push(rest.slice(0, hit.i));
    const p = hit.p;
    parts.push(<button key={`${p.id}${parts.length}`} type="button" className="pn-link" onClick={() => open(p.id)}>{p.name}</button>);
    rest = rest.slice(hit.i + p.name.length);
  }
  return <>{parts}</>;
}

/** A player's name that opens the player panel. */
function Name({ p }: { p: { id: string; name: string } }) {
  const open = useOpenPlayer();
  if (!open) return <>{p.name}</>;
  return <button type="button" className="pn-link" onClick={() => open(p.id)}>{p.name}</button>;
}

/** A number on the block scale: the chance to win, or categories expected. */
function measure(x: number, unit: GmScout["unit"]): string {
  return unit === "win" ? win(x) : `${x.toFixed(1)} cats`;
}

const stat = (name: string, x: number) => (name.endsWith("%") ? x.toFixed(3).replace(/^0/, "") : x.toFixed(0));

/** Your GM's scouting report on this week's opponent. */
function Scouting({ sc, go }: { sc: GmScout; go: (tab: Tab) => void }) {
  const left = sc.adds_left;
  return (
    <section className="gm-scout" aria-label={`Scouting ${sc.opponent}`}>
      <div className="gm-scout-head">
        <span className="move-kind">Scouting {sc.opponent}</span>
        {sc.points && <span className="gm-scout-score" title="Projected points this week">You {sc.points[0].toFixed(1)} · Them {sc.points[1].toFixed(1)}</span>}
        {!sc.points && sc.unit === "categories" && <span className="gm-scout-score" title="Categories you're expected to win">{sc.expected.toFixed(1)} categories expected</span>}
      </div>
      <dl className="gm-scout-rows">
        {sc.swing.length > 0 && (
          <div>
            <dt>Up for grabs</dt>
            <dd>{sc.swing.map((x, i) => (
              <span key={x.stat} className="gm-scout-item">{i > 0 && " · "}<b>{x.stat}</b> {win(x.win)} <span className="muted">({stat(x.stat, x.mine)} vs {stat(x.stat, x.theirs)})</span></span>
            ))}</dd>
          </div>
        )}
        {sc.stars.length > 0 && (
          <div>
            <dt>Their best</dt>
            <dd>{sc.stars.map((x, i) => (
              <span key={x.id} className="gm-scout-item">{i > 0 && " · "}<Name p={x} /> <span className="muted">{x.pos}{x.proj != null && ` ${x.proj.toFixed(1)}`}</span></span>
            ))}</dd>
          </div>
        )}
        <div>
          <dt>Hurt</dt>
          <dd>{sc.hurt.length === 0 ? <span className="muted">No one who matters</span> : sc.hurt.map((x, i) => (
            <span key={x.id} className="gm-scout-item">{i > 0 && " · "}<Name p={x} /> <span className="gm-scout-status">{x.status}</span></span>
          ))}</dd>
        </div>
        {sc.holes.length > 0 && (
          <div>
            <dt>Can't fill</dt>
            <dd><b>{sc.holes.join(", ")}</b> <span className="muted">no one healthy left to start there</span></dd>
          </div>
        )}
        <div>
          <dt>Pickups</dt>
          <dd>{left === 0 ? "They've used all their pickups this week." : sc.threats.length === 0
            ? <span className="muted">No free agent would help them much{left != null && ` · ${left} pickup${left === 1 ? "" : "s"} left`}</span>
            : <span className="muted">Free agents who'd help them most{left != null && ` · they have ${left} pickup${left === 1 ? "" : "s"} left`}</span>}</dd>
        </div>
      </dl>
      {sc.threats.length > 0 && (
        <ul className="gm-threats">
          {sc.threats.map((t) => (
            <li key={t.player.id}>
              <div className="gm-threat-name"><Name p={t.player} /> <span className="muted">{t.pos}</span></div>
              <div className="gm-threat-nums">
                <span title={`If ${sc.opponent} adds him (dropping ${t.their_drop.name})`}>If they add him <b className="down">{measure(t.if_they_add, sc.unit)}</b></span>
                {t.if_i_add != null && t.my_drop && (
                  <span title={`If you add him first (dropping ${t.my_drop.name})`}>If you do <b className={t.if_i_add >= t.now ? "up" : "down"}>{measure(t.if_i_add, sc.unit)}</b></span>
                )}
                <span className="muted">now {measure(t.now, sc.unit)}</span>
              </div>
            </li>
          ))}
        </ul>
      )}
      {sc.threats.length > 0 && <button className="btn small ghost gm-scout-go" onClick={() => go("pickups")}>See pickups</button>}
    </section>
  );
}

function figure(s: GmStep): { value: string; label: string; good: boolean } | null {
  if (s.value == null || s.unit == null) return null;
  const good = s.value >= 0;
  if (s.kind === "block") {
    return s.unit === "categories" ? { value: s.value.toFixed(2), label: "categories kept", good }
      : { value: pts(s.value).replace(" pts", "").replace("+", ""), label: "pts kept from them", good };
  }
  if (s.unit === "categories") return { value: signed(s.value, 2), label: "categories", good };
  const value = pts(s.value).replace(" pts", "");
  return { value, label: s.unit === "title" ? "pts title odds" : "pts to win", good };
}

function madeLine(plan: GmPlan): string {
  const d = new Date(plan.made_at * 1000);
  const when = d.toLocaleString(undefined, { weekday: "short", hour: "numeric", minute: "2-digit" });
  return `Made ${when}${plan.written_by ? " · note by AI, from the app's numbers" : ""}`;
}

function History({ plans }: { plans: GmPlan[] }) {
  if (plans.length === 0) return null;
  return (
    <details className="gm-history">
      <summary>Earlier weeks</summary>
      <ul>
        {plans.map((p) => (
          <li key={p.week}>
            <div className="gm-history-head">
              <b>Week {p.week}</b>
              {p.matchup && <span className="muted">{win(p.matchup.win)} to beat {p.matchup.opponent}</span>}
              {p.outcome && <Outcome o={p.outcome} />}
            </div>
            <p className="muted small">{p.take}</p>
          </li>
        ))}
      </ul>
    </details>
  );
}

function Outcome({ o }: { o: NonNullable<GmPlan["outcome"]> }) {
  const word = o.result === "win" ? "Won" : o.result === "loss" ? "Lost" : "Tied";
  const score = Number.isInteger(o.score) && Number.isInteger(o.opponent_score)
    ? `${o.score}–${o.opponent_score}` : `${o.score.toFixed(1)}–${o.opponent_score.toFixed(1)}`;
  return <span className={`gm-result ${o.result}`}>{word} {score}</span>;
}

function Alerts({ gm, go }: { gm: Gm; go: (tab: Tab) => void }) {
  const data = gm.data!;
  const recent = data.alerts.filter((a) => a.week === data.week).slice(0, 5);
  if (recent.length === 0) return null;
  const fresh = recent.filter((a) => !a.seen).length;
  return (
    <article className="gm-alerts" aria-live="polite">
      <div className="gm-alerts-head">
        <span className="move-kind">{fresh > 0 ? `${fresh} new ${fresh === 1 ? "alert" : "alerts"}` : "Alerts this week"}</span>
        {fresh > 0 && <button className="btn small ghost" onClick={gm.seen}>Mark as read</button>}
      </div>
      <ul>
        {recent.map((a) => <AlertRow key={a.id} a={a} go={go} />)}
      </ul>
    </article>
  );
}

function AlertRow({ a, go }: { a: GmAlert; go: (tab: Tab) => void }) {
  return (
    <li className={`gm-alert ${a.level} ${a.seen ? "seen" : ""}`}>
      <span className="gm-dot" aria-hidden />
      <div className="gm-alert-main">
        <div className="gm-alert-title">{a.title}<span className="gm-when">{ago(a.at)}</span></div>
        <div className="gm-alert-text">{a.text}{a.win != null && ` Your chance to win now: ${win(a.win)}.`}</div>
        {a.news && <div className="gm-alert-news">{a.news}</div>}
      </div>
      {a.level === "act" && <button className="btn small primary" onClick={() => go(a.tab as Tab)}>Fix lineup</button>}
    </li>
  );
}

function ago(at: number): string {
  const mins = Math.max(0, Math.round((Date.now() / 1000 - at) / 60));
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const h = Math.round(mins / 60);
  return h < 24 ? `${h}h ago` : `${Math.round(h / 24)}d ago`;
}
