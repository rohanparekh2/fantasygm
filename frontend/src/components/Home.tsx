import { useEffect, useRef, type Dispatch, type ReactNode, type SetStateAction } from "react";
import type { League, LineupSwap, Player, PlayerUpdate, StreamOption, TradeResult } from "../api";
import { pts, signed, tradeDeadline } from "../format";
import type { Tab } from "../hooks";
import { useOpenPlayer } from "../playerContext";
import { STARTERS } from "./ChatPanel";
import { WeekChip } from "./MoveRows";
import { gain } from "./PickupList";
import { useRootFor } from "./Rooting";
import { useStartSit, useStreams } from "./ThisWeek";
import { startFinder, type FinderState } from "./TradeFinder";

interface Props {
  league: League;
  me: string;
  finder: FinderState | null;
  setFinder: Dispatch<SetStateAction<FinderState | null>>;
  go: (tab: Tab) => void;
  openTrade: (partner: string, give: string[], get: string[]) => void;
  onAsk: (question?: string) => void;
  /** The demo banner, injury news and the like, shown beside the feed. */
  children?: ReactNode;
}

type Card = { key: string; node: ReactNode } | { key: string; done: string };

/** Today: this week's moves as a feed of cards, each with what it's worth and one thing to do about it. */
export function Home({ league, me, finder, setFinder, go, openTrade, onAsk, children }: Props) {
  const lineup = useStartSit(league, me);
  const streams = useStreams(league, me);
  const root = useRootFor(league, me);
  const tradesOpen = !league.trades_closed;

  // Look for trades in the background as soon as Today opens, once per team.
  const started = useRef<string | null>(null);
  useEffect(() => {
    if (!tradesOpen || finder?.me === me || started.current === me) return;
    started.current = me;
    startFinder(league, me, setFinder).catch(() => { started.current = null; });
  }, [league, me, finder?.me, tradesOpen, setFinder]);

  const cards: Card[] = [];

  // Lineup
  if (lineup.error) cards.push({ key: "lineup", node: <Broken kind="Lineup" what="your lineup" /> });
  else if (!lineup.data) cards.push({ key: "lineup", node: <Pending kind="Lineup" label="Checking every lineup…" /> });
  else if (lineup.data.changes.length > 0) {
    const [first, ...rest] = lineup.data.changes;
    // Category leagues pick the lineup that wins the most categories: that's its gain. Its chance to win
    // the matchup can barely move (or dip a little), so that shows only as a chip, and only if it moves.
    const cats = lineup.data.objective === "categories expected";
    const lift = lineup.data.best - lineup.data.by_points;
    const win = lineup.data.win_change;
    cards.push({ key: "lineup", node: (
      <MoveCard kind={`Lineup · ${first.day ? weekday(first.day) : "this week"}`}
        title={<SwapTitle s={first} />}
        chips={<>{(!cats || (win != null && Math.abs(win) >= 0.005)) && <WeekChip change={win} />}{rest.length > 0 && <span className="pick-when inline">and {rest.length} more {rest.length === 1 ? "change" : "changes"}</span>}</>}
        figure={cats ? [signed(lift, 2), "categories this week"] : win == null ? null : [pts(win), "win chance this week"]}
        good={cats ? lift >= 0 : (win ?? 0) >= 0}
        actions={<button className="btn primary" onClick={() => go("lineup")}>See lineup</button>} />
    ) });
  } else {
    cards.push({ key: "lineup", done: lineup.data.note && lineup.data.lineup.length === 0 && lineup.data.days.length === 0
      ? lineup.data.note : "your lineup is already the best one" });
  }

  // Pickup this week
  if (streams.error) cards.push({ key: "pickup", node: <Broken kind="Pickup" what="the waiver wire" /> });
  else if (!streams.data) cards.push({ key: "pickup", node: <Pending kind="Pickup" label="Trying every free agent…" /> });
  else if (streams.data.plan.length > 0) {
    const o = streams.data.plan[0];
    const week = thisWeeks(o, league);
    const objective = streams.data.objective;
    const [value, measure] = gain(o, objective === "categories", objective === "title");
    cards.push({ key: "pickup", node: (
      <MoveCard kind={`Pickup · ${pickupWeeks(o, league)}`}
        title={<>Add <Name p={o.add} />, drop <Name p={o.drop} /></>}
        chips={<>
          <WeekChip change={week} />
          {o.headline && !/this week/i.test(o.headline) && <span className="pick-when inline">{o.headline.replace(/\.$/, "")}</span>}
          {streams.data.plan.length > 1 && <span className="pick-when inline">{streams.data.plan.length - 1} more options</span>}
        </>}
        figure={[value + (measure.startsWith("pts") ? " pts" : ""), measure.replace(/^pts /, "")]}
        good={!/^[−-]/.test(value)}
        actions={<button className="btn primary" onClick={() => go("pickups")}>See pickups</button>} />
    ) });
  } else cards.push({ key: "pickup", done: streams.data.note ?? "no pickup is worth making this week" });

  // Trade
  if (!tradesOpen) cards.push({ key: "trade", done: `trades are closed. ${tradeDeadline(league)}` });
  else {
    const job = finder?.me === me ? finder.job : null;
    const best = job?.status === "done" ? job.result?.suggestions[0] : undefined;
    if (!job || job.status === "running") {
      cards.push({ key: "trade", node: (
        <Pending kind="Trade" label="Searching every team for deals that raise your title odds…"
          progress={job?.stage === "simulating" && job.total ? job.progress / job.total : undefined} />
      ) });
    } else if (job.status === "error") cards.push({ key: "trade", node: <Broken kind="Trade" what="for trades" /> });
    else if (best) cards.push({ key: "trade", node: <TradeCard t={best} label={league.wins_label} more={(job.result?.suggestions.length ?? 1) - 1}
      onAll={() => go("finder")} onOpen={() => openTrade(best.partner, best.give.map((p) => p.id), best.get.map((p) => p.id))} /> });
    else cards.push({ key: "trade", done: "no trade helps you without costing the other team" });
  }

  // Who to root for
  const game = (root.data?.games ?? []).find((g) => !g.mine && g.root_for && g.title_change >= 0.001);
  if (game) {
    const [fav, other] = game.root_for === game.a.team_id ? [game.a, game.b] : [game.b, game.a];
    cards.push({ key: "root", node: (
      <MoveCard kind={`Root for · week ${root.data!.week}`}
        title={<>{fav.name} over {other.name}</>}
        chips={<span className="pick-when inline">Nothing to do, just watch</span>}
        figure={[pts(game.title_change), "title odds if they win"]} good
        actions={<button className="btn" onClick={() => go("standings")}>All games</button>} />
    ) });
  }

  const live = cards.filter((c): c is { key: string; node: ReactNode } => "node" in c);
  const done = cards.filter((c): c is { key: string; done: string } => "done" in c);

  return (
    <div className="today">
      <section className="today-main">
        <div className="feed-head">
          <h1>{live.length === 0 ? "Nothing to do this week" : `${live.length} ${live.length === 1 ? "move" : "moves"} this week`}</h1>
          <span className="muted">What to do before this week's games, and what each is worth</span>
        </div>
        <div className="feed">{live.map((c) => <div key={c.key}>{c.node}</div>)}</div>
      </section>
      <aside className="today-side">
        {done.length > 0 && (
          <div className="side-card">
            <h3 className="side-title">Already handled</h3>
            <ul className="done-list">
              {done.map((d) => <li key={d.key}><span className="done-mark" aria-hidden>✓</span>{sentence(d.done)}</li>)}
            </ul>
          </div>
        )}
        <div className="side-card">
          <h3 className="side-title">Ask your GM</h3>
          <div className="side-asks">
            {STARTERS.slice(0, 3).map((q) => <button key={q} className="side-ask" onClick={() => onAsk(q)}>{q}<span aria-hidden>→</span></button>)}
          </div>
        </div>
        {children}
      </aside>
    </div>
  );
}

function MoveCard({ kind, title, chips, figure, good = true, actions }: {
  kind: string; title: ReactNode; chips?: ReactNode; figure: [string, string] | null; good?: boolean; actions: ReactNode;
}) {
  return (
    <article className="move-card">
      <div className="move-main">
        <div className="move-kind">{kind}</div>
        <div className="move-title">{title}</div>
        {chips && <div className="move-chips">{chips}</div>}
      </div>
      {figure && (
        <div className={`move-figure ${good ? "up" : "down"}`}><b>{figure[0]}</b><span>{figure[1]}</span></div>
      )}
      <div className="move-actions">{actions}</div>
    </article>
  );
}

function TradeCard({ t, label, more, onAll, onOpen }: { t: TradeResult; label: string; more: number; onAll: () => void; onOpen: () => void }) {
  const cost = t.theirs.title_odds_change < -0.0005;
  return (
    <MoveCard kind={`Trade · with ${t.partner_name}`}
      title={<>Get <Names ps={t.get} /> for <Names ps={t.give} /></>}
      chips={<>
        <WeekChip change={t.week_change} />
        <span className="pick-when inline fair">No loss in projected {label} for them</span>
        {cost && <span className="pick-when inline cost">Costs them {pts(-t.theirs.title_odds_change).replace("+", "")} title odds</span>}
        {more > 0 && <span className="pick-when inline">{more} more {more === 1 ? "deal" : "deals"}</span>}
      </>}
      figure={[pts(t.mine.title_odds_change), "title odds"]} good={t.mine.title_odds_change >= 0}
      actions={<><button className="btn" onClick={onAll}>All deals</button><button className="btn primary" onClick={onOpen}>Open in builder</button></>} />
  );
}

function Pending({ kind, label, progress }: { kind: string; label: string; progress?: number }) {
  return (
    <article className="move-card pending" aria-busy="true">
      <div className="move-main">
        <div className="move-kind">{kind}</div>
        <div className="move-title muted">{label}</div>
        {progress != null && <div className="move-progress"><span style={{ width: `${Math.round(progress * 100)}%` }} /></div>}
      </div>
    </article>
  );
}

function Broken({ kind, what }: { kind: string; what: string }) {
  return (
    <article className="move-card">
      <div className="move-main"><div className="move-kind">{kind}</div><div className="move-title muted">Couldn't check {what}.</div></div>
    </article>
  );
}

/** A player's name that opens the player panel. */
function Name({ p }: { p: Player }) {
  const open = useOpenPlayer();
  return open ? <button type="button" className="pn-link" onClick={() => open(p.id)}>{p.name}</button> : <>{p.name}</>;
}

function Names({ ps }: { ps: Player[] }) {
  return <>{ps.map((p, i) => <span key={p.id}>{i > 0 && (i === ps.length - 1 ? " and " : ", ")}<Name p={p} /></span>)}</>;
}

function SwapTitle({ s }: { s: LineupSwap }) {
  return <>Start <Name p={s.start} /> over <Name p={s.sit} /></>;
}

const weekday = (day: string) => new Date(`${day}T12:00:00`).toLocaleDateString(undefined, { weekday: "long" });

/** The weeks a pickup helps, for its card: "this week", "for week 16", "for weeks 16–17". The reason line
 * under it names the week that matters most, so the card covers every week it helps. */
function pickupWeeks(o: StreamOption, league: League): string {
  const helped = o.weeks.filter((w) => w.win_change > 0).map((w) => w.week);
  if (helped.length === 0 || (helped.length === 1 && helped[0] === league.current_week)) return "this week";
  if (helped.length === 1) return `for week ${helped[0]}`;
  return `${helped[0] === league.current_week ? "" : "for "}weeks ${helped[0]}–${helped[helped.length - 1]}`;
}

/** A pickup's change in the chance to win this week's matchup; null when its first week isn't this one (a bye). */
function thisWeeks(o: StreamOption, league: League): number | null {
  return o.weeks.length === 0 || o.weeks[0].week === league.current_week ? o.win_change : null;
}

/** Injury news from the last day on my team, for Today. */
export function MyInjuries({ league, me }: { league: League; me: string }) {
  const cutoff = Date.now() - 24 * 3600 * 1000;
  const mine: PlayerUpdate[] = league.updates
    .filter((u) => u.team_id === me && u.kind === "status" && Date.parse(u.at) >= cutoff)
    .sort((a, b) => Date.parse(b.at) - Date.parse(a.at));
  if (mine.length === 0) return null;
  return (
    <div className="notice warn" role="status">
      <div>
        <strong>Injury news on your team</strong>
        <ul className="update-list">
          {mine.map((u) => <li key={`${u.player_id}|${u.at}`}>{u.name}: {u.before} → <strong>{u.after}</strong></li>)}
        </ul>
      </div>
    </div>
  );
}

/** "trades are closed" -> "Trades are closed.": the done items read as sentences in a row. */
function sentence(s: string): string {
  const t = s.trim();
  return t.charAt(0).toUpperCase() + t.slice(1) + (/[.!?]$/.test(t) ? "" : ".");
}
