import type { ReactNode } from "react";
import { api, type League, type LineupSwap, type PlayerUpdate, type StreamOption } from "../api";
import { pct, pts, record, tradeDeadline } from "../format";
import { useShared, type Tab } from "../hooks";

import { WeekChip } from "./MoveRows";
import { RootingSummary } from "./Rooting";
import { useMatchup, useStartSit, useStreams } from "./ThisWeek";
import type { FinderState } from "./TradeFinder";

interface Props {
  league: League;
  me: string;
  finder: FinderState | null;
  go: (tab: Tab) => void;
  /** The demo banner, injury news and the like, shown under the summary. */
  children?: ReactNode;
}

/** The week at a glance: the matchup, the season, and what to do about them. */
export function Home({ league, me, finder, go, children }: Props) {
  const outlook = useShared(`${league.key}|${league.loaded_at ?? ""}|outlook`, () => api.outlook(league.key));
  const matchup = useMatchup(league, me);
  const lineup = useStartSit(league, me);
  const streams = useStreams(league, me);
  const team = league.teams.find((t) => t.id === me)!;

  const m = matchup.data?.matchup;
  const rows = outlook.data ? [...outlook.data.teams].sort((a, b) => b.title_odds - a.title_odds) : [];
  const mine = rows.find((r) => r.team_id === me);
  const rank = mine ? rows.indexOf(mine) + 1 : null;
  const categories = league.sport === "basketball";

  return (
    <>
      <div className="home-top">
        <button className="home-card dark" onClick={() => go("lineup")}>
          <div className="eyebrow">
            {m ? `${m.kind === "playoff" ? m.round_name ?? "Playoffs" : `Week ${m.week}`} vs ${m.opponent_name}` : "This week"}
          </div>
          {matchup.error ? <div className="muted">Couldn't load the matchup.</div> : !matchup.data ? <Skeleton /> : m ? (
            <>
              <div className="home-figure">{pct(m.win, 0)}</div>
              <div className="home-sub">
                {m.kind === "playoff" && m.round_name === "Championship" ? "chance to win the title" : m.kind === "playoff" ? "chance to advance" : "chance to win the week"}
                {!categories && <> · projected {m.stats[0].mine_proj.toFixed(1)}–{m.stats[0].theirs_proj.toFixed(1)}</>}
                {m.in_progress && <span className="live-dot">Live</span>}
              </div>
            </>
          ) : <div className="home-sub">{matchup.data.reason}</div>}
          <span className="home-link">Matchup &amp; lineup →</span>
        </button>

        <button className="home-card dark" onClick={() => go("standings")}>
          <div className="eyebrow">Your season · {record(team.record)}</div>
          {outlook.error ? <div className="muted">Couldn't load the odds.</div> : !mine ? <Skeleton /> : (
            <>
              <div className="home-figure">{pct(mine.title_odds)}</div>
              <div className="home-sub">
                title odds · {rank && `${ordinal(rank)} of ${rows.length}`} · {pct(mine.playoff_odds, 0)} playoffs
              </div>
            </>
          )}
          <span className="home-link">Power rankings →</span>
        </button>
      </div>

      <section className="card todo">
        <h2>This week's moves</h2>
        <ol className="todo-list">
          <Todo icon="1" title="Set your lineup" onClick={() => go("lineup")} action="Lineup"
            state={lineup.error ? "error" : !lineup.data ? "loading" : lineup.data.changes.length > 0 ? "todo" : "done"}>
            {lineup.error ? "Couldn't check your lineup." : !lineup.data ? "Checking every lineup…" :
              lineup.data.changes.length > 0
                ? <>{lineup.data.changes.length} change{lineup.data.changes.length === 1 ? "" : "s"}: {swapLine(lineup.data.changes[0])}{lineup.data.changes.length > 1 && <span className="muted"> · and {lineup.data.changes.length - 1} more</span>}<WeekChip change={lineup.data.win_change} /></>
                : lineup.data.note && lineup.data.lineup.length === 0 && lineup.data.days.length === 0
                  ? lineup.data.note : "Your lineup is already the best one."}
          </Todo>

          <Todo icon="2" title="Make a pickup" onClick={() => go("pickups")} action="Pickups"
            state={streams.error ? "error" : !streams.data ? "loading" : streams.data.plan.length > 0 ? "todo" : "done"}>
            {streams.error ? "Couldn't check the waiver wire." : !streams.data ? "Trying every free agent…" :
              streams.data.plan.length > 0 ? (
                <>
                  <b>Add {streams.data.plan[0].add.name}, drop {streams.data.plan[0].drop.name}</b>
                  <WeekChip change={thisWeeks(streams.data.plan[0], league)} />
                  {streams.data.plan[0].headline && !/this week/i.test(streams.data.plan[0].headline) &&
                    <span className="muted"> · {streams.data.plan[0].headline.replace(/\.$/, "")}</span>}
                  {streams.data.plan.length > 1 && <span className="muted"> · and {streams.data.plan.length - 1} more</span>}
                </>
              ) : streams.data.note ?? "No pickup is worth making right now."}
          </Todo>

          {league.trades_closed ? (
            <Todo icon="–" title="Look for a trade" onClick={() => go("finder")} action="Trades" state="idle">
              <span className="muted">Trades are closed. {tradeDeadline(league)}</span>
            </Todo>
          ) : (
            <Todo icon="3" title="Look for a trade" onClick={() => go("finder")} action="Trades"
              state={finderState(finder, me)}>
              {finderLine(finder, me)}
            </Todo>
          )}
        </ol>
      </section>

      <RootingSummary league={league} me={me} onMore={() => go("standings")} />

      {children}
    </>
  );
}

function Todo({ icon, title, state, action, onClick, children }: {
  icon: string; title: string; state: "todo" | "done" | "loading" | "error" | "idle"; action: string;
  onClick: () => void; children: ReactNode;
}) {
  return (
    <li className={`todo-item ${state}`}>
      <span className="todo-icon" aria-hidden>{state === "done" ? "✓" : icon}</span>
      <div className="todo-body">
        <div className="todo-title">{title}{state === "done" && <span className="sr-only"> (done)</span>}</div>
        <div className="todo-text">{state === "loading" ? <span className="muted">{children}</span> : children}</div>
      </div>
      <button className="btn small" onClick={onClick}>{action} →</button>
    </li>
  );
}

function finderState(f: FinderState | null, me: string) {
  const job = f?.me === me ? f.job : null;
  if (!job) return "idle" as const;
  if (job.status === "running") return "loading" as const;
  if (job.status === "error") return "error" as const;
  return (job.result?.suggestions.length ?? 0) > 0 ? "todo" as const : "done" as const;
}

function finderLine(f: FinderState | null, me: string): ReactNode {
  const job = f?.me === me ? f.job : null;
  if (!job) return "Search every team for deals that raise your title odds and that they'd likely accept.";
  if (job.status === "running") return "Searching for trades…";
  if (job.status === "error") return "The search failed. Try again on the Trades tab.";
  const best = job.result?.suggestions[0];
  if (!best) return "No trade found that helps you without hurting them.";
  const names = (ps: { name: string }[]) => ps.map((p) => p.name).join(" + ");
  return (
    <>
      <b>Give {names(best.give)}, get {names(best.get)}</b> <WeekChip change={best.week_change} />
      <span className="muted"> from {best.partner_name} · {pts(best.mine.title_odds_change)} title odds</span>
    </>
  );
}

/** A pickup's change in the chance to win this week's matchup; null when its first week isn't this one (a bye). */
function thisWeeks(o: StreamOption, league: League): number | null {
  return o.weeks.length === 0 || o.weeks[0].week === league.current_week ? o.win_change : null;
}

function swapLine(s: LineupSwap) {
  const day = s.day ? new Date(`${s.day}T12:00:00`).toLocaleDateString(undefined, { weekday: "short" }) + ": " : "";
  return `${day}start ${s.start.name} over ${s.sit.name}`;
}

function Skeleton() {
  return <div className="skeleton" aria-label="Loading" />;
}

function ordinal(n: number) {
  const s = ["th", "st", "nd", "rd"];
  const v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

/** Injury news from the last day on my team, for Home. */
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

