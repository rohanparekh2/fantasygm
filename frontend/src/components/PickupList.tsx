import { useState } from "react";
import type { CSSProperties } from "react";
import type { DayState, PlayerWeek, StreamOption, StreamPlan } from "../api";
import { pct, pts, signed } from "../format";
import { PlayerName } from "./common";

interface Props {
  p: StreamPlan;
  categories: boolean;
  onSeasonImpact: (add: string, drop: string) => void;
}

/** This week's pickups: the recommended moves, then the other options. Each opens to its calendar. */
export function PickupList({ p, categories, onSeasonImpact }: Props) {
  const planned = new Set(p.plan.map((o) => o.add.id));
  const others = p.options.filter((o) => !planned.has(o.add.id));
  const title = p.objective === "title";
  const row = (o: StreamOption, rank?: number) => (
    <PickRow key={o.add.id} o={o} rank={rank} categories={categories} title={title}
      onSeasonImpact={() => onSeasonImpact(o.add.id, o.drop.id)} />
  );
  return (
    <>
      <p className="muted small pick-rules">
        {p.adds_left !== null ? <><strong>{p.adds_left} pickups left</strong> · {p.rules}</> : <>Pickups: {p.rules}</>}
      </p>
      {p.note && p.options.length === 0 ? (
        <div className="empty">{p.note}</div>
      ) : (
        <>
          {p.plan.length > 0 && (
            <div className="pick-group">
              <h3 className="pick-group-title">
                Recommended <span className="muted">· {p.plan.length === 1 ? "1 move" : `${p.plan.length} moves`}</span>
              </h3>
              <ul className="pick-list">{p.plan.map((o, i) => row(o, i + 1))}</ul>
            </div>
          )}
          {others.length > 0 && (
            <div className="pick-group">
              <h3 className="pick-group-title">{p.plan.length > 0 ? "Other options" : "Options"}</h3>
              <ul className="pick-list">{others.map((o) => row(o))}</ul>
            </div>
          )}
          <p className="muted small pick-hint">Click a move to see it week by week.</p>
        </>
      )}
    </>
  );
}

function PickRow({ o, rank, categories, title, onSeasonImpact }: {
  o: StreamOption; rank?: number; categories: boolean; title: boolean; onSeasonImpact: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [value, unit] = gain(o, categories, title);
  const football = o.schedule.length > 0;
  return (
    <li className={`pickrow ${open ? "open" : ""} ${rank ? "recommended" : ""}`}>
      <button className="pick-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className="pick-grid">
        <span className={`pick-rank ${rank ? "" : "none"}`} aria-hidden>{rank ?? ""}</span>
        <span className="pick-move">
          <span className="pick-player add"><span className="pick-sign" aria-label="Add">+</span><PlayerName player={o.add} /></span>
          <span className="pick-player drop"><span className="pick-sign" aria-label="Drop">−</span><PlayerName player={o.drop} /></span>
        </span>
        <span className="pick-when">{keyLine(o)}</span>
        <span className="pick-gain"><b>{value}</b><small>{unit}</small></span>
        <span className="pick-chev" aria-hidden>›</span>
        </span>
      </button>
      {open && (
        <div className="pick-body">
          {categories && o.stat_changes.length > 0 && (
            <div className="pick-cats">
              {o.stat_changes.slice(0, 5).map((c) => (
                <span key={c.stat} className={`pick-cat ${c.after > c.before ? "up" : "down"}`}>
                  <b>{c.stat}</b> {pct(c.before, 0)} → {pct(c.after, 0)}
                </span>
              ))}
            </div>
          )}
          {football ? <WeekGrid o={o} title={title} /> : o.days.length > 0 ? <DayGrid o={o} /> : null}
          {football ? <WeekLegend /> : o.days.length > 0 ? <DayLegend /> : null}
          <div className="pick-foot">
            <details className="why">
              <summary>Details</summary>
              <ul className="reasons">{o.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
            </details>
            <button className="btn small" onClick={onSeasonImpact}>Season impact →</button>
          </div>
        </div>
      )}
    </li>
  );
}

/** The gain, as [number, what it measures]. */
export function gain(o: StreamOption, categories: boolean, title: boolean): [string, string] {
  // Basketball counts the weeks after this one too (`later`): the figure is the whole of it.
  const ahead = Math.abs(o.later ?? 0) >= 0.005;
  if (categories) return ahead ? [signed(o.score, 2), "categories, this week and after"] : [signed(o.expected_wins_change, 2), "categories"];
  if (title) return [titlePts(o.score).replace(" pts", ""), "pts title odds"];
  if ((o.schedule.length > 0 && o.weeks.length > 1) || ahead) return [pts(o.score).replace(" pts", ""), "pts to win, weeks ahead"];
  return [pts(o.win_change).replace(" pts", ""), "pts to win this week"];
}

/** What to know before opening the row: when to move (basketball) or the week it matters most (football). */
function keyLine(o: StreamOption): string {
  if (o.schedule.length > 0) {
    // The week the gain comes from: the change in the chance to win it, times what winning it is worth.
    const counted = o.schedule.filter((s) => s.counts);
    const weighted = counted.some((s) => s.worth > 0.001);
    const best = [...counted].sort((a, b) =>
      (b.win_change ?? 0) * (weighted ? b.worth : 1) - (a.win_change ?? 0) * (weighted ? a.worth : 1))[0];
    if (!best) return "";
    return `Helps most: Wk ${best.week}${best.round_name ? ` · ${shortRound(best.round_name)}` : ""}`;
  }
  const parts = [];
  if (o.move_on) parts.push(`Move ${day(o.move_on, "short")}`);
  if (o.games_left !== null) parts.push(`${o.games_left} game${o.games_left === 1 ? "" : "s"}`);
  return parts.join(" · ");
}

const shortRound = (name: string) => (name === "Semifinals" ? "Semis" : name === "Championship" ? "Final" : name);
const day = (iso: string, style: "short" | "long") => new Date(`${iso}T12:00:00`).toLocaleDateString(undefined, { weekday: style });

/** Title odds in percentage points, with a second decimal when small: "+0.04 pts", "+1.3 pts". */
export function titlePts(x: number) {
  const v = x * 100;
  return `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(Math.abs(v) < 0.1 ? 2 : 1)} pts`;
}

// --- Football: the weeks ahead ---

type Grade = "great" | "good" | "even" | "poor" | "tough" | "off";

/** How a week's projection compares with the player's usual week: the matchup grade fantasy apps color by. */
function grade(w: PlayerWeek): Grade {
  if (w.points === null) return "off";
  if (!w.usual) return "even";
  const x = w.points / w.usual;
  return x >= 1.08 ? "great" : x >= 1.03 ? "good" : x <= 0.92 ? "tough" : x <= 0.97 ? "poor" : "even";
}

const GRADE_WORDS: Record<Grade, string> = {
  great: "great matchup", good: "good matchup", even: "about his usual", poor: "below his usual", tough: "tough matchup", off: "",
};

function WeekGrid({ o, title }: { o: StreamOption; title: boolean }) {
  const later = (w: number) => o.schedule.some((s) => s.counts && s.week > w);
  const sides = [["add", o.add], ["drop", o.drop]] as const;
  return (
    <div className="cal" style={{ "--cols": o.schedule.length } as CSSProperties} role="table"
      aria-label={`Week by week: ${o.add.name} for ${o.drop.name}`}>
      <div role="row" className="cal-row">
        <div role="columnheader" />
        {o.schedule.map((s) => (
          <div role="columnheader" key={s.week} className={`cal-head ${s.counts ? "" : "skip"} ${s.round_name ? "playoff" : ""}`}>
            <span className="cal-title">Wk {s.week}</span>
            <span className="cal-sub">
              {!s.counts ? (later(s.week) ? "Your bye" : "You'd be out") : s.round_name ?? "Regular season"}
            </span>
            {s.counts && title && (
              <span className="cal-note">{s.worth < 0.001 ? "no title impact" : `a win = ${(s.worth * 100).toFixed(1)} pts`}</span>
            )}
          </div>
        ))}
      </div>
      {sides.map(([side, p]) => (
        <div role="row" className="cal-row" key={side}>
          <div role="rowheader" className={`cal-label ${side}`}>{side === "add" ? "Add" : "Drop"}<span>{p.name}</span></div>
          {o.schedule.map((s) => {
            const w = s[side];
            const g = grade(w);
            const tip = w.points === null ? undefined : `${p.name}: ${w.points.toFixed(1)} pts vs ${w.opponent ?? "?"}` +
              `${w.usual ? ` (usually ${w.usual.toFixed(1)})` : ""}${GRADE_WORDS[g] ? `, ${GRADE_WORDS[g]}` : ""}` +
              `${w.starts ? "" : " · on your bench"}`;
            return (
              <div role="cell" key={s.week} className={`cal-cell ${g} ${s.counts ? "" : "skip"} ${w.starts ? "" : "bench"}`} title={tip}>
                {w.opponent === null ? <span className="cal-off">Bye</span>
                  : w.points === null ? <span className="cal-off">Out</span>
                  : (
                    <>
                      <span className="cal-opp">{w.opponent}{!w.starts && <em> bench</em>}</span>
                      <span className="cal-pts">{w.points.toFixed(1)}</span>
                    </>
                  )}
              </div>
            );
          })}
        </div>
      ))}
      <div role="row" className="cal-row">
        <div role="rowheader" className="cal-label net">Chance to win</div>
        {o.schedule.map((s) => {
          const c = s.win_change ?? 0;
          const shown = s.counts && Math.abs(c) >= 0.005;
          return (
            <div role="cell" key={s.week} className={`cal-net ${shown ? (c > 0 ? "up" : "down") : ""}`}>
              {shown ? `${c > 0 ? "+" : "−"}${Math.abs(c * 100).toFixed(0)}%` : "—"}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function WeekLegend() {
  return (
    <div className="cal-legend">
      <span><i className="sw great" />Great matchup</span>
      <span><i className="sw good" />Good</span>
      <span><i className="sw poor" />Below usual</span>
      <span><i className="sw tough" />Tough</span>
      <span className="muted">vs his usual week: opponent, game script, injuries</span>
    </div>
  );
}

// --- Basketball: the week day by day ---

const DAY_WORDS: Record<DayState, string> = {
  counts: "plays, counts", bench: "plays, no lineup spot", off: "no game", away: "plays, not on your team", past: "over",
};

function DayGrid({ o }: { o: StreamOption }) {
  const today = new Date().toLocaleDateString("sv-SE"); // YYYY-MM-DD, local time
  const sides = [["add", o.add], ["drop", o.drop]] as const;
  return (
    <div className="cal days" style={{ "--cols": o.days.length } as CSSProperties} role="table"
      aria-label={`Day by day: ${o.add.name} for ${o.drop.name}`}>
      <div role="row" className="cal-row">
        <div role="columnheader" />
        {o.days.map((d) => {
          const move = d.day === o.move_on;
          return (
            <div role="columnheader" key={d.day} className={`cal-head ${move ? "move" : ""} ${d.add === "past" ? "skip" : ""}`}>
              <span className="cal-title">{day(d.day, "short")}</span>
              <span className="cal-sub">
                {move ? "Move" : d.day === today ? "Today"
                  : new Date(`${d.day}T12:00:00`).toLocaleDateString(undefined, { month: "numeric", day: "numeric" })}
              </span>
            </div>
          );
        })}
      </div>
      {sides.map(([side, p]) => (
        <div role="row" className="cal-row" key={side}>
          <div role="rowheader" className={`cal-label ${side}`}>{side === "add" ? "Add" : "Drop"}<span>{p.name}</span></div>
          {o.days.map((d) => (
            <div role="cell" key={d.day} className={`cal-day ${d[side]}`} title={`${p.name}, ${day(d.day, "long")}: ${DAY_WORDS[d[side]]}`}>
              {d[side] === "counts" ? "✓" : d[side] === "bench" ? "No spot" : d[side] === "away" ? "Game" : ""}
            </div>
          ))}
        </div>
      ))}
    </div>
  );
}

function DayLegend() {
  return (
    <div className="cal-legend">
      <span><i className="sw day-counts" />Plays and counts</span>
      <span><i className="sw day-bench" />Plays, no lineup spot</span>
      <span><i className="sw day-away" />Plays, but not on your team</span>
    </div>
  );
}
