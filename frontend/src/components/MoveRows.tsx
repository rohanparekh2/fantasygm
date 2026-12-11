import { useState } from "react";
import type { ReactNode } from "react";
import type { AddDropResult, Counteroffer, FaabBid, League, Player, StartSit, TradeResult } from "../api";
import { pct, pts, signed, thisWeek } from "../format";
import { PlayerName, Stat } from "./common";
import { ShareButton } from "./ShareCard";
import { TradeResultView } from "./TradeResult";

/** A suggested move as one compact row (rank, what comes in, what goes out, a note, the gain) that opens on click. */
export type Chip = { text: string; tone?: "good" | "bad" | "info"; title?: string };

/** A chip for this week's matchup, or null with no matchup this week. */
const weekChip = (week: number | null): Chip | null =>
  week == null ? null : {
    text: thisWeek(week), tone: Math.abs(week) < 0.005 ? undefined : week > 0 ? "good" : "bad",
    title: "Change in your chance to win this week's matchup",
  };

/** This week's matchup effect as a chip, inline in text (as on Home). Nothing with no matchup this week. */
export function WeekChip({ change }: { change: number | null }) {
  const c = weekChip(change);
  if (!c) return null;
  return <span className={`pick-when inline ${c.tone === "bad" ? "cost" : c.tone === "good" ? "fair" : ""}`} title={c.title}>{c.text}</span>;
}

export function MoveRow({ rank, get, give, chips, gain, children }: {
  rank?: number;
  get: ReactNode;
  give: ReactNode;
  chips: (Chip | null)[];
  gain: [string, string];
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);
  return (
    <li className={`pickrow ${open ? "open" : ""}`}>
      <button className="pick-head" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span className="pick-grid">
          <span className={`pick-rank ${rank ? "" : "none"}`} aria-hidden>{rank ?? ""}</span>
          <span className="pick-move">
            <span className="pick-player add"><span className="pick-sign" aria-label="In">+</span>{get}</span>
            <span className="pick-player drop"><span className="pick-sign" aria-label="Out">−</span>{give}</span>
          </span>
          <span className="pick-chips">
            {chips.filter((c): c is Chip => c != null).map((c) => (
              <span key={c.text} className={`pick-when ${c.tone === "bad" ? "cost" : c.tone === "good" ? "fair" : c.tone ?? ""}`} title={c.title}>{c.text}</span>
            ))}
          </span>
          <span className="pick-gain"><b>{gain[0]}</b><small>{gain[1]}</small></span>
          <span className="pick-chev" aria-hidden>›</span>
        </span>
      </button>
      {open && <div className="pick-body">{children}</div>}
    </li>
  );
}

/** The headline gain: title odds, or playoff odds when the title doesn't move. */
function gainOf(title: number, playoff: number): [string, string] {
  return title !== 0 || playoff === 0
    ? [pts(title).replace(" pts", ""), "pts title odds"]
    : [pts(playoff).replace(" pts", ""), "pts playoff odds"];
}

/** The first explanation line that shows a change ("4.8 -> 4.8" says nothing). */
const firstLine = (lines: string[]) =>
  lines.find((l) => !/(\S+) -> \1(?!\S)/.test(l))?.replace(" -> ", " → ");

/** A season-long pickup (add/drop), as a row. */
export function PickupRow({ rank, s, league, onOpen }: { rank: number; s: AddDropResult; league: League; onOpen: () => void }) {
  const { impact, week_change: week } = s;
  const playoffs = Math.abs(impact.playoff_odds_change) >= 0.0005 && impact.title_odds_change !== 0;
  // The chip: this week's matchup when there is one, else the playoff odds.
  const chip: Chip | null = weekChip(week)
    ?? (playoffs ? { text: `Playoffs ${pts(impact.playoff_odds_change)}`, tone: impact.playoff_odds_change > 0 ? "good" : "bad" } : null);
  return (
    <MoveRow rank={rank} get={<PlayerName player={s.add} />} give={s.drop ? <PlayerName player={s.drop} /> : <span className="muted">Open roster spot</span>}
      chips={[chip, s.bid ? { text: "Bid $" + s.bid.amount, title: "Waiver bid (FAAB)" } : null]}
      gain={gainOf(impact.title_odds_change, impact.playoff_odds_change)}>
      <div className="deal-stats">
        <Stat label="Title odds" value={pts(impact.title_odds_change)} good={impact.title_odds_change >= 0} />
        <Stat label="Playoff odds" value={pts(impact.playoff_odds_change)} good={impact.playoff_odds_change >= 0} />
        {week != null && <Stat label="Win this week" value={pts(week)} good={week >= 0} />}
        <Stat label={`Proj. ${league.wins_label}`} value={signed(impact.expected_wins_change)} good={impact.expected_wins_change >= 0} />
      </div>
      {firstLine(impact.explanation) && <p className="headline">{firstLine(impact.explanation)}</p>}
      {s.bid && <BidLine b={s.bid} />}
      <div className="pick-foot">
        <span />
        <button className="btn small" onClick={onOpen}>Full impact →</button>
      </div>
    </MoveRow>
  );
}

/** This week's best lineup as one row: the first start/sit swap (or none needed) and the chance to win. */
export function LineupRow({ s, win, onOpen }: { s: StartSit; win: number; onOpen: () => void }) {
  const [first, ...rest] = s.changes;
  const day = (d: string | null) => (d ? new Date(`${d}T12:00:00`).toLocaleDateString(undefined, { weekday: "short" }) + " · " : "");
  const after = s.objective === "chance to win" ? s.best : null;  // the recommended lineup's chance, when that's the measure
  return (
    <MoveRow
      get={first ? <>{day(first.day)}Start <PlayerName player={first.start} /></> : <span>Keep your lineup</span>}
      give={first ? <>Sit <PlayerName player={first.sit} /></> : <span className="muted">No changes needed</span>}
      chips={[rest.length > 0 ? { text: `${rest.length} more change${rest.length > 1 ? "s" : ""}`, tone: "info" } : null,
        first ? weekChip(s.win_change) : null]}
      gain={[pct(after ?? win, 0), "to win this week"]}>
      {s.changes.length > 0 ? (
        <ul className="reasons changes">
          {s.changes.map((c) => (
            <li key={c.start.id + (c.day ?? "")}>{c.reason || `${day(c.day)}Start ${c.start.name} over ${c.sit.name}`}<WeekChip change={c.win_change} /></li>
          ))}
        </ul>
      ) : <p className="headline">Your lineup is already the best one{s.note ? `. ${s.note}` : "."}</p>}
      <div className="pick-foot">
        <span className="muted small">Week {s.week}{s.opponent_name ? ` vs ${s.opponent_name}` : ""}</span>
        <button className="btn small" onClick={onOpen}>See lineup →</button>
      </div>
    </MoveRow>
  );
}

/** Why the bid is what it is. */
function BidLine({ b }: { b: FaabBid }) {
  const money = (x: number) => "$" + Math.floor(x + 1e-9);
  return (
    <p className="muted small bid-line">
      <b>Bid {money(b.amount)}</b> of your {money(b.left)} left.{" "}
      {b.weeks_left <= 1
        ? "It's the last week a pickup can help, so the budget is worth nothing after it."
        : `Worth ${money(b.fair)} as a share of what your budget buys over the ${b.weeks_left} weeks left.`}
      {b.capped && b.max_rival != null && ` No other team has more than ${money(b.max_rival)}, so $1 over that is enough.`}
    </p>
  );
}

const names = (ps: Player[]) => (ps.length ? ps.map((p) => p.name).join(" + ") : "Nothing");
const positions = (ps: Player[]) => ps.map((p) => `${p.positions.join("/")}${p.pro_team ? ` · ${p.pro_team}` : ""}`).join("  ·  ");

/** A suggested trade, as a row. */
export function TradeRow({ rank, result, league, onOpen, changes = [] }: {
  rank: number; result: TradeResult; league: League; onOpen: () => void;
  changes?: Chip[]; // what this deal changes from the one in the builder, for a counteroffer
}) {
  const [full, setFull] = useState(false);
  const { mine, theirs } = result;
  const cost = theirs.title_odds_change < -0.0005;
  return (
    <MoveRow rank={rank}
      get={<span className="player-name"><span className="pn" title={names(result.get)}>{names(result.get)}</span><span className="pn-sub">from {result.partner_name}</span></span>}
      give={<span className="player-name"><span className="pn" title={names(result.give)}>{names(result.give)}</span><span className="pn-sub">{positions(result.give)}</span></span>}
      chips={[
        ...changes,
        weekChip(result.week_change),
        { text: cost ? `Costs them ${pts(-theirs.title_odds_change).replace("+", "")}` : "No cost to them", tone: cost ? "bad" : "good",
          title: "Change in their title odds" },
      ]}
      gain={gainOf(mine.title_odds_change, mine.playoff_odds_change)}>
      <div className="deal-stats">
        <Stat label="Your title odds" value={pts(mine.title_odds_change)} good={mine.title_odds_change >= 0} />
        <Stat label="Your playoff odds" value={pts(mine.playoff_odds_change)} good={mine.playoff_odds_change >= 0} />
        <Stat label={`Their ${league.wins_label}`} value={signed(theirs.expected_wins_change)} good={theirs.expected_wins_change >= 0} />
        {result.week_change != null && <Stat label="Win this week" value={pts(result.week_change)} good={result.week_change >= 0} />}
        <Stat label="Their title odds" value={pts(theirs.title_odds_change)} good={!cost} />
      </div>
      {firstLine(mine.explanation) && <p className="headline">{firstLine(mine.explanation)}</p>}
      {full && <TradeResultView result={result} league={league} />}
      <div className="pick-foot">
        <button className="btn ghost small" onClick={() => setFull(!full)} aria-expanded={full}>
          {full ? "Hide full breakdown" : "Full breakdown"}
        </button>
        <span className="deal-actions">
          {!full && <ShareButton result={result} small />}
          <button className="btn small" onClick={onOpen}>Open in builder →</button>
        </span>
      </div>
    </MoveRow>
  );
}

const list = (ps: Player[]) => ps.map((p) => p.name).join(" and ");

/** What a counteroffer changes from the deal in the builder, one chip per side. */
export function changeChips(c: Pick<Counteroffer, "give_added" | "give_removed" | "get_added" | "get_removed">): Chip[] {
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
