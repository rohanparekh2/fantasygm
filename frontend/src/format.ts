export const pct = (x: number, digits = 1) => `${(x * 100).toFixed(digits)}%`;

/** A change in probability, in percentage points: +6.8 pts. */
export const pts = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(x * 100).toFixed(1)} pts`;

/** A move's effect on this week's matchup, for a chip: "This week +2.7 pts" ("No change this week" under 0.5). */
export const thisWeek = (change: number) =>
  Math.abs(change) < 0.005 ? "No change this week" : `This week ${pts(change)}`;

export const signed = (x: number, digits = 1) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(digits)}`;

export const record = (r: { wins: number; losses: number; ties: number } | null) =>
  r ? `${r.wins}-${r.losses}${r.ties ? `-${r.ties}` : ""}` : "—";

/** A stat for a roster cell: percentages as .512, counts with one decimal. */
export const stat = (key: string, v: number | undefined) =>
  v === undefined ? "—" : key.endsWith("%") ? v.toFixed(3).replace(/^0/, "") : v.toFixed(1);

/** Threshold below which a change is shown as no change. */
export const NOISE = 0.0005;

/** "The deadline was Dec 2." for a league whose trades have closed. */
export function tradeDeadline(league: { trade_deadline: string | null; trade_deadline_week: number | null }) {
  if (league.trade_deadline) {
    const d = new Date(league.trade_deadline);
    return `The deadline was ${d.toLocaleDateString(undefined, { month: "short", day: "numeric" })}.`;
  }
  return league.trade_deadline_week ? `The deadline was week ${league.trade_deadline_week}.` : "";
}
