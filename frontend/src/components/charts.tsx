// Small, dependency-free charts. One series per chart in the accent blue; "before" values in
// neutral gray. Every value is also printed as text beside its mark, so hover is never required.

import type { Profile } from "../api";
import { pct } from "../format";
import { Delta } from "./common";

/** A probability as a thin meter on a 0–100% track. */
export function Meter({ value, label }: { value: number; label: string }) {
  return (
    <span className="meter-cell">
      <span className="meter" role="img" aria-label={`${label}: ${pct(value)}`}>
        <span className="meter-fill" style={{ width: `${Math.max(value * 100, value > 0 ? 1.5 : 0)}%` }} />
      </span>
      <span className="meter-value">{pct(value)}</span>
    </span>
  );
}

type Categories = Extract<Profile, { kind: "categories" }>;
type Lineup = Extract<Profile, { kind: "lineup" }>;

/** How often a team wins each category against an average opponent. */
export function CategoryBars({ profile }: { profile: Categories }) {
  return (
    <div className="catbars" role="table" aria-label="Category win rate against an average opponent">
      <div className="catbars-axis" aria-hidden>
        <span />
        <span className="axis-track">
          <span style={{ left: "0%" }}>0%</span>
          <span style={{ left: "50%" }}>50%</span>
          <span style={{ left: "100%" }}>100%</span>
        </span>
        <span />
      </div>
      {profile.categories.map((c) => {
        const strength = c.win_rate >= 0.6 ? "Strength" : c.win_rate <= 0.4 ? "Weakness" : null;
        return (
          <div className="catbars-row" role="row" key={c.stat} tabIndex={0}>
            <span className="cat-label" role="rowheader">{c.stat}</span>
            <span className="bar-track" role="cell">
              <span className="midline" aria-hidden />
              <span className="bar-fill" style={{ width: `${c.win_rate * 100}%` }} />
              <span className="tip" role="tooltip">
                <strong>{pct(c.win_rate, 0)}</strong> of weeks won in {c.stat} against an average opponent
              </span>
            </span>
            <span className="cat-value" role="cell">
              {pct(c.win_rate, 0)}
              {strength && <span className={`tag ${strength === "Strength" ? "good" : "weak"}`}>{strength}</span>}
            </span>
          </div>
        );
      })}
    </div>
  );
}

/** Category win rates before and after a trade, as a dumbbell per category. */
export function CategoryChange({ before, after, afterLabel = "After the trade" }: { before: Categories; after: Categories; afterLabel?: string }) {
  const afterBy = Object.fromEntries(after.categories.map((c) => [c.stat, c.win_rate]));
  return (
    <div className="dumbbell" role="table" aria-label="Category win rates before and after the trade">
      <div className="legend" aria-hidden>
        <span><i className="key before" /> Before</span>
        <span><i className="key after" /> {afterLabel}</span>
      </div>
      <div className="catbars-axis" aria-hidden>
        <span />
        <span className="axis-track">
          <span style={{ left: "0%" }}>0%</span>
          <span style={{ left: "50%" }}>50%</span>
          <span style={{ left: "100%" }}>100%</span>
        </span>
        <span />
      </div>
      {before.categories.map((c) => {
        const b = c.win_rate;
        const a = afterBy[c.stat] ?? b;
        const lo = Math.min(a, b);
        const hi = Math.max(a, b);
        const moved = Math.abs(a - b) >= 0.03;
        return (
          <div className={`catbars-row ${moved ? "" : "quiet"}`} role="row" key={c.stat} tabIndex={0}>
            <span className="cat-label" role="rowheader">{c.stat}</span>
            <span className="bar-track plain" role="cell">
              <span className="midline" aria-hidden />
              <span className="db-line" style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }} />
              <span className="db-dot before" style={{ left: `${b * 100}%` }} />
              <span className="db-dot after" style={{ left: `${a * 100}%` }} />
              <span className="tip" role="tooltip">
                {c.stat}: wins <strong>{pct(a, 0)}</strong> of weeks after, {pct(b, 0)} before
              </span>
            </span>
            <span className="cat-value" role="cell">
              <span className="muted">{pct(b, 0)}</span> → <strong>{pct(a, 0)}</strong>
              {moved && <Delta value={a - b} />}
            </span>
          </div>
        );
      })}
    </div>
  );
}

/** Football: projected starting lineup before and after a trade. */
export function LineupChange({ before, after, tradedAway, awayLabel = "Traded away" }: { before: Lineup; after: Lineup; tradedAway: Set<string>; awayLabel?: string }) {
  const beforeIds = new Set(before.lineup.map((p) => p.id));
  const afterIds = new Set(after.lineup.map((p) => p.id));
  const benched = before.lineup.filter((p) => !afterIds.has(p.id));
  return (
    <div className="lineup-change">
      <div className="lineup-total">
        Projected starters: <span className="muted">{before.points.toFixed(1)}</span> →{" "}
        <strong>{after.points.toFixed(1)}</strong> points a week{" "}
        <Delta value={after.points - before.points} kind="num" unit=" pts" />
      </div>
      <table className="table compact">
        <thead>
          <tr><th>Starter after the trade</th><th>Pos</th><th className="num">Pts/wk</th></tr>
        </thead>
        <tbody>
          {after.lineup.map((p) => (
            <tr key={p.id} className={beforeIds.has(p.id) ? "" : "row-new"}>
              <td>{p.name} {!beforeIds.has(p.id) && <span className="tag good">New starter</span>}</td>
              <td>{p.positions.join("/")}</td>
              <td className="num">{p.points.toFixed(1)}</td>
            </tr>
          ))}
          {benched.map((p) => (
            <tr key={p.id} className="row-out">
              <td>{p.name} <span className="tag weak">{tradedAway.has(p.id) ? awayLabel : "Moves to bench"}</span></td>
              <td>{p.positions.join("/")}</td>
              <td className="num">{p.points.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function ProfileChange({ before, after, tradedAway, afterLabel, awayLabel }: { before: Profile; after: Profile; tradedAway: Set<string>; afterLabel?: string; awayLabel?: string }) {
  if (before.kind === "categories" && after.kind === "categories") return <CategoryChange before={before} after={after} afterLabel={afterLabel} />;
  if (before.kind === "lineup" && after.kind === "lineup") return <LineupChange before={before} after={after} tradedAway={tradedAway} awayLabel={awayLabel} />;
  return null;
}
