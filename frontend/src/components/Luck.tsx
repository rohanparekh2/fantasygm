import { api, type League, type Luck as LuckData } from "../api";
import { useShared } from "../hooks";
import { ErrorCard, Loading, Section } from "./common";
import { CardButton, slug } from "./ShareCard";

const num = (x: number) => (Math.abs(x - Math.round(x)) < 1e-9 ? x.toFixed(0) : x.toFixed(1));
const signed = (x: number) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(1)}`;
const stat = (s: string, x: number) => (s.endsWith("%") ? x.toFixed(3).replace(/^0/, "") : num(x));

/** Luck & recap: last week against the whole league, and every team's record against what it deserved. */
export function LuckView({ league, me }: { league: League; me: string }) {
  const luck = useShared(`${league.key}|${league.loaded_at ?? ""}|luck|${me}`, () => api.luck(league.key, me));
  if (luck.error) return <ErrorCard error={luck.error} retry={luck.reload} />;
  if (!luck.data) return <Loading label="Comparing every team's weeks with everyone else's…" />;
  const d = luck.data;
  if (d.weeks.length === 0) return <div className="card empty">No weeks played yet: luck starts after week 1.</div>;
  return (
    <>
      {d.recap && <Recap r={d.recap} units={d.units} mine={d.teams.find((t) => t.team_id === me)} />}
      <LuckTable d={d} me={me} />
    </>
  );
}

function Recap({ r, units, mine }: { r: NonNullable<LuckData["recap"]>; units: LuckData["units"]; mine?: LuckData["teams"][number] }) {
  const points = r.lines.length === 1;
  const verb = { win: "beat", loss: "lost to", tie: "tied" }[r.result];
  const score = points ? `${r.score.toFixed(1)}–${r.opponent_score.toFixed(1)}` : `${num(r.score)}–${num(r.opponent_score)}`;
  const verdict = r.result === "win" && r.beat < r.teams / 2 ? "A lucky win: most teams would have beaten you."
    : r.result === "loss" && r.beat > r.teams / 2 ? "An unlucky loss: you'd have beaten most of the league."
    : r.result === "win" ? "A win you earned." : r.result === "loss" ? "A loss most teams would have taken too." : "";
  return (
    <section className="card recap">
      <div className="recap-head">
        <div>
          <div className="eyebrow">Week {r.week} recap</div>
          <h2 className={`recap-title ${r.result}`}>{r.team_name} {verb} {r.opponent_name}</h2>
          <div className="recap-score">{score}{!points && " in categories"}</div>
        </div>
        <CardButton cardId={r.card_id} title="Week recap" name={`week-${r.week}-${slug(r.team_name)}.png`}
          alt={`Week ${r.week}: ${r.team_name} ${verb} ${r.opponent_name} ${score}; beat ${r.beat} of ${r.teams} teams.`} />
      </div>
      <div className="recap-grid">
        <div>
          <div className="tile-label">Against the whole league</div>
          <div className="recap-big">Beat {r.beat} of {r.teams} teams</div>
          <div className="recap-dots" aria-hidden>
            {Array.from({ length: r.teams }, (_, i) => (
              <span key={i} className={i < r.beat ? "won" : i >= r.teams - r.lost_to ? "lost" : "tied"} />
            ))}
          </div>
          <div className="muted small">{r.rank === 1 ? "The best week in the league." : `#${r.rank} of ${r.teams + 1} this week.`} {verdict}</div>
        </div>
        {mine && (
          <div>
            <div className="tile-label">Season luck</div>
            <div className={`recap-big ${mine.luck > 0.05 ? "up" : mine.luck < -0.05 ? "down" : ""}`}>{signed(mine.luck)} {units}</div>
            <div className="muted small">
              {num(mine.wins)}-{num(mine.losses)}{mine.ties ? `-${num(mine.ties)}` : ""} actual · your scores deserved {mine.deserved_wins.toFixed(1)} {units}
            </div>
          </div>
        )}
      </div>
      {!points && (
        <div className="recap-lines">
          {r.lines.map((l) => (
            <div key={l.stat} className={`recap-line ${l.result}`}>
              <span className="recap-stat">{l.stat}</span>
              <b>{stat(l.stat, l.mine)}</b>
              <span className="muted small">{stat(l.stat, l.theirs)}</span>
            </div>
          ))}
        </div>
      )}
      <div className="muted small recap-notes">
        Top week: {r.top_team}
        {r.luckiest && <> · Luckiest: {r.luckiest}</>}
        {r.unluckiest && <> · Unluckiest: {r.unluckiest}</>}
      </div>
    </section>
  );
}

function LuckTable({ d, me }: { d: LuckData; me: string }) {
  const units = d.units;
  return (
    <Section title="Luck"
      sub={`Every week, each team's score against every other team's, not just its opponent's. "Deserved" is that all-play win rate over the games actually played; luck is the difference, in ${units}. Weeks 1–${Math.max(...d.weeks)}.`}>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th>Team</th>
              <th className="num">Record</th>
              <th className="num">All-play</th>
              <th className="num">Deserved</th>
              {d.teams.some((t) => t.points != null) && <th className="num">Points for</th>}
              <th className="num">Luck</th>
            </tr>
          </thead>
          <tbody>
            {d.teams.map((t) => {
              const tone = t.luck > 0.05 ? "fair" : t.luck < -0.05 ? "cost" : "";
              return (
                <tr key={t.team_id} className={t.team_id === me ? "row-me" : ""}>
                  <td>{t.name}{t.team_id === me && <span className="pill small">You</span>}</td>
                  <td className="num">{num(t.wins)}-{num(t.losses)}{t.ties ? `-${num(t.ties)}` : ""}</td>
                  <td className="num">{num(t.all_play_wins)}-{num(t.all_play_losses)}{t.all_play_ties ? `-${num(t.all_play_ties)}` : ""}</td>
                  <td className="num">{t.deserved_wins.toFixed(1)}</td>
                  {t.points != null && <td className="num">{t.points.toFixed(1)}</td>}
                  <td className="num"><span className={`pick-when ${tone}`}>{signed(t.luck)}</span></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Section>
  );
}
