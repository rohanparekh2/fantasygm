import { useEffect, useRef, useState } from "react";
import { api, type CategoryNeed, type CategoryPlan, type Fit, type Job, type League } from "../api";
import { pct, pts, signed } from "../format";
import { ErrorCard, PlayerName, Section } from "./common";
import { ShareButton } from "./ShareCard";
import { TradeSummary } from "./TradeResult";
import { Progress, Stat } from "./TradeFinder";

export interface PlanState {
  me: string;
  job: Job<CategoryPlan>;
}

interface Props {
  league: League;
  me: string;
  state: PlanState | null;
  setState: (s: PlanState | null) => void;
  onOpenTrade: (partner: string, give: string[], get: string[]) => void;
  onOpenPickup: (add: string, drop: string) => void;
}

const STAGES: Record<string, string> = {
  starting: "Starting…",
  baseline: "Simulating the season as is…",
  screening: "Pushing each category in your simulated weeks…",
  simulating: "Simulating the moves that fit best",
  done: "Done",
};

const ROLES: Record<string, { label: string; tone: string; title: string }> = {
  push: { label: "Push", tone: "good", title: "Worth clearly more than the average category: where to add" },
  spare: { label: "Spare", tone: "close", title: "Worth little and you win it anyway: room to give some up in a trade" },
  punt: { label: "Punt", tone: "weak", title: "Worth little and you lose it anyway: cheap to give up" },
  low: { label: "Worth little", tone: "close", title: "Worth clearly less than the average category" },
};

export function SeasonPlan({ league, me, state, setState, onOpenTrade, onOpenPickup }: Props) {
  const [error, setError] = useState<unknown>(null);
  const stateRef = useRef(state);
  stateRef.current = state;
  const job = state?.me === me ? state.job : null;
  const running = job?.status === "running";

  useEffect(() => {
    if (!running || !job) return;
    const id = setInterval(async () => {
      try {
        const next = await api.job<CategoryPlan>(job.id);
        const cur = stateRef.current;
        if (cur && cur.job.id === next.id) setState({ ...cur, job: next });
      } catch (e) {
        setError(e);
      }
    }, 400);
    return () => clearInterval(id);
  }, [running, job?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  const start = async () => {
    setError(null);
    try {
      const { job_id } = await api.categoryPlan(league.key, { me });
      setState({ me, job: { id: job_id, status: "running", stage: "starting", progress: 0, total: 0, result: null, error: null } });
    } catch (e) {
      setError(e);
    }
  };

  const plan = job?.status === "done" ? job.result : null;
  return (
    <>
      <Section title="Season plan"
        sub="Which categories decide your season, measured in title odds: each one is pushed a little in your simulated weeks, against your regular-season opponents and the teams you'd likely meet in the playoffs. Then the players and moves that fit."
        actions={<button className="btn primary" onClick={start} disabled={running}>{running ? "Working…" : plan ? "Run again" : "Build my plan"}</button>}>
        {running && job && <Progress job={job} stages={STAGES} />}
        {error != null && <ErrorCard error={error} />}
        {job?.status === "error" && <ErrorCard error={job.error} />}
        {!job && <div className="empty">Takes about half a minute: the season, then a push in each category, then the best moves simulated in full.</div>}
        {plan && <Needs plan={plan} league={league} />}
      </Section>
      {plan && !plan.note && (
        <>
          <Opponents plan={plan} />
          <Players plan={plan} />
          <Moves plan={plan} league={league} onOpenTrade={onOpenTrade} onOpenPickup={onOpenPickup} />
        </>
      )}
    </>
  );
}

function pushLabel(n: CategoryNeed) {
  const down = n.stat === "TO";
  const sign = down ? "−" : "+";
  if (n.stat === "A/TO") return `${sign}${n.push.toFixed(2)}`;
  return n.stat.endsWith("%") ? `${sign}${(n.push * 100).toFixed(1)}%` : `${sign}${n.push.toFixed(1)}`;
}

function Needs({ plan, league }: { plan: CategoryPlan; league: League }) {
  const each = league.scoring_type === "h2h_categories";
  return (
    <>
      <div className="plan-head">
        <span>Playoff odds <b>{pct(plan.playoff_odds)}</b></span>
        <span>Title odds <b>{pct(plan.title_odds)}</b></span>
      </div>
      {plan.note ? <div className="empty">{plan.note}</div> : (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Category</th>
                <th className="num" title="Half a standard deviation of a typical week's difference between you and another team">A push, each week</th>
                <th className="num" title="How often you win it in a typical week against the rest of the league">vs league</th>
                <th className="num" title="How often you'd win it against the teams you'd likely meet in the playoffs">vs playoff teams</th>
                <th className="num" title={`What the push wins in your regular-season matchups left`}>Regular season</th>
                <th className="num" title="Change in your chance to beat a likely playoff opponent">Playoff matchup</th>
                <th className="num" title="Change in your title odds from the push, every week left">Title odds</th>
                <th aria-label="Role" />
              </tr>
            </thead>
            <tbody>
              {plan.needs.map((n) => {
                const role = ROLES[n.role];
                return (
                  <tr key={n.stat}>
                    <td><b>{n.stat}</b></td>
                    <td className="num">{pushLabel(n)}</td>
                    <td className="num">{pct(n.win_rate, 0)}</td>
                    <td className="num">{n.playoff_win_rate != null ? pct(n.playoff_win_rate, 0) : "—"}</td>
                    <td className="num">{signed(n.regular_wins)} {each ? "cats" : "wins"}</td>
                    <td className="num">{pts(n.playoff_win_change)}</td>
                    <td className="num"><b>{pts(n.title_odds_change)}</b></td>
                    <td>{role && <span className={`tag ${role.tone}`} title={role.title}>{role.label}</span>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

function Opponents({ plan }: { plan: CategoryPlan }) {
  if (plan.opponents.length === 0) return null;
  const cats = plan.needs.map((n) => n.stat);
  const shown = plan.opponents.slice(0, 6);
  return (
    <Section title="Likely playoff opponents"
      sub="How often you'd meet each team in the playoffs, and your chance to win each category against them in a playoff week.">
      <div className="table-wrap">
        <table className="table compact">
          <thead>
            <tr>
              <th>Team</th>
              <th className="num">Meet</th>
              <th className="num">You'd win</th>
              {cats.map((c) => <th key={c} className="num">{c}</th>)}
            </tr>
          </thead>
          <tbody>
            {shown.map((o) => (
              <tr key={o.team_id}>
                <td>{o.name}</td>
                <td className="num">{pct(o.meet, 0)}</td>
                <td className="num"><b>{pct(o.win, 0)}</b></td>
                {cats.map((c) => {
                  const v = o.categories[c] ?? 0.5;
                  return <td key={c} className={`num cat-cell ${v >= 0.6 ? "up" : v <= 0.4 ? "down" : ""}`}>{pct(v, 0)}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  );
}

/** A fit score: title-odds points on a straight line, shown without the unit since it isn't odds. */
const score = (x: number) => signed(x * 100, 1);

function FitRow({ f, showTeam }: { f: Fit; showTeam?: boolean }) {
  return (
    <tr>
      <td><PlayerName player={f.player} /></td>
      {showTeam && <td className="muted">{f.team_name}</td>}
      <td className="num">{score(f.fit)}</td>
      <td className="num">{score(f.surplus)}</td>
      <td className="muted">{f.helps.join(", ")}</td>
    </tr>
  );
}

function Players({ plan }: { plan: CategoryPlan }) {
  const sell = new Set(plan.sell.map((f) => f.player.id));
  return (
    <Section title="Players, priced for your team"
      sub="Fit: each player's worth to your team over the best free agent, from what he produces in each category, what each category is worth to you, and his games in the playoff weeks. It's a straight-line estimate in title-odds points: about right for the difference between two ordinary players, too high for stars, so use it to compare players and the simulated moves below for odds. “Fit vs value” compares it with what his overall value suggests: players who fit you better are targets; yours who fit worse are worth more to someone else.">
      <div className="plan-cols">
        <div>
          <h3 className="plan-sub">Your roster</h3>
          <table className="table compact">
            <thead><tr><th>Player</th><th className="num">Fit</th><th className="num">Fit vs value</th><th>Helps most</th></tr></thead>
            <tbody>
              {plan.keep.map((f) => (
                <tr key={f.player.id} className={sell.has(f.player.id) ? "row-flag" : ""}>
                  <td><PlayerName player={f.player} />{sell.has(f.player.id) && <span className="tag close" title="Fits you worse than his value suggests">Trade chip</span>}</td>
                  <td className="num">{score(f.fit)}</td>
                  <td className="num">{score(f.surplus)}</td>
                  <td className="muted">{f.helps.join(", ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div>
          <h3 className="plan-sub">Targets on other teams</h3>
          {plan.targets.length === 0 ? <div className="empty">No one fits you much better than his value.</div> : (
            <table className="table compact">
              <thead><tr><th>Player</th><th>Team</th><th className="num">Fit</th><th className="num">Fit vs value</th><th>Helps most</th></tr></thead>
              <tbody>{plan.targets.map((f) => <FitRow key={f.player.id} f={f} showTeam />)}</tbody>
            </table>
          )}
        </div>
      </div>
    </Section>
  );
}

function Moves({ plan, league, onOpenTrade, onOpenPickup }: {
  plan: CategoryPlan; league: League; onOpenTrade: Props["onOpenTrade"]; onOpenPickup: Props["onOpenPickup"];
}) {
  return (
    <Section title="Moves that fit"
      sub="The pickups and trades that best move you toward your categories, each simulated in full. Trades are ones the other team gains expected wins from.">
      {plan.pickups.length === 0 && plan.trades.length === 0 && (
        <div className="empty">No pickup or trade from the screen raised your odds in the full simulation.</div>
      )}
      {plan.pickups.length > 0 && (
        <ol className="pickups">
          {plan.pickups.map((s, i) => (
            <li key={s.add.id} className="pickup">
              <div className="rank">{i + 1}</div>
              <div className="pickup-move">
                <div><span className="tag good">Add</span> <PlayerName player={s.add} /></div>
                <div><span className="tag weak">Drop</span> {s.drop && <PlayerName player={s.drop} />}</div>
              </div>
              <div className="suggestion-stats">
                <Stat label="Title odds" value={pts(s.impact.title_odds_change)} good={s.impact.title_odds_change >= 0} />
                <Stat label="Playoff odds" value={pts(s.impact.playoff_odds_change)} good={s.impact.playoff_odds_change >= 0} />
              </div>
              <button className="btn small" onClick={() => onOpenPickup(s.add.id, s.drop!.id)}>Details</button>
            </li>
          ))}
        </ol>
      )}
      {plan.trades.map((t, i) => (
        <article key={i} className="card suggestion">
          <div className="suggestion-head">
            <div className="rank">{i + 1}</div>
            <TradeSummary result={t} />
            <div className="suggestion-stats">
              <Stat label="Your title odds" value={pts(t.mine.title_odds_change)} good={t.mine.title_odds_change >= 0} />
              <Stat label="Your playoff odds" value={pts(t.mine.playoff_odds_change)} good={t.mine.playoff_odds_change >= 0} />
              <Stat label={`Their ${league.wins_label}`} value={signed(t.theirs.expected_wins_change)} good={t.theirs.expected_wins_change >= 0} />
            </div>
          </div>
          <div className="suggestion-actions">
            <button className="btn small" onClick={() => onOpenTrade(t.partner, t.give.map((p) => p.id), t.get.map((p) => p.id))}>Open in builder</button>
            <ShareButton result={t} small />
          </div>
        </article>
      ))}
    </Section>
  );
}
