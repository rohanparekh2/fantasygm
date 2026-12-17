import { api, type League, type WeekOdds } from "../api";
import { pct, record } from "../format";
import { useAsync } from "../hooks";
import { Meter } from "./charts";
import { ErrorCard, Loading, Section, TeamAvatar } from "./common";
import { RootingGuide } from "./Rooting";

export function Standings({ league, me, onTeam }: { league: League; me: string; onTeam: (id: string) => void }) {
  const outlook = useAsync(() => api.outlook(league.key), [league.key]);
  const week = useAsync(() => api.weekOdds(league.key), [league.key, league.loaded_at]);
  if (outlook.error) return <ErrorCard error={outlook.error} retry={outlook.reload} />;
  if (!outlook.data) return <Loading label="Simulating the rest of the season 2,000 times…" />;

  const byId = Object.fromEntries(league.teams.map((t) => [t.id, t]));
  const rows = [...outlook.data.teams].sort(
    (a, b) => b.title_odds - a.title_odds || b.playoff_odds - a.playoff_odds,
  );
  const winsLabel = league.wins_label;
  const thisWeek = Object.fromEntries((week.data?.teams ?? []).map((w) => [w.team_id, w]));

  return (
    <>
      <Section title="Power rankings" sub={`Ranked by title odds, from ${outlook.data.n_sims.toLocaleString()} simulations of the rest of the regular season and the playoffs. Highlighted ranks: more likely than not to make the playoffs.`}>
        <div className="table-wrap">
          <table className="table standings">
            <thead>
              <tr>
                <th className="num">#</th>
                <th>Team</th>
                <th className="num">Record</th>
                <th className="num">Proj. {winsLabel}</th>
                <th>This week</th>
                <th>Playoff odds</th>
                <th>Title odds</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => {
                const t = byId[r.team_id];
                return (
                  <tr key={r.team_id} className={`clickable ${r.team_id === me ? "row-me" : ""}`}
                    onClick={() => onTeam(r.team_id)} tabIndex={0}
                    onKeyDown={(e) => e.key === "Enter" && onTeam(r.team_id)}>
                    <td className={`num rank-cell ${r.playoff_odds >= 0.5 ? "in" : ""}`}>{i + 1}</td>
                    <td>
                      <span className="team-cell">
                        <TeamAvatar id={t.id} name={t.name} size={30} />
                        <span>
                          <span className="team-name">{t.name}</span>
                          {r.team_id === me && <span className="pill small">You</span>}
                          {t.manager && <span className="pn-sub">{t.manager}</span>}
                        </span>
                      </span>
                    </td>
                    <td className="num">{record(t.record)}</td>
                    <td className="num">{r.expected_wins.toFixed(1)}</td>
                    <td><WeekCell odds={thisWeek[r.team_id]} loading={!week.data && !week.error} /></td>
                    <td><Meter value={r.playoff_odds} label="Playoff odds" /></td>
                    <td><Meter value={r.title_odds} label="Title odds" /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Section>

      <RootingGuide league={league} me={me} />
    </>
  );
}

/** A team's chance to win this week's matchup, as a chip, with the opponent under it. */
function WeekCell({ odds, loading }: { odds?: WeekOdds["teams"][number]; loading: boolean }) {
  if (!odds) return <span className="muted small">{loading ? "…" : "No game"}</span>;
  const tone = odds.win >= 0.55 ? "fair" : odds.win <= 0.45 ? "cost" : "";
  return (
    <span className="week-cell" title={`Chance to win this week's matchup vs ${odds.opponent_name}`}>
      <span className={`pick-when ${tone}`}>This week {pct(odds.win, 0)}</span>
      <span className="pn-sub">vs {odds.opponent_name}</span>
    </span>
  );
}
