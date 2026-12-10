import { api, type League } from "../api";
import { record, stat } from "../format";
import { useAsync } from "../hooks";
import { CategoryBars } from "./charts";
import { ErrorCard, Loading, PlayerName, Section, TeamAvatar } from "./common";

interface Props {
  league: League;
  me: string;
  teamId: string;
  onTeam: (id: string) => void;
  onTrade: (teamId: string, playerId: string) => void;
}

export function TeamView({ league, me, teamId, onTeam, onTrade }: Props) {
  const team = useAsync(() => api.team(league.key, teamId), [league.key, teamId]);
  const summary = league.teams.find((t) => t.id === teamId);
  const isMe = teamId === me;

  const columns = team.data ? Object.keys(team.data.players.find((p) => Object.keys(p.stats).length)?.stats ?? {}) : [];
  const profile = team.data?.profile;

  return (
    <>
      <div className="team-switch">
        {summary && <TeamAvatar id={summary.id} name={summary.name} size={40} />}
        <label className="picker inline">
          <span>Team</span>
          <select value={teamId} onChange={(e) => onTeam(e.target.value)}>
            {league.teams.map((t) => (
              <option key={t.id} value={t.id}>{t.name}{t.id === me ? " (you)" : ""}</option>
            ))}
          </select>
        </label>
        {summary && <span className="muted">Record {record(summary.record)}</span>}
      </div>

      {team.error ? (
        <ErrorCard error={team.error} retry={team.reload} />
      ) : !team.data ? (
        <Loading label="Loading roster…" />
      ) : (
        <div className="grid-team">
          {profile && profile.kind === "categories" && (
            <Section title="Category strength"
              sub={<>How often {isMe ? "you win" : "they win"} each category in a typical week against an average opponent. Expected categories won per week: <strong>{profile.expected_wins.toFixed(1)}</strong> of {profile.categories.length}.</>}>
              <CategoryBars profile={profile} />
            </Section>
          )}
          {profile && profile.kind === "lineup" && (
            <Section title="Projected starting lineup" sub={<>{profile.points.toFixed(1)} points in a typical remaining week.</>}>
              <table className="table compact profile-lineup">
                <tbody>
                  {profile.lineup.map((p) => (
                    <tr key={p.id}><td>{p.name}</td><td className="muted">{p.positions.join("/")}</td><td className="num">{p.points.toFixed(1)}</td></tr>
                  ))}
                </tbody>
              </table>
            </Section>
          )}

          <Section title={`${team.data.name} roster`}
            sub={league.sport === "basketball"
              ? "Per-game projections. Value is the sum of category z-scores; G/wk is games per remaining week."
              : "Projected points in a typical remaining week (bye weeks count as zero)."}>
            <div className="table-wrap">
              <table className="table roster">
                <thead>
                  <tr>
                    <th>Player</th>
                    <th className="num">Value</th>
                    {columns.map((c) => <th className="num" key={c}>{c}</th>)}
                    <th aria-label="Actions" />
                  </tr>
                </thead>
                <tbody>
                  {team.data.players.map((p) => (
                    <tr key={p.id}>
                      <td><PlayerName player={p} link /></td>
                      <td className="num strong">{p.value.toFixed(1)}</td>
                      {columns.map((c) => <td className="num" key={c}>{stat(c, p.stats[c])}</td>)}
                      <td className="actions">
                        <button className="btn ghost small" onClick={() => onTrade(teamId, p.id)}>
                          {isMe ? "Trade away" : "Trade for"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Section>
        </div>
      )}
    </>
  );
}
