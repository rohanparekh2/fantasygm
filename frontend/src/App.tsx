import { useEffect, useMemo, useState } from "react";
import { ApiError, api, type League } from "./api";
import { useAsync, useUrlState, type Tab } from "./hooks";
import { ErrorCard, Loading } from "./components/common";
import { LoginPanel } from "./components/LoginPanel";
import { Standings } from "./components/Standings";
import { TeamView } from "./components/TeamView";
import { TradeBuilder } from "./components/TradeBuilder";
import { ThisWeek } from "./components/ThisWeek";
import { TradeFinder, type FinderState } from "./components/TradeFinder";
import { Waivers, type PickupsState } from "./components/Waivers";

const TABS: { id: Tab; label: string }[] = [
  { id: "standings", label: "Odds" },
  { id: "week", label: "This week" },
  { id: "team", label: "Rosters" },
  { id: "waivers", label: "Waivers" },
  { id: "trade", label: "Trade builder" },
  { id: "finder", label: "Trade finder" },
];

export default function App() {
  const [url, setUrl] = useUrlState();
  const sources = useAsync(api.sources, []);
  const leagueKey = url.league ?? sources.data?.[0]?.key ?? null;
  const [refreshing, setRefreshing] = useState(false);
  const league = useAsync(() => api.league(leagueKey!, refreshing), [leagueKey], leagueKey !== null);
  const source = sources.data?.find((s) => s.key === leagueKey);

  useEffect(() => {
    if (!league.loading) setRefreshing(false);
  }, [league.loading]);

  // Finder results survive switching tabs; they belong to one league and team.
  const [finder, setFinder] = useState<FinderState | null>(null);
  const [pickups, setPickups] = useState<PickupsState | null>(null);

  const me = useMemo(() => pickMe(league.data, url.me), [league.data, url.me]);

  const selectLeague = (key: string) => {
    setFinder(null);
    setPickups(null);
    setUrl({ league: key, team: null, me: null, partner: null, give: [], get: [], add: null, drop: null });
  };

  const selectMe = (id: string) => {
    if (leagueKey) localStorage.setItem(`tradesim:me:${leagueKey}`, id);
    setFinder(null);
    setPickups(null);
    setUrl({ me: id, partner: url.partner === id ? null : url.partner, give: [], get: [], add: null, drop: null });
  };

  const openTrade = (partner: string, give: string[], get: string[]) =>
    setUrl({ tab: "trade", partner, give, get });

  const loginNeeded = league.error instanceof ApiError && league.error.login;

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="/" aria-label="tradesim home">
            <span className="brand-mark" aria-hidden>
              <svg viewBox="0 0 32 32" width="28" height="28">
                <rect width="32" height="32" rx="8" fill="var(--accent)" />
                <path d="M9 12h12l-3-3M23 20H11l3 3" stroke="white" strokeWidth="2.5" fill="none"
                  strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </span>
            <span className="brand-name">tradesim</span>
          </a>

          <div className="pickers">
            <label className="picker">
              <span>League</span>
              <select value={leagueKey ?? ""} onChange={(e) => selectLeague(e.target.value)}
                disabled={!sources.data}>
                {sources.data?.map((s) => (
                  <option key={s.key} value={s.key}>{s.label}</option>
                ))}
              </select>
            </label>
            {league.data && me && (
              <label className="picker">
                <span>Your team</span>
                <select value={me} onChange={(e) => selectMe(e.target.value)}>
                  {league.data.teams.map((t) => (
                    <option key={t.id} value={t.id}>{t.name}</option>
                  ))}
                </select>
              </label>
            )}
          </div>
        </div>

        <nav className="tabs" aria-label="Views">
          <div className="tabs-inner">
            {TABS.map((t) => (
              <button key={t.id} className={`tab ${url.tab === t.id ? "active" : ""}`}
                aria-current={url.tab === t.id ? "page" : undefined}
                onClick={() => setUrl({ tab: t.id })} disabled={!league.data}>
                {t.label}
              </button>
            ))}
          </div>
        </nav>
      </header>

      <main className="content">
        {sources.error ? (
          <ErrorCard error={sources.error} retry={sources.reload} />
        ) : loginNeeded ? (
          <LoginPanel login={(league.error as ApiError).login!} onDone={league.reload} />
        ) : league.error ? (
          <ErrorCard error={league.error} retry={league.reload} />
        ) : !league.data || !me || league.loading ? (
          <Loading
            label={source && !source.demo ? `Loading your league from ${titleCase(source.platform)}…` : "Loading league…"}
            hint={source && !source.demo && !source.loaded ? "The first load fetches every week's matchups and can take up to a minute." : undefined}
          />
        ) : (
          <>
            <LeagueBanner league={league.data} demo={source?.demo ?? false}
              onRefresh={() => { setRefreshing(true); league.reload(); }} />
            {url.tab === "standings" && (
              <Standings league={league.data} me={me} onTeam={(id) => setUrl({ tab: "team", team: id })} />
            )}
            {url.tab === "week" && (
              <ThisWeek league={league.data} me={me}
                onSeasonImpact={(add, drop) => setUrl({ tab: "waivers", add, drop })} />
            )}
            {url.tab === "waivers" && (
              <Waivers league={league.data} me={me} add={url.add} drop={url.drop} onChange={(patch) => setUrl(patch)}
                state={pickups} setState={setPickups} />
            )}
            {url.tab === "team" && (
              <TeamView league={league.data} me={me} teamId={url.team ?? me}
                onTeam={(id) => setUrl({ team: id })}
                onTrade={(teamId, playerId) => {
                  if (teamId === me) openTrade(url.partner ?? "", addUnique(url.give, playerId), url.get);
                  else if (teamId === url.partner) openTrade(teamId, url.give, addUnique(url.get, playerId));
                  else openTrade(teamId, url.give, [playerId]);
                }} />
            )}
            {url.tab === "trade" && (
              <TradeBuilder league={league.data} me={me} partner={url.partner || null} give={url.give} get={url.get}
                onChange={(patch) => setUrl(patch)} />
            )}
            {url.tab === "finder" && (
              <TradeFinder league={league.data} me={me} state={finder} setState={setFinder}
                onOpen={(r) => openTrade(r.partner, r.give.map((p) => p.id), r.get.map((p) => p.id))} />
            )}
          </>
        )}
      </main>

      <footer className="footer">
        Trades are judged by simulating the rest of the season and the playoffs thousands of times, with and without
        the trade, using the same random draws for every player.
      </footer>
    </div>
  );
}

function LeagueBanner({ league, demo, onRefresh }: { league: League; demo: boolean; onRefresh: () => void }) {
  const playoffs = league.current_week > league.regular_season_weeks;
  return (
    <div className="league-banner">
      <div>
        <h1>{league.name}</h1>
        <p className="muted">
          {league.sport === "basketball" ? `${league.categories.length}-category head-to-head` : "Head-to-head points"} ·{" "}
          {playoffs ? "Playoffs" : `Week ${league.current_week} of ${league.regular_season_weeks}`} ·{" "}
          {league.teams.length} teams, top {league.playoff_teams} make the playoffs
        </p>
      </div>
      <div className="banner-actions">
        {demo ? (
          <span className="pill" title="A sample league so you can try everything without logging in">Demo league</span>
        ) : (
          <button className="btn ghost small" onClick={onRefresh} title="Fetch the latest rosters and stats">
            Refresh data
          </button>
        )}
      </div>
    </div>
  );
}

function pickMe(league: League | null, fromUrl: string | null): string | null {
  if (!league) return null;
  const ids = new Set(league.teams.map((t) => t.id));
  const stored = localStorage.getItem(`tradesim:me:${league.key}`);
  for (const id of [fromUrl, stored, league.my_team_id, league.teams[0]?.id]) {
    if (id && ids.has(id)) return id;
  }
  return null;
}

const addUnique = (list: string[], id: string) => (list.includes(id) ? list : [...list, id]);
const titleCase = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

