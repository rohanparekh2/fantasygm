import { useEffect, useMemo, useState } from "react";
import { ApiError, api, type League, type PlayerUpdate } from "./api";
import { useAsync, useUrlState, type Tab } from "./hooks";
import { ErrorCard, Loading } from "./components/common";
import { ConnectLeague } from "./components/ConnectLeague";
import { LoginPanel } from "./components/LoginPanel";
import { Standings } from "./components/Standings";
import { TeamView } from "./components/TeamView";
import { TradeBuilder } from "./components/TradeBuilder";
import { ThisWeek } from "./components/ThisWeek";
import { TradeFinder, type FinderState } from "./components/TradeFinder";
import { SeasonPlan, type PlanState } from "./components/SeasonPlan";
import { Waivers, type PickupsState } from "./components/Waivers";

const TABS: { id: Tab; label: string }[] = [
  { id: "standings", label: "Odds" },
  { id: "week", label: "This week" },
  { id: "plan", label: "Season plan" },
  { id: "team", label: "Rosters" },
  { id: "waivers", label: "Waivers" },
  { id: "trade", label: "Trade builder" },
  { id: "finder", label: "Trade finder" },
];

const CONNECT = "__connect__";

/** The season plan prices categories, so it needs a category league. */
const hasPlan = (l: League | null | undefined) => !!l && l.sport === "basketball" && l.scoring_type !== "h2h_points";

export default function App() {
  const [url, setUrl] = useUrlState();
  const sources = useAsync(api.sources, []);
  const leagueKey = url.league ?? sources.data?.[0]?.key ?? null;
  const [refreshing, setRefreshing] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const league = useAsync(() => api.league(leagueKey!, refreshing), [leagueKey], leagueKey !== null);
  const source = sources.data?.find((s) => s.key === leagueKey);

  useEffect(() => {
    if (!league.loading) setRefreshing(false);
  }, [league.loading]);

  // The server reloads platform leagues in the background (injury news, live scores).
  // Check now and then, and offer the new data rather than swapping numbers mid-read.
  const [newer, setNewer] = useState<League | null>(null);
  const shown = league.data;
  useEffect(() => {
    setNewer(null);
    if (!shown || shown.demo) return;
    const id = window.setInterval(() => {
      api.league(shown.key).then((l) => {
        if (l.loaded_at !== shown.loaded_at) setNewer(l);
      }, () => {});
    }, POLL_MS);
    return () => window.clearInterval(id);
  }, [shown]);

  // Finder results survive switching tabs; they belong to one league and team.
  const [finder, setFinder] = useState<FinderState | null>(null);
  const [pickups, setPickups] = useState<PickupsState | null>(null);
  const [plan, setPlan] = useState<PlanState | null>(null);

  const me = useMemo(() => pickMe(league.data, url.me), [league.data, url.me]);

  const selectLeague = (key: string) => {
    setFinder(null);
    setPickups(null);
    setPlan(null);
    setUrl({ league: key, team: null, me: null, partner: null, give: [], get: [], add: null, drop: null });
  };

  const selectMe = (id: string) => {
    if (leagueKey) localStorage.setItem(`fantasygm:me:${leagueKey}`, id);
    setFinder(null);
    setPickups(null);
    setPlan(null);
    setUrl({ me: id, partner: url.partner === id ? null : url.partner, give: [], get: [], add: null, drop: null });
  };

  const openTrade = (partner: string, give: string[], get: string[]) =>
    setUrl({ tab: "trade", partner, give, get });

  const loginNeeded = league.error instanceof ApiError && league.error.login;

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <a className="brand" href="/" aria-label="fantasygm home">
            <span className="brand-mark" aria-hidden>
              <svg viewBox="0 0 32 32" width="28" height="28">
                <rect width="32" height="32" rx="8" fill="var(--accent)" />
                <path d="M9 12h12l-3-3M23 20H11l3 3" stroke="white" strokeWidth="2.5" fill="none"
                  strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </span>
            <span className="brand-name">fantasygm</span>
          </a>

          <div className="pickers">
            <label className="picker">
              <span>League</span>
              <select value={connecting ? CONNECT : leagueKey ?? ""}
                onChange={(e) => (e.target.value === CONNECT ? setConnecting(true) : selectLeague(e.target.value))}
                disabled={!sources.data}>
                {sources.data?.map((s) => (
                  <option key={s.key} value={s.key}>{s.label}</option>
                ))}
                <option value={CONNECT}>+ Connect a league…</option>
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
            {TABS.filter((t) => t.id !== "plan" || hasPlan(league.data)).map((t) => (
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
        ) : connecting ? (
          <ConnectLeague sources={sources.data ?? []} onCancel={() => setConnecting(false)}
            onConnected={(key) => { setConnecting(false); sources.reload(); selectLeague(key); }}
            onRemoved={(key) => { sources.reload(); if (key === leagueKey) selectLeague(sources.data?.[0]?.key ?? ""); }} />
        ) : loginNeeded ? (
          <LoginPanel login={(league.error as ApiError).login!} onDone={league.reload} />
        ) : league.error ? (
          <>
            <ErrorCard error={league.error} retry={league.reload} />
            {source?.removable && (
              <div className="muted small">
                Wrong league id or cookies? <button className="btn small" onClick={() => setConnecting(true)}>Fix the connection</button>
              </div>
            )}
          </>
        ) : !league.data || !me || league.loading ? (
          <Loading
            label={source && !source.demo ? `Loading your league from ${titleCase(source.platform)}…` : "Loading league…"}
            hint={source && !source.demo && !source.loaded ? "The first load fetches every week's matchups and can take up to a minute." : undefined}
          />
        ) : (
          <>
            <LeagueBanner league={league.data} demo={source?.demo ?? false}
              onRefresh={() => { setRefreshing(true); league.reload(); }} />
            {newer && (
              <NewDataNotice since={league.data} newer={newer} me={me} onShow={league.reload} />
            )}
            <InjuryNews league={league.data} me={me} />
            <ScoringNotes notes={league.data.scoring_notes ?? []} />
            <div key={league.data.loaded_at ?? ""} className="view">
            {url.tab === "standings" && (
              <Standings league={league.data} me={me} onTeam={(id) => setUrl({ tab: "team", team: id })} />
            )}
            {url.tab === "week" && (
              <ThisWeek league={league.data} me={me}
                onSeasonImpact={(add, drop) => setUrl({ tab: "waivers", add, drop })} />
            )}
            {url.tab === "plan" && hasPlan(league.data) && (
              <SeasonPlan league={league.data} me={me} state={plan} setState={setPlan}
                onOpenTrade={openTrade} onOpenPickup={(add, drop) => setUrl({ tab: "waivers", add, drop })} />
            )}
            {url.tab === "plan" && !hasPlan(league.data) && (
              <div className="empty">The season plan is for category leagues.</div>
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
            </div>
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

const POLL_MS = 2 * 60 * 1000;
const NEWS_HOURS = 24;

/** Updates since the version on screen, mine first. */
function NewDataNotice({ since, newer, me, onShow }: { since: League; newer: League; me: string; onShow: () => void }) {
  const seen = new Set(since.updates.map(updateKey));
  const fresh = sortUpdates(newer.updates.filter((u) => !seen.has(updateKey(u))), me);
  return (
    <div className="notice" role="status">
      <div>
        <strong>New data from {titleCase(newer.platform)}</strong>
        {fresh.length > 0 ? (
          <ul className="update-list">
            {fresh.slice(0, 4).map((u) => <UpdateLine key={updateKey(u)} u={u} league={newer} me={me} />)}
            {fresh.length > 4 && <li className="muted">and {fresh.length - 4} more</li>}
          </ul>
        ) : (
          <span className="muted"> · scores and projections refreshed</span>
        )}
      </div>
      <button className="btn primary small" onClick={onShow}>Show updated odds</button>
    </div>
  );
}

/** Injury news from the last day, collapsed; players on my team first. */
function InjuryNews({ league, me }: { league: League; me: string }) {
  const cutoff = Date.now() - NEWS_HOURS * 3600 * 1000;
  const recent = sortUpdates(league.updates.filter((u) => Date.parse(u.at) >= cutoff), me);
  if (recent.length === 0) return null;
  const mine = recent.filter((u) => u.team_id === me).length;
  return (
    <details className="news">
      <summary>
        {recent.length} injury {recent.length === 1 ? "update" : "updates"} today
        {mine > 0 && <span className="badge warn">{mine} on your team</span>}
      </summary>
      <ul className="update-list">
        {recent.map((u) => <UpdateLine key={updateKey(u)} u={u} league={league} me={me} />)}
      </ul>
    </details>
  );
}

function ScoringNotes({ notes }: { notes: string[] }) {
  if (notes.length === 0) return null;
  return (
    <details className="news">
      <summary>
        Projections leave out {notes.length} of this league's scoring {notes.length === 1 ? "rule" : "rules"}
      </summary>
      <p className="muted small">
        Players who earn these points are a little underrated, and odds lean slightly toward teams without them.
      </p>
      <ul className="update-list">
        {notes.map((n) => <li key={n}>{n}</li>)}
      </ul>
    </details>
  );
}

function UpdateLine({ u, league, me }: { u: PlayerUpdate; league: League; me: string }) {
  const team = u.team_id === me ? "your team" : league.teams.find((t) => t.id === u.team_id)?.name ?? "free agent";
  const time = new Date(u.at).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  return (
    <li>
      <span className={u.team_id === me ? "strong" : undefined}>{u.name}</span>{" "}
      <span className="muted">({team})</span>: {u.kind === "team" ? "moved " : ""}{u.before} → <strong>{u.after}</strong>{" "}
      <span className="muted small">{time}</span>
    </li>
  );
}

const updateKey = (u: PlayerUpdate) => `${u.player_id}|${u.at}|${u.kind}`;
const sortUpdates = (list: PlayerUpdate[], me: string) =>
  [...list].sort((a, b) => Number(b.team_id === me) - Number(a.team_id === me) || Date.parse(b.at) - Date.parse(a.at));

function pickMe(league: League | null, fromUrl: string | null): string | null {
  if (!league) return null;
  const ids = new Set(league.teams.map((t) => t.id));
  const stored = localStorage.getItem(`fantasygm:me:${league.key}`);
  for (const id of [fromUrl, stored, league.my_team_id, league.teams[0]?.id]) {
    if (id && ids.has(id)) return id;
  }
  return null;
}

const addUnique = (list: string[], id: string) => (list.includes(id) ? list : [...list, id]);
const titleCase = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

