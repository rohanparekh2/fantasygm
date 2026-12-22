import { useCallback, useEffect, useMemo, useState, type Dispatch, type SetStateAction } from "react";
import { ApiError, api, type League, type LiveState, type Outlook, type PlayerUpdate, type TeamSummary } from "./api";
import { useAsync, useShared, useUrlState, type Tab, type UrlState } from "./hooks";
import { ErrorCard, Loading, TeamAvatar } from "./components/common";
import { pct, pts, record, tradeDeadline } from "./format";
import { PlayerContext } from "./playerContext";
import { ChatPanel, emptyChat, type ChatState } from "./components/ChatPanel";
import { PlayerDrawer } from "./components/PlayerDrawer";
import { useMatchup } from "./components/ThisWeek";
import { ConnectLeague } from "./components/ConnectLeague";
import { LoginPanel } from "./components/LoginPanel";
import { AccountSettings, SignIn } from "./components/Account";
import { Standings } from "./components/Standings";
import { LuckView } from "./components/Luck";
import { TeamView } from "./components/TeamView";
import { TradeBuilder } from "./components/TradeBuilder";
import { LineupView, PickupsView } from "./components/ThisWeek";
import { Home } from "./components/Home";
import { useGm, type Gm } from "./components/GmPanel";
import { TradeFinder, useFinderJob, type FinderState } from "./components/TradeFinder";
import { SeasonPlan, type PlanState } from "./components/SeasonPlan";
import { Waivers, type PickupsState } from "./components/Waivers";
import { GameDay, useLive, type LiveFeed } from "./components/GameDay";

/** The nav: one item per job. Items with several views get a switch at the top of the page. */
const NAV: { label: string; tabs: Tab[]; views?: [Tab, string][] }[] = [
  { label: "Today", tabs: ["home"] },
  { label: "Live", tabs: ["live"] },
  { label: "My team", tabs: ["lineup", "pickups", "waivers", "plan"],
    views: [["lineup", "Lineup"], ["pickups", "Pickups this week"], ["waivers", "Rest of season"], ["plan", "Season plan"]] },
  { label: "Trades", tabs: ["finder", "trade"], views: [["finder", "Suggested deals"], ["trade", "Build your own"]] },
  { label: "League", tabs: ["standings", "luck", "team"], views: [["standings", "Power rankings"], ["luck", "Luck & recap"], ["team", "Rosters"]] },
];

/** Game day (the Live tab) is for football leagues. */
const navFor = (l: League | null | undefined) => NAV.filter((n) => n.label !== "Live" || l?.sport === "football");

/** The season plan prices categories, so it needs a category league. */
const hasPlan = (l: League | null | undefined) => !!l && l.sport === "basketball" && l.scoring_type !== "h2h_points";

export default function App() {
  const [url, setUrl] = useUrlState();
  const account = useAsync(api.account, []);
  const user = account.data?.user ?? null;
  // Sign in / create an account / account settings, in place of the league.
  const [accountView, setAccountView] = useState<{ kind: "signin" | "signup" | "settings"; reason?: string } | null>(null);
  const sources = useAsync(api.sources, []);
  const leagueKey = url.league ?? sources.data?.[0]?.key ?? null;
  const [refreshing, setRefreshing] = useState(false);
  const [connecting, setConnecting] = useState(false);
  const away = connecting || accountView !== null;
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
  useFinderJob(finder, setFinder);
  const gm = useGm(league.data, me);
  const live = useLive(league.data, me);
  const onNow = !!(live.data?.supported && live.data.on_now);
  const gmSignIn = () => setAccountView({ kind: account.data?.signups === false ? "signin" : "signup",
    reason: "Make a free account to have your GM update your plan and watch your team." });

  // The player panel and the GM chat sit over every page.
  const [playerId, setPlayerId] = useState<string | null>(null);
  const [chatOpen, setChatOpen] = useState(false);
  const [chat, setChat] = useState<ChatState>(() => emptyChat("", ""));
  const [question, setQuestion] = useState<string | null>(null);
  useEffect(() => {
    if (leagueKey && me && (chat.league !== leagueKey || chat.me !== me)) setChat(emptyChat(leagueKey, me));
    setPlayerId(null);
  }, [leagueKey, me]); // eslint-disable-line react-hooks/exhaustive-deps
  const closeChat = useCallback(() => setChatOpen(false), []);
  const closePlayer = useCallback(() => setPlayerId(null), []);
  const ask = (q?: string) => {
    setPlayerId(null);
    setChatOpen(true);
    if (q) setQuestion(q);
  };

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

  /** Disconnect a league (and delete its saved login), then go connect one. */
  const removeLeague = async (key: string, label: string) => {
    const ok = window.confirm(
      `Remove “${label}”?\n\nThis disconnects it from fantasygm and deletes its saved login from your account. ` +
      "Nothing changes in your league, and you can connect it again right after.",
    );
    if (!ok) return;
    try {
      await api.disconnect(key);
    } catch (e) {
      window.alert(`Couldn't remove it: ${e instanceof Error ? e.message : String(e)}`);
      return;
    }
    const fallback = sources.data?.find((s) => s.key !== key)?.key;
    sources.reload();
    if (key === leagueKey && fallback) selectLeague(fallback);
    setConnecting(true);
  };

  /** Connecting a league needs an account, so its login is kept for that account alone. */
  const startConnect = () => {
    if (user) {
      setAccountView(null);
      setConnecting(true);
    } else {
      setAccountView({ kind: account.data?.signups === false ? "signin" : "signup",
        reason: "Make a free account to connect your league. Only you will see it, and its login is saved encrypted." });
    }
  };

  /** After signing in from a demo, go to the account's own league when it has one. */
  const signedIn = async () => {
    setAccountView(null);
    account.reload();
    const list = await api.sources().catch(() => null);
    sources.reload();
    const own = list?.find((s) => !s.demo);
    if (own && (!source || source.demo)) selectLeague(own.key);
    else league.reload();
  };

  /** Back to a demo league: after signing out, or leaving a sign-in the page asked for. */
  const toDemo = () => {
    const demo = sources.data?.find((s) => s.demo)?.key;
    if (demo && demo !== leagueKey) selectLeague(demo);
    else league.reload();
  };

  const signOut = async () => {
    await api.logout().catch(() => {});
    setConnecting(false);
    setAccountView(null);
    setChatOpen(false);
    account.reload();
    sources.reload();
    if (!source?.demo) toDemo();
  };

  const openTrade = (partner: string, give: string[], get: string[]) => {
    setPlayerId(null);
    setUrl({ tab: "trade", partner, give, get });
  };
  const openPickup = (add: string, drop: string | null) => {
    setPlayerId(null);
    setUrl({ tab: "waivers", add, drop });
  };

  const loginNeeded = league.error instanceof ApiError && league.error.login;
  const accountNeeded = league.error instanceof ApiError && league.error.account;

  const myTeam = league.data && me ? league.data.teams.find((t) => t.id === me) : undefined;
  const ownLeagues = sources.data?.filter((s) => !s.demo) ?? [];
  const demoLeagues = sources.data?.filter((s) => s.demo) ?? [];
  const showLeague = !away && league.data && me && myTeam && !league.loading;

  return (
    <PlayerContext.Provider value={showLeague ? setPlayerId : null}>
    <div className={`app ${chatOpen && showLeague ? "chat-open" : ""}`}>
      <header className="masthead">
        <div className="topbar">
          <div className="topbar-inner">
            <a className="brand" href="/" aria-label="fantasygm home">
              <span className="brand-mark" aria-hidden>
                <svg viewBox="0 0 32 32" width="28" height="28">
                  <rect width="32" height="32" rx="8" fill="var(--volt)" />
                  <path d="M9 12h12l-3-3M23 20H11l3 3" stroke="var(--chrome)" strokeWidth="2.8" fill="none"
                    strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </span>
              <span className="brand-name">fantasy<b>gm</b></span>
            </a>

            {!away && (
              <nav className="tabs" aria-label="Views">
                {navFor(league.data).map((n) => {
                  const active = n.tabs.includes(url.tab);
                  return (
                    <button key={n.label} className={`tab ${active ? "active" : ""}`}
                      aria-current={active ? "page" : undefined}
                      onClick={() => setUrl({ tab: n.tabs[0] })} disabled={!league.data}>
                      {n.label}
                      {n.label === "Today" && gm.unseen > 0 && <span className="tab-count" aria-label={`${gm.unseen} new alerts`}>{gm.unseen}</span>}
                      {n.label === "Live" && onNow && <span className="tab-live" aria-label="games on now" />}
                    </button>
                  );
                })}
              </nav>
            )}

            <div className="topbar-actions">
              {sources.data && sources.data.length > 0 && (
                <select className="switcher" aria-label="League" value={leagueKey ?? ""}
                  onChange={(e) => { setConnecting(false); setAccountView(null); selectLeague(e.target.value); }}>
                  {ownLeagues.length > 0 && (
                    <optgroup label="Your leagues">
                      {ownLeagues.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
                    </optgroup>
                  )}
                  {demoLeagues.length > 0 && (
                    <optgroup label="Demo leagues">
                      {demoLeagues.map((s) => <option key={s.key} value={s.key}>{s.label}</option>)}
                    </optgroup>
                  )}
                </select>
              )}
              {showLeague && (
                <select className="switcher team" aria-label="Viewing as" title="Viewing as" value={me!}
                  onChange={(e) => selectMe(e.target.value)}>
                  {league.data!.teams.map((t) => <option key={t.id} value={t.id}>{t.name}</option>)}
                </select>
              )}
              {showLeague && (
                <button className="btn ask-btn" onClick={() => (chatOpen ? setChatOpen(false) : ask())} aria-expanded={chatOpen}>
                  <svg width="16" height="16" viewBox="0 0 20 20" aria-hidden><path d="M4 5h12v8H9l-4 3v-3H4z" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" /></svg>
                  <span className="ask-label">Ask your GM</span>
                </button>
              )}
              {account.data && !user && accountView === null && (
                <button className="btn sign-in-btn" onClick={() => setAccountView({ kind: "signin" })}>Sign in</button>
              )}
              <Menu>
                {user && <div className="menu-label" role="presentation">Signed in as <b>{user.email}</b></div>}
                {showLeague && !source?.demo && (
                  <button onClick={() => { setRefreshing(true); league.reload(); }}>
                    <span aria-hidden>↻</span> Refresh rosters and stats
                  </button>
                )}
                <button onClick={startConnect}><span aria-hidden>+</span> Connect a league</button>
                {source?.removable && (
                  <button className="danger" onClick={() => removeLeague(source.key, source.label)}>
                    <span aria-hidden>×</span> Remove this league
                  </button>
                )}
                {user ? (
                  <>
                    <button onClick={() => { setConnecting(false); setAccountView({ kind: "settings" }); }}>
                      <span aria-hidden>⚙</span> Account
                    </button>
                    <button onClick={signOut}><span aria-hidden>⎋</span> Sign out</button>
                  </>
                ) : (
                  <button onClick={() => setAccountView({ kind: "signin" })}><span aria-hidden>→</span> Sign in</button>
                )}
              </Menu>
            </div>
          </div>
        </div>

        {showLeague && (
          <Scoreboard league={league.data!} team={myTeam!} demo={source?.demo ?? false} live={live.data} />
        )}
      </header>

      <main className={`content ${connecting ? "wide" : ""}`}>
        {sources.error ? (
          <ErrorCard error={sources.error} retry={sources.reload} />
        ) : accountView?.kind === "settings" && user ? (
          <AccountSettings email={user.email} onClose={() => setAccountView(null)}
            onDeleted={() => { setAccountView(null); account.reload(); sources.reload(); toDemo(); }} />
        ) : accountView && accountView.kind !== "settings" ? (
          <SignIn key={accountView.kind} reason={accountView.reason} signups={account.data?.signups ?? true}
            initial={accountView.kind} onDone={signedIn} onCancel={() => setAccountView(null)} />
        ) : accountNeeded ? (
          <SignIn reason="This league belongs to an account. Sign in to open it." signups={account.data?.signups ?? true}
            onDone={signedIn} onCancel={toDemo} />
        ) : connecting ? (
          <ConnectLeague sources={sources.data ?? []} onCancel={() => setConnecting(false)}
            onConnected={(key) => { setConnecting(false); sources.reload(); selectLeague(key); }}
            onRemove={(key, label) => removeLeague(key, label)} />
        ) : loginNeeded ? (
          <LoginPanel login={(league.error as ApiError).login!} onDone={league.reload} />
        ) : league.error ? (
          <>
            <ErrorCard error={league.error} retry={league.reload} />
            {source?.removable && (
              <div className="muted small">
                Wrong league id or cookies?{" "}
                <button className="btn small" onClick={() => removeLeague(source.key, source.label)}>Remove it and connect again</button>
              </div>
            )}
          </>
        ) : !showLeague ? (
          <Loading
            label={source && !source.demo ? `Loading your league from ${titleCase(source.platform)}…` : "Loading league…"}
            hint={source && !source.demo && !source.loaded ? "The first load fetches every week's matchups and can take up to a minute." : undefined}
          />
        ) : (
          <>
            {newer && (
              <NewDataNotice since={league.data!} newer={newer} me={me!} onShow={league.reload} />
            )}
            <SubNav tab={url.tab} go={(tab) => setUrl({ tab })} plan={hasPlan(league.data)} />
            <ViewSwitch league={league.data!} me={me!} url={url} setUrl={setUrl} openTrade={openTrade} onAsk={ask}
              finder={finder} setFinder={setFinder} pickups={pickups} setPickups={setPickups} plan={plan} setPlan={setPlan}
              gm={gm} signedIn={!!user} onSignIn={gmSignIn} live={live}>
              {source?.demo && <DemoBanner hasOwn={ownLeagues.length > 0} onConnect={startConnect} />}
              <InjuryNews league={league.data!} me={me!} />
              <ScoringNotes notes={league.data!.scoring_notes ?? []} />
            </ViewSwitch>
          </>
        )}
      </main>

      {showLeague && (
        <>
          <ChatPanel league={league.data!} me={me!} open={chatOpen} onClose={closeChat} chat={chat} setChat={setChat}
            question={question} onQuestionSent={() => setQuestion(null)}
            onOpenTrade={openTrade} onOpenPickup={openPickup}
            onOpenLineup={() => { setPlayerId(null); setUrl({ tab: "lineup" }); }}
            signedIn={!!user}
            onSignIn={() => {
              closeChat();
              setAccountView({ kind: account.data?.signups === false ? "signin" : "signup",
                reason: "Make a free account to ask your GM. Each account gets a few questions a day." });
            }} />
          {playerId && (
            <PlayerDrawer league={league.data!} me={me!} id={playerId} onClose={closePlayer}
              onTrade={openTrade} onPickup={(add) => openPickup(add, null)} onAsk={ask} />
          )}
        </>
      )}

      {!away && (
        <nav className="bottom-tabs" aria-label="Views">
          {navFor(league.data).map((n) => {
            const active = n.tabs.includes(url.tab);
            return (
              <button key={n.label} className={active ? "active" : ""} aria-current={active ? "page" : undefined}
                onClick={() => setUrl({ tab: n.tabs[0] })} disabled={!league.data}>
                <NavIcon name={n.label} />
                <span>{n.label}</span>
                {n.label === "Today" && gm.unseen > 0 && <span className="tab-count" aria-label={`${gm.unseen} new alerts`}>{gm.unseen}</span>}
                {n.label === "Live" && onNow && <span className="tab-live" aria-label="games on now" />}
              </button>
            );
          })}
        </nav>
      )}

      <footer className="footer">
        <div className="footer-inner">
          <span className="brand-name small">fantasy<b>gm</b></span>
          <span>
            Every trade is judged by simulating the rest of the season and the playoffs thousands of times, with and
            without it, using the same random draws for every player.
          </span>
        </div>
      </footer>
    </div>
    </PlayerContext.Provider>
  );
}

interface ViewProps {
  league: League;
  me: string;
  url: UrlState;
  setUrl: (patch: Partial<UrlState>) => void;
  openTrade: (partner: string, give: string[], get: string[]) => void;
  finder: FinderState | null;
  setFinder: Dispatch<SetStateAction<FinderState | null>>;
  onAsk: (question?: string) => void;
  pickups: PickupsState | null;
  setPickups: (s: PickupsState | null) => void;
  plan: PlanState | null;
  setPlan: (s: PlanState | null) => void;
  gm: Gm;
  live: LiveFeed;
  signedIn: boolean;
  onSignIn: () => void;
  /** Home's extras: the demo banner, injury news, scoring notes. */
  children?: React.ReactNode;
}

/** The switch between a nav item's views (Lineup / Pickups this week / Rest of season, and so on). */
function SubNav({ tab, go, plan }: { tab: Tab; go: (tab: Tab) => void; plan: boolean }) {
  const item = NAV.find((n) => n.tabs.includes(tab));
  if (!item?.views) return null;
  return (
    <div className="subnav segmented big" role="tablist" aria-label={item.label}>
      {item.views.filter(([id]) => id !== "plan" || plan).map(([id, label]) => (
        <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? "on" : ""} onClick={() => go(id)}>
          {label}
        </button>
      ))}
    </div>
  );
}

function ViewSwitch({ league, me, url, setUrl, openTrade, onAsk, finder, setFinder, pickups, setPickups, plan, setPlan, gm, live, signedIn, onSignIn, children }: ViewProps) {
  return (
    <div key={league.loaded_at ?? ""} className="view">
      {url.tab === "home" && (
        <Home league={league} me={me} finder={finder} setFinder={setFinder} go={(tab) => setUrl({ tab })}
          openTrade={openTrade} onAsk={onAsk} gm={gm} signedIn={signedIn} onSignIn={onSignIn}>
          {children}
        </Home>
      )}
      {url.tab === "live" && <GameDay feed={live} />}
      {url.tab === "lineup" && <LineupView league={league} me={me} />}
      {url.tab === "pickups" && (
        <PickupsView league={league} me={me} onSeasonImpact={(add, drop) => setUrl({ tab: "waivers", add, drop })} />
      )}
      {url.tab === "standings" && (
        <Standings league={league} me={me} onTeam={(id) => setUrl({ tab: "team", team: id })} />
      )}
      {url.tab === "plan" && hasPlan(league) && (
        <SeasonPlan league={league} me={me} state={plan} setState={setPlan}
          onOpenTrade={openTrade} onOpenPickup={(add, drop) => setUrl({ tab: "waivers", add, drop })} />
      )}
      {url.tab === "plan" && !hasPlan(league) && (
        <div className="empty">The season plan is for category leagues.</div>
      )}
      {url.tab === "waivers" && (
        <Waivers league={league} me={me} add={url.add} drop={url.drop} onChange={(patch) => setUrl(patch)}
          state={pickups} setState={setPickups} />
      )}
      {url.tab === "luck" && <LuckView league={league} me={me} />}
      {url.tab === "team" && (
        <TeamView league={league} me={me} teamId={url.team ?? me}
          onTeam={(id) => setUrl({ team: id })}
          onTrade={(teamId, playerId) => {
            if (teamId === me) openTrade(url.partner ?? "", addUnique(url.give, playerId), url.get);
            else if (teamId === url.partner) openTrade(teamId, url.give, addUnique(url.get, playerId));
            else openTrade(teamId, url.give, [playerId]);
          }} />
      )}
      {(url.tab === "trade" || url.tab === "finder") && league.trades_closed && (
        <div className="notice warn" role="status">
          <div><strong>Trades are closed.</strong> {tradeDeadline(league)} You can still try deals here, but you can't make them this season.</div>
        </div>
      )}
      {url.tab === "trade" && (
        <TradeBuilder league={league} me={me} partner={url.partner || null} give={url.give} get={url.get}
          onChange={(patch) => setUrl(patch)} />
      )}
      {url.tab === "finder" && (
        <TradeFinder league={league} me={me} state={finder} setState={setFinder}
          onOpen={(r) => openTrade(r.partner, r.give.map((p) => p.id), r.get.map((p) => p.id))} />
      )}
    </div>
  );
}

/** My team at a glance, under the top bar: who, where they stand, and the numbers that matter. */
function Scoreboard({ league, team, demo, live }: { league: League; team: TeamSummary; demo: boolean; live: LiveState | null }) {
  const playoffs = league.current_week > league.regular_season_weeks;
  const format = league.sport === "basketball"
    ? league.scoring_type === "h2h_points" ? "H2H points" : `${league.categories.length}-cat`
    : "H2H points";
  const outlook = useShared(`${league.key}|${league.loaded_at ?? ""}|outlook`, () => api.outlook(league.key));
  const matchup = useMatchup(league, team.id);
  const rows = outlook.data ? [...outlook.data.teams].sort((a, b) => b.title_odds - a.title_odds) : [];
  const mine = rows.find((r) => r.team_id === team.id);
  const rank = mine ? rows.indexOf(mine) + 1 : null;
  const m = matchup.data?.matchup;
  // Football on game day: the live chance (lineups as set, points from games still going) over the week's simulation.
  const now = live?.supported && live.win !== null && live.status !== "final" ? live : null;
  const win = now ? now.win! : m?.win;
  return (
    <div className="scoreboard">
      <div className="sb-inner">
        <div className="sb-team">
          <TeamAvatar id={team.id} name={team.name} size={48} />
          <div className="sb-text">
            <div className="sb-eyebrow">
              <span className="sport-chip">{league.sport === "basketball" ? "NBA" : "NFL"}</span>
              <span className="sb-league">{league.name}</span>
              {demo && <span className="demo-chip">Demo</span>}
            </div>
            <h1>{team.name}</h1>
            <div className="sb-sub">
              <b>{record(team.record)}</b>
              {rank && <> · <b>{ordinal(rank)}</b> of {rows.length}</>}
              {" · "}{playoffs ? <b className="volt-text">Playoffs</b> : <>Week <b>{league.current_week}</b> of {league.regular_season_weeks}</>}
              <span className="sb-format"> · {league.teams.length} teams, top {league.playoff_teams} make it · {format}</span>
            </div>
          </div>
        </div>
        <div className="sb-stats">
          <div className="sb-stat hot">
            <span className="sb-label">Title odds</span>
            <b className="sb-value">{mine ? pct(mine.title_odds) : "…"}</b>
            {outlook.data && <Trend outlook={outlook.data} team={team.id} />}
          </div>
          <div className="sb-stat">
            <span className="sb-label">Playoffs</span>
            <b className="sb-value">{mine ? pct(mine.playoff_odds, 0) : "…"}</b>
          </div>
          <div className="sb-stat">
            <span className="sb-label">
              {m ? (m.kind === "playoff" ? m.round_name ?? "Playoffs" : "This week") : "This week"}
              {(now ? now.on_now : m?.in_progress) && <> <span className="live-dot">Live</span></>}
            </span>
            <b className="sb-value">{m && win != null ? pct(win, 0) : matchup.data ? <small>{playoffs ? "Bye" : "No game"}</small> : "…"}</b>
            {m && <span className="sb-note">to {m.kind === "playoff" ? "advance" : "win"} vs {m.opponent_name}</span>}
          </div>
          <div className="sb-stat">
            <span className="sb-label">Projected</span>
            <b className="sb-value">{mine ? mine.expected_wins.toFixed(1) : "…"}</b>
            <span className="sb-note">{league.wins_label}</span>
          </div>
        </div>
      </div>
    </div>
  );
}

/** The ⋯ menu: things done now and then (refresh, connect, remove). Closes on a choice, Escape or a click outside. */
function Menu({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent ? e.key === "Escape" : !(e.target as Element).closest?.(".menu")) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", close);
    return () => { document.removeEventListener("mousedown", close); document.removeEventListener("keydown", close); };
  }, [open]);
  return (
    <div className="menu">
      <button className="btn icon-btn" aria-label="More" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen(!open)}>
        <svg width="18" height="18" viewBox="0 0 20 20" aria-hidden><circle cx="4" cy="10" r="1.8" fill="currentColor" /><circle cx="10" cy="10" r="1.8" fill="currentColor" /><circle cx="16" cy="10" r="1.8" fill="currentColor" /></svg>
      </button>
      {open && <div className="menu-pop" role="menu" onClick={() => setOpen(false)}>{children}</div>}
    </div>
  );
}

function NavIcon({ name }: { name: string }) {
  const paths: Record<string, string> = {
    "Today": "M11 2 4 12h6l-1 6 7-10h-6z",
    "Live": "M2 10h3l2-5 3 10 2-7 1.5 2H18",
    "My team": "M7 3 3 6l2 3 2-1v9h6V8l2 1 2-3-4-3c0 1.5-1.3 2.5-3 2.5S7 4.5 7 3z",
    "Trades": "M4 7h11l-3-3M16 13H5l3 3",
    "League": "M6 3h8v3a4 4 0 0 1-8 0zM6 5H3a3 3 0 0 0 3 3M14 5h3a3 3 0 0 1-3 3M10 10v4M7 17h6M8 14h4",
  };
  return (
    <svg width="22" height="22" viewBox="0 0 20 20" aria-hidden>
      <path d={paths[name]} fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

/** The team's title odds over the days they've been recorded, with the change over the last week. */
function Trend({ outlook, team }: { outlook: Outlook; team: string }) {
  const points = outlook.history.filter((h) => h.title[team] != null);
  if (points.length < 2) return null;
  const ys = points.map((h) => h.title[team]);
  const lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
  const w = 96, h = 28;
  const line = ys.map((y, i) => `${(i / (ys.length - 1)) * w},${h - 3 - ((y - lo) / span) * (h - 6)}`).join(" ");
  const weekAgo = new Date(Date.now() - 7 * 86400000).toISOString().slice(0, 10);
  const base = [...points].reverse().find((p) => p.date <= weekAgo) ?? points[0];
  const change = ys[ys.length - 1] - base.title[team];
  const since = new Date(`${base.date}T12:00:00`).toLocaleDateString(undefined, { month: "short", day: "numeric" });
  return (
    <span className="trend">
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Title odds since ${points[0].date}`}>
        <polyline points={line} fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
      </svg>
      {Math.abs(change) >= 0.001 && (
        <span className={change > 0 ? "trend-up" : "trend-down"}>
          <span aria-hidden>{change > 0 ? "▲" : "▼"}</span> {pts(change).replace(/^[+-]/, "")} since {since}
        </span>
      )}
    </span>
  );
}

function ordinal(n: number) {
  const s = ["th", "st", "nd", "rd"];
  const v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

function DemoBanner({ hasOwn, onConnect }: { hasOwn: boolean; onConnect: () => void }) {
  return (
    <div className="demo-banner">
      <div className="demo-banner-text">
        <strong>{hasOwn ? "You're looking at a demo league." : "This is a demo league with made-up teams."}</strong>
        <span>
          {hasOwn
            ? "Switch to one of your leagues in the League menu, or connect another."
            : "Connect your Sleeper, ESPN or Yahoo league to see your own odds, trades and pickups. It takes about a minute."}
        </span>
      </div>
      <button className="btn primary" onClick={onConnect}>Connect your league →</button>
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
        Projections leave out {notes.length} of this league's scoring rules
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

