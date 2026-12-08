import { useState, type ReactNode } from "react";
import { api, type ConnectRequest, type Source, type Sport } from "../api";
import { useAsync } from "../hooks";
import { ErrorCard, Loading } from "./common";

interface Props {
  sources: Source[];
  onConnected: (key: string) => void;
  /** Asks to confirm, then disconnects. */
  onRemove: (key: string, label: string) => void;
  onCancel: () => void;
}

/** What each platform asks of you, said up front so the choice is easy. */
const PLATFORM_INFO: Record<string, { mono: string; blurb: string; effort: string }> = {
  sleeper: { mono: "S", blurb: "Find your leagues by username. No password, no login.", effort: "About 30 seconds" },
  espn: { mono: "E", blurb: "Paste your league's link. Private leagues import your ESPN login from your browser.", effort: "About 1 minute" },
  yahoo: { mono: "Y", blurb: "Paste your league's link, then log in to Yahoo once to allow read-only access.", effort: "About 2 minutes" },
};

const SPORT_NAME: Record<Sport, string> = { football: "Football", basketball: "Basketball" };
const SPORT_ICON: Record<Sport, string> = { football: "🏈", basketball: "🏀" };

const URL_EXAMPLE: Record<string, Partial<Record<Sport, string>>> = {
  sleeper: { football: "sleeper.com/leagues/1180234567890123456/matchup" },
  espn: {
    football: "fantasy.espn.com/football/league?leagueId=12345678",
    basketball: "fantasy.espn.com/basketball/league?leagueId=12345678",
  },
  yahoo: {
    football: "football.fantasysports.yahoo.com/f1/123456",
    basketball: "basketball.fantasysports.yahoo.com/nba/12345",
  },
};

/** Pull the league id out of a pasted league link, or take a bare id as is. */
export function extractLeagueId(text: string): string | null {
  const t = text.trim();
  if (!t) return null;
  const m = t.match(/leagueId=(\d+)/i) ?? t.match(/\/leagues?\/(\d+)/) ?? t.match(/\/(?:nba|nfl|f1)\/(\d+)/);
  if (m) return m[1];
  return /^[0-9A-Za-z.]+$/.test(t) ? t : null;
}

export function ConnectLeague({ sources, onConnected, onRemove, onCancel }: Props) {
  const options = useAsync(api.connectOptions, []);
  const [platform, setPlatform] = useState<string | null>(null);
  const [sport, setSport] = useState<Sport>("football");
  const [leagueText, setLeagueText] = useState("");
  const [label, setLabel] = useState("");
  const [username, setUsername] = useState("");
  const [espnPrivate, setEspnPrivate] = useState(true);
  const [s2, setS2] = useState("");
  const [swid, setSwid] = useState("");
  const [found, setFound] = useState<{ id: string; name: string; teams: number | null }[] | null>(null);
  const [typeId, setTypeId] = useState(false);
  const [imported, setImported] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const info = options.data?.platforms.find((p) => p.platform === platform);
  const leagueId = extractLeagueId(leagueText);

  const pickPlatform = (p: string) => {
    setPlatform(p);
    const sports = options.data?.platforms.find((x) => x.platform === p)?.sports ?? ["football"];
    if (!sports.includes(sport)) setSport(sports[0]);
    setFound(null);
    setTypeId(false);
    setLeagueText("");
    setLabel("");
    setError(null);
  };

  const lookUp = async () => {
    setBusy(true);
    setError(null);
    try {
      const leagues = await api.sleeperLeagues(username.trim());
      setFound(leagues);
      if (leagues.length === 1) {
        setLeagueText(leagues[0].id);
        setLabel(leagues[0].name);
      }
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  };

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!platform || !leagueId) return;
    setBusy(true);
    setError(null);
    const body: ConnectRequest = { platform, sport, league_id: leagueId, label };
    if (platform === "espn") Object.assign(body, espnPrivate ? { espn_s2: s2 || null, swid: swid || null } : { espn_s2: null, swid: null });
    if (platform === "sleeper") body.sleeper_username = username.trim() || null;
    try {
      const { key } = await api.connect(body);
      onConnected(key);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  const importCookies = async () => {
    setImporting(true);
    setImportError(null);
    setImported(null);
    try {
      const got = await api.espnBrowserCookies();
      setS2(got.espn_s2);
      setSwid(got.swid);
      setImported(got.browser);
    } catch (e) {
      setImportError(e instanceof Error ? e.message : String(e));
    } finally {
      setImporting(false);
    }
  };

  if (options.error) return <ErrorCard error={options.error} retry={options.reload} />;
  if (!options.data) return <Loading label="Loading…" />;

  const connected = sources.filter((s) => s.removable);
  const sports = info?.sports ?? [];
  const yahooBlocked = platform === "yahoo" && !info?.ready;
  const espnMissing = platform === "espn" && espnPrivate && (!s2.trim() || !swid.trim());
  const canSubmit = !!platform && !!leagueId && !busy && !yahooBlocked && !espnMissing;

  // Step numbers depend on which steps this platform shows.
  let n = 1;
  const next = () => ++n;

  return (
    <div className="connect-page">
      <div className="connect-hero">
        <div>
          <div className="kicker">Connect your league</div>
          <h1>Bring your league in to see your odds</h1>
          <p>
            Pick where your league lives and follow the steps. fantasygm only <strong>reads</strong> your league: it never
            changes your roster, makes moves or posts anything.
          </p>
        </div>
        <button className="btn on-dark" onClick={onCancel}>← Back</button>
      </div>

      <div className="connect-layout">
        <form className="card connect-card" onSubmit={submit}>
          <ol className="wizard">
            <Step n={1} title="Where is your league?" done={!!platform}>
              <div className="platform-grid" role="radiogroup" aria-label="Platform">
                {options.data.platforms.map((p) => {
                  const meta = PLATFORM_INFO[p.platform];
                  return (
                    <button type="button" key={p.platform} role="radio" aria-checked={platform === p.platform}
                      className={`platform-card ${platform === p.platform ? "on" : ""}`}
                      onClick={() => pickPlatform(p.platform)}>
                      <span className={`platform-mono ${p.platform}`} aria-hidden>{meta?.mono ?? p.name[0]}</span>
                      <span className="platform-name">{p.name}</span>
                      <span className="platform-sports">{p.sports.map((s) => SPORT_NAME[s]).join(" · ")}</span>
                      {meta && <span className="platform-blurb">{meta.blurb}</span>}
                      {meta && <span className="platform-effort">{meta.effort}</span>}
                      {!p.ready && <span className="badge warn">Needs setup</span>}
                    </button>
                  );
                })}
              </div>
            </Step>

            {platform && sports.length > 1 && (
              <Step n={next()} title="Which sport?" done>
                <div className="sport-toggle" role="radiogroup" aria-label="Sport">
                  {sports.map((s) => (
                    <button type="button" key={s} role="radio" aria-checked={sport === s}
                      className={sport === s ? "on" : ""} onClick={() => setSport(s)}>
                      <span aria-hidden>{SPORT_ICON[s]}</span> {SPORT_NAME[s]}
                    </button>
                  ))}
                </div>
              </Step>
            )}

            {platform === "yahoo" && yahooBlocked && (
              <Step n={next()} title="One-time setup: create a Yahoo developer app">
                <p className="muted">Yahoo only lets registered apps read fantasy leagues, so this app needs its own key first.</p>
                <ol className="howto">
                  <li>Go to <a href="https://developer.yahoo.com/apps/" target="_blank" rel="noreferrer">developer.yahoo.com/apps</a> and create an app.</li>
                  <li>Set <b>Redirect URI</b> to <code>oob</code> and tick <b>Fantasy Sports → Read</b>.</li>
                  <li>Copy the key and secret into <code>.env</code> in the project folder as <code>YAHOO_CONSUMER_KEY</code> and <code>YAHOO_CONSUMER_SECRET</code>.</li>
                  <li>Restart the app (<code>fantasygm serve</code>) and come back here.</li>
                </ol>
              </Step>
            )}

            {platform === "sleeper" && (
              <Step n={next()} title="Find your league" done={!!leagueId}>
                {!typeId ? (
                  <>
                    <div className="inline-form">
                      <label className="field grow">
                        <span>Your Sleeper username</span>
                        <input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="e.g. gridirongreg"
                          autoComplete="off" spellCheck={false}
                          onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); if (username.trim()) lookUp(); } }} />
                      </label>
                      <button type="button" className="btn primary" onClick={lookUp} disabled={!username.trim() || busy}>
                        {busy && !found ? "Looking…" : "Find my leagues"}
                      </button>
                    </div>
                    <p className="hint">Your username also tells the app which team is yours.</p>
                    {found && (found.length === 0 ? (
                      <p className="hint warn-text">No {options.data.football_season} NFL leagues found for “{username}”. Check the spelling, or enter the league id instead.</p>
                    ) : (
                      <div className="league-options" role="radiogroup" aria-label="Your Sleeper leagues">
                        {found.map((lg) => (
                          <button type="button" key={lg.id} role="radio" aria-checked={leagueId === lg.id}
                            className={`league-option ${leagueId === lg.id ? "on" : ""}`}
                            onClick={() => { setLeagueText(lg.id); setLabel(lg.name); }}>
                            <span className="league-option-name">{lg.name}</span>
                            <span className="muted small">{lg.teams ? `${lg.teams} teams` : ""}</span>
                          </button>
                        ))}
                      </div>
                    ))}
                    <button type="button" className="link-btn" onClick={() => setTypeId(true)}>I have the league link instead</button>
                  </>
                ) : (
                  <>
                    <LeagueField platform={platform} sport={sport} value={leagueText} onChange={setLeagueText} parsed={leagueId} />
                    <label className="field grow">
                      <span>Your Sleeper username (optional, picks out your team)</span>
                      <input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="off" spellCheck={false} />
                    </label>
                    <button type="button" className="link-btn" onClick={() => setTypeId(false)}>Search by username instead</button>
                  </>
                )}
              </Step>
            )}

            {(platform === "espn" || (platform === "yahoo" && !yahooBlocked)) && (
              <Step n={next()} title="Paste your league's link" done={!!leagueId}>
                <LeagueField platform={platform} sport={sport} value={leagueText} onChange={setLeagueText} parsed={leagueId} />
              </Step>
            )}

            {platform === "espn" && (
              <Step n={next()} title="Is your league private?" done={!espnMissing}>
                <div className="sport-toggle" role="radiogroup" aria-label="League privacy">
                  <button type="button" role="radio" aria-checked={espnPrivate} className={espnPrivate ? "on" : ""}
                    onClick={() => setEspnPrivate(true)}>Private <span className="muted small">(most leagues)</span></button>
                  <button type="button" role="radio" aria-checked={!espnPrivate} className={!espnPrivate ? "on" : ""}
                    onClick={() => setEspnPrivate(false)}>Public</button>
                </div>
                {espnPrivate ? (
                  <>
                    <p className="muted">
                      ESPN has no login for apps like this, so the app uses your ESPN login cookies (<code>espn_s2</code> and <code>SWID</code>)
                      instead. They also tell it which team is yours.
                    </p>
                    <div className="import-box">
                      <div className="import-text">
                        <strong>Import from your browser</strong>
                        <span>
                          Log in to <a href="https://www.espn.com/fantasy/" target="_blank" rel="noreferrer">espn.com</a> in
                          Chrome, Safari, Firefox, Edge, Brave or Arc first. On a Mac, click <b>Always Allow</b> if
                          macOS asks for Keychain access.
                        </span>
                      </div>
                      <button type="button" className="btn primary" onClick={importCookies} disabled={importing}>
                        {importing ? "Looking…" : imported ? "Import again" : "Import from browser"}
                      </button>
                    </div>
                    {imported && <p className="hint ok-text">✓ Found your ESPN login in {imported}. Both cookies are filled in below.</p>}
                    {importError && <p className="hint warn-text">{importError} You can also copy them by hand below.</p>}
                    <details className="manual" open={!!importError}>
                      <summary>Copy them by hand instead</summary>
                      <ol className="howto">
                        <li>Open <a href="https://www.espn.com/fantasy/" target="_blank" rel="noreferrer">espn.com</a> in Chrome, Edge, Firefox or Safari, logged in.</li>
                        <li>Open the developer tools: <kbd>⌥</kbd><kbd>⌘</kbd><kbd>I</kbd> on Mac, <kbd>F12</kbd> on Windows.</li>
                        <li>Go to <b>Application</b> (Chrome, Edge) or <b>Storage</b> (Firefox, Safari) → <b>Cookies</b> → <b>https://www.espn.com</b>.</li>
                        <li>Find <code>espn_s2</code> and <code>SWID</code> in the list and copy each <b>Value</b> into the boxes below.</li>
                      </ol>
                    </details>
                    <div className="field-row">
                      <label className="field grow">
                        <span>espn_s2</span>
                        <input value={s2} onChange={(e) => { setS2(e.target.value); setImported(null); }} autoComplete="off" spellCheck={false}
                          placeholder="A long string starting with AE…" />
                      </label>
                      <label className="field grow">
                        <span>SWID</span>
                        <input value={swid} onChange={(e) => { setSwid(e.target.value); setImported(null); }} autoComplete="off" spellCheck={false}
                          placeholder="{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}" />
                      </label>
                    </div>
                    <p className="hint">Saved only on this computer, in <code>.fantasygm/connections.json</code>.</p>
                  </>
                ) : (
                  <p className="hint">Public leagues can be read with just the link. If loading fails, switch to Private and add the cookies.</p>
                )}
              </Step>
            )}

            {platform && !yahooBlocked && (
              <Step n={next()} title="Connect">
                <label className="field grow">
                  <span>Name it (optional)</span>
                  <input value={label} onChange={(e) => setLabel(e.target.value)} placeholder="e.g. Work league" />
                </label>
                {platform === "yahoo" && (
                  <p className="hint">Next, if you haven't before, Yahoo asks you to log in and approve read-only access. You do this once.</p>
                )}
                {error != null && <ErrorCard error={error} />}
                <div className="connect-submit">
                  <button className="btn primary big" type="submit" disabled={!canSubmit}>
                    {busy ? "Connecting…" : `Connect ${info?.name ?? ""} league`}
                  </button>
                  {!leagueId && <span className="muted small">Finish the steps above first.</span>}
                  {leagueId && espnMissing && <span className="muted small">Add both cookies, or choose Public.</span>}
                </div>
              </Step>
            )}
          </ol>
          {platform === null && error != null && <ErrorCard error={error} />}
        </form>

        <aside className="connect-aside">
          <section className="card">
            <h2 className="aside-title">Your leagues</h2>
            {connected.length === 0 ? (
              <p className="muted small">None yet. Leagues you connect show up here and in the league menu at the top.</p>
            ) : (
              <ul className="connected">
                {connected.map((s) => (
                  <li key={s.key}>
                    <span className={`platform-mono small ${s.platform}`} aria-hidden>{PLATFORM_INFO[s.platform]?.mono ?? "?"}</span>
                    <span className="connected-name">
                      {s.label}
                      <span className="muted small">{titleCase(s.platform)} · {SPORT_NAME[s.sport]}</span>
                    </span>
                    <button className="btn small" onClick={() => onRemove(s.key, s.label)}>Remove</button>
                  </li>
                ))}
              </ul>
            )}
          </section>
          <section className="card">
            <h2 className="aside-title">Good to know</h2>
            <ul className="facts">
              <li><b>Read-only.</b> Nothing in your league is changed.</li>
              <li><b>Stays on this computer.</b> Logins and cookies are saved locally, never sent anywhere but the platform.</li>
              <li><b>Always current.</b> Rosters, scores and injuries reload from the platform automatically.</li>
            </ul>
          </section>
        </aside>
      </div>
    </div>
  );
}

function Step({ n, title, done, children }: { n: number; title: string; done?: boolean; children: ReactNode }) {
  return (
    <li className={`wizard-step ${done ? "done" : ""}`}>
      <span className="step-num" aria-hidden>{done ? "✓" : n}</span>
      <div className="step-body">
        <h3><span className="sr-only">Step {n}: </span>{title}</h3>
        {children}
      </div>
    </li>
  );
}

function LeagueField({ platform, sport, value, onChange, parsed }: {
  platform: string; sport: Sport; value: string; onChange: (v: string) => void; parsed: string | null;
}) {
  const example = URL_EXAMPLE[platform]?.[sport];
  return (
    <div className="league-field">
      <label className="field grow">
        <span>League link or id</span>
        <input value={value} onChange={(e) => onChange(e.target.value)} autoComplete="off" spellCheck={false}
          placeholder={example ? `https://${example}` : "the number in your league's URL"} />
      </label>
      {value.trim() === "" ? (
        <p className="hint">
          Open your league on {titleCase(platform)} and copy the address from your browser's address bar.
          {example && <> It looks like <code>{example}</code>.</>}
        </p>
      ) : parsed ? (
        <p className="hint ok-text">✓ League id <b>{parsed}</b></p>
      ) : (
        <p className="hint warn-text">Couldn't find a league id in that. Paste the full league link, or just the number from it.</p>
      )}
    </div>
  );
}

const titleCase = (s: string) => (s === "espn" ? "ESPN" : s.charAt(0).toUpperCase() + s.slice(1));
