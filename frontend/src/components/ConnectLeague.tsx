import { useState } from "react";
import { api, type ConnectRequest, type Source, type Sport } from "../api";
import { useAsync } from "../hooks";
import { ErrorCard, Loading, Section } from "./common";

interface Props {
  sources: Source[];
  onConnected: (key: string) => void;
  onRemoved: (key: string) => void;
  onCancel: () => void;
}

export function ConnectLeague({ sources, onConnected, onRemoved, onCancel }: Props) {
  const options = useAsync(api.connectOptions, []);
  const [platform, setPlatform] = useState("sleeper");
  const [sport, setSport] = useState<Sport>("football");
  const [leagueId, setLeagueId] = useState("");
  const [label, setLabel] = useState("");
  const [username, setUsername] = useState("");
  const [s2, setS2] = useState("");
  const [swid, setSwid] = useState("");
  const [found, setFound] = useState<{ id: string; name: string; teams: number | null }[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const info = options.data?.platforms.find((p) => p.platform === platform);
  const pickPlatform = (p: string) => {
    setPlatform(p);
    const sports = options.data?.platforms.find((x) => x.platform === p)?.sports ?? ["football"];
    if (!sports.includes(sport)) setSport(sports[0]);
    setFound(null);
    setError(null);
  };

  const lookUp = async () => {
    setBusy(true);
    setError(null);
    try {
      const leagues = await api.sleeperLeagues(username);
      setFound(leagues);
      if (leagues.length === 1) {
        setLeagueId(leagues[0].id);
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
    setBusy(true);
    setError(null);
    const body: ConnectRequest = { platform, sport, league_id: leagueId, label };
    if (platform === "espn") Object.assign(body, { espn_s2: s2 || null, swid: swid || null });
    if (platform === "sleeper") body.sleeper_username = username || null;
    try {
      const { key } = await api.connect(body);
      onConnected(key);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  const remove = async (key: string) => {
    setError(null);
    try {
      await api.disconnect(key);
      onRemoved(key);
    } catch (err) {
      setError(err);
    }
  };

  const connected = sources.filter((s) => s.removable);
  if (options.error) return <ErrorCard error={options.error} retry={options.reload} />;
  if (!options.data) return <Loading label="Loading…" />;
  return (
    <>
      <Section title="Connect a league"
        sub="The app reads your league from its platform each time it loads. Nothing is changed in your league."
        actions={<button className="btn" onClick={onCancel}>Back</button>}>
        <form className="connect" onSubmit={submit}>
          <div className="connect-row">
            <label className="field">
              <span>Platform</span>
              <select value={platform} onChange={(e) => pickPlatform(e.target.value)}>
                {options.data.platforms.map((p) => <option key={p.platform} value={p.platform}>{p.name}</option>)}
              </select>
            </label>
            <label className="field">
              <span>Sport</span>
              <select value={sport} onChange={(e) => setSport(e.target.value as Sport)}>
                {(info?.sports ?? []).map((s) => <option key={s} value={s}>{s === "football" ? "Football" : "Basketball"}</option>)}
              </select>
            </label>
          </div>

          {platform === "sleeper" && (
            <div className="connect-row">
              <label className="field grow">
                <span>Your Sleeper username</span>
                <input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="username"
                  autoComplete="off" />
                <small>Picks out your team, and finds your leagues. Sleeper leagues are public: no password needed.</small>
              </label>
              <button type="button" className="btn" onClick={lookUp} disabled={!username.trim() || busy}>Find my leagues</button>
            </div>
          )}
          {platform === "sleeper" && found && (
            found.length === 0 ? <div className="muted small">No {options.data.football_season} NFL leagues for {username}.</div> : (
              <div className="connect-found">
                {found.map((lg) => (
                  <label key={lg.id} className={`pick ${leagueId === lg.id ? "on" : ""}`}>
                    <input type="radio" name="sleeper-league" checked={leagueId === lg.id}
                      onChange={() => { setLeagueId(lg.id); setLabel(lg.name); }} />
                    {lg.name} <span className="muted small">{lg.teams ? `${lg.teams} teams` : ""}</span>
                  </label>
                ))}
              </div>
            )
          )}

          <div className="connect-row">
            <label className="field grow">
              <span>League id</span>
              <input value={leagueId} onChange={(e) => setLeagueId(e.target.value)} required autoComplete="off"
                placeholder={platform === "espn" ? "e.g. 12345678, or paste the league's URL" : "the number in your league's URL"} />
            </label>
            <label className="field grow">
              <span>Name (optional)</span>
              <input value={label} onChange={(e) => setLabel(e.target.value)} placeholder="what to call it here" />
            </label>
          </div>

          {platform === "espn" && (
            <div className="connect-espn">
              <p className="muted small">
                Private ESPN leagues (most are) need two cookies from your browser, which act as your ESPN login.
                On espn.com, logged in: open the developer tools, then Application (Chrome) or Storage (Firefox, Safari)
                → Cookies → espn.com, and copy <code>espn_s2</code> and <code>SWID</code>. SWID also tells the app which team is yours.
                Leave both empty for a public league.
              </p>
              <div className="connect-row">
                <label className="field grow">
                  <span>espn_s2</span>
                  <input value={s2} onChange={(e) => setS2(e.target.value)} autoComplete="off" spellCheck={false} />
                </label>
                <label className="field grow">
                  <span>SWID</span>
                  <input value={swid} onChange={(e) => setSwid(e.target.value)} autoComplete="off" spellCheck={false}
                    placeholder="{XXXXXXXX-XXXX-…}" />
                </label>
              </div>
              <p className="muted small">Saved on this computer only, in <code>.fantasygm/connections.json</code>.</p>
            </div>
          )}

          {platform === "yahoo" && (
            <p className="muted small">
              {info?.ready
                ? "After connecting, the app asks you to log in to Yahoo once, if it hasn't already."
                : "Yahoo needs a Yahoo developer app first: set YAHOO_CONSUMER_KEY and YAHOO_CONSUMER_SECRET in .env (see .env.example) and restart."}
            </p>
          )}

          {error != null && <ErrorCard error={error} />}
          <div>
            <button className="btn primary" type="submit" disabled={busy || !leagueId.trim() || (platform === "yahoo" && !info?.ready)}>
              {busy ? "Working…" : "Connect"}
            </button>
          </div>
        </form>
      </Section>

      {connected.length > 0 && (
        <Section title="Connected here">
          <ul className="connected">
            {connected.map((s) => (
              <li key={s.key}>
                <span>{s.label} <span className="muted small">{s.platform} {s.sport}</span></span>
                <button className="btn small" onClick={() => remove(s.key)}>Remove</button>
              </li>
            ))}
          </ul>
        </Section>
      )}
    </>
  );
}
