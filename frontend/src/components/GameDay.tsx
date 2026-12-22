import { useEffect, useRef, useState } from "react";
import { api, type League, type LiveSpot, type LiveState } from "../api";
import { pct, pts } from "../format";
import { ErrorCard, Loading, PlayerName, Section } from "./common";

type Live = Extract<LiveState, { supported: true }>;

export interface LiveFeed {
  data: LiveState | null;
  error: unknown;
  reload: () => void;
}

/** Game day's live scores for the team, asked for again as often as the server says (every minute while
 * games are on) and only while the page is visible. Lives in the app, so the nav can show a live dot. */
export function useLive(league: League | null, me: string | null): LiveFeed {
  const [state, setState] = useState<{ key: string; data: LiveState | null; error: unknown }>({ key: "", data: null, error: null });
  const [nonce, setNonce] = useState(0);
  const football = league?.sport === "football";
  const key = league && me && football ? `${league.key}|${me}` : "";
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => {
    if (!key || !league || !me) return;
    let live = true;
    const load = () => {
      window.clearTimeout(timer.current);
      if (document.visibilityState === "hidden") return; // picked up again when the page shows
      api.live(league.key, me).then(
        (data) => {
          if (!live) return;
          setState({ key, data, error: null });
          const every = data.supported ? data.refresh_seconds : 0;
          if (every) timer.current = window.setTimeout(load, every * 1000);
        },
        (error) => {
          if (!live) return;
          setState((s) => ({ key, data: s.key === key ? s.data : null, error }));
          timer.current = window.setTimeout(load, 2 * 60 * 1000);
        },
      );
    };
    load();
    const onShow = () => document.visibilityState === "visible" && load();
    document.addEventListener("visibilitychange", onShow);
    return () => {
      live = false;
      window.clearTimeout(timer.current);
      document.removeEventListener("visibilitychange", onShow);
    };
  }, [key, nonce]); // eslint-disable-line react-hooks/exhaustive-deps

  const mine = state.key === key;
  return { data: mine ? state.data : null, error: mine ? state.error : null, reload: () => setNonce((n) => n + 1) };
}

/** Game day: the score, the chance to win as it moves, who decides it, and lineup changes still possible. */
export function GameDay({ feed }: { feed: LiveFeed }) {
  const d = feed.data;
  if (feed.error && !d) return <ErrorCard error={feed.error} retry={feed.reload} />;
  if (!d) return <Loading label="Reading live scores…" />;
  if (!d.supported) return <div className="empty">{d.reason}</div>;
  const platform = PLATFORMS[d.platform] ?? "your platform";
  return (
    <>
      <LiveHero d={d} />
      {d.error && (
        <div className="notice warn" role="status">
          <div><strong>Live scores are behind.</strong> {platform} didn't answer the last time we asked, so this is the last copy we got.</div>
        </div>
      )}
      {d.fixes.length > 0 && <Fixes d={d} platform={platform} />}
      {d.win !== null && d.line.length > 1 && (
        <Section title="How it's gone" sub={`Your chance to ${winVerb(d)} after each change in the score.`}>
          <WinLine line={d.line} />
        </Section>
      )}
      {d.swing.length > 0 && d.status !== "final" && (
        <Section title="Who decides it"
          sub="The players still to play whose games move your chance most: how it looks if the rest of their game goes well, and if it doesn't.">
          <ul className="swing-list">
            {d.swing.map((s) => <SwingRow key={s.player.id} s={s} />)}
          </ul>
        </Section>
      )}
      <Section title={d.theirs ? "Matchup" : "Your team"}
        sub={d.lineups_as_set
          ? `Lineups as set on ${platform}. Points so far, with the projection still to come underneath.`
          : "The platform didn't send lineups, so each side's best lineup by projection is shown."}>
        <LiveLineups d={d} />
      </Section>
      <p className="muted small live-foot">
        {d.updated_at ? <>Scores updated {ago(d.updated_at)}. </> : null}
        Each look simulates the rest of every game {d.n_sims.toLocaleString()} times with the same random draws, so the
        chance only moves when something happens on the field. A player's rest-of-game is his projection times the share
        of his game left. You can't change your lineup from here: make changes on {platform}.
      </p>
    </>
  );
}

function LiveHero({ d }: { d: Live }) {
  const head = d.kind === "playoff" ? "Playoffs" : d.kind === "consolation" ? "Consolation" : `Week ${d.week}`;
  const status = d.status === "final" ? "Final"
    : d.on_now ? null
    : d.next_kickoff ? `Next kickoff ${clock(d.next_kickoff)}` : d.status === "pre" ? "Not started" : "Between games";
  const m = d.mine, t = d.theirs;
  return (
    <div className="hero live-hero">
      <div className="live-score">
        <ScoreSide name={m.name} side={m} mine />
        <div className="live-mid">
          <div className="eyebrow">{head}{t ? ` vs ${d.opponent_name}` : ""}</div>
          {d.on_now ? <span className="live-dot">Live</span> : <span className="live-status">{status}</span>}
          {d.win !== null ? (
            <>
              <div className={`hero-figure ${d.status === "final" ? (d.win > 0.5 ? "won" : d.win < 0.5 ? "lost" : "") : ""}`}>
                {d.status === "final" ? (d.win > 0.5 ? "W" : d.win < 0.5 ? "L" : "T") : pct(d.win, 0)}
              </div>
              <div className="muted small">{d.status === "final" ? "final" : `chance to ${winVerb(d)}`}</div>
            </>
          ) : (
            <div className="muted small">No game this week: your points don't count.</div>
          )}
        </div>
        {t ? <ScoreSide name={t.name} side={t} /> : <div />}
      </div>
    </div>
  );
}

function ScoreSide({ name, side, mine = false }: { name: string; side: Live["mine"]; mine?: boolean }) {
  return (
    <div className={`live-side ${mine ? "mine" : "right"}`}>
      <div className="h2h-team">{name}</div>
      <div className="live-points">{side.points.toFixed(1)}</div>
      <div className="muted small">
        proj {side.projected.toFixed(1)} <span className="live-range">({side.low.toFixed(0)}–{side.high.toFixed(0)})</span>
      </div>
      <div className="muted small">
        {side.playing > 0 && <>{side.playing} playing · </>}{side.to_play} to play
      </div>
    </div>
  );
}

function Fixes({ d, platform }: { d: Live; platform: string }) {
  return (
    <div className="notice warn live-fixes" role="alert">
      <div>
        <strong>{d.fixes.length === 1 ? "A lineup change you can still make" : `${d.fixes.length} lineup changes you can still make`}</strong>
        <ul className="update-list">
          {d.fixes.map((f) => (
            <li key={`${f.start.id}-${f.sit?.id ?? f.slot}`}>
              <b>Start {f.start.name}</b>{f.sit ? <> over {f.sit.name}</> : <> at {f.slot}</>}
              {f.deadline && <> before <b>{clock(f.deadline)}</b></>}: {f.reason}{" "}
              <span className="live-gain">{pts(f.win_change)} to win</span>
            </li>
          ))}
        </ul>
        <span className="small">Make the change on {platform}: each player locks when his game kicks off.</span>
      </div>
    </div>
  );
}

function SwingRow({ s }: { s: LiveSpot & { mine: boolean } }) {
  const good = s.good ?? 0, bad = s.bad ?? 0;
  return (
    <li className="swing-row">
      <div className="swing-who">
        <span className={`side-tag ${s.mine ? "mine" : ""}`}>{s.mine ? "You" : "Them"}</span>
        <PlayerName player={s.player} link sub={false} />
        <span className="muted small">{gameLine(s)}</span>
      </div>
      <div className="swing-odds">
        <span><span className="muted small">Big game</span> <b className={good >= bad ? "up" : "down"}>{pct(good, 0)}</b></span>
        <span><span className="muted small">Quiet game</span> <b className={bad >= good ? "up" : "down"}>{pct(bad, 0)}</b></span>
      </div>
    </li>
  );
}

/** The chance to win over the day, on a 0–100% scale with the even line marked. */
function WinLine({ line }: { line: Live["line"] }) {
  const w = 720, h = 180, padL = 34, padR = 10, padT = 10, padB = 24;
  const t0 = line[0].at, t1 = line[line.length - 1].at, span = t1 - t0 || 1;
  const x = (t: number) => padL + ((t - t0) / span) * (w - padL - padR);
  const y = (v: number) => padT + (1 - v) * (h - padT - padB);
  // A step line: the chance holds until the next change in the score.
  const path = line.map((p, i) => (i === 0 ? `M${x(p.at)},${y(p.win)}` : `H${x(p.at)}V${y(p.win)}`)).join("");
  const area = `${path}V${y(0)}H${x(t0)}Z`;
  const last = line[line.length - 1];
  const lo = line.reduce((a, p) => (p.win < a.win ? p : a)), hi = line.reduce((a, p) => (p.win > a.win ? p : a));
  const ticks = [t0, t0 + span / 2, t1];
  return (
    <figure className="winline">
      <svg viewBox={`0 0 ${w} ${h}`} role="img"
        aria-label={`Chance to win over time: from ${pct(line[0].win, 0)} to ${pct(last.win, 0)}, low ${pct(lo.win, 0)}, high ${pct(hi.win, 0)}`}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={padL} x2={w - padR} y1={y(v)} y2={y(v)} className={v === 0.5 ? "even" : "grid"} />
            <text x={padL - 6} y={y(v) + 4} textAnchor="end">{v * 100}%</text>
          </g>
        ))}
        <path d={area} className="area" />
        <path d={path} className="line" />
        <circle cx={x(last.at)} cy={y(last.win)} r="4.5" className="dot" />
        {ticks.map((t, i) => (
          <text key={i} x={x(t)} y={h - 6} textAnchor={i === 0 ? "start" : i === 2 ? "end" : "middle"}>{timeOf(t)}</text>
        ))}
      </svg>
      <figcaption className="muted small">
        Now {pct(last.win, 0)} ({last.mine.toFixed(1)}–{last.theirs.toFixed(1)}). Low {pct(lo.win, 0)} at {timeOf(lo.at)}, high {pct(hi.win, 0)} at {timeOf(hi.at)}.
      </figcaption>
    </figure>
  );
}

function LiveLineups({ d }: { d: Live }) {
  const mine = d.mine, theirs = d.theirs;
  const rows = pairBySlot(d.slots, mine.starters, theirs?.starters ?? []);
  return (
    <div className="h2h live-h2h">
      {rows.map(([slot, a, b], i) => {
        return (
          <div className="h2h-row" key={i}>
            <SpotName s={a} />
            <SpotPts s={a} />
            <span className="h2h-slot">{slot}</span>
            {theirs ? <SpotPts s={b} right /> : <span />}
            {theirs ? <SpotName s={b} right /> : <span />}
          </div>
        );
      })}
      <details className="h2h-bench">
        <summary>Benches</summary>
        <div className="h2h-benches">
          {[mine, theirs].filter((x): x is NonNullable<typeof x> => !!x).map((side) => (
            <div key={side.team_id}>
              <div className="tile-label">{side.name}</div>
              <ul className="bench-list">
                {side.bench.map((s) => (
                  <li key={s.player.id} className={s.state === "pre" || s.state === "in" ? "" : "dim"}>
                    <PlayerName player={s.player} link sub={false} />
                    <span className="h2h-pts">{s.slot === "IR" ? "IR" : benchNote(s)}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </details>
    </div>
  );
}

/** Both lineups slot by slot, an empty slot on one side across from the other side's player in it. */
function pairBySlot(slots: string[], mine: LiveSpot[], theirs: LiveSpot[]): [string, LiveSpot | undefined, LiveSpot | undefined][] {
  const left = [...mine], right = [...theirs];
  const take = (list: LiveSpot[], slot: string) => {
    const i = list.findIndex((s) => s.slot === slot);
    return i < 0 ? undefined : list.splice(i, 1)[0];
  };
  const rows: [string, LiveSpot | undefined, LiveSpot | undefined][] = slots.map((slot) => [slot, take(left, slot), take(right, slot)]);
  // Anyone in a slot the league doesn't list (the platform's odd one) still shows, at the end.
  while (left.length || right.length) {
    const a = left.shift(), b = right.shift();
    rows.push([a?.slot ?? b?.slot ?? "", a, b]);
  }
  return rows;
}

function SpotName({ s, right = false }: { s?: LiveSpot; right?: boolean }) {
  if (!s) return <div className={`h2h-name${right ? " right" : ""}`}><span className="h2h-empty">Empty</span></div>;
  return (
    <div className={`h2h-name${right ? " right" : ""}`}>
      <PlayerName player={s.player} link sub={false} />
      <div className={`live-game ${s.state}`}>{gameLine(s)}</div>
    </div>
  );
}

function SpotPts({ s, right = false }: { s?: LiveSpot; right?: boolean }) {
  if (!s) return <span />;
  const done = s.state === "post", none = s.state === "bye" || s.state === "out";
  return (
    <span className={`h2h-pts live-pts ${s.state}${right ? " right" : ""}`}>
      <span className="live-now">{none && s.points === 0 ? "–" : s.points.toFixed(1)}</span>
      {!done && !none && <span className="live-proj">+{s.projection.toFixed(1)}</span>}
    </span>
  );
}

function gameLine(s: LiveSpot): string {
  if (s.state === "bye") return "No game";
  if (s.state === "out") return `${s.status ? titleCase(s.status.toLowerCase()) : "Out"}`;
  if (s.state === "pre") return s.kickoff ? `${s.game ?? ""} · ${clock(s.kickoff)}`.replace(/^ · /, "") : s.game ?? "To play";
  return s.game ?? (s.state === "post" ? "Final" : "Playing");
}

function benchNote(s: LiveSpot): string {
  if (s.state === "post" || s.state === "in") return s.points.toFixed(1);
  if (s.state === "pre") return `${s.projection.toFixed(1)} proj`;
  return s.state === "out" ? "Out" : "No game";
}

const PLATFORMS: Record<string, string> = { espn: "ESPN", sleeper: "Sleeper", yahoo: "Yahoo" };
const winVerb = (d: Live) => (d.kind === "playoff" ? "advance" : "win");
const titleCase = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

function clock(iso: string): string {
  const t = new Date(iso);
  const sameDay = t.toDateString() === new Date().toDateString();
  return t.toLocaleString([], sameDay ? { hour: "numeric", minute: "2-digit" } : { weekday: "short", hour: "numeric", minute: "2-digit" });
}

const timeOf = (at: number) => new Date(at * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });

function ago(at: number): string {
  const s = Math.max(0, Math.round(Date.now() / 1000 - at));
  if (s < 60) return "just now";
  const m = Math.round(s / 60);
  return m < 60 ? `${m} min ago` : `${Math.round(m / 60)} h ago`;
}
