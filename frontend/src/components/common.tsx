import type { ReactNode } from "react";
import { ApiError, type Player } from "../api";
import { NOISE, pct, pts, signed } from "../format";
import { useOpenPlayer } from "../playerContext";

export function Loading({ label, hint }: { label: string; hint?: string }) {
  return (
    <div className="state-card" role="status" aria-live="polite">
      <div className="spinner" aria-hidden />
      <div>
        <div className="state-title">{label}</div>
        {hint && <div className="muted small">{hint}</div>}
      </div>
    </div>
  );
}

export function ErrorCard({ error, retry }: { error: unknown; retry?: () => void }) {
  const message = error instanceof Error ? error.message : String(error);
  const setup = error instanceof ApiError && error.status === 400;
  return (
    <div className="state-card error" role="alert">
      <div>
        <div className="state-title">{setup ? "This league isn't set up yet" : "Something went wrong"}</div>
        <div className="muted">{message}</div>
      </div>
      {retry && <button className="btn small" onClick={retry}>Try again</button>}
    </div>
  );
}

/**
 * A signed change with an icon, so direction never relies on color alone.
 * `kind`: "pts" for probabilities (shown in percentage points), "num" for counts.
 */
export function Delta({ value, kind = "pts", unit = "" }: { value: number; kind?: "pts" | "num"; unit?: string }) {
  const tiny = Math.abs(value) < (kind === "pts" ? NOISE : 0.05);
  if (tiny) return <span className="delta flat">no change</span>;
  const up = value > 0;
  const text = kind === "pts" ? pts(value) : `${signed(value)}${unit}`;
  return (
    <span className={`delta ${up ? "up" : "down"}`}>
      <span aria-hidden>{up ? "▲" : "▼"}</span> {text}
    </span>
  );
}

export function BeforeAfter({ before, after, format = pct }: { before: number; after: number; format?: (x: number) => string }) {
  return (
    <span className="before-after">
      <span className="muted">{format(before)}</span>
      <span className="arrow" aria-label="to">→</span>
      <strong>{format(after)}</strong>
    </span>
  );
}

const HEALTHY = new Set(["ACTIVE", "NORMAL", "HEALTHY"]);

/**
 * A player's name, injury badge and positions. With `link`, the name opens the player panel; leave it
 * off inside a button or label (a button can't hold another).
 */
export function PlayerName({ player, sub = true, link = false }: { player: Player; sub?: boolean; link?: boolean }) {
  const open = useOpenPlayer();
  // Platforms report healthy players as ACTIVE or NORMAL too: only flag real statuses.
  const status = typeof player.injury_status === "string" ? player.injury_status : "";
  const out = status && !HEALTHY.has(status.toUpperCase()) ? status : null;
  return (
    <span className="player-name">
      {link && open
        ? <button type="button" className="pn pn-link" onClick={() => open(player.id)}>{player.name}</button>
        : <span className="pn">{player.name}</span>}
      {out && <span className="badge warn" title={player.out_until_week ? `Assumed out until week ${player.out_until_week}` : undefined}>{out}</span>}
      {sub && (
        <span className="pn-sub">
          {player.positions.join("/")}
          {player.pro_team ? ` · ${player.pro_team}` : ""}
        </span>
      )}
    </span>
  );
}

const SMALL_WORDS = new Set(["and", "of", "the", "a"]);
const AVATAR_COLORS = ["#2563eb", "#7c3aed", "#db2777", "#ea580c", "#0891b2", "#059669", "#ca8a04", "#4f46e5", "#be123c", "#0d9488"];

/** A team's initials on a color picked from its id, like a fantasy site's default team logo. */
export function TeamAvatar({ id, name, size = 32 }: { id: string; name: string; size?: number }) {
  const words = name.replace(/[^\p{L}\p{N} ]/gu, " ").split(/\s+/).filter((w) => w && !SMALL_WORDS.has(w.toLowerCase()));
  const initials = (words.length > 1 ? words[0][0] + words[1][0] : (words[0] ?? "?").slice(0, 2)).toUpperCase();
  let h = 0;
  for (const c of id + name) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return (
    <span className="avatar" aria-hidden
      style={{ width: size, height: size, fontSize: size * 0.38, background: AVATAR_COLORS[h % AVATAR_COLORS.length] }}>
      {initials}
    </span>
  );
}

export function Section({ title, sub, actions, children }: { title: string; sub?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <section className="card">
      <div className="card-head">
        <div>
          <h2>{title}</h2>
          {sub && <p className="muted small">{sub}</p>}
        </div>
        {actions && <div className="card-actions">{actions}</div>}
      </div>
      {children}
    </section>
  );
}

/** A change with an arrow: "▲ +3.5 pts" over its label. */
export function Stat({ label, value, good }: { label: string; value: string; good: boolean }) {
  return (
    <div className="mini-stat">
      <div className={`mini-value ${good ? "up" : "down"}`}><span aria-hidden>{good ? "▲" : "▼"}</span> {value}</div>
      <div className="mini-label">{label}</div>
    </div>
  );
}
