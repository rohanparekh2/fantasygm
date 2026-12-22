import { useCallback, useEffect, useRef, useState } from "react";

export interface Async<T> {
  data: T | null;
  error: unknown;
  loading: boolean;
  reload: () => void;
}

const shared = new Map<string, Promise<unknown>>();

/**
 * Like useAsync, but views asking for the same `key` share one request (Home and Lineup both show
 * this week's matchup). Put whatever makes the answer change (league load time, team) in the key.
 */
export function useShared<T>(key: string, fn: () => Promise<T>): Async<T> {
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const result = useAsync(() => {
    let p = shared.get(key) as Promise<T> | undefined;
    if (!p) {
      p = fnRef.current();
      shared.set(key, p);
      p.catch(() => shared.delete(key)); // let a retry ask again
    }
    return p;
  }, [key]);
  const reload = result.reload;
  return { ...result, reload: () => { shared.delete(key); reload(); } };
}

/** Run `fn` whenever `deps` change; stale responses are ignored. Pass `enabled=false` to wait. */
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[], enabled = true): Async<T> {
  const [state, setState] = useState<{ data: T | null; error: unknown; loading: boolean }>({
    data: null,
    error: null,
    loading: enabled,
  });
  const [nonce, setNonce] = useState(0);
  const fnRef = useRef(fn);
  fnRef.current = fn;

  useEffect(() => {
    if (!enabled) return;
    let live = true;
    setState((s) => ({ data: s.data, error: null, loading: true }));
    fnRef.current().then(
      (data) => live && setState({ data, error: null, loading: false }),
      (error) => live && setState({ data: null, error, loading: false }),
    );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, nonce, enabled]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);
  return { ...state, reload };
}

/** Views. The nav groups them: Home, Live (football game day), Lineup, Pickups (pickups, waivers), Trades (finder, trade),
 * League (standings, team), and Season plan in category leagues. */
export type Tab = "home" | "live" | "lineup" | "pickups" | "waivers" | "finder" | "trade" | "standings" | "luck" | "team" | "plan";
const TABS: Tab[] = ["home", "live", "lineup", "pickups", "waivers", "finder", "trade", "standings", "luck", "team", "plan"];
/** Links from before the redesign keep working. */
const OLD_TABS: Record<string, Tab> = { week: "lineup" };

export interface UrlState {
  league: string | null;
  tab: Tab;
  team: string | null; // team shown on the Rosters tab
  me: string | null;
  partner: string | null;
  give: string[];
  get: string[];
  add: string | null; // waiver evaluator: free agent to add
  drop: string | null; // and player to drop
}

function read(): UrlState {
  const q = new URLSearchParams(window.location.search);
  const list = (k: string) => (q.get(k) ? q.get(k)!.split(",").filter(Boolean) : []);
  const raw = q.get("tab");
  const tab = (raw && OLD_TABS[raw]) || (raw as Tab | null);
  return {
    league: q.get("league"),
    tab: tab && TABS.includes(tab) ? tab : "home",
    team: q.get("team"),
    me: q.get("me"),
    partner: q.get("partner"),
    give: list("give"),
    get: list("get"),
    add: q.get("add"),
    drop: q.get("drop"),
  };
}

export function urlFor(s: UrlState): string {
  const q = new URLSearchParams();
  if (s.league) q.set("league", s.league);
  if (s.tab !== "home") q.set("tab", s.tab);
  if (s.team) q.set("team", s.team);
  if (s.me) q.set("me", s.me);
  if (s.partner) q.set("partner", s.partner);
  if (s.give.length) q.set("give", s.give.join(","));
  if (s.get.length) q.set("get", s.get.join(","));
  if (s.add) q.set("add", s.add);
  if (s.drop) q.set("drop", s.drop);
  const qs = q.toString();
  return `${window.location.pathname}${qs ? `?${qs}` : ""}`;
}

/** App state kept in the URL, so any view (a trade, say) can be shared as a link. */
export function useUrlState(): [UrlState, (patch: Partial<UrlState>) => void] {
  const [state, setState] = useState<UrlState>(read);

  useEffect(() => {
    const onPop = () => setState(read());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const update = useCallback((patch: Partial<UrlState>) => {
    setState((prev) => {
      const next = { ...prev, ...patch };
      const url = urlFor(next);
      if (url !== window.location.pathname + window.location.search) {
        const push = patch.tab !== undefined && patch.tab !== prev.tab;
        window.history[push ? "pushState" : "replaceState"](null, "", url);
      }
      return next;
    });
  }, []);

  return [state, update];
}
