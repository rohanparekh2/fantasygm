import { useCallback, useEffect, useRef, useState } from "react";

export interface Async<T> {
  data: T | null;
  error: unknown;
  loading: boolean;
  reload: () => void;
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

export type Tab = "standings" | "week" | "plan" | "team" | "waivers" | "trade" | "finder";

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
  const tab = q.get("tab") as Tab | null;
  return {
    league: q.get("league"),
    tab: tab && ["standings", "week", "plan", "team", "waivers", "trade", "finder"].includes(tab) ? tab : "standings",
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
  if (s.tab !== "standings") q.set("tab", s.tab);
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
