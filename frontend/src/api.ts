// Typed client for the tradesim API (src/tradesim/web/app.py).

export type Sport = "basketball" | "football";

export interface Source {
  key: string;
  label: string;
  sport: Sport;
  platform: string;
  demo: boolean;
  loaded: boolean;
}

export interface TeamSummary {
  id: string;
  name: string;
  manager: string | null;
  record: { wins: number; losses: number; ties: number } | null;
  roster_size: number;
}

export interface League {
  key: string;
  demo: boolean;
  name: string;
  sport: Sport;
  platform: string;
  season: number;
  current_week: number;
  regular_season_weeks: number;
  playoff_teams: number;
  scoring_type: string;
  categories: string[];
  wins_label: string;
  my_team_id: string | null;
  teams: TeamSummary[];
}

export interface TeamOutlook {
  team_id: string;
  expected_wins: number;
  expected_losses: number;
  expected_ties: number;
  playoff_odds: number;
  title_odds: number;
}

export interface Outlook {
  n_sims: number;
  teams: TeamOutlook[];
}

export interface Player {
  id: string;
  name: string;
  positions: string[];
  pro_team: string | null;
  injury_status: string | null;
  out_until_week: number | null;
  value: number;
  stats: Record<string, number>;
}

export type Profile =
  | { kind: "categories"; expected_wins: number; categories: { stat: string; win_rate: number }[] }
  | {
      kind: "lineup";
      points: number;
      lineup: { id: string; name: string; positions: string[]; points: number }[];
    }
  | Record<string, never>;

export interface TeamDetail {
  id: string;
  name: string;
  players: Player[];
  profile: Profile;
}

export interface Impact {
  team_id: string;
  team_name: string;
  before: TeamOutlook;
  after: TeamOutlook;
  title_odds_change: number;
  playoff_odds_change: number;
  expected_wins_change: number;
  added: Player[];
  dropped: Player[];
  explanation: string[];
  profile_before: Profile;
  profile_after: Profile;
}

export interface TradeResult {
  me: string;
  partner: string;
  partner_name: string;
  give: Player[];
  get: Player[];
  score: number | null;
  mine: Impact;
  theirs: Impact;
}

export interface Job {
  id: string;
  status: "running" | "done" | "error";
  stage: string;
  progress: number;
  total: number;
  result: { suggestions: TradeResult[] } | null;
  error: string | null;
}

export interface YahooAuth {
  configured: boolean;
  authorized: boolean;
  url: string | null;
}

export class ApiError extends Error {
  status: number;
  login: { platform: string; url: string } | null;
  constructor(status: number, message: string, login: ApiError["login"] = null) {
    super(message);
    this.status = status;
    this.login = login;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: init?.body ? { "Content-Type": "application/json" } : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    let login = null;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      login = body.login ?? null;
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail, login);
  }
  return res.json() as Promise<T>;
}

const post = <T,>(path: string, body: unknown) => request<T>(path, { method: "POST", body: JSON.stringify(body) });

export const api = {
  sources: () => request<Source[]>("/sources"),
  league: (key: string, refresh = false) => request<League>(`/leagues/${key}${refresh ? "?refresh=true" : ""}`),
  outlook: (key: string) => request<Outlook>(`/leagues/${key}/outlook`),
  team: (key: string, teamId: string) => request<TeamDetail>(`/leagues/${key}/teams/${teamId}`),
  evaluate: (key: string, body: { me: string; partner: string; give: string[]; get: string[] }) =>
    post<TradeResult>(`/leagues/${key}/evaluate`, body),
  search: (key: string, body: { me: string; partner: string | null; max_players: number }) =>
    post<{ job_id: string }>(`/leagues/${key}/search`, body),
  job: (id: string) => request<Job>(`/jobs/${id}`),
  yahooAuth: () => request<YahooAuth>("/auth/yahoo"),
  yahooLogin: (code: string) => post<YahooAuth>("/auth/yahoo", { code }),
};
