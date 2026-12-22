// Typed client for the fantasygm API (src/fantasygm/web/app.py).

export type Sport = "basketball" | "football";

export interface Source {
  key: string;
  label: string;
  sport: Sport;
  platform: string;
  demo: boolean;
  loaded: boolean;
  /** Connected in the app (not from .env), so it can be removed there. */
  removable: boolean;
}

export interface ConnectOptions {
  platforms: { platform: string; name: string; sports: Sport[]; ready: boolean }[];
  football_season: number;
}

export interface ConnectRequest {
  platform: string;
  sport: Sport;
  league_id: string;
  label?: string;
  espn_s2?: string | null;
  swid?: string | null;
  sleeper_username?: string | null;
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
  progress: { week: number; as_of: string | null } | null;
  loaded_at: string | null;
  updates: PlayerUpdate[];
  /** Scoring rules the league uses that the projections leave out. */
  scoring_notes: string[];
  /** When trades lock (ESPN, Yahoo), or the last week they're allowed (Sleeper). */
  trade_deadline: string | null;
  trade_deadline_week: number | null;
  trades_closed: boolean;
  faab: { budget: number; left: Record<string, number> } | null;
}

/** A player's injury status or pro team changed between two loads of the league. */
export interface PlayerUpdate {
  at: string;
  player_id: string;
  name: string;
  team_id: string | null;
  pro_team: string | null;
  before: string;
  after: string;
  kind: "status" | "team";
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
  /** Each day's odds, oldest first: title and playoff odds by team id. Empty for demo leagues. */
  history: { date: string; week: number; title: Record<string, number>; playoff: Record<string, number> }[];
}

/** One player, for the player panel. */
export interface PlayerDetail {
  player: Player;
  team_id: string | null; // null: a free agent
  team_name: string | null;
  position: string;
  position_rank: number; // by value, among every player in the league at his position
  position_count: number;
}

/** The chat's provider: Groq's free tier by default, or Claude. */
export interface AssistantStatus {
  configured: boolean;
  provider: "groq" | "claude";
  /** Whether Claude answers when every free Groq model is at its limit. */
  fallback: boolean;
  /** About how many free (Groq) questions are left today; null until Groq has said, or not on Groq. */
  free_left: number | null;
  /** Each account's questions a day, and this account's left today (null when signed out: asking needs an account). */
  per_day: number;
  left_today: number | null;
  /** What to do when it isn't set up; `code` spans in backticks. */
  setup: string;
}

/** Something the GM chat evaluated, shown under its answer. */
export type ChatCard =
  | { kind: "lineup"; result: StartSit; win: number } // win: the chance to win this week's matchup now
  | { kind: "trade"; result: TradeResult; changes?: Record<"give_added" | "give_removed" | "get_added" | "get_removed", Player[]> }
  | { kind: "pickup"; result: AddDropResult };

export interface AskResult {
  conversation_id: string | null;
  text: string | null;
  cards: ChatCard[];
  /** Who answered: "claude" on a Groq chat means the free tier was out and Claude stepped in. */
  provider?: "groq" | "claude";
  free_left?: number | null;
  left_today?: number; // the account's own questions left today
  error?: string; // no credentials, the API refused, ...
}

export interface PlayerNews {
  plays_this_week: "yes" | "likely" | "uncertain" | "unlikely" | "no" | "unknown";
  season_over: boolean;
  back_week: number | null;
  summary: string;
  sources: { title: string; url: string; date: string }[];
  checked_at: number;
  week: number;
}

export interface Player {
  id: string;
  name: string;
  positions: string[];
  pro_team: string | null;
  injury_status: string | null;
  out_until_week: number | null;
  /** In an IR slot: can't be dropped for a pickup. */
  injured_slot: boolean;
  /** Injury news the app found on the web (football), behind his status. */
  news?: PlayerNews | null;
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
  week_change: number | null; // change in my chance to win this week's matchup; null with no matchup
  mine: Impact;
  theirs: Impact;
  /** The shareable card: /api/cards/{card_id}.svg. */
  card_id?: string | null;
}

export interface StatOdds {
  stat: string;
  higher_is_better: boolean;
  win: number;
  tie: number;
  mine_now: number | null;
  theirs_now: number | null;
  mine_proj: number;
  theirs_proj: number;
  leverage: number | null;
  punted: boolean;
}

export interface Matchup {
  week: number;
  kind: "regular" | "playoff" | "consolation";
  round: number | null;
  round_name: string | null;
  opponent_id: string;
  opponent_name: string;
  n_sims: number;
  in_progress: boolean;
  win: number;
  tie: number;
  expected_wins: number;
  stats: StatOdds[];
  punts: string[];
}

/** One spot in a side's lineup this week. */
export interface WeekSpot {
  slot: string | null; // football starters' slot; null on the bench
  player: Player | null; // null: a slot already played by someone unknown, or nobody can fill it
  projection: number | null; // football: projected points this week
  games: number | null; // basketball: games left this week that count
  points: number | null; // football: what he scored, once his game is over (when the platform says)
  state: "start" | "bench" | "played" | "bye" | "out" | "empty";
}

/** One side of this week's matchup: the lineup the simulation assumes. */
export interface WeekSide {
  team_id: string;
  name: string;
  so_far: number | null; // football: points already scored (null before kickoff)
  projected: number | null; // football: so far plus the starters still to play
  starters: WeekSpot[];
  bench: WeekSpot[];
}

export interface StreamOption {
  add: Player;
  drop: Player;
  games_left: number | null;
  win_change: number;
  expected_wins_change: number;
  stat_changes: { stat: string; before: number; after: number }[];
  start: string | null;
  move_on: string | null;
  drop_games: number;
  weeks: { week: number; win_change: number }[];
  /** Basketball: what the swap is worth in the weeks after this one (in score's units; part of score). */
  later: number;
  score: number;
  reasons: string[];
  /** The main reason, in one line. */
  headline: string;
  /** Football: the weeks ahead, week by week. */
  schedule: ScheduleWeek[];
  /** Basketball: the week day by day, when the schedule is known. */
  days: StreamDay[];
}

export interface StreamPlan {
  options: StreamOption[];
  plan: StreamOption[];
  adds_left: number | null;
  rules: string;
  note: string | null;
  replaceable: Player[];
  /** What `score` measures: title odds (football), chance to win the weeks, or categories. */
  objective: "title" | "win" | "categories";
  /** Football, by title odds: what winning each week ahead is worth. */
  stakes: { week: number; worth: number }[];
}

export interface LineupPick {
  slot: string;
  player: Player;
  projection: number;
}

export interface PlayerWeek {
  opponent: string | null; // null on a bye
  points: number | null; // null when he doesn't play
  usual: number | null; // his typical week
  starts: boolean;
}

/** counts: a game in the lineup; bench: a game but no lineup spot; off: no game;
 * away: a game, but not on your team that day; past: the day is over. */
export type DayState = "counts" | "bench" | "off" | "away" | "past";

export interface StreamDay {
  day: string;
  add: DayState;
  drop: DayState;
}

export interface ScheduleWeek {
  week: number;
  round_name: string | null;
  counts: boolean; // false: your bye, or out of the playoffs by then
  worth: number;
  win_change: number | null;
  add: PlayerWeek;
  drop: PlayerWeek;
}

/** Each team's record against what its weekly scores deserved (all-play), and my last week. */
export interface Luck {
  units: "wins" | "categories";
  weeks: number[];
  teams: {
    team_id: string; name: string; weeks: number;
    wins: number; losses: number; ties: number;
    all_play_wins: number; all_play_losses: number; all_play_ties: number;
    deserved_wins: number; luck: number; points: number | null;
  }[]; // luckiest first
  recap: {
    week: number; team_id: string; team_name: string; opponent_id: string; opponent_name: string;
    result: "win" | "loss" | "tie"; score: number; opponent_score: number;
    lines: { stat: string; mine: number; theirs: number; result: "win" | "loss" | "tie" }[];
    beat: number; lost_to: number; teams: number; rank: number; luck: number;
    top_team: string; luckiest: string | null; unluckiest: string | null; card_id: string;
  } | null;
}

/** One of this week's games and what it's worth to me: whose win to root for. */
export interface GameStakes {
  week: number;
  a: { team_id: string; name: string; win: number | null };
  b: { team_id: string; name: string; win: number | null };
  root_for: string | null; // null: neither result matters to me
  mine: boolean; // my own game
  title_change: number; // my title odds with root_for winning, minus with the other side winning
  playoff_change: number;
}

export interface RootFor {
  week: number;
  games: GameStakes[]; // my game first, then the rest by what they're worth to me
}

/** Every team's chance to win its matchup this week; teams on a bye are missing. */
export interface WeekOdds {
  week: number;
  teams: { team_id: string; opponent_id: string; opponent_name: string; win: number; tie: number }[];
}

export interface LineupSwap {
  start: Player;
  sit: Player;
  change: number;
  points_change: number;
  day: string | null;
  reason: string;
  win_change: number | null; // in the chance to win this week's matchup
}

export interface StartSit {
  week: number;
  opponent_name: string | null;
  objective: string;
  best: number;
  by_points: number;
  lineup: LineupPick[];
  bench: LineupPick[];
  days: { day: string; starters: LineupPick[]; sitting: LineupPick[] }[];
  changes: LineupSwap[];
  close_calls: LineupSwap[];
  locked: Player[];
  note: string | null;
  win_change: number | null; // the recommended lineup's chance to win, over the usual lineup's
}

export interface AddDropResult {
  add: Player;
  drop: Player | null;
  score: number | null;
  week_change: number | null; // change in the chance to win this week's matchup; null with no matchup
  impact: Impact;
  bid?: FaabBid | null; // a waiver bid, in leagues with a budget
}

/** A waiver bid: the pickup's share of what the budget left buys, capped at $1 over the richest rival. */
export interface FaabBid {
  amount: number;
  fair: number;
  left: number;
  max_rival: number | null;
  weeks_left: number;
  capped: boolean;
}

export interface CategoryNeed {
  stat: string;
  role: "push" | "hold" | "spare" | "punt" | "low";
  push: number;
  win_rate: number;
  playoff_win_rate: number | null;
  regular_wins: number;
  playoff_win_change: number;
  playoff_odds_change: number;
  title_odds_change: number;
  title_from_playoffs: number;
  worth: number;
}

export interface PlayoffOpponent {
  team_id: string;
  name: string;
  meet: number;
  win: number;
  categories: Record<string, number>;
}

export interface Fit {
  player: Player;
  team_id: string | null;
  team_name: string | null;
  fit: number;
  expected: number;
  surplus: number;
  helps: string[];
}

export interface CategoryPlan {
  team_id: string;
  playoff_odds: number;
  title_odds: number;
  note: string | null;
  needs: CategoryNeed[];
  opponents: PlayoffOpponent[];
  keep: Fit[];
  sell: Fit[];
  targets: Fit[];
  pickups: AddDropResult[];
  trades: TradeResult[];
}

/** A small change to a trade in the builder that the other team would likely accept. */
export interface Counteroffer {
  give_added: Player[]; // mine, now in the deal
  give_removed: Player[]; // mine, now kept
  get_added: Player[]; // theirs, now asked for
  get_removed: Player[]; // theirs, no longer asked for
  result: TradeResult;
}

export interface Job<R = { suggestions: TradeResult[] }> {
  id: string;
  status: "running" | "done" | "error";
  stage: string;
  progress: number;
  total: number;
  result: R | null;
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
  /** The server wants a fantasygm account first (signed out, or the session ended). */
  account: boolean;
  constructor(status: number, message: string, login: ApiError["login"] = null, account = false) {
    super(message);
    this.status = status;
    this.login = login;
    this.account = account;
  }
}

export interface Account {
  user: { email: string } | null;
  /** New accounts can be made here (FANTASYGM_SIGNUPS). */
  signups: boolean;
}

/** Your GM: one step of the weekly game plan. `value` is a change in the chance to win (unit "win"), in
 * title odds ("title"), or in categories expected ("categories"). */
export interface GmStep {
  kind: "lineup" | "pickup" | "block" | "trade" | "injuries" | "root";
  title: string;
  detail: string;
  value: number | null;
  unit: "win" | "title" | "categories" | null;
  tab: string;
  players: { id: string; name: string }[];
  bid?: number | null;
  partner?: string;
  give?: string[];
  get?: string[];
}

export interface GmPlan {
  week: number;
  made_at: number;
  team_id: string;
  team_name: string;
  matchup: { opponent_id: string; opponent: string; win: number } | null;
  bye: string | null;
  steps: GmStep[];
  take: string;
  written_by: string | null;
  outcome?: { result: "win" | "loss" | "tie"; score: number; opponent_score: number } | null;
  scout?: GmScout | null;
}

type Brief = { id: string; name: string };

/** Your GM's scouting report on this week's opponent. Block numbers (`now`, `if_they_add`, `if_i_add`) are
 * my chance to win (unit "win") or the categories I'm expected to win ("categories"). */
export interface GmScout {
  opponent_id: string;
  opponent: string;
  unit: "win" | "categories";
  win: number;
  expected: number;
  points: [number, number] | null;
  swing: { stat: string; win: number; mine: number; theirs: number }[];
  stars: (Brief & { pos: string; proj: number | null })[];
  hurt: (Brief & { pos: string; status: string })[];
  holes: string[];
  adds_left: number | null;
  threats: { player: Brief; pos: string; their_drop: Brief; my_drop: Brief | null; now: number; if_they_add: number; if_i_add: number | null }[];
}

export interface GmAlert {
  id: number;
  week: number;
  at: number;
  seen: boolean;
  player: { id: string; name: string } | null;
  before: string | null;
  after: string | null;
  kind: "status" | "team" | "rival" | "lineup" | "final";
  level: "act" | "watch" | "info";
  title: string;
  text: string;
  news?: string | null;
  tab: string;
  win?: number | null;
}

export interface GmState {
  week: number;
  plan: GmPlan | null;
  making: { stage: string } | null;
  failed: string | null;
  history: GmPlan[];
  alerts: GmAlert[];
  plans_left: number | null;
}

/** Game day: one player in a lineup as set, with his points so far and what's still to come. */
export interface LiveSpot {
  player: Player;
  slot: string; // a starting slot, "BN" or "IR"
  state: "pre" | "in" | "post" | "bye" | "out";
  points: number;
  projection: number; // still to come, on average
  kickoff: string | null;
  game: string | null; // "KC 17-10 DEN · Q3 4:12"
  status: string | null;
  good: number | null; // my chance to win if the rest of his game goes well
  bad: number | null; // and if it doesn't
}

export interface LiveSide {
  team_id: string;
  name: string;
  points: number;
  projected: number;
  low: number;
  high: number;
  playing: number;
  to_play: number;
  starters: LiveSpot[];
  bench: LiveSpot[];
}

export interface LiveFix {
  start: Player;
  sit: Player | null;
  slot: string;
  win_change: number;
  reason: string;
  deadline: string | null;
}

export type LiveState =
  | { supported: false; reason: string }
  | {
      supported: true;
      week: number;
      kind: "regular" | "playoff" | "consolation" | null;
      status: "pre" | "live" | "final";
      on_now: boolean;
      win: number | null;
      tie: number | null;
      opponent_id: string | null;
      opponent_name: string | null;
      mine: LiveSide;
      theirs: LiveSide | null;
      fixes: LiveFix[];
      swing: (LiveSpot & { team_id: string; mine: boolean })[];
      next_kickoff: string | null;
      lineups_as_set: boolean;
      n_sims: number;
      slots: string[];
      platform: string;
      updated_at: number | null;
      error: string | null;
      line: { at: number; win: number; mine: number; theirs: number }[];
      refresh_seconds: number;
    };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, {
    ...init,
    headers: init?.body ? { "Content-Type": "application/json" } : undefined,
  });
  if (!res.ok) {
    let detail = res.statusText;
    let login = null;
    let account = false;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      login = body.login ?? null;
      account = body.account === true;
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, detail, login, account);
  }
  return res.json() as Promise<T>;
}

const post = <T,>(path: string, body: unknown) => request<T>(path, { method: "POST", body: JSON.stringify(body) });

export const api = {
  account: () => request<Account>("/account"),
  signup: (email: string, password: string) =>
    post<{ user: { email: string }; moved: number }>("/account/signup", { email, password }),
  login: (email: string, password: string) => post<{ user: { email: string } }>("/account/login", { email, password }),
  logout: () => post<{ ok: boolean }>("/account/logout", {}),
  changePassword: (password: string, new_password: string) =>
    post<{ ok: boolean }>("/account/password", { password, new_password }),
  deleteAccount: (password: string) => post<{ ok: boolean }>("/account/delete", { password }),
  sources: () => request<Source[]>("/sources"),
  league: (key: string, refresh = false) => request<League>(`/leagues/${key}${refresh ? "?refresh=true" : ""}`),
  outlook: (key: string) => request<Outlook>(`/leagues/${key}/outlook`),
  player: (key: string, id: string) => request<PlayerDetail>(`/leagues/${key}/players/${encodeURIComponent(id)}`),
  assistant: () => request<AssistantStatus>("/assistant"),
  ask: (key: string, body: { me: string; question: string; conversation_id: string | null }) =>
    post<{ job_id: string }>(`/leagues/${key}/ask`, body),
  weekOdds: (key: string) => request<WeekOdds>(`/leagues/${key}/week-odds`),
  luck: (key: string, team: string) => request<Luck>(`/leagues/${key}/luck?team=${encodeURIComponent(team)}`),
  rootFor: (key: string, team: string) => request<RootFor>(`/leagues/${key}/root-for?team=${encodeURIComponent(team)}`),
  team: (key: string, teamId: string) => request<TeamDetail>(`/leagues/${key}/teams/${teamId}`),
  evaluate: (key: string, body: { me: string; partner: string; give: string[]; get: string[] }) =>
    post<TradeResult>(`/leagues/${key}/evaluate`, body),
  counteroffers: (key: string, body: { me: string; partner: string; give: string[]; get: string[] }) =>
    post<{ job_id: string }>(`/leagues/${key}/counteroffers`, body),
  search: (key: string, body: { me: string; partner: string | null; max_players: number; protect_partner_title: boolean }) =>
    post<{ job_id: string }>(`/leagues/${key}/search`, body),
  job: <R,>(id: string) => request<Job<R>>(`/jobs/${id}`),
  matchup: (key: string, team: string) => request<{ matchup: Matchup | null; reason: string | null; sides: WeekSide[] }>(`/leagues/${key}/matchup?team=${team}`),
  streams: (key: string, team: string) => request<StreamPlan>(`/leagues/${key}/streams?team=${team}`),
  startSit: (key: string, team: string) => request<StartSit>(`/leagues/${key}/startsit?team=${team}`),
  freeAgents: (key: string) => request<Player[]>(`/leagues/${key}/free-agents?limit=100`),
  addDrop: (key: string, body: { me: string; add: string; drop: string | null }) =>
    post<AddDropResult>(`/leagues/${key}/add-drop`, body),
  pickups: (key: string, body: { me: string }) => post<{ job_id: string }>(`/leagues/${key}/pickups`, body),
  categoryPlan: (key: string, body: { me: string }) => post<{ job_id: string }>(`/leagues/${key}/category-plan`, body),
  connectOptions: () => request<ConnectOptions>("/connect/options"),
  connect: (body: ConnectRequest) => post<{ key: string; label: string }>("/sources", body),
  disconnect: (key: string) => request<{ ok: boolean }>(`/sources/${key}`, { method: "DELETE" }),
  sleeperLeagues: (username: string) =>
    request<{ id: string; name: string; teams: number | null }[]>(`/sleeper/leagues?username=${encodeURIComponent(username)}`),
  espnBrowserCookies: () => post<{ browser: string; espn_s2: string; swid: string }>("/espn/browser-cookies", {}),
  live: (key: string, team: string) => request<LiveState>(`/leagues/${key}/live?team=${encodeURIComponent(team)}`),
  gm: (key: string, team: string) => request<GmState>(`/leagues/${key}/gm?team=${encodeURIComponent(team)}`),
  gmAgain: (key: string, me: string) => post<GmState>(`/leagues/${key}/gm/plan`, { me }),
  gmSeen: (key: string, me: string) => post<{ ok: boolean }>(`/leagues/${key}/gm/seen`, { me }),
  yahooAuth: () => request<YahooAuth>("/auth/yahoo"),
  yahooLogin: (code: string) => post<YahooAuth>("/auth/yahoo", { code }),
};
