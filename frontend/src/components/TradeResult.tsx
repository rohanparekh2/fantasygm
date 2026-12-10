import { useState } from "react";
import type { Impact, League, TradeResult } from "../api";
import { pts, signed } from "../format";
import { ProfileChange } from "./charts";
import { BeforeAfter, Delta, PlayerName } from "./common";
import { ShareButton } from "./ShareCard";

const PLAYOFF_WEIGHT = 0.25; // matches engine/search.py

/** Changes in the other team's projected wins smaller than this read as "about even" to its manager. */
const evenBand = (league: League) => (league.sport === "basketball" ? 0.5 : 0.15);

/** Whether the other team would likely turn this trade down. */
export const pushback = (result: TradeResult, league: League) => result.theirs.expected_wins_change < -evenBand(league);

export function verdict(result: TradeResult, league: League) {
  const { mine, theirs } = result;
  const score = mine.title_odds_change + PLAYOFF_WEIGHT * mine.playoff_odds_change;
  const headline =
    score > 0.005 ? "This trade helps you" : score < -0.005 ? "This trade hurts you" : "This trade barely changes your outlook";
  const tone = score > 0.005 ? "good" : score < -0.005 ? "bad" : "flat";
  const w = theirs.expected_wins_change;
  const label = league.wins_label;
  const band = evenBand(league);
  const partner =
    w > band
      ? `${result.partner_name} also gains ${signed(w)} projected ${label}, so it's an offer they could accept.`
      : w >= -band
        ? `${result.partner_name} comes out about even, so they might accept.`
        : `${result.partner_name} loses ${Math.abs(w).toFixed(1)} projected ${label}, so expect pushback.`;
  return { headline, tone, partner };
}

export function TradeSummary({ result }: { result: TradeResult }) {
  return (
    <div className="trade-sides">
      <div className="side">
        <div className="side-label">You give</div>
        {result.give.length ? result.give.map((p) => <PlayerName key={p.id} player={p} link />) : <span className="muted">Nothing</span>}
      </div>
      <div className="swap" aria-hidden>⇄</div>
      <div className="side">
        <div className="side-label">You get from {result.partner_name}</div>
        {result.get.length ? result.get.map((p) => <PlayerName key={p.id} player={p} link />) : <span className="muted">Nothing</span>}
      </div>
    </div>
  );
}

export function TradeResultView({ result, league }: { result: TradeResult; league: League }) {
  const v = verdict(result, league);
  const [view, setView] = useState<"mine" | "theirs">("mine");
  const shown = view === "mine" ? result.mine : result.theirs;

  return (
    <div className="result">
      <div className={`verdict ${v.tone} with-action`}>
        <div>
          <div className="verdict-head">{v.headline}</div>
          <div className="muted">{v.partner}</div>
          {result.week_change != null && (
            <div className="muted">This week's matchup: {pts(result.week_change)} chance to win.</div>
          )}
        </div>
        <ShareButton result={result} />
      </div>

      <div className="impact-grid">
        <ImpactCard impact={result.mine} title="Your team" league={league} />
        <ImpactCard impact={result.theirs} title={result.partner_name} league={league} />
      </div>

      <div className="breakdown">
        <div className="breakdown-head">
          <h3>Why</h3>
          <div className="segmented" role="tablist">
            <button role="tab" aria-selected={view === "mine"} className={view === "mine" ? "on" : ""} onClick={() => setView("mine")}>Your team</button>
            <button role="tab" aria-selected={view === "theirs"} className={view === "theirs" ? "on" : ""} onClick={() => setView("theirs")}>{result.partner_name}</button>
          </div>
        </div>
        <ProfileChange before={shown.profile_before} after={shown.profile_after}
          tradedAway={new Set((view === "mine" ? result.give : result.get).map((p) => p.id))} />
      </div>
    </div>
  );
}

export function ImpactCard({ impact, title, league }: { impact: Impact; title: string; league: League }) {
  const { before, after } = impact;
  return (
    <div className="impact">
      <div className="impact-title">{title}</div>
      <dl className="impact-rows">
        <div>
          <dt>Title odds</dt>
          <dd><BeforeAfter before={before.title_odds} after={after.title_odds} /><Delta value={impact.title_odds_change} /></dd>
        </div>
        <div>
          <dt>Playoff odds</dt>
          <dd><BeforeAfter before={before.playoff_odds} after={after.playoff_odds} /><Delta value={impact.playoff_odds_change} /></dd>
        </div>
        <div>
          <dt>Proj. {league.wins_label}</dt>
          <dd>
            <BeforeAfter before={before.expected_wins} after={after.expected_wins} format={(x) => x.toFixed(1)} />
            <Delta value={impact.expected_wins_change} kind="num" />
          </dd>
        </div>
      </dl>
      {(impact.added.length > 0 || impact.dropped.length > 0) && (
        <div className="moves">
          {impact.added.map((p) => <div key={p.id}><span className="tag good">Picks up</span> {p.name} <span className="muted small">(free agent)</span></div>)}
          {impact.dropped.map((p) => <div key={p.id}><span className="tag weak">Drops</span> {p.name} <span className="muted small">(to make roster room)</span></div>)}
        </div>
      )}
    </div>
  );
}
