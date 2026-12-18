"""Shareable trade cards: one image that says who wins a trade, by title odds.

Drawn as SVG from a serialized trade result (web/serialize.trade_result), so it needs no image
library; the page turns it into a PNG to download, copy or share. 1200 x 630, the size link
previews use, so a hosted version can serve the same card as a link's preview image.
"""

from __future__ import annotations

from html import escape

W, H = 1200, 630
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
# The app's dark look, so a shared card reads as the same brand: volt is the one accent.
PAGE, SURFACE_2 = "#131821", "#1b212c"
INK, INK_2, INK_3 = "#f2f5f9", "#a3adbb", "#6f7a8a"
HAIRLINE, ACCENT, ON_ACCENT, BEFORE = "#2a3342", "#c6f432", "#0a0d12", "#4a5568"
GOOD, BAD = "#4ade80", "#f87171"
GOOD_WASH, BAD_WASH = "#16301f", "#3a1d20"
PLAYOFF_WEIGHT = 0.25  # the same ranking as trade suggestions (engine/search.py)
EVEN = 0.005  # a side whose score moves less than this comes out even
MAX_PLAYERS = 3  # per side; the rest are "+N more"


def score(impact: dict) -> float:
    return impact["title_odds_change"] + PLAYOFF_WEIGHT * impact["playoff_odds_change"]


def headline(result: dict) -> tuple[str, str]:
    """Who wins the trade, and the color for it."""
    mine, theirs = score(result["mine"]), score(result["theirs"])
    me, partner = result["mine"]["team_name"], result["partner_name"]
    if mine > EVEN and theirs > EVEN:
        return "Win-win", GOOD
    if mine < -EVEN and theirs < -EVEN:
        return "Both teams get worse", BAD
    if abs(mine) <= EVEN and abs(theirs) <= EVEN:
        return "A wash", INK
    winner = me if mine > theirs else partner
    return f"{winner} wins this trade", GOOD if winner == me else BAD


WORDMARK = (f'<text x="102" y="60" font-size="25" font-weight="800" fill="{INK}" letter-spacing="0.5">'
            f'FANTASY<tspan fill="{ACCENT}">GM</tspan></text>')


def _text(x: float, y: float, s: str, size: int, fill: str = INK, weight: int = 400, anchor: str = "start",
          extra: str = "") -> str:
    return (f'<text x="{x:.0f}" y="{y:.0f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}"{extra}>{escape(s)}</text>')


def fit(s: str, width: float, size: int) -> str:
    """Shorten text to about `width` pixels (an average character is about 0.55 of the font size)."""
    most = max(int(width / (0.55 * size)), 4)
    return s if len(s) <= most else s[: most - 1].rstrip() + "…"


def pct(x: float) -> str:
    return f"{x * 100:.1f}%" if x < 0.995 else f"{x * 100:.0f}%"


def pts(x: float) -> str:
    return f"{'+' if x >= 0 else '−'}{abs(x) * 100:.1f} pts"


def _players(x: float, y: float, label: str, players: list[dict], width: float) -> list[str]:
    out = [_text(x, y, fit(label.upper(), width, 15), 15, INK_2, 650, extra=' letter-spacing="0.6"')]
    y += 40
    for p in players[:MAX_PLAYERS]:
        out.append(_text(x, y, fit(p["name"], width, 28), 28, INK, 650))
        sub = " · ".join(s for s in ("/".join(p.get("positions") or []), p.get("pro_team") or "") if s)
        if p.get("injury_status"):
            sub = f"{sub} · {p['injury_status']}" if sub else p["injury_status"]
        out.append(_text(x, y + 24, fit(sub, width, 17), 17, INK_2))
        y += 62
    if len(players) > MAX_PLAYERS:
        out.append(_text(x, y - 8, f"+{len(players) - MAX_PLAYERS} more", 17, INK_2, 600))
    if not players:
        out.append(_text(x, y, "Nothing", 26, INK_3))
    return out


def _odds(x: float, y: float, impact: dict, scale: float, width: float) -> list[str]:
    """One team's title odds before and after, as two bars on a scale shared by both teams."""
    before, after = impact["before"]["title_odds"], impact["after"]["title_odds"]
    change = impact["title_odds_change"]
    out = [_text(x, y, fit(impact["team_name"], width - 150, 22), 22, INK, 700)]
    up = change >= 0
    chip = f"{'▲' if up else '▼'} {pts(change)}" if abs(change) >= 0.0005 else "no change"
    tone, wash = (GOOD, GOOD_WASH) if up else (BAD, BAD_WASH)
    if chip == "no change":
        tone, wash = INK_2, SURFACE_2
    cw = 15 + 9.5 * len(chip)
    out.append(f'<rect x="{x + width - cw:.0f}" y="{y - 21}" width="{cw:.0f}" height="30" rx="6" fill="{wash}"/>')
    out.append(_text(x + width - cw / 2, y, chip, 17, tone, 700, "middle"))
    bar_w = width - 62 - 78  # room for the label and the value
    for i, (label, value, color) in enumerate((("Before", before, BEFORE), ("After", after, ACCENT))):
        by = y + 22 + i * 30
        length = max(bar_w * value / scale, 4) if scale > 0 else 4
        out.append(_text(x, by + 15, label, 15, INK_2))
        out.append(f'<rect x="{x + 62}" y="{by + 3}" width="{bar_w:.0f}" height="16" rx="4" fill="{SURFACE_2}"/>')
        out.append(f'<rect x="{x + 62}" y="{by + 3}" width="{length:.0f}" height="16" rx="4" fill="{color}"/>')
        out.append(_text(x + width, by + 16, pct(value), 17, INK, 650, "end"))
    playoffs = impact["before"]["playoff_odds"], impact["after"]["playoff_odds"]
    out.append(_text(x, y + 102, f"Playoff odds {pct(playoffs[0])} → {pct(playoffs[1])}", 16, INK_2))
    return out


def _why(profile_before: dict, profile_after: dict) -> str | None:
    """What changes for my team, in a line: the biggest category swings, or projected points."""
    if profile_before.get("kind") == "categories":
        before = {c["stat"]: c["win_rate"] for c in profile_before["categories"]}
        after = {c["stat"]: c["win_rate"] for c in profile_after.get("categories", [])}
        moves = sorted((s for s in before if s in after), key=lambda s: -abs(after[s] - before[s]))[:3]
        moves = [s for s in moves if abs(after[s] - before[s]) >= 0.03]
        if not moves:
            return None
        return "chance to win each week: " + ", ".join(
            f"{s} {before[s] * 100:.0f}→{after[s] * 100:.0f}%" for s in moves)
    if profile_before.get("kind") == "lineup" and "points" in profile_after:
        return f"projected points a week {profile_before['points']:.1f} → {profile_after['points']:.1f}"
    return None


def trade_card_svg(result: dict, context: dict) -> str:
    """The card for a trade result. `context`: league_name, season, week, n_sims."""
    mine, theirs = result["mine"], result["theirs"]
    me, partner = mine["team_name"], result["partner_name"]
    title, tone = headline(result)
    parts: list[str] = []

    # Header: the app's mark and name, and the league.
    parts.append(f'<rect width="{W}" height="{H}" fill="{PAGE}"/>')
    parts.append(f'<rect width="{W}" height="6" fill="{ACCENT}"/>')
    parts.append(f'<rect x="56" y="34" width="34" height="34" rx="9" fill="{ACCENT}"/>')
    parts.append(f'<g transform="translate(56 34) scale(1.0625)"><path d="M9 12h12l-3-3M23 20H11l3 3" stroke="{ON_ACCENT}" '
                 'stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></g>')
    parts.append(WORDMARK)
    where = " · ".join(s for s in (context.get("league_name"), f"Week {context['week']}" if context.get("week") else None)
                       if s)
    parts.append(_text(W - 56, 59, fit(where, 640, 18), 18, INK_2, 500, "end"))

    # The verdict.
    parts.append(_text(56, 140, fit(title, W - 112, 46), 46, tone, 800))
    parts.append(_text(56, 176, "Title odds before and after the trade, from simulating the rest of the season", 19,
                       INK_2))
    parts.append(f'<line x1="56" y1="204" x2="{W - 56}" y2="204" stroke="{HAIRLINE}" stroke-width="2"/>')

    # Who gets whom.
    col = 250
    parts += _players(56, 246, f"{me} gets", result["get"], col)
    parts += _players(56 + col + 30, 246, f"{partner} gets", result["give"], col)

    # Each side's odds, on one scale.
    values = [mine["before"]["title_odds"], mine["after"]["title_odds"],
              theirs["before"]["title_odds"], theirs["after"]["title_odds"]]
    scale = max(values) or 1.0
    ox, ow = 650, W - 56 - 650
    parts.append(f'<line x1="{ox - 32}" y1="228" x2="{ox - 32}" y2="530" stroke="{HAIRLINE}" stroke-width="2"/>')
    parts += _odds(ox, 250, mine, scale, ow)
    parts += _odds(ox, 400, theirs, scale, ow)

    # Footer: what changes for my team, and how many simulations.
    parts.append(f'<rect x="0" y="{H - 74}" width="{W}" height="74" fill="{SURFACE_2}"/>')
    why = _why(mine.get("profile_before") or {}, mine.get("profile_after") or {})
    if why:
        parts.append(_text(56, H - 30, fit(f"{me}, {why}", 880, 18), 18, INK, 550))
    sims = context.get("n_sims")
    if sims:
        parts.append(_text(W - 56, H - 30, f"{sims:,} simulated seasons", 16, INK_2, 500, "end"))

    alt = (f"{title}. {me} gets {', '.join(p['name'] for p in result['get']) or 'nothing'}; "
           f"{partner} gets {', '.join(p['name'] for p in result['give']) or 'nothing'}. "
           f"{me} title odds {pct(mine['before']['title_odds'])} to {pct(mine['after']['title_odds'])}; "
           f"{partner} {pct(theirs['before']['title_odds'])} to {pct(theirs['after']['title_odds'])}.")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'font-family="{FONT}" role="img"><title>{escape(alt)}</title>' + "".join(parts) + "</svg>")


def _num(x: float) -> str:
    return f"{x:.1f}" if abs(x - round(x)) > 1e-9 else f"{x:.0f}"


def _stat(stat: str, x: float) -> str:
    """A category value as the league shows it: percentages as .478, counts as whole numbers."""
    if stat.endswith("%"):
        return f"{x:.3f}".lstrip("0")
    return _num(x)


def recap_card_svg(recap: dict, context: dict) -> str:
    """A week's recap: the result, how the week stacked up against the whole league, and season luck."""
    me, them = recap["team_name"], recap["opponent_name"]
    won = recap["result"] == "win"
    verb = {"win": "beat", "loss": "lost to", "tie": "tied"}[recap["result"]]
    points = len(recap["lines"]) == 1
    score = (f"{recap['score']:.1f}–{recap['opponent_score']:.1f}" if points
             else f"{_num(recap['score'])}–{_num(recap['opponent_score'])}")
    tone = GOOD if won else BAD if recap["result"] == "loss" else INK
    parts: list[str] = [f'<rect width="{W}" height="{H}" fill="{PAGE}"/>', f'<rect width="{W}" height="6" fill="{ACCENT}"/>',
                        f'<rect x="56" y="34" width="34" height="34" rx="9" fill="{ACCENT}"/>',
                        f'<g transform="translate(56 34) scale(1.0625)"><path d="M9 12h12l-3-3M23 20H11l3 3" stroke="{ON_ACCENT}" '
                        'stroke-width="2.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></g>',
                        WORDMARK,
                        _text(W - 56, 59, fit(f"{context.get('league_name') or ''} · Week {recap['week']} recap", 640, 18),
                              18, INK_2, 500, "end")]
    parts.append(_text(56, 140, fit(f"{me} {verb} {them}", W - 112, 44), 44, tone, 800))
    parts.append(_text(56, 182, score + ("" if points else " in categories"), 30, INK, 700))

    # The week against the whole league.
    n = recap["teams"]
    parts.append(f'<line x1="56" y1="214" x2="{W - 56}" y2="214" stroke="{HAIRLINE}" stroke-width="2"/>')
    parts.append(_text(56, 262, "AGAINST THE WHOLE LEAGUE", 15, INK_2, 650, extra=' letter-spacing="0.6"'))
    parts.append(_text(56, 312, f"Beat {recap['beat']} of {n} teams", 34, INK, 750))
    rank = recap["rank"]
    parts.append(_text(56, 346, "The best week in the league" if rank == 1 else f"#{rank} of {n + 1} this week", 20, INK_2))
    # Dots: one per other team, filled for each one beaten.
    for i in range(n):
        cx = 66 + i * 34
        fill = GOOD if i < recap["beat"] else (BAD if i >= n - recap["lost_to"] else BEFORE)
        parts.append(f'<circle cx="{cx}" cy="384" r="11" fill="{fill}"/>')

    # Season luck.
    season, units = context.get("season"), context.get("units") or "wins"
    if season:
        luck = season["luck"]
        word = "lucky" if luck > 0.05 else "unlucky" if luck < -0.05 else "right on"
        parts.append(_text(650, 262, "SEASON LUCK", 15, INK_2, 650, extra=' letter-spacing="0.6"'))
        parts.append(_text(650, 312, f"{'+' if luck >= 0 else '−'}{abs(luck):.1f} {units}", 34,
                           GOOD if luck > 0.05 else BAD if luck < -0.05 else INK, 750))
        record = f"{_num(season['wins'])}-{_num(season['losses'])}" + (f"-{_num(season['ties'])}" if season["ties"] else "")
        deserved = season["deserved_wins"]
        parts.append(_text(650, 346, fit(f"{record} actual · scores deserved {deserved:.1f} {units}", 500, 20), 20, INK_2))
        if context.get("luck_rank"):
            parts.append(_text(650, 380, f"{word.capitalize()}: #{context['luck_rank']} of {context['teams']} by luck",
                               20, INK_2))

    # Footer: categories won and lost, or the league's notes.
    parts.append(f'<rect x="0" y="{H - 150}" width="{W}" height="150" fill="{SURFACE_2}"/>')
    if not points:
        x = 56
        for line in recap["lines"]:
            color = GOOD if line["result"] == "win" else BAD if line["result"] == "loss" else INK_2
            parts.append(_text(x, H - 104, line["stat"], 16, INK_2, 650))
            parts.append(_text(x, H - 74, _stat(line["stat"], line["mine"]), 22, color, 750))
            parts.append(_text(x, H - 48, _stat(line["stat"], line["theirs"]), 17, INK_3))
            x += min(120, (W - 112) // max(len(recap["lines"]), 1))
    else:
        notes = [f"Top week: {recap['top_team']}"]
        if recap.get("luckiest"):
            notes.append(f"Luckiest: {recap['luckiest']}")
        if recap.get("unluckiest"):
            notes.append(f"Unluckiest: {recap['unluckiest']}")
        parts.append(_text(56, H - 64, fit(" · ".join(notes), W - 112, 22), 22, INK, 600))

    alt = f"{me} {verb} {them} {score} in week {recap['week']}; beat {recap['beat']} of {n} teams."
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'font-family="{FONT}" role="img"><title>{escape(alt)}</title>' + "".join(parts) + "</svg>")
