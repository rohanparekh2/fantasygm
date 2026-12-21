import { useEffect, useRef, useState, type Dispatch, type FormEvent, type ReactNode, type SetStateAction } from "react";
import { api, ApiError, type AskResult, type ChatCard, type Job, type League } from "../api";
import { useAsync } from "../hooks";
import { changeChips, LineupRow, PickupRow, TradeRow } from "./MoveRows";

export type ChatMessage =
  | { role: "user"; text: string }
  | { role: "gm"; text: string; cards: ChatCard[]; backup?: boolean }
  | { role: "error"; text: string };

/** One conversation with the GM, for one league and team. Kept by the app so it survives closing the panel. */
export interface ChatState {
  league: string;
  me: string;
  conversationId: string | null;
  messages: ChatMessage[];
  job: Job<AskResult> | null;
}

export const emptyChat = (league: string, me: string): ChatState =>
  ({ league, me, conversationId: null, messages: [], job: null });

export const STARTERS = [
  "Who should I start this week?",
  "Find me a trade that raises my title odds",
  "Who should I root for this week?",
  "Have I been lucky or unlucky this season?",
];

interface Props {
  league: League;
  me: string;
  open: boolean;
  onClose: () => void;
  chat: ChatState;
  setChat: Dispatch<SetStateAction<ChatState>>;
  onOpenTrade: (partner: string, give: string[], get: string[]) => void;
  onOpenPickup: (add: string, drop: string | null) => void;
  onOpenLineup: () => void;
  /** A question to ask as soon as possible (from the player panel). */
  question: string | null;
  onQuestionSent: () => void;
  /** Asking needs an account (each gets a few questions a day). */
  signedIn: boolean;
  onSignIn: () => void;
}

/** Ask your GM: a side panel that answers questions by running the app's simulations. */
export function ChatPanel({ league, me, open, onClose, chat, setChat, onOpenTrade, onOpenPickup, onOpenLineup, question, onQuestionSent, signedIn, onSignIn }: Props) {
  const status = useAsync(api.assistant, [signedIn]);
  const [draft, setDraft] = useState("");
  const [freeLeft, setFreeLeft] = useState<number | null>(null);
  const [mineLeft, setMineLeft] = useState<number | null>(null);
  useEffect(() => setMineLeft(null), [signedIn]);
  const listRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const job = chat.job;
  const running = job?.status === "running";

  // Poll the answer while it's being worked out, even with the panel closed.
  useEffect(() => {
    if (!running || !job) return;
    const id = setInterval(async () => {
      try {
        const next = await api.job<AskResult>(job.id);
        if (next.result?.free_left != null) setFreeLeft(next.result.free_left);
        if (next.result?.left_today != null) setMineLeft(next.result.left_today);
        setChat((c) => {
          if (c.job?.id !== next.id) return c;
          if (next.status === "running") return { ...c, job: next };
          if (next.status === "error" || !next.result) {
            return { ...c, job: null, messages: [...c.messages, { role: "error", text: next.error ?? "Something went wrong. Try again." }] };
          }
          const r = next.result;
          if (r.error || !r.text) {
            return { ...c, job: null, messages: [...c.messages, { role: "error", text: r.error ?? "No answer came back. Try again." }] };
          }
          return { ...c, job: null, conversationId: r.conversation_id,
            messages: [...c.messages, { role: "gm", text: r.text, cards: r.cards,
              backup: r.provider === "claude" && status.data?.provider === "groq" }] };
        });
      } catch (e) {
        setChat((c) => ({ ...c, job: null, messages: [...c.messages, { role: "error", text: e instanceof Error ? e.message : String(e) }] }));
      }
    }, 700);
    return () => clearInterval(id);
  }, [running, job?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // Keep the newest message in view, and the cursor in the box when the panel opens.
  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: "smooth" });
  }, [chat.messages.length, running]);
  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const send = async (question: string) => {
    const q = question.trim();
    if (!q || running || !signedIn) return;
    setDraft("");
    setChat((c) => ({ ...c, messages: [...c.messages, { role: "user", text: q }] }));
    try {
      const { job_id } = await api.ask(league.key, { me, question: q, conversation_id: chat.conversationId });
      setChat((c) => ({ ...c, job: { id: job_id, status: "running", stage: "starting", progress: 0, total: 0, result: null, error: null } }));
    } catch (e) {
      if (e instanceof ApiError && e.status === 429) setMineLeft(0);
      setChat((c) => ({ ...c, messages: [...c.messages, { role: "error", text: e instanceof Error ? e.message : String(e) }] }));
    }
  };

  // A question from elsewhere (the player panel) goes in once the GM is free.
  useEffect(() => {
    if (question && !signedIn) {
      onQuestionSent(); // the panel asks them to sign in instead
    } else if (question && !running && chat.league === league.key) {
      onQuestionSent();
      void send(question);
    }
  }, [question, running, chat.league, signedIn]); // eslint-disable-line react-hooks/exhaustive-deps

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void send(draft);
  };

  const notSetUp = status.data && !status.data.configured;
  const locked = !!notSetUp || !signedIn;
  const empty = chat.messages.length === 0 && !running;

  return (
    <aside className={`chat-panel ${open ? "open" : ""}`} aria-label="Ask your GM" aria-hidden={!open} inert={!open}>
      <header className="chat-head">
        <span className="chat-avatar" aria-hidden>GM</span>
        <div className="chat-title">
          <h2>Ask your GM</h2>
          <span>Answers from simulating your league</span>
        </div>
        {chat.messages.length > 0 && !running && (
          <button className="btn on-dark small" onClick={() => setChat(() => emptyChat(league.key, me))}>New chat</button>
        )}
        <button className="drawer-close" onClick={onClose} aria-label="Close chat">
          <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden><path d="M3 3l12 12M15 3L3 15" stroke="currentColor" strokeWidth="2" /></svg>
        </button>
      </header>

      <div className="chat-list" ref={listRef} aria-live="polite">
        {notSetUp && (
          <div className="chat-setup">
            <strong>Set up the chat</strong>
            <p>{status.data!.setup.split("`").map((part, i) => i % 2 ? <code key={i}>{part}</code> : part)}</p>
          </div>
        )}
        {!signedIn && !notSetUp && (
          <div className="chat-setup">
            <strong>Sign in to ask your GM</strong>
            <p>The chat is for accounts: each one gets {status.data?.per_day ?? "a few"} questions a day. Making one is free.</p>
            <button className="btn primary" onClick={onSignIn}>Sign in or make an account</button>
          </div>
        )}
        {empty && !locked && (
          <div className="chat-empty">
            <p>Ask about a trade, a pickup or your lineup. I'll run the simulations and tell you what they say.</p>
            <div className="chat-starters">
              {STARTERS.map((s) => <button key={s} className="chat-starter" onClick={() => send(s)}>{s}</button>)}
            </div>
          </div>
        )}
        {chat.messages.map((m, i) => (
          m.role === "user" ? <div key={i} className="chat-msg user">{m.text}</div>
            : m.role === "error" ? <div key={i} className="chat-msg error" role="alert">{m.text}</div>
            : (
              <div key={i} className="chat-msg gm">
                <Prose text={m.text} />
                {m.cards.length > 0 && (
                  <ul className="pick-list chat-cards">
                    {m.cards.map((c, j) => c.kind === "lineup" ? (
                      <LineupRow key={j} s={c.result} win={c.win} onOpen={onOpenLineup} />
                    ) : c.kind === "trade" ? (
                      <TradeRow key={j} rank={j + 1} result={c.result} league={league} changes={c.changes ? changeChips(c.changes) : []}
                        onOpen={() => onOpenTrade(c.result.partner, c.result.give.map((p) => p.id), c.result.get.map((p) => p.id))} />
                    ) : (
                      <PickupRow key={j} rank={j + 1} s={c.result} league={league}
                        onOpen={() => onOpenPickup(c.result.add.id, c.result.drop?.id ?? null)} />
                    ))}
                  </ul>
                )}
                {m.backup && <p className="chat-note">Answered by Claude: the free tier was busy.</p>}
              </div>
            )
        ))}
        {running && (
          <div className="chat-msg gm working" role="status">
            <span className="spinner small" aria-hidden /> {stageLabel(job!.stage)}
          </div>
        )}
      </div>

      <form className="chat-compose" onSubmit={submit}>
        <label className="sr-only" htmlFor="chat-input">Ask your GM</label>
        <textarea id="chat-input" ref={inputRef} rows={1} value={draft} placeholder="Ask about a trade, pickup or lineup"
          onChange={(e) => setDraft(e.target.value)} disabled={locked}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void send(draft); } }} />
        <button className="btn primary" type="submit" disabled={!draft.trim() || running || locked}>Ask</button>
      </form>
      {status.data && !locked && (
        <QuestionsLeft mine={mineLeft ?? status.data.left_today} perDay={status.data.per_day}
          free={status.data.provider === "groq" ? freeLeft ?? status.data.free_left : null} fallback={status.data.fallback} />
      )}
    </aside>
  );
}

function stageLabel(stage: string) {
  return stage === "starting" || stage === "thinking" ? "Thinking…" : stage;
}

/** The GM's answer: paragraphs, "- " lists and **bold**, without rendering any HTML from it. */
/** Questions left today: the account's own allowance, or the free tier's (Groq's daily limit, shared by
 * everyone and coming back gradually) when that's the one that runs out first. */
function QuestionsLeft({ mine, perDay, free, fallback }: { mine: number | null; perDay: number; free: number | null; fallback: boolean }) {
  if (mine == null) return null;
  if (mine <= 0) return <p className="chat-quota low" role="status">You've asked your {perDay} questions for today. More tomorrow.</p>;
  if (free != null && free < mine) {
    const text = free <= 0
      ? (fallback ? "Free questions are used up for now, so Claude is answering." : "Free questions are used up for now. More come back through the day.")
      : `Only about ${free} free question${free === 1 ? "" : "s"} left today for everyone` + (fallback ? ", then Claude answers." : ". More come back through the day.");
    return <p className="chat-quota low" role="status">{text}</p>;
  }
  return <p className={`chat-quota ${mine <= 3 ? "low" : ""}`} role="status">{mine} of {perDay} question{perDay === 1 ? "" : "s"} left today</p>;
}

function Prose({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  let list: string[] = [];
  const flush = () => {
    if (list.length) blocks.push(<ul key={blocks.length}>{list.map((l, i) => <li key={i}>{inline(l)}</li>)}</ul>);
    list = [];
  };
  for (const para of text.split(/\n{2,}/)) {
    for (const line of para.split("\n")) {
      const item = line.match(/^\s*(?:[-*•]|\d+\.)\s+(.*)$/);
      if (item) list.push(item[1]);
      else if (line.trim()) { flush(); blocks.push(<p key={blocks.length}>{inline(line.replace(/^#+\s*/, ""))}</p>); }
    }
    flush();
  }
  return <div className="prose">{blocks}</div>;
}

function inline(s: string): ReactNode[] {
  return s.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith("**") && part.endsWith("**") ? <strong key={i}>{part.slice(2, -2)}</strong> : part);
}
