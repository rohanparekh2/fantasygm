import { useState } from "react";
import { api } from "../api";

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Sign in, or make an account: needed to connect a league, so its login is kept for you alone. */
export function SignIn({ reason, signups, initial = "signin", onDone, onCancel }: {
  reason?: string;
  signups: boolean;
  initial?: "signin" | "signup";
  onDone: (moved: number) => void;
  onCancel?: () => void;
}) {
  const [mode, setMode] = useState<"signin" | "signup">(signups ? initial : "signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const creating = mode === "signup";

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (creating) {
        const r = await api.signup(email, password);
        onDone(r.moved);
      } else {
        await api.login(email, password);
        onDone(0);
      }
    } catch (err) {
      setError(message(err));
      setBusy(false);
    }
  };

  return (
    <section className="account-page">
      <form className="card account-card" onSubmit={submit}>
        <div className="kicker">{creating ? "Create your account" : "Welcome back"}</div>
        <h1>{creating ? "Save your leagues" : "Sign in"}</h1>
        {reason && <p className="muted">{reason}</p>}

        {signups && (
          <div className="segmented account-switch" role="tablist" aria-label="Account">
            <button type="button" role="tab" aria-selected={!creating} className={!creating ? "on" : ""}
              onClick={() => { setMode("signin"); setError(null); }}>Sign in</button>
            <button type="button" role="tab" aria-selected={creating} className={creating ? "on" : ""}
              onClick={() => { setMode("signup"); setError(null); }}>Create account</button>
          </div>
        )}

        <label className="field" htmlFor="account-email">
          <span>Email</span>
          <input id="account-email" type="email" value={email} onChange={(e) => setEmail(e.target.value)}
            autoComplete="email" required autoFocus />
        </label>
        <label className="field" htmlFor="account-password">
          <span>Password {creating && <small className="muted">· at least 8 characters</small>}</span>
          <input id="account-password" type="password" value={password} onChange={(e) => setPassword(e.target.value)}
            autoComplete={creating ? "new-password" : "current-password"} minLength={creating ? 8 : undefined} required />
        </label>

        {error && <p className="form-error" role="alert">{error}</p>}
        <button className="btn primary account-submit" type="submit" disabled={busy || !email || !password}>
          {busy ? (creating ? "Creating…" : "Signing in…") : creating ? "Create account" : "Sign in"}
        </button>

        <ul className="account-promises">
          <li>Only you can see the leagues you connect.</li>
          <li>League logins (like ESPN's cookies) are saved encrypted.</li>
          <li>fantasygm only reads your league. It never makes moves.</li>
        </ul>
        {onCancel && <button type="button" className="link-btn account-back" onClick={onCancel}>← Back to the demo league</button>}
      </form>
    </section>
  );
}

/** Change the password, or delete the account and everything saved in it. */
export function AccountSettings({ email, onClose, onDeleted }: { email: string; onClose: () => void; onDeleted: () => void }) {
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null);
  const [deletePassword, setDeletePassword] = useState("");
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const change = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setStatus(null);
    try {
      await api.changePassword(current, next);
      setStatus({ ok: true, text: "Password changed. Other devices were signed out." });
      setCurrent("");
      setNext("");
    } catch (err) {
      setStatus({ ok: false, text: message(err) });
    } finally {
      setBusy(false);
    }
  };

  const remove = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!window.confirm("Delete your account?\n\nThis removes your connected leagues and their saved logins from fantasygm for good. Nothing changes in the leagues themselves.")) return;
    setBusy(true);
    setDeleteError(null);
    try {
      await api.deleteAccount(deletePassword);
      onDeleted();
    } catch (err) {
      setDeleteError(message(err));
      setBusy(false);
    }
  };

  return (
    <section className="account-page">
      <div className="card account-card">
        <div className="kicker">Your account</div>
        <h1 className="account-email">{email}</h1>

        <form className="account-section" onSubmit={change}>
          <h2>Change password</h2>
          <label className="field" htmlFor="pw-current">
            <span>Current password</span>
            <input id="pw-current" type="password" value={current} onChange={(e) => setCurrent(e.target.value)} autoComplete="current-password" required />
          </label>
          <label className="field" htmlFor="pw-new">
            <span>New password <small className="muted">· at least 8 characters</small></span>
            <input id="pw-new" type="password" value={next} onChange={(e) => setNext(e.target.value)} autoComplete="new-password" minLength={8} required />
          </label>
          {status && <p className={status.ok ? "ok-text small" : "form-error"} role="status">{status.text}</p>}
          <button className="btn" type="submit" disabled={busy || !current || !next}>Change password</button>
        </form>

        <form className="account-section danger-zone" onSubmit={remove}>
          <h2>Delete account</h2>
          <p className="muted small">Removes your connected leagues and their saved logins. You can make a new account later.</p>
          <label className="field" htmlFor="pw-delete">
            <span>Password</span>
            <input id="pw-delete" type="password" value={deletePassword} onChange={(e) => setDeletePassword(e.target.value)} autoComplete="current-password" required />
          </label>
          {deleteError && <p className="form-error" role="alert">{deleteError}</p>}
          <button className="btn danger" type="submit" disabled={busy || !deletePassword}>Delete my account</button>
        </form>

        <button type="button" className="link-btn account-back" onClick={onClose}>← Back</button>
      </div>
    </section>
  );
}
