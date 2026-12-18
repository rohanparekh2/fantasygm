import { useState } from "react";
import { api } from "../api";
import { ErrorCard } from "./common";

/** Yahoo's "oob" OAuth flow: open Yahoo, approve, paste back the code it shows. */
export function LoginPanel({ login, onDone }: { login: { platform: string; url: string }; onDone: () => void }) {
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.yahooLogin(code);
      onDone();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="card login">
      <div className="kicker">Last step</div>
      <h2>Log in to Yahoo</h2>
      <p className="muted">
        Yahoo asks you to approve read-only access to your fantasy leagues. You do this once; the login is saved encrypted in your fantasygm account.
      </p>
      <ol className="wizard">
        <li className="wizard-step">
          <span className="step-num" aria-hidden>1</span>
          <div className="step-body">
            <h3>Approve access on Yahoo</h3>
            <div><a className="btn primary" href={login.url} target="_blank" rel="noreferrer">Open Yahoo login ↗</a></div>
            <p className="hint">Log in if asked, then click <b>Agree</b>. Yahoo then shows a short code.</p>
          </div>
        </li>
        <li className="wizard-step">
          <span className="step-num" aria-hidden>2</span>
          <div className="step-body">
            <h3>Paste the code here</h3>
            <form onSubmit={submit} className="inline-form">
              <label className="field grow" htmlFor="yahoo-code">
                <span>Code from Yahoo</span>
                <input id="yahoo-code" value={code} onChange={(e) => setCode(e.target.value)} autoComplete="off" spellCheck={false} placeholder="e.g. abcd1234" />
              </label>
              <button className="btn primary" type="submit" disabled={!code.trim() || busy}>{busy ? "Connecting…" : "Finish"}</button>
            </form>
          </div>
        </li>
      </ol>
      {error != null && <ErrorCard error={error} />}
    </section>
  );
}
