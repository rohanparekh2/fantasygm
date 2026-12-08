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
      <h2>Connect your Yahoo account</h2>
      <p className="muted">fantasygm needs read access to your Yahoo fantasy leagues. You only do this once; the login is saved on this computer.</p>
      <ol className="steps">
        <li>
          <a className="btn primary" href={login.url} target="_blank" rel="noreferrer">Open Yahoo login</a>
          <span className="muted"> and approve access.</span>
        </li>
        <li>
          <form onSubmit={submit} className="code-form">
            <label htmlFor="yahoo-code">Paste the code Yahoo shows you</label>
            <div className="row">
              <input id="yahoo-code" value={code} onChange={(e) => setCode(e.target.value)} autoComplete="off" spellCheck={false} placeholder="e.g. abcd1234" />
              <button className="btn" type="submit" disabled={!code.trim() || busy}>{busy ? "Connecting…" : "Connect"}</button>
            </div>
          </form>
        </li>
      </ol>
      {error != null && <ErrorCard error={error} />}
    </section>
  );
}
