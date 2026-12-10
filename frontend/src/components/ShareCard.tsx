import { useEffect, useRef, useState } from "react";
import type { TradeResult } from "../api";

const W = 1200;
const H = 630;

/** Draws the server's SVG card onto a canvas at twice its size: a sharp PNG for chats. */
async function cardPng(url: string): Promise<Blob> {
  const img = new Image();
  img.src = url;
  await img.decode();
  const canvas = document.createElement("canvas");
  canvas.width = W * 2;
  canvas.height = H * 2;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("This browser can't draw the card.");
  ctx.scale(2, 2);
  ctx.drawImage(img, 0, 0, W, H);
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("Couldn't make the image."))), "image/png"));
}

const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "team";

export function ShareButton({ result, small = false }: { result: TradeResult; small?: boolean }) {
  if (!result.card_id) return null;
  return <CardButton cardId={result.card_id} small={small} title="Trade card"
    name={`trade-${slug(result.mine.team_name)}-${slug(result.partner_name)}.png`}
    alt={`Trade card: ${result.mine.team_name} and ${result.partner_name}, with each team's title odds before and after.`} />;
}

/** A "Share card" button that opens any of the server's cards (/api/cards/{id}.svg). */
export function CardButton({ cardId, name, title, alt, small = false, label = "Share card" }: {
  cardId: string; name: string; title: string; alt: string; small?: boolean; label?: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button className={`btn ${small ? "small" : ""}`} onClick={() => setOpen(true)}>{label}</button>
      {open && <ShareDialog url={`/api/cards/${cardId}.svg`} name={name} title={title} alt={alt} onClose={() => setOpen(false)} />}
    </>
  );
}

export { slug };

function ShareDialog({ url, name, title, alt, onClose }: { url: string; name: string; title: string; alt: string; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const [status, setStatus] = useState<string | null>(null);
  const canShareFiles = typeof navigator.canShare === "function"
    && navigator.canShare({ files: [new File([], name, { type: "image/png" })] });

  useEffect(() => {
    ref.current?.showModal();
  }, []);

  const download = async () => {
    try {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(await cardPng(url));
      a.download = name;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      setStatus("Downloaded.");
    } catch (e) {
      setStatus(e instanceof Error ? e.message : "Couldn't download the card.");
    }
  };

  const copy = async () => {
    try {
      // Safari wants the promise itself inside the click, not an awaited blob.
      await navigator.clipboard.write([new ClipboardItem({ "image/png": cardPng(url) })]);
      setStatus("Copied. Paste it into your league chat.");
    } catch {
      setStatus("This browser won't copy images; download the card instead.");
    }
  };

  const share = async () => {
    try {
      const file = new File([await cardPng(url)], name, { type: "image/png" });
      await navigator.share({ files: [file], title });
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) setStatus("Couldn't open sharing.");
    }
  };

  return (
    <dialog ref={ref} className="share-dialog" onClose={onClose} onClick={(e) => e.target === ref.current && ref.current?.close()}>
      <div className="share-body">
        <div className="share-head">
          <h3>{title}</h3>
          <button className="btn ghost small" onClick={() => ref.current?.close()} aria-label="Close">Close</button>
        </div>
        <img className="share-preview" src={url} width={W} height={H} alt={alt} />
        <div className="share-actions">
          <button className="btn primary" onClick={download}>Download PNG</button>
          {"ClipboardItem" in window && <button className="btn" onClick={copy}>Copy image</button>}
          {canShareFiles && <button className="btn" onClick={share}>Share…</button>}
          {status && <span className="muted small" role="status">{status}</span>}
        </div>
        <p className="muted small">The card shows team names from your league. Share it where your league would see it.</p>
      </div>
    </dialog>
  );
}
