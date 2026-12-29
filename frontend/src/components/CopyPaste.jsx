import { useEffect, useRef, useState } from 'react';
import { ClipboardCopy } from 'lucide-react';

/** The user asks Claude in a chat by hand: copy a text there, then paste the answer here. */
export default function CopyPaste({ copyLabel, placeholder, busy, canCopy = true, onSheet, onAnswer }) {
  const [open, setOpen] = useState(false);
  const [sheet, setSheet] = useState(null);
  const [answer, setAnswer] = useState('');
  const [note, setNote] = useState('');
  const [error, setError] = useState('');
  const [working, setWorking] = useState(false);
  const input = useRef(null);
  useEffect(() => { if (open) input.current?.focus(); }, [open]);

  const run = async (work) => {
    setWorking(true);
    setError('');
    try {
      await work();
    } catch (problem) {
      setError(problem.message);
    } finally {
      setWorking(false);
    }
  };

  const copy = () => run(async () => {
    const { text, note: copied } = await onSheet();
    setOpen(true);
    try {
      await navigator.clipboard.writeText(text);
      setSheet(null);
      setNote(`${copied} Paste it in a chat with Claude. Then paste the answer here.`);
    } catch {
      // The browser did not allow it, so the user copies the text by hand.
      setSheet(text);
      setNote('Copy this text by hand and paste it in a chat with Claude.');
    }
  });

  const use = () => run(async () => {
    await onAnswer(answer);
    setAnswer('');
    setSheet(null);
    setNote('');
    setOpen(false);
  });

  return (
    <>
      <div className="review-card-actions">
        <button type="button" className="button quiet tl-btn" disabled={busy || working || !canCopy} onClick={copy}>
          <ClipboardCopy size={14} aria-hidden="true" /> {copyLabel}
        </button>
        {!open && (
          <button type="button" className="button quiet tl-btn" disabled={busy || !canCopy} onClick={() => setOpen(true)}>Paste an answer</button>
        )}
      </div>
      {note && <p className="hint" role="status">{note}</p>}
      {sheet !== null && (
        <textarea className="judge-text" rows={5} readOnly value={sheet} aria-label="Text for Claude" onFocus={(event) => event.target.select()} />
      )}
      {open && (
        <>
          <textarea
            ref={input}
            className="judge-text"
            rows={4}
            value={answer}
            onChange={(event) => setAnswer(event.target.value)}
            placeholder={placeholder}
            aria-label="Answer of Claude"
          />
          <button type="button" className="button quiet tl-btn" disabled={busy || working || !answer.trim()} onClick={use}>Use this answer</button>
        </>
      )}
      {error && <p className="problem" role="alert">{error}</p>}
    </>
  );
}
