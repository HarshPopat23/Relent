import { useEffect, useRef, useState } from 'react';
import { ClipboardCopy } from 'lucide-react';

/** The user asks Claude in a chat to judge the cuts: copy the words, then paste the answer. */
export default function JudgeBox({ places, judged, found = [], busy, onSheet, onAnswer, onRepair }) {
  const [open, setOpen] = useState(false);
  const [sheet, setSheet] = useState(null);
  const [answer, setAnswer] = useState('');
  const [note, setNote] = useState('');
  const [error, setError] = useState('');
  const [working, setWorking] = useState(false);
  const input = useRef(null);
  useEffect(() => { if (open) input.current?.focus(); }, [open]);
  if (!places) return null;
  const toRepair = found.filter((item) => !item.fine && (item.bring_back.length > 0 || item.cut_too.length > 0));
  const openCount = found.filter((item) => !item.fine).length;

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
    const made = await onSheet();
    setOpen(true);
    try {
      await navigator.clipboard.writeText(made.text);
      setSheet(null);
      setNote(`Copied ${made.places} ${made.places === 1 ? 'place' : 'places'}. Paste it in a chat with Claude. Then paste the answer here.`);
    } catch {
      // The browser did not allow it, so the user copies the text by hand.
      setSheet(made.text);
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
    <div className="judge-box">
      <p className="hint">
        {judged > 0 ? `Judged by Claude: ${judged} of ${places} ${places === 1 ? 'place' : 'places'}.` : 'Claude can judge these cuts in a chat. Relent sends nothing by itself.'}
      </p>
      {judged >= places && openCount === 0 && (
        <p className="judge-done" role="status">Every cut is judged, and nothing is open.</p>
      )}
      {judged > 0 && judged < places && (
        <p className="hint">{places - judged === 1 ? '1 new place has' : `${places - judged} new places have`} no answer yet. Copy again to check {places - judged === 1 ? 'it' : 'them'}.</p>
      )}
      {toRepair.length > 1 && (
        <button type="button" className="button tl-btn" disabled={busy || working} onClick={() => run(() => onRepair())}>
          Repair all {toRepair.length} places
        </button>
      )}
      <div className="review-card-actions">
        <button type="button" className="button quiet tl-btn" disabled={busy || working} onClick={copy}>
          <ClipboardCopy size={14} aria-hidden="true" /> {judged >= places ? 'Copy again for Claude' : 'Copy for Claude'}
        </button>
        {!open && (
          <button type="button" className="button quiet tl-btn" disabled={busy} onClick={() => setOpen(true)}>Paste an answer</button>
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
            placeholder={'Paste the answer of Claude here. It starts with {"places":'}
            aria-label="Answer of Claude"
          />
          <button type="button" className="button quiet tl-btn" disabled={busy || working || !answer.trim()} onClick={use}>Use this answer</button>
        </>
      )}
      {error && <p className="problem" role="alert">{error}</p>}
    </div>
  );
}
